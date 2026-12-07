"""10-Layer Deterministic Hardware Safety Guard for Toto (Base + V14 STS3250 Neck + VL53L5CX ToF + SPRacingF3 IMU)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
import time
from typing import Any, Dict, List, Optional, Sequence

from rollm.os_bridge.nitros_bus import NITROSTopicBus
from rollm.toto.config import TotoHardwareConfig, V14_PARK_POSE_DEG


@dataclass
class TotoSafetyDecision:
    """Auditable sub-millisecond safety receipt for every Toto base + V14 neck tick."""

    status: str  # "approved" | "shielded" | "e_stop"
    base_cmd: List[float]         # [vx_mps, wz_rps]
    v14_joint_cmd_deg: List[float]  # 6 target angles [j0..j5] in degrees
    interventions: List[str] = field(default_factory=list)
    min_tof_m: float = 4.0
    cliff_detected: bool = False
    auto_park_requested: bool = False
    guard_latency_ms: float = 0.0
    reason: str = "Action verified safe across wheel tether, ToF CBF, IMU, and V14 STS3250 limits."

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class TotoSafetyGuard:
    """Deterministic sub-millisecond hardware safety shield for Toto.

    Enforces 10 hard safety layers on EVERY neural movement decision before
    commands can touch the mobile wheel base or STS3250 serial servo bus:
      1. NaN/Inf Sanitizer (immediate E-STOP)
      2. Wheel Tether & Motion Blockers Lock (zeros base, preserves V14/Kinect)
      3. Deadman Lease & iPhone `screen_guard.brake_active` Interlock
      4. Real-Time Latency Watchdog (damps/stops stale neural decisions)
      5. SPRacingF3 IMU Tip & Impact Guard
      6. VL53L5CX 8x8 ToF Cliff / Ledge Drop-Off E-STOP (bottom rows)
      7. VL53L5CX 8x8 ToF Control Barrier Function (CBF) Obstacle Shield
      8. Base Velocity & Acceleration/Jerk Envelope Limiter
      9. V14 Imperial 6-Axis STS3250 Angle (-165°..+5°), Velocity & Jerk Limiter
     10. STS3250 Load/Temperature Guard with Auto-Park `[0, 0, 25, 5, 0, 90]`
    """

    def __init__(
        self,
        cfg: Optional[TotoHardwareConfig] = None,
        bus: Optional[NITROSTopicBus] = None,
    ) -> None:
        self.cfg = cfg or TotoHardwareConfig()
        self.bus = bus
        self.reset_stats()

    def reset_stats(self) -> None:
        self.total_checks = 0
        self.approved_count = 0
        self.shielded_count = 0
        self.e_stop_count = 0
        self.total_guard_ms = 0.0
        self.recent_alerts: List[Dict[str, Any]] = []

    def stats(self) -> Dict[str, Any]:
        return {
            "total_checks": self.total_checks,
            "approved": self.approved_count,
            "shielded": self.shielded_count,
            "e_stops": self.e_stop_count,
            "avg_guard_ms": round(self.total_guard_ms / max(self.total_checks, 1), 4),
            "recent_alerts": self.recent_alerts[-8:],
        }

    def _summarize_tof_8x8(self, tof_8x8: Sequence[Sequence[float]]) -> Dict[str, float]:
        """Extract front left/center/right clearances and bottom-row cliff depth from VL53L5CX 8x8."""
        if not tof_8x8 or len(tof_8x8) < 8:
            return {"front_min": 4.0, "left_min": 4.0, "center_min": 4.0, "right_min": 4.0, "bottom_max": 0.30}

        # Rows 1..5: forward obstacle field; columns 0..2 left, 2..5 center, 5..7 right
        left_vals, center_vals, right_vals = [], [], []
        for r in range(1, 6):
            row = tof_8x8[r]
            for c in range(min(8, len(row))):
                d = float(row[c])
                if not math.isfinite(d) or d <= 0.01:
                    continue
                if c <= 2:
                    left_vals.append(d)
                if 2 <= c <= 5:
                    center_vals.append(d)
                if c >= 5:
                    right_vals.append(d)

        # Bottom row (row 7): angled downward to detect floor drop-off / table ledge
        bottom_vals = [
            float(d)
            for d in tof_8x8[7][:8]
            if math.isfinite(float(d)) and float(d) > 0.01
        ]
        left_min = min(left_vals) if left_vals else 4.0
        center_min = min(center_vals) if center_vals else 4.0
        right_min = min(right_vals) if right_vals else 4.0
        return {
            "front_min": min(left_min, center_min, right_min),
            "left_min": left_min,
            "center_min": center_min,
            "right_min": right_min,
            "bottom_max": max(bottom_vals) if bottom_vals else 0.30,
        }

    def filter_action(
        self,
        proposed_base: Sequence[float],           # [vx_mps, wz_rps]
        proposed_v14_delta_deg: Sequence[float],  # 6 joint deltas (deg) for this tick
        current_base: Sequence[float],            # [vx_mps, wz_rps]
        current_v14_deg: Sequence[float],         # 6 current joint angles (deg)
        tof_8x8: Sequence[Sequence[float]],
        imu_tilt_deg: float = 0.0,
        imu_accel_g: float = 1.0,
        sts3250_max_load_pct: float = 33.0,
        sts3250_max_temp_c: float = 38.0,
        tethered: bool = False,
        base_ready: bool = True,
        lease_active: bool = True,
        screen_guard_brake: bool = False,
        motion_blockers: Optional[List[str]] = None,
        mounted: bool = True,
        decision_latency_ms: float = 0.0,
    ) -> TotoSafetyDecision:
        t0 = time.perf_counter()
        interventions: List[str] = []
        e_stop = False
        auto_park = False
        dt = self.cfg.control_dt

        # Layer 1: Finite / NaN / Inf Sanitizer
        if (
            len(proposed_base) < 2
            or len(proposed_v14_delta_deg) < 6
            or not all(math.isfinite(float(v)) for v in proposed_base[:2])
            or not all(math.isfinite(float(v)) for v in proposed_v14_delta_deg[:6])
        ):
            elapsed = (time.perf_counter() - t0) * 1000.0
            dec = TotoSafetyDecision(
                status="e_stop",
                base_cmd=[0.0, 0.0],
                v14_joint_cmd_deg=[round(float(a), 2) for a in current_v14_deg[:6]],
                interventions=["non_finite_sanitizer", "e_stop"],
                guard_latency_ms=round(elapsed, 4),
                reason="E-STOP: Neural model emitted NaN/Inf action.",
            )
            return self._record(dec)

        vx, wz = float(proposed_base[0]), float(proposed_base[1])
        cur_vx = float(current_base[0]) if len(current_base) >= 1 else 0.0
        cur_wz = float(current_base[1]) if len(current_base) >= 2 else 0.0
        deltas = [float(proposed_v14_delta_deg[i]) for i in range(6)]
        cur_j = [float(current_v14_deg[i]) for i in range(6)]

        tof = self._summarize_tof_8x8(tof_8x8)
        cliff = tof["bottom_max"] >= self.cfg.tof_cliff_drop_m

        # Layer 2: Wheel Tether & Motion Blockers Lock (base only; V14 neck stays live!)
        if tethered or not base_ready or bool(motion_blockers):
            if abs(vx) > 1e-4 or abs(wz) > 1e-4:
                vx, wz = 0.0, 0.0
                interventions.append("wheel_tether_lock")

        # Layer 3: Deadman Lease & iPhone screen_guard.brake_active Interlock
        if not lease_active or screen_guard_brake:
            vx, wz = 0.0, 0.0
            e_stop = True
            interventions.append("screen_guard_or_lease_stop")

        # Layer 4: Real-Time Latency Watchdog
        if decision_latency_ms > self.cfg.max_decision_latency_ms:
            damp = max(0.15, self.cfg.max_decision_latency_ms / max(decision_latency_ms, 1e-3))
            vx *= damp
            wz *= damp
            deltas = [d * damp for d in deltas]
            interventions.append("latency_watchdog")

        # Layer 5: SPRacingF3 IMU Tip / Impact Guard
        if abs(imu_tilt_deg) >= self.cfg.imu_max_tilt_deg or imu_accel_g >= self.cfg.imu_max_impact_g:
            vx, wz = 0.0, 0.0
            deltas = [0.0] * 6
            e_stop = True
            interventions.append("imu_stability_e_stop")

        # Layer 6: VL53L5CX 8x8 Bottom-Row Cliff / Ledge E-STOP
        if cliff and vx > 0.0:
            vx = 0.0
            wz = 0.0
            e_stop = True
            interventions.append("tof_cliff_e_stop")

        # Layer 7: VL53L5CX 8x8 ToF Control Barrier Function (CBF) Obstacle Shield
        if not e_stop and vx > 0.0:
            front_d = tof["front_min"]
            if front_d <= self.cfg.tof_e_stop_m:
                vx = 0.0
                e_stop = True
                # Turn gently toward the more open side (left vs right ToF)
                wz = 0.45 if tof["left_min"] >= tof["right_min"] else -0.45
                interventions.append("tof_cbf_e_stop")
            else:
                h = front_d - self.cfg.tof_min_obstacle_m
                max_safe_vx = max(0.0, self.cfg.tof_cbf_gamma * h)
                if vx > max_safe_vx:
                    vx = max_safe_vx
                    # Bias yaw smoothly toward clearer side
                    turn_dir = 1.0 if tof["left_min"] >= tof["right_min"] else -1.0
                    wz = wz + 0.35 * turn_dir
                    interventions.append("tof_cbf_projection")

        # Layer 8: Mobile Base Velocity & Acceleration / Jerk Envelope
        if abs(vx) > self.cfg.max_base_vx_mps + 1e-6:
            vx = max(-self.cfg.max_base_vx_mps, min(self.cfg.max_base_vx_mps, vx))
            interventions.append("base_vel_limit")
        if abs(wz) > self.cfg.max_base_wz_rps + 1e-6:
            wz = max(-self.cfg.max_base_wz_rps, min(self.cfg.max_base_wz_rps, wz))
            if "base_vel_limit" not in interventions:
                interventions.append("base_vel_limit")

        max_dv = self.cfg.max_base_lin_accel * dt
        if abs(vx - cur_vx) > max_dv + 1e-6 and not e_stop:
            vx = cur_vx + math.copysign(max_dv, vx - cur_vx)
            interventions.append("base_accel_limit")
        max_dw = self.cfg.max_base_ang_accel * dt
        if abs(wz - cur_wz) > max_dw + 1e-6 and not e_stop:
            wz = cur_wz + math.copysign(max_dw, wz - cur_wz)
            if "base_accel_limit" not in interventions:
                interventions.append("base_accel_limit")

        # Layer 9 & 10: V14 Imperial 6-Axis STS3250 Limits, Torque/Temp Guard & Auto-Park
        max_step_deg = self.cfg.v14_max_joint_vel_dps * dt
        if (
            sts3250_max_load_pct >= self.cfg.sts3250_max_load_pct
            or sts3250_max_temp_c >= self.cfg.sts3250_max_temp_c
            or not mounted
        ):
            auto_park = True
            interventions.append("v14_sts3250_auto_park")
            # Move gently toward V14 park pose [0, 0, 25, 5, 0, 90]
            target_joints = []
            for i in range(6):
                diff = V14_PARK_POSE_DEG[i] - cur_j[i]
                step = max(-max_step_deg, min(max_step_deg, diff))
                target_joints.append(cur_j[i] + step)
        else:
            target_joints = []
            clamped_any = False
            for i in range(6):
                d_step = max(-max_step_deg, min(max_step_deg, deltas[i]))
                if abs(d_step - deltas[i]) > 1e-4:
                    clamped_any = True
                lo, hi = self.cfg.v14_joint_limits_deg[i]
                nxt = cur_j[i] + d_step
                if nxt < lo or nxt > hi:
                    nxt = max(lo, min(hi, nxt))
                    clamped_any = True
                target_joints.append(nxt)
            if clamped_any:
                interventions.append("v14_joint_envelope_clamp")

        elapsed = (time.perf_counter() - t0) * 1000.0
        status = "e_stop" if e_stop else ("shielded" if interventions else "approved")
        reason = (
            f"Toto safety guard intervened ({', '.join(interventions)})."
            if interventions
            else "Toto base + V14 STS3250 command approved."
        )
        return self._record(
            TotoSafetyDecision(
                status=status,
                base_cmd=[round(vx, 4), round(wz, 4)],
                v14_joint_cmd_deg=[round(j, 2) for j in target_joints],
                interventions=interventions,
                min_tof_m=round(tof["front_min"], 3),
                cliff_detected=cliff,
                auto_park_requested=auto_park,
                guard_latency_ms=round(elapsed, 4),
                reason=reason,
            )
        )

    def _record(self, dec: TotoSafetyDecision) -> TotoSafetyDecision:
        self.total_checks += 1
        self.total_guard_ms += dec.guard_latency_ms
        if dec.status == "approved":
            self.approved_count += 1
        elif dec.status == "e_stop":
            self.e_stop_count += 1
        else:
            self.shielded_count += 1

        if dec.interventions:
            alert = {
                "status": dec.status,
                "interventions": dec.interventions,
                "min_tof_m": dec.min_tof_m,
                "cliff": dec.cliff_detected,
                "guard_latency_ms": dec.guard_latency_ms,
            }
            self.recent_alerts.append(alert)
            if len(self.recent_alerts) > 25:
                self.recent_alerts = self.recent_alerts[-25:]
            if self.bus is not None:
                self.bus.publish("/toto/safety/events", alert, msg_type="toto_msgs/SafetyAlert")
        return dec
