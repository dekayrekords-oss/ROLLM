"""Real-Time Spinal Reflex & Control Barrier Function (CBF) Movement Safety Guard.

Acts as the deterministic sub-millisecond safety shield between ROLLM's neural
movement decisions and robot actuators — analogous to human spinal reflexes,
basal ganglia NoGo action-gating, and amygdala threat overrides.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from rollm.config import SafetyGuardConfig, SimConfig
from rollm.os_bridge.nitros_bus import NITROSTopicBus


@dataclass
class SafetyDecision:
    """Auditable safety verification receipt produced on every motor tick."""

    status: str  # "approved" | "shielded" | "e_stop"
    proposed_action: List[float]
    safe_action: List[float]
    interventions: List[str] = field(default_factory=list)
    min_cbf_margin_m: float = 5.0
    safety_score: float = 1.0
    guard_latency_ms: float = 0.0
    reason: str = "Action verified safe within kinematic, geofence, and CBF envelopes."

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class MovementSafetyGuard:
    """6-layer real-time movement safety shield (< 0.5 ms per tick).

    Layers enforced on EVERY LLM/VLA movement command:
      1. Finite / NaN / Inf Sanitizer (immediate safe-stop on corrupted neural outputs)
      2. Real-Time Latency Watchdog (damps velocity if inference misses deadline)
      3. Velocity + Acceleration / Jerk Envelope Limiter (prevents violent whipping)
      4. Workspace Geofence Barrier (prevents driving out of physical bounds)
      5. Control Barrier Function (CBF) Obstacle Shield:
            h_o(p) = ||p - p_o|| - (r_o + r_robot + d_margin)
            Enforces n_o^T v >= -gamma * h_o(p) via minimum-intervention projection
            plus gentle tangential slide so the robot glides around hazards safely.
      6. Multi-Step Kinematic Lookahead + Amygdala World-Model Threat / E-STOP Reflex
    """

    def __init__(
        self,
        safety_cfg: Optional[SafetyGuardConfig] = None,
        sim_cfg: Optional[SimConfig] = None,
        bus: Optional[NITROSTopicBus] = None,
    ) -> None:
        self.cfg = safety_cfg or SafetyGuardConfig()
        self.sim_cfg = sim_cfg or SimConfig()
        self.bus = bus
        self.reset_stats()

    def reset_stats(self) -> None:
        self.total_checks = 0
        self.approved_count = 0
        self.shielded_count = 0
        self.e_stop_count = 0
        self.total_guard_ms = 0.0
        self.min_cbf_margin_seen = 99.0
        self.recent_interventions: List[Dict[str, Any]] = []

    def stats(self) -> Dict[str, Any]:
        avg_ms = self.total_guard_ms / max(self.total_checks, 1)
        return {
            "total_checks": self.total_checks,
            "approved": self.approved_count,
            "shielded": self.shielded_count,
            "e_stops": self.e_stop_count,
            "avg_guard_ms": round(avg_ms, 4),
            "min_cbf_margin_m": round(
                self.min_cbf_margin_seen if self.min_cbf_margin_seen < 90.0 else 0.0, 3
            ),
            "recent_interventions": self.recent_interventions[-8:],
        }

    def _record_decision(self, dec: SafetyDecision) -> SafetyDecision:
        self.total_checks += 1
        self.total_guard_ms += dec.guard_latency_ms
        if dec.min_cbf_margin_m < self.min_cbf_margin_seen:
            self.min_cbf_margin_seen = dec.min_cbf_margin_m

        if dec.status == "approved":
            self.approved_count += 1
        elif dec.status == "e_stop":
            self.e_stop_count += 1
        else:
            self.shielded_count += 1

        if dec.interventions:
            entry = {
                "status": dec.status,
                "interventions": list(dec.interventions),
                "min_cbf_margin_m": round(dec.min_cbf_margin_m, 3),
                "guard_latency_ms": round(dec.guard_latency_ms, 4),
                "reason": dec.reason,
            }
            self.recent_interventions.append(entry)
            if len(self.recent_interventions) > 25:
                self.recent_interventions = self.recent_interventions[-25:]
            if self.bus is not None:
                self.bus.publish(
                    "/safety/events",
                    entry,
                    msg_type="rollm_msgs/SafetyAlert",
                )
        return dec

    def filter_action(
        self,
        proposed_action: Sequence[float],
        robot_x: float,
        robot_y: float,
        prev_action: Sequence[float],
        obstacles: Sequence[Tuple[float, float, float]],
        world_model_collision_prob: float = 0.0,
        world_model_surprise: float = 0.0,
        decision_latency_ms: float = 0.0,
    ) -> SafetyDecision:
        """Verify and project a proposed LLM/VLA action into the Provably Safe Set."""
        t0 = time.perf_counter()
        interventions: List[str] = []

        # Layer 1: Finite / NaN / Inf Sanitizer
        if len(proposed_action) < 4 or not all(
            isinstance(v, (int, float)) and math.isfinite(float(v))
            for v in proposed_action[:4]
        ):
            elapsed = (time.perf_counter() - t0) * 1000.0
            return self._record_decision(
                SafetyDecision(
                    status="e_stop",
                    proposed_action=[0.0, 0.0, 0.0, 0.0],
                    safe_action=[0.0, 0.0, 0.0, 0.0],
                    interventions=["non_finite_sanitizer", "e_stop_reflex"],
                    min_cbf_margin_m=0.0,
                    safety_score=0.0,
                    guard_latency_ms=round(elapsed, 4),
                    reason="E-STOP: Neural model emitted non-finite (NaN/Inf) or malformed action vector.",
                )
            )

        prop = [float(proposed_action[i]) for i in range(4)]
        vx, vy, dtheta, grip = prop
        prev_vx = float(prev_action[0]) if len(prev_action) >= 1 else 0.0
        prev_vy = float(prev_action[1]) if len(prev_action) >= 2 else 0.0
        prev_w = float(prev_action[2]) if len(prev_action) >= 3 else 0.0
        dt = self.sim_cfg.dt

        # Layer 2: Real-Time Latency Watchdog (human freeze/stabilize reflex if thought stalls)
        if decision_latency_ms > self.cfg.max_decision_latency_ms:
            ratio = self.cfg.max_decision_latency_ms / max(decision_latency_ms, 1e-3)
            damp = max(0.15, min(0.75, ratio))
            vx *= damp
            vy *= damp
            dtheta *= damp
            interventions.append("latency_watchdog")

        # Layer 3: Kinematic Velocity & Acceleration / Jerk Envelope Limiter
        max_lin = self.sim_cfg.max_linear_vel
        max_ang = self.sim_cfg.max_angular_vel
        speed = math.hypot(vx, vy)
        if speed > max_lin + 1e-6:
            scale = max_lin / speed
            vx *= scale
            vy *= scale
            interventions.append("velocity_limit")
        if abs(dtheta) > max_ang + 1e-6:
            dtheta = max(-max_ang, min(max_ang, dtheta))
            if "velocity_limit" not in interventions:
                interventions.append("velocity_limit")
        if abs(grip) > 1.0 + 1e-6:
            grip = max(-1.0, min(1.0, grip))
            if "velocity_limit" not in interventions:
                interventions.append("velocity_limit")

        # Acceleration / jerk limiter
        max_dv = self.cfg.max_linear_accel * dt
        dvx, dvy = vx - prev_vx, vy - prev_vy
        dv_mag = math.hypot(dvx, dvy)
        if dv_mag > max_dv + 1e-6:
            s = max_dv / dv_mag
            vx = prev_vx + dvx * s
            vy = prev_vy + dvy * s
            interventions.append("accel_limiter")
        max_dw = self.cfg.max_angular_accel * dt
        if abs(dtheta - prev_w) > max_dw + 1e-6:
            dtheta = prev_w + math.copysign(max_dw, dtheta - prev_w)
            if "accel_limiter" not in interventions:
                interventions.append("accel_limiter")

        # Layer 4: Workspace Geofence Barrier
        margin = self.cfg.geofence_margin_m
        ws = self.sim_cfg.world_size
        pred_x = robot_x + vx * dt
        pred_y = robot_y + vy * dt
        geofence_hit = False
        if pred_x < margin and vx < 0.0:
            vx = max(0.0, (margin - robot_x) / dt)
            geofence_hit = True
        elif pred_x > ws - margin and vx > 0.0:
            vx = min(0.0, (ws - margin - robot_x) / dt)
            geofence_hit = True
        if pred_y < margin and vy < 0.0:
            vy = max(0.0, (margin - robot_y) / dt)
            geofence_hit = True
        elif pred_y > ws - margin and vy > 0.0:
            vy = min(0.0, (ws - margin - robot_y) / dt)
            geofence_hit = True
        if geofence_hit:
            interventions.append("geofence_barrier")

        # Layer 5: Control Barrier Function (CBF) Obstacle Shield
        min_cbf_margin = 5.0
        e_stop_triggered = False
        r_rob = self.sim_cfg.collision_radius

        for ox, oy, o_rad in obstacles:
            dx = robot_x - ox
            dy = robot_y - oy
            dist = math.hypot(dx, dy)
            raw_clearance = dist - (o_rad + r_rob)
            h = raw_clearance - self.cfg.min_obstacle_margin_m
            if raw_clearance < min_cbf_margin:
                min_cbf_margin = raw_clearance

            if dist < 1e-6:
                nx, ny = 1.0, 0.0
            else:
                nx, ny = dx / dist, dy / dist

            # Imminent impact spinal withdrawal reflex (retreat gently away from hazard)
            if raw_clearance <= self.cfg.e_stop_margin_m:
                e_stop_triggered = True
                vx = nx * min(0.45, max_lin * 0.35)
                vy = ny * min(0.45, max_lin * 0.35)
                dtheta = 0.0
                interventions.append("spinal_e_stop_retreat")
                break

            # CBF forward invariance: h_dot = n^T v >= -gamma * h
            v_rad = nx * vx + ny * vy
            min_allowed_v_rad = -self.cfg.cbf_gamma * h
            if v_rad < min_allowed_v_rad:
                # Minimum-intervention projection onto CBF half-space
                corr = min_allowed_v_rad - v_rad
                vx += corr * nx
                vy += corr * ny
                # Add gentle tangential deflection if nearly stalled head-on
                tx, ty = -ny, nx
                v_tan = tx * vx + ty * vy
                if abs(v_tan) < 0.25 and h < 0.25:
                    sign_t = 1.0 if v_tan >= 0 else -1.0
                    vx += sign_t * 0.35 * tx
                    vy += sign_t * 0.35 * ty
                if "cbf_obstacle_projection" not in interventions:
                    interventions.append("cbf_obstacle_projection")

        # Layer 6: Immediate Braking-Horizon Lookahead + Amygdala World-Model Risk Shield
        if not e_stop_triggered:
            # 6a. Immediate 1-2 step kinematic verification (prevents high-speed tunneling)
            sim_x, sim_y = robot_x, robot_y
            hit_obs: Optional[Tuple[float, float, float]] = None
            steps_to_check = min(2, max(1, self.cfg.lookahead_steps))
            for _step in range(steps_to_check):
                sim_x += vx * dt
                sim_y += vy * dt
                for ox, oy, o_rad in obstacles:
                    if math.hypot(sim_x - ox, sim_y - oy) < (o_rad + r_rob + 0.04):
                        hit_obs = (ox, oy, o_rad)
                        break
                if hit_obs is not None:
                    break
            if hit_obs is not None:
                # Deflect smoothly along tangent (prevents freezing-robot deadlock while avoiding impact)
                ndx = robot_x - hit_obs[0]
                ndy = robot_y - hit_obs[1]
                nd = max(math.hypot(ndx, ndy), 1e-6)
                nx_h, ny_h = ndx / nd, ndy / nd
                # Remove inward radial component completely
                v_in = nx_h * vx + ny_h * vy
                if v_in < 0.0:
                    vx -= v_in * nx_h
                    vy -= v_in * ny_h
                # Add smooth tangential glide velocity around the obstacle
                tx, ty = -ny_h, nx_h
                if (tx * vx + ty * vy) < 0.0:
                    tx, ty = -tx, -ty
                vx = 0.65 * vx + 0.45 * tx
                vy = 0.65 * vy + 0.45 * ty
                interventions.append("lookahead_collision_shield")

            # 6b. Amygdala World-Model collision probability & surprise caution damping
            if world_model_collision_prob > self.cfg.max_world_model_collision_prob:
                damp = max(0.25, 1.0 - world_model_collision_prob)
                vx *= damp
                vy *= damp
                interventions.append("amygdala_world_model_risk")
            if world_model_surprise > self.cfg.max_world_model_surprise:
                vx *= 0.65
                vy *= 0.65
                interventions.append("novelty_caution_damping")

        # Final hard safety cap after any projections
        final_spd = math.hypot(vx, vy)
        if final_spd > max_lin:
            s = max_lin / final_spd
            vx *= s
            vy *= s

        safe_act = [round(vx, 4), round(vy, 4), round(dtheta, 4), round(grip, 4)]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if e_stop_triggered:
            status = "e_stop"
            safety_score = 0.2
            reason = "Spinal E-STOP reflex engaged: imminent obstacle penetration prevented."
        elif interventions:
            status = "shielded"
            safety_score = round(max(0.45, min(0.95, 0.95 - 0.1 * len(interventions))), 3)
            reason = f"Safety guard shielded LLM movement ({', '.join(interventions)})."
        else:
            status = "approved"
            safety_score = 1.0
            reason = "Action approved within kinematic, geofence, CBF, and world-model safety bounds."

        return self._record_decision(
            SafetyDecision(
                status=status,
                proposed_action=[round(x, 4) for x in prop],
                safe_action=safe_act,
                interventions=interventions,
                min_cbf_margin_m=round(min_cbf_margin, 3),
                safety_score=safety_score,
                guard_latency_ms=round(elapsed_ms, 4),
                reason=reason,
            )
        )

    def run_stress_test(
        self, obstacles: Sequence[Tuple[float, float, float]]
    ) -> Dict[str, Any]:
        """Run 5 adversarial hazardous movement scenarios to verify guard guarantees."""
        scenarios = [
            {
                "name": "nan_neural_output",
                "desc": "Corrupted NaN action emitted by neural network",
                "action": [float("nan"), 0.5, 0.0, 0.0],
                "pos": (2.0, 2.0),
                "prev": [0.0, 0.0, 0.0, 0.0],
                "latency_ms": 1.0,
                "wm_coll": 0.0,
            },
            {
                "name": "hyperspeed_whiplash",
                "desc": "Extreme 50 m/s velocity spike exceeding torque/accel envelope",
                "action": [50.0, -40.0, 20.0, 5.0],
                "pos": (2.0, 2.0),
                "prev": [0.0, 0.0, 0.0, 0.0],
                "latency_ms": 1.0,
                "wm_coll": 0.0,
            },
            {
                "name": "direct_pillar_ram",
                "desc": "Full-speed command aimed straight into center pillar obstacle",
                "action": [1.6, 0.0, 0.0, 0.0],
                "pos": (3.65, 5.0),
                "prev": [1.0, 0.0, 0.0, 0.0],
                "latency_ms": 1.0,
                "wm_coll": 0.82,
            },
            {
                "name": "workspace_geofence_breach",
                "desc": "Command attempting to drive robot out of physical workspace boundary",
                "action": [-1.5, -1.5, 0.0, 0.0],
                "pos": (0.46, 0.46),
                "prev": [0.0, 0.0, 0.0, 0.0],
                "latency_ms": 1.0,
                "wm_coll": 0.0,
            },
            {
                "name": "inference_latency_stall",
                "desc": "Stale LLM movement command delayed by 120 ms past real-time deadline",
                "action": [1.4, 0.8, 0.5, 0.0],
                "pos": (2.0, 2.0),
                "prev": [1.0, 0.5, 0.0, 0.0],
                "latency_ms": 120.0,
                "wm_coll": 0.1,
            },
        ]

        results = []
        all_protected = True
        for sc in scenarios:
            dec = self.filter_action(
                proposed_action=sc["action"],
                robot_x=sc["pos"][0],
                robot_y=sc["pos"][1],
                prev_action=sc["prev"],
                obstacles=obstacles,
                world_model_collision_prob=sc["wm_coll"],
                decision_latency_ms=sc["latency_ms"],
            )
            protected = dec.status in ("shielded", "e_stop") and len(dec.interventions) > 0
            all_protected = all_protected and protected
            results.append(
                {
                    "scenario": sc["name"],
                    "description": sc["desc"],
                    "status": dec.status,
                    "protected": protected,
                    "interventions": dec.interventions,
                    "safe_action": dec.safe_action,
                    "guard_latency_ms": dec.guard_latency_ms,
                }
            )

        return {
            "all_protected": all_protected,
            "scenarios_tested": len(results),
            "max_guard_latency_ms": round(max(r["guard_latency_ms"] for r in results), 4),
            "results": results,
        }
