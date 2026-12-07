"""LEGACY / SHADOW / NEURAL Rollout Arbiter matching Toto's NeuralBehaviorController.kt."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
import math
import time
from typing import Any, Dict, List, Optional, Sequence

from rollm.toto.config import TotoHardwareConfig
from rollm.toto.toto_motion_model import (
    TotoMotionModel,
    compute_toto_legacy_reference,
    extract_toto_motion_features,
)
from rollm.toto.toto_safety_guard import TotoSafetyGuard


class NeuralMode(str, Enum):
    LEGACY = "LEGACY"
    SHADOW = "SHADOW"
    NEURAL = "NEURAL"


class FallbackReason(str, Enum):
    NONE = "NONE"
    NON_FINITE_OUTPUT = "NON_FINITE_OUTPUT"
    EXCEPTION = "EXCEPTION"
    DEADLINE = "DEADLINE"
    THERMAL_SUSPENDED = "THERMAL_SUSPENDED"


@dataclass
class DivergenceReport:
    samples: int
    mean_divergence: float
    max_divergence: float
    recent_divergence: float
    p95_step_ms: float
    deadline_misses: int
    ready_for_neural_promotion: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class TotoShadowArbiter:
    """Safe rollout arbiter matching Toto's `NeuralBehaviorController` contract.

    - LEGACY: deterministic ROS 2/V14 reference drives actuators; neural model idle.
    - SHADOW (default): both run every tick; legacy drives actuators while neural
      divergence & latency are logged until proven ready for NEURAL promotion.
    - NEURAL: `TotoMotionModel` drives actuators behind `TotoSafetyGuard`; legacy
      remains warm as an automatic sticky fallback on NaN, exception, or consecutive
      deadline misses (and non-sticky suspension during thermal SURVIVAL tier).
    """

    def __init__(
        self,
        motion_model: TotoMotionModel,
        safety_guard: TotoSafetyGuard,
        cfg: Optional[TotoHardwareConfig] = None,
        initial_mode: NeuralMode = NeuralMode.SHADOW,
    ) -> None:
        self.model = motion_model
        self.guard = safety_guard
        self.cfg = cfg or TotoHardwareConfig()
        self.mode: NeuralMode = initial_mode
        self.fallback: FallbackReason = FallbackReason.NONE
        self.thermal_survival: bool = False

        self.steps: int = 0
        self.deadline_misses: int = 0
        self._consecutive_misses: int = 0
        self._divergences: List[float] = []
        self._step_latencies_ms: List[float] = []

    def set_mode(self, mode: NeuralMode, clear_sticky_fallback: bool = True) -> None:
        self.mode = mode
        if clear_sticky_fallback:
            self.fallback = FallbackReason.NONE
            self._consecutive_misses = 0

    def set_thermal_survival(self, active: bool) -> None:
        """Non-sticky thermal suspension matching NeuralBehaviorController's SURVIVAL tier."""
        self.thermal_survival = active
        if active:
            self.fallback = FallbackReason.THERMAL_SUSPENDED
        elif self.fallback == FallbackReason.THERMAL_SUSPENDED:
            self.fallback = FallbackReason.NONE

    def divergence_report(self) -> DivergenceReport:
        n = len(self._divergences)
        mean_d = sum(self._divergences) / max(n, 1)
        max_d = max(self._divergences) if n else 0.0
        recent_slice = self._divergences[-20:]
        recent_d = sum(recent_slice) / max(len(recent_slice), 1)
        sorted_lat = sorted(self._step_latencies_ms)
        p95 = sorted_lat[int(0.95 * (len(sorted_lat) - 1))] if sorted_lat else 0.0
        ready = (
            n >= 10
            and mean_d < 0.25
            and p95 < self.cfg.max_decision_latency_ms
            and self.fallback == FallbackReason.NONE
        )
        return DivergenceReport(
            samples=n,
            mean_divergence=round(mean_d, 4),
            max_divergence=round(max_d, 4),
            recent_divergence=round(recent_d, 4),
            p95_step_ms=round(p95, 4),
            deadline_misses=self.deadline_misses,
            ready_for_neural_promotion=ready,
        )

    def step(
        self,
        tof_8x8: Sequence[Sequence[float]],
        imu_tilt_deg: float,
        imu_yaw_rate: float,
        imu_accel_g: float,
        goal_dist_m: float,
        goal_bearing_rad: float,
        cur_base: Sequence[float],
        face_err_x: float,
        face_err_y: float,
        face_visible: bool,
        cur_v14_deg: Sequence[float],
        target_v14_deg: Sequence[float],
        sts3250_max_load_pct: float = 33.0,
        sts3250_max_temp_c: float = 38.0,
        tethered: bool = False,
        base_ready: bool = True,
        lease_active: bool = True,
        screen_guard_brake: bool = False,
        motion_blockers: Optional[List[str]] = None,
        mounted: bool = True,
        simulated_latency_override_ms: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Execute one arbitrated Toto motor tick through LEGACY/SHADOW/NEURAL + TotoSafetyGuard."""
        self.steps += 1

        # Always keep legacy reference warm
        legacy_base, legacy_v14 = compute_toto_legacy_reference(
            tof_8x8=tof_8x8,
            goal_dist_m=goal_dist_m,
            goal_bearing_rad=goal_bearing_rad,
            face_err_x=face_err_x,
            face_err_y=face_err_y,
            face_visible=face_visible,
            cur_v14_deg=cur_v14_deg,
            target_v14_deg=target_v14_deg,
            tethered=tethered,
            cfg=self.cfg,
        )

        neural_base: Optional[List[float]] = None
        neural_v14: Optional[List[float]] = None
        neural_ms = 0.0
        divergence = 0.0
        active_source = "legacy"

        should_run_neural = (
            self.mode in (NeuralMode.SHADOW, NeuralMode.NEURAL)
            and not self.thermal_survival
            and self.fallback == FallbackReason.NONE
        )

        if should_run_neural:
            try:
                feats = extract_toto_motion_features(
                    tof_8x8=tof_8x8,
                    imu_tilt_deg=imu_tilt_deg,
                    imu_yaw_rate=imu_yaw_rate,
                    goal_dist_m=goal_dist_m,
                    goal_bearing_rad=goal_bearing_rad,
                    cur_vx=float(cur_base[0]),
                    cur_wz=float(cur_base[1]),
                    face_err_x=face_err_x,
                    face_err_y=face_err_y,
                    face_visible=face_visible,
                    cur_v14_deg=cur_v14_deg,
                    target_v14_deg=target_v14_deg,
                    tethered=tethered,
                    mounted=mounted,
                    cfg=self.cfg,
                )
                out = self.model.infer_toto_instant(feats, cfg=self.cfg)
                neural_base = out["base_cmd"]
                neural_v14 = out["v14_delta_deg"]
                neural_ms = (
                    simulated_latency_override_ms
                    if simulated_latency_override_ms is not None
                    else out["latency_ms"]
                )

                # Non-finite sticky fallback
                if not all(math.isfinite(v) for v in neural_base + neural_v14):
                    self.fallback = FallbackReason.NON_FINITE_OUTPUT
                else:
                    # Deadline miss tracking
                    self._step_latencies_ms.append(neural_ms)
                    if len(self._step_latencies_ms) > 200:
                        self._step_latencies_ms = self._step_latencies_ms[-200:]
                    if neural_ms > self.cfg.max_decision_latency_ms:
                        self.deadline_misses += 1
                        self._consecutive_misses += 1
                        if self._consecutive_misses >= self.cfg.max_consecutive_deadline_misses:
                            self.fallback = FallbackReason.DEADLINE
                    else:
                        self._consecutive_misses = 0

                    # Compute normalized divergence vs legacy controller
                    dvx = (neural_base[0] - legacy_base[0]) / max(self.cfg.max_base_vx_mps, 1e-3)
                    dwz = (neural_base[1] - legacy_base[1]) / max(self.cfg.max_base_wz_rps, 1e-3)
                    max_step = max(self.cfg.v14_max_joint_vel_dps * self.cfg.control_dt, 1e-3)
                    dj = sum(abs(a - b) / max_step for a, b in zip(neural_v14, legacy_v14)) / 6.0
                    divergence = 0.5 * math.hypot(dvx, dwz) + 0.5 * dj
                    self._divergences.append(divergence)
                    if len(self._divergences) > 200:
                        self._divergences = self._divergences[-200:]
            except Exception:
                self.fallback = FallbackReason.EXCEPTION

        # Decide which command reaches TotoSafetyGuard
        if (
            self.mode == NeuralMode.NEURAL
            and self.fallback == FallbackReason.NONE
            and not self.thermal_survival
            and neural_base is not None
            and neural_v14 is not None
        ):
            chosen_base, chosen_v14 = neural_base, neural_v14
            active_source = "neural"
        else:
            chosen_base, chosen_v14 = legacy_base, legacy_v14
            active_source = "legacy_fallback" if self.fallback != FallbackReason.NONE else "legacy"

        # ALWAYS pass through deterministic 10-layer TotoSafetyGuard
        decision = self.guard.filter_action(
            proposed_base=chosen_base,
            proposed_v14_delta_deg=chosen_v14,
            current_base=cur_base,
            current_v14_deg=cur_v14_deg,
            tof_8x8=tof_8x8,
            imu_tilt_deg=imu_tilt_deg,
            imu_accel_g=imu_accel_g,
            sts3250_max_load_pct=sts3250_max_load_pct,
            sts3250_max_temp_c=sts3250_max_temp_c,
            tethered=tethered,
            base_ready=base_ready,
            lease_active=lease_active,
            screen_guard_brake=screen_guard_brake,
            motion_blockers=motion_blockers,
            mounted=mounted,
            decision_latency_ms=neural_ms if active_source == "neural" else 0.0,
        )

        return {
            "mode": self.mode.value,
            "active_source": active_source,
            "fallback": self.fallback.value,
            "neural_latency_ms": round(neural_ms, 4),
            "divergence": round(divergence, 4),
            "safety": decision.to_dict(),
        }
