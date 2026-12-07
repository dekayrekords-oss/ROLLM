"""Toto Robot Integration Package for ROLLM (Jetson Orin :8448 + V14 Imperial Neck + VL53L5CX 8x8 ToF + SPRacingF3 IMU)."""

from rollm.toto.config import (
    QWEN_EDGE_PROFILES,
    TotoHardwareConfig,
    V14_PARK_POSE_DEG,
    V14_PRESETS_DEG,
    recommend_system2_profile,
)
from rollm.toto.orin_bridge import TotoOrinRuntime, create_toto_app
from rollm.toto.shadow_arbiter import DivergenceReport, FallbackReason, NeuralMode, TotoShadowArbiter
from rollm.toto.system2_backend import System2BackendClient
from rollm.toto.toto_motion_model import (
    TOTO_ACTION_DIM,
    TOTO_FEATURE_DIM,
    TotoMotionModel,
    distill_toto_motion_model,
    extract_toto_motion_features,
)
from rollm.toto.toto_safety_guard import TotoSafetyDecision, TotoSafetyGuard

__all__ = [
    "DivergenceReport",
    "FallbackReason",
    "NeuralMode",
    "QWEN_EDGE_PROFILES",
    "System2BackendClient",
    "TOTO_ACTION_DIM",
    "TOTO_FEATURE_DIM",
    "TotoHardwareConfig",
    "TotoMotionModel",
    "TotoOrinRuntime",
    "TotoSafetyDecision",
    "TotoSafetyGuard",
    "TotoShadowArbiter",
    "V14_PARK_POSE_DEG",
    "V14_PRESETS_DEG",
    "create_toto_app",
    "distill_toto_motion_model",
    "extract_toto_motion_features",
    "recommend_system2_profile",
]
