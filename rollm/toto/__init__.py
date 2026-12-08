"""Toto Robot Integration Package for ROLLM (Jetson Orin Nano 8GB + V14 STS3250 + VL53L5CX 8x8 ToF + SPRacingF3 IMU)."""

from rollm.toto.config import (
    QWEN_EDGE_PROFILES,
    TotoHardwareConfig,
    V14_PARK_POSE_DEG,
    V14_PRESETS_DEG,
    recommend_system2_profile,
)
from rollm.toto.hardware_drivers import (
    STS3250SerialDriver,
    TotoHardwareBus,
    TotoROS2Driver,
    UpstreamTotoProxy,
    build_sts3250_sync_write_packet,
    deg_to_sts_ticks,
    sts3250_checksum,
    sts_ticks_to_deg,
)
from rollm.toto.orin_bridge import TotoOrinRuntime, create_toto_app
from rollm.toto.rosbag_distiller import (
    ShadowLogRecorder,
    collect_real_samples_from_path,
    distill_toto_from_real_data,
    load_lerobot_puppets,
    load_rosbag2_sqlite,
    load_shadow_jsonl,
)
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
    "STS3250SerialDriver",
    "ShadowLogRecorder",
    "System2BackendClient",
    "TOTO_ACTION_DIM",
    "TOTO_FEATURE_DIM",
    "TotoHardwareBus",
    "TotoHardwareConfig",
    "TotoMotionModel",
    "TotoOrinRuntime",
    "TotoROS2Driver",
    "TotoSafetyDecision",
    "TotoSafetyGuard",
    "TotoShadowArbiter",
    "UpstreamTotoProxy",
    "V14_PARK_POSE_DEG",
    "V14_PRESETS_DEG",
    "build_sts3250_sync_write_packet",
    "collect_real_samples_from_path",
    "create_toto_app",
    "deg_to_sts_ticks",
    "distill_toto_from_real_data",
    "distill_toto_motion_model",
    "extract_toto_motion_features",
    "load_lerobot_puppets",
    "load_rosbag2_sqlite",
    "load_shadow_jsonl",
    "recommend_system2_profile",
    "sts3250_checksum",
    "sts_ticks_to_deg",
]
