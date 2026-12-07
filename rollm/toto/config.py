"""Hardware specs, V14 Imperial joint envelopes, and Jetson Orin / Qwen4 edge profiles for Toto."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple


# V14 Imperial Streamlined 6-Axis Neck (STS3250 serial bus servos)
# Joint order: [j0_yaw, j1_shoulder, j2_elbow, j3_wrist_pitch, j4_head_tilt, j5_head_roll]
V14_PARK_POSE_DEG: List[float] = [0.0, 0.0, 25.0, 5.0, 0.0, 90.0]

V14_PRESETS_DEG: Dict[str, List[float]] = {
    "park": [0.0, 0.0, 25.0, 5.0, 0.0, 90.0],
    "live_neutral": [0.0, -15.0, 18.0, 0.0, -10.0, 0.0],
    "curious": [12.0, -22.0, 10.0, 8.0, -18.0, 14.0],
    "look_up": [0.0, -25.0, 12.0, 5.0, -35.0, 0.0],
    "look_down": [0.0, -5.0, 22.0, 5.0, 3.0, 0.0],
    "landscape": [0.0, -15.0, 18.0, 0.0, -10.0, 90.0],
}


# Edge System 2 LLM hardware profiles (Dec 2026 Qwen4 / Qwen3.5 / Cosmos-Reason2 specs)
QWEN_EDGE_PROFILES: Dict[str, Dict[str, Any]] = {
    "agx_orin_64gb_qwen4": {
        "hardware": "NVIDIA Jetson AGX Orin 64GB / AGX Thor",
        "min_ram_gb": 48,
        "model_id": "Qwen/Qwen4-35B-A3B",
        "gguf_repo": "ggml-org/Qwen4-35B-A3B-GGUF",
        "quant": "Q4_K_M",
        "total_params_b": 56.0,  # ~35B MoE + ~20.5B per-layer N-gram embeddings
        "active_params_b": 3.8,
        "est_vram_gb": 26.0,
        "reasoning_effort": "off",  # Use "off" or "low" for real-time speech; "high" when docked
        "multimodal": True,
        "notes": (
            "Fits comfortably in AGX Orin 64GB unified memory (~3.8B active params/token). "
            "Requires llama.cpp >= b12969 or vLLM. Zero impact on Toto's <0.5ms Movement-Only ROS 2 loop."
        ),
    },
    "orin_nx_16gb_qwen35": {
        "hardware": "NVIDIA Jetson Orin NX 16GB",
        "min_ram_gb": 16,
        "model_id": "Qwen/Qwen3.5-9B",
        "quant": "W4A16 / Q4_K_M",
        "total_params_b": 9.0,
        "active_params_b": 9.0,
        "est_vram_gb": 6.5,
        "reasoning_effort": "low",
        "multimodal": True,
        "notes": (
            "Recommended for Orin NX 16GB: Qwen4-35B-A3B (~26 GB quantized) would OOM on 16GB, "
            "whereas Qwen3.5-9B W4A16 leaves ~9GB headroom for Kinect, VL53L5CX, ROS 2, and ROLLM Motion."
        ),
    },
    "orin_nano_8gb_qwen35": {
        "hardware": "NVIDIA Jetson Orin Nano 8GB / Super",
        "min_ram_gb": 8,
        "model_id": "Qwen/Qwen3.5-4B",
        "quant": "W4A16 / Q4_K_M",
        "total_params_b": 4.0,
        "active_params_b": 4.0,
        "est_vram_gb": 3.2,
        "reasoning_effort": "off",
        "multimodal": True,
        "notes": (
            "Recommended for Orin Nano 8GB (or NVIDIA Cosmos-Reason2-2B). "
            "Leaves unified RAM free for CUDA perception + sub-ms TotoMotionModel."
        ),
    },
    "iphone_offline_qwen35": {
        "hardware": "Mounted MagSafe iPhone (OnDeviceLlama.swift)",
        "min_ram_gb": 6,
        "model_id": "Qwen/Qwen3.5-0.8B",
        "quant": "Q4_K_M",
        "total_params_b": 0.8,
        "active_params_b": 0.8,
        "est_vram_gb": 1.2,
        "reasoning_effort": "off",
        "multimodal": True,
        "notes": (
            "Drop-in upgrade over Qwen3-0.6B on iOS (native multimodal hybrid GDN+MoE, ~2-3GB RAM)."
        ),
    },
}


def recommend_system2_profile(ram_gb: int, is_mobile: bool = False) -> Dict[str, Any]:
    """Select the fastest non-OOM Qwen4/Qwen3.5 System 2 profile for Toto's exact board."""
    if is_mobile or ram_gb < 8:
        key = "iphone_offline_qwen35"
    elif ram_gb >= 48:
        key = "agx_orin_64gb_qwen4"
    elif ram_gb >= 16:
        key = "orin_nx_16gb_qwen35"
    else:
        key = "orin_nano_8gb_qwen35"
    out = dict(QWEN_EDGE_PROFILES[key])
    out["profile_key"] = key
    return out


@dataclass
class TotoHardwareConfig:
    """Physical limits and safety envelopes for Toto (Orin + Base + V14 Imperial STS3250 Neck)."""

    orin_port: int = 8448
    control_dt: float = 0.05  # 20-100 Hz control tick (20 Hz default bridge tick)

    # Mobile base physical envelope
    max_base_vx_mps: float = 0.65
    max_base_wz_rps: float = 1.20
    max_base_lin_accel: float = 1.80
    max_base_ang_accel: float = 3.20

    # VL53L5CX 8x8 ToF obstacle CBF & cliff guard (meters)
    tof_min_obstacle_m: float = 0.35
    tof_e_stop_m: float = 0.18
    tof_cbf_gamma: float = 2.0
    tof_cliff_drop_m: float = 0.65  # bottom-row ToF reading beyond this = ledge/stairs!

    # SPRacingF3 IMU tip / impact limits
    imu_max_tilt_deg: float = 18.0
    imu_max_impact_g: float = 2.4

    # V14 Imperial 6-axis STS3250 neck joint bounds (degrees)
    # Verified 0-collision envelope: full -165°..+5° tilt sweep, roll 0°..90°
    v14_joint_limits_deg: List[Tuple[float, float]] = field(
        default_factory=lambda: [
            (-90.0, 90.0),    # j0: monolithic yaw turret
            (-60.0, 25.0),    # j1: shoulder (~33% STS3250 stall @ 849g)
            (-15.0, 65.0),    # j2: elbow
            (-45.0, 45.0),    # j3: wrist pitch
            (-165.0, 5.0),    # j4: V14 verified tilt sweep (-165°..+5°)
            (-10.0, 100.0),   # j5: head roll pod (0° portrait .. 90° landscape)
        ]
    )
    v14_max_joint_vel_dps: float = 55.0   # deg/sec (protects 849g MagSafe head)
    v14_max_joint_accel_dps2: float = 140.0
    sts3250_max_load_pct: float = 65.0    # STS3250 torque safety ceiling
    sts3250_max_temp_c: float = 62.0

    # Real-time watchdog & shadow-mode thresholds (matching NeuralBehaviorController.kt)
    max_decision_latency_ms: float = 15.0
    max_consecutive_deadline_misses: int = 3
    default_lease_ms: int = 500
    orin_ram_gb: int = 16
