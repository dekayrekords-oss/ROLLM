"""Configuration dataclasses for ROLLM."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List
import json
import torch


INTENT_LABELS: List[str] = [
    "chat_qa",
    "robot_command",
    "vision_inspect",
    "code_heal",
    "skill_evolve",
    "weight_improve",
    "ros_inspect",
]


def default_device() -> str:
    """Automatically select NVIDIA CUDA GPU if available, else MPS or CPU."""
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@dataclass
class ModelConfig:
    """Dual-System ROLLM VLA architecture hyperparameters."""

    vocab_size: int = 1024
    max_seq_len: int = 256
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    n_kv_heads: int = 2
    ffn_mult: float = 2.5
    dropout: float = 0.05
    # Intermediate layer whose representations condition System 1 (GR00T pattern)
    system2_cond_layer: int = 2
    # Vision encoder (RGB 32x32 -> 4x4 = 16 visual tokens)
    image_size: int = 32
    vision_channels: int = 3
    vision_patch_size: int = 8
    # Embodiment state & System 1 continuous action head
    state_dim: int = 8  # [x, y, theta, vx, vy, gripper, target_x, target_y]
    action_dim: int = 4  # [dx, dy, dtheta, gripper_cmd]
    action_horizon: int = 6
    action_hidden_dim: int = 128
    flow_steps: int = 8
    # LoRA continual adaptation
    lora_rank: int = 8
    lora_alpha: float = 16.0
    lora_dropout: float = 0.05
    # Intent routing classes
    num_intents: int = len(INTENT_LABELS)


@dataclass
class TrainingConfig:
    """Continual EWC-LoRA + Reward-Weighted + Flow-Matching training config."""

    pretrain_steps: int = 80
    continual_steps: int = 25
    batch_size: int = 12
    learning_rate: float = 3e-3
    lora_learning_rate: float = 5e-3
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    ewc_lambda: float = 40.0
    preference_beta: float = 0.25
    replay_ratio: float = 0.5
    mimic_augmentations: int = 4
    world_model_surprise_threshold: float = 0.35
    canary_max_regression: float = 0.08
    auto_improve_experience_threshold: int = 6


@dataclass
class SelfHealConfig:
    """Sandbox safety & NVIDIA Eureka-inspired self-healing code config."""

    max_patch_attempts: int = 4
    eureka_generations: int = 3
    eureka_candidates_per_gen: int = 4
    sandbox_timeout_sec: float = 25.0
    allowed_modify_subdirs: List[str] = field(
        default_factory=lambda: ["rollm/skills", "rollm"]
    )


@dataclass
class SimConfig:
    """Interactive robotics simulator & NITROS bus config."""

    world_size: float = 10.0
    dt: float = 0.25
    max_linear_vel: float = 1.6
    max_angular_vel: float = 1.8
    grasp_radius: float = 0.75
    collision_radius: float = 0.55
    camera_size: int = 32


@dataclass
class SafetyGuardConfig:
    """Spinal-reflex & Control Barrier Function (CBF) real-time movement safety guard."""

    min_obstacle_margin_m: float = 0.22
    e_stop_margin_m: float = 0.06
    cbf_gamma: float = 2.6
    geofence_margin_m: float = 0.45
    max_linear_accel: float = 5.5
    max_angular_accel: float = 7.0
    max_world_model_collision_prob: float = 0.75
    max_world_model_surprise: float = 0.55
    max_decision_latency_ms: float = 40.0
    lookahead_steps: int = 3


@dataclass
class BrainConfig:
    """Tri-tier human-brain cognitive timing (Prefrontal S2 + Cerebellar S1 + Spinal Guard)."""

    prefrontal_replan_interval: int = 6
    fast_flow_steps: int = 3
    min_vla_authority: float = 0.30
    max_vla_authority: float = 0.90


@dataclass
class ROLLMConfig:
    """Top-level configuration container for ROLLM."""

    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    self_heal: SelfHealConfig = field(default_factory=SelfHealConfig)
    sim: SimConfig = field(default_factory=SimConfig)
    safety: SafetyGuardConfig = field(default_factory=SafetyGuardConfig)
    brain: BrainConfig = field(default_factory=BrainConfig)
    state_dir: str = ".rollm_state"
    device: str = field(default_factory=default_device)
    seed: int = 42

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ROLLMConfig":
        return cls(
            model=ModelConfig(**data.get("model", {})),
            training=TrainingConfig(**data.get("training", {})),
            self_heal=SelfHealConfig(**data.get("self_heal", {})),
            sim=SimConfig(**data.get("sim", {})),
            safety=SafetyGuardConfig(**data.get("safety", {})),
            brain=BrainConfig(**data.get("brain", {})),
            state_dir=data.get("state_dir", ".rollm_state"),
            device=data.get("device", default_device()),
            seed=data.get("seed", 42),
        )
