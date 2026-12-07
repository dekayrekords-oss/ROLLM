"""Unified Dual-System ROLLM VLA combining Vision, System 2, System 1, and World Model."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from rollm.config import INTENT_LABELS, ModelConfig
from rollm.model.motion_ros2_model import MotionOnlyROS2Model
from rollm.model.system1_action import System1FlowActionHead
from rollm.model.system2_llm import System2RoboticsLLM
from rollm.model.tokenizer import RoboticsTokenizer
from rollm.model.vision import VisionPatchEncoder
from rollm.model.world_model import LatentWorldModel


class ROLLMVLA(nn.Module):
    """Unified Multi-Timescale Robotics Operating Large Language Model (ROLLM-VLA).

    Architecture (inspired by NVIDIA Isaac GR00T N1.7 + Cosmos 3 + ROS 2 Motion Distillation):
      1. VisionPatchEncoder: Async RGB camera frame -> visual patch tokens + pooled features
      2. System2RoboticsLLM: Deliberative multimodal transformer (RoPE, GQA, SwiGLU, LoRA)
         producing language generation, intent routing, and latent plan representations
      3. System1FlowActionHead: Rectified flow-matching DiT policy for multi-step action chunks
      4. MotionOnlyROS2Model: Dedicated sub-millisecond (~0.2 ms) movement-only neural model
         embedding ROS 2 Nav2/cuMotion/ros2_control logic with zero vision/text bottleneck
      5. LatentWorldModel: Forward state/reward/collision predictor & novelty detector
    """

    def __init__(self, cfg: ModelConfig, tokenizer: RoboticsTokenizer) -> None:
        super().__init__()
        cfg.vocab_size = tokenizer.vocab_size
        self.cfg = cfg
        self.tokenizer = tokenizer

        self.vision = VisionPatchEncoder(
            in_channels=cfg.vision_channels,
            image_size=cfg.image_size,
            patch_size=cfg.vision_patch_size,
            d_model=cfg.d_model,
        )
        self.system2 = System2RoboticsLLM(cfg)
        self.system1 = System1FlowActionHead(cfg)
        self.motion_ros2 = MotionOnlyROS2Model(action_dim=cfg.action_dim)
        self.world_model = LatentWorldModel(cfg)

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def parameter_summary(self) -> Dict[str, Any]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        all_lora = self.system2.lora_modules() + self.motion_ros2.lora_modules()
        lora_params = sum(
            (m.lora_A.numel() + m.lora_B.numel())
            for m in all_lora
            if m.lora_A is not None and m.lora_B is not None
        )
        lora_norm = sum(m.lora_delta_norm() for m in all_lora)
        return {
            "total_params": total,
            "trainable_params": trainable,
            "lora_params": lora_params,
            "lora_delta_norm": round(lora_norm, 6),
            "system2_params": sum(p.numel() for p in self.system2.parameters()),
            "system1_params": sum(p.numel() for p in self.system1.parameters()),
            "motion_ros2_params": sum(p.numel() for p in self.motion_ros2.parameters()),
            "vision_params": sum(p.numel() for p in self.vision.parameters()),
            "world_model_params": sum(p.numel() for p in self.world_model.parameters()),
            "weight_fingerprint": self.weight_fingerprint(),
        }

    def weight_fingerprint(self) -> str:
        """Short deterministic hash of active model weights to prove real weight updates."""
        h = hashlib.sha256()
        with torch.no_grad():
            for name, p in list(self.named_parameters()):
                if (
                    "lora_" in name
                    or "velocity_out" in name
                    or "intent_head" in name
                    or "motion_ros2.action_head" in name
                ):
                    h.update(p.detach().cpu().numpy().tobytes()[:1024])
        return h.hexdigest()[:12]

    def encode_vision(
        self, image: Optional[torch.Tensor], batch_size: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if image is None:
            image = torch.zeros(
                batch_size,
                self.cfg.vision_channels,
                self.cfg.image_size,
                self.cfg.image_size,
                device=self.device,
            )
        else:
            image = image.to(self.device)
            if image.dim() == 3:
                image = image.unsqueeze(0)
        return self.vision(image)

    def forward_multimodal(
        self,
        input_ids: torch.Tensor,
        image: Optional[torch.Tensor] = None,
        robot_state: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        bsz = input_ids.size(0)
        vis_tokens, vis_pooled, pose_est = self.encode_vision(image, bsz)
        if robot_state is None:
            robot_state = torch.zeros(bsz, self.cfg.state_dim, device=self.device)
        else:
            robot_state = robot_state.to(self.device)
            if robot_state.dim() == 1:
                robot_state = robot_state.unsqueeze(0)

        sys2 = self.system2(
            input_ids.to(self.device),
            visual_tokens=vis_tokens,
            robot_state=robot_state,
        )
        sys2["vision_pooled"] = vis_pooled
        sys2["vision_pose_est"] = pose_est
        sys2["robot_state"] = robot_state
        return sys2

    def language_loss(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor,
        image: Optional[torch.Tensor] = None,
        robot_state: Optional[torch.Tensor] = None,
        sample_weights: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        out = self.forward_multimodal(input_ids, image=image, robot_state=robot_state)
        logits = out["logits"]
        bsz, seq_len, vocab = logits.shape
        per_tok = F.cross_entropy(
            logits.reshape(-1, vocab),
            targets.to(self.device).reshape(-1),
            ignore_index=self.tokenizer.pad_id,
            reduction="none",
        ).view(bsz, seq_len)

        mask = (targets.to(self.device) != self.tokenizer.pad_id).float()
        per_seq = (per_tok * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        if sample_weights is not None:
            w = sample_weights.to(self.device).clamp(min=0.05)
            loss = (per_seq * w).sum() / w.sum()
        else:
            loss = per_seq.mean()
        return loss, out

    @torch.no_grad()
    def predict_intent(
        self,
        prompt: str,
        image: Optional[torch.Tensor] = None,
        robot_state: Optional[torch.Tensor] = None,
    ) -> Tuple[str, float, Dict[str, float], torch.Tensor]:
        self.eval()
        ids = self.tokenizer.encode(prompt, add_bos=True, max_length=self.cfg.max_seq_len)
        inp = torch.tensor([ids], dtype=torch.long, device=self.device)
        out = self.forward_multimodal(inp, image=image, robot_state=robot_state)
        probs = F.softmax(out["intent_logits"][0], dim=-1)
        idx = int(torch.argmax(probs).item())
        scores = {INTENT_LABELS[i]: round(float(probs[i].item()), 4) for i in range(len(INTENT_LABELS))}
        return INTENT_LABELS[idx], float(probs[idx].item()), scores, out["pooled_semantic"][0]

    @torch.no_grad()
    def generate_text(
        self,
        prompt: str,
        image: Optional[torch.Tensor] = None,
        robot_state: Optional[torch.Tensor] = None,
        max_new_tokens: int = 40,
        temperature: float = 0.65,
    ) -> str:
        self.eval()
        ids = self.tokenizer.encode(prompt, add_bos=True, max_length=self.cfg.max_seq_len - max_new_tokens)
        inp = torch.tensor([ids], dtype=torch.long, device=self.device)
        vis_tokens, _, _ = self.encode_vision(image, 1)
        st = (
            robot_state.to(self.device).unsqueeze(0)
            if robot_state is not None and robot_state.dim() == 1
            else robot_state
        )
        full = self.system2.generate(
            inp,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            eos_id=self.tokenizer.eos_id,
            visual_tokens=vis_tokens,
            robot_state=st,
        )
        new_tokens = full[0, len(ids) :].tolist()
        return self.tokenizer.decode(new_tokens, skip_special=True).strip()

    @torch.no_grad()
    def predict_action_chunk(
        self,
        instruction: str,
        image: torch.Tensor,
        robot_state: torch.Tensor,
        flow_steps: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Run System 2 -> System 1 flow matching -> Cosmos World Model safety preview."""
        self.eval()
        ids = self.tokenizer.encode(
            f"<user> {instruction} <action>", add_bos=True, max_length=96
        )
        inp = torch.tensor([ids], dtype=torch.long, device=self.device)
        if robot_state.dim() == 1:
            robot_state = robot_state.unsqueeze(0)
        out = self.forward_multimodal(inp, image=image, robot_state=robot_state)
        chunk = self.system1.sample_action_chunk(
            out["system2_latent"],
            out["vision_pooled"],
            out["robot_state"],
            steps=flow_steps,
            deterministic=True,
        )
        wm_pred = self.world_model(
            out["robot_state"], chunk[:, 0, :], out["vision_pooled"]
        )
        return {
            "action_chunk": chunk[0].cpu().tolist(),
            "predicted_next_state": wm_pred["next_state_pred"][0].cpu().tolist(),
            "predicted_reward": float(wm_pred["reward_pred"][0].item()),
            "predicted_collision_prob": float(wm_pred["collision_prob"][0].item()),
            "vision_pose_est": out["vision_pose_est"][0].cpu().tolist(),
        }

    def save_checkpoint(self, path: Path, metadata: Optional[Dict[str, Any]] = None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_config": self.cfg.__dict__,
            "tokenizer": self.tokenizer.to_dict(),
            "state_dict": {k: v.cpu() for k, v in self.state_dict().items()},
            "metadata": metadata or {},
        }
        torch.save(payload, path)

    @classmethod
    def load_checkpoint(
        cls, path: Path, device: str = "cpu"
    ) -> Tuple["ROLLMVLA", Dict[str, Any]]:
        payload = torch.load(path, map_location=device, weights_only=False)
        tokenizer = RoboticsTokenizer.from_dict(payload["tokenizer"])
        cfg = ModelConfig(**payload["model_config"])
        model = cls(cfg, tokenizer)
        model.load_state_dict(payload["state_dict"])
        model.to(device)
        return model, payload.get("metadata", {})
