"""Lightweight Robotics Vision Patch Encoder inspired by SigLIP / FoundationPose."""

from __future__ import annotations

from typing import Tuple
import torch
import torch.nn as nn


class VisionPatchEncoder(nn.Module):
    """Encodes robot RGB camera frames into visual tokens + pooled scene embedding.

    Accepts tensors of shape (B, C, H, W) (default 3x32x32) and produces:
      - visual_tokens: (B, num_patches, d_model) injected into System 2 VLM prefix
      - pooled_vision: (B, d_model) injected into System 1 & World Model
      - spatial_pose_est: (B, 4) auxiliary [target_x, target_y, obstacle_dist, confidence]
    """

    def __init__(
        self,
        in_channels: int = 3,
        image_size: int = 32,
        patch_size: int = 8,
        d_model: int = 128,
    ) -> None:
        super().__init__()
        self.image_size = image_size
        self.patch_size = patch_size
        self.num_patches = (image_size // patch_size) ** 2

        # Local conv stem to capture edges, colored objects, and robot geometry
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.GELU(),
        )
        # Patchify into (image_size // patch_size)^2 spatial tokens
        self.patch_proj = nn.Conv2d(
            64, d_model, kernel_size=patch_size, stride=patch_size
        )
        self.pos_embed = nn.Parameter(torch.randn(1, self.num_patches, d_model) * 0.02)
        self.norm = nn.LayerNorm(d_model)
        # Lightweight auxiliary 2D spatial pose/affordance head
        self.pose_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 4),
        )

    def forward(
        self, image: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if image.dim() == 3:
            image = image.unsqueeze(0)
        feat = self.stem(image)
        patches = self.patch_proj(feat)  # (B, d_model, gh, gw)
        tokens = patches.flatten(2).transpose(1, 2)  # (B, N_patches, d_model)
        tokens = self.norm(tokens + self.pos_embed)
        pooled = tokens.mean(dim=1)
        pose_est = self.pose_head(pooled)
        return tokens, pooled, pose_est
