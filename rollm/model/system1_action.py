"""System 1: GR00T-inspired Rectified Flow-Matching Continuous Action Head."""

from __future__ import annotations

import math
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

from rollm.config import ModelConfig


class SinusoidalTimeEmbedding(nn.Module):
    """Maps continuous flow time t in [0, 1] to a rich sinusoidal embedding."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=t.dtype) / max(half - 1, 1)
        )
        args = t.unsqueeze(-1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb


class AdaLNDiTBlock(nn.Module):
    """Compact Diffusion-Transformer block with Adaptive LayerNorm (FiLM) conditioning."""

    def __init__(self, hidden_dim: int, n_heads: int = 4) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(hidden_dim, n_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.SiLU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        # Produces (shift1, scale1, shift2, scale2) from conditioning vector
        self.ada_mod = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim * 4),
        )

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        shift1, scale1, shift2, scale2 = self.ada_mod(cond).chunk(4, dim=-1)
        h = self.norm1(x) * (1.0 + scale1.unsqueeze(1)) + shift1.unsqueeze(1)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + attn_out
        h2 = self.norm2(x) * (1.0 + scale2.unsqueeze(1)) + shift2.unsqueeze(1)
        x = x + self.mlp(h2)
        return x


class System1FlowActionHead(nn.Module):
    """Fast Continuous Motor Control Head using Conditional Rectified Flow Matching.

    Directly inspired by NVIDIA Isaac GR00T N1 / N1.7's System 1 Diffusion
    Transformer / Flow-Matching action policy:
      - Conditions on System 2 intermediate latent tokens (pooled + cross-context),
        pooled visual embedding, and proprioceptive robot state
      - Predicts smooth continuous action chunks of shape (B, H, action_dim)
      - Supports reward-weighted flow-matching loss for continual RL improvement
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.action_dim = cfg.action_dim
        self.action_horizon = cfg.action_horizon
        self.hidden_dim = cfg.action_hidden_dim
        self.default_flow_steps = cfg.flow_steps

        self.action_in = nn.Linear(cfg.action_dim, self.hidden_dim)
        self.step_pos = nn.Parameter(torch.randn(1, cfg.action_horizon, self.hidden_dim) * 0.02)
        self.time_emb = nn.Sequential(
            SinusoidalTimeEmbedding(self.hidden_dim),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.cond_proj = nn.Sequential(
            nn.Linear(cfg.d_model * 2 + cfg.state_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.blocks = nn.ModuleList(
            [AdaLNDiTBlock(self.hidden_dim, n_heads=4) for _ in range(2)]
        )
        self.out_norm = nn.LayerNorm(self.hidden_dim)
        self.velocity_out = nn.Linear(self.hidden_dim, cfg.action_dim)

    def _build_cond(
        self,
        system2_latent: torch.Tensor,
        vision_pooled: torch.Tensor,
        robot_state: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        sys2_pooled = system2_latent.mean(dim=1)
        fused = torch.cat([sys2_pooled, vision_pooled, robot_state], dim=-1)
        return self.cond_proj(fused) + self.time_emb(t)

    def predict_velocity(
        self,
        noisy_actions: torch.Tensor,
        t: torch.Tensor,
        system2_latent: torch.Tensor,
        vision_pooled: torch.Tensor,
        robot_state: torch.Tensor,
    ) -> torch.Tensor:
        cond = self._build_cond(system2_latent, vision_pooled, robot_state, t)
        x = self.action_in(noisy_actions) + self.step_pos[:, : noisy_actions.size(1), :]
        for blk in self.blocks:
            x = blk(x, cond)
        return self.velocity_out(self.out_norm(x))

    def flow_matching_loss(
        self,
        target_actions: torch.Tensor,
        system2_latent: torch.Tensor,
        vision_pooled: torch.Tensor,
        robot_state: torch.Tensor,
        sample_weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Rectified flow matching objective with optional advantage/reward weighting."""
        bsz = target_actions.size(0)
        device = target_actions.device
        a0 = torch.randn_like(target_actions)
        t = torch.rand(bsz, device=device)
        t_view = t.view(bsz, 1, 1)
        a_t = (1.0 - t_view) * a0 + t_view * target_actions
        target_v = target_actions - a0

        pred_v = self.predict_velocity(a_t, t, system2_latent, vision_pooled, robot_state)
        per_sample = F.mse_loss(pred_v, target_v, reduction="none").mean(dim=(1, 2))
        if sample_weights is not None:
            weights = sample_weights.to(device).clamp(min=0.05)
            return (per_sample * weights).sum() / weights.sum()
        return per_sample.mean()

    @torch.no_grad()
    def sample_action_chunk(
        self,
        system2_latent: torch.Tensor,
        vision_pooled: torch.Tensor,
        robot_state: torch.Tensor,
        steps: Optional[int] = None,
        deterministic: bool = True,
    ) -> torch.Tensor:
        """Integrate flow ODE from t=0 to t=1 to generate continuous action chunk."""
        n_steps = steps or self.default_flow_steps
        bsz = robot_state.size(0)
        device = robot_state.device
        if deterministic:
            a = torch.zeros(bsz, self.action_horizon, self.action_dim, device=device)
        else:
            a = torch.randn(bsz, self.action_horizon, self.action_dim, device=device) * 0.25

        dt = 1.0 / n_steps
        for i in range(n_steps):
            t_cur = torch.full((bsz,), i * dt, device=device)
            v1 = self.predict_velocity(a, t_cur, system2_latent, vision_pooled, robot_state)
            # Midpoint (RK2) integration for smoother trajectories
            a_mid = a + 0.5 * dt * v1
            t_mid = torch.full((bsz,), (i + 0.5) * dt, device=device)
            v2 = self.predict_velocity(a_mid, t_mid, system2_latent, vision_pooled, robot_state)
            a = a + dt * v2
        return torch.tanh(a)
