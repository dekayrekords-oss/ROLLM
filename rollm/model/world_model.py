"""Cosmos-Predict inspired Latent World Model & Residual Surprise Detector."""

from __future__ import annotations

from typing import Dict
import torch
import torch.nn as nn
import torch.nn.functional as F

from rollm.config import ModelConfig


class LatentWorldModel(nn.Module):
    """Predicts next robot state, expected reward, and collision probability.

    Inspired by NVIDIA Cosmos-Predict & DreamerV3 continual adaptation:
      - Learns forward physical dynamics s_{t+1} = s_t + delta_theta(s_t, a_t, v_t)
      - Computes physical prediction residual ||s_hat_{t+1} - s_{t+1}||_2 to detect
        novel dynamics / out-of-distribution states and trigger continual weight updates
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        in_dim = cfg.state_dim + cfg.action_dim + cfg.d_model
        hidden = cfg.action_hidden_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
        )
        self.delta_state_head = nn.Linear(hidden, cfg.state_dim)
        self.reward_head = nn.Linear(hidden, 1)
        self.collision_head = nn.Linear(hidden, 1)

    def forward(
        self,
        robot_state: torch.Tensor,
        action: torch.Tensor,
        vision_pooled: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        fused = torch.cat([robot_state, action, vision_pooled], dim=-1)
        h = self.net(fused)
        next_state = robot_state + self.delta_state_head(h)
        reward = self.reward_head(h).squeeze(-1)
        collision_logit = self.collision_head(h).squeeze(-1)
        return {
            "next_state_pred": next_state,
            "reward_pred": reward,
            "collision_prob": torch.sigmoid(collision_logit),
            "collision_logit": collision_logit,
        }

    def world_model_loss(
        self,
        robot_state: torch.Tensor,
        action: torch.Tensor,
        vision_pooled: torch.Tensor,
        next_state_true: torch.Tensor,
        reward_true: torch.Tensor,
        collision_true: torch.Tensor,
    ) -> torch.Tensor:
        out = self.forward(robot_state, action, vision_pooled)
        state_loss = F.mse_loss(out["next_state_pred"], next_state_true)
        reward_loss = F.mse_loss(out["reward_pred"], reward_true)
        coll_loss = F.binary_cross_entropy_with_logits(
            out["collision_logit"], collision_true
        )
        return state_loss + 0.5 * reward_loss + 0.25 * coll_loss

    @torch.no_grad()
    def prediction_residual(
        self,
        robot_state: torch.Tensor,
        action: torch.Tensor,
        vision_pooled: torch.Tensor,
        next_state_true: torch.Tensor,
    ) -> float:
        out = self.forward(robot_state, action, vision_pooled)
        err = torch.linalg.norm(out["next_state_pred"] - next_state_true, dim=-1).mean()
        return float(err.item())
