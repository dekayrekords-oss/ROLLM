"""LoRA adapters and EWC-LoRA Fisher regularization for continual learning."""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """Linear layer augmented with a trainable low-rank adaptation branch.

    Computes: y = x W^T + b + (alpha / rank) * dropout(x) A^T B^T.
    Base weights can remain frozen during online continual improvement while
    only low-rank adapters A and B adapt, allowing safe versioning and rollback.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.05,
        bias: bool = False,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / max(rank, 1)

        self.base = nn.Linear(in_features, out_features, bias=bias)
        self.lora_dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        if rank > 0:
            self.lora_A = nn.Parameter(torch.empty(rank, in_features))
            self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        else:
            self.register_parameter("lora_A", None)
            self.register_parameter("lora_B", None)

    def freeze_base(self) -> None:
        for p in self.base.parameters():
            p.requires_grad = False

    def unfreeze_base(self) -> None:
        for p in self.base.parameters():
            p.requires_grad = True

    def lora_delta_norm(self) -> float:
        if self.lora_A is None or self.lora_B is None:
            return 0.0
        with torch.no_grad():
            delta = (self.lora_B @ self.lora_A) * self.scaling
            return float(torch.linalg.norm(delta).item())

    def merge_into_base(self) -> None:
        """Fold learned LoRA delta into base weights and reset adapter for next phase."""
        if self.lora_A is None or self.lora_B is None:
            return
        with torch.no_grad():
            self.base.weight.add_((self.lora_B @ self.lora_A) * self.scaling)
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.lora_A is not None and self.lora_B is not None:
            lora_out = F.linear(F.linear(self.lora_dropout(x), self.lora_A), self.lora_B)
            out = out + lora_out * self.scaling
        return out


class EWCLoRARegularizer:
    """Elastic Weight Consolidation over continual adaptation parameters.

    Tracks anchor parameters theta* and diagonal Fisher Information F_i
    estimated from anchor robotics/dialogue batches so online weight updates
    improve new tasks without catastrophic forgetting of previous capabilities.
    """

    def __init__(self, ewc_lambda: float = 40.0) -> None:
        self.ewc_lambda = ewc_lambda
        self.fisher: Dict[str, torch.Tensor] = {}
        self.anchor_params: Dict[str, torch.Tensor] = {}

    @property
    def is_initialized(self) -> bool:
        return len(self.fisher) > 0

    def update_fisher(
        self,
        model: nn.Module,
        named_param_filter: Iterable[Tuple[str, nn.Parameter]],
        loss_samples: List[torch.Tensor],
        decay: float = 0.7,
    ) -> Dict[str, float]:
        """Estimate empirical diagonal Fisher Information via squared gradients."""
        tracked = [(n, p) for n, p in named_param_filter if p.requires_grad]
        if not tracked or not loss_samples:
            return {"tracked_params": 0, "mean_fisher": 0.0}

        accum: Dict[str, torch.Tensor] = {
            n: torch.zeros_like(p.data) for n, p in tracked
        }
        for loss in loss_samples:
            model.zero_grad(set_to_none=True)
            loss.backward(retain_graph=False)
            for name, param in tracked:
                if param.grad is not None:
                    accum[name] += param.grad.detach().pow(2)

        n_samples = max(len(loss_samples), 1)
        mean_vals: List[float] = []
        for name, param in tracked:
            est = accum[name] / n_samples
            if name in self.fisher:
                self.fisher[name] = decay * self.fisher[name].to(est.device) + (1.0 - decay) * est
            else:
                self.fisher[name] = est
            self.anchor_params[name] = param.detach().clone()
            mean_vals.append(float(self.fisher[name].mean().item()))

        model.zero_grad(set_to_none=True)
        return {
            "tracked_params": len(tracked),
            "mean_fisher": sum(mean_vals) / max(len(mean_vals), 1),
        }

    def penalty(self, model: nn.Module) -> torch.Tensor:
        """Compute 0.5 * lambda * sum_i F_i * (theta_i - theta*_i)^2."""
        device = next(model.parameters()).device
        if not self.fisher:
            return torch.tensor(0.0, device=device)

        total = torch.tensor(0.0, device=device)
        for name, param in model.named_parameters():
            if name in self.fisher and param.requires_grad:
                f_diag = self.fisher[name].to(device)
                anchor = self.anchor_params[name].to(device)
                total = total + (f_diag * (param - anchor).pow(2)).sum()
        return 0.5 * self.ewc_lambda * total

    def state_dict(self) -> Dict[str, object]:
        return {
            "ewc_lambda": self.ewc_lambda,
            "fisher": {k: v.cpu() for k, v in self.fisher.items()},
            "anchor_params": {k: v.cpu() for k, v in self.anchor_params.items()},
        }

    def load_state_dict(self, state: Dict[str, object]) -> None:
        self.ewc_lambda = float(state.get("ewc_lambda", self.ewc_lambda))
        self.fisher = {
            k: v.clone() for k, v in state.get("fisher", {}).items()  # type: ignore[union-attr]
        }
        self.anchor_params = {
            k: v.clone() for k, v in state.get("anchor_params", {}).items()  # type: ignore[union-attr]
        }
