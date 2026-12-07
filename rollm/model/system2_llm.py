"""System 2: Deliberative Robotics Vision-Language Backbone (GR00T / Cosmos-Reason style)."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from rollm.config import ModelConfig
from rollm.model.lora import LoRALinear


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (Llama / Qwen3-VL / Cosmos-Reason style)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * norm * self.weight


class RotaryEmbedding(nn.Module):
    """Rotary Positional Embeddings (RoPE)."""

    def __init__(self, head_dim: int, max_seq_len: int = 512, base: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int) -> None:
        t = torch.arange(seq_len, device=self.inv_freq.device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer("cos_cached", emb.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin_cached", emb.sin()[None, None, :, :], persistent=False)

    def forward(self, seq_len: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if seq_len > self.cos_cached.size(2):
            self._build_cache(seq_len)
        return self.cos_cached[:, :, :seq_len, :], self.sin_cached[:, :, :seq_len, :]


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat([-x[..., half:], x[..., :half]], dim=-1)


def _apply_rope(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    return (q * cos) + (_rotate_half(q) * sin), (k * cos) + (_rotate_half(k) * sin)


class GroupedQueryAttention(nn.Module):
    """Grouped-Query Attention with RoPE and continual LoRA projections."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        assert cfg.n_heads % cfg.n_kv_heads == 0
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.n_rep = cfg.n_heads // cfg.n_kv_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.dropout = cfg.dropout

        self.q_proj = LoRALinear(
            cfg.d_model, cfg.d_model, cfg.lora_rank, cfg.lora_alpha, cfg.lora_dropout
        )
        self.k_proj = LoRALinear(
            cfg.d_model,
            self.n_kv_heads * self.head_dim,
            cfg.lora_rank,
            cfg.lora_alpha,
            cfg.lora_dropout,
        )
        self.v_proj = LoRALinear(
            cfg.d_model,
            self.n_kv_heads * self.head_dim,
            cfg.lora_rank,
            cfg.lora_alpha,
            cfg.lora_dropout,
        )
        self.o_proj = LoRALinear(
            cfg.d_model, cfg.d_model, cfg.lora_rank, cfg.lora_alpha, cfg.lora_dropout
        )
        self.rope = RotaryEmbedding(self.head_dim, max_seq_len=cfg.max_seq_len + 64)

    def forward(
        self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        cos, sin = self.rope(seq_len)
        q, k = _apply_rope(q, k, cos.to(q.dtype), sin.to(q.dtype))

        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        # Causal mask
        causal = torch.triu(
            torch.full((seq_len, seq_len), float("-inf"), device=x.device, dtype=scores.dtype),
            diagonal=1,
        )
        scores = scores + causal[None, None, :, :]
        if attn_mask is not None:
            scores = scores + attn_mask

        probs = F.softmax(scores, dim=-1)
        probs = F.dropout(probs, p=self.dropout, training=self.training)
        ctx = torch.matmul(probs, v).transpose(1, 2).contiguous().view(bsz, seq_len, -1)
        return self.o_proj(ctx)


class SwiGLUMLP(nn.Module):
    """SwiGLU Feed-Forward Network with LoRA continual adapters."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        hidden = int(cfg.d_model * cfg.ffn_mult)
        self.gate_proj = LoRALinear(
            cfg.d_model, hidden, cfg.lora_rank, cfg.lora_alpha, cfg.lora_dropout
        )
        self.up_proj = LoRALinear(
            cfg.d_model, hidden, cfg.lora_rank, cfg.lora_alpha, cfg.lora_dropout
        )
        self.down_proj = LoRALinear(
            hidden, cfg.d_model, cfg.lora_rank, cfg.lora_alpha, cfg.lora_dropout
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class TransformerBlock(nn.Module):
    """Pre-norm Transformer block with GQA + SwiGLU."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model)
        self.attn = GroupedQueryAttention(cfg)
        self.mlp_norm = RMSNorm(cfg.d_model)
        self.mlp = SwiGLUMLP(cfg)

    def forward(
        self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x), attn_mask=attn_mask)
        x = x + self.mlp(self.mlp_norm(x))
        return x


class System2RoboticsLLM(nn.Module):
    """System 2 Vision-Language Reasoning Backbone.

    Directly mirrors NVIDIA GR00T N1/N1.7's System 2 design:
      - Fuses visual patch tokens + robot proprioceptive state token + text tokens
      - Exposes intermediate layer representations (`system2_latent`) for System 1
        flow-matching motor policy conditioning
      - Includes an LM head for autoregressive robotics/code text generation and
        an Intent Router head for structured robotics tool execution
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.state_proj = nn.Sequential(
            nn.Linear(cfg.state_dim, cfg.d_model),
            nn.SiLU(),
            nn.Linear(cfg.d_model, cfg.d_model),
        )
        self.emb_dropout = nn.Dropout(cfg.dropout)
        self.layers = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = RMSNorm(cfg.d_model)

        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        # Weight tying for parameter efficiency
        self.lm_head.weight = self.tok_emb.weight

        # Jointly trained Intent & Tool Router head
        self.intent_head = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model),
            nn.GELU(),
            nn.Linear(cfg.d_model, cfg.num_intents),
        )

    def lora_modules(self) -> List[LoRALinear]:
        return [m for m in self.modules() if isinstance(m, LoRALinear)]

    def freeze_for_lora(self) -> None:
        """Freeze base transformer weights so continual learning adapts only LoRA + heads."""
        for p in self.parameters():
            p.requires_grad = False
        for mod in self.lora_modules():
            if mod.lora_A is not None:
                mod.lora_A.requires_grad = True
            if mod.lora_B is not None:
                mod.lora_B.requires_grad = True
        for p in self.intent_head.parameters():
            p.requires_grad = True
        for p in self.state_proj.parameters():
            p.requires_grad = True

    def unfreeze_all(self) -> None:
        for p in self.parameters():
            p.requires_grad = True

    def forward(
        self,
        input_ids: torch.Tensor,
        visual_tokens: Optional[torch.Tensor] = None,
        robot_state: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        bsz, text_len = input_ids.shape
        text_emb = self.tok_emb(input_ids)

        prefix_parts: List[torch.Tensor] = []
        if visual_tokens is not None:
            prefix_parts.append(visual_tokens)
        if robot_state is not None:
            if robot_state.dim() == 1:
                robot_state = robot_state.unsqueeze(0)
            state_tok = self.state_proj(robot_state).unsqueeze(1)
            prefix_parts.append(state_tok)

        prefix_len = sum(p.size(1) for p in prefix_parts)
        h = torch.cat(prefix_parts + [text_emb], dim=1) if prefix_parts else text_emb
        h = self.emb_dropout(h)

        cond_idx = min(self.cfg.system2_cond_layer, len(self.layers) - 1)
        system2_latent: Optional[torch.Tensor] = None
        for idx, layer in enumerate(self.layers):
            h = layer(h)
            if idx == cond_idx:
                system2_latent = h

        h = self.final_norm(h)
        if system2_latent is None:
            system2_latent = h

        text_hidden = h[:, prefix_len:, :]
        logits = self.lm_head(text_hidden)
        pooled_semantic = F.normalize(text_hidden.mean(dim=1), dim=-1)
        intent_logits = self.intent_head(text_hidden.mean(dim=1))

        return {
            "logits": logits,
            "text_hidden": text_hidden,
            "system2_latent": system2_latent,
            "pooled_semantic": pooled_semantic,
            "intent_logits": intent_logits,
            "prefix_len": torch.tensor(prefix_len, device=input_ids.device),
        }

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 48,
        temperature: float = 0.7,
        top_k: int = 24,
        eos_id: Optional[int] = None,
        visual_tokens: Optional[torch.Tensor] = None,
        robot_state: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        self.eval()
        generated = input_ids.clone()
        max_ctx = self.cfg.max_seq_len
        for _ in range(max_new_tokens):
            ctx = generated[:, -max_ctx:]
            out = self.forward(ctx, visual_tokens=visual_tokens, robot_state=robot_state)
            next_logits = out["logits"][:, -1, :] / max(temperature, 1e-4)
            if top_k > 0 and top_k < next_logits.size(-1):
                vals, _ = torch.topk(next_logits, top_k)
                thresh = vals[:, -1].unsqueeze(-1)
                next_logits = torch.where(
                    next_logits < thresh,
                    torch.full_like(next_logits, float("-inf")),
                    next_logits,
                )
            probs = F.softmax(next_logits, dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1)
            generated = torch.cat([generated, next_tok], dim=1)
            if eos_id is not None and bool((next_tok == eos_id).all()):
                break
        return generated
