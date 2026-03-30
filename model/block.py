"""
model/block.py — Transformer block and RMSNorm.

One TransformerBlock = Pre-LayerNorm → Attention → Residual
                     + Pre-LayerNorm → FFN       → Residual

Pre-norm (norm before sublayer) is more stable than post-norm
for deep networks. Used by LLaMA, Mistral, Claude, and most modern LLMs.

RMSNorm (Root Mean Square Norm) is a simplified LayerNorm that omits
the mean subtraction step. Slightly faster and equally effective.
Reference: "Root Mean Square Layer Normalization" (Zhang & Sennrich, 2019)
"""

from __future__ import annotations
import torch
import torch.nn as nn
from config import ModelConfig
from model.attention import GroupedQueryAttention
from model.ffn import SwiGLUFFN


class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalisation.

    Formula: RMSNorm(x) = x / RMS(x) * gamma
    where RMS(x) = sqrt( mean(x^2) + eps )
    and gamma is a learnable per-dimension scale parameter.

    vs LayerNorm: no centering (no mean subtraction), no bias term.
    Slightly faster, works just as well in practice.
    """

    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        # Learnable scale — initialised to 1 (identity at start)
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D)
        # Compute RMS along last dimension
        rms = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).sqrt()
        # Normalise and scale, cast back to input dtype
        return self.weight * (x.float() / rms).to(x.dtype)


class TransformerBlock(nn.Module):
    """
    One Transformer block.

    Data flow:
        x_in
         │
         ├── norm1(x_in) ──► Attention ──► attn_out
         │         attn residual: x = x_in + attn_out
         │
         ├── norm2(x) ──► FFN ──► ffn_out
         │       ffn residual: x = x + ffn_out
         │
        x_out

    The residual connections are crucial — they allow gradients to flow
    directly from output to any layer without passing through attention/FFN.
    This is why networks of 100+ layers can be trained.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.norm1 = RMSNorm(config.d_model, config.layer_norm_eps)
        self.attn  = GroupedQueryAttention(config)
        self.norm2 = RMSNorm(config.d_model, config.layer_norm_eps)
        self.ffn   = SwiGLUFFN(config)

    def forward(
        self,
        x: torch.Tensor,                  # (B, T, D)
        mask: torch.Tensor | None = None, # explicit attention mask
        kv_cache: dict | None = None,     # KV cache for inference
    ) -> torch.Tensor:
        # Attention sub-layer with pre-norm and residual
        x = x + self.attn(self.norm1(x), mask=mask, kv_cache=kv_cache)
        # FFN sub-layer with pre-norm and residual
        x = x + self.ffn(self.norm2(x))
        return x
