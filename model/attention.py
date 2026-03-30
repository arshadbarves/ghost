"""
model/attention.py — Grouped Query Attention (GQA) with RoPE.

GQA generalises both Multi-Head Attention (MHA) and Multi-Query Attention (MQA):
  - n_kv_heads = n_heads  →  standard MHA (e.g. GPT-2 style)
  - n_kv_heads = 1        →  MQA (most aggressive sharing)
  - n_kv_heads ∈ (1, n_heads) → GQA (LLaMA 2/3, Mistral default)

GQA reduces KV cache memory and speeds up inference while barely hurting quality.

Reference: "GQA: Training Generalized Multi-Query Transformer Models" (Ainslie et al., 2023)
"""

from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from config import ModelConfig
from model.embeddings import RotaryEmbedding, apply_rope


class GroupedQueryAttention(nn.Module):
    """
    Grouped Query Attention.

    Architecture:
      ┌──────────────────────────────────────────────────────────────┐
      │  x (B,T,D)                                                   │
      │   ├── W_q  → Q (B, T, n_heads * d_head)                     │
      │   ├── W_k  → K (B, T, n_kv_heads * d_head)                  │
      │   └── W_v  → V (B, T, n_kv_heads * d_head)                  │
      │                                                              │
      │  Reshape Q,K,V to (B, heads, T, d_head)                     │
      │  Apply RoPE to Q and K                                       │
      │  Expand K,V from n_kv_heads to n_heads (repeat_interleave)  │
      │  Scaled dot-product attention (Flash Attention under hood)   │
      │  Concat heads → (B, T, n_heads * d_head)                    │
      │  W_o projection → (B, T, D)                                 │
      └──────────────────────────────────────────────────────────────┘
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.n_heads    = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.d_head     = config.d_head
        self.d_model    = config.d_model
        self.n_rep      = config.n_heads // config.n_kv_heads   # repetitions per KV head

        assert config.n_heads % config.n_kv_heads == 0, (
            f"n_heads ({config.n_heads}) must be divisible by "
            f"n_kv_heads ({config.n_kv_heads})"
        )

        # Projection matrices — no bias (standard in modern LLMs)
        self.W_q = nn.Linear(config.d_model, config.n_heads    * config.d_head, bias=False)
        self.W_k = nn.Linear(config.d_model, config.n_kv_heads * config.d_head, bias=False)
        self.W_v = nn.Linear(config.d_model, config.n_kv_heads * config.d_head, bias=False)
        self.W_o = nn.Linear(config.n_heads  * config.d_head, config.d_model,   bias=False)

        self.rope    = RotaryEmbedding(config)
        self.dropout = config.dropout   # applied inside scaled_dot_product_attention

    def forward(
        self,
        x: torch.Tensor,                  # (B, T, D)
        mask: torch.Tensor | None = None, # (B, 1, T, T) custom attention mask
        kv_cache: dict | None = None,     # dict with 'k','v' for incremental decode
    ) -> torch.Tensor:
        """
        Forward pass through grouped query attention.

        Args:
            x: input tensor (B, T, D)
            mask: optional explicit attention mask; if None, causal mask is applied
            kv_cache: optional dict; if provided, keys/values are cached for fast inference

        Returns:
            out: (B, T, D)
        """
        B, T, D = x.shape

        # ── 1. Project to Q, K, V ─────────────────────────────────────────────
        q = self.W_q(x)   # (B, T, n_heads    * d_head)
        k = self.W_k(x)   # (B, T, n_kv_heads * d_head)
        v = self.W_v(x)   # (B, T, n_kv_heads * d_head)

        # ── 2. Reshape to (B, heads, T, d_head) ──────────────────────────────
        q = q.view(B, T, self.n_heads,    self.d_head).transpose(1, 2)
        k = k.view(B, T, self.n_kv_heads, self.d_head).transpose(1, 2)
        v = v.view(B, T, self.n_kv_heads, self.d_head).transpose(1, 2)

        # ── 3. Apply RoPE to Q and K (not V) ─────────────────────────────────
        # KV cache: if we have cached keys, T_new = 1 but KV includes all past
        kv_seq_len = T
        if kv_cache is not None and "k" in kv_cache:
            kv_seq_len = kv_cache["k"].shape[2] + T

        cos, sin = self.rope(kv_seq_len, x.device)
        # For incremental decode, only apply RoPE to the NEW token's position
        if kv_cache is not None and "k" in kv_cache:
            offset = kv_cache["k"].shape[2]
            q = (q * cos[:, :, offset:offset+T]) + \
                (__import__('model.embeddings', fromlist=['rotate_half']).rotate_half(q) *
                 sin[:, :, offset:offset+T])
            k = (k * cos[:, :, offset:offset+T]) + \
                (__import__('model.embeddings', fromlist=['rotate_half']).rotate_half(k) *
                 sin[:, :, offset:offset+T])
        else:
            from model.embeddings import apply_rope as _apply_rope
            q, k = _apply_rope(q, k, cos[:, :, :T, :], sin[:, :, :T, :])

        # ── 4. KV cache update ────────────────────────────────────────────────
        if kv_cache is not None:
            if "k" in kv_cache:
                k = torch.cat([kv_cache["k"], k], dim=2)
                v = torch.cat([kv_cache["v"], v], dim=2)
            kv_cache["k"] = k
            kv_cache["v"] = v

        # ── 5. Expand KV heads to match Q heads ───────────────────────────────
        # If n_rep = 4: KV head 0 serves Q heads [0,1,2,3], etc.
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)  # (B, n_heads, T_kv, d_head)
            v = v.repeat_interleave(self.n_rep, dim=1)

        # ── 6. Scaled dot-product attention ───────────────────────────────────
        # PyTorch's built-in uses Flash Attention when available.
        # is_causal=True applies the causal (triangular) mask automatically.
        # During incremental decode (kv_cache), is_causal must be False
        # because Q is length 1 but K is length T_total.
        is_causal = (mask is None) and (kv_cache is None or "k" not in kv_cache or k.shape[2] == T)
        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=is_causal,
        )   # (B, n_heads, T, d_head)

        # ── 7. Merge heads and project ────────────────────────────────────────
        out = out.transpose(1, 2).contiguous().view(B, -1, self.n_heads * self.d_head)
        return self.W_o(out)    # (B, T, D)
