"""
model/embeddings.py — Token embeddings and Rotary Position Encoding (RoPE).

RoPE encodes position by rotating query/key vectors in the attention mechanism.
This gives better length generalisation than learned positional embeddings.
"""

from __future__ import annotations
import math
import torch
import torch.nn as nn
from config import ModelConfig


class TokenEmbedding(nn.Module):
    """
    Learnable lookup table: token ID (int) → dense vector (d_model float).

    Shape transform: (B, T) int → (B, T, D) float

    We scale by sqrt(d_model) so the embedding magnitudes don't drown out
    the positional encoding. This follows the original Transformer paper.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.d_model = config.d_model
        self.embedding = nn.Embedding(
            num_embeddings=config.vocab_size,
            embedding_dim=config.d_model,
            padding_idx=1,   # token ID 1 = <pad>, always zero gradient
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T) integer tensor of token IDs
        # returns: (B, T, D) float tensor
        return self.embedding(x) * math.sqrt(self.d_model)


class RotaryEmbedding(nn.Module):
    """
    Rotary Position Encoding (RoPE) — Su et al. 2022.
    Used by: LLaMA, Mistral, Gemma, Falcon, and most modern LLMs.

    Key insight: instead of adding positional information, we ROTATE
    the query and key vectors. Tokens at nearby positions will have
    similar rotations → high dot-product. Tokens far apart → low dot-product.

    Advantages over learned positional embeddings:
      1. Naturally encodes relative position (not just absolute)
      2. Can generalise beyond the training context length
      3. No extra parameters to learn
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.d_head = config.d_head
        self.max_seq_len = config.max_seq_len
        self.base = config.rope_theta   # default 10_000

        # Precompute inverse frequency for each dimension pair
        # Shape: (d_head / 2,)
        # inv_freq[i] = 1 / (base ^ (2i / d_head))
        inv_freq = 1.0 / (
            self.base ** (torch.arange(0, self.d_head, 2).float() / self.d_head)
        )
        # Register as buffer (not a learnable param, but moves to GPU with model)
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        # Cache cos/sin for the full max_seq_len so we don't recompute every step
        self._build_cache(max_seq_len=config.max_seq_len)

    def _build_cache(self, max_seq_len: int):
        """Precompute and cache cos/sin values for positions 0..max_seq_len-1."""
        t = torch.arange(max_seq_len, device=self.inv_freq.device).float()
        # Outer product: (T,) x (d/2,) → (T, d/2)
        freqs = torch.outer(t, self.inv_freq)
        # Concatenate to (T, d_head) and compute sin/cos
        emb = torch.cat([freqs, freqs], dim=-1)   # (T, d_head)
        self.register_buffer("cos_cache", emb.cos(), persistent=False)
        self.register_buffer("sin_cache", emb.sin(), persistent=False)

    def forward(self, seq_len: int, device: torch.device):
        """
        Return cos and sin tensors for positions 0..seq_len-1.

        Returns:
            cos: (1, 1, T, d_head) — broadcast over batch and heads
            sin: (1, 1, T, d_head)
        """
        if seq_len > self.cos_cache.shape[0]:
            # Cache miss — rebuild for longer sequence
            self._build_cache(seq_len)

        cos = self.cos_cache[:seq_len].to(device)
        sin = self.sin_cache[:seq_len].to(device)
        return cos[None, None, :, :], sin[None, None, :, :]


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """
    Rotate vector x by 90 degrees (in the complex-number sense).

    For a vector [x1, x2, x3, x4, ...]:
    rotate_half returns [-x_{d/2+1}, ..., -x_d, x_1, ..., x_{d/2}]

    This is the 'rotation' in RoPE — multiplying by e^(i*theta)
    in the complex plane is equivalent to this operation on real vectors.
    """
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Apply rotary position encoding to query and key tensors.

    Args:
        q: (B, n_heads, T, d_head)
        k: (B, n_kv_heads, T, d_head)
        cos, sin: (1, 1, T, d_head)

    Returns:
        q_rot, k_rot: same shapes as inputs, with RoPE applied
    """
    q_rot = (q * cos) + (rotate_half(q) * sin)
    k_rot = (k * cos) + (rotate_half(k) * sin)
    return q_rot, k_rot
