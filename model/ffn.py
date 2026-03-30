"""
model/ffn.py — Feed-Forward Network with SwiGLU activation.

The FFN is applied position-wise (independently to each token) after attention.
It is the "memory" of the Transformer — studies show factual associations
are stored in FFN weights (Geva et al., 2021 "Transformer Feed-Forward Layers
Are Key-Value Memories").

SwiGLU (Shazeer, 2020) replaces the original two-matrix GELU FFN with a
gated architecture using three matrices. It consistently outperforms vanilla
GELU/ReLU FFNs across scales. Used by: LLaMA, PaLM, Gemini, Mistral.

Architecture:
    x → Gate branch: silu(W_gate(x))
    x → Value branch: W_up(x)
    multiply: gate * value            ← the "gating"
    x → project down: W_down(gate * value)
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from config import ModelConfig


class SwiGLUFFN(nn.Module):
    """
    Feed-Forward Network with SwiGLU activation.

    Dimensions (with d_model=1024, d_ff=2730 after SwiGLU 2/3 scale):
        W_gate: (1024, 2730)
        W_up:   (1024, 2730)
        W_down: (2730, 1024)

    Total params per block = 3 * d_model * d_ff
    Compare vanilla FFN = 2 * d_model * d_ff (but SwiGLU uses d_ff * 2/3 so roughly same)
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        d     = config.d_model
        d_ff  = config.d_ff   # already adjusted in ModelConfig.d_ff property

        # Three weight matrices, no biases
        self.W_gate = nn.Linear(d, d_ff, bias=False)
        self.W_up   = nn.Linear(d, d_ff, bias=False)
        self.W_down = nn.Linear(d_ff, d, bias=False)

        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, T, D)
        returns: (B, T, D)

        SwiGLU formula:
            FFN(x) = W_down( SiLU(W_gate(x)) ⊙ W_up(x) )
        where ⊙ is element-wise multiplication and
        SiLU(x) = x * sigmoid(x)  (also called Swish)
        """
        gate  = F.silu(self.W_gate(x))   # (B, T, d_ff) — gating signal
        value = self.W_up(x)             # (B, T, d_ff) — value signal
        hidden = gate * value            # (B, T, d_ff) — gated values
        hidden = self.dropout(hidden)
        return self.W_down(hidden)       # (B, T, D)
