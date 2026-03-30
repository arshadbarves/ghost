"""
model/gpt.py — Complete autoregressive language model.

This is the top-level model class that wires everything together:
  TokenEmbedding → N × TransformerBlock → RMSNorm → LMHead

The model is a decoder-only Transformer (GPT-style / LLaMA-style).
It generates one token at a time, each conditioned on all previous tokens.
"""

from __future__ import annotations
import os
import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import ModelConfig
from model.embeddings import TokenEmbedding
from model.block import TransformerBlock, RMSNorm


class LanguageModel(nn.Module):
    """
    Decoder-only Transformer Language Model.

    Inputs:
        input_ids: (B, T) integer token IDs
        labels:    (B, T) integer token IDs for training (same as input_ids shifted by 1)

    Outputs:
        dict with keys:
          'loss':   scalar cross-entropy loss (only if labels provided)
          'logits': (B, T, vocab_size) unnormalised token scores
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        # ── Embedding ────────────────────────────────────────────────────────
        self.embed_tokens = TokenEmbedding(config)

        # ── Transformer Blocks ────────────────────────────────────────────────
        self.blocks = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.n_layers)]
        )

        # ── Final Layer Norm ──────────────────────────────────────────────────
        self.norm_final = RMSNorm(config.d_model, config.layer_norm_eps)

        # ── Language Model Head ───────────────────────────────────────────────
        # Projects from d_model to vocab_size (one score per token in vocab)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        # Weight tying: share embedding weights with lm_head
        # This saves ~vocab_size * d_model params and improves quality.
        # Intuition: the embedding learns "token → meaning" and
        # the lm_head learns "meaning → token"; tying forces consistency.
        if config.tie_embeddings:
            self.lm_head.weight = self.embed_tokens.embedding.weight

        # ── Weight Initialisation ─────────────────────────────────────────────
        self.apply(self._init_weights)
        # Scale down residual projections by 1/sqrt(2 * n_layers)
        # This ensures residual stream variance stays bounded as depth grows
        for name, p in self.named_parameters():
            if name.endswith(("W_o.weight", "W_down.weight")):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layers))

    @staticmethod
    def _init_weights(module: nn.Module):
        """
        Standard GPT-style weight initialisation.
        Normal distribution with std=0.02 for Linear and Embedding.
        Zero for biases (though we use no bias in most layers).
        """
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,                      # (B, T)
        labels: Optional[torch.Tensor] = None,        # (B, T)  for training
        mask: Optional[torch.Tensor] = None,          # custom attention mask
        kv_cache: Optional[list[dict]] = None,        # list of per-layer caches
    ) -> dict:
        """
        Forward pass.

        During training: pass labels to get loss.
        During inference: kv_cache makes generation fast (O(1) per step).
        """
        B, T = input_ids.shape

        # ── 1. Token embeddings ───────────────────────────────────────────────
        x = self.embed_tokens(input_ids)    # (B, T, D)

        # ── 2. Transformer blocks ─────────────────────────────────────────────
        for i, block in enumerate(self.blocks):
            layer_cache = kv_cache[i] if kv_cache is not None else None
            x = block(x, mask=mask, kv_cache=layer_cache)

        # ── 3. Final normalisation ────────────────────────────────────────────
        x = self.norm_final(x)              # (B, T, D)

        # ── 4. Project to vocabulary ──────────────────────────────────────────
        logits = self.lm_head(x)            # (B, T, V)

        # ── 5. Compute loss (only during training) ────────────────────────────
        loss = None
        if labels is not None:
            # Shift: we predict token[i+1] using representation at position i
            # logits[:, :-1, :] are predictions at positions 0 .. T-2
            # labels[:, 1:]     are targets      at positions 1 .. T-1
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()

            loss = F.cross_entropy(
                shift_logits.view(-1, self.config.vocab_size),
                shift_labels.view(-1),
                ignore_index=-100,   # positions with -100 don't contribute to loss
                reduction="mean",
            )

        return {"loss": loss, "logits": logits}

    # ──────────────────────────────────────────────────────────────────────────
    # GENERATION
    # ──────────────────────────────────────────────────────────────────────────

    @torch.inference_mode()
    def generate(
        self,
        input_ids: torch.Tensor,        # (1, T) prompt
        max_new_tokens: int  = 256,
        temperature: float   = 0.7,
        top_k: int           = 50,
        top_p: float         = 0.9,
        repetition_penalty: float = 1.1,
        eos_token_id: int    = 2,
        pad_token_id: int    = 1,
    ) -> torch.Tensor:
        """
        Generate tokens autoregressively using KV cache for speed.

        Sampling strategies applied in order:
          1. Repetition penalty (discourages repeating recent tokens)
          2. Temperature (scales logits: high = more random, low = more focused)
          3. Top-K (keep only the K most likely tokens)
          4. Top-P / nucleus (keep smallest set with cumulative prob ≥ p)
          5. Multinomial sampling

        Args:
            input_ids: (1, T) prompt token IDs
            max_new_tokens: maximum tokens to generate
            temperature: sampling temperature (1.0 = unchanged)
            top_k: keep top K tokens (0 = disabled)
            top_p: nucleus probability threshold (1.0 = disabled)
            repetition_penalty: penalise tokens that appeared recently (>1 = penalise)
            eos_token_id: stop generation when this token is produced
            pad_token_id: token ID used for padding

        Returns:
            full_ids: (1, T + new_tokens) complete token sequence
        """
        self.eval()
        device = input_ids.device

        # Initialise per-layer KV caches
        kv_cache = [{} for _ in range(self.config.n_layers)]

        # Run prefill: process all prompt tokens at once (more efficient than
        # feeding one at a time)
        prompt_len = input_ids.shape[1]
        if prompt_len > 1:
            _ = self.forward(input_ids, kv_cache=kv_cache)
        else:
            _ = self.forward(input_ids, kv_cache=kv_cache)

        generated = input_ids.clone()

        for step in range(max_new_tokens):
            # Only pass the LAST token — KV cache handles the rest
            last_id = generated[:, -1:]            # (1, 1)
            out     = self.forward(last_id, kv_cache=kv_cache)
            logits  = out["logits"][:, -1, :]      # (1, V)

            # ── Repetition penalty ────────────────────────────────────────────
            if repetition_penalty != 1.0:
                for token_id in set(generated[0].tolist()):
                    if logits[0, token_id] < 0:
                        logits[0, token_id] *= repetition_penalty
                    else:
                        logits[0, token_id] /= repetition_penalty

            # ── Temperature ───────────────────────────────────────────────────
            if temperature != 1.0:
                logits = logits / temperature

            # ── Top-K ─────────────────────────────────────────────────────────
            if top_k > 0:
                kth_val = torch.topk(logits, min(top_k, logits.size(-1))).values[:, -1, None]
                logits = logits.masked_fill(logits < kth_val, float("-inf"))

            # ── Top-P (nucleus) ───────────────────────────────────────────────
            if top_p < 1.0:
                probs_sorted, sorted_idx = torch.sort(
                    torch.softmax(logits, dim=-1), descending=True
                )
                cumulative = probs_sorted.cumsum(dim=-1)
                # Remove tokens whose cumulative prob exceeds p
                remove = cumulative - probs_sorted > top_p
                probs_sorted[remove] = 0.0
                probs_sorted /= probs_sorted.sum(dim=-1, keepdim=True)
                next_id = torch.gather(
                    sorted_idx, 1,
                    torch.multinomial(probs_sorted, num_samples=1)
                )
            else:
                probs   = torch.softmax(logits, dim=-1)
                next_id = torch.multinomial(probs, num_samples=1)

            generated = torch.cat([generated, next_id], dim=1)

            if next_id.item() == eos_token_id:
                break

        return generated

    # ──────────────────────────────────────────────────────────────────────────
    # UTILITIES
    # ──────────────────────────────────────────────────────────────────────────

    def num_parameters(self, trainable_only: bool = True) -> int:
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())

    def save(self, path: str, extra: dict | None = None):
        """Save model weights and config."""
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        payload = {
            "model_state": self.state_dict(),
            "config":      self.config.to_dict(),
        }
        if extra:
            payload.update(extra)
        torch.save(payload, path)

    @classmethod
    def load(cls, path: str, device: str = "cpu") -> "LanguageModel":
        """Load model from checkpoint."""
        ckpt   = torch.load(path, map_location=device, weights_only=False)
        config = ModelConfig(**ckpt["config"])
        model  = cls(config)
        model.load_state_dict(ckpt["model_state"])
        return model.to(device)

    def __repr__(self) -> str:
        n = self.num_parameters()
        if n >= 1e9:
            s = f"{n/1e9:.2f}B"
        else:
            s = f"{n/1e6:.1f}M"
        return f"LanguageModel({self.config.name}, {s} params)"
