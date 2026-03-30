"""
config.py — Single source of truth for all model and training hyperparameters.

Every value that changes your model's behaviour lives here.
Import this everywhere; never hardcode numbers in model files.
"""

from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Optional
import json
import os


# ─────────────────────────────────────────────────────────────────────────────
# MODEL CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ModelConfig:
    """
    Defines the full architecture of the language model.

    Naming follows standard LLM literature:
      d_model   = embedding / hidden dimension
      n_layers  = number of stacked Transformer blocks
      n_heads   = number of query attention heads
      n_kv_heads= number of key/value heads (Grouped Query Attention)
      d_ff      = feed-forward inner dimension (auto = 4 * d_model)
    """

    # ── Vocabulary ────────────────────────────────────────────────────────────
    vocab_size: int = 32_000        # must match your trained tokenizer

    # ── Core dimensions ───────────────────────────────────────────────────────
    d_model: int = 1024             # token embedding / hidden size
    n_layers: int = 24              # number of Transformer blocks
    n_heads: int = 16               # query attention heads
    n_kv_heads: int = 8             # KV heads (GQA). Set = n_heads for MHA.
    d_ff_multiplier: float = 4.0    # d_ff = d_model * d_ff_multiplier

    # ── Context ───────────────────────────────────────────────────────────────
    max_seq_len: int = 2048         # maximum context window in tokens

    # ── Regularisation ────────────────────────────────────────────────────────
    dropout: float = 0.0            # 0.0 for pre-training; try 0.1 for SFT
    layer_norm_eps: float = 1e-5

    # ── Architecture flags ────────────────────────────────────────────────────
    tie_embeddings: bool = True     # share token emb weights with lm_head
    use_rope: bool = True           # RoPE positional encoding (recommended)
    rope_theta: float = 10_000.0    # RoPE base frequency

    # ── Model name (saved into checkpoints) ───────────────────────────────────
    name: str = "myLLM-medium"

    # ── Derived properties (not stored, computed on demand) ───────────────────
    @property
    def d_head(self) -> int:
        assert self.d_model % self.n_heads == 0, \
            f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
        return self.d_model // self.n_heads

    @property
    def d_ff(self) -> int:
        """Feed-forward inner dimension. Rounded to nearest 256 for efficiency."""
        raw = int(self.d_model * self.d_ff_multiplier)
        # SwiGLU uses 2/3 scale because it has 3 matrices instead of 2
        swiglu_adjusted = int(raw * 2 / 3)
        # Round up to multiple of 256 (hardware alignment)
        return ((swiglu_adjusted + 255) // 256) * 256

    def n_params(self) -> int:
        """Rough parameter count estimate."""
        emb  = self.vocab_size * self.d_model
        attn = self.n_layers * (
            self.n_heads    * self.d_head * self.d_model +   # W_q
            self.n_kv_heads * self.d_head * self.d_model +   # W_k
            self.n_kv_heads * self.d_head * self.d_model +   # W_v
            self.d_model    * self.d_model                   # W_o
        )
        ffn  = self.n_layers * (
            self.d_model * self.d_ff +  # W_gate
            self.d_model * self.d_ff +  # W_up
            self.d_ff    * self.d_model # W_down
        )
        norm = self.n_layers * 2 * self.d_model + self.d_model  # RMSNorm weights
        lm_h = 0 if self.tie_embeddings else self.vocab_size * self.d_model
        return emb + attn + ffn + norm + lm_h

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "ModelConfig":
        with open(path) as f:
            data = json.load(f)
        return cls(**data)

    def __repr__(self) -> str:
        n = self.n_params()
        if n >= 1e9:
            size = f"{n/1e9:.2f}B"
        else:
            size = f"{n/1e6:.1f}M"
        return (
            f"ModelConfig({self.name}  |  {size} params  |  "
            f"L={self.n_layers}  H={self.n_heads}  D={self.d_model}  "
            f"T={self.max_seq_len})"
        )


# ─────────────────────────────────────────────────────────────────────────────
# TRAINING CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class TrainingConfig:
    """
    All hyperparameters for the pre-training loop.
    These do NOT change the model architecture — only how it is trained.
    """

    # ── Data ──────────────────────────────────────────────────────────────────
    data_path: str       = "./data/tokenized/train.bin"
    val_data_path: str   = "./data/tokenized/val.bin"
    tokenizer_path: str  = "./tokenizer/tokenizer.json"

    # ── Batching ──────────────────────────────────────────────────────────────
    batch_size: int      = 32      # sequences per step (per GPU)
    seq_len: int         = 1024    # tokens per sequence
    # Effective batch = batch_size * grad_accumulation_steps * n_gpus
    grad_accumulation_steps: int = 4

    # ── Optimiser ─────────────────────────────────────────────────────────────
    learning_rate: float = 3e-4    # peak LR
    min_lr: float        = 3e-5    # cosine decay floor
    weight_decay: float  = 0.1
    beta1: float         = 0.9
    beta2: float         = 0.95
    eps: float           = 1e-8
    grad_clip: float     = 1.0

    # ── Schedule ──────────────────────────────────────────────────────────────
    warmup_steps: int    = 2_000
    total_steps: int     = 100_000

    # ── Mixed precision ───────────────────────────────────────────────────────
    # 'bf16' preferred on A100/H100; 'fp16' on older GPUs; 'no' for CPU
    mixed_precision: str = "bf16"

    # ── Logging & checkpointing ───────────────────────────────────────────────
    log_every: int       = 10
    eval_every: int      = 500
    save_every: int      = 2_000
    checkpoint_dir: str  = "./checkpoints/pretrain"
    wandb_project: str   = "myLLM"
    wandb_run_name: str  = "pretrain-run-01"
    log_dir: str         = "./logs"

    # ── Hardware ──────────────────────────────────────────────────────────────
    num_workers: int     = 4       # DataLoader worker processes
    pin_memory: bool     = True


@dataclass
class SFTConfig:
    """Configuration for Supervised Fine-Tuning."""

    # ── Data ──────────────────────────────────────────────────────────────────
    dataset_name: str    = "OpenAssistant/oasst2"
    dataset_split: str   = "train"
    val_split: str       = "validation"
    tokenizer_path: str  = "./tokenizer/tokenizer.json"
    max_seq_len: int     = 2048

    # ── Training ──────────────────────────────────────────────────────────────
    pretrained_ckpt: str = "./checkpoints/pretrain/best.pt"
    batch_size: int      = 8
    grad_accumulation_steps: int = 8
    learning_rate: float = 2e-5
    min_lr: float        = 2e-6
    weight_decay: float  = 0.01
    warmup_steps: int    = 100
    total_steps: int     = 5_000
    grad_clip: float     = 1.0
    mixed_precision: str = "bf16"

    # ── Output ────────────────────────────────────────────────────────────────
    checkpoint_dir: str  = "./checkpoints/sft"
    wandb_project: str   = "myLLM"
    wandb_run_name: str  = "sft-run-01"
    save_every: int      = 500
    eval_every: int      = 250
    log_every: int       = 10
    num_workers: int     = 4


@dataclass
class RLHFConfig:
    """Configuration for RLHF (Reward Model + PPO)."""

    # ── Data ──────────────────────────────────────────────────────────────────
    preference_dataset: str = "Anthropic/hh-rlhf"
    tokenizer_path: str     = "./tokenizer/tokenizer.json"
    max_seq_len: int        = 1024
    max_new_tokens: int     = 256

    # ── Reward Model ──────────────────────────────────────────────────────────
    rm_ckpt: str            = ""   # if empty, train from SFT weights
    sft_ckpt: str           = "./checkpoints/sft/best.pt"
    rm_batch_size: int      = 16
    rm_learning_rate: float = 1e-5
    rm_steps: int           = 3_000
    rm_checkpoint_dir: str  = "./checkpoints/reward_model"

    # ── PPO ───────────────────────────────────────────────────────────────────
    ppo_batch_size: int     = 64
    ppo_mini_batch: int     = 16
    ppo_epochs: int         = 4
    ppo_steps: int          = 2_000
    ppo_lr: float           = 1.4e-5
    init_kl_coef: float     = 0.2    # KL penalty coefficient
    target_kl: float        = 6.0    # adaptive KL target
    gamma: float            = 1.0    # reward discount
    lam: float              = 0.95   # GAE lambda
    cliprange: float        = 0.2    # PPO clip range
    mixed_precision: str    = "bf16"

    # ── Output ────────────────────────────────────────────────────────────────
    checkpoint_dir: str     = "./checkpoints/rlhf"
    wandb_project: str      = "myLLM"
    wandb_run_name: str     = "rlhf-run-01"


# ─────────────────────────────────────────────────────────────────────────────
# PRESET MODEL SIZES
# ─────────────────────────────────────────────────────────────────────────────

PRESETS: dict[str, ModelConfig] = {
    # ~25M params — trains on a laptop CPU in hours, GPU in minutes
    "tiny": ModelConfig(
        name="myLLM-tiny",
        d_model=512, n_layers=6, n_heads=8, n_kv_heads=4,
        d_ff_multiplier=4.0, max_seq_len=512, vocab_size=32_000,
    ),
    # ~125M params — matches GPT-2 Medium, trains on 1× A100 in hours
    "small": ModelConfig(
        name="myLLM-small",
        d_model=768, n_layers=12, n_heads=12, n_kv_heads=4,
        d_ff_multiplier=4.0, max_seq_len=1024, vocab_size=32_000,
    ),
    # ~350M params — good balance of quality and speed
    "medium": ModelConfig(
        name="myLLM-medium",
        d_model=1024, n_layers=24, n_heads=16, n_kv_heads=8,
        d_ff_multiplier=4.0, max_seq_len=2048, vocab_size=32_000,
    ),
    # ~1.3B params — needs 24GB+ VRAM
    "large": ModelConfig(
        name="myLLM-large",
        d_model=2048, n_layers=24, n_heads=16, n_kv_heads=8,
        d_ff_multiplier=4.0, max_seq_len=2048, vocab_size=32_000,
    ),
    # ~7B params — needs 2× A100 80GB or similar
    "xl": ModelConfig(
        name="myLLM-xl",
        d_model=4096, n_layers=32, n_heads=32, n_kv_heads=8,
        d_ff_multiplier=4.0, max_seq_len=4096, vocab_size=32_000,
    ),
    # ~13B params — needs 4× A100 80GB
    "xxl": ModelConfig(
        name="myLLM-xxl",
        d_model=5120, n_layers=40, n_heads=40, n_kv_heads=8,
        d_ff_multiplier=4.0, max_seq_len=4096, vocab_size=32_000,
    ),
}


if __name__ == "__main__":
    print("Available model presets:\n")
    for name, cfg in PRESETS.items():
        print(f"  {name:8s}  →  {cfg}")
