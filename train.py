"""
train.py — Pre-training loop for the language model.

This script trains the model on raw text data using next-token prediction.
Supports:
  - Single GPU and multi-GPU (via torch.distributed / Accelerate)
  - TPU (Google Colab via torch_xla)
  - Mixed precision (bf16 / fp16)
  - Gradient accumulation (simulate large batch on small GPU)
  - Cosine LR schedule with warmup
  - Gradient clipping
  - Checkpoint saving and resuming
  - Experiment tracking with Weights & Biases

Usage (single GPU):
    python train.py --preset small

Usage (Google Colab TPU):
    python train.py --preset tiny --total-steps 500

Usage (multi-GPU with Accelerate):
    accelerate launch --num_processes 4 train.py --preset medium

Usage (resume from checkpoint):
    python train.py --resume ./checkpoints/pretrain/step_010000.pt
"""

from __future__ import annotations
import argparse
import math
import os
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

try:
    import wandb
    HAS_WANDB = True
except ImportError:
    HAS_WANDB = False

# TPU support for Google Colab
try:
    import torch_xla
    import torch_xla.core.xla_model as xm
    HAS_TPU = True
except ImportError:
    HAS_TPU = False
    xm = None

from config import ModelConfig, TrainingConfig, PRESETS
from model.gpt import LanguageModel
from data.loader import make_pretrain_loaders
from rich.console import Console
from rich.table import Table
from rich.progress import Progress, BarColumn, TextColumn, TimeRemainingColumn, TimeElapsedColumn

console = Console()


# ─────────────────────────────────────────────────────────────────────────────
# LEARNING RATE SCHEDULE
# ─────────────────────────────────────────────────────────────────────────────

def get_lr(step: int, cfg: TrainingConfig) -> float:
    """
    Learning rate schedule:
      Phase 1 (steps 0 → warmup_steps):     Linear warmup from 0 → peak_lr
      Phase 2 (steps warmup → total_steps): Cosine decay from peak_lr → min_lr

    Cosine decay is standard for LLM training. The warmup prevents large
    gradient updates at initialisation when the model is far from optimum.
    """
    if step < cfg.warmup_steps:
        # Linear warmup
        return cfg.learning_rate * (step + 1) / cfg.warmup_steps

    # Cosine decay
    progress = (step - cfg.warmup_steps) / max(1, cfg.total_steps - cfg.warmup_steps)
    progress = min(1.0, progress)
    cosine   = 0.5 * (1.0 + math.cos(math.pi * progress))
    return cfg.min_lr + (cfg.learning_rate - cfg.min_lr) * cosine


def set_lr(optimizer: torch.optim.Optimizer, lr: float):
    for pg in optimizer.param_groups:
        pg["lr"] = lr


# ─────────────────────────────────────────────────────────────────────────────
# EVALUATION
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate(
    model: LanguageModel,
    val_loader: DataLoader,
    device: torch.device,
    n_batches: int = 20,
    autocast_dtype: torch.dtype = torch.bfloat16,
) -> dict[str, float]:
    """
    Evaluate model on validation set.
    Returns dict with 'loss' and 'perplexity'.
    Perplexity = exp(loss) — lower is better. Random model ≈ vocab_size.
    """
    model.eval()
    total_loss = 0.0
    n_batches_done = 0

    for batch in val_loader:
        if n_batches_done >= n_batches:
            break
        input_ids = batch["input_ids"].to(device)
        labels    = batch["labels"].to(device)

        with torch.autocast(device_type=device.type, dtype=autocast_dtype):
            out  = model(input_ids, labels=labels)
            loss = out["loss"]

        total_loss += loss.item()
        n_batches_done += 1

    avg_loss = total_loss / max(1, n_batches_done)
    model.train()
    return {"loss": avg_loss, "perplexity": math.exp(avg_loss)}


# ─────────────────────────────────────────────────────────────────────────────
# MAIN TRAINING FUNCTION
# ─────────────────────────────────────────────────────────────────────────────

def train(
    model_cfg: ModelConfig,
    train_cfg: TrainingConfig,
    resume_path: str | None = None,
):
    """
    Main pre-training function.

    Args:
        model_cfg:   Model architecture config
        train_cfg:   Training hyperparameters
        resume_path: Path to checkpoint to resume from (optional)
    """
    # ── Device setup ─────────────────────────────────────────────────────────
    # Priority: CUDA (Colab GPU) > TPU (Colab TPU) > MPS (Apple M1) > CPU
    if torch.cuda.is_available():
        device = torch.device("cuda")
        console.print("  [green]Using CUDA GPU (Google Colab)[/green]")
        console.print(f"  [green]GPU: {torch.cuda.get_device_name(0)}[/green]")
    elif HAS_TPU:
        # TPU support for Google Colab
        device = xm.xla_device()
        console.print("  [green]Using TPU (Google Colab)[/green]")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        console.print("  [green]Using Apple MPS GPU[/green]")
    else:
        device = torch.device("cpu")
        console.print("  [yellow]Using CPU[/yellow]")
    
    dtype_map  = {"bf16": torch.bfloat16, "fp16": torch.float16, "no": torch.float32}
    autocast_t = dtype_map.get(train_cfg.mixed_precision, torch.bfloat16)

    console.rule("[bold blue]Pre-Training")
    console.print(f"  Device:    {device}")
    console.print(f"  Precision: {train_cfg.mixed_precision}")
    console.print(f"  Model:     {model_cfg}")

    # ── Data loaders ─────────────────────────────────────────────────────────
    train_loader, val_loader = make_pretrain_loaders(
        train_path  = train_cfg.data_path,
        val_path    = train_cfg.val_data_path,
        seq_len     = train_cfg.seq_len,
        batch_size  = train_cfg.batch_size,
        num_workers = train_cfg.num_workers,
        pin_memory  = train_cfg.pin_memory,
    )

    # ── Model ─────────────────────────────────────────────────────────────────
    model = LanguageModel(model_cfg).to(device)
    n_params = model.num_parameters()
    console.print(f"  Parameters: {n_params/1e6:.1f}M trainable")

    # Compile for ~30% speedup on PyTorch 2.0+ (CUDA, MPS, and TPU)
    if hasattr(torch, "compile"):
        if device.type == "cuda":
            console.print("  Compiling model with torch.compile() (CUDA)...")
            model = torch.compile(model)
        elif device.type == "mps":
            console.print("  Compiling model with torch.compile() (MPS)...")
            model = torch.compile(model)
        elif device.type == "xla":
            console.print("  TPU handles compilation automatically...")

    # ── Optimiser ─────────────────────────────────────────────────────────────
    # Separate weight decay: apply only to weight matrices (not biases or norms)
    # Norm weight vectors are 1-D, weight matrices are 2-D+
    decay_params   = [p for n, p in model.named_parameters()
                      if p.requires_grad and p.dim() >= 2]
    nodecay_params = [p for n, p in model.named_parameters()
                      if p.requires_grad and p.dim() < 2]

    console.print(f"  Weight decay params: {sum(p.numel() for p in decay_params):,}")
    console.print(f"  No-decay params:     {sum(p.numel() for p in nodecay_params):,}")

    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params,   "weight_decay": train_cfg.weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr   = train_cfg.learning_rate,
        betas=(train_cfg.beta1, train_cfg.beta2),
        eps  = train_cfg.eps,
        fused= (device.type == "cuda"),  # fused AdamW ~30% faster
    )

    # GradScaler for fp16 (not needed for bf16 or TPU)
    use_scaler = (train_cfg.mixed_precision == "fp16") and device.type != "xla"
    if device.type != "xla":
        scaler = torch.cuda.amp.GradScaler(enabled=use_scaler)
    else:
        scaler = None

    # ── Resume from checkpoint ────────────────────────────────────────────────
    start_step = 0
    if resume_path:
        console.print(f"\n[yellow]Resuming from {resume_path}[/yellow]")
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        if "optimizer_state" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state"])
        start_step = ckpt.get("step", 0)
        console.print(f"  Resumed at step {start_step:,}")

    # ── Wandb ──────────────────────────────────────────────────────────────────
    if HAS_WANDB:
        wandb.init(
            project = train_cfg.wandb_project,
            name    = train_cfg.wandb_run_name,
            config  = {**model_cfg.to_dict(), **train_cfg.__dict__},
            resume  = "allow" if resume_path else None,
        )

    # ── Checkpointing helpers ─────────────────────────────────────────────────
    os.makedirs(train_cfg.checkpoint_dir, exist_ok=True)

    def save_checkpoint(step: int, is_best: bool = False):
        payload = {
            "model_state":     model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "step":            step,
            "config":          model_cfg.to_dict(),
            "train_config":    train_cfg.__dict__,
        }
        path = os.path.join(train_cfg.checkpoint_dir, f"step_{step:07d}.pt")
        torch.save(payload, path)
        if is_best:
            best_path = os.path.join(train_cfg.checkpoint_dir, "best.pt")
            torch.save(payload, best_path)
        console.print(f"  [dim]Checkpoint saved: {path}[/dim]")

    # ── Training loop ──────────────────────────────────────────────────────────
    console.rule("[bold green]Training Loop")
    model.train()

    train_iter    = iter(train_loader)
    step          = start_step
    accum_loss    = 0.0
    best_val_loss = float("inf")
    t0            = time.time()

    # Create progress bar
    with Progress(
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        TextColumn("({task.completed}/{task.total})"),
        TimeElapsedColumn(),
        TextColumn("•"),
        TimeRemainingColumn(),
        console=console,
    ) as progress:
        train_task = progress.add_task(
            "[cyan]Training", 
            total=train_cfg.total_steps - start_step
        )

        while step < train_cfg.total_steps:

            # ── Learning rate update ──────────────────────────────────────────────
            lr = get_lr(step, train_cfg)
            set_lr(optimizer, lr)

            # ── Gradient accumulation loop ────────────────────────────────────────
            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0

            for micro_step in range(train_cfg.grad_accumulation_steps):
                try:
                    batch = next(train_iter)
                except StopIteration:
                    train_iter = iter(train_loader)
                    batch = next(train_iter)

                input_ids = batch["input_ids"].to(device, non_blocking=(device.type != "xla"))
                labels    = batch["labels"].to(device,    non_blocking=(device.type != "xla"))

                # TPU uses bf16 natively without autocast
                if device.type == "xla":
                    out  = model(input_ids, labels=labels)
                    loss = out["loss"] / train_cfg.grad_accumulation_steps
                else:
                    with torch.autocast(device_type=device.type, dtype=autocast_t):
                        out  = model(input_ids, labels=labels)
                        # Scale loss by accumulation steps (to get mean, not sum)
                        loss = out["loss"] / train_cfg.grad_accumulation_steps

                if use_scaler:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()

                step_loss += loss.item()

            # ── Gradient clipping & optimiser step ───────────────────────────────
            if device.type == "xla":
                # TPU-specific: use xm.clip_gradients and xm.optimizer_step
                if train_cfg.grad_clip > 0:
                    xm.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
                xm.optimizer_step(optimizer)
            else:
                if use_scaler:
                    scaler.unscale_(optimizer)

                grad_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), train_cfg.grad_clip
                ).item()

                if use_scaler:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()

            step += 1
            accum_loss = 0.9 * accum_loss + 0.1 * step_loss  # exponential moving avg
            progress.advance(train_task)

            # ── Logging ───────────────────────────────────────────────────────────
            if step % train_cfg.log_every == 0:
                elapsed = time.time() - t0
                tokens_per_sec = (
                    train_cfg.log_every
                    * train_cfg.batch_size
                    * train_cfg.seq_len
                    * train_cfg.grad_accumulation_steps
                    / elapsed
                )
                t0 = time.time()

                progress.console.print(
                    f"  step {step:7,}  "
                    f"loss {step_loss:.4f}  "
                    f"ema {accum_loss:.4f}  "
                    f"lr {lr:.2e}  "
                    f"gnorm {grad_norm:.3f}  "
                    f"tok/s {tokens_per_sec:,.0f}"
                )

                if HAS_WANDB:
                    wandb.log({
                        "train/loss":         step_loss,
                        "train/loss_ema":     accum_loss,
                        "train/lr":           lr,
                        "train/grad_norm":    grad_norm,
                        "train/tokens_per_s": tokens_per_sec,
                        "step":               step,
                    })

            # ── Evaluation ────────────────────────────────────────────────────────
            if step % train_cfg.eval_every == 0:
                val_metrics = evaluate(model, val_loader, device, autocast_dtype=autocast_t)
                vl = val_metrics["loss"]
                vp = val_metrics["perplexity"]

                progress.console.print(
                    f"  [cyan]EVAL[/cyan] step {step:7,}  "
                    f"val_loss {vl:.4f}  "
                    f"perplexity {vp:.2f}"
                )

                is_best = vl < best_val_loss
                if is_best:
                    best_val_loss = vl
                    progress.console.print(f"  [green]New best val loss: {vl:.4f}[/green]")

                if HAS_WANDB:
                    wandb.log({
                        "val/loss":        vl,
                        "val/perplexity":  vp,
                        "step":            step,
                    })

                if is_best:
                    save_checkpoint(step, is_best=True)

            # ── Save checkpoint ───────────────────────────────────────────────────
            if step % train_cfg.save_every == 0:
                save_checkpoint(step)

    # ── Final checkpoint ───────────────────────────────────────────────────────
    save_checkpoint(step)
    console.rule("[bold green]Training Complete")
    console.print(f"  Best val loss:  {best_val_loss:.4f}")
    console.print(f"  Best perplexity:{math.exp(best_val_loss):.2f}")

    if HAS_WANDB:
        wandb.finish()

    return model


# ─────────────────────────────────────────────────────────────────────────────
# CLI ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Pre-train language model")
    parser.add_argument("--preset",       default="small",
                        choices=list(PRESETS.keys()), help="Model size preset")
    parser.add_argument("--resume",       default=None, help="Path to checkpoint to resume")
    parser.add_argument("--data-path",    default=None, help="Override train data path")
    parser.add_argument("--val-path",     default=None, help="Override val data path")
    parser.add_argument("--tokenizer",    default=None, help="Override tokenizer path")
    parser.add_argument("--batch-size",   type=int, default=None)
    parser.add_argument("--seq-len",      type=int, default=None)
    parser.add_argument("--total-steps",  type=int, default=None)
    parser.add_argument("--lr",           type=float, default=None)
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument("--wandb-run",    default=None)
    args = parser.parse_args()

    model_cfg = PRESETS[args.preset]
    train_cfg = TrainingConfig()

    # Apply CLI overrides
    if args.data_path:    train_cfg.data_path        = args.data_path
    if args.val_path:     train_cfg.val_data_path     = args.val_path
    if args.tokenizer:    train_cfg.tokenizer_path    = args.tokenizer
    if args.batch_size:   train_cfg.batch_size        = args.batch_size
    if args.seq_len:      train_cfg.seq_len           = args.seq_len
    if args.total_steps:  train_cfg.total_steps       = args.total_steps
    if args.lr:           train_cfg.learning_rate     = args.lr
    if args.checkpoint_dir: train_cfg.checkpoint_dir  = args.checkpoint_dir
    if args.wandb_run:    train_cfg.wandb_run_name    = args.wandb_run

    # Update vocab_size from tokenizer if available
    if os.path.exists(train_cfg.tokenizer_path):
        from tokenizer.tokenizer import MyTokenizer
        tok = MyTokenizer(train_cfg.tokenizer_path)
        model_cfg.vocab_size = tok.vocab_size
        console.print(f"  Vocab size from tokenizer: {tok.vocab_size:,}")

    train(model_cfg, train_cfg, resume_path=args.resume)


if __name__ == "__main__":
    main()
