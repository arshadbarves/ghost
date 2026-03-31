"""
sft/train_sft.py — Supervised Fine-Tuning on instruction-following data.

Loads the pre-trained model and fine-tunes it on curated
instruction-response pairs. After SFT, the model knows how to follow
instructions and hold conversations. RLHF (Part 11) then further refines it.

Key differences from pre-training:
  - Much smaller dataset (thousands, not billions of examples)
  - Much lower learning rate (2e-5 vs 3e-4)
  - Only 1–3 epochs (not millions of steps)
  - Loss only on assistant turns (user/system tokens masked with -100)

Usage:
    python -m sft.train_sft \
        --pretrained-ckpt ./checkpoints/pretrain/best.pt \
        --dataset OpenAssistant/oasst2 \
        --output-dir ./checkpoints/sft
"""

from __future__ import annotations
import argparse
import math
import os
import time

import torch
from torch.utils.data import DataLoader, random_split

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

from config import ModelConfig, SFTConfig
from model.gpt import LanguageModel
from tokenizer.tokenizer import MyTokenizer
from sft.dataset import SFTDataset, sft_collate_fn
from train import get_lr, set_lr, evaluate
from rich.console import Console

console = Console()


def train_sft(cfg: SFTConfig):
    """
    Main SFT training function.

    Args:
        cfg: SFTConfig with all training hyperparameters
    """
    if torch.cuda.is_available():
        device = torch.device("cuda")
        console.print("  [green]Using CUDA GPU[/green]")
    elif HAS_TPU:
        device = xm.xla_device()
        console.print("  [green]Using TPU (Google Colab)[/green]")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        console.print("  [green]Using Apple MPS GPU[/green]")
    else:
        device = torch.device("cpu")
        console.print("  [yellow]Using CPU[/yellow]")
    dtype_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "no": torch.float32}
    autocast_t = dtype_map.get(cfg.mixed_precision, torch.bfloat16)

    console.rule("[bold blue]Supervised Fine-Tuning")

    # ── Load tokenizer ────────────────────────────────────────────────────────
    tokenizer = MyTokenizer(cfg.tokenizer_path)
    console.print(f"  Tokenizer:  {tokenizer}")

    # ── Load pre-trained model ────────────────────────────────────────────────
    console.print(f"  Loading pre-trained model from: {cfg.pretrained_ckpt}")
    model = LanguageModel.load(cfg.pretrained_ckpt, device=str(device))
    console.print(f"  Model:      {model}")

    # ── Dataset ───────────────────────────────────────────────────────────────
    train_ds = SFTDataset(
        tokenizer    = tokenizer,
        max_seq_len  = cfg.max_seq_len,
        split        = cfg.dataset_split,
        dataset_name = cfg.dataset_name,
    )
    val_ds = SFTDataset(
        tokenizer    = tokenizer,
        max_seq_len  = cfg.max_seq_len,
        split        = cfg.val_split if cfg.val_split else "validation",
        dataset_name = cfg.dataset_name,
    )

    collate = lambda b: sft_collate_fn(b, pad_id=tokenizer.pad_id)

    train_loader = DataLoader(
        train_ds, batch_size=cfg.batch_size,
        shuffle=True,  num_workers=cfg.num_workers,
        pin_memory=True, collate_fn=collate, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.batch_size,
        shuffle=False, num_workers=cfg.num_workers,
        pin_memory=True, collate_fn=collate, drop_last=False,
    )

    console.print(f"  Train batches: {len(train_loader):,}")
    console.print(f"  Val batches:   {len(val_loader):,}")

    # ── Optimiser ─────────────────────────────────────────────────────────────
    decay_params   = [p for n, p in model.named_parameters()
                      if p.requires_grad and p.dim() >= 2]
    nodecay_params = [p for n, p in model.named_parameters()
                      if p.requires_grad and p.dim() < 2]

    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params,   "weight_decay": cfg.weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr   = cfg.learning_rate,
        betas=(0.9, 0.95),
        eps  = 1e-8,
    )

    use_scaler = (cfg.mixed_precision == "fp16")
    scaler     = torch.cuda.amp.GradScaler(enabled=use_scaler)

    # ── Wandb ──────────────────────────────────────────────────────────────────
    if HAS_WANDB:
        wandb.init(
            project=cfg.wandb_project,
            name=cfg.wandb_run_name,
            config=cfg.__dict__,
        )

    os.makedirs(cfg.checkpoint_dir, exist_ok=True)
    best_val_loss = float("inf")

    # ── Training loop ─────────────────────────────────────────────────────────
    console.rule("[bold green]SFT Training Loop")
    model.train()
    step = 0

    # Simple training config for LR schedule
    class _LRCfg:
        def __init__(c):
            c.learning_rate = cfg.learning_rate
            c.min_lr        = cfg.min_lr
            c.warmup_steps  = cfg.warmup_steps
            c.total_steps   = cfg.total_steps
    lr_cfg = _LRCfg()

    while step < cfg.total_steps:
        for batch in train_loader:
            if step >= cfg.total_steps:
                break

            lr = get_lr(step, lr_cfg)
            set_lr(optimizer, lr)
            optimizer.zero_grad(set_to_none=True)

            step_loss = 0.0

            for micro in range(cfg.grad_accumulation_steps):
                try:
                    b = batch if micro == 0 else next(iter(train_loader))
                except StopIteration:
                    break

                input_ids = b["input_ids"].to(device, non_blocking=True)
                labels    = b["labels"].to(device,    non_blocking=True)

                with torch.autocast(device_type=device.type, dtype=autocast_t):
                    out  = model(input_ids, labels=labels)
                    loss = out["loss"] / cfg.grad_accumulation_steps

                if use_scaler:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()

                step_loss += loss.item()

            if use_scaler:
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)

            if use_scaler:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()

            step += 1

            # ── Logging ──────────────────────────────────────────────────────
            if step % cfg.log_every == 0:
                console.print(f"  SFT step {step:5,}  loss {step_loss:.4f}  lr {lr:.2e}")
                if HAS_WANDB:
                    wandb.log({"sft/loss": step_loss, "sft/lr": lr, "step": step})

            # ── Evaluation ────────────────────────────────────────────────────
            if step % cfg.eval_every == 0:
                metrics = evaluate(model, val_loader, device, n_batches=50,
                                   autocast_dtype=autocast_t)
                vl = metrics["loss"]
                console.print(
                    f"  [cyan]SFT EVAL[/cyan] step {step:5,}  "
                    f"val_loss {vl:.4f}  ppl {metrics['perplexity']:.2f}"
                )
                if HAS_WANDB:
                    wandb.log({"sft/val_loss": vl, "step": step})

                if vl < best_val_loss:
                    best_val_loss = vl
                    best_path = os.path.join(cfg.checkpoint_dir, "best.pt")
                    model.save(best_path, extra={"step": step, "val_loss": vl})
                    console.print(f"  [green]Best SFT model saved.[/green]")

            # ── Checkpoint ────────────────────────────────────────────────────
            if step % cfg.save_every == 0:
                path = os.path.join(cfg.checkpoint_dir, f"step_{step:06d}.pt")
                model.save(path, extra={"step": step})

    console.rule("[bold green]SFT Complete")
    if HAS_WANDB:
        wandb.finish()


def main():
    parser = argparse.ArgumentParser(description="Supervised Fine-Tuning")
    parser.add_argument("--pretrained-ckpt", required=True)
    parser.add_argument("--dataset",         default="OpenAssistant/oasst2")
    parser.add_argument("--output-dir",      default="./checkpoints/sft")
    parser.add_argument("--tokenizer",       default="./tokenizer/tokenizer.json")
    parser.add_argument("--max-seq-len",     type=int, default=2048)
    parser.add_argument("--batch-size",      type=int, default=8)
    parser.add_argument("--lr",              type=float, default=2e-5)
    parser.add_argument("--total-steps",     type=int, default=5000)
    args = parser.parse_args()

    cfg = SFTConfig(
        pretrained_ckpt = args.pretrained_ckpt,
        dataset_name    = args.dataset,
        checkpoint_dir  = args.output_dir,
        tokenizer_path  = args.tokenizer,
        max_seq_len     = args.max_seq_len,
        batch_size      = args.batch_size,
        learning_rate   = args.lr,
        total_steps     = args.total_steps,
    )
    train_sft(cfg)


if __name__ == "__main__":
    main()
