#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# scripts/train_multi_gpu.sh — Launch pre-training on multiple GPUs.
#
# Uses HuggingFace Accelerate for DDP (Distributed Data Parallel).
# DDP copies the model to each GPU and splits the batch across them.
# All-reduce synchronises gradients after each backward pass.
#
# Setup (run once):
#   accelerate config
#     → select "This machine"
#     → select "multi-GPU"
#     → enter number of GPUs
#     → select BF16
#
# Then run this script.
# ─────────────────────────────────────────────────────────────────────────────

set -euo pipefail

N_GPUS=${N_GPUS:-4}      # override with: N_GPUS=8 ./scripts/train_multi_gpu.sh
PRESET=${PRESET:-medium}

echo "Launching on $N_GPUS GPUs, model=$PRESET"

accelerate launch \
    --num_processes "$N_GPUS" \
    --mixed_precision bf16 \
    --dynamo_backend no \
    train.py \
        --preset        "$PRESET" \
        --data-path     "./data/tokenized/train.bin" \
        --val-path      "./data/tokenized/val.bin" \
        --tokenizer     "./tokenizer/tokenizer.json" \
        --batch-size    16 \
        --seq-len       2048 \
        --total-steps   200000 \
        --checkpoint-dir "./checkpoints/pretrain_multigpu"
