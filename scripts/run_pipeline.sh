#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# scripts/run_pipeline.sh — Full pipeline from raw data to deployed model.
#
# Run this script step by step (comment out steps you've already completed).
# Set PRESET to the model size you want: tiny | small | medium | large | xl
#
# Usage:
#   chmod +x scripts/run_pipeline.sh
#   ./scripts/run_pipeline.sh
# ─────────────────────────────────────────────────────────────────────────────

set -euo pipefail

# ── Configuration ─────────────────────────────────────────────────────────────
PRESET="small"              # Model size: tiny/small/medium/large/xl
DATASET="openwebtext"       # Dataset: wikitext / openwebtext / c4 / fineweb
VOCAB_SIZE=32000
SEQ_LEN=1024
BATCH_SIZE=16
GRAD_ACCUM=4
TOTAL_STEPS=100000

DATA_DIR="./data"
TOKENIZER_DIR="./tokenizer"
CHECKPOINT_DIR="./checkpoints"
LOG_DIR="./logs"

mkdir -p "$DATA_DIR" "$TOKENIZER_DIR" "$CHECKPOINT_DIR" "$LOG_DIR"

echo "══════════════════════════════════════════════════════════"
echo "  myLLM Full Pipeline"
echo "  Model:   $PRESET"
echo "  Dataset: $DATASET"
echo "══════════════════════════════════════════════════════════"


# ── STEP 1: Download dataset ──────────────────────────────────────────────────
echo ""
echo "▶ STEP 1: Downloading dataset..."
python -m data.download \
    --dataset "$DATASET" \
    --output  "$DATA_DIR/raw"
echo "✓ Dataset downloaded."


# ── STEP 2: Clean dataset ─────────────────────────────────────────────────────
echo ""
echo "▶ STEP 2: Cleaning dataset..."
python -m data.clean \
    --input   "$DATA_DIR/raw/$DATASET" \
    --output  "$DATA_DIR/processed/$DATASET" \
    --workers "$(nproc)"
echo "✓ Dataset cleaned."


# ── STEP 3: Train tokenizer ───────────────────────────────────────────────────
echo ""
echo "▶ STEP 3: Training BPE tokenizer..."
python -m tokenizer.train_tokenizer \
    --data-path  "$DATA_DIR/processed/$DATASET" \
    --vocab-size "$VOCAB_SIZE" \
    --output-dir "$TOKENIZER_DIR"
echo "✓ Tokenizer trained."


# ── STEP 4: Tokenize dataset ──────────────────────────────────────────────────
echo ""
echo "▶ STEP 4: Tokenizing dataset to binary files..."
python -m data.tokenize_data \
    --input      "$DATA_DIR/processed/$DATASET" \
    --output     "$DATA_DIR/tokenized" \
    --tokenizer  "$TOKENIZER_DIR/tokenizer.json" \
    --val-fraction 0.005 \
    --workers    "$(nproc)"
echo "✓ Dataset tokenized."


# ── STEP 5: Pre-training ──────────────────────────────────────────────────────
echo ""
echo "▶ STEP 5: Pre-training ($PRESET model)..."
python train.py \
    --preset       "$PRESET" \
    --data-path    "$DATA_DIR/tokenized/train.bin" \
    --val-path     "$DATA_DIR/tokenized/val.bin" \
    --tokenizer    "$TOKENIZER_DIR/tokenizer.json" \
    --batch-size   "$BATCH_SIZE" \
    --seq-len      "$SEQ_LEN" \
    --total-steps  "$TOTAL_STEPS" \
    --checkpoint-dir "$CHECKPOINT_DIR/pretrain" \
    2>&1 | tee "$LOG_DIR/pretrain.log"
echo "✓ Pre-training complete."


# ── STEP 6: Evaluate pre-trained model ───────────────────────────────────────
echo ""
echo "▶ STEP 6: Evaluating pre-trained model..."
python evaluate.py \
    --ckpt      "$CHECKPOINT_DIR/pretrain/best.pt" \
    --tokenizer "$TOKENIZER_DIR/tokenizer.json" \
    --val-data  "$DATA_DIR/tokenized/val.bin" \
    --mode      perplexity
echo "✓ Pre-training evaluation done."


# ── STEP 7: Supervised Fine-Tuning ───────────────────────────────────────────
echo ""
echo "▶ STEP 7: Supervised Fine-Tuning..."
python -m sft.train_sft \
    --pretrained-ckpt "$CHECKPOINT_DIR/pretrain/best.pt" \
    --dataset         "OpenAssistant/oasst2" \
    --output-dir      "$CHECKPOINT_DIR/sft" \
    --tokenizer       "$TOKENIZER_DIR/tokenizer.json" \
    --total-steps     5000 \
    2>&1 | tee "$LOG_DIR/sft.log"
echo "✓ SFT complete."


# ── STEP 8: Train Reward Model ───────────────────────────────────────────────
echo ""
echo "▶ STEP 8: Training Reward Model..."
python -c "
from config import RLHFConfig
from rlhf.reward_model import train_reward_model
cfg = RLHFConfig(
    sft_ckpt='$CHECKPOINT_DIR/sft/best.pt',
    rm_checkpoint_dir='$CHECKPOINT_DIR/reward_model',
    tokenizer_path='$TOKENIZER_DIR/tokenizer.json',
)
train_reward_model(cfg)
" 2>&1 | tee "$LOG_DIR/reward_model.log"
echo "✓ Reward model training complete."


# ── STEP 9: RLHF with PPO ────────────────────────────────────────────────────
echo ""
echo "▶ STEP 9: RLHF training with PPO..."
python -m rlhf.train_rlhf \
    --sft-ckpt   "$CHECKPOINT_DIR/sft/best.pt" \
    --rm-ckpt    "$CHECKPOINT_DIR/reward_model/best.pt" \
    --output-dir "$CHECKPOINT_DIR/rlhf" \
    --tokenizer  "$TOKENIZER_DIR/tokenizer.json" \
    2>&1 | tee "$LOG_DIR/rlhf.log"
echo "✓ RLHF complete."


# ── STEP 10: Final evaluation ─────────────────────────────────────────────────
echo ""
echo "▶ STEP 10: Final evaluation of aligned model..."
python evaluate.py \
    --ckpt      "$CHECKPOINT_DIR/rlhf/best.pt" \
    --tokenizer "$TOKENIZER_DIR/tokenizer.json" \
    --mode      all
echo "✓ Final evaluation done."


# ── STEP 11: Launch inference server ─────────────────────────────────────────
echo ""
echo "▶ STEP 11: Starting inference server..."
echo "   Model will be available at: http://localhost:8000"
echo "   API docs at: http://localhost:8000/docs"
python serve.py \
    --ckpt      "$CHECKPOINT_DIR/rlhf/best.pt" \
    --tokenizer "$TOKENIZER_DIR/tokenizer.json" \
    --port      8000

echo ""
echo "══════════════════════════════════════════════════════════"
echo "  Pipeline complete!"
echo "══════════════════════════════════════════════════════════"
