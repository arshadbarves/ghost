# 🤖 myLLM — Build Your Own Claude-like LLM from Scratch

A fully production-ready implementation of a decoder-only Transformer language model,
complete with pre-training, SFT, RLHF, and a FastAPI inference server.

---

## 📁 Project Structure

```
myLLM/
├── config.py                   # All hyperparameters (model + training)
├── train.py                    # Pre-training loop
├── evaluate.py                 # Evaluation (perplexity, generation, benchmarks)
├── serve.py                    # FastAPI inference server (OpenAI-compatible)
├── requirements.txt
│
├── model/                      # Core model architecture
│   ├── embeddings.py           # TokenEmbedding + RoPE positional encoding
│   ├── attention.py            # Grouped Query Attention (GQA)
│   ├── ffn.py                  # SwiGLU Feed-Forward Network
│   ├── block.py                # TransformerBlock + RMSNorm
│   └── gpt.py                  # Full LanguageModel (forward + generate)
│
├── tokenizer/
│   ├── train_tokenizer.py      # Train BPE tokenizer from scratch
│   └── tokenizer.py            # Tokenizer wrapper with chat formatting
│
├── data/
│   ├── download.py             # Download HuggingFace datasets
│   ├── clean.py                # Text cleaning and filtering pipeline
│   ├── tokenize_data.py        # Tokenize to binary .bin files
│   └── loader.py               # Fast memory-mapped DataLoader
│
├── sft/
│   ├── dataset.py              # SFT dataset (OpenAssistant, Alpaca, ShareGPT)
│   └── train_sft.py            # Supervised Fine-Tuning training loop
│
├── rlhf/
│   ├── reward_model.py         # Reward model + preference dataset + training
│   └── train_rlhf.py           # PPO trainer + full RLHF loop
│
└── scripts/
    ├── run_pipeline.sh         # Full pipeline: data → tokenizer → train → deploy
    ├── train_multi_gpu.sh      # Multi-GPU training with Accelerate
    ├── interactive_chat.py     # Terminal chat interface
    └── count_params.py         # Model size and memory analysis
```

---

## 🚀 Quick Start

### 1. Install dependencies
```bash
conda create -n myLLM python=3.11 -y
conda activate myLLM
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

### 2. Verify everything works
```bash
python scripts/count_params.py
```

### 3. Run the full pipeline
```bash
chmod +x scripts/run_pipeline.sh
./scripts/run_pipeline.sh
```

### 4. Or run steps individually:

```bash
# Download data
python -m data.download --dataset wikitext --output ./data/raw

# Train tokenizer
python -m tokenizer.train_tokenizer \
    --data-path ./data/raw/wikitext \
    --vocab-size 32000 \
    --output-dir ./tokenizer

# Tokenize data
python -m data.tokenize_data \
    --input ./data/raw/wikitext \
    --output ./data/tokenized \
    --tokenizer ./tokenizer/tokenizer.json

# Pre-train (tiny model for testing)
python train.py --preset tiny --total-steps 1000

# SFT
python -m sft.train_sft \
    --pretrained-ckpt ./checkpoints/pretrain/best.pt \
    --dataset OpenAssistant/oasst2

# Evaluate
python evaluate.py --ckpt ./checkpoints/sft/best.pt --mode all

# Start server
python serve.py --ckpt ./checkpoints/sft/best.pt --port 8000

# Chat in terminal
python scripts/interactive_chat.py --ckpt ./checkpoints/sft/best.pt
```

---

## 🏗️ Architecture

| Component | Implementation |
|-----------|---------------|
| Positional encoding | Rotary Position Encoding (RoPE) |
| Attention | Grouped Query Attention (GQA) |
| Activation | SwiGLU |
| Normalisation | RMSNorm (pre-norm) |
| Residual | Standard skip connections |
| Initialisation | GPT-style (std=0.02, scaled residuals) |
| Fine-tuning | SFT → Reward Model → PPO |

## 📐 Model Presets

| Preset | Params | d_model | Layers | Heads | VRAM (bf16) |
|--------|--------|---------|--------|-------|-------------|
| tiny   | ~25M   | 512     | 6      | 8     | ~1 GB       |
| small  | ~125M  | 768     | 12     | 12    | ~2 GB       |
| medium | ~350M  | 1024    | 24     | 16    | ~6 GB       |
| large  | ~1.3B  | 2048    | 24     | 16    | ~24 GB      |
| xl     | ~7B    | 4096    | 32     | 32    | ~80 GB      |
| xxl    | ~13B   | 5120    | 40     | 40    | ~160 GB     |

## 🧪 Testing the API

```bash
# Health check
curl http://localhost:8000/health

# Chat completion
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "myLLM",
    "messages": [{"role": "user", "content": "Explain RoPE in one sentence."}],
    "max_tokens": 100,
    "temperature": 0.7
  }'

# Streaming
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "myLLM", "messages": [{"role": "user", "content": "Count to 5"}], "stream": true}'
```

## 💡 Key Design Decisions

- **RoPE** over learned positional embeddings: better length generalisation
- **GQA** over MHA: 2-4× faster inference, minimal quality loss
- **SwiGLU** over GELU FFN: consistent +0.1-0.3 ppl improvement at all scales
- **RMSNorm** over LayerNorm: simpler, equally effective
- **Pre-norm** over post-norm: more stable training for deep networks
- **Weight tying**: embedding and lm_head share weights (-100M params, better quality)
- **BF16** over FP16: wider dynamic range, no loss scaling needed on A100/H100

## 📚 Further Reading

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) — Original Transformer
- [LLaMA: Open Foundation Models](https://arxiv.org/abs/2302.13971) — Architecture reference
- [Training language models to follow instructions](https://arxiv.org/abs/2203.02155) — InstructGPT / RLHF
- [Chinchilla Scaling Laws](https://arxiv.org/abs/2203.15556) — Optimal training budget
- [Flash Attention 2](https://arxiv.org/abs/2307.08691) — Fast attention kernels
- [Constitutional AI](https://arxiv.org/abs/2212.08073) — Anthropic's alignment approach

---
*Built for learning. Every line documented. Every choice explained.*
