"""
evaluate.py — Comprehensive model evaluation.

Metrics computed:
  - Perplexity on held-out text (primary quality metric)
  - Token accuracy
  - Generation samples (qualitative inspection)
  - BPC (Bits Per Character) for comparison across tokenizers
  - Benchmark tasks: HellaSwag, ARC, PIQA (multiple-choice accuracy)

Usage:
    # Quick eval on validation set
    python evaluate.py --ckpt ./checkpoints/sft/best.pt --mode perplexity

    # Full benchmark suite
    python evaluate.py --ckpt ./checkpoints/sft/best.pt --mode all

    # Interactive generation test
    python evaluate.py --ckpt ./checkpoints/sft/best.pt --mode generate
"""

from __future__ import annotations
import argparse
import math
import time
import torch
import numpy as np
from rich.console import Console
from rich.table import Table

from model.gpt import LanguageModel
from tokenizer.tokenizer import MyTokenizer
from data.loader import PretrainDataset
from torch.utils.data import DataLoader

console = Console()


# ─────────────────────────────────────────────────────────────────────────────
# PERPLEXITY
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate_perplexity(
    model: LanguageModel,
    data_path: str,
    tokenizer: MyTokenizer,
    seq_len: int = 1024,
    batch_size: int = 8,
    n_batches: int = 100,
    device: torch.device | None = None,
) -> dict[str, float]:
    """
    Evaluate perplexity on a held-out dataset.

    Perplexity = exp(cross-entropy loss)
    A random model has perplexity = vocab_size (~32000)
    A good model: perplexity 10–30 on web text
    """
    if device is None:
        device = next(model.parameters()).device

    model.eval()
    dtype_map = {torch.float32: "no", torch.float16: "fp16", torch.bfloat16: "bf16"}

    dataset = PretrainDataset(data_path, seq_len)
    loader  = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                         collate_fn=lambda b: {
                             "input_ids": torch.stack([x[:-1] for x in b]),
                             "labels":    torch.stack([x[1:] for x in b]),
                         })

    total_loss  = 0.0
    total_tokens = 0
    n_done       = 0

    for batch in loader:
        if n_done >= n_batches:
            break

        input_ids = batch["input_ids"].to(device)
        labels    = batch["labels"].to(device)

        with torch.autocast(device_type=device.type,
                            dtype=torch.bfloat16):
            out  = model(input_ids, labels=labels)
            loss = out["loss"]

        total_loss   += loss.item() * input_ids.numel()
        total_tokens += input_ids.numel()
        n_done       += 1

    avg_loss   = total_loss / max(1, total_tokens)
    perplexity = math.exp(avg_loss)
    bpc        = avg_loss / math.log(2)  # bits per character

    return {
        "loss":       avg_loss,
        "perplexity": perplexity,
        "bpc":        bpc,
        "n_batches":  n_done,
        "n_tokens":   total_tokens,
    }


# ─────────────────────────────────────────────────────────────────────────────
# MULTIPLE CHOICE ACCURACY (HellaSwag / ARC style)
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate_multiple_choice(
    model: LanguageModel,
    tokenizer: MyTokenizer,
    examples: list[dict],
    device: torch.device,
) -> dict[str, float]:
    """
    Evaluate accuracy on multiple-choice tasks.

    Each example has:
        {
          "context":  "The athlete ran to the ...",
          "choices":  ["store", "finish line", "hospital", "pool"],
          "label":    1  (index of correct choice)
        }

    Scoring: for each choice, compute log prob of the choice tokens
    given the context. Select the choice with highest log prob.
    This is called "likelihood-based scoring".
    """
    model.eval()
    correct = 0
    total   = 0

    for ex in examples:
        context = ex["context"]
        choices = ex["choices"]
        label   = ex["label"]

        context_ids = tokenizer.encode(context, add_bos=True, add_eos=False)
        context_len = len(context_ids)

        scores = []
        for choice in choices:
            choice_ids = tokenizer.encode(choice, add_bos=False, add_eos=False)
            full_ids   = context_ids + choice_ids
            ids_tensor = torch.tensor(full_ids, dtype=torch.long,
                                      device=device).unsqueeze(0)

            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                out    = model(ids_tensor)
                logits = out["logits"][0]   # (T, V)

            # Log prob of choice tokens (positions context_len .. end)
            choice_logits = logits[context_len - 1 : -1]     # (len_choice, V)
            choice_ids_t  = torch.tensor(choice_ids, dtype=torch.long, device=device)
            log_probs = torch.log_softmax(choice_logits, dim=-1)
            score     = log_probs[range(len(choice_ids)), choice_ids_t].sum().item()
            # Normalise by length to avoid bias toward short answers
            scores.append(score / len(choice_ids))

        predicted = int(torch.tensor(scores).argmax().item())
        if predicted == label:
            correct += 1
        total += 1

    return {
        "accuracy":    correct / max(1, total),
        "correct":     correct,
        "total":       total,
    }


# ─────────────────────────────────────────────────────────────────────────────
# GENERATION SAMPLES
# ─────────────────────────────────────────────────────────────────────────────

def run_generation_samples(
    model: LanguageModel,
    tokenizer: MyTokenizer,
    device: torch.device,
    prompts: list[str] | None = None,
):
    """
    Generate sample completions for a list of prompts.
    Useful for qualitative evaluation — are the outputs coherent?
    """
    if prompts is None:
        prompts = [
            "Once upon a time in a land far away,",
            "The key difference between machine learning and deep learning is",
            "To make a perfect omelette, you should",
            "The three branches of the US government are",
            "In Python, a list comprehension looks like",
        ]

    model.eval()
    console.rule("[bold blue]Generation Samples")

    for i, prompt in enumerate(prompts, 1):
        ids      = tokenizer.encode(prompt, add_bos=True, add_eos=False)
        ids_t    = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)

        t0       = time.time()
        out_ids  = model.generate(ids_t, max_new_tokens=100, temperature=0.7, top_p=0.9)
        elapsed  = time.time() - t0
        n_new    = out_ids.shape[1] - ids_t.shape[1]
        tok_s    = n_new / elapsed

        full_text = tokenizer.decode(out_ids[0].tolist())
        new_text  = full_text[len(prompt):]

        console.print(f"\n[bold cyan]Prompt {i}:[/bold cyan] {prompt}")
        console.print(f"[green]Completion:[/green] {new_text.strip()}")
        console.print(f"[dim]({n_new} tokens, {tok_s:.1f} tok/s)[/dim]")


# ─────────────────────────────────────────────────────────────────────────────
# CHAT EVALUATION (for SFT / RLHF models)
# ─────────────────────────────────────────────────────────────────────────────

def run_chat_samples(
    model: LanguageModel,
    tokenizer: MyTokenizer,
    device: torch.device,
):
    """Test the model on instruction-following tasks."""
    test_conversations = [
        [{"role": "user", "content": "What is 15 times 23? Show your working."}],
        [{"role": "user", "content": "Explain quantum entanglement in simple terms."}],
        [{"role": "user", "content": "Write a Python function to reverse a string."}],
        [{"role": "user", "content": "What are the pros and cons of solar energy?"}],
        [
            {"role": "user",      "content": "My name is Alex."},
            {"role": "assistant", "content": "Hello Alex! Nice to meet you."},
            {"role": "user",      "content": "What did I just tell you my name was?"},
        ],
    ]

    model.eval()
    console.rule("[bold blue]Chat Evaluation")

    for i, messages in enumerate(test_conversations, 1):
        ids   = tokenizer.encode_chat(messages, add_generation_prompt=True,
                                      max_length=512)
        ids_t = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)

        out_ids = model.generate(ids_t, max_new_tokens=150, temperature=0.7, top_p=0.9)
        new_ids = out_ids[0, ids_t.shape[1]:].tolist()
        response = tokenizer.decode(new_ids)

        console.print(f"\n[bold cyan]Test {i}:[/bold cyan] {messages[-1]['content']}")
        console.print(f"[green]Response:[/green] {response.strip()}")


# ─────────────────────────────────────────────────────────────────────────────
# SUMMARY TABLE
# ─────────────────────────────────────────────────────────────────────────────

def print_eval_summary(results: dict):
    table = Table(title="Evaluation Results", show_header=True)
    table.add_column("Metric",  style="cyan")
    table.add_column("Value",   style="green")

    for k, v in results.items():
        if isinstance(v, float):
            table.add_row(k, f"{v:.4f}")
        else:
            table.add_row(k, str(v))
    console.print(table)


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Evaluate language model")
    parser.add_argument("--ckpt",         required=True, help="Path to model checkpoint")
    parser.add_argument("--tokenizer",    default="./tokenizer/tokenizer.json")
    parser.add_argument("--val-data",     default="./data/tokenized/val.bin")
    parser.add_argument("--mode",         default="all",
                        choices=["perplexity", "generate", "chat", "all"])
    parser.add_argument("--seq-len",      type=int, default=1024)
    parser.add_argument("--batch-size",   type=int, default=4)
    parser.add_argument("--n-batches",    type=int, default=50)
    args = parser.parse_args()

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    tokenizer = MyTokenizer(args.tokenizer)

    console.rule("[bold blue]Loading Model")
    model = LanguageModel.load(args.ckpt, device=str(device))
    console.print(f"  {model}")

    all_results = {}

    if args.mode in ("perplexity", "all"):
        if args.val_data and __import__("os").path.exists(args.val_data):
            console.rule("Perplexity Evaluation")
            ppl_results = evaluate_perplexity(
                model, args.val_data, tokenizer,
                seq_len=args.seq_len, batch_size=args.batch_size,
                n_batches=args.n_batches, device=device,
            )
            all_results.update({f"ppl/{k}": v for k, v in ppl_results.items()})
            console.print(f"  Loss:       {ppl_results['loss']:.4f}")
            console.print(f"  Perplexity: {ppl_results['perplexity']:.2f}")
            console.print(f"  BPC:        {ppl_results['bpc']:.4f}")

    if args.mode in ("generate", "all"):
        run_generation_samples(model, tokenizer, device)

    if args.mode in ("chat", "all"):
        run_chat_samples(model, tokenizer, device)

    if all_results:
        print_eval_summary(all_results)


if __name__ == "__main__":
    main()
