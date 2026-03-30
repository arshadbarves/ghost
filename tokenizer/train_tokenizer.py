"""
tokenizer/train_tokenizer.py — Train a BPE tokenizer from scratch.

Byte-Pair Encoding (BPE):
  1. Start with 256 individual bytes as base vocabulary.
  2. Find the most common adjacent byte pair in the corpus.
  3. Merge it into a new token; replace all occurrences.
  4. Repeat until vocab_size reached.

The result: common words become single tokens, rare words are split into
subword pieces. "unhappiness" → ["un", "happi", "ness"].
New words (e.g. "ChatGPT") decompose gracefully.

Usage:
    python -m tokenizer.train_tokenizer \
        --data-path ./data/raw/openwebtext \
        --vocab-size 32000 \
        --output-dir ./tokenizer
"""

from __future__ import annotations
import argparse
import os
from pathlib import Path
from typing import Iterator

from tokenizers import (
    Tokenizer,
    models,
    trainers,
    pre_tokenizers,
    decoders,
    normalizers,
)
from datasets import load_from_disk, load_dataset
from rich.console import Console
from rich.progress import track

console = Console()


SPECIAL_TOKENS = [
    "<unk>",    # 0 — unknown token (fallback for unseen bytes)
    "<pad>",    # 1 — padding (fill short sequences in a batch)
    "<bos>",    # 2 — beginning of sequence
    "<eos>",    # 3 — end of sequence
    "<sep>",    # 4 — separator (between system/user/assistant turns)
    "<|system|>",     # 5
    "<|user|>",       # 6
    "<|assistant|>",  # 7
    "<|end|>",        # 8
]


def stream_corpus(data_path: str, batch_size: int = 1_000) -> Iterator[list[str]]:
    """
    Yield batches of text strings from a HuggingFace dataset on disk
    or from a text file.

    This streams in batches to avoid loading the entire dataset into RAM.
    """
    if os.path.isdir(data_path):
        try:
            dataset = load_from_disk(data_path)
        except Exception:
            dataset = load_dataset("text", data_files=str(Path(data_path) / "*.txt"),
                                   split="train")
        key = "text" if "text" in dataset.column_names else dataset.column_names[0]
        for i in range(0, len(dataset), batch_size):
            batch = dataset[i : i + batch_size][key]
            yield [t for t in batch if isinstance(t, str) and len(t) > 0]
    else:
        # Plain text file
        batch: list[str] = []
        with open(data_path, encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if line:
                    batch.append(line)
                if len(batch) >= batch_size:
                    yield batch
                    batch = []
        if batch:
            yield batch


def train_bpe_tokenizer(
    data_path: str,
    vocab_size: int = 32_000,
    output_dir: str = "./tokenizer",
    batch_size: int = 1_000,
) -> Tokenizer:
    """
    Train a BPE tokenizer on the given corpus.

    Args:
        data_path: Path to HuggingFace dataset directory or text file
        vocab_size: Target vocabulary size (32K is standard)
        output_dir: Where to save the tokenizer files
        batch_size: Streaming batch size (for memory efficiency)

    Returns:
        Trained Tokenizer object
    """
    console.rule("[bold blue]Training BPE Tokenizer")
    console.print(f"  Data:       {data_path}")
    console.print(f"  Vocab size: {vocab_size:,}")
    console.print(f"  Output:     {output_dir}")

    # ── 1. Create BPE model ───────────────────────────────────────────────────
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))

    # ── 2. Normaliser — Unicode NFC normalisation only (keep punctuation) ─────
    tokenizer.normalizer = normalizers.NFC()

    # ── 3. Pre-tokeniser — ByteLevel splits on spaces/punctuation ────────────
    # add_prefix_space=False: don't add space before first word
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)

    # ── 4. Decoder — reverses ByteLevel encoding ─────────────────────────────
    tokenizer.decoder = decoders.ByteLevel()

    # ── 5. Configure trainer ──────────────────────────────────────────────────
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=SPECIAL_TOKENS,
        min_frequency=2,                               # ignore pairs appearing < 2×
        show_progress=True,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),  # start from all 256 bytes
    )

    # ── 6. Train ──────────────────────────────────────────────────────────────
    console.print("\n[yellow]Starting training...[/yellow]")
    tokenizer.train_from_iterator(
        stream_corpus(data_path, batch_size),
        trainer=trainer,
    )

    # ── 7. Save ───────────────────────────────────────────────────────────────
    os.makedirs(output_dir, exist_ok=True)
    tokenizer_path = os.path.join(output_dir, "tokenizer.json")
    tokenizer.save(tokenizer_path)

    actual_vocab = tokenizer.get_vocab_size()
    console.print(f"\n[green]✓ Tokenizer saved to:[/green] {tokenizer_path}")
    console.print(f"  Vocabulary size: {actual_vocab:,}")

    # ── 8. Quick smoke test ───────────────────────────────────────────────────
    _smoke_test(tokenizer)

    return tokenizer


def _smoke_test(tokenizer: Tokenizer):
    """Verify the tokenizer works correctly on a few examples."""
    console.rule("[dim]Smoke Test")
    tests = [
        "Hello, world!",
        "The quick brown fox jumps over the lazy dog.",
        "def fibonacci(n):\n    return n if n <= 1 else fibonacci(n-1) + fibonacci(n-2)",
        "Paris is the capital of France.",
        "∑(x²) = n(n+1)(2n+1)/6",
    ]
    all_pass = True
    for text in tests:
        ids    = tokenizer.encode(text).ids
        decoded = tokenizer.decode(ids)
        ok     = decoded.replace("▁", " ").strip() == text.strip() or decoded == text
        status = "[green]PASS[/green]" if ok else "[red]FAIL[/red]"
        console.print(f"  {status}  {repr(text[:40])}  →  {len(ids)} tokens")
        if not ok:
            console.print(f"       decoded: {repr(decoded)}")
            all_pass = False

    if all_pass:
        console.print("\n[green]All smoke tests passed.[/green]")
    else:
        console.print("\n[yellow]Some tests failed — review decoder config.[/yellow]")


def main():
    parser = argparse.ArgumentParser(description="Train BPE tokenizer from scratch")
    parser.add_argument("--data-path",  required=True, help="Path to dataset directory or text file")
    parser.add_argument("--vocab-size", type=int, default=32_000, help="Target vocabulary size")
    parser.add_argument("--output-dir", default="./tokenizer", help="Output directory")
    parser.add_argument("--batch-size", type=int, default=1_000, help="Streaming batch size")
    args = parser.parse_args()

    train_bpe_tokenizer(
        data_path=args.data_path,
        vocab_size=args.vocab_size,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
