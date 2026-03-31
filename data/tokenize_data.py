"""
data/tokenize_data.py — Tokenize cleaned text and write binary .bin files.

The .bin format stores raw uint16 token IDs packed sequentially.
This is much faster to read during training than re-tokenizing on the fly.

Format: [token_0, token_1, ..., token_N] as np.uint16 array saved with np.memmap
This is identical to nanoGPT's data format.

Usage:
    python -m data.tokenize_data \
        --input  ./data/processed/openwebtext \
        --output ./data/tokenized \
        --tokenizer ./tokenizer/tokenizer.json \
        --val-fraction 0.005
"""

from __future__ import annotations
import argparse
import os
import numpy as np
from pathlib import Path
from multiprocessing import Pool, cpu_count

from datasets import load_from_disk
from rich.console import Console
from rich.progress import Progress, BarColumn, TextColumn, TimeRemainingColumn

console = Console()


def tokenize_document(args_tuple: tuple) -> list[int]:
    """
    Tokenize a single document. This function runs in worker processes.
    Each document is separated by EOS token.
    """
    text, tokenizer_path = args_tuple
    # Import inside worker to avoid pickling issues
    from tokenizer.tokenizer import MyTokenizer
    tok = MyTokenizer(tokenizer_path)
    ids = tok.encode(text, add_bos=False, add_eos=True)
    return ids


def tokenize_and_save(
    input_path: str,
    output_dir: str,
    tokenizer_path: str,
    val_fraction: float = 0.005,
    num_workers: int = 8,
    shard_size: int = int(1e8),  # 100M tokens per shard
):
    """
    Tokenize a dataset and save as binary files for fast training data loading.

    Creates:
        output_dir/train.bin  — training tokens
        output_dir/val.bin    — validation tokens

    Args:
        input_path:    Path to cleaned HuggingFace dataset on disk
        output_dir:    Where to save .bin files
        tokenizer_path: Path to trained tokenizer
        val_fraction:  Fraction of data to use for validation
        num_workers:   Parallel worker processes
        shard_size:    Max tokens per shard file (for very large datasets)
    """
    console.rule("[bold blue]Tokenizing Dataset")
    console.print(f"  Input:      {input_path}")
    console.print(f"  Output:     {output_dir}")
    console.print(f"  Tokenizer:  {tokenizer_path}")
    console.print(f"  Val frac:   {val_fraction:.3f}")
    console.print(f"  Workers:    {num_workers}")

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Load dataset
    dataset = load_from_disk(input_path)
    if hasattr(dataset, "column_names"):
        key = "text" if "text" in dataset.column_names else dataset.column_names[0]
    else:
        dataset = dataset["train"]
        key = "text"

    texts = dataset[key]
    n_total = len(texts)
    n_val   = max(1, int(n_total * val_fraction))
    n_train = n_total - n_val

    console.print(f"  Total docs: {n_total:,}")
    console.print(f"  Train docs: {n_train:,}")
    console.print(f"  Val docs:   {n_val:,}\n")

    splits = {
        "train": texts[:n_train],
        "val":   texts[n_train:],
    }

    for split_name, split_texts in splits.items():
        console.print(f"[yellow]Processing {split_name} split...[/yellow]")
        args = [(t, tokenizer_path) for t in split_texts]

        all_ids = []
        with Progress(
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            TextColumn("({task.completed}/{task.total})"),
            TimeRemainingColumn(),
            console=console,
        ) as progress:
            task = progress.add_task(f"Tokenizing {split_name}", total=len(split_texts))
            with Pool(num_workers) as pool:
                for ids in pool.imap(tokenize_document, args, chunksize=64):
                    all_ids.extend(ids)
                    progress.advance(task)

        n_tokens = len(all_ids)
        console.print(f"  Tokens: {n_tokens:,}  ({n_tokens / 1e9:.2f}B)")

        # Save as uint16 numpy array (saves space; vocab_size ≤ 65535)
        arr  = np.array(all_ids, dtype=np.uint16)
        path = os.path.join(output_dir, f"{split_name}.bin")
        arr.tofile(path)
        file_size_gb = arr.nbytes / 1e9
        console.print(f"  Saved: {path}  ({file_size_gb:.2f} GB)\n")

    console.print("[green]✓ Tokenization complete.[/green]")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",        required=True)
    parser.add_argument("--output",       required=True)
    parser.add_argument("--tokenizer",    required=True)
    parser.add_argument("--val-fraction", type=float, default=0.005)
    parser.add_argument("--workers",      type=int, default=min(8, cpu_count()))
    args = parser.parse_args()

    tokenize_and_save(
        input_path=args.input,
        output_dir=args.output,
        tokenizer_path=args.tokenizer,
        val_fraction=args.val_fraction,
        num_workers=args.workers,
    )


if __name__ == "__main__":
    main()
