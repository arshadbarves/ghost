"""
data/clean.py — Data cleaning and filtering pipeline.

Filters out:
  - Documents that are too short
  - Documents with high repetition (spam / auto-generated)
  - HTML artifacts
  - Boilerplate text (cookie notices, copyright lines, etc.)
  - Documents with non-standard character ratios

Usage:
    python -m data.clean \
        --input  ./data/raw/openwebtext \
        --output ./data/processed/openwebtext \
        --workers 8
"""

from __future__ import annotations
import argparse
import re
import unicodedata
from pathlib import Path
from multiprocessing import Pool, cpu_count
from typing import Optional

from datasets import load_from_disk, Dataset
from rich.console import Console
from rich.progress import track

console = Console()

# ── Cleaning rules (configurable) ────────────────────────────────────────────
MIN_WORDS           = 50       # drop documents with fewer words
MAX_WORDS           = 100_000  # drop extremely long documents (likely corrupted)
MAX_DUPLICATE_RATIO = 0.30     # fraction of duplicate lines allowed
MIN_CHAR_RATIO      = 0.70     # fraction of chars that must be alphanumeric/space
MAX_DIGIT_RATIO     = 0.20     # fraction that can be digits (filters data tables)

# Lines matching these patterns will be stripped
BOILERPLATE_PATTERNS = [
    r"^(all rights reserved|copyright ©|\(c\) \d{4})",
    r"^(cookie policy|privacy policy|terms of service|terms of use)",
    r"^(click here|subscribe now|sign up|log in|register)",
    r"^\s*\|.*\|.*\|",   # Markdown table rows (mostly noise in web data)
    r"^http[s]?://",     # bare URLs
    r"^\s*<\s*\w+",      # leftover HTML tags
]
BOILERPLATE_RE = re.compile("|".join(BOILERPLATE_PATTERNS), re.IGNORECASE)

# HTML tag stripper
HTML_RE    = re.compile(r"<[^>]+>")
# Multiple whitespace normaliser
SPACE_RE   = re.compile(r"[ \t]+")
NEWLINE_RE = re.compile(r"\n{3,}")


def clean_text(text: str) -> str:
    """
    Normalise whitespace and remove obvious HTML artifacts.
    Does NOT filter — only cleans formatting.
    """
    # 1. Strip HTML tags
    text = HTML_RE.sub(" ", text)
    # 2. Unicode NFC normalisation (compose characters)
    text = unicodedata.normalize("NFC", text)
    # 3. Replace tabs and multiple spaces with single space
    text = SPACE_RE.sub(" ", text)
    # 4. Collapse 3+ consecutive newlines to 2
    text = NEWLINE_RE.sub("\n\n", text)
    return text.strip()


def filter_document(text: str) -> Optional[str]:
    """
    Clean and filter a single document.

    Returns:
        Cleaned text if document passes all filters.
        None if document should be dropped.
    """
    if not isinstance(text, str) or not text.strip():
        return None

    # ── Clean formatting first ────────────────────────────────────────────────
    text = clean_text(text)

    # ── Word count filter ─────────────────────────────────────────────────────
    words = text.split()
    if len(words) < MIN_WORDS or len(words) > MAX_WORDS:
        return None

    # ── Repetition filter ─────────────────────────────────────────────────────
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    if len(lines) > 5:
        dup_ratio = 1.0 - len(set(lines)) / len(lines)
        if dup_ratio > MAX_DUPLICATE_RATIO:
            return None

    # ── Character ratio filter ────────────────────────────────────────────────
    total_chars = len(text)
    if total_chars > 0:
        alnum_spaces = sum(1 for c in text if c.isalnum() or c.isspace())
        if alnum_spaces / total_chars < MIN_CHAR_RATIO:
            return None

        digits = sum(1 for c in text if c.isdigit())
        if digits / total_chars > MAX_DIGIT_RATIO:
            return None

    # ── Boilerplate line removal ──────────────────────────────────────────────
    clean_lines = []
    for line in text.split("\n"):
        if not BOILERPLATE_RE.match(line.strip()):
            clean_lines.append(line)
    text = "\n".join(clean_lines).strip()

    # ── Final length check after cleaning ────────────────────────────────────
    if len(text.split()) < MIN_WORDS:
        return None

    return text


def process_batch(texts: list[str]) -> list[dict]:
    """Process a batch of texts. Returns only passing documents."""
    results = []
    for text in texts:
        cleaned = filter_document(text)
        if cleaned is not None:
            results.append({"text": cleaned})
    return results


def clean_dataset(
    input_path: str,
    output_path: str,
    num_workers: int = 4,
    batch_size: int = 1_000,
):
    """
    Clean an entire HuggingFace dataset.

    Args:
        input_path:  Path to raw HuggingFace dataset on disk
        output_path: Where to save cleaned dataset
        num_workers: Parallel workers
        batch_size:  Processing batch size
    """
    console.rule("[bold blue]Data Cleaning Pipeline")
    console.print(f"  Input:   {input_path}")
    console.print(f"  Output:  {output_path}")
    console.print(f"  Workers: {num_workers}")

    dataset = load_from_disk(input_path)
    if "train" in dataset:
        dataset = dataset["train"]

    key = "text" if "text" in dataset.column_names else dataset.column_names[0]
    original_count = len(dataset)
    console.print(f"  Input examples: {original_count:,}")

    # Process using HuggingFace's built-in parallel map
    def map_fn(examples):
        cleaned_texts = []
        for text in examples[key]:
            result = filter_document(text)
            cleaned_texts.append(result if result is not None else "")
        # Filter out empty strings
        return {"text": cleaned_texts}

    cleaned = dataset.map(
        map_fn,
        batched=True,
        batch_size=batch_size,
        num_proc=num_workers,
        remove_columns=dataset.column_names,
        desc="Cleaning",
    )

    # Remove documents that failed filtering (empty strings)
    cleaned = cleaned.filter(
        lambda x: len(x["text"]) > 0,
        num_proc=num_workers,
        desc="Removing failed",
    )

    # Save
    Path(output_path).mkdir(parents=True, exist_ok=True)
    cleaned.save_to_disk(output_path)

    kept  = len(cleaned)
    ratio = kept / original_count * 100
    console.print(f"\n[green]✓ Cleaned dataset saved to {output_path}[/green]")
    console.print(f"  Original:  {original_count:,}")
    console.print(f"  Kept:      {kept:,}  ({ratio:.1f}%)")
    console.print(f"  Dropped:   {original_count - kept:,}  ({100 - ratio:.1f}%)")


def main():
    parser = argparse.ArgumentParser(description="Clean raw dataset")
    parser.add_argument("--input",   required=True, help="Path to raw HuggingFace dataset")
    parser.add_argument("--output",  required=True, help="Output path for cleaned dataset")
    parser.add_argument("--workers", type=int, default=min(4, cpu_count()))
    parser.add_argument("--batch-size", type=int, default=1_000)
    args = parser.parse_args()

    clean_dataset(args.input, args.output, args.workers, args.batch_size)


if __name__ == "__main__":
    main()
