"""
data/download.py — Download and prepare training datasets.

Usage:
    python -m data.download --dataset openwebtext --output ./data/raw
    python -m data.download --dataset wikitext    --output ./data/raw
    python -m data.download --dataset pile        --output ./data/raw  (large!)
"""

from __future__ import annotations
import argparse
import os
from pathlib import Path
from rich.console import Console
from rich.table import Table

console = Console()

SUPPORTED_DATASETS = {
    "wikitext": {
        "hf_name":  "wikitext",
        "hf_config": "wikitext-103-raw-v1",
        "size":     "~500 MB",
        "note":     "Great for experiments — fits in RAM.",
    },
    "openwebtext": {
        "hf_name":  "openwebtext",
        "hf_config": None,
        "size":     "~38 GB",
        "note":     "Good for 125M–1B param models.",
    },
    "c4": {
        "hf_name":  "c4",
        "hf_config": "en",
        "size":     "~305 GB",
        "note":     "High quality web text. Good for large models.",
    },
    "fineweb": {
        "hf_name":  "HuggingFaceFW/fineweb",
        "hf_config": "sample-10BT",
        "size":     "~10B tokens sample",
        "note":     "High quality. Use 'sample-350BT' for larger runs.",
    },
    "pile": {
        "hf_name":  "EleutherAI/pile",
        "hf_config": None,
        "size":     "~825 GB",
        "note":     "Diverse multi-domain. Large model training.",
    },
    "wikipedia": {
        "hf_name":  "wikipedia",
        "hf_config": "20220301.en",
        "size":     "~20 GB",
        "note":     "High quality factual text.",
    },
}


def list_datasets():
    table = Table(title="Available Datasets")
    table.add_column("Name",    style="cyan")
    table.add_column("Size",    style="green")
    table.add_column("Note",    style="white")
    for name, info in SUPPORTED_DATASETS.items():
        table.add_row(name, info["size"], info["note"])
    console.print(table)


def download_dataset(name: str, output_dir: str, streaming: bool = False):
    """Download a dataset and save to disk in HuggingFace format."""
    from datasets import load_dataset

    if name not in SUPPORTED_DATASETS:
        console.print(f"[red]Unknown dataset: {name}[/red]")
        list_datasets()
        return

    info       = SUPPORTED_DATASETS[name]
    hf_name    = info["hf_name"]
    hf_config  = info["hf_config"]
    out_path   = Path(output_dir) / name
    out_path.mkdir(parents=True, exist_ok=True)

    console.print(f"\n[bold blue]Downloading:[/bold blue] {name}")
    console.print(f"  Source:  {hf_name}" + (f" / {hf_config}" if hf_config else ""))
    console.print(f"  Size:    {info['size']}")
    console.print(f"  Output:  {out_path}\n")

    kwargs = {"streaming": streaming}
    if hf_config:
        dataset = load_dataset(hf_name, hf_config, **kwargs)
    else:
        dataset = load_dataset(hf_name, **kwargs)

    if not streaming:
        dataset.save_to_disk(str(out_path))
        console.print(f"\n[green]✓ Saved to {out_path}[/green]")
        if "train" in dataset:
            console.print(f"  Train examples: {len(dataset['train']):,}")
    else:
        console.print(f"[yellow]Streaming dataset — use directly with load_dataset(..., streaming=True)[/yellow]")

    return dataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset",  default="wikitext", help="Dataset name (see list)")
    parser.add_argument("--output",   default="./data/raw", help="Output directory")
    parser.add_argument("--list",     action="store_true",  help="List available datasets")
    parser.add_argument("--streaming",action="store_true",  help="Use streaming (no disk save)")
    args = parser.parse_args()

    if args.list:
        list_datasets()
    else:
        download_dataset(args.dataset, args.output, args.streaming)


if __name__ == "__main__":
    main()
