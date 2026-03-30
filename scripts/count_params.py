"""
scripts/count_params.py — Print parameter counts and memory estimates.

Usage:
    python scripts/count_params.py
    python scripts/count_params.py --preset xl
"""
import sys, argparse
sys.path.insert(0, ".")
from config import PRESETS
from model.gpt import LanguageModel
from rich.table import Table
from rich.console import Console

console = Console()

def bytes_to_str(n):
    if n >= 1e9: return f"{n/1e9:.1f} GB"
    if n >= 1e6: return f"{n/1e6:.1f} MB"
    return f"{n/1e3:.1f} KB"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", default=None)
    args = parser.parse_args()

    presets = {args.preset: PRESETS[args.preset]} if args.preset else PRESETS

    table = Table(title="Model Size Analysis")
    for col in ["Preset", "Params", "FP32 Weights", "BF16 Weights", "KV Cache (2048 tok)", "Layers", "Heads", "d_model"]:
        table.add_column(col, style="cyan" if col == "Preset" else "white")

    for name, cfg in presets.items():
        n   = cfg.n_params()
        fp32= n * 4
        bf16= n * 2
        # KV cache: 2 (K+V) * n_layers * n_kv_heads * d_head * seq_len * 2 bytes (bf16)
        kv  = 2 * cfg.n_layers * cfg.n_kv_heads * cfg.d_head * 2048 * 2
        table.add_row(
            name,
            f"{n/1e9:.2f}B" if n >= 1e9 else f"{n/1e6:.0f}M",
            bytes_to_str(fp32),
            bytes_to_str(bf16),
            bytes_to_str(kv),
            str(cfg.n_layers),
            str(cfg.n_heads),
            str(cfg.d_model),
        )
    console.print(table)

if __name__ == "__main__":
    main()
