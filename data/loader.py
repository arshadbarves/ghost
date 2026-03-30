"""
data/loader.py — Fast binary data loader for pre-training.

Reads tokenized .bin files (uint16 numpy arrays) using memory-mapped I/O.
Memory mapping (mmap) lets the OS load only the pages you actually access —
no need to fit the entire dataset in RAM.

For a 38GB dataset, this means training can start in seconds, not hours.
"""

from __future__ import annotations
import os
import random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, IterableDataset


class PretrainDataset(Dataset):
    """
    Pre-training dataset that reads from a binary token file.

    Each __getitem__ call returns one fixed-length sequence of tokens.
    Sequences are extracted by randomly sampling a start position.
    This is equivalent to the "random sliding window" approach used in GPT training.

    Args:
        data_path: Path to .bin file (uint16 token IDs, flat array)
        seq_len:   Sequence length (tokens per sample)
    """

    def __init__(self, data_path: str, seq_len: int):
        self.seq_len = seq_len
        self.data = np.memmap(data_path, dtype=np.uint16, mode="r")
        # Number of complete sequences we can extract
        self.n_samples = (len(self.data) - 1) // seq_len
        print(f"PretrainDataset: {len(self.data):,} tokens → {self.n_samples:,} samples")

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int) -> torch.Tensor:
        # Extract seq_len+1 tokens (the extra token is the label for the last position)
        start = idx * self.seq_len
        chunk = self.data[start : start + self.seq_len + 1]
        return torch.from_numpy(chunk.astype(np.int64))


def pretrain_collate(batch: list[torch.Tensor]) -> dict[str, torch.Tensor]:
    """
    Collate function for pre-training.
    Each item is (seq_len+1) tokens; we split into input and label.
    """
    tokens = torch.stack(batch)         # (B, seq_len+1)
    input_ids = tokens[:, :-1]          # (B, seq_len)
    labels    = tokens[:, 1:]           # (B, seq_len) — shifted by 1
    return {"input_ids": input_ids, "labels": labels}


def make_pretrain_loaders(
    train_path: str,
    val_path:   str,
    seq_len:    int,
    batch_size: int,
    num_workers: int = 4,
    pin_memory: bool = True,
) -> tuple[DataLoader, DataLoader]:
    """
    Create training and validation DataLoaders for pre-training.

    Returns:
        (train_loader, val_loader)
    """
    train_ds = PretrainDataset(train_path, seq_len)
    val_ds   = PretrainDataset(val_path,   seq_len)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=pretrain_collate,
        drop_last=True,
        persistent_workers=num_workers > 0,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=pretrain_collate,
        drop_last=True,
        persistent_workers=num_workers > 0,
    )

    return train_loader, val_loader


class StreamingPretrainDataset(IterableDataset):
    """
    Streaming version for very large datasets that don't fit on disk.
    Reads from a HuggingFace streaming dataset.

    Usage:
        dataset = load_dataset("HuggingFaceFW/fineweb", "sample-10BT", streaming=True)
        train_ds = StreamingPretrainDataset(dataset["train"], tokenizer, seq_len=2048)
    """

    def __init__(self, hf_dataset, tokenizer, seq_len: int, buffer_size: int = 10_000):
        self.dataset = hf_dataset
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.buffer_size = buffer_size

    def __iter__(self):
        buffer: list[int] = []
        for example in self.dataset:
            text = example.get("text", "")
            ids = self.tokenizer.encode(text, add_bos=False, add_eos=True)
            buffer.extend(ids)

            # Yield complete sequences
            while len(buffer) >= self.seq_len + 1:
                chunk = buffer[:self.seq_len + 1]
                buffer = buffer[self.seq_len:]
                tokens = torch.tensor(chunk, dtype=torch.long)
                yield {"input_ids": tokens[:-1], "labels": tokens[1:]}
