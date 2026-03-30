"""
sft/dataset.py — Dataset classes for Supervised Fine-Tuning.

Handles conversation formatting and label masking.
Only the assistant turns contribute to the training loss.
"""

from __future__ import annotations
import torch
from torch.utils.data import Dataset
from datasets import load_dataset, load_from_disk
from tokenizer.tokenizer import MyTokenizer
from config import SFTConfig


class SFTDataset(Dataset):
    """
    Dataset for Supervised Fine-Tuning.

    Each example is a multi-turn conversation formatted as:
        <|system|>\\nSystem prompt<|end|>\\n
        <|user|>\\nUser message<|end|>\\n
        <|assistant|>\\nAssistant reply<|end|>\\n

    Labels are -100 (IGNORE) for all non-assistant tokens.
    Cross-entropy loss ignores positions with label == -100.

    Supports:
      - OpenAssistant format  (messages list with role/content)
      - Alpaca format         (instruction / input / output)
      - ShareGPT format       (conversations list with from/value)
    """

    IGNORE_INDEX = -100

    def __init__(
        self,
        tokenizer: MyTokenizer,
        max_seq_len: int = 2048,
        split: str = "train",
        dataset_name: str = "OpenAssistant/oasst2",
    ):
        self.tokenizer   = tokenizer
        self.max_seq_len = max_seq_len

        # Load dataset
        if "/" in dataset_name and not dataset_name.startswith("./"):
            raw = load_dataset(dataset_name, split=split)
        else:
            raw = load_from_disk(dataset_name)[split]

        # Detect and normalise format
        self.examples = self._load_and_normalise(raw)
        print(f"SFTDataset [{split}]: {len(self.examples):,} conversations")

    def _load_and_normalise(self, raw_dataset) -> list[list[dict]]:
        """
        Normalise different dataset formats into a unified list of message dicts.
        Each message: {"role": str, "content": str}
        """
        examples = []
        cols = raw_dataset.column_names

        for item in raw_dataset:
            try:
                messages = self._extract_messages(item, cols)
                if messages and len(messages) >= 2:
                    examples.append(messages)
            except Exception:
                continue

        return examples

    def _extract_messages(self, item: dict, cols: list) -> list[dict] | None:
        """Extract messages from a single dataset item."""

        # ── OpenAssistant / oasst2 format ────────────────────────────────────
        # Has "messages" key with list of {"role": ..., "content": ...}
        if "messages" in cols:
            msgs = item["messages"]
            if isinstance(msgs, list) and msgs:
                return [{"role": m["role"], "content": m["content"]} for m in msgs
                        if "role" in m and "content" in m]

        # ── Alpaca format ─────────────────────────────────────────────────────
        # Has "instruction", "input", "output" keys
        if "instruction" in cols and "output" in cols:
            instruction = item.get("instruction", "")
            context     = item.get("input", "")
            output      = item.get("output", "")
            user_content = instruction
            if context:
                user_content += f"\n\n{context}"
            return [
                {"role": "user",      "content": user_content},
                {"role": "assistant", "content": output},
            ]

        # ── ShareGPT format ───────────────────────────────────────────────────
        # Has "conversations" key with list of {"from": ..., "value": ...}
        if "conversations" in cols:
            convs = item["conversations"]
            if isinstance(convs, list):
                role_map = {"human": "user", "gpt": "assistant", "system": "system"}
                return [
                    {"role": role_map.get(c["from"], c["from"]), "content": c["value"]}
                    for c in convs if "from" in c and "value" in c
                ]

        # ── Generic: try "prompt" + "completion" ─────────────────────────────
        if "prompt" in cols and "completion" in cols:
            return [
                {"role": "user",      "content": item["prompt"]},
                {"role": "assistant", "content": item["completion"]},
            ]

        return None

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict:
        messages = self.examples[idx]
        input_ids, labels = self.tokenizer.encode_chat_with_labels(
            messages,
            max_length=self.max_seq_len,
            ignore_index=self.IGNORE_INDEX,
        )

        input_ids = torch.tensor(input_ids, dtype=torch.long)
        labels    = torch.tensor(labels,    dtype=torch.long)

        return {"input_ids": input_ids, "labels": labels}


def sft_collate_fn(batch: list[dict], pad_id: int = 1) -> dict:
    """
    Collate variable-length sequences by padding to the max length in the batch.
    Labels for padding positions are set to IGNORE_INDEX.
    """
    input_ids_list = [item["input_ids"] for item in batch]
    labels_list    = [item["labels"]    for item in batch]

    max_len = max(x.size(0) for x in input_ids_list)

    padded_input  = torch.full((len(batch), max_len), pad_id,    dtype=torch.long)
    padded_labels = torch.full((len(batch), max_len), -100,      dtype=torch.long)

    for i, (ids, labs) in enumerate(zip(input_ids_list, labels_list)):
        length = ids.size(0)
        padded_input[i,  :length] = ids
        padded_labels[i, :length] = labs

    # Attention mask: 1 where real token, 0 where pad
    attention_mask = (padded_input != pad_id).long()

    return {
        "input_ids":      padded_input,
        "labels":         padded_labels,
        "attention_mask": attention_mask,
    }
