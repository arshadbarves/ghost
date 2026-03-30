"""
tokenizer/tokenizer.py — Tokenizer wrapper with convenient API.

Wraps the HuggingFace tokenizers library with methods needed throughout
the training pipeline: encode, decode, batch encode, chat formatting.
"""

from __future__ import annotations
from pathlib import Path
from typing import Union

from tokenizers import Tokenizer as _HFTokenizer


ROLE_TOKENS = {
    "system":    "<|system|>",
    "user":      "<|user|>",
    "assistant": "<|assistant|>",
}
END_TOKEN = "<|end|>"


class MyTokenizer:
    """
    Tokenizer wrapper for the full training and inference pipeline.

    After training with train_tokenizer.py, load with:
        tok = MyTokenizer("./tokenizer/tokenizer.json")

    Then use:
        ids     = tok.encode("Hello world")
        text    = tok.decode(ids)
        batched = tok.encode_batch(["Hello", "World"])
    """

    def __init__(self, path: str):
        path = str(Path(path).resolve())
        self._tok = _HFTokenizer.from_file(path)

        # Enable padding and truncation for batched encoding
        self._tok.enable_padding(pad_id=self.pad_id, pad_token="<pad>")

        # Store special token IDs for quick access
        vocab = self._tok.get_vocab()
        self.unk_id: int = vocab.get("<unk>", 0)
        self.pad_id: int = vocab.get("<pad>", 1)
        self.bos_id: int = vocab.get("<bos>", 2)
        self.eos_id: int = vocab.get("<eos>", 3)
        self.sep_id: int = vocab.get("<sep>", 4)

    # ── Properties ────────────────────────────────────────────────────────────

    @property
    def vocab_size(self) -> int:
        return self._tok.get_vocab_size()

    # ── Core API ──────────────────────────────────────────────────────────────

    def encode(
        self,
        text: str,
        add_bos: bool = True,
        add_eos: bool = True,
        max_length: int | None = None,
    ) -> list[int]:
        """
        Encode a single string to a list of token IDs.

        Args:
            text:        input string
            add_bos:     prepend BOS token
            add_eos:     append EOS token
            max_length:  truncate to this many tokens (None = no truncation)

        Returns:
            List of integer token IDs
        """
        ids: list[int] = self._tok.encode(text).ids
        if add_bos:
            ids = [self.bos_id] + ids
        if add_eos:
            ids = ids + [self.eos_id]
        if max_length is not None:
            ids = ids[:max_length]
        return ids

    def decode(
        self,
        ids: list[int],
        skip_special_tokens: bool = True,
    ) -> str:
        """
        Decode a list of token IDs back to a string.

        Args:
            ids:                  list of token IDs
            skip_special_tokens:  if True, remove BOS/EOS/PAD etc.

        Returns:
            Decoded string
        """
        if skip_special_tokens:
            specials = {self.bos_id, self.eos_id, self.pad_id, self.sep_id}
            ids = [i for i in ids if i not in specials]
        return self._tok.decode(ids)

    def encode_batch(
        self,
        texts: list[str],
        add_bos: bool = True,
        add_eos: bool = True,
        max_length: int | None = None,
        pad: bool = True,
    ) -> list[list[int]]:
        """
        Encode multiple strings efficiently (parallel).

        Returns a list of ID lists; if pad=True all are padded to the same length.
        """
        if max_length is not None:
            self._tok.enable_truncation(max_length=max_length -
                                        (1 if add_bos else 0) - (1 if add_eos else 0))

        encoded = self._tok.encode_batch(texts)
        result = []
        for enc in encoded:
            ids = enc.ids
            if add_bos:
                ids = [self.bos_id] + ids
            if add_eos:
                ids = ids + [self.eos_id]
            result.append(ids)

        if pad and result:
            max_len = max(len(x) for x in result)
            result = [x + [self.pad_id] * (max_len - len(x)) for x in result]

        return result

    def decode_batch(
        self,
        batch: list[list[int]],
        skip_special_tokens: bool = True,
    ) -> list[str]:
        """Decode a batch of token ID lists."""
        return [self.decode(ids, skip_special_tokens) for ids in batch]

    # ── Chat Formatting ───────────────────────────────────────────────────────

    def format_chat(
        self,
        messages: list[dict],
        add_generation_prompt: bool = True,
    ) -> str:
        """
        Format a list of chat messages into a single string for the model.

        Each message is a dict: {"role": "user"|"assistant"|"system", "content": "..."}

        Returns a string like:
            <|system|>
            You are a helpful assistant.<|end|>
            <|user|>
            Hello!<|end|>
            <|assistant|>
            Hi there! How can I help you?<|end|>
        """
        formatted = ""
        for msg in messages:
            role    = msg["role"]
            content = msg["content"].strip()
            role_token = ROLE_TOKENS.get(role, f"<|{role}|>")
            formatted += f"{role_token}\n{content}{END_TOKEN}\n"

        if add_generation_prompt:
            formatted += f"{ROLE_TOKENS['assistant']}\n"

        return formatted

    def encode_chat(
        self,
        messages: list[dict],
        max_length: int | None = None,
        add_generation_prompt: bool = True,
    ) -> list[int]:
        """Format and encode a chat conversation."""
        text = self.format_chat(messages, add_generation_prompt)
        return self.encode(text, add_bos=True, add_eos=False, max_length=max_length)

    def encode_chat_with_labels(
        self,
        messages: list[dict],
        max_length: int | None = None,
        ignore_index: int = -100,
    ) -> tuple[list[int], list[int]]:
        """
        Encode a chat conversation and return both input_ids and labels.
        Labels for non-assistant turns are set to ignore_index so the
        loss is only computed on the assistant's tokens.

        Returns:
            (input_ids, labels) — both lists of the same length
        """
        input_ids: list[int] = [self.bos_id]
        labels:    list[int] = [ignore_index]

        for msg in messages:
            role    = msg["role"]
            content = msg["content"].strip()
            role_token = ROLE_TOKENS.get(role, f"<|{role}|>")
            text = f"{role_token}\n{content}{END_TOKEN}\n"
            ids  = self._tok.encode(text).ids

            if role == "assistant":
                # Train on assistant turns
                input_ids.extend(ids)
                labels.extend(ids)
            else:
                # Mask non-assistant turns
                input_ids.extend(ids)
                labels.extend([ignore_index] * len(ids))

        # Add EOS at the very end
        input_ids.append(self.eos_id)
        labels.append(self.eos_id)

        # Truncate if needed
        if max_length is not None:
            input_ids = input_ids[:max_length]
            labels    = labels[:max_length]

        return input_ids, labels

    # ── Utilities ─────────────────────────────────────────────────────────────

    def token_to_id(self, token: str) -> int | None:
        return self._tok.token_to_id(token)

    def id_to_token(self, id: int) -> str | None:
        return self._tok.id_to_token(id)

    def __len__(self) -> int:
        return self.vocab_size

    def __repr__(self) -> str:
        return f"MyTokenizer(vocab_size={self.vocab_size:,})"
