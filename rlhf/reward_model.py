"""
rlhf/reward_model.py — Reward Model for RLHF.

The reward model takes a (prompt + response) and outputs a scalar score
predicting how much a human would prefer this response.

Architecture:
  - Same backbone as the SFT model (Transformer)
  - LM head replaced with a linear → scalar head
  - Trained with Bradley-Terry loss on preference pairs

Training data format (preference pairs):
  {
    "prompt":   "What is the capital of France?",
    "chosen":   "The capital of France is Paris.",
    "rejected": "France is a country in Europe."
  }

Loss: reward(chosen) should be > reward(rejected)
  L = -log( sigmoid( r_chosen - r_rejected ) )
  This is the Bradley-Terry model for pairwise preferences.
"""

from __future__ import annotations
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from config import ModelConfig, RLHFConfig
from model.gpt import LanguageModel
from model.block import RMSNorm
from tokenizer.tokenizer import MyTokenizer

try:
    from datasets import load_dataset
except ImportError:
    load_dataset = None


# ─────────────────────────────────────────────────────────────────────────────
# REWARD MODEL ARCHITECTURE
# ─────────────────────────────────────────────────────────────────────────────

class RewardModel(nn.Module):
    """
    Scalar reward model built on top of the language model backbone.

    The backbone is the SFT model with the LM head replaced by a
    single linear layer that outputs one scalar per sequence.

    The reward is read from the LAST non-padding token's hidden state.
    This token has attended to the entire sequence (prompt + response)
    and thus represents the full context.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()

        # Backbone: same Transformer as the LM, minus the lm_head
        backbone = LanguageModel(config)
        self.embed_tokens = backbone.embed_tokens
        self.blocks       = backbone.blocks
        self.norm_final   = backbone.norm_final
        # NOTE: we do NOT include lm_head

        # Reward head: hidden → scalar
        self.reward_head = nn.Linear(config.d_model, 1, bias=False)
        nn.init.normal_(self.reward_head.weight, std=0.02)

        self.config = config

    def forward(
        self,
        input_ids: torch.Tensor,           # (B, T)
        attention_mask: torch.Tensor | None = None,  # (B, T) 1=real 0=pad
    ) -> torch.Tensor:
        """
        Args:
            input_ids:       (B, T) token IDs
            attention_mask:  (B, T) mask; 1 = real token, 0 = padding

        Returns:
            rewards: (B,) scalar reward for each sequence
        """
        B, T = input_ids.shape

        # Forward through backbone
        x = self.embed_tokens(input_ids)          # (B, T, D)
        for block in self.blocks:
            x = block(x)
        x = self.norm_final(x)                    # (B, T, D)

        # Extract hidden state at the last REAL (non-padding) token
        if attention_mask is not None:
            # Find the last 1 in each row of the attention mask
            last_positions = attention_mask.sum(dim=1) - 1   # (B,)
            last_positions = last_positions.clamp(min=0)
        else:
            last_positions = torch.full((B,), T - 1, device=x.device, dtype=torch.long)

        # Gather hidden states at the last real position: (B, D)
        idx = last_positions.unsqueeze(-1).unsqueeze(-1).expand(-1, 1, self.config.d_model)
        last_hidden = x.gather(dim=1, index=idx).squeeze(1)   # (B, D)

        # Project to scalar reward
        reward = self.reward_head(last_hidden).squeeze(-1)     # (B,)
        return reward

    def save(self, path: str, extra: dict | None = None):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        payload = {
            "model_state": self.state_dict(),
            "config":      self.config.to_dict(),
        }
        if extra:
            payload.update(extra)
        torch.save(payload, path)

    @classmethod
    def load(cls, path: str, device: str = "cpu") -> "RewardModel":
        ckpt   = torch.load(path, map_location=device, weights_only=False)
        config = ModelConfig(**ckpt["config"])
        rm     = cls(config)
        rm.load_state_dict(ckpt["model_state"])
        return rm.to(device)


# ─────────────────────────────────────────────────────────────────────────────
# PREFERENCE DATASET
# ─────────────────────────────────────────────────────────────────────────────

class PreferenceDataset(Dataset):
    """
    Dataset of (prompt, chosen_response, rejected_response) triples.

    Supports:
      - Anthropic/hh-rlhf format
      - OpenAI summarization format
      - Custom JSONL format

    JSONL format (one dict per line):
        {"prompt": "...", "chosen": "...", "rejected": "..."}
    """

    def __init__(
        self,
        tokenizer: MyTokenizer,
        dataset_name: str = "Anthropic/hh-rlhf",
        split: str = "train",
        max_seq_len: int = 1024,
    ):
        self.tokenizer   = tokenizer
        self.max_seq_len = max_seq_len

        if dataset_name.endswith(".jsonl"):
            import json
            with open(dataset_name) as f:
                raw_data = [json.loads(l) for l in f if l.strip()]
        else:
            raw = load_dataset(dataset_name, split=split)
            raw_data = list(raw)

        self.pairs = self._normalise(raw_data)
        print(f"PreferenceDataset [{split}]: {len(self.pairs):,} pairs")

    def _normalise(self, raw_data: list[dict]) -> list[dict]:
        pairs = []
        for item in raw_data:
            try:
                # Anthropic hh-rlhf format: "chosen" and "rejected" are
                # full conversation strings (Human: ... Assistant: ...)
                if "chosen" in item and "rejected" in item:
                    # Extract just the final assistant response for the reward
                    prompt   = self._extract_prompt(item.get("chosen", ""))
                    chosen   = item["chosen"]
                    rejected = item["rejected"]
                    pairs.append({
                        "prompt":   prompt,
                        "chosen":   chosen,
                        "rejected": rejected,
                    })
            except Exception:
                continue
        return pairs

    def _extract_prompt(self, text: str) -> str:
        """Extract the prompt portion (everything before the last Assistant: turn)."""
        if "Assistant:" in text:
            parts = text.rsplit("Assistant:", 1)
            return parts[0].strip()
        return text[:500]

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> dict:
        pair = self.pairs[idx]

        chosen_ids   = self.tokenizer.encode(pair["chosen"],
                                             max_length=self.max_seq_len)
        rejected_ids = self.tokenizer.encode(pair["rejected"],
                                             max_length=self.max_seq_len)

        return {
            "chosen_ids":   torch.tensor(chosen_ids,   dtype=torch.long),
            "rejected_ids": torch.tensor(rejected_ids, dtype=torch.long),
        }


def preference_collate(batch: list[dict], pad_id: int = 1) -> dict:
    """Collate chosen and rejected sequences with padding."""
    def pad_batch(seqs):
        max_len = max(s.size(0) for s in seqs)
        padded  = torch.full((len(seqs), max_len), pad_id, dtype=torch.long)
        masks   = torch.zeros(len(seqs), max_len, dtype=torch.long)
        for i, s in enumerate(seqs):
            padded[i, :s.size(0)] = s
            masks[i,  :s.size(0)] = 1
        return padded, masks

    chosen_ids,   chosen_mask   = pad_batch([b["chosen_ids"]   for b in batch])
    rejected_ids, rejected_mask = pad_batch([b["rejected_ids"] for b in batch])

    return {
        "chosen_ids":    chosen_ids,
        "chosen_mask":   chosen_mask,
        "rejected_ids":  rejected_ids,
        "rejected_mask": rejected_mask,
    }


# ─────────────────────────────────────────────────────────────────────────────
# REWARD MODEL TRAINING
# ─────────────────────────────────────────────────────────────────────────────

def train_reward_model(cfg: RLHFConfig):
    """
    Train the reward model from the SFT checkpoint using preference data.

    The Bradley-Terry loss:
        L = -mean( log( sigmoid( r_chosen - r_rejected ) ) )

    Intuition: we want r_chosen > r_rejected.
    sigmoid(r_chosen - r_rejected) gives the probability that chosen > rejected.
    We maximise this probability (minimise negative log probability).
    """
    import math
    from rich.console import Console
    console = Console()

    try:
        import wandb
        HAS_WANDB = True
    except ImportError:
        HAS_WANDB = False

    # TPU support for Google Colab
    try:
        import torch_xla
        import torch_xla.core.xla_model as xm
        HAS_TPU = True
    except ImportError:
        HAS_TPU = False
        xm = None

    if torch.cuda.is_available():
        device = torch.device("cuda")
        console.print("  [green]Using CUDA GPU[/green]")
    elif HAS_TPU:
        device = xm.xla_device()
        console.print("  [green]Using TPU (Google Colab)[/green]")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        console.print("  [green]Using Apple MPS GPU[/green]")
    else:
        device = torch.device("cpu")
        console.print("  [yellow]Using CPU[/yellow]")
    dtype_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "no": torch.float32}
    autocast_t = dtype_map.get(cfg.mixed_precision, torch.bfloat16)

    console.rule("[bold blue]Training Reward Model")

    # ── Load tokenizer ────────────────────────────────────────────────────────
    tokenizer = MyTokenizer(cfg.tokenizer_path)

    # ── Load SFT model as backbone ────────────────────────────────────────────
    console.print(f"  Loading SFT backbone from: {cfg.sft_ckpt}")
    sft_model  = LanguageModel.load(cfg.sft_ckpt, device=str(device))
    rm_config  = sft_model.config

    rm = RewardModel(rm_config).to(device)
    # Copy backbone weights from SFT model (everything except lm_head)
    rm_state   = rm.state_dict()
    sft_state  = sft_model.state_dict()
    for key in list(rm_state.keys()):
        if key in sft_state:
            rm_state[key] = sft_state[key]
    rm.load_state_dict(rm_state)
    console.print(f"  Reward model backbone loaded from SFT weights.")

    del sft_model  # free memory

    # ── Dataset ───────────────────────────────────────────────────────────────
    train_ds = PreferenceDataset(tokenizer, cfg.preference_dataset,
                                 "train", cfg.max_seq_len)
    val_ds   = PreferenceDataset(tokenizer, cfg.preference_dataset,
                                 "test",  cfg.max_seq_len)

    collate = lambda b: preference_collate(b, pad_id=tokenizer.pad_id)
    train_loader = DataLoader(train_ds, batch_size=cfg.rm_batch_size,
                              shuffle=True,  collate_fn=collate, drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=cfg.rm_batch_size,
                              shuffle=False, collate_fn=collate, drop_last=False)

    # ── Optimiser ─────────────────────────────────────────────────────────────
    optimizer = torch.optim.AdamW(rm.parameters(),
                                  lr=cfg.rm_learning_rate, weight_decay=0.01)
    scaler    = torch.cuda.amp.GradScaler(enabled=(cfg.mixed_precision == "fp16")) if device.type != "xla" else None

    if HAS_WANDB:
        wandb.init(project=cfg.wandb_project, name=f"{cfg.wandb_run_name}-rm",
                   config=cfg.__dict__)

    os.makedirs(cfg.rm_checkpoint_dir, exist_ok=True)
    best_acc     = 0.0
    step         = 0
    train_iter   = iter(train_loader)

    console.rule("[bold green]Reward Model Training")
    rm.train()

    while step < cfg.rm_steps:
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)

        chosen_ids   = batch["chosen_ids"].to(device)
        chosen_mask  = batch["chosen_mask"].to(device)
        rejected_ids = batch["rejected_ids"].to(device)
        rejected_mask= batch["rejected_mask"].to(device)

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(device_type=device.type, dtype=autocast_t):
            r_chosen   = rm(chosen_ids,   chosen_mask)    # (B,)
            r_rejected = rm(rejected_ids, rejected_mask)  # (B,)

            # Bradley-Terry loss
            loss = -F.logsigmoid(r_chosen - r_rejected).mean()

        scaler.scale(loss).backward() if cfg.mixed_precision == "fp16" else loss.backward()
        torch.nn.utils.clip_grad_norm_(rm.parameters(), 1.0)
        if cfg.mixed_precision == "fp16":
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

        # Accuracy: fraction where chosen > rejected
        with torch.no_grad():
            acc = (r_chosen > r_rejected).float().mean().item()

        step += 1

        if step % 50 == 0:
            console.print(f"  RM step {step:5,}  loss {loss.item():.4f}  acc {acc:.3f}")
            if HAS_WANDB:
                wandb.log({"rm/loss": loss.item(), "rm/accuracy": acc, "step": step})

        if step % 200 == 0:
            # Validation
            rm.eval()
            val_losses, val_accs = [], []
            with torch.no_grad():
                for vb in val_loader:
                    ci = vb["chosen_ids"].to(device)
                    cm = vb["chosen_mask"].to(device)
                    ri = vb["rejected_ids"].to(device)
                    rm_ = vb["rejected_mask"].to(device)
                    rc = rm(ci, cm)
                    rr = rm(ri, rm_)
                    vl = -F.logsigmoid(rc - rr).mean().item()
                    va = (rc > rr).float().mean().item()
                    val_losses.append(vl)
                    val_accs.append(va)

            avg_acc = sum(val_accs) / len(val_accs)
            avg_loss= sum(val_losses) / len(val_losses)
            console.print(f"  [cyan]RM EVAL[/cyan]  val_loss {avg_loss:.4f}  val_acc {avg_acc:.3f}")

            if avg_acc > best_acc:
                best_acc = avg_acc
                best_path = os.path.join(cfg.rm_checkpoint_dir, "best.pt")
                rm.save(best_path, extra={"step": step, "val_acc": avg_acc})
                console.print(f"  [green]Best RM saved (acc={avg_acc:.3f})[/green]")

            rm.train()

    console.rule("[bold green]Reward Model Training Complete")
    console.print(f"  Best validation accuracy: {best_acc:.3f}")
    if HAS_WANDB:
        wandb.finish()

    return rm
