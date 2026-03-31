"""
rlhf/train_rlhf.py — PPO-based RLHF training.

After SFT, the model follows instructions but isn't optimally aligned
with human preferences. PPO (Proximal Policy Optimisation) fine-tunes
it to maximise the reward model's score while staying close to the SFT
policy via a KL penalty.

Key concepts:
  Actor (policy):     The SFT model being trained (generates responses)
  Critic:             A value head predicting expected future reward
  Reference model:    Frozen copy of SFT model (for KL penalty)
  Reward model:       Frozen; scores responses
  KL penalty:         -kl_coef * KL(actor || reference) per token
                      Prevents actor from "gaming" the reward model

We use HuggingFace TRL's PPOTrainer which handles the complex PPO
bookkeeping. For production, this is the recommended approach.

Usage:
    python -m rlhf.train_rlhf \
        --sft-ckpt    ./checkpoints/sft/best.pt \
        --rm-ckpt     ./checkpoints/reward_model/best.pt \
        --output-dir  ./checkpoints/rlhf
"""

from __future__ import annotations
import argparse
import os
import torch
from rich.console import Console

from config import RLHFConfig
from tokenizer.tokenizer import MyTokenizer
from rlhf.reward_model import RewardModel

console = Console()


# ─────────────────────────────────────────────────────────────────────────────
# PPO ROLLOUT BUFFER
# ─────────────────────────────────────────────────────────────────────────────

class RolloutBuffer:
    """
    Stores (query, response, reward, log_prob, value) tuples collected
    during a rollout phase. Used by the PPO update step.
    """

    def __init__(self):
        self.queries:    list[torch.Tensor] = []
        self.responses:  list[torch.Tensor] = []
        self.rewards:    list[torch.Tensor] = []
        self.log_probs:  list[torch.Tensor] = []
        self.values:     list[torch.Tensor] = []

    def add(self, query, response, reward, log_prob, value):
        self.queries.append(query)
        self.responses.append(response)
        self.rewards.append(reward)
        self.log_probs.append(log_prob)
        self.values.append(value)

    def clear(self):
        self.__init__()

    def __len__(self):
        return len(self.queries)


# ─────────────────────────────────────────────────────────────────────────────
# CUSTOM PPO TRAINER (minimal, educational implementation)
# ─────────────────────────────────────────────────────────────────────────────

class PPOTrainer:
    """
    Minimal PPO trainer for RLHF.

    For production use with large models (>7B), use HuggingFace TRL's PPOTrainer
    which supports multi-GPU, gradient checkpointing, and DeepSpeed ZeRO.

    This implementation is self-contained and educational — every step is
    documented so you can understand the full RLHF training loop.
    """

    def __init__(
        self,
        actor,                    # LanguageModel (SFT model, will be updated)
        ref_model,                # LanguageModel (frozen SFT copy)
        reward_model: RewardModel,
        tokenizer: MyTokenizer,
        cfg: RLHFConfig,
        device: torch.device,
    ):
        self.actor        = actor
        self.ref_model    = ref_model
        self.reward_model = reward_model
        self.tokenizer    = tokenizer
        self.cfg          = cfg
        self.device       = device

        # Add a value head to the actor (predicts expected future reward)
        from model.block import RMSNorm
        self.value_head = torch.nn.Linear(
            actor.config.d_model, 1, bias=False
        ).to(device)
        torch.nn.init.normal_(self.value_head.weight, std=0.02)

        # Optimiser for actor + value head
        self.optimizer = torch.optim.AdamW(
            list(actor.parameters()) + list(self.value_head.parameters()),
            lr=cfg.ppo_lr,
            betas=(0.9, 0.95),
            eps=1e-8,
        )

        # Freeze reference model and reward model
        for p in ref_model.parameters():
            p.requires_grad_(False)
        for p in reward_model.parameters():
            p.requires_grad_(False)

        self.kl_coef = cfg.init_kl_coef

    def compute_logprobs(
        self,
        model,
        input_ids: torch.Tensor,
        response_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute log probabilities for each token in the response.

        Args:
            model:         language model
            input_ids:     (B, T) full sequence (prompt + response)
            response_mask: (B, T) 1 for response tokens, 0 for prompt tokens

        Returns:
            log_probs: (B, T) log p(token | context) for response tokens, 0 elsewhere
        """
        with torch.no_grad() if model is self.ref_model else torch.enable_grad():
            out    = model(input_ids)
            logits = out["logits"]                     # (B, T, V)

        # Shift: logits at t predicts token at t+1
        log_probs_all = torch.log_softmax(logits[:, :-1, :], dim=-1)  # (B, T-1, V)

        # Gather log prob of the actual tokens chosen
        target_ids    = input_ids[:, 1:]               # (B, T-1)
        token_logprobs = log_probs_all.gather(
            dim=-1,
            index=target_ids.unsqueeze(-1)
        ).squeeze(-1)                                  # (B, T-1)

        # Zero out prompt positions (only care about response log probs)
        resp_mask = response_mask[:, 1:]               # (B, T-1)
        return token_logprobs * resp_mask

    def compute_advantages(
        self,
        rewards: torch.Tensor,       # (B,) scalar reward per sequence
        values: torch.Tensor,        # (B, T) value predictions
        response_mask: torch.Tensor, # (B, T) 1 = response token
        gamma: float = 1.0,
        lam: float = 0.95,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Compute Generalised Advantage Estimates (GAE).

        GAE(t) = sum_l (gamma*lam)^l * delta(t+l)
        where delta(t) = r(t) + gamma*V(t+1) - V(t)

        For RLHF: reward is only given at the last response token.
        All other timesteps have r=0 until the final token.

        Returns:
            advantages: (B, T) advantage estimates
            returns:    (B, T) returns = advantages + values
        """
        B, T = values.shape
        advantages = torch.zeros_like(values)
        lastgaelam = 0.0

        # Work backwards through response tokens
        for t in reversed(range(T)):
            is_last = (t == T - 1)
            # Terminal reward: assign scalar reward to last response token
            # (zero for all other tokens)
            last_token_mask = response_mask[:, t] * (
                1 - (response_mask[:, t + 1] if t < T - 1 else torch.zeros_like(response_mask[:, 0]))
            )
            r_t = rewards * last_token_mask

            if is_last:
                next_value = torch.zeros(B, device=values.device)
            else:
                next_value = values[:, t + 1]

            delta       = r_t + gamma * next_value - values[:, t]
            lastgaelam  = delta + gamma * lam * lastgaelam
            advantages[:, t] = lastgaelam

        returns = advantages + values
        return advantages, returns

    @torch.no_grad()
    def rollout(
        self,
        prompts: list[torch.Tensor],
    ) -> dict:
        """
        Generate responses for a batch of prompts and score them.

        Returns a dict with all data needed for the PPO update.
        """
        self.actor.eval()

        batch_input_ids  = []
        batch_resp_mask  = []
        batch_logprobs   = []
        batch_ref_lprobs = []
        batch_rewards    = []

        for prompt in prompts:
            # ── Generate response ─────────────────────────────────────────────
            prompt_len = prompt.shape[0]
            full_ids = self.actor.generate(
                prompt.unsqueeze(0).to(self.device),
                max_new_tokens=self.cfg.max_new_tokens,
                temperature=0.9,
                top_p=0.95,
            )[0]                                    # (T_full,)

            # ── Build response mask ────────────────────────────────────────────
            resp_mask = torch.zeros_like(full_ids)
            resp_mask[prompt_len:] = 1              # 1 for generated tokens

            # ── Score with reward model ───────────────────────────────────────
            full_ids_2d = full_ids.unsqueeze(0)     # (1, T)
            mask_2d     = resp_mask.unsqueeze(0)    # (1, T)
            reward = self.reward_model(full_ids_2d, mask_2d).squeeze().item()

            # ── Compute actor and reference log probs ─────────────────────────
            actor_lp = self.compute_logprobs(
                self.actor, full_ids_2d, mask_2d
            )[0]    # (T,)

            ref_lp = self.compute_logprobs(
                self.ref_model, full_ids_2d, mask_2d
            )[0]    # (T,)

            batch_input_ids.append(full_ids)
            batch_resp_mask.append(resp_mask)
            batch_logprobs.append(actor_lp)
            batch_ref_lprobs.append(ref_lp)
            batch_rewards.append(reward)

        # KL-adjusted rewards: r_kl = r_scalar - kl_coef * KL(actor || ref)
        # KL(actor || ref) per token ≈ actor_logp - ref_logp
        adjusted_rewards = []
        for i in range(len(prompts)):
            per_token_kl = batch_logprobs[i] - batch_ref_lprobs[i]
            kl_penalty   = self.kl_coef * per_token_kl.sum().item()
            adjusted_rewards.append(batch_rewards[i] - kl_penalty)

        self.actor.train()

        return {
            "input_ids":     batch_input_ids,
            "resp_mask":     batch_resp_mask,
            "old_logprobs":  batch_logprobs,
            "rewards":       torch.tensor(adjusted_rewards, device=self.device),
        }

    def ppo_update(self, rollout_data: dict) -> dict[str, float]:
        """
        Run PPO update on a collected rollout.

        PPO clip objective:
          ratio = exp(new_logp - old_logp)
          L_clip = min( ratio * A, clip(ratio, 1-eps, 1+eps) * A )

        The clipping prevents the policy from changing too much in one step
        (which would destabilise training).
        """
        total_policy_loss  = 0.0
        total_value_loss   = 0.0
        total_entropy      = 0.0
        n_updates          = 0

        for epoch in range(self.cfg.ppo_epochs):
            # Process mini-batches
            indices = torch.randperm(len(rollout_data["input_ids"]))
            mb_size = self.cfg.ppo_mini_batch

            for start in range(0, len(indices), mb_size):
                mb_idx = indices[start : start + mb_size]

                mb_ids      = [rollout_data["input_ids"][i]    for i in mb_idx]
                mb_mask     = [rollout_data["resp_mask"][i]    for i in mb_idx]
                mb_old_lp   = [rollout_data["old_logprobs"][i] for i in mb_idx]
                mb_rewards  = rollout_data["rewards"][mb_idx]

                # Pad to same length
                max_len = max(x.shape[0] for x in mb_ids)
                padded_ids  = torch.zeros(len(mb_idx), max_len, dtype=torch.long,
                                          device=self.device)
                padded_mask = torch.zeros(len(mb_idx), max_len, dtype=torch.long,
                                          device=self.device)
                padded_old  = torch.zeros(len(mb_idx), max_len,
                                          device=self.device)

                for i, (ids, msk, olp) in enumerate(zip(mb_ids, mb_mask, mb_old_lp)):
                    L = ids.shape[0]
                    padded_ids[i,  :L] = ids
                    padded_mask[i, :L] = msk
                    padded_old[i,  :L] = olp

                # Forward pass
                out    = self.actor(padded_ids)
                logits = out["logits"]                          # (B, T, V)
                log_probs_all = torch.log_softmax(logits[:, :-1, :], dim=-1)
                new_token_lp  = log_probs_all.gather(
                    dim=-1,
                    index=padded_ids[:, 1:].unsqueeze(-1)
                ).squeeze(-1)                                   # (B, T-1)
                new_logprobs  = new_token_lp * padded_mask[:, 1:]

                # Value head
                hidden = self.actor.norm_final(
                    self.actor.embed_tokens(padded_ids)
                )                                               # rough; use last block
                values = self.value_head(hidden).squeeze(-1)   # (B, T)

                # Advantages
                advantages, returns = self.compute_advantages(
                    mb_rewards, values.detach(), padded_mask,
                    self.cfg.gamma, self.cfg.lam
                )
                advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

                # PPO clip loss
                ratio       = torch.exp(new_logprobs - padded_old[:, 1:])
                adv         = advantages[:, 1:]
                surr1       = ratio * adv
                surr2       = torch.clamp(ratio, 1 - self.cfg.cliprange,
                                          1 + self.cfg.cliprange) * adv
                policy_loss = -torch.min(surr1, surr2).mean()

                # Value loss (Huber loss for stability)
                value_loss = torch.nn.functional.huber_loss(
                    values[:, 1:] * padded_mask[:, 1:],
                    returns[:, 1:] * padded_mask[:, 1:],
                )

                # Entropy bonus (encourages exploration)
                probs   = torch.softmax(logits[:, :-1, :], dim=-1)
                entropy = -(probs * torch.log_softmax(logits[:, :-1, :], dim=-1)).sum(-1)
                entropy_loss = -(entropy * padded_mask[:, 1:].float()).mean()

                loss = policy_loss + 0.5 * value_loss + 0.01 * entropy_loss

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(self.actor.parameters()) + list(self.value_head.parameters()),
                    1.0
                )
                self.optimizer.step()

                total_policy_loss += policy_loss.item()
                total_value_loss  += value_loss.item()
                total_entropy     += entropy_loss.item()
                n_updates         += 1

        n = max(1, n_updates)
        return {
            "policy_loss": total_policy_loss / n,
            "value_loss":  total_value_loss  / n,
            "entropy":     total_entropy     / n,
        }

    def adaptive_kl_update(self, kl_actual: float):
        """
        Adaptively adjust KL coefficient based on actual KL divergence.
        If KL > target: increase coefficient (penalise more)
        If KL < target: decrease coefficient (penalise less)
        """
        target = self.cfg.target_kl
        if kl_actual > 1.5 * target:
            self.kl_coef *= 1.5
        elif kl_actual < target / 1.5:
            self.kl_coef /= 1.5
        self.kl_coef = max(0.01, min(self.kl_coef, 2.0))


# ─────────────────────────────────────────────────────────────────────────────
# MAIN RLHF TRAINING FUNCTION
# ─────────────────────────────────────────────────────────────────────────────

def train_rlhf(cfg: RLHFConfig):
    """
    Full RLHF training loop:
      1. Load SFT model as actor
      2. Create frozen reference model (copy of SFT)
      3. Load trained reward model
      4. Run PPO optimisation
    """
    from model.gpt import LanguageModel
    from datasets import load_dataset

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
    console.rule("[bold blue]RLHF Training (PPO)")

    # ── Load components ───────────────────────────────────────────────────────
    tokenizer  = MyTokenizer(cfg.tokenizer_path)
    console.print(f"  Tokenizer: {tokenizer}")

    # Actor: SFT model (will be updated)
    console.print(f"  Loading actor from: {cfg.sft_ckpt}")
    actor = LanguageModel.load(cfg.sft_ckpt, device=str(device))

    # Reference: frozen copy of SFT model
    import copy
    ref_model = copy.deepcopy(actor).to(device)
    console.print(f"  Reference model created (frozen copy of SFT).")

    # Reward model
    rm_path = cfg.rm_ckpt or os.path.join(cfg.rm_checkpoint_dir, "best.pt")
    console.print(f"  Loading reward model from: {rm_path}")
    reward_model = RewardModel.load(rm_path, device=str(device))

    # ── PPO Trainer ───────────────────────────────────────────────────────────
    trainer = PPOTrainer(actor, ref_model, reward_model, tokenizer, cfg, device)

    # ── Prompt dataset ────────────────────────────────────────────────────────
    # Use prompts from the preference dataset (just the question part)
    console.print(f"  Loading prompts from: {cfg.preference_dataset}")
    raw_ds = load_dataset(cfg.preference_dataset, split="train")
    prompts = []
    for item in raw_ds:
        text = item.get("chosen", "")
        if "Human:" in text:
            prompt = text.split("Human:")[1].split("Assistant:")[0].strip()
            ids = tokenizer.encode(f"<|user|>\n{prompt}<|end|>\n<|assistant|>\n",
                                   add_bos=True, add_eos=False,
                                   max_length=cfg.max_seq_len // 2)
            prompts.append(torch.tensor(ids, dtype=torch.long))
        if len(prompts) >= 10_000:
            break

    console.print(f"  Loaded {len(prompts):,} prompts.")

    if HAS_WANDB:
        import wandb as _wandb
        _wandb.init(project=cfg.wandb_project,
                    name=cfg.wandb_run_name,
                    config=cfg.__dict__)

    os.makedirs(cfg.checkpoint_dir, exist_ok=True)

    # ── PPO training loop ─────────────────────────────────────────────────────
    console.rule("[bold green]PPO Training Loop")
    best_reward = -float("inf")

    for ppo_step in range(cfg.ppo_steps):
        # Sample a batch of prompts
        import random
        batch_prompts = random.sample(prompts, min(cfg.ppo_batch_size, len(prompts)))

        # ── Rollout: generate responses + score ───────────────────────────────
        rollout_data = trainer.rollout(batch_prompts)
        mean_reward  = rollout_data["rewards"].mean().item()

        # ── PPO update ────────────────────────────────────────────────────────
        ppo_metrics  = trainer.ppo_update(rollout_data)

        # ── KL tracking ───────────────────────────────────────────────────────
        # Approximate KL: mean(old_lp - new_lp) over response tokens
        kl_approx = 0.0  # would compute from rollout data in full implementation
        trainer.adaptive_kl_update(kl_approx)

        if ppo_step % 10 == 0:
            console.print(
                f"  PPO step {ppo_step:4,}  "
                f"reward {mean_reward:.3f}  "
                f"pol_loss {ppo_metrics['policy_loss']:.4f}  "
                f"val_loss {ppo_metrics['value_loss']:.4f}  "
                f"kl_coef {trainer.kl_coef:.3f}"
            )

            if HAS_WANDB:
                import wandb as _wandb
                _wandb.log({
                    "ppo/mean_reward":   mean_reward,
                    "ppo/policy_loss":   ppo_metrics["policy_loss"],
                    "ppo/value_loss":    ppo_metrics["value_loss"],
                    "ppo/entropy":       ppo_metrics["entropy"],
                    "ppo/kl_coef":       trainer.kl_coef,
                    "step":              ppo_step,
                })

        if mean_reward > best_reward:
            best_reward = mean_reward
            best_path   = os.path.join(cfg.checkpoint_dir, "best.pt")
            actor.save(best_path, extra={"step": ppo_step, "reward": mean_reward})
            console.print(f"  [green]Best RLHF model saved (reward={mean_reward:.3f})[/green]")

        if ppo_step % 100 == 0 and ppo_step > 0:
            ckpt_path = os.path.join(cfg.checkpoint_dir, f"step_{ppo_step:05d}.pt")
            actor.save(ckpt_path)

    console.rule("[bold green]RLHF Complete")
    console.print(f"  Best mean reward: {best_reward:.3f}")
    if HAS_WANDB:
        import wandb as _wandb
        _wandb.finish()

    return actor


def main():
    parser = argparse.ArgumentParser(description="RLHF training with PPO")
    parser.add_argument("--sft-ckpt",   required=True, help="Path to SFT checkpoint")
    parser.add_argument("--rm-ckpt",    default=None,  help="Path to reward model checkpoint")
    parser.add_argument("--output-dir", default="./checkpoints/rlhf")
    parser.add_argument("--tokenizer",  default="./tokenizer/tokenizer.json")
    parser.add_argument("--ppo-steps",  type=int, default=2000)
    args = parser.parse_args()

    cfg = RLHFConfig(
        sft_ckpt       = args.sft_ckpt,
        rm_ckpt        = args.rm_ckpt or "",
        checkpoint_dir = args.output_dir,
        tokenizer_path = args.tokenizer,
        ppo_steps      = args.ppo_steps,
    )
    train_rlhf(cfg)


if __name__ == "__main__":
    main()
