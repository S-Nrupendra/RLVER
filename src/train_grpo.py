"""
Multi-Turn GRPO Training for RLVER Multi-Dimensional Reward.

Custom training loop where ALL agent turns across the full multi-turn
conversation are part of the policy gradient (not just turn 1).

This matches the original RLVER approach where the policy gradient
optimizes all NPC responses across all conversation turns.

Training loop per step:
  1. Run N multi-turn conversations (rollouts) per profile
  2. Collect token-level log probs for ALL agent response tokens in ALL turns
  3. Compute composite reward from terminal emotion + sub-rewards
  4. GRPO advantage: normalize rewards within each profile group
  5. PPO-clipped policy gradient over ALL agent tokens + KL penalty vs reference
  6. Update model

Usage:
    python -m src.train_grpo --config configs/baseline.yaml
"""

import os
import re
import json
import math
import random
import logging
import argparse
from pathlib import Path
from dataclasses import dataclass, field
from collections import defaultdict

import yaml
import torch
import torch.nn.functional as F
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup
from peft import LoraConfig, get_peft_model

from .sage_simulator import LocalLLM, SAGESimulator
from .rewards import (
    RewardWeights,
    NLICoherenceScorer,
    EmpathyScorer,
    compute_empathy_markers,
    compute_length_penalty,
    compute_emotion_reward,
)
from .dataset import (
    load_profiles, generate_openings,
    SYSTEM_PROMPT_THINK, SYSTEM_PROMPT_NO_THINK,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def extract_response_text(text: str) -> str:
    """Strip <think>...</think> tags to get visible response."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    return cleaned if cleaned else text.strip()


# ═══════════════════════════════════════════════════════════════════════════════
# Rollout data structure
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class Rollout:
    """Data from one multi-turn conversation rollout."""
    profile_id: str
    input_ids: torch.Tensor         # (seq_len,) full conversation token ids
    agent_mask: torch.Tensor        # (seq_len,) 1 for agent tokens, 0 elsewhere
    old_log_probs: torch.Tensor     # (seq_len-1,) log probs at generation time
    reward: float
    reward_breakdown: dict
    num_turns: int
    advantage: float = 0.0          # set during GRPO advantage computation


# ═══════════════════════════════════════════════════════════════════════════════
# Multi-Turn GRPO Trainer
# ═══════════════════════════════════════════════════════════════════════════════

class MultiTurnGRPOTrainer:
    """
    Custom multi-turn GRPO trainer.

    Unlike TRL's GRPOTrainer (which optimizes a single completion),
    this trainer runs full multi-turn conversations and includes ALL
    agent response tokens across ALL turns in the policy gradient.

    GRPO (Group Relative Policy Optimization):
      - Generate N rollouts per prompt
      - Normalize rewards within each prompt group
      - advantage_i = (reward_i - mean) / std
      - No critic model needed

    Reference model for KL penalty:
      - Uses LoRA's disable_adapter_layers() to get base model log probs
      - No separate model copy needed (saves ~3GB VRAM)
    """

    def __init__(self, config: dict, model, tokenizer, sage_llm,
                 nli_scorer, empathy_scorer, profiles, openings_map,
                 resume_from_checkpoint: str | None = None):
        self.config = config
        self.model = model
        self.tokenizer = tokenizer
        self.sage_llm = sage_llm
        self.nli_scorer = nli_scorer
        self.empathy_scorer = empathy_scorer
        self.profiles = profiles
        self.openings_map = openings_map
        self.resume_from_checkpoint = resume_from_checkpoint

        train_cfg = config.get("training", {})
        self.num_turns = train_cfg.get("reward_turns", 5)
        self.num_generations = train_cfg.get("num_generations", 4)
        self.max_new_tokens = train_cfg.get("max_completion_length", 256)
        self.temperature = train_cfg.get("generation_temperature", 0.7)
        self.batch_size = train_cfg.get("batch_size", 2)
        self.grad_accum_steps = train_cfg.get("gradient_accumulation", 8)
        self.num_epochs = train_cfg.get("num_epochs", 1)
        self.lr = train_cfg.get("learning_rate", 1e-5)
        self.kl_coeff = train_cfg.get("kl_coeff", 0.04)
        self.clip_range = train_cfg.get("clip_range", 0.2)
        self.max_grad_norm = train_cfg.get("max_grad_norm", 1.0)
        self.save_steps = train_cfg.get("save_steps", 50)
        self.logging_steps = train_cfg.get("logging_steps", 1)
        self.use_think = train_cfg.get("use_think", False)

        self.system_prompt = SYSTEM_PROMPT_THINK if self.use_think else SYSTEM_PROMPT_NO_THINK
        self.output_dir = config.get("output_dir", "outputs/baseline")
        os.makedirs(self.output_dir, exist_ok=True)

        self.weights = RewardWeights(
            alpha=config["reward"]["alpha"],
            beta=config["reward"]["beta"],
            gamma=config["reward"]["gamma"],
            delta=config["reward"]["delta"],
        )

        # Optimizer
        self.optimizer = torch.optim.AdamW(
            [p for p in self.model.parameters() if p.requires_grad],
            lr=self.lr, betas=(0.9, 0.999), weight_decay=0.01,
        )

        self.global_step = 0
        self.resume_epoch = 0
        self.resume_step_in_epoch = 0
        self.device = next(self.model.parameters()).device

    def _move_optimizer_state_to_device(self):
        for state in self.optimizer.state.values():
            for key, value in state.items():
                if torch.is_tensor(value):
                    state[key] = value.to(self.device)

    def _load_checkpoint(self, checkpoint_path: str, scheduler=None):
        state_path = os.path.join(checkpoint_path, "trainer_state.pt")
        legacy_json_path = os.path.join(checkpoint_path, "trainer_state.json")

        if os.path.exists(state_path):
            try:
                state = torch.load(state_path, map_location="cpu", weights_only=False)
            except TypeError:
                state = torch.load(state_path, map_location="cpu")
        elif os.path.exists(legacy_json_path):
            with open(legacy_json_path, "r") as f:
                state = json.load(f)
        else:
            logger.warning(f"Checkpoint state not found in {checkpoint_path}; starting fresh")
            return

        self.global_step = int(state.get("global_step", 0))
        self.resume_epoch = int(state.get("next_epoch", state.get("epoch", 0)))
        self.resume_step_in_epoch = int(state.get("next_step_in_epoch", state.get("step_in_epoch", 0)))

        optimizer_state = state.get("optimizer_state_dict")
        if optimizer_state:
            self.optimizer.load_state_dict(optimizer_state)
            self._move_optimizer_state_to_device()

        scheduler_state = state.get("scheduler_state_dict")
        if scheduler is not None and scheduler_state:
            scheduler.load_state_dict(scheduler_state)

        if "python_random_state" in state:
            random.setstate(state["python_random_state"])
        if "numpy_random_state" in state:
            np.random.set_state(state["numpy_random_state"])
        if "torch_random_state" in state:
            torch.set_rng_state(state["torch_random_state"])
        if torch.cuda.is_available() and "torch_cuda_random_state_all" in state:
            torch.cuda.set_rng_state_all(state["torch_cuda_random_state_all"])

        logger.info(
            f"Loaded checkpoint state from {checkpoint_path} (global_step={self.global_step}, "
            f"resume_epoch={self.resume_epoch}, resume_step_in_epoch={self.resume_step_in_epoch})"
        )

    # ── Log prob computation ─────────────────────────────────────────────────

    def _compute_log_probs(self, input_ids: torch.Tensor,
                           use_reference: bool = False) -> torch.Tensor:
        """
        Compute per-token log probs for a sequence.

        Args:
            input_ids: (seq_len,) token ids
            use_reference: If True, disable LoRA adapters to get base model probs

        Returns:
            (seq_len - 1,) tensor of log probs for each predicted token
        """
        ids = input_ids.unsqueeze(0).to(self.device)

        # CRITICAL: use try/finally so adapters are always re-enabled
        # even if the forward pass raises (OOM, etc.). Otherwise adapters
        # stay disabled silently and training continues on base model.
        if use_reference:
            self.model.disable_adapter_layers()
        try:
            with torch.no_grad():
                logits = self.model(ids).logits  # (1, seq_len, vocab)
        finally:
            if use_reference:
                self.model.enable_adapter_layers()

        # Shift: logits[t] predicts token[t+1]
        shift_logits = logits[0, :-1, :]               # (seq_len-1, vocab)
        shift_targets = ids[0, 1:]                      # (seq_len-1,) already on device
        log_probs = F.log_softmax(shift_logits, dim=-1)
        token_log_probs = log_probs.gather(1, shift_targets.unsqueeze(1)).squeeze(1)
        return token_log_probs  # (seq_len - 1,)

    # ── Agent mask computation ───────────────────────────────────────────────

    def _build_agent_mask(self, messages: list) -> tuple:
        """
        Build a binary mask identifying agent response tokens in the
        full tokenized conversation.

        Strategy: Use offset_mapping to map character positions to token
        positions. Find where each assistant message's content appears in
        the full text string, then map those character ranges to token indices.
        This avoids tokenization misalignment from incremental tokenization.
        """
        full_text = self.tokenizer.apply_chat_template(
            messages, tokenize=False)

        # Tokenize with offset mapping for exact char→token alignment
        # NOTE: return_offsets_mapping requires a fast (Rust) tokenizer
        assert self.tokenizer.is_fast, (
            "Fast tokenizer required for offset_mapping. "
            "Ensure tokenizers package is installed."
        )
        encoding = self.tokenizer(
            full_text, return_tensors="pt", return_offsets_mapping=True)
        full_ids = encoding.input_ids[0]
        offset_mapping = encoding.offset_mapping[0]  # (seq_len, 2) char start/end per token

        mask = torch.zeros(len(full_ids), dtype=torch.float32)

        # Find each assistant message's content in the full text
        for msg in messages:
            if msg["role"] != "assistant":
                continue
            content = msg["content"]
            if not content:
                continue

            # Find the content string within full_text
            # Search from after the last found position to handle duplicates
            content_start = full_text.find(content)
            if content_start == -1:
                logger.warning(f"Could not find assistant content in full text, skipping")
                continue
            content_end = content_start + len(content)

            # Map character range to token indices using offset_mapping
            for tok_idx in range(len(offset_mapping)):
                tok_start, tok_end = offset_mapping[tok_idx].tolist()
                if tok_end == 0:
                    continue  # special token
                # Token overlaps with assistant content
                if tok_start >= content_start and tok_end <= content_end:
                    mask[tok_idx] = 1.0

            # Move search position past this content for handling duplicates
            full_text = (full_text[:content_start]
                         + "\x00" * len(content)
                         + full_text[content_end:])

        return full_ids, mask

    # ── Rollout generation ───────────────────────────────────────────────────

    @torch.no_grad()
    def generate_rollout(self, profile: dict, opening: str) -> Rollout:
        """
        Run a full multi-turn conversation and collect data for training.

        ALL agent turns are generated by the current policy model.
        Returns a Rollout with token ids, agent mask, log probs, and reward.
        """
        self.model.eval()

        sim = SAGESimulator(self.sage_llm, profile, initial_emo_point=30)
        sim.history.append({"role": "user", "content": opening})

        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": opening},
        ]

        all_coherence = []
        all_empathy = []
        all_length = []
        actual_turns = 0

        for turn in range(self.num_turns):
            # Generate agent response from current policy
            context_text = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True)
            context_ids = self.tokenizer(
                context_text, return_tensors="pt").input_ids.to(self.device)

            # Guard: skip if context already too long for model
            max_model_len = getattr(self.model.config, "max_position_embeddings", 32768)
            if context_ids.shape[1] + self.max_new_tokens > max_model_len:
                logger.warning(f"Context too long ({context_ids.shape[1]} tokens), "
                               f"ending conversation at turn {turn}")
                break

            output = self.model.generate(
                context_ids,
                max_new_tokens=self.max_new_tokens,
                temperature=self.temperature,
                do_sample=True,
                top_p=0.9,
                pad_token_id=self.tokenizer.eos_token_id,
            )
            response_ids = output[0][context_ids.shape[1]:]
            response_text = self.tokenizer.decode(response_ids, skip_special_tokens=True)
            visible_text = extract_response_text(response_text)

            # Guard: if model generated empty text, skip this turn to avoid
            # empty assistant messages confusing the chat template / mask
            if not visible_text.strip():
                visible_text = "..."

            # Store the SAME text used for evaluation in messages, so
            # _build_agent_mask can find it reliably via full_text.find()
            messages.append({"role": "assistant", "content": visible_text})
            actual_turns += 1

            # Score sub-rewards for this turn
            last_user_msg = sim.history[-1]["content"]
            if self.nli_scorer is not None and self.weights.beta > 0:
                all_coherence.append(self.nli_scorer.score(last_user_msg, visible_text))
            else:
                all_coherence.append(0.0)

            if self.empathy_scorer is not None and self.weights.gamma > 0:
                all_empathy.append(self.empathy_scorer.score(visible_text))
            else:
                all_empathy.append(compute_empathy_markers(visible_text))

            all_length.append(compute_length_penalty(visible_text))

            # SAGE evaluates + generates user reply
            user_reply, emo_point, emo_state, is_done = sim.step(visible_text)
            messages.append({"role": "user", "content": user_reply})

            if is_done:
                break

        # Build full token sequence and agent mask
        full_ids, agent_mask = self._build_agent_mask(messages)

        # Compute log probs under current policy
        old_log_probs = self._compute_log_probs(full_ids, use_reference=False)

        # Compute composite reward
        r_emotion = compute_emotion_reward(sim.emo_point)
        r_coherence = np.mean(all_coherence) if all_coherence else 0.0
        r_empathy = np.mean(all_empathy) if all_empathy else 0.0
        r_length = np.mean(all_length) if all_length else 1.0

        reward = (self.weights.alpha * r_emotion
                  + self.weights.beta * r_coherence
                  + self.weights.gamma * r_empathy
                  + self.weights.delta * r_length)

        breakdown = {
            "r_emotion": r_emotion, "r_coherence": r_coherence,
            "r_empathy": r_empathy, "r_length": r_length,
            "total": reward, "final_emo_point": sim.emo_point,
            "final_emo_state": sim.emo_state, "num_turns": actual_turns,
        }

        return Rollout(
            profile_id=profile["id"],
            input_ids=full_ids.cpu(),
            agent_mask=agent_mask.cpu(),
            old_log_probs=old_log_probs.cpu(),
            reward=reward,
            reward_breakdown=breakdown,
            num_turns=actual_turns,
        )

    # ── Training step ────────────────────────────────────────────────────────

    def train_step(self, batch_profiles: list, batch_openings: list) -> dict:
        """
        One optimization step:
          1. Generate N rollouts per profile (multi-turn conversations)
          2. GRPO advantage computation (normalize within profile groups)
          3. Forward pass for new log probs
          4. PPO clipped loss on ALL agent tokens across ALL turns
          5. KL penalty against reference (base model without LoRA)
        """
        # Phase 1: Collect rollouts
        self.model.eval()
        all_rollouts = []
        profile_groups = defaultdict(list)

        for profile, opening in zip(batch_profiles, batch_openings):
            for _ in range(self.num_generations):
                try:
                    rollout = self.generate_rollout(profile, opening)
                except Exception as e:
                    logger.warning(f"Rollout failed for profile {profile.get('id', '?')}: {e}. Skipping.")
                    torch.cuda.empty_cache()
                    continue
                all_rollouts.append(rollout)
                profile_groups[profile["id"]].append(rollout)

        if not all_rollouts:
            return {"loss": 0.0}

        # Phase 2: GRPO advantage computation
        # Only skip if rewards are EXACTLY identical (truly no signal).
        # Otherwise, use a larger epsilon in the denominator so small variance
        # still produces useful gradient signal without numerical instability.
        STD_EPS = 1e-4
        for pid, rollouts in profile_groups.items():
            rewards = torch.tensor([r.reward for r in rollouts],
                                    dtype=torch.float32)
            if len(rollouts) > 1:
                mean_r = rewards.mean()
                std_r = rewards.std()
                # If all rollouts have truly identical rewards, no signal
                if (rewards.max() - rewards.min()).item() < 1e-6:
                    for r in rollouts:
                        r.advantage = 0.0
                else:
                    # Use advantage = (r - mean) / (std + eps) — always valid
                    denom = std_r.item() + STD_EPS
                    for i, r in enumerate(rollouts):
                        adv = ((rewards[i] - mean_r).item()) / denom
                        r.advantage = float(np.clip(adv, -5.0, 5.0))
            else:
                rollouts[0].advantage = 0.0

        # Phase 3: Compute reference log probs (disable LoRA → base model)
        ref_log_probs_list = []
        for rollout in all_rollouts:
            ref_lp = self._compute_log_probs(rollout.input_ids, use_reference=True)
            ref_log_probs_list.append(ref_lp.cpu())

        # Phase 4: Policy gradient (per-rollout backward to avoid OOM)
        # Each rollout's loss is backpropagated individually so we don't
        # hold all computation graphs in memory simultaneously.
        # NOTE: model is kept in eval() mode to disable LoRA dropout during
        # the forward pass. Gradients still flow through LoRA params because
        # requires_grad is independent of train/eval mode. This prevents
        # spurious ratio != 1 bias from dropout randomness.
        self.model.eval()
        total_pg_loss = 0.0
        total_kl_loss = 0.0
        total_agent_tokens = 0
        n = len(all_rollouts)

        for rollout, ref_lp in zip(all_rollouts, ref_log_probs_list):
            ids = rollout.input_ids.unsqueeze(0).to(self.device)

            # Forward pass for new log probs
            logits = self.model(ids).logits
            shift_logits = logits[0, :-1, :]
            shift_targets = ids[0, 1:]  # already on device
            new_log_probs = F.log_softmax(shift_logits, dim=-1)
            new_token_lp = new_log_probs.gather(
                1, shift_targets.unsqueeze(1)).squeeze(1)

            # Agent mask (shifted to align with log probs)
            mask = rollout.agent_mask[1:].to(self.device)
            n_agent_tokens = mask.sum().clamp(min=1)

            # Policy ratio
            old_lp = rollout.old_log_probs.to(self.device)
            ratio = torch.exp(new_token_lp - old_lp)

            # PPO clipped surrogate loss
            adv = rollout.advantage
            pg_loss1 = -adv * ratio
            pg_loss2 = -adv * torch.clamp(ratio, 1.0 - self.clip_range,
                                            1.0 + self.clip_range)
            pg_loss = (torch.max(pg_loss1, pg_loss2) * mask).sum() / n_agent_tokens

            # KL penalty — low-variance estimator from original RLVER
            # KL(pi || ref) ≈ (ratio_ref - log_ratio_ref - 1)
            # where ratio_ref = exp(ref_lp - new_lp), log_ratio_ref = ref_lp - new_lp
            # This is always >= 0 (proper KL, no negative rewards for divergence)
            ref_lp_dev = ref_lp.to(self.device)
            log_ratio_ref = ref_lp_dev - new_token_lp
            kl_per_token = (torch.exp(log_ratio_ref) - log_ratio_ref - 1.0)
            kl_per_token = torch.clamp(kl_per_token, min=0.0, max=10.0) * mask
            kl_loss = self.kl_coeff * kl_per_token.sum() / n_agent_tokens

            # Backward per rollout to avoid holding all graphs in memory (OOM fix)
            rollout_loss = (pg_loss + kl_loss) / n

            # Guard against NaN/Inf which would corrupt gradients
            if not torch.isfinite(rollout_loss):
                logger.warning(f"Non-finite loss detected (loss={rollout_loss.item()}), "
                               f"skipping this rollout's backward pass")
                del logits, new_log_probs, new_token_lp, ratio
                del pg_loss, kl_loss, rollout_loss
                torch.cuda.empty_cache()
                continue

            rollout_loss.backward()

            # Accumulate scalar metrics only (no graph retention)
            total_pg_loss += pg_loss.item()
            total_kl_loss += kl_loss.item()
            total_agent_tokens += n_agent_tokens.item()

            # Free GPU memory between rollouts
            del logits, new_log_probs, new_token_lp, ratio
            del pg_loss, kl_loss, rollout_loss
            torch.cuda.empty_cache()

        return {
            "loss": (total_pg_loss + total_kl_loss) / n,
            "pg_loss": total_pg_loss / n,
            "kl_loss": total_kl_loss / n,
            "mean_reward": np.mean([r.reward for r in all_rollouts]),
            "mean_emo_point": np.mean([r.reward_breakdown["final_emo_point"]
                                       for r in all_rollouts]),
            "mean_turns": np.mean([r.num_turns for r in all_rollouts]),
            "agent_tokens": total_agent_tokens,
        }

    # ── Main training loop ───────────────────────────────────────────────────

    def train(self, profile_ids_with_openings: list):
        """
        Full training loop.

        Args:
            profile_ids_with_openings: List of (profile_dict, opening_str) tuples
        """
        total_samples = len(profile_ids_with_openings)
        steps_per_epoch = math.ceil(total_samples / self.batch_size)
        total_steps = steps_per_epoch * self.num_epochs
        total_optim_steps = math.ceil(total_steps / self.grad_accum_steps)

        # Learning rate scheduler
        scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=int(
                self.config.get("training", {}).get("warmup_ratio", 0.05)
                * total_optim_steps),
            num_training_steps=total_optim_steps,
        )

        if self.resume_from_checkpoint:
            self._load_checkpoint(self.resume_from_checkpoint, scheduler=scheduler)

        logger.info(f"Training: {total_samples} profiles, {self.num_epochs} epochs, "
                     f"{steps_per_epoch} steps/epoch, "
                     f"{self.grad_accum_steps} grad_accum, "
                     f"{total_optim_steps} optimizer steps")
        logger.info(f"Multi-turn: {self.num_turns} turns/episode, "
                     f"{self.num_generations} rollouts/profile")
        logger.info(f"Reward: alpha={self.weights.alpha}, beta={self.weights.beta}, "
                     f"gamma={self.weights.gamma}, delta={self.weights.delta}")

        try:
            import wandb
            wandb.init(
                project=os.environ.get("WANDB_PROJECT", "rlver_multidim"),
                name=self.config.get("run_name", "rlver"),
                config=self.config,
            )
            use_wandb = True
        except Exception:
            use_wandb = False
            logger.info("wandb not available, logging to stdout only")

        self.optimizer.zero_grad()
        accum_metrics = defaultdict(list)

        start_epoch = min(self.resume_epoch, self.num_epochs)
        for epoch in range(start_epoch, self.num_epochs):
            # Shuffle data each epoch
            indices = np.random.permutation(total_samples)
            step_start = self.resume_step_in_epoch if epoch == start_epoch else 0

            for step_in_epoch in range(step_start, steps_per_epoch):
                # Get batch
                start = step_in_epoch * self.batch_size
                end = min(start + self.batch_size, total_samples)
                batch_idx = indices[start:end]

                batch_profiles = []
                batch_openings = []
                for idx in batch_idx:
                    profile, opening = profile_ids_with_openings[idx]
                    batch_profiles.append(profile)
                    batch_openings.append(opening)

                # Training step (accumulates gradients)
                metrics = self.train_step(batch_profiles, batch_openings)

                for k, v in metrics.items():
                    accum_metrics[k].append(v)

                self.global_step += 1

                # Optimizer step after gradient accumulation
                if self.global_step % self.grad_accum_steps == 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.max_grad_norm)
                    self.optimizer.step()
                    scheduler.step()
                    self.optimizer.zero_grad()

                # Logging
                if self.global_step % self.logging_steps == 0:
                    avg = {k: np.mean(v) for k, v in accum_metrics.items()}
                    avg["epoch"] = epoch
                    avg["step"] = self.global_step
                    avg["lr"] = scheduler.get_last_lr()[0]
                    logger.info(f"Step {self.global_step}: "
                                f"loss={avg.get('loss', 0):.6f} "
                                f"pg={avg.get('pg_loss', 0):.6f} "
                                f"kl={avg.get('kl_loss', 0):.6f} "
                                f"reward={avg.get('mean_reward', 0):.3f} "
                                f"emo={avg.get('mean_emo_point', 0):.1f} "
                                f"turns={avg.get('mean_turns', 0):.1f}")
                    if use_wandb:
                        wandb.log(avg, step=self.global_step)
                    accum_metrics.clear()

                # Save checkpoint
                if self.global_step % self.save_steps == 0:
                    next_epoch = epoch
                    next_step_in_epoch = step_in_epoch + 1
                    if next_step_in_epoch >= steps_per_epoch:
                        next_epoch = epoch + 1
                        next_step_in_epoch = 0
                    self._save_checkpoint(
                        f"checkpoint-{self.global_step}",
                        scheduler=scheduler,
                        next_epoch=next_epoch,
                        next_step_in_epoch=next_step_in_epoch,
                    )

        # Final save
        self._save_checkpoint(
            "final_model",
            scheduler=scheduler,
            next_epoch=self.num_epochs,
            next_step_in_epoch=0,
        )
        if use_wandb:
            wandb.finish()

    def _save_checkpoint(self, name: str, scheduler=None,
                         next_epoch: int = 0, next_step_in_epoch: int = 0):
        """Save model checkpoint + training state."""
        save_path = os.path.join(self.output_dir, name)
        os.makedirs(save_path, exist_ok=True)
        self.model.save_pretrained(save_path)
        self.tokenizer.save_pretrained(save_path)
        # Save training state for resume.
        state = {
            "global_step": self.global_step,
            "next_epoch": next_epoch,
            "next_step_in_epoch": next_step_in_epoch,
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "python_random_state": random.getstate(),
            "numpy_random_state": np.random.get_state(),
            "torch_random_state": torch.get_rng_state(),
        }
        if torch.cuda.is_available():
            state["torch_cuda_random_state_all"] = torch.cuda.get_rng_state_all()

        torch.save(state, os.path.join(save_path, "trainer_state.pt"))
        with open(os.path.join(save_path, "trainer_state.json"), "w") as f:
            json.dump(
                {
                    "global_step": self.global_step,
                    "next_epoch": next_epoch,
                    "next_step_in_epoch": next_step_in_epoch,
                },
                f,
            )
        logger.info(f"Saved checkpoint: {save_path} (step={self.global_step})")


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="RLVER Multi-Turn GRPO Training")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    parser.add_argument("--generate_openings", action="store_true",
                        help="Generate opening messages and exit")
    args = parser.parse_args()

    config = load_config(args.config)
    logger.info(f"Config: {json.dumps(config, indent=2, default=str)}")

    # ── Set seeds for reproducibility ──
    seed = config.get("seed", 42)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    logger.info(f"Seed set to {seed}")

    # ── Data paths ──
    data_cfg = config["data"]
    train_profiles_path = data_cfg["train_profiles"]
    openings_path = data_cfg.get("openings_path", "data/train_openings.jsonl")

    # ── Step 0: Generate openings if needed ──
    if args.generate_openings:
        sage_cfg = config["sage"]
        sage_llm = LocalLLM(
            model_name_or_path=sage_cfg["model_name"],
            load_in_4bit=sage_cfg.get("load_in_4bit", True),
            max_new_tokens=sage_cfg.get("max_new_tokens", 1024),
            temperature=sage_cfg.get("temperature", 0.5),
        )
        profiles = load_profiles(train_profiles_path)
        generate_openings(profiles, sage_llm, openings_path)
        logger.info("Opening generation complete. Exiting.")
        return

    # ── Step 1: Load data ──
    profiles = load_profiles(train_profiles_path)
    profiles_map = {p["id"]: p for p in profiles}

    # Load pre-generated openings
    openings_map = {}
    if Path(openings_path).exists():
        with open(openings_path, "r", encoding="utf-8") as f:
            for line in f:
                entry = json.loads(line)
                openings_map[entry["id"]] = entry["opening"]
        logger.info(f"Loaded {len(openings_map)} openings")

    # Build (profile, opening) pairs
    training_pairs = []
    for p in profiles:
        if p["id"] in openings_map:
            training_pairs.append((p, openings_map[p["id"]]))

    # Optional subsampling to fit time budget
    max_train_samples = config.get("training", {}).get("max_train_samples", None)
    if max_train_samples and len(training_pairs) > max_train_samples:
        import random as _rand
        _rand.seed(config.get("seed", 42))
        training_pairs = _rand.sample(training_pairs, max_train_samples)
        logger.info(f"Subsampled to {max_train_samples} profiles")

    logger.info(f"Training set: {len(training_pairs)} profiles with openings")

    if not training_pairs:
        logger.error("No training data! Run with --generate_openings first.")
        return

    # ── Step 2: Load model with LoRA ──
    model_cfg = config["model"]
    model_name = model_cfg["name"]
    logger.info(f"Loading model: {model_name}")

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.bfloat16,
        device_map="auto", trust_remote_code=True,
    )

    lora_cfg = config.get("lora", {})
    peft_config = LoraConfig(
        r=lora_cfg.get("r", 16),
        lora_alpha=lora_cfg.get("alpha", 32),
        target_modules=lora_cfg.get("target_modules", [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ]),
        lora_dropout=lora_cfg.get("dropout", 0.05),
        task_type="CAUSAL_LM",
    )
    # Resume from last checkpoint if available
    output_dir = config.get("output_dir", "outputs/baseline")
    resume_from = None
    resume_step = 0
    if Path(output_dir).exists():
        checkpoints = sorted(
            Path(output_dir).glob("checkpoint-*"),
            key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else 0
        )
        if checkpoints:
            resume_from = str(checkpoints[-1])
            # Load step counter from trainer_state.json if present
            state_file = Path(resume_from) / "trainer_state.json"
            if state_file.exists():
                try:
                    with open(state_file, "r") as f:
                        resume_step = json.load(f).get("global_step", 0)
                except Exception:
                    # Fallback: parse step from folder name
                    resume_step = int(Path(resume_from).name.split("-")[-1])
            else:
                resume_step = int(Path(resume_from).name.split("-")[-1])
            logger.info(f"Found existing checkpoint: {resume_from} (global_step={resume_step})")

    if resume_from:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, resume_from, is_trainable=True)
    else:
        model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    # ── Step 3: Load SAGE simulator ──
    sage_cfg = config["sage"]
    sage_llm = LocalLLM(
        model_name_or_path=sage_cfg["model_name"],
        load_in_4bit=sage_cfg.get("load_in_4bit", True),
        max_new_tokens=sage_cfg.get("max_new_tokens", 1024),
        temperature=sage_cfg.get("temperature", 0.5),
    )

    # ── Step 4: Load sub-reward models ──
    reward_cfg = config["reward"]
    nli_scorer = None
    if reward_cfg.get("beta", 0) > 0:
        nli_model = config.get("nli", {}).get(
            "model_name", "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7")
        nli_scorer = NLICoherenceScorer(model_name=nli_model, device="cuda")

    empathy_scorer = None
    if reward_cfg.get("gamma", 0) > 0:
        empathy_scorer = EmpathyScorer(device="cuda")

    # ── Step 5: Create trainer and train ──
    trainer = MultiTurnGRPOTrainer(
        config=config,
        model=model,
        tokenizer=tokenizer,
        sage_llm=sage_llm,
        nli_scorer=nli_scorer,
        empathy_scorer=empathy_scorer,
        profiles=profiles_map,
        openings_map=openings_map,
        resume_from_checkpoint=resume_from,
    )

    logger.info("=" * 60)
    logger.info("Starting Multi-Turn GRPO Training")
    logger.info(f"  Agent: {model_name} (LoRA r={lora_cfg.get('r', 16)})")
    logger.info(f"  SAGE:  {sage_cfg['model_name']} (4-bit)")
    logger.info(f"  Turns: {trainer.num_turns} per episode")
    logger.info(f"  ALL agent turns optimized via policy gradient")
    logger.info("=" * 60)

    trainer.train(training_pairs)
    logger.info("Training complete!")


if __name__ == "__main__":
    main()
