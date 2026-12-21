"""RLVR Post-Training Algorithms: REINFORCE, PPO, GRPO, Dr. GRPO, DAPO, and GFPO.

All six trainers share an identical environment, rollout budget, reference
policy snapshot, entropy telemetry, and evaluation harness for controlled
scientific comparison:

  1. ``REINFORCETrainer``: Policy gradient with exponential moving-average baseline.
  2. ``PPOTrainer``: Actor-Critic with learned per-step GRU Value Critic, GAE,
     and PPO-Clip surrogate.
  3. ``GRPOTrainer``: Critic-free Group Relative Policy Optimization (DeepSeekMath/R1)
     with exact group-normalized advantages, PPO-Clip surrogate, and unbiased
     Schulman k3 KL penalty.
  4. ``DrGRPOTrainer``: Dr. GRPO (Understanding R1-Zero-Like Training, 2025)
     removing 1/|o_i| length normalization bias (fixed max_len denominator) and
     1/std difficulty reweighting (unnormalized centered advantage r_i - mu_G).
  5. ``DAPOTrainer``: DAPO (ByteDance Seed, 2025) combining Asymmetric
     Clip-Higher (eps_low=0.20, eps_high=0.28), Dynamic Sampling (filtering
     zero-variance all-0/all-1 prompt groups), and token-level PG loss.
  6. ``GFPOTrainer``: Critic-free Group Filtered / Length-Efficiency Policy
     Optimization curbing reasoning verbosity inflation without hurting accuracy.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from rlvr.envs import ReasoningEnv, ReasoningTask
from rlvr.policy import (
    AdamW,
    AutoregressivePolicy,
    ValueCritic,
    log_softmax,
    schulman_kl_estimator,
)


@dataclass
class TrainConfig:
    """Shared hyperparameters for RLVR post-training algorithms."""

    steps: int = 100
    prompts_per_step: int = 8
    group_size: int = 8
    ppo_epochs: int = 2
    lr: float = 3.5e-3
    critic_lr: float = 5.0e-3
    clip_eps: float = 0.2
    kl_beta: float = 0.03
    entropy_coef: float = 0.008
    temperature: float = 1.0
    top_p: float = 1.0
    gamma: float = 0.99
    gae_lambda: float = 0.95
    eval_interval: int = 10
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    # GFPO-specific length-efficiency controls
    gfpo_keep_ratio: float = 0.5
    gfpo_nop_weight: float = 1.5
    gfpo_len_bonus: float = 0.35
    # DAPO-specific Asymmetric Clip-Higher & Dynamic Sampling controls
    dapo_clip_low: float = 0.20
    dapo_clip_high: float = 0.28
    dapo_max_oversample_rounds: int = 4
    seed: int = 42


def compute_grpo_advantages(
    rewards: np.ndarray, eps: float = 1e-8
) -> np.ndarray:
    """Exact DeepSeekMath/R1 group-relative advantage normalization.

    For each prompt group ``r = (r_1, ..., r_G)``:
        ``A_i = (r_i - mean(r)) / (std(r) + eps)``
    When all rewards in a group are identical (``std < 1e-12``), returns exact 0.0.
    """
    r = np.asarray(rewards, dtype=np.float64)
    squeeze = r.ndim == 1
    if squeeze:
        r = r[None, :]
    mean = np.mean(r, axis=-1, keepdims=True)
    std = np.std(r, axis=-1, keepdims=True)
    centered = r - mean
    adv = np.where(std > 1e-12, centered / (std + eps), 0.0)
    return adv[0] if squeeze else adv


def compute_drgrpo_advantages(rewards: np.ndarray) -> np.ndarray:
    """Dr. GRPO unbiased group-centered advantage without 1/std difficulty scaling.

    For each prompt group ``r = (r_1, ..., r_G)``:
        ``A_i = r_i - mean(r)``
    Eliminates per-question difficulty reweighting while preserving exact zero
    mean per group and exact zero gradient on uniform-reward groups.
    """
    r = np.asarray(rewards, dtype=np.float64)
    squeeze = r.ndim == 1
    if squeeze:
        r = r[None, :]
    mean = np.mean(r, axis=-1, keepdims=True)
    adv = r - mean
    return adv[0] if squeeze else adv


def compute_gfpo_advantages(
    rewards: np.ndarray,
    lengths: np.ndarray,
    nop_counts: np.ndarray,
    *,
    keep_ratio: float = 0.5,
    nop_weight: float = 1.5,
    len_bonus: float = 0.35,
    eps: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray]:
    """GFPO Group-Filtered Length-Efficiency advantage computation.

    Strictly operates on verified positive-reward trajectories:
      1. Computes reward-per-effective-token efficiency
         ``e_i = r_i / (L_i + nop_weight * nop_i)`` for each verified correct rollout.
      2. When a prompt group contains multiple verified correct rollouts plus
         failures, filters out verbose/bloated positive outliers (``keep_mask = 0``),
         retaining the top ``ceil(keep_ratio * |pos|)`` most concise winners
         alongside negative rollouts, and applies mild efficiency weighting
         strictly among retained positives (keeping every winner strictly above 0.5).
      3. When *all* G rollouts in a group are verified correct (where vanilla GRPO
         stalls with zero advantage), ranks winners by token efficiency so GFPO
         continues compressing superfluous ``NOP`` padding without losing accuracy.

    Returns
    -------
    advantages : np.ndarray, same shape as ``rewards``
    keep_mask : np.ndarray, same shape as ``rewards``, float64 in {0.0, 1.0}
    """
    r = np.asarray(rewards, dtype=np.float64)
    lens = np.asarray(lengths, dtype=np.float64)
    nops = np.asarray(nop_counts, dtype=np.float64)
    squeeze = r.ndim == 1
    if squeeze:
        r = r[None, :]
        lens = lens[None, :]
        nops = nops[None, :]

    n_groups, g_size = r.shape
    adv_out = np.zeros((n_groups, g_size), dtype=np.float64)
    mask_out = np.ones((n_groups, g_size), dtype=np.float64)

    for g in range(n_groups):
        rg = r[g]
        lg = np.maximum(1.0, lens[g])
        ng = np.maximum(0.0, nops[g])

        pos_idx = [i for i in range(g_size) if rg[i] > 0.5]
        neg_idx = [i for i in range(g_size) if rg[i] <= 0.5]

        if not pos_idx:
            # All failures: zero advantage (no spurious reward for short wrong answers)
            continue

        # Efficiency score for positive rollouts: strictly higher for shorter, NOP-free winners
        eff = {i: rg[i] / (lg[i] + nop_weight * ng[i]) for i in pos_idx}

        if not neg_idx:
            # All G rollouts solved the prompt: use pure efficiency contrast to
            # compress redundant NOP/filler steps without risking accuracy loss.
            eff_arr = np.array([eff[i] for i in range(g_size)], dtype=np.float64)
            e_std = float(np.std(eff_arr))
            if e_std > 1e-10:
                adv_out[g] = 0.6 * (eff_arr - float(np.mean(eff_arr))) / (e_std + eps)
            continue

        # Mixed group: sort verified positives from most concise/efficient to most bloated
        pos_sorted = sorted(pos_idx, key=lambda i: (-eff[i], lg[i], ng[i]))
        if len(pos_sorted) >= 2:
            k_pos = max(1, int(np.ceil(keep_ratio * len(pos_sorted))))
            # Only drop positives that are strictly less efficient than the best winner
            best_eff = eff[pos_sorted[0]]
            kept_pos = pos_sorted[:k_pos]
            dropped_pos = [
                i for i in pos_sorted[k_pos:] if eff[i] < best_eff - 1e-9
            ]
            # Keep tied-best winners even if beyond k_pos
            kept_pos = [i for i in pos_sorted if i not in dropped_pos]
        else:
            kept_pos = pos_sorted
            dropped_pos = []

        for j in dropped_pos:
            mask_out[g, j] = 0.0

        kept_all = kept_pos + neg_idx
        mean_eff_pos = float(np.mean([eff[i] for i in kept_pos]))
        adj = np.zeros(len(kept_all), dtype=np.float64)
        for idx_local, i in enumerate(kept_all):
            if i in eff:
                rel_eff = (eff[i] - mean_eff_pos) / (mean_eff_pos + eps)
                adj[idx_local] = float(np.clip(rg[i] * (1.0 + len_bonus * rel_eff), 0.55, 1.45))
            else:
                adj[idx_local] = 0.0

        mu_k = float(np.mean(adj))
        sd_k = float(np.std(adj))
        if sd_k > 1e-12:
            norm_adv = (adj - mu_k) / (sd_k + eps)
            for idx_local, i in enumerate(kept_all):
                adv_out[g, i] = float(norm_adv[idx_local])

    if squeeze:
        return adv_out[0], mask_out[0]
    return adv_out, mask_out


def ppo_clipped_surrogate_loss_and_dlogits(
    policy: AutoregressivePolicy,
    features: np.ndarray,
    actions: np.ndarray,
    mask: np.ndarray,
    old_logps: np.ndarray,
    ref_logps: np.ndarray,
    advantages: np.ndarray,
    *,
    clip_eps: float = 0.2,
    clip_eps_low: float | None = None,
    clip_eps_high: float | None = None,
    kl_beta: float = 0.03,
    entropy_coef: float = 0.008,
    use_clipping: bool = True,
    norm_mode: str = "token_mean",
) -> tuple[float, dict[str, np.ndarray], dict[str, float]]:
    """Exact forward + analytical backward for PPO/GRPO/Dr.GRPO/DAPO/GFPO surrogate + Schulman KL.

    Supports:
      - Asymmetric Clip-Higher bounds (``clip_eps_low``, ``clip_eps_high``) for DAPO.
      - Fixed-constant length-unbiased denominator (``norm_mode="fixed_const"``,
        dividing PG objective by ``B * max_len``) for Dr. GRPO.
      - Token-level normalization (``norm_mode="token_mean"``, dividing by active
        token count ``sum(mask)``) for PPO, GRPO, DAPO, and GFPO.
    """
    chosen_logp, logits, cache = policy.log_probs(features, actions)
    logp_all = log_softmax(logits, axis=-1)
    probs = np.exp(logp_all)

    bsz, seq_len = actions.shape
    total_mask = float(np.sum(mask))
    if total_mask <= 0.0 or seq_len == 0:
        zero_grads = {k: np.zeros_like(v) for k, v in policy.params.items()}
        return 0.0, zero_grads, {
            "loss": 0.0,
            "pg_loss": 0.0,
            "kl": 0.0,
            "entropy": 0.0,
            "clip_frac": 0.0,
        }
    active_norm = total_mask
    if norm_mode == "fixed_const":
        pg_norm = float(bsz * seq_len)
    elif norm_mode == "token_mean":
        pg_norm = active_norm
    else:
        raise ValueError(f"Unsupported norm_mode: {norm_mode!r}")

    eps_low = max(0.0, float(clip_eps if clip_eps_low is None else clip_eps_low))
    eps_high = max(0.0, float(clip_eps if clip_eps_high is None else clip_eps_high))
    kl_beta = max(0.0, float(kl_beta))

    # Importance sampling ratio rho = pi_theta / pi_old
    log_ratio = np.clip(chosen_logp - old_logps, -20.0, 20.0)
    rho = np.exp(log_ratio)

    if use_clipping:
        rho_clip = np.clip(rho, 1.0 - eps_low, 1.0 + eps_high)
        surr1 = rho * advantages
        surr2 = rho_clip * advantages
        # Exact clipped indicator: zero-advantage tokens are never marked clipped
        clipped = (
            ((advantages > 0.0) & (rho > 1.0 + eps_high))
            | ((advantages < 0.0) & (rho < 1.0 - eps_low))
        )
        unclipped = ~clipped
        pg_obj = np.minimum(surr1, surr2)
        d_pg_d_logp = np.where(unclipped, -rho * advantages, 0.0) * mask / pg_norm
        clip_frac = float(np.sum(clipped * mask) / active_norm)
    else:
        pg_obj = chosen_logp * advantages
        d_pg_d_logp = (-advantages) * mask / pg_norm
        clip_frac = 0.0

    pg_loss = -float(np.sum(pg_obj * mask) / pg_norm)

    # Exact unbiased Schulman k3 KL penalty (evaluated over active tokens)
    kl_tok, d_kl_d_logp = schulman_kl_estimator(chosen_logp, ref_logps)
    mean_kl = float(np.sum(kl_tok * mask) / active_norm)
    kl_loss = kl_beta * mean_kl

    # Exact policy Shannon entropy H(pi_theta) >= 0 over active tokens
    ent_tok = np.maximum(0.0, -np.sum(probs * logp_all, axis=-1))
    mean_ent = float(np.sum(ent_tok * mask) / active_norm)
    ent_loss = -entropy_coef * mean_ent

    total_loss = float(pg_loss + kl_loss + ent_loss)

    # Combine analytical gradients into dL / d_logits
    d_chosen_logp = d_pg_d_logp + (kl_beta * d_kl_d_logp * mask / active_norm)
    d_logits = -d_chosen_logp[:, :, None] * probs
    b_idx = np.arange(bsz)[:, None]
    t_idx = np.arange(seq_len)[None, :]
    d_logits[b_idx, t_idx, actions] += d_chosen_logp

    if entropy_coef != 0.0:
        d_logits += (entropy_coef * mask / active_norm)[:, :, None] * probs * (
            logp_all + ent_tok[:, :, None]
        )

    grads = policy.backward(cache, d_logits)
    stats = {
        "loss": total_loss,
        "pg_loss": pg_loss,
        "kl": mean_kl,
        "entropy": mean_ent,
        "clip_frac": clip_frac,
    }
    return total_loss, grads, stats


def evaluate_policy(
    env: ReasoningEnv,
    policy: AutoregressivePolicy,
    tasks: Sequence[ReasoningTask] | None = None,
    *,
    temperature: float = 0.0,
    rng: np.random.Generator | None = None,
) -> dict[str, float]:
    """Evaluate a policy deterministically (or stochastically) on verifiable tasks."""
    eval_set = list(env.eval_tasks if tasks is None else tasks)
    if not eval_set:
        return {
            "solve_rate": 0.0,
            "mean_reward": 0.0,
            "valid_syntax_rate": 0.0,
            "mean_len": 0.0,
            "mean_effective_len": 0.0,
            "mean_nops": 0.0,
            "solved_mean_len": 0.0,
            "policy_entropy": 0.0,
            "n_tasks": 0.0,
        }
    features = np.stack([t.features for t in eval_set], axis=0)
    actions, mask, _, _ = policy.sample(
        features,
        max_len=env.max_len,
        halt_id=env.halt_id,
        rng=rng,
        temperature=temperature,
    )
    # Exact token-level Shannon entropy H(pi_theta) across evaluated trajectories
    _, logits, _ = policy.log_probs(features, actions)
    logp_all = log_softmax(logits, axis=-1)
    probs = np.exp(logp_all)
    ent_tok = np.maximum(0.0, -np.sum(probs * logp_all, axis=-1))
    mean_entropy = float(np.sum(ent_tok * mask) / max(1.0, float(np.sum(mask))))

    solved_flags: list[float] = []
    rewards: list[float] = []
    valid_flags: list[float] = []
    total_lens: list[float] = []
    eff_lens: list[float] = []
    nop_counts: list[float] = []
    solved_lens: list[float] = []

    for i, task in enumerate(eval_set):
        res = env.verify(task, actions[i])
        solved_flags.append(1.0 if res.solved else 0.0)
        rewards.append(res.reward)
        valid_flags.append(1.0 if res.valid_syntax else 0.0)
        total_lens.append(float(res.total_len))
        eff_lens.append(float(res.effective_len))
        nop_counts.append(float(res.nop_count))
        if res.solved:
            solved_lens.append(float(res.total_len))

    return {
        "solve_rate": float(np.mean(solved_flags)),
        "mean_reward": float(np.mean(rewards)),
        "valid_syntax_rate": float(np.mean(valid_flags)),
        "mean_len": float(np.mean(total_lens)),
        "mean_effective_len": float(np.mean(eff_lens)),
        "mean_nops": float(np.mean(nop_counts)),
        "solved_mean_len": float(np.mean(solved_lens)) if solved_lens else float(np.mean(total_lens)),
        "policy_entropy": mean_entropy,
        "n_tasks": float(len(eval_set)),
    }


def run_sft_warmstart(
    env: ReasoningEnv,
    policy: AutoregressivePolicy,
    *,
    steps: int = 55,
    batch_size: int = 24,
    lr: float = 6e-3,
    n_verbose_nops: int = 3,
    verbose_prob: float = 0.85,
    subset_fraction: float = 0.5,
    seed: int = 0,
) -> dict[str, Any]:
    """Run a brief weak-SFT cold-start on a subset of training tasks with realistic verbosity.

    Never touches ``env.eval_tasks``. Models a realistic pre-RLVR SFT checkpoint
    trained on limited, verbose demonstrations (consistent trailing ``NOP``
    verification pauses before ``HALT``, mirroring boilerplate CoT verbosity),
    producing moderate initial held-out accuracy (~25–45%) and realistic length
    bloat so RLVR accuracy lift and GFPO length compression emerge authentically.
    """
    rng = np.random.default_rng(seed)
    opt = AdamW(policy.params, lr=lr, weight_decay=1e-4, grad_clip=1.0)
    all_train = env.train_tasks
    n_sub = min(len(all_train), max(1, int(round(len(all_train) * subset_fraction))))
    sub_idx = rng.choice(len(all_train), size=n_sub, replace=False)
    tasks = [all_train[int(i)] for i in sub_idx]
    losses: list[float] = []

    for step in range(steps):
        idxs = rng.integers(0, len(tasks), size=batch_size)
        feats = np.stack([tasks[int(i)].features for i in idxs], axis=0)
        actions = np.full((batch_size, env.max_len), env.halt_id, dtype=np.int64)
        mask = np.zeros((batch_size, env.max_len), dtype=np.float64)

        for b, idx in enumerate(idxs):
            ref = tasks[int(idx)].reference_tokens
            if float(rng.random()) < verbose_prob:
                # Consistent trailing boilerplate NOP pause before HALT
                body = list(ref[:-1])
                avail = max(0, env.max_len - len(ref))
                n_pad = min(n_verbose_nops, avail)
                toks = tuple((body + [env.nop_id] * n_pad + [env.halt_id])[: env.max_len])
            else:
                toks = ref[: env.max_len]
            L = len(toks)
            actions[b, :L] = toks
            mask[b, :L] = 1.0

        chosen_logp, logits, cache = policy.log_probs(feats, actions)
        probs = np.exp(log_softmax(logits, axis=-1))
        norm = max(1.0, float(np.sum(mask)))
        nll = -float(np.sum(chosen_logp * mask) / norm)
        losses.append(nll)

        # Exact NLL gradient: d(-log p_a)/d_ell_v = p_v - 1[v==a]
        d_w = -mask / norm
        d_logits = -d_w[:, :, None] * probs
        b_idx = np.arange(batch_size)[:, None]
        t_idx = np.arange(env.max_len)[None, :]
        d_logits[b_idx, t_idx, actions] += d_w

        grads = policy.backward(cache, d_logits)
        opt.step(policy.params, grads, lr=opt.cosine_lr(step, steps, min_lr_ratio=0.3))

    return {
        "sft_steps": steps,
        "sft_train_subset": n_sub,
        "final_nll": float(losses[-1]) if losses else 0.0,
        "eval_metrics": evaluate_policy(env, policy),
    }


class _BaseRLVRTrainer:
    """Common rollout sampling, logging, and evaluation harness for RLVR trainers."""

    algo_name: str = "base"

    def __init__(
        self,
        env: ReasoningEnv,
        policy: AutoregressivePolicy,
        config: TrainConfig | None = None,
        ref_policy: AutoregressivePolicy | None = None,
    ) -> None:
        self.env = env
        self.policy = policy.clone()
        self.ref_policy = (policy if ref_policy is None else ref_policy).clone()
        self.config = config if config is not None else TrainConfig()
        self.rng = np.random.default_rng(self.config.seed)
        self.opt = AdamW(
            self.policy.params,
            lr=self.config.lr,
            weight_decay=self.config.weight_decay,
            grad_clip=self.config.grad_clip,
        )
        self.critic: ValueCritic | None = None

    def memory_summary(self) -> dict[str, Any]:
        p_cnt = self.policy.param_count()
        c_cnt = self.critic.param_count() if self.critic is not None else 0
        p_bytes = self.policy.memory_bytes(include_adamw=True)
        c_bytes = self.critic.memory_bytes(include_adamw=True) if self.critic is not None else 0
        return {
            "policy_params": p_cnt,
            "critic_params": c_cnt,
            "total_params": p_cnt + c_cnt,
            "memory_bytes": p_bytes + c_bytes,
            "memory_kb": float((p_bytes + c_bytes) / 1024.0),
        }

    def _sample_grouped_batch(self) -> dict[str, Any]:
        """Sample ``prompts_per_step`` prompts × ``group_size`` rollouts and verify all."""
        cfg = self.config
        tasks = self.env.train_tasks
        n_p = cfg.prompts_per_step
        g_size = cfg.group_size

        replace = n_p > len(tasks)
        prompt_indices = self.rng.choice(len(tasks), size=n_p, replace=replace)
        chosen_tasks = [tasks[int(i)] for i in prompt_indices]

        # Repeat each prompt G times -> batch size B = n_p * G
        feats = np.stack(
            [t.features for t in chosen_tasks for _ in range(g_size)], axis=0
        )
        actions, mask, old_logps, lengths = self.policy.sample(
            feats,
            max_len=self.env.max_len,
            halt_id=self.env.halt_id,
            rng=self.rng,
            temperature=cfg.temperature,
            top_p=cfg.top_p,
        )
        ref_logps, _, _ = self.ref_policy.log_probs(feats, actions)

        bsz = n_p * g_size
        rewards = np.zeros(bsz, dtype=np.float64)
        ver_lens = np.zeros(bsz, dtype=np.float64)
        nop_counts = np.zeros(bsz, dtype=np.float64)
        solved_flags = np.zeros(bsz, dtype=np.float64)

        for b in range(bsz):
            task = chosen_tasks[b // g_size]
            res = self.env.verify(task, actions[b])
            rewards[b] = res.reward
            ver_lens[b] = float(res.total_len)
            nop_counts[b] = float(res.nop_count)
            solved_flags[b] = 1.0 if res.solved else 0.0

        rewards_g = rewards.reshape(n_p, g_size)
        group_stds = np.std(rewards_g, axis=-1)
        eff_group_ratio = float(np.mean(group_stds > 1e-12))

        return {
            "features": feats,
            "actions": actions,
            "mask": mask,
            "old_logps": old_logps,
            "ref_logps": ref_logps,
            "lengths": lengths,
            "rewards": rewards_g,
            "ver_lens": ver_lens.reshape(n_p, g_size),
            "nop_counts": nop_counts.reshape(n_p, g_size),
            "solved_flags": solved_flags.reshape(n_p, g_size),
            "effective_group_ratio": eff_group_ratio,
        }

    def _update_step(self, batch: dict[str, Any], step: int) -> dict[str, float]:
        raise NotImplementedError

    def train(self) -> dict[str, Any]:
        """Run full RLVR training loop with periodic held-out verification."""
        cfg = self.config
        t0 = time.perf_counter()

        eval_steps: list[int] = []
        eval_solve_rate: list[float] = []
        eval_mean_reward: list[float] = []
        eval_mean_len: list[float] = []
        eval_mean_nops: list[float] = []
        eval_entropy: list[float] = []

        train_reward: list[float] = []
        train_kl: list[float] = []
        train_entropy: list[float] = []
        train_len: list[float] = []
        train_nops: list[float] = []
        train_eff_group_ratio: list[float] = []

        # Step 0 evaluation before any RL updates
        init_eval = evaluate_policy(self.env, self.policy)
        eval_steps.append(0)
        eval_solve_rate.append(init_eval["solve_rate"])
        eval_mean_reward.append(init_eval["mean_reward"])
        eval_mean_len.append(init_eval["mean_len"])
        eval_mean_nops.append(init_eval["mean_nops"])
        eval_entropy.append(init_eval["policy_entropy"])

        for step in range(1, cfg.steps + 1):
            batch = self._sample_grouped_batch()
            stats = self._update_step(batch, step - 1)

            train_reward.append(float(np.mean(batch["rewards"])))
            train_kl.append(float(stats["kl"]))
            train_entropy.append(float(stats["entropy"]))
            train_len.append(float(np.mean(batch["ver_lens"])))
            train_nops.append(float(np.mean(batch["nop_counts"])))
            train_eff_group_ratio.append(float(batch.get("effective_group_ratio", 0.0)))

            if step % cfg.eval_interval == 0 or step == cfg.steps:
                ev = evaluate_policy(self.env, self.policy)
                eval_steps.append(step)
                eval_solve_rate.append(ev["solve_rate"])
                eval_mean_reward.append(ev["mean_reward"])
                eval_mean_len.append(ev["mean_len"])
                eval_mean_nops.append(ev["mean_nops"])
                eval_entropy.append(ev["policy_entropy"])

        wall_time = float(time.perf_counter() - t0)
        final_eval = evaluate_policy(self.env, self.policy)
        mem = self.memory_summary()

        return {
            "algo": self.algo_name,
            "seed": cfg.seed,
            "steps": cfg.steps,
            "eval_steps": eval_steps,
            "eval_solve_rate": eval_solve_rate,
            "eval_mean_reward": eval_mean_reward,
            "eval_mean_len": eval_mean_len,
            "eval_mean_nops": eval_mean_nops,
            "eval_entropy": eval_entropy,
            "train_reward": train_reward,
            "train_kl": train_kl,
            "train_entropy": train_entropy,
            "train_len": train_len,
            "train_nops": train_nops,
            "train_eff_group_ratio": train_eff_group_ratio,
            "mean_eff_group_ratio": float(np.mean(train_eff_group_ratio)) if train_eff_group_ratio else 0.0,
            "initial_eval": init_eval,
            "final_eval": final_eval,
            "wall_time_sec": wall_time,
            **mem,
        }


class REINFORCETrainer(_BaseRLVRTrainer):
    """Standard REINFORCE with exponential moving-average scalar baseline."""

    algo_name = "reinforce"

    def __init__(
        self,
        env: ReasoningEnv,
        policy: AutoregressivePolicy,
        config: TrainConfig | None = None,
        ref_policy: AutoregressivePolicy | None = None,
        ema_alpha: float = 0.15,
    ) -> None:
        super().__init__(env, policy, config=config, ref_policy=ref_policy)
        self.ema_alpha = float(ema_alpha)
        self.baseline: float | None = None

    def _update_step(self, batch: dict[str, Any], step: int) -> dict[str, float]:
        cfg = self.config
        rewards_flat = batch["rewards"].reshape(-1)
        mean_r = float(np.mean(rewards_flat))
        if self.baseline is None:
            self.baseline = mean_r
        else:
            self.baseline = (1.0 - self.ema_alpha) * self.baseline + self.ema_alpha * mean_r

        adv_seq = rewards_flat - self.baseline
        adv_tok = np.broadcast_to(adv_seq[:, None], batch["actions"].shape)

        _, grads, stats = ppo_clipped_surrogate_loss_and_dlogits(
            self.policy,
            batch["features"],
            batch["actions"],
            batch["mask"],
            batch["old_logps"],
            batch["ref_logps"],
            adv_tok,
            clip_eps=cfg.clip_eps,
            kl_beta=cfg.kl_beta,
            entropy_coef=cfg.entropy_coef,
            use_clipping=False,
        )
        lr = self.opt.cosine_lr(step, cfg.steps)
        self.opt.step(self.policy.params, grads, lr=lr)
        return stats


class PPOTrainer(_BaseRLVRTrainer):
    """Proximal Policy Optimization with learned GRU Value Critic and GAE."""

    algo_name = "ppo"

    def __init__(
        self,
        env: ReasoningEnv,
        policy: AutoregressivePolicy,
        config: TrainConfig | None = None,
        ref_policy: AutoregressivePolicy | None = None,
    ) -> None:
        super().__init__(env, policy, config=config, ref_policy=ref_policy)
        self.critic = ValueCritic(
            feature_dim=policy.feature_dim,
            vocab_size=policy.vocab_size,
            hidden_dim=policy.hidden_dim,
            embed_dim=policy.embed_dim,
            seed=self.config.seed + 777,
        )
        self.critic_opt = AdamW(
            self.critic.params,
            lr=self.config.critic_lr,
            weight_decay=self.config.weight_decay,
            grad_clip=self.config.grad_clip,
        )

    def _compute_gae(
        self,
        values: np.ndarray,
        rewards_flat: np.ndarray,
        lengths: np.ndarray,
        mask: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute Generalized Advantage Estimation (GAE) for terminal-reward rollouts."""
        cfg = self.config
        bsz, seq_len = values.shape
        step_rewards = np.zeros((bsz, seq_len), dtype=np.float64)
        if seq_len > 0:
            for b in range(bsz):
                if int(lengths[b]) > 0:
                    last_t = min(seq_len - 1, max(0, int(lengths[b]) - 1))
                    step_rewards[b, last_t] = rewards_flat[b]

        advantages = np.zeros((bsz, seq_len), dtype=np.float64)
        gae = np.zeros(bsz, dtype=np.float64)
        for t in range(seq_len - 1, -1, -1):
            next_val = values[:, t + 1] * mask[:, t + 1] if t + 1 < seq_len else 0.0
            delta = step_rewards[:, t] + cfg.gamma * next_val - values[:, t]
            gae = (delta + cfg.gamma * cfg.gae_lambda * gae) * mask[:, t]
            advantages[:, t] = gae

        returns = advantages + values
        # Standardize advantages across active tokens
        active = mask > 0.5
        if np.any(active):
            a_vals = advantages[active]
            a_std = float(np.std(a_vals))
            if a_std > 1e-8:
                advantages = np.where(active, (advantages - float(np.mean(a_vals))) / (a_std + 1e-8), 0.0)
        return advantages, returns

    def _update_step(self, batch: dict[str, Any], step: int) -> dict[str, float]:
        cfg = self.config
        assert self.critic is not None
        rewards_flat = batch["rewards"].reshape(-1)
        old_values, _ = self.critic.forward(batch["features"], batch["actions"])
        advantages, returns = self._compute_gae(
            old_values, rewards_flat, batch["lengths"], batch["mask"]
        )

        lr_actor = self.opt.cosine_lr(step, cfg.steps)
        lr_critic = self.critic_opt.cosine_lr(step, cfg.steps)
        norm = max(1.0, float(np.sum(batch["mask"])))
        last_stats: dict[str, float] = {"kl": 0.0, "entropy": 0.0, "loss": 0.0}

        for _ in range(cfg.ppo_epochs):
            _, grads, last_stats = ppo_clipped_surrogate_loss_and_dlogits(
                self.policy,
                batch["features"],
                batch["actions"],
                batch["mask"],
                batch["old_logps"],
                batch["ref_logps"],
                advantages,
                clip_eps=cfg.clip_eps,
                kl_beta=cfg.kl_beta,
                entropy_coef=cfg.entropy_coef,
                use_clipping=True,
            )
            self.opt.step(self.policy.params, grads, lr=lr_actor)

            # Critic MSE regression toward GAE returns
            vals, c_cache = self.critic.forward(batch["features"], batch["actions"])
            diff = (vals - returns) * batch["mask"]
            d_vals = diff / norm
            c_grads = self.critic.backward(c_cache, d_vals)
            self.critic_opt.step(self.critic.params, c_grads, lr=lr_critic)

        return last_stats


class GRPOTrainer(_BaseRLVRTrainer):
    """Critic-Free Group Relative Policy Optimization (DeepSeekMath / DeepSeek-R1)."""

    algo_name = "grpo"

    def _update_step(self, batch: dict[str, Any], step: int) -> dict[str, float]:
        cfg = self.config
        adv_group = compute_grpo_advantages(batch["rewards"])
        adv_flat = adv_group.reshape(-1)
        adv_tok = np.broadcast_to(adv_flat[:, None], batch["actions"].shape)

        lr = self.opt.cosine_lr(step, cfg.steps)
        last_stats: dict[str, float] = {"kl": 0.0, "entropy": 0.0, "loss": 0.0}

        for _ in range(cfg.ppo_epochs):
            _, grads, last_stats = ppo_clipped_surrogate_loss_and_dlogits(
                self.policy,
                batch["features"],
                batch["actions"],
                batch["mask"],
                batch["old_logps"],
                batch["ref_logps"],
                adv_tok,
                clip_eps=cfg.clip_eps,
                kl_beta=cfg.kl_beta,
                entropy_coef=cfg.entropy_coef,
                use_clipping=True,
            )
            self.opt.step(self.policy.params, grads, lr=lr)

        return last_stats


class GFPOTrainer(_BaseRLVRTrainer):
    """Critic-Free Group Filtered / Length-Efficiency Policy Optimization (GFPO)."""

    algo_name = "gfpo"

    def _update_step(self, batch: dict[str, Any], step: int) -> dict[str, float]:
        cfg = self.config
        adv_group, keep_group = compute_gfpo_advantages(
            batch["rewards"],
            batch["ver_lens"],
            batch["nop_counts"],
            keep_ratio=cfg.gfpo_keep_ratio,
            nop_weight=cfg.gfpo_nop_weight,
            len_bonus=cfg.gfpo_len_bonus,
        )
        adv_flat = adv_group.reshape(-1)
        keep_flat = keep_group.reshape(-1)
        adv_tok = np.broadcast_to(adv_flat[:, None], batch["actions"].shape)
        # Filter out bloated positive rollouts at the trajectory mask level
        eff_mask = batch["mask"] * keep_flat[:, None]

        lr = self.opt.cosine_lr(step, cfg.steps)
        last_stats: dict[str, float] = {"kl": 0.0, "entropy": 0.0, "loss": 0.0}

        for _ in range(cfg.ppo_epochs):
            _, grads, last_stats = ppo_clipped_surrogate_loss_and_dlogits(
                self.policy,
                batch["features"],
                batch["actions"],
                eff_mask,
                batch["old_logps"],
                batch["ref_logps"],
                adv_tok,
                clip_eps=cfg.clip_eps,
                kl_beta=cfg.kl_beta,
                entropy_coef=cfg.entropy_coef,
                use_clipping=True,
            )
            self.opt.step(self.policy.params, grads, lr=lr)

        return last_stats


class DrGRPOTrainer(_BaseRLVRTrainer):
    """Dr. GRPO: Unbiased Group Relative Policy Optimization (Liu et al., 2025).

    Removes two systematic optimization biases from vanilla GRPO:
      1. **Length-Normalization Bias**: replaces variable per-sequence / active
         token denominators with a fixed constant ``B * max_len``
         (``norm_mode="fixed_const"``) so long incorrect rollouts are not
         under-penalized.
      2. **Difficulty-Scaling Bias**: removes ``1 / std(r_G)`` advantage
         normalization, using exact centered advantage ``r_i - mean(r_G)``.
    """

    algo_name = "drgrpo"

    def _update_step(self, batch: dict[str, Any], step: int) -> dict[str, float]:
        cfg = self.config
        adv_group = compute_drgrpo_advantages(batch["rewards"])
        adv_flat = adv_group.reshape(-1)
        adv_tok = np.broadcast_to(adv_flat[:, None], batch["actions"].shape)

        lr = self.opt.cosine_lr(step, cfg.steps)
        last_stats: dict[str, float] = {"kl": 0.0, "entropy": 0.0, "loss": 0.0}

        for _ in range(cfg.ppo_epochs):
            _, grads, last_stats = ppo_clipped_surrogate_loss_and_dlogits(
                self.policy,
                batch["features"],
                batch["actions"],
                batch["mask"],
                batch["old_logps"],
                batch["ref_logps"],
                adv_tok,
                clip_eps=cfg.clip_eps,
                kl_beta=cfg.kl_beta,
                entropy_coef=cfg.entropy_coef,
                use_clipping=True,
                norm_mode="fixed_const",
            )
            self.opt.step(self.policy.params, grads, lr=lr)

        return last_stats


class DAPOTrainer(_BaseRLVRTrainer):
    """DAPO: Decoupled Clip and Dynamic Sampling Policy Optimization (ByteDance Seed, 2025).

    Combines three key mechanisms on top of critic-free GRPO:
      1. **Asymmetric Clip-Higher**: ``clip_eps_low = 0.20, clip_eps_high = 0.28``
         to let low-probability exploratory reasoning tokens climb more freely
         and resist policy entropy collapse.
      2. **Dynamic Sampling**: oversamples and filters out zero-variance prompt
         groups (all-0 or all-1 rewards) so gradient batches maintain near-100%
         effective non-zero preference signal.
      3. **Token-Level Policy Gradient Loss** over active tokens.
    """

    algo_name = "dapo"

    def _sample_grouped_batch(self) -> dict[str, Any]:
        """Dynamic Sampling: filter out zero-variance (all-0 / all-1) prompt groups."""
        cfg = self.config
        n_target = cfg.prompts_per_step
        g_size = cfg.group_size

        kept_groups: list[dict[str, np.ndarray]] = []
        fallback_groups: list[dict[str, np.ndarray]] = []
        max_rounds = max(1, int(cfg.dapo_max_oversample_rounds))

        for _round in range(max_rounds):
            raw = super()._sample_grouped_batch()
            n_p = raw["rewards"].shape[0]
            for g in range(n_p):
                sl = slice(g * g_size, (g + 1) * g_size)
                grp = {
                    "features": raw["features"][sl],
                    "actions": raw["actions"][sl],
                    "mask": raw["mask"][sl],
                    "old_logps": raw["old_logps"][sl],
                    "ref_logps": raw["ref_logps"][sl],
                    "lengths": raw["lengths"][sl],
                    "rewards": raw["rewards"][g : g + 1],
                    "ver_lens": raw["ver_lens"][g : g + 1],
                    "nop_counts": raw["nop_counts"][g : g + 1],
                    "solved_flags": raw["solved_flags"][g : g + 1],
                }
                if float(np.std(raw["rewards"][g])) > 1e-12:
                    kept_groups.append(grp)
                else:
                    fallback_groups.append(grp)
                if len(kept_groups) >= n_target:
                    break
            if len(kept_groups) >= n_target:
                break

        selected = kept_groups[:n_target]
        if len(selected) < n_target:
            need = n_target - len(selected)
            selected.extend(fallback_groups[:need])

        rewards_g = np.concatenate([g["rewards"] for g in selected], axis=0)
        group_stds = np.std(rewards_g, axis=-1)
        eff_group_ratio = float(np.mean(group_stds > 1e-12))

        return {
            "features": np.concatenate([g["features"] for g in selected], axis=0),
            "actions": np.concatenate([g["actions"] for g in selected], axis=0),
            "mask": np.concatenate([g["mask"] for g in selected], axis=0),
            "old_logps": np.concatenate([g["old_logps"] for g in selected], axis=0),
            "ref_logps": np.concatenate([g["ref_logps"] for g in selected], axis=0),
            "lengths": np.concatenate([g["lengths"] for g in selected], axis=0),
            "rewards": rewards_g,
            "ver_lens": np.concatenate([g["ver_lens"] for g in selected], axis=0),
            "nop_counts": np.concatenate([g["nop_counts"] for g in selected], axis=0),
            "solved_flags": np.concatenate([g["solved_flags"] for g in selected], axis=0),
            "effective_group_ratio": eff_group_ratio,
        }

    def _update_step(self, batch: dict[str, Any], step: int) -> dict[str, float]:
        cfg = self.config
        adv_group = compute_grpo_advantages(batch["rewards"])
        adv_flat = adv_group.reshape(-1)
        adv_tok = np.broadcast_to(adv_flat[:, None], batch["actions"].shape)

        lr = self.opt.cosine_lr(step, cfg.steps)
        last_stats: dict[str, float] = {"kl": 0.0, "entropy": 0.0, "loss": 0.0}

        for _ in range(cfg.ppo_epochs):
            _, grads, last_stats = ppo_clipped_surrogate_loss_and_dlogits(
                self.policy,
                batch["features"],
                batch["actions"],
                batch["mask"],
                batch["old_logps"],
                batch["ref_logps"],
                adv_tok,
                clip_eps=cfg.clip_eps,
                clip_eps_low=cfg.dapo_clip_low,
                clip_eps_high=cfg.dapo_clip_high,
                kl_beta=cfg.kl_beta,
                entropy_coef=cfg.entropy_coef,
                use_clipping=True,
                norm_mode="token_mean",
            )
            self.opt.step(self.policy.params, grads, lr=lr)

        return last_stats
