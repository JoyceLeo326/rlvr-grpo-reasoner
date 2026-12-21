"""Reproducible multi-seed RLVR, GFPO, and Test-Time Compute benchmark runner."""

from __future__ import annotations

import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from rlvr.algorithms import (
    GFPOTrainer,
    GRPOTrainer,
    PPOTrainer,
    REINFORCETrainer,
    TrainConfig,
    run_sft_warmstart,
)
from rlvr.envs import CountdownArithmeticEnv, StackProgramEnv
from rlvr.plotting import generate_all_figures
from rlvr.policy import AutoregressivePolicy, numerical_gradient_check
from rlvr.ttc import evaluate_ttc_suite


def _assert_finite(obj: Any, path: str = "root") -> None:
    """Recursively assert zero NaN or Inf values in serialized metrics."""
    if isinstance(obj, float):
        if not np.isfinite(obj):
            raise ValueError(f"Non-finite float at {path}: {obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_finite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_finite(v, f"{path}[{i}]")


def _aggregate_algo_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate multi-seed trainer outputs into mean/std curves and final metrics."""
    eval_steps = runs[0]["eval_steps"]
    eval_sr = np.array([r["eval_solve_rate"] for r in runs], dtype=np.float64)
    eval_rew = np.array([r["eval_mean_reward"] for r in runs], dtype=np.float64)
    eval_len = np.array([r["eval_mean_len"] for r in runs], dtype=np.float64)
    eval_nops = np.array([r["eval_mean_nops"] for r in runs], dtype=np.float64)
    tr_rew = np.array([r["train_reward"] for r in runs], dtype=np.float64)
    tr_kl = np.array([r["train_kl"] for r in runs], dtype=np.float64)

    final_sr = [r["final_eval"]["solve_rate"] for r in runs]
    final_len = [r["final_eval"]["mean_len"] for r in runs]
    final_eff_len = [r["final_eval"]["mean_effective_len"] for r in runs]
    final_nops = [r["final_eval"]["mean_nops"] for r in runs]
    final_valid = [r["final_eval"]["valid_syntax_rate"] for r in runs]
    wall_times = [r["wall_time_sec"] for r in runs]

    return {
        "policy_params": int(runs[0]["policy_params"]),
        "critic_params": int(runs[0]["critic_params"]),
        "total_params": int(runs[0]["total_params"]),
        "memory_kb": float(runs[0]["memory_kb"]),
        "eval_steps": [int(s) for s in eval_steps],
        "eval_solve_rate_mean": [float(v) for v in np.mean(eval_sr, axis=0)],
        "eval_solve_rate_std": [float(v) for v in np.std(eval_sr, axis=0)],
        "eval_mean_reward_mean": [float(v) for v in np.mean(eval_rew, axis=0)],
        "eval_mean_reward_std": [float(v) for v in np.std(eval_rew, axis=0)],
        "eval_mean_len_mean": [float(v) for v in np.mean(eval_len, axis=0)],
        "eval_mean_len_std": [float(v) for v in np.std(eval_len, axis=0)],
        "eval_mean_nops_mean": [float(v) for v in np.mean(eval_nops, axis=0)],
        "eval_mean_nops_std": [float(v) for v in np.std(eval_nops, axis=0)],
        "train_reward_mean": [float(v) for v in np.mean(tr_rew, axis=0)],
        "train_reward_std": [float(v) for v in np.std(tr_rew, axis=0)],
        "train_kl_mean": [float(v) for v in np.mean(tr_kl, axis=0)],
        "final_solve_rate_mean": float(np.mean(final_sr)),
        "final_solve_rate_std": float(np.std(final_sr)),
        "final_valid_syntax_mean": float(np.mean(final_valid)),
        "final_len_mean": float(np.mean(final_len)),
        "final_len_std": float(np.std(final_len)),
        "final_eff_len_mean": float(np.mean(final_eff_len)),
        "final_nops_mean": float(np.mean(final_nops)),
        "final_nops_std": float(np.std(final_nops)),
        "wall_time_sec_mean": float(np.mean(wall_times)),
        "per_seed_final": [
            {
                "seed": int(r["seed"]),
                "solve_rate": float(r["final_eval"]["solve_rate"]),
                "mean_len": float(r["final_eval"]["mean_len"]),
                "mean_nops": float(r["final_eval"]["mean_nops"]),
                "wall_time_sec": float(r["wall_time_sec"]),
            }
            for r in runs
        ],
    }


def _aggregate_sft_baselines(sft_evals: list[dict[str, float]]) -> dict[str, float]:
    return {
        "solve_rate_mean": float(np.mean([e["solve_rate"] for e in sft_evals])),
        "solve_rate_std": float(np.std([e["solve_rate"] for e in sft_evals])),
        "valid_syntax_mean": float(np.mean([e["valid_syntax_rate"] for e in sft_evals])),
        "mean_len_mean": float(np.mean([e["mean_len"] for e in sft_evals])),
        "mean_len_std": float(np.std([e["mean_len"] for e in sft_evals])),
        "mean_nops_mean": float(np.mean([e["mean_nops"] for e in sft_evals])),
        "mean_nops_std": float(np.std([e["mean_nops"] for e in sft_evals])),
    }


def run_full_benchmark(
    *,
    output_dir: Path | str = Path("."),
    seeds: Sequence[int] = (42, 137, 2026),
    stack_steps: int = 110,
    countdown_steps: int = 90,
    hidden_dim: int = 40,
    embed_dim: int = 14,
    ttc_budgets: Sequence[int] = (1, 2, 4, 8, 16, 32),
    generate_plots: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run complete multi-seed RLVR + GFPO + Test-Time Compute benchmark suite."""
    t_start = time.perf_counter()
    root_dir = Path(output_dir)
    results_dir = root_dir / "results"
    figures_dir = root_dir / "figures"
    results_dir.mkdir(parents=True, exist_ok=True)

    seed_list = [int(s) for s in seeds]

    # 1. Numerical finite-difference gradient check
    if verbose:
        print("[1/4] Running finite-difference numerical gradient check...")
    gradcheck = numerical_gradient_check(seed=42)
    if not gradcheck["passed"]:
        raise RuntimeError(f"Gradient check failed: {gradcheck}")

    # 2. Primary Multi-Seed RLVR Benchmark on StackProgramEnv
    if verbose:
        print(
            f"[2/4] Running {len(seed_list)}-seed RLVR benchmark on StackProgramEnv "
            f"(REINFORCE, PPO, GRPO, GFPO; {stack_steps} steps)..."
        )
    stack_env = StackProgramEnv()
    stack_sft_evals: list[dict[str, float]] = []
    stack_runs: dict[str, list[dict[str, Any]]] = {
        a: [] for a in ("reinforce", "ppo", "grpo", "gfpo")
    }
    trained_grpo_policy: AutoregressivePolicy | None = None

    for seed in seed_list:
        base_policy = AutoregressivePolicy(
            stack_env.feature_dim,
            stack_env.vocab_size,
            hidden_dim=hidden_dim,
            embed_dim=embed_dim,
            seed=seed,
        )
        sft_out = run_sft_warmstart(
            stack_env,
            base_policy,
            steps=65,
            batch_size=24,
            lr=7.0e-3,
            n_verbose_nops=3,
            verbose_prob=0.90,
            subset_fraction=0.55,
            seed=seed,
        )
        stack_sft_evals.append(sft_out["eval_metrics"])

        cfg = TrainConfig(
            steps=stack_steps,
            prompts_per_step=8,
            group_size=8,
            ppo_epochs=2,
            lr=6.0e-3,
            critic_lr=7.0e-3,
            clip_eps=0.2,
            kl_beta=0.015,
            entropy_coef=0.01,
            temperature=1.25,
            eval_interval=max(1, stack_steps // 11),
            seed=seed,
        )
        for cls in (REINFORCETrainer, PPOTrainer, GRPOTrainer, GFPOTrainer):
            trainer = cls(stack_env, base_policy, config=cfg)
            res = trainer.train()
            stack_runs[res["algo"]].append(res)
            if seed == seed_list[0] and res["algo"] == "grpo":
                trained_grpo_policy = trainer.policy.clone()

    assert trained_grpo_policy is not None

    # 3. Cross-Environment RLVR Validation on CountdownArithmeticEnv
    if verbose:
        print(
            f"[3/4] Running {len(seed_list)}-seed cross-environment validation on "
            f"CountdownArithmeticEnv (GRPO vs. GFPO; {countdown_steps} steps)..."
        )
    cd_env = CountdownArithmeticEnv()
    cd_sft_evals: list[dict[str, float]] = []
    cd_runs: dict[str, list[dict[str, Any]]] = {"grpo": [], "gfpo": []}

    for seed in seed_list:
        cd_policy = AutoregressivePolicy(
            cd_env.feature_dim,
            cd_env.vocab_size,
            hidden_dim=hidden_dim,
            embed_dim=embed_dim,
            seed=seed,
        )
        cd_sft = run_sft_warmstart(
            cd_env,
            cd_policy,
            steps=65,
            batch_size=24,
            lr=7.0e-3,
            n_verbose_nops=3,
            verbose_prob=0.90,
            subset_fraction=0.60,
            seed=seed,
        )
        cd_sft_evals.append(cd_sft["eval_metrics"])

        cd_cfg = TrainConfig(
            steps=countdown_steps,
            prompts_per_step=8,
            group_size=8,
            ppo_epochs=2,
            lr=6.0e-3,
            clip_eps=0.2,
            kl_beta=0.015,
            entropy_coef=0.01,
            temperature=1.25,
            eval_interval=max(1, countdown_steps // 9),
            seed=seed,
        )
        for cls in (GRPOTrainer, GFPOTrainer):
            trainer = cls(cd_env, cd_policy, config=cd_cfg)
            cd_runs[trainer.algo_name].append(trainer.train())

    # 4. Test-Time Compute Scaling Suite on Held-Out + Deep Tier-3 Tasks
    ttc_tasks = stack_env.eval_tasks + [
        t for t in stack_env.hard_ttc_tasks if t.difficulty == 3
    ]
    if verbose:
        print(
            f"[4/4] Running Test-Time Compute scaling suite across {len(ttc_tasks)} tasks "
            f"and budgets {list(ttc_budgets)}..."
        )
    ttc_summary = evaluate_ttc_suite(
        stack_env,
        trained_grpo_policy,
        tasks=ttc_tasks,
        budgets=ttc_budgets,
        seeds=seed_list,
        temperature=1.35,
    )

    total_wall = float(time.perf_counter() - t_start)
    summary: dict[str, Any] = {
        "metadata": {
            "framework": "rlvr-grpo-reasoner",
            "version": "0.1.0",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "seeds": seed_list,
            "hidden_dim": hidden_dim,
            "embed_dim": embed_dim,
            "stack_steps": stack_steps,
            "countdown_steps": countdown_steps,
            "total_wall_time_sec": total_wall,
        },
        "gradcheck": {
            "passed": bool(gradcheck["passed"]),
            "policy_max_rel_err": float(gradcheck["max_rel_err"]),
            "policy_max_abs_err": float(gradcheck["max_abs_err"]),
            "critic_max_rel_err": float(gradcheck["critic_max_rel_err"]),
        },
        "rlvr_stack_env": {
            "env": stack_env.name,
            "n_train_tasks": len(stack_env.train_tasks),
            "n_eval_tasks": len(stack_env.eval_tasks),
            "vocab_size": stack_env.vocab_size,
            "max_len": stack_env.max_len,
            "sft_baseline": _aggregate_sft_baselines(stack_sft_evals),
            "algorithms": {
                algo: _aggregate_algo_runs(runs) for algo, runs in stack_runs.items()
            },
        },
        "rlvr_countdown_env": {
            "env": cd_env.name,
            "n_train_tasks": len(cd_env.train_tasks),
            "n_eval_tasks": len(cd_env.eval_tasks),
            "vocab_size": cd_env.vocab_size,
            "max_len": cd_env.max_len,
            "sft_baseline": _aggregate_sft_baselines(cd_sft_evals),
            "algorithms": {
                algo: _aggregate_algo_runs(runs) for algo, runs in cd_runs.items()
            },
        },
        "ttc_scaling": ttc_summary,
    }

    _assert_finite(summary)

    json_path = results_dir / "experiment_summary.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    generated_figs: list[str] = []
    if generate_plots:
        fig_paths = generate_all_figures(summary, figures_dir)
        generated_figs = [str(p) for p in fig_paths]
        summary["figures"] = generated_figs

    if verbose:
        _print_benchmark_report(summary, json_path, generated_figs)

    return summary


def _print_benchmark_report(
    summary: dict[str, Any], json_path: Path, generated_figs: list[str]
) -> None:
    gc = summary["gradcheck"]
    print("\n" + "=" * 72)
    print("rlvr-grpo-reasoner :: Benchmark Complete")
    print("=" * 72)
    print(
        f"GradCheck: PASS={gc['passed']} | policy_max_rel={gc['policy_max_rel_err']:.2e} "
        f"| critic_max_rel={gc['critic_max_rel_err']:.2e}"
    )

    st = summary["rlvr_stack_env"]
    print(f"\n[StackProgramEnv] Held-Out Verifiable Synthesis ({st['n_eval_tasks']} eval tasks)")
    sb = st["sft_baseline"]
    print(
        f"  {'SFT Baseline':14s} | solve={sb['solve_rate_mean']*100:5.1f}±{sb['solve_rate_std']*100:4.1f}% "
        f"| len={sb['mean_len_mean']:4.2f}±{sb['mean_len_std']:4.2f} | nops={sb['mean_nops_mean']:4.2f}"
    )
    for algo in ("reinforce", "ppo", "grpo", "gfpo"):
        d = st["algorithms"][algo]
        print(
            f"  {algo.upper():14s} | solve={d['final_solve_rate_mean']*100:5.1f}±{d['final_solve_rate_std']*100:4.1f}% "
            f"| len={d['final_len_mean']:4.2f}±{d['final_len_std']:4.2f} | nops={d['final_nops_mean']:4.2f} "
            f"| params={d['total_params']:6d} ({d['memory_kb']:5.1f} KB)"
        )

    cd = summary["rlvr_countdown_env"]
    print(f"\n[CountdownArithmeticEnv] Held-Out RPN Synthesis ({cd['n_eval_tasks']} unseen puzzles)")
    csb = cd["sft_baseline"]
    print(
        f"  {'SFT Baseline':14s} | solve={csb['solve_rate_mean']*100:5.1f}±{csb['solve_rate_std']*100:4.1f}% "
        f"| len={csb['mean_len_mean']:4.2f}±{csb['mean_len_std']:4.2f} | nops={csb['mean_nops_mean']:4.2f}"
    )
    for algo in ("grpo", "gfpo"):
        d = cd["algorithms"][algo]
        print(
            f"  {algo.upper():14s} | solve={d['final_solve_rate_mean']*100:5.1f}±{d['final_solve_rate_std']*100:4.1f}% "
            f"| len={d['final_len_mean']:4.2f}±{d['final_len_std']:4.2f} | nops={d['final_nops_mean']:4.2f}"
        )

    ttc = summary["ttc_scaling"]
    print(f"\n[Test-Time Compute Scaling] ({ttc['n_tasks']} tasks; budgets={ttc['budgets']})")
    for m in ("greedy", "majority_vote", "best_of_n", "ucb_mcts", "prm_beam"):
        vals = " | ".join(f"{v*100:5.1f}%" for v in ttc["methods"][m]["solve_rate_mean"])
        print(f"  {m:14s}: {vals}")

    print(f"\nSaved metrics -> {json_path}")
    for fp in generated_figs:
        print(f"Saved figure  -> {fp}")
    print(f"Total runtime -> {summary['metadata']['total_wall_time_sec']:.2f}s")
