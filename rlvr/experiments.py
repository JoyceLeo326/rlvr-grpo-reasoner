"""Reproducible 6-algorithm multi-seed RLVR, TTC, and Live Browser Lab benchmark runner."""

from __future__ import annotations

import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from rlvr.algorithms import (
    DAPOTrainer,
    DrGRPOTrainer,
    GFPOTrainer,
    GRPOTrainer,
    PPOTrainer,
    REINFORCETrainer,
    TrainConfig,
    run_sft_warmstart,
)
from rlvr.envs import (
    STACK_TEST_INPUTS,
    CountdownArithmeticEnv,
    ReasoningTask,
    StackProgramEnv,
    execute_stack_program,
)
from rlvr.plotting import generate_all_figures
from rlvr.policy import AutoregressivePolicy, numerical_gradient_check
from rlvr.ttc import evaluate_ttc_suite, greedy_decode, prm_beam_search

ALL_SIX_TRAINERS = (
    REINFORCETrainer,
    PPOTrainer,
    GRPOTrainer,
    DrGRPOTrainer,
    DAPOTrainer,
    GFPOTrainer,
)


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
    eval_ent = np.array([r["eval_entropy"] for r in runs], dtype=np.float64)
    tr_rew = np.array([r["train_reward"] for r in runs], dtype=np.float64)
    tr_kl = np.array([r["train_kl"] for r in runs], dtype=np.float64)
    tr_ent = np.array([r["train_entropy"] for r in runs], dtype=np.float64)
    eff_grp = np.array([r["mean_eff_group_ratio"] for r in runs], dtype=np.float64)

    final_sr = [r["final_eval"]["solve_rate"] for r in runs]
    final_len = [r["final_eval"]["mean_len"] for r in runs]
    final_eff_len = [r["final_eval"]["mean_effective_len"] for r in runs]
    final_nops = [r["final_eval"]["mean_nops"] for r in runs]
    final_ent = [r["final_eval"]["policy_entropy"] for r in runs]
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
        "eval_entropy_mean": [float(v) for v in np.mean(eval_ent, axis=0)],
        "eval_entropy_std": [float(v) for v in np.std(eval_ent, axis=0)],
        "train_reward_mean": [float(v) for v in np.mean(tr_rew, axis=0)],
        "train_reward_std": [float(v) for v in np.std(tr_rew, axis=0)],
        "train_kl_mean": [float(v) for v in np.mean(tr_kl, axis=0)],
        "train_entropy_mean": [float(v) for v in np.mean(tr_ent, axis=0)],
        "train_entropy_std": [float(v) for v in np.std(tr_ent, axis=0)],
        "mean_eff_group_ratio_mean": float(np.mean(eff_grp)),
        "mean_eff_group_ratio_std": float(np.std(eff_grp)),
        "final_solve_rate_mean": float(np.mean(final_sr)),
        "final_solve_rate_std": float(np.std(final_sr)),
        "final_valid_syntax_mean": float(np.mean(final_valid)),
        "final_len_mean": float(np.mean(final_len)),
        "final_len_std": float(np.std(final_len)),
        "final_eff_len_mean": float(np.mean(final_eff_len)),
        "final_nops_mean": float(np.mean(final_nops)),
        "final_nops_std": float(np.std(final_nops)),
        "final_entropy_mean": float(np.mean(final_ent)),
        "final_entropy_std": float(np.std(final_ent)),
        "wall_time_sec_mean": float(np.mean(wall_times)),
        "per_seed_final": [
            {
                "seed": int(r["seed"]),
                "solve_rate": float(r["final_eval"]["solve_rate"]),
                "mean_len": float(r["final_eval"]["mean_len"]),
                "mean_nops": float(r["final_eval"]["mean_nops"]),
                "policy_entropy": float(r["final_eval"]["policy_entropy"]),
                "mean_eff_group_ratio": float(r["mean_eff_group_ratio"]),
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
        "policy_entropy_mean": float(np.mean([e["policy_entropy"] for e in sft_evals])),
        "policy_entropy_std": float(np.std([e["policy_entropy"] for e in sft_evals])),
    }


def _trace_stack_program(
    env: StackProgramEnv,
    task: ReasoningTask,
    tokens: Sequence[int],
) -> dict[str, Any]:
    """Record exact opcode-by-opcode VM stack transitions, PRM scores, and 5 test outcomes."""
    demo_x, demo_y = STACK_TEST_INPUTS[0]
    ver = env.verify(task, tokens)
    decoded = env.decode(tokens)
    tok_list = [int(t) for t in tokens[: len(decoded)]]

    steps: list[dict[str, Any]] = []
    prev_stack: list[float] = []
    crashed = False

    for step_idx, tok in enumerate(tok_list):
        prefix = tok_list[: step_idx + 1]
        opcode = env.vocab[tok] if 0 <= tok < env.vocab_size else f"UNK_{tok}"
        is_nop = tok == env.nop_id
        is_halt = tok == env.halt_id

        if crashed:
            stack_after = list(prev_stack)
            step_valid = False
        else:
            ok, val, stack_cur, _, _, _ = execute_stack_program(
                prefix, demo_x, demo_y, require_halt=is_halt
            )
            step_valid = bool(ok) if is_halt else bool(stack_cur or ok)
            if not step_valid:
                crashed = True
            stack_after = [round(float(v), 4) for v in stack_cur]

        prm = round(float(env.process_reward(task, prefix)), 4)
        steps.append(
            {
                "step": step_idx,
                "opcode": opcode,
                "is_nop": is_nop,
                "is_halt": is_halt,
                "stack_before": [round(float(v), 4) for v in prev_stack],
                "stack_after": stack_after,
                "valid": step_valid,
                "prm_score": prm,
            }
        )
        prev_stack = stack_after
        if is_halt:
            break

    test_cases: list[dict[str, Any]] = []
    test_targets: tuple[float, ...] = task.metadata["test_targets"]
    for (tx, ty), expected in zip(STACK_TEST_INPUTS, test_targets):
        ok, actual, _, _, _, _ = execute_stack_program(tok_list, tx, ty, require_halt=True)
        passed = bool(ok and actual is not None and abs(actual - expected) <= 1e-5)
        test_cases.append(
            {
                "x": float(tx),
                "y": float(ty),
                "expected": round(float(expected), 4),
                "actual": round(float(actual), 4) if (ok and actual is not None) else None,
                "passed": passed,
            }
        )

    return {
        "tokens": decoded,
        "solved": bool(ver.solved),
        "valid_syntax": bool(ver.valid_syntax),
        "total_len": int(ver.total_len),
        "effective_len": int(ver.effective_len),
        "nop_count": int(ver.nop_count),
        "steps": steps,
        "test_cases": test_cases,
    }


def record_stack_vm_traces(
    env: StackProgramEnv,
    policies: dict[str, AutoregressivePolicy],
    n_traces: int = 6,
) -> list[dict[str, Any]]:
    """Record 6 real contrasting held-out & Tier-3 Stack-Machine VM & PRM-Beam traces."""
    tier3 = [t for t in env.hard_ttc_tasks if t.difficulty == 3]
    eval_candidates = list(env.eval_tasks)

    # Rank held-out eval tasks by contrast richness (GFPO concise win vs GRPO verbose / SFT fail)
    scored_eval: list[tuple[int, int, ReasoningTask]] = []
    for idx, task in enumerate(eval_candidates):
        sft_r = greedy_decode(env, policies["sft"], task)
        grpo_r = greedy_decode(env, policies["grpo"], task)
        gfpo_r = greedy_decode(env, policies["gfpo"], task)
        dr_r = greedy_decode(env, policies["drgrpo"], task)
        contrast = (
            (3 if gfpo_r.solved and gfpo_r.nop_count == 0 else 0)
            + (3 if grpo_r.solved and grpo_r.nop_count >= 2 else 0)
            + (2 if not sft_r.solved else 0)
            + (1 if dr_r.solved else 0)
            + (1 if task.difficulty >= 2 else 0)
        )
        scored_eval.append((contrast, -idx, task))
    scored_eval.sort(reverse=True)

    # Rank Tier-3 deep tasks where PRM-Beam (N=16) succeeds while greedy struggles
    scored_t3: list[tuple[int, int, ReasoningTask]] = []
    for idx, task in enumerate(tier3):
        g_r = greedy_decode(env, policies["grpo"], task)
        b_r = prm_beam_search(env, policies["grpo"], task, budget_n=16)
        score = (5 if (b_r.solved and not g_r.solved) else 0) + (2 if b_r.solved else 0)
        scored_t3.append((score, -idx, task))
    scored_t3.sort(reverse=True)

    n_t3 = min(2, len(scored_t3))
    n_ev = max(1, n_traces - n_t3)
    chosen_tasks = [t for _, _, t in scored_eval[:n_ev]] + [t for _, _, t in scored_t3[:n_t3]]

    traces_out: list[dict[str, Any]] = []
    for task in chosen_tasks[:n_traces]:
        ref_decoded = env.decode(task.reference_tokens)
        strategies: dict[str, Any] = {}
        for key in ("sft", "grpo", "drgrpo", "dapo", "gfpo"):
            res = greedy_decode(env, policies[key], task)
            strategies[key] = _trace_stack_program(env, task, res.tokens)
        beam_res = prm_beam_search(env, policies["grpo"], task, budget_n=16)
        strategies["prm_beam"] = _trace_stack_program(env, task, beam_res.tokens)

        traces_out.append(
            {
                "task_id": task.task_id,
                "name": task.name,
                "difficulty": int(task.difficulty),
                "split": "tier3_deep" if task.difficulty >= 3 else "heldout_eval",
                "reference_tokens": ref_decoded,
                "demo_input": {"x": float(STACK_TEST_INPUTS[0][0]), "y": float(STACK_TEST_INPUTS[0][1])},
                "demo_expected": round(float(task.metadata["test_targets"][0]), 4),
                "strategies": strategies,
            }
        )
    return traces_out


def _build_browser_lab_payload(
    summary: dict[str, Any], vm_traces: list[dict[str, Any]]
) -> dict[str, Any]:
    """Build compact, browser-ready JSON payload for the live interactive lab."""
    stack = summary["rlvr_stack_env"]
    compact_algos: dict[str, Any] = {}
    for algo, d in stack["algorithms"].items():
        compact_algos[algo] = {
            "policy_params": d["policy_params"],
            "critic_params": d["critic_params"],
            "total_params": d["total_params"],
            "memory_kb": round(d["memory_kb"], 2),
            "eval_steps": d["eval_steps"],
            "eval_solve_rate_mean": [round(v, 5) for v in d["eval_solve_rate_mean"]],
            "eval_solve_rate_std": [round(v, 5) for v in d["eval_solve_rate_std"]],
            "eval_mean_len_mean": [round(v, 4) for v in d["eval_mean_len_mean"]],
            "eval_mean_len_std": [round(v, 4) for v in d["eval_mean_len_std"]],
            "eval_mean_nops_mean": [round(v, 4) for v in d["eval_mean_nops_mean"]],
            "eval_entropy_mean": [round(v, 5) for v in d["eval_entropy_mean"]],
            "eval_entropy_std": [round(v, 5) for v in d["eval_entropy_std"]],
            "mean_eff_group_ratio_mean": round(d["mean_eff_group_ratio_mean"], 4),
            "mean_eff_group_ratio_std": round(d["mean_eff_group_ratio_std"], 4),
            "final_solve_rate_mean": round(d["final_solve_rate_mean"], 5),
            "final_solve_rate_std": round(d["final_solve_rate_std"], 5),
            "final_len_mean": round(d["final_len_mean"], 4),
            "final_len_std": round(d["final_len_std"], 4),
            "final_nops_mean": round(d["final_nops_mean"], 4),
            "final_nops_std": round(d["final_nops_std"], 4),
            "final_entropy_mean": round(d["final_entropy_mean"], 5),
            "final_entropy_std": round(d["final_entropy_std"], 5),
            "wall_time_sec_mean": round(d["wall_time_sec_mean"], 3),
        }

    cd = summary["rlvr_countdown_env"]
    compact_cd = {
        "n_eval_tasks": cd["n_eval_tasks"],
        "sft_baseline": cd["sft_baseline"],
        "algorithms": {
            algo: {
                "final_solve_rate_mean": round(d["final_solve_rate_mean"], 5),
                "final_solve_rate_std": round(d["final_solve_rate_std"], 5),
                "final_len_mean": round(d["final_len_mean"], 4),
                "final_len_std": round(d["final_len_std"], 4),
                "final_nops_mean": round(d["final_nops_mean"], 4),
                "final_entropy_mean": round(d["final_entropy_mean"], 5),
                "mean_eff_group_ratio_mean": round(d["mean_eff_group_ratio_mean"], 4),
            }
            for algo, d in cd["algorithms"].items()
        },
    }

    ttc = summary["ttc_scaling"]
    compact_ttc = {
        "budgets": ttc["budgets"],
        "n_tasks": ttc["n_tasks"],
        "methods": {
            m: {
                "solve_rate_mean": [round(v, 5) for v in md["solve_rate_mean"]],
                "solve_rate_std": [round(v, 5) for v in md["solve_rate_std"]],
                "mean_gen_tokens": [round(v, 2) for v in md["mean_gen_tokens"]],
            }
            for m, md in ttc["methods"].items()
        },
    }

    return {
        "metadata": summary["metadata"],
        "gradcheck": summary["gradcheck"],
        "stack_benchmark": {
            "env": stack["env"],
            "n_train_tasks": stack["n_train_tasks"],
            "n_eval_tasks": stack["n_eval_tasks"],
            "sft_baseline": stack["sft_baseline"],
            "algorithms": compact_algos,
        },
        "countdown_benchmark": compact_cd,
        "ttc_scaling": compact_ttc,
        "vm_traces": vm_traces,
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
    """Run complete 6-algorithm multi-seed RLVR + TTC benchmark and export lab data."""
    t_start = time.perf_counter()
    root_dir = Path(output_dir)
    results_dir = root_dir / "results"
    figures_dir = root_dir / "figures"
    data_dir = root_dir / "data"
    results_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    seed_list = [int(s) for s in seeds]

    # 1. Numerical finite-difference gradient check
    if verbose:
        print("[1/5] Running finite-difference numerical gradient check...")
    gradcheck = numerical_gradient_check(seed=42)
    if not gradcheck["passed"]:
        raise RuntimeError(f"Gradient check failed: {gradcheck}")

    # 2. Primary Multi-Seed 6-Algorithm RLVR Benchmark on StackProgramEnv
    if verbose:
        print(
            f"[2/5] Running {len(seed_list)}-seed 6-algorithm RLVR benchmark on StackProgramEnv "
            f"(REINFORCE, PPO, GRPO, Dr. GRPO, DAPO, GFPO; {stack_steps} steps)..."
        )
    stack_env = StackProgramEnv()
    stack_sft_evals: list[dict[str, float]] = []
    stack_runs: dict[str, list[dict[str, Any]]] = {
        cls.algo_name: [] for cls in ALL_SIX_TRAINERS
    }
    seed0_policies: dict[str, AutoregressivePolicy] = {}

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
        if seed == seed_list[0]:
            seed0_policies["sft"] = base_policy.clone()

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
        for cls in ALL_SIX_TRAINERS:
            trainer = cls(stack_env, base_policy, config=cfg)
            res = trainer.train()
            stack_runs[res["algo"]].append(res)
            if seed == seed_list[0]:
                seed0_policies[res["algo"]] = trainer.policy.clone()

    # 3. Cross-Environment RLVR Validation on CountdownArithmeticEnv
    if verbose:
        print(
            f"[3/5] Running {len(seed_list)}-seed cross-environment validation on "
            f"CountdownArithmeticEnv (GRPO, Dr. GRPO, DAPO, GFPO; {countdown_steps} steps)..."
        )
    cd_env = CountdownArithmeticEnv()
    cd_sft_evals: list[dict[str, float]] = []
    cd_trainers = (GRPOTrainer, DrGRPOTrainer, DAPOTrainer, GFPOTrainer)
    cd_runs: dict[str, list[dict[str, Any]]] = {cls.algo_name: [] for cls in cd_trainers}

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
        for cls in cd_trainers:
            trainer = cls(cd_env, cd_policy, config=cd_cfg)
            cd_runs[trainer.algo_name].append(trainer.train())

    # 4. Test-Time Compute Scaling Suite on Held-Out + Deep Tier-3 Tasks
    ttc_tasks = stack_env.eval_tasks + [
        t for t in stack_env.hard_ttc_tasks if t.difficulty == 3
    ]
    if verbose:
        print(
            f"[4/5] Running Test-Time Compute scaling suite across {len(ttc_tasks)} tasks "
            f"and budgets {list(ttc_budgets)}..."
        )
    ttc_summary = evaluate_ttc_suite(
        stack_env,
        seed0_policies["grpo"],
        tasks=ttc_tasks,
        budgets=ttc_budgets,
        seeds=seed_list,
        temperature=1.35,
    )

    # 5. Record real step-by-step Stack-Machine VM & PRM-Beam traces for the Interactive Lab
    if verbose:
        print("[5/5] Recording 6 real Stack-Machine VM & PRM-Beam reasoning traces...")
    vm_traces = record_stack_vm_traces(stack_env, seed0_policies, n_traces=6)

    total_wall = float(time.perf_counter() - t_start)
    summary: dict[str, Any] = {
        "metadata": {
            "framework": "rlvr-grpo-reasoner",
            "version": "2.0.0",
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

    lab_payload = _build_browser_lab_payload(summary, vm_traces)
    _assert_finite(lab_payload)
    lab_path = data_dir / "rlvr_lab_data.json"
    lab_path.write_text(json.dumps(lab_payload, indent=2), encoding="utf-8")

    generated_figs: list[str] = []
    if generate_plots:
        fig_paths = generate_all_figures(summary, figures_dir)
        generated_figs = [str(p) for p in fig_paths]
        summary["figures"] = generated_figs

    if verbose:
        _print_benchmark_report(summary, json_path, lab_path, generated_figs)

    return summary


def _print_benchmark_report(
    summary: dict[str, Any],
    json_path: Path,
    lab_path: Path,
    generated_figs: list[str],
) -> None:
    gc = summary["gradcheck"]
    print("\n" + "=" * 78)
    print("rlvr-grpo-reasoner v2.0 :: 6-Algorithm Benchmark Complete")
    print("=" * 78)
    print(
        f"GradCheck: PASS={gc['passed']} | policy_max_rel={gc['policy_max_rel_err']:.2e} "
        f"| critic_max_rel={gc['critic_max_rel_err']:.2e}"
    )

    st = summary["rlvr_stack_env"]
    print(f"\n[StackProgramEnv] Held-Out Verifiable Synthesis ({st['n_eval_tasks']} eval tasks)")
    sb = st["sft_baseline"]
    print(
        f"  {'SFT Baseline':14s} | solve={sb['solve_rate_mean']*100:5.1f}±{sb['solve_rate_std']*100:4.1f}% "
        f"| len={sb['mean_len_mean']:4.2f} | nops={sb['mean_nops_mean']:4.2f} "
        f"| H={sb['policy_entropy_mean']:5.3f}"
    )
    for algo in ("reinforce", "ppo", "grpo", "drgrpo", "dapo", "gfpo"):
        d = st["algorithms"][algo]
        print(
            f"  {algo.upper():14s} | solve={d['final_solve_rate_mean']*100:5.1f}±{d['final_solve_rate_std']*100:4.1f}% "
            f"| len={d['final_len_mean']:4.2f}±{d['final_len_std']:4.2f} | nops={d['final_nops_mean']:4.2f} "
            f"| H={d['final_entropy_mean']:5.3f} | effGrp={d['mean_eff_group_ratio_mean']*100:5.1f}% "
            f"| params={d['total_params']:6d}"
        )

    cd = summary["rlvr_countdown_env"]
    print(f"\n[CountdownArithmeticEnv] Held-Out RPN Synthesis ({cd['n_eval_tasks']} unseen puzzles)")
    csb = cd["sft_baseline"]
    print(
        f"  {'SFT Baseline':14s} | solve={csb['solve_rate_mean']*100:5.1f}±{csb['solve_rate_std']*100:4.1f}% "
        f"| len={csb['mean_len_mean']:4.2f} | nops={csb['mean_nops_mean']:4.2f}"
    )
    for algo in ("grpo", "drgrpo", "dapo", "gfpo"):
        d = cd["algorithms"][algo]
        print(
            f"  {algo.upper():14s} | solve={d['final_solve_rate_mean']*100:5.1f}±{d['final_solve_rate_std']*100:4.1f}% "
            f"| len={d['final_len_mean']:4.2f} | nops={d['final_nops_mean']:4.2f} "
            f"| effGrp={d['mean_eff_group_ratio_mean']*100:5.1f}%"
        )

    ttc = summary["ttc_scaling"]
    print(f"\n[Test-Time Compute Scaling] ({ttc['n_tasks']} tasks; budgets={ttc['budgets']})")
    for m in ("greedy", "majority_vote", "best_of_n", "ucb_mcts", "prm_beam"):
        vals = " | ".join(f"{v*100:5.1f}%" for v in ttc["methods"][m]["solve_rate_mean"])
        print(f"  {m:14s}: {vals}")

    print(f"\nSaved metrics -> {json_path}")
    print(f"Saved lab JSON-> {lab_path}")
    for fp in generated_figs:
        print(f"Saved figure  -> {fp}")
    print(f"Total runtime -> {summary['metadata']['total_wall_time_sec']:.2f}s")
