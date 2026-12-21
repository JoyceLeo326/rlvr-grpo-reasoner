"""Command-line interface for rlvr-grpo-reasoner."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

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
from rlvr.envs import CountdownArithmeticEnv, LogicCircuitEnv, StackProgramEnv
from rlvr.experiments import run_full_benchmark
from rlvr.policy import AutoregressivePolicy, numerical_gradient_check

_TRAINERS = {
    "reinforce": REINFORCETrainer,
    "ppo": PPOTrainer,
    "grpo": GRPOTrainer,
    "drgrpo": DrGRPOTrainer,
    "dapo": DAPOTrainer,
    "gfpo": GFPOTrainer,
}

_ENVS = {
    "stack": StackProgramEnv,
    "countdown": CountdownArithmeticEnv,
    "logic": LogicCircuitEnv,
}


def _cmd_gradcheck(args: argparse.Namespace) -> int:
    res = numerical_gradient_check(seed=args.seed)
    print(
        f"AutoregressivePolicy max_rel_err = {res['max_rel_err']:.3e} "
        f"(max_abs_err = {res['max_abs_err']:.3e})"
    )
    print(f"ValueCritic          max_rel_err = {res['critic_max_rel_err']:.3e}")
    print("Per-parameter relative errors:")
    for name, val in res["per_param_rel_err"].items():
        print(f"  {name:8s}: {val:.3e}")
    status = "PASSED" if res["passed"] else "FAILED"
    print(f"Result: {status} (threshold < 1e-5)")
    return 0 if res["passed"] else 1


def _cmd_train(args: argparse.Namespace) -> int:
    env = _ENVS[args.env]()
    policy = AutoregressivePolicy(
        env.feature_dim,
        env.vocab_size,
        hidden_dim=args.hidden_dim,
        embed_dim=args.embed_dim,
        seed=args.seed,
    )
    if not args.no_sft:
        sft = run_sft_warmstart(
            env,
            policy,
            steps=args.sft_steps,
            batch_size=24,
            lr=7.0e-3,
            n_verbose_nops=3,
            verbose_prob=0.90,
            subset_fraction=0.55,
            seed=args.seed,
        )
        ev0 = sft["eval_metrics"]
        print(
            f"[SFT Warm-Start] solve={ev0['solve_rate']*100:.1f}% "
            f"| len={ev0['mean_len']:.2f} | nops={ev0['mean_nops']:.2f}"
        )

    cfg = TrainConfig(
        steps=args.steps,
        prompts_per_step=args.prompts_per_step,
        group_size=args.group_size,
        lr=args.lr,
        kl_beta=args.kl_beta,
        temperature=args.temperature,
        eval_interval=max(1, args.steps // 10),
        seed=args.seed,
    )
    trainer = _TRAINERS[args.algo](env, policy, config=cfg)
    out = trainer.train()
    fe = out["final_eval"]
    ie = out["initial_eval"]
    print(
        f"[{args.algo.upper()} on {env.name}] "
        f"solve: {ie['solve_rate']*100:.1f}% -> {fe['solve_rate']*100:.1f}% "
        f"| len: {ie['mean_len']:.2f} -> {fe['mean_len']:.2f} "
        f"| nops: {ie['mean_nops']:.2f} -> {fe['mean_nops']:.2f} "
        f"| params={out['total_params']} ({out['memory_kb']:.1f} KB) "
        f"| time={out['wall_time_sec']:.2f}s"
    )
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    seeds = (42,) if args.quick else tuple(int(s) for s in args.seeds.split(","))
    stack_steps = 25 if args.quick else args.stack_steps
    countdown_steps = 20 if args.quick else args.countdown_steps
    budgets = (1, 2, 4, 8) if args.quick else (1, 2, 4, 8, 16, 32)
    run_full_benchmark(
        output_dir=Path(args.out_dir),
        seeds=seeds,
        stack_steps=stack_steps,
        countdown_steps=countdown_steps,
        ttc_budgets=budgets,
        generate_plots=args.plots,
        verbose=True,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rlvr",
        description="rlvr-grpo-reasoner: From-Scratch RLVR, GRPO, GFPO & Test-Time Compute CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_gc = sub.add_parser("gradcheck", help="Run finite-difference analytical gradient check")
    p_gc.add_argument("--seed", type=int, default=42)
    p_gc.set_defaults(func=_cmd_gradcheck)

    p_tr = sub.add_parser("train", help="Train a single RLVR algorithm on an environment")
    p_tr.add_argument("--algo", choices=tuple(_TRAINERS.keys()), default="grpo")
    p_tr.add_argument("--env", choices=tuple(_ENVS.keys()), default="stack")
    p_tr.add_argument("--steps", type=int, default=120)
    p_tr.add_argument("--prompts-per-step", type=int, default=8)
    p_tr.add_argument("--group-size", type=int, default=8)
    p_tr.add_argument("--lr", type=float, default=6e-3)
    p_tr.add_argument("--kl-beta", type=float, default=0.015)
    p_tr.add_argument("--temperature", type=float, default=1.25)
    p_tr.add_argument("--hidden-dim", type=int, default=40)
    p_tr.add_argument("--embed-dim", type=int, default=14)
    p_tr.add_argument("--sft-steps", type=int, default=65)
    p_tr.add_argument("--no-sft", action="store_true", help="Skip SFT warm-start (cold-start RLVR)")
    p_tr.add_argument("--seed", type=int, default=42)
    p_tr.set_defaults(func=_cmd_train)

    p_bn = sub.add_parser(
        "bench", help="Run full multi-seed RLVR + GFPO + Test-Time Compute benchmark"
    )
    p_bn.add_argument("--plots", action="store_true", help="Generate 300-DPI figures in figures/")
    p_bn.add_argument("--out-dir", type=str, default=".", help="Output root directory")
    p_bn.add_argument("--seeds", type=str, default="42,137,2026", help="Comma-separated seeds")
    p_bn.add_argument("--stack-steps", type=int, default=110)
    p_bn.add_argument("--countdown-steps", type=int, default=90)
    p_bn.add_argument("--quick", action="store_true", help="Fast single-seed smoke benchmark")
    p_bn.set_defaults(func=_cmd_bench)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
