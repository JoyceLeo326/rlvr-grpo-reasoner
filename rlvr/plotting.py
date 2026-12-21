"""Publication-grade 300-DPI Matplotlib figure generation for RLVR, GFPO, and TTC."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Okabe-Ito colorblind-safe academic palette
PALETTE = {
    "sft": "#6C757D",
    "reinforce": "#E69F00",
    "ppo": "#D55E00",
    "grpo": "#0072B2",
    "gfpo": "#009E73",
    "greedy": "#6C757D",
    "majority_vote": "#E69F00",
    "best_of_n": "#CC79A7",
    "ucb_mcts": "#0072B2",
    "prm_beam": "#009E73",
}

ALGO_LABELS = {
    "sft": "SFT Baseline",
    "reinforce": "REINFORCE (EMA)",
    "ppo": "PPO (Critic + GAE)",
    "grpo": "GRPO (Critic-Free)",
    "gfpo": "GFPO (Length-Filtered)",
}

TTC_LABELS = {
    "greedy": "Greedy (N=1)",
    "majority_vote": "Majority Vote (Self-Consistency)",
    "best_of_n": "Verifier Best-of-N",
    "ucb_mcts": "PRM-Guided UCB-MCTS",
    "prm_beam": "PRM-Guided Beam Search",
}


def _apply_paper_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.9,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9.2,
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#CCCCCC",
            "grid.color": "#D9D9D9",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def _clean_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, alpha=0.7)
    ax.set_axisbelow(True)


def plot_fig1_training_curves(
    summary: dict[str, Any], out_path: Path
) -> Path:
    """Fig 1: Multi-seed RLVR learning curves (Solve Rate & Online Reward vs RL Steps)."""
    _apply_paper_style()
    stack = summary["rlvr_stack_env"]
    algos = ("reinforce", "ppo", "grpo", "gfpo")
    markers = {"reinforce": "^", "ppo": "s", "grpo": "o", "gfpo": "D"}

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=300)

    # Panel A: Held-Out Verifiable Solve Rate vs RL Steps
    ax = axes[0]
    _clean_ax(ax)
    sft_sr = stack["sft_baseline"]["solve_rate_mean"] * 100.0
    ax.axhline(
        sft_sr,
        color=PALETTE["sft"],
        linestyle=":",
        linewidth=1.8,
        label=f"SFT Warm-Start ({sft_sr:.1f}%)",
        zorder=2,
    )

    for algo in algos:
        d = stack["algorithms"][algo]
        steps = np.array(d["eval_steps"], dtype=np.float64)
        mean = np.array(d["eval_solve_rate_mean"], dtype=np.float64) * 100.0
        std = np.array(d["eval_solve_rate_std"], dtype=np.float64) * 100.0
        ax.plot(
            steps,
            mean,
            color=PALETTE[algo],
            linewidth=2.2,
            marker=markers[algo],
            markersize=4.8,
            markevery=max(1, len(steps) // 6),
            label=ALGO_LABELS[algo],
            zorder=4 if algo in ("grpo", "gfpo") else 3,
        )
        ax.fill_between(
            steps,
            np.clip(mean - std, 0.0, 100.0),
            np.clip(mean + std, 0.0, 100.0),
            color=PALETTE[algo],
            alpha=0.14,
            linewidth=0,
        )

    ax.set_title("(a) Held-Out Verifiable Solve Rate vs. RL Steps")
    ax.set_xlabel("RLVR Policy Update Steps")
    ax.set_ylabel("Held-Out Solve Rate (%)")
    ax.set_ylim(0, 100)
    ax.legend(loc="lower right")

    # Panel B: Online Rollout Mean Verifiable Reward vs RL Steps (smoothed 5-step window)
    ax2 = axes[1]
    _clean_ax(ax2)
    for algo in algos:
        d = stack["algorithms"][algo]
        tr_mean = np.array(d["train_reward_mean"], dtype=np.float64)
        tr_std = np.array(d["train_reward_std"], dtype=np.float64)
        x = np.arange(1, len(tr_mean) + 1, dtype=np.float64)
        # Light 5-step moving average for readable stochastic rollout curves
        kernel = np.ones(5, dtype=np.float64) / 5.0
        if len(tr_mean) >= 5:
            sm_mean = np.convolve(tr_mean, kernel, mode="valid")
            sm_std = np.convolve(tr_std, kernel, mode="valid")
            x_sm = x[4:]
        else:
            sm_mean, sm_std, x_sm = tr_mean, tr_std, x

        ax2.plot(
            x_sm,
            sm_mean,
            color=PALETTE[algo],
            linewidth=2.1,
            label=ALGO_LABELS[algo],
            zorder=4 if algo in ("grpo", "gfpo") else 3,
        )
        ax2.fill_between(
            x_sm,
            np.clip(sm_mean - sm_std, 0.0, 1.0),
            np.clip(sm_mean + sm_std, 0.0, 1.0),
            color=PALETTE[algo],
            alpha=0.14,
            linewidth=0,
        )

    ax2.set_title("(b) Online Rollout Mean Reward (5-Step MA)")
    ax2.set_xlabel("RLVR Policy Update Steps")
    ax2.set_ylabel("Mean Binary Verifiable Reward")
    ax2.set_ylim(0.0, 1.0)
    ax2.legend(loc="lower right")

    n_seeds = len(summary["metadata"]["seeds"])
    fig.suptitle(
        f"RLVR Post-Training Dynamics on StackProgramEnv ({n_seeds} Seeds, Mean ± 1 SD)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_fig2_gfpo_length_pareto(
    summary: dict[str, Any], out_path: Path
) -> Path:
    """Fig 2: GFPO Accuracy-Length Pareto Frontier + Critic-Free Parameter/Memory Savings."""
    _apply_paper_style()
    stack = summary["rlvr_stack_env"]
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.7), dpi=300)

    # Panel A: Accuracy vs Mean Trajectory Length Pareto Scatter
    ax = axes[0]
    _clean_ax(ax)

    points = [
        (
            "sft",
            stack["sft_baseline"]["mean_len_mean"],
            stack["sft_baseline"]["mean_len_std"],
            stack["sft_baseline"]["solve_rate_mean"] * 100.0,
            stack["sft_baseline"]["solve_rate_std"] * 100.0,
            stack["sft_baseline"]["mean_nops_mean"],
        )
    ]
    for algo in ("reinforce", "ppo", "grpo", "gfpo"):
        d = stack["algorithms"][algo]
        points.append(
            (
                algo,
                d["final_len_mean"],
                d["final_len_std"],
                d["final_solve_rate_mean"] * 100.0,
                d["final_solve_rate_std"] * 100.0,
                d["final_nops_mean"],
            )
        )

    markers = {"sft": "X", "reinforce": "^", "ppo": "s", "grpo": "o", "gfpo": "D"}
    offsets = {
        "sft": (0.12, -5.5),
        "reinforce": (0.12, -5.0),
        "ppo": (-0.65, -7.2),
        "grpo": (0.12, 3.0),
        "gfpo": (0.18, 2.5),
    }

    sft_x, sft_y = points[0][1], points[0][3]
    for key, x, xerr, y, yerr, nops in points:
        ax.errorbar(
            x,
            y,
            xerr=xerr,
            yerr=yerr,
            fmt=markers[key],
            color=PALETTE[key],
            markersize=9.5 if key == "gfpo" else 8.0,
            capsize=3.5,
            elinewidth=1.4,
            markeredgecolor="white",
            markeredgewidth=0.9,
            label=f"{ALGO_LABELS[key]} (NOPs={nops:.2f})",
            zorder=5 if key == "gfpo" else 4,
        )
        dx, dy = offsets[key]
        short_lbl = {
            "sft": "SFT",
            "reinforce": "REINFORCE",
            "ppo": "PPO",
            "grpo": "GRPO",
            "gfpo": "GFPO",
        }[key]
        ax.annotate(
            short_lbl,
            xy=(x, y),
            xytext=(x + dx, y + dy),
            fontsize=9.2,
            fontweight="bold" if key in ("grpo", "gfpo") else "normal",
            color=PALETTE[key],
        )

    # Arrows from SFT -> GRPO and SFT -> GFPO showing verbosity vs compression trajectories
    grpo_d = stack["algorithms"]["grpo"]
    gfpo_d = stack["algorithms"]["gfpo"]
    ax.annotate(
        "",
        xy=(gfpo_d["final_len_mean"], gfpo_d["final_solve_rate_mean"] * 100.0),
        xytext=(sft_x, sft_y),
        arrowprops=dict(arrowstyle="->", color=PALETTE["gfpo"], lw=1.4, ls="--", alpha=0.65),
    )
    ax.annotate(
        "",
        xy=(grpo_d["final_len_mean"], grpo_d["final_solve_rate_mean"] * 100.0),
        xytext=(sft_x, sft_y),
        arrowprops=dict(arrowstyle="->", color=PALETTE["grpo"], lw=1.4, ls="--", alpha=0.65),
    )

    len_red_pct = (
        100.0 * (grpo_d["final_len_mean"] - gfpo_d["final_len_mean"]) / max(1e-6, grpo_d["final_len_mean"])
    )
    ax.text(
        0.04,
        0.93,
        f"GFPO vs. GRPO:\n−{len_red_pct:.1f}% tokens, NOPs → {gfpo_d['final_nops_mean']:.2f}",
        transform=ax.transAxes,
        fontsize=9.2,
        verticalalignment="top",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#E8F8F2", edgecolor=PALETTE["gfpo"], lw=1.0),
    )

    ax.set_title("(a) Accuracy vs. Trajectory Length Pareto Frontier")
    ax.set_xlabel("Mean Generated Trajectory Length (Tokens)  ← More Concise")
    ax.set_ylabel("Held-Out Solve Rate (%)  ↑ Better")
    ax.set_xlim(4.2, 9.4)
    ax.set_ylim(15, 85)
    ax.legend(loc="lower left", fontsize=8.3)

    # Panel B: Critic-Free Parameter & Optimizer Memory Footprint Comparison
    ax2 = axes[1]
    _clean_ax(ax2)

    ppo_d = stack["algorithms"]["ppo"]
    bar_algos = ["PPO\n(Actor + Critic)", "GRPO\n(Critic-Free)", "GFPO\n(Critic-Free)"]
    actor_params_k = [
        ppo_d["policy_params"] / 1000.0,
        grpo_d["policy_params"] / 1000.0,
        gfpo_d["policy_params"] / 1000.0,
    ]
    critic_params_k = [
        ppo_d["critic_params"] / 1000.0,
        0.0,
        0.0,
    ]
    mem_kbs = [ppo_d["memory_kb"], grpo_d["memory_kb"], gfpo_d["memory_kb"]]

    x_pos = np.arange(len(bar_algos))
    width = 0.50

    ax2.bar(
        x_pos,
        actor_params_k,
        width=width,
        color=[PALETTE["ppo"], PALETTE["grpo"], PALETTE["gfpo"]],
        alpha=0.88,
        label="Policy Network Params (k)",
    )
    ax2.bar(
        [x_pos[0]],
        [critic_params_k[0]],
        width=width,
        bottom=[actor_params_k[0]],
        color="#F4A582",
        hatch="//",
        edgecolor="#A63603",
        linewidth=0.8,
        label="Value Critic Params (k)",
    )

    savings_pct = 100.0 * (1.0 - grpo_d["total_params"] / max(1, ppo_d["total_params"]))
    for idx in range(len(bar_algos)):
        tot_k = actor_params_k[idx] + critic_params_k[idx]
        ax2.text(
            x_pos[idx],
            tot_k + 0.8,
            f"{tot_k:.1f}k params\n({mem_kbs[idx]:.0f} KB AdamW)",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
        )

    ax2.text(
        0.96,
        0.88,
        f"Critic-Free Savings:\n−{savings_pct:.1f}% Params & Memory",
        transform=ax2.transAxes,
        ha="right",
        va="top",
        fontsize=9.2,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#EAF3FA", edgecolor=PALETTE["grpo"], lw=1.0),
    )

    ax2.set_title("(b) Trainable Parameters & AdamW Memory Footprint")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(bar_algos)
    ax2.set_ylabel("Trainable Parameters (Thousands)")
    ax2.set_ylim(0, max(actor_params_k[0] + critic_params_k[0], 10.0) * 1.28)
    ax2.legend(loc="upper right", bbox_to_anchor=(0.98, 0.72), fontsize=8.5)

    fig.suptitle(
        "Length-Efficiency & Architectural Efficiency: GFPO vs. GRPO vs. Critic PPO",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_fig3_ttc_scaling(
    summary: dict[str, Any], out_path: Path
) -> Path:
    """Fig 3: Test-Time Compute Scaling Laws (Solve Rate vs Compute Budget N=1..32)."""
    _apply_paper_style()
    ttc = summary["ttc_scaling"]
    budgets = np.array(ttc["budgets"], dtype=np.float64)

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.7), dpi=300)

    # Panel A: Scaling Curves on Log2-X Compute Budget Axis
    ax = axes[0]
    _clean_ax(ax)

    order = ("prm_beam", "ucb_mcts", "best_of_n", "majority_vote", "greedy")
    markers = {
        "prm_beam": "D",
        "ucb_mcts": "o",
        "best_of_n": "s",
        "majority_vote": "^",
        "greedy": "x",
    }
    linestyles = {
        "prm_beam": "-",
        "ucb_mcts": "-",
        "best_of_n": "-.",
        "majority_vote": "--",
        "greedy": ":",
    }

    for m in order:
        md = ttc["methods"][m]
        mean = np.array(md["solve_rate_mean"], dtype=np.float64) * 100.0
        std = np.array(md["solve_rate_std"], dtype=np.float64) * 100.0
        ax.plot(
            budgets,
            mean,
            color=PALETTE[m],
            linestyle=linestyles[m],
            linewidth=2.3 if m in ("prm_beam", "ucb_mcts", "best_of_n") else 1.8,
            marker=markers[m],
            markersize=6.2,
            label=TTC_LABELS[m],
            zorder=5 if m == "prm_beam" else 4,
        )
        if np.any(std > 0):
            ax.fill_between(
                budgets,
                np.clip(mean - std, 0.0, 100.0),
                np.clip(mean + std, 0.0, 100.0),
                color=PALETTE[m],
                alpha=0.14,
                linewidth=0,
            )

    ax.set_xscale("log", base=2)
    ax.set_xticks(budgets)
    ax.set_xticklabels([str(int(b)) for b in budgets])
    ax.set_title(f"(a) Test-Time Compute Scaling ({ttc['n_tasks']} Held-Out + Tier-3 Tasks)")
    ax.set_xlabel("Test-Time Compute Budget N (Rollouts / Beams / Simulations)")
    ax.set_ylabel("Held-Out Verifiable Solve Rate (%)")
    ax.set_ylim(20, 100)
    ax.legend(loc="upper left", fontsize=8.6)

    # Panel B: Compute Lift Over Greedy (N=1) at N=4, 16, 32
    ax2 = axes[1]
    _clean_ax(ax2)

    greedy_base = ttc["methods"]["greedy"]["solve_rate_mean"][0] * 100.0
    target_budgets = [4, 16, 32]
    b_indices = [ttc["budgets"].index(b) for b in target_budgets if b in ttc["budgets"]]
    comp_methods = ("majority_vote", "best_of_n", "ucb_mcts", "prm_beam")

    x = np.arange(len(b_indices))
    w = 0.19
    for idx_m, m in enumerate(comp_methods):
        md = ttc["methods"][m]
        lifts = [md["solve_rate_mean"][bi] * 100.0 - greedy_base for bi in b_indices]
        errs = [md["solve_rate_std"][bi] * 100.0 for bi in b_indices]
        offset = (idx_m - 1.5) * w
        bars = ax2.bar(
            x + offset,
            lifts,
            width=w,
            yerr=errs,
            capsize=2.5,
            color=PALETTE[m],
            alpha=0.88,
            label=TTC_LABELS[m],
        )
        for bar, val, err in zip(bars, lifts, errs):
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                max(0.5, val) + err + 1.0,
                f"+{val:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold",
            )

    ax2.set_title("(b) Accuracy Gain Over Greedy (N=1) Across Budgets")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"N = {ttc['budgets'][bi]}" for bi in b_indices])
    ax2.set_ylabel("Solve Rate Lift vs. Greedy (+% pts)")
    ax2.set_ylim(0, max(60.0, (ttc["methods"]["prm_beam"]["solve_rate_mean"][-1] * 100.0 - greedy_base) * 1.22))
    ax2.legend(loc="upper left", fontsize=8.4)

    fig.suptitle(
        "Test-Time Compute Scaling Laws: Majority Vote vs. Verifier Best-of-N vs. PRM Search",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_all_figures(summary: dict[str, Any], figures_dir: Path) -> list[Path]:
    """Render all three publication-grade 300-DPI figures from experiment summary."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    paths = [
        plot_fig1_training_curves(summary, figures_dir / "fig1_rlvr_training_curves.png"),
        plot_fig2_gfpo_length_pareto(summary, figures_dir / "fig2_gfpo_length_pareto.png"),
        plot_fig3_ttc_scaling(summary, figures_dir / "fig3_ttc_scaling.png"),
    ]
    return paths
