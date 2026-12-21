<p align="center">
  <img src="./assets/hero.svg" alt="RLVR GRPO and Test-Time Compute Reasoner" width="100%" />
</p>

# `rlvr-grpo-reasoner`

[![CI](https://github.com/JoyceLeo326/rlvr-grpo-reasoner/actions/workflows/ci.yml/badge.svg)](https://github.com/JoyceLeo326/rlvr-grpo-reasoner/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB.svg)](https://www.python.org/downloads/)
[![Pure NumPy](https://img.shields.io/badge/autodiff-Pure%20NumPy%20Analytical%20Backprop-013243.svg)](rlvr/policy.py)
[![GradCheck](https://img.shields.io/badge/gradcheck-%3C%201e--7%20verified-009E73.svg)](rlvr/policy.py)
[![Tests](https://img.shields.io/badge/tests-32%20passed-009E73.svg)](tests/test_rlvr.py)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**A standalone, from-scratch NumPy research framework reproducing and systematically benchmarking the core 2025–2026 reasoning-model training and inference paradigms: RLVR (Reinforcement Learning with Verifiable Rewards), Critic-Free GRPO, Length-Efficient GFPO, and Test-Time Compute Scaling.**

> **中文简介**：`rlvr-grpo-reasoner` 是一个完全基于纯 Python / NumPy / SciPy / Matplotlib 实现（零 PyTorch/CUDA 依赖、手工解析反向传播并通过中心有限差分梯度检验 `< 1e-7`）的推理大模型后训练与测试时计算缩放研究框架。项目在三个完全确定性、可程序验证的推理环境（栈机程序合成、Countdown 逆波兰算术、布尔逻辑电路真值表合成）上，系统复现并对比了 **REINFORCE、PPO（含 Value Critic + GAE）、GRPO（无 Critic 组相对策略优化）与 GFPO（组过滤长度效率策略优化）**，并评测了 $N \in \{1, 2, 4, 8, 16, 32\}$ 预算下的 **Greedy、Majority Vote、Verifier Best-of-N、PRM-Guided Beam Search 与 UCB-MCTS** 测试时计算缩放规律。实测表明：GRPO/GFPO 在节省 **49.4%** 参数与优化器显存的前提下匹配/超越 PPO；GFPO 在将 `StackProgramEnv` 留出解题率提升至 **63.9%**（相比 SFT 提升 **+34.7%**）的同时将平均推理长度压缩 **30.3%** 并实现 **100% 冗余 `NOP` 消除**；测试时 PRM-Guided Beam Search 在 $N=32$ 下实现 **+50.0%** 准确率跃升（35.0% → 85.0%）。

---

## Key Research Highlights

1. **Zero-Black-Box Pure-NumPy Autoregressive Neural Policy & Critic**:
   - Custom vectorized **Context-Conditioned GRU Autoregressive Policy** (`AutoregressivePolicy`) and matching per-step **GRU Value Critic** (`ValueCritic`) with exact analytical backpropagation and decoupled **AdamW** + cosine learning-rate decay + global L2 gradient clipping.
   - Analytical gradients verified against central finite differences across every parameter tensor: policy max relative error **`6.81e-08`** (`max_abs_err = 1.55e-11`), critic max relative error **`5.28e-07`** (threshold `< 1e-5`).
2. **Three Deterministic, Programmatically Verifiable Reasoning Environments (Zero Mock Rewards)**:
   - **`StackProgramEnv`** (Algorithmic Stack-Machine Synthesis): 9 opcodes (`PUSH_X`, `PUSH_Y`, `DUP`, `ADD`, `SUB`, `MUL`, `SWAP`, `NOP`, `HALT`) conditioned on black-box Programming-by-Example (PBE) probes and verified end-to-end on 5 strictly unseen `(x, y)` held-out test inputs, plus a prompt-side step-level Process Reward oracle (`process_reward`).
   - **`CountdownArithmeticEnv`**: Reverse-Polish arithmetic synthesis over 3–4 operands enforcing single-use operand rules, evaluated by an exact RPN stack VM.
   - **`LogicCircuitEnv`**: Boolean gate-program synthesis verified over all $2^3 = 8$ truth-table assignments simultaneously via bitmask execution.
   - All three environments include an explicit semantic-preserving **`NOP` verbosity trap**, enabling realistic emergence and study of reasoning length inflation under outcome-only RLVR.
3. **Controlled 4-Algorithm RLVR Comparison & GFPO Length-Efficiency Compression**:
   - Identical weak-SFT reference checkpoint $\pi_{\text{ref}}$, identical grouped rollout budget ($8 \text{ prompts} \times 8 \text{ rollouts} = 64$ trajectories/step), and 3 independent random seeds (`42, 137, 2026`).
   - **Critic-free GRPO** matches Critic PPO (`59.7%` vs `59.7%`) while eliminating **49.4%** of trainable parameters (`14,309` vs `28,290`) and AdamW optimizer memory (`335.4 KB` vs `663.0 KB`).
   - **GFPO** achieves the **highest held-out solve rate (`63.9%` on `StackProgramEnv`, `37.5%` on `CountdownArithmeticEnv`)** while cutting trajectory length by **−30.3%** on `StackProgramEnv` (`7.61 → 5.31` tokens) and **−26.1%** on `CountdownArithmeticEnv` (`8.12 → 6.00` exact optimal RPN tokens) and driving superfluous `NOP` tokens down to **`0.00`**.
4. **Test-Time Compute (TTC) Scaling Engine ($N \in \{1, 2, 4, 8, 16, 32\}$)**:
   - Controlled comparison across `Greedy (N=1)`, `Self-Consistency Majority Vote`, `Verifier Best-of-N`, `PRM-Guided UCB-MCTS`, and `PRM-Guided Beam Search` over 40 held-out & deep Tier-3 tasks.
   - Step-level PRM search (`PRM-Beam`: `35.0% → 85.0%`, **+50.0 pts**; `UCB-MCTS`: `35.0% → 50.0%`, **+15.0 pts**) and `Verifier Best-of-N` (`35.0% → 48.3%`, **+13.3 pts**) dramatically outperform unguided `Majority Vote` (`35.0% → 35.8%`).

---

## System Architecture

```mermaid
flowchart LR
    P["Task Prompt x (PBE Probes / Operands / Truth Table)"] --> POL["Autoregressive GRU Policy pi_theta"]
    POL -->|"Sample G Rollouts"| VM["Deterministic Verifier VM (Stack / RPN / Logic)"]
    VM -->|"Binary Outcome r_i (0/1) + Length L_i + NOPs"| ADV["Advantage Engine (REINFORCE / PPO-GAE / GRPO / GFPO)"]
    REF["Frozen Reference pi_ref"] -->|"Schulman k3 KL"| LOSS["Clipped Surrogate + beta * D_KL"]
    ADV --> LOSS
    LOSS -->|"Analytical Backprop + AdamW"| POL

    POL -->|"Test-Time Compute Budget N=1..32"| TTC["TTC Scaling Engine (Majority Vote / Best-of-N / PRM-Beam / UCB-MCTS)"]
    PRM["Prompt-Side Process Reward Oracle"] --> TTC
    TTC --> EVAL["Held-Out Verifiable Evaluation"]
```

---

## Mathematical Formulation

### 1. Critic-Free Group Relative Policy Optimization (GRPO)

For each prompt $q$, sample a group of $G$ trajectories $\{o_1, \dots, o_G\} \sim \pi_{\theta_{\text{old}}}(\cdot \mid q)$ and obtain exact programmatic verification rewards $r_i \in \{0, 1\}$. GRPO eliminates the learned Value Critic network by computing exact group-relative normalized advantages:

```math
\hat{A}_i = \begin{cases} \dfrac{r_i - \mu_G}{\sigma_G + \epsilon}, & \sigma_G > 0, \\[6pt] 0, & \sigma_G = 0, \end{cases} \qquad \mu_G = \frac{1}{G}\sum_{j=1}^G r_j, \quad \sigma_G = \sqrt{\frac{1}{G}\sum_{j=1}^G (r_j - \mu_G)^2}.
```

The policy is updated by maximizing the PPO-clipped token-level surrogate minus the unbiased, strictly non-negative **Schulman $k_3$ KL estimator** against the frozen SFT reference policy $\pi_{\text{ref}}$:

```math
\mathcal{J}_{\text{GRPO}}(\theta) = \frac{1}{\sum_{i=1}^{BG} \lvert o_i \rvert} \sum_{i=1}^{BG} \sum_{t=1}^{\lvert o_i \rvert} \left[ \min\left(\rho_{i,t}\hat{A}_i,\; \mathrm{clip}(\rho_{i,t}, 1-\epsilon, 1+\epsilon)\hat{A}_i\right) - \beta\,\hat{D}_{\mathrm{KL}}^{k_3}\left(\pi_\theta(o_{i,t}) \,\|\, \pi_{\text{ref}}(o_{i,t})\right) \right],
```

where $\rho_{i,t} = \dfrac{\pi_\theta(o_{i,t} \mid q, o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t} \mid q, o_{i,<t})}$ and, letting $\Delta_{i,t} = \log\pi_{\text{ref}}(o_{i,t}) - \log\pi_\theta(o_{i,t})$:

```math
\hat{D}_{\mathrm{KL}}^{k_3}(\Delta_{i,t}) = e^{\Delta_{i,t}} - \Delta_{i,t} - 1 \ge 0, \qquad \frac{\partial \hat{D}_{\mathrm{KL}}^{k_3}}{\partial \log \pi_\theta(o_{i,t})} = 1 - e^{\Delta_{i,t}}.
```

### 2. Group Filtered / Length-Efficiency Policy Optimization (GFPO)

Under vanilla GRPO, a concise verified solution and a `NOP`-padded verbose solution receive identical outcome reward $r_i = 1$, preserving or inflating boilerplate length. GFPO scores every verified positive trajectory ($r_i > 0$) strictly by its **reward-per-effective-token efficiency**:

```math
e_i = \frac{r_i}{L_i + \eta \cdot n_i^{\mathrm{nop}}},
```

where $L_i = \lvert o_i \rvert$ is total generated length and $n_i^{\mathrm{nop}}$ counts superfluous `NOP` steps. Within each group:
- **Mixed groups** (both successes and failures): GFPO filters out bloated positive outliers ($m_i = 0$ for lower-efficiency winners beyond the top $\lceil \kappa \lvert P \rvert \rceil$ trajectories), retains the most concise verified winners paired with negative trajectories, and applies bounded efficiency weighting strictly among retained positives (ensuring every verified solution remains strictly above any incorrect trajectory).
- **All-solved groups** (where vanilla GRPO stalls with $\sigma_G = 0$): GFPO ranks verified solutions by $e_i$ to continue compressing redundant tokens without sacrificing accuracy.

---

## Empirical Results

All metrics below are copied verbatim from [`results/experiment_summary.json`](results/experiment_summary.json) generated by `python -m rlvr bench --plots` across 3 independent random seeds (`42, 137, 2026`; total CPU runtime `52.5s`, zero NaN/Inf).

### 1. Analytical Gradient Verification (`python -m rlvr gradcheck`)

| Network | Max Relative Error | Max Absolute Error | Threshold | Status |
| :--- | :---: | :---: | :---: | :---: |
| `AutoregressivePolicy` (16 tensors) | `6.810e-08` | `1.553e-11` | `< 1e-5` | **PASSED** |
| `ValueCritic` (16 tensors) | `5.278e-07` | `< 3.0e-11` | `< 1e-5` | **PASSED** |

### 2. RLVR Post-Training on `StackProgramEnv` (24 Held-Out Tasks × 5 Unseen Test Inputs, 3 Seeds)

| Method | Held-Out Solve Rate (%) | Mean Length (Tokens) | Mean `NOP`s | Trainable Params | AdamW Memory (KB) | Mean Runtime (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **SFT Baseline** | `29.2 ± 3.4` | `8.29 ± 0.26` | `2.99 ± 0.02` | `14,309` | `335.4` | — |
| **REINFORCE (EMA)** | `56.9 ± 2.0` | `8.19 ± 0.23` | `2.97 ± 0.20` | `14,309` | `335.4` | `1.85` |
| **PPO (Critic + GAE)** | `59.7 ± 3.9` | `7.51 ± 0.69` | `2.38 ± 0.66` | `28,290` | `663.0` | `4.20` |
| **GRPO (Critic-Free)** | `59.7 ± 5.2` | `7.61 ± 0.27` | `2.47 ± 0.29` | **`14,309` (−49.4%)** | **`335.4` (−49.4%)** | `2.65` |
| **GFPO (Length-Filtered)** | **`63.9 ± 5.2`** | **`5.31 ± 0.14` (−30.3%)** | **`0.00 ± 0.00`** | **`14,309` (−49.4%)** | **`335.4` (−49.4%)** | `2.59` |

![RLVR Training Curves](figures/fig1_rlvr_training_curves.png)

![GFPO Length Pareto and Critic-Free Memory Savings](figures/fig2_gfpo_length_pareto.png)

### 3. Cross-Environment Validation on `CountdownArithmeticEnv` (24 Unseen Puzzles, 3 Seeds)

| Method | Held-Out Solve Rate (%) | Mean Length (Tokens) | Mean `NOP`s | Length vs. GRPO |
| :--- | :---: | :---: | :---: | :---: |
| **SFT Baseline** | `20.8 ± 9.0` | `8.72 ± 0.26` | `2.83 ± 0.16` | — |
| **GRPO (Critic-Free)** | `34.7 ± 2.0` | `8.12 ± 0.14` | `2.18 ± 0.16` | baseline |
| **GFPO (Length-Filtered)** | **`37.5 ± 3.4`** | **`6.00 ± 0.00`** | **`0.00 ± 0.00`** | **−26.1% (exact optimal RPN)** |

### 4. Test-Time Compute Scaling Laws (40 Held-Out + Deep Tier-3 Tasks, 3 Seeds)

| TTC Strategy | $N = 1$ | $N = 2$ | $N = 4$ | $N = 8$ | $N = 16$ | $N = 32$ | Lift vs. Greedy ($N=32$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Greedy ($N=1$)** | `35.0%` | `35.0%` | `35.0%` | `35.0%` | `35.0%` | `35.0%` | `+0.0 pts` |
| **Majority Vote** | `35.0%` | `35.8%` | `36.7%` | `36.7%` | `36.7%` | `35.8%` | `+0.8 pts` |
| **Verifier Best-of-N** | `35.0%` | `36.7%` | `39.2%` | `42.5%` | `45.0%` | `48.3%` | **`+13.3 pts`** |
| **PRM-Guided UCB-MCTS** | `35.0%` | `35.8%` | `41.7%` | `41.7%` | `49.2%` | `50.0%` | **`+15.0 pts`** |
| **PRM-Guided Beam Search** | `35.0%` | `40.0%` | `50.0%` | `67.5%` | `70.0%` | **`85.0%`** | **`+50.0 pts`** |

![Test-Time Compute Scaling Laws](figures/fig3_ttc_scaling.png)

> **Key Takeaway**: Consistent with Snell et al. (2024), step-level process-guided search (**PRM-Beam** and **UCB-MCTS**) extracts dramatically larger gains on hard multi-step synthesis tasks than unguided parallel sampling (**Majority Vote** / **Best-of-N**) under matched compute budgets, because dead-end stack states are pruned early before wasting full trajectories.

---

## Repository Structure

```text
rlvr-grpo-reasoner/
├── .github/workflows/ci.yml        # GitHub Actions CI (gradcheck + full test suite)
├── CITATION.cff                    # Machine-readable academic citation metadata
├── pyproject.toml                  # PEP 621 package metadata & `rlvr` CLI entry point
├── LICENSE                         # MIT License (Copyright (c) 2026 Jiarui Liu)
├── README.md                       # Paper-companion documentation & empirical tables
├── assets/
│   └── hero.svg                    # Repository header visual
├── rlvr/
│   ├── __init__.py                 # Public package API
│   ├── __main__.py                 # `python -m rlvr` runner
│   ├── envs.py                     # StackProgramEnv, CountdownArithmeticEnv, LogicCircuitEnv + PRM oracles
│   ├── policy.py                   # Pure-NumPy AutoregressivePolicy, ValueCritic, AdamW, Schulman KL, gradcheck
│   ├── algorithms.py               # REINFORCE, PPO (Critic+GAE), GRPO, GFPO & weak-SFT warm-start
│   ├── ttc.py                      # Greedy, Majority Vote, Verifier Best-of-N, PRM-Beam, UCB-MCTS
│   ├── experiments.py              # Multi-seed reproducible benchmark harness -> results/experiment_summary.json
│   ├── plotting.py                 # Publication-grade 300-DPI Matplotlib figure generator
│   └── cli.py                      # Argparse CLI (`gradcheck`, `train`, `bench`)
├── tests/
│   └── test_rlvr.py                # 32 rigorous unittest / pytest-compatible unit & integration tests
├── results/
│   └── experiment_summary.json     # Full multi-seed numerical metrics & learning curves
└── figures/
    ├── fig1_rlvr_training_curves.png
    ├── fig2_gfpo_length_pareto.png
    └── fig3_ttc_scaling.png
```

---

## Quickstart & Reproduction

### Installation

```bash
pip install -e .
```
*(Requires only Python 3.10+, `numpy`, `scipy`, and `matplotlib`.)*

### Reproducible Commands

```bash
# 1. Verify exact analytical backpropagation against central finite differences (< 1e-5)
python -m rlvr gradcheck

# 2. Train a single RLVR algorithm on any of the 3 verifiable environments
python -m rlvr train --algo grpo --env stack --steps 120 --seed 42
python -m rlvr train --algo gfpo --env countdown --steps 100 --seed 42
python -m rlvr train --algo ppo --env logic --steps 80 --seed 42

# 3. Reproduce the full multi-seed benchmark, JSON summary, and all 3 300-DPI figures
python -m rlvr bench --plots

# 4. Run all 32 automated tests (unittest or pytest)
python -m unittest discover -s tests -v
```

---

## References

1. **DeepSeekMath (GRPO)**: Z. Shao, P. Wang, Q. Zhu, R. Xu, J. Song, X. Bi, H. Zhang, M. Zhang, Y. K. Li, Y. Wu, and D. Guo, *"DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models,"* arXiv:2402.03300, 2024.
2. **DeepSeek-R1 (RLVR)**: DeepSeek-AI, *"DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning,"* arXiv:2501.12948, 2025.
3. **GFPO (Length-Efficient Group Filtering)**: V. Shrivastava, A. Awadallah, V. Balachandran, S. Garg, H. Behl, and D. Papailiopoulos, *"Sample More to Think Less: Group Filtered Policy Optimization for Concise Reasoning,"* Microsoft Research, arXiv:2508.09726, 2025.
4. **Test-Time Compute Scaling**: C. Snell, J. Lee, K. Xu, and A. Kumar, *"Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters,"* arXiv:2408.03314, 2024.

---

## Citation & License

Machine-readable citation metadata is provided in [`CITATION.cff`](CITATION.cff).

- **Author**: Jiarui Liu (`JoyceLeo326`, Research Assistant @ Peking University) — `jrleo326@gmail.com`
- **License**: Released under the [MIT License](LICENSE).
