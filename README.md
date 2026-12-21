<p align="center">
  <img src="./assets/hero.svg" alt="RLVR GRPO and Test-Time Compute Reasoner" width="100%" />
</p>

# `rlvr-grpo-reasoner` v2.0

[![CI](https://github.com/JoyceLeo326/rlvr-grpo-reasoner/actions/workflows/ci.yml/badge.svg)](https://github.com/JoyceLeo326/rlvr-grpo-reasoner/actions/workflows/ci.yml)
[![Live Interactive Lab](https://img.shields.io/badge/Live%20Lab-GitHub%20Pages-10B981.svg)](https://joyceleo326.github.io/rlvr-grpo-reasoner/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB.svg)](https://www.python.org/downloads/)
[![Pure NumPy](https://img.shields.io/badge/autodiff-Pure%20NumPy%20Analytical%20Backprop-013243.svg)](rlvr/policy.py)
[![GradCheck](https://img.shields.io/badge/gradcheck-%3C%201e--7%20verified-009E73.svg)](rlvr/policy.py)
[![Tests](https://img.shields.io/badge/tests-43%20passed-009E73.svg)](tests/test_rlvr.py)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**A standalone, from-scratch NumPy research framework & live interactive browser lab systematically reproducing and benchmarking 6 frontier 2025–2026 RLVR reasoning algorithms — REINFORCE, PPO, GRPO, Dr. GRPO, DAPO, and GFPO — alongside Test-Time Compute Scaling (Majority Vote, Verifier Best-of-N, PRM-Beam, and UCB-MCTS).**

> **🚀 Live Interactive Browser Lab (Zero CDN)**: [**https://joyceleo326.github.io/rlvr-grpo-reasoner/**](https://joyceleo326.github.io/rlvr-grpo-reasoner/) — Explore interactive 6-algorithm training & policy-entropy curves, slide Test-Time Compute budgets ($`N = 1 \dots 32`$), and step opcode-by-opcode through real Stack-Machine VM & PRM-Beam reasoning traces right in your browser.

> **中文简介**：`rlvr-grpo-reasoner v2.0` 是一个完全基于纯 Python / NumPy / SciPy / Matplotlib 实现（零 PyTorch/CUDA 依赖、手工解析反向传播并通过中心有限差分梯度检验 `< 1e-7`）的推理大模型后训练与测试时计算缩放研究框架，并附带零 CDN 交互式浏览器实验台。项目在三个完全确定性、可程序验证的推理环境（栈机程序合成、Countdown 逆波兰算术、布尔逻辑电路真值表合成）上，头对头系统复现并对比了 **REINFORCE、PPO（Value Critic + GAE）、GRPO（DeepSeekMath/R1）、Dr. GRPO（去长度与难度偏差）、DAPO（非对称 Clip-Higher + 动态采样）与 GFPO（组过滤长度效率优化）** 六大算法，并评测了 $`N \in \{1, 2, 4, 8, 16, 32\}`$ 预算下的 5 类测试时计算缩放策略。3 种子实测表明：**DAPO** 通过 **99.1%** 有效非零梯度组利用率实现最高留出准确率（**72.2%**，相对 SFT 提升 **+43.0 pts**）；**Dr. GRPO** 保持最高策略香农熵（**0.607 nats**，保留 78.6% 初始熵）；**GFPO** 在实现 **63.9%** 留出解题率的同时将平均推理长度压缩 **30.3%** 并实现 **100% 冗余 `NOP` 消除**；无 Critic 族算法统一节省 **49.4%** 参数与优化器显存；测试时 **PRM-Guided Beam Search** 在 $`N=32`$ 下将困难合成解题率从 **35.0%** 跃升至 **85.0%**（**+50.0 pts**）。

---

## Key Research Highlights (v2.0)

1. **Zero-Black-Box Pure-NumPy Autoregressive Neural Policy & Critic**:
   - Vectorized **Context-Conditioned GRU Autoregressive Policy** (`AutoregressivePolicy`) and matching per-step **GRU Value Critic** (`ValueCritic`) with exact analytical backpropagation and decoupled **AdamW** + cosine learning-rate decay + global L2 gradient clipping.
   - Analytical gradients verified against central finite differences across all 16 policy tensors and 16 critic tensors: policy max relative error **`6.810e-08`** (`max_abs_err = 1.553e-11`), critic max relative error **`5.278e-07`** (threshold `< 1e-5`).
2. **6 Frontier RLVR Algorithms Head-to-Head Under Identical Compute & Telemetry**:
   - **`REINFORCETrainer`**: EMA scalar baseline policy gradient.
   - **`PPOTrainer`**: Actor-Critic with learned per-step GRU Value Critic, GAE, and symmetric PPO-Clip surrogate.
   - **`GRPOTrainer`**: Critic-free Group Relative Policy Optimization with exact group-normalized advantages and unbiased Schulman $`k_3`$ KL penalty.
   - **`DrGRPOTrainer`** (*Understanding R1-Zero-Like Training*, 2025): Removes both the $`1 / \lvert o_i \rvert`$ response-length normalization bias (fixed $`B \cdot L_{\max}`$ denominator) and the $`1 / \sigma_G`$ difficulty scaling bias (unnormalized centered advantage $`r_i - \mu_G`$), yielding the **strongest policy entropy retention (`0.607 nats`, 1.83× GRPO)**.
   - **`DAPOTrainer`** (*Decoupled Clip & Dynamic Sampling*, ByteDance Seed 2025): Combines **Asymmetric Clip-Higher** ($`\epsilon_{\text{low}} = 0.20, \epsilon_{\text{high}} = 0.28`$), **Dynamic Sampling** (filtering out zero-variance all-0/all-1 prompt groups to achieve **`99.1%`** effective gradient utilization vs. **`43.8%`** for GRPO), and token-level PG loss — achieving the **highest overall held-out solve rate (`72.2%`, +12.5 pts over GRPO)**.
   - **`GFPOTrainer`** (*Sample More to Think Less*, Microsoft Research 2025): Critic-free group-filtered reward-per-token efficiency optimization — achieving **`63.9%`** solve rate on `StackProgramEnv` (**#1 Pareto accuracy-length efficiency**, **−30.3%** tokens vs. GRPO, **`0.00` `NOP`s**) and **#1 accuracy (`37.5%`)** on `CountdownArithmeticEnv` at exact optimal 6-token RPN length.
3. **Three Deterministic, Programmatically Verifiable Reasoning Environments (Zero Mock Rewards)**:
   - **`StackProgramEnv`** (9 opcodes, black-box PBE probes, 5 strictly unseen `(x, y)` held-out test inputs, prompt-side step PRM oracle).
   - **`CountdownArithmeticEnv`** (3–4 operand single-use RPN stack evaluator over strictly unseen puzzles).
   - **`LogicCircuitEnv`** (10-token Boolean gate synthesis verified over full 8-row truth tables).
   - All three include an explicit semantic-preserving **`NOP` verbosity trap** and are verified end-to-end in the automated test suite.
4. **Live Interactive Browser Research Lab (`index.html`, `styles.css`, `app.js`)**:
   - **Tab 01**: 6-Algorithm RLVR Dynamics, Policy Entropy $`H(\pi_\theta)`$, and Mean Length explorer with ±1 SD bands and hover crosshair telemetry.
   - **Tab 02**: Interactive Test-Time Compute budget slider ($`N = 1, 2, 4, 8, 16, 32`$) + log₂-x scaling plot.
   - **Tab 03**: Opcode-by-opcode **Stack-Machine VM & Reasoning Trace Debugger** stepping through 6 real recorded held-out & Tier-3 traces (`SFT` vs. `GRPO` vs. `Dr. GRPO` vs. `DAPO` vs. `GFPO` vs. `PRM-Beam`) with live stack registers, `NOP` highlights, PRM gauge, and 5 held-out test verifications.

---

## System Architecture

```mermaid
flowchart LR
    P["Task Prompt x (PBE Probes / Operands / Truth Table)"] --> POL["Autoregressive GRU Policy pi_theta"]
    POL -->|"Sample G Rollouts"| VM["Deterministic Verifier VM (Stack / RPN / Logic)"]
    VM -->|"Binary Outcome r_i (0/1) + Length L_i + NOPs"| ADV["6-Algo Engine (REINFORCE / PPO / GRPO / Dr.GRPO / DAPO / GFPO)"]
    REF["Frozen Reference pi_ref"] -->|"Schulman k3 KL"| LOSS["Surrogate Loss (Symmetric / Clip-Higher / Fixed Const) + H(pi) Telemetry"]
    ADV --> LOSS
    LOSS -->|"Analytical Backprop + AdamW"| POL

    POL -->|"Test-Time Compute Budget N=1..32"| TTC["TTC Scaling Engine (Majority Vote / Best-of-N / PRM-Beam / UCB-MCTS)"]
    PRM["Prompt-Side Process Reward Oracle"] --> TTC
    TTC --> LAB["300-DPI Figures + Interactive Browser Lab (data/rlvr_lab_data.json)"]
```

---

## Mathematical Formulation

### 1. Critic-Free GRPO & Unbiased Schulman $`k_3`$ KL

For each prompt $`q`$, sample $`G`$ rollouts $`\{o_1, \dots, o_G\} \sim \pi_{\theta_{\text{old}}}(\cdot \mid q)`$ with deterministic verifiable rewards $`r_i \in \{0, 1\}`$. GRPO computes group-normalized advantages:

```math
\hat{A}_i^{\text{GRPO}} = \begin{cases} \dfrac{r_i - \mu_G}{\sigma_G + \epsilon}, & \sigma_G > 0, \\[6pt] 0, & \sigma_G = 0, \end{cases} \qquad \mu_G = \frac{1}{G}\sum_{j=1}^G r_j, \quad \sigma_G = \sqrt{\frac{1}{G}\sum_{j=1}^G (r_j - \mu_G)^2}.
```

Letting $`\rho_{i,t} = \dfrac{\pi_\theta(o_{i,t} \mid q, o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t} \mid q, o_{i,<t})}`$ and $`\Delta_{i,t} = \log\pi_{\text{ref}}(o_{i,t}) - \log\pi_\theta(o_{i,t})`$, the token-level clipped objective with the unbiased, strictly non-negative **Schulman $`k_3`$ KL estimator** is:

```math
\mathcal{J}_{\text{GRPO}}(\theta) = \frac{1}{\sum_{i=1}^{BG} \lvert o_i \rvert} \sum_{i=1}^{BG} \sum_{t=1}^{\lvert o_i \rvert} \left[ \min\!\left(\rho_{i,t}\hat{A}_i,\; \mathrm{clip}(\rho_{i,t}, 1-\epsilon, 1+\epsilon)\hat{A}_i\right) - \beta\,\hat{D}_{\mathrm{KL}}^{k_3}(\Delta_{i,t}) \right],
```

```math
\hat{D}_{\mathrm{KL}}^{k_3}(\Delta_{i,t}) = e^{\Delta_{i,t}} - \Delta_{i,t} - 1 \ge 0, \qquad \frac{\partial \hat{D}_{\mathrm{KL}}^{k_3}}{\partial \log \pi_\theta(o_{i,t})} = 1 - e^{\Delta_{i,t}}.
```

### 2. Dr. GRPO: Removing Length & Difficulty Normalization Biases

Dr. GRPO replaces the variable length denominator with a fixed constant $`B \cdot L_{\max}`$ and drops the $`1 / \sigma_G`$ difficulty scaling factor:

```math
\hat{A}_i^{\text{Dr.GRPO}} = r_i - \mu_G, \qquad \mathcal{J}_{\text{Dr.GRPO}}^{\text{PG}}(\theta) = \frac{1}{B G \cdot L_{\max}} \sum_{i=1}^{BG} \sum_{t=1}^{\lvert o_i \rvert} \min\!\left(\rho_{i,t}\hat{A}_i^{\text{Dr.GRPO}},\; \mathrm{clip}(\rho_{i,t}, 1-\epsilon, 1+\epsilon)\hat{A}_i^{\text{Dr.GRPO}}\right).
```

### 3. DAPO: Asymmetric Clip-Higher & Dynamic Sampling

DAPO decouples the upper and lower PPO clip bounds ($`\epsilon_{\text{low}} = 0.20 < \epsilon_{\text{high}} = 0.28`$) so low-probability exploratory tokens can increase more freely, while **Dynamic Sampling** discards degenerate groups with $`\sigma_G = 0`$ (all-0 or all-1 outcomes) so nearly 100% of gradient batches contain informative preference contrast:

```math
\mathcal{J}_{\text{DAPO}}^{\text{PG}}(\theta) = \frac{1}{\sum_{i \in \mathcal{S}_{\text{dyn}}} \lvert o_i \rvert} \sum_{i \in \mathcal{S}_{\text{dyn}}} \sum_{t=1}^{\lvert o_i \rvert} \min\!\left(\rho_{i,t}\hat{A}_i,\; \mathrm{clip}(\rho_{i,t}, 1-\epsilon_{\text{low}}, 1+\epsilon_{\text{high}})\hat{A}_i\right), \qquad \mathcal{S}_{\text{dyn}} = \left\{ g : 0 < \sum_{j=1}^G r_{g,j} < G \right\}.
```

### 4. GFPO: Group-Filtered Length-Efficiency Optimization

GFPO scores every verified positive rollout ($`r_i > 0`$) strictly by its reward-per-effective-token efficiency and filters out bloated positive outliers while preserving accuracy on hard prompts:

```math
e_i = \frac{r_i}{L_i + \eta \cdot n_i^{\mathrm{nop}}}, \qquad H(\pi_\theta) = -\frac{1}{\sum_i \lvert o_i \rvert} \sum_{i,t} \sum_{v=1}^{V} \pi_\theta(v \mid s_{i,t}) \log \pi_\theta(v \mid s_{i,t}).
```

---

## Empirical Results (v2.0)

All metrics below are copied verbatim from [`results/experiment_summary.json`](results/experiment_summary.json) generated by `python -m rlvr bench --plots` across 3 independent random seeds (`42, 137, 2026`; total CPU runtime `77.4s`, zero NaN/Inf).

### 1. Analytical Gradient Verification (`python -m rlvr gradcheck`)

| Network | Max Relative Error | Max Absolute Error | Threshold | Status |
| :--- | :---: | :---: | :---: | :---: |
| `AutoregressivePolicy` (16 tensors) | `6.810e-08` | `1.553e-11` | `< 1e-5` | **PASSED** |
| `ValueCritic` (16 tensors) | `5.278e-07` | `< 3.0e-11` | `< 1e-5` | **PASSED** |

### 2. 6-Algorithm RLVR Benchmark on `StackProgramEnv` (24 Held-Out Tasks × 5 Unseen Test Inputs, 3 Seeds)

| Method | Held-Out Solve Rate (%) | Mean Length (Tokens) | Mean `NOP`s | Entropy $`H(\pi_\theta)`$ (nats) | Eff. Non-Zero Groups (%) | Params (AdamW KB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **SFT Baseline** | `29.2 ± 3.4` | `8.29 ± 0.26` | `2.99 ± 0.02` | `0.772` | — | `14,309` (`335.4`) |
| **REINFORCE (EMA)** | `56.9 ± 2.0` | `8.19 ± 0.23` | `2.97 ± 0.20` | `0.458` | `47.3%` | `14,309` (`335.4`) |
| **PPO (Critic + GAE)** | `59.7 ± 3.9` | `7.51 ± 0.69` | `2.38 ± 0.66` | `0.312` | `45.9%` | `28,290` (`663.0`) |
| **GRPO (Critic-Free)** | `59.7 ± 5.2` | `7.61 ± 0.27` | `2.47 ± 0.29` | `0.331` | `43.8%` | **`14,309` (−49.4%)** |
| **Dr. GRPO (Unbiased)** | `61.1 ± 7.1` | `7.94 ± 0.34` | `2.71 ± 0.33` | **`0.607` (Highest)** | `46.4%` | **`14,309` (−49.4%)** |
| **DAPO (Clip-High + Dyn)** | **`72.2 ± 7.1`** | `6.76 ± 1.05` | `1.53 ± 1.15` | `0.220` | **`99.1%` (2.26× GRPO)** | **`14,309` (−49.4%)** |
| **GFPO (Length-Filtered)** | `63.9 ± 5.2` | **`5.31 ± 0.14` (−30.3%)** | **`0.00 ± 0.00`** | `0.272` | `47.7%` | **`14,309` (−49.4%)** |

![6-Algorithm RLVR Training Curves](figures/fig1_rlvr_training_curves.png)

![GFPO Length Pareto and Critic-Free Memory Savings](figures/fig2_gfpo_length_pareto.png)

![Policy Entropy Retention and Dynamic Sampling Diagnostics](figures/fig4_dapo_drgrpo_entropy.png)

### 3. Cross-Environment Validation on `CountdownArithmeticEnv` (24 Unseen Puzzles, 3 Seeds)

| Method | Held-Out Solve Rate (%) | Mean Length (Tokens) | Mean `NOP`s | Eff. Non-Zero Groups (%) |
| :--- | :---: | :---: | :---: | :---: |
| **SFT Baseline** | `20.8 ± 9.0` | `8.72 ± 0.26` | `2.83 ± 0.16` | — |
| **GRPO (Critic-Free)** | `34.7 ± 2.0` | `8.12 ± 0.14` | `2.18 ± 0.16` | `47.4%` |
| **Dr. GRPO (Unbiased)** | `20.8 ± 11.8` | `8.28 ± 0.25` | `2.31 ± 0.24` | `40.9%` |
| **DAPO (Clip-High + Dyn)** | `31.9 ± 13.7` | `7.57 ± 0.87` | `1.57 ± 0.88` | **`95.2%`** |
| **GFPO (Length-Filtered)** | **`37.5 ± 3.4`** | **`6.00 ± 0.00` (Optimal RPN)** | **`0.00 ± 0.00`** | `49.5%` |

### 4. Test-Time Compute Scaling Laws (40 Held-Out + Deep Tier-3 Tasks, 3 Seeds)

| TTC Strategy | $`N = 1`$ | $`N = 2`$ | $`N = 4`$ | $`N = 8`$ | $`N = 16`$ | $`N = 32`$ | Lift vs. Greedy ($`N=32`$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Greedy ($`N=1`$)** | `35.0%` | `35.0%` | `35.0%` | `35.0%` | `35.0%` | `35.0%` | `+0.0 pts` |
| **Majority Vote** | `35.0%` | `35.8%` | `36.7%` | `36.7%` | `36.7%` | `35.8%` | `+0.8 pts` |
| **Verifier Best-of-N** | `35.0%` | `36.7%` | `39.2%` | `42.5%` | `45.0%` | `48.3%` | **`+13.3 pts`** |
| **PRM-Guided UCB-MCTS** | `35.0%` | `35.8%` | `41.7%` | `41.7%` | `49.2%` | `50.0%` | **`+15.0 pts`** |
| **PRM-Guided Beam Search** | `35.0%` | `40.0%` | `50.0%` | `67.5%` | `70.0%` | **`85.0%`** | **`+50.0 pts`** |

![Test-Time Compute Scaling Laws](figures/fig3_ttc_scaling.png)

> **Key Takeaway**: Consistent with Snell et al. (2024), step-level process-guided search (**PRM-Beam** and **UCB-MCTS**) extracts dramatically larger gains on deep multi-step synthesis tasks than unguided parallel sampling (**Majority Vote** / **Best-of-N**) under matched compute budgets, pruning crashed stack states early before wasting full trajectories.

---

## Repository Structure

```text
rlvr-grpo-reasoner/
├── .github/workflows/ci.yml        # GitHub Actions CI (Node app.js check + gradcheck + 43 tests)
├── .nojekyll                       # Direct GitHub Pages static publishing
├── CITATION.cff                    # Machine-readable academic citation metadata
├── pyproject.toml                  # PEP 621 package metadata & `rlvr` CLI entry point
├── LICENSE                         # MIT License (Copyright (c) 2026 Jiarui Liu)
├── README.md                       # Paper-companion documentation & empirical tables
├── index.html                      # Live Interactive Browser RLVR & VM Trace Lab
├── styles.css                      # Obsidian dark-mode zero-CDN research UI styles
├── app.js                          # Zero-dependency SVG charts & Stack-Machine VM debugger
├── assets/
│   └── hero.svg                    # Repository header visual
├── data/
│   └── rlvr_lab_data.json          # Compact 6-algo curves, TTC data & 6 recorded VM traces
├── rlvr/
│   ├── __init__.py                 # Public package API (v2.0.0)
│   ├── __main__.py                 # `python -m rlvr` runner
│   ├── envs.py                     # StackProgramEnv, CountdownArithmeticEnv, LogicCircuitEnv + PRM oracles
│   ├── policy.py                   # Pure-NumPy AutoregressivePolicy, ValueCritic, AdamW, Schulman KL, gradcheck
│   ├── algorithms.py               # REINFORCE, PPO, GRPO, Dr. GRPO, DAPO, GFPO & weak-SFT warm-start
│   ├── ttc.py                      # Greedy, Majority Vote, Verifier Best-of-N, PRM-Beam, UCB-MCTS
│   ├── experiments.py              # 6-algo benchmark runner -> experiment_summary.json & rlvr_lab_data.json
│   ├── plotting.py                 # Publication-grade 300-DPI Matplotlib figure generator (fig1..fig4)
│   └── cli.py                      # Argparse CLI (`gradcheck`, `train`, `bench`)
├── tests/
│   └── test_rlvr.py                # 43 rigorous unittest / pytest-compatible unit & integration tests
├── results/
│   └── experiment_summary.json     # Full multi-seed numerical metrics & learning curves
└── figures/
    ├── fig1_rlvr_training_curves.png
    ├── fig2_gfpo_length_pareto.png
    ├── fig3_ttc_scaling.png
    └── fig4_dapo_drgrpo_entropy.png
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

# 2. Train any of the 6 RLVR algorithms on any of the 3 verifiable environments
python -m rlvr train --algo dapo --env stack --steps 120 --seed 42
python -m rlvr train --algo drgrpo --env stack --steps 120 --seed 42
python -m rlvr train --algo gfpo --env countdown --steps 100 --seed 42
python -m rlvr train --algo grpo --env logic --steps 80 --seed 42

# 3. Reproduce the full 6-algorithm benchmark, JSON lab payload, and all 4 300-DPI figures
python -m rlvr bench --plots

# 4. Run all 43 automated tests + browser lab JS syntax check
python -m unittest discover -s tests -v
node --check app.js

# 5. Launch the interactive browser lab locally
python -m http.server 8080
```

---

## References

1. **DeepSeekMath (GRPO)**: Z. Shao, P. Wang, Q. Zhu, R. Xu, J. Song, X. Bi, H. Zhang, M. Zhang, Y. K. Li, Y. Wu, and D. Guo, *"DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models,"* arXiv:2402.03300, 2024.
2. **DeepSeek-R1 (RLVR)**: DeepSeek-AI, *"DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning,"* arXiv:2501.12948, 2025.
3. **Dr. GRPO**: Z. Liu, C. Chen, W. Li, P. Qi, T. Pang, C. Du, W. S. Lee, and M. Lin, *"Understanding R1-Zero-Like Training: A Critical Perspective,"* arXiv:2503.20783, 2025.
4. **DAPO**: Q. Yu, Z. Zhang, R. Zhu, Y. Yuan, X. Zuo, Y. Yue, T. Fan, G. Liu, L. Liu, X. Liu, H. Lin, Z. Lin, B. Ma, G. Sheng, Y. Tong, C. Zhang, M. Zhang, W. Zhang, H. Zhu, J. Zhu, J. Chen, J. Chen, C. Wang, H. Yu, W. Dai, Y. Song, X. Wei, H. Zhou, J. Liu, W.-Y. Ma, Y.-Q. Zhang, L. Yan, M. Qiao, Y. Wu, and M. Wang, *"DAPO: An Open-Source LLM Reinforcement Learning System at Scale,"* ByteDance Seed, arXiv:2503.14476, 2025.
5. **GFPO**: V. Shrivastava, A. Awadallah, V. Balachandran, S. Garg, H. Behl, and D. Papailiopoulos, *"Sample More to Think Less: Group Filtered Policy Optimization for Concise Reasoning,"* Microsoft Research, arXiv:2508.09726, 2025.
6. **Test-Time Compute Scaling**: C. Snell, J. Lee, K. Xu, and A. Kumar, *"Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters,"* arXiv:2408.03314, 2024.

---

## Citation & License

Machine-readable citation metadata is provided in [`CITATION.cff`](CITATION.cff).

- **Author**: Jiarui Liu (`JoyceLeo326`, Research Assistant @ Peking University) — `jrleo326@gmail.com`
- **License**: Released under the [MIT License](LICENSE).
