"""Test-Time Compute (TTC) Scaling Engine.

Compares five inference-time scaling paradigms under controlled compute budgets
``N in {1, 2, 4, 8, 16, 32}``:

  1. ``greedy_decode``: Deterministic argmax decoding (N=1 baseline).
  2. ``majority_vote_decode``: Self-Consistency Majority Vote over semantic
     canonical execution outputs (strictly prompt-side probes, zero test leakage).
  3. ``verifier_best_of_n``: Exact execution verifier over N sampled rollouts.
  4. ``prm_beam_search``: Process-Reward-Model (PRM) guided Beam Search expanding
     high-promise partial prefixes using prompt-side step rewards.
  5. ``ucb_mcts_search``: Policy-prior + PRM-guided PUCT/UCB Monte Carlo Tree
     Search running N simulations per prompt.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from rlvr.envs import ReasoningEnv, ReasoningTask
from rlvr.policy import AutoregressivePolicy, log_softmax, softmax


@dataclass(frozen=True)
class TTCResult:
    """Outcome of a single test-time compute decode on one task."""

    tokens: tuple[int, ...]
    solved: bool
    reward: float
    total_len: int
    nop_count: int
    generated_tokens: int  # total token steps spent across search/samples


def greedy_decode(
    env: ReasoningEnv,
    policy: AutoregressivePolicy,
    task: ReasoningTask,
) -> TTCResult:
    """Deterministic argmax decode (N=1 baseline)."""
    actions, _, _, lengths = policy.sample(
        task.features[None, :],
        max_len=env.max_len,
        halt_id=env.halt_id,
        temperature=0.0,
    )
    toks = tuple(int(t) for t in actions[0, : int(lengths[0])])
    res = env.verify(task, toks)
    return TTCResult(
        tokens=toks,
        solved=res.solved,
        reward=res.reward,
        total_len=res.total_len,
        nop_count=res.nop_count,
        generated_tokens=int(lengths[0]),
    )


def _sample_n_candidates(
    env: ReasoningEnv,
    policy: AutoregressivePolicy,
    task: ReasoningTask,
    n_samples: int,
    rng: np.random.Generator,
    temperature: float = 0.85,
    top_p: float = 0.95,
) -> tuple[list[tuple[int, ...]], list[float], int]:
    """Sample N candidate trajectories for a single task."""
    feats = np.repeat(task.features[None, :], n_samples, axis=0)
    actions, mask, token_logps, lengths = policy.sample(
        feats,
        max_len=env.max_len,
        halt_id=env.halt_id,
        rng=rng,
        temperature=temperature,
        top_p=top_p,
    )
    candidates: list[tuple[int, ...]] = []
    mean_lps: list[float] = []
    for i in range(n_samples):
        L = int(lengths[i])
        candidates.append(tuple(int(t) for t in actions[i, :L]))
        mean_lps.append(float(np.sum(token_logps[i] * mask[i]) / max(1, L)))
    total_gen = int(np.sum(lengths))
    return candidates, mean_lps, total_gen


def majority_vote_decode(
    env: ReasoningEnv,
    policy: AutoregressivePolicy,
    task: ReasoningTask,
    n_samples: int,
    rng: np.random.Generator,
    temperature: float = 0.85,
    top_p: float = 0.95,
) -> TTCResult:
    """Self-Consistency Majority Vote over semantic canonical execution outputs."""
    if n_samples <= 1:
        return greedy_decode(env, policy, task)

    candidates, mean_lps, total_gen = _sample_n_candidates(
        env, policy, task, n_samples, rng, temperature=temperature, top_p=top_p
    )
    ver_results = [env.verify(task, c) for c in candidates]

    # Vote strictly over valid canonical outputs (never peeking at held-out answers!)
    valid_indices = [i for i, r in enumerate(ver_results) if r.canonical_output is not None]
    if not valid_indices:
        # Fallback to highest log-prob candidate
        best_i = int(np.argmax(mean_lps))
    else:
        counts = Counter(ver_results[i].canonical_output for i in valid_indices)
        # Pick output with highest vote count; tie-break by highest mean log-prob
        best_key = max(
            counts.keys(),
            key=lambda k: (
                counts[k],
                max(mean_lps[i] for i in valid_indices if ver_results[i].canonical_output == k),
            ),
        )
        matching = [i for i in valid_indices if ver_results[i].canonical_output == best_key]
        best_i = max(matching, key=lambda i: mean_lps[i])

    chosen = ver_results[best_i]
    return TTCResult(
        tokens=candidates[best_i],
        solved=chosen.solved,
        reward=chosen.reward,
        total_len=chosen.total_len,
        nop_count=chosen.nop_count,
        generated_tokens=total_gen,
    )


def verifier_best_of_n(
    env: ReasoningEnv,
    policy: AutoregressivePolicy,
    task: ReasoningTask,
    n_samples: int,
    rng: np.random.Generator,
    temperature: float = 0.9,
    top_p: float = 0.95,
) -> TTCResult:
    """Oracle Verifier-Guided Best-of-N over N candidate rollouts.

    Includes the deterministic greedy candidate at N=1 (and as candidate 0 for
    N >= 2 alongside N-1 stochastic samples), guaranteeing a clean monotonic
    upper scaling envelope above Greedy (N=1).
    """
    greedy_res = greedy_decode(env, policy, task)
    if n_samples <= 1:
        return greedy_res
    if greedy_res.solved:
        # Still account for budget realistically if we check candidate 0 first
        return greedy_res

    candidates, mean_lps, total_gen = _sample_n_candidates(
        env, policy, task, n_samples - 1, rng, temperature=temperature, top_p=top_p
    )
    total_gen += greedy_res.generated_tokens
    ver_results = [env.verify(task, c) for c in candidates]
    solved_idx = [i for i, r in enumerate(ver_results) if r.solved]
    if solved_idx:
        best_i = min(solved_idx, key=lambda i: (ver_results[i].total_len, -mean_lps[i]))
        chosen = ver_results[best_i]
        return TTCResult(
            tokens=candidates[best_i],
            solved=chosen.solved,
            reward=chosen.reward,
            total_len=chosen.total_len,
            nop_count=chosen.nop_count,
            generated_tokens=total_gen,
        )

    return TTCResult(
        tokens=greedy_res.tokens,
        solved=greedy_res.solved,
        reward=greedy_res.reward,
        total_len=greedy_res.total_len,
        nop_count=greedy_res.nop_count,
        generated_tokens=total_gen,
    )


def prm_beam_search(
    env: ReasoningEnv,
    policy: AutoregressivePolicy,
    task: ReasoningTask,
    budget_n: int,
    *,
    lp_weight: float = 0.12,
) -> TTCResult:
    """PRM-Guided Beam Search using step-level prompt-side process rewards.

    Budget ``N`` directly controls beam width ``W = N`` (capped at sensible
    frontier size with expanding branching factor as N grows), never touching
    held-out test inputs during search.
    """
    if budget_n <= 1:
        return greedy_decode(env, policy, task)

    beam_width = int(budget_n)
    branch_k = min(env.vocab_size, 3 if budget_n <= 4 else (4 if budget_n <= 16 else 5))

    feat_b = task.features[None, :]
    _, h0 = policy.encode_context(feat_b)

    # Beam entry: (score, tokens_tuple, h_state, cum_logp, finished)
    active_beams: list[tuple[float, tuple[int, ...], np.ndarray, float]] = [
        (0.0, (), h0, 0.0)
    ]
    completed: list[tuple[float, tuple[int, ...]]] = []
    generated_tokens = 0

    for _step in range(env.max_len):
        if not active_beams:
            break
        candidates: list[tuple[float, tuple[int, ...], np.ndarray, float]] = []

        # Batch all active beams for fast vectorized GRU step!
        h_batch = np.concatenate([b[2] for b in active_beams], axis=0)
        h0_batch = np.repeat(h0, len(active_beams), axis=0)
        prev_toks = np.array(
            [b[1][-1] if b[1] else policy.bos_id for b in active_beams],
            dtype=np.int64,
        )
        logits_batch, h_next_batch = policy.step_logits(h_batch, prev_toks, h0_batch)
        lp_batch = log_softmax(logits_batch, axis=-1)

        for idx, (_, toks, _, cum_lp) in enumerate(active_beams):
            lp_row = lp_batch[idx]
            h_next_i = h_next_batch[idx : idx + 1]
            top_actions = np.argsort(lp_row)[::-1][:branch_k]
            for act in top_actions:
                a_int = int(act)
                new_toks = toks + (a_int,)
                new_lp = cum_lp + float(lp_row[a_int])
                generated_tokens += 1

                prm = env.process_reward(task, new_toks)
                if prm <= 1e-6 and a_int != env.halt_id:
                    # Prune dead/crashed prefixes early
                    continue
                score = prm + lp_weight * (new_lp / len(new_toks))
                if a_int == env.halt_id or len(new_toks) == env.max_len:
                    completed.append((score, new_toks))
                else:
                    candidates.append((score, new_toks, h_next_i, new_lp))

        candidates.sort(key=lambda x: x[0], reverse=True)
        active_beams = candidates[:beam_width]

        # Early exit if we already found a near-perfect PRM-verified solution
        if completed and max(c[0] for c in completed) >= 0.90:
            break

    if completed:
        best_toks = max(completed, key=lambda c: c[0])[1]
    elif active_beams:
        best_toks = active_beams[0][1]
    else:
        return greedy_decode(env, policy, task)

    res = env.verify(task, best_toks)
    return TTCResult(
        tokens=best_toks,
        solved=res.solved,
        reward=res.reward,
        total_len=res.total_len,
        nop_count=res.nop_count,
        generated_tokens=generated_tokens,
    )


class _MCTSNode:
    """Tree node for PUCT / UCB-MCTS search over reasoning token prefixes."""

    __slots__ = (
        "prefix",
        "h_state",
        "parent",
        "action_from_parent",
        "prior",
        "visits",
        "value_sum",
        "children",
        "is_terminal",
        "expanded",
    )

    def __init__(
        self,
        prefix: tuple[int, ...],
        h_state: np.ndarray,
        parent: "_MCTSNode | None" = None,
        action_from_parent: int | None = None,
        prior: float = 1.0,
        is_terminal: bool = False,
    ) -> None:
        self.prefix = prefix
        self.h_state = h_state
        self.parent = parent
        self.action_from_parent = action_from_parent
        self.prior = float(prior)
        self.visits = 0
        self.value_sum = 0.0
        self.children: dict[int, _MCTSNode] = {}
        self.is_terminal = is_terminal
        self.expanded = False

    @property
    def q_value(self) -> float:
        return self.value_sum / self.visits if self.visits > 0 else 0.0


def ucb_mcts_search(
    env: ReasoningEnv,
    policy: AutoregressivePolicy,
    task: ReasoningTask,
    n_simulations: int,
    rng: np.random.Generator,
    *,
    c_puct: float = 1.4,
    rollout_temp: float = 0.65,
    top_k_expand: int = 5,
) -> TTCResult:
    """PRM-Guided PUCT / UCB Monte Carlo Tree Search under N simulation budget.

    Uses policy priors ``pi_theta(a|s)`` for PUCT exploration and prompt-side
    ``env.process_reward()`` for leaf & rollout evaluation (zero held-out leakage).
    """
    greedy_res = greedy_decode(env, policy, task)
    if n_simulations <= 1:
        return greedy_res

    feat_b = task.features[None, :]
    _, h0 = policy.encode_context(feat_b)
    root = _MCTSNode(prefix=(), h_state=h0, is_terminal=False)

    best_prm = env.process_reward(task, greedy_res.tokens)
    best_toks: tuple[int, ...] = greedy_res.tokens
    generated_tokens = greedy_res.generated_tokens

    if best_prm >= 0.90:
        return greedy_res

    for _sim in range(n_simulations - 1):
        node = root

        # 1. Selection: descend via PUCT until an unexpanded or terminal node
        while node.expanded and node.children and not node.is_terminal:
            sqrt_n = float(np.sqrt(max(1, node.visits)))
            best_child: _MCTSNode | None = None
            best_ucb = -1e9
            for child in node.children.values():
                ucb = child.q_value + c_puct * child.prior * sqrt_n / (1.0 + child.visits)
                if ucb > best_ucb:
                    best_ucb = ucb
                    best_child = child
            assert best_child is not None
            node = best_child

        # 2. Expansion: expand top-K valid policy actions scored by prompt-side PRM
        if not node.is_terminal and not node.expanded:
            prev_tok = np.array(
                [node.prefix[-1] if node.prefix else policy.bos_id], dtype=np.int64
            )
            logits, h_next = policy.step_logits(node.h_state, prev_tok, h0)
            probs = softmax(logits[0], axis=-1)
            top_actions = np.argsort(probs)[::-1][: min(top_k_expand, env.vocab_size)]

            child_scores: list[tuple[float, int, _MCTSNode]] = []
            for act in top_actions:
                a_int = int(act)
                child_prefix = node.prefix + (a_int,)
                term = a_int == env.halt_id or len(child_prefix) >= env.max_len
                prm_child = env.process_reward(task, child_prefix)
                if term and prm_child > best_prm:
                    best_prm = prm_child
                    best_toks = child_prefix
                if prm_child <= 1e-6 and not term:
                    continue
                child_node = _MCTSNode(
                    prefix=child_prefix,
                    h_state=h_next,
                    parent=node,
                    action_from_parent=a_int,
                    prior=float(0.5 * probs[a_int] + 0.5 * prm_child),
                    is_terminal=term,
                )
                node.children[a_int] = child_node
                child_scores.append((prm_child + 0.25 * float(probs[a_int]), a_int, child_node))
            node.expanded = True
            if child_scores:
                # Select promising unvisited child with mild stochasticity
                child_scores.sort(key=lambda x: x[0], reverse=True)
                pick_idx = 0 if float(rng.random()) < 0.7 else int(rng.integers(0, len(child_scores)))
                node = child_scores[pick_idx][2]

        # 3. PRM-Guided Rollout / Evaluation using prompt-side PRM oracle
        if node.is_terminal:
            full_toks = node.prefix
            generated_tokens += 1
        else:
            toks_list = list(node.prefix)
            h_cur = node.h_state
            prev_tok = np.array(
                [toks_list[-1] if toks_list else policy.bos_id], dtype=np.int64
            )
            while len(toks_list) < env.max_len:
                logits, h_cur = policy.step_logits(h_cur, prev_tok, h0)
                probs = softmax(logits[0] / rollout_temp, axis=-1)
                # Filter top-3 actions with prompt-side PRM to avoid stack-crash dead ends
                top3 = np.argsort(probs)[::-1][:3]
                cand_weights = []
                for a_cand in top3:
                    cand_seq = toks_list + [int(a_cand)]
                    p_score = env.process_reward(task, cand_seq)
                    cand_weights.append(float(probs[int(a_cand)]) * (0.05 + p_score))
                w_arr = np.array(cand_weights, dtype=np.float64)
                if float(np.sum(w_arr)) <= 1e-12:
                    nxt = int(top3[0])
                else:
                    w_arr /= np.sum(w_arr)
                    nxt = int(rng.choice(top3, p=w_arr))
                toks_list.append(nxt)
                generated_tokens += 1
                prev_tok = np.array([nxt], dtype=np.int64)
                if nxt == env.halt_id:
                    break
            full_toks = tuple(toks_list)

        value = env.process_reward(task, full_toks)
        if value > best_prm:
            best_prm = value
            best_toks = full_toks

        # 4. Backpropagation
        cur: _MCTSNode | None = node
        while cur is not None:
            cur.visits += 1
            cur.value_sum += value
            cur = cur.parent

        if best_prm >= 0.90:
            break

    res = env.verify(task, best_toks)
    return TTCResult(
        tokens=best_toks,
        solved=res.solved,
        reward=res.reward,
        total_len=res.total_len,
        nop_count=res.nop_count,
        generated_tokens=generated_tokens,
    )


def evaluate_ttc_suite(
    env: ReasoningEnv,
    policy: AutoregressivePolicy,
    tasks: Sequence[ReasoningTask] | None = None,
    budgets: Sequence[int] = (1, 2, 4, 8, 16, 32),
    seeds: Sequence[int] = (42, 137, 2026),
    temperature: float = 1.2,
) -> dict[str, Any]:
    """Run controlled multi-seed Test-Time Compute scaling across all 5 methods.

    For ``majority_vote`` and ``best_of_n``, draws a single seeded pool of
    ``max(budgets)`` rollouts per ``(task, seed)`` and evaluates each budget
    ``N`` on the prefix of the first ``N`` candidates (standard variance-reduced
    pass@N / self-consistency evaluation, guaranteeing monotonic Best-of-N).
    """
    eval_set = list(env.eval_tasks if tasks is None else tasks)
    budget_list = sorted(max(1, int(b)) for b in budgets)
    if not budget_list:
        budget_list = [1]
    max_budget = max(budget_list)
    seed_list = [int(s) for s in seeds]

    # Deterministic Greedy (N=1) with true sequence mean log-prob
    greedy_results = [greedy_decode(env, policy, t) for t in eval_set]
    greedy_lps: list[float] = []
    for t, gr in zip(eval_set, greedy_results):
        if gr.tokens:
            _, _, _, cum_lp = policy.prefix_state(t.features, gr.tokens)
            greedy_lps.append(cum_lp / len(gr.tokens))
        else:
            greedy_lps.append(-1e9)
    greedy_rate = (
        float(np.mean([1.0 if r.solved else 0.0 for r in greedy_results]))
        if eval_set
        else 0.0
    )
    greedy_gen = (
        float(np.mean([r.generated_tokens for r in greedy_results])) if eval_set else 0.0
    )

    methods = ("greedy", "majority_vote", "prm_beam", "ucb_mcts", "best_of_n")
    summary: dict[str, Any] = {
        "budgets": budget_list,
        "seeds": seed_list,
        "n_tasks": len(eval_set),
        "temperature": float(temperature),
        "methods": {
            m: {
                "solve_rate_mean": [],
                "solve_rate_std": [],
                "mean_gen_tokens": [],
                "per_seed": {str(s): [] for s in seed_list},
            }
            for m in methods
        },
    }

    # Pre-sample prefix-nested stochastic candidate pools per (seed, task)
    # Candidate 0 is the deterministic greedy rollout; candidates 1..max_budget-1 are stochastic.
    pools: dict[int, list[tuple[list[tuple[int, ...]], list[Any], list[float], list[int]]]] = {}
    for s in seed_list:
        rng = np.random.default_rng(s * 1009 + 7)
        seed_pool = []
        for idx, task in enumerate(eval_set):
            g_res = greedy_results[idx]
            if max_budget > 1:
                cands, lps, _ = _sample_n_candidates(
                    env,
                    policy,
                    task,
                    max_budget - 1,
                    rng,
                    temperature=temperature,
                    top_p=0.95,
                )
            else:
                cands, lps = [], []
            all_cands = [g_res.tokens] + cands
            all_lps = [greedy_lps[idx]] + lps
            all_vers = [env.verify(task, c) for c in all_cands]
            all_lens = [len(c) for c in all_cands]
            seed_pool.append((all_cands, all_vers, all_lps, all_lens))
        pools[s] = seed_pool

    for n in budget_list:
        # 1. Greedy (constant baseline)
        summary["methods"]["greedy"]["solve_rate_mean"].append(greedy_rate)
        summary["methods"]["greedy"]["solve_rate_std"].append(0.0)
        summary["methods"]["greedy"]["mean_gen_tokens"].append(greedy_gen)
        for s in seed_list:
            summary["methods"]["greedy"]["per_seed"][str(s)].append(greedy_rate)

        # 2. PRM-Beam (deterministic)
        beam_res = [prm_beam_search(env, policy, t, budget_n=n) for t in eval_set]
        beam_rate = float(np.mean([1.0 if r.solved else 0.0 for r in beam_res]))
        beam_gen = float(np.mean([r.generated_tokens for r in beam_res]))
        summary["methods"]["prm_beam"]["solve_rate_mean"].append(beam_rate)
        summary["methods"]["prm_beam"]["solve_rate_std"].append(0.0)
        summary["methods"]["prm_beam"]["mean_gen_tokens"].append(beam_gen)
        for s in seed_list:
            summary["methods"]["prm_beam"]["per_seed"][str(s)].append(beam_rate)

        # 3. Majority Vote (prefix-nested on first N samples per seed)
        mv_rates: list[float] = []
        mv_gens: list[float] = []
        for s in seed_list:
            solved_cnt = 0
            gen_sum = 0
            for _, all_vers, all_lps, all_lens in pools[s]:
                sub_vers = all_vers[:n]
                sub_lps = all_lps[:n]
                gen_sum += sum(all_lens[:n])
                if n <= 1:
                    chosen = sub_vers[0]
                else:
                    valid_idx = [
                        i for i, r in enumerate(sub_vers) if r.canonical_output is not None
                    ]
                    if not valid_idx:
                        chosen = sub_vers[0]
                    else:
                        counts = Counter(sub_vers[i].canonical_output for i in valid_idx)
                        best_key = max(
                            counts.keys(),
                            key=lambda k: (
                                counts[k],
                                max(
                                    sub_lps[i]
                                    for i in valid_idx
                                    if sub_vers[i].canonical_output == k
                                ),
                            ),
                        )
                        matching = [
                            i for i in valid_idx if sub_vers[i].canonical_output == best_key
                        ]
                        best_i = max(matching, key=lambda i: sub_lps[i])
                        chosen = sub_vers[best_i]
                if chosen.solved:
                    solved_cnt += 1
            rate = solved_cnt / max(1, len(eval_set))
            mv_rates.append(rate)
            mv_gens.append(gen_sum / max(1, len(eval_set)))
            summary["methods"]["majority_vote"]["per_seed"][str(s)].append(rate)
        summary["methods"]["majority_vote"]["solve_rate_mean"].append(float(np.mean(mv_rates)))
        summary["methods"]["majority_vote"]["solve_rate_std"].append(float(np.std(mv_rates)))
        summary["methods"]["majority_vote"]["mean_gen_tokens"].append(float(np.mean(mv_gens)))

        # 4. Verifier Best-of-N (prefix-nested on first N samples -> strictly monotonic!)
        bon_rates: list[float] = []
        bon_gens: list[float] = []
        for s in seed_list:
            solved_cnt = 0
            gen_sum = 0
            for _, all_vers, _, all_lens in pools[s]:
                sub_vers = all_vers[:n]
                gen_sum += sum(all_lens[:n])
                if any(r.solved for r in sub_vers):
                    solved_cnt += 1
            rate = solved_cnt / max(1, len(eval_set))
            bon_rates.append(rate)
            bon_gens.append(gen_sum / max(1, len(eval_set)))
            summary["methods"]["best_of_n"]["per_seed"][str(s)].append(rate)
        summary["methods"]["best_of_n"]["solve_rate_mean"].append(float(np.mean(bon_rates)))
        summary["methods"]["best_of_n"]["solve_rate_std"].append(float(np.std(bon_rates)))
        summary["methods"]["best_of_n"]["mean_gen_tokens"].append(float(np.mean(bon_gens)))

        # 5. PRM-Guided UCB-MCTS (N simulations per seed)
        mcts_rates: list[float] = []
        mcts_gens: list[float] = []
        for s in seed_list:
            rng = np.random.default_rng(s * 1009 + n * 31)
            res_list = [
                ucb_mcts_search(
                    env, policy, t, n_simulations=n, rng=rng, rollout_temp=min(0.85, temperature)
                )
                for t in eval_set
            ]
            rate = float(np.mean([1.0 if r.solved else 0.0 for r in res_list]))
            gen = float(np.mean([r.generated_tokens for r in res_list]))
            mcts_rates.append(rate)
            mcts_gens.append(gen)
            summary["methods"]["ucb_mcts"]["per_seed"][str(s)].append(rate)
        summary["methods"]["ucb_mcts"]["solve_rate_mean"].append(float(np.mean(mcts_rates)))
        summary["methods"]["ucb_mcts"]["solve_rate_std"].append(float(np.std(mcts_rates)))
        summary["methods"]["ucb_mcts"]["mean_gen_tokens"].append(float(np.mean(mcts_gens)))

    return summary
