"""Comprehensive automated unit & integration tests for rlvr-grpo-reasoner."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from rlvr.algorithms import (
    DAPOTrainer,
    DrGRPOTrainer,
    GFPOTrainer,
    GRPOTrainer,
    PPOTrainer,
    REINFORCETrainer,
    TrainConfig,
    compute_drgrpo_advantages,
    compute_gfpo_advantages,
    compute_grpo_advantages,
    evaluate_policy,
    ppo_clipped_surrogate_loss_and_dlogits,
    run_sft_warmstart,
)
from rlvr.envs import (
    CountdownArithmeticEnv,
    LogicCircuitEnv,
    StackProgramEnv,
    execute_countdown_rpn,
    execute_logic_circuit,
    execute_stack_program,
)
from rlvr.policy import (
    AdamW,
    AutoregressivePolicy,
    exact_categorical_kl,
    numerical_gradient_check,
    schulman_kl_estimator,
)
from rlvr.ttc import (
    evaluate_ttc_suite,
    greedy_decode,
    majority_vote_decode,
    prm_beam_search,
    ucb_mcts_search,
    verifier_best_of_n,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestReasoningEnvironments(unittest.TestCase):
    """Exact VM execution, verification, NOP trap, and PRM tests across all 3 envs."""

    def test_stack_env_all_references_pass_heldout_verification(self) -> None:
        env = StackProgramEnv()
        self.assertGreater(len(env.train_tasks), 20)
        self.assertGreater(len(env.eval_tasks), 15)
        for task in env.train_tasks + env.eval_tasks + env.hard_ttc_tasks:
            res = env.verify(task, task.reference_tokens)
            self.assertTrue(res.solved, f"Failed task {task.name}")
            self.assertEqual(res.reward, 1.0)
            self.assertEqual(res.nop_count, 0)
            self.assertIsNotNone(res.canonical_output)

    def test_stack_vm_underflow_and_malformed_programs_rejected(self) -> None:
        env = StackProgramEnv()
        task = env.eval_tasks[0]
        # Underflow: ADD on empty stack
        bad_underflow = env.encode(("ADD", "HALT"))
        self.assertFalse(env.verify(task, bad_underflow).solved)
        self.assertFalse(env.verify(task, bad_underflow).valid_syntax)
        # Missing HALT
        no_halt = env.encode(("PUSH_X", "PUSH_Y", "ADD"))
        self.assertFalse(env.verify(task, no_halt).solved)
        # Leftover stack items (len(stack) == 2 on HALT)
        extra_stack = env.encode(("PUSH_X", "PUSH_Y", "HALT"))
        self.assertFalse(env.verify(task, extra_stack).solved)
        # SWAP semantics check: PUSH_X(3), PUSH_Y(5), SWAP, SUB -> 5 - 3 = 2
        ok, val, _, _, _, _ = execute_stack_program(
            env.encode(("PUSH_X", "PUSH_Y", "SWAP", "SUB", "HALT")), 3.0, 5.0
        )
        self.assertTrue(ok)
        self.assertAlmostEqual(val, 2.0)

    def test_stack_nop_verbosity_trap_invariance(self) -> None:
        env = StackProgramEnv()
        task = env.eval_tasks[0]
        ref = task.reference_tokens
        padded = ref[:-1] + (env.nop_id, env.nop_id, env.nop_id, env.halt_id)
        res_clean = env.verify(task, ref)
        res_pad = env.verify(task, padded)
        self.assertTrue(res_clean.solved)
        self.assertTrue(res_pad.solved)
        self.assertEqual(res_pad.reward, 1.0)
        self.assertEqual(res_pad.nop_count, 3)
        self.assertEqual(res_pad.effective_len, res_clean.effective_len)
        self.assertEqual(res_pad.total_len, res_clean.total_len + 3)

    def test_countdown_env_exact_rpn_and_single_use_rule(self) -> None:
        env = CountdownArithmeticEnv()
        self.assertEqual(len(env.train_tasks), 48)
        self.assertEqual(len(env.eval_tasks), 24)
        for task in env.train_tasks + env.eval_tasks:
            res = env.verify(task, task.reference_tokens)
            self.assertTrue(res.solved)
            self.assertEqual(res.canonical_output, task.metadata["target"])

        # Authentic Countdown rule: reusing NUM_0 twice MUST be rejected
        dup_toks = env.encode(("NUM_0", "NUM_0", "ADD", "HALT"))
        ok, _, _, _, _, _, _ = execute_countdown_rpn(dup_toks, (3, 5, 7))
        self.assertFalse(ok)
        # Out-of-bounds operand NUM_3 when only 3 numbers exist MUST be rejected
        oob_toks = env.encode(("NUM_0", "NUM_3", "ADD", "HALT"))
        ok2, _, _, _, _, _, _ = execute_countdown_rpn(oob_toks, (3, 5, 7))
        self.assertFalse(ok2)

    def test_logic_circuit_env_truth_table_verification(self) -> None:
        env = LogicCircuitEnv()
        for task in env.train_tasks + env.eval_tasks:
            res = env.verify(task, task.reference_tokens)
            self.assertTrue(res.solved, f"Logic reference failed: {task.name}")
            self.assertEqual(res.canonical_output, task.metadata["target_mask"])

        # Verify De Morgan's Law: NOT(A AND B) == (NOT A) OR (NOT B)
        p1 = env.encode(("VAR_A", "VAR_B", "AND", "NOT", "HALT"))
        p2 = env.encode(("VAR_A", "NOT", "VAR_B", "NOT", "OR", "HALT"))
        ok1, m1, _, _, _, _ = execute_logic_circuit(p1)
        ok2, m2, _, _, _, _ = execute_logic_circuit(p2)
        self.assertTrue(ok1 and ok2)
        self.assertEqual(m1, m2)

    def test_process_reward_oracles_bounded_and_discriminative(self) -> None:
        for env in (StackProgramEnv(), CountdownArithmeticEnv(), LogicCircuitEnv()):
            task = env.eval_tasks[0]
            ref = task.reference_tokens
            # Complete correct program gets high PRM (>= 0.88)
            prm_good = env.process_reward(task, ref)
            self.assertGreaterEqual(prm_good, 0.88)
            self.assertLessEqual(prm_good, 1.0)
            # Partial prefix before HALT gets positive intermediate score
            prm_mid = env.process_reward(task, ref[:-1])
            self.assertGreater(prm_mid, 0.5)
            # Immediate underflow gets 0.0
            bad_op = env.encode(("ADD",)) if "ADD" in env.vocab else env.encode(("AND",))
            self.assertEqual(env.process_reward(task, bad_op), 0.0)

    def test_make_verbose_reference_preserves_semantics_all_envs(self) -> None:
        rng = np.random.default_rng(123)
        for env in (StackProgramEnv(), CountdownArithmeticEnv(), LogicCircuitEnv()):
            for task in env.eval_tasks[:6]:
                verbose_toks = env.make_verbose_reference(task.reference_tokens, rng, max_nops=3)
                res = env.verify(task, verbose_toks)
                self.assertTrue(res.solved, f"Verbose reference broke {env.name}:{task.name}")
                self.assertEqual(res.effective_len, env.verify(task, task.reference_tokens).effective_len)

    def test_countdown_and_logic_nop_invariance(self) -> None:
        for env in (CountdownArithmeticEnv(), LogicCircuitEnv()):
            task = env.eval_tasks[0]
            ref = task.reference_tokens
            padded = ref[:-1] + (env.nop_id, env.nop_id, env.halt_id)
            res = env.verify(task, padded)
            self.assertTrue(res.solved)
            self.assertEqual(res.nop_count, 2)
            self.assertEqual(res.total_len, len(ref) + 2)


class TestPolicyAndGradients(unittest.TestCase):
    """Pure-NumPy AutoregressivePolicy, ValueCritic, AdamW, and finite-diff gradcheck."""

    def test_finite_difference_numerical_gradient_check(self) -> None:
        res = numerical_gradient_check(seed=42)
        self.assertTrue(res["passed"], f"Gradcheck failed: {res}")
        self.assertLess(res["max_rel_err"], 1e-5)
        self.assertLess(res["critic_max_rel_err"], 1e-5)

    def test_policy_sampling_determinism_and_top_p(self) -> None:
        policy = AutoregressivePolicy(feature_dim=8, vocab_size=9, hidden_dim=16, embed_dim=8, seed=7)
        feats = np.random.default_rng(1).normal(size=(5, 8))
        a1, m1, lp1, l1 = policy.sample(feats, max_len=10, halt_id=8, temperature=0.0)
        a2, m2, lp2, l2 = policy.sample(feats, max_len=10, halt_id=8, temperature=0.0)
        np.testing.assert_array_equal(a1, a2)
        np.testing.assert_array_equal(m1, m2)
        np.testing.assert_allclose(lp1, lp2, atol=1e-12)
        np.testing.assert_array_equal(l1, l2)

        # Verify sample() token_logps match exact forward log_probs()
        fwd_lp, _, _ = policy.log_probs(feats, a1)
        np.testing.assert_allclose(lp1 * m1, fwd_lp * m1, atol=1e-10)

        # Nucleus top_p sampling works without NaN
        a_p, m_p, lp_p, _ = policy.sample(
            feats, max_len=10, halt_id=8, rng=np.random.default_rng(9), temperature=0.9, top_p=0.8
        )
        self.assertTrue(np.all(np.isfinite(lp_p)))
        self.assertEqual(a_p.shape, (5, 10))
        self.assertTrue(np.all(m_p[:, 0] == 1.0))

    def test_adamw_cosine_schedule_and_gradient_clipping(self) -> None:
        params = {"W": np.ones((4, 4), dtype=np.float64), "b": np.zeros(4, dtype=np.float64)}
        opt = AdamW(params, lr=1e-2, grad_clip=0.5, weight_decay=1e-2)
        self.assertAlmostEqual(opt.cosine_lr(0, 100, min_lr_ratio=0.1), 1e-2)
        self.assertAlmostEqual(opt.cosine_lr(99, 100, min_lr_ratio=0.1), 1e-3)
        big_grads = {"W": np.full((4, 4), 10.0), "b": np.full(4, 10.0)}
        pre_norm = opt.step(params, big_grads)
        self.assertGreater(pre_norm, 10.0)
        self.assertTrue(np.all(np.isfinite(params["W"])))

    def test_policy_clone_independence_and_memory_accounting(self) -> None:
        pol = AutoregressivePolicy(feature_dim=10, vocab_size=9, hidden_dim=16, embed_dim=8, seed=9)
        cloned = pol.clone()
        cloned.params["W_out"] += 1.0
        self.assertFalse(np.allclose(pol.params["W_out"], cloned.params["W_out"]))
        expected_params = sum(p.size for p in pol.params.values())
        self.assertEqual(pol.param_count(), expected_params)
        self.assertEqual(pol.memory_bytes(include_adamw=False), expected_params * 8)
        self.assertEqual(pol.memory_bytes(include_adamw=True), expected_params * 24)


class TestRLVRMathAndInvariants(unittest.TestCase):
    """Mathematical invariants for GRPO, GFPO, clipped surrogate, and KL estimators."""

    def test_grpo_group_advantage_normalization_invariants(self) -> None:
        rewards = np.array(
            [
                [1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],  # identical all-1
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # identical all-0
            ],
            dtype=np.float64,
        )
        adv = compute_grpo_advantages(rewards)
        self.assertTrue(np.all(np.isfinite(adv)))
        # Non-degenerate group: exact zero mean, unit std
        self.assertAlmostEqual(float(np.mean(adv[0])), 0.0, places=10)
        self.assertAlmostEqual(float(np.std(adv[0])), 1.0, places=6)
        # Degenerate identical-reward groups: exact zero advantage
        np.testing.assert_array_equal(adv[1], np.zeros(8))
        np.testing.assert_array_equal(adv[2], np.zeros(8))

    def test_kl_estimators_non_negative_and_zero_at_identity(self) -> None:
        rng = np.random.default_rng(12)
        logits_p = rng.normal(size=(6, 5, 9))
        logits_q = rng.normal(size=(6, 5, 9))

        kl_same = exact_categorical_kl(logits_p, logits_p)
        np.testing.assert_allclose(kl_same, 0.0, atol=1e-12)
        kl_diff = exact_categorical_kl(logits_p, logits_q)
        self.assertTrue(np.all(kl_diff >= 0.0))
        self.assertGreater(float(np.mean(kl_diff)), 0.05)

        logp = rng.uniform(-3.0, -0.1, size=(6, 5))
        logq = rng.uniform(-3.0, -0.1, size=(6, 5))
        k3_same, dk3_same = schulman_kl_estimator(logp, logp)
        np.testing.assert_allclose(k3_same, 0.0, atol=1e-12)
        np.testing.assert_allclose(dk3_same, 0.0, atol=1e-12)
        k3_diff, _ = schulman_kl_estimator(logp, logq)
        self.assertTrue(np.all(k3_diff >= 0.0))

    def test_clipped_surrogate_zeros_gradient_beyond_clip_bound(self) -> None:
        policy = AutoregressivePolicy(feature_dim=6, vocab_size=5, hidden_dim=8, embed_dim=4, seed=3)
        rng = np.random.default_rng(4)
        feats = rng.normal(size=(2, 6))
        actions = rng.integers(0, 5, size=(2, 4), dtype=np.int64)
        mask = np.ones((2, 4), dtype=np.float64)
        cur_lp, _, _ = policy.log_probs(feats, actions)

        # Force rho = exp(cur_lp - old_lp) = exp(1.0) = 2.718 >> 1 + 0.2 with A > 0
        old_lp = cur_lp - 1.0
        adv = np.ones((2, 4), dtype=np.float64)
        _, grads, stats = ppo_clipped_surrogate_loss_and_dlogits(
            policy,
            feats,
            actions,
            mask,
            old_lp,
            cur_lp,  # ref == cur -> KL grad == 0
            adv,
            clip_eps=0.2,
            kl_beta=0.0,
            entropy_coef=0.0,
            use_clipping=True,
        )
        self.assertAlmostEqual(stats["clip_frac"], 1.0)
        for g in grads.values():
            np.testing.assert_allclose(g, 0.0, atol=1e-12)

    def test_gfpo_strictly_prefers_concise_correct_over_nop_padded(self) -> None:
        # Mixed group: idx 0 concise correct (L=6, nop=0), idx 1 padded correct (L=9, nop=3), idx 2-3 wrong
        rewards = np.array([1.0, 1.0, 0.0, 0.0])
        lengths = np.array([6.0, 9.0, 4.0, 5.0])
        nops = np.array([0.0, 3.0, 0.0, 0.0])
        adv, keep = compute_gfpo_advantages(rewards, lengths, nops, keep_ratio=0.5)
        self.assertEqual(keep[0], 1.0)
        self.assertEqual(keep[1], 0.0)  # verbose positive filtered out!
        self.assertGreater(adv[0], adv[1])
        self.assertGreater(adv[0], 0.0)
        self.assertLess(adv[2], 0.0)  # short wrong trajectories STILL get negative advantage!

        # All-correct group: GFPO continues compressing NOPs where GRPO would stall at 0
        r_all = np.array([1.0, 1.0, 1.0, 1.0])
        l_all = np.array([5.0, 6.0, 8.0, 9.0])
        n_all = np.array([0.0, 1.0, 3.0, 4.0])
        adv_gfpo, _ = compute_gfpo_advantages(r_all, l_all, n_all)
        adv_grpo = compute_grpo_advantages(r_all)
        np.testing.assert_array_equal(adv_grpo, np.zeros(4))
        self.assertGreater(adv_gfpo[0], adv_gfpo[1])
        self.assertGreater(adv_gfpo[1], adv_gfpo[2])
        self.assertGreater(adv_gfpo[2], adv_gfpo[3])
        self.assertGreater(adv_gfpo[0], 0.0)
        self.assertLess(adv_gfpo[3], 0.0)

    def test_critic_free_memory_savings_vs_ppo(self) -> None:
        env = StackProgramEnv()
        pol = AutoregressivePolicy(env.feature_dim, env.vocab_size, hidden_dim=32, embed_dim=12, seed=0)
        ppo = PPOTrainer(env, pol, config=TrainConfig(steps=2, seed=0))
        grpo = GRPOTrainer(env, pol, config=TrainConfig(steps=2, seed=0))
        gfpo = GFPOTrainer(env, pol, config=TrainConfig(steps=2, seed=0))
        m_ppo = ppo.memory_summary()
        m_grpo = grpo.memory_summary()
        m_gfpo = gfpo.memory_summary()
        self.assertEqual(m_grpo["critic_params"], 0)
        self.assertEqual(m_gfpo["critic_params"], 0)
        self.assertGreater(m_ppo["critic_params"], 0)
        self.assertLess(m_grpo["total_params"], 0.6 * m_ppo["total_params"])
        self.assertLess(m_grpo["memory_bytes"], 0.6 * m_ppo["memory_bytes"])


class TestEndToEndTrainingAndTTC(unittest.TestCase):
    """End-to-end RLVR training improvement, GFPO length reduction, TTC monotonicity, CLI."""

    def test_grpo_measurably_improves_heldout_solve_rate(self) -> None:
        env = StackProgramEnv()
        pol = AutoregressivePolicy(env.feature_dim, env.vocab_size, hidden_dim=40, embed_dim=14, seed=42)
        run_sft_warmstart(
            env, pol, steps=55, batch_size=24, lr=7e-3, n_verbose_nops=3, verbose_prob=0.9, subset_fraction=0.55, seed=42
        )
        before = evaluate_policy(env, pol)["solve_rate"]
        cfg = TrainConfig(
            steps=70, prompts_per_step=8, group_size=8, ppo_epochs=2, lr=6e-3, kl_beta=0.015, temperature=1.25, seed=42
        )
        trainer = GRPOTrainer(env, pol, config=cfg)
        out = trainer.train()
        after = out["final_eval"]["solve_rate"]
        self.assertTrue(np.all(np.isfinite(out["train_kl"])))
        self.assertGreater(after, before + 0.10, f"Expected GRPO lift: {before:.3f} -> {after:.3f}")

    def test_gfpo_reduces_nops_and_length_vs_verbose_sft(self) -> None:
        env = StackProgramEnv()
        pol = AutoregressivePolicy(env.feature_dim, env.vocab_size, hidden_dim=40, embed_dim=14, seed=42)
        run_sft_warmstart(
            env, pol, steps=55, batch_size=24, lr=7e-3, n_verbose_nops=3, verbose_prob=0.9, subset_fraction=0.55, seed=42
        )
        before = evaluate_policy(env, pol)
        cfg = TrainConfig(
            steps=70, prompts_per_step=8, group_size=8, ppo_epochs=2, lr=6e-3, kl_beta=0.015, temperature=1.25, seed=42
        )
        trainer = GFPOTrainer(env, pol, config=cfg)
        out = trainer.train()
        after = out["final_eval"]
        self.assertGreater(after["solve_rate"], before["solve_rate"])
        self.assertLess(after["mean_len"], before["mean_len"] - 1.5)
        self.assertLess(after["mean_nops"], before["mean_nops"] - 1.5)

    def test_reinforce_and_ppo_train_smoke(self) -> None:
        env = LogicCircuitEnv()
        pol = AutoregressivePolicy(env.feature_dim, env.vocab_size, hidden_dim=20, embed_dim=8, seed=1)
        cfg = TrainConfig(steps=6, prompts_per_step=4, group_size=4, eval_interval=3, seed=1)
        for cls in (REINFORCETrainer, PPOTrainer):
            out = cls(env, pol, config=cfg).train()
            self.assertEqual(len(out["train_reward"]), 6)
            self.assertTrue(np.all(np.isfinite(out["train_kl"])))

    def test_cold_start_grpo_without_sft_is_finite(self) -> None:
        env = StackProgramEnv()
        pol = AutoregressivePolicy(env.feature_dim, env.vocab_size, hidden_dim=24, embed_dim=8, seed=7)
        cfg = TrainConfig(steps=8, prompts_per_step=4, group_size=6, eval_interval=4, seed=7)
        out = GRPOTrainer(env, pol, config=cfg).train()
        self.assertEqual(len(out["train_reward"]), 8)
        self.assertTrue(np.all(np.isfinite(out["train_kl"])))
        self.assertTrue(np.all(np.isfinite(out["eval_solve_rate"])))

    def test_ttc_monotonicity_and_deterministic_seeded_replay(self) -> None:
        env = StackProgramEnv()
        pol = AutoregressivePolicy(env.feature_dim, env.vocab_size, hidden_dim=32, embed_dim=12, seed=42)
        run_sft_warmstart(env, pol, steps=50, batch_size=24, lr=7e-3, seed=42)
        subset = env.eval_tasks[:12]

        s1 = evaluate_ttc_suite(env, pol, tasks=subset, budgets=(1, 2, 4, 8, 16), seeds=(42,))
        s2 = evaluate_ttc_suite(env, pol, tasks=subset, budgets=(1, 2, 4, 8, 16), seeds=(42,))

        # Deterministic seeded replay must match identically
        for m in ("greedy", "majority_vote", "prm_beam", "ucb_mcts", "best_of_n"):
            self.assertEqual(
                s1["methods"][m]["solve_rate_mean"],
                s2["methods"][m]["solve_rate_mean"],
            )

        # Best-of-N MUST be monotonically non-decreasing across budgets N=1..16
        bon = s1["methods"]["best_of_n"]["solve_rate_mean"]
        for i in range(len(bon) - 1):
            self.assertGreaterEqual(bon[i + 1], bon[i])
        self.assertGreaterEqual(bon[-1], bon[0])

        # PRM-Beam at N=16 must be >= Greedy at N=1
        beam = s1["methods"]["prm_beam"]["solve_rate_mean"]
        self.assertGreaterEqual(beam[-1], s1["methods"]["greedy"]["solve_rate_mean"][0])

    def test_individual_ttc_decoders_smoke(self) -> None:
        env = CountdownArithmeticEnv(n_train=16, n_eval=8)
        pol = AutoregressivePolicy(env.feature_dim, env.vocab_size, hidden_dim=24, embed_dim=8, seed=5)
        task = env.eval_tasks[0]
        rng = np.random.default_rng(5)
        for res in (
            greedy_decode(env, pol, task),
            majority_vote_decode(env, pol, task, n_samples=4, rng=rng),
            verifier_best_of_n(env, pol, task, n_samples=4, rng=rng),
            prm_beam_search(env, pol, task, budget_n=4),
            ucb_mcts_search(env, pol, task, n_simulations=4, rng=rng),
        ):
            self.assertGreaterEqual(res.generated_tokens, 1)
            self.assertIn(res.reward, (0.0, 1.0))

    def test_cli_gradcheck_and_train_and_quick_bench(self) -> None:
        r_gc = subprocess.run(
            [sys.executable, "-m", "rlvr", "gradcheck"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(r_gc.returncode, 0, r_gc.stderr)
        self.assertIn("PASSED", r_gc.stdout)

        r_tr = subprocess.run(
            [
                sys.executable,
                "-m",
                "rlvr",
                "train",
                "--algo",
                "grpo",
                "--env",
                "logic",
                "--steps",
                "6",
                "--sft-steps",
                "6",
                "--seed",
                "42",
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(r_tr.returncode, 0, r_tr.stderr)
        self.assertIn("GRPO on LogicCircuitEnv", r_tr.stdout)

        with tempfile.TemporaryDirectory() as tmp:
            r_bn = subprocess.run(
                [sys.executable, "-m", "rlvr", "bench", "--quick", "--plots", "--out-dir", tmp],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r_bn.returncode, 0, r_bn.stderr)
            summary_path = Path(tmp) / "results" / "experiment_summary.json"
            self.assertTrue(summary_path.exists())
            data = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertTrue(data["gradcheck"]["passed"])
            for fig_name in (
                "fig1_rlvr_training_curves.png",
                "fig2_gfpo_length_pareto.png",
                "fig3_ttc_scaling.png",
                "fig4_dapo_drgrpo_entropy.png",
            ):
                fp = Path(tmp) / "figures" / fig_name
                self.assertTrue(fp.exists(), f"Missing figure {fig_name}")
                self.assertGreater(fp.stat().st_size, 10_000)
            lab_json = Path(tmp) / "data" / "rlvr_lab_data.json"
            self.assertTrue(lab_json.exists(), "Missing data/rlvr_lab_data.json")


class TestAdversarialHardeningAndAllEnvs(unittest.TestCase):
    """Adversarial edge cases, boundary stability, determinism, and 3-env end-to-end checks."""

    def test_empty_truncated_and_oob_trajectories_all_envs(self) -> None:
        for env in (StackProgramEnv(), CountdownArithmeticEnv(), LogicCircuitEnv()):
            task = env.eval_tasks[0]
            ref = task.reference_tokens
            edge_cases = [
                (),  # empty trajectory
                ref[:-1],  # truncated before HALT
                (ref[0],),  # single-token truncated prefix
                (-1, 0, env.halt_id),  # negative out-of-bounds token
                (999, env.halt_id),  # large out-of-bounds token
                (env.nop_id,) * env.max_len,  # max_len pure NOPs without HALT
            ]
            for seq in edge_cases:
                res = env.verify(task, seq)
                self.assertFalse(res.solved, f"{env.name} unexpectedly solved {seq}")
                self.assertEqual(res.reward, 0.0)
                prm = env.process_reward(task, seq)
                self.assertTrue(np.isfinite(prm))
                self.assertGreaterEqual(prm, 0.0)
                self.assertLessEqual(prm, 1.0)

    def test_zero_mask_and_extreme_kl_clip_boundaries(self) -> None:
        policy = AutoregressivePolicy(feature_dim=6, vocab_size=5, hidden_dim=8, embed_dim=4, seed=11)
        rng = np.random.default_rng(11)
        feats = rng.normal(size=(3, 6))
        actions = rng.integers(0, 5, size=(3, 4), dtype=np.int64)
        cur_lp, _, _ = policy.log_probs(feats, actions)

        # 1. All-zero mask must return exact zero loss and zero gradients (no 0/0 NaN)
        loss0, grads0, stats0 = ppo_clipped_surrogate_loss_and_dlogits(
            policy,
            feats,
            actions,
            np.zeros((3, 4)),
            cur_lp,
            cur_lp,
            np.ones((3, 4)),
            clip_eps=0.2,
            kl_beta=0.1,
        )
        self.assertEqual(loss0, 0.0)
        self.assertEqual(stats0["clip_frac"], 0.0)
        for g in grads0.values():
            np.testing.assert_array_equal(g, np.zeros_like(g))

        # 2. Zero-advantage group must report clip_frac == 0.0 (not falsely 1.0)
        _, _, stats_zero_adv = ppo_clipped_surrogate_loss_and_dlogits(
            policy,
            feats,
            actions,
            np.ones((3, 4)),
            cur_lp,
            cur_lp,
            np.zeros((3, 4)),
            clip_eps=0.2,
            kl_beta=0.05,
        )
        self.assertEqual(stats_zero_adv["clip_frac"], 0.0)

        # 3. Extreme boundaries: clip_eps = 0.0, huge kl_beta = 50.0, huge log-prob shift
        loss_ext, grads_ext, stats_ext = ppo_clipped_surrogate_loss_and_dlogits(
            policy,
            feats,
            actions,
            np.ones((3, 4)),
            cur_lp - 100.0,
            cur_lp + 100.0,
            np.ones((3, 4)),
            clip_eps=0.0,
            kl_beta=50.0,
            entropy_coef=0.0,
        )
        self.assertTrue(np.isfinite(loss_ext))
        self.assertTrue(np.isfinite(stats_ext["kl"]))
        for g in grads_ext.values():
            self.assertTrue(np.all(np.isfinite(g)))

    def test_schulman_kl_clip_boundary_finite(self) -> None:
        extreme_a = np.array([-1e6, -100.0, -1.0, 0.0, 100.0, 1e6], dtype=np.float64)
        extreme_b = np.array([1e6, 100.0, -1.0, 0.0, -100.0, -1e6], dtype=np.float64)
        kl, dkl = schulman_kl_estimator(extreme_a, extreme_b)
        self.assertTrue(np.all(np.isfinite(kl)))
        self.assertTrue(np.all(np.isfinite(dkl)))
        self.assertTrue(np.all(kl >= 0.0))

    def test_gfpo_zero_variance_and_ppo_gae_boundary_lengths(self) -> None:
        # All-zero rewards -> exact zero advantages
        adv0, mask0 = compute_gfpo_advantages(
            np.zeros((2, 6)), np.full((2, 6), 5.0), np.zeros((2, 6))
        )
        np.testing.assert_array_equal(adv0, np.zeros((2, 6)))
        np.testing.assert_array_equal(mask0, np.ones((2, 6)))

        # All-one rewards with identical length and NOPs -> exact zero advantages
        adv1, mask1 = compute_gfpo_advantages(
            np.ones((2, 6)), np.full((2, 6), 6.0), np.zeros((2, 6))
        )
        np.testing.assert_array_equal(adv1, np.zeros((2, 6)))
        self.assertTrue(np.all(np.isfinite(mask1)))

        # PPO _compute_gae with degenerate length=0 and length>seq_len
        env = StackProgramEnv()
        pol = AutoregressivePolicy(env.feature_dim, env.vocab_size, hidden_dim=16, embed_dim=8, seed=2)
        ppo = PPOTrainer(env, pol, config=TrainConfig(steps=1, seed=2))
        vals = np.zeros((3, 5), dtype=np.float64)
        rewards = np.array([1.0, 0.0, 1.0], dtype=np.float64)
        lengths = np.array([0, 5, 99], dtype=np.int64)
        mask = np.array(
            [
                [0.0, 0.0, 0.0, 0.0, 0.0],
                [1.0, 1.0, 1.0, 1.0, 1.0],
                [1.0, 1.0, 1.0, 1.0, 1.0],
            ],
            dtype=np.float64,
        )
        adv_gae, ret_gae = ppo._compute_gae(vals, rewards, lengths, mask)
        self.assertTrue(np.all(np.isfinite(adv_gae)))
        self.assertTrue(np.all(np.isfinite(ret_gae)))

    def test_empty_tasks_and_seq_len_zero_hardening(self) -> None:
        env = StackProgramEnv()
        pol = AutoregressivePolicy(env.feature_dim, env.vocab_size, hidden_dim=16, embed_dim=8, seed=0)
        ev = evaluate_policy(env, pol, tasks=[])
        self.assertEqual(ev["n_tasks"], 0.0)
        self.assertEqual(ev["solve_rate"], 0.0)

        # Empty action sequence (T=0) forward & log_probs should not crash
        feats = np.zeros((2, env.feature_dim), dtype=np.float64)
        empty_actions = np.empty((2, 0), dtype=np.int64)
        lp, logits, _ = pol.log_probs(feats, empty_actions)
        self.assertEqual(lp.shape, (2, 0))
        self.assertEqual(logits.shape, (2, 0, env.vocab_size))

        # Degenerate budget=0 in evaluate_ttc_suite clamps cleanly to 1
        ttc = evaluate_ttc_suite(env, pol, tasks=env.eval_tasks[:3], budgets=(0,), seeds=(42,))
        self.assertEqual(ttc["budgets"], [1])

    def test_deterministic_seeding_across_all_three_envs(self) -> None:
        for env in (StackProgramEnv(), CountdownArithmeticEnv(n_train=16, n_eval=8), LogicCircuitEnv()):
            pol_a = AutoregressivePolicy(env.feature_dim, env.vocab_size, hidden_dim=20, embed_dim=8, seed=77)
            pol_b = AutoregressivePolicy(env.feature_dim, env.vocab_size, hidden_dim=20, embed_dim=8, seed=77)
            cfg = TrainConfig(steps=5, prompts_per_step=4, group_size=4, eval_interval=5, seed=99)
            out_a = GRPOTrainer(env, pol_a, config=cfg).train()
            out_b = GRPOTrainer(env, pol_b, config=cfg).train()
            self.assertEqual(out_a["train_reward"], out_b["train_reward"])
            self.assertEqual(out_a["final_eval"]["solve_rate"], out_b["final_eval"]["solve_rate"])

            gf_a = GFPOTrainer(env, pol_a, config=cfg).train()
            gf_b = GFPOTrainer(env, pol_b, config=cfg).train()
            self.assertEqual(gf_a["train_reward"], gf_b["train_reward"])
            self.assertEqual(gf_a["final_eval"]["mean_len"], gf_b["final_eval"]["mean_len"])

    def test_logic_circuit_env_end_to_end_grpo_and_gfpo(self) -> None:
        env = LogicCircuitEnv()
        pol = AutoregressivePolicy(env.feature_dim, env.vocab_size, hidden_dim=40, embed_dim=14, seed=42)
        run_sft_warmstart(
            env, pol, steps=60, batch_size=24, lr=7e-3, n_verbose_nops=3, verbose_prob=0.9, subset_fraction=0.5, seed=42
        )
        before = evaluate_policy(env, pol)
        cfg = TrainConfig(
            steps=80, prompts_per_step=8, group_size=8, ppo_epochs=2, lr=6e-3, kl_beta=0.015, temperature=1.25, seed=42
        )
        grpo_out = GRPOTrainer(env, pol, config=cfg).train()
        gfpo_out = GFPOTrainer(env, pol, config=cfg).train()

        self.assertGreater(grpo_out["final_eval"]["solve_rate"], before["solve_rate"])
        self.assertGreater(gfpo_out["final_eval"]["solve_rate"], before["solve_rate"])
        self.assertLess(gfpo_out["final_eval"]["mean_nops"], grpo_out["final_eval"]["mean_nops"] - 1.5)
        self.assertLess(gfpo_out["final_eval"]["mean_len"], grpo_out["final_eval"]["mean_len"] - 1.5)

    def test_countdown_env_end_to_end_grpo_and_gfpo(self) -> None:
        env = CountdownArithmeticEnv()
        pol = AutoregressivePolicy(env.feature_dim, env.vocab_size, hidden_dim=40, embed_dim=14, seed=42)
        run_sft_warmstart(
            env, pol, steps=65, batch_size=24, lr=7e-3, n_verbose_nops=3, verbose_prob=0.9, subset_fraction=0.6, seed=42
        )
        before = evaluate_policy(env, pol)
        cfg = TrainConfig(
            steps=75, prompts_per_step=8, group_size=8, ppo_epochs=2, lr=6e-3, kl_beta=0.015, temperature=1.25, seed=42
        )
        grpo_out = GRPOTrainer(env, pol, config=cfg).train()
        gfpo_out = GFPOTrainer(env, pol, config=cfg).train()

        self.assertGreater(grpo_out["final_eval"]["solve_rate"], before["solve_rate"])
        self.assertGreater(gfpo_out["final_eval"]["solve_rate"], before["solve_rate"])
        self.assertLess(gfpo_out["final_eval"]["mean_nops"], grpo_out["final_eval"]["mean_nops"] - 1.5)
        self.assertLess(gfpo_out["final_eval"]["mean_len"], grpo_out["final_eval"]["mean_len"] - 1.5)


class TestV2FrontierAlgorithmsAndBrowserLab(unittest.TestCase):
    """v2.0 tests for Dr. GRPO, DAPO, entropy telemetry, lab JSON schema, and UI DOM IDs."""

    def test_drgrpo_unnormalized_advantage_invariants(self) -> None:
        rewards = np.array(
            [
                [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # low variance (1/8)
                [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0],  # max variance (4/8)
                [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],  # uniform all-1
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # uniform all-0
            ],
            dtype=np.float64,
        )
        adv_dr = compute_drgrpo_advantages(rewards)
        adv_grpo = compute_grpo_advantages(rewards)
        # Exact centered r_i - mu_G
        np.testing.assert_allclose(adv_dr[0], rewards[0] - 0.125, atol=1e-12)
        np.testing.assert_allclose(adv_dr[1], rewards[1] - 0.5, atol=1e-12)
        np.testing.assert_array_equal(adv_dr[2], np.zeros(8))
        np.testing.assert_array_equal(adv_dr[3], np.zeros(8))
        # Zero mean per group
        np.testing.assert_allclose(np.mean(adv_dr, axis=-1), 0.0, atol=1e-12)
        # Unlike GRPO (which divides by small std=0.33 and inflates |A| > 2.6), Dr. GRPO keeps |A| < 1
        self.assertLess(float(np.max(np.abs(adv_dr[0]))), 1.0)
        self.assertGreater(float(np.max(np.abs(adv_grpo[0]))), 2.5)

    def test_drgrpo_fixed_constant_denominator_removes_length_bias(self) -> None:
        policy = AutoregressivePolicy(feature_dim=6, vocab_size=5, hidden_dim=8, embed_dim=4, seed=21)
        rng = np.random.default_rng(21)
        feats = rng.normal(size=(2, 6))
        actions = rng.integers(0, 5, size=(2, 6), dtype=np.int64)
        cur_lp, _, _ = policy.log_probs(feats, actions)
        adv = np.zeros((2, 6), dtype=np.float64)
        adv[0, :] = 1.0  # only trajectory 0 has non-zero advantage

        # Varying trajectory 1's active length should NOT alter trajectory 0's PG gradient under fixed_const!
        mask_short = np.array([[1, 1, 1, 0, 0, 0], [1, 0, 0, 0, 0, 0]], dtype=np.float64)
        mask_long = np.array([[1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 1, 1]], dtype=np.float64)

        loss_fc_s, grad_fc_s, _ = ppo_clipped_surrogate_loss_and_dlogits(
            policy, feats, actions, mask_short, cur_lp, cur_lp, adv,
            kl_beta=0.0, entropy_coef=0.0, norm_mode="fixed_const",
        )
        loss_fc_l, grad_fc_l, _ = ppo_clipped_surrogate_loss_and_dlogits(
            policy, feats, actions, mask_long, cur_lp, cur_lp, adv,
            kl_beta=0.0, entropy_coef=0.0, norm_mode="fixed_const",
        )
        self.assertAlmostEqual(loss_fc_s, loss_fc_l, places=12)
        for k in grad_fc_s:
            np.testing.assert_allclose(grad_fc_s[k], grad_fc_l[k], atol=1e-12)

        # In contrast, token_mean normalizer DOES change loss when another sequence's length changes
        loss_tm_s, _, _ = ppo_clipped_surrogate_loss_and_dlogits(
            policy, feats, actions, mask_short, cur_lp, cur_lp, adv,
            kl_beta=0.0, entropy_coef=0.0, norm_mode="token_mean",
        )
        loss_tm_l, _, _ = ppo_clipped_surrogate_loss_and_dlogits(
            policy, feats, actions, mask_long, cur_lp, cur_lp, adv,
            kl_beta=0.0, entropy_coef=0.0, norm_mode="token_mean",
        )
        self.assertNotAlmostEqual(loss_tm_s, loss_tm_l, places=3)

    def test_dapo_asymmetric_clip_higher_bounds(self) -> None:
        policy = AutoregressivePolicy(feature_dim=6, vocab_size=5, hidden_dim=8, embed_dim=4, seed=31)
        rng = np.random.default_rng(31)
        feats = rng.normal(size=(2, 6))
        actions = rng.integers(0, 5, size=(2, 4), dtype=np.int64)
        mask = np.ones((2, 4), dtype=np.float64)
        cur_lp, _, _ = policy.log_probs(feats, actions)

        # Case 1: A > 0, rho = 1.24 in (1.20, 1.28) -> UNCLIPPED under DAPO (0.20/0.28), CLIPPED under symmetric 0.20!
        old_lp_124 = cur_lp - np.log(1.24)
        pos_adv = np.ones((2, 4), dtype=np.float64)
        _, grads_dapo, stats_dapo = ppo_clipped_surrogate_loss_and_dlogits(
            policy, feats, actions, mask, old_lp_124, cur_lp, pos_adv,
            clip_eps_low=0.20, clip_eps_high=0.28, kl_beta=0.0, entropy_coef=0.0,
        )
        _, grads_sym, stats_sym = ppo_clipped_surrogate_loss_and_dlogits(
            policy, feats, actions, mask, old_lp_124, cur_lp, pos_adv,
            clip_eps=0.20, kl_beta=0.0, entropy_coef=0.0,
        )
        self.assertEqual(stats_dapo["clip_frac"], 0.0)
        self.assertGreater(float(np.linalg.norm(grads_dapo["W_out"])), 1e-6)
        self.assertEqual(stats_sym["clip_frac"], 1.0)
        np.testing.assert_allclose(grads_sym["W_out"], 0.0, atol=1e-12)

        # Case 2: A > 0, rho = 1.32 > 1.28 -> CLIPPED under DAPO
        old_lp_132 = cur_lp - np.log(1.32)
        _, grads_hi, stats_hi = ppo_clipped_surrogate_loss_and_dlogits(
            policy, feats, actions, mask, old_lp_132, cur_lp, pos_adv,
            clip_eps_low=0.20, clip_eps_high=0.28, kl_beta=0.0, entropy_coef=0.0,
        )
        self.assertEqual(stats_hi["clip_frac"], 1.0)
        np.testing.assert_allclose(grads_hi["W_out"], 0.0, atol=1e-12)

        # Case 3: A < 0, rho = 0.75 < 0.80 -> CLIPPED under DAPO lower bound 0.20
        old_lp_075 = cur_lp - np.log(0.75)
        neg_adv = -np.ones((2, 4), dtype=np.float64)
        _, grads_lo, stats_lo = ppo_clipped_surrogate_loss_and_dlogits(
            policy, feats, actions, mask, old_lp_075, cur_lp, neg_adv,
            clip_eps_low=0.20, clip_eps_high=0.28, kl_beta=0.0, entropy_coef=0.0,
        )
        self.assertEqual(stats_lo["clip_frac"], 1.0)
        np.testing.assert_allclose(grads_lo["W_out"], 0.0, atol=1e-12)

    def test_dapo_dynamic_sampling_filters_zero_variance_groups(self) -> None:
        env = StackProgramEnv()
        pol = AutoregressivePolicy(env.feature_dim, env.vocab_size, hidden_dim=32, embed_dim=12, seed=42)
        run_sft_warmstart(env, pol, steps=55, batch_size=24, lr=7e-3, seed=42)
        cfg = TrainConfig(
            steps=12,
            prompts_per_step=8,
            group_size=8,
            temperature=1.25,
            dapo_max_oversample_rounds=8,
            seed=42,
        )

        grpo_out = GRPOTrainer(env, pol, config=cfg).train()
        dapo_out = DAPOTrainer(env, pol, config=cfg).train()

        self.assertGreater(dapo_out["mean_eff_group_ratio"], grpo_out["mean_eff_group_ratio"] + 0.15)
        self.assertGreaterEqual(dapo_out["mean_eff_group_ratio"], 0.85)
        self.assertEqual(dapo_out["critic_params"], 0)

    def test_policy_entropy_telemetry_non_negative_and_bounded(self) -> None:
        env = StackProgramEnv()
        pol = AutoregressivePolicy(env.feature_dim, env.vocab_size, hidden_dim=20, embed_dim=8, seed=3)
        cfg = TrainConfig(steps=4, prompts_per_step=4, group_size=4, eval_interval=2, seed=3)
        max_ent = float(np.log(env.vocab_size)) + 1e-6

        for cls in (REINFORCETrainer, PPOTrainer, GRPOTrainer, DrGRPOTrainer, DAPOTrainer, GFPOTrainer):
            out = cls(env, pol, config=cfg).train()
            self.assertEqual(len(out["train_entropy"]), 4)
            self.assertEqual(len(out["eval_entropy"]), len(out["eval_steps"]))
            for h in out["train_entropy"] + out["eval_entropy"]:
                self.assertTrue(np.isfinite(h))
                self.assertGreaterEqual(h, 0.0)
                self.assertLessEqual(h, max_ent)

    def test_drgrpo_and_dapo_end_to_end_lift_on_stack_env(self) -> None:
        env = StackProgramEnv()
        pol = AutoregressivePolicy(env.feature_dim, env.vocab_size, hidden_dim=40, embed_dim=14, seed=42)
        run_sft_warmstart(
            env, pol, steps=65, batch_size=24, lr=7e-3, n_verbose_nops=3, verbose_prob=0.9, subset_fraction=0.55, seed=42
        )
        before = evaluate_policy(env, pol)["solve_rate"]
        cfg = TrainConfig(
            steps=70, prompts_per_step=8, group_size=8, ppo_epochs=2, lr=6e-3, kl_beta=0.015, temperature=1.25, seed=42
        )
        dr_out = DrGRPOTrainer(env, pol, config=cfg).train()
        da_out = DAPOTrainer(env, pol, config=cfg).train()

        self.assertEqual(dr_out["critic_params"], 0)
        self.assertEqual(da_out["critic_params"], 0)
        self.assertGreater(dr_out["final_eval"]["solve_rate"], before + 0.10)
        self.assertGreater(da_out["final_eval"]["solve_rate"], before + 0.15)

    def test_drgrpo_and_dapo_deterministic_seeding(self) -> None:
        env = StackProgramEnv()
        pol_a = AutoregressivePolicy(env.feature_dim, env.vocab_size, hidden_dim=20, embed_dim=8, seed=17)
        pol_b = AutoregressivePolicy(env.feature_dim, env.vocab_size, hidden_dim=20, embed_dim=8, seed=17)
        cfg = TrainConfig(steps=4, prompts_per_step=4, group_size=4, eval_interval=4, seed=19)
        for cls in (DrGRPOTrainer, DAPOTrainer):
            oa = cls(env, pol_a, config=cfg).train()
            ob = cls(env, pol_b, config=cfg).train()
            self.assertEqual(oa["train_reward"], ob["train_reward"])
            self.assertEqual(oa["train_entropy"], ob["train_entropy"])
            self.assertEqual(oa["final_eval"]["solve_rate"], ob["final_eval"]["solve_rate"])

    def test_cli_train_drgrpo_and_dapo_smoke(self) -> None:
        for algo in ("drgrpo", "dapo"):
            r = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "rlvr",
                    "train",
                    "--algo",
                    algo,
                    "--env",
                    "stack",
                    "--steps",
                    "4",
                    "--sft-steps",
                    "4",
                    "--seed",
                    "42",
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn(algo.upper(), r.stdout)

    def test_lab_data_json_schema_and_vm_traces_integrity(self) -> None:
        lab_path = REPO_ROOT / "data" / "rlvr_lab_data.json"
        self.assertTrue(lab_path.exists(), "data/rlvr_lab_data.json missing")
        data = json.loads(lab_path.read_text(encoding="utf-8"))

        for top_key in ("metadata", "gradcheck", "stack_benchmark", "countdown_benchmark", "ttc_scaling", "vm_traces"):
            self.assertIn(top_key, data)
        self.assertTrue(data["gradcheck"]["passed"])

        algos = data["stack_benchmark"]["algorithms"]
        for expected_algo in ("reinforce", "ppo", "grpo", "drgrpo", "dapo", "gfpo"):
            self.assertIn(expected_algo, algos)
            self.assertIn("eval_entropy_mean", algos[expected_algo])
            self.assertIn("mean_eff_group_ratio_mean", algos[expected_algo])

        self.assertEqual(data["ttc_scaling"]["budgets"], [1, 2, 4, 8, 16, 32])
        self.assertEqual(len(data["vm_traces"]), 6)
        for trace_item in data["vm_traces"]:
            for skey in ("sft", "grpo", "drgrpo", "dapo", "gfpo", "prm_beam"):
                self.assertIn(skey, trace_item["strategies"])
                st = trace_item["strategies"][skey]
                self.assertGreater(len(st["steps"]), 0)
                self.assertEqual(len(st["test_cases"]), 5)

    def test_browser_lab_html_js_dom_id_consistency_and_zero_cdn(self) -> None:
        import re

        html_path = REPO_ROOT / "index.html"
        js_path = REPO_ROOT / "app.js"
        css_path = REPO_ROOT / "styles.css"
        nojekyll = REPO_ROOT / ".nojekyll"
        for p in (html_path, js_path, css_path, nojekyll):
            self.assertTrue(p.exists(), f"Missing browser lab asset: {p.name}")

        html = html_path.read_text(encoding="utf-8")
        js = js_path.read_text(encoding="utf-8")

        # Zero external CDN dependencies
        for forbidden in ("cdn.jsdelivr", "unpkg.com", "cdnjs.cloudflare", "fonts.googleapis"):
            self.assertNotIn(forbidden, html)
            self.assertNotIn(forbidden, js)

        html_ids = set(re.findall(r'id="([^"]+)"', html))
        js_ids = set(re.findall(r'\bel\("([^"]+)"\)', js)) | set(
            re.findall(r'getElementById\("([^"]+)"\)', js)
        )
        missing_ids = sorted(js_ids - html_ids)
        self.assertEqual(missing_ids, [], f"DOM IDs referenced in app.js missing from index.html: {missing_ids}")

    def test_invalid_norm_mode_raises_value_error(self) -> None:
        policy = AutoregressivePolicy(feature_dim=6, vocab_size=5, hidden_dim=8, embed_dim=4, seed=1)
        feats = np.zeros((2, 6), dtype=np.float64)
        actions = np.zeros((2, 3), dtype=np.int64)
        mask = np.ones((2, 3), dtype=np.float64)
        lp, _, _ = policy.log_probs(feats, actions)
        with self.assertRaises(ValueError):
            ppo_clipped_surrogate_loss_and_dlogits(
                policy, feats, actions, mask, lp, lp, np.ones((2, 3)), norm_mode="unknown_mode"
            )


if __name__ == "__main__":
    unittest.main()
