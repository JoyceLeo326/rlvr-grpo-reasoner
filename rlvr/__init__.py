"""rlvr-grpo-reasoner: From-scratch RLVR, GRPO, GFPO & Test-Time Compute Scaling."""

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
    run_sft_warmstart,
)
from rlvr.envs import (
    CountdownArithmeticEnv,
    LogicCircuitEnv,
    ReasoningEnv,
    ReasoningTask,
    StackProgramEnv,
    VerificationResult,
)
from rlvr.policy import (
    AdamW,
    AutoregressivePolicy,
    ValueCritic,
    exact_categorical_kl,
    numerical_gradient_check,
    schulman_kl_estimator,
)
from rlvr.ttc import (
    TTCResult,
    evaluate_ttc_suite,
    greedy_decode,
    majority_vote_decode,
    prm_beam_search,
    ucb_mcts_search,
    verifier_best_of_n,
)

__version__ = "2.0.0"

__all__ = [
    "__version__",
    "ReasoningTask",
    "VerificationResult",
    "ReasoningEnv",
    "StackProgramEnv",
    "CountdownArithmeticEnv",
    "LogicCircuitEnv",
    "AutoregressivePolicy",
    "ValueCritic",
    "AdamW",
    "exact_categorical_kl",
    "schulman_kl_estimator",
    "numerical_gradient_check",
    "TrainConfig",
    "compute_grpo_advantages",
    "compute_drgrpo_advantages",
    "compute_gfpo_advantages",
    "evaluate_policy",
    "run_sft_warmstart",
    "REINFORCETrainer",
    "PPOTrainer",
    "GRPOTrainer",
    "DrGRPOTrainer",
    "DAPOTrainer",
    "GFPOTrainer",
    "TTCResult",
    "greedy_decode",
    "majority_vote_decode",
    "verifier_best_of_n",
    "prm_beam_search",
    "ucb_mcts_search",
    "evaluate_ttc_suite",
]
