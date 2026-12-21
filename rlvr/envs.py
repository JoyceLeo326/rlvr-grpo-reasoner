"""Deterministic, programmatically verifiable reasoning environments for RLVR.

Every environment implements exact end-to-end execution verification (zero mock
rewards) plus a step-level Process Reward oracle that scores partial prefixes
using only prompt-side observations (never peeking at held-out test inputs).
All environments include an explicit ``NOP`` verbosity trap so length-inflation
dynamics under GRPO vs. length-efficiency filtering under GFPO emerge naturally.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np


@dataclass(frozen=True)
class ReasoningTask:
    """Single verifiable reasoning prompt."""

    task_id: str
    name: str
    features: np.ndarray  # shape (feature_dim,), float64
    reference_tokens: tuple[int, ...]
    metadata: dict[str, Any]
    difficulty: int = 1


@dataclass(frozen=True)
class VerificationResult:
    """Deterministic outcome of executing and verifying a generated sequence."""

    solved: bool
    reward: float
    valid_syntax: bool
    effective_len: int  # non-NOP tokens up to HALT
    total_len: int  # all generated tokens up to & including HALT (or max_len)
    nop_count: int
    canonical_output: Any


class ReasoningEnv:
    """Base protocol for programmatically verifiable sequence-reasoning tasks."""

    name: str
    vocab: tuple[str, ...]
    nop_id: int
    halt_id: int
    max_len: int
    feature_dim: int
    train_tasks: list[ReasoningTask]
    eval_tasks: list[ReasoningTask]

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def decode(self, tokens: Sequence[int]) -> list[str]:
        """Convert token IDs into human-readable mnemonics up to HALT."""
        out: list[str] = []
        for tok in tokens:
            t = int(tok)
            if 0 <= t < len(self.vocab):
                out.append(self.vocab[t])
            else:
                out.append(f"UNK_{t}")
            if t == self.halt_id:
                break
        return out

    def encode(self, names: Sequence[str]) -> tuple[int, ...]:
        """Convert token names into token IDs."""
        mapping = {tok: i for i, tok in enumerate(self.vocab)}
        return tuple(mapping[n] for n in names)

    def verify(self, task: ReasoningTask, tokens: Sequence[int]) -> VerificationResult:
        raise NotImplementedError

    def process_reward(self, task: ReasoningTask, prefix_tokens: Sequence[int]) -> float:
        raise NotImplementedError

    def make_verbose_reference(
        self,
        tokens: Sequence[int],
        rng: np.random.Generator,
        max_nops: int = 3,
    ) -> tuple[int, ...]:
        """Insert realistic NOP filler tokens before HALT without altering semantics."""
        seq = list(int(t) for t in tokens)
        if not seq:
            return tuple()
        has_halt = seq[-1] == self.halt_id
        body = seq[:-1] if has_halt else seq
        available = max(0, self.max_len - len(seq))
        n_insert = int(rng.integers(0, min(max_nops, available) + 1)) if available > 0 else 0
        for _ in range(n_insert):
            pos = int(rng.integers(0, len(body) + 1))
            body.insert(pos, self.nop_id)
        if has_halt:
            body.append(self.halt_id)
        return tuple(body[: self.max_len])


# =============================================================================
# Environment 1: StackProgramEnv (Algorithmic Stack-Machine Synthesis)
# =============================================================================

STACK_VOCAB: tuple[str, ...] = (
    "PUSH_X",
    "PUSH_Y",
    "DUP",
    "ADD",
    "SUB",
    "MUL",
    "SWAP",
    "NOP",
    "HALT",
)
STACK_OP = {name: idx for idx, name in enumerate(STACK_VOCAB)}

# Black-box Vandermonde probe grid (9 points uniquely determining degree <= 3
# zero-constant polynomials in (x, y) WITHOUT leaking program tokens).
_VAND_PROBES: tuple[tuple[float, float], ...] = (
    (1.0, 0.0),
    (0.0, 1.0),
    (1.0, 1.0),
    (-1.0, 0.0),
    (0.0, -1.0),
    (2.0, 0.0),
    (0.0, 2.0),
    (2.0, 1.0),
    (1.0, 2.0),
)


def _poly_basis_row(x: float, y: float) -> list[float]:
    return [x, y, x * x, x * y, y * y, x * x * x, x * x * y, x * y * y, y * y * y]


_VAND_MATRIX = np.array([_poly_basis_row(x, y) for x, y in _VAND_PROBES], dtype=np.float64)
_VAND_INV = np.linalg.inv(_VAND_MATRIX)

# Prompt-side probes used for PRM scoring and canonical execution fingerprints.
STACK_PROBE_INPUTS: tuple[tuple[float, float], ...] = (
    (1.0, 2.0),
    (2.0, 1.0),
    (3.0, 2.0),
    (2.0, 3.0),
    (-1.0, 2.0),
)

# Strictly held-out test inputs used ONLY by end-to-end outcome verification.
STACK_TEST_INPUTS: tuple[tuple[float, float], ...] = (
    (4.0, 3.0),
    (-2.0, 5.0),
    (3.0, -4.0),
    (5.0, 2.0),
    (-3.0, -2.0),
)


def execute_stack_program(
    tokens: Sequence[int],
    x: float,
    y: float,
    *,
    require_halt: bool = True,
    clamp: float = 1e6,
) -> tuple[bool, float | None, list[float], int, int, int]:
    """Deterministically execute a stack-machine bytecode program on inputs (x, y).

    Returns
    -------
    valid : bool
        True iff no stack underflow/overflow occurred, HALT was reached (when
        ``require_halt=True``), and the final stack holds exactly 1 scalar value.
    value : float | None
        Final top-of-stack output when ``valid`` is True, else None.
    stack : list[float]
        Final stack state (useful for process reward inspection on partial prefixes).
    effective_len : int
        Number of non-NOP opcodes executed (excluding HALT).
    total_len : int
        Number of tokens consumed up to and including HALT (or sequence end).
    nop_count : int
        Number of NOP opcodes executed before termination.
    """
    stack: list[float] = []
    effective_len = 0
    total_len = 0
    nop_count = 0
    halted = False

    for raw_tok in tokens:
        tok = int(raw_tok)
        total_len += 1
        if tok == 0:  # PUSH_X
            stack.append(float(x))
            effective_len += 1
        elif tok == 1:  # PUSH_Y
            stack.append(float(y))
            effective_len += 1
        elif tok == 2:  # DUP
            if not stack:
                return False, None, stack, effective_len, total_len, nop_count
            stack.append(stack[-1])
            effective_len += 1
        elif tok == 3:  # ADD
            if len(stack) < 2:
                return False, None, stack, effective_len, total_len, nop_count
            b = stack.pop()
            a = stack.pop()
            val = a + b
            if not np.isfinite(val) or abs(val) > clamp:
                return False, None, stack, effective_len, total_len, nop_count
            stack.append(val)
            effective_len += 1
        elif tok == 4:  # SUB
            if len(stack) < 2:
                return False, None, stack, effective_len, total_len, nop_count
            b = stack.pop()
            a = stack.pop()
            val = a - b
            if not np.isfinite(val) or abs(val) > clamp:
                return False, None, stack, effective_len, total_len, nop_count
            stack.append(val)
            effective_len += 1
        elif tok == 5:  # MUL
            if len(stack) < 2:
                return False, None, stack, effective_len, total_len, nop_count
            b = stack.pop()
            a = stack.pop()
            val = a * b
            if not np.isfinite(val) or abs(val) > clamp:
                return False, None, stack, effective_len, total_len, nop_count
            stack.append(val)
            effective_len += 1
        elif tok == 6:  # SWAP
            if len(stack) < 2:
                return False, None, stack, effective_len, total_len, nop_count
            stack[-1], stack[-2] = stack[-2], stack[-1]
            effective_len += 1
        elif tok == 7:  # NOP
            nop_count += 1
        elif tok == 8:  # HALT
            halted = True
            break
        else:
            return False, None, stack, effective_len, total_len, nop_count

    if require_halt and not halted:
        return False, None, stack, effective_len, total_len, nop_count
    if len(stack) != 1:
        return False, None, stack, effective_len, total_len, nop_count
    return True, stack[0], stack, effective_len, total_len, nop_count


def _build_stack_features(
    fn: Callable[[float, float], float],
    probe_inputs: Sequence[tuple[float, float]] = STACK_PROBE_INPUTS,
) -> np.ndarray:
    """Compute black-box I/O specification features without leaking program tokens."""
    vand_y = np.array([fn(x, y) for x, y in _VAND_PROBES], dtype=np.float64)
    coeffs = _VAND_INV @ vand_y
    coeffs[np.abs(coeffs) < 1e-9] = 0.0
    max_abs = max(1.0, float(np.max(np.abs(coeffs))))
    norm_coeffs = coeffs / max_abs  # 9 dims

    probe_vals = np.array([fn(x, y) for x, y in probe_inputs], dtype=np.float64)
    norm_probes = np.arcsinh(probe_vals) / 4.0  # 5 dims

    # Structural symmetries computed strictly from probes
    is_sym = 1.0 if all(abs(fn(x, y) - fn(y, x)) < 1e-6 for x, y in STACK_PROBE_INPUTS) else 0.0
    is_anti = 1.0 if all(abs(fn(x, y) + fn(y, x)) < 1e-6 for x, y in STACK_PROBE_INPUTS) else 0.0
    dep_x = 1.0 if abs(fn(2.0, 1.0) - fn(1.0, 1.0)) > 1e-6 else 0.0
    dep_y = 1.0 if abs(fn(1.0, 2.0) - fn(1.0, 1.0)) > 1e-6 else 0.0
    struct = np.array([is_sym, is_anti, dep_x, dep_y], dtype=np.float64)  # 4 dims

    return np.concatenate([norm_coeffs, norm_probes, struct]).astype(np.float64)


# Curated library of exact algebraic stack-machine synthesis programs.
# Tuple format: (name, fn, reference_opcode_names, difficulty, is_hard_ttc)
_STACK_PROGRAM_LIBRARY: list[tuple[str, Callable[[float, float], float], tuple[str, ...], int, bool]] = [
    # --- Core Tier 1: Depth-4 (3 ops + HALT) ---
    ("x + y", lambda x, y: x + y, ("PUSH_X", "PUSH_Y", "ADD", "HALT"), 1, False),
    ("x - y", lambda x, y: x - y, ("PUSH_X", "PUSH_Y", "SUB", "HALT"), 1, False),
    ("y - x", lambda x, y: y - x, ("PUSH_Y", "PUSH_X", "SUB", "HALT"), 1, False),
    ("x * y", lambda x, y: x * y, ("PUSH_X", "PUSH_Y", "MUL", "HALT"), 1, False),
    ("2 * x", lambda x, y: 2 * x, ("PUSH_X", "DUP", "ADD", "HALT"), 1, False),
    ("2 * y", lambda x, y: 2 * y, ("PUSH_Y", "DUP", "ADD", "HALT"), 1, False),
    ("x^2", lambda x, y: x * x, ("PUSH_X", "DUP", "MUL", "HALT"), 1, False),
    ("y^2", lambda x, y: y * y, ("PUSH_Y", "DUP", "MUL", "HALT"), 1, False),
    # --- Core Tier 2: Depth-6 (5 ops + HALT) ---
    ("2*x + y", lambda x, y: 2 * x + y, ("PUSH_X", "DUP", "ADD", "PUSH_Y", "ADD", "HALT"), 2, False),
    ("2*x - y", lambda x, y: 2 * x - y, ("PUSH_X", "DUP", "ADD", "PUSH_Y", "SUB", "HALT"), 2, False),
    ("x + 2*y", lambda x, y: x + 2 * y, ("PUSH_Y", "DUP", "ADD", "PUSH_X", "ADD", "HALT"), 2, False),
    ("2*y - x", lambda x, y: 2 * y - x, ("PUSH_Y", "DUP", "ADD", "PUSH_X", "SUB", "HALT"), 2, False),
    ("x^2 + y", lambda x, y: x * x + y, ("PUSH_X", "DUP", "MUL", "PUSH_Y", "ADD", "HALT"), 2, False),
    ("x^2 - y", lambda x, y: x * x - y, ("PUSH_X", "DUP", "MUL", "PUSH_Y", "SUB", "HALT"), 2, False),
    ("y^2 + x", lambda x, y: y * y + x, ("PUSH_Y", "DUP", "MUL", "PUSH_X", "ADD", "HALT"), 2, False),
    ("y^2 - x", lambda x, y: y * y - x, ("PUSH_Y", "DUP", "MUL", "PUSH_X", "SUB", "HALT"), 2, False),
    ("(x + y) * x", lambda x, y: (x + y) * x, ("PUSH_X", "PUSH_Y", "ADD", "PUSH_X", "MUL", "HALT"), 2, False),
    ("(x + y) * y", lambda x, y: (x + y) * y, ("PUSH_X", "PUSH_Y", "ADD", "PUSH_Y", "MUL", "HALT"), 2, False),
    ("(x - y) * x", lambda x, y: (x - y) * x, ("PUSH_X", "PUSH_Y", "SUB", "PUSH_X", "MUL", "HALT"), 2, False),
    ("x*y + x", lambda x, y: x * y + x, ("PUSH_X", "PUSH_Y", "MUL", "PUSH_X", "ADD", "HALT"), 2, False),
    ("x*y + y", lambda x, y: x * y + y, ("PUSH_X", "PUSH_Y", "MUL", "PUSH_Y", "ADD", "HALT"), 2, False),
    ("x*y - x", lambda x, y: x * y - x, ("PUSH_X", "PUSH_Y", "MUL", "PUSH_X", "SUB", "HALT"), 2, False),
    ("(x + y)^2", lambda x, y: (x + y) ** 2, ("PUSH_X", "PUSH_Y", "ADD", "DUP", "MUL", "HALT"), 2, False),
    ("2*(x + y)", lambda x, y: 2 * (x + y), ("PUSH_X", "PUSH_Y", "ADD", "DUP", "ADD", "HALT"), 2, False),
    # --- Tier 3: Compositional / Deeper Held-Out Synthesis for TTC Scaling ---
    ("(x - y) * y", lambda x, y: (x - y) * y, ("PUSH_X", "PUSH_Y", "SUB", "PUSH_Y", "MUL", "HALT"), 3, True),
    ("x*y - y", lambda x, y: x * y - y, ("PUSH_X", "PUSH_Y", "MUL", "PUSH_Y", "SUB", "HALT"), 3, True),
    ("(x - y)^2", lambda x, y: (x - y) ** 2, ("PUSH_X", "PUSH_Y", "SUB", "DUP", "MUL", "HALT"), 3, True),
    ("2*(x - y)", lambda x, y: 2 * (x - y), ("PUSH_X", "PUSH_Y", "SUB", "DUP", "ADD", "HALT"), 3, True),
    ("2*(x * y)", lambda x, y: 2 * x * y, ("PUSH_X", "PUSH_Y", "MUL", "DUP", "ADD", "HALT"), 3, True),
    ("x^3", lambda x, y: x ** 3, ("PUSH_X", "DUP", "DUP", "MUL", "MUL", "HALT"), 3, True),
    ("y^3", lambda x, y: y ** 3, ("PUSH_Y", "DUP", "DUP", "MUL", "MUL", "HALT"), 3, True),
    ("x^2 * y", lambda x, y: x * x * y, ("PUSH_X", "DUP", "MUL", "PUSH_Y", "MUL", "HALT"), 3, True),
    ("y^2 * x", lambda x, y: y * y * x, ("PUSH_Y", "DUP", "MUL", "PUSH_X", "MUL", "HALT"), 3, True),
    ("x^2 + x", lambda x, y: x * x + x, ("PUSH_X", "DUP", "MUL", "PUSH_X", "ADD", "HALT"), 3, True),
    ("y^2 + y", lambda x, y: y * y + y, ("PUSH_Y", "DUP", "MUL", "PUSH_Y", "ADD", "HALT"), 3, True),
    ("x^2 - x", lambda x, y: x * x - x, ("PUSH_X", "DUP", "MUL", "PUSH_X", "SUB", "HALT"), 3, True),
    ("3 * x", lambda x, y: 3 * x, ("PUSH_X", "DUP", "ADD", "PUSH_X", "ADD", "HALT"), 3, True),
    ("3 * y", lambda x, y: 3 * y, ("PUSH_Y", "DUP", "ADD", "PUSH_Y", "ADD", "HALT"), 3, True),
    ("x^2 + y^2", lambda x, y: x * x + y * y, ("PUSH_X", "DUP", "MUL", "PUSH_Y", "DUP", "MUL", "ADD", "HALT"), 3, True),
    ("2*x^2 + y", lambda x, y: 2 * x * x + y, ("PUSH_X", "DUP", "MUL", "DUP", "ADD", "PUSH_Y", "ADD", "HALT"), 3, True),
]

# Disjoint prompt-side PBE probe sets (none overlap STACK_TEST_INPUTS)
_TRAIN_PROBE_SETS: tuple[tuple[tuple[float, float], ...], ...] = (
    ((1.0, 2.0), (2.0, 1.0), (3.0, 2.0), (2.0, 3.0), (-1.0, 2.0)),
    ((1.2, 1.9), (1.9, 1.2), (2.8, 2.1), (2.1, 2.8), (-1.1, 1.9)),
)
_EVAL_PROBE_SET: tuple[tuple[float, float], ...] = (
    (0.9, 2.1),
    (2.1, 0.9),
    (3.1, 1.9),
    (1.9, 3.1),
    (-0.9, 2.1),
)


class StackProgramEnv(ReasoningEnv):
    """Algorithmic Stack-Machine Program Synthesis Environment.

    The policy synthesizes a variable-length bytecode sequence over 9 opcodes
    (including a ``NOP`` verbosity trap and ``HALT`` terminator) conditioned on
    black-box Programming-by-Example (PBE) I/O probe features. Every candidate
    program is verified deterministically across 5 strictly held-out ``(x, y)``
    test inputs (``STACK_TEST_INPUTS``).

    Task splits:
      - ``train_tasks``: PBE synthesis tasks over Tier 1–2 algebraic functions
        using ``_TRAIN_PROBE_SETS``.
      - ``eval_tasks``: Held-out PBE prompt instances using strictly unseen
        probe inputs ``_EVAL_PROBE_SET`` plus compositional Tier-2/3 targets,
        always verified end-to-end on ``STACK_TEST_INPUTS``.
      - ``hard_ttc_tasks``: Tier 2–3 tasks (including depth 7–8 functions) for
        evaluating Test-Time Compute scaling laws from N=1 to N=32.
    """

    def __init__(self, max_len: int = 12) -> None:
        self.name = "StackProgramEnv"
        self.vocab = STACK_VOCAB
        self.nop_id = STACK_OP["NOP"]
        self.halt_id = STACK_OP["HALT"]
        self.max_len = max_len
        self.feature_dim = 18

        self.train_tasks: list[ReasoningTask] = []
        self.eval_tasks: list[ReasoningTask] = []
        self.hard_ttc_tasks: list[ReasoningTask] = []

        for idx, (name, fn, ref_names, diff, is_hard) in enumerate(_STACK_PROGRAM_LIBRARY):
            ref_toks = self.encode(ref_names)
            test_targets = tuple(float(fn(x, y)) for x, y in STACK_TEST_INPUTS)

            if not is_hard:
                # Create train PBE prompts on _TRAIN_PROBE_SETS
                for p_idx, p_set in enumerate(_TRAIN_PROBE_SETS):
                    probe_targets = tuple(float(fn(x, y)) for x, y in p_set)
                    feats = _build_stack_features(fn, probe_inputs=p_set)
                    task = ReasoningTask(
                        task_id=f"stack_tr_{idx:02d}_p{p_idx}",
                        name=name,
                        features=feats,
                        reference_tokens=ref_toks,
                        metadata={
                            "probe_inputs": p_set,
                            "probe_targets": probe_targets,
                            "test_targets": test_targets,
                        },
                        difficulty=diff,
                    )
                    res = self.verify(task, ref_toks)
                    assert res.solved, f"Reference program failed for {name}: {ref_names}"
                    self.train_tasks.append(task)

                # Create held-out PBE eval prompt on strictly unseen _EVAL_PROBE_SET
                eval_probe_targets = tuple(float(fn(x, y)) for x, y in _EVAL_PROBE_SET)
                eval_feats = _build_stack_features(fn, probe_inputs=_EVAL_PROBE_SET)
                eval_task = ReasoningTask(
                    task_id=f"stack_ev_{idx:02d}",
                    name=name,
                    features=eval_feats,
                    reference_tokens=ref_toks,
                    metadata={
                        "probe_inputs": _EVAL_PROBE_SET,
                        "probe_targets": eval_probe_targets,
                        "test_targets": test_targets,
                    },
                    difficulty=diff,
                )
                assert self.verify(eval_task, ref_toks).solved
                self.eval_tasks.append(eval_task)
                if diff >= 2 and idx % 2 == 0:
                    self.hard_ttc_tasks.append(eval_task)
            else:
                # Tier-3 deep formulas (depth 7-8) held out for TTC scaling evaluation
                eval_probe_targets = tuple(float(fn(x, y)) for x, y in _EVAL_PROBE_SET)
                eval_feats = _build_stack_features(fn, probe_inputs=_EVAL_PROBE_SET)
                hard_task = ReasoningTask(
                    task_id=f"stack_hard_{idx:02d}",
                    name=name,
                    features=eval_feats,
                    reference_tokens=ref_toks,
                    metadata={
                        "probe_inputs": _EVAL_PROBE_SET,
                        "probe_targets": eval_probe_targets,
                        "test_targets": test_targets,
                    },
                    difficulty=diff,
                )
                assert self.verify(hard_task, ref_toks).solved
                self.hard_ttc_tasks.append(hard_task)

    def verify(self, task: ReasoningTask, tokens: Sequence[int]) -> VerificationResult:
        """Exact end-to-end execution verification across 5 held-out test inputs."""
        test_targets: tuple[float, ...] = task.metadata["test_targets"]
        probe_inputs: Sequence[tuple[float, float]] = task.metadata.get(
            "probe_inputs", STACK_PROBE_INPUTS
        )
        probe_outputs: list[float] = []

        # Run on prompt probes first to extract canonical output for Majority Vote
        valid_probes = True
        for x, y in probe_inputs:
            ok, val, _, _, _, _ = execute_stack_program(tokens, x, y, require_halt=True)
            if not ok or val is None:
                valid_probes = False
                break
            probe_outputs.append(round(float(val), 4))
        canonical = tuple(probe_outputs) if valid_probes else None

        # Exact held-out verification across all 5 unseen test inputs
        all_valid = True
        all_match = True
        eff_len = 0
        tot_len = 0
        nop_cnt = 0
        for (x, y), target in zip(STACK_TEST_INPUTS, test_targets):
            ok, val, _, eff_len, tot_len, nop_cnt = execute_stack_program(
                tokens, x, y, require_halt=True
            )
            if not ok or val is None:
                all_valid = False
                all_match = False
                break
            if abs(val - target) > 1e-5:
                all_match = False

        solved = all_valid and all_match
        return VerificationResult(
            solved=solved,
            reward=1.0 if solved else 0.0,
            valid_syntax=all_valid,
            effective_len=eff_len,
            total_len=tot_len,
            nop_count=nop_cnt,
            canonical_output=canonical,
        )

    def process_reward(self, task: ReasoningTask, prefix_tokens: Sequence[int]) -> float:
        """Step-level Process Reward oracle using ONLY prompt-side probe inputs.

        Never inspects held-out ``STACK_TEST_INPUTS``. Returns a score in [0, 1].
        """
        if not prefix_tokens:
            return 0.0
        probe_inputs: Sequence[tuple[float, float]] = task.metadata.get(
            "probe_inputs", STACK_PROBE_INPUTS
        )
        probe_targets: tuple[float, ...] = task.metadata["probe_targets"]
        has_halt = self.halt_id in prefix_tokens

        exact_probe_matches = 0
        closeness_scores: list[float] = []
        max_stack_depth = 0
        nop_count = 0

        for (x, y), target in zip(probe_inputs, probe_targets):
            ok, val, stack, _, _, nop_count = execute_stack_program(
                prefix_tokens, x, y, require_halt=False
            )
            if not stack and not ok:
                return 0.0
            max_stack_depth = max(max_stack_depth, len(stack))
            if ok and val is not None and abs(val - target) <= 1e-5:
                exact_probe_matches += 1
                closeness_scores.append(1.0)
            else:
                best = 0.0
                for sv in stack:
                    err = abs(sv - target) / (1.0 + abs(target))
                    best = max(best, 1.0 / (1.0 + err))
                closeness_scores.append(best)

        mean_close = float(np.mean(closeness_scores))
        if has_halt:
            if exact_probe_matches == len(probe_inputs):
                return float(max(0.88, 1.0 - 0.015 * nop_count))
            return float(0.15 * mean_close)

        if exact_probe_matches == len(probe_inputs) and max_stack_depth == 1:
            score = 0.85 - 0.02 * nop_count
        else:
            depth_penalty = 0.06 * max(0, max_stack_depth - 3)
            nop_penalty = 0.03 * nop_count
            score = 0.12 + 0.58 * mean_close - depth_penalty - nop_penalty
        return float(np.clip(score, 0.0, 0.99))


# =============================================================================
# Environment 2: CountdownArithmeticEnv (Reverse-Polish Arithmetic Synthesis)
# =============================================================================

COUNTDOWN_VOCAB: tuple[str, ...] = (
    "NUM_0",
    "NUM_1",
    "NUM_2",
    "NUM_3",
    "ADD",
    "SUB",
    "MUL",
    "NOP",
    "HALT",
)
COUNTDOWN_OP = {name: idx for idx, name in enumerate(COUNTDOWN_VOCAB)}


def execute_countdown_rpn(
    tokens: Sequence[int],
    numbers: Sequence[int],
    *,
    require_halt: bool = True,
    clamp: int = 10_000_000,
) -> tuple[bool, int | None, list[int], int, int, int, int]:
    """Deterministically evaluate a Countdown RPN expression.

    Enforces authentic Countdown rules: each operand ``NUM_i`` may be used at
    most once and must reference an existing index ``i < len(numbers)``.
    """
    stack: list[int] = []
    used_mask = 0
    effective_len = 0
    total_len = 0
    nop_count = 0
    halted = False
    n_nums = len(numbers)

    for raw_tok in tokens:
        tok = int(raw_tok)
        total_len += 1
        if 0 <= tok <= 3:
            if tok >= n_nums or (used_mask & (1 << tok)):
                return False, None, stack, effective_len, total_len, nop_count, used_mask
            used_mask |= 1 << tok
            stack.append(int(numbers[tok]))
            effective_len += 1
        elif tok == 4:  # ADD
            if len(stack) < 2:
                return False, None, stack, effective_len, total_len, nop_count, used_mask
            b = stack.pop()
            a = stack.pop()
            val = a + b
            if abs(val) > clamp:
                return False, None, stack, effective_len, total_len, nop_count, used_mask
            stack.append(val)
            effective_len += 1
        elif tok == 5:  # SUB
            if len(stack) < 2:
                return False, None, stack, effective_len, total_len, nop_count, used_mask
            b = stack.pop()
            a = stack.pop()
            val = a - b
            if abs(val) > clamp:
                return False, None, stack, effective_len, total_len, nop_count, used_mask
            stack.append(val)
            effective_len += 1
        elif tok == 6:  # MUL
            if len(stack) < 2:
                return False, None, stack, effective_len, total_len, nop_count, used_mask
            b = stack.pop()
            a = stack.pop()
            val = a * b
            if abs(val) > clamp:
                return False, None, stack, effective_len, total_len, nop_count, used_mask
            stack.append(val)
            effective_len += 1
        elif tok == 7:  # NOP
            nop_count += 1
        elif tok == 8:  # HALT
            halted = True
            break
        else:
            return False, None, stack, effective_len, total_len, nop_count, used_mask

    if require_halt and not halted:
        return False, None, stack, effective_len, total_len, nop_count, used_mask
    if len(stack) != 1:
        return False, None, stack, effective_len, total_len, nop_count, used_mask
    return True, stack[0], stack, effective_len, total_len, nop_count, used_mask


def _build_countdown_features(numbers: tuple[int, ...], target: int) -> np.ndarray:
    """Build purely prompt-side mathematical features for a Countdown puzzle."""
    padded = list(numbers) + [0] * (4 - len(numbers))
    n_count = len(numbers)
    a, b, c, d = [float(v) for v in padded]
    t = float(target)

    # Core normalized operands + target (6 dims)
    base = [a / 10.0, b / 10.0, c / 10.0, d / 10.0, t / 50.0, float(n_count) / 4.0]

    # Exact divisibility indicators (4 dims)
    div_feats = [
        1.0 if (i < n_count and numbers[i] != 0 and target % numbers[i] == 0) else 0.0
        for i in range(4)
    ]

    # Pairwise arithmetic signature features (purely from prompt operands & target)
    pair_feats: list[float] = []
    # Check key 3-operand algebraic invariants against target (purely observational)
    vals = [float(v) for v in numbers]
    # Closeness of T to sums/products of available operands
    s_all = sum(vals)
    p_all = float(np.prod(vals))
    pair_feats.append(float(np.exp(-abs(s_all - t) / 4.0)))
    pair_feats.append(float(np.tanh((t - s_all) / 15.0)))
    pair_feats.append(float(np.exp(-abs(p_all - t) / 10.0)))
    # For each operand i, closeness of T +- num_i to product/sum of remaining 2 operands
    for i in range(3):
        if i < n_count and n_count >= 3:
            others = [vals[j] for j in range(3) if j != i]
            o_sum = others[0] + others[1]
            o_prod = others[0] * others[1]
            o_diff = others[0] - others[1]
            ni = vals[i]
            pair_feats.extend(
                [
                    float(np.exp(-abs((o_prod + ni) - t) / 3.0)),
                    float(np.exp(-abs((o_prod - ni) - t) / 3.0)),
                    float(np.exp(-abs((o_sum * ni) - t) / 4.0)),
                    float(np.exp(-abs((o_diff * ni) - t) / 4.0)),
                ]
            )
        else:
            pair_feats.extend([0.0, 0.0, 0.0, 0.0])

    # Total dims: 6 + 4 + 3 + 12 = 25
    return np.array(base + div_feats + pair_feats, dtype=np.float64)


class CountdownArithmeticEnv(ReasoningEnv):
    """Countdown Reverse-Polish Arithmetic Synthesis Environment.

    Given 3–4 integers and a target integer, the policy emits an RPN token
    sequence using each operand at most once. Verified by an exact stack VM.
    """

    def __init__(
        self,
        n_train: int = 48,
        n_eval: int = 24,
        max_len: int = 10,
        seed: int = 2026,
    ) -> None:
        self.name = "CountdownArithmeticEnv"
        self.vocab = COUNTDOWN_VOCAB
        self.nop_id = COUNTDOWN_OP["NOP"]
        self.halt_id = COUNTDOWN_OP["HALT"]
        self.max_len = max_len
        self.feature_dim = 25

        rng = np.random.default_rng(seed)
        # Canonical 3-operand RPN templates over (NUM_0, NUM_1, NUM_2)
        templates: list[tuple[str, tuple[str, ...]]] = [
            ("(a+b)+c", ("NUM_0", "NUM_1", "ADD", "NUM_2", "ADD", "HALT")),
            ("(a*b)+c", ("NUM_0", "NUM_1", "MUL", "NUM_2", "ADD", "HALT")),
            ("(a*b)-c", ("NUM_0", "NUM_1", "MUL", "NUM_2", "SUB", "HALT")),
            ("(a+b)*c", ("NUM_0", "NUM_1", "ADD", "NUM_2", "MUL", "HALT")),
            ("(a-b)*c", ("NUM_0", "NUM_1", "SUB", "NUM_2", "MUL", "HALT")),
            ("(b*c)+a", ("NUM_1", "NUM_2", "MUL", "NUM_0", "ADD", "HALT")),
            ("(b*c)-a", ("NUM_1", "NUM_2", "MUL", "NUM_0", "SUB", "HALT")),
            ("(a*c)+b", ("NUM_0", "NUM_2", "MUL", "NUM_1", "ADD", "HALT")),
            ("(a*c)-b", ("NUM_0", "NUM_2", "MUL", "NUM_1", "SUB", "HALT")),
            ("(b+c)*a", ("NUM_1", "NUM_2", "ADD", "NUM_0", "MUL", "HALT")),
            ("(a+c)*b", ("NUM_0", "NUM_2", "ADD", "NUM_1", "MUL", "HALT")),
            ("(a*b)*c", ("NUM_0", "NUM_1", "MUL", "NUM_2", "MUL", "HALT")),
        ]

        seen: set[tuple[tuple[int, ...], int]] = set()
        all_tasks: list[ReasoningTask] = []
        total_needed = n_train + n_eval

        idx = 0
        while len(all_tasks) < total_needed:
            tmpl_name, ref_names = templates[idx % len(templates)]
            idx += 1
            nums = tuple(int(v) for v in rng.choice(np.arange(2, 10), size=3, replace=False))
            ref_toks = self.encode(ref_names)
            ok, target, _, _, _, _, _ = execute_countdown_rpn(ref_toks, nums, require_halt=True)
            if not ok or target is None or target <= 0 or target > 120:
                continue
            key = (nums, int(target))
            if key in seen:
                continue
            seen.add(key)
            feats = _build_countdown_features(nums, int(target))
            task = ReasoningTask(
                task_id=f"cd_{len(all_tasks):03d}",
                name=f"{nums} -> {target} ({tmpl_name})",
                features=feats,
                reference_tokens=ref_toks,
                metadata={"numbers": nums, "target": int(target)},
                difficulty=2,
            )
            res = self.verify(task, ref_toks)
            assert res.solved
            all_tasks.append(task)

        # Deterministic stratified split (disjoint number-target pairs)
        perm = rng.permutation(len(all_tasks))
        self.train_tasks = [all_tasks[int(i)] for i in perm[:n_train]]
        self.eval_tasks = [all_tasks[int(i)] for i in perm[n_train : n_train + n_eval]]

    def verify(self, task: ReasoningTask, tokens: Sequence[int]) -> VerificationResult:
        """Exact RPN stack verification against target integer."""
        numbers: tuple[int, ...] = task.metadata["numbers"]
        target: int = task.metadata["target"]
        ok, val, _, eff_len, tot_len, nop_cnt, _ = execute_countdown_rpn(
            tokens, numbers, require_halt=True
        )
        solved = bool(ok and val is not None and val == target)
        return VerificationResult(
            solved=solved,
            reward=1.0 if solved else 0.0,
            valid_syntax=bool(ok),
            effective_len=eff_len,
            total_len=tot_len,
            nop_count=nop_cnt,
            canonical_output=int(val) if (ok and val is not None) else None,
        )

    def process_reward(self, task: ReasoningTask, prefix_tokens: Sequence[int]) -> float:
        """Step-level PRM oracle scoring valid partial RPN states by closeness to target."""
        if not prefix_tokens:
            return 0.0
        numbers: tuple[int, ...] = task.metadata["numbers"]
        target: int = task.metadata["target"]
        has_halt = self.halt_id in prefix_tokens

        ok, val, stack, _, _, nop_cnt, _ = execute_countdown_rpn(
            prefix_tokens, numbers, require_halt=False
        )
        if not stack and not ok:
            return 0.0
        if has_halt:
            if ok and val == target:
                return float(max(0.88, 1.0 - 0.015 * nop_cnt))
            if ok and val is not None:
                return float(0.2 / (1.0 + abs(val - target) / 10.0))
            return 0.0

        if ok and val == target and len(stack) == 1:
            return float(max(0.7, 0.88 - 0.02 * nop_cnt))
        best_close = max(1.0 / (1.0 + abs(v - target) / 10.0) for v in stack)
        score = 0.15 + 0.55 * best_close - 0.03 * nop_cnt
        return float(np.clip(score, 0.0, 0.99))


# =============================================================================
# Environment 3: LogicCircuitEnv (Full Truth-Table Boolean Synthesis)
# =============================================================================

LOGIC_VOCAB: tuple[str, ...] = (
    "VAR_A",
    "VAR_B",
    "VAR_C",
    "NOT",
    "AND",
    "OR",
    "XOR",
    "DUP",
    "NOP",
    "HALT",
)
LOGIC_OP = {name: idx for idx, name in enumerate(LOGIC_VOCAB)}

# 8-bit truth-table masks over (A, B, C) in {0, 1}^3 (index = 4*a + 2*b + c)
MASK_A = 0b11110000  # 240: a=1 for indices 4..7
MASK_B = 0b11001100  # 204: b=1 for indices 2,3,6,7
MASK_C = 0b10101010  # 170: c=1 for odd indices
MASK_ALL = 0b11111111


def execute_logic_circuit(
    tokens: Sequence[int],
    *,
    require_halt: bool = True,
) -> tuple[bool, int | None, list[int], int, int, int]:
    """Execute a stack-based Boolean circuit over all 8 truth-table rows at once."""
    stack: list[int] = []
    effective_len = 0
    total_len = 0
    nop_count = 0
    halted = False

    for raw_tok in tokens:
        tok = int(raw_tok)
        total_len += 1
        if tok == 0:  # VAR_A
            stack.append(MASK_A)
            effective_len += 1
        elif tok == 1:  # VAR_B
            stack.append(MASK_B)
            effective_len += 1
        elif tok == 2:  # VAR_C
            stack.append(MASK_C)
            effective_len += 1
        elif tok == 3:  # NOT
            if not stack:
                return False, None, stack, effective_len, total_len, nop_count
            stack[-1] = (~stack[-1]) & MASK_ALL
            effective_len += 1
        elif tok == 4:  # AND
            if len(stack) < 2:
                return False, None, stack, effective_len, total_len, nop_count
            b = stack.pop()
            a = stack.pop()
            stack.append((a & b) & MASK_ALL)
            effective_len += 1
        elif tok == 5:  # OR
            if len(stack) < 2:
                return False, None, stack, effective_len, total_len, nop_count
            b = stack.pop()
            a = stack.pop()
            stack.append((a | b) & MASK_ALL)
            effective_len += 1
        elif tok == 6:  # XOR
            if len(stack) < 2:
                return False, None, stack, effective_len, total_len, nop_count
            b = stack.pop()
            a = stack.pop()
            stack.append((a ^ b) & MASK_ALL)
            effective_len += 1
        elif tok == 7:  # DUP
            if not stack:
                return False, None, stack, effective_len, total_len, nop_count
            stack.append(stack[-1])
            effective_len += 1
        elif tok == 8:  # NOP
            nop_count += 1
        elif tok == 9:  # HALT
            halted = True
            break
        else:
            return False, None, stack, effective_len, total_len, nop_count

    if require_halt and not halted:
        return False, None, stack, effective_len, total_len, nop_count
    if len(stack) != 1:
        return False, None, stack, effective_len, total_len, nop_count
    return True, stack[0], stack, effective_len, total_len, nop_count


def _build_logic_features(
    target_mask: int, channel_scale: float = 1.0
) -> np.ndarray:
    """Symmetric truth-table specification features plus Walsh/gate correlations."""
    bits = np.array(
        [channel_scale if (target_mask & (1 << i)) else -channel_scale for i in range(8)],
        dtype=np.float64,
    )
    popcount = float(bin(target_mask).count("1")) / 8.0
    corrs = []
    for basis in (
        MASK_A,
        MASK_B,
        MASK_C,
        MASK_A ^ MASK_B,
        MASK_B ^ MASK_C,
        MASK_A ^ MASK_C,
        MASK_A & MASK_B,
        MASK_B & MASK_C,
        MASK_A & MASK_C,
    ):
        agree = 8 - bin((target_mask ^ basis) & MASK_ALL).count("1")
        corrs.append((agree - 4.0) / 4.0)
    return np.concatenate([bits, np.array([popcount] + corrs, dtype=np.float64)])


_LOGIC_TASK_SPECS: list[tuple[str, tuple[str, ...]]] = [
    ("A AND B", ("VAR_A", "VAR_B", "AND", "HALT")),
    ("A OR B", ("VAR_A", "VAR_B", "OR", "HALT")),
    ("A XOR B", ("VAR_A", "VAR_B", "XOR", "HALT")),
    ("B AND C", ("VAR_B", "VAR_C", "AND", "HALT")),
    ("B OR C", ("VAR_B", "VAR_C", "OR", "HALT")),
    ("B XOR C", ("VAR_B", "VAR_C", "XOR", "HALT")),
    ("A AND C", ("VAR_A", "VAR_C", "AND", "HALT")),
    ("A OR C", ("VAR_A", "VAR_C", "OR", "HALT")),
    ("A XOR C", ("VAR_A", "VAR_C", "XOR", "HALT")),
    ("NOT (A AND B)", ("VAR_A", "VAR_B", "AND", "NOT", "HALT")),
    ("NOT (A OR B)", ("VAR_A", "VAR_B", "OR", "NOT", "HALT")),
    ("NOT (A XOR B)", ("VAR_A", "VAR_B", "XOR", "NOT", "HALT")),
    ("A AND NOT B", ("VAR_A", "VAR_B", "NOT", "AND", "HALT")),
    ("NOT A AND B", ("VAR_A", "NOT", "VAR_B", "AND", "HALT")),
    ("A OR NOT B", ("VAR_A", "VAR_B", "NOT", "OR", "HALT")),
    ("(A AND B) OR C", ("VAR_A", "VAR_B", "AND", "VAR_C", "OR", "HALT")),
    ("(A OR B) AND C", ("VAR_A", "VAR_B", "OR", "VAR_C", "AND", "HALT")),
    ("(A XOR B) AND C", ("VAR_A", "VAR_B", "XOR", "VAR_C", "AND", "HALT")),
    ("(A XOR B) OR C", ("VAR_A", "VAR_B", "XOR", "VAR_C", "OR", "HALT")),
    ("A XOR B XOR C", ("VAR_A", "VAR_B", "XOR", "VAR_C", "XOR", "HALT")),
    ("A AND B AND C", ("VAR_A", "VAR_B", "AND", "VAR_C", "AND", "HALT")),
    ("A OR B OR C", ("VAR_A", "VAR_B", "OR", "VAR_C", "OR", "HALT")),
    ("(A AND C) OR B", ("VAR_A", "VAR_C", "AND", "VAR_B", "OR", "HALT")),
    ("(B AND C) XOR A", ("VAR_B", "VAR_C", "AND", "VAR_A", "XOR", "HALT")),
]


class LogicCircuitEnv(ReasoningEnv):
    """Boolean Logic Circuit Synthesis Environment verified over full 8-row truth tables."""

    def __init__(self, max_len: int = 10) -> None:
        self.name = "LogicCircuitEnv"
        self.vocab = LOGIC_VOCAB
        self.nop_id = LOGIC_OP["NOP"]
        self.halt_id = LOGIC_OP["HALT"]
        self.max_len = max_len
        self.feature_dim = 18

        self.train_tasks = []
        self.eval_tasks = []

        for idx, (name, ref_names) in enumerate(_LOGIC_TASK_SPECS):
            ref_toks = self.encode(ref_names)
            ok, target_mask, _, _, _, _ = execute_logic_circuit(ref_toks, require_halt=True)
            assert ok and target_mask is not None

            train_task = ReasoningTask(
                task_id=f"logic_tr_{idx:02d}",
                name=name,
                features=_build_logic_features(target_mask, channel_scale=1.0),
                reference_tokens=ref_toks,
                metadata={"target_mask": int(target_mask)},
                difficulty=1 if len(ref_toks) <= 4 else 2,
            )
            assert self.verify(train_task, ref_toks).solved
            self.train_tasks.append(train_task)

            eval_task = ReasoningTask(
                task_id=f"logic_ev_{idx:02d}",
                name=name,
                features=_build_logic_features(target_mask, channel_scale=0.9),
                reference_tokens=ref_toks,
                metadata={"target_mask": int(target_mask)},
                difficulty=1 if len(ref_toks) <= 4 else 2,
            )
            assert self.verify(eval_task, ref_toks).solved
            self.eval_tasks.append(eval_task)

    def verify(self, task: ReasoningTask, tokens: Sequence[int]) -> VerificationResult:
        """Exact verification over all 8 Boolean input assignments."""
        target_mask: int = task.metadata["target_mask"]
        ok, val, _, eff_len, tot_len, nop_cnt = execute_logic_circuit(tokens, require_halt=True)
        solved = bool(ok and val is not None and val == target_mask)
        return VerificationResult(
            solved=solved,
            reward=1.0 if solved else 0.0,
            valid_syntax=bool(ok),
            effective_len=eff_len,
            total_len=tot_len,
            nop_count=nop_cnt,
            canonical_output=int(val) if (ok and val is not None) else None,
        )

    def process_reward(self, task: ReasoningTask, prefix_tokens: Sequence[int]) -> float:
        """Step-level PRM oracle via maximum Hamming agreement on the 8-row truth table."""
        if not prefix_tokens:
            return 0.0
        target_mask: int = task.metadata["target_mask"]
        has_halt = self.halt_id in prefix_tokens

        ok, val, stack, _, _, nop_cnt = execute_logic_circuit(prefix_tokens, require_halt=False)
        if not stack and not ok:
            return 0.0
        if has_halt:
            if ok and val == target_mask:
                return float(max(0.88, 1.0 - 0.015 * nop_cnt))
            if ok and val is not None:
                agree = (8 - bin((val ^ target_mask) & MASK_ALL).count("1")) / 8.0
                return float(0.2 * agree)
            return 0.0

        if ok and val == target_mask and len(stack) == 1:
            return float(max(0.7, 0.88 - 0.02 * nop_cnt))
        best_agree = max(
            (8 - bin((sv ^ target_mask) & MASK_ALL).count("1")) / 8.0 for sv in stack
        )
        score = 0.10 + 0.65 * best_agree - 0.03 * nop_cnt
        return float(np.clip(score, 0.0, 0.99))
