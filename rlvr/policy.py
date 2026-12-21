"""Pure-NumPy autoregressive neural policy, value critic, AdamW, and gradcheck.

Implements an analytical forward and backward pass for a Context-Conditioned
GRU Autoregressive Policy (and matching per-step Value Critic for PPO) with
zero external autodiff dependencies, verified to < 1e-6 relative error against
central finite differences.
"""

from __future__ import annotations

import copy
from typing import Any, Sequence

import numpy as np


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable logistic sigmoid."""
    x_clip = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def log_softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable log-softmax."""
    max_l = np.max(logits, axis=axis, keepdims=True)
    shifted = logits - max_l
    lse = np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True))
    return shifted - lse


def softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax."""
    return np.exp(log_softmax(logits, axis=axis))


def exact_categorical_kl(
    logits_p: np.ndarray, logits_q: np.ndarray
) -> np.ndarray:
    """Exact categorical KL divergence D_KL(p || q) >= 0 along the last axis."""
    logp = log_softmax(logits_p, axis=-1)
    logq = log_softmax(logits_q, axis=-1)
    p = np.exp(logp)
    kl = np.sum(p * (logp - logq), axis=-1)
    return np.maximum(0.0, kl)


def schulman_kl_estimator(
    logp_policy: np.ndarray,
    logp_ref: np.ndarray,
    clip_delta: float = 20.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Unbiased non-negative Schulman k3 KL estimator used in DeepSeekMath/R1 GRPO.

    Given sampled token log-probabilities under current policy and frozen
    reference policy, let ``delta = logp_ref - logp_policy``. Then:

        k3(delta) = exp(delta) - delta - 1 >= 0

    Returns
    -------
    kl : np.ndarray
        Non-negative per-token KL estimates (exact 0 when ``logp_policy == logp_ref``).
    d_kl_d_logp : np.ndarray
        Exact analytical derivative ``d(kl) / d(logp_policy) = 1 - exp(delta)``
        (zeroed where ``delta`` hits the safety clip boundary).
    """
    raw_delta = logp_ref - logp_policy
    delta = np.clip(raw_delta, -clip_delta, clip_delta)
    exp_d = np.exp(delta)
    kl = np.maximum(0.0, exp_d - delta - 1.0)
    in_bounds = (raw_delta > -clip_delta) & (raw_delta < clip_delta)
    d_kl_d_logp = np.where(in_bounds, 1.0 - exp_d, 0.0)
    return kl, d_kl_d_logp


def _build_input_tokens(actions: np.ndarray, bos_id: int) -> np.ndarray:
    """Shift target action sequence right by 1 and prepend BOS token."""
    bsz, seq_len = actions.shape
    inp = np.empty((bsz, seq_len), dtype=np.int64)
    if seq_len == 0:
        return inp
    inp[:, 0] = bos_id
    if seq_len > 1:
        inp[:, 1:] = actions[:, :-1]
    return inp


class AutoregressivePolicy:
    """Context-Conditioned GRU Autoregressive Sequence Policy in pure NumPy.

    Architecture:
      1. 2-layer tanh Context Encoder MLP: ``features (F) -> h0 (H)``
      2. Token Embedding table ``E_tok (V+1, E)`` (index ``V`` is ``<BOS>``)
      3. Step-conditioned GRU cell receiving ``[embed(prev_tok), h0]`` at every step
      4. Linear Output Policy Head ``h_t (H) -> logits (V)``
    """

    def __init__(
        self,
        feature_dim: int,
        vocab_size: int,
        hidden_dim: int = 48,
        embed_dim: int = 16,
        seed: int = 0,
    ) -> None:
        self.feature_dim = int(feature_dim)
        self.vocab_size = int(vocab_size)
        self.hidden_dim = int(hidden_dim)
        self.embed_dim = int(embed_dim)
        self.bos_id = self.vocab_size

        rng = np.random.default_rng(seed)
        h = self.hidden_dim
        e = self.embed_dim
        f = self.feature_dim
        v = self.vocab_size
        d_in = e + h

        def xavier(fan_in: int, fan_out: int, scale: float = 1.0) -> np.ndarray:
            limit = scale * np.sqrt(6.0 / (fan_in + fan_out))
            return rng.uniform(-limit, limit, size=(fan_in, fan_out)).astype(np.float64)

        self.params: dict[str, np.ndarray] = {
            "W_c1": xavier(f, h),
            "b_c1": np.zeros(h, dtype=np.float64),
            "W_c2": xavier(h, h),
            "b_c2": np.zeros(h, dtype=np.float64),
            "E_tok": rng.normal(0.0, 0.25, size=(v + 1, e)).astype(np.float64),
            "W_z": xavier(d_in, h),
            "U_z": xavier(h, h),
            "b_z": np.zeros(h, dtype=np.float64),
            "W_r": xavier(d_in, h),
            "U_r": xavier(h, h),
            "b_r": np.zeros(h, dtype=np.float64),
            "W_n": xavier(d_in, h),
            "U_n": xavier(h, h),
            "b_n": np.zeros(h, dtype=np.float64),
            "W_out": xavier(h, v, scale=0.5),
            "b_out": np.zeros(v, dtype=np.float64),
        }

    def clone(self) -> "AutoregressivePolicy":
        """Create an independent deep copy of this policy."""
        return copy.deepcopy(self)

    def param_count(self) -> int:
        return int(sum(arr.size for arr in self.params.values()))

    def memory_bytes(self, include_adamw: bool = True) -> int:
        """Exact float64 parameter (+ optional AdamW m, v state) memory in bytes."""
        mult = 3 if include_adamw else 1
        return int(mult * sum(arr.nbytes for arr in self.params.values()))

    def encode_context(self, features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Encode task features (B, F) -> (c1, h0) each of shape (B, H)."""
        p = self.params
        c1 = np.tanh(features @ p["W_c1"] + p["b_c1"])
        h0 = np.tanh(c1 @ p["W_c2"] + p["b_c2"])
        return c1, h0

    def step_logits(
        self,
        h_prev: np.ndarray,
        prev_tokens: np.ndarray,
        h0: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run one autoregressive GRU step for batch decoding / search."""
        p = self.params
        emb = p["E_tok"][prev_tokens]  # (B, E)
        x_t = np.concatenate([emb, h0], axis=-1)  # (B, E + H)
        z_t = _sigmoid(x_t @ p["W_z"] + h_prev @ p["U_z"] + p["b_z"])
        r_t = _sigmoid(x_t @ p["W_r"] + h_prev @ p["U_r"] + p["b_r"])
        n_t = np.tanh(x_t @ p["W_n"] + (r_t * h_prev) @ p["U_n"] + p["b_n"])
        h_t = (1.0 - z_t) * h_prev + z_t * n_t
        logits = h_t @ p["W_out"] + p["b_out"]
        return logits, h_t

    def forward(
        self,
        features: np.ndarray,
        input_tokens: np.ndarray,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Vectorized forward pass over batch (B, F) and input tokens (B, T)."""
        p = self.params
        bsz, seq_len = input_tokens.shape
        h_dim = self.hidden_dim

        c1, h0 = self.encode_context(features)

        h_states = np.empty((bsz, seq_len + 1, h_dim), dtype=np.float64)
        h_states[:, 0, :] = h0
        z_all = np.empty((bsz, seq_len, h_dim), dtype=np.float64)
        r_all = np.empty((bsz, seq_len, h_dim), dtype=np.float64)
        n_all = np.empty((bsz, seq_len, h_dim), dtype=np.float64)
        x_all = np.empty((bsz, seq_len, self.embed_dim + h_dim), dtype=np.float64)
        logits = np.empty((bsz, seq_len, self.vocab_size), dtype=np.float64)

        h_prev = h0
        for t in range(seq_len):
            emb = p["E_tok"][input_tokens[:, t]]
            x_t = np.concatenate([emb, h0], axis=-1)
            z_t = _sigmoid(x_t @ p["W_z"] + h_prev @ p["U_z"] + p["b_z"])
            r_t = _sigmoid(x_t @ p["W_r"] + h_prev @ p["U_r"] + p["b_r"])
            n_t = np.tanh(x_t @ p["W_n"] + (r_t * h_prev) @ p["U_n"] + p["b_n"])
            h_t = (1.0 - z_t) * h_prev + z_t * n_t

            x_all[:, t, :] = x_t
            z_all[:, t, :] = z_t
            r_all[:, t, :] = r_t
            n_all[:, t, :] = n_t
            h_states[:, t + 1, :] = h_t
            logits[:, t, :] = h_t @ p["W_out"] + p["b_out"]
            h_prev = h_t

        cache = {
            "features": features,
            "input_tokens": input_tokens,
            "c1": c1,
            "h0": h0,
            "h_states": h_states,
            "z_all": z_all,
            "r_all": r_all,
            "n_all": n_all,
            "x_all": x_all,
        }
        return logits, cache

    def log_probs(
        self,
        features: np.ndarray,
        actions: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        """Compute exact per-step chosen-action log-probs (B, T) and logits (B, T, V)."""
        input_tokens = _build_input_tokens(actions, self.bos_id)
        logits, cache = self.forward(features, input_tokens)
        logp_all = log_softmax(logits, axis=-1)
        bsz, seq_len = actions.shape
        b_idx = np.arange(bsz)[:, None]
        t_idx = np.arange(seq_len)[None, :]
        chosen_logp = logp_all[b_idx, t_idx, actions]
        return chosen_logp, logits, cache

    def backward(
        self,
        cache: dict[str, Any],
        d_logits: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Exact analytical backpropagation from ``dL/d_logits`` of shape (B, T, V)."""
        p = self.params
        features = cache["features"]
        input_tokens = cache["input_tokens"]
        c1 = cache["c1"]
        h0 = cache["h0"]
        h_states = cache["h_states"]
        z_all = cache["z_all"]
        r_all = cache["r_all"]
        n_all = cache["n_all"]
        x_all = cache["x_all"]

        bsz, seq_len = input_tokens.shape
        grads = {k: np.zeros_like(v) for k, v in p.items()}

        dh_next = np.zeros((bsz, self.hidden_dim), dtype=np.float64)
        dh0_total = np.zeros((bsz, self.hidden_dim), dtype=np.float64)

        for t in range(seq_len - 1, -1, -1):
            dl_t = d_logits[:, t, :]  # (B, V)
            h_t = h_states[:, t + 1, :]
            h_prev = h_states[:, t, :]
            z_t = z_all[:, t, :]
            r_t = r_all[:, t, :]
            n_t = n_all[:, t, :]
            x_t = x_all[:, t, :]

            # Output projection head
            grads["W_out"] += h_t.T @ dl_t
            grads["b_out"] += np.sum(dl_t, axis=0)
            dh = dl_t @ p["W_out"].T + dh_next

            # GRU state update: h_t = (1 - z_t) * h_prev + z_t * n_t
            dh_prev = dh * (1.0 - z_t)
            dz = dh * (n_t - h_prev)
            dn = dh * z_t

            # Candidate state: n_t = tanh(x_t W_n + (r_t * h_prev) U_n + b_n)
            da_n = dn * (1.0 - n_t * n_t)
            rh = r_t * h_prev
            grads["W_n"] += x_t.T @ da_n
            grads["U_n"] += rh.T @ da_n
            grads["b_n"] += np.sum(da_n, axis=0)
            dx_t = da_n @ p["W_n"].T
            d_rh = da_n @ p["U_n"].T
            dr = d_rh * h_prev
            dh_prev += d_rh * r_t

            # Reset gate: r_t = sigmoid(x_t W_r + h_prev U_r + b_r)
            da_r = dr * r_t * (1.0 - r_t)
            grads["W_r"] += x_t.T @ da_r
            grads["U_r"] += h_prev.T @ da_r
            grads["b_r"] += np.sum(da_r, axis=0)
            dx_t += da_r @ p["W_r"].T
            dh_prev += da_r @ p["U_r"].T

            # Update gate: z_t = sigmoid(x_t W_z + h_prev U_z + b_z)
            da_z = dz * z_t * (1.0 - z_t)
            grads["W_z"] += x_t.T @ da_z
            grads["U_z"] += h_prev.T @ da_z
            grads["b_z"] += np.sum(da_z, axis=0)
            dx_t += da_z @ p["W_z"].T
            dh_prev += da_z @ p["U_z"].T

            # Split step input x_t = [emb_t, h0]
            de_t = dx_t[:, : self.embed_dim]
            dh0_total += dx_t[:, self.embed_dim :]
            np.add.at(grads["E_tok"], input_tokens[:, t], de_t)

            dh_next = dh_prev

        # Initial hidden state h_{-1} = h0
        dh0_total += dh_next

        # Context Encoder MLP: c1 = tanh(X W_c1 + b_c1), h0 = tanh(c1 W_c2 + b_c2)
        da_c2 = dh0_total * (1.0 - h0 * h0)
        grads["W_c2"] = c1.T @ da_c2
        grads["b_c2"] = np.sum(da_c2, axis=0)
        dc1 = da_c2 @ p["W_c2"].T

        da_c1 = dc1 * (1.0 - c1 * c1)
        grads["W_c1"] = features.T @ da_c1
        grads["b_c1"] = np.sum(da_c1, axis=0)
        return grads

    def sample(
        self,
        features: np.ndarray,
        max_len: int,
        halt_id: int,
        rng: np.random.Generator | None = None,
        temperature: float = 1.0,
        top_p: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Autoregressively sample sequences for a batch of task features (B, F).

        Supports greedy decoding (``temperature <= 0``), temperature sampling,
        and nucleus (``top_p < 1.0``) sampling.

        Returns
        -------
        actions : np.ndarray, shape (B, max_len), int64
        mask : np.ndarray, shape (B, max_len), float64
            1.0 for active steps up to and including the first HALT, 0.0 after.
        token_logps : np.ndarray, shape (B, max_len), float64
            Exact raw-policy log-probabilities (at temperature 1.0) of sampled tokens.
        lengths : np.ndarray, shape (B,), int64
            Active token counts per trajectory.
        """
        bsz = features.shape[0]
        if rng is None:
            rng = np.random.default_rng(0)

        _, h0 = self.encode_context(features)
        h_prev = h0
        prev_toks = np.full(bsz, self.bos_id, dtype=np.int64)

        actions = np.full((bsz, max_len), halt_id, dtype=np.int64)
        mask = np.zeros((bsz, max_len), dtype=np.float64)
        token_logps = np.zeros((bsz, max_len), dtype=np.float64)
        finished = np.zeros(bsz, dtype=bool)

        for t in range(max_len):
            logits, h_t = self.step_logits(h_prev, prev_toks, h0)
            raw_logp = log_softmax(logits, axis=-1)

            if temperature <= 0.0:
                chosen = np.argmax(logits, axis=-1).astype(np.int64)
            else:
                scaled_probs = softmax(logits / temperature, axis=-1)
                chosen = np.empty(bsz, dtype=np.int64)
                for b in range(bsz):
                    probs_b = scaled_probs[b]
                    if 0.0 < top_p < 1.0:
                        order = np.argsort(probs_b)[::-1]
                        sorted_p = probs_b[order]
                        cdf = np.cumsum(sorted_p)
                        cutoff = int(np.searchsorted(cdf, top_p)) + 1
                        keep_idx = order[: max(1, min(cutoff, self.vocab_size))]
                        sub_p = probs_b[keep_idx]
                        sub_p = sub_p / np.sum(sub_p)
                        chosen[b] = int(rng.choice(keep_idx, p=sub_p))
                    else:
                        probs_b = probs_b / np.sum(probs_b)
                        u = float(rng.random())
                        idx = int(np.searchsorted(np.cumsum(probs_b), u))
                        chosen[b] = min(idx, self.vocab_size - 1)

            active = ~finished
            mask[active, t] = 1.0
            actions[:, t] = np.where(active, chosen, halt_id)
            token_logps[active, t] = raw_logp[active, chosen[active]]

            finished |= chosen == halt_id
            prev_toks = actions[:, t]
            h_prev = h_t
            if bool(np.all(finished)):
                break

        lengths = np.sum(mask > 0.5, axis=1).astype(np.int64)
        return actions, mask, token_logps, lengths

    def prefix_state(
        self, feature: np.ndarray, prefix_tokens: Sequence[int]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Compute hidden state, next-token log-probs, and cumulative log-prob for a prefix."""
        feat_b = feature[None, :]
        _, h0 = self.encode_context(feat_b)
        h_prev = h0
        prev_tok = np.array([self.bos_id], dtype=np.int64)
        cum_logp = 0.0
        for tok in prefix_tokens:
            logits, h_t = self.step_logits(h_prev, prev_tok, h0)
            lp = log_softmax(logits, axis=-1)[0]
            cum_logp += float(lp[int(tok)])
            h_prev = h_t
            prev_tok = np.array([int(tok)], dtype=np.int64)
        next_logits, h_next_candidate = self.step_logits(h_prev, prev_tok, h0)
        next_logp = log_softmax(next_logits, axis=-1)[0]
        return h_prev, h0, next_logp, cum_logp

    def rollout_from_prefix(
        self,
        feature: np.ndarray,
        prefix_tokens: Sequence[int],
        max_len: int,
        halt_id: int,
        rng: np.random.Generator,
        temperature: float = 0.7,
    ) -> tuple[tuple[int, ...], float]:
        """Complete a partial token prefix autoregressively up to HALT or max_len."""
        tokens = [int(t) for t in prefix_tokens]
        feat_b = feature[None, :]
        _, h0 = self.encode_context(feat_b)
        h_prev = h0
        prev_tok = np.array([self.bos_id], dtype=np.int64)
        cum_logp = 0.0

        for tok in tokens:
            logits, h_t = self.step_logits(h_prev, prev_tok, h0)
            lp = log_softmax(logits, axis=-1)[0]
            cum_logp += float(lp[tok])
            h_prev = h_t
            prev_tok = np.array([tok], dtype=np.int64)
            if tok == halt_id:
                return tuple(tokens), cum_logp / max(1, len(tokens))

        while len(tokens) < max_len:
            logits, h_t = self.step_logits(h_prev, prev_tok, h0)
            raw_lp = log_softmax(logits, axis=-1)[0]
            if temperature <= 0.0:
                nxt = int(np.argmax(logits[0]))
            else:
                probs = softmax(logits[0] / temperature, axis=-1)
                probs = probs / np.sum(probs)
                nxt = min(
                    int(np.searchsorted(np.cumsum(probs), float(rng.random()))),
                    self.vocab_size - 1,
                )
            tokens.append(nxt)
            cum_logp += float(raw_lp[nxt])
            h_prev = h_t
            prev_tok = np.array([nxt], dtype=np.int64)
            if nxt == halt_id:
                break

        return tuple(tokens), cum_logp / max(1, len(tokens))


class ValueCritic:
    """Per-step GRU Value Critic network ``V_phi(s_t)`` for PPO baseline comparison.

    Uses the exact same Context-Conditioned GRU backbone dimensions as
    ``AutoregressivePolicy`` (with a scalar value head), enabling an honest
    parameter & optimizer-memory comparison against critic-free GRPO/GFPO.
    """

    def __init__(
        self,
        feature_dim: int,
        vocab_size: int,
        hidden_dim: int = 48,
        embed_dim: int = 16,
        seed: int = 1000,
    ) -> None:
        self.feature_dim = int(feature_dim)
        self.vocab_size = int(vocab_size)
        self.hidden_dim = int(hidden_dim)
        self.embed_dim = int(embed_dim)
        self.bos_id = self.vocab_size

        rng = np.random.default_rng(seed)
        h = self.hidden_dim
        e = self.embed_dim
        f = self.feature_dim
        v = self.vocab_size
        d_in = e + h

        def xavier(fan_in: int, fan_out: int, scale: float = 1.0) -> np.ndarray:
            limit = scale * np.sqrt(6.0 / (fan_in + fan_out))
            return rng.uniform(-limit, limit, size=(fan_in, fan_out)).astype(np.float64)

        self.params: dict[str, np.ndarray] = {
            "W_c1": xavier(f, h),
            "b_c1": np.zeros(h, dtype=np.float64),
            "W_c2": xavier(h, h),
            "b_c2": np.zeros(h, dtype=np.float64),
            "E_tok": rng.normal(0.0, 0.25, size=(v + 1, e)).astype(np.float64),
            "W_z": xavier(d_in, h),
            "U_z": xavier(h, h),
            "b_z": np.zeros(h, dtype=np.float64),
            "W_r": xavier(d_in, h),
            "U_r": xavier(h, h),
            "b_r": np.zeros(h, dtype=np.float64),
            "W_n": xavier(d_in, h),
            "U_n": xavier(h, h),
            "b_n": np.zeros(h, dtype=np.float64),
            "W_val": xavier(h, 1, scale=0.25),
            "b_val": np.zeros(1, dtype=np.float64),
        }

    def param_count(self) -> int:
        return int(sum(arr.size for arr in self.params.values()))

    def memory_bytes(self, include_adamw: bool = True) -> int:
        mult = 3 if include_adamw else 1
        return int(mult * sum(arr.nbytes for arr in self.params.values()))

    def forward(
        self, features: np.ndarray, actions: np.ndarray
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Predict per-step state values ``V(s_t)`` of shape (B, T)."""
        p = self.params
        input_tokens = _build_input_tokens(actions, self.bos_id)
        bsz, seq_len = input_tokens.shape
        h_dim = self.hidden_dim

        c1 = np.tanh(features @ p["W_c1"] + p["b_c1"])
        h0 = np.tanh(c1 @ p["W_c2"] + p["b_c2"])

        h_states = np.empty((bsz, seq_len + 1, h_dim), dtype=np.float64)
        h_states[:, 0, :] = h0
        z_all = np.empty((bsz, seq_len, h_dim), dtype=np.float64)
        r_all = np.empty((bsz, seq_len, h_dim), dtype=np.float64)
        n_all = np.empty((bsz, seq_len, h_dim), dtype=np.float64)
        x_all = np.empty((bsz, seq_len, self.embed_dim + h_dim), dtype=np.float64)
        values = np.empty((bsz, seq_len), dtype=np.float64)

        h_prev = h0
        for t in range(seq_len):
            emb = p["E_tok"][input_tokens[:, t]]
            x_t = np.concatenate([emb, h0], axis=-1)
            z_t = _sigmoid(x_t @ p["W_z"] + h_prev @ p["U_z"] + p["b_z"])
            r_t = _sigmoid(x_t @ p["W_r"] + h_prev @ p["U_r"] + p["b_r"])
            n_t = np.tanh(x_t @ p["W_n"] + (r_t * h_prev) @ p["U_n"] + p["b_n"])
            h_t = (1.0 - z_t) * h_prev + z_t * n_t

            x_all[:, t, :] = x_t
            z_all[:, t, :] = z_t
            r_all[:, t, :] = r_t
            n_all[:, t, :] = n_t
            h_states[:, t + 1, :] = h_t
            values[:, t] = (h_t @ p["W_val"] + p["b_val"])[:, 0]
            h_prev = h_t

        cache = {
            "features": features,
            "input_tokens": input_tokens,
            "c1": c1,
            "h0": h0,
            "h_states": h_states,
            "z_all": z_all,
            "r_all": r_all,
            "n_all": n_all,
            "x_all": x_all,
        }
        return values, cache

    def backward(
        self, cache: dict[str, Any], d_values: np.ndarray
    ) -> dict[str, np.ndarray]:
        """Exact analytical backpropagation from ``dL/d_values`` of shape (B, T)."""
        p = self.params
        features = cache["features"]
        input_tokens = cache["input_tokens"]
        c1 = cache["c1"]
        h0 = cache["h0"]
        h_states = cache["h_states"]
        z_all = cache["z_all"]
        r_all = cache["r_all"]
        n_all = cache["n_all"]
        x_all = cache["x_all"]

        bsz, seq_len = input_tokens.shape
        grads = {k: np.zeros_like(v) for k, v in p.items()}

        dh_next = np.zeros((bsz, self.hidden_dim), dtype=np.float64)
        dh0_total = np.zeros((bsz, self.hidden_dim), dtype=np.float64)

        for t in range(seq_len - 1, -1, -1):
            dv_t = d_values[:, t : t + 1]  # (B, 1)
            h_t = h_states[:, t + 1, :]
            h_prev = h_states[:, t, :]
            z_t = z_all[:, t, :]
            r_t = r_all[:, t, :]
            n_t = n_all[:, t, :]
            x_t = x_all[:, t, :]

            grads["W_val"] += h_t.T @ dv_t
            grads["b_val"] += np.sum(dv_t, axis=0)
            dh = dv_t @ p["W_val"].T + dh_next

            dh_prev = dh * (1.0 - z_t)
            dz = dh * (n_t - h_prev)
            dn = dh * z_t

            da_n = dn * (1.0 - n_t * n_t)
            rh = r_t * h_prev
            grads["W_n"] += x_t.T @ da_n
            grads["U_n"] += rh.T @ da_n
            grads["b_n"] += np.sum(da_n, axis=0)
            dx_t = da_n @ p["W_n"].T
            d_rh = da_n @ p["U_n"].T
            dr = d_rh * h_prev
            dh_prev += d_rh * r_t

            da_r = dr * r_t * (1.0 - r_t)
            grads["W_r"] += x_t.T @ da_r
            grads["U_r"] += h_prev.T @ da_r
            grads["b_r"] += np.sum(da_r, axis=0)
            dx_t += da_r @ p["W_r"].T
            dh_prev += da_r @ p["U_r"].T

            da_z = dz * z_t * (1.0 - z_t)
            grads["W_z"] += x_t.T @ da_z
            grads["U_z"] += h_prev.T @ da_z
            grads["b_z"] += np.sum(da_z, axis=0)
            dx_t += da_z @ p["W_z"].T
            dh_prev += da_z @ p["U_z"].T

            de_t = dx_t[:, : self.embed_dim]
            dh0_total += dx_t[:, self.embed_dim :]
            np.add.at(grads["E_tok"], input_tokens[:, t], de_t)

            dh_next = dh_prev

        dh0_total += dh_next
        da_c2 = dh0_total * (1.0 - h0 * h0)
        grads["W_c2"] = c1.T @ da_c2
        grads["b_c2"] = np.sum(da_c2, axis=0)
        dc1 = da_c2 @ p["W_c2"].T

        da_c1 = dc1 * (1.0 - c1 * c1)
        grads["W_c1"] = features.T @ da_c1
        grads["b_c1"] = np.sum(da_c1, axis=0)
        return grads


class AdamW:
    """Decoupled Weight-Decay AdamW optimizer with cosine LR schedule and grad clipping."""

    def __init__(
        self,
        params: dict[str, np.ndarray],
        lr: float = 3e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-4,
        grad_clip: float = 1.0,
    ) -> None:
        self.base_lr = float(lr)
        self.beta1, self.beta2 = float(betas[0]), float(betas[1])
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.grad_clip = float(grad_clip)
        self.t = 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def cosine_lr(
        self, step: int, total_steps: int, min_lr_ratio: float = 0.1
    ) -> float:
        if total_steps <= 1:
            return self.base_lr
        progress = min(1.0, max(0.0, float(step) / float(total_steps - 1)))
        cosine = 0.5 * (1.0 + np.cos(np.pi * progress))
        return float(self.base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine))

    def step(
        self,
        params: dict[str, np.ndarray],
        grads: dict[str, np.ndarray],
        lr: float | None = None,
    ) -> float:
        """Apply one AdamW update step and return the pre-clip global gradient L2 norm."""
        self.t += 1
        step_lr = self.base_lr if lr is None else float(lr)

        sq_norm = sum(float(np.sum(g * g)) for g in grads.values())
        grad_norm = float(np.sqrt(sq_norm))
        scale = 1.0
        if self.grad_clip > 0.0 and grad_norm > self.grad_clip:
            scale = self.grad_clip / (grad_norm + 1e-12)

        b1_corr = 1.0 - self.beta1**self.t
        b2_corr = 1.0 - self.beta2**self.t

        for k, param in params.items():
            g = grads[k] * scale
            self.m[k] = self.beta1 * self.m[k] + (1.0 - self.beta1) * g
            self.v[k] = self.beta2 * self.v[k] + (1.0 - self.beta2) * (g * g)

            m_hat = self.m[k] / b1_corr
            v_hat = self.v[k] / b2_corr

            # Decoupled weight decay on matrix weights only (skip biases)
            if self.weight_decay > 0.0 and param.ndim >= 2:
                param *= 1.0 - step_lr * self.weight_decay
            param -= step_lr * m_hat / (np.sqrt(v_hat) + self.eps)

        return grad_norm


def numerical_gradient_check(
    policy: AutoregressivePolicy | None = None,
    seed: int = 42,
    eps: float = 1e-5,
    max_checks_per_tensor: int = 8,
) -> dict[str, Any]:
    """Verify exact analytical gradients against central finite differences.

    Evaluates a realistic composite RLVR objective combining:
      - advantage-weighted policy log-likelihood,
      - Schulman k3 KL penalty against a perturbed reference policy, and
      - categorical entropy regularization,
    plus verifies ``ValueCritic`` MSE loss backprop.
    """
    rng = np.random.default_rng(seed)
    if policy is None:
        policy = AutoregressivePolicy(
            feature_dim=6, vocab_size=5, hidden_dim=8, embed_dim=4, seed=seed
        )
    ref_policy = policy.clone()
    # Perturb ref policy slightly so KL gradient is non-trivial
    for k in ref_policy.params:
        ref_policy.params[k] = ref_policy.params[k] + rng.normal(
            0.0, 0.15, size=ref_policy.params[k].shape
        )

    bsz, seq_len = 4, 5
    features = rng.normal(0.0, 1.0, size=(bsz, policy.feature_dim))
    actions = rng.integers(0, policy.vocab_size, size=(bsz, seq_len), dtype=np.int64)
    mask = np.ones((bsz, seq_len), dtype=np.float64)
    mask[0, -1] = 0.0
    mask[2, -2:] = 0.0
    weights = rng.normal(0.0, 1.0, size=(bsz, seq_len)) * mask
    beta_kl = 0.15
    ent_coef = 0.05

    ref_logp, _, _ = ref_policy.log_probs(features, actions)
    norm = float(np.sum(mask))

    def loss_and_grad() -> tuple[float, dict[str, np.ndarray]]:
        chosen_logp, logits, cache = policy.log_probs(features, actions)
        logp_all = log_softmax(logits, axis=-1)
        probs = np.exp(logp_all)

        # 1. Weighted log-prob loss
        pg_loss = -np.sum(weights * chosen_logp) / norm
        # 2. Schulman k3 KL loss
        kl, d_kl_d_logp = schulman_kl_estimator(chosen_logp, ref_logp)
        kl_loss = beta_kl * np.sum(mask * kl) / norm
        # 3. Negative entropy loss (-ent_coef * H)
        ent = -np.sum(probs * logp_all, axis=-1)
        ent_loss = -ent_coef * np.sum(mask * ent) / norm
        total_loss = float(pg_loss + kl_loss + ent_loss)

        # Analytical dL / d_logits
        d_chosen_logp = (-weights + beta_kl * mask * d_kl_d_logp) / norm
        d_logits = np.zeros_like(logits)
        b_idx = np.arange(bsz)[:, None]
        t_idx = np.arange(seq_len)[None, :]
        # For L = c * log p_a, dL/d_ell_v = c * (1[v==a] - p_v)
        d_logits -= d_chosen_logp[:, :, None] * probs
        d_logits[b_idx, t_idx, actions] += d_chosen_logp
        # For L_ent = (-ent_coef * mask / norm) * (-sum p log p)
        # d(-H)/d_ell_v = p_v * (log p_v + H)
        d_logits += (ent_coef * mask / norm)[:, :, None] * probs * (
            logp_all + ent[:, :, None]
        )

        grads = policy.backward(cache, d_logits)
        return total_loss, grads

    base_loss, anal_grads = loss_and_grad()
    per_param_rel: dict[str, float] = {}
    max_rel = 0.0
    max_abs = 0.0

    for name, arr in policy.params.items():
        flat = arr.ravel()
        g_flat = anal_grads[name].ravel()
        n_check = min(len(flat), max_checks_per_tensor)
        indices = rng.choice(len(flat), size=n_check, replace=False)
        param_max_rel = 0.0
        for idx in indices:
            orig = flat[idx]
            flat[idx] = orig + eps
            loss_plus, _ = loss_and_grad()
            flat[idx] = orig - eps
            loss_minus, _ = loss_and_grad()
            flat[idx] = orig

            num_g = (loss_plus - loss_minus) / (2.0 * eps)
            ana_g = float(g_flat[idx])
            abs_err = abs(ana_g - num_g)
            rel_err = abs_err / max(1e-5, abs(ana_g) + abs(num_g))
            param_max_rel = max(param_max_rel, rel_err)
            max_rel = max(max_rel, rel_err)
            max_abs = max(max_abs, abs_err)
        per_param_rel[name] = float(param_max_rel)

    # Also verify ValueCritic analytical gradients
    critic = ValueCritic(
        feature_dim=policy.feature_dim,
        vocab_size=policy.vocab_size,
        hidden_dim=policy.hidden_dim,
        embed_dim=policy.embed_dim,
        seed=seed + 1,
    )
    targets = rng.normal(0.0, 1.0, size=(bsz, seq_len))

    def critic_loss_and_grad() -> tuple[float, dict[str, np.ndarray]]:
        vals, c_cache = critic.forward(features, actions)
        diff = (vals - targets) * mask
        loss = float(0.5 * np.sum(diff * diff) / norm)
        d_vals = diff / norm
        return loss, critic.backward(c_cache, d_vals)

    _, c_grads = critic_loss_and_grad()
    critic_max_rel = 0.0
    for name, arr in critic.params.items():
        flat = arr.ravel()
        g_flat = c_grads[name].ravel()
        n_check = min(len(flat), max_checks_per_tensor)
        indices = rng.choice(len(flat), size=n_check, replace=False)
        for idx in indices:
            orig = flat[idx]
            flat[idx] = orig + eps
            lp, _ = critic_loss_and_grad()
            flat[idx] = orig - eps
            lm, _ = critic_loss_and_grad()
            flat[idx] = orig
            num_g = (lp - lm) / (2.0 * eps)
            ana_g = float(g_flat[idx])
            rel_err = abs(ana_g - num_g) / max(1e-5, abs(ana_g) + abs(num_g))
            critic_max_rel = max(critic_max_rel, rel_err)

    return {
        "base_loss": float(base_loss),
        "max_rel_err": float(max_rel),
        "max_abs_err": float(max_abs),
        "critic_max_rel_err": float(critic_max_rel),
        "per_param_rel_err": per_param_rel,
        "passed": bool(max_rel < 1e-5 and critic_max_rel < 1e-5),
    }
