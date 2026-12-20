"""Batched NumPy feedforward / Elman-recurrent neural forward kernel (EvoWorld V4.0-alpha P0)."""

from __future__ import annotations

from typing import Sequence
import numpy as np

from ..config import SimulationConfig, effective_neural_dims
from ..environment import Environment
from ..organism import Organism


class BatchedNeuralEvaluator:
    """Vectorized NumPy evaluator supporting feedforward, Elman recurrence, memory slots, and synapse masks.

    Weights are cached contiguously keyed by immutable organism IDs and packed into 3D/2D slabs
    only when the alive organism cohort changes (birth/death), avoiding per-tick weight gathering.
    """

    def __init__(self) -> None:
        self._cached_ids: tuple[int, ...] = ()
        self._w1: np.ndarray | None = None
        self._b1: np.ndarray | None = None
        self._w2: np.ndarray | None = None
        self._b2: np.ndarray | None = None
        self._w_rec: np.ndarray | None = None
        self._w_mem_in: np.ndarray | None = None
        self._w_mem_out: np.ndarray | None = None
        self._prev_hidden: np.ndarray | None = None
        self._internal_memory: np.ndarray | None = None
        self._retention_gain: np.ndarray | None = None
        self._is_rec: bool = False
        self._mem_size: int = 0
        self._input_size: int = 0
        self._hidden_size: int = 0
        self._output_size: int = 0

    def invalidate_cache(self) -> None:
        """Force weight and recurrent-state resynchronization on next batch call."""
        self._cached_ids = ()

    def _sync_slabs(self, orgs: list[Organism], config: SimulationConfig) -> None:
        n_cfg = config.neural
        i_dim, o_dim, _ = effective_neural_dims(n_cfg, config.communication)
        h_dim = n_cfg.hidden_size
        is_rec = n_cfg.architecture == "recurrent"
        m_dim = n_cfg.memory_size
        org_ids = tuple(o.id for o in orgs)

        if (
            org_ids == self._cached_ids
            and self._input_size == i_dim
            and self._hidden_size == h_dim
            and self._output_size == o_dim
            and self._is_rec == is_rec
            and self._mem_size == m_dim
            and self._w1 is not None
        ):
            return False

        n = len(orgs)
        w1 = np.empty((n, i_dim, h_dim), dtype=np.float64)
        b1 = np.empty((n, h_dim), dtype=np.float64)
        w2 = np.empty((n, h_dim, o_dim), dtype=np.float64)
        b2 = np.empty((n, o_dim), dtype=np.float64)
        w_rec = np.empty((n, h_dim, h_dim), dtype=np.float64) if is_rec else None
        w_mem_in = np.empty((n, m_dim, h_dim), dtype=np.float64) if m_dim > 0 else None
        w_mem_out = np.empty((n, h_dim, m_dim), dtype=np.float64) if m_dim > 0 else None
        prev_h = np.zeros((n, h_dim), dtype=np.float64) if is_rec else None
        mem = np.zeros((n, m_dim), dtype=np.float64) if m_dim > 0 else None
        ret = np.empty(n, dtype=np.float64)

        for idx, o in enumerate(orgs):
            br = o.brain
            if br is None:
                raise RuntimeError(f"Organism {o.id} has no NeuralBrain while brain_mode='neural'")
            w1[idx] = br.w1
            b1[idx] = br.b1
            w2[idx] = br.w2
            b2[idx] = br.b2
            if w_rec is not None and br.w_rec is not None:
                w_rec[idx] = br.w_rec
            if prev_h is not None and br.prev_hidden.shape[0] == h_dim:
                prev_h[idx] = br.prev_hidden
            if w_mem_in is not None and w_mem_out is not None and mem is not None:
                if br.w_mem_in is not None and br.w_mem_out is not None:
                    w_mem_in[idx] = br.w_mem_in
                    w_mem_out[idx] = br.w_mem_out
                if br.internal_memory.shape[0] == m_dim:
                    mem[idx] = br.internal_memory
            mr = o.genome.memory_retention
            mr_clamped = 0.0 if mr < 0.0 else (1.0 if mr > 1.0 else mr)
            ret[idx] = 0.55 + 0.43 * mr_clamped

        self._cached_ids = org_ids
        self._w1 = w1
        self._b1 = b1
        self._w2 = w2
        self._b2 = b2
        self._w_rec = w_rec
        self._w_mem_in = w_mem_in
        self._w_mem_out = w_mem_out
        self._prev_hidden = prev_h
        self._internal_memory = mem
        self._retention_gain = ret
        self._is_rec = is_rec
        self._mem_size = m_dim
        self._input_size = i_dim
        self._hidden_size = h_dim
        self._output_size = o_dim
        return True

    def evaluate_batch(
        self,
        orgs: list[Organism],
        inputs_mat: np.ndarray,
        config: SimulationConfig,
        *,
        lazy_telemetry: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """Run batched forward pass across `orgs` matching `NeuralBrain.forward_with_state` math.

        Returns `(outputs (N, O), hidden (N, H), memory_copy (N, M) | None)`.
        """
        n = len(orgs)
        if n == 0:
            _, o_dim_empty, _ = effective_neural_dims(config.neural, config.communication)
            return (
                np.empty((0, o_dim_empty), dtype=np.float64),
                np.empty((0, config.neural.hidden_size), dtype=np.float64),
                None,
            )

        self._sync_slabs(orgs, config)
        assert self._w1 is not None and self._b1 is not None and self._w2 is not None and self._b2 is not None
        assert self._retention_gain is not None

        # Batched affine transform: (N, 1, I) @ (N, I, H) -> (N, H)
        pre = np.matmul(inputs_mat[:, None, :], self._w1)[:, 0, :] + self._b1
        ret = self._retention_gain

        if self._is_rec and self._w_rec is not None and self._prev_hidden is not None:
            rec_in = self._prev_hidden * ret[:, None]
            pre = pre + np.matmul(rec_in[:, None, :], self._w_rec)[:, 0, :]

        if self._mem_size > 0 and self._w_mem_in is not None and self._internal_memory is not None:
            pre = pre + np.matmul(self._internal_memory[:, None, :], self._w_mem_in)[:, 0, :]

        hidden = np.tanh(pre)
        if self._is_rec:
            self._prev_hidden = hidden

        mem_out: np.ndarray | None = None
        if self._mem_size > 0 and self._w_mem_out is not None and self._internal_memory is not None:
            write = np.tanh(np.matmul(hidden[:, None, :], self._w_mem_out)[:, 0, :])
            self._internal_memory = ret[:, None] * self._internal_memory + (1.0 - ret[:, None]) * write
            mem_out = self._internal_memory

        raw = np.matmul(hidden[:, None, :], self._w2)[:, 0, :] + self._b2
        out = np.empty_like(raw)
        out[:, :2] = np.tanh(raw[:, :2])
        if self._output_size > 2:
            clamped = np.clip(raw[:, 2:], -15.0, 15.0)
            out[:, 2:] = 1.0 / (1.0 + np.exp(-clamped))

        # Write recurrent & memory state back to each organism's NeuralBrain cleanly
        if lazy_telemetry:
            for idx, o in enumerate(orgs):
                br = o.brain
                if br is not None:
                    if self._is_rec:
                        br.prev_hidden = hidden[idx]
                    if mem_out is not None:
                        br.internal_memory = mem_out[idx]
                o._lazy_neural_state = (inputs_mat[idx], hidden[idx], out[idx], mem_out[idx] if mem_out is not None else None)  # type: ignore[attr-defined]
        else:
            in_r = np.round(inputs_mat, 4).tolist()
            hid_r = np.round(hidden, 4).tolist()
            out_r = np.round(out, 4).tolist()
            mem_r = np.round(mem_out, 4).tolist() if mem_out is not None else None
            for idx, o in enumerate(orgs):
                br = o.brain
                if br is not None:
                    if self._is_rec:
                        br.prev_hidden = hidden[idx].copy()
                    if mem_out is not None:
                        br.internal_memory = mem_out[idx].copy()
                o.last_neural_inputs = in_r[idx]
                o.last_neural_hidden = hid_r[idx]
                o.last_neural_outputs = out_r[idx]
                o.last_internal_memory = mem_r[idx] if mem_r is not None else []
                if hasattr(o, "_lazy_neural_state"):
                    delattr(o, "_lazy_neural_state")

        return out, hidden, mem_out


def materialize_lazy_neural_telemetry(organisms: Sequence[Organism]) -> None:
    """Convert any deferred NumPy telemetry arrays into rounded JSON-safe Python lists before serialize/inspect."""
    for o in organisms:
        lazy = getattr(o, "_lazy_neural_state", None)
        if lazy is not None:
            in_arr, hid_arr, out_arr, mem_arr = lazy
            o.last_neural_inputs = np.round(in_arr, 4).tolist()
            o.last_neural_hidden = np.round(hid_arr, 4).tolist()
            o.last_neural_outputs = np.round(out_arr, 4).tolist()
            o.last_internal_memory = np.round(mem_arr, 4).tolist() if mem_arr is not None else []
            delattr(o, "_lazy_neural_state")
