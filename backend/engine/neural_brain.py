"""Lightweight NumPy feedforward / Elman-recurrent neural brain with persistent memory and connection masks (V3)."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import numpy as np

from .config import (
    CommunicationConfig,
    EXTENDED_NEURAL_INPUTS,
    NeuralConfig,
    SUPPORTED_NEURAL_INPUTS,
    SUPPORTED_NEURAL_OUTPUTS,
    effective_neural_dims,
)

INPUT_LABELS: tuple[str, ...] = (
    "energy_norm",
    "health_norm",
    "age_norm",
    "food_dir_x",
    "food_dir_y",
    "food_prox",
    "threat_dir_x",
    "threat_dir_y",
    "threat_prox",
    "prey_dir_x",
    "prey_dir_y",
    "prey_prox",
    "mate_dir_x",
    "mate_dir_y",
    "hazard_prox",
    "thermal_stress",
    "diet_bias",
    "prev_move_intensity",
)

EXTENDED_INPUT_LABELS: tuple[str, ...] = INPUT_LABELS + (
    "haz_dir_x",
    "haz_dir_y",
    "mem_food_dir_x",
    "mem_food_dir_y",
    "local_crowding",
    "repro_ready",
)

OUTPUT_LABELS: tuple[str, ...] = (
    "move_x",
    "move_y",
    "move_intensity",
    "attack_tendency",
    "rest_tendency",
    "reproduce_tendency",
)

COMM_INPUT_LABELS: tuple[str, ...] = (
    "signal_intensity",
    "signal_dir_x",
    "signal_dir_y",
)

COMM_OUTPUT_LABELS: tuple[str, ...] = (
    "signal_emit",
)


def neural_io_labels(
    neural_cfg: NeuralConfig,
    comm_cfg: CommunicationConfig | None = None,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return exact `(input_labels, output_labels)` for core or communication-extended topologies."""
    base_in = EXTENDED_INPUT_LABELS if neural_cfg.sensory_mode == "extended" else INPUT_LABELS
    if comm_cfg is not None and comm_cfg.enabled:
        return (base_in + COMM_INPUT_LABELS, OUTPUT_LABELS + COMM_OUTPUT_LABELS)
    return (base_in, OUTPUT_LABELS)


def migrate_neural_weights_to_comm_v1(
    weights: np.ndarray,
    connection_mask: np.ndarray | None,
    neural_cfg: NeuralConfig,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Explicitly expand a core_v1 weight vector (18/24 -> H -> 6) into comm_ext_v1 (+3 in, +1 out).

    Preserves all existing core, recurrent, and internal memory weights and synapse masks
    verbatim without randomizing existing connections; initializes new communication weights to 0.0.
    """
    i, h, o = neural_cfg.input_size, neural_cfg.hidden_size, neural_cfg.output_size
    is_rec = neural_cfg.architecture == "recurrent"
    m = neural_cfg.memory_size
    core_expected = i * h + h + h * o + o + (h * h if is_rec else 0) + (2 * h * m if m > 0 else 0)
    if weights.shape[0] != core_expected:
        raise ValueError(
            f"Expected {core_expected} core_v1 weights for migration to comm_ext_v1, got {weights.shape[0]}"
        )
    if connection_mask is not None and connection_mask.shape[0] != core_expected:
        raise ValueError(
            f"connection_mask length {connection_mask.shape[0]} != expected {core_expected}"
        )

    def _expand_vec(vec: np.ndarray, new_val: float) -> np.ndarray:
        idx = 0
        w1 = vec[idx : idx + i * h].reshape(i, h)
        idx += i * h
        b1 = vec[idx : idx + h]
        idx += h
        w2 = vec[idx : idx + h * o].reshape(h, o)
        idx += h * o
        b2 = vec[idx : idx + o]
        idx += o
        tail = vec[idx:]

        w1_ext = np.vstack([w1, np.full((3, h), new_val, dtype=np.float64)])
        w2_ext = np.hstack([w2, np.full((h, 1), new_val, dtype=np.float64)])
        b2_ext = np.concatenate([b2, np.array([new_val], dtype=np.float64)])
        return np.concatenate([w1_ext.ravel(), b1, w2_ext.ravel(), b2_ext, tail]).astype(np.float64)

    new_weights = _expand_vec(weights, 0.0)
    new_mask = _expand_vec(connection_mask, 1.0) if connection_mask is not None else None
    return new_weights, new_mask

BEHAVIOR_INFORMED_PRIORS_DOC = (
    "Behavior-informed initialization seeds initial hidden units 0..3 with weak sensory-motor "
    "priors: food attraction (food_dir -> +move), predator evasion (threat_dir -> -move), "
    "prey pursuit bias, baseline locomotion (+move_intensity bias), and optional extended "
    "hazard repulsion (haz_dir -> +escape). All priors remain completely mutable/evictable by selection."
)

assert len(INPUT_LABELS) == SUPPORTED_NEURAL_INPUTS
assert len(EXTENDED_INPUT_LABELS) == EXTENDED_NEURAL_INPUTS
assert len(OUTPUT_LABELS) == SUPPORTED_NEURAL_OUTPUTS


@dataclass(slots=True)
class NeuralBrain:
    """Feedforward or Elman-recurrent MLP evaluated strictly with NumPy from inherited weights."""

    input_size: int
    hidden_size: int
    output_size: int
    w1: np.ndarray
    b1: np.ndarray
    w2: np.ndarray
    b2: np.ndarray
    recurrent: bool = False
    w_rec: np.ndarray | None = None
    memory_size: int = 0
    w_mem_in: np.ndarray | None = None
    w_mem_out: np.ndarray | None = None
    total_params: int = 0
    active_connections: int = 0
    connection_density: float = 1.0
    mean_abs_weight: float = 0.0
    prev_hidden: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    internal_memory: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))

    @classmethod
    def from_flat_weights(
        cls,
        weights: np.ndarray,
        cfg: NeuralConfig,
        connection_mask: np.ndarray | None = None,
        comm_cfg: CommunicationConfig | None = None,
    ) -> "NeuralBrain":
        """Unpack a flat 1D weight vector (+ optional synapse mask) into layer matrices."""
        i, o, ctrl_ver = effective_neural_dims(cfg, comm_cfg)
        h = cfg.hidden_size
        is_rec = cfg.architecture == "recurrent"
        m = cfg.memory_size

        expected = i * h + h + h * o + o + (h * h if is_rec else 0) + (2 * h * m if m > 0 else 0)
        if weights.shape[0] != expected:
            raise ValueError(
                f"Expected {expected} neural weights for {i}-{h}-{o} "
                f"(ctrl={ctrl_ver}, arch={cfg.architecture}, mem={m}), got {weights.shape[0]}"
            )
        if connection_mask is not None and connection_mask.shape[0] != expected:
            raise ValueError(
                f"connection_mask length {connection_mask.shape[0]} != weight length {expected}"
            )

        eff = weights * connection_mask if connection_mask is not None else weights
        active_conn = int(np.sum(connection_mask > 0.5)) if connection_mask is not None else int(expected)
        density = float(active_conn / max(1, expected))
        mean_abs = float(np.mean(np.abs(eff))) if expected > 0 else 0.0

        idx = 0
        w1 = eff[idx : idx + i * h].reshape(i, h)
        idx += i * h
        b1 = eff[idx : idx + h]
        idx += h
        w2 = eff[idx : idx + h * o].reshape(h, o)
        idx += h * o
        b2 = eff[idx : idx + o]
        idx += o

        w_rec: np.ndarray | None = None
        if is_rec:
            w_rec = eff[idx : idx + h * h].reshape(h, h)
            idx += h * h

        w_mem_in: np.ndarray | None = None
        w_mem_out: np.ndarray | None = None
        if m > 0:
            w_mem_in = eff[idx : idx + m * h].reshape(m, h)
            idx += m * h
            w_mem_out = eff[idx : idx + h * m].reshape(h, m)
            idx += h * m

        return cls(
            input_size=i,
            hidden_size=h,
            output_size=o,
            w1=w1,
            b1=b1,
            w2=w2,
            b2=b2,
            recurrent=is_rec,
            w_rec=w_rec,
            memory_size=m,
            w_mem_in=w_mem_in,
            w_mem_out=w_mem_out,
            total_params=expected,
            active_connections=active_conn,
            connection_density=density,
            mean_abs_weight=mean_abs,
            prev_hidden=np.zeros(h, dtype=np.float64),
            internal_memory=np.zeros(m, dtype=np.float64),
        )

    def forward_with_state(
        self,
        inputs: np.ndarray,
        memory_retention: float = 0.5,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Advance recurrent hidden state & internal memory, returning (outputs, hidden, internal_memory)."""
        if inputs.shape[0] != self.input_size:
            raise ValueError(
                f"Expected {self.input_size} neural inputs, got {inputs.shape[0]}"
            )
        pre = inputs @ self.w1 + self.b1
        mr = 0.0 if memory_retention < 0.0 else (1.0 if memory_retention > 1.0 else memory_retention)
        retention_gain = 0.55 + 0.43 * mr

        if self.recurrent and self.w_rec is not None and self.prev_hidden.shape[0] == self.hidden_size:
            pre = pre + (self.prev_hidden * retention_gain) @ self.w_rec

        if (
            self.memory_size > 0
            and self.w_mem_in is not None
            and self.internal_memory.shape[0] == self.memory_size
        ):
            pre = pre + self.internal_memory @ self.w_mem_in

        hidden = np.tanh(pre)
        if self.recurrent:
            self.prev_hidden = hidden

        if self.memory_size > 0 and self.w_mem_out is not None:
            write = np.tanh(hidden @ self.w_mem_out)
            self.internal_memory = retention_gain * self.internal_memory + (1.0 - retention_gain) * write
            mem_copy = self.internal_memory.copy()
        else:
            mem_copy = self.internal_memory

        raw = hidden @ self.w2 + self.b2
        out = np.empty(self.output_size, dtype=np.float64)
        out[0] = math.tanh(raw[0])
        out[1] = math.tanh(raw[1])
        exp = math.exp
        for idx in range(2, self.output_size):
            v = raw[idx]
            if v < -15.0:
                v = -15.0
            elif v > 15.0:
                v = 15.0
            out[idx] = 1.0 / (1.0 + exp(-v))
        return out, hidden, mem_copy

    def forward_with_hidden(self, inputs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute behavioral outputs AND hidden layer activations."""
        out, hidden, _ = self.forward_with_state(inputs)
        return out, hidden

    def forward(self, inputs: np.ndarray) -> np.ndarray:
        """Compute 6 behavioral outputs from sensory inputs."""
        out, _, _ = self.forward_with_state(inputs)
        return out

    def complexity_metrics(self) -> dict[str, float | int | bool]:
        """Return quantitative structural complexity telemetry for analytics and inspection."""
        return {
            "total_params": int(self.total_params),
            "active_connections": int(self.active_connections),
            "connection_density": round(float(self.connection_density), 4),
            "mean_abs_weight": round(float(self.mean_abs_weight), 4),
            "recurrent": bool(self.recurrent),
            "memory_size": int(self.memory_size),
        }
