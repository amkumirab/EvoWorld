"""Bounded single-channel evolutionary communication subsystem for EvoWorld P2-A: The First Language.

Separates:
1. Environmental traces (`EchoFieldConfig` -> long-lived passive spatial memory of death).
2. Evolutionary signaling (`CommunicationConfig` -> short-lived local pulses actively emitted by neural controllers).

All emitted signals carry zero pre-assigned semantic labels (no 'danger', 'food', or 'mate' tags).
Meanings can only emerge from selection acting jointly on neural emitters and receivers.

Deterministic 4-stage update order per tick:
1. Observe surviving pulses emitted in previous completed ticks (`remaining_ticks >= 1`, excluding self).
2. Decide movement, action, and signal emission intentions cleanly from Stage 1 snapshots.
3. Charge emission energy strictly through ecosystem energy accounting (suppressing unaffordable pulses).
4. Age active pulses from prior ticks, prune expired ones, and publish new pulses sorted by emitter ID.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Iterable
import numpy as np

from .config import CommunicationConfig
from .spatial_index import SpatialHash

COMMUNICATION_TRAITS: tuple[str, ...] = (
    "emission_gain",
    "receiver_gain",
    "range_investment",
)

COMMUNICATION_LABELS: dict[str, str] = {
    "emission_gain": "Emission Gain",
    "receiver_gain": "Receiver Sensitivity",
    "range_investment": "Transmission Range",
}


def _clip01(val: float) -> float:
    if val <= 0.0:
        return 0.0
    if val >= 1.0:
        return 1.0
    return float(val)


@dataclass(frozen=True, slots=True)
class CommunicationGenotype:
    """Inheritable communication modulation traits bounded in [0.0, 1.0]."""

    emission_gain: float = 0.5
    receiver_gain: float = 0.5
    range_investment: float = 0.5

    def __post_init__(self) -> None:
        for name in COMMUNICATION_TRAITS:
            v = float(getattr(self, name))
            if not math.isfinite(v) or v < 0.0 or v > 1.0:
                raise ValueError(f"Communication trait '{name}' must be finite in [0.0, 1.0], got {v}")
            object.__setattr__(self, name, float(v))

    def to_dict(self) -> dict[str, float]:
        return {
            "emission_gain": float(self.emission_gain),
            "receiver_gain": float(self.receiver_gain),
            "range_investment": float(self.range_investment),
        }

    @classmethod
    def from_dict(cls, data: Any, strict: bool = False) -> "CommunicationGenotype":
        if not isinstance(data, dict):
            raise ValueError("communication genotype must be a JSON object")
        extra = set(data.keys()) - set(COMMUNICATION_TRAITS)
        if strict and extra:
            raise ValueError(f"Unknown communication genotype field(s): {sorted(extra)}")
        kwargs: dict[str, float] = {}
        for name in COMMUNICATION_TRAITS:
            if name not in data:
                raise ValueError(f"Communication genotype missing required field '{name}'")
            raw = data[name]
            if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                raise ValueError(f"Communication field '{name}' must be numeric")
            val = float(raw)
            if not math.isfinite(val):
                raise ValueError(f"Non-finite communication field '{name}': {val}")
            if strict and (val < -1e-6 or val > 1.0 + 1e-6):
                raise ValueError(f"Communication field '{name}' value {val} outside [0.0, 1.0]")
            kwargs[name] = _clip01(val)
        return cls(**kwargs)


@dataclass(slots=True)
class SignalPulse:
    """Single short-lived bounded local acoustic/chemical biological signal pulse."""

    id: int
    emitter_id: int
    emitter_lineage_id: int
    x: float
    y: float
    intensity: float
    radius: float
    emitted_tick: int
    duration: int
    remaining_ticks: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": int(self.id),
            "emitter_id": int(self.emitter_id),
            "emitter_lineage_id": int(self.emitter_lineage_id),
            "x": float(self.x),
            "y": float(self.y),
            "intensity": float(self.intensity),
            "radius": float(self.radius),
            "emitted_tick": int(self.emitted_tick),
            "duration": int(self.duration),
            "remaining_ticks": int(self.remaining_ticks),
        }

    def to_render_dict(self) -> dict[str, Any]:
        frac = float(self.remaining_ticks) / max(1, int(self.duration))
        return {
            "id": int(self.id),
            "eid": int(self.emitter_id),
            "x": round(self.x, 1),
            "y": round(self.y, 1),
            "r": round(self.radius, 1),
            "i": round(self.intensity * frac, 3),
            "age_frac": round(1.0 - frac, 3),
        }

    @classmethod
    def from_dict(
        cls,
        data: Any,
        *,
        world_width: float,
        world_height: float,
        cfg: CommunicationConfig,
        current_tick: int,
    ) -> "SignalPulse":
        if not isinstance(data, dict):
            raise ValueError("Signal pulse entry must be an object")
        req = {
            "id",
            "emitter_id",
            "emitter_lineage_id",
            "x",
            "y",
            "intensity",
            "radius",
            "emitted_tick",
            "duration",
            "remaining_ticks",
        }
        missing = req - set(data.keys())
        if missing:
            raise ValueError(f"Signal pulse missing required field(s): {sorted(missing)}")

        def _req_int(key: str, min_v: int) -> int:
            v = data[key]
            if isinstance(v, bool) or not isinstance(v, int):
                raise ValueError(f"Signal pulse.{key} must be an integer")
            if v < min_v:
                raise ValueError(f"Signal pulse.{key} ({v}) < {min_v}")
            return int(v)

        def _req_float(key: str) -> float:
            v = data[key]
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise ValueError(f"Signal pulse.{key} must be numeric")
            vf = float(v)
            if not math.isfinite(vf):
                raise ValueError(f"Non-finite signal pulse.{key}: {vf}")
            return vf

        sid = _req_int("id", 1)
        eid = _req_int("emitter_id", 1)
        elin = _req_int("emitter_lineage_id", 1)
        x = _req_float("x")
        y = _req_float("y")
        if not (0.0 <= x <= world_width and 0.0 <= y <= world_height):
            raise ValueError(f"Signal pulse {sid} coordinates ({x}, {y}) outside world bounds")
        intensity = _req_float("intensity")
        if intensity <= 0.0 or intensity > float(cfg.max_intensity) + 1e-6:
            raise ValueError(
                f"Signal pulse {sid} intensity {intensity} outside (0, {cfg.max_intensity}]"
            )
        radius = _req_float("radius")
        if radius <= 0.0 or radius > float(cfg.transmission_radius) + 1e-6:
            raise ValueError(
                f"Signal pulse {sid} radius {radius} outside (0, {cfg.transmission_radius}]"
            )
        emitted_tick = _req_int("emitted_tick", 0)
        if emitted_tick > current_tick:
            raise ValueError(
                f"Signal pulse {sid} emitted_tick {emitted_tick} > current tick {current_tick}"
            )
        duration = _req_int("duration", 1)
        if duration != int(cfg.signal_duration_ticks):
            raise ValueError(
                f"Signal pulse {sid} duration ({duration}) != configured signal_duration_ticks ({cfg.signal_duration_ticks})"
            )
        rem = _req_int("remaining_ticks", 1)
        if rem > duration:
            raise ValueError(f"Signal pulse {sid} remaining_ticks ({rem}) > duration ({duration})")
        elapsed = int(current_tick) - emitted_tick
        expected_rem = duration - elapsed
        if elapsed < 0 or elapsed >= duration or rem != expected_rem:
            raise ValueError(
                f"Signal pulse {sid} remaining_ticks ({rem}) contradicts emitted_tick ({emitted_tick}) at tick {current_tick} (expected {expected_rem})"
            )

        return cls(
            id=sid,
            emitter_id=eid,
            emitter_lineage_id=elin,
            x=x,
            y=y,
            intensity=min(float(cfg.max_intensity), intensity),
            radius=min(float(cfg.transmission_radius), radius),
            emitted_tick=emitted_tick,
            duration=duration,
            remaining_ticks=rem,
        )


def sample_founder_communication(
    comm_rng: np.random.Generator,
    cfg: CommunicationConfig,
) -> CommunicationGenotype:
    """Sample bounded founder communication parameters using isolated communication RNG."""
    if not cfg.enabled:
        return CommunicationGenotype(0.5, 0.5, 0.5)
    mean_gain = _clip01(0.5 * float(cfg.init_gain_mean))
    vals = comm_rng.normal(mean_gain, float(cfg.init_gain_std), size=3)
    return CommunicationGenotype(
        emission_gain=_clip01(float(vals[0])),
        receiver_gain=_clip01(float(vals[1])),
        range_investment=_clip01(float(vals[2])),
    )


def crossover_communication(
    parent_a: CommunicationGenotype,
    parent_b: CommunicationGenotype,
    comm_rng: np.random.Generator,
    crossover_rate: float = 0.7,
) -> CommunicationGenotype:
    """Recombine heritable communication parameters per locus cleanly."""
    vals: list[float] = []
    for name in COMMUNICATION_TRAITS:
        va = float(getattr(parent_a, name))
        vb = float(getattr(parent_b, name))
        if float(comm_rng.random()) < float(crossover_rate):
            alpha = float(comm_rng.uniform(0.25, 0.75))
            vals.append(_clip01(alpha * va + (1.0 - alpha) * vb))
        else:
            vals.append(va if float(comm_rng.random()) < 0.5 else vb)
    return CommunicationGenotype(vals[0], vals[1], vals[2])


def mutate_communication(
    comm: CommunicationGenotype,
    comm_rng: np.random.Generator,
    mutation_rate: float,
    mutation_strength: float,
    *,
    frozen: bool = False,
) -> tuple[CommunicationGenotype, int]:
    """Mutate heritable communication parameters within [0.0, 1.0]."""
    if frozen or mutation_rate <= 0.0 or mutation_strength <= 0.0:
        return CommunicationGenotype(comm.emission_gain, comm.receiver_gain, comm.range_investment), 0
    vals: list[float] = []
    mutations = 0
    for name in COMMUNICATION_TRAITS:
        v = float(getattr(comm, name))
        if float(comm_rng.random()) < mutation_rate:
            v = _clip01(v + float(comm_rng.normal(0.0, mutation_strength)))
            mutations += 1
        vals.append(v)
    return CommunicationGenotype(vals[0], vals[1], vals[2]), mutations


def compute_emission_energy_cost(
    intensity: float,
    radius: float,
    cfg: CommunicationConfig,
) -> float:
    """Calculate conserved per-pulse energy cost scaling strictly with intensity and range."""
    if not cfg.enabled or intensity <= 0.0 or cfg.emission_energy_cost <= 0.0:
        return 0.0
    i_frac = min(1.0, max(0.0, float(intensity) / max(1e-6, float(cfg.max_intensity))))
    r_frac = min(1.0, max(0.25, float(radius) / max(1e-6, float(cfg.transmission_radius))))
    return float(cfg.emission_energy_cost) * i_frac * (0.4 + 0.6 * r_frac)


def compute_sensory_maintenance_cost(
    comm: CommunicationGenotype | None,
    cfg: CommunicationConfig | None,
) -> float:
    """Calculate ongoing per-tick sensory reception cost proportional to receiver sensitivity."""
    if cfg is None or not cfg.enabled or not cfg.reception_enabled or comm is None:
        return 0.0
    if cfg.sensory_maintenance_cost <= 0.0 or comm.receiver_gain <= 0.0:
        return 0.0
    return float(cfg.sensory_maintenance_cost) * float(comm.receiver_gain)


@dataclass
class CommunicationField:
    """Manages active local signal pulses, O(N) spatial lookup, expiry, and cumulative metrics."""

    cfg: CommunicationConfig
    active_signals: list[SignalPulse] = field(default_factory=list)
    next_signal_id: int = 1
    total_signals_emitted: int = 0
    total_signal_receptions: int = 0
    total_emission_energy_spent: float = 0.0
    total_suppressed_emissions: int = 0
    last_tick_emitted_count: int = 0
    last_tick_mean_intensity: float = 0.0
    last_tick_emission_energy: float = 0.0
    last_tick_receptions: int = 0
    _signal_index: SpatialHash[SignalPulse] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        cell = max(40.0, float(self.cfg.transmission_radius) * 0.5)
        self._signal_index = SpatialHash(cell_size=cell)
        self.rebuild_index()

    def rebuild_index(self) -> None:
        """Rebuild bounded spatial hash over currently observable pulses."""
        cell = max(40.0, float(self.cfg.transmission_radius) * 0.5)
        if abs(self._signal_index.cell_size - cell) > 1e-6:
            self._signal_index = SpatialHash(cell_size=cell)
        if self.active_signals:
            self._signal_index.rebuild(self.active_signals)
        else:
            self._signal_index.clear()

    def observe_for_organism(
        self,
        org_id: int,
        ox: float,
        oy: float,
        comm_gen: CommunicationGenotype | None,
    ) -> tuple[float, float, float, int]:
        """Stage 1: Observe previous-step signals within radius, strictly excluding self."""
        if (
            not self.cfg.enabled
            or not self.cfg.reception_enabled
            or not self.active_signals
            or comm_gen is None
            or comm_gen.receiver_gain <= 0.0
        ):
            return 0.0, 0.0, 0.0, 0

        r_max = float(self.cfg.transmission_radius)
        atten_pow = float(self.cfg.attenuation_power)
        gain_mult = 2.0 * float(comm_gen.receiver_gain) * max(0.0, float(self.cfg.init_gain_mean))

        sum_int = 0.0
        dx_acc = 0.0
        dy_acc = 0.0
        hits = 0
        sqrt = math.sqrt

        for bucket in self._signal_index.iter_buckets(ox, oy, r_max):
            for sig in bucket:
                if sig.emitter_id == org_id or sig.remaining_ticks <= 0:
                    continue
                dx = sig.x - ox
                dy = sig.y - oy
                d_sq = dx * dx + dy * dy
                sr = sig.radius
                if d_sq > sr * sr:
                    continue
                d = sqrt(d_sq)
                spatial_atten = (1.0 - d / sr) ** atten_pow
                temporal_atten = float(sig.remaining_ticks) / max(1, sig.duration)
                contrib = sig.intensity * spatial_atten * temporal_atten * gain_mult
                if contrib <= 1e-9:
                    continue
                sum_int += contrib
                hits += 1
                if d > 1e-6:
                    inv_d = 1.0 / d
                    dx_acc += (dx * inv_d) * contrib
                    dy_acc += (dy * inv_d) * contrib

        if hits == 0 or sum_int <= 0.0:
            return 0.0, 0.0, 0.0, 0

        bounded_int = math.tanh(sum_int)
        vec_mag = math.hypot(dx_acc, dy_acc)
        if vec_mag > 1e-9:
            dir_x = (dx_acc / vec_mag) * bounded_int
            dir_y = (dy_acc / vec_mag) * bounded_int
        else:
            dir_x = 0.0
            dir_y = 0.0
        return bounded_int, dir_x, dir_y, hits

    def age_and_publish(
        self,
        newly_emitted: Iterable[tuple[int, int, float, float, float, float]],
        current_tick: int,
    ) -> None:
        """Stage 4: Age previous signals, discard expired ones, and publish new tick signals deterministically.

        `newly_emitted` items are `(emitter_id, emitter_lineage_id, x, y, intensity, radius)` sorted by emitter_id.
        """
        surviving: list[SignalPulse] = []
        for sig in self.active_signals:
            sig.remaining_ticks -= 1
            if sig.remaining_ticks > 0:
                surviving.append(sig)

        dur = int(self.cfg.signal_duration_ticks)
        sorted_new = sorted(newly_emitted, key=lambda t: t[0])
        sum_int = 0.0
        emitted_now = 0
        for eid, elin, ex, ey, intensity, radius in sorted_new:
            pulse = SignalPulse(
                id=self.next_signal_id,
                emitter_id=int(eid),
                emitter_lineage_id=int(elin),
                x=float(ex),
                y=float(ey),
                intensity=float(intensity),
                radius=float(radius),
                emitted_tick=int(current_tick),
                duration=dur,
                remaining_ticks=dur,
            )
            self.next_signal_id += 1
            surviving.append(pulse)
            emitted_now += 1
            sum_int += float(intensity)

        max_sig = int(self.cfg.max_active_signals)
        if len(surviving) > max_sig:
            surviving = surviving[-max_sig:]

        self.active_signals = surviving
        self.total_signals_emitted += emitted_now
        self.last_tick_emitted_count = emitted_now
        self.last_tick_mean_intensity = (sum_int / emitted_now) if emitted_now > 0 else 0.0
        self.rebuild_index()

    def summary_dict(self, include_pulses: bool = False) -> dict[str, Any]:
        mean_active = (
            float(sum(s.intensity for s in self.active_signals)) / len(self.active_signals)
            if self.active_signals
            else 0.0
        )
        out: dict[str, Any] = {
            "enabled": bool(self.cfg.enabled),
            "reception_enabled": bool(self.cfg.reception_enabled),
            "active_signals_count": len(self.active_signals),
            "last_tick_emitted": self.last_tick_emitted_count,
            "last_tick_mean_intensity": round(self.last_tick_mean_intensity, 4),
            "last_tick_emission_energy": round(self.last_tick_emission_energy, 4),
            "last_tick_receptions": self.last_tick_receptions,
            "mean_active_intensity": round(mean_active, 4),
            "total_signals_emitted": self.total_signals_emitted,
            "total_signal_receptions": self.total_signal_receptions,
            "total_emission_energy_spent": round(self.total_emission_energy_spent, 3),
            "total_suppressed_emissions": self.total_suppressed_emissions,
        }
        if include_pulses:
            out["signals"] = [s.to_render_dict() for s in self.active_signals[:300]]
        return out

    def export_state(self) -> dict[str, Any]:
        return {
            "next_signal_id": int(self.next_signal_id),
            "total_signals_emitted": int(self.total_signals_emitted),
            "total_signal_receptions": int(self.total_signal_receptions),
            "total_emission_energy_spent": float(self.total_emission_energy_spent),
            "total_suppressed_emissions": int(self.total_suppressed_emissions),
            "last_tick_emitted_count": int(self.last_tick_emitted_count),
            "last_tick_mean_intensity": float(self.last_tick_mean_intensity),
            "last_tick_emission_energy": float(self.last_tick_emission_energy),
            "last_tick_receptions": int(self.last_tick_receptions),
            "active_signals": [s.to_dict() for s in self.active_signals],
        }

    @classmethod
    def from_state(
        cls,
        data: Any,
        *,
        cfg: CommunicationConfig,
        world_width: float,
        world_height: float,
        current_tick: int,
    ) -> "CommunicationField":
        if not isinstance(data, dict):
            raise ValueError("environment.communication_state must be a JSON object")
        req_ints = (
            "next_signal_id",
            "total_signals_emitted",
            "total_signal_receptions",
            "total_suppressed_emissions",
            "last_tick_emitted_count",
            "last_tick_receptions",
        )
        parsed_ints: dict[str, int] = {}
        for k in req_ints:
            v = data.get(k)
            if isinstance(v, bool) or not isinstance(v, int):
                raise ValueError(f"communication_state.{k} must be an integer")
            min_v = 1 if k == "next_signal_id" else 0
            if v < min_v:
                raise ValueError(f"communication_state.{k} ({v}) < {min_v}")
            parsed_ints[k] = int(v)

        req_floats = (
            "total_emission_energy_spent",
            "last_tick_mean_intensity",
            "last_tick_emission_energy",
        )
        parsed_floats: dict[str, float] = {}
        for k in req_floats:
            v = data.get(k)
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise ValueError(f"communication_state.{k} must be numeric")
            vf = float(v)
            if not math.isfinite(vf) or vf < 0.0:
                raise ValueError(f"Invalid communication_state.{k}: {vf}")
            parsed_floats[k] = vf

        raw_sigs = data.get("active_signals")
        if not isinstance(raw_sigs, list):
            raise ValueError("communication_state.active_signals must be a list")
        if len(raw_sigs) > int(cfg.max_active_signals):
            raise ValueError(
                f"communication_state.active_signals count ({len(raw_sigs)}) exceeds max_active_signals ({cfg.max_active_signals})"
            )

        if not cfg.enabled and len(raw_sigs) > 0:
            raise ValueError("communication_state contains active signals while communication.enabled=False")

        seen_ids: set[int] = set()
        pulses: list[SignalPulse] = []
        for idx, raw_s in enumerate(raw_sigs):
            pulse = SignalPulse.from_dict(
                raw_s,
                world_width=world_width,
                world_height=world_height,
                cfg=cfg,
                current_tick=current_tick,
            )
            if pulse.id in seen_ids:
                raise ValueError(f"Duplicate SignalPulse id {pulse.id} at active_signals[{idx}]")
            if pulse.id >= parsed_ints["next_signal_id"]:
                raise ValueError(
                    f"SignalPulse id {pulse.id} >= next_signal_id ({parsed_ints['next_signal_id']})"
                )
            seen_ids.add(pulse.id)
            pulses.append(pulse)

        if not cfg.enabled:
            if (
                parsed_ints["next_signal_id"] != 1
                or parsed_ints["total_signals_emitted"] != 0
                or parsed_ints["total_signal_receptions"] != 0
                or parsed_ints["total_suppressed_emissions"] != 0
                or parsed_ints["last_tick_emitted_count"] != 0
                or parsed_ints["last_tick_receptions"] != 0
                or parsed_floats["total_emission_energy_spent"] != 0.0
                or parsed_floats["last_tick_mean_intensity"] != 0.0
                or parsed_floats["last_tick_emission_energy"] != 0.0
            ):
                raise ValueError("communication_state contains non-zero telemetry while communication.enabled=False")
        else:
            if parsed_ints["next_signal_id"] != parsed_ints["total_signals_emitted"] + 1:
                raise ValueError(
                    f"communication_state.next_signal_id ({parsed_ints['next_signal_id']}) contradicts total_signals_emitted ({parsed_ints['total_signals_emitted']})"
                )
            if parsed_ints["total_signals_emitted"] < len(pulses):
                raise ValueError(
                    f"communication_state.total_signals_emitted ({parsed_ints['total_signals_emitted']}) < active_signals count ({len(pulses)})"
                )
            if parsed_ints["total_signals_emitted"] < parsed_ints["last_tick_emitted_count"]:
                raise ValueError(
                    "communication_state.total_signals_emitted < last_tick_emitted_count"
                )
            if parsed_ints["total_signal_receptions"] < parsed_ints["last_tick_receptions"]:
                raise ValueError(
                    "communication_state.total_signal_receptions < last_tick_receptions"
                )
            if parsed_floats["total_emission_energy_spent"] + 1e-6 < parsed_floats["last_tick_emission_energy"]:
                raise ValueError(
                    "communication_state.total_emission_energy_spent < last_tick_emission_energy"
                )
            current_tick_pulses = [p for p in pulses if p.emitted_tick == int(current_tick)]
            if parsed_ints["last_tick_emitted_count"] < len(current_tick_pulses):
                raise ValueError(
                    f"communication_state.last_tick_emitted_count ({parsed_ints['last_tick_emitted_count']}) < current-tick active signals ({len(current_tick_pulses)})"
                )
            if parsed_ints["last_tick_emitted_count"] == 0 and (
                parsed_floats["last_tick_mean_intensity"] > 1e-9
                or parsed_floats["last_tick_emission_energy"] > 1e-9
            ):
                raise ValueError(
                    "communication_state reports non-zero last_tick intensity/energy when last_tick_emitted_count == 0"
                )
            if not cfg.reception_enabled and (
                parsed_ints["last_tick_receptions"] != 0 or parsed_ints["total_signal_receptions"] != 0
            ):
                raise ValueError(
                    "communication_state contains signal receptions while reception_enabled=False"
                )

        field_obj = cls(
            cfg=cfg,
            active_signals=pulses,
            next_signal_id=parsed_ints["next_signal_id"],
            total_signals_emitted=parsed_ints["total_signals_emitted"],
            total_signal_receptions=parsed_ints["total_signal_receptions"],
            total_emission_energy_spent=parsed_floats["total_emission_energy_spent"],
            total_suppressed_emissions=parsed_ints["total_suppressed_emissions"],
            last_tick_emitted_count=parsed_ints["last_tick_emitted_count"],
            last_tick_mean_intensity=parsed_floats["last_tick_mean_intensity"],
            last_tick_emission_energy=parsed_floats["last_tick_emission_energy"],
            last_tick_receptions=parsed_ints["last_tick_receptions"],
        )
        return field_obj
