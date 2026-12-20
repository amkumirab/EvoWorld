"""Deterministic long-timescale stellar regime engine for EvoWorld: The Dying Star (P1-B)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Any
import numpy as np

from .config import StellarCycleConfig

ERA_LABELS: dict[str, str] = {
    "awakening": "The Awakening",
    "eclipse": "The Eclipse",
    "collapse": "The Collapse",
    "rebirth": "The Rebirth",
}

MAX_ERA_HISTORY = 100
_MAX_RETAINED_SEGMENTS = 256


def _strict_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{name} must be an integer, got {type(val).__name__}")
    return int(val)


def _strict_float(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {type(val).__name__}")
    out = float(val)
    if not math.isfinite(out):
        raise ValueError(f"Non-finite '{name}': {out}")
    return out


@dataclass(slots=True)
class ScheduledEraSegment:
    """One immutable scheduled stellar era segment with smooth transition endpoints."""

    segment_index: int
    cycle_number: int
    era: str
    start_time: float
    end_time: float
    duration: float
    transition_ticks: float
    from_irradiance: float
    to_irradiance: float
    from_temp_offset: float
    to_temp_offset: float
    from_productivity: float
    to_productivity: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "segment_index": int(self.segment_index),
            "cycle_number": int(self.cycle_number),
            "era": str(self.era),
            "start_time": float(self.start_time),
            "end_time": float(self.end_time),
            "duration": float(self.duration),
            "transition_ticks": float(self.transition_ticks),
            "from_irradiance": float(self.from_irradiance),
            "to_irradiance": float(self.to_irradiance),
            "from_temp_offset": float(self.from_temp_offset),
            "to_temp_offset": float(self.to_temp_offset),
            "from_productivity": float(self.from_productivity),
            "to_productivity": float(self.to_productivity),
        }

    @classmethod
    def from_dict(cls, data: Any) -> "ScheduledEraSegment":
        if not isinstance(data, dict):
            raise ValueError("ScheduledEraSegment must be an object")
        era = data.get("era", "")
        if not isinstance(era, str) or era not in ERA_LABELS:
            raise ValueError(f"Unknown stellar era '{era}'")
        if "segment_index" not in data or "cycle_number" not in data:
            raise ValueError("Stellar segment missing segment_index or cycle_number")
        seg_idx = _strict_int(data["segment_index"], "segment.segment_index")
        cyc = _strict_int(data["cycle_number"], "segment.cycle_number")
        if seg_idx < 0 or cyc < 0:
            raise ValueError("Negative segment_index or cycle_number in stellar segment")
        floats: dict[str, float] = {}
        for k in (
            "start_time",
            "end_time",
            "duration",
            "transition_ticks",
            "from_irradiance",
            "to_irradiance",
            "from_temp_offset",
            "to_temp_offset",
            "from_productivity",
            "to_productivity",
        ):
            if k not in data:
                raise ValueError(f"Stellar segment missing required field '{k}'")
            floats[k] = _strict_float(data[k], f"segment.{k}")
        if floats["start_time"] < -1e-9:
            raise ValueError(f"Stellar segment start_time cannot be negative: {floats['start_time']}")
        if floats["duration"] < 20.0 - 1e-6 or floats["end_time"] <= floats["start_time"]:
            raise ValueError("Stellar segment duration must be >= 20 and end_time > start_time")
        if not math.isclose(
            floats["end_time"] - floats["start_time"],
            floats["duration"],
            rel_tol=0.0,
            abs_tol=1e-6,
        ):
            raise ValueError("Stellar segment end_time - start_time disagrees with duration")
        if floats["transition_ticks"] < 0.0 or floats["transition_ticks"] > floats["duration"]:
            raise ValueError("Stellar segment transition_ticks outside [0, duration]")
        if not (0.05 - 1e-9 <= floats["from_irradiance"] <= 3.0 + 1e-9) or not (
            0.05 - 1e-9 <= floats["to_irradiance"] <= 3.0 + 1e-9
        ):
            raise ValueError("Stellar segment irradiance outside configured bounds [0.05, 3.0]")
        if not (-30.0 - 1e-9 <= floats["from_temp_offset"] <= 30.0 + 1e-9) or not (
            -30.0 - 1e-9 <= floats["to_temp_offset"] <= 30.0 + 1e-9
        ):
            raise ValueError("Stellar segment temp_offset outside configured bounds [-30.0, 30.0]")
        if not (0.05 - 1e-9 <= floats["from_productivity"] <= 4.0 + 1e-9) or not (
            0.05 - 1e-9 <= floats["to_productivity"] <= 4.0 + 1e-9
        ):
            raise ValueError("Stellar segment productivity outside configured bounds [0.05, 4.0]")
        return cls(
            segment_index=seg_idx,
            cycle_number=cyc,
            era=era,
            **floats,
        )


def _smoothstep(u: float) -> float:
    clamped = min(1.0, max(0.0, float(u)))
    return clamped * clamped * (3.0 - 2.0 * clamped)


def _lerp(a: float, b: float, alpha: float) -> float:
    return a + (b - a) * alpha


class StellarCycleController:
    """Deterministic stellar era schedule, smooth interpolation, and bounded transition log.

    All schedule generation uses a dedicated PCG64 RNG initialized purely from
    `StellarCycleConfig.schedule_seed`, isolated from World RandomStreams and wall-clock time.
    """

    def __init__(self, cfg: StellarCycleConfig | None = None) -> None:
        self.cfg = cfg or StellarCycleConfig()
        self.enabled: bool = bool(self.cfg.enabled)
        self.elapsed_time: float = 0.0
        self.current_segment_index: int = 0
        self._base_segment_index: int = 0
        self._next_segment_index: int = 0
        self._rng: np.random.Generator = np.random.Generator(
            np.random.PCG64(int(self.cfg.schedule_seed))
        )
        self.segments: list[ScheduledEraSegment] = []
        self.era_history: deque[dict[str, Any]] = deque(maxlen=MAX_ERA_HISTORY)

        if self.enabled:
            self._ensure_lookahead()
            seg0 = self._get_segment(0)
            self.era_history.append(
                {
                    "tick": 0,
                    "time": 0.0,
                    "segment_index": 0,
                    "cycle_number": 0,
                    "from_era": None,
                    "to_era": seg0.era,
                    "label": ERA_LABELS[seg0.era],
                    "kind": "era_start",
                }
            )

    def _get_segment(self, segment_index: int) -> ScheduledEraSegment:
        offset = int(segment_index) - int(self._base_segment_index)
        if offset < 0 or offset >= len(self.segments):
            raise IndexError(
                f"Stellar segment index {segment_index} out of retained window "
                f"[{self._base_segment_index}, {self._base_segment_index + len(self.segments) - 1}]"
            )
        return self.segments[offset]

    def _append_next_segment(self) -> bool:
        order = self.cfg.era_order
        seg_idx = self._next_segment_index
        if not self.cfg.repeat_sequence and seg_idx >= len(order):
            return False

        order_pos = seg_idx % len(order)
        cycle_num = seg_idx // len(order)
        era = str(order[order_pos])
        prof = self.cfg.era_profiles[era]  # type: ignore[index]

        base_dur = float(prof.duration_ticks)
        var = float(self.cfg.duration_variation_fraction)
        if var > 0.0:
            jitter = float(self._rng.uniform(-var, var))
            dur = max(20.0, float(round(base_dur * (1.0 + jitter))))
        else:
            dur = base_dur

        if seg_idx == 0:
            start_t = 0.0
            from_irr = float(prof.irradiance_multiplier)
            from_tmp = float(prof.temperature_offset)
            from_prd = float(prof.productivity_multiplier)
            trans_t = 0.0
        else:
            prev = self.segments[-1]
            start_t = float(prev.end_time)
            from_irr = float(prev.to_irradiance)
            from_tmp = float(prev.to_temp_offset)
            from_prd = float(prev.to_productivity)
            trans_t = min(dur * 0.99, float(round(dur * float(self.cfg.transition_fraction), 6)))

        seg = ScheduledEraSegment(
            segment_index=seg_idx,
            cycle_number=cycle_num,
            era=era,
            start_time=start_t,
            end_time=start_t + dur,
            duration=dur,
            transition_ticks=trans_t,
            from_irradiance=from_irr,
            to_irradiance=float(prof.irradiance_multiplier),
            from_temp_offset=from_tmp,
            to_temp_offset=float(prof.temperature_offset),
            from_productivity=from_prd,
            to_productivity=float(prof.productivity_multiplier),
        )
        self.segments.append(seg)
        self._next_segment_index += 1
        while len(self.segments) > _MAX_RETAINED_SEGMENTS and self._base_segment_index < self.current_segment_index:
            self.segments.pop(0)
            self._base_segment_index += 1
        return True

    def _ensure_lookahead(self) -> None:
        while self._next_segment_index <= self.current_segment_index + 1:
            if not self._append_next_segment():
                break

    def evaluate_current(self) -> dict[str, Any]:
        """Evaluate current smooth stellar parameters without advancing simulation time."""
        if not self.enabled or not self.segments:
            return {
                "enabled": False,
                "current_era": "disabled",
                "era_label": "Disabled",
                "era_index": 0,
                "cycle_number": 0,
                "elapsed_in_era": 0.0,
                "era_duration": 0.0,
                "era_progress": 0.0,
                "next_era": None,
                "next_era_label": None,
                "ticks_until_transition": None,
                "stellar_irradiance": 1.0,
                "stellar_temp_offset": 0.0,
                "stellar_productivity": 1.0,
                "repeat_sequence": bool(self.cfg.repeat_sequence),
            }

        seg = self._get_segment(self.current_segment_index)
        t_rel = max(0.0, self.elapsed_time - seg.start_time)
        if not self.cfg.repeat_sequence and self.current_segment_index >= len(self.cfg.era_order) - 1 and self.elapsed_time >= seg.end_time:
            # Terminal plateau once single sequence ends
            alpha = 1.0
            in_era = seg.duration
            progress = 1.0
            remaining = None
        else:
            if seg.transition_ticks > 0.0 and t_rel < seg.transition_ticks:
                alpha = _smoothstep(t_rel / seg.transition_ticks)
            else:
                alpha = 1.0
            in_era = min(seg.duration, t_rel)
            progress = min(1.0, max(0.0, in_era / max(1e-9, seg.duration)))
            remaining = round(max(0.0, seg.end_time - self.elapsed_time), 3)

        irr = _lerp(seg.from_irradiance, seg.to_irradiance, alpha)
        tmp = _lerp(seg.from_temp_offset, seg.to_temp_offset, alpha)
        prd = _lerp(seg.from_productivity, seg.to_productivity, alpha)

        next_idx = self.current_segment_index + 1
        next_era: str | None = None
        next_label: str | None = None
        if next_idx < self._base_segment_index + len(self.segments):
            nxt = self._get_segment(next_idx)
            next_era = nxt.era
            next_label = ERA_LABELS[nxt.era]

        return {
            "enabled": True,
            "current_era": seg.era,
            "era_label": ERA_LABELS[seg.era],
            "era_index": int(seg.segment_index),
            "cycle_number": int(seg.cycle_number),
            "elapsed_in_era": round(in_era, 3),
            "era_duration": round(seg.duration, 3),
            "era_progress": round(progress, 5),
            "next_era": next_era,
            "next_era_label": next_label,
            "ticks_until_transition": remaining,
            "stellar_irradiance": round(irr, 6),
            "stellar_temp_offset": round(tmp, 6),
            "stellar_productivity": round(prd, 6),
            "repeat_sequence": bool(self.cfg.repeat_sequence),
        }

    def step(self, fixed_dt: float = 1.0, tick: int = 0) -> tuple[list[str], dict[str, Any]]:
        """Advance stellar clock by fixed_dt and return boundary transition events + current values."""
        if not self.enabled:
            return [], {
                "enabled": False,
                "stellar_irradiance": 1.0,
                "stellar_temp_offset": 0.0,
                "stellar_productivity": 1.0,
            }

        events: list[str] = []
        self.elapsed_time += float(fixed_dt)
        self._ensure_lookahead()

        while True:
            cur_seg = self._get_segment(self.current_segment_index)
            if self.elapsed_time + 1e-12 < cur_seg.end_time:
                break
            next_idx = self.current_segment_index + 1
            if not self.cfg.repeat_sequence and next_idx >= len(self.cfg.era_order):
                # Reached end of final era in single-sequence mode
                break
            self.current_segment_index = next_idx
            self._ensure_lookahead()
            new_seg = self._get_segment(self.current_segment_index)
            msg = (
                f"Stellar regime shifted: {ERA_LABELS[cur_seg.era]} -> "
                f"{ERA_LABELS[new_seg.era]} (Cycle {new_seg.cycle_number + 1})"
            )
            events.append(msg)
            self.era_history.append(
                {
                    "tick": int(tick),
                    "time": round(self.elapsed_time, 3),
                    "segment_index": int(new_seg.segment_index),
                    "cycle_number": int(new_seg.cycle_number),
                    "from_era": cur_seg.era,
                    "to_era": new_seg.era,
                    "label": ERA_LABELS[new_seg.era],
                    "kind": "era_transition",
                }
            )

        cur_vals = self.evaluate_current()
        return events, cur_vals

    def summary(self, *, include_history: bool = True) -> dict[str, Any]:
        """Return UI/telemetry-safe stellar summary."""
        base = self.evaluate_current()
        if include_history:
            base["era_history"] = list(self.era_history)
        return base

    def export_state(self) -> dict[str, Any]:
        """Serialize complete deterministic stellar controller state."""
        return {
            "enabled": bool(self.enabled),
            "elapsed_time": float(self.elapsed_time),
            "current_segment_index": int(self.current_segment_index),
            "base_segment_index": int(self._base_segment_index),
            "next_segment_index": int(self._next_segment_index),
            "schedule_rng_state": self._rng.bit_generator.state,
            "segments": [s.to_dict() for s in self.segments],
            "era_history": list(self.era_history),
        }

    @classmethod
    def from_state(
        cls,
        cfg: StellarCycleConfig,
        data: Any,
        *,
        expected_tick: int | None = None,
        fixed_dt: float | None = None,
    ) -> "StellarCycleController":
        """Strictly validate and restore a persisted stellar controller state."""
        if not isinstance(data, dict):
            raise ValueError("stellar_state must be a JSON object")
        ctrl = cls.__new__(cls)
        ctrl.cfg = cfg
        enabled = data.get("enabled")
        if not isinstance(enabled, bool) or enabled != bool(cfg.enabled):
            raise ValueError(
                f"stellar_state.enabled ({enabled!r}) contradicts config.stellar_cycle.enabled ({cfg.enabled!r})"
            )
        ctrl.enabled = enabled

        for req_key in (
            "elapsed_time",
            "current_segment_index",
            "base_segment_index",
            "next_segment_index",
            "schedule_rng_state",
        ):
            if req_key not in data:
                raise ValueError(f"stellar_state missing required key '{req_key}'")

        elapsed = _strict_float(data["elapsed_time"], "stellar_state.elapsed_time")
        if elapsed < 0.0:
            raise ValueError(f"Invalid negative stellar_state.elapsed_time: {elapsed}")
        ctrl.elapsed_time = elapsed

        cur_idx = _strict_int(data["current_segment_index"], "stellar_state.current_segment_index")
        base_idx = _strict_int(data["base_segment_index"], "stellar_state.base_segment_index")
        next_idx = _strict_int(data["next_segment_index"], "stellar_state.next_segment_index")
        if base_idx < 0 or cur_idx < base_idx or next_idx < cur_idx:
            raise ValueError("Invalid stellar_state segment index ordering")
        ctrl.current_segment_index = cur_idx
        ctrl._base_segment_index = base_idx
        ctrl._next_segment_index = next_idx

        rng_state = data["schedule_rng_state"]
        if not isinstance(rng_state, dict) or rng_state.get("bit_generator") != "PCG64":
            raise ValueError("stellar_state.schedule_rng_state must be a valid PCG64 state")
        rng = np.random.Generator(np.random.PCG64(int(cfg.schedule_seed)))
        rng.bit_generator.state = rng_state
        ctrl._rng = rng

        if "segments" not in data or not isinstance(data["segments"], list):
            raise ValueError("stellar_state.segments must be a list")
        if "era_history" not in data or not isinstance(data["era_history"], list):
            raise ValueError("stellar_state.era_history must be a list")

        raw_segs = data["segments"]
        raw_hist = data["era_history"]
        if len(raw_segs) > _MAX_RETAINED_SEGMENTS:
            raise ValueError(
                f"stellar_state.segments length ({len(raw_segs)}) exceeds bound {_MAX_RETAINED_SEGMENTS}"
            )
        if len(raw_hist) > MAX_ERA_HISTORY:
            raise ValueError(
                f"stellar_state.era_history length ({len(raw_hist)}) exceeds bound {MAX_ERA_HISTORY}"
            )

        if not enabled:
            if abs(elapsed) > 1e-9:
                raise ValueError(f"Disabled stellar_state must have elapsed_time == 0.0, got {elapsed}")
            if cur_idx != 0 or base_idx != 0 or next_idx != 0:
                raise ValueError("Disabled stellar_state must have zero segment indices")
            if raw_segs or raw_hist:
                raise ValueError("Disabled stellar_state cannot carry segments or era_history")
            ctrl.segments = []
            ctrl.era_history = deque(maxlen=MAX_ERA_HISTORY)
            return ctrl

        # Active stellar regime checks
        n_order = len(cfg.era_order)
        if expected_tick is not None and fixed_dt is not None:
            exp_tick = _strict_int(expected_tick, "expected_tick")
            dt_val = _strict_float(fixed_dt, "fixed_dt")
            if exp_tick < 0 or dt_val <= 0.0:
                raise ValueError("Invalid expected_tick or fixed_dt for stellar validation")
            expected_elapsed = float(exp_tick) * dt_val
            if not math.isclose(
                elapsed,
                expected_elapsed,
                rel_tol=1e-7,
                abs_tol=max(1e-6, abs(expected_elapsed) * 1e-7),
            ):
                raise ValueError(
                    f"stellar_state.elapsed_time ({elapsed}) incompatible with world tick {exp_tick} * fixed_dt {dt_val} ({expected_elapsed})"
                )

        if not raw_segs or cur_idx >= base_idx + len(raw_segs):
            raise ValueError("Enabled stellar_state missing active segment")
        if next_idx != base_idx + len(raw_segs):
            raise ValueError("stellar_state next_segment_index mismatch")
        if not cfg.repeat_sequence and (next_idx > n_order or cur_idx >= n_order):
            raise ValueError("Non-repeating stellar_state exceeds configured era_order length")
        min_expected_next = (cur_idx + 2) if (cfg.repeat_sequence or (cur_idx + 1 < n_order)) else (cur_idx + 1)
        if next_idx < min_expected_next:
            raise ValueError("Enabled stellar_state missing required lookahead segment")

        segs: list[ScheduledEraSegment] = []
        var = float(cfg.duration_variation_fraction)
        for i, raw_seg in enumerate(raw_segs):
            seg = ScheduledEraSegment.from_dict(raw_seg)
            if seg.segment_index != base_idx + i:
                raise ValueError("Non-contiguous stellar_state segment_index sequence")
            expected_era = cfg.era_order[seg.segment_index % n_order]
            if seg.era != expected_era:
                raise ValueError(
                    f"stellar_state segment[{seg.segment_index}] era '{seg.era}' does not match config.era_order"
                )
            expected_cycle = seg.segment_index // n_order
            if seg.cycle_number != expected_cycle:
                raise ValueError(
                    f"stellar_state segment[{seg.segment_index}] cycle_number {seg.cycle_number} != expected {expected_cycle}"
                )

            prof = cfg.era_profiles[seg.era]
            if not (
                math.isclose(seg.to_irradiance, float(prof.irradiance_multiplier), rel_tol=0.0, abs_tol=1e-6)
                and math.isclose(seg.to_temp_offset, float(prof.temperature_offset), rel_tol=0.0, abs_tol=1e-6)
                and math.isclose(seg.to_productivity, float(prof.productivity_multiplier), rel_tol=0.0, abs_tol=1e-6)
            ):
                raise ValueError(
                    f"stellar_state segment[{seg.segment_index}] endpoints disagree with configured era profile '{seg.era}'"
                )

            base_dur = float(prof.duration_ticks)
            min_dur = max(20.0, float(round(base_dur * (1.0 - var))))
            max_dur = max(20.0, float(round(base_dur * (1.0 + var))))
            if seg.duration < min_dur - 1e-6 or seg.duration > max_dur + 1e-6:
                raise ValueError(
                    f"stellar_state segment[{seg.segment_index}] duration {seg.duration} outside [{min_dur}, {max_dur}]"
                )

            if seg.segment_index == 0:
                if abs(seg.start_time) > 1e-9:
                    raise ValueError(f"Segment 0 start_time must be 0.0, got {seg.start_time}")
                if abs(seg.transition_ticks) > 1e-9:
                    raise ValueError(f"Segment 0 transition_ticks must be 0.0, got {seg.transition_ticks}")
                expected_from = prof
            else:
                prev_era = cfg.era_order[(seg.segment_index - 1) % n_order]
                expected_from = cfg.era_profiles[prev_era]
                expected_trans = min(
                    seg.duration * 0.99,
                    float(round(seg.duration * float(cfg.transition_fraction), 6)),
                )
                if not math.isclose(seg.transition_ticks, expected_trans, rel_tol=0.0, abs_tol=1e-5):
                    raise ValueError(
                        f"stellar_state segment[{seg.segment_index}] transition_ticks {seg.transition_ticks} != expected {expected_trans}"
                    )

            if not (
                math.isclose(seg.from_irradiance, float(expected_from.irradiance_multiplier), rel_tol=0.0, abs_tol=1e-6)
                and math.isclose(seg.from_temp_offset, float(expected_from.temperature_offset), rel_tol=0.0, abs_tol=1e-6)
                and math.isclose(seg.from_productivity, float(expected_from.productivity_multiplier), rel_tol=0.0, abs_tol=1e-6)
            ):
                raise ValueError(
                    f"stellar_state segment[{seg.segment_index}] starting endpoints disagree with prior era profile"
                )

            if i > 0 and not math.isclose(seg.start_time, segs[-1].end_time, rel_tol=0.0, abs_tol=1e-9):
                raise ValueError("Non-contiguous stellar_state segment start/end times")
            segs.append(seg)

        cur_seg = segs[cur_idx - base_idx]
        if elapsed < cur_seg.start_time - 1e-9:
            raise ValueError(
                f"stellar_state.elapsed_time ({elapsed}) precedes active segment start_time ({cur_seg.start_time})"
            )
        if (cfg.repeat_sequence or cur_idx < n_order - 1) and elapsed + 1e-9 >= cur_seg.end_time:
            raise ValueError(
                f"stellar_state.elapsed_time ({elapsed}) >= active segment end_time ({cur_seg.end_time})"
            )
        ctrl.segments = segs

        hist: deque[dict[str, Any]] = deque(maxlen=MAX_ERA_HISTORY)
        prev_h_seg = -1
        prev_h_tick = -1
        prev_h_time = -1.0
        for idx, item in enumerate(raw_hist):
            if not isinstance(item, dict):
                raise ValueError("stellar_state.era_history entry must be an object")
            kind = item.get("kind")
            if kind not in ("era_start", "era_transition"):
                raise ValueError(f"Invalid stellar_state.era_history[{idx}].kind '{kind}'")
            to_era = item.get("to_era")
            if not isinstance(to_era, str) or to_era not in ERA_LABELS:
                raise ValueError(f"Invalid era_history.to_era '{to_era}'")
            h_seg = _strict_int(item.get("segment_index"), f"era_history[{idx}].segment_index")
            h_cyc = _strict_int(item.get("cycle_number"), f"era_history[{idx}].cycle_number")
            h_tick = _strict_int(item.get("tick"), f"era_history[{idx}].tick")
            h_time = _strict_float(item.get("time"), f"era_history[{idx}].time")
            if h_seg < 0 or h_seg > cur_idx:
                raise ValueError(f"era_history[{idx}].segment_index {h_seg} outside [0, {cur_idx}]")
            if h_cyc != h_seg // n_order:
                raise ValueError(f"era_history[{idx}].cycle_number inconsistent with segment_index")
            if to_era != cfg.era_order[h_seg % n_order] or item.get("label") != ERA_LABELS[to_era]:
                raise ValueError(f"era_history[{idx}] era/label disagrees with config.era_order")
            if h_tick < 0 or h_time < 0.0 or h_time > elapsed + 0.002:
                raise ValueError("Invalid tick/time in stellar_state.era_history entry")
            if expected_tick is not None and h_tick > int(expected_tick):
                raise ValueError(
                    f"era_history[{idx}].tick ({h_tick}) exceeds world tick ({expected_tick})"
                )
            if h_seg <= prev_h_seg or h_tick < prev_h_tick or h_time + 1e-6 < prev_h_time:
                raise ValueError("Non-monotonic segment_index/tick/time ordering in era_history")
            if kind == "era_start":
                if h_seg != 0 or h_tick != 0 or abs(h_time) > 1e-9 or item.get("from_era") is not None:
                    raise ValueError(f"Invalid era_start entry in era_history[{idx}]")
            else:
                if h_seg < 1 or item.get("from_era") != cfg.era_order[(h_seg - 1) % n_order]:
                    raise ValueError(f"Invalid era_transition from_era in era_history[{idx}]")
            prev_h_seg = h_seg
            prev_h_tick = h_tick
            prev_h_time = h_time
            hist.append(dict(item))
        ctrl.era_history = hist
        return ctrl
