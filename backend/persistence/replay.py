"""Branch-isolated evolution timeline, compressed periodic checkpoints, journaled deterministic replay, and branching (EvoWorld V3.1)."""

from __future__ import annotations

from collections import deque
import copy
from dataclasses import dataclass, field
import json
import time
from typing import Any
import zlib
import numpy as np

from ..engine.config import SimulationConfig, classify_config_changes
from ..engine.genetics import GENE_BOUNDS, GENE_NAMES, Genome
from ..engine.rng import RandomStreams
from .long_horizon import pack_compact_state, unpack_compact_state


class ReplayBoundaryError(ValueError):
    """Raised when a historical replay request falls outside recorded branch boundaries."""

    def __init__(self, detail: dict[str, Any]) -> None:
        self.detail = detail
        super().__init__(detail.get("message", "Replay tick outside recorded history"))


class BranchConfigError(ValueError):
    """Raised when a branch configuration override is unknown, reset-required, or violates invariants."""

    def __init__(self, detail: dict[str, Any]) -> None:
        self.detail = detail
        super().__init__(detail.get("message", "Invalid branch configuration override"))


@dataclass(slots=True)
class JournalEntry:
    """Exact record of an external intervention or configuration edit between simulation ticks."""

    seq: int
    branch_id: str
    tick: int
    kind: str
    payload: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "branch_id": self.branch_id,
            "tick": self.tick,
            "kind": self.kind,
            "payload": copy.deepcopy(self.payload),
        }


@dataclass(slots=True)
class CheckpointEntry:
    tick: int
    branch_id: str
    captured_after_seq: int
    population: int
    max_generation_seen: int
    genetic_diversity: float
    neural_diversity: float
    total_births: int
    total_deaths: int
    active_lineages: int
    compressed_state: bytes


@dataclass(slots=True)
class EvolutionBookmark:
    tick: int
    kind: str
    message: str
    population: int
    max_generation_seen: int
    branch_id: str = "main"

    def to_dict(self) -> dict[str, Any]:
        return {
            "tick": self.tick,
            "kind": self.kind,
            "message": self.message,
            "population": self.population,
            "max_generation_seen": self.max_generation_seen,
            "branch_id": self.branch_id,
        }


@dataclass(slots=True)
class BranchTimeline:
    """Isolated evolutionary timeline for a single branch with its own checkpoints, journal, and bookmarks."""

    branch_id: str
    parent_branch_id: str | None
    fork_tick: int | None
    seed: int
    head_tick: int
    earliest_tick: int
    created_at_wall: float
    checkpoints: dict[int, CheckpointEntry] = field(default_factory=dict)
    checkpoint_order: deque[int] = field(default_factory=deque)
    bookmarks: deque[EvolutionBookmark] = field(default_factory=lambda: deque(maxlen=250))
    journal: list[JournalEntry] = field(default_factory=list)
    last_seq: int = 0
    last_dominant_lineage: int | None = None
    seen_event_sigs: set[tuple[int, str, str]] = field(default_factory=set)


@dataclass(slots=True)
class ReplaySnapshot:
    """Immutable self-contained snapshot passed outside locks for concurrent lock-free reconstruction."""

    branch_id: str
    cp_tick: int
    captured_after_seq: int
    target_tick: int
    compressed_state: bytes
    journal_slice: list[JournalEntry]


@dataclass(slots=True)
class ForecastSnapshot:
    """Immutable checkpoint snapshot passed outside locks for isolated forward forecasting."""

    branch_id: str
    checkpoint_tick: int
    forward_ticks: int
    compressed_state: bytes


def _validate_config_patch_keys(patch: dict[str, Any]) -> None:
    """Reject unknown sections or keys instead of silently ignoring them."""
    if not isinstance(patch, dict):
        raise BranchConfigError({"message": "config_patch must be a JSON object"})
    root_fields = SimulationConfig.model_fields
    for section, vals in patch.items():
        if section not in root_fields:
            raise BranchConfigError(
                {
                    "message": f"Unknown configuration section '{section}' in config_patch",
                    "unknown_section": section,
                }
            )
        annotation = root_fields[section].annotation
        if isinstance(vals, dict) and annotation is not None and hasattr(annotation, "model_fields"):
            sub_fields = annotation.model_fields
            unknown_keys = [k for k in vals.keys() if k not in sub_fields]
            if unknown_keys:
                raise BranchConfigError(
                    {
                        "message": f"Unknown field(s) {unknown_keys} in config_patch.{section}",
                        "unknown_fields": [f"{section}.{k}" for k in unknown_keys],
                    }
                )
        else:
            raise BranchConfigError(
                {"message": f"config_patch.{section} must be a configuration section dictionary"}
            )


class EvolutionReplayManager:
    """Branch-isolated checkpoint & intervention journal manager for deterministic replay and branching."""

    def __init__(
        self,
        checkpoint_interval: int = 50,
        max_checkpoints: int = 40,
        max_branches: int = 16,
        max_replay_offset: int = 800,
        archival_interval_ticks: int | None = None,
        compact_codec: bool = False,
    ) -> None:
        self.checkpoint_interval = max(10, int(checkpoint_interval))
        self.max_checkpoints = max(5, int(max_checkpoints))
        self.max_branches = max(4, int(max_branches))
        self.max_replay_offset = max(50, int(max_replay_offset))
        self.archival_interval_ticks = (
            max(10, int(archival_interval_ticks)) if archival_interval_ticks is not None else None
        )
        self.compact_codec = bool(compact_codec)
        self.branches: dict[str, BranchTimeline] = {}
        self.branch_order: deque[str] = deque()
        self.active_branch_id: str = "main"
        self._branch_seq: int = 0
        self._ensure_root_placeholder()

    def _ensure_root_placeholder(self) -> None:
        if "main" not in self.branches:
            self.branches["main"] = BranchTimeline(
                branch_id="main",
                parent_branch_id=None,
                fork_tick=None,
                seed=42,
                head_tick=0,
                earliest_tick=0,
                created_at_wall=time.time(),
            )
            self.branch_order.clear()
            self.branch_order.append("main")
            self.active_branch_id = "main"

    @property
    def active_branch(self) -> BranchTimeline:
        return self.branches[self.active_branch_id]

    # Legacy compatibility properties pointing strictly to the ACTIVE branch
    @property
    def checkpoints(self) -> dict[int, CheckpointEntry]:
        return self.active_branch.checkpoints

    @property
    def bookmarks(self) -> deque[EvolutionBookmark]:
        return self.active_branch.bookmarks

    def clear(self) -> None:
        self.branches.clear()
        self.branch_order.clear()
        self._branch_seq = 0
        self._ensure_root_placeholder()

    def reset_root(self, engine: Any, branch_label: str = "main") -> CheckpointEntry:
        """Reset all timelines cleanly and anchor tick 0 on a fresh root branch."""
        self.branches.clear()
        self.branch_order.clear()
        self._branch_seq = 0
        t = engine.world.tick
        self.branches[branch_label] = BranchTimeline(
            branch_id=branch_label,
            parent_branch_id=None,
            fork_tick=None,
            seed=int(engine.config.seed),
            head_tick=t,
            earliest_tick=t,
            created_at_wall=time.time(),
        )
        self.branch_order.append(branch_label)
        self.active_branch_id = branch_label
        return self.capture_checkpoint(engine)

    def record_journal_event(self, engine: Any, kind: str, payload: dict[str, Any]) -> JournalEntry:
        """Append a deterministic external mutation event to the active branch journal."""
        br = self.active_branch
        br.last_seq += 1
        entry = JournalEntry(
            seq=br.last_seq,
            branch_id=br.branch_id,
            tick=int(engine.world.tick),
            kind=kind,
            payload=copy.deepcopy(payload),
        )
        br.journal.append(entry)
        # Update head_tick conservatively if event occurs at current tick
        if entry.tick > br.head_tick:
            br.head_tick = entry.tick
        return entry

    def capture_checkpoint(self, engine: Any) -> CheckpointEntry:
        """Capture and zlib-compress deterministic simulation state on the active branch."""
        from .serializer import export_simulation_state

        br = self.active_branch
        raw = export_simulation_state(engine)
        tick = int(raw["tick"])
        payload = pack_compact_state(raw) if self.compact_codec else raw
        blob = zlib.compress(json.dumps(payload).encode("utf-8"), level=1)

        w = engine.world
        snap = engine.analytics.build_snapshot(record=False)
        entry = CheckpointEntry(
            tick=tick,
            branch_id=br.branch_id,
            captured_after_seq=br.last_seq,
            population=len(w.organisms),
            max_generation_seen=w.max_generation_seen,
            genetic_diversity=float(snap["genetic_diversity"]),
            neural_diversity=float(snap["neural_diversity"]),
            total_births=w.total_births,
            total_deaths=w.total_deaths,
            active_lineages=int(snap["active_lineages"]),
            compressed_state=blob,
        )
        if tick not in br.checkpoints:
            if len(br.checkpoint_order) >= self.max_checkpoints:
                # Retain the earliest checkpoint (e.g. tick 0 / fork tick) and periodic archival anchors
                arch_int = self.archival_interval_ticks
                evict_idx = 1 if len(br.checkpoint_order) > 1 else 0
                if arch_int is not None and len(br.checkpoint_order) > 2:
                    for cand_idx in range(1, len(br.checkpoint_order)):
                        cand_t = br.checkpoint_order[cand_idx]
                        if cand_t % arch_int != 0:
                            evict_idx = cand_idx
                            break
                evict_tick = br.checkpoint_order[evict_idx]
                del br.checkpoint_order[evict_idx]
                br.checkpoints.pop(evict_tick, None)
            br.checkpoint_order.append(tick)
        br.checkpoints[tick] = entry
        if br.checkpoints:
            br.earliest_tick = min(br.checkpoints.keys())
        br.head_tick = max(br.head_tick, tick)
        self._prune_unreachable_journal(br, self.max_replay_offset)
        return entry

    @staticmethod
    def _prune_unreachable_journal(br: BranchTimeline, max_offset: int) -> None:
        """Prune journal entries provably outside every retained checkpoint's reconstructable window."""
        if not br.journal or not br.checkpoints:
            return
        cps = sorted(br.checkpoints.keys())
        windows: list[tuple[int, int, int]] = []
        for idx, cp_t in enumerate(cps):
            cp_entry = br.checkpoints[cp_t]
            upper = (
                min(cps[idx + 1] - 1, cp_t + max_offset)
                if idx + 1 < len(cps)
                else max(br.head_tick, cp_t + max_offset)
            )
            windows.append((cp_t, upper, cp_entry.captured_after_seq))

        kept: list[JournalEntry] = []
        for ev in br.journal:
            reachable = False
            for cp_t, upper, after_seq in windows:
                if cp_t <= ev.tick <= upper:
                    if ev.tick > cp_t or ev.seq > after_seq:
                        reachable = True
                        break
            if reachable:
                kept.append(ev)
        br.journal = kept

    @staticmethod
    def _compute_coverage(
        br: BranchTimeline,
        max_offset: int,
    ) -> tuple[list[list[int]], list[list[int]], int, bool]:
        """Compute exact reconstructable tick intervals, gaps, and continuous frontier."""
        if not br.checkpoints:
            return [], [], br.head_tick, False
        cps = sorted(br.checkpoints.keys())
        raw_intervals: list[list[int]] = []
        for idx, cp_t in enumerate(cps):
            hi = (
                min(cps[idx + 1] - 1, cp_t + max_offset, br.head_tick)
                if idx + 1 < len(cps)
                else min(br.head_tick, cp_t + max_offset)
            )
            if hi >= cp_t:
                raw_intervals.append([cp_t, hi])

        merged: list[list[int]] = []
        for lo, hi in raw_intervals:
            if merged and merged[-1][1] + 1 >= lo:
                merged[-1][1] = max(merged[-1][1], hi)
            else:
                merged.append([lo, hi])

        gaps: list[list[int]] = []
        for idx in range(len(merged) - 1):
            g_lo = merged[idx][1] + 1
            g_hi = merged[idx + 1][0] - 1
            if g_lo <= g_hi:
                gaps.append([g_lo, g_hi])
        if merged and merged[-1][1] < br.head_tick:
            gaps.append([merged[-1][1] + 1, br.head_tick])

        continuous_from = merged[-1][0] if merged else br.head_tick
        complete = (
            len(gaps) == 0
            and bool(merged)
            and merged[0][0] == br.earliest_tick
            and merged[-1][1] == br.head_tick
        )
        return merged, gaps, continuous_from, complete

    def on_tick(self, engine: Any, events: list[str]) -> None:
        """Advance head_tick, record bookmarks, and capture periodic checkpoints on active branch."""
        w = engine.world
        br = self.active_branch
        br.head_tick = max(br.head_tick, w.tick)
        tick_events = [e.get("message", "") for e in w.event_log if e.get("tick") == w.tick]
        combined = list(dict.fromkeys([*events, *tick_events]))
        self.record_tick_events(engine, combined)
        if w.tick % self.checkpoint_interval == 0:
            self.capture_checkpoint(engine)

    def record_tick_events(self, engine: Any, events: list[str]) -> None:
        """Scan tick events and lineage shifts for active-branch evolutionary bookmarks."""
        w = engine.world
        br = self.active_branch
        for ev in events:
            if not ev:
                continue
            kind = "evolution"
            low = ev.lower()
            if "extinction" in low:
                kind = "extinction"
            elif "scarcity" in low or "warming" in low or "predator" in low:
                kind = "environment"
            elif "outbreak" in low or "disease" in low:
                kind = "disease"
            elif "sandbox" in low:
                kind = "sandbox"
            elif "branch" in low:
                kind = "branch"
            sig = (w.tick, kind, ev)
            if sig in br.seen_event_sigs:
                continue
            br.seen_event_sigs.add(sig)
            if len(br.seen_event_sigs) > 600:
                br.seen_event_sigs.clear()
            br.bookmarks.append(
                EvolutionBookmark(
                    tick=w.tick,
                    kind=kind,
                    message=ev,
                    population=len(w.organisms),
                    max_generation_seen=w.max_generation_seen,
                    branch_id=br.branch_id,
                )
            )

        if w.lineages:
            top_lin = max(
                w.lineages.values(),
                key=lambda l: (l.living_count, l.total_members),
            )
            if top_lin.living_count > 0 and top_lin.lineage_id != br.last_dominant_lineage:
                if br.last_dominant_lineage is not None:
                    br.bookmarks.append(
                        EvolutionBookmark(
                            tick=w.tick,
                            kind="lineage",
                            message=(
                                f"Lineage L{top_lin.lineage_id} ({top_lin.founder_role}) "
                                f"became dominant ({top_lin.living_count} living)"
                            ),
                            population=len(w.organisms),
                            max_generation_seen=w.max_generation_seen,
                            branch_id=br.branch_id,
                        )
                    )
                br.last_dominant_lineage = top_lin.lineage_id

    def timeline_summary(self) -> dict[str, Any]:
        """Return strictly branch-isolated checkpoints, boundaries, bookmarks, and branch list."""
        br = self.active_branch
        cps = [
            {
                "tick": br.checkpoints[t].tick,
                "branch_id": br.branch_id,
                "population": br.checkpoints[t].population,
                "max_generation_seen": br.checkpoints[t].max_generation_seen,
                "genetic_diversity": br.checkpoints[t].genetic_diversity,
                "neural_diversity": br.checkpoints[t].neural_diversity,
                "total_births": br.checkpoints[t].total_births,
                "total_deaths": br.checkpoints[t].total_deaths,
                "active_lineages": br.checkpoints[t].active_lineages,
                "compressed_kb": round(len(br.checkpoints[t].compressed_state) / 1024.0, 1),
            }
            for t in sorted(br.checkpoints.keys())
        ]
        earliest = min(br.checkpoints.keys()) if br.checkpoints else br.earliest_tick
        intervals, gaps, continuous_from, complete = self._compute_coverage(br, self.max_replay_offset)
        arch_ticks = (
            [t for t in sorted(br.checkpoints.keys()) if t == 0 or t % self.archival_interval_ticks == 0]
            if self.archival_interval_ticks is not None
            else []
        )
        return {
            "active_branch_id": br.branch_id,
            "parent_branch_id": br.parent_branch_id,
            "fork_tick": br.fork_tick,
            "earliest_tick": earliest,
            "latest_tick": br.head_tick,
            "continuous_from_tick": continuous_from,
            "max_replay_offset": self.max_replay_offset,
            "reconstructable_intervals": intervals,
            "gaps": gaps,
            "history_coverage_complete": complete,
            "archival_interval_ticks": self.archival_interval_ticks,
            "archival_ticks": arch_ticks,
            "checkpoint_interval": self.checkpoint_interval,
            "checkpoint_count": len(cps),
            "checkpoints": cps,
            "bookmarks": [b.to_dict() for b in br.bookmarks],
            "branches": [
                {
                    "branch_id": b.branch_id,
                    "parent_branch_id": b.parent_branch_id,
                    "fork_tick": b.fork_tick,
                    "seed": b.seed,
                    "earliest_tick": min(b.checkpoints.keys()) if b.checkpoints else b.earliest_tick,
                    "latest_tick": b.head_tick,
                    "checkpoint_count": len(b.checkpoints),
                    "active": b.branch_id == br.branch_id,
                }
                for b in self.branches.values()
            ],
        }

    def snapshot_for_replay(self, target_tick: int, max_offset: int | None = None) -> ReplaySnapshot:
        """Validate history bounds and extract an immutable snapshot under lock for thread-safe replay."""
        eff_offset = self.max_replay_offset if max_offset is None else int(max_offset)
        br = self.active_branch
        if not br.checkpoints:
            raise ReplayBoundaryError(
                {
                    "code": "no_checkpoints",
                    "message": f"No checkpoints recorded on branch '{br.branch_id}'.",
                    "earliest_tick": br.earliest_tick,
                    "latest_tick": br.head_tick,
                    "requested_tick": target_tick,
                    "reconstructable_intervals": [],
                    "gaps": [],
                }
            )
        earliest = min(br.checkpoints.keys())
        latest = br.head_tick
        intervals, gaps, continuous_from, _ = self._compute_coverage(br, eff_offset)
        if target_tick < earliest or target_tick > latest:
            raise ReplayBoundaryError(
                {
                    "code": "out_of_history",
                    "message": (
                        f"Requested historical tick {target_tick} is outside recorded history "
                        f"[{earliest}, {latest}] on branch '{br.branch_id}'. Use explicit forecast for future ticks."
                    ),
                    "branch_id": br.branch_id,
                    "earliest_tick": earliest,
                    "latest_tick": latest,
                    "continuous_from_tick": continuous_from,
                    "reconstructable_intervals": intervals,
                    "gaps": gaps,
                    "requested_tick": target_tick,
                }
            )

        avail = sorted(t for t in br.checkpoints.keys() if t <= target_tick)
        if not avail:
            raise ReplayBoundaryError(
                {
                    "code": "out_of_history",
                    "message": f"No checkpoint at or before tick {target_tick} on branch '{br.branch_id}'.",
                    "earliest_tick": earliest,
                    "latest_tick": latest,
                    "continuous_from_tick": continuous_from,
                    "reconstructable_intervals": intervals,
                    "gaps": gaps,
                    "requested_tick": target_tick,
                }
            )
        cp_tick = avail[-1]
        offset = target_tick - cp_tick
        if offset > eff_offset:
            raise ReplayBoundaryError(
                {
                    "code": "checkpoint_gap",
                    "message": (
                        f"Requested tick {target_tick} falls inside a checkpoint eviction gap "
                        f"({offset} ticks past nearest checkpoint {cp_tick}; max_offset={eff_offset}). "
                        f"Reconstructable intervals: {intervals}"
                    ),
                    "branch_id": br.branch_id,
                    "earliest_tick": earliest,
                    "latest_tick": latest,
                    "continuous_from_tick": continuous_from,
                    "reconstructable_intervals": intervals,
                    "gaps": gaps,
                    "max_replay_offset": eff_offset,
                    "requested_tick": target_tick,
                }
            )
        entry = br.checkpoints[cp_tick]
        journal_slice = [
            copy.deepcopy(ev)
            for ev in br.journal
            if cp_tick <= ev.tick <= target_tick
        ]
        return ReplaySnapshot(
            branch_id=br.branch_id,
            cp_tick=cp_tick,
            captured_after_seq=entry.captured_after_seq,
            target_tick=target_tick,
            compressed_state=entry.compressed_state,
            journal_slice=journal_slice,
        )

    @staticmethod
    def _decode_checkpoint_blob(blob: bytes) -> dict[str, Any]:
        """Shared transactional decoder for raw, zlib-compressed, and compact replay/forecast checkpoints."""
        from .serializer import SaveValidationError

        try:
            raw_obj = json.loads(zlib.decompress(blob).decode("utf-8"))
        except Exception as exc:
            raise SaveValidationError(f"Corrupted compressed checkpoint blob: {exc}") from exc
        try:
            return unpack_compact_state(raw_obj)
        except Exception as exc:
            raise SaveValidationError(f"Invalid compact checkpoint payload: {exc}") from exc

    @staticmethod
    def reconstruct(snap: ReplaySnapshot) -> tuple[Any, int]:
        """Restore an independent engine at the requested tick and count applied inputs."""
        from .serializer import import_simulation_state

        raw = EvolutionReplayManager._decode_checkpoint_blob(snap.compressed_state)
        replay_eng = import_simulation_state(raw)
        replay_eng.auto_checkpoints = False

        events_by_tick: dict[int, list[JournalEntry]] = {}
        for ev in snap.journal_slice:
            if ev.tick == snap.cp_tick and ev.seq <= snap.captured_after_seq:
                continue
            events_by_tick.setdefault(ev.tick, []).append(ev)

        # Replay interventions at checkpoint tick occurring strictly after snapshot sequence
        for ev in sorted(events_by_tick.get(snap.cp_tick, []), key=lambda e: e.seq):
            replay_eng.apply_external_action(ev.kind, ev.payload, record_journal=False)

        for step_t in range(snap.cp_tick + 1, snap.target_tick + 1):
            replay_eng.step_once()
            for ev in sorted(events_by_tick.get(step_t, []), key=lambda e: e.seq):
                replay_eng.apply_external_action(ev.kind, ev.payload, record_journal=False)

        return replay_eng, sum(len(v) for v in events_by_tick.values())

    @staticmethod
    def replay_snapshot_to_tick(snap: ReplaySnapshot) -> dict[str, Any]:
        """Deterministically reconstruct historical tick from an immutable ReplaySnapshot."""
        replay_eng, applied = EvolutionReplayManager.reconstruct(snap)
        frame = replay_eng.get_frame_payload(include_terrain=True)
        lineages = [lin.to_dict() for lin in replay_eng.world.lineages.values()]
        inspectors = {
            o.id: (replay_eng.world.inspect_organism(o.id) or o.to_inspector_dict())
            for o in replay_eng.world.organisms
        }
        return {
            "mode": "historical_replay",
            "branch_id": snap.branch_id,
            "source_checkpoint_tick": snap.cp_tick,
            "target_tick": replay_eng.world.tick,
            "journal_events_replayed": applied,
            "execution_config": {
                "compute_config": replay_eng.compute_config.to_dict(),
                "execution_mode": replay_eng.compute_config.execution_mode_label(),
            },
            "frame": frame,
            "lineages": lineages,
            "organisms_detail": inspectors,
        }

    def replay_to_tick(self, target_tick: int, max_offset: int | None = None) -> dict[str, Any]:
        """Synchronously capture snapshot and deterministically reconstruct historical tick."""
        snap = self.snapshot_for_replay(target_tick, max_offset=max_offset)
        return self.replay_snapshot_to_tick(snap)

    def snapshot_for_forecast(self, checkpoint_tick: int, forward_ticks: int) -> ForecastSnapshot:
        """Capture an immutable compressed checkpoint snapshot under lock for safe concurrent forecasting."""
        if forward_ticks < 1 or forward_ticks > 2000:
            raise ValueError("forward_ticks must be in [1, 2000]")
        br = self.active_branch
        if checkpoint_tick not in br.checkpoints:
            raise KeyError(f"No checkpoint found at tick {checkpoint_tick} on branch '{br.branch_id}'")
        return ForecastSnapshot(
            branch_id=br.branch_id,
            checkpoint_tick=checkpoint_tick,
            forward_ticks=forward_ticks,
            compressed_state=br.checkpoints[checkpoint_tick].compressed_state,
        )

    @staticmethod
    def run_forecast_snapshot(snap: ForecastSnapshot) -> dict[str, Any]:
        """Execute an isolated forward forecast outside locks from a captured ForecastSnapshot."""
        from .serializer import import_simulation_state

        raw = EvolutionReplayManager._decode_checkpoint_blob(snap.compressed_state)
        sim = import_simulation_state(raw)
        sim.auto_checkpoints = False
        sim.run_ticks(snap.forward_ticks)
        return {
            "mode": "explicit_forecast",
            "source_branch_id": snap.branch_id,
            "source_checkpoint_tick": snap.checkpoint_tick,
            "forecast_ticks": snap.forward_ticks,
            "target_tick": sim.world.tick,
            "execution_config": {
                "compute_config": sim.compute_config.to_dict(),
                "execution_mode": sim.compute_config.execution_mode_label(),
            },
            "frame": sim.get_frame_payload(include_terrain=True),
        }

    def forecast_from_checkpoint(self, checkpoint_tick: int, forward_ticks: int) -> dict[str, Any]:
        """Explicitly run an isolated forward forecast from a checkpoint without altering timelines."""
        snap = self.snapshot_for_forecast(checkpoint_tick, forward_ticks)
        return self.run_forecast_snapshot(snap)

    def restore_engine_at_checkpoint(
        self,
        checkpoint_tick: int,
        branch_seed: int | None = None,
        config_patch: dict[str, Any] | None = None,
        source_branch_id: str | None = None,
    ) -> Any:
        """Transactionally restore checkpoint into a fresh isolated branch timeline.

        Strictly validates unknown config_patch fields, reset-required transitions,
        and live state population/resource invariants BEFORE mutating branch state.
        """
        from .serializer import import_simulation_state

        src_id = source_branch_id or self.active_branch_id
        if src_id not in self.branches:
            raise KeyError(f"Unknown branch '{src_id}'")
        src_branch = self.branches[src_id]
        if checkpoint_tick not in src_branch.checkpoints:
            raise KeyError(f"No checkpoint found at tick {checkpoint_tick} on branch '{src_id}'")

        entry = src_branch.checkpoints[checkpoint_tick]
        raw = EvolutionReplayManager._decode_checkpoint_blob(entry.compressed_state)
        restored = import_simulation_state(raw)

        # Validate & apply optional config_patch BEFORE creating the new branch (atomic/transactional)
        if config_patch is not None:
            _validate_config_patch_keys(config_patch)
            if config_patch:
                cfg_dict = restored.config.model_dump()
                for section, vals in config_patch.items():
                    cfg_dict[section].update(vals)
                try:
                    new_cfg = SimulationConfig.model_validate(cfg_dict)
                except Exception as exc:
                    raise BranchConfigError(
                        {"message": f"Invalid branch configuration override: {exc}"}
                    ) from exc

                diff = classify_config_changes(restored.config, new_cfg)
                conflicts = restored.check_config_state_invariants(new_cfg)
                if diff["reset_required"] or conflicts:
                    raise BranchConfigError(
                        {
                            "message": (
                                "Branch configuration override violates reset-required topology or "
                                "restored state invariants."
                            ),
                            "reset_required_fields": diff["reset_required"],
                            "invariant_conflicts": conflicts,
                        }
                    )
                restored.apply_external_action("live_config", new_cfg.model_dump(), record_journal=False)

        w = restored.world
        if branch_seed is not None:
            new_seed = int(branch_seed)
            restored.config.seed = new_seed
            w.config.seed = new_seed
            w.streams = RandomStreams.from_seed(new_seed)
            w.rng = w.streams.behavior
            w._record_event(
                "branch",
                f"Branched from {src_id}@{checkpoint_tick} with seed {new_seed}",
            )
        else:
            w._record_event(
                "branch",
                f"Restored isolated timeline branch from {src_id}@{checkpoint_tick}",
            )

        # Create clean isolated branch timeline anchored strictly at checkpoint_tick (zero future leakage)
        self._branch_seq += 1
        new_branch_id = f"branch-{self._branch_seq}"
        if len(self.branch_order) >= self.max_branches:
            evict_id = next(
                (bid for bid in self.branch_order if bid != self.active_branch_id and bid != src_id),
                self.branch_order[0],
            )
            self.branch_order.remove(evict_id)
            self.branches.pop(evict_id, None)

        new_branch = BranchTimeline(
            branch_id=new_branch_id,
            parent_branch_id=src_id,
            fork_tick=checkpoint_tick,
            seed=int(restored.config.seed),
            head_tick=checkpoint_tick,
            earliest_tick=checkpoint_tick,
            created_at_wall=time.time(),
        )
        self.branches[new_branch_id] = new_branch
        self.branch_order.append(new_branch_id)
        self.active_branch_id = new_branch_id

        restored.auto_checkpoints = True
        restored.replay = self
        self.capture_checkpoint(restored)
        self.record_tick_events(
            restored,
            [e.get("message", "") for e in w.event_log if e.get("tick") == w.tick],
        )
        return restored


def compare_genomes_and_brains(
    record_a: dict[str, Any],
    record_b: dict[str, Any],
    label_a: str = "A",
    label_b: str = "B",
) -> dict[str, Any]:
    """Compare physical genomes and neural networks between two organisms or generation archives."""
    g_dict_a = record_a.get("genome", record_a)
    g_dict_b = record_b.get("genome", record_b)
    ga = Genome.from_dict(g_dict_a, strict=False)
    gb = Genome.from_dict(g_dict_b, strict=False)

    vec_a = ga.normalized_array()
    vec_b = gb.normalized_array()
    phys_dist = float(np.linalg.norm(vec_a - vec_b) / np.sqrt(max(1, len(vec_a))))

    trait_diffs = []
    for name in GENE_NAMES:
        va = float(getattr(ga, name))
        vb = float(getattr(gb, name))
        lo, hi = GENE_BOUNDS[name]
        trait_diffs.append(
            {
                "gene": name,
                "value_a": round(va, 4),
                "value_b": round(vb, 4),
                "delta": round(vb - va, 4),
                "normalized_delta": round((vb - va) / max(1e-9, hi - lo), 4),
            }
        )

    neural_comp: dict[str, Any] = {"compatible": False}
    if ga.neural_weights is not None and gb.neural_weights is not None:
        if ga.neural_weights.shape == gb.neural_weights.shape:
            wa = ga.neural_weights * ga.neural_mask if ga.neural_mask is not None else ga.neural_weights
            wb = gb.neural_weights * gb.neural_mask if gb.neural_mask is not None else gb.neural_weights
            na = float(np.linalg.norm(wa))
            nb = float(np.linalg.norm(wb))
            cosine = float(np.dot(wa, wb) / max(1e-9, na * nb))
            l2 = float(np.linalg.norm(wa - wb))
            rms = float(np.sqrt(np.mean((wa - wb) ** 2)))
            dens_a = float(np.mean(ga.neural_mask > 0.5)) if ga.neural_mask is not None else 1.0
            dens_b = float(np.mean(gb.neural_mask > 0.5)) if gb.neural_mask is not None else 1.0
            neural_comp = {
                "compatible": True,
                "param_count": int(wa.shape[0]),
                "l2_distance": round(l2, 4),
                "rms_weight_diff": round(rms, 4),
                "cosine_similarity": round(cosine, 4),
                "density_a": round(dens_a, 4),
                "density_b": round(dens_b, 4),
                "norm_a": round(na, 4),
                "norm_b": round(nb, 4),
            }
        else:
            neural_comp = {
                "compatible": False,
                "reason": f"Weight vector dimensions differ ({ga.neural_weights.shape[0]} vs {gb.neural_weights.shape[0]})",
            }

    return {
        "label_a": label_a,
        "label_b": label_b,
        "physical_euclidean_distance": round(phys_dist, 4),
        "trait_diffs": trait_diffs,
        "neural_comparison": neural_comp,
    }
