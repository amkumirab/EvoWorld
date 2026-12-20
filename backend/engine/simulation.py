"""High-level simulation controller decoupling engine ticks from rendering/API transport (V3.1)."""

from __future__ import annotations

import threading
import time
from typing import Any
import uuid

import numpy as np

from ..analytics.collector import AnalyticsCollector
from ..persistence.replay import EvolutionReplayManager
from .config import SimulationConfig, classify_config_changes
from .genetics import Genome
from .kernel import ComputeConfig
from .world import TickSummary, World


class ConfigInvariantError(ValueError):
    """Raised when a live or branched configuration violates reset or state invariants."""

    def __init__(self, detail: dict[str, Any]) -> None:
        self.detail = detail
        super().__init__(detail.get("message", "Configuration invariant conflict"))


class SimulationEngine:
    """Thread-safe controller managing a World, AnalyticsCollector, and journaled replay state."""

    def __init__(
        self,
        config: SimulationConfig | None = None,
        custom_founders: list[tuple[Genome, float, float]] | None = None,
        custom_founders_mode: str | None = None,
        auto_checkpoints: bool = False,
        checkpoint_interval: int = 100,
        compute_config: ComputeConfig | None = None,
    ) -> None:
        self.config = config or SimulationConfig()
        self.compute_config = compute_config or ComputeConfig.reference()
        self.world = World(
            self.config,
            custom_founders=custom_founders,
            custom_founders_mode=custom_founders_mode,
            compute_config=self.compute_config,
        )
        self.analytics = AnalyticsCollector(self.world)
        self.running: bool = False
        self.speed_multiplier: float = 1.0
        self.lock = threading.RLock()
        self.world_id: str = uuid.uuid4().hex[:12]
        self.frame_seq: int = 0
        self.last_tick_duration_ms: float = 0.0
        self.last_error: str | None = None
        self.migration_warnings: list[str] = []
        self.auto_checkpoints: bool = auto_checkpoints
        self.replay = EvolutionReplayManager(checkpoint_interval=checkpoint_interval)
        if self.auto_checkpoints:
            self.replay.reset_root(self)

    def set_compute_config(self, compute_config: ComputeConfig) -> None:
        """Update active compute/spatial backend cleanly under engine lock."""
        with self.lock:
            self.compute_config = compute_config
            self.world.set_compute_config(compute_config)

    def reset(
        self,
        config: SimulationConfig | None = None,
        custom_founders: list[tuple[Genome, float, float]] | None = None,
        custom_founders_mode: str | None = None,
    ) -> None:
        """Reset simulation cleanly to tick 0 on a fresh root timeline branch."""
        with self.lock:
            self.running = False
            if config is not None:
                self.config = config
            self.world = World(
                self.config,
                custom_founders=custom_founders,
                custom_founders_mode=custom_founders_mode,
                compute_config=self.compute_config,
            )
            self.analytics = AnalyticsCollector(self.world)
            self.world_id = uuid.uuid4().hex[:12]
            self.frame_seq = 0
            self.last_tick_duration_ms = 0.0
            self.last_error = None
            self.migration_warnings = []
            if self.auto_checkpoints:
                self.replay.reset_root(self)
            else:
                self.replay.clear()

    def apply_external_action(
        self,
        kind: str,
        payload: dict[str, Any],
        record_journal: bool = True,
    ) -> dict[str, Any]:
        """Deterministically execute and optionally journal an external state mutation.

        Used identically by live REST handlers and historical checkpoint replay to guarantee
        exact bit-level reconstruction across sandbox interventions, live config edits, and
        speed changes.
        """
        with self.lock:
            w = self.world
            result: dict[str, Any] = {"kind": kind}

            if kind == "sandbox":
                w.sandbox_modified = True
                action = str(payload["action"])
                x = payload.get("x")
                y = payload.get("y")
                role = str(payload.get("role", "herbivore"))
                count = int(payload.get("count", 5))
                temp_val = payload.get("temperature")
                mult_val = payload.get("food_multiplier")
                msg = ""

                if action == "spawn_organism":
                    spawned = 0
                    for _ in range(count):
                        if len(w.organisms) >= self.config.world.max_population:
                            break
                        px, py = (
                            (float(x), float(y))
                            if (x is not None and y is not None and w.env.is_passable(float(x), float(y)))
                            else w.env.find_passable_position(w.streams.behavior)
                        )
                        org = w._spawn_founder(role, strain_id=f"sandbox_{role}", x=px, y=py)  # type: ignore[arg-type]
                        w._pending_external_energy_added += org.energy + org.biomass_energy
                        spawned += 1
                    w.org_index.rebuild(w.organisms)
                    msg = f"[Sandbox] Spawned {spawned} {role}(s)"

                elif action == "spawn_food":
                    spawned = 0
                    for _ in range(count):
                        if x is not None and y is not None:
                            px, py = w.env.find_passable_position(
                                w.streams.behavior, near_x=float(x), near_y=float(y), spread=40.0
                            )
                        else:
                            px, py = w.env.find_passable_position(w.streams.behavior)
                        food_item = w.env.spawn_food_at(px, py)
                        if food_item is not None:
                            w._pending_external_energy_added += food_item.energy
                            spawned += 1
                    msg = f"[Sandbox] Added {spawned} plant food units"

                elif action == "introduce_predators":
                    added = 0
                    for _ in range(count):
                        if len(w.organisms) >= self.config.world.max_population:
                            break
                        pred = w._spawn_founder("carnivore", strain_id="sandbox_predator")
                        w._pending_external_energy_added += pred.energy + pred.biomass_energy
                        added += 1
                    w.org_index.rebuild(w.organisms)
                    msg = f"[Sandbox] Introduced {added} predators"

                elif action == "trigger_outbreak":
                    self.config.disease.enabled = True
                    w.config.disease.enabled = True
                    uninfected = [o for o in w.organisms if o.alive and not o.infected]
                    n_inf = min(count, len(uninfected))
                    if n_inf > 0:
                        chosen = w.streams.behavior.choice(len(uninfected), size=n_inf, replace=False)
                        for idx in chosen:
                            uninfected[int(idx)].infected = True
                            uninfected[int(idx)].infection_ticks = 0
                    msg = f"[Sandbox] Triggered pathogen outbreak infecting {n_inf} organisms"

                elif action == "set_temperature":
                    temp = float(temp_val) if temp_val is not None else 32.0
                    self.config.environment.base_temperature = temp
                    w.config.environment.base_temperature = temp
                    w.env.env_cfg.base_temperature = temp
                    w.env.ambient_temperature = temp
                    msg = f"[Sandbox] Set base ambient temperature to {temp:.1f}°C"

                elif action == "trigger_scarcity":
                    mult = float(mult_val) if mult_val is not None else 0.3
                    w.env.food_multiplier = mult
                    keep = int(len(w.env.foods) * max(0.15, mult))
                    removed_e = float(sum(max(0.0, f.energy) for f in w.env.foods[keep:]))
                    w._pending_external_energy_removed += removed_e
                    w.env.foods = w.env.foods[:keep]
                    w.env.food_index.rebuild(w.env.foods)
                    msg = f"[Sandbox] Applied resource scarcity (multiplier={mult:.2f})"
                else:
                    raise ValueError(f"Unsupported sandbox action '{action}'")

                w._record_event("sandbox", msg)
                result["message"] = msg

            elif kind == "live_config":
                new_cfg = SimulationConfig.model_validate(payload)
                cur = self.config
                diff = classify_config_changes(cur, new_cfg)
                conflicts = self.check_config_state_invariants(new_cfg)
                if diff["reset_required"] or conflicts:
                    raise ConfigInvariantError(
                        {
                            "message": "Requested configuration changes require a simulation reset.",
                            "reset_required_fields": diff["reset_required"],
                            "invariant_conflicts": conflicts,
                            "immediate_fields": diff["immediate"],
                            "next_tick_fields": diff["next_tick"],
                        }
                    )

                was_disease_enabled = cur.disease.enabled
                self.config = new_cfg
                w.config = new_cfg
                w.env.world_cfg = new_cfg.world
                w.env.env_cfg = new_cfg.environment
                w.env.echo_cfg = new_cfg.echo_field
                w.env.comm_cfg = new_cfg.communication
                w.env.comm.cfg = new_cfg.communication
                np.clip(
                    w.env.echo_field,
                    0.0,
                    float(new_cfg.echo_field.max_intensity),
                    out=w.env.echo_field,
                )

                self.analytics.resize_history(new_cfg.analytics.max_history_points)
                w.resize_dead_records(new_cfg.analytics.max_dead_records)
                if cur.analytics.trail_length != new_cfg.analytics.trail_length:
                    for org in w.organisms:
                        org.record_trail_point(new_cfg.analytics.trail_length)

                if was_disease_enabled and not new_cfg.disease.enabled:
                    cleared = 0
                    for org in w.organisms:
                        if org.infected:
                            org.infected = False
                            org.infection_ticks = 0
                            cleared += 1
                    w._record_event(
                        "config",
                        f"Disease disabled: halted transmission and cleared {cleared} active infections",
                    )
                result["applied"] = diff

            elif kind == "speed":
                spd = float(payload["speed_multiplier"])
                if not (0.25 <= spd <= 20.0):
                    raise ValueError(f"speed_multiplier {spd} outside [0.25, 20.0]")
                self.speed_multiplier = spd
                result["speed_multiplier"] = spd
            else:
                raise ValueError(f"Unknown external action kind '{kind}'")

            if self.auto_checkpoints and record_journal:
                self.replay.record_journal_event(self, kind, payload)
                # Refresh active bookmarks with any newly emitted sandbox/config events
                self.replay.record_tick_events(self, [result["message"]] if "message" in result else [])

            self.frame_seq += 1
            return result

    def check_config_state_invariants(self, candidate: SimulationConfig) -> list[str]:
        """Return any invariant conflicts between `candidate` and the active world population/resources."""
        living_count = len(self.world.organisms)
        foods = self.world.env.foods
        plant_count = sum(1 for f in foods if f.kind == "plant")
        food_allowance = candidate.world.max_food + (200 if candidate.world.carrion_enabled else 0)
        conflicts: list[str] = []
        if candidate.world.max_population < living_count:
            conflicts.append(
                f"world.max_population ({candidate.world.max_population}) < living organisms ({living_count})"
            )
        if candidate.world.max_food < plant_count:
            conflicts.append(
                f"world.max_food ({candidate.world.max_food}) < active plant resources ({plant_count})"
            )
        elif len(foods) > food_allowance:
            conflicts.append(
                f"Total food count ({len(foods)}) exceeds cap ({food_allowance})"
            )
        return conflicts

    def step_once(self) -> TickSummary:
        """Advance simulation by exactly 1 fixed timestep."""
        with self.lock:
            t0 = time.perf_counter()
            summary = self.world.step()
            self.analytics.on_tick(summary)
            if self.auto_checkpoints:
                self.replay.on_tick(self, summary.events)
            self.frame_seq += 1
            self.last_tick_duration_ms = (time.perf_counter() - t0) * 1000.0
            return summary

    def run_ticks(
        self,
        n_ticks: int,
        cancel_event: threading.Event | None = None,
        progress_cb: Any = None,
        chunk_size: int = 25,
    ) -> dict[str, Any]:
        """Run n_ticks headlessly with optional cooperative mid-run cancellation & progress."""
        if n_ticks < 0:
            raise ValueError("n_ticks must be non-negative")
        t0 = time.perf_counter()
        executed = 0
        cancelled = False
        with self.lock:
            for _ in range(n_ticks):
                if cancel_event is not None and cancel_event.is_set():
                    cancelled = True
                    break
                summary = self.world.step()
                self.analytics.on_tick(summary)
                if self.auto_checkpoints:
                    self.replay.on_tick(self, summary.events)
                self.frame_seq += 1
                executed += 1
                if progress_cb is not None and (executed % chunk_size == 0 or executed == n_ticks):
                    progress_cb(executed, n_ticks)
        elapsed_s = time.perf_counter() - t0
        return {
            "ticks_executed": executed,
            "requested_ticks": n_ticks,
            "cancelled": cancelled,
            "final_tick": self.world.tick,
            "final_population": len(self.world.organisms),
            "elapsed_seconds": round(elapsed_s, 4),
            "ticks_per_second": round(executed / max(1e-6, elapsed_s), 1),
        }

    def get_frame_payload(
        self,
        include_terrain: bool = False,
        include_heatmaps: bool = False,
    ) -> dict[str, Any]:
        """Serialize compact live state for WebSocket or REST frame consumers."""
        with self.lock:
            w = self.world
            latest = self.analytics.build_snapshot(record=False)
            payload: dict[str, Any] = {
                "world_id": self.world_id,
                "frame_seq": self.frame_seq,
                "tick": w.tick,
                "running": self.running,
                "speed_multiplier": self.speed_multiplier,
                "tick_ms": round(self.last_tick_duration_ms, 3),
                "sandbox_modified": w.sandbox_modified,
                "last_error": self.last_error,
                "migration_warnings": list(self.migration_warnings),
                "world_width": self.config.world.width,
                "world_height": self.config.world.height,
                "brain_mode": self.config.behavior.brain_mode,
                "reproduction_mode": self.config.evolution.reproduction_mode,
                "disease_enabled": self.config.disease.enabled,
                "environment": {
                    "ambient_temperature": round(w.env.ambient_temperature, 2),
                    "daylight": round(w.env.daylight, 3),
                    "season_phase": round(w.env.season_phase, 3),
                    "food_multiplier": round(w.env.food_multiplier, 3),
                    "crowding_factor": round(w.env.crowding_factor, 3),
                    "echo_summary": w.env.echo_summary(),
                    "stellar_summary": w.env.stellar_summary(include_history=True),
                    "communication_summary": w.env.comm.summary_dict(
                        include_pulses=w.config.communication.enabled
                    ),
                },
                "metrics": latest,
                "energy_ledger": dict(w.last_energy_ledger),
                "death_causes": dict(w.death_cause_totals),
                "events": list(w.event_log)[-20:],
                "organisms": [o.to_render_dict() for o in w.organisms],
                "foods": [
                    {
                        "id": f.id,
                        "x": round(f.x, 1),
                        "y": round(f.y, 1),
                        "k": 1 if f.kind == "carrion" else 0,
                        "e": round(f.energy, 1),
                    }
                    for f in w.env.foods
                ],
            }
            if include_terrain:
                payload["terrain"] = w.env.to_summary_dict()
            if include_heatmaps:
                payload["heatmaps"] = {
                    "rows": w.env.rows,
                    "cols": w.env.cols,
                    "tile_size": w.env.tile_size,
                    "density": w.density_heatmap(),
                    "food": w.food_heatmap(),
                    "deaths": w.death_heatmap.tolist(),
                    "temperature": w.env.temperature_grid(),
                    "echo": np.round(w.env.echo_field, 4).tolist(),
                }
            return payload
