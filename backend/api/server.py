"""FastAPI REST & WebSocket API decoupling simulation execution from the web UI (V2)."""

from __future__ import annotations

import asyncio
from collections import deque
from contextlib import asynccontextmanager
import json
import logging
import os
from pathlib import Path
import threading
import time
from typing import Any, Literal
from fastapi import FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field

from ..analytics.ancestry import build_ancestry_tree, compute_genetic_clusters, summarize_lineages
from ..analytics.scientific import (
    compute_behavioral_clusters,
    compute_behavioral_diversity,
    compute_fitness_landscape,
    compute_neural_complexity_summary,
    compute_selection_pressure_analysis,
)
from ..engine.config import (
    SimulationConfig,
    classify_config_changes,
)
from ..engine.genetics import EcologicalRole
from ..engine.simulation import ConfigInvariantError, SimulationEngine
from ..persistence.database import ExperimentDatabase
from ..persistence.replay import (
    BranchConfigError,
    EvolutionReplayManager,
    ReplayBoundaryError,
    compare_genomes_and_brains,
)
from ..persistence.serializer import (
    SAVE_SCHEMA_VERSION,
    SaveValidationError,
    export_simulation_state,
    import_simulation_state,
)
from ..scenarios.experiment_runner import (
    ExperimentJobManager,
    JobConflictError,
    JobQueueFullError,
    compare_experiments,
    experiment_to_csv,
    run_batch_experiment,
    run_parameter_sweep,
)
from ..scenarios.generation_benchmark import evaluate_archived_generations
from ..scenarios.neuroevolution_study import (
    ablation_raw_to_csv,
    ablation_summary_to_csv,
    get_ablation_group_specs,
    get_study_profiles,
    list_persisted_ablation_studies,
    load_persisted_ablation_result,
    resume_ablation_study,
    run_neuroevolution_ablation_study,
)
from ..scenarios.presets import get_scenario_presets
from ..scenarios.research_runner import (
    RESEARCH_CODE_VERSION,
    CampaignAlreadyCompletedError,
    CampaignLockError,
    ResearchCheckpointError,
    is_campaign_lease_active,
    list_persisted_campaigns,
    research_campaign_to_csv,
    resume_research_campaign,
    run_research_campaign,
)

logger = logging.getLogger("evoworld.api")


class SpeedRequest(BaseModel):
    speed_multiplier: float = Field(ge=0.25, le=20.0)


class StepRequest(BaseModel):
    ticks: int = Field(default=1, ge=1, le=5000)


class ResetRequest(BaseModel):
    config: SimulationConfig | None = None
    scenario_id: str | None = None


class BatchExperimentRequest(BaseModel):
    label: str = "Batch Experiment"
    scenario_id: str | None = None
    config: SimulationConfig | None = None
    ticks: int = Field(default=800, ge=50, le=50000)
    seeds: list[int] = Field(default_factory=lambda: [42, 101, 202], min_length=1, max_length=50)


class CompareExperimentsRequest(BaseModel):
    label_a: str = "Control (A)"
    label_b: str = "Treatment (B)"
    config_a: SimulationConfig
    config_b: SimulationConfig
    custom_founders_mode_a: str | None = None
    custom_founders_mode_b: str | None = None
    ticks: int = Field(default=800, ge=50, le=15000)
    seeds: list[int] = Field(default_factory=lambda: [42, 101, 202], min_length=1, max_length=12)


class ParameterSweepRequest(BaseModel):
    label: str = "Parameter Sweep"
    scenario_id: str | None = None
    config: SimulationConfig | None = None
    param_path: str
    values: list[float | int | str | bool] = Field(min_length=2, max_length=12)
    ticks: int = Field(default=500, ge=50, le=10000)
    seeds: list[int] = Field(default_factory=lambda: [42, 101, 202], min_length=1, max_length=8)


class SandboxInterventionRequest(BaseModel):
    action: Literal[
        "spawn_organism",
        "spawn_food",
        "introduce_predators",
        "trigger_outbreak",
        "set_temperature",
        "trigger_scarcity",
    ]
    x: float | None = Field(default=None, ge=0.0)
    y: float | None = Field(default=None, ge=0.0)
    role: EcologicalRole = "herbivore"
    count: int = Field(default=5, ge=1, le=200)
    temperature: float | None = Field(default=None, ge=-20.0, le=60.0)
    food_multiplier: float | None = Field(default=None, ge=0.0, le=3.0)


class SaveImportRequest(BaseModel):
    payload: dict[str, Any]


class BenchmarkEvaluateRequest(BaseModel):
    eval_seed: int = Field(default=9001, ge=0)
    eval_seeds: list[int] | None = Field(default=None, min_length=1, max_length=10)
    replicates: int = Field(default=2, ge=1, le=10)
    target_generations: list[int] | None = None
    max_per_generation: int = Field(default=3, ge=1, le=6)
    max_ticks_per_trial: int = Field(default=160, ge=40, le=400)


class ReplayInspectRequest(BaseModel):
    target_tick: int = Field(ge=0)


class ReplayForecastRequest(BaseModel):
    checkpoint_tick: int = Field(ge=0)
    forward_ticks: int = Field(default=50, ge=1, le=2000)


class ReplayRestoreRequest(BaseModel):
    checkpoint_tick: int = Field(ge=0)
    branch_seed: int | None = Field(default=None, ge=0, le=2_147_483_647)
    config_patch: dict[str, Any] | None = None
    source_branch_id: str | None = None


class OrganismCompareRequest(BaseModel):
    org_id_a: int | None = None
    org_id_b: int | None = None
    archive_id_a: str | None = None
    archive_id_b: str | None = None


class ResearchCampaignRequest(BaseModel):
    label: str = "Headless Research Campaign"
    scenario_id: str | None = None
    config: SimulationConfig | None = None
    seeds: list[int] = Field(default_factory=lambda: [42 + i for i in range(5)], min_length=1, max_length=50)
    max_ticks: int = Field(default=1500, ge=50, le=50000)
    target_generation: int | None = Field(default=None, ge=2, le=1000)
    parallel_workers: int = Field(default=1, ge=1, le=16)
    checkpoint_interval: int = Field(default=500, ge=0, le=10000)
    evaluate_benchmarks: bool = False


class AblationStudyRequest(BaseModel):
    profile: Literal["smoke", "pilot", "full"] = "pilot"
    group_ids: list[str] | None = Field(default=None, min_length=1, max_length=20)
    seeds: list[int] | None = Field(default=None, min_length=1, max_length=50)
    max_ticks: int | None = Field(default=None, ge=20, le=10000)
    population_size: int | None = Field(default=None, ge=12, le=500)
    eval_seeds: list[int] | None = Field(default=None, min_length=1, max_length=10)
    eval_max_ticks: int | None = Field(default=None, ge=30, le=300)
    evaluate_benchmarks: bool = True
    parallel_workers: int = Field(default=1, ge=1, le=16)


class AppState:
    """Holds active simulation engine, WebSocket clients, jobs, and SQLite persistence."""

    def __init__(self) -> None:
        self.engine = SimulationEngine(
            SimulationConfig(), auto_checkpoints=True, checkpoint_interval=100
        )
        self.engine_lock = threading.RLock()
        self.clients: set[WebSocket] = set()
        self.db = ExperimentDatabase()
        self.jobs = ExperimentJobManager(max_workers=2)
        self.last_experiment_result: dict[str, Any] | None = None
        self.last_research_result: dict[str, Any] | None = None
        self.last_ablation_result: dict[str, Any] | None = None
        self._sim_task: asyncio.Task | None = None


state = AppState()


async def _broadcast_frame(include_terrain: bool = False) -> None:
    if not state.clients:
        return
    frame = state.engine.get_frame_payload(include_terrain=include_terrain)
    msg = json.dumps(frame)
    dead: list[WebSocket] = []
    for ws in list(state.clients):
        try:
            await asyncio.wait_for(ws.send_text(msg), timeout=1.5)
        except Exception as exc:
            logger.debug("Removing slow/disconnected WebSocket client: %s", exc)
            dead.append(ws)
    for ws in dead:
        state.clients.discard(ws)


async def _simulation_loop() -> None:
    """Background loop advancing simulation ticks decoupled from WebSocket broadcast FPS."""
    base_tps = 22.0
    last_broadcast = 0.0
    while True:
        try:
            if state.engine.running:
                t0 = time.perf_counter()
                speed = state.engine.speed_multiplier
                steps = max(1, min(8, int(round(speed))))
                for _ in range(steps):
                    state.engine.step_once()

                now = time.perf_counter()
                if now - last_broadcast >= 0.045:
                    await _broadcast_frame(include_terrain=False)
                    last_broadcast = now

                target_interval = steps / (base_tps * max(0.25, speed))
                elapsed = time.perf_counter() - t0
                await asyncio.sleep(max(0.005, target_interval - elapsed))
            else:
                await asyncio.sleep(0.05)
        except asyncio.CancelledError:
            break
        except Exception as exc:
            logger.exception("Simulation loop error; pausing simulation cleanly")
            state.engine.running = False
            state.engine.last_error = str(exc)
            await _broadcast_frame(include_terrain=False)
            await asyncio.sleep(0.2)


@asynccontextmanager
async def lifespan(app: FastAPI):
    state.jobs.ensure_started()
    state._sim_task = asyncio.create_task(_simulation_loop())
    try:
        yield
    finally:
        if state._sim_task is not None:
            state._sim_task.cancel()
            try:
                await state._sim_task
            except asyncio.CancelledError:
                pass
        state.jobs.shutdown()


def _resolve_scenario_or_config(
    scenario_id: str | None,
    config: SimulationConfig | None,
) -> tuple[SimulationConfig, str | None]:
    presets = get_scenario_presets()
    custom_mode: str | None = None
    if scenario_id is not None:
        preset = presets.get(scenario_id)
        if preset is None:
            raise HTTPException(status_code=404, detail=f"Unknown scenario '{scenario_id}'")
        cfg = preset.config.model_copy(deep=True) if config is None else config
        custom_mode = preset.custom_founders_mode
        return cfg, custom_mode
    return (config.model_copy(deep=True) if config is not None else state.engine.config.model_copy(deep=True)), None


_DEFAULT_ALLOWED_ORIGINS: tuple[str, ...] = (
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:4173",
    "http://127.0.0.1:4173",
    "http://localhost:8000",
    "http://127.0.0.1:8000",
)
_DEFAULT_ALLOWED_HOSTS: tuple[str, ...] = (
    "localhost",
    "127.0.0.1",
    "::1",
    "[::1]",
    "testserver",
)
_MUTATING_HTTP_METHODS: frozenset[str] = frozenset({"POST", "PUT", "PATCH", "DELETE"})


def _normalize_origin(raw_origin: str) -> str:
    return raw_origin.strip().rstrip("/").lower()


def _extract_hostname(raw_host: str) -> str:
    h = raw_host.strip().lower()
    if h.startswith("["):
        end_idx = h.find("]")
        if end_idx != -1:
            return h[1:end_idx]
    return h.split(":", 1)[0]


def _resolve_allowed_origins() -> list[str]:
    env_val = os.environ.get("EVOWORLD_ALLOWED_ORIGINS", "")
    if env_val.strip():
        return [o.strip().rstrip("/") for o in env_val.split(",") if o.strip()]
    return list(_DEFAULT_ALLOWED_ORIGINS)


def _resolve_allowed_hosts() -> set[str]:
    env_val = os.environ.get("EVOWORLD_ALLOWED_HOSTS", "")
    if env_val.strip():
        return {_extract_hostname(h) for h in env_val.split(",") if h.strip()}
    return {_extract_hostname(h) for h in _DEFAULT_ALLOWED_HOSTS}


def _is_trusted_origin(raw_origin: str | None, allowed_origins_lower: set[str]) -> bool:
    if raw_origin is None:
        return True
    if "*" in allowed_origins_lower:
        return True
    norm = _normalize_origin(raw_origin)
    return bool(norm) and norm in allowed_origins_lower


def _is_trusted_host(raw_host: str | None, allowed_hosts_lower: set[str]) -> bool:
    if raw_host is None or not raw_host.strip():
        return False
    if "*" in allowed_hosts_lower:
        return True
    return _extract_hostname(raw_host) in allowed_hosts_lower


def create_app() -> FastAPI:
    with state.engine_lock:
        state.engine = SimulationEngine(
            SimulationConfig(), auto_checkpoints=True, checkpoint_interval=100
        )
        state.clients.clear()
        state.last_experiment_result = None
        state.last_research_result = None
        state.last_ablation_result = None
    app = FastAPI(
        title="EvoWorld: Echoes of Extinction Artificial Life & Neuroevolution Laboratory API",
        version="4.0.0",
        lifespan=lifespan,
    )
    allowed_origins = _resolve_allowed_origins()
    allowed_origins_set = {_normalize_origin(o) for o in allowed_origins}
    allowed_hosts_set = _resolve_allowed_hosts()

    @app.middleware("http")
    async def local_laboratory_origin_and_host_guard(request: Request, call_next: Any) -> Any:
        raw_host = request.headers.get("host")
        if not _is_trusted_host(raw_host, allowed_hosts_set):
            logger.warning("Blocked HTTP %s %s from untrusted Host=%r", request.method, request.url.path, raw_host)
            return JSONResponse(
                status_code=403,
                content={
                    "detail": (
                        f"Untrusted Host header '{raw_host}' rejected by EvoWorld local laboratory policy. "
                        "Configure EVOWORLD_ALLOWED_HOSTS only when binding intentionally on a trusted local address."
                    )
                },
            )
        if request.method.upper() in _MUTATING_HTTP_METHODS:
            raw_origin = request.headers.get("origin")
            if raw_origin is not None and not _is_trusted_origin(raw_origin, allowed_origins_set):
                logger.warning(
                    "Blocked state-mutating HTTP %s %s from untrusted Origin=%r",
                    request.method,
                    request.url.path,
                    raw_origin,
                )
                return JSONResponse(
                    status_code=403,
                    content={
                        "detail": (
                            f"Untrusted Origin '{raw_origin}' rejected for state-mutating laboratory request. "
                            "Configure EVOWORLD_ALLOWED_ORIGINS for custom local frontend ports."
                        )
                    },
                )
        return await call_next(request)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": "4.0.0",
            "schema_version": SAVE_SCHEMA_VERSION,
            "research_code_version": RESEARCH_CODE_VERSION,
            "tick": state.engine.world.tick,
            "population": len(state.engine.world.organisms),
            "running": state.engine.running,
            "last_error": state.engine.last_error,
        }

    @app.get("/api/simulation/state")
    async def get_state(
        include_terrain: bool = True,
        include_heatmaps: bool = False,
    ) -> dict[str, Any]:
        return state.engine.get_frame_payload(
            include_terrain=include_terrain,
            include_heatmaps=include_heatmaps,
        )

    @app.get("/api/simulation/config")
    async def get_config() -> dict[str, Any]:
        return state.engine.config.model_dump()

    @app.post("/api/simulation/start")
    async def start_sim() -> dict[str, Any]:
        with state.engine.lock:
            state.engine.last_error = None
            state.engine.running = True
            state.engine.frame_seq += 1
            cur_tick = state.engine.world.tick
        await _broadcast_frame(include_terrain=False)
        return {"running": True, "tick": cur_tick}

    @app.post("/api/simulation/pause")
    async def pause_sim() -> dict[str, Any]:
        with state.engine.lock:
            state.engine.running = False
            state.engine.frame_seq += 1
            cur_tick = state.engine.world.tick
        await _broadcast_frame(include_terrain=False)
        return {"running": False, "tick": cur_tick}

    @app.post("/api/simulation/step")
    async def step_sim(req: StepRequest) -> dict[str, Any]:
        def _run_steps() -> dict[str, Any]:
            with state.engine_lock:
                eng = state.engine
                eng.running = False
                if req.ticks == 1:
                    eng.step_once()
                else:
                    eng.run_ticks(req.ticks)
                return eng.get_frame_payload(include_terrain=False)

        try:
            payload = await asyncio.to_thread(_run_steps)
        except Exception as exc:
            logger.exception("Step execution failed")
            state.engine.last_error = str(exc)
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        await _broadcast_frame(include_terrain=False)
        return payload

    @app.post("/api/simulation/speed")
    async def set_speed(req: SpeedRequest) -> dict[str, Any]:
        with state.engine_lock:
            res = state.engine.apply_external_action("speed", {"speed_multiplier": req.speed_multiplier})
        await _broadcast_frame(include_terrain=False)
        return {"speed_multiplier": res["speed_multiplier"]}

    @app.post("/api/simulation/reset")
    async def reset_sim(req: ResetRequest) -> dict[str, Any]:
        with state.engine_lock:
            cfg, custom_mode = _resolve_scenario_or_config(req.scenario_id, req.config)
            state.engine.reset(config=cfg, custom_founders_mode=custom_mode)
            payload = state.engine.get_frame_payload(include_terrain=True)
        await _broadcast_frame(include_terrain=True)
        return payload

    @app.put("/api/simulation/config")
    async def update_live_config(
        cfg: SimulationConfig,
        allow_reset: bool = Query(default=False),
    ) -> dict[str, Any]:
        """Update live parameters or reject reset-required / invariant-breaking changes with 409."""
        with state.engine_lock:
            eng = state.engine
            with eng.lock:
                cur = eng.config
                diff = classify_config_changes(cur, cfg)
                invariant_conflicts = eng.check_config_state_invariants(cfg)

                if (diff["reset_required"] or invariant_conflicts) and not allow_reset:
                    raise HTTPException(
                        status_code=409,
                        detail={
                            "message": "Requested configuration changes require a simulation reset.",
                            "reset_required_fields": diff["reset_required"],
                            "invariant_conflicts": invariant_conflicts,
                            "immediate_fields": diff["immediate"],
                            "next_tick_fields": diff["next_tick"],
                        },
                    )

                if (diff["reset_required"] or invariant_conflicts) and allow_reset:
                    mode = eng.world.custom_founders_mode
                    eng.reset(config=cfg, custom_founders_mode=mode)
                else:
                    eng.apply_external_action("live_config", cfg.model_dump())
            res_cfg = eng.config.model_dump()

        await _broadcast_frame(include_terrain=bool(diff["reset_required"] or invariant_conflicts))
        return {
            "config": res_cfg,
            "applied": diff,
            "reset_performed": bool((diff["reset_required"] or invariant_conflicts) and allow_reset),
        }

    @app.post("/api/sandbox/intervene")
    async def sandbox_intervene(req: SandboxInterventionRequest) -> dict[str, Any]:
        """Interactive Sandbox intervention clearly flagged and journaled for deterministic replay."""
        with state.engine_lock:
            eng = state.engine
            res = eng.apply_external_action("sandbox", req.model_dump())
            frame = eng.get_frame_payload(include_terrain=False)
        await _broadcast_frame(include_terrain=False)
        return {
            "status": "ok",
            "message": res["message"],
            "frame": frame,
        }

    @app.get("/api/organisms/{org_id}")
    async def inspect_organism(org_id: int) -> dict[str, Any]:
        with state.engine_lock, state.engine.lock:
            eng = state.engine
            payload = eng.world.inspect_organism(org_id)
            if payload is None:
                raise HTTPException(status_code=404, detail=f"Organism {org_id} not found")
            return {**payload, "world_id": eng.world_id, "branch_id": eng.replay.active_branch.branch_id}

    @app.get("/api/specimens")
    async def specimens(
        deceased: bool = False,
        prefix: str = Query(default="", pattern=r"^[0-9]{0,12}$"),
        offset: int = Query(default=0, ge=0, le=60000),
    ) -> dict[str, Any]:
        """Search retained records without transferring complete genomes or neural arrays."""
        with state.engine_lock, state.engine.lock:
            eng = state.engine
            w = eng.world
            source = reversed(w.dead_records) if deceased else iter(w.organisms)
            found = [o for o in source if str(o.id).startswith(prefix)]
            return {
                "world_id": eng.world_id, "tick": w.tick, "matches": len(found),
                "retained": len(w.dead_records), "capacity": w.dead_records.maxlen,
                "records": [
                    {"id": o.id, "lineage": o.lineage_id, "age": o.age, "role": o.phenotype.role,
                     "tick": w.tick if o.alive else o.death_tick, "cause": o.cause_of_death}
                    for o in found[offset:offset + 16]
                ],
            }

    @app.get("/api/specimens/{org_id}/stage")
    async def specimen_stage(
        org_id: int, world_id: str, tick: int = Query(ge=0)
    ) -> dict[str, Any]:
        """Read only one retained individual from a detached replay."""
        with state.engine_lock, state.engine.lock:
            eng = state.engine
            if eng.world_id != world_id:
                raise HTTPException(status_code=409, detail="This specimen belongs to a different world.")
            try:
                snap = eng.replay.snapshot_for_replay(tick)
            except ReplayBoundaryError as exc:
                raise HTTPException(status_code=400, detail=exc.detail["message"]) from exc
        detached, _ = await asyncio.to_thread(EvolutionReplayManager.reconstruct, snap)
        record = detached.world.inspect_organism(org_id)
        if record is None or not record["alive"]:
            raise HTTPException(status_code=404, detail="No living record for this individual at that tick.")
        return {**record, "world_id": world_id, "branch_id": snap.branch_id,
                "checkpoint_tick": snap.cp_tick}

    @app.get("/api/analytics/timeseries")
    async def get_timeseries() -> dict[str, Any]:
        with state.engine.lock:
            return {
                "tick": state.engine.world.tick,
                "death_causes": dict(state.engine.world.death_cause_totals),
                "history": list(state.engine.analytics.history),
            }

    @app.get("/api/analytics/traits")
    async def get_traits() -> dict[str, Any]:
        with state.engine.lock:
            return {
                "distributions": state.engine.analytics.trait_distributions(),
                "generations": state.engine.analytics.generation_comparison(),
            }

    @app.get("/api/analytics/correlations")
    async def get_correlations() -> dict[str, Any]:
        with state.engine.lock:
            return state.engine.analytics.correlation_analysis()

    @app.get("/api/analytics/survival")
    async def get_survival() -> dict[str, Any]:
        with state.engine.lock:
            return state.engine.analytics.survival_analysis()

    @app.get("/api/analytics/lineages_timeseries")
    async def get_lineage_timeseries() -> list[dict[str, Any]]:
        with state.engine.lock:
            return list(state.engine.analytics.lineage_history)

    @app.get("/api/analytics/clusters")
    async def get_clusters() -> dict[str, Any]:
        with state.engine.lock:
            return compute_genetic_clusters(state.engine.world)

    @app.get("/api/analytics/scientific")
    async def get_scientific_analytics(
        x_trait: str = "movement_speed",
        y_trait: str = "body_size",
        bins: int = 7,
    ) -> dict[str, Any]:
        with state.engine.lock:
            w = state.engine.world
            try:
                landscape = compute_fitness_landscape(w, x_trait=x_trait, y_trait=y_trait, bins=bins)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            return {
                "tick": w.tick,
                "neural_complexity": compute_neural_complexity_summary(w),
                "behavioral_diversity": compute_behavioral_diversity(w),
                "behavioral_clusters": compute_behavioral_clusters(w),
                "selection_pressure": compute_selection_pressure_analysis(w),
                "fitness_landscape": landscape,
            }

    @app.get("/api/benchmarks/archive")
    async def get_benchmark_archive() -> dict[str, Any]:
        with state.engine.lock:
            recs = list(state.engine.world.generation_archive)
            return {
                "archive_count": len(recs),
                "archived_generations": sorted({int(r["generation"]) for r in recs}),
                "records": [
                    {
                        "archive_id": r["archive_id"],
                        "generation": r["generation"],
                        "archived_tick": r["archived_tick"],
                        "org_id": r["org_id"],
                        "lineage_id": r["lineage_id"],
                        "role": r["role"],
                        "age_at_archive": r["age_at_archive"],
                        "offspring_at_archive": r["offspring_at_archive"],
                        "sample_category": r.get("sample_category", "representative"),
                        "sampling_method": r.get("sampling_method", "legacy"),
                        "life_stage": r.get("life_stage", "unknown"),
                        "brain_config": r.get("brain_config", {}),
                    }
                    for r in recs
                ],
            }

    @app.post("/api/benchmarks/evaluate")
    async def run_generation_benchmarks(req: BenchmarkEvaluateRequest) -> dict[str, Any]:
        if req.eval_seeds is not None and len(set(req.eval_seeds)) != len(req.eval_seeds):
            raise HTTPException(
                status_code=400,
                detail="Duplicate eval_seeds are not allowed; each replicate must use a distinct evaluation seed.",
            )
        with state.engine.lock:
            archive_copy = list(state.engine.world.generation_archive)
            bmode = state.engine.config.behavior.brain_mode
            ncfg = state.engine.config.neural.model_copy(deep=True)
        try:
            return await asyncio.to_thread(
                evaluate_archived_generations,
                archive_copy,
                bmode,
                ncfg,
                req.eval_seed,
                req.target_generations,
                req.max_per_generation,
                req.max_ticks_per_trial,
                eval_seeds=req.eval_seeds,
                replicates=req.replicates,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/replay/timeline")
    async def get_replay_timeline() -> dict[str, Any]:
        with state.engine_lock:
            eng = state.engine
            with eng.lock:
                return eng.replay.timeline_summary()

    @app.post("/api/replay/checkpoint")
    async def create_replay_checkpoint() -> dict[str, Any]:
        with state.engine_lock:
            eng = state.engine
            with eng.lock:
                entry = eng.replay.capture_checkpoint(eng)
                return {
                    "tick": entry.tick,
                    "population": entry.population,
                    "max_generation_seen": entry.max_generation_seen,
                    "compressed_kb": round(len(entry.compressed_state) / 1024.0, 1),
                }

    @app.post("/api/replay/inspect")
    async def replay_inspect_tick(req: ReplayInspectRequest) -> dict[str, Any]:
        """Thread-safe historical tick reconstruction strictly within recorded branch history."""
        with state.engine_lock:
            eng = state.engine
            with eng.lock:
                try:
                    snap = eng.replay.snapshot_for_replay(req.target_tick)
                except ReplayBoundaryError as exc:
                    raise HTTPException(status_code=400, detail=exc.detail) from exc
                except KeyError as exc:
                    raise HTTPException(status_code=404, detail=str(exc)) from exc
        return await asyncio.to_thread(EvolutionReplayManager.replay_snapshot_to_tick, snap)

    @app.post("/api/replay/forecast")
    async def replay_forecast(req: ReplayForecastRequest) -> dict[str, Any]:
        """Explicitly capture immutable snapshot under lock and run forward forecast outside lock."""
        with state.engine_lock:
            eng = state.engine
            with eng.lock:
                try:
                    snap = eng.replay.snapshot_for_forecast(req.checkpoint_tick, req.forward_ticks)
                except KeyError as exc:
                    raise HTTPException(status_code=404, detail=str(exc)) from exc
                except ValueError as exc:
                    raise HTTPException(status_code=400, detail=str(exc)) from exc
        return await asyncio.to_thread(EvolutionReplayManager.run_forecast_snapshot, snap)

    @app.post("/api/replay/restore")
    async def restore_from_checkpoint(req: ReplayRestoreRequest) -> dict[str, Any]:
        """Transactionally restore checkpoint into a fresh isolated timeline branch."""
        with state.engine_lock:
            eng = state.engine
            with eng.lock:
                try:
                    restored = eng.replay.restore_engine_at_checkpoint(
                        req.checkpoint_tick,
                        branch_seed=req.branch_seed,
                        config_patch=req.config_patch,
                        source_branch_id=req.source_branch_id,
                    )
                except KeyError as exc:
                    raise HTTPException(status_code=404, detail=str(exc)) from exc
                except BranchConfigError as exc:
                    raise HTTPException(status_code=400, detail=exc.detail) from exc
                except Exception as exc:
                    raise HTTPException(status_code=400, detail=str(exc)) from exc
                state.engine = restored
            payload = state.engine.get_frame_payload(include_terrain=True)
        await _broadcast_frame(include_terrain=True)
        return payload

    @app.post("/api/replay/compare")
    async def compare_genomes_endpoint(req: OrganismCompareRequest) -> dict[str, Any]:
        with state.engine.lock:
            w = state.engine.world
            rec_a: dict[str, Any] | None = None
            rec_b: dict[str, Any] | None = None
            label_a = "A"
            label_b = "B"
            arch_map = {r["archive_id"]: r for r in w.generation_archive}
            if req.archive_id_a and req.archive_id_a in arch_map:
                rec_a = arch_map[req.archive_id_a]
                label_a = req.archive_id_a
            elif req.org_id_a and req.org_id_a in w.org_by_id:
                o = w.org_by_id[req.org_id_a]
                rec_a = {"genome": o.genome.to_dict()}
                label_a = f"Org #{o.id} (G{o.generation})"
            if req.archive_id_b and req.archive_id_b in arch_map:
                rec_b = arch_map[req.archive_id_b]
                label_b = req.archive_id_b
            elif req.org_id_b and req.org_id_b in w.org_by_id:
                o = w.org_by_id[req.org_id_b]
                rec_b = {"genome": o.genome.to_dict()}
                label_b = f"Org #{o.id} (G{o.generation})"
            if rec_a is None or rec_b is None:
                raise HTTPException(status_code=404, detail="Could not resolve both organisms or archive IDs for comparison")
            return compare_genomes_and_brains(rec_a, rec_b, label_a=label_a, label_b=label_b)

    @app.get("/api/analytics/export/csv")
    async def export_analytics_csv() -> PlainTextResponse:
        with state.engine.lock:
            csv_data = state.engine.analytics.export_csv()
        return PlainTextResponse(
            content=csv_data,
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=evoworld_analytics.csv"},
        )

    @app.get("/api/analytics/export/json")
    async def export_analytics_json() -> PlainTextResponse:
        with state.engine.lock:
            json_data = state.engine.analytics.export_json()
        return PlainTextResponse(
            content=json_data,
            media_type="application/json",
            headers={"Content-Disposition": "attachment; filename=evoworld_analytics.json"},
        )

    @app.get("/api/ancestry/lineages")
    async def get_lineages() -> dict[str, Any]:
        with state.engine.lock:
            return summarize_lineages(state.engine.world)

    @app.get("/api/ancestry/tree")
    async def get_ancestry_tree(
        focus_org_id: int | None = None,
        lineage_id: int | None = None,
    ) -> dict[str, Any]:
        with state.engine.lock:
            return build_ancestry_tree(
                state.engine.world,
                focus_org_id=focus_org_id,
                lineage_id=lineage_id,
            )

    @app.get("/api/history/lost-ages")
    async def get_lost_ages_history(
        kind: str | None = None,
        era: str | None = None,
        role: str | None = None,
        search: str | None = None,
    ) -> dict[str, Any]:
        """Return bounded chronological world chronicle, extinct lineage archive, and active-branch replay links."""
        with state.engine_lock:
            eng = state.engine
            with eng.lock:
                w = eng.world
                tl = (
                    eng.replay.timeline_summary()
                    if hasattr(eng, "replay")
                    else {
                        "active_branch_id": "main",
                        "parent_branch_id": None,
                        "fork_tick": None,
                        "earliest_tick": 0,
                        "latest_tick": w.tick,
                        "reconstructable_intervals": [],
                        "gaps": [],
                        "checkpoints": [],
                        "branches": [],
                    }
                )
                intervals = tl.get("reconstructable_intervals", [])
                cp_ticks = sorted(int(c["tick"]) for c in tl.get("checkpoints", []))
                cp_set = set(cp_ticks)

                def _replay_meta(t: int) -> dict[str, Any]:
                    avail = any(int(a) <= t <= int(b) for a, b in intervals)
                    nearest = max((cp for cp in cp_ticks if cp <= t), default=None)
                    return {
                        "replay_available": bool(avail),
                        "exact_checkpoint": t in cp_set,
                        "nearest_checkpoint_tick": nearest,
                    }

                q = search.strip().lower() if search and search.strip() else ""
                raw_events = [e.to_dict() for e in w.history_archive.events]
                events_out: list[dict[str, Any]] = []
                for ev in raw_events:
                    if kind and kind != "all" and ev["kind"] != kind:
                        continue
                    if era and era != "all" and ev["stellar_era"] != era:
                        continue
                    if q and not (
                        q in ev["title"].lower()
                        or q in ev["detail"].lower()
                        or q in ev["kind"].lower()
                        or q in str(ev["tick"])
                    ):
                        continue
                    events_out.append({**ev, **_replay_meta(int(ev["tick"]))})

                raw_extinct = [r.to_dict() for r in w.history_archive.extinct_lineages]
                extinct_out: list[dict[str, Any]] = []
                for rec in raw_extinct:
                    if era and era != "all" and rec["stellar_era_at_extinction"] != era:
                        continue
                    if role and role != "all" and rec["founder_role"] != role:
                        continue
                    if q and not (
                        q in f"#{rec['lineage_id']}".lower()
                        or q in rec["founder_role"].lower()
                        or q in rec["strain_id"].lower()
                        or q in str(rec.get("cause_of_last_death") or "").lower()
                    ):
                        continue
                    loid_chk = rec.get("last_organism_id")
                    if not rec.get("specimen_retained") or rec.get("last_organism") is None:
                        spec_ver_status = "specimen_unavailable"
                    elif loid_chk is not None and int(loid_chk) in w.org_by_id:
                        spec_ver_status = "verified_against_retained_record"
                    else:
                        spec_ver_status = "archived_evicted_unretained"
                    extinct_out.append(
                        {
                            **rec,
                            "specimen_verification_status": spec_ver_status,
                            **_replay_meta(int(rec["last_observed_tick"])),
                        }
                    )

                active_lin_cnt = sum(1 for lin in w.lineages.values() if lin.living_count > 0)
                role_counts = {"herbivore": 0, "omnivore": 0, "carnivore": 0}
                for o in w.organisms:
                    role_counts[o.phenotype.role] = role_counts.get(o.phenotype.role, 0) + 1

                return {
                    "tick": w.tick,
                    "world_id": eng.world_id,
                    "migrated_empty": w.history_archive.migrated_empty,
                    "peak_population_known": w.history_archive.peak_population_known,
                    "baseline_tick": w.history_archive.baseline_tick,
                    "total_events_recorded": len(raw_events),
                    "total_extinct_lineages": len(raw_extinct),
                    "active_lineages_count": active_lin_cnt,
                    "role_counts": role_counts,
                    "peak_population_seen": w.history_archive.peak_population_seen,
                    "peak_population_tick": w.history_archive.peak_population_tick,
                    "species_vs_lineage_note": (
                        "EvoWorld distinguishes individual ancestral lineage extinctions "
                        "(lineage_extinction) from functional trophic role extirpation "
                        "(role_extinction) and total ecosystem collapse (global_extinction)."
                    ),
                    "integrity_scope_note": (
                        "Specimen verification cross-checks archived specimens verbatim against authoritative "
                        "retained dead_records when available, and validates genotype-phenotype invariants when "
                        "older records have rotated out of the bounded ring buffer (structural validation, not "
                        "cryptographic tamper authentication)."
                    ),
                    "timeline": tl,
                    "events": events_out,
                    "extinct_lineages": extinct_out,
                }

    @app.get("/api/scenarios")
    async def list_scenarios() -> list[dict[str, Any]]:
        presets = get_scenario_presets()
        return [
            {
                "id": p.id,
                "name": p.name,
                "description": p.description,
                "hypothesis": p.hypothesis,
                "recommended_ticks": p.recommended_ticks,
                "custom_founders_mode": p.custom_founders_mode,
                "config": p.config.model_dump(),
            }
            for p in presets.values()
        ]

    @app.post("/api/experiments/run")
    async def run_experiment(req: BatchExperimentRequest) -> dict[str, Any]:
        cfg, custom_mode = _resolve_scenario_or_config(req.scenario_id, req.config)
        result = await asyncio.to_thread(
            run_batch_experiment,
            cfg,
            req.ticks,
            req.seeds,
            custom_mode,
            req.label,
        )
        state.last_experiment_result = result
        state.db.save_experiment(
            kind="batch",
            label=result["label"],
            ticks=req.ticks,
            num_runs=result["aggregated"]["num_runs"],
            wall_seconds=result["total_wall_seconds"],
            summary=result["aggregated"],
        )
        return result

    @app.post("/api/experiments/jobs/batch")
    async def submit_batch_job(req: BatchExperimentRequest) -> dict[str, Any]:
        cfg, custom_mode = _resolve_scenario_or_config(req.scenario_id, req.config)

        def _task(progress_cb, cancel_event):
            return run_batch_experiment(
                cfg,
                ticks=req.ticks,
                seeds=req.seeds,
                custom_founders_mode=custom_mode,
                label=req.label,
                progress_cb=progress_cb,
                cancel_event=cancel_event,
            )

        def _done(res: dict[str, Any]) -> None:
            state.last_experiment_result = res
            state.db.save_experiment(
                kind="batch",
                label=res["label"],
                ticks=req.ticks,
                num_runs=res["aggregated"]["num_runs"],
                wall_seconds=res["total_wall_seconds"],
                summary=res["aggregated"],
            )

        try:
            job_id = state.jobs.submit("batch", req.label, _task, on_complete=_done)
        except JobQueueFullError as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        return {"job_id": job_id, "status": "running"}

    @app.post("/api/experiments/jobs/sweep")
    async def submit_sweep_job(req: ParameterSweepRequest) -> dict[str, Any]:
        cfg, custom_mode = _resolve_scenario_or_config(req.scenario_id, req.config)

        def _task(progress_cb, cancel_event):
            return run_parameter_sweep(
                cfg,
                param_path=req.param_path,
                values=req.values,
                ticks=req.ticks,
                seeds=req.seeds,
                custom_founders_mode=custom_mode,
                progress_cb=progress_cb,
                cancel_event=cancel_event,
            )

        def _done(res: dict[str, Any]) -> None:
            state.db.save_experiment(
                kind="sweep",
                label=f"Sweep {req.param_path}",
                ticks=req.ticks,
                num_runs=len(req.values) * len(req.seeds),
                wall_seconds=res["total_wall_seconds"],
                summary={"param_path": req.param_path, "points": res["points"]},
            )

        try:
            job_id = state.jobs.submit("sweep", f"Sweep {req.param_path}", _task, on_complete=_done)
        except JobQueueFullError as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        return {"job_id": job_id, "status": "running"}

    @app.get("/api/experiments/jobs")
    async def list_jobs() -> list[dict[str, Any]]:
        return state.jobs.list_jobs()

    @app.get("/api/experiments/jobs/{job_id}")
    async def get_job_status(job_id: str) -> dict[str, Any]:
        st = state.jobs.get_status(job_id)
        if st is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")
        return st

    @app.post("/api/experiments/jobs/{job_id}/cancel")
    async def cancel_job(job_id: str) -> dict[str, Any]:
        ok = state.jobs.cancel(job_id)
        if not ok:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")
        return {"job_id": job_id, "cancelled": True}

    @app.post("/api/experiments/jobs/{job_id}/pause")
    async def pause_job(job_id: str) -> dict[str, Any]:
        ok = state.jobs.pause(job_id)
        if not ok:
            raise HTTPException(status_code=400, detail=f"Job '{job_id}' cannot be paused")
        st = state.jobs.get_status(job_id)
        return {"job_id": job_id, "status": st["status"] if st else "pausing"}

    @app.post("/api/experiments/jobs/{job_id}/resume")
    async def resume_job(job_id: str) -> dict[str, Any]:
        ok = state.jobs.resume(job_id)
        if not ok:
            raise HTTPException(status_code=400, detail=f"Job '{job_id}' cannot be resumed")
        return {"job_id": job_id, "status": "running"}

    @app.post("/api/research/jobs")
    async def submit_research_job(req: ResearchCampaignRequest) -> dict[str, Any]:
        if len(set(req.seeds)) != len(req.seeds):
            raise HTTPException(
                status_code=400,
                detail="Duplicate seeds are not permitted in a research campaign.",
            )
        cfg, custom_mode = _resolve_scenario_or_config(req.scenario_id, req.config)

        def _task(progress_cb, cancel_event, pause_event, state_cb=None):
            res = run_research_campaign(
                cfg,
                seeds=req.seeds,
                max_ticks=req.max_ticks,
                target_generation=req.target_generation,
                custom_founders_mode=custom_mode,
                label=req.label,
                parallel_workers=req.parallel_workers,
                checkpoint_interval=req.checkpoint_interval,
                evaluate_benchmarks=req.evaluate_benchmarks,
                cancel_event=cancel_event,
                pause_event=pause_event,
                progress_cb=progress_cb,
                state_cb=state_cb,
                db=state.db,
            )
            state.last_research_result = res
            return res

        def _done(res: dict[str, Any]) -> None:
            state.last_research_result = res
            state.db.save_experiment(
                kind="research",
                label=res["label"],
                ticks=req.max_ticks,
                num_runs=res["aggregated"]["num_runs"],
                wall_seconds=res["resources"]["wall_seconds"],
                summary=res["aggregated"],
            )

        try:
            job_id = state.jobs.submit(
                "research",
                req.label,
                _task,
                on_complete=_done,
                supports_pause=True,
            )
        except JobQueueFullError as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        st = state.jobs.get_status(job_id)
        return {"job_id": job_id, "status": st["status"] if st else "queued"}

    @app.get("/api/research/campaigns")
    async def get_research_campaigns() -> list[dict[str, Any]]:
        return list_persisted_campaigns(db=state.db, limit=30)

    @app.post("/api/research/campaigns/{campaign_id}/resume")
    async def resume_persisted_research_campaign(
        campaign_id: str,
        allow_mixed_environment: bool = Query(default=False),
    ) -> dict[str, Any]:
        campaigns = list_persisted_campaigns(db=state.db, limit=200)
        match = next((c for c in campaigns if c["campaign_id"] == campaign_id), None)
        if match is None:
            raise HTTPException(status_code=404, detail=f"Research campaign '{campaign_id}' not found")
        if not match.get("integrity_ok", True) or match["status"] in (
            "corrupted",
            "legacy_unverifiable",
            "unknown_source_revision",
            "missing_manifest",
        ):
            raise HTTPException(
                status_code=422,
                detail=match.get("error") or f"Research campaign '{campaign_id}' cannot be resumed safely.",
            )
        if match["status"] == "completed":
            raise HTTPException(
                status_code=409,
                detail=f"Research campaign '{campaign_id}' is already completed and cannot be overwritten.",
            )
        if match.get("source_compatibility") != "current_source":
            raise HTTPException(
                status_code=422,
                detail=match.get("runtime_compatibility_detail")
                or match.get("error")
                or f"Historical campaign '{campaign_id}' is incompatible with current runtime for resume.",
            )
        if not allow_mixed_environment and match.get("compatible_for_resume") is False:
            raise HTTPException(
                status_code=422,
                detail=match.get("runtime_compatibility_detail")
                or match.get("error")
                or f"Campaign '{campaign_id}' requires exact runtime environment match (or explicit allow_mixed_environment=true).",
            )
        if allow_mixed_environment and match.get("compatible_for_mixed_env_resume") is False:
            raise HTTPException(
                status_code=422,
                detail=match.get("runtime_compatibility_detail")
                or match.get("error")
                or f"Campaign '{campaign_id}' is incompatible with mixed-environment resume.",
            )
        camp_dir = Path(str(match["manifest_path"])).parent
        if is_campaign_lease_active(camp_dir, campaign_id):
            raise HTTPException(
                status_code=409,
                detail=f"Research campaign '{campaign_id}' is currently active and owned by another worker.",
            )

        def _task(progress_cb, cancel_event, pause_event, state_cb=None):
            res = resume_research_campaign(
                campaign_id,
                db=state.db,
                allow_mixed_environment=allow_mixed_environment,
                cancel_event=cancel_event,
                pause_event=pause_event,
                progress_cb=progress_cb,
                state_cb=state_cb,
            )
            state.last_research_result = res
            return res

        def _done(res: dict[str, Any]) -> None:
            state.last_research_result = res
            state.db.save_experiment(
                kind="research",
                label=res["label"],
                ticks=int(res["aggregated"].get("max_ticks", match["max_ticks"])),
                num_runs=res["aggregated"]["num_runs"],
                wall_seconds=res["resources"]["wall_seconds"],
                summary=res["aggregated"],
            )

        try:
            job_id = state.jobs.submit(
                "research",
                f"Resume: {match['label']}",
                _task,
                on_complete=_done,
                supports_pause=True,
                resource_key=campaign_id,
            )
        except JobConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except JobQueueFullError as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        st = state.jobs.get_status(job_id)
        return {"job_id": job_id, "campaign_id": campaign_id, "status": st["status"] if st else "queued"}

    @app.get("/api/research/last/csv")
    async def export_last_research_csv() -> PlainTextResponse:
        if state.last_research_result is None:
            raise HTTPException(status_code=404, detail="No research campaign completed yet")
        return PlainTextResponse(
            content=research_campaign_to_csv(state.last_research_result),
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=evoworld_research_campaign.csv"},
        )

    @app.post("/api/experiments/sweep")
    async def run_sweep_sync(req: ParameterSweepRequest) -> dict[str, Any]:
        cfg, custom_mode = _resolve_scenario_or_config(req.scenario_id, req.config)
        try:
            res = await asyncio.to_thread(
                run_parameter_sweep,
                cfg,
                req.param_path,
                req.values,
                req.ticks,
                req.seeds,
                custom_mode,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        state.db.save_experiment(
            kind="sweep",
            label=f"Sweep {req.param_path}",
            ticks=req.ticks,
            num_runs=len(req.values) * len(req.seeds),
            wall_seconds=res["total_wall_seconds"],
            summary={"param_path": req.param_path, "points": res["points"]},
        )
        return res

    @app.post("/api/experiments/compare")
    async def compare_experiment_pair(req: CompareExperimentsRequest) -> dict[str, Any]:
        result = await asyncio.to_thread(
            compare_experiments,
            req.config_a,
            req.config_b,
            req.ticks,
            req.seeds,
            req.label_a,
            req.label_b,
            req.custom_founders_mode_a,
            req.custom_founders_mode_b,
        )
        state.db.save_experiment(
            kind="compare",
            label=f"{req.label_a} vs {req.label_b}",
            ticks=req.ticks,
            num_runs=len(req.seeds) * 2,
            wall_seconds=round(
                result["experiment_a"]["total_wall_seconds"]
                + result["experiment_b"]["total_wall_seconds"],
                3,
            ),
            summary=result["comparison"],
        )
        return result

    @app.get("/api/experiments/history")
    async def get_experiment_history() -> list[dict[str, Any]]:
        return state.db.list_experiments(limit=25)

    @app.get("/api/experiments/export/csv")
    async def export_last_experiment_csv() -> PlainTextResponse:
        if state.last_experiment_result is None:
            raise HTTPException(status_code=404, detail="No batch experiment has been run yet")
        return PlainTextResponse(
            content=experiment_to_csv(state.last_experiment_result),
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=evoworld_experiment.csv"},
        )

    @app.get("/api/experiments/ablation/specs")
    async def get_ablation_specs() -> dict[str, Any]:
        return {
            "groups": get_ablation_group_specs(),
            "profiles": get_study_profiles(),
        }

    @app.post("/api/experiments/ablation/run")
    async def run_ablation_sync(req: AblationStudyRequest) -> dict[str, Any]:
        try:
            res = await asyncio.to_thread(
                run_neuroevolution_ablation_study,
                profile=req.profile,
                group_ids=req.group_ids,
                seeds=req.seeds,
                max_ticks=req.max_ticks,
                population_size=req.population_size,
                eval_seeds=req.eval_seeds,
                eval_max_ticks=req.eval_max_ticks,
                evaluate_benchmarks=req.evaluate_benchmarks,
                parallel_workers=req.parallel_workers,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        state.last_ablation_result = res
        state.db.save_experiment(
            kind="ablation",
            label=f"Ablation ({res['profile']}): {len(res['group_order'])} groups x {len(res['seeds'])} seeds",
            ticks=int(res["max_ticks"]),
            num_runs=int(res["completed_runs"]),
            wall_seconds=float(res["wall_seconds"]),
            summary={"profile": res["profile"], "group_order": res["group_order"], "study_id": res["study_id"]},
        )
        return res

    @app.post("/api/experiments/jobs/ablation")
    async def submit_ablation_job(req: AblationStudyRequest) -> dict[str, Any]:
        # Validate specs eagerly so bad requests return 400 before queueing
        try:
            profiles = get_study_profiles()
            groups = get_ablation_group_specs()
            if req.profile not in profiles:
                raise ValueError(f"Unknown study profile '{req.profile}'")
            glist = req.group_ids or profiles[req.profile]["group_ids"]
            if len(set(glist)) != len(glist) or any(g not in groups for g in glist):
                raise ValueError("Invalid or duplicate ablation group_ids requested")
            slist = req.seeds or profiles[req.profile]["seeds"]
            if len(set(slist)) != len(slist):
                raise ValueError("Duplicate simulation seeds are not allowed")
            if req.eval_seeds is not None and len(set(req.eval_seeds)) != len(req.eval_seeds):
                raise ValueError("Duplicate eval_seeds are not allowed")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        def _task(progress_cb, cancel_event, pause_event, state_cb=None):
            def _ablation_prog(done: int, total: int, details: dict[str, Any] | None = None) -> None:
                try:
                    progress_cb(done, total, details)
                except TypeError:
                    progress_cb(done, total)

            res = run_neuroevolution_ablation_study(
                profile=req.profile,
                group_ids=req.group_ids,
                seeds=req.seeds,
                max_ticks=req.max_ticks,
                population_size=req.population_size,
                eval_seeds=req.eval_seeds,
                eval_max_ticks=req.eval_max_ticks,
                evaluate_benchmarks=req.evaluate_benchmarks,
                parallel_workers=req.parallel_workers,
                progress_cb=_ablation_prog,
                cancel_event=cancel_event,
                pause_event=pause_event,
                state_cb=state_cb,
            )
            state.last_ablation_result = res
            return res

        def _done(res: dict[str, Any]) -> None:
            state.last_ablation_result = res
            state.db.save_experiment(
                kind="ablation",
                label=f"Ablation ({res['profile']}): {len(res['group_order'])} groups x {len(res['seeds'])} seeds",
                ticks=int(res["max_ticks"]),
                num_runs=int(res["completed_runs"]),
                wall_seconds=float(res["wall_seconds"]),
                summary={"profile": res["profile"], "group_order": res["group_order"], "study_id": res["study_id"]},
            )

        try:
            job_id = state.jobs.submit(
                "ablation",
                f"Ablation Study ({req.profile})",
                _task,
                on_complete=_done,
                supports_pause=True,
            )
        except JobQueueFullError as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        st = state.jobs.get_status(job_id)
        return {"job_id": job_id, "status": st["status"] if st else "queued"}

    @app.get("/api/experiments/ablation/studies")
    async def get_persisted_ablation_studies() -> list[dict[str, Any]]:
        return list_persisted_ablation_studies(limit=30)

    @app.post("/api/experiments/ablation/studies/{study_id}/resume")
    async def resume_persisted_ablation_study(
        study_id: str,
        allow_mixed_environment: bool = Query(default=False),
    ) -> dict[str, Any]:
        studies = list_persisted_ablation_studies(limit=200)
        match = next((s for s in studies if s["study_id"] == study_id), None)
        if match is None:
            raise HTTPException(status_code=404, detail=f"Ablation study '{study_id}' not found")
        if not match.get("integrity_ok", True) or match["status"] in (
            "corrupted",
            "legacy_unverifiable",
            "unknown_source_revision",
        ):
            raise HTTPException(
                status_code=422,
                detail=match.get("error") or f"Ablation study '{study_id}' failed integrity verification.",
            )
        if match["status"] == "completed":
            raise HTTPException(status_code=409, detail=f"Ablation study '{study_id}' is already completed.")
        if match.get("source_compatibility") != "current_source":
            raise HTTPException(
                status_code=422,
                detail=match.get("runtime_compatibility_detail")
                or match.get("error")
                or f"Historical ablation study '{study_id}' is incompatible with current runtime for resume.",
            )
        if not allow_mixed_environment and match.get("compatible_for_resume") is False:
            raise HTTPException(
                status_code=422,
                detail=match.get("runtime_compatibility_detail")
                or match.get("error")
                or f"Ablation study '{study_id}' requires exact runtime match (or explicit allow_mixed_environment=true).",
            )
        if allow_mixed_environment and match.get("compatible_for_mixed_env_resume") is False:
            raise HTTPException(
                status_code=422,
                detail=match.get("runtime_compatibility_detail")
                or match.get("error")
                or f"Ablation study '{study_id}' is incompatible with mixed-environment resume.",
            )
        sdir = Path(str(match["manifest_path"])).parent
        if is_campaign_lease_active(sdir, study_id):
            raise HTTPException(status_code=409, detail=f"Ablation study '{study_id}' is currently active.")

        def _task(progress_cb, cancel_event, pause_event, state_cb=None):
            res = resume_ablation_study(
                study_id,
                allow_mixed_environment=allow_mixed_environment,
                cancel_event=cancel_event,
                pause_event=pause_event,
                progress_cb=progress_cb,
                state_cb=state_cb,
            )
            state.last_ablation_result = res
            return res

        def _done(res: dict[str, Any]) -> None:
            state.last_ablation_result = res
            state.db.save_experiment(
                kind="ablation",
                label=f"Ablation ({res['profile']}): {len(res['group_order'])} groups x {len(res['seeds'])} seeds",
                ticks=int(res["max_ticks"]),
                num_runs=int(res["completed_runs"]),
                wall_seconds=float(res["wall_seconds"]),
                summary={"profile": res["profile"], "group_order": res["group_order"], "study_id": res["study_id"]},
            )

        try:
            job_id = state.jobs.submit(
                "ablation",
                f"Resume: {match['label']}",
                _task,
                on_complete=_done,
                supports_pause=True,
                resource_key=study_id,
            )
        except JobConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except JobQueueFullError as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        st = state.jobs.get_status(job_id)
        return {"job_id": job_id, "study_id": study_id, "status": st["status"] if st else "queued"}

    @app.get("/api/experiments/ablation/studies/{study_id}/result")
    async def get_persisted_ablation_result_route(study_id: str) -> dict[str, Any]:
        try:
            return load_persisted_ablation_result(study_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ResearchCheckpointError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/experiments/ablation/studies/{study_id}/csv")
    async def export_persisted_ablation_csv(
        study_id: str,
        kind: Literal["raw", "summary"] = "raw",
    ) -> PlainTextResponse:
        try:
            res = load_persisted_ablation_result(study_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ResearchCheckpointError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        content = ablation_summary_to_csv(res) if kind == "summary" else ablation_raw_to_csv(res)
        fname = f"evoworld_{study_id}_{kind}.csv"
        return PlainTextResponse(
            content=content,
            media_type="text/csv",
            headers={"Content-Disposition": f"attachment; filename={fname}"},
        )

    @app.get("/api/experiments/ablation/studies/{study_id}/json")
    async def export_persisted_ablation_json(study_id: str) -> PlainTextResponse:
        try:
            res = load_persisted_ablation_result(study_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ResearchCheckpointError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        fname = f"evoworld_{study_id}.json"
        return PlainTextResponse(
            content=json.dumps(res, indent=2),
            media_type="application/json",
            headers={"Content-Disposition": f"attachment; filename={fname}"},
        )

    @app.get("/api/experiments/ablation/last/csv")
    async def export_last_ablation_csv(kind: Literal["raw", "summary"] = "raw") -> PlainTextResponse:
        if state.last_ablation_result is None:
            raise HTTPException(status_code=404, detail="No ablation study has been run yet")
        content = (
            ablation_summary_to_csv(state.last_ablation_result)
            if kind == "summary"
            else ablation_raw_to_csv(state.last_ablation_result)
        )
        fname = f"evoworld_ablation_{kind}.csv"
        return PlainTextResponse(
            content=content,
            media_type="text/csv",
            headers={"Content-Disposition": f"attachment; filename={fname}"},
        )

    @app.get("/api/experiments/ablation/last/json")
    async def export_last_ablation_json() -> PlainTextResponse:
        if state.last_ablation_result is None:
            raise HTTPException(status_code=404, detail="No ablation study has been run yet")
        return PlainTextResponse(
            content=json.dumps(state.last_ablation_result, indent=2),
            media_type="application/json",
            headers={"Content-Disposition": "attachment; filename=evoworld_ablation_study.json"},
        )

    @app.get("/api/saves/export")
    async def export_save() -> JSONResponse:
        data = export_simulation_state(state.engine)
        return JSONResponse(
            content=data,
            headers={"Content-Disposition": "attachment; filename=evoworld_save_v2.json"},
        )

    @app.post("/api/saves/import")
    async def import_save(req: SaveImportRequest) -> dict[str, Any]:
        try:
            restored = import_simulation_state(req.payload)
        except SaveValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        restored.auto_checkpoints = True
        restored.replay.reset_root(restored)
        with state.engine_lock:
            state.engine = restored
            payload = state.engine.get_frame_payload(include_terrain=True)
        await _broadcast_frame(include_terrain=True)
        return payload

    @app.websocket("/ws/simulation")
    async def ws_simulation(websocket: WebSocket) -> None:
        ws_host = websocket.headers.get("host")
        ws_origin = websocket.headers.get("origin")
        if not _is_trusted_host(ws_host, allowed_hosts_set):
            logger.warning("Rejected WebSocket handshake with untrusted Host=%r", ws_host)
            await websocket.close(code=1008, reason="Untrusted Host")
            return
        if ws_origin is not None and not _is_trusted_origin(ws_origin, allowed_origins_set):
            logger.warning("Rejected WebSocket handshake from untrusted Origin=%r", ws_origin)
            await websocket.close(code=1008, reason="Untrusted Origin")
            return
        await websocket.accept()
        state.clients.add(websocket)
        try:
            initial = state.engine.get_frame_payload(include_terrain=True)
            await websocket.send_text(json.dumps(initial))
            while True:
                raw = await websocket.receive_text()
                try:
                    cmd = json.loads(raw)
                    action = cmd.get("action")
                    if action == "start":
                        with state.engine.lock:
                            state.engine.running = True
                            state.engine.frame_seq += 1
                    elif action == "pause":
                        with state.engine.lock:
                            state.engine.running = False
                            state.engine.frame_seq += 1
                    elif action == "step":
                        state.engine.running = False
                        state.engine.step_once()
                    else:
                        await websocket.send_text(
                            json.dumps({"type": "error", "detail": f"Unknown WS action '{action}'"})
                        )
                        continue
                    await _broadcast_frame(include_terrain=False)
                except Exception as exc:
                    logger.warning("WebSocket command failed: %s", exc)
                    await websocket.send_text(
                        json.dumps({"type": "error", "detail": str(exc)})
                    )
        except WebSocketDisconnect:
            state.clients.discard(websocket)
        except Exception as exc:
            logger.debug("WebSocket closed with error: %s", exc)
            state.clients.discard(websocket)

    return app


app = create_app()
