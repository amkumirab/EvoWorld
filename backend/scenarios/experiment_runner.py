"""Reproducible multi-seed batch experiments, sweeps, A/B comparisons, and cooperative job runner (V2.1)."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import csv
import inspect
import io
import math
import os
import threading
import time
from typing import Any, Callable
import uuid
import numpy as np

from ..engine.config import SimulationConfig, describe_config_diff
from ..engine.simulation import SimulationEngine

# Two-sided Student-t 95% critical values indexed by degrees of freedom (df = n - 1)
_T_CRIT_95: dict[int, float] = {
    1: 12.706,
    2: 4.303,
    3: 3.182,
    4: 2.776,
    5: 2.571,
    6: 2.447,
    7: 2.365,
    8: 2.306,
    9: 2.262,
    10: 2.228,
    11: 2.201,
    12: 2.179,
    15: 2.131,
    20: 2.086,
    30: 2.042,
}


class JobQueueFullError(RuntimeError):
    """Raised when the bounded background job queue is full."""


class JobConflictError(RuntimeError):
    """Raised when a job targeting an already-active resource key is submitted concurrently."""


def _t_critical_95(n: int) -> float | None:
    if n < 2:
        return None
    df = n - 1
    if df in _T_CRIT_95:
        return _T_CRIT_95[df]
    if df > 30:
        return 1.96
    # Closest smaller df key conservatively
    smaller = max(k for k in _T_CRIT_95 if k <= df)
    return _T_CRIT_95[smaller]


def _set_nested_param(cfg: SimulationConfig, param_path: str, value: Any) -> SimulationConfig:
    """Return a validated deep copy of SimulationConfig with `param_path` set to `value`."""
    raw = cfg.model_dump()
    parts = param_path.split(".")
    target = raw
    for part in parts[:-1]:
        if part not in target or not isinstance(target[part], dict):
            raise ValueError(f"Unknown configuration path '{param_path}'")
        target = target[part]
    leaf = parts[-1]
    if leaf not in target:
        raise ValueError(f"Unknown configuration field '{param_path}'")
    target[leaf] = value
    return SimulationConfig.model_validate(raw)


def _aggregate_stats(values: list[float]) -> dict[str, float | None]:
    """Compute mean, sample std, Student-t 95% CI half-width (None for n < 2), min, and max."""
    arr = np.array(values, dtype=np.float64)
    n = len(arr)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    t_crit = _t_critical_95(n)
    ci95 = round(float(t_crit * std / math.sqrt(n)), 4) if (t_crit is not None and n > 1) else None
    return {
        "mean": round(mean, 4),
        "std": round(std, 4),
        "ci95": ci95,
        "min": round(float(np.min(arr)), 4),
        "max": round(float(np.max(arr)), 4),
    }


def run_batch_experiment(
    config: SimulationConfig,
    ticks: int = 800,
    seeds: list[int] | None = None,
    custom_founders_mode: str | None = None,
    label: str = "Experiment",
    progress_cb: Callable[[int, int], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Execute controlled headless runs across seeds with tick-chunk cancellation & progress."""
    seed_list = seeds if seeds else [config.seed + i for i in range(3)]
    t_start = time.perf_counter()

    runs: list[dict[str, Any]] = []
    series_by_tick: dict[int, list[dict[str, Any]]] = {}
    cancelled = False

    total_runs = len(seed_list)
    total_work_ticks = max(1, total_runs * max(1, ticks))

    for idx, s in enumerate(seed_list):
        if cancel_event is not None and cancel_event.is_set():
            cancelled = True
            break

        run_cfg = config.model_copy(deep=True)
        run_cfg.seed = int(s)
        engine = SimulationEngine(run_cfg, custom_founders_mode=custom_founders_mode)
        manifest = dict(engine.world.initialization_manifest)

        def _tick_progress(done_ticks: int, _: int) -> None:
            if progress_cb is not None:
                progress_cb(idx * ticks + done_ticks, total_work_ticks)

        perf = engine.run_ticks(
            ticks,
            cancel_event=cancel_event,
            progress_cb=_tick_progress,
            chunk_size=25,
        )
        if perf["cancelled"]:
            cancelled = True
            # Never contaminate complete batch results with a truncated cancelled run
            break

        exact_final = engine.analytics.build_snapshot(record=False)
        hist = list(engine.analytics.history)
        if not hist or hist[-1]["tick"] != exact_final["tick"]:
            hist_with_end = hist + [exact_final]
        else:
            hist_with_end = hist

        for pt in hist_with_end:
            series_by_tick.setdefault(pt["tick"], []).append(pt)

        runs.append(
            {
                "seed": s,
                "final_tick": perf["final_tick"],
                "elapsed_seconds": perf["elapsed_seconds"],
                "ticks_per_second": perf["ticks_per_second"],
                "final_population": exact_final["population"],
                "herbivores": exact_final["herbivores"],
                "omnivores": exact_final["omnivores"],
                "carnivores": exact_final["carnivores"],
                "strain_counts": exact_final["strain_counts"],
                "total_births": exact_final["total_births"],
                "total_deaths": exact_final["total_deaths"],
                "current_max_generation": exact_final["current_max_generation"],
                "historical_max_generation": exact_final["historical_max_generation"],
                "max_generation": exact_final["historical_max_generation"],
                "genetic_diversity": exact_final["genetic_diversity"],
                "neural_diversity": exact_final["neural_diversity"],
                "avg_completed_lifespan": exact_final["avg_completed_lifespan"],
                "avg_speed": exact_final["avg_speed"],
                "avg_body_size": exact_final["avg_body_size"],
                "avg_vision": exact_final["avg_vision"],
                "avg_disease_resistance": exact_final["avg_disease_resistance"],
                "avg_temp_tolerance": exact_final["avg_temp_tolerance"],
                "extinct": exact_final["population"] == 0,
                "death_causes": dict(engine.world.death_cause_totals),
                "initialization_manifest": manifest,
            }
        )

    if cancelled or not runs:
        return {
            "label": label,
            "cancelled": cancelled,
            "total_wall_seconds": round(time.perf_counter() - t_start, 3),
            "config": config.model_dump(),
            "custom_founders_mode": custom_founders_mode,
            "aggregated": {
                "num_runs": 0,
                "completed_before_cancel": len(runs),
                "seeds": [],
                "ticks": ticks,
                "extinction_runs": 0,
            },
            "runs": [],
            "timeseries_summary": [],
        }

    def _agg(key: str) -> dict[str, float | None]:
        return _aggregate_stats([float(r[key]) for r in runs])

    aggregated = {
        "num_runs": len(runs),
        "seeds": [r["seed"] for r in runs],
        "ticks": ticks,
        "extinction_runs": sum(1 for r in runs if r["extinct"]),
        "final_population": _agg("final_population"),
        "total_births": _agg("total_births"),
        "total_deaths": _agg("total_deaths"),
        "current_max_generation": _agg("current_max_generation"),
        "historical_max_generation": _agg("historical_max_generation"),
        "max_generation": _agg("historical_max_generation"),
        "genetic_diversity": _agg("genetic_diversity"),
        "neural_diversity": _agg("neural_diversity"),
        "avg_speed": _agg("avg_speed"),
        "avg_body_size": _agg("avg_body_size"),
        "avg_vision": _agg("avg_vision"),
        "avg_disease_resistance": _agg("avg_disease_resistance"),
        "avg_temp_tolerance": _agg("avg_temp_tolerance"),
    }

    timeseries_summary = []
    for tick in sorted(series_by_tick.keys()):
        pts = series_by_tick[tick]
        pops = np.array([p["population"] for p in pts], dtype=np.float64)
        divs = np.array([p["genetic_diversity"] for p in pts], dtype=np.float64)
        spds = np.array([p["avg_speed"] for p in pts], dtype=np.float64)
        szs = np.array([p["avg_body_size"] for p in pts], dtype=np.float64)
        timeseries_summary.append(
            {
                "tick": tick,
                "population_mean": round(float(np.mean(pops)), 2),
                "population_std": round(float(np.std(pops)), 2),
                "diversity_mean": round(float(np.mean(divs)), 4),
                "speed_mean": round(float(np.mean(spds)), 3),
                "body_size_mean": round(float(np.mean(szs)), 3),
            }
        )

    return {
        "label": label,
        "cancelled": False,
        "total_wall_seconds": round(time.perf_counter() - t_start, 3),
        "config": config.model_dump(),
        "custom_founders_mode": custom_founders_mode,
        "aggregated": aggregated,
        "runs": runs,
        "timeseries_summary": timeseries_summary,
    }


def compare_experiments(
    config_a: SimulationConfig,
    config_b: SimulationConfig,
    ticks: int = 800,
    seeds: list[int] | None = None,
    label_a: str = "Baseline (A)",
    label_b: str = "Treatment (B)",
    custom_founders_mode_a: str | None = None,
    custom_founders_mode_b: str | None = None,
) -> dict[str, Any]:
    """Run controlled A/B comparison across identical seeds with paired stats & full parity checks."""
    seed_list = seeds if seeds else [101, 202, 303]
    res_a = run_batch_experiment(
        config_a,
        ticks=ticks,
        seeds=seed_list,
        custom_founders_mode=custom_founders_mode_a,
        label=label_a,
    )
    res_b = run_batch_experiment(
        config_b,
        ticks=ticks,
        seeds=seed_list,
        custom_founders_mode=custom_founders_mode_b,
        label=label_b,
    )

    metrics = [
        "final_population",
        "total_births",
        "current_max_generation",
        "historical_max_generation",
        "genetic_diversity",
        "neural_diversity",
        "avg_speed",
        "avg_body_size",
        "avg_vision",
        "avg_disease_resistance",
        "avg_temp_tolerance",
    ]
    deltas: dict[str, Any] = {}
    paired_per_seed: list[dict[str, Any]] = []

    for ra, rb in zip(res_a["runs"], res_b["runs"]):
        seed_diff = {"seed": ra["seed"]}
        for m in metrics:
            seed_diff[m] = round(float(rb[m]) - float(ra[m]), 4)
        paired_per_seed.append(seed_diff)

    for m in metrics:
        ma = res_a["aggregated"][m]["mean"]
        mb = res_b["aggregated"][m]["mean"]
        paired_vals = [float(rb[m]) - float(ra[m]) for ra, rb in zip(res_a["runs"], res_b["runs"])]
        paired_stats = _aggregate_stats(paired_vals)
        from ..analytics.scientific import paired_statistical_comparison

        p_comp = paired_statistical_comparison(
            [float(r[m]) for r in res_a["runs"]],
            [float(r[m]) for r in res_b["runs"]],
        )
        deltas[m] = {
            "a_mean": ma,
            "a_std": res_a["aggregated"][m]["std"],
            "a_ci95": res_a["aggregated"][m]["ci95"],
            "b_mean": mb,
            "b_std": res_b["aggregated"][m]["std"],
            "b_ci95": res_b["aggregated"][m]["ci95"],
            "diff_b_minus_a": round(mb - ma, 4),
            "paired_diff_std": paired_stats["std"],
            "paired_diff_ci95": paired_stats["ci95"],
            "paired_t": p_comp.get("paired_t"),
            "cohens_dz": p_comp.get("cohens_dz"),
            "wins_b": p_comp.get("wins_b"),
            "wins_a": p_comp.get("wins_a"),
        }

    # Comprehensive initialization parity verification across terrain, resources, maps & lifecycle
    parity_checks = []
    for ra, rb in zip(res_a["runs"], res_b["runs"]):
        ma = ra["initialization_manifest"]
        mb = rb["initialization_manifest"]
        parity_checks.append(
            {
                "seed": ra["seed"],
                "terrain_identical": ma["terrain_hash"] == mb["terrain_hash"],
                "fertility_identical": ma["fertility_hash"] == mb["fertility_hash"],
                "temperature_map_identical": ma["temperature_map_hash"] == mb["temperature_map_hash"],
                "food_identical": ma["food_hash"] == mb["food_hash"],
                "lifecycle_identical": ma["lifecycle_hash"] == mb["lifecycle_hash"],
                "physical_founders_identical": ma["physical_founders_hash"] == mb["physical_founders_hash"],
            }
        )

    return {
        "seeds": seed_list,
        "ticks": ticks,
        "parameter_differences": describe_config_diff(config_a, config_b),
        "initialization_parity": parity_checks,
        "paired_per_seed": paired_per_seed,
        "experiment_a": res_a,
        "experiment_b": res_b,
        "comparison": deltas,
    }


def run_parameter_sweep(
    base_config: SimulationConfig,
    param_path: str,
    values: list[float | int | str | bool],
    ticks: int = 600,
    seeds: list[int] | None = None,
    custom_founders_mode: str | None = None,
    progress_cb: Callable[[int, int], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Sweep one parameter across values with multi-seed replication & mid-run cancellation."""
    seed_list = seeds if seeds else [42, 101, 202]
    t_start = time.perf_counter()
    total_units = max(1, len(values) * len(seed_list) * max(1, ticks))
    sweep_points: list[dict[str, Any]] = []
    cancelled = False

    for v_idx, val in enumerate(values):
        if cancel_event is not None and cancel_event.is_set():
            cancelled = True
            break
        cfg_val = _set_nested_param(base_config, param_path, val)

        def _inner_progress(done_ticks: int, _: int) -> None:
            if progress_cb is not None:
                base_done = v_idx * len(seed_list) * ticks
                progress_cb(base_done + done_ticks, total_units)

        batch = run_batch_experiment(
            cfg_val,
            ticks=ticks,
            seeds=seed_list,
            custom_founders_mode=custom_founders_mode,
            label=f"{param_path}={val}",
            progress_cb=_inner_progress,
            cancel_event=cancel_event,
        )
        if batch.get("cancelled"):
            cancelled = True
            break
        agg = batch["aggregated"]
        if agg.get("num_runs", 0) > 0:
            sweep_points.append(
                {
                    "value": val,
                    "extinction_runs": agg["extinction_runs"],
                    "final_population_mean": agg["final_population"]["mean"],
                    "final_population_std": agg["final_population"]["std"],
                    "final_population_ci95": agg["final_population"]["ci95"],
                    "genetic_diversity_mean": agg["genetic_diversity"]["mean"],
                    "historical_max_gen_mean": agg["historical_max_generation"]["mean"],
                    "avg_speed_mean": agg["avg_speed"]["mean"],
                    "avg_body_size_mean": agg["avg_body_size"]["mean"],
                    "avg_disease_resistance_mean": agg["avg_disease_resistance"]["mean"],
                    "avg_temp_tolerance_mean": agg["avg_temp_tolerance"]["mean"],
                }
            )

    return {
        "param_path": param_path,
        "values": values,
        "seeds": seed_list,
        "ticks": ticks,
        "cancelled": cancelled,
        "total_wall_seconds": round(time.perf_counter() - t_start, 3),
        "points": [] if cancelled else sweep_points,
    }


def experiment_to_csv(result: dict[str, Any]) -> str:
    """Export per-seed batch experiment run table as CSV."""
    runs = result.get("runs", [])
    if not runs:
        return ""
    flat_runs = []
    for r in runs:
        row = {
            k: v
            for k, v in r.items()
            if k not in ("death_causes", "strain_counts", "initialization_manifest")
        }
        for ck, cv in r.get("death_causes", {}).items():
            row[f"death_{ck}"] = cv
        flat_runs.append(row)
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(flat_runs[0].keys()))
    writer.writeheader()
    writer.writerows(flat_runs)
    return buf.getvalue()


class ExperimentJobManager:
    """Bounded thread-pool background job runner with full 8-state lifecycle and cooperative worker control."""

    def __init__(self, max_workers: int = 2, max_queued_jobs: int = 8) -> None:
        self._max_workers = max_workers
        self._pool = ThreadPoolExecutor(max_workers=max_workers)
        self._shutdown = False
        self._max_queued_jobs = max_queued_jobs
        self._lock = threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}

    def ensure_started(self) -> None:
        """Re-initialize the thread pool cleanly if previously shut down across ASGI lifespans."""
        with self._lock:
            if self._shutdown:
                self._pool = ThreadPoolExecutor(max_workers=self._max_workers)
                self._shutdown = False

    def submit(
        self,
        kind: str,
        label: str,
        fn: Callable[..., dict[str, Any]],
        on_complete: Callable[[dict[str, Any]], None] | None = None,
        supports_pause: bool = False,
        resource_key: str | None = None,
    ) -> str:
        job_id = str(uuid.uuid4())[:12]
        cancel_event = threading.Event()
        pause_event = threading.Event()
        with self._lock:
            if resource_key is not None:
                for j in self._jobs.values():
                    if j["status"] in ("queued", "running", "pausing", "paused", "cancelling") and (
                        j.get("resource_key") == resource_key
                        or (j.get("details") or {}).get("campaign_id") == resource_key
                    ):
                        raise JobConflictError(
                            f"Another active job ({j['job_id']}) already owns '{resource_key}'"
                        )
            active_count = sum(
                1
                for j in self._jobs.values()
                if j["status"] in ("queued", "running", "pausing", "paused", "cancelling")
            )
            if active_count >= self._max_queued_jobs:
                raise JobQueueFullError(
                    f"Job queue full ({active_count}/{self._max_queued_jobs} active jobs)"
                )
            self._jobs[job_id] = {
                "job_id": job_id,
                "kind": kind,
                "label": label,
                "resource_key": resource_key,
                "status": "queued",
                "completed": 0,
                "total": 1,
                "progress": 0.0,
                "details": {},
                "error": None,
                "result": None,
                "cancel_event": cancel_event,
                "pause_event": pause_event,
                "supports_pause": supports_pause,
            }
            if len(self._jobs) > 25:
                oldest = [
                    k
                    for k, v in self._jobs.items()
                    if v["status"] not in ("queued", "running", "pausing", "paused", "cancelling")
                ][:5]
                for k in oldest:
                    self._jobs.pop(k, None)

        def _progress(done: int, total: int, details: dict[str, Any] | None = None) -> None:
            with self._lock:
                job = self._jobs.get(job_id)
                if job is not None:
                    job["completed"] = done
                    job["total"] = max(1, total)
                    job["progress"] = round(min(1.0, done / max(1, total)), 3)
                    if details is not None:
                        job["details"] = details

        def _state_cb(new_status: str) -> None:
            with self._lock:
                job = self._jobs.get(job_id)
                if job is None:
                    return
                if job["status"] in ("cancelling", "cancelled", "completed", "failed"):
                    return
                if new_status in ("running", "pausing", "paused"):
                    job["status"] = new_status

        def _worker() -> None:
            try:
                with self._lock:
                    job = self._jobs.get(job_id)
                    if job is None or cancel_event.is_set() or job["status"] == "cancelling":
                        if job is not None:
                            job["status"] = "cancelled"
                        return
                    job["status"] = "pausing" if pause_event.is_set() else "running"

                if supports_pause:
                    sig = inspect.signature(fn)
                    if "state_cb" in sig.parameters or len(sig.parameters) >= 4:
                        res = fn(_progress, cancel_event, pause_event, _state_cb)
                    else:
                        res = fn(_progress, cancel_event, pause_event)
                else:
                    res = fn(_progress, cancel_event)

                was_cancelled = cancel_event.is_set() or (isinstance(res, dict) and bool(res.get("cancelled", False)))
                with self._lock:
                    job = self._jobs.get(job_id)
                    if job is not None:
                        job["status"] = "cancelled" if was_cancelled else "completed"
                        job["progress"] = job["progress"] if was_cancelled else 1.0
                        job["result"] = res if (kind in ("research", "ablation") or not was_cancelled) else None
                if on_complete is not None and not was_cancelled:
                    on_complete(res)
            except Exception as exc:
                with self._lock:
                    job = self._jobs.get(job_id)
                    if job is not None:
                        job["status"] = "failed"
                        job["error"] = str(exc)

        fut: Future = self._pool.submit(_worker)
        with self._lock:
            self._jobs[job_id]["future"] = fut
        return job_id

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = [
                {
                    "job_id": j["job_id"],
                    "kind": j["kind"],
                    "label": j["label"],
                    "resource_key": j.get("resource_key"),
                    "status": j["status"],
                    "completed": j["completed"],
                    "total": j["total"],
                    "progress": j["progress"],
                    "details": dict(j.get("details") or {}),
                    "error": j["error"],
                    "supports_pause": bool(j.get("supports_pause", False)),
                }
                for j in self._jobs.values()
            ]
        return list(reversed(rows))

    def get_status(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            return {
                "job_id": job["job_id"],
                "kind": job["kind"],
                "label": job["label"],
                "status": job["status"],
                "completed": job["completed"],
                "total": job["total"],
                "progress": job["progress"],
                "details": dict(job.get("details") or {}),
                "error": job["error"],
                "result": job["result"],
                "supports_pause": bool(job.get("supports_pause", False)),
            }

    def pause(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or not job.get("supports_pause") or job["status"] not in ("running", "queued"):
                return False
            job["pause_event"].set()
            job["status"] = "pausing"
            return True

    def resume(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job["status"] not in ("paused", "pausing"):
                return False
            job["pause_event"].clear()
            job["status"] = "running"
            return True

    def cancel(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return False
            if job["status"] in ("completed", "failed", "cancelled"):
                return False
            job["cancel_event"].set()
            job["pause_event"].clear()
            job["status"] = "cancelling"
            return True

    def shutdown(self) -> None:
        with self._lock:
            self._shutdown = True
            for job in self._jobs.values():
                job["cancel_event"].set()
                if "pause_event" in job:
                    job["pause_event"].clear()
        self._pool.shutdown(wait=True, cancel_futures=True)
