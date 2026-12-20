"""Controlled exploratory paired-seed pilot for P1-A Echo Field (EvoWorld: Echoes of Extinction).

Compares 4 paired conditions over identical initial worlds, terrain, food, and founders:
  1. baseline         : EchoFieldConfig(enabled=False)
  2. echo_default     : EchoFieldConfig(enabled=True, deposit_weight=1.0, decay_rate=0.015, diffusion_rate=0.05, regeneration_bias=1.5)
  3. echo_rapid_decay : EchoFieldConfig(enabled=True, deposit_weight=1.0, decay_rate=0.12, diffusion_rate=0.05, regeneration_bias=1.5)
  4. echo_persistent  : EchoFieldConfig(enabled=True, deposit_weight=1.0, decay_rate=0.002, diffusion_rate=0.03, regeneration_bias=3.0)

Usage:
    .\\.venv\\Scripts\\python.exe scripts/run_echo_field_pilot.py
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from backend.analytics.statistics import paired_comparison_full  # noqa: E402
from backend.engine.config import (  # noqa: E402
    BehaviorConfig,
    EchoFieldConfig,
    EnvironmentConfig,
    NeuralConfig,
    SimulationConfig,
    WorldConfig,
)
from backend.engine.kernel import ComputeConfig, scoped_blas_threads  # noqa: E402
from backend.engine.simulation import SimulationEngine  # noqa: E402
from backend.scenarios.research_runner import compute_canonical_state_hash  # noqa: E402


PILOT_CONDITIONS: list[tuple[str, str, EchoFieldConfig]] = [
    (
        "baseline",
        "Baseline (Echo Disabled)",
        EchoFieldConfig(enabled=False),
    ),
    (
        "echo_default",
        "Echo Field Default",
        EchoFieldConfig(enabled=True, deposit_weight=1.0, decay_rate=0.015, diffusion_rate=0.05, regeneration_bias=1.5),
    ),
    (
        "echo_rapid_decay",
        "Echo Rapid Decay (0.12/tick)",
        EchoFieldConfig(enabled=True, deposit_weight=1.0, decay_rate=0.12, diffusion_rate=0.05, regeneration_bias=1.5),
    ),
    (
        "echo_persistent",
        "Echo Persistent Traces (0.002/tick, 3.0 bias)",
        EchoFieldConfig(enabled=True, deposit_weight=1.0, decay_rate=0.002, diffusion_rate=0.03, regeneration_bias=3.0),
    ),
]


def _gini_coefficient(values: np.ndarray) -> float:
    """Compute bounded spatial Gini coefficient in [0, 1] over non-negative tile counts."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    total = float(np.sum(arr))
    if arr.size <= 1 or total <= 0.0:
        return 0.0
    sorted_vals = np.sort(arr)
    n = arr.size
    idx = np.arange(1, n + 1, dtype=np.float64)
    g = float((2.0 * np.sum(idx * sorted_vals)) / (n * total) - (n + 1.0) / n)
    return float(max(0.0, min(1.0, g)))


def _plant_spatial_concentration(env: Any) -> tuple[float, float]:
    """Return (gini, top_quartile_share) of current plant food locations across land tiles."""
    counts = np.zeros((env.rows, env.cols), dtype=np.float64)
    for f in env.foods:
        if f.kind == "plant":
            r, c = env._tile_coords(f.x, f.y)
            counts[r, c] += 1.0
    land_vals = counts[env.terrain != 2]
    if land_vals.size == 0 or float(np.sum(land_vals)) <= 0.0:
        return 0.0, 0.0
    gini = _gini_coefficient(land_vals)
    k = max(1, int(np.ceil(0.25 * land_vals.size)))
    top_share = float(np.sum(np.sort(land_vals)[-k:]) / np.sum(land_vals))
    return round(gini, 5), round(top_share, 5)


def _build_pilot_config(seed: int, echo_cfg: EchoFieldConfig, population_size: int) -> SimulationConfig:
    herb = max(6, int(round(population_size * 0.72)))
    pred = max(2, int(round(population_size * 0.14)))
    omni = max(2, population_size - herb - pred)
    return SimulationConfig(
        seed=seed,
        world=WorldConfig(
            width=1000.0,
            height=720.0,
            initial_population=population_size,
            initial_predators=pred,
            initial_omnivores=omni,
            carrying_capacity_soft=220,
            max_population=340,
            initial_food=120,
            max_food=260,
            food_regeneration_rate=1.8,
        ),
        environment=EnvironmentConfig(terrain_enabled=True),
        behavior=BehaviorConfig(brain_mode="neural"),
        neural=NeuralConfig(
            architecture="recurrent",
            init_mode="behavior_informed",
            memory_size=2,
            connection_evolution=True,
            sensory_mode="standard",
            input_size=18,
            hidden_size=12,
            output_size=6,
        ),
        echo_field=echo_cfg,
    )


def _run_one(
    cond_id: str,
    cond_label: str,
    echo_cfg: EchoFieldConfig,
    seed: int,
    max_ticks: int,
    population_size: int,
) -> dict[str, Any]:
    cfg = _build_pilot_config(seed, echo_cfg, population_size)
    eng = SimulationEngine(cfg, auto_checkpoints=False, compute_config=ComputeConfig.v4_fast())

    # Capture initial parity fingerprint before stepping
    founder_hash = hashlib.sha256(
        json.dumps([o.genome.to_dict() for o in eng.world.organisms], sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    pop_sum = float(len(eng.world.organisms))
    pop_count = 1
    peak_pop = len(eng.world.organisms)
    extinction_tick: int | None = None
    max_abs_res = 0.0

    t0 = time.perf_counter()
    for _ in range(max_ticks):
        if not eng.world.organisms:
            break
        eng.step_once()
        pop = len(eng.world.organisms)
        pop_sum += float(pop)
        pop_count += 1
        if pop > peak_pop:
            peak_pop = pop
        if pop == 0 and extinction_tick is None:
            extinction_tick = eng.world.tick
        res = abs(float(eng.world.last_energy_ledger["energy_residual"]))
        if res > max_abs_res:
            max_abs_res = res

    elapsed_s = time.perf_counter() - t0
    snap = eng.analytics.build_snapshot(record=False)
    echo_sum = eng.world.env.echo_summary()
    plant_gini, plant_top_q = _plant_spatial_concentration(eng.world.env)

    return {
        "condition_id": cond_id,
        "condition_label": cond_label,
        "seed": seed,
        "founder_physical_hash": founder_hash[:16],
        "ticks_executed": int(eng.world.tick),
        "final_population": int(snap["population"]),
        "mean_population": round(pop_sum / max(1, pop_count), 3),
        "peak_population": int(peak_pop),
        "extinct": int(snap["population"] == 0),
        "extinction_tick": extinction_tick,
        "food_count": int(snap["food_count"]),
        "plant_spatial_gini": plant_gini,
        "plant_top_quartile_share": plant_top_q,
        "genetic_diversity": float(snap["genetic_diversity"]),
        "neural_diversity": float(snap["neural_diversity"]),
        "current_max_generation": int(snap["current_max_generation"]),
        "historical_max_generation": int(snap["historical_max_generation"]),
        "total_births": int(snap["total_births"]),
        "total_deaths": int(snap["total_deaths"]),
        "max_abs_energy_residual": float(max_abs_res),
        "echo_enabled": bool(echo_sum["enabled"]),
        "echo_mean_intensity": float(echo_sum["mean_intensity"]),
        "echo_max_intensity": float(echo_sum["max_intensity"]),
        "echo_total_intensity": float(echo_sum["total_intensity"]),
        "echo_nonzero_fraction": round(float(echo_sum["nonzero_tiles"]) / max(1, int(echo_sum["total_tiles"])), 5),
        "echo_spatial_concentration": float(echo_sum["spatial_concentration"]),
        "canonical_state_hash": compute_canonical_state_hash(eng),
        "wall_seconds": round(elapsed_s, 3),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run P1-A Echo Field paired exploratory pilot")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 101, 202, 303])
    parser.add_argument("--ticks", type=int, default=600)
    parser.add_argument("--pop", type=int, default=60)
    parser.add_argument("--out", type=str, default="research_runs/echoes_p1a_pilot")
    args = parser.parse_args()

    out_dir = _REPO_ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    with scoped_blas_threads(True):
        for seed in args.seeds:
            for cond_id, cond_label, echo_cfg in PILOT_CONDITIONS:
                print(f"[pilot] Running {cond_id} seed={seed} ticks={args.ticks}...", flush=True)
                rec = _run_one(cond_id, cond_label, echo_cfg, int(seed), int(args.ticks), int(args.pop))
                rows.append(rec)

    # Verify strict founder physical identity parity per seed
    parity_ok = True
    for seed in args.seeds:
        seed_hashes = {r["founder_physical_hash"] for r in rows if r["seed"] == seed}
        if len(seed_hashes) != 1:
            parity_ok = False

    # Group summaries & paired comparisons vs baseline
    summaries: dict[str, dict[str, Any]] = {}
    metrics_to_agg = [
        "final_population",
        "mean_population",
        "extinct",
        "plant_spatial_gini",
        "plant_top_quartile_share",
        "genetic_diversity",
        "neural_diversity",
        "historical_max_generation",
        "echo_mean_intensity",
        "echo_max_intensity",
        "echo_nonzero_fraction",
        "max_abs_energy_residual",
    ]
    for cond_id, cond_label, _ in PILOT_CONDITIONS:
        grp = [r for r in rows if r["condition_id"] == cond_id]
        agg: dict[str, Any] = {"condition_id": cond_id, "label": cond_label, "n": len(grp)}
        for mk in metrics_to_agg:
            vals = np.array([float(r[mk]) for r in grp], dtype=np.float64)
            agg[mk] = {
                "mean": round(float(np.mean(vals)), 5),
                "std": round(float(np.std(vals, ddof=1)), 5) if len(vals) > 1 else None,
                "max": round(float(np.max(vals)), 12),
            }
        summaries[cond_id] = agg

    paired_vs_baseline: list[dict[str, Any]] = []
    base_by_seed = {int(r["seed"]): r for r in rows if r["condition_id"] == "baseline"}
    compare_metrics = [
        "mean_population",
        "final_population",
        "plant_spatial_gini",
        "plant_top_quartile_share",
        "genetic_diversity",
        "neural_diversity",
        "historical_max_generation",
    ]
    for cond_id, cond_label, _ in PILOT_CONDITIONS:
        if cond_id == "baseline":
            continue
        tr_by_seed = {int(r["seed"]): r for r in rows if r["condition_id"] == cond_id}
        m_res: dict[str, Any] = {}
        for mk in compare_metrics:
            va = [float(base_by_seed[int(s)][mk]) for s in args.seeds]
            vb = [float(tr_by_seed[int(s)][mk]) for s in args.seeds]
            m_res[mk] = paired_comparison_full(va, vb, bootstrap_resamples=1000)
        paired_vs_baseline.append({"condition_id": cond_id, "label": cond_label, "metrics": m_res})

    csv_path = out_dir / "echo_pilot_runs.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary_payload = {
        "study": "EvoWorld Echoes of Extinction P1-A Paired Pilot",
        "evidence_level": "exploratory_pilot_non_confirmatory",
        "seeds": [int(s) for s in args.seeds],
        "max_ticks": int(args.ticks),
        "population_size": int(args.pop),
        "compute_mode": "v4_fast",
        "paired_founder_parity_verified": parity_ok,
        "max_abs_energy_residual_overall": max(float(r["max_abs_energy_residual"]) for r in rows),
        "group_summaries": summaries,
        "paired_comparisons_vs_baseline": paired_vs_baseline,
        "runs": rows,
    }
    json_path = out_dir / "echo_pilot_summary.json"
    json_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    # Write concise factual markdown summary
    md_lines = [
        "# EvoWorld: Echoes of Extinction — P1-A Paired Exploratory Pilot Report",
        "",
        f"- **Evidence classification:** `{summary_payload['evidence_level']}` ({len(args.seeds)} paired seeds, {args.ticks} ticks max, initial population {args.pop}, `ComputeConfig.v4_fast()`)",
        f"- **Paired initial founder parity verified:** `{parity_ok}`",
        f"- **Maximum absolute energy residual across all {len(rows)} runs:** `{summary_payload['max_abs_energy_residual_overall']:.3e}`",
        "",
        "## Group Means across Paired Seeds",
        "",
        "| Condition | Mean Pop | Final Pop | Extinct | Plant Gini | Top-25% Plant Share | Gen Div | Neural Div | Max Gen | Echo Mean | Echo Max |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for cond_id, _, _ in PILOT_CONDITIONS:
        s = summaries[cond_id]
        md_lines.append(
            f"| `{cond_id}` | {s['mean_population']['mean']:.2f} | {s['final_population']['mean']:.2f} | "
            f"{s['extinct']['mean']:.2f} | {s['plant_spatial_gini']['mean']:.4f} | "
            f"{s['plant_top_quartile_share']['mean']:.4f} | {s['genetic_diversity']['mean']:.4f} | "
            f"{s['neural_diversity']['mean']:.4f} | {s['historical_max_generation']['mean']:.2f} | "
            f"{s['echo_mean_intensity']['mean']:.4f} | {s['echo_max_intensity']['mean']:.4f} |"
        )
    md_lines += [
        "",
        "## Limitations & Scientific Caution",
        "",
        "- Small exploratory sample (`n=" + str(len(args.seeds)) + "` seeds): results are hypothesis-generating only and must NOT be generalized as confirmatory evidence.",
        "- Seeds `[42, 101, 202, 303]` overlap standard development seeds and are strictly partitioned out of future confirmatory studies.",
    ]
    report_path = out_dir / "ECHO_PILOT_REPORT.md"
    report_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"[pilot] Completed cleanly. Outputs written to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
