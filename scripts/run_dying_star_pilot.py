"""Controlled 2x2 factorial exploratory pilot for EvoWorld P1-B: The Dying Star x Echo Field.

Groups:
  A: Stellar Disabled, Echo Disabled
  B: Stellar Disabled, Echo Enabled
  C: Stellar Enabled,  Echo Disabled
  D: Stellar Enabled,  Echo Enabled

Usage:
    .\\.venv\\Scripts\\python.exe scripts/run_dying_star_pilot.py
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
    StellarCycleConfig,
    WorldConfig,
)
from backend.engine.kernel import ComputeConfig, scoped_blas_threads  # noqa: E402
from backend.engine.simulation import SimulationEngine  # noqa: E402
from backend.engine.stellar_cycles import StellarCycleController  # noqa: E402
from backend.scenarios.research_runner import compute_canonical_state_hash  # noqa: E402


FACTORIAL_GROUPS: list[tuple[str, str, bool, bool]] = [
    ("A", "Baseline (Stellar Off, Echo Off)", False, False),
    ("B", "Echo Only (Stellar Off, Echo On)", False, True),
    ("C", "Dying Star Only (Stellar On, Echo Off)", True, False),
    ("D", "Dying Star + Echo (Stellar On, Echo On)", True, True),
]


def _gini(values: np.ndarray) -> float:
    arr = np.asarray(values, dtype=np.float64).ravel()
    total = float(np.sum(arr))
    if arr.size <= 1 or total <= 0.0:
        return 0.0
    s = np.sort(arr)
    n = arr.size
    idx = np.arange(1, n + 1, dtype=np.float64)
    return float(max(0.0, min(1.0, (2.0 * np.sum(idx * s)) / (n * total) - (n + 1.0) / n)))


def _plant_spatial_stats(env: Any) -> tuple[float, float]:
    counts = np.zeros((env.rows, env.cols), dtype=np.float64)
    for f in env.foods:
        if f.kind == "plant":
            r, c = env._tile_coords(f.x, f.y)
            counts[r, c] += 1.0
    land_vals = counts[env.terrain != 2]
    if land_vals.size == 0 or float(np.sum(land_vals)) <= 0.0:
        return 0.0, 0.0
    k = max(1, int(np.ceil(0.25 * land_vals.size)))
    top_q = float(np.sum(np.sort(land_vals)[-k:]) / np.sum(land_vals))
    return round(_gini(land_vals), 5), round(top_q, 5)


def _build_config(seed: int, stellar_enabled: bool, echo_enabled: bool) -> SimulationConfig:
    return SimulationConfig(
        seed=seed,
        fixed_dt=1.0,
        world=WorldConfig(
            width=1100.0,
            height=760.0,
            initial_population=64,
            initial_predators=6,
            initial_omnivores=10,
            carrying_capacity_soft=220,
            max_population=340,
            initial_food=150,
            max_food=320,
            food_regeneration_rate=2.2,
        ),
        environment=EnvironmentConfig(
            terrain_enabled=True,
            water_coverage=0.14,
            fertile_coverage=0.22,
            hazard_coverage=0.06,
            base_temperature=17.5,
            temperature_variance=8.5,
            seasonal_temp_amplitude=5.5,
        ),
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
        echo_field=EchoFieldConfig(
            enabled=echo_enabled,
            deposit_weight=1.1,
            decay_rate=0.012,
            diffusion_rate=0.05,
            regeneration_bias=1.8,
            max_intensity=25.0,
        ),
        stellar_cycle=StellarCycleConfig(
            enabled=stellar_enabled,
            schedule_seed=1042,
            repeat_sequence=True,
            duration_variation_fraction=0.08,
            transition_fraction=0.22,
        ),
    )


def _full_founder_parity_hashes(eng: SimulationEngine) -> dict[str, str]:
    """Capture stronger tick-0 parity including founder genomes, positions, energy, terrain & initial foods."""
    man = eng.world.initialization_manifest
    founder_records = [
        {
            "id": o.id,
            "x": round(o.x, 8),
            "y": round(o.y, 8),
            "energy": round(o.energy, 8),
            "strain_id": o.strain_id,
            "genome": o.genome.to_dict(),
        }
        for o in eng.world.organisms
    ]
    founder_full_hash = hashlib.sha256(
        json.dumps(founder_records, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:16]
    return {
        "terrain_hash": str(man["terrain_hash"]),
        "fertility_hash": str(man["fertility_hash"]),
        "temperature_map_hash": str(man["temperature_map_hash"]),
        "food_hash": str(man["food_hash"]),
        "founder_full_init_hash": founder_full_hash,
    }


def _reference_era_windows(stellar_cfg: StellarCycleConfig) -> list[tuple[str, int, int]]:
    """Compute exact tick windows [start, end] for the first complete 4-era cycle."""
    ref_ctrl = StellarCycleController(stellar_cfg.model_copy(update={"enabled": True}))
    while len(ref_ctrl.segments) < 4:
        ref_ctrl._append_next_segment()
    return [
        (seg.era, int(round(seg.start_time)), int(round(seg.end_time)))
        for seg in ref_ctrl.segments[:4]
    ]


def _run_cell(
    gid: str,
    glabel: str,
    stellar_enabled: bool,
    echo_enabled: bool,
    seed: int,
    max_ticks: int,
    ref_windows: list[tuple[str, int, int]],
) -> dict[str, Any]:
    cfg = _build_config(seed, stellar_enabled, echo_enabled)
    eng = SimulationEngine(cfg, auto_checkpoints=False, compute_config=ComputeConfig.v4_fast())
    init_hashes = _full_founder_parity_hashes(eng)

    init_pop = len(eng.world.organisms)
    pop_sum = float(init_pop)
    pop_count = 1
    peak_pop = init_pop
    extinction_tick: int | None = None
    max_abs_res = 0.0
    cum_plant_energy = 0.0
    cum_energy_loss = 0.0

    # Per-era window accumulators across nominal Cycle-1 boundaries
    era_pops: dict[str, list[int]] = {era: [] for era, _, _ in ref_windows}
    era_deaths: dict[str, int] = {era: 0 for era, _, _ in ref_windows}
    era_start_pop: dict[str, int] = {}
    era_end_pop: dict[str, int] = {}
    era_start_deaths: dict[str, int] = {}

    s0, b0, f0 = eng.world._raw_energy_totals()
    prev_total_e = s0 + b0 + f0

    t0 = time.perf_counter()
    for _ in range(max_ticks):
        cur_tick = eng.world.tick + 1
        for era, w_s, _w_e in ref_windows:
            if cur_tick == w_s + 1:
                era_start_pop[era] = len(eng.world.organisms)
                era_start_deaths[era] = eng.world.total_deaths

        eng.step_once()

        pop = len(eng.world.organisms)
        pop_sum += float(pop)
        pop_count += 1
        if pop > peak_pop:
            peak_pop = pop
        if pop == 0 and extinction_tick is None:
            extinction_tick = eng.world.tick

        ledger = eng.world.last_energy_ledger
        plant_in = float(ledger.get("plant_energy_added", 0.0))
        cum_plant_energy += plant_in
        s1, b1, f1 = eng.world._raw_energy_totals()
        cur_total_e = s1 + b1 + f1
        cum_energy_loss += (prev_total_e + plant_in - cur_total_e)
        prev_total_e = cur_total_e

        res = abs(float(ledger["energy_residual"]))
        if res > max_abs_res:
            max_abs_res = res

        for era, w_s, w_e in ref_windows:
            if w_s < cur_tick <= w_e:
                era_pops[era].append(pop)
                if cur_tick == w_e or cur_tick == max_ticks:
                    era_end_pop[era] = pop
                    era_deaths[era] = eng.world.total_deaths - era_start_deaths.get(era, eng.world.total_deaths)

    wall_s = time.perf_counter() - t0
    snap = eng.analytics.build_snapshot(record=False)
    echo_sum = eng.world.env.echo_summary()
    plant_gini, plant_top_q = _plant_spatial_stats(eng.world.env)

    collapse_end = era_end_pop.get("collapse", snap["population"])
    rebirth_end = era_end_pop.get("rebirth", snap["population"])
    post_collapse_recovery = int(rebirth_end - collapse_end)

    return {
        "group": gid,
        "label": glabel,
        "stellar_enabled": stellar_enabled,
        "echo_enabled": echo_enabled,
        "seed": seed,
        **init_hashes,
        "ticks_executed": int(eng.world.tick),
        "initial_population": init_pop,
        "final_population": int(snap["population"]),
        "mean_population": round(pop_sum / max(1, pop_count), 3),
        "peak_population": int(peak_pop),
        "total_births": int(snap["total_births"]),
        "total_deaths": int(snap["total_deaths"]),
        "extinct": int(snap["population"] == 0),
        "extinction_tick": extinction_tick,
        "current_max_generation": int(snap["current_max_generation"]),
        "historical_max_generation": int(snap["historical_max_generation"]),
        "genetic_diversity": float(snap["genetic_diversity"]),
        "neural_diversity": float(snap["neural_diversity"]),
        "food_count": int(snap["food_count"]),
        "plant_spatial_gini": plant_gini,
        "plant_top_quartile_share": plant_top_q,
        "cumulative_plant_energy_added": round(cum_plant_energy, 3),
        "cumulative_energy_loss": round(cum_energy_loss, 3),
        "max_abs_energy_residual": float(max_abs_res),
        "echo_mean_intensity": float(echo_sum["mean_intensity"]),
        "echo_max_intensity": float(echo_sum["max_intensity"]),
        "echo_total_intensity": float(echo_sum["total_intensity"]),
        "awakening_mean_pop": round(float(np.mean(era_pops["awakening"])), 2) if era_pops["awakening"] else 0.0,
        "awakening_deaths": int(era_deaths["awakening"]),
        "eclipse_mean_pop": round(float(np.mean(era_pops["eclipse"])), 2) if era_pops["eclipse"] else 0.0,
        "eclipse_deaths": int(era_deaths["eclipse"]),
        "collapse_mean_pop": round(float(np.mean(era_pops["collapse"])), 2) if era_pops["collapse"] else 0.0,
        "collapse_deaths": int(era_deaths["collapse"]),
        "rebirth_mean_pop": round(float(np.mean(era_pops["rebirth"])), 2) if era_pops["rebirth"] else 0.0,
        "rebirth_deaths": int(era_deaths["rebirth"]),
        "post_collapse_recovery": post_collapse_recovery,
        "canonical_state_hash": compute_canonical_state_hash(eng),
        "wall_seconds": round(wall_s, 3),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run P1-B Dying Star 2x2 factorial pilot")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 101, 202, 303])
    parser.add_argument("--ticks", type=int, default=1400)
    parser.add_argument("--out", type=str, default="research_runs/dying_star_p1b_pilot")
    args = parser.parse_args()

    out_dir = _REPO_ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_windows = _reference_era_windows(StellarCycleConfig(enabled=True, schedule_seed=1042, duration_variation_fraction=0.08, transition_fraction=0.22))

    rows: list[dict[str, Any]] = []
    with scoped_blas_threads(True):
        for seed in args.seeds:
            for gid, glabel, s_on, e_on in FACTORIAL_GROUPS:
                print(f"[p1b-pilot] Running Group {gid} (stellar={s_on}, echo={e_on}) seed={seed} ticks={args.ticks}...", flush=True)
                rows.append(_run_cell(gid, glabel, s_on, e_on, int(seed), int(args.ticks), ref_windows))

    # Stronger parity check per seed across terrain, fertility, temp, food, and founders
    parity_checks: dict[str, bool] = {}
    for key in ("terrain_hash", "fertility_hash", "temperature_map_hash", "food_hash", "founder_full_init_hash"):
        parity_checks[key] = all(len({r[key] for r in rows if r["seed"] == int(s)}) == 1 for s in args.seeds)

    metrics_agg = [
        "final_population",
        "mean_population",
        "peak_population",
        "total_births",
        "total_deaths",
        "extinct",
        "historical_max_generation",
        "genetic_diversity",
        "neural_diversity",
        "food_count",
        "plant_spatial_gini",
        "plant_top_quartile_share",
        "cumulative_plant_energy_added",
        "cumulative_energy_loss",
        "max_abs_energy_residual",
        "echo_mean_intensity",
        "echo_max_intensity",
        "collapse_deaths",
        "post_collapse_recovery",
    ]
    summaries: dict[str, dict[str, Any]] = {}
    for gid, glabel, s_on, e_on in FACTORIAL_GROUPS:
        grp = [r for r in rows if r["group"] == gid]
        entry: dict[str, Any] = {"group": gid, "label": glabel, "stellar_enabled": s_on, "echo_enabled": e_on, "n": len(grp)}
        for mk in metrics_agg:
            vals = np.array([float(r[mk]) for r in grp], dtype=np.float64)
            entry[mk] = {
                "mean": round(float(np.mean(vals)), 4),
                "std": round(float(np.std(vals, ddof=1)), 4) if len(vals) > 1 else None,
                "max": float(np.max(vals)),
            }
        summaries[gid] = entry

    by_group_seed = {(r["group"], int(r["seed"])): r for r in rows}
    contrasts_spec = [
        ("D_vs_C_echo_under_dying_star", "D (Star+Echo) vs C (Star Only)", "C", "D"),
        ("C_vs_A_stellar_effect_no_echo", "C (Star Only) vs A (Baseline)", "A", "C"),
        ("B_vs_A_echo_only", "B (Echo Only) vs A (Baseline)", "A", "B"),
        ("D_vs_A_combined_vs_baseline", "D (Star+Echo) vs A (Baseline)", "A", "D"),
    ]
    contrast_metrics = [
        "mean_population",
        "final_population",
        "historical_max_generation",
        "genetic_diversity",
        "neural_diversity",
        "plant_spatial_gini",
        "cumulative_plant_energy_added",
        "post_collapse_recovery",
    ]
    paired_contrasts: list[dict[str, Any]] = []
    for cid, clabel, g_a, g_b in contrasts_spec:
        m_out: dict[str, Any] = {}
        for mk in contrast_metrics:
            va = [float(by_group_seed[(g_a, int(s))][mk]) for s in args.seeds]
            vb = [float(by_group_seed[(g_b, int(s))][mk]) for s in args.seeds]
            m_out[mk] = paired_comparison_full(va, vb, bootstrap_resamples=1000)
        paired_contrasts.append({"contrast_id": cid, "label": clabel, "metrics": m_out})

    # Factorial interaction term: (D - C) - (B - A)
    interaction_out: dict[str, Any] = {}
    for mk in contrast_metrics:
        static_diff = [float(by_group_seed[("B", int(s))][mk]) - float(by_group_seed[("A", int(s))][mk]) for s in args.seeds]
        star_diff = [float(by_group_seed[("D", int(s))][mk]) - float(by_group_seed[("C", int(s))][mk]) for s in args.seeds]
        interaction_out[mk] = paired_comparison_full(static_diff, star_diff, bootstrap_resamples=1000)

    csv_path = out_dir / "dying_star_pilot_runs.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    payload = {
        "study": "EvoWorld Echoes of Extinction P1-B: Dying Star x Echo Field 2x2 Pilot",
        "evidence_level": "exploratory_pilot_non_confirmatory",
        "seeds": [int(s) for s in args.seeds],
        "max_ticks": int(args.ticks),
        "compute_mode": "v4_fast",
        "cycle1_reference_windows": [
            {"era": e, "start_tick": s, "end_tick": end} for e, s, end in ref_windows
        ],
        "stronger_initialization_parity": parity_checks,
        "all_parity_verified": all(parity_checks.values()),
        "max_abs_energy_residual_overall": max(float(r["max_abs_energy_residual"]) for r in rows),
        "group_summaries": summaries,
        "paired_contrasts": paired_contrasts,
        "factorial_interaction_star_x_echo": interaction_out,
        "runs": rows,
    }
    (out_dir / "dying_star_pilot_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md = [
        "# EvoWorld: Echoes of Extinction — P1-B Dying Star 2x2 Exploratory Pilot Report",
        "",
        f"- **Evidence classification:** `{payload['evidence_level']}` ({len(args.seeds)} paired seeds `{args.seeds}`, `{args.ticks}` ticks max, `ComputeConfig.v4_fast()`)",
        f"- **Cycle 1 Reference Era Windows:** " + ", ".join(f"`{e}` [{s}..{end}]" for e, s, end in ref_windows),
        f"- **Stronger Initialization Parity (`terrain`, `fertility`, `temperature`, `foods`, `genomes+coords+energy`):** `{payload['all_parity_verified']}`",
        f"- **Maximum absolute energy residual across all {len(rows)} runs:** `{payload['max_abs_energy_residual_overall']:.3e}`",
        "",
        "## Group Means across Paired Seeds",
        "",
        "| Group | Stellar | Echo | Mean Pop | Final Pop | Extinct | Max Gen | Gen Div | Plant Gini | Realized Plant Energy In | Post-Collapse Recovery | Echo Mean |",
        "| :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for gid, _, s_on, e_on in FACTORIAL_GROUPS:
        s = summaries[gid]
        md.append(
            f"| **{gid}** | {s_on} | {e_on} | {s['mean_population']['mean']:.2f} | {s['final_population']['mean']:.2f} | "
            f"{s['extinct']['mean']:.2f} | {s['historical_max_generation']['mean']:.2f} | {s['genetic_diversity']['mean']:.4f} | "
            f"{s['plant_spatial_gini']['mean']:.4f} | {s['cumulative_plant_energy_added']['mean']:.1f} | "
            f"{s['post_collapse_recovery']['mean']:+.2f} | {s['echo_mean_intensity']['mean']:.4f} |"
        )
    md += [
        "",
        "## Key Paired Contrast: Group D (Star+Echo) vs Group C (Star Only)",
        "",
    ]
    dc = next(c for c in paired_contrasts if c["contrast_id"] == "D_vs_C_echo_under_dying_star")["metrics"]
    for mk in ("mean_population", "final_population", "plant_spatial_gini", "post_collapse_recovery", "cumulative_plant_energy_added"):
        st = dc[mk]
        md.append(f"- `{mk}`: mean diff `{st['mean_diff']:+.4f}` (median `{st['median_diff']:+.4f}`, p_t=`{st['p_value_t']}`, wins D/C/ties=`{st['wins_b']}/{st['wins_a']}/{st['ties']}`)")
    md += [
        "",
        "## Methodological Limitations & Caution",
        "",
        "- Sample size is `n=4` paired exploratory seeds overlapping standard development seeds (`[42, 101, 202, 303]`); findings are strictly hypothesis-generating and non-confirmatory.",
        "- Realized plant energy input (`cumulative_plant_energy_added`) depends dynamically on `max_food=320` caps and carrying-capacity crowding (`carrying_capacity_soft=220`), so observed differences combine temporal stellar forcing with resource-cap/crowding feedback rather than isolating temporal variance in an uncapped chemostat.",
        "- All surviving and extinct trajectories are retained cleanly without post-hoc filtering.",
    ]
    report_txt = "\n".join(md) + "\n"
    (out_dir / "STELLAR_PILOT_REPORT.md").write_text(report_txt, encoding="utf-8")
    (_REPO_ROOT / "STELLAR_PILOT_REPORT.md").write_text(report_txt, encoding="utf-8")
    print(f"[p1b-pilot] Completed cleanly. Outputs written to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
