"""Controlled 2x2 Living Forms exploratory pilot study (P1-C Section 12).

Groups (Echo Field enabled in ALL arms, primary asexual mode to isolate morphology mutation):
- A: Static environment (stellar off) + frozen morphology
- B: Static environment (stellar off) + evolving morphology
- C: Dying Star stellar cycles (stellar on) + frozen morphology
- D: Dying Star stellar cycles (stellar on) + evolving morphology

Also runs a paired sexual-reproduction morphology inheritance verification arm cleanly separated from A-D.
Evidence classification is strictly `exploratory_pilot_non_confirmatory`.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import sys
import time
from typing import Any
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.engine.config import (
    BehaviorConfig,
    EchoFieldConfig,
    EnvironmentConfig,
    EvolutionConfig,
    MorphologyConfig,
    NeuralConfig,
    SimulationConfig,
    StellarCycleConfig,
    WorldConfig,
)
from backend.engine.kernel import ComputeConfig, enforce_single_thread_blas
from backend.engine.simulation import SimulationEngine


SEEDS = [142, 242, 342, 442]
MAX_TICKS = 1400


def _build_arm_config(
    seed: int,
    *,
    stellar_enabled: bool,
    morph_frozen: bool,
    repro_mode: str = "asexual",
) -> SimulationConfig:
    return SimulationConfig(
        seed=seed,
        world=WorldConfig(
            initial_population=80,
            initial_predators=8,
            initial_omnivores=12,
            carrying_capacity_soft=320,
            max_population=520,
            initial_food=240,
            max_food=520,
            food_regeneration_rate=2.4,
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
        evolution=EvolutionConfig(
            reproduction_mode=repro_mode,  # type: ignore[arg-type]
            mutation_rate=0.20,
            mutation_strength=0.12,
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
            enabled=True,
            deposit_weight=1.1,
            decay_rate=0.012,
            diffusion_rate=0.05,
            regeneration_bias=1.8,
            max_intensity=25.0,
        ),
        stellar_cycle=StellarCycleConfig(enabled=stellar_enabled, schedule_seed=1042),
        morphology=MorphologyConfig(
            enabled=True,
            frozen=morph_frozen,
            init_mode="balanced_variation",
            init_mean=0.28,
            init_std=0.14,
        ),
    )


def _morph_stats(orgs: list[Any]) -> dict[str, float | None]:
    if not orgs:
        return {
            "oc_mean": None,
            "oc_var": None,
            "ch_mean": None,
            "ch_var": None,
            "th_mean": None,
            "th_var": None,
            "upkeep_mean": None,
        }
    oc = np.array([o.phenotype.ocular_crest for o in orgs], dtype=np.float64)
    ch = np.array([o.phenotype.chitin_shell for o in orgs], dtype=np.float64)
    th = np.array([o.phenotype.thermal_mantle for o in orgs], dtype=np.float64)
    up = np.array([o.phenotype.morphology_maintenance_cost for o in orgs], dtype=np.float64)
    return {
        "oc_mean": float(np.mean(oc)),
        "oc_var": float(np.var(oc)),
        "ch_mean": float(np.mean(ch)),
        "ch_var": float(np.var(ch)),
        "th_mean": float(np.mean(th)),
        "th_var": float(np.var(th)),
        "upkeep_mean": float(np.mean(up)),
    }


def _paired_summary(vals_x: list[float], vals_y: list[float]) -> dict[str, Any]:
    diffs = np.array([x - y for x, y in zip(vals_x, vals_y)], dtype=np.float64)
    n = len(diffs)
    mean_d = float(np.mean(diffs)) if n else 0.0
    med_d = float(np.median(diffs)) if n else 0.0
    std_d = float(np.std(diffs, ddof=1)) if n > 1 else None
    dz = (mean_d / std_d) if (std_d is not None and std_d > 1e-12) else None
    wins_x = sum(1 for d in diffs if d > 1e-9)
    wins_y = sum(1 for d in diffs if d < -1e-9)
    ties = n - wins_x - wins_y
    return {
        "n_pairs": n,
        "mean_diff": round(mean_d, 6),
        "median_diff": round(med_d, 6),
        "std_diff": round(std_d, 6) if std_d is not None else None,
        "cohens_dz_exploratory": round(dz, 4) if dz is not None else None,
        "wins_evolving": wins_x,
        "wins_frozen": wins_y,
        "ties": ties,
    }


def run_single(
    group: str,
    seed: int,
    *,
    stellar_enabled: bool,
    morph_frozen: bool,
    repro_mode: str = "asexual",
    max_ticks: int = MAX_TICKS,
) -> dict[str, Any]:
    cfg = _build_arm_config(
        seed,
        stellar_enabled=stellar_enabled,
        morph_frozen=morph_frozen,
        repro_mode=repro_mode,
    )
    eng = SimulationEngine(cfg, auto_checkpoints=False, compute_config=ComputeConfig.v4_fast())
    w = eng.world
    manifest = dict(w.initialization_manifest)
    init_m = _morph_stats(w.organisms)

    pops: list[int] = []
    max_res = 0.0
    cum_plant_e = 0.0
    cum_metab_e = 0.0
    ext_tick: int | None = None
    era_transitions = 0

    t0 = time.perf_counter()
    for tick_idx in range(1, max_ticks + 1):
        summary = eng.step_once()
        pop = len(w.organisms)
        pops.append(pop)
        led = w.last_energy_ledger
        res = abs(float(led["energy_residual"]))
        if res > max_res:
            max_res = res
        cum_plant_e += float(led.get("plant_energy_added", 0.0))
        cum_metab_e += float(led.get("metabolic_spent", 0.0))
        if pop == 0 and ext_tick is None:
            ext_tick = tick_idx
        for ev_msg in summary.events:
            if "Stellar regime shifted" in ev_msg:
                era_transitions += 1
    wall = time.perf_counter() - t0

    fin_m = _morph_stats(w.organisms)
    snap = eng.analytics.build_snapshot(record=False)
    active_lineages = sum(1 for lin in w.lineages.values() if lin.living_count > 0)
    st_eval = w.env.stellar.evaluate_current()

    # Reproduction-by-morphology correlation (all organisms in final + dead records with age >= maturity)
    cohort = [
        o
        for o in (w.organisms + list(w.dead_records))
        if o.genome.morphology is not None and o.age >= cfg.evolution.maturity_age
    ]
    repro_corrs: dict[str, float | None] = {}
    for attr in ("ocular_crest", "chitin_shell", "thermal_mantle"):
        if len(cohort) >= 5:
            xs = np.array([getattr(o.genome.morphology, attr) for o in cohort], dtype=np.float64)
            ys = np.array([o.offspring_count for o in cohort], dtype=np.float64)
            if float(np.std(xs)) > 1e-9 and float(np.std(ys)) > 1e-9:
                repro_corrs[attr] = round(float(np.corrcoef(xs, ys)[0, 1]), 4)
            else:
                repro_corrs[attr] = None
        else:
            repro_corrs[attr] = None

    return {
        "group": group,
        "seed": seed,
        "reproduction_mode": repro_mode,
        "stellar_enabled": stellar_enabled,
        "morphology_frozen": morph_frozen,
        "ticks_executed": max_ticks,
        "terrain_hash": manifest["terrain_hash"],
        "fertility_hash": manifest["fertility_hash"],
        "temperature_map_hash": manifest["temperature_map_hash"],
        "food_hash": manifest["food_hash"],
        "physical_founders_hash": manifest["physical_founders_hash"],
        "morphology_founders_hash": manifest.get("morphology_founders_hash"),
        "initial_pop": 100,
        "final_population": len(w.organisms),
        "mean_population": round(float(np.mean(pops)), 3),
        "peak_population": int(max(pops)),
        "min_population": int(min(pops)),
        "extinct": len(w.organisms) == 0,
        "extinction_tick": ext_tick,
        "historical_max_generation": w.max_generation_seen,
        "total_births": w.total_births,
        "total_deaths": w.total_deaths,
        "active_lineages_final": active_lineages,
        "final_era": st_eval["current_era"],
        "era_transitions": era_transitions,
        "cumulative_plant_energy_added": round(cum_plant_e, 2),
        "cumulative_metabolic_spent": round(cum_metab_e, 2),
        "max_abs_energy_residual": max_res,
        "wall_seconds": round(wall, 3),
        "ticks_per_second": round(max_ticks / max(1e-6, wall), 2),
        "init_oc_mean": round(init_m["oc_mean"] or 0.0, 5),
        "init_ch_mean": round(init_m["ch_mean"] or 0.0, 5),
        "init_th_mean": round(init_m["th_mean"] or 0.0, 5),
        "final_oc_mean": round(fin_m["oc_mean"], 5) if fin_m["oc_mean"] is not None else None,
        "final_oc_var": round(fin_m["oc_var"], 6) if fin_m["oc_var"] is not None else None,
        "final_ch_mean": round(fin_m["ch_mean"], 5) if fin_m["ch_mean"] is not None else None,
        "final_ch_var": round(fin_m["ch_var"], 6) if fin_m["ch_var"] is not None else None,
        "final_th_mean": round(fin_m["th_mean"], 5) if fin_m["th_mean"] is not None else None,
        "final_th_var": round(fin_m["th_var"], 6) if fin_m["th_var"] is not None else None,
        "final_morph_upkeep_mean": round(fin_m["upkeep_mean"], 5) if fin_m["upkeep_mean"] is not None else None,
        "genetic_diversity": snap["genetic_diversity"],
        "neural_diversity": snap["neural_diversity"],
        "repro_corr_oc": repro_corrs["ocular_crest"],
        "repro_corr_ch": repro_corrs["chitin_shell"],
        "repro_corr_th": repro_corrs["thermal_mantle"],
    }


def main() -> None:
    enforce_single_thread_blas()
    out_dir = ROOT / "research_runs" / "living_forms_p1c_pilot"
    out_dir.mkdir(parents=True, exist_ok=True)

    arms = [
        ("A", False, True, "asexual"),
        ("B", False, False, "asexual"),
        ("C", True, True, "asexual"),
        ("D", True, False, "asexual"),
    ]
    rows: list[dict[str, Any]] = []
    parity_checks: dict[int, bool] = {}

    print(f"=== EvoWorld P1-C 2x2 Pilot ({len(SEEDS)} paired seeds x 4 arms = {len(SEEDS)*4} asexual runs @ {MAX_TICKS} ticks) + 2 sexual arms ===", flush=True)
    for seed in SEEDS:
        seed_rows = []
        for grp, st_on, fr_on, rmode in arms:
            r = run_single(grp, seed, stellar_enabled=st_on, morph_frozen=fr_on, repro_mode=rmode)
            rows.append(r)
            seed_rows.append(r)
            print(
                f"  [{grp}] seed={seed} final_pop={r['final_population']} max_gen={r['historical_max_generation']} "
                f"oc={r['final_oc_mean']} ch={r['final_ch_mean']} th={r['final_th_mean']} "
                f"res={r['max_abs_energy_residual']:.2e} t={r['wall_seconds']}s",
                flush=True,
            )
        p_ok = all(
            sr[k] == seed_rows[0][k]
            for sr in seed_rows
            for k in (
                "terrain_hash",
                "fertility_hash",
                "temperature_map_hash",
                "food_hash",
                "physical_founders_hash",
                "morphology_founders_hash",
            )
        )
        parity_checks[seed] = p_ok
        print(f"  -> Seed {seed} full founder + morphology parity across A/B/C/D: {p_ok}", flush=True)

    # Separate sexual reproduction check on 2 paired seeds
    sexual_rows: list[dict[str, Any]] = []
    for seed in SEEDS[:2]:
        for grp_lbl, fr_on in (("S_frozen", True), ("S_evolving", False)):
            sr = run_single(grp_lbl, seed, stellar_enabled=True, morph_frozen=fr_on, repro_mode="sexual", max_ticks=1400)
            sexual_rows.append(sr)
            print(
                f"  [{grp_lbl}] seed={seed} final_pop={sr['final_population']} births={sr['total_births']} "
                f"oc={sr['final_oc_mean']} ch={sr['final_ch_mean']} th={sr['final_th_mean']}",
                flush=True,
            )

    all_rows = rows + sexual_rows
    csv_path = out_dir / "living_forms_pilot_runs.csv"
    fieldnames = list(all_rows[0].keys())
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(all_rows)

    by_grp: dict[str, list[dict[str, Any]]] = {g: [] for g, _, _, _ in arms}
    for r in rows:
        by_grp[r["group"]].append(r)

    grp_summaries: dict[str, Any] = {}
    for g, items in by_grp.items():
        grp_summaries[g] = {
            "n": len(items),
            "stellar_enabled": items[0]["stellar_enabled"],
            "morphology_frozen": items[0]["morphology_frozen"],
            "mean_population": round(float(np.mean([x["mean_population"] for x in items])), 3),
            "final_population": round(float(np.mean([x["final_population"] for x in items])), 3),
            "extinct_count": sum(1 for x in items if x["extinct"]),
            "max_gen_mean": round(float(np.mean([x["historical_max_generation"] for x in items])), 2),
            "births_mean": round(float(np.mean([x["total_births"] for x in items])), 1),
            "active_lineages_mean": round(float(np.mean([x["active_lineages_final"] for x in items])), 2),
            "oc_mean": round(float(np.mean([x["final_oc_mean"] for x in items if x["final_oc_mean"] is not None])), 4) if any(x["final_oc_mean"] is not None for x in items) else None,
            "ch_mean": round(float(np.mean([x["final_ch_mean"] for x in items if x["final_ch_mean"] is not None])), 4) if any(x["final_ch_mean"] is not None for x in items) else None,
            "th_mean": round(float(np.mean([x["final_th_mean"] for x in items if x["final_th_mean"] is not None])), 4) if any(x["final_th_mean"] is not None for x in items) else None,
            "plant_energy_mean": round(float(np.mean([x["cumulative_plant_energy_added"] for x in items])), 1),
            "metab_spent_mean": round(float(np.mean([x["cumulative_metabolic_spent"] for x in items])), 1),
            "max_abs_residual": max(x["max_abs_energy_residual"] for x in items),
            "tps_mean": round(float(np.mean([x["ticks_per_second"] for x in items])), 2),
        }

    # Evolving vs Frozen paired contrasts (B vs A under static; D vs C under stellar)
    contrasts = {
        "static_evolving_B_vs_frozen_A": {
            m: _paired_summary(
                [x[m] for x in by_grp["B"]],
                [x[m] for x in by_grp["A"]],
            )
            for m in ("mean_population", "final_population", "total_births", "final_oc_mean", "final_ch_mean", "final_th_mean")
        },
        "stellar_evolving_D_vs_frozen_C": {
            m: _paired_summary(
                [x[m] for x in by_grp["D"]],
                [x[m] for x in by_grp["C"]],
            )
            for m in ("mean_population", "final_population", "total_births", "final_oc_mean", "final_ch_mean", "final_th_mean")
        },
    }

    max_res_all = max(r["max_abs_energy_residual"] for r in all_rows)
    summary_payload = {
        "study": "EvoWorld Echoes of Extinction P1-C: Living Forms 2x2 Exploratory Pilot",
        "evidence_level": "exploratory_pilot_non_confirmatory",
        "seeds": SEEDS,
        "max_ticks": MAX_TICKS,
        "compute_mode": "v4_fast",
        "all_parity_verified": all(parity_checks.values()),
        "parity_by_seed": parity_checks,
        "max_abs_energy_residual_overall": max_res_all,
        "group_summaries": grp_summaries,
        "paired_contrasts": contrasts,
        "sexual_inheritance_runs": sexual_rows,
    }
    summary_path = out_dir / "living_forms_pilot_summary.json"
    summary_path.write_text(json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8")

    md = [
        "# EvoWorld: Echoes of Extinction — P1-C Living Forms 2x2 Exploratory Pilot Report",
        "",
        f"- **Evidence classification:** `exploratory_pilot_non_confirmatory` (`n={len(SEEDS)}` paired seeds `{SEEDS}`, `{MAX_TICKS}` ticks/run, asexual primary comparison, `ComputeConfig.v4_fast()`)",
        f"- **Full Initial Parity (terrain, fertility, temperature, food, genomes, morphology):** `{summary_payload['all_parity_verified']}`",
        f"- **Max `|energy_residual|` across all 18 runs (16 primary + 2 sexual pairs):** `{max_res_all:.3e}`",
        "",
        "## Primary Asexual 2x2 Group Means",
        "",
        "| Group | Stellar | Morph Frozen | Mean Pop | Final Pop | Extinct | Max Gen | Births | Final Ocular | Final Chitin | Final Mantle | TPS |",
        "| :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for g in ("A", "B", "C", "D"):
        s = grp_summaries[g]
        md.append(
            f"| **{g}** | {s['stellar_enabled']} | {s['morphology_frozen']} | {s['mean_population']:.2f} | "
            f"{s['final_population']:.2f} | {s['extinct_count']} | {s['max_gen_mean']:.2f} | {s['births_mean']:.1f} | "
            f"{s['oc_mean']:.4f} | {s['ch_mean']:.4f} | {s['th_mean']:.4f} | {s['tps_mean']:.1f} |"
        )
    md.extend([
        "",
        "## Methodological Limitations",
        "",
        "- Strictly exploratory (`n=4` paired seeds); no confirmatory significance claims are made.",
        "- Morphology shifts reflect combined viability selection under resource caps (`max_food=520`, `carrying_capacity_soft=320`) and genetic drift in small populations.",
    ])
    report_txt = "\n".join(md) + "\n"
    (out_dir / "LIVING_FORMS_PILOT_REPORT.md").write_text(report_txt, encoding="utf-8")
    (ROOT / "LIVING_FORMS_PILOT_REPORT.md").write_text(report_txt, encoding="utf-8")
    print(f"SAVED PILOT ARTIFACTS -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
