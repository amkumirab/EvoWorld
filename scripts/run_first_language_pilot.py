"""Controlled exploratory 3-group x 4-seed pilot study for EvoWorld P2-A: The First Language.

Compares paired evolutionary trajectories across seeds [42, 101, 202, 303] at 1,400 ticks:
- Group A: communication.enabled=False (core baseline)
- Group B: communication.enabled=True, reception_enabled=False (emission+cost control without perception)
- Group C: communication.enabled=True, reception_enabled=True (full evolutionary signaling)

Outputs JSON & CSV summaries under research_runs/echoes_p2a_pilot/. Exploratory evidence only (n=4).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.engine.config import (  # noqa: E402
    BehaviorConfig,
    CommunicationConfig,
    EchoFieldConfig,
    EnvironmentConfig,
    MorphologyConfig,
    NeuralConfig,
    SimulationConfig,
    StellarCycleConfig,
    WorldConfig,
)
from backend.engine.kernel import ComputeConfig  # noqa: E402
from backend.engine.simulation import SimulationEngine  # noqa: E402


SEEDS = [42, 101, 202, 303]
GROUPS: dict[str, dict[str, Any]] = {
    "A_disabled": {
        "label": "Group A — Communication Disabled",
        "enabled": False,
        "reception_enabled": False,
    },
    "B_emit_only": {
        "label": "Group B — Emission Without Reception (Control)",
        "enabled": True,
        "reception_enabled": False,
    },
    "C_full_comm": {
        "label": "Group C — Full Evolutionary Communication",
        "enabled": True,
        "reception_enabled": True,
    },
}


def build_pilot_config(seed: int, *, enabled: bool, reception_enabled: bool) -> SimulationConfig:
    return SimulationConfig(
        seed=seed,
        world=WorldConfig(
            width=1200.0,
            height=800.0,
            initial_population=80,
            initial_predators=8,
            initial_omnivores=12,
            carrying_capacity_soft=280,
            max_population=420,
            initial_food=220,
            max_food=440,
            food_regeneration_rate=2.3,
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
            enabled=True,
            deposit_weight=1.1,
            decay_rate=0.012,
            diffusion_rate=0.05,
            regeneration_bias=1.8,
            max_intensity=25.0,
        ),
        stellar_cycle=StellarCycleConfig(enabled=True),
        morphology=MorphologyConfig(
            enabled=True,
            frozen=False,
            init_mode="balanced_variation",
            init_mean=0.28,
            init_std=0.14,
        ),
        communication=CommunicationConfig(
            enabled=enabled,
            reception_enabled=reception_enabled,
            frozen=False,
            transmission_radius=120.0,
            signal_duration_ticks=4,
            max_intensity=1.0,
            attenuation_power=1.5,
            emission_threshold=0.5,
            emission_energy_cost=0.12,
            sensory_maintenance_cost=0.015,
            max_active_signals=400,
            init_gain_mean=1.0,
            init_gain_std=0.2,
        ),
    )


def run_one(group_id: str, seed: int, max_ticks: int) -> dict[str, Any]:
    spec = GROUPS[group_id]
    cfg = build_pilot_config(
        seed,
        enabled=bool(spec["enabled"]),
        reception_enabled=bool(spec["reception_enabled"]),
    )
    eng = SimulationEngine(cfg, auto_checkpoints=False, compute_config=ComputeConfig.v4_fast())
    w = eng.world
    init_comm = [o.genome.communication for o in w.organisms if o.genome.communication is not None]
    init_em_gain = statistics.mean(g.emission_gain for g in init_comm) if init_comm else 0.0
    init_rc_gain = statistics.mean(g.receiver_gain for g in init_comm) if init_comm else 0.0
    init_rng_inv = statistics.mean(g.range_investment for g in init_comm) if init_comm else 0.0

    pop_sum = 0
    max_abs_res = 0.0
    extinction_tick: int | None = None
    t0 = time.perf_counter()
    for _ in range(max_ticks):
        eng.step_once()
        pop = len(w.organisms)
        pop_sum += pop
        res = abs(float(w.last_energy_ledger.get("energy_residual", 0.0)))
        if res > max_abs_res:
            max_abs_res = res
        if pop == 0 and extinction_tick is None:
            extinction_tick = w.tick
    elapsed = time.perf_counter() - t0

    snap = eng.analytics.build_snapshot(record=False)
    living_comm = [o.genome.communication for o in w.organisms if o.genome.communication is not None]
    final_em_gain = statistics.mean(g.emission_gain for g in living_comm) if living_comm else 0.0
    final_rc_gain = statistics.mean(g.receiver_gain for g in living_comm) if living_comm else 0.0
    final_rng_inv = statistics.mean(g.range_investment for g in living_comm) if living_comm else 0.0

    return {
        "group_id": group_id,
        "seed": seed,
        "max_ticks": max_ticks,
        "extinct": extinction_tick is not None,
        "extinction_tick": extinction_tick,
        "final_population": len(w.organisms),
        "mean_population": round(pop_sum / max(1, max_ticks), 3),
        "historical_max_generation": int(w.max_generation_seen),
        "total_births": int(w.total_births),
        "total_deaths": int(w.total_deaths),
        "max_abs_energy_residual": max_abs_res,
        "signals_emitted_total": int(w.env.comm.total_signals_emitted),
        "signals_per_tick_mean": round(w.env.comm.total_signals_emitted / max(1, max_ticks), 4),
        "total_signal_receptions": int(w.env.comm.total_signal_receptions),
        "total_emission_energy_spent": round(float(w.env.comm.total_emission_energy_spent), 4),
        "total_suppressed_emissions": int(w.env.comm.total_suppressed_emissions),
        "init_mean_emission_gain": round(init_em_gain, 4),
        "final_mean_emission_gain": round(final_em_gain, 4),
        "delta_emission_gain": round(final_em_gain - init_em_gain, 4) if spec["enabled"] else 0.0,
        "init_mean_receiver_gain": round(init_rc_gain, 4),
        "final_mean_receiver_gain": round(final_rc_gain, 4),
        "delta_receiver_gain": round(final_rc_gain - init_rc_gain, 4) if spec["enabled"] else 0.0,
        "init_mean_range_investment": round(init_rng_inv, 4),
        "final_mean_range_investment": round(final_rng_inv, 4),
        "delta_range_investment": round(final_rng_inv - init_rng_inv, 4) if spec["enabled"] else 0.0,
        "genetic_diversity_final": float(snap.get("genetic_diversity", 0.0)),
        "neural_diversity_final": float(snap.get("neural_diversity", 0.0)),
        "wall_seconds": round(elapsed, 3),
        "ticks_per_second": round(max_ticks / max(1e-6, elapsed), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ticks", type=int, default=1400)
    parser.add_argument("--out", type=str, default="research_runs/echoes_p2a_pilot")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    runs: list[dict[str, Any]] = []
    for gid in GROUPS:
        for seed in SEEDS:
            print(f"[Pilot] Running {gid} seed={seed} ticks={args.ticks}...", flush=True)
            row = run_one(gid, seed, args.ticks)
            runs.append(row)
            print(
                f"  done: pop={row['final_population']} maxG={row['historical_max_generation']} "
                f"sigs={row['signals_emitted_total']} tps={row['ticks_per_second']} "
                f"res={row['max_abs_energy_residual']:.2e}",
                flush=True,
            )

    summary_groups: dict[str, dict[str, Any]] = {}
    for gid in GROUPS:
        g_rows = [r for r in runs if r["group_id"] == gid]
        summary_groups[gid] = {
            "label": GROUPS[gid]["label"],
            "n_seeds": len(g_rows),
            "extinctions": sum(1 for r in g_rows if r["extinct"]),
            "mean_final_population": round(statistics.mean(r["final_population"] for r in g_rows), 2),
            "mean_population_across_ticks": round(statistics.mean(r["mean_population"] for r in g_rows), 2),
            "mean_max_generation": round(statistics.mean(r["historical_max_generation"] for r in g_rows), 2),
            "mean_signals_emitted_total": round(statistics.mean(r["signals_emitted_total"] for r in g_rows), 1),
            "mean_signal_receptions": round(statistics.mean(r["total_signal_receptions"] for r in g_rows), 1),
            "mean_delta_emission_gain": round(statistics.mean(r["delta_emission_gain"] for r in g_rows), 4),
            "mean_delta_receiver_gain": round(statistics.mean(r["delta_receiver_gain"] for r in g_rows), 4),
            "mean_delta_range_investment": round(statistics.mean(r["delta_range_investment"] for r in g_rows), 4),
            "mean_wall_seconds": round(statistics.mean(r["wall_seconds"] for r in g_rows), 3),
            "mean_ticks_per_second": round(statistics.mean(r["ticks_per_second"] for r in g_rows), 2),
            "max_abs_energy_residual": max(r["max_abs_energy_residual"] for r in g_rows),
        }

    tps_a = summary_groups["A_disabled"]["mean_ticks_per_second"]
    wall_a = summary_groups["A_disabled"]["mean_wall_seconds"]
    for gid, s in summary_groups.items():
        s["runtime_overhead_pct_vs_A"] = round(((s["mean_wall_seconds"] - wall_a) / max(1e-6, wall_a)) * 100.0, 2)
        s["tps_ratio_vs_A"] = round(s["mean_ticks_per_second"] / max(1e-6, tps_a), 4)

    payload = {
        "evidence_level": "exploratory_pilot_n4_not_confirmatory",
        "ticks": args.ticks,
        "seeds": SEEDS,
        "compute_mode": "v4_fast",
        "group_summaries": summary_groups,
        "runs": runs,
    }
    raw_json = json.dumps(payload, indent=2)
    payload["artifact_sha256"] = hashlib.sha256(raw_json.encode("utf-8")).hexdigest()
    (out_dir / "pilot_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    csv_path = out_dir / "pilot_runs.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(runs[0].keys()))
        writer.writeheader()
        writer.writerows(runs)

    print(f"[Pilot] Saved raw results to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
