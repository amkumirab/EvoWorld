"""Reproducible EvoWorld V3 Neuroevolution, Parallel Profiling & 12,000-Tick Energy Integrity Study.

Measures without fabrication:
1. 12,000-tick continuous energy conservation residual, population survival, and throughput.
2. 20-seed parallel vs sequential CPU profiling (wall time, aggregate TPS, RSS MB).
3. Paired comparison of Random vs Behavior-Informed vs Recurrent Memory + Connection Evolution
   including Generation 1 vs later milestone standardized arena generalization.
"""

from __future__ import annotations

import json
import os
import platform
import time
from pathlib import Path

from backend.analytics.scientific import paired_statistical_comparison
from backend.engine.config import (
    BehaviorConfig,
    EvolutionConfig,
    NeuralConfig,
    SimulationConfig,
    WorldConfig,
)
from backend.engine.simulation import SimulationEngine
from backend.scenarios.generation_benchmark import evaluate_archived_generations
from backend.scenarios.research_runner import run_research_campaign


def main() -> None:
    report: dict = {
        "hardware": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "python": platform.python_version(),
            "logical_cpus": os.cpu_count(),
        }
    }

    # 1. 12,000-Tick Energy Conservation Stress Run (Recurrent + Memory + Connection Evolution)
    cfg_12k = SimulationConfig(
        seed=42,
        world=WorldConfig(initial_population=65, initial_omnivores=10, initial_predators=8, max_population=300, carrying_capacity_soft=220),
        evolution=EvolutionConfig(reproduction_mode="hybrid", neural_mutation_rate=0.20, neural_mutation_strength=0.10),
        behavior=BehaviorConfig(brain_mode="neural"),
        neural=NeuralConfig(
            hidden_size=12,
            architecture="recurrent",
            sensory_mode="extended",
            memory_size=2,
            connection_evolution=True,
            init_mode="behavior_informed",
        ),
    )
    eng_12k = SimulationEngine(cfg_12k)
    t0 = time.perf_counter()
    max_abs_res = 0.0
    for _ in range(12000):
        s = eng_12k.step_once()
        max_abs_res = max(max_abs_res, abs(s.energy_ledger["energy_residual"]))
    elapsed_12k = time.perf_counter() - t0
    bench_12k = evaluate_archived_generations(
        eng_12k.world.generation_archive,
        brain_mode="neural",
        neural_cfg=cfg_12k.neural,
        eval_seed=9001,
        max_per_generation=2,
        max_ticks_per_trial=120,
    )
    report["stress_12000_ticks"] = {
        "wall_seconds": round(elapsed_12k, 3),
        "ticks_per_second": round(12000.0 / elapsed_12k, 1),
        "max_abs_energy_residual": max_abs_res,
        "final_tick": eng_12k.world.tick,
        "final_population": len(eng_12k.world.organisms),
        "total_births": eng_12k.world.total_births,
        "historical_max_generation": eng_12k.world.max_generation_seen,
        "archived_generations": bench_12k["generations_evaluated"],
        "g1_vs_latest_benchmark": bench_12k["g1_comparison"],
    }

    # 2. 20-Seed Parallel vs Sequential CPU Profiling
    seeds_20 = [100 + i for i in range(20)]
    cfg_prof = SimulationConfig(
        seed=100,
        world=WorldConfig(initial_population=40, initial_omnivores=6, initial_predators=4, max_population=180, carrying_capacity_soft=140),
        behavior=BehaviorConfig(brain_mode="neural"),
        neural=NeuralConfig(hidden_size=10, architecture="recurrent", memory_size=2, init_mode="behavior_informed"),
    )
    seq_res = run_research_campaign(
        cfg_prof,
        seeds=seeds_20,
        max_ticks=250,
        parallel_workers=1,
        label="20-Seed Sequential Baseline",
    )
    workers = min(4, os.cpu_count() or 2)
    par_res = run_research_campaign(
        cfg_prof,
        seeds=seeds_20,
        max_ticks=250,
        parallel_workers=workers,
        label=f"20-Seed Parallel ({workers} workers)",
    )
    seq_wall = seq_res["resources"]["wall_seconds"]
    par_wall = par_res["resources"]["wall_seconds"]
    report["parallel_20_seed_profiling"] = {
        "seeds": len(seeds_20),
        "ticks_per_seed": 250,
        "sequential": seq_res["resources"],
        "parallel": par_res["resources"],
        "speedup_factor": round(seq_wall / max(1e-6, par_wall), 2),
        "bit_identical_mean_pop": seq_res["aggregated"]["final_population"]["mean"] == par_res["aggregated"]["final_population"]["mean"],
    }

    # 3. 10-Seed Paired Comparison: Pure Random vs Behavior-Informed Recurrent + Extended Sensory
    seeds_10 = [42 + i * 17 for i in range(10)]
    cfg_rand = SimulationConfig(
        seed=42,
        world=WorldConfig(initial_population=45, initial_omnivores=8, initial_predators=5, max_population=200, carrying_capacity_soft=150),
        evolution=EvolutionConfig(neural_mutation_rate=0.22, neural_mutation_strength=0.10),
        behavior=BehaviorConfig(brain_mode="neural"),
        neural=NeuralConfig(hidden_size=12, architecture="feedforward", init_mode="random"),
    )
    cfg_rec_prior = SimulationConfig(
        seed=42,
        world=WorldConfig(initial_population=45, initial_omnivores=8, initial_predators=5, max_population=200, carrying_capacity_soft=150),
        evolution=EvolutionConfig(neural_mutation_rate=0.22, neural_mutation_strength=0.10),
        behavior=BehaviorConfig(brain_mode="neural"),
        neural=NeuralConfig(
            hidden_size=12,
            architecture="recurrent",
            sensory_mode="extended",
            memory_size=2,
            connection_evolution=True,
            init_mode="behavior_informed",
        ),
    )
    res_rand = run_research_campaign(cfg_rand, seeds=seeds_10, max_ticks=600, parallel_workers=workers, label="Random FF (10 seeds)")
    res_rec = run_research_campaign(cfg_rec_prior, seeds=seeds_10, max_ticks=600, parallel_workers=workers, label="Behavior-Informed Recurrent+Mem (10 seeds)")

    paired_pop = paired_statistical_comparison(
        [float(r["final_population"]) for r in res_rand["runs"]],
        [float(r["final_population"]) for r in res_rec["runs"]],
    )
    paired_gen = paired_statistical_comparison(
        [float(r["historical_max_generation"]) for r in res_rand["runs"]],
        [float(r["historical_max_generation"]) for r in res_rec["runs"]],
    )
    report["paired_10_seed_study"] = {
        "random_ff": res_rand["aggregated"],
        "recurrent_informed": res_rec["aggregated"],
        "paired_final_population": paired_pop,
        "paired_max_generation": paired_gen,
    }

    print(json.dumps(report, indent=2))
    out_path = Path(__file__).resolve().parents[1] / "backend" / "data" / "v3_study_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
