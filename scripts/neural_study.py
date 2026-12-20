"""Controlled multi-seed neuroevolution survival study across seeds 42, 101, 202 (1000 ticks)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.engine.config import (
    BehaviorConfig,
    EvolutionConfig,
    NeuralConfig,
    SimulationConfig,
)
from backend.scenarios.experiment_runner import compare_experiments, run_batch_experiment


def main() -> None:
    seeds = [42, 101, 202]
    ticks = 1000

    rule_cfg = SimulationConfig(behavior=BehaviorConfig(brain_mode="rule_based"))
    rand_neural_cfg = SimulationConfig(
        behavior=BehaviorConfig(brain_mode="neural"),
        neural=NeuralConfig(init_mode="random", hidden_size=12, neural_metabolic_cost=0.008),
    )
    informed_neural_cfg = SimulationConfig(
        behavior=BehaviorConfig(brain_mode="neural"),
        neural=NeuralConfig(init_mode="behavior_informed", hidden_size=12, neural_metabolic_cost=0.008),
    )
    informed_h16_lowcost_cfg = SimulationConfig(
        behavior=BehaviorConfig(brain_mode="neural"),
        evolution=EvolutionConfig(mutation_rate=0.22, mutation_strength=0.08),
        neural=NeuralConfig(init_mode="behavior_informed", hidden_size=16, neural_metabolic_cost=0.003),
    )

    configs = [
        ("Rule-Based Baseline", rule_cfg),
        ("Neural Random (H=12, cost=0.008)", rand_neural_cfg),
        ("Neural Behavior-Informed (H=12, cost=0.008)", informed_neural_cfg),
        ("Neural Behavior-Informed (H=16, mut=0.22/0.08, cost=0.003)", informed_h16_lowcost_cfg),
    ]

    summary = []
    for label, cfg in configs:
        res = run_batch_experiment(cfg, ticks=ticks, seeds=seeds, label=label)
        summary.append(
            {
                "label": label,
                "agg_final_pop": res["aggregated"]["final_population"],
                "agg_births": res["aggregated"]["total_births"],
                "agg_hist_gen": res["aggregated"]["historical_max_generation"],
                "per_seed": [
                    {
                        "seed": r["seed"],
                        "final_pop": r["final_population"],
                        "births": r["total_births"],
                        "deaths": r["total_deaths"],
                        "hist_gen": r["historical_max_generation"],
                        "phys_div": r["genetic_diversity"],
                        "neur_div": r["neural_diversity"],
                    }
                    for r in res["runs"]
                ],
            }
        )

    parity = compare_experiments(
        rand_neural_cfg,
        informed_neural_cfg,
        ticks=50,
        seeds=seeds,
        label_a="Random Init",
        label_b="Behavior-Informed Init",
    )
    print(json.dumps({"study": summary, "parity_check": parity["initialization_parity"]}, indent=2))


if __name__ == "__main__":
    main()
