"""Example headless experiment script comparing rule-based vs neuroevolution."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.engine.config import BehaviorConfig, SimulationConfig
from backend.scenarios.experiment_runner import compare_experiments


def main() -> None:
    rule_cfg = SimulationConfig(seed=42, behavior=BehaviorConfig(brain_mode="rule_based"))
    neural_cfg = SimulationConfig(seed=42, behavior=BehaviorConfig(brain_mode="neural"))

    result = compare_experiments(
        rule_cfg,
        neural_cfg,
        ticks=500,
        seeds=[42, 101, 202],
        label_a="Rule-Based Sensory",
        label_b="Evolved Neural Brain",
    )
    print(json.dumps(result["comparison"], indent=2))


if __name__ == "__main__":
    main()
