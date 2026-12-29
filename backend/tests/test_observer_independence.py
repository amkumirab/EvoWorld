"""Observing a live, restored or replayed world must not steer it."""

import pytest

from backend.engine.config import SimulationConfig
from backend.engine.kernel import ComputeConfig
from backend.engine.simulation import SimulationEngine
from backend.persistence.serializer import export_simulation_state, import_simulation_state
from backend.scenarios.research_runner import compute_canonical_state_hash


@pytest.mark.parametrize("kernel", [ComputeConfig.reference(), ComputeConfig.csr_only(), ComputeConfig.v4_fast()])
@pytest.mark.parametrize("count,mode", [(400, "rule_based"), (401, "rule_based"), (300, "neural"), (301, "neural")])
def test_diversity_reads_leave_dynamics_unchanged(kernel, count, mode):
    config = SimulationConfig(
        seed=42,
        world=dict(initial_population=count - 30, initial_omnivores=18, initial_predators=12),
        behavior=dict(brain_mode=mode),
        analytics=dict(sample_interval_ticks=2),
    )
    live = SimulationEngine(config, auto_checkpoints=True, compute_config=kernel)
    control = import_simulation_state(export_simulation_state(live))
    before = live.world.streams.export_states()
    snapshot = live.get_frame_payload(include_heatmaps=True)["metrics"]
    assert snapshot == live.get_frame_payload(include_terrain=True)["metrics"]
    assert snapshot == control.analytics.build_snapshot()
    assert live.world.streams.export_states() == before == control.world.streams.export_states()
    for _ in range(2):
        live.get_frame_payload()
        live.step_once()
        control.step_once()
    assert compute_canonical_state_hash(live) == compute_canonical_state_hash(control)
    assert live.replay.replay_to_tick(2)["frame"]["organisms"] == live.get_frame_payload()["organisms"]
    after = live.world.streams.export_states()
    live.analytics.sample_snapshot()
    assert live.world.streams.export_states() == after
