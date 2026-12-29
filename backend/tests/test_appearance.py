"""Visual metadata survives snapshots without participating in evolution."""

import pytest

from backend.engine.config import SimulationConfig
from backend.engine.simulation import SimulationEngine
from backend.persistence.serializer import SaveValidationError, export_simulation_state, import_simulation_state
from backend.scenarios.research_runner import compute_canonical_state_hash


def test_cosmetics_are_stable_optional_and_non_causal():
    sim = SimulationEngine(SimulationConfig(seed=22, morphology=dict(enabled=True)))
    original = sim.world.inspect_organism(sim.world.organisms[0].id)
    assert original["source_tick"] == 0
    data = export_simulation_state(sim)
    restored = import_simulation_state(data)
    assert original == restored.world.inspect_organism(original["id"])
    metadata = data.pop("appearance")
    legacy = import_simulation_state(data)
    assert metadata == legacy.world.inspect_organism(original["id"])["appearance"]
    data["appearance"] = {"version": 1, "cosmetic_seed": 12}
    alternate = import_simulation_state(data)
    assert alternate.world.cosmetic_seed == 12 != metadata["cosmetic_seed"]
    sim.run_ticks(3)
    alternate.run_ticks(3)
    assert compute_canonical_state_hash(sim) == compute_canonical_state_hash(alternate)


@pytest.mark.parametrize("version,seed", [(2, 0), (1, -1), (1, True), (1, 2**31), (1, 2.4)])
def test_invalid_cosmetics_rejected(version, seed):
    data = export_simulation_state(SimulationEngine())
    data["appearance"] = dict(version=version, cosmetic_seed=seed)
    with pytest.raises(SaveValidationError):
        import_simulation_state(data)
