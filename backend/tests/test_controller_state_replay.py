from __future__ import annotations

import pytest

from backend.engine.config import BehaviorConfig, EnvironmentConfig, NeuralConfig, SimulationConfig, WorldConfig
from backend.engine.kernel import ComputeConfig
from backend.engine.simulation import SimulationEngine
from backend.persistence.serializer import export_simulation_state, import_simulation_state
from backend.scenarios.research_runner import compute_canonical_state_hash


@pytest.mark.parametrize(
    ("controller", "compute_config"),
    [
        pytest.param("rule_based", ComputeConfig.reference(), id="rule-based-reference"),
        pytest.param("feedforward", ComputeConfig.reference(), id="feedforward-reference"),
        pytest.param("recurrent", ComputeConfig.reference(), id="recurrent-reference"),
        pytest.param("recurrent", ComputeConfig.v4_fast(), id="recurrent-batched"),
    ],
)
def test_controller_state_survives_save_and_checkpoint_replay(
    controller: str, compute_config: ComputeConfig
) -> None:
    recurrent = controller == "recurrent"
    config = SimulationConfig(
        seed=88,
        world=WorldConfig(
            width=240,
            height=240,
            initial_population=1,
            initial_omnivores=0,
            initial_predators=0,
            initial_food=0,
            max_food=0,
            food_regeneration_rate=0,
        ),
        environment=EnvironmentConfig(terrain_enabled=False),
        behavior=BehaviorConfig(
            brain_mode="rule_based" if controller == "rule_based" else "neural",
            enable_food_memory=True,
        ),
        neural=NeuralConfig(
            architecture="recurrent" if recurrent else "feedforward",
            sensory_mode="extended" if recurrent else "standard",
            motor_mode="heading_turn",
            memory_size=3 if recurrent else 0,
        ),
    )
    checkpoint_tick = 10
    target_tick = 14
    engine = SimulationEngine(
        config,
        auto_checkpoints=True,
        checkpoint_interval=checkpoint_tick,
        compute_config=compute_config,
    )
    organism = engine.world.organisms[0]
    organism.energy = 0.64 * organism.phenotype.max_energy
    organism.memory_food_x = 0.0 if organism.x > config.world.width / 2 else config.world.width - 1
    organism.memory_food_y = organism.y
    organism.memory_food_strength = 0.9137
    engine.replay.reset_root(engine)

    engine.run_ticks(checkpoint_tick)
    saved = export_simulation_state(engine)
    (saved_organism,) = saved["organisms"]
    assert 0 < saved_organism["memory_food_strength"] < 0.9137
    if controller == "rule_based":
        assert saved_organism["behavior_state"] == "seek_memory"
        assert saved_organism["last_neural_inputs"] == []
    else:
        assert len(saved_organism["last_neural_inputs"]) == config.neural.input_size

    if recurrent:
        assert any(saved_organism["brain_prev_hidden"])
        assert any(saved_organism["brain_internal_memory"])
    else:
        assert not any(saved_organism["brain_prev_hidden"])
        assert saved_organism["brain_internal_memory"] == []

    restored = import_simulation_state(saved)
    assert restored.compute_config == compute_config
    (restored_organism,) = export_simulation_state(restored)["organisms"]
    assert restored_organism == saved_organism

    engine.run_ticks(target_tick - checkpoint_tick)
    restored.run_ticks(target_tick - checkpoint_tick)
    assert compute_canonical_state_hash(restored) == compute_canonical_state_hash(engine)

    replayed = engine.replay.replay_to_tick(target_tick)
    assert replayed["source_checkpoint_tick"] == checkpoint_tick
    assert replayed["target_tick"] == target_tick
    live = engine.world.inspect_organism(organism.id)
    assert live is not None
    historical = replayed["organisms_detail"][organism.id]
    for field in ("behavior_state", "memory_food", "neural_inputs", "neural_outputs", "internal_memory"):
        assert historical[field] == live[field], field
