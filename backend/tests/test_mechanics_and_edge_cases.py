"""Tests for metabolism, reproduction preconditions, predation, death, and edge cases."""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from backend.engine.config import EvolutionConfig, SimulationConfig, WorldConfig
from backend.engine.environment import Environment
from backend.engine.genetics import create_founder_genome
from backend.engine.metabolism import compute_energy_expenditure, step_metabolism_and_health
from backend.engine.organism import Organism
from backend.engine.reproduction import attempt_reproduction, can_reproduce
from backend.engine.simulation import SimulationEngine
from backend.engine.spatial_index import SpatialHash


def test_energy_accounting_scales_with_speed_and_rest() -> None:
    cfg = SimulationConfig(seed=1)
    rng = np.random.Generator(np.random.PCG64(1))
    g = create_founder_genome(rng, role="herbivore")
    g.temperature_tolerance = 20.0
    org = Organism.create(1, 100.0, 100.0, g, energy=100.0)

    org.behavior_state = "explore"
    org.vx, org.vy = 0.0, 0.0
    cost_idle = compute_energy_expenditure(org, 20.0, cfg)

    org.vx, org.vy = 3.5, 0.0
    cost_moving = compute_energy_expenditure(org, 20.0, cfg)

    org.behavior_state = "rest"
    org.vx, org.vy = 0.0, 0.0
    cost_rest = compute_energy_expenditure(org, 20.0, cfg)

    cost_thermal_stress = compute_energy_expenditure(org, 45.0, cfg)

    assert cost_moving > cost_idle
    assert cost_rest < cost_idle
    assert cost_thermal_stress > cost_rest


def test_reproduction_preconditions_strictly_enforced() -> None:
    cfg = SimulationConfig(
        seed=2,
        world=WorldConfig(
            initial_population=10,
            initial_predators=0,
            initial_omnivores=0,
            max_population=50,
            carrying_capacity_soft=40,
        ),
        evolution=EvolutionConfig(maturity_age=100, reproduction_cooldown=40),
    )
    cfg.environment.terrain_enabled = False
    rng = np.random.Generator(np.random.PCG64(2))
    env = Environment(cfg.world, cfg.environment, rng)
    sh: SpatialHash[Organism] = SpatialHash(60.0)

    g = create_founder_genome(rng, role="herbivore")
    parent = Organism.create(1, 200.0, 200.0, g, energy=g.max_energy)

    # Too young
    parent.age = 50
    assert not can_reproduce(parent, cfg, current_population=1)

    # Mature but insufficient energy
    parent.age = 150
    parent.energy = parent.phenotype.reproduction_energy_threshold - 5.0
    assert not can_reproduce(parent, cfg, current_population=1)

    # Sufficient energy & mature, but on cooldown
    parent.energy = parent.phenotype.max_energy
    parent.reproduction_cooldown = 10
    assert not can_reproduce(parent, cfg, current_population=1)

    # Population cap reached
    parent.reproduction_cooldown = 0
    assert not can_reproduce(parent, cfg, current_population=50)

    # Valid asexual reproduction
    assert can_reproduce(parent, cfg, current_population=10)
    pre_energy = parent.energy
    child, next_id, _ = attempt_reproduction(
        parent,
        sh,
        env,
        cfg,
        next_id=2,
        current_population=10,
        mutation_rng=rng,
        behavior_rng=rng,
    )
    assert child is not None
    assert next_id == 3
    assert child.parent_ids == (1,)
    assert child.generation == 2
    assert parent.energy < pre_energy
    assert parent.offspring_count == 1


def test_sexual_reproduction_requires_nearby_mate() -> None:
    cfg = SimulationConfig(
        seed=3,
        evolution=EvolutionConfig(reproduction_mode="sexual", maturity_age=50),
    )
    cfg.environment.terrain_enabled = False
    rng = np.random.Generator(np.random.PCG64(3))
    env = Environment(cfg.world, cfg.environment, rng)
    sh: SpatialHash[Organism] = SpatialHash(60.0)

    g1 = create_founder_genome(rng, role="herbivore")
    g1.vision_radius = 60.0
    p1 = Organism.create(1, 300.0, 300.0, g1, energy=g1.max_energy)
    p1.age = 80
    sh.rebuild([p1])

    # Alone -> cannot reproduce sexually
    child, _, _ = attempt_reproduction(
        p1, sh, env, cfg, next_id=2, current_population=1, mutation_rng=rng, behavior_rng=rng
    )
    assert child is None

    # Add eligible nearby mate
    g2 = create_founder_genome(rng, role="herbivore")
    p2 = Organism.create(2, 320.0, 305.0, g2, energy=g2.max_energy)
    p2.age = 80
    sh.rebuild([p1, p2])

    child2, _, _ = attempt_reproduction(
        p1, sh, env, cfg, next_id=3, current_population=2, mutation_rng=rng, behavior_rng=rng
    )
    assert child2 is not None
    assert set(child2.parent_ids) == {1, 2}


def test_starvation_and_old_age_deaths() -> None:
    cfg = SimulationConfig(seed=4)
    cfg.environment.terrain_enabled = False
    rng = np.random.Generator(np.random.PCG64(4))
    env = Environment(cfg.world, cfg.environment, rng)
    sh: SpatialHash[Organism] = SpatialHash(60.0)

    g1 = create_founder_genome(rng, role="herbivore")
    starving = Organism.create(1, 100.0, 100.0, g1, energy=0.0)
    starving.health = 1.0

    g2 = create_founder_genome(rng, role="herbivore")
    elder = Organism.create(2, 200.0, 200.0, g2, energy=100.0)
    elder.age = elder.phenotype.max_age - 1

    sh.rebuild([starving, elder])
    dead, _ = step_metabolism_and_health([starving, elder], sh, env, cfg, tick=10, rng=rng)

    causes = {d.id: d.cause_of_death for d in dead}
    assert causes[1] == "starvation"
    assert causes[2] == "old_age"


def test_zero_population_and_zero_resources_valid() -> None:
    cfg = SimulationConfig(
        seed=5,
        world=WorldConfig(
            initial_population=0,
            initial_predators=0,
            initial_omnivores=0,
            initial_food=0,
            max_food=0,
            food_regeneration_rate=0.0,
        ),
    )
    engine = SimulationEngine(cfg)
    res = engine.run_ticks(25)
    assert res["final_population"] == 0
    assert engine.world.extinction_recorded is True
    assert len(engine.world.env.foods) == 0


def test_invalid_configurations_rejected() -> None:
    with pytest.raises(ValidationError):
        SimulationConfig(world=WorldConfig(width=-100.0))

    with pytest.raises(ValidationError):
        SimulationConfig(world=WorldConfig(initial_population=100, max_population=50))

    with pytest.raises(ValidationError):
        SimulationConfig(evolution=EvolutionConfig(mutation_rate=1.5))
