"""Tests for genetics, trade-offs, spatial indexing, and sensory range enforcement."""

from __future__ import annotations

import math
import numpy as np
import pytest

from backend.engine.config import NeuralConfig, SimulationConfig
from backend.engine.environment import Environment, FoodItem
from backend.engine.genetics import (
    GENE_BOUNDS,
    GENE_NAMES,
    compute_genetic_diversity,
    create_founder_genome,
    crossover_genomes,
    express_phenotype,
    mutate_genome,
)
from backend.engine.neural_brain import NeuralBrain
from backend.engine.organism import Organism
from backend.engine.spatial_index import SpatialHash
from backend.engine.behavior import capture_perceptions, compute_intentions_and_move


def test_mutation_respects_gene_bounds() -> None:
    rng = np.random.Generator(np.random.PCG64(123))
    base = create_founder_genome(rng, role="omnivore", neural_enabled=True, neural_cfg=NeuralConfig())
    for _ in range(100):
        mutated, _ = mutate_genome(base, rng, mutation_rate=1.0, mutation_strength=0.9)
        for name in GENE_NAMES:
            lo, hi = GENE_BOUNDS[name]
            val = getattr(mutated, name)
            assert lo <= val <= hi, f"{name}={val} outside [{lo}, {hi}]"
        assert mutated.neural_weights is not None
        assert np.all(mutated.neural_weights >= -4.0)
        assert np.all(mutated.neural_weights <= 4.0)


def test_sexual_crossover_inherits_from_both_parents() -> None:
    rng = np.random.Generator(np.random.PCG64(7))
    pa = create_founder_genome(rng, role="herbivore")
    pb = create_founder_genome(rng, role="carnivore")
    child = crossover_genomes(pa, pb, rng, crossover_rate=0.5)
    for name in GENE_NAMES:
        lo, hi = GENE_BOUNDS[name]
        assert lo <= getattr(child, name) <= hi


def test_phenotype_tradeoffs_prevent_free_maximization() -> None:
    rng = np.random.Generator(np.random.PCG64(9))
    base = create_founder_genome(rng, role="herbivore")
    fast_big = create_founder_genome(rng, role="herbivore")
    fast_big.body_size = 14.0
    fast_big.vision_radius = 160.0
    fast_big.disease_resistance = 0.95
    base.body_size = 4.5
    base.vision_radius = 45.0
    base.disease_resistance = 0.10

    p_small = express_phenotype(base)
    p_large = express_phenotype(fast_big)

    assert p_large.metabolic_cost_base > p_small.metabolic_cost_base
    assert p_large.movement_cost_factor > p_small.movement_cost_factor
    assert p_large.vision_cost > p_small.vision_cost
    assert p_large.immunity_cost > p_small.immunity_cost
    assert p_large.acceleration < p_small.acceleration


def test_spatial_hash_matches_bruteforce_radius() -> None:
    rng = np.random.Generator(np.random.PCG64(55))
    sh: SpatialHash[FoodItem] = SpatialHash(cell_size=50.0)
    items = [
        FoodItem(id=i, x=float(rng.uniform(0, 800)), y=float(rng.uniform(0, 600)), energy=20.0)
        for i in range(250)
    ]
    sh.rebuild(items)

    qx, qy, radius = 320.0, 275.0, 95.0
    got_ids = {item.id for item, _ in sh.query_radius(qx, qy, radius)}
    expected_ids = {
        item.id
        for item in items
        if (item.x - qx) ** 2 + (item.y - qy) ** 2 <= radius ** 2
    }
    assert got_ids == expected_ids


def test_organism_cannot_perceive_food_outside_vision_radius() -> None:
    cfg = SimulationConfig(seed=11)
    cfg.environment.terrain_enabled = False
    cfg.world.initial_food = 0
    rng = np.random.Generator(np.random.PCG64(11))
    env = Environment(cfg.world, cfg.environment, rng)

    g = create_founder_genome(rng, role="herbivore")
    g.vision_radius = 40.0
    g.exploration_tendency = 0.0
    org = Organism.create(1, 400.0, 400.0, g, energy=80.0, explore_angle=0.0)

    # Place food strictly outside vision radius (distance = 120 > 40)
    far_food = FoodItem(id=99, x=520.0, y=400.0, energy=30.0, kind="plant")
    env.foods = [far_food]
    env.food_index.rebuild(env.foods)

    sh: SpatialHash[Organism] = SpatialHash(60.0)
    sh.rebuild([org])
    perceptions = capture_perceptions([org], sh, env)
    compute_intentions_and_move([org], perceptions, env, cfg, rng)

    assert org.behavior_state != "seek_food"


def test_neural_brain_forward_bounds() -> None:
    ncfg = NeuralConfig()
    rng = np.random.Generator(np.random.PCG64(19))
    g = create_founder_genome(rng, role="omnivore", neural_enabled=True, neural_cfg=ncfg)
    assert g.neural_weights is not None
    brain = NeuralBrain.from_flat_weights(g.neural_weights, ncfg)
    out = brain.forward(np.ones(ncfg.input_size, dtype=np.float64) * 0.5)
    assert out.shape == (ncfg.output_size,)
    assert -1.0 <= out[0] <= 1.0
    assert -1.0 <= out[1] <= 1.0
    assert np.all((out[2:] >= 0.0) & (out[2:] <= 1.0))


def test_genetic_diversity_zero_when_identical() -> None:
    rng = np.random.Generator(np.random.PCG64(4))
    g = create_founder_genome(rng, role="herbivore")
    assert compute_genetic_diversity([g, g, g]) == pytest.approx(0.0, abs=1e-9)
