"""Phase 6 numerical integrity, spatial bucket parity, and bounded storage regression tests (EvoWorld V3.1.4)."""

from __future__ import annotations

import math
import numpy as np
import pytest

from backend.engine.config import (
    AnalyticsConfig,
    BehaviorConfig,
    EnvironmentConfig,
    EvolutionConfig,
    NeuralConfig,
    SimulationConfig,
    WorldConfig,
)
from backend.engine.genetics import GENE_BOUNDS, neural_weight_count
from backend.engine.simulation import SimulationEngine
from backend.persistence.serializer import export_simulation_state, import_simulation_state
from backend.scenarios.neuroevolution_study import extract_energy_residual
from backend.scenarios.research_runner import compute_canonical_state_hash


def test_spatial_iter_buckets_matches_query_radius_after_optimizations() -> None:
    """iter_buckets + fast capture_perceptions returns exact same neighborhoods as brute-force query_radius."""
    cfg = SimulationConfig(
        seed=55,
        world=WorldConfig(
            initial_population=65,
            initial_omnivores=12,
            initial_predators=8,
            max_population=150,
            carrying_capacity_soft=140,
        ),
    )
    eng = SimulationEngine(cfg, auto_checkpoints=False)
    for _ in range(30):
        eng.step_once()
        w = eng.world
        for org in w.organisms[:15]:
            vr = org.phenotype.vision_radius
            qr = {(o.id, round(d, 9)) for o, d in w.org_index.query_radius(org.x, org.y, vr, exclude_item=org)}
            vr_sq = vr * vr
            ib = set()
            for bucket in w.org_index.iter_buckets(org.x, org.y, vr):
                for other in bucket:
                    if other is org:
                        continue
                    dx = other.x - org.x
                    dy = other.y - org.y
                    d_sq = dx * dx + dy * dy
                    if d_sq <= vr_sq:
                        ib.add((other.id, round(d_sq, 9)))
            assert qr == ib


def test_recurrent_neural_numerical_invariants_bounds_and_midrun_restore() -> None:
    """Sustained recurrent neural evolution keeps finite vectors, exact energy residual, bounds, and save parity."""
    cfg = SimulationConfig(
        seed=101,
        world=WorldConfig(
            width=960.0,
            height=640.0,
            initial_population=34,
            initial_omnivores=8,
            initial_predators=4,
            max_population=90,
            carrying_capacity_soft=70,
            initial_food=150,
            max_food=260,
        ),
        evolution=EvolutionConfig(maturity_age=45, reproduction_cooldown=35),
        behavior=BehaviorConfig(brain_mode="neural"),
        neural=NeuralConfig(
            architecture="recurrent",
            sensory_mode="extended",
            hidden_size=8,
            memory_size=2,
            connection_evolution=True,
            init_mode="behavior_informed",
        ),
        analytics=AnalyticsConfig(sample_interval_ticks=15, max_history_points=80, max_dead_records=100),
    )
    eng = SimulationEngine(cfg, auto_checkpoints=False)
    exp_w = neural_weight_count(cfg.neural)

    restored: SimulationEngine | None = None
    max_res = 0.0
    for t in range(1, 221):
        eng.step_once()
        if restored is not None:
            restored.step_once()
        res = abs(extract_energy_residual(eng.world.last_energy_ledger))
        if res > max_res:
            max_res = res

        for o in eng.world.organisms:
            assert math.isfinite(o.energy) and o.energy >= 0.0
            assert math.isfinite(o.biomass_energy) and o.biomass_energy > 0.0
            assert o.brain is not None
            assert o.genome.neural_weights is not None and o.genome.neural_weights.shape[0] == exp_w
            assert o.genome.neural_mask is not None and o.genome.neural_mask.shape[0] == exp_w
            assert np.all(np.isfinite(o.brain.prev_hidden))
            assert np.all(np.isfinite(o.brain.internal_memory))
            assert all(math.isfinite(v) for v in o.last_neural_inputs)
            assert all(math.isfinite(v) for v in o.last_neural_outputs)
            for gname, (lo, hi) in GENE_BOUNDS.items():
                gv = getattr(o.genome, gname)
                assert lo <= gv <= hi

        if t == 110:
            restored = import_simulation_state(export_simulation_state(eng))

    assert max_res < 1e-6
    assert len(eng.analytics.history) <= cfg.analytics.max_history_points
    assert len(eng.world.dead_records) <= cfg.analytics.max_dead_records
    assert restored is not None
    assert compute_canonical_state_hash(eng) == compute_canonical_state_hash(restored)
