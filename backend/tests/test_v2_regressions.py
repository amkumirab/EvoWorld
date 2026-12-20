"""V2 regression tests for all Phase 1 confirmed bugs and Phase 2/5 scientific invariants."""

from __future__ import annotations

import math
import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from backend.api.server import create_app
from backend.engine.config import (
    BehaviorConfig,
    DiseaseConfig,
    EvolutionConfig,
    NeuralConfig,
    SimulationConfig,
    WorldConfig,
)
from backend.engine.environment import TERRAIN_WATER
from backend.engine.genetics import compute_neural_diversity, create_founder_genome
from backend.engine.simulation import SimulationEngine
from backend.persistence.serializer import (
    SaveValidationError,
    export_simulation_state,
    import_simulation_state,
)
from backend.scenarios.experiment_runner import (
    compare_experiments,
    run_batch_experiment,
    run_parameter_sweep,
)
from backend.scenarios.presets import get_scenario_presets


def test_neural_dimension_validation_and_live_mode_rejection() -> None:
    # Unsupported input_size=15 must be rejected cleanly by NeuralConfig
    with pytest.raises(ValidationError):
        NeuralConfig(input_size=15)

    # Configurable hidden_size works cleanly
    ncfg = NeuralConfig(hidden_size=16)
    cfg = SimulationConfig(
        seed=42,
        world=WorldConfig(initial_population=15, initial_omnivores=3, initial_predators=2),
        behavior=BehaviorConfig(brain_mode="neural"),
        neural=ncfg,
    )
    eng = SimulationEngine(cfg)
    eng.run_ticks(10)
    assert eng.world.organisms[0].brain is not None
    assert len(eng.world.organisms[0].last_neural_hidden) == 16

    # Switching brain_mode live without allow_reset must return 409 Conflict (no silent fallback)
    app = create_app()
    with TestClient(app) as client:
        live_cfg = client.get("/api/simulation/config").json()
        live_cfg["behavior"]["brain_mode"] = "neural"
        resp = client.put("/api/simulation/config", json=live_cfg)
        assert resp.status_code == 409
        assert "behavior.brain_mode" in resp.json()["detail"]["reset_required_fields"]


def test_v2_complete_save_load_preserves_dead_events_history_and_determinism() -> None:
    cfg = SimulationConfig(
        seed=42,
        world=WorldConfig(initial_population=45, initial_omnivores=8, initial_predators=8),
        disease=DiseaseConfig(enabled=True, initial_infected=4),
        behavior=BehaviorConfig(brain_mode="neural"),
    )
    orig = SimulationEngine(cfg)
    orig.speed_multiplier = 2.5
    orig.run_ticks(260)

    saved = export_simulation_state(orig)
    assert saved["schema_version"] == "4.6.0"
    assert len(saved["dead_records"]) == len(orig.world.dead_records)
    assert saved["max_generation_seen"] == orig.world.max_generation_seen

    restored = import_simulation_state(saved)
    assert len(restored.world.dead_records) == len(orig.world.dead_records)
    assert restored.world.max_generation_seen == orig.world.max_generation_seen
    assert len(restored.world.event_log) == len(orig.world.event_log)
    assert restored.speed_multiplier == 2.5
    assert restored.analytics._window_births == orig.analytics._window_births
    assert restored.analytics._window_deaths == orig.analytics._window_deaths

    # Deterministic continuation after restore
    orig.run_ticks(200)
    restored.run_ticks(200)
    assert len(orig.world.organisms) == len(restored.world.organisms)
    assert orig.world.total_births == restored.world.total_births
    assert orig.world.total_deaths == restored.world.total_deaths
    for o1, o2 in zip(orig.world.organisms, restored.world.organisms):
        assert o1.id == o2.id
        assert o1.x == pytest.approx(o2.x, abs=1e-10)
        assert o1.y == pytest.approx(o2.y, abs=1e-10)
        assert o1.energy == pytest.approx(o2.energy, abs=1e-10)


def test_save_rejects_duplicate_ids_and_out_of_bounds() -> None:
    cfg = SimulationConfig(
        seed=5,
        world=WorldConfig(initial_population=10, initial_omnivores=0, initial_predators=0),
    )
    eng = SimulationEngine(cfg)
    eng.run_ticks(5)
    saved = export_simulation_state(eng)

    # Duplicate organism ID must be rejected
    dup = import_simulation_state(saved)
    assert dup is not None
    bad_dup = dict(saved)
    bad_dup["organisms"] = list(saved["organisms"]) + [dict(saved["organisms"][0])]
    with pytest.raises(SaveValidationError, match="Duplicate organism ID"):
        import_simulation_state(bad_dup)

    # Out-of-bounds organism coordinate must be rejected
    bad_oob = dict(saved)
    orgs_oob = [dict(o) for o in saved["organisms"]]
    orgs_oob[0]["x"] = 99999.0
    bad_oob["organisms"] = orgs_oob
    with pytest.raises(SaveValidationError, match="outside world bounds"):
        import_simulation_state(bad_oob)


def test_v1_save_migration_supported() -> None:
    cfg = SimulationConfig(
        seed=12,
        world=WorldConfig(initial_population=12, initial_omnivores=2, initial_predators=2),
    )
    eng = SimulationEngine(cfg)
    eng.run_ticks(15)
    v2 = export_simulation_state(eng)
    # Construct a legacy V1 save shape
    v1_like = {
        "schema_version": "1.0.0",
        "tick": v2["tick"],
        "next_org_id": v2["next_org_id"],
        "total_births": v2["total_births"],
        "total_deaths": v2["total_deaths"],
        "total_mutations": v2["total_mutations"],
        "extinction_recorded": v2["extinction_recorded"],
        "death_cause_totals": v2["death_cause_totals"],
        "config": v2["config"],
        "rng_state": v2["rng_streams"]["behavior"],
        "environment": v2["environment"],
        "organisms": v2["organisms"],
        "lineages": v2["lineages"],
        "history": v2["history"],
    }
    restored = import_simulation_state(v1_like)
    assert restored.world.tick == v2["tick"]
    restored.run_ticks(10)
    assert restored.world.tick == v2["tick"] + 10


def test_experiment_non_multiple_tick_exact_final_population() -> None:
    cfg = SimulationConfig(
        seed=42,
        world=WorldConfig(initial_population=60, initial_omnivores=10, initial_predators=8),
    )
    direct = SimulationEngine(cfg)
    direct.run_ticks(251)
    expected_pop = len(direct.world.organisms)

    batch = run_batch_experiment(cfg, ticks=251, seeds=[42])
    assert batch["runs"][0]["final_tick"] == 251
    assert batch["runs"][0]["final_population"] == expected_pop
    assert batch["runs"][0]["historical_max_generation"] == direct.world.max_generation_seen


def test_controlled_ab_comparison_preserves_identical_physical_founders() -> None:
    rule_cfg = SimulationConfig(
        seed=42,
        world=WorldConfig(initial_population=40, initial_omnivores=8, initial_predators=6),
        behavior=BehaviorConfig(brain_mode="rule_based"),
    )
    neural_cfg = rule_cfg.model_copy(deep=True)
    neural_cfg.behavior.brain_mode = "neural"

    comp = compare_experiments(rule_cfg, neural_cfg, ticks=60, seeds=[42, 101])
    for parity in comp["initialization_parity"]:
        assert parity["terrain_identical"] is True
        assert parity["physical_founders_identical"] is True
    assert any(d["parameter"] == "behavior.brain_mode" for d in comp["parameter_differences"])
    # Verify physical genes & spawn coordinates match bit-for-bit at tick 0
    w_rule = SimulationEngine(rule_cfg).world
    w_neur = SimulationEngine(neural_cfg).world
    for oa, ob in zip(w_rule.organisms, w_neur.organisms):
        assert oa.x == ob.x and oa.y == ob.y
        assert np.allclose(oa.genome.as_array(), ob.genome.as_array(), atol=0.0)


def test_competition_preset_counts_passable_placement_and_strains() -> None:
    preset = get_scenario_presets()["population_competition"]
    eng = SimulationEngine(preset.config, custom_founders_mode=preset.custom_founders_mode)
    w = eng.world
    expected_total = (
        preset.config.world.initial_population
        + preset.config.world.initial_omnivores
        + preset.config.world.initial_predators
    )
    assert len(w.organisms) == expected_total
    strains = {}
    for o in w.organisms:
        assert w.env.terrain_at(o.x, o.y) != TERRAIN_WATER
        strains[o.strain_id] = strains.get(o.strain_id, 0) + 1
    assert strains["strain_a"] == 45
    assert strains["strain_b"] == 45
    assert strains["predator"] == 8


def test_moving_spatial_index_matches_bruteforce_throughout_simulation() -> None:
    cfg = SimulationConfig(
        seed=88,
        world=WorldConfig(initial_population=45, initial_omnivores=8, initial_predators=6),
    )
    eng = SimulationEngine(cfg)
    w = eng.world
    for _ in range(30):
        eng.step_once()
        # Rebuild check against brute force on current living positions
        w.org_index.rebuild(w.organisms)
        if not w.organisms:
            break
        probe = w.organisms[0]
        r = probe.phenotype.vision_radius
        got = {o.id for o, _ in w.org_index.query_radius(probe.x, probe.y, r, exclude_item=probe)}
        expected = {
            o.id
            for o in w.organisms
            if o is not probe and (o.x - probe.x) ** 2 + (o.y - probe.y) ** 2 <= r * r
        }
        assert got == expected


def test_carrying_capacity_soft_and_disease_disable_and_sandbox_api() -> None:
    app = create_app()
    with TestClient(app) as client:
        # Soft carrying capacity crowding check
        cfg_soft = SimulationConfig(
            seed=7,
            world=WorldConfig(
                initial_population=30,
                initial_omnivores=0,
                initial_predators=0,
                carrying_capacity_soft=15,
                max_population=100,
            ),
        )
        eng = SimulationEngine(cfg_soft)
        eng.step_once()
        assert eng.world.env.crowding_factor == pytest.approx(15.0 / 30.0, rel=1e-3)

        # Sandbox outbreak + live disease disable clears active infections
        sb = client.post("/api/sandbox/intervene", json={"action": "trigger_outbreak", "count": 10})
        assert sb.status_code == 200
        assert sb.json()["frame"]["sandbox_modified"] is True
        assert sb.json()["frame"]["metrics"]["infected"] > 0

        cfg_now = client.get("/api/simulation/config").json()
        cfg_now["disease"]["enabled"] = False
        upd = client.put("/api/simulation/config", json=cfg_now)
        assert upd.status_code == 200
        state_after = client.get("/api/simulation/state?include_terrain=false").json()
        assert state_after["metrics"]["infected"] == 0

        # Survival analysis & parameter sweep endpoints
        surv = client.get("/api/analytics/survival")
        assert surv.status_code == 200
        assert "curve" in surv.json()

        sweep = client.post(
            "/api/experiments/sweep",
            json={
                "param_path": "evolution.mutation_rate",
                "values": [0.05, 0.25],
                "ticks": 60,
                "seeds": [42, 101],
            },
        )
        assert sweep.status_code == 200
        assert len(sweep.json()["points"]) == 2
