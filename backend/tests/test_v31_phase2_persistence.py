"""EvoWorld V3.1 Phase 2 P0 regression tests for save schema versioning, strict V3/V3.1 neural state & archive validation, genuine fixtures, and save-load-resave cycles."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

from backend.api.server import create_app
from backend.engine.config import (
    BehaviorConfig,
    EvolutionConfig,
    NeuralConfig,
    SimulationConfig,
    WorldConfig,
)
from backend.engine.simulation import SimulationEngine
from backend.persistence.serializer import (
    SAVE_SCHEMA_VERSION,
    SaveValidationError,
    export_simulation_state,
    import_simulation_state,
)

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


def _make_recurrent_memory_engine(ticks: int = 35) -> SimulationEngine:
    cfg = SimulationConfig(
        seed=88,
        world=WorldConfig(
            initial_population=24,
            initial_omnivores=4,
            initial_predators=3,
            max_population=120,
            carrying_capacity_soft=100,
        ),
        evolution=EvolutionConfig(maturity_age=20, reproduction_cooldown=25),
        behavior=BehaviorConfig(brain_mode="neural"),
        neural=NeuralConfig(
            hidden_size=10,
            architecture="recurrent",
            sensory_mode="extended",
            motor_mode="heading_turn",
            memory_size=3,
            connection_evolution=True,
            initial_connection_density=0.8,
            init_mode="behavior_informed",
        ),
    )
    eng = SimulationEngine(cfg)
    eng.run_ticks(ticks)
    return eng


def test_malformed_v3_neural_state_and_archive_strictly_rejected() -> None:
    eng = _make_recurrent_memory_engine(ticks=30)
    base = export_simulation_state(eng)

    # 1. Incorrect recurrent hidden-state dimension (must NOT silently zero-fill!)
    bad_hid_dim = copy.deepcopy(base)
    bad_hid_dim["organisms"][0]["brain_prev_hidden"] = [0.1, 0.2, 0.3]  # hidden_size is 10!
    with pytest.raises(SaveValidationError, match="brain_prev_hidden"):
        import_simulation_state(bad_hid_dim)

    # 2. Empty/missing internal neural memory when memory_size=3 (must NOT zero-fill!)
    bad_mem_missing = copy.deepcopy(base)
    bad_mem_missing["organisms"][0]["brain_internal_memory"] = []
    with pytest.raises(SaveValidationError, match="brain_internal_memory"):
        import_simulation_state(bad_mem_missing)

    bad_mem_dim = copy.deepcopy(base)
    bad_mem_dim["organisms"][0]["brain_internal_memory"] = [0.5]
    with pytest.raises(SaveValidationError, match="brain_internal_memory"):
        import_simulation_state(bad_mem_dim)

    # 3. Invalid neural IO history length
    bad_io = copy.deepcopy(base)
    bad_io["organisms"][0]["last_neural_inputs"] = [0.1, 0.2]
    with pytest.raises(SaveValidationError, match="last_neural_inputs"):
        import_simulation_state(bad_io)

    # 4. Invalid genome inside generation_archive
    bad_arch_gene = copy.deepcopy(base)
    assert len(bad_arch_gene["generation_archive"]) >= 1
    bad_arch_gene["generation_archive"][0]["genome"]["movement_speed"] = 9999.0
    with pytest.raises(SaveValidationError, match="generation_archive"):
        import_simulation_state(bad_arch_gene)

    # 5. Duplicate archive_id inside generation_archive
    if len(base["generation_archive"]) >= 2:
        bad_arch_dup = copy.deepcopy(base)
        bad_arch_dup["generation_archive"][1]["archive_id"] = bad_arch_dup["generation_archive"][0]["archive_id"]
        with pytest.raises(SaveValidationError, match="generation_archive"):
            import_simulation_state(bad_arch_dup)

    # 6. Invalid neural_mask values (not binary 0/1)
    bad_mask = copy.deepcopy(base)
    bad_mask["organisms"][0]["genome"]["neural_mask"][0] = 0.5
    with pytest.raises(SaveValidationError, match="neural_mask"):
        import_simulation_state(bad_mask)


def test_v31_schema_version_and_multi_cycle_deterministic_continuation() -> None:
    assert SAVE_SCHEMA_VERSION == "4.6.0"
    eng = _make_recurrent_memory_engine(ticks=40)
    assert eng.world.organisms

    # Save -> Load -> Step 40 -> Resave -> Load -> Step 80 vs unbroken reference
    s1 = export_simulation_state(eng)
    assert s1["schema_version"] == "4.6.0"

    r1 = import_simulation_state(s1)
    eng.run_ticks(40)
    r1.run_ticks(40)

    s2 = export_simulation_state(r1)
    r2 = import_simulation_state(s2)

    eng.run_ticks(80)
    r2.run_ticks(80)

    assert len(eng.world.organisms) == len(r2.world.organisms)
    assert eng.world.total_births == r2.world.total_births
    assert eng.world.total_deaths == r2.world.total_deaths
    for o1, o2 in zip(eng.world.organisms, r2.world.organisms):
        assert o1.id == o2.id
        assert o1.x == pytest.approx(o2.x, abs=1e-9)
        assert o1.energy == pytest.approx(o2.energy, abs=1e-9)
        assert o1.biomass_energy == pytest.approx(o2.biomass_energy, abs=1e-9)


def test_extinct_zero_food_sandbox_and_transactional_import_rollback() -> None:
    cfg = SimulationConfig(
        seed=7,
        world=WorldConfig(
            initial_population=0,
            initial_predators=0,
            initial_omnivores=0,
            initial_food=0,
            max_food=0,
            food_regeneration_rate=0.0,
        ),
    )
    eng = SimulationEngine(cfg)
    eng.run_ticks(5)
    saved_extinct = export_simulation_state(eng)
    restored_extinct = import_simulation_state(saved_extinct)
    assert len(restored_extinct.world.organisms) == 0
    assert len(restored_extinct.world.env.foods) == 0
    assert restored_extinct.world.extinction_recorded is True

    # Transactional rollback via FastAPI
    app = create_app()
    with TestClient(app) as client:
        client.post("/api/simulation/reset", json={"config": _make_recurrent_memory_engine(0).config.model_dump()})
        client.post("/api/simulation/step", json={"ticks": 10})
        valid = client.get("/api/saves/export").json()

        corrupt = copy.deepcopy(valid)
        corrupt["organisms"][0]["brain_internal_memory"] = [1.0, 2.0, 3.0, 4.0, 5.0]  # mismatch memory_size=3
        res_bad = client.post("/api/saves/import", json={"payload": corrupt})
        assert res_bad.status_code == 400

        # Active simulation remains uncorrupted and steps cleanly
        step_res = client.post("/api/simulation/step", json={"ticks": 2})
        assert step_res.status_code == 200
        assert step_res.json()["tick"] == 12


def test_genuine_static_historical_save_fixtures_migrate_cleanly() -> None:
    for fname, expected_mode in (
        ("v1_rule_save.json", "rule_based"),
        ("v1_neural_save.json", "neural"),
        ("v2_1_save.json", "rule_based"),
        ("v3_0_recurrent_save.json", "neural"),
        ("v3_1_2_neural_save.json", "neural"),
        ("v3_1_3_neural_save.json", "neural"),
    ):
        fpath = FIXTURES_DIR / fname
        assert fpath.exists(), f"Missing fixture {fpath}"
        payload = json.loads(fpath.read_text(encoding="utf-8"))
        restored = import_simulation_state(payload)
        assert restored.config.behavior.brain_mode == expected_mode
        assert len(restored.migration_warnings) >= 1
        before_tick = restored.world.tick
        restored.run_ticks(15)
        assert restored.world.tick == before_tick + 15
