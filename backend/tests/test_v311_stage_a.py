"""TDD regression tests for EvoWorld V3.1.1 Stage A (remaining Phase 1 & Phase 2 defects)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import copy
import json
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from backend.api.server import create_app
from backend.engine.config import BehaviorConfig, NeuralConfig, SimulationConfig, WorldConfig
from backend.engine.genetics import Genome
from backend.engine.simulation import SimulationEngine
from backend.persistence.replay import ReplayBoundaryError
from backend.persistence.serializer import (
    SaveValidationError,
    export_simulation_state,
    import_simulation_state,
)

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


def _neural_cfg(seed: int = 42, pop: int = 12) -> SimulationConfig:
    return SimulationConfig(
        seed=seed,
        world=WorldConfig(initial_population=pop, initial_omnivores=2, initial_predators=2),
        behavior=BehaviorConfig(brain_mode="neural"),
        neural=NeuralConfig(
            architecture="recurrent",
            sensory_mode="extended",
            memory_size=2,
            connection_evolution=True,
            init_mode="behavior_informed",
        ),
    )


def test_a1_strict_runtime_state_and_memory_validation() -> None:
    """Reject bad memory_food coordinates/strength, negative stats/counters, bad trails, and bad alive/dead metadata without altering active sim."""
    client = TestClient(create_app())
    try:
        res = client.post(
            "/api/simulation/reset",
            json={"config": _neural_cfg(seed=71, pop=14).model_dump()},
        )
        assert res.status_code == 200
        client.post("/api/simulation/step", json={"ticks": 8})

        valid_save = client.get("/api/saves/export").json()
        baseline_state = client.get("/api/simulation/state").json()
        first_org_id = valid_save["organisms"][0]["id"]
        assert client.get(f"/api/organisms/{first_org_id}").status_code == 200

        def _expect_reject(mutator_fn) -> None:
            bad = copy.deepcopy(valid_save)
            mutator_fn(bad)
            r = client.post("/api/saves/import", json={"payload": bad})
            assert r.status_code == 400
            # Active simulation must stay completely intact and inspectable
            assert client.get("/api/simulation/state").json()["tick"] == baseline_state["tick"]
            assert client.get(f"/api/organisms/{first_org_id}").status_code == 200

        # Confirmed reproduction: bad memory_food_x type
        def _bad_mem_type(s):
            s["organisms"][0]["memory_food_x"] = "bad"
            s["organisms"][0]["memory_food_y"] = 5.0
            s["organisms"][0]["memory_food_strength"] = 1.0

        _expect_reject(_bad_mem_type)
        # Unpaired memory coordinates
        _expect_reject(lambda s: s["organisms"][0].update({"memory_food_x": 10.0, "memory_food_y": None, "memory_food_strength": 0.4}))
        # Out-of-bounds memory coordinates & invalid memory strength
        _expect_reject(lambda s: s["organisms"][0].update({"memory_food_x": -2.0, "memory_food_y": 5.0, "memory_food_strength": 0.5}))
        _expect_reject(lambda s: s["organisms"][0].update({"memory_food_x": 10.0, "memory_food_y": 10.0, "memory_food_strength": 1.5}))
        _expect_reject(lambda s: s["organisms"][0].update({"memory_food_x": None, "memory_food_y": None, "memory_food_strength": 0.5}))
        # Negative accumulated stats and invalid counters/bools
        _expect_reject(lambda s: s["organisms"][0].update({"energy_gained_total": -1.0}))
        _expect_reject(lambda s: s["organisms"][0].update({"energy_spent_total": -0.1}))
        _expect_reject(lambda s: s["organisms"][0].update({"distance_traveled": -5.0}))
        _expect_reject(lambda s: s["organisms"][0].update({"kills": -1}))
        _expect_reject(lambda s: s["organisms"][0].update({"food_eaten": True}))
        _expect_reject(lambda s: s["organisms"][0].update({"prev_move_intensity": 2.5}))
        # Bad trail coordinates & inconsistent alive/death metadata
        _expect_reject(lambda s: s["organisms"][0].update({"trail": [[-10.0, 5.0]]}))
        _expect_reject(lambda s: s["organisms"][0].update({"alive": False}))
        _expect_reject(lambda s: s["organisms"][0].update({"cause_of_death": "starvation"}))
        _expect_reject(lambda s: s["organisms"][0].update({"behavior_state": "invalid_state_xyz"}))
        # Bad death_cause_totals & last_neural_inputs
        _expect_reject(lambda s: s["death_cause_totals"].update({"starvation": -3}))
        _expect_reject(lambda s: s["organisms"][0].update({"last_neural_inputs": ["nan_str"] * 24}))
    finally:
        client.post("/api/simulation/reset", json={"config": SimulationConfig().model_dump()})


def test_a2_mandatory_rng_streams_and_canonical_equality() -> None:
    """Current 3.1 saves require all rng_streams (reject rng_state-only); V1 migration warns; full state parity holds."""
    eng = SimulationEngine(_neural_cfg(seed=91, pop=12))
    eng.run_ticks(15)
    saved = export_simulation_state(eng)

    # Current version without rng_streams (even with legacy rng_state) MUST be rejected
    no_streams = copy.deepcopy(saved)
    no_streams["rng_state"] = copy.deepcopy(saved["rng_streams"]["behavior"])
    del no_streams["rng_streams"]
    with pytest.raises(SaveValidationError):
        import_simulation_state(no_streams)

    # Missing single RNG stream MUST be rejected
    missing_env = copy.deepcopy(saved)
    del missing_env["rng_streams"]["environment"]
    with pytest.raises(SaveValidationError):
        import_simulation_state(missing_env)

    # Full canonical equality after save -> restore -> 30 ticks
    restored = import_simulation_state(saved)
    eng.run_ticks(30)
    restored.run_ticks(30)
    assert export_simulation_state(eng) == export_simulation_state(restored)

    # Legacy V1 still allows single rng_state with explicit migration warning
    v1_data = json.loads((FIXTURES_DIR / "v1_rule_save.json").read_text(encoding="utf-8"))
    v1_restored = import_simulation_state(v1_data)
    assert any("rng" in w.lower() for w in v1_restored.migration_warnings)


def test_a3_no_fabricated_generation_archives_and_strict_archive_metadata() -> None:
    """Missing legacy archives become [] with warning (never temporary world founders); empty archive preserved; invalid archive metadata rejected."""
    v1_data = json.loads((FIXTURES_DIR / "v1_rule_save.json").read_text(encoding="utf-8"))
    assert "generation_archive" not in v1_data
    v1_restored = import_simulation_state(v1_data)
    assert v1_restored.world.generation_archive == []
    assert any("archive" in w.lower() for w in v1_restored.migration_warnings)

    # Explicit empty generation_archive in current 3.1.0 save must stay []
    eng = SimulationEngine(_neural_cfg(seed=55, pop=10))
    eng.run_ticks(5)
    saved = export_simulation_state(eng)
    assert len(saved["generation_archive"]) > 0
    empty_arch_save = copy.deepcopy(saved)
    empty_arch_save["generation_archive"] = []
    restored_empty = import_simulation_state(empty_arch_save)
    assert restored_empty.world.generation_archive == []

    # Missing generation_archive key completely in current 3.1.0 save must fail
    missing_key = copy.deepcopy(saved)
    del missing_key["generation_archive"]
    with pytest.raises(SaveValidationError):
        import_simulation_state(missing_key)

    # Incomplete / missing brain_config in current 3.1.0 archive must fail
    missing_bcfg = copy.deepcopy(saved)
    del missing_bcfg["generation_archive"][0]["brain_config"]
    with pytest.raises(SaveValidationError):
        import_simulation_state(missing_bcfg)

    partial_bcfg = copy.deepcopy(saved)
    del partial_bcfg["generation_archive"][0]["brain_config"]["memory_size"]
    with pytest.raises(SaveValidationError):
        import_simulation_state(partial_bcfg)

    # Role mismatch with archived genome must fail
    wrong_role = copy.deepcopy(saved)
    actual_role = wrong_role["generation_archive"][0]["role"]
    wrong_role["generation_archive"][0]["role"] = "carnivore" if actual_role != "carnivore" else "herbivore"
    with pytest.raises(SaveValidationError):
        import_simulation_state(wrong_role)


def test_a4_accurate_replay_coverage_gaps_and_journal_pruning() -> None:
    """Empty 5,000-tick run exposes exact reconstructable intervals, detects checkpoint gaps, and prunes unreachable journals losslessly."""
    empty_cfg = SimulationConfig(
        seed=42,
        world=WorldConfig(initial_population=0, initial_omnivores=0, initial_predators=0, initial_food=0, max_food=10),
    )
    eng = SimulationEngine(empty_cfg, auto_checkpoints=True, checkpoint_interval=100)

    # Advance 5,000 ticks with external journaled events across intervals & evicted gap
    for _ in range(500):
        eng.step_once()
    eng.apply_external_action("speed", {"speed_multiplier": 2.0})
    for _ in range(450):  # tick 950 -> inside eventual [801, 1199] gap
        eng.step_once()
    eng.apply_external_action("sandbox", {"action": "set_temperature", "temperature": 26.5})
    for _ in range(550):  # tick 1500
        eng.step_once()
    eng.apply_external_action("sandbox", {"action": "set_temperature", "temperature": 22.0})
    for _ in range(3500):  # reach 5000
        eng.step_once()

    assert eng.world.tick == 5000
    summary = eng.replay.timeline_summary()
    assert summary["earliest_tick"] == 0
    assert summary["latest_tick"] == 5000
    assert summary["continuous_from_tick"] == 1200
    assert summary["reconstructable_intervals"] == [[0, 800], [1200, 5000]]
    assert summary["gaps"] == [[801, 1199]]
    assert summary["history_coverage_complete"] is False

    # Tick 500 is reconstructable and replays the journaled speed change cleanly
    r500 = eng.replay.replay_to_tick(500)
    assert r500["target_tick"] == 500

    # Tick 900 lies inside documented gap [801, 1199]
    with pytest.raises(ReplayBoundaryError) as exc_info:
        eng.replay.replay_to_tick(900)
    assert exc_info.value.detail["code"] == "checkpoint_gap"
    assert exc_info.value.detail["gaps"] == [[801, 1199]]

    # Tick 5000 reconstructs identically to live engine state
    r5000 = eng.replay.replay_to_tick(5000)
    assert r5000["frame"]["tick"] == 5000
    assert round(r5000["frame"]["environment"]["ambient_temperature"], 2) == round(eng.world.env.ambient_temperature, 2)

    # Unreachable journal entry at tick 950 must have been pruned without touching 500 or 1500
    kept_ticks = {ev.tick for ev in eng.replay.active_branch.journal}
    assert 950 not in kept_ticks
    assert 500 in kept_ticks
    assert 1500 in kept_ticks


def test_a5_timeline_meta_validation_forecast_lock_and_concurrent_mutations() -> None:
    """Validate timeline_meta strictly, clarify snapshot semantics, isolate forecast snapshots, and stress concurrent mutations."""
    eng = SimulationEngine(_neural_cfg(seed=33, pop=12), auto_checkpoints=True, checkpoint_interval=10)
    eng.run_ticks(12)
    eng.apply_external_action("sandbox", {"action": "spawn_food", "count": 4})
    eng.run_ticks(4)
    eng.replay.restore_engine_at_checkpoint(10)
    eng.run_ticks(6)
    saved = export_simulation_state(eng)

    assert saved["timeline_meta"] is not None
    assert saved["timeline_meta"]["save_kind"] == "world_snapshot"
    assert saved["timeline_meta"]["includes_full_branch_history"] is False

    # Garbage keys in timeline_meta MUST fail validation
    bad_meta = copy.deepcopy(saved)
    bad_meta["timeline_meta"]["unexpected_field"] = 999
    with pytest.raises(SaveValidationError):
        import_simulation_state(bad_meta)

    bad_fork = copy.deepcopy(saved)
    bad_fork["timeline_meta"]["fork_tick"] = saved["tick"] + 50
    with pytest.raises(SaveValidationError):
        import_simulation_state(bad_fork)

    # Snapshot with parent branch notes on import that previous branch journals are not preserved
    restored = import_simulation_state(saved)
    assert any("snapshot" in w.lower() for w in restored.migration_warnings)

    # Concurrent mutations + reads against API must never throw HTTP 500 or lock errors
    app = create_app()
    with TestClient(app) as client:
        try:
            client.post("/api/simulation/reset", json={"config": _neural_cfg(seed=44, pop=12).model_dump()})
            client.post("/api/simulation/step", json={"ticks": 120})
            export_snapshot = client.get("/api/saves/export").json()

            errors: list[str] = []

            def _worker(idx: int) -> None:
                try:
                    mode = idx % 6
                    if mode == 0:
                        r = client.post("/api/simulation/step", json={"ticks": 2})
                        if r.status_code not in (200, 409):
                            errors.append(f"step:{r.status_code}:{r.text}")
                    elif mode == 1:
                        r = client.post("/api/replay/inspect", json={"target_tick": 0})
                        if r.status_code not in (200, 400, 404):
                            errors.append(f"inspect:{r.status_code}:{r.text}")
                    elif mode == 2:
                        r = client.post("/api/replay/forecast", json={"checkpoint_tick": 0, "forward_ticks": 10})
                        if r.status_code not in (200, 404):
                            errors.append(f"forecast:{r.status_code}:{r.text}")
                    elif mode == 3:
                        r = client.post("/api/sandbox/intervene", json={"action": "spawn_food", "count": 2})
                        if r.status_code != 200:
                            errors.append(f"sandbox:{r.status_code}:{r.text}")
                    elif mode == 4:
                        r = client.post("/api/replay/restore", json={"checkpoint_tick": 0})
                        if r.status_code not in (200, 400, 404):
                            errors.append(f"restore:{r.status_code}:{r.text}")
                    else:
                        if idx % 12 == 5:
                            r = client.post("/api/saves/import", json={"payload": export_snapshot})
                            if r.status_code != 200:
                                errors.append(f"import:{r.status_code}:{r.text}")
                        else:
                            r = client.post("/api/simulation/reset", json={"config": _neural_cfg(seed=44, pop=12).model_dump()})
                            if r.status_code != 200:
                                errors.append(f"reset:{r.status_code}:{r.text}")
                except Exception as exc:
                    errors.append(f"exc:{exc}")

            with ThreadPoolExecutor(max_workers=6) as pool:
                list(pool.map(_worker, range(24)))

            assert not errors, f"Concurrent mutation errors: {errors}"
        finally:
            client.post("/api/simulation/reset", json={"config": SimulationConfig().model_dump()})
