"""V2.1 targeted regression tests for energy conservation, V1 migration, transactional saves, invariants, spatial index, and cancellation."""

from __future__ import annotations

import threading
import time
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.api.server import create_app
from backend.engine.behavior import PerceptionSnapshot, capture_perceptions, compute_intentions
from backend.engine.config import (
    BehaviorConfig,
    DiseaseConfig,
    EvolutionConfig,
    NeuralConfig,
    SimulationConfig,
    WorldConfig,
)
from backend.engine.genetics import create_founder_genome
from backend.engine.reproduction import attempt_reproduction
from backend.engine.simulation import SimulationEngine
from backend.persistence.serializer import (
    SaveValidationError,
    export_simulation_state,
    import_simulation_state,
)
from backend.scenarios.experiment_runner import (
    ExperimentJobManager,
    compare_experiments,
    run_batch_experiment,
)


def test_reproduction_energy_conservation_and_residual() -> None:
    for mode in ("asexual", "sexual"):
        cfg = SimulationConfig(
            seed=42,
            world=WorldConfig(
                initial_population=40,
                initial_omnivores=6,
                initial_predators=4,
                max_population=200,
                carrying_capacity_soft=150,
            ),
            evolution=EvolutionConfig(reproduction_mode=mode, maturity_age=15),
        )
        eng = SimulationEngine(cfg)
        # Step 120 ticks and verify exact energy conservation residual on EVERY single tick
        max_abs_res = 0.0
        for _ in range(120):
            s = eng.step_once()
            res = abs(s.energy_ledger["energy_residual"])
            max_abs_res = max(max_abs_res, res)
            assert res < 1e-5, f"Mode={mode} tick={s.tick} residual={res} ledger={s.energy_ledger}"
        assert eng.world.total_births > 0
        assert max_abs_res < 1e-5

    # Direct single-birth conservation check
    cfg1 = SimulationConfig(
        seed=7,
        world=WorldConfig(initial_population=2, initial_omnivores=0, initial_predators=0),
        evolution=EvolutionConfig(maturity_age=10, reproduction_overhead_cost=6.0),
    )
    eng1 = SimulationEngine(cfg1)
    p = eng1.world.organisms[0]
    p.age = 50
    p.energy = p.phenotype.max_energy
    s0, b0, f0 = eng1.world._raw_energy_totals()
    child, _, diss = attempt_reproduction(
        p,
        eng1.world.org_index,
        eng1.world.env,
        cfg1,
        next_id=10,
        current_population=2,
        mutation_rng=eng1.world.streams.mutation,
        behavior_rng=eng1.world.streams.behavior,
    )
    assert child is not None
    eng1.world.organisms.append(child)
    s1, b1, f1 = eng1.world._raw_energy_totals()
    delta = (s1 + b1 + f1) - (s0 + b0 + f0)
    assert delta == pytest.approx(-diss, abs=1e-9)


def test_genuine_v1_rule_and_neural_save_migration() -> None:
    rng = np.random.Generator(np.random.PCG64(42))
    # Build a genuine V1 save envelope (no V2 fields: no biomass_energy, pattern_hue, strain_id, rng_streams, dead_records; 14-10-6 neural net)
    cfg_v2_base = SimulationConfig(
        seed=42,
        world=WorldConfig(initial_population=10, initial_omnivores=0, initial_predators=0),
    )
    eng_temp = SimulationEngine(cfg_v2_base)
    v2_template = export_simulation_state(eng_temp)

    legacy_cfg = v2_template["config"]
    legacy_cfg["behavior"]["brain_mode"] = "neural"
    legacy_cfg["neural"] = {
        "input_size": 14,
        "hidden_size": 10,
        "output_size": 6,
        "weight_init_std": 0.5,
        "neural_metabolic_cost": 0.015,
    }
    del legacy_cfg["analytics"]["trail_length"]
    del legacy_cfg["behavior"]["enable_food_memory"]

    v1_orgs = []
    v1_weight_len = 14 * 10 + 10 + 10 * 6 + 6  # 216
    for o in v2_template["organisms"]:
        legacy_o = {
            "id": o["id"],
            "x": o["x"],
            "y": o["y"],
            "vx": o["vx"],
            "vy": o["vy"],
            "energy": o["energy"],
            "health": o["health"],
            "generation": o["generation"],
            "parent_ids": o["parent_ids"],
            "lineage_id": o["lineage_id"],
            "age": o["age"],
            "offspring_count": o["offspring_count"],
            "behavior_state": o["behavior_state"],
            "reproduction_cooldown": o["reproduction_cooldown"],
            "infected": o["infected"],
            "infection_ticks": o["infection_ticks"],
            "kills": o["kills"],
            "food_eaten": o["food_eaten"],
            "mutations_from_parent": o["mutations_from_parent"],
            "explore_angle": o["explore_angle"],
            "prev_move_intensity": o["prev_move_intensity"],
            "genome": {
                k: v
                for k, v in o["genome"].items()
                if k not in ("pattern_hue",)
            },
        }
        legacy_o["genome"]["neural_weights"] = rng.normal(0, 0.5, size=v1_weight_len).tolist()
        v1_orgs.append(legacy_o)

    v1_save = {
        "schema_version": "1.0.0",
        "tick": 25,
        "next_org_id": v2_template["next_org_id"],
        "total_births": 0,
        "total_deaths": 0,
        "total_mutations": 0,
        "extinction_recorded": False,
        "death_cause_totals": v2_template["death_cause_totals"],
        "config": legacy_cfg,
        "rng_state": v2_template["rng_streams"]["behavior"],
        "environment": {
            k: v
            for k, v in v2_template["environment"].items()
            if k not in ("crowding_factor",)
        },
        "organisms": v1_orgs,
        "lineages": [
            {k: v for k, v in l.items() if k != "strain_id"}
            for l in v2_template["lineages"]
        ],
        "history": [],
    }

    migrated = import_simulation_state(v1_save)
    assert len(migrated.migration_warnings) >= 2
    assert migrated.config.neural.input_size == 18
    assert migrated.config.neural.hidden_size == 10
    assert migrated.world.organisms[0].brain is not None
    # New V2 input weights mapped cleanly and simulation runs without errors
    migrated.run_ticks(20)
    assert migrated.world.tick == 45


def test_corrupted_saves_rejected_transactionally() -> None:
    app = create_app()
    with TestClient(app) as client:
        client.post("/api/simulation/reset", json={})
        client.post("/api/simulation/step", json={"ticks": 5})
        baseline = client.get("/api/saves/export").json()
        base_tick = baseline["tick"]

        # 1. tile_size = 0 must be rejected with HTTP 400 (NOT 200 -> 500 on next tick)
        bad_tile = dict(baseline)
        bad_tile["environment"] = dict(baseline["environment"], tile_size=0.0)
        r1 = client.post("/api/saves/import", json={"payload": bad_tile})
        assert r1.status_code == 400
        assert "tile_size" in r1.json()["detail"]

        # 2. Invalid terrain code must be rejected
        bad_terrain = dict(baseline)
        env_t = dict(baseline["environment"])
        env_t["terrain"] = [[99 if (r == 0 and c == 0) else v for c, v in enumerate(row)] for r, row in enumerate(env_t["terrain"])]
        bad_terrain["environment"] = env_t
        r2 = client.post("/api/saves/import", json={"payload": bad_terrain})
        assert r2.status_code == 400

        # Active simulation must remain completely uncorrupted and step cleanly!
        step_after = client.post("/api/simulation/step", json={"ticks": 3})
        assert step_after.status_code == 200
        assert step_after.json()["tick"] == base_tick + 3


def test_live_config_invariants_and_dead_record_pruning() -> None:
    app = create_app()
    with TestClient(app) as client:
        reset_res = client.post(
            "/api/simulation/reset",
            json={
                "config": SimulationConfig(
                    seed=15,
                    world=WorldConfig(
                        initial_population=10,
                        initial_omnivores=0,
                        initial_predators=0,
                        max_population=100,
                        carrying_capacity_soft=80,
                    ),
                ).model_dump()
            },
        )
        assert reset_res.status_code == 200
        # Grow living population above initial_population (to 20) via sandbox spawn
        sb = client.post("/api/sandbox/intervene", json={"action": "spawn_organism", "count": 10})
        assert sb.status_code == 200
        assert len(sb.json()["frame"]["organisms"]) == 20

        # Lowering max_population to 10 (valid vs initial_population=10, invalid vs 20 living) -> 409 Conflict
        cfg = client.get("/api/simulation/config").json()
        cfg["world"]["max_population"] = 10
        cfg["world"]["carrying_capacity_soft"] = 10
        bad_upd = client.put("/api/simulation/config", json=cfg)
        assert bad_upd.status_code == 409
        assert any("max_population" in c for c in bad_upd.json()["detail"]["invariant_conflicts"])

        # Shrinking max_dead_records must prune evicted deceased IDs from org_by_id
        from backend.api.server import state

        eng = state.engine
        eng.run_ticks(200)
        if len(eng.world.dead_records) > 5:
            evicted_id = eng.world.dead_records[0].id
            cfg2 = client.get("/api/simulation/config").json()
            cfg2["analytics"]["max_dead_records"] = 50
            # Direct resize test
            eng.world.resize_dead_records(2)
            assert len(eng.world.dead_records) <= 2
            assert evicted_id not in eng.world.org_by_id


def test_engine_spatial_index_consistent_after_births_and_sandbox() -> None:
    cfg = SimulationConfig(
        seed=42,
        world=WorldConfig(initial_population=60, initial_omnivores=10, initial_predators=8),
        evolution=EvolutionConfig(maturity_age=40),
    )
    eng = SimulationEngine(cfg)
    w = eng.world
    eng.run_ticks(130)
    assert w.total_births > 0

    # Inspect engine-maintained org_index WITHOUT calling rebuild()!
    indexed_ids = {
        o.id
        for bucket in w.org_index._cells.values()
        for o in bucket
    }
    living_ids = {o.id for o in w.organisms}
    assert indexed_ids == living_ids

    # Verify PerceptionSnapshot holds strictly immutable scalar fields (no Organism refs)
    perceptions = capture_perceptions(w.organisms, w.org_index, w.env)
    sample_p = next(iter(perceptions.values()))
    assert isinstance(sample_p, PerceptionSnapshot)
    with pytest.raises(AttributeError):
        sample_p.food_x = 0.0  # type: ignore[misc]


def test_cooperative_mid_run_cancellation_and_ci_guard() -> None:
    # 1. Single-seed run must return ci95=None (never fabricate CI from n=1)
    cfg = SimulationConfig(
        seed=42,
        world=WorldConfig(initial_population=20, initial_omnivores=0, initial_predators=0),
    )
    single = run_batch_experiment(cfg, ticks=30, seeds=[42])
    assert single["aggregated"]["final_population"]["ci95"] is None

    # 2. Extended initialization parity check on A/B comparison
    cfg_b = cfg.model_copy(deep=True)
    cfg_b.behavior.brain_mode = "neural"
    comp = compare_experiments(cfg, cfg_b, ticks=40, seeds=[42, 101])
    for p in comp["initialization_parity"]:
        assert all(
            p[k] is True
            for k in (
                "terrain_identical",
                "fertility_identical",
                "temperature_map_identical",
                "food_identical",
                "lifecycle_identical",
                "physical_founders_identical",
            )
        )
    assert len(comp["paired_per_seed"]) == 2

    # 3. Cooperative mid-run cancellation aborts a 10,000-tick job rapidly
    jm = ExperimentJobManager(max_workers=1)
    try:
        big_cfg = SimulationConfig(
            seed=42,
            world=WorldConfig(initial_population=80, initial_omnivores=10, initial_predators=10),
        )
        job_id = jm.submit(
            "batch",
            "Cancel Test",
            lambda cb, ev: run_batch_experiment(
                big_cfg, ticks=10000, seeds=[42], progress_cb=cb, cancel_event=ev
            ),
        )
        time.sleep(0.25)
        assert jm.cancel(job_id) is True
        t_wait = time.perf_counter()
        while time.perf_counter() - t_wait < 5.0:
            st = jm.get_status(job_id)
            if st and st["status"] in ("cancelled", "completed", "failed"):
                break
            time.sleep(0.05)
        st = jm.get_status(job_id)
        assert st is not None
        assert st["status"] == "cancelled"
        assert st["result"] is None
    finally:
        jm.shutdown()
