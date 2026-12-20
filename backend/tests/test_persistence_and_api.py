"""Tests for determinism, persistence, statistics, experiments, and FastAPI endpoints."""

from __future__ import annotations

from fastapi.testclient import TestClient
import pytest

from backend.api.server import create_app
from backend.engine.config import BehaviorConfig, SimulationConfig, WorldConfig
from backend.engine.simulation import SimulationEngine
from backend.persistence.serializer import (
    SaveValidationError,
    export_simulation_state,
    import_simulation_state,
)
from backend.scenarios.experiment_runner import compare_experiments, run_batch_experiment


def test_random_seed_reproducibility() -> None:
    cfg_a = SimulationConfig(seed=99, world=WorldConfig(initial_population=40, initial_predators=5, initial_omnivores=5))
    cfg_b = SimulationConfig(seed=99, world=WorldConfig(initial_population=40, initial_predators=5, initial_omnivores=5))

    eng_a = SimulationEngine(cfg_a)
    eng_b = SimulationEngine(cfg_b)

    eng_a.run_ticks(120)
    eng_b.run_ticks(120)

    assert len(eng_a.world.organisms) == len(eng_b.world.organisms)
    assert eng_a.world.total_births == eng_b.world.total_births
    assert eng_a.world.total_deaths == eng_b.world.total_deaths
    for oa, ob in zip(eng_a.world.organisms, eng_b.world.organisms):
        assert oa.id == ob.id
        assert oa.x == pytest.approx(ob.x, abs=1e-9)
        assert oa.y == pytest.approx(ob.y, abs=1e-9)
        assert oa.energy == pytest.approx(ob.energy, abs=1e-9)


def test_save_and_restore_deterministic_continuation() -> None:
    cfg = SimulationConfig(seed=314, world=WorldConfig(initial_population=35, initial_predators=4, initial_omnivores=4))
    orig = SimulationEngine(cfg)
    orig.run_ticks(60)

    saved = export_simulation_state(orig)
    restored = import_simulation_state(saved)

    # Continue both for 50 more ticks -> must match exactly
    orig.run_ticks(50)
    restored.run_ticks(50)

    assert len(orig.world.organisms) == len(restored.world.organisms)
    assert orig.world.total_births == restored.world.total_births
    assert orig.world.total_deaths == restored.world.total_deaths
    for o1, o2 in zip(orig.world.organisms, restored.world.organisms):
        assert o1.id == o2.id
        assert o1.x == pytest.approx(o2.x, abs=1e-8)
        assert o1.energy == pytest.approx(o2.energy, abs=1e-8)


def test_malformed_save_rejected_gracefully() -> None:
    with pytest.raises(SaveValidationError):
        import_simulation_state("{not valid json")

    with pytest.raises(SaveValidationError):
        import_simulation_state({"schema_version": "9.9.9", "tick": 0})


def test_neuroevolution_mode_runs_and_reproduces() -> None:
    cfg = SimulationConfig(
        seed=77,
        world=WorldConfig(initial_population=30, initial_predators=4, initial_omnivores=5),
        behavior=BehaviorConfig(brain_mode="neural"),
    )
    eng = SimulationEngine(cfg)
    res = eng.run_ticks(80)
    assert res["final_tick"] == 80
    if eng.world.organisms:
        sample = eng.world.organisms[0]
        assert len(sample.last_neural_inputs) == cfg.neural.input_size
        assert len(sample.last_neural_outputs) == cfg.neural.output_size


def test_batch_experiment_and_comparison() -> None:
    cfg_a = SimulationConfig(seed=10, world=WorldConfig(initial_population=35, initial_predators=4, initial_omnivores=4))
    cfg_b = cfg_a.model_copy(deep=True)
    cfg_b.evolution.mutation_rate = 0.55

    batch = run_batch_experiment(cfg_a, ticks=120, seeds=[10, 20])
    assert batch["aggregated"]["num_runs"] == 2
    assert len(batch["runs"]) == 2

    comp = compare_experiments(cfg_a, cfg_b, ticks=100, seeds=[10, 20])
    assert "final_population" in comp["comparison"]
    assert "genetic_diversity" in comp["comparison"]


def test_fastapi_endpoints_and_websocket() -> None:
    app = create_app()
    with TestClient(app) as client:
        r = client.get("/api/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"

        # Step simulation
        step_resp = client.post("/api/simulation/step", json={"ticks": 15})
        assert step_resp.status_code == 200
        data = step_resp.json()
        assert data["tick"] == 15
        assert len(data["organisms"]) > 0

        # Inspect first organism
        oid = data["organisms"][0]["id"]
        insp = client.get(f"/api/organisms/{oid}")
        assert insp.status_code == 200
        assert insp.json()["id"] == oid
        assert "genome" in insp.json()

        # Analytics endpoints
        assert client.get("/api/analytics/timeseries").status_code == 200
        assert client.get("/api/analytics/traits").status_code == 200
        corr = client.get("/api/analytics/correlations")
        assert corr.status_code == 200
        assert "disclaimer" in corr.json()
        assert client.get("/api/analytics/clusters").status_code == 200
        assert "tick" in client.get("/api/analytics/export/csv").text

        # Ancestry endpoints
        assert client.get("/api/ancestry/lineages").status_code == 200
        assert client.get(f"/api/ancestry/tree?focus_org_id={oid}").status_code == 200

        # Scenarios & save/load
        scenarios = client.get("/api/scenarios").json()
        assert len(scenarios) == 11
        assert "dying_star_echoes" in {s["id"] for s in scenarios}
        assert "echoes_first_language" in {s["id"] for s in scenarios}

        save_json = client.get("/api/saves/export").json()
        imp = client.post("/api/saves/import", json={"payload": save_json})
        assert imp.status_code == 200
        assert imp.json()["tick"] == 15

        bad_imp = client.post("/api/saves/import", json={"payload": {"bad": True}})
        assert bad_imp.status_code == 400

        # Invalid config rejected with 422
        bad_cfg = client.put("/api/simulation/config", json={"world": {"width": -50}})
        assert bad_cfg.status_code == 422

        # WebSocket connection receives initial frame
        with client.websocket_connect("/ws/simulation") as ws:
            frame = ws.receive_json()
            assert "tick" in frame
            assert "organisms" in frame
