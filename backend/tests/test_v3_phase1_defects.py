"""EvoWorld V3 Phase 1 regression tests for genuine V1 health normalization, max_food=0 caps, pending external energy persistence, and strict V2.1 validation."""

from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.api.server import create_app
from backend.engine.config import SimulationConfig, WorldConfig
from backend.engine.genetics import GENE_BOUNDS
from backend.engine.simulation import SimulationEngine
from backend.persistence.serializer import (
    SaveValidationError,
    export_simulation_state,
    import_simulation_state,
)


def test_v1_save_with_excess_legacy_health_normalizes_cleanly() -> None:
    rng = np.random.Generator(np.random.PCG64(99))
    cfg = SimulationConfig(
        seed=99,
        world=WorldConfig(initial_population=8, initial_omnivores=0, initial_predators=0),
    )
    eng = SimulationEngine(cfg)
    v2 = export_simulation_state(eng)

    v1_orgs = []
    v1_w_len = 14 * 10 + 10 + 10 * 6 + 6
    for o in v2["organisms"]:
        g = dict(o["genome"])
        g.pop("pattern_hue", None)
        g["body_size"] = 4.0  # phenotype.max_health = 45 + 4*10.5 = 87.0 < 100.0
        g["neural_weights"] = rng.normal(0.0, 0.4, size=v1_w_len).tolist()
        v1_orgs.append(
            {
                "id": o["id"],
                "x": o["x"],
                "y": o["y"],
                "vx": 0.0,
                "vy": 0.0,
                "energy": o["energy"],
                "health": 100.0,  # Legacy V1 fixed health cap exceeding 87.0!
                "generation": 1,
                "parent_ids": [],
                "lineage_id": o["lineage_id"],
                "age": o["age"],
                "offspring_count": 0,
                "behavior_state": "explore",
                "reproduction_cooldown": 0,
                "infected": False,
                "infection_ticks": 0,
                "kills": 0,
                "food_eaten": 0,
                "mutations_from_parent": 0,
                "explore_angle": 0.5,
                "prev_move_intensity": 0.5,
                "genome": g,
            }
        )

    legacy_cfg = v2["config"]
    legacy_cfg["behavior"]["brain_mode"] = "neural"
    legacy_cfg["neural"] = {
        "input_size": 14,
        "hidden_size": 10,
        "output_size": 6,
        "weight_init_std": 0.5,
        "neural_metabolic_cost": 0.008,
    }

    v1_save = {
        "schema_version": "1.0.0",
        "tick": 12,
        "next_org_id": v2["next_org_id"],
        "total_births": 0,
        "total_deaths": 0,
        "total_mutations": 0,
        "extinction_recorded": False,
        "death_cause_totals": v2["death_cause_totals"],
        "config": legacy_cfg,
        "rng_state": v2["rng_streams"]["behavior"],
        "environment": v2["environment"],
        "organisms": v1_orgs,
        "lineages": v2["lineages"],
        "history": [],
    }

    restored = import_simulation_state(v1_save)
    assert any("Normalized legacy health" in w for w in restored.migration_warnings)
    for org in restored.world.organisms:
        assert org.health == pytest.approx(87.0, abs=1e-6)
        assert org.health <= org.phenotype.max_health
    restored.run_ticks(15)
    assert restored.world.tick == 27


def test_max_food_zero_invariant_enforced_live_and_on_save() -> None:
    app = create_app()
    with TestClient(app) as client:
        client.post("/api/simulation/reset", json={})
        cfg = client.get("/api/simulation/config").json()
        cfg["world"]["initial_food"] = 0
        cfg["world"]["max_food"] = 0
        # Existing simulation still has plant foods -> setting max_food=0 must conflict (409)
        res = client.put("/api/simulation/config", json=cfg)
        assert res.status_code == 409
        assert any("max_food" in c for c in res.json()["detail"]["invariant_conflicts"])

        # With allow_reset=true and initial_food=0, reset yields 0 plants and exports restorable save
        ok = client.put("/api/simulation/config?allow_reset=true", json=cfg)
        assert ok.status_code == 200
        exported = client.get("/api/saves/export").json()
        assert len(exported["environment"]["foods"]) == 0
        reimp = client.post("/api/saves/import", json={"payload": exported})
        assert reimp.status_code == 200


def test_pending_external_energy_persisted_across_save_restore() -> None:
    app = create_app()
    with TestClient(app) as client:
        client.post("/api/simulation/reset", json={})
        sb = client.post("/api/sandbox/intervene", json={"action": "introduce_predators", "count": 5})
        assert sb.status_code == 200

        saved = client.get("/api/saves/export").json()
        assert saved["pending_external_energy_added"] > 100.0
        expected_added = saved["pending_external_energy_added"]

        restored = import_simulation_state(saved)
        assert restored.world._pending_external_energy_added == pytest.approx(expected_added, abs=1e-9)
        summary = restored.step_once()
        assert abs(summary.energy_ledger["energy_residual"]) < 1e-5
        assert summary.energy_ledger["external_energy_added"] == pytest.approx(expected_added, abs=1e-2)


def test_strict_v21_rejects_invalid_genome_biomass_speed_lineages_and_schema() -> None:
    cfg = SimulationConfig(seed=42, world=WorldConfig(initial_population=8, initial_omnivores=0, initial_predators=0))
    eng = SimulationEngine(cfg)
    eng.run_ticks(20)
    base = export_simulation_state(eng)

    # 1. Invalid V2.1 gene out of bounds
    bad_gene = dict(base)
    bad_gene["organisms"] = [dict(o) for o in base["organisms"]]
    bad_gene["organisms"][0] = dict(bad_gene["organisms"][0])
    bad_gene["organisms"][0]["genome"] = dict(bad_gene["organisms"][0]["genome"], movement_speed=GENE_BOUNDS["movement_speed"][1] + 50.0)
    with pytest.raises(SaveValidationError, match="movement_speed"):
        import_simulation_state(bad_gene)

    # 2. Excessive biomass
    bad_bio = dict(base)
    bad_bio["organisms"] = [dict(o) for o in base["organisms"]]
    bad_bio["organisms"][0] = dict(bad_bio["organisms"][0], biomass_energy=9999.0)
    with pytest.raises(SaveValidationError, match="biomass_energy"):
        import_simulation_state(bad_bio)

    # 3. Invalid controller speed multiplier
    bad_spd = dict(base, controller_state={"speed_multiplier": 999.0})
    with pytest.raises(SaveValidationError, match="speed_multiplier"):
        import_simulation_state(bad_spd)

    # 4. Inconsistent lineage living_count
    bad_lin = dict(base)
    bad_lin["lineages"] = [dict(l) for l in base["lineages"]]
    bad_lin["lineages"][0]["living_count"] = bad_lin["lineages"][0]["living_count"] + 5
    with pytest.raises(SaveValidationError, match="living_count"):
        import_simulation_state(bad_lin)

    # 5. Unsupported save schema version
    for ver in ("2.9.0", "3.9.0", "4.0.0", "0.5.0", "corrupt"):
        bad_ver = dict(base, schema_version=ver)
        with pytest.raises(SaveValidationError):
            import_simulation_state(bad_ver)
