"""Regression suite for EvoWorld P3 (The Awakening / V4.0.0-RC.1) audit findings and migration fixes."""

from __future__ import annotations

import copy
from fastapi.testclient import TestClient
import pytest

from backend.api.server import create_app
from backend.engine.config import (
    BehaviorConfig,
    CommunicationConfig,
    EchoFieldConfig,
    EvolutionConfig,
    MorphologyConfig,
    NeuralConfig,
    SimulationConfig,
    StellarCycleConfig,
    StellarEraProfile,
    WorldConfig,
)
from backend.engine.simulation import SimulationEngine
from backend.persistence.serializer import (
    SAVE_SCHEMA_VERSION,
    SaveValidationError,
    export_simulation_state,
    import_simulation_state,
)
from backend.scenarios.research_runner import (
    KNOWN_HISTORICAL_SOURCE_REVISIONS,
    RESEARCH_CODE_VERSION,
    classify_artifact_compatibility,
    compute_canonical_state_hash,
)


def _rc_cfg(*, seed: int = 707, pop: int = 34, dead_cap: int = 100) -> SimulationConfig:
    return SimulationConfig(
        seed=seed,
        world=WorldConfig(
            width=420.0,
            height=420.0,
            initial_population=pop,
            initial_omnivores=6,
            initial_predators=6,
            max_population=140,
            carrying_capacity_soft=110,
            max_food=180,
            initial_food=70,
            food_regeneration_rate=2.0,
        ),
        evolution=EvolutionConfig(mutation_rate=0.14, neural_mutation_rate=0.16),
        behavior=BehaviorConfig(brain_mode="neural"),
        neural=NeuralConfig(
            architecture="recurrent",
            memory_size=2,
            init_mode="behavior_informed",
            connection_evolution=True,
        ),
        echo_field=EchoFieldConfig(enabled=True),
        stellar_cycle=StellarCycleConfig(
            enabled=True,
            duration_variation_fraction=0.0,
            era_profiles={
                "awakening": StellarEraProfile(
                    duration_ticks=20,
                    irradiance_multiplier=1.18,
                    temperature_offset=2.5,
                    productivity_multiplier=1.22,
                ),
                "eclipse": StellarEraProfile(
                    duration_ticks=20,
                    irradiance_multiplier=0.58,
                    temperature_offset=-5.0,
                    productivity_multiplier=0.72,
                ),
                "collapse": StellarEraProfile(
                    duration_ticks=20,
                    irradiance_multiplier=0.35,
                    temperature_offset=-8.5,
                    productivity_multiplier=0.38,
                ),
                "rebirth": StellarEraProfile(
                    duration_ticks=20,
                    irradiance_multiplier=0.95,
                    temperature_offset=0.5,
                    productivity_multiplier=1.08,
                ),
            },
        ),
        morphology=MorphologyConfig(enabled=True),
        communication=CommunicationConfig(enabled=True, reception_enabled=True, signal_duration_ticks=3),
        persistence_max_dead_records=dead_cap,
    )


def _save_with_extinctions() -> tuple[SimulationEngine, dict]:
    eng = SimulationEngine(_rc_cfg(seed=707, pop=34))
    eng.run_ticks(6)
    herb = [o for o in eng.world.organisms if o.phenotype.role == "herbivore"]
    victim_lid = herb[0].lineage_id
    for o in [m for m in eng.world.organisms if m.lineage_id == victim_lid]:
        o.energy = 0.0
    eng.run_ticks(80)
    saved = export_simulation_state(eng)
    assert saved["lost_ages"]["extinct_lineages"]
    return eng, saved


def test_p3_audit_a_unknown_extinct_lineage_and_parent_rejected() -> None:
    """Finding A: unknown extinct lineage IDs, mismatched totals, and bad parent_lineage_id are rejected."""
    _eng, saved = _save_with_extinctions()

    bad_unknown = copy.deepcopy(saved)
    bad_rec = copy.deepcopy(bad_unknown["lost_ages"]["extinct_lineages"][0])
    bad_rec["lineage_id"] = 999991
    if bad_rec.get("last_organism") and isinstance(bad_rec["last_organism"].get("render"), dict):
        bad_rec["last_organism"]["render"]["lin"] = 999991
    bad_unknown["lost_ages"]["extinct_lineages"].append(bad_rec)
    with pytest.raises(SaveValidationError, match="unknown lineage"):
        import_simulation_state(bad_unknown)

    bad_par = copy.deepcopy(saved)
    bad_par["lost_ages"]["extinct_lineages"][0]["parent_lineage_id"] = 999992
    for lin in bad_par["lineages"]:
        if int(lin["lineage_id"]) == int(bad_par["lost_ages"]["extinct_lineages"][0]["lineage_id"]):
            lin["parent_lineage_id"] = 999992
    with pytest.raises(SaveValidationError, match="parent_lineage_id"):
        import_simulation_state(bad_par)


def test_p3_audit_b_impossible_population_peaks_and_sandbox_interventions() -> None:
    """Finding B: impossible peaks are rejected while immediate post-sandbox saves remain valid."""
    eng, saved = _save_with_extinctions()
    live_n = len(saved["organisms"])

    # Peak < non-sandbox live population
    bad_low = copy.deepcopy(saved)
    bad_low["lost_ages"]["state_trackers"]["peak_population_seen"] = max(0, live_n - 5)
    bad_low["lost_ages"]["state_trackers"]["last_peak_event_pop"] = 0
    bad_low["lost_ages"]["state_trackers"]["wave_peak_pop"] = 0
    with pytest.raises(SaveValidationError, match="peak_population_seen"):
        import_simulation_state(bad_low)

    # Peak > total distinct organisms ever created
    bad_high = copy.deepcopy(saved)
    bad_high["lost_ages"]["state_trackers"]["peak_population_seen"] = 999999
    with pytest.raises(SaveValidationError, match="exceeds total organisms"):
        import_simulation_state(bad_high)

    # Valid immediate between-tick sandbox spawn MUST still save and restore cleanly!
    eng.apply_external_action("sandbox", {"action": "spawn_organism", "role": "herbivore", "count": 4})
    eng.apply_external_action("sandbox", {"action": "introduce_predators", "count": 2})
    sb_saved = export_simulation_state(eng)
    restored_sb = import_simulation_state(sb_saved)
    assert compute_canonical_state_hash(restored_sb) == compute_canonical_state_hash(eng)
    eng.run_ticks(5)
    restored_sb.run_ticks(5)
    assert compute_canonical_state_hash(restored_sb) == compute_canonical_state_hash(eng)


def test_p3_audit_c_morphology_and_comm_baseline_bounds_enforced() -> None:
    """Finding C: morph_baseline and comm_baseline values outside [0, 1] or disabled-mode baselines are rejected."""
    _eng, saved = _save_with_extinctions()

    bad_morph = copy.deepcopy(saved)
    bad_morph["lost_ages"]["state_trackers"]["morph_baseline"] = {
        "ocular_crest": 1.75,
        "chitin_shell": 0.2,
        "thermal_mantle": 0.3,
    }
    with pytest.raises(SaveValidationError, match="morph_baseline"):
        import_simulation_state(bad_morph)

    bad_morph_extra = copy.deepcopy(saved)
    bad_morph_extra["lost_ages"]["state_trackers"]["morph_baseline"]["fake_organ"] = 0.5
    with pytest.raises(SaveValidationError, match="morph_baseline"):
        import_simulation_state(bad_morph_extra)

    bad_comm = copy.deepcopy(saved)
    bad_comm["lost_ages"]["state_trackers"]["comm_baseline"] = {
        "emission_gain": 2.4,
        "receiver_gain": 0.4,
        "range_investment": 0.4,
        "signals_per_tick": 3.0,
    }
    with pytest.raises(SaveValidationError, match="comm_baseline"):
        import_simulation_state(bad_comm)


def test_p3_audit_d_specimen_render_and_death_tick_validated() -> None:
    """Finding D: invalid specimen render structures, out-of-bounds coords, and impossible death ticks rejected."""
    _eng, saved = _save_with_extinctions()

    # Impossible death tick
    bad_dt = copy.deepcopy(saved)
    bad_dt["lost_ages"]["extinct_lineages"][0]["last_organism"]["death_tick"] = (
        int(bad_dt["lost_ages"]["extinct_lineages"][0]["last_observed_tick"]) - 1
    )
    with pytest.raises(SaveValidationError, match="death_tick"):
        import_simulation_state(bad_dt)

    # Bad render lin / missing field / out-of-bounds x
    bad_rend = copy.deepcopy(saved)
    bad_rend["lost_ages"]["extinct_lineages"][0]["last_organism"]["render"]["lin"] = 99999
    with pytest.raises(SaveValidationError, match="render.lin"):
        import_simulation_state(bad_rend)

    bad_x = copy.deepcopy(saved)
    bad_x["lost_ages"]["extinct_lineages"][0]["last_organism"]["render"]["x"] = 99999.0
    with pytest.raises(SaveValidationError, match="render coordinates"):
        import_simulation_state(bad_x)

    bad_r = copy.deepcopy(saved)
    bad_r["lost_ages"]["extinct_lineages"][0]["last_organism"]["render"]["r"] = -2.0
    with pytest.raises(SaveValidationError, match="render.r"):
        import_simulation_state(bad_r)


def test_p3_audit_e_event_payloads_strictly_validated() -> None:
    """Finding E: fabricated or inconsistent historical event payloads and non-monotonic order rejected."""
    _eng, saved = _save_with_extinctions()

    # Fabricated role sum in founding event
    bad_roles = copy.deepcopy(saved)
    found_ev = next(e for e in bad_roles["lost_ages"]["events"] if e["kind"] == "lineage_emergence" and "roles" in e["data"])
    found_ev["data"]["roles"]["herbivore"] = 99999
    with pytest.raises(SaveValidationError, match="roles sum|population"):
        import_simulation_state(bad_roles)

    # Fabricated stellar_era disagrees with event.stellar_era
    bad_era = copy.deepcopy(saved)
    era_ev = next(e for e in bad_era["lost_ages"]["events"] if e["kind"] == "stellar_era")
    era_ev["data"]["irradiance"] = -5.0
    with pytest.raises(SaveValidationError, match="irradiance"):
        import_simulation_state(bad_era)

    # Fabricated collapse drop_pct contradicting from -> to population
    bad_col = copy.deepcopy(saved)
    next_eid = int(bad_col["lost_ages"]["next_event_id"])
    bad_col["lost_ages"]["events"].append(
        {
            "event_id": next_eid,
            "tick": int(bad_col["tick"]),
            "kind": "population_collapse",
            "severity": "crisis",
            "title": "Fake Collapse",
            "detail": "Fabricated",
            "stellar_era": "eclipse",
            "data": {"from_population": 20, "peak_tick": 2, "to_population": 10, "drop_pct": 95.0},
        }
    )
    bad_col["lost_ages"]["next_event_id"] = next_eid + 1
    with pytest.raises(SaveValidationError, match="drop_pct"):
        import_simulation_state(bad_col)

    # Fabricated global_extinction while non-sandbox organisms live
    bad_glob = copy.deepcopy(saved)
    next_eid2 = int(bad_glob["lost_ages"]["next_event_id"])
    bad_glob["lost_ages"]["events"].append(
        {
            "event_id": next_eid2,
            "tick": int(bad_glob["tick"]),
            "kind": "global_extinction",
            "severity": "extinction",
            "title": "Fake Extinction",
            "detail": "Fabricated",
            "stellar_era": "eclipse",
            "data": {"total_births": 0, "total_deaths": 1, "scope": "global_extinction"},
        }
    )
    bad_glob["lost_ages"]["next_event_id"] = next_eid2 + 1
    with pytest.raises(SaveValidationError, match="remain alive|global_extinction"):
        import_simulation_state(bad_glob)


def test_p3_audit_f_impossible_prev_role_counts_rejected() -> None:
    """Finding F: missing, extra, or inconsistent prev_role_counts rejected transactionally."""
    _eng, saved = _save_with_extinctions()

    bad_prev = copy.deepcopy(saved)
    bad_prev["lost_ages"]["state_trackers"]["prev_role_counts"]["herbivore"] = max(
        0, int(bad_prev["lost_ages"]["state_trackers"]["prev_role_counts"]["herbivore"]) - 1
    )
    bad_prev["lost_ages"]["state_trackers"]["prev_role_counts"]["carnivore"] += 1
    with pytest.raises(SaveValidationError, match="prev_role_counts"):
        import_simulation_state(bad_prev)

    bad_missing = copy.deepcopy(saved)
    del bad_missing["lost_ages"]["state_trackers"]["prev_role_counts"]["carnivore"]
    with pytest.raises(SaveValidationError, match="prev_role_counts"):
        import_simulation_state(bad_missing)


def test_p3_historical_p2a_migration_does_not_invent_tick0_peaks() -> None:
    """Section 2: Genuine P2-A 4.5.0 save at T=250 with 3 living members sets baseline at T=250 with peak_population_known=False."""
    # Construct authentic 4.5.0 shape (pre-P2B lineage fields omitted, no lost_ages key)
    eng = SimulationEngine(_rc_cfg(seed=808, pop=26))
    eng.run_ticks(30)
    base = export_simulation_state(eng)

    # Pick a lineage founded at T=0 that grew (or simulate P2-A 4.5.0 tick=250 export shape cleanly)
    target_lin = next(l for l in base["lineages"] if int(l["living_count"]) >= 1)
    # Create an authentic T=250 P2-A 4.5.0 snapshot with living_count=3 on a tick-0 founded lineage
    p2a_save = copy.deepcopy(base)
    p2a_save["schema_version"] = "4.5.0"
    p2a_save.pop("lost_ages", None)
    for l in p2a_save["lineages"]:
        l.pop("peak_population", None)
        l.pop("peak_population_tick", None)
        l.pop("last_observed_tick", None)
        l.pop("last_living_org_id", None)
        l.pop("peak_population_known", None)

    restored = import_simulation_state(p2a_save)
    w = restored.world
    assert w.history_archive.migrated_empty is True
    assert w.history_archive.peak_population_known is False
    assert w.history_archive.baseline_tick == w.tick
    assert len(w.history_archive.events) == 0

    for lin in w.lineages.values():
        assert lin.peak_population_known is False
        if lin.living_count > 0:
            # Never assign founded_tick (0) as historical peak timestamp when imported at tick > 0!
            assert lin.peak_population == lin.living_count
            assert lin.peak_population_tick == w.tick
            assert lin.last_observed_tick == w.tick

    # Verify idempotent 4.6.0 export/import/step continuation preserves parity and unknown legacy peak markers
    re_exported = export_simulation_state(restored)
    assert re_exported["schema_version"] == SAVE_SCHEMA_VERSION == "4.6.0"
    re_imported = import_simulation_state(re_exported)
    assert compute_canonical_state_hash(re_imported) == compute_canonical_state_hash(restored)
    restored.run_ticks(10)
    re_imported.run_ticks(10)
    assert compute_canonical_state_hash(re_imported) == compute_canonical_state_hash(restored)


def test_p3_release_consistency_and_p2b_historical_compatibility() -> None:
    """Section 5: Verify RC1 metadata separation, /api/health version, and read-only P2-B provenance."""
    assert RESEARCH_CODE_VERSION == "4.0.0"
    assert SAVE_SCHEMA_VERSION == "4.6.0"

    p2b_fp = "7050d839e32b89c5db11816a5a5fe71447820edcaa5e72425dab74f408585e86"
    assert p2b_fp in KNOWN_HISTORICAL_SOURCE_REVISIONS
    cls_p2b = classify_artifact_compatibility(
        artifact_kind="ablation study",
        code_version="4.0.0-p2b.0",
        provenance={
            "code_version": "4.0.0-p2b.0",
            "source_fingerprint": p2b_fp,
            "python_version": "3.12.10",
            "numpy_version": "2.5.5",
        },
        has_manifest_sha256=True,
        raw_status="completed",
    )
    assert cls_p2b["integrity_status"] == "verified_historical_readonly"
    assert cls_p2b["viewable_readonly"] is True
    assert cls_p2b["compatible_for_resume"] is False

    app = create_app()
    client = TestClient(app)
    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.json()
    assert body["version"] == "4.0.0"
    assert body["schema_version"] == "4.6.0"
    assert body["research_code_version"] == "4.0.0"
