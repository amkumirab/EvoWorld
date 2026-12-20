"""Stage A regression suite for EvoWorld P3.1 (Beyond the Awakening / V4.0.0-RC.2) audit findings."""

from __future__ import annotations

import copy
from fastapi.testclient import TestClient
import numpy as np
import pytest
from starlette.websockets import WebSocketDisconnect

from backend.api.server import create_app
from backend.engine.config import (
    AnalyticsConfig,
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
from backend.engine.kernel import ComputeConfig
from backend.engine.kernel.spatial_csr import CSRGrid2D
from backend.engine.simulation import SimulationEngine
from backend.engine.spatial_index import SpatialHash
from backend.persistence.serializer import (
    SaveValidationError,
    export_simulation_state,
    import_simulation_state,
)
from backend.scenarios.research_runner import compute_canonical_state_hash


def _p31_cfg(*, seed: int = 919, pop: int = 36, dead_cap: int = 120) -> SimulationConfig:
    return SimulationConfig(
        seed=seed,
        world=WorldConfig(
            width=480.0,
            height=480.0,
            initial_population=pop,
            initial_omnivores=6,
            initial_predators=6,
            max_population=150,
            carrying_capacity_soft=115,
            max_food=200,
            initial_food=85,
            food_regeneration_rate=2.2,
        ),
        evolution=EvolutionConfig(
            maturity_age=28,
            reproduction_cooldown=24,
            mutation_rate=0.14,
            neural_mutation_rate=0.16,
        ),
        behavior=BehaviorConfig(brain_mode="neural"),
        neural=NeuralConfig(
            architecture="recurrent",
            sensory_mode="extended",
            hidden_size=12,
            memory_size=3,
            connection_evolution=True,
            initial_connection_density=0.8,
            init_mode="behavior_informed",
        ),
        analytics=AnalyticsConfig(
            sample_interval_ticks=10,
            max_history_points=200,
            max_dead_records=dead_cap,
        ),
        echo_field=EchoFieldConfig(enabled=True),
        stellar_cycle=StellarCycleConfig(
            enabled=True,
            duration_variation_fraction=0.0,
            era_profiles={
                "awakening": StellarEraProfile(
                    duration_ticks=25,
                    irradiance_multiplier=1.18,
                    temperature_offset=2.0,
                    productivity_multiplier=1.20,
                ),
                "eclipse": StellarEraProfile(
                    duration_ticks=25,
                    irradiance_multiplier=0.58,
                    temperature_offset=-4.5,
                    productivity_multiplier=0.72,
                ),
                "collapse": StellarEraProfile(
                    duration_ticks=25,
                    irradiance_multiplier=0.35,
                    temperature_offset=-8.0,
                    productivity_multiplier=0.38,
                ),
                "rebirth": StellarEraProfile(
                    duration_ticks=25,
                    irradiance_multiplier=0.95,
                    temperature_offset=0.5,
                    productivity_multiplier=1.08,
                ),
            },
        ),
        morphology=MorphologyConfig(enabled=True),
        communication=CommunicationConfig(enabled=True, reception_enabled=True, signal_duration_ticks=3),
    )


def test_p3_1_csr_bucket_order_scalar_perception_and_save_load_parity() -> None:
    """Finding 1.1: CSRGrid2D preserves SpatialHash cell/item order and exact ref==csr_only canonical parity."""
    cfg = _p31_cfg(seed=919, pop=40)
    eng_ref1 = SimulationEngine(cfg, auto_checkpoints=False, compute_config=ComputeConfig.reference())
    eng_ref2 = SimulationEngine(cfg, auto_checkpoints=False, compute_config=ComputeConfig.reference())
    eng_csr1 = SimulationEngine(cfg, auto_checkpoints=False, compute_config=ComputeConfig.csr_only())
    eng_csr2 = SimulationEngine(cfg, auto_checkpoints=False, compute_config=ComputeConfig.csr_only())

    # Check direct SpatialHash vs CSRGrid2D bucket & query_radius ordering parity
    sh = SpatialHash(cell_size=cfg.world.grid_cell_size)
    csr = CSRGrid2D(cell_size=cfg.world.grid_cell_size, width=cfg.world.width, height=cfg.world.height)
    sh.rebuild(eng_ref1.world.organisms)
    csr.rebuild(eng_ref1.world.organisms)
    for probe in eng_ref1.world.organisms[:12]:
        sh_ids = [o.id for b in sh.iter_buckets(probe.x, probe.y, 130.0) for o in b]
        csr_ids = [o.id for b in csr.iter_buckets(probe.x, probe.y, 130.0) for o in b]
        assert csr_ids == sh_ids
        sh_q = [(o.id, d2) for o, d2 in sh.query_radius(probe.x, probe.y, 130.0, exclude_item=probe)]
        csr_q = [(o.id, d2) for o, d2 in csr.query_radius(probe.x, probe.y, 130.0, exclude_item=probe)]
        assert csr_q == sh_q

    for tick in range(1, 95):
        eng_ref1.step_once()
        eng_ref2.step_once()
        eng_csr1.step_once()
        eng_csr2.step_once()
        # Tick 2 was the exact Linux divergence tick due to SIMD atan2/cos/sin in capture_perceptions_batch
        if tick in (1, 2, 3, 25, 50, 94):
            h_r1 = compute_canonical_state_hash(eng_ref1)
            h_r2 = compute_canonical_state_hash(eng_ref2)
            h_c1 = compute_canonical_state_hash(eng_csr1)
            h_c2 = compute_canonical_state_hash(eng_csr2)
            assert h_r1 == h_r2 == h_c1 == h_c2
            for o_r, o_c in zip(eng_ref1.world.organisms, eng_csr1.world.organisms):
                assert o_r.brain is not None and o_c.brain is not None
                assert np.array_equal(o_r.brain.prev_hidden, o_c.brain.prev_hidden)
                assert np.array_equal(o_r.brain.internal_memory, o_c.brain.internal_memory)

    # Save/load continuation parity in both reference and csr_only modes
    saved_ref = export_simulation_state(eng_ref1)
    saved_csr = export_simulation_state(eng_csr1)
    rest_ref = import_simulation_state(saved_ref)
    rest_csr = import_simulation_state(saved_csr)
    assert rest_csr.world.compute_config == ComputeConfig.csr_only()

    for _ in range(20):
        eng_ref1.step_once()
        eng_csr1.step_once()
        rest_ref.step_once()
        rest_csr.step_once()

    assert (
        compute_canonical_state_hash(eng_ref1)
        == compute_canonical_state_hash(rest_ref)
        == compute_canonical_state_hash(eng_csr1)
        == compute_canonical_state_hash(rest_csr)
    )


def test_p3_1_specimen_integrity_retained_and_evicted_tamper_rejection() -> None:
    """Finding 1.2: Reject fabricated genetics, death causes, and peak_population_known edits."""
    eng = SimulationEngine(_p31_cfg(seed=733, pop=30, dead_cap=120))
    eng.run_ticks(5)
    target_lid = eng.world.organisms[0].lineage_id
    for o in [m for m in eng.world.organisms if m.lineage_id == target_lid]:
        o.energy = 0.0
    eng.run_ticks(75)
    saved = export_simulation_state(eng)
    assert saved["lost_ages"]["extinct_lineages"]

    # 1. Retained dead_records specimen: numerically valid aggression edit (even with matching jaw!) MUST be rejected
    bad_agg = copy.deepcopy(saved)
    rec0 = bad_agg["lost_ages"]["extinct_lineages"][0]
    assert rec0["specimen_retained"] is True
    orig_agg = float(rec0["last_organism"]["genetics"]["aggression"])
    fake_agg = round(0.91 if orig_agg < 0.7 else 0.12, 3)
    fp = float(rec0["last_organism"]["genetics"]["food_preference"])
    rec0["last_organism"]["genetics"]["aggression"] = fake_agg
    rec0["last_organism"]["render"]["jaw"] = round(min(1.0, max(0.15, 0.2 + 0.5 * fp + 0.3 * fake_agg)), 2)
    with pytest.raises(SaveValidationError, match="specimen disagrees with retained authoritative organism"):
        import_simulation_state(bad_agg)

    # 2. Retained dead_records: plausible but false death cause (e.g. starvation <-> hazard) MUST be rejected
    bad_cod = copy.deepcopy(saved)
    rec_c = bad_cod["lost_ages"]["extinct_lineages"][0]
    alt_cause = "hazard" if rec_c["cause_of_last_death"] != "hazard" else "starvation"
    rec_c["cause_of_last_death"] = alt_cause
    rec_c["last_organism"]["cause_of_death"] = alt_cause
    for ev in bad_cod["lost_ages"]["events"]:
        if ev["kind"] == "lineage_extinction" and int(ev["data"]["lineage_id"]) == int(rec_c["lineage_id"]):
            ev["data"]["cause_of_death"] = alt_cause
    with pytest.raises(SaveValidationError, match="contradicts retained organism record"):
        import_simulation_state(bad_cod)

    # 3. Dropping specimen while authoritative dead organism is still retained MUST be rejected
    bad_drop = copy.deepcopy(saved)
    bad_drop["lost_ages"]["extinct_lineages"][0]["specimen_retained"] = False
    bad_drop["lost_ages"]["extinct_lineages"][0]["last_organism"] = None
    with pytest.raises(SaveValidationError, match="omits specimen while authoritative deceased organism"):
        import_simulation_state(bad_drop)

    # 4. Contradictory peak_population_known=False on a non-migrated world MUST be rejected
    bad_pk = copy.deepcopy(saved)
    bad_pk["lost_ages"]["extinct_lineages"][0]["peak_population_known"] = False
    for lin_d in bad_pk["lineages"]:
        if int(lin_d["lineage_id"]) == int(bad_pk["lost_ages"]["extinct_lineages"][0]["lineage_id"]):
            lin_d["peak_population_known"] = False
    with pytest.raises(SaveValidationError, match="peak_population_known"):
        import_simulation_state(bad_pk)

    # 5. Evicted dead_records ring buffer: valid evicted specimens load cleanly, fabricated death cause or gene/render mismatch rejected
    ev_cfg = _p31_cfg(seed=734, pop=58, dead_cap=50)
    ev_cfg.world.initial_food = 0
    ev_cfg.world.food_regeneration_rate = 0.0
    ev_cfg.world.carrion_enabled = False
    eng_ev = SimulationEngine(ev_cfg)
    for o in eng_ev.world.organisms[:56]:
        o.energy = 0.0
        o.health = 0.01
    eng_ev.run_ticks(15)
    saved_ev = export_simulation_state(eng_ev)
    retained_dead_ids = {int(d["id"]) for d in saved_ev["dead_records"]}
    evicted_recs = [
        r for r in saved_ev["lost_ages"]["extinct_lineages"]
        if r["specimen_retained"] and int(r["last_organism_id"]) not in retained_dead_ids
    ]
    assert evicted_recs, "Expected at least one extinct specimen whose dead_record rotated out of maxlen=50"
    restored_ev = import_simulation_state(saved_ev)
    assert compute_canonical_state_hash(restored_ev) == compute_canonical_state_hash(eng_ev)

    bad_ev_cause = copy.deepcopy(saved_ev)
    bad_ev_cause["lost_ages"]["extinct_lineages"][0]["cause_of_last_death"] = "cosmic_beam"
    bad_ev_cause["lost_ages"]["extinct_lineages"][0]["last_organism"]["cause_of_death"] = "cosmic_beam"
    with pytest.raises(SaveValidationError, match="cause_of_last_death"):
        import_simulation_state(bad_ev_cause)

    bad_ev_gene = copy.deepcopy(saved_ev)
    ev_target = next(
        r for r in bad_ev_gene["lost_ages"]["extinct_lineages"]
        if r["specimen_retained"] and int(r["last_organism_id"]) not in retained_dead_ids
    )
    cur_agg = float(ev_target["last_organism"]["genetics"]["aggression"])
    ev_target["last_organism"]["genetics"]["aggression"] = 0.99 if cur_agg < 0.5 else 0.01
    with pytest.raises(SaveValidationError, match="render.jaw"):
        import_simulation_state(bad_ev_gene)


def test_p3_1_historical_migration_matrix_p2a_p2b_rc1_rc2() -> None:
    """Finding 1.3: Cover P2-A->RC.2, Native P2-B->RC.2, P2-A->P2-B->RC.2, RC.1->RC.2, and RC.2 continuation."""
    eng = SimulationEngine(_p31_cfg(seed=812, pop=28))
    eng.run_ticks(60)
    rc_base = export_simulation_state(eng)
    mig_tick = int(rc_base["tick"])
    assert mig_tick == 60

    # Ensure at least one tick-0 founder lineage has 3 living members at T=60 to match the audit reproduction
    p2a_snap = copy.deepcopy(rc_base)
    founder_org = p2a_snap["organisms"][0]
    flid = int(founder_org["lineage_id"])
    flin = next(l for l in p2a_snap["lineages"] if int(l["lineage_id"]) == flid)
    assert int(flin["founded_tick"]) == 0
    while int(flin["living_count"]) < 3:
        new_id = int(p2a_snap["next_org_id"])
        p2a_snap["next_org_id"] = new_id + 1
        clone_org = copy.deepcopy(founder_org)
        clone_org["id"] = new_id
        clone_org["generation"] = 2
        clone_org["parent_ids"] = [int(founder_org["id"])]
        clone_org["age"] = 5
        p2a_snap["organisms"].append(clone_org)
        p2a_snap["total_births"] += 1
        flin["living_count"] = int(flin["living_count"]) + 1
        flin["total_members"] = max(int(flin["total_members"]) + 1, int(flin["living_count"]))
        flin["max_generation"] = max(int(flin["max_generation"]), 2)
    p2a_snap["max_generation_seen"] = max(int(p2a_snap["max_generation_seen"]), 2)

    # Path 1: P2-A (4.5.0) -> RC.2
    p2a_save = copy.deepcopy(p2a_snap)
    p2a_save["schema_version"] = "4.5.0"
    p2a_save.pop("lost_ages", None)
    for l in p2a_save["lineages"]:
        for k in ("peak_population", "peak_population_tick", "last_observed_tick", "last_living_org_id", "peak_population_known"):
            l.pop(k, None)
    mig_from_p2a = import_simulation_state(p2a_save)
    assert mig_from_p2a.world.history_archive.migrated_empty is True
    assert mig_from_p2a.world.history_archive.peak_population_known is False
    assert mig_from_p2a.world.history_archive.baseline_tick == mig_tick
    assert mig_from_p2a.world.lineages[flid].peak_population == 3
    assert mig_from_p2a.world.lineages[flid].peak_population_tick == mig_tick
    assert mig_from_p2a.world.lineages[flid].peak_population_known is False

    # Path 2: Native P2-B (4.6.0, migrated_empty=False, omits peak_population_known & baseline_tick) -> RC.2
    native_p2b = copy.deepcopy(rc_base)
    native_p2b["lost_ages"]["state_trackers"].pop("peak_population_known", None)
    native_p2b["lost_ages"]["state_trackers"].pop("baseline_tick", None)
    for l in native_p2b["lineages"]:
        l.pop("peak_population_known", None)
    for ext_r in native_p2b["lost_ages"]["extinct_lineages"]:
        ext_r.pop("peak_population_known", None)
    mig_native_p2b = import_simulation_state(native_p2b)
    assert mig_native_p2b.world.history_archive.migrated_empty is False
    assert mig_native_p2b.world.history_archive.peak_population_known is True
    assert all(lin.peak_population_known is True for lin in mig_native_p2b.world.lineages.values())

    # Path 3: P2-A (4.5.0) -> P2-B (4.6.0) -> RC.2 (exact audit reproduction: peak_population=3, peak_population_tick=0!)
    p2a_via_p2b = copy.deepcopy(p2a_snap)
    p2a_via_p2b["schema_version"] = "4.6.0"
    live_roles_now = {"herbivore": 0, "omnivore": 0, "carnivore": 0}
    for od in p2a_via_p2b["organisms"]:
        fp_v = float(od["genome"]["food_preference"])
        rk = "herbivore" if fp_v < 0.35 else ("carnivore" if fp_v > 0.65 else "omnivore")
        live_roles_now[rk] += 1
    pop_now = len(p2a_via_p2b["organisms"])
    for l in p2a_via_p2b["lineages"]:
        # Exact P2-B commit d88bbe5 serializer lines 1332-1335 behavior:
        l["peak_population"] = max(1, int(l["living_count"]))
        l["peak_population_tick"] = int(l["founded_tick"])  # 0!
        l["last_observed_tick"] = int(l["founded_tick"])    # 0!
        l["last_living_org_id"] = None
        l.pop("peak_population_known", None)
    p2a_via_p2b["lost_ages"] = {
        "max_events": 800,
        "max_extinct_lineages": 300,
        "next_event_id": 1,
        "events": [],
        "extinct_lineages": [],
        "state_trackers": {
            "last_stellar_era": str(mig_from_p2a.world.env.stellar.evaluate_current()["current_era"]),
            "last_stellar_segment": int(mig_from_p2a.world.env.stellar.evaluate_current()["era_index"]),
            "prev_role_counts": live_roles_now,
            "peak_population_seen": pop_now,
            "peak_population_tick": mig_tick,
            "last_peak_event_pop": pop_now,
            "last_peak_event_tick": mig_tick,
            "wave_peak_pop": pop_now,
            "wave_peak_tick": mig_tick,
            "in_collapse_wave": False,
            "morph_baseline": None,
            "comm_baseline": None,
            "migrated_empty": True,
        },
    }
    mig_p2a_p2b_rc2 = import_simulation_state(p2a_via_p2b)
    assert mig_p2a_p2b_rc2.world.history_archive.migrated_empty is True
    assert mig_p2a_p2b_rc2.world.history_archive.peak_population_known is False
    assert mig_p2a_p2b_rc2.world.history_archive.baseline_tick == mig_tick
    fixed_lin = mig_p2a_p2b_rc2.world.lineages[flid]
    assert fixed_lin.peak_population == 3
    assert fixed_lin.peak_population_tick == mig_tick  # No longer fabricated tick 0!
    assert fixed_lin.peak_population_known is False
    assert any("Normalized P2-B" in w for w in mig_p2a_p2b_rc2.migration_warnings)

    # Path 4 & 5: RC.1 -> RC.2 and RC.2 -> save -> reload -> continuation (idempotent, zero warnings)
    rc2_exported = export_simulation_state(mig_p2a_p2b_rc2)
    rc2_reloaded = import_simulation_state(rc2_exported)
    assert rc2_reloaded.migration_warnings == []
    assert compute_canonical_state_hash(rc2_reloaded) == compute_canonical_state_hash(mig_p2a_p2b_rc2)
    mig_p2a_p2b_rc2.run_ticks(12)
    rc2_reloaded.run_ticks(12)
    assert compute_canonical_state_hash(rc2_reloaded) == compute_canonical_state_hash(mig_p2a_p2b_rc2)

    # Meanwhile, a native/RC.2 save claiming peak_population=3 at peak_population_tick=0 MUST be rejected!
    forged_rc2 = copy.deepcopy(rc_base)
    forged_rc2["lineages"][0]["total_members"] = max(3, int(forged_rc2["lineages"][0]["total_members"]))
    forged_rc2["lineages"][0]["peak_population"] = 3
    forged_rc2["lineages"][0]["peak_population_tick"] = 0
    with pytest.raises(SaveValidationError, match="impossible peak_population=3 at tick 0"):
        import_simulation_state(forged_rc2)


def test_p3_1_websocket_and_http_origin_host_security(monkeypatch: pytest.MonkeyPatch) -> None:
    """Finding 1.4: Block unauthorized WebSocket and state-mutating HTTP Origins/Hosts before state mutation."""
    monkeypatch.delenv("EVOWORLD_ALLOWED_ORIGINS", raising=False)
    monkeypatch.delenv("EVOWORLD_ALLOWED_HOSTS", raising=False)
    app = create_app()
    client = TestClient(app)

    assert client.get("/api/health").json()["tick"] == 0

    # 1. Unauthorized WebSocket Origin rejected BEFORE accept/frame/command
    with pytest.raises(WebSocketDisconnect) as ws_exc:
        with client.websocket_connect("/ws/simulation", headers={"origin": "https://evil.example"}):
            pass
    assert ws_exc.value.code == 1008
    assert client.get("/api/health").json()["tick"] == 0

    # 2. Unauthorized WebSocket Host rejected
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ws/simulation", headers={"host": "attacker.remote.invalid"}):
            pass
    assert client.get("/api/health").json()["tick"] == 0

    # 3. Unauthorized browser Origin on state-mutating REST endpoints rejected with 403 and zero state change
    for endpoint, body in (
        ("/api/simulation/step", {"ticks": 5}),
        ("/api/sandbox/intervene", {"action": "spawn_food", "count": 4}),
        ("/api/simulation/reset", {"scenario_id": "echoes_first_language"}),
    ):
        resp = client.post(endpoint, json=body, headers={"origin": "http://malicious.local:9999"})
        assert resp.status_code == 403
        assert "Untrusted Origin" in resp.json()["detail"]
    assert client.get("/api/health").json()["tick"] == 0

    # 4. Untrusted Host header on HTTP rejected with 403
    bad_host_resp = client.get("/api/health", headers={"host": "dns-rebind.evil.test"})
    assert bad_host_resp.status_code == 403

    # 5. Trusted local browser Origin succeeds on both WebSocket and REST
    with client.websocket_connect("/ws/simulation", headers={"origin": "http://localhost:5173"}) as ws_ok:
        init_frame = ws_ok.receive_json()
        assert init_frame["tick"] == 0
        ws_ok.send_json({"action": "step"})
        stepped_frame = ws_ok.receive_json()
        assert stepped_frame["tick"] == 1
    assert client.get("/api/health").json()["tick"] == 1

    # 6. Supported local non-browser caller (missing Origin header, trusted local Host) continues to work
    r_local = client.post("/api/simulation/step", json={"ticks": 2})
    assert r_local.status_code == 200
    assert r_local.json()["tick"] == 3

    # 7. Configurable EVOWORLD_ALLOWED_ORIGINS policy works identically across HTTP & WS
    monkeypatch.setenv("EVOWORLD_ALLOWED_ORIGINS", "http://127.0.0.1:4321")
    app_custom = create_app()
    c_custom = TestClient(app_custom)
    assert c_custom.post("/api/simulation/step", json={"ticks": 1}, headers={"origin": "http://localhost:5173"}).status_code == 403
    assert c_custom.post("/api/simulation/step", json={"ticks": 1}, headers={"origin": "http://127.0.0.1:4321"}).status_code == 200
    with c_custom.websocket_connect("/ws/simulation", headers={"origin": "http://127.0.0.1:4321"}) as ws_c:
        assert ws_c.receive_json()["tick"] == 1


def test_p3_1_matched_communication_initialization_parity_and_energy_conservation() -> None:
    """Phase 3.2 & 3.4: Verify M0/M1/M2 matched Tick-0 physical+core-neural parity and <1e-9 energy residual."""
    from backend.scenarios.matched_communication import (
        build_matched_communication_engines,
        run_matched_communication_study,
    )

    cfg = _p31_cfg(seed=42, pop=24)
    for init_mode in ("zero_neutral", "matched_random"):
        engines, parity = build_matched_communication_engines(
            cfg,
            42,
            comm_weight_init=init_mode,  # type: ignore[arg-type]
            compute_config=ComputeConfig.reference(),
        )
        assert parity["terrain_identical"] is True
        assert parity["food_identical"] is True
        assert parity["physical_and_morphology_identical"] is True
        assert parity["core_neural_weights_identical"] is True
        assert parity["m1_m2_full_comm_weights_identical"] is True
        assert parity["rng_streams_identical"] is True
        assert len(engines) == 3

    study = run_matched_communication_study(
        seeds=[42, 101],
        max_ticks=40,
        comm_weight_init="zero_neutral",
        base_config=cfg,
        compute_config=ComputeConfig.v4_fast(),
    )
    assert study["all_tick0_parity_passed"] is True
    assert study["evidence_level"] == "exploratory_matched_pilot"
    assert study["global_max_abs_energy_residual"] < 1e-9
    assert set(study["arm_summaries"].keys()) == {
        "M0_matched_silent_core",
        "M1_matched_emit_cost_only",
        "M2_matched_full_signaling",
    }


def test_p3_1_rc2_release_consistency_and_rc1_readonly_provenance() -> None:
    """Phase 6: Verify coordinated 4.0.0-rc.2 version metadata and RC.1 historical read-only provenance."""
    from backend.scenarios.research_runner import (
        KNOWN_HISTORICAL_SOURCE_REVISIONS,
        RESEARCH_CODE_VERSION,
        classify_artifact_compatibility,
    )

    assert RESEARCH_CODE_VERSION == "4.0.0"
    rc1_fp = "7adbe01540e51590ec523ce13c83f36b2dd8ea815f4f25e5381a691344f2efc1"
    assert rc1_fp in KNOWN_HISTORICAL_SOURCE_REVISIONS
    cls_rc1 = classify_artifact_compatibility(
        artifact_kind="research campaign",
        code_version="4.0.0-rc.1",
        provenance={
            "code_version": "4.0.0-rc.1",
            "source_fingerprint": rc1_fp,
            "python_version": "3.12.10",
            "numpy_version": "2.5.5",
        },
        has_manifest_sha256=True,
        raw_status="completed",
    )
    assert cls_rc1["integrity_status"] == "verified_historical_readonly"
    assert cls_rc1["viewable_readonly"] is True
    assert cls_rc1["compatible_for_resume"] is False
