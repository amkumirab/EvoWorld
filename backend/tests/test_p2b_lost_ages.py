"""Focused regression & integration suite for EvoWorld P2-B: The Lost Ages and P2-A persistence fixes."""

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
from backend.engine.genetics import Genome
from backend.engine.lost_ages import ExtinctLineageRecord, WorldHistoryArchive
from backend.engine.organism import Organism
from backend.engine.simulation import SimulationEngine
from backend.persistence.serializer import (
    SAVE_SCHEMA_VERSION,
    SaveValidationError,
    export_simulation_state,
    import_simulation_state,
)
from backend.scenarios.research_runner import (
    RESEARCH_CODE_VERSION,
    compute_canonical_state_hash,
)


def _p2b_cfg(
    *,
    seed: int = 202,
    pop: int = 36,
    omni: int = 6,
    pred: int = 6,
    stellar: bool = True,
    morph: bool = True,
    comm: bool = True,
    duration: int = 3,
    dead_cap: int = 200,
    dur_tuple: tuple[int, int, int, int] = (35, 35, 35, 35),
) -> SimulationConfig:
    return SimulationConfig(
        seed=seed,
        world=WorldConfig(
            width=420.0,
            height=420.0,
            initial_population=pop,
            initial_omnivores=omni,
            initial_predators=pred,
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
            enabled=stellar,
            duration_variation_fraction=0.0,
            era_profiles={
                "awakening": StellarEraProfile(
                    duration_ticks=dur_tuple[0],
                    irradiance_multiplier=1.18,
                    temperature_offset=2.5,
                    productivity_multiplier=1.22,
                ),
                "eclipse": StellarEraProfile(
                    duration_ticks=dur_tuple[1],
                    irradiance_multiplier=0.58,
                    temperature_offset=-5.0,
                    productivity_multiplier=0.72,
                ),
                "collapse": StellarEraProfile(
                    duration_ticks=dur_tuple[2],
                    irradiance_multiplier=0.35,
                    temperature_offset=-8.5,
                    productivity_multiplier=0.38,
                ),
                "rebirth": StellarEraProfile(
                    duration_ticks=dur_tuple[3],
                    irradiance_multiplier=0.95,
                    temperature_offset=0.5,
                    productivity_multiplier=1.08,
                ),
            },
        ),
        morphology=MorphologyConfig(enabled=morph),
        communication=CommunicationConfig(
            enabled=comm,
            reception_enabled=True,
            signal_duration_ticks=duration,
        ),
        persistence_max_dead_records=dead_cap,
    )


def _run_until_active_signal(seed: int = 202, max_steps: int = 30) -> tuple[SimulationEngine, dict]:
    eng = SimulationEngine(_p2b_cfg(seed=seed, pop=42, duration=3))
    for _ in range(max_steps):
        eng.step_once()
        if eng.world.env.comm.active_signals:
            saved = export_simulation_state(eng)
            if saved["environment"]["communication_state"]["active_signals"]:
                return eng, saved
    pytest.fail("Expected at least one emitted active signal within 30 ticks")


def test_p2a_defect_fixes_strict_signal_and_emitter_validation() -> None:
    """Reject all 4 P2-A persistence contradictions while keeping legitimate evicted-emitter saves valid."""
    eng, saved = _run_until_active_signal(seed=202)
    assert saved["schema_version"] == SAVE_SCHEMA_VERSION == "4.6.0"
    sig0 = saved["environment"]["communication_state"]["active_signals"][0]
    cur_tick = int(saved["tick"])

    # 1. Signal duration exceeding configured signal_duration_ticks must reject transactionally
    bad_dur = copy.deepcopy(saved)
    bad_dur["environment"]["communication_state"]["active_signals"][0]["duration"] = (
        int(bad_dur["config"]["communication"]["signal_duration_ticks"]) + 2
    )
    with pytest.raises(SaveValidationError, match="duration"):
        import_simulation_state(bad_dur)

    # 2. Signal remaining_ticks contradicting emitted_tick / elapsed ticks must reject
    bad_rem = copy.deepcopy(saved)
    s = bad_rem["environment"]["communication_state"]["active_signals"][0]
    expected_rem = int(s["duration"]) - (cur_tick - int(s["emitted_tick"]))
    # Force an impossible remaining_ticks while keeping 1 <= rem <= duration
    alt_rem = 1 if expected_rem != 1 else int(s["duration"])
    if int(s["duration"]) > 1:
        s["remaining_ticks"] = alt_rem
        with pytest.raises(SaveValidationError, match="remaining_ticks|contradicts"):
            import_simulation_state(bad_rem)

    # 3. Emitter lineage_id contradicting retained emitter organism must reject
    emitter_id = int(sig0["emitter_id"])
    all_orgs = list(saved["organisms"]) + list(saved["dead_records"])
    emitter_rec = next((o for o in all_orgs if int(o["id"]) == emitter_id), None)
    assert emitter_rec is not None
    wrong_lin = int(sig0["emitter_lineage_id"]) + 999
    bad_lin = copy.deepcopy(saved)
    bad_lin["environment"]["communication_state"]["active_signals"][0]["emitter_lineage_id"] = wrong_lin
    with pytest.raises(SaveValidationError, match="lineage"):
        import_simulation_state(bad_lin)

    # 4a. Cumulative total_signals_emitted < len(active_signals) must reject
    bad_tot = copy.deepcopy(saved)
    bad_tot["environment"]["communication_state"]["total_signals_emitted"] = 0
    bad_tot["environment"]["communication_state"]["next_signal_id"] = 1
    with pytest.raises(SaveValidationError, match="total_signals_emitted|next_signal_id"):
        import_simulation_state(bad_tot)

    # 4b. next_signal_id contradicting total_signals_emitted must reject
    bad_next = copy.deepcopy(saved)
    bad_next["environment"]["communication_state"]["next_signal_id"] = (
        int(bad_next["environment"]["communication_state"]["total_signals_emitted"]) + 5
    )
    with pytest.raises(SaveValidationError, match="next_signal_id"):
        import_simulation_state(bad_next)

    # 4c. last_tick_emitted_count < current-tick active signals must reject
    if any(int(p["emitted_tick"]) == cur_tick for p in saved["environment"]["communication_state"]["active_signals"]):
        bad_lt = copy.deepcopy(saved)
        bad_lt["environment"]["communication_state"]["last_tick_emitted_count"] = 0
        with pytest.raises(SaveValidationError, match="last_tick_emitted_count"):
            import_simulation_state(bad_lt)

    # 4e. Retained emitter signals_emitted_count contradicting its active signal count must reject
    bad_em_cnt = copy.deepcopy(saved)
    for bucket in ("organisms", "dead_records"):
        for rec_o in bad_em_cnt[bucket]:
            if int(rec_o["id"]) == emitter_id:
                rec_o["signals_emitted_count"] = 0
    with pytest.raises(SaveValidationError, match="signals_emitted_count|contradicts"):
        import_simulation_state(bad_em_cnt)

    # 4d. Legitimate historical save compatibility: emitter died & was evicted from dead_records must SUCCEED
    # Simulate dead-record eviction on an emitter organism that actually emitted an active signal.
    evict_save = copy.deepcopy(saved)
    target_id = int(sig0["emitter_id"])
    target_lin_id = int(sig0["emitter_lineage_id"])
    removed_org = next((o for o in evict_save["organisms"] if int(o["id"]) == target_id), None)
    living = [o for o in evict_save["organisms"] if int(o["id"]) != target_id]
    dead = [o for o in evict_save["dead_records"] if int(o["id"]) != target_id]
    if removed_org is not None:
        evict_save["organisms"] = living
        evict_save["dead_records"] = dead
        evict_save["total_deaths"] = int(evict_save["total_deaths"]) + 1
        lin_entry = next(x for x in evict_save["lineages"] if int(x["lineage_id"]) == target_lin_id)
        lin_entry["living_count"] = max(0, int(lin_entry["living_count"]) - 1)
        if lin_entry["living_count"] == 0:
            lin_entry["extinct_tick"] = cur_tick
            lin_entry["last_observed_tick"] = cur_tick
            lin_entry["last_living_org_id"] = None
        # Keep archive previous role counts consistent with post-death state of this synthetic eviction fixture
        if int(removed_org["generation"]) == 1 and str(lin_entry["founder_role"]) in ("herbivore", "omnivore", "carnivore"):
            rname = str(lin_entry["founder_role"])
        else:
            from backend.engine.genetics import Genome, express_phenotype
            rname = express_phenotype(Genome.from_dict(removed_org["genome"])).role
        prev_r = evict_save["lost_ages"]["state_trackers"]["prev_role_counts"]
        prev_r[rname] = max(0, int(prev_r[rname]) - 1)
        restored_evicted = import_simulation_state(evict_save)
        assert len(restored_evicted.world.env.comm.active_signals) == len(
            saved["environment"]["communication_state"]["active_signals"]
        )


def test_lost_ages_extinction_distinction_and_specimen_capture() -> None:
    """Distinguish lineage_extinction from role_extinction and global_extinction with real specimens and no duplicates."""
    eng = SimulationEngine(
        _p2b_cfg(seed=305, pop=24, omni=6, pred=6, dur_tuple=(20, 20, 20, 20))
    )
    w = eng.world
    # Run a few ticks so lineages and morphologies stabilize
    eng.run_ticks(6)

    # Pick one specific herbivore lineage (while other herbivore lineages remain alive)
    herb_orgs = [o for o in w.organisms if o.phenotype.role == "herbivore"]
    assert len({o.lineage_id for o in herb_orgs}) >= 2
    victim_lid = herb_orgs[0].lineage_id
    victim_members = [o for o in w.organisms if o.lineage_id == victim_lid]

    # Induce natural stage-6 senescence/starvation cleanly so _handle_deaths runs authentically
    for o in victim_members:
        o.energy = 0.0
        o.age = int(o.genome.lifespan) + 10
    eng.step_once()

    ext_recs = {r.lineage_id: r for r in w.history_archive.extinct_lineages}
    assert victim_lid in ext_recs
    rec = ext_recs[victim_lid]
    assert rec.extinction_category == "lineage_extinction"
    assert rec.specimen_retained is True
    assert rec.last_organism is not None
    assert rec.last_organism["morphology"] is not None
    assert rec.last_organism["communication"] is not None
    assert rec.first_observed_tick <= rec.last_observed_tick
    assert rec.peak_population >= 1
    assert rec.total_generations >= 1

    # Other herbivores still exist -> MUST NOT emit role_extinction or global_extinction yet
    kinds_so_far = [e.kind for e in w.history_archive.events]
    assert "lineage_extinction" in kinds_so_far
    assert "role_extinction" not in kinds_so_far
    assert "global_extinction" not in kinds_so_far

    # Step more ticks -> verify victim_lid is NEVER recorded a second time
    eng.run_ticks(3)
    assert [r.lineage_id for r in w.history_archive.extinct_lineages].count(victim_lid) == 1

    # Now extinguish ALL carnivores while herbivores/omnivores remain alive -> role_extinction ONLY
    carn_orgs = [o for o in w.organisms if o.phenotype.role == "carnivore"]
    if carn_orgs:
        for o in carn_orgs:
            o.energy = 0.0
            o.age = int(o.genome.lifespan) + 10
        eng.step_once()
        role_evs = [e for e in w.history_archive.events if e.kind == "role_extinction"]
        assert any(e.data.get("role") == "carnivore" for e in role_evs)
        assert "global_extinction" not in [e.kind for e in w.history_archive.events]

    # Finally extinguish every remaining living organism -> global_extinction fires once
    for o in w.organisms:
        o.energy = 0.0
        o.age = int(o.genome.lifespan) + 10
    eng.step_once()
    assert len(w.organisms) == 0
    global_evs = [e for e in w.history_archive.events if e.kind == "global_extinction"]
    assert len(global_evs) == 1
    assert global_evs[0].severity == "extinction"

    # Stepping further in dead world does not emit duplicate global_extinction
    eng.run_ticks(4)
    assert sum(1 for e in w.history_archive.events if e.kind == "global_extinction") == 1


def test_lost_ages_persistence_bounds_migration_and_corruption_rejection() -> None:
    """Verify bounded storage, 4.6.0 canonical parity, 4.5.0 honest migration, and transactional rejection."""
    # Bounded archive check
    arch = WorldHistoryArchive(max_events=60, max_extinct_lineages=25)
    for i in range(1, 90):
        arch.record_event(
            tick=i,
            kind="lineage_emergence",
            severity="normal",
            title=f"E{i}",
            detail=f"Event {i}",
            stellar_era="awakening",
        )
    assert len(arch.events) == 60
    assert arch.events[-1].tick == 89

    # Real sim round-trip + continuation parity
    eng = SimulationEngine(_p2b_cfg(seed=412, pop=34, dur_tuple=(25, 25, 25, 25)))
    eng.run_ticks(45)
    saved = export_simulation_state(eng)
    assert saved["schema_version"] == "4.6.0"
    assert "lost_ages" in saved

    restored = import_simulation_state(saved)
    assert compute_canonical_state_hash(restored) == compute_canonical_state_hash(eng)
    eng.run_ticks(20)
    restored.run_ticks(20)
    assert compute_canonical_state_hash(restored) == compute_canonical_state_hash(eng)

    # Corruption rejection (duplicate lineage_id in lost_ages, peak_population > total_members)
    if saved["lost_ages"]["extinct_lineages"]:
        bad_dup = copy.deepcopy(saved)
        rec0 = copy.deepcopy(bad_dup["lost_ages"]["extinct_lineages"][0])
        bad_dup["lost_ages"]["extinct_lineages"].append(rec0)
        with pytest.raises(SaveValidationError, match="lost_ages"):
            import_simulation_state(bad_dup)

    bad_peak = copy.deepcopy(saved)
    bad_peak["lost_ages"]["extinct_lineages"].append(
        ExtinctLineageRecord(
            lineage_id=99991,
            parent_lineage_id=None,
            founder_role="herbivore",
            strain_id="default",
            first_observed_tick=0,
            last_observed_tick=10,
            peak_population=9,
            peak_population_tick=5,
            total_members=3,
            total_generations=1,
            total_offspring=0,
            cause_of_last_death="starvation",
            stellar_era_at_extinction="awakening",
        ).to_dict()
    )
    with pytest.raises(SaveValidationError, match="peak_population"):
        import_simulation_state(bad_peak)

    # Legitimate 4.5.0 migration must mark migrated_empty=True and MUST NOT fabricate history events
    v45 = copy.deepcopy(saved)
    v45["schema_version"] = "4.5.0"
    v45.pop("lost_ages", None)
    for lin in v45["lineages"]:
        lin.pop("peak_population", None)
        lin.pop("peak_population_tick", None)
        lin.pop("last_observed_tick", None)
        lin.pop("last_living_org_id", None)
    mig = import_simulation_state(v45)
    assert mig.world.history_archive.migrated_empty is True
    assert len(mig.world.history_archive.events) == 0
    assert any("4.5" in w or "Lost Ages" in w for w in mig.migration_warnings)


def test_lost_ages_api_filtering_replay_and_branch_isolation() -> None:
    """Inspect /api/history/lost-ages filtering, replay inspection, and branch fork history isolation."""
    app = create_app()
    client = TestClient(app)

    cfg = _p2b_cfg(seed=515, pop=40, dur_tuple=(20, 20, 20, 20))
    res_reset = client.post("/api/simulation/reset", json={"config": cfg.model_dump()})
    assert res_reset.status_code == 200

    # Advance 45 ticks so checkpoint at T=20/40 and Awakening->Eclipse transition + extinctions occur
    step_res = client.post("/api/simulation/step", json={"ticks": 45})
    assert step_res.status_code == 200

    all_hist = client.get("/api/history/lost-ages").json()
    assert all_hist["tick"] == 45
    assert all_hist["migrated_empty"] is False
    assert all_hist["total_events_recorded"] >= 2
    assert "lineage_extinction" in all_hist["species_vs_lineage_note"]
    assert any(ev["kind"] == "stellar_era" for ev in all_hist["events"])
    assert any(ev["replay_available"] for ev in all_hist["events"])

    # Filter by kind=stellar_era
    era_only = client.get("/api/history/lost-ages?kind=stellar_era").json()
    assert len(era_only["events"]) >= 2
    assert all(ev["kind"] == "stellar_era" for ev in era_only["events"])

    # Pick an available checkpoint and fork a branch via existing /api/replay/restore
    cps = sorted(int(c["tick"]) for c in all_hist["timeline"]["checkpoints"])
    assert cps
    fork_cp = cps[0] if len(cps) == 1 else cps[1]

    inspect_res = client.post("/api/replay/inspect", json={"target_tick": fork_cp})
    assert inspect_res.status_code == 200
    assert inspect_res.json()["target_tick"] == fork_cp

    restore_res = client.post("/api/replay/restore", json={"checkpoint_tick": fork_cp, "branch_seed": 777})
    assert restore_res.status_code == 200

    branched_hist = client.get("/api/history/lost-ages").json()
    assert branched_hist["tick"] == fork_cp
    assert all(ev["tick"] <= fork_cp for ev in branched_hist["events"])
    assert branched_hist["timeline"]["fork_tick"] == fork_cp


def test_p2b_250_tick_smoke_energy_and_chronicle() -> None:
    """Execute a 250-tick multi-era ecosystem smoke run verifying zero energy residual and recorded history."""
    assert RESEARCH_CODE_VERSION == "4.0.0"
    eng = SimulationEngine(_p2b_cfg(seed=616, pop=55, dur_tuple=(50, 50, 50, 50)))
    max_res = 0.0
    for _ in range(250):
        eng.step_once()
        max_res = max(max_res, abs(float(eng.world.last_energy_ledger["energy_residual"])))

    assert max_res < 1e-9
    archive = eng.world.history_archive
    assert archive.migrated_empty is False
    assert archive.peak_population_seen >= 55
    assert any(ev.kind == "stellar_era" and ev.tick > 0 for ev in archive.events)
    assert len(archive.events) >= 4

    saved = export_simulation_state(eng)
    restored = import_simulation_state(saved)
    assert compute_canonical_state_hash(restored) == compute_canonical_state_hash(eng)
    eng.run_ticks(15)
    restored.run_ticks(15)
    assert compute_canonical_state_hash(restored) == compute_canonical_state_hash(eng)
