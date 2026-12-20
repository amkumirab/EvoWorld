"""P1-C (The Living Forms) & P1-B stellar persistence hotfix regression tests."""

from __future__ import annotations

import copy
import pytest

from backend.engine.config import (
    SimulationConfig,
    StellarCycleConfig,
    StellarEraProfile,
)
from backend.engine.simulation import SimulationEngine
from backend.persistence.serializer import (
    SaveValidationError,
    export_simulation_state,
    import_simulation_state,
)
from backend.scenarios.research_runner import compute_canonical_state_hash


def _stellar_sim_cfg(seed: int = 42, fixed_dt: float = 1.0, pop: int = 16) -> SimulationConfig:
    cfg = SimulationConfig(seed=seed, fixed_dt=fixed_dt)
    cfg.world.initial_population = pop
    cfg.world.initial_food = 30
    cfg.stellar_cycle = StellarCycleConfig(
        enabled=True,
        schedule_seed=777,
        duration_variation_fraction=0.0,
        transition_fraction=0.2,
        era_profiles={
            "awakening": StellarEraProfile(
                duration_ticks=60,
                irradiance_multiplier=1.15,
                temperature_offset=2.0,
                productivity_multiplier=1.2,
            ),
            "eclipse": StellarEraProfile(
                duration_ticks=50,
                irradiance_multiplier=0.55,
                temperature_offset=-4.0,
                productivity_multiplier=0.75,
            ),
            "collapse": StellarEraProfile(
                duration_ticks=40,
                irradiance_multiplier=0.35,
                temperature_offset=-8.0,
                productivity_multiplier=0.4,
            ),
            "rebirth": StellarEraProfile(
                duration_ticks=50,
                irradiance_multiplier=0.95,
                temperature_offset=0.5,
                productivity_multiplier=1.05,
            ),
        },
    )
    return cfg


def test_p1c_01_p1b_stellar_state_corruption_rejected_transactionally() -> None:
    """Reproduce and reject P1-B stellar_state corruptions without touching active state."""
    eng = SimulationEngine(_stellar_sim_cfg(seed=42, fixed_dt=1.0, pop=16))
    for _ in range(40):
        eng.step_once()
    saved = export_simulation_state(eng)

    # 1. Reproduced defect: tick=40 accepting stellar_state.elapsed_time = 1_000_000.0
    bad_elapsed = copy.deepcopy(saved)
    bad_elapsed["environment"]["stellar_state"]["elapsed_time"] = 1_000_000.0
    with pytest.raises(SaveValidationError):
        import_simulation_state(bad_elapsed)

    # 2. Reproduced defect: segment to_productivity = 1_000_000.0 (and profile mismatch)
    bad_prod = copy.deepcopy(saved)
    bad_prod["environment"]["stellar_state"]["segments"][0]["to_productivity"] = 1_000_000.0
    with pytest.raises(SaveValidationError):
        import_simulation_state(bad_prod)

    # 3. Profile mismatch within hard bounds (e.g. modified to_irradiance != era_profiles['awakening'])
    bad_prof = copy.deepcopy(saved)
    bad_prof["environment"]["stellar_state"]["segments"][0]["to_irradiance"] = 2.5
    with pytest.raises(SaveValidationError):
        import_simulation_state(bad_prof)

    # 4. Out-of-bounds duration / wrong cycle_number / inconsistent fixed_dt time
    bad_dur = copy.deepcopy(saved)
    bad_dur["environment"]["stellar_state"]["segments"][0]["duration"] = 5.0
    bad_dur["environment"]["stellar_state"]["segments"][0]["end_time"] = 5.0
    with pytest.raises(SaveValidationError):
        import_simulation_state(bad_dur)

    bad_cyc = copy.deepcopy(saved)
    bad_cyc["environment"]["stellar_state"]["segments"][1]["cycle_number"] = 9
    with pytest.raises(SaveValidationError):
        import_simulation_state(bad_cyc)

    # Fixed timestep scaling: elapsed_time must equal tick * fixed_dt (not bare tick when fixed_dt=0.5)
    eng_dt = SimulationEngine(_stellar_sim_cfg(seed=42, fixed_dt=0.5, pop=12))
    for _ in range(20):
        eng_dt.step_once()
    saved_dt = export_simulation_state(eng_dt)
    assert saved_dt["tick"] == 20
    assert saved_dt["environment"]["stellar_state"]["elapsed_time"] == pytest.approx(10.0, abs=1e-9)
    restored_dt = import_simulation_state(saved_dt)
    assert compute_canonical_state_hash(restored_dt) == compute_canonical_state_hash(eng_dt)

    bad_dt_elapsed = copy.deepcopy(saved_dt)
    bad_dt_elapsed["environment"]["stellar_state"]["elapsed_time"] = 20.0
    with pytest.raises(SaveValidationError):
        import_simulation_state(bad_dt_elapsed)

    # 5. Disabled stellar_cycle with polluted elapsed_time or leftover segments/history
    eng_dis = SimulationEngine(SimulationConfig(seed=42))
    eng_dis.world.config.world.initial_population = 12
    eng_dis.step_once()
    saved_dis = export_simulation_state(eng_dis)
    bad_dis_time = copy.deepcopy(saved_dis)
    bad_dis_time["environment"]["stellar_state"]["elapsed_time"] = 100.0
    with pytest.raises(SaveValidationError):
        import_simulation_state(bad_dis_time)

    # 6. Era history tick > world.tick or out-of-order history rejected
    bad_hist = copy.deepcopy(saved)
    bad_hist["environment"]["stellar_state"]["era_history"][0]["tick"] = 999
    with pytest.raises(SaveValidationError):
        import_simulation_state(bad_hist)


import math
import numpy as np
from fastapi.testclient import TestClient

from backend.api.server import create_app
from backend.engine.config import (
    BehaviorConfig,
    EchoFieldConfig,
    EvolutionConfig,
    MorphologyConfig,
    NeuralConfig,
    WorldConfig,
    classify_config_changes,
)
from backend.engine.behavior import capture_perceptions, compute_intentions_and_move, resolve_interactions
from backend.engine.genetics import Genome, create_founder_genome, crossover_genomes, express_phenotype, mutate_genome
from backend.engine.kernel import ComputeConfig
from backend.engine.metabolism import compute_energy_expenditure
from backend.engine.morphology import (
    MorphologyGenotype,
    compute_effective_vision,
    crossover_morphology,
    mutate_morphology,
    sample_founder_morphology,
)
from backend.engine.organism import Organism
from backend.persistence.replay import EvolutionReplayManager
from backend.persistence.serializer import SAVE_SCHEMA_VERSION
from backend.scenarios.generation_benchmark import evaluate_genome_suite
from backend.scenarios.presets import get_scenario_presets
from backend.scenarios.research_runner import (
    RESEARCH_CODE_VERSION,
    classify_artifact_compatibility,
)


def test_p1c_02_disabled_parity_and_isolated_rng_streams() -> None:
    """When morphology.enabled=False, ZERO legacy RNG draws occur and founder/simulation matches identically."""
    cfg_a = SimulationConfig(seed=123)
    cfg_a.world.initial_population = 20
    cfg_a.morphology = MorphologyConfig(enabled=False)

    cfg_b = SimulationConfig(seed=123)
    cfg_b.world.initial_population = 20
    cfg_b.morphology = MorphologyConfig(enabled=True, init_mode="balanced_variation")

    eng_a = SimulationEngine(cfg_a, auto_checkpoints=False)
    eng_b = SimulationEngine(cfg_b, auto_checkpoints=False)

    # All 17 physical founder genes, positions, terrain, foods remain bit-identical across disabled vs enabled!
    assert eng_a.world.initialization_manifest["physical_founders_hash"] != ""
    for oa, ob in zip(eng_a.world.organisms, eng_b.world.organisms):
        assert oa.genome.as_array().tolist() == ob.genome.as_array().tolist()
        assert oa.x == ob.x and oa.y == ob.y
        assert oa.genome.morphology is None
        assert ob.genome.morphology is not None
        assert 0.0 <= ob.genome.morphology.ocular_crest <= 1.0
        assert 0.0 <= ob.genome.morphology.chitin_shell <= 1.0
        assert 0.0 <= ob.genome.morphology.thermal_mantle <= 1.0

    # Two disabled runs produce exact identical hashes across 40 ticks
    eng_a2 = SimulationEngine(cfg_a, auto_checkpoints=False)
    eng_a.run_ticks(40)
    eng_a2.run_ticks(40)
    assert compute_canonical_state_hash(eng_a) == compute_canonical_state_hash(eng_a2)
    for o in eng_a.world.organisms:
        assert o.genome.morphology is None
        assert o.phenotype.morphology_maintenance_cost == 0.0


def test_p1c_03_to_06_deterministic_init_bounded_ops_and_asexual_sexual_inheritance() -> None:
    """Deterministic init, zero/max boundaries, bounded mutation/crossover, asexual & sexual inheritance."""
    m_cfg = MorphologyConfig(enabled=True, init_mode="balanced_variation", init_mean=0.32, init_std=0.12)
    r1 = np.random.Generator(np.random.PCG64(99))
    r2 = np.random.Generator(np.random.PCG64(99))
    m1 = sample_founder_morphology(r1, m_cfg)
    m2 = sample_founder_morphology(r2, m_cfg)
    assert m1 == m2

    zero_cfg = MorphologyConfig(enabled=True, init_mode="zero")
    mz = sample_founder_morphology(r1, zero_cfg)
    assert mz == MorphologyGenotype(0.0, 0.0, 0.0)

    # Boundary mutations clamp strictly to [0.0, 1.0]
    for _ in range(40):
        mut_z, _ = mutate_morphology(MorphologyGenotype(0.0, 1.0, 0.5), r1, mutation_rate=1.0, mutation_strength=0.6)
        assert 0.0 <= mut_z.ocular_crest <= 1.0
        assert 0.0 <= mut_z.chitin_shell <= 1.0
        assert 0.0 <= mut_z.thermal_mantle <= 1.0

    # Crossover between (0, 1, 0.2) and (1, 0, 0.8) stays bounded
    cx = crossover_morphology(MorphologyGenotype(0.0, 1.0, 0.2), MorphologyGenotype(1.0, 0.0, 0.8), r1, 0.7)
    assert 0.0 <= cx.ocular_crest <= 1.0
    assert 0.0 <= cx.chitin_shell <= 1.0
    assert 0.2 <= cx.thermal_mantle <= 0.8

    # Asexual & sexual reproduction inside SimulationEngine inherit & mutate heritable morphology
    for rmode in ("asexual", "sexual"):
        cfg = SimulationConfig(seed=44)
        cfg.world.initial_population = 18
        cfg.evolution = EvolutionConfig(reproduction_mode=rmode, maturity_age=10, mutation_rate=0.4, mutation_strength=0.15)
        cfg.morphology = MorphologyConfig(enabled=True, frozen=False, init_mode="uniform")
        eng = SimulationEngine(cfg, auto_checkpoints=False)
        for o in eng.world.organisms:
            o.age = 20
            o.energy = o.phenotype.max_energy
        eng.run_ticks(12)
        children = [o for o in eng.world.organisms if o.generation >= 2]
        assert len(children) >= 1
        for c in children:
            assert c.genome.morphology is not None
            assert len(c.parent_ids) == (2 if rmode == "sexual" else 1)


def test_p1c_07_to_12_functional_organs_and_tradeoffs() -> None:
    """Verify Ocular Crest, Chitin Shell, Thermal Mantle real mechanics and mandatory metabolic costs."""
    m_cfg = MorphologyConfig(enabled=True)
    grng = np.random.Generator(np.random.PCG64(7))
    base_g = create_founder_genome(grng, role="herbivore", morphology_cfg=MorphologyConfig(enabled=False))

    g_zero = Genome.from_dict({**base_g.to_dict(), "morphology": {"ocular_crest": 0.0, "chitin_shell": 0.0, "thermal_mantle": 0.0}})
    g_oc = Genome.from_dict({**base_g.to_dict(), "morphology": {"ocular_crest": 1.0, "chitin_shell": 0.0, "thermal_mantle": 0.0}})
    g_ch = Genome.from_dict({**base_g.to_dict(), "morphology": {"ocular_crest": 0.0, "chitin_shell": 1.0, "thermal_mantle": 0.0}})
    g_th = Genome.from_dict({**base_g.to_dict(), "morphology": {"ocular_crest": 0.0, "chitin_shell": 0.0, "thermal_mantle": 1.0}})

    # Ocular Crest: bright condition = zero bonus + real maintenance cost; dim condition = extended sensing
    v_base = g_zero.vision_radius
    v_oc_bright = compute_effective_vision(v_base, g_oc.morphology, effective_illumination=1.05, cfg=m_cfg)
    v_oc_dim = compute_effective_vision(v_base, g_oc.morphology, effective_illumination=0.10, cfg=m_cfg)
    assert v_oc_bright == pytest.approx(v_base, abs=1e-9)
    assert v_oc_dim > v_base * 1.25

    # Real world perception integration: place food between v_base and v_oc_dim in dim lighting
    cfg_dim = SimulationConfig(seed=11)
    cfg_dim.world = WorldConfig(width=400.0, height=400.0, initial_population=0, initial_predators=0, initial_omnivores=0, initial_food=0, food_regeneration_rate=0.0)
    cfg_dim.environment.terrain_enabled = False
    cfg_dim.environment.day_night_cycle_enabled = True
    cfg_dim.morphology = m_cfg
    eng_dim = SimulationEngine(cfg_dim, custom_founders=[(g_zero, 180.0, 200.0), (g_oc, 220.0, 200.0)], auto_checkpoints=False)
    eng_dim.world.env.daylight = 0.15
    eng_dim.world.env._effective_illumination = 0.15
    eng_dim.world.env.spawn_food_at(180.0, 200.0 + v_base + 12.0)
    eng_dim.world.env.spawn_food_at(220.0, 200.0 + v_base + 12.0)
    eng_dim.world.env.food_index.rebuild(eng_dim.world.env.foods)
    snaps = capture_perceptions(eng_dim.world.organisms, eng_dim.world.org_index, eng_dim.world.env, morphology_cfg=m_cfg)
    o0, o1 = eng_dim.world.organisms
    assert snaps[o0.id].food_x is None
    assert snaps[o1.id].food_x is not None

    # Bright-light sensing trade-off: g_oc pays strictly more energy/tick than g_zero while gaining 0 vision
    o0.vx = o0.vy = o1.vx = o1.vy = 0.0
    assert compute_energy_expenditure(o1, o1.phenotype.thermal_optimum, cfg_dim) > compute_energy_expenditure(o0, o0.phenotype.thermal_optimum, cfg_dim)

    # Chitin Shell: higher armor, strictly < 1.0 (no invulnerability), slower speed & higher move cost + combat proof
    p_zero = express_phenotype(g_zero, m_cfg)
    p_ch = express_phenotype(g_ch, m_cfg)
    assert p_zero.armor_reduction < p_ch.armor_reduction < 0.70
    assert 0.0 < p_ch.max_speed < p_zero.max_speed
    assert p_ch.movement_cost_factor > p_zero.movement_cost_factor
    assert p_ch.morphology_maintenance_cost > 0.0

    # Real combat encounter damage difference
    pred_g = create_founder_genome(grng, role="carnivore", morphology_cfg=MorphologyConfig(enabled=False))
    eng_c1 = SimulationEngine(cfg_dim, custom_founders=[(pred_g, 200.0, 200.0), (g_zero, 203.0, 200.0)], auto_checkpoints=False)
    eng_c2 = SimulationEngine(cfg_dim, custom_founders=[(Genome.from_dict(pred_g.to_dict()), 200.0, 200.0), (g_ch, 203.0, 200.0)], auto_checkpoints=False)
    for e_sim in (eng_c1, eng_c2):
        pr, tg = e_sim.world.organisms
        h_before = tg.health
        resolve_interactions(e_sim.world.organisms, e_sim.world.org_index, e_sim.world.env, e_sim.config, {pr.id: True, tg.id: False}, 1, e_sim.world.streams.behavior)
        tg.energy = h_before - tg.health  # temporarily record damage suffered cleanly in local assert
    assert eng_c2.world.organisms[1].energy < eng_c1.world.organisms[1].energy

    # Thermal Mantle: extends thermal_tolerance_width, cuts stress outside base range, costs maintenance inside neutral zone
    p_th = express_phenotype(g_th, m_cfg)
    assert p_th.thermal_tolerance_width > p_zero.thermal_tolerance_width
    assert p_th.morphology_maintenance_cost > 0.0
    o_zero_t = Organism.create(1, 50.0, 50.0, g_zero, 80.0, morphology_cfg=m_cfg)
    o_th_t = Organism.create(2, 50.0, 50.0, g_th, 80.0, morphology_cfg=m_cfg)
    t_neutral = p_zero.thermal_optimum
    t_extreme = p_zero.thermal_optimum - (p_zero.thermal_tolerance_width + 7.5)
    assert compute_energy_expenditure(o_th_t, t_neutral, cfg_dim) > compute_energy_expenditure(o_zero_t, t_neutral, cfg_dim)
    assert compute_energy_expenditure(o_th_t, t_extreme, cfg_dim) < compute_energy_expenditure(o_zero_t, t_extreme, cfg_dim)


def test_p1c_13_to_19_conservation_kernel_parity_save_replay_frozen_and_migration() -> None:
    """Energy residual < 1e-9, reference vs v4_fast parity, 4.4.0 save/load, replay/branch, 4.3.0 migration, frozen mode."""
    cfg = SimulationConfig(seed=303)
    cfg.world = WorldConfig(initial_population=24, initial_predators=4, initial_omnivores=4, initial_food=80, carrying_capacity_soft=60, max_population=80)
    cfg.echo_field = EchoFieldConfig(enabled=True)
    cfg.stellar_cycle = StellarCycleConfig(
        enabled=True,
        era_profiles={
            "awakening": StellarEraProfile(duration_ticks=25, irradiance_multiplier=1.1, temperature_offset=2.0, productivity_multiplier=1.2),
            "eclipse": StellarEraProfile(duration_ticks=25, irradiance_multiplier=0.35, temperature_offset=-6.0, productivity_multiplier=0.6),
            "collapse": StellarEraProfile(duration_ticks=25, irradiance_multiplier=0.2, temperature_offset=-10.0, productivity_multiplier=0.3),
            "rebirth": StellarEraProfile(duration_ticks=25, irradiance_multiplier=0.9, temperature_offset=0.0, productivity_multiplier=1.0),
        },
    )
    cfg.morphology = MorphologyConfig(enabled=True, init_mode="balanced_variation")
    cfg.behavior = BehaviorConfig(brain_mode="neural")
    cfg.neural = NeuralConfig(architecture="recurrent", memory_size=2, connection_evolution=True)

    eng_ref = SimulationEngine(cfg, auto_checkpoints=True, checkpoint_interval=25, compute_config=ComputeConfig.reference())
    eng_fast = SimulationEngine(cfg, auto_checkpoints=False, compute_config=ComputeConfig.v4_fast())

    max_res = 0.0
    for _ in range(60):
        eng_ref.step_once()
        eng_fast.step_once()
        max_res = max(max_res, abs(float(eng_ref.world.last_energy_ledger["energy_residual"])))
        max_res = max(max_res, abs(float(eng_fast.world.last_energy_ledger["energy_residual"])))
    assert max_res < 1e-9
    # Biological parity across reference & v4_fast (note compute_config metadata differs cleanly)
    assert len(eng_ref.world.organisms) == len(eng_fast.world.organisms)
    assert [o.id for o in eng_ref.world.organisms] == [o.id for o in eng_fast.world.organisms]
    assert [round(o.x, 4) for o in eng_ref.world.organisms] == [round(o.x, 4) for o in eng_fast.world.organisms]

    # Save / restore determinism on current schema
    saved = export_simulation_state(eng_ref)
    assert saved["schema_version"] == SAVE_SCHEMA_VERSION == "4.6.0"
    restored = import_simulation_state(saved)
    assert compute_canonical_state_hash(restored) == compute_canonical_state_hash(eng_ref)
    eng_ref.run_ticks(20)
    restored.run_ticks(20)
    assert compute_canonical_state_hash(restored) == compute_canonical_state_hash(eng_ref)

    # Replay reconstruction matches live state & corrupted morphology save rejected
    snap = eng_ref.replay.snapshot_for_replay(40)
    rep_state = EvolutionReplayManager.replay_snapshot_to_tick(snap)
    assert rep_state["target_tick"] == 40
    assert rep_state["frame"]["tick"] == 40
    assert len(rep_state["frame"]["organisms"]) >= 1
    first_oid = rep_state["frame"]["organisms"][0]["id"]
    assert rep_state["organisms_detail"][first_oid]["morphology"]["enabled"] is True

    bad_morph_range = copy.deepcopy(saved)
    bad_morph_range["organisms"][0]["genome"]["morphology"]["chitin_shell"] = 1.5
    with pytest.raises(SaveValidationError):
        import_simulation_state(bad_morph_range)

    bad_missing_morph = copy.deepcopy(saved)
    bad_missing_morph["organisms"][0]["genome"]["morphology"] = None
    with pytest.raises(SaveValidationError, match="morphology"):
        import_simulation_state(bad_missing_morph)

    bad_missing_stream = copy.deepcopy(saved)
    bad_missing_stream["rng_streams"].pop("morphology")
    with pytest.raises(SaveValidationError, match="rng_streams"):
        import_simulation_state(bad_missing_stream)

    # Historical 4.3.0 migration keeps morphology disabled and is rejected if morphology.enabled=True
    cfg_43 = SimulationConfig(seed=9)
    cfg_43.world.initial_population = 10
    eng_43_base = SimulationEngine(cfg_43, auto_checkpoints=False)
    eng_43_base.run_ticks(5)
    leg_43 = export_simulation_state(eng_43_base)
    leg_43["schema_version"] = "4.3.0"
    leg_43["rng_streams"].pop("morphology", None)
    mig_ok = import_simulation_state(leg_43)
    assert mig_ok.config.morphology.enabled is False
    # Idempotent save-load-resave
    resaved_44 = export_simulation_state(mig_ok)
    assert compute_canonical_state_hash(import_simulation_state(resaved_44)) == compute_canonical_state_hash(mig_ok)

    leg_43_bad = copy.deepcopy(leg_43)
    leg_43_bad["config"]["morphology"]["enabled"] = True
    with pytest.raises(SaveValidationError, match="4.4.0 morphology"):
        import_simulation_state(leg_43_bad)

    # Config change classification: morphology.enabled / costs require reset; frozen / mutation_rate are next_tick
    cfg_m1 = SimulationConfig(seed=1, morphology=MorphologyConfig(enabled=True, frozen=False))
    cfg_m2 = SimulationConfig(seed=1, morphology=MorphologyConfig(enabled=True, frozen=True, mutation_rate=0.4))
    diff_live = classify_config_changes(cfg_m1, cfg_m2)
    assert diff_live["reset_required"] == []
    assert "morphology.frozen" in diff_live["next_tick"]
    cfg_m3 = SimulationConfig(seed=1, morphology=MorphologyConfig(enabled=False))
    diff_rst = classify_config_changes(cfg_m1, cfg_m3)
    assert "morphology.enabled" in diff_rst["reset_required"]

    # Frozen morphology asexual clonal fidelity
    cfg_fr = SimulationConfig(seed=55)
    cfg_fr.world.initial_population = 12
    cfg_fr.evolution = EvolutionConfig(reproduction_mode="asexual", maturity_age=10, mutation_rate=0.5, mutation_strength=0.25)
    cfg_fr.morphology = MorphologyConfig(enabled=True, frozen=True, init_mode="uniform")
    eng_fr = SimulationEngine(cfg_fr, auto_checkpoints=False)
    for o in eng_fr.world.organisms:
        o.age = 15
        o.energy = o.phenotype.max_energy
    eng_fr.run_ticks(8)
    parents_map = {o.id: o.genome.morphology for o in eng_fr.world.organisms + list(eng_fr.world.dead_records)}
    children_fr = [o for o in eng_fr.world.organisms if o.generation >= 2]
    assert len(children_fr) >= 1
    for c in children_fr:
        assert c.genome.morphology == parents_map[c.parent_ids[0]]


def test_p1c_20_presets_inspector_benchmarks_and_p1b_readonly_provenance() -> None:
    """Preset #10 exists, API inspector returns lineage morphology cleanly, benchmarks work, P1-B is read-only."""
    presets = get_scenario_presets()
    assert "echoes_living_forms" in presets
    assert "dying_star_echoes" in presets
    assert presets["echoes_living_forms"].config.morphology.enabled is True

    app = create_app()
    with TestClient(app) as client:
        r_res = client.post("/api/simulation/reset", json={"scenario_id": "echoes_living_forms"})
        assert r_res.status_code == 200
        step_r = client.post("/api/simulation/step", json={"ticks": 15})
        assert step_r.status_code == 200
        oid = step_r.json()["organisms"][0]["id"]
        insp = client.get(f"/api/organisms/{oid}")
        assert insp.status_code == 200
        data = insp.json()
        assert data["morphology"]["enabled"] is True
        assert set(data["morphology"]["genotype"].keys()) == {"ocular_crest", "chitin_shell", "thermal_mantle"}
        assert "lineage_history" in data["morphology"]

        # Transactionally invalid live_config (e.g. toggling morphology.enabled) rejected without mutating state
        cfg_cur = client.get("/api/simulation/config").json()
        cfg_bad = copy.deepcopy(cfg_cur)
        cfg_bad["morphology"]["enabled"] = False
        r_patch = client.put("/api/simulation/config", json=cfg_bad)
        assert r_patch.status_code in (400, 409)
        assert client.get("/api/simulation/config").json()["morphology"]["enabled"] is True

    # Benchmark suite supports Living Forms genomes cleanly
    rng = np.random.Generator(np.random.PCG64(77))
    ncfg = NeuralConfig()
    mcfg = MorphologyConfig(enabled=True)
    g = create_founder_genome(rng, role="herbivore", neural_enabled=True, neural_cfg=ncfg, neural_rng=rng, morphology_cfg=mcfg, morphology_rng=rng)
    res = evaluate_genome_suite(g, brain_mode="neural", neural_cfg=ncfg, eval_seed=9001, max_ticks_per_trial=40, morphology_cfg=mcfg)
    assert 0.0 <= res["energy_efficiency"] <= 1.0

    # P1-B fingerprint registered read-only in P1-C
    p1b_fp = "338bd735e7520bbf1ea8405d427dad4db42a56fadc526002c52550367ad9f769"
    cls_p1b = classify_artifact_compatibility(
        artifact_kind="campaign",
        code_version="4.0.0-p1b.0",
        provenance={
            "code_version": "4.0.0-p1b.0",
            "source_fingerprint": p1b_fp,
            "python_version": "3.12.10",
            "numpy_version": "2.5.5",
        },
        has_manifest_sha256=True,
        raw_status="completed",
    )
    assert cls_p1b["integrity_status"] == "verified_historical_readonly"
    assert cls_p1b["compatible_for_resume"] is False
    assert RESEARCH_CODE_VERSION == "4.0.0"
