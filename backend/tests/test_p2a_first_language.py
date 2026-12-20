"""Comprehensive regression & scientific integrity suite for EvoWorld P2-A: The First Language."""

from __future__ import annotations

import copy
from pathlib import Path
import random

from fastapi.testclient import TestClient
import numpy as np
from pydantic import ValidationError
import pytest

from backend.api.server import create_app
from backend.engine.communication import (
    CommunicationField,
    CommunicationGenotype,
    SignalPulse,
    compute_emission_energy_cost,
    compute_sensory_maintenance_cost,
    crossover_communication,
    mutate_communication,
    sample_founder_communication,
)
from backend.engine.config import (
    BehaviorConfig,
    CommunicationConfig,
    EchoFieldConfig,
    EvolutionConfig,
    MorphologyConfig,
    NeuralConfig,
    SimulationConfig,
    StellarCycleConfig,
    WorldConfig,
    classify_config_changes,
    effective_neural_dims,
)
from backend.engine.genetics import Genome, create_founder_genome, neural_weight_count
from backend.engine.kernel import ComputeConfig
from backend.engine.neural_brain import (
    NeuralBrain,
    migrate_neural_weights_to_comm_v1,
    neural_io_labels,
)
from backend.engine.simulation import SimulationEngine
from backend.persistence.replay import EvolutionReplayManager
from backend.persistence.serializer import (
    SAVE_SCHEMA_VERSION,
    SaveValidationError,
    export_simulation_state,
    import_simulation_state,
)
from backend.scenarios.generation_benchmark import evaluate_genome_suite
from backend.scenarios.presets import get_scenario_presets
from backend.scenarios.research_runner import (
    RESEARCH_CODE_VERSION,
    classify_artifact_compatibility,
    compute_canonical_state_hash,
)


def _comm_cfg(
    *,
    seed: int = 101,
    comm_enabled: bool = True,
    reception_enabled: bool = True,
    frozen: bool = False,
    architecture: str = "recurrent",
    memory_size: int = 2,
    connection_evolution: bool = True,
    pop: int = 24,
) -> SimulationConfig:
    return SimulationConfig(
        seed=seed,
        world=WorldConfig(
            width=480.0,
            height=480.0,
            initial_population=pop,
            initial_predators=4,
            initial_omnivores=4,
            initial_food=90,
            max_food=180,
            carrying_capacity_soft=80,
            max_population=120,
            food_regeneration_rate=1.8,
        ),
        behavior=BehaviorConfig(brain_mode="neural"),
        neural=NeuralConfig(
            architecture=architecture,  # type: ignore[arg-type]
            init_mode="behavior_informed",
            memory_size=memory_size,
            connection_evolution=connection_evolution,
            hidden_size=12,
        ),
        echo_field=EchoFieldConfig(enabled=True),
        stellar_cycle=StellarCycleConfig(enabled=True),
        morphology=MorphologyConfig(enabled=True),
        communication=CommunicationConfig(
            enabled=comm_enabled,
            reception_enabled=reception_enabled,
            frozen=frozen,
            transmission_radius=120.0,
            signal_duration_ticks=4,
            max_intensity=1.0,
            attenuation_power=1.5,
            emission_threshold=0.45,
            emission_energy_cost=0.12,
            sensory_maintenance_cost=0.015,
            max_active_signals=200,
        ),
    )


def test_p2a_01_rule_based_rejection_and_disabled_legacy_parity() -> None:
    """Rule-based + communication is rejected explicitly; disabled comm keeps physical founders & RNG untouched."""
    with pytest.raises(ValidationError, match="neural"):
        SimulationConfig(
            behavior=BehaviorConfig(brain_mode="rule_based"),
            communication=CommunicationConfig(enabled=True),
        )

    cfg_off = _comm_cfg(seed=77, comm_enabled=False, pop=20)
    cfg_on = _comm_cfg(seed=77, comm_enabled=True, pop=20)

    e_off = SimulationEngine(cfg_off, auto_checkpoints=False)
    e_on = SimulationEngine(cfg_on, auto_checkpoints=False)

    # Disabled communication leaves communication RNG stream untouched and physical founders identical
    assert (
        e_off.world.initialization_manifest["physical_founders_hash"]
        == e_on.world.initialization_manifest["physical_founders_hash"]
    )
    assert e_off.world.streams.communication.bit_generator.state == (
        e_off.world.streams.from_seed(77).communication.bit_generator.state
    )
    assert effective_neural_dims(cfg_off.neural, cfg_off.communication) == (18, 6, "core_v1")
    assert effective_neural_dims(cfg_on.neural, cfg_on.communication) == (21, 7, "comm_ext_v1")

    e_off.run_ticks(20)
    assert e_off.world.env.comm.total_signals_emitted == 0
    assert len(e_off.world.env.comm.active_signals) == 0
    assert all(o.genome.communication is None for o in e_off.world.organisms)


def test_p2a_02_signal_field_attenuation_expiry_self_exclusion_and_ordering() -> None:
    """Attenuation monotonically decays with distance & age, excludes self, bounds active cap, and is order-invariant."""
    cfg = CommunicationConfig(
        enabled=True,
        reception_enabled=True,
        transmission_radius=100.0,
        signal_duration_ticks=3,
        max_intensity=1.0,
        attenuation_power=1.5,
        max_active_signals=50,
        init_gain_mean=1.0,
    )
    field_a = CommunicationField(cfg=cfg)
    field_b = CommunicationField(cfg=cfg)

    batch = [
        (oid, oid, 200.0, 200.0, 0.5 + 0.005 * (oid % 50), 100.0)
        for oid in range(1, 56)
    ]
    shuffled = list(batch)
    random.Random(13).shuffle(shuffled)

    field_a.age_and_publish(batch, current_tick=1)
    field_b.age_and_publish(shuffled, current_tick=1)

    # max_active_signals=50 caps both identically in sorted emitter_id order (kept last 50: emitters 6..55)
    assert [s.emitter_id for s in field_a.active_signals] == list(range(6, 56))
    assert [s.emitter_id for s in field_b.active_signals] == list(range(6, 56))
    assert [s.to_dict() for s in field_a.active_signals] == [s.to_dict() for s in field_b.active_signals]

    # Single signal near listener to verify distance attenuation, temporal decay, and strict self-exclusion
    f_one = CommunicationField(cfg=CommunicationConfig(enabled=True, transmission_radius=100.0, signal_duration_ticks=3))
    f_one.age_and_publish([(10, 10, 100.0, 100.0, 0.8, 100.0)], current_tick=1)
    recv_gen = CommunicationGenotype(emission_gain=0.5, receiver_gain=0.8, range_investment=0.5)

    # Emitter itself hears zero even at distance 0
    s_self, dx_self, dy_self, h_self = f_one.observe_for_organism(10, 100.0, 100.0, recv_gen)
    assert h_self == 0 and s_self == 0.0 and dx_self == 0.0 and dy_self == 0.0

    # Near listener hears stronger than far listener; outside radius hears 0; direction points +X toward emitter at (100,100) from (70,100)
    s_near, dx_near, dy_near, h_near = f_one.observe_for_organism(20, 70.0, 100.0, recv_gen)
    s_far, _, _, h_far = f_one.observe_for_organism(20, 30.0, 100.0, recv_gen)
    s_out, _, _, h_out = f_one.observe_for_organism(20, 250.0, 100.0, recv_gen)
    assert h_near == 1 and h_far == 1 and h_out == 0
    assert s_near > s_far > 0.0 and s_out == 0.0
    assert dx_near > 0.0 and abs(dy_near) < 1e-9

    # Temporal decay across subsequent ticks then complete expiry
    f_one.age_and_publish((), current_tick=2)
    s_t2, _, _, _ = f_one.observe_for_organism(20, 70.0, 100.0, recv_gen)
    assert 0.0 < s_t2 < s_near
    f_one.age_and_publish((), current_tick=3)
    s_t3, _, _, _ = f_one.observe_for_organism(20, 70.0, 100.0, recv_gen)
    assert 0.0 < s_t3 < s_t2
    f_one.age_and_publish((), current_tick=4)
    assert len(f_one.active_signals) == 0


def test_p2a_03_conserved_energy_suppression_inheritance_and_frozen_control() -> None:
    """Signal emission + sensory maintenance obey conservation (<1e-9), suppress low energy, and inherit cleanly."""
    cfg = _comm_cfg(seed=202, comm_enabled=True, pop=26)
    cfg.communication.emission_threshold = 0.0  # force neural emitters every tick to exercise emission, cap, and suppression
    cfg.communication.emission_energy_cost = 0.25
    cfg.communication.sensory_maintenance_cost = 0.02

    eng_ref = SimulationEngine(cfg, auto_checkpoints=False, compute_config=ComputeConfig.reference())
    eng_fast = SimulationEngine(cfg, auto_checkpoints=False, compute_config=ComputeConfig.v4_fast())

    max_res = 0.0
    total_comm_e = 0.0
    for _ in range(35):
        eng_ref.step_once()
        eng_fast.step_once()
        max_res = max(max_res, abs(float(eng_ref.world.last_energy_ledger["energy_residual"])))
        max_res = max(max_res, abs(float(eng_fast.world.last_energy_ledger["energy_residual"])))
        total_comm_e += float(eng_ref.world.last_energy_ledger["communication_energy_spent"])

    assert max_res < 1e-9
    assert eng_ref.world.env.comm.total_signals_emitted > 0
    assert eng_ref.world.env.comm.total_signal_receptions > 0
    assert total_comm_e > 0.0
    assert eng_ref.world.compute_config != eng_fast.world.compute_config
    assert [o.id for o in eng_ref.world.organisms] == [o.id for o in eng_fast.world.organisms]
    assert [round(o.x, 4) for o in eng_ref.world.organisms] == [round(o.x, 4) for o in eng_fast.world.organisms]
    assert [o.signals_emitted_count for o in eng_ref.world.organisms] == [
        o.signals_emitted_count for o in eng_fast.world.organisms
    ]

    # Force low-energy condition on a single organism to verify emission suppression & conservation
    low_cfg = _comm_cfg(seed=303, comm_enabled=True, pop=6)
    low_cfg.communication.emission_threshold = 0.0
    low_cfg.communication.emission_energy_cost = 5.0
    eng_low = SimulationEngine(low_cfg, auto_checkpoints=False)
    for o in eng_low.world.organisms:
        o.energy = 0.05
    eng_low.step_once()
    assert abs(float(eng_low.world.last_energy_ledger["energy_residual"])) < 1e-9
    assert eng_low.world.env.comm.total_suppressed_emissions > 0
    assert all(o.energy >= 0.0 for o in eng_low.world.organisms)

    # Sexual crossover, mutation bounds, and frozen clonal fidelity
    rng = np.random.Generator(np.random.PCG64(55))
    pa = CommunicationGenotype(0.9, 0.2, 0.7)
    pb = CommunicationGenotype(0.1, 0.8, 0.3)
    child_g = crossover_communication(pa, pb, rng)
    assert 0.0 <= child_g.emission_gain <= 1.0
    mut_g, mut_cnt = mutate_communication(child_g, rng, mutation_rate=1.0, mutation_strength=0.3)
    assert mut_cnt >= 0
    assert 0.0 <= mut_g.receiver_gain <= 1.0
    fr_g, fr_cnt = mutate_communication(pa, rng, mutation_rate=1.0, mutation_strength=0.5, frozen=True)
    assert fr_cnt == 0 and fr_g == pa

    # Sensory cost is zero when reception_enabled=False
    cfg_no_recv = CommunicationConfig(enabled=True, reception_enabled=False, sensory_maintenance_cost=0.1)
    assert compute_sensory_maintenance_cost(pa, cfg_no_recv) == 0.0
    assert compute_emission_energy_cost(0.8, 80.0, cfg_no_recv) > 0.0


def test_p2a_04_neural_topology_migration_save_load_replay_and_validation() -> None:
    """Verify neural migration helper, 4.5.0 save/restore canonical parity, 4.4.0 migration, replay & corruption rejection."""
    ncfg = NeuralConfig(architecture="recurrent", memory_size=2, hidden_size=12, connection_evolution=True)
    ccfg_off = CommunicationConfig(enabled=False)
    ccfg_on = CommunicationConfig(enabled=True)
    rng = np.random.Generator(np.random.PCG64(19))
    g_core = create_founder_genome(
        rng, role="herbivore", neural_enabled=True, neural_cfg=ncfg, neural_rng=rng, comm_cfg=ccfg_off
    )
    assert g_core.neural_weights is not None
    w_comm, m_comm = migrate_neural_weights_to_comm_v1(
        g_core.neural_weights, g_core.neural_mask, ncfg
    )
    assert len(w_comm) == neural_weight_count(ncfg, comm_cfg=ccfg_on)
    assert m_comm is not None and len(m_comm) == len(w_comm)

    # Zero-signal input preserves identical core motor outputs after topology expansion
    b_core = NeuralBrain.from_flat_weights(g_core.neural_weights, ncfg, g_core.neural_mask, comm_cfg=ccfg_off)
    b_comm = NeuralBrain.from_flat_weights(w_comm, ncfg, m_comm, comm_cfg=ccfg_on)
    core_in = np.array(
        [0.6, 0.9, 0.2, 0.4, -0.3, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1, 0.0, 0.5],
        dtype=np.float64,
    )
    out_core = b_core.forward(core_in)
    out_comm = b_comm.forward(np.concatenate([core_in, np.array([0.0, 0.0, 0.0], dtype=np.float64)]))
    assert len(out_comm) == 7
    assert np.allclose(out_core, out_comm[:6], atol=1e-12)
    in_labels, out_labels = neural_io_labels(ncfg, comm_cfg=ccfg_on)
    assert len(in_labels) == 21 and "signal_intensity" in in_labels
    assert len(out_labels) == 7 and out_labels[-1] == "signal_emit"

    # Full 4.5.0 save/load deterministic continuation & replay branching
    cfg = _comm_cfg(seed=404, comm_enabled=True, pop=22)
    cfg.communication.emission_threshold = 0.2
    eng = SimulationEngine(cfg, auto_checkpoints=True, checkpoint_interval=10, compute_config=ComputeConfig.v4_fast())
    eng.run_ticks(25)
    saved = export_simulation_state(eng)
    assert saved["schema_version"] == SAVE_SCHEMA_VERSION == "4.6.0"
    restored = import_simulation_state(saved)
    assert compute_canonical_state_hash(restored) == compute_canonical_state_hash(eng)
    eng.run_ticks(15)
    restored.run_ticks(15)
    assert compute_canonical_state_hash(restored) == compute_canonical_state_hash(eng)

    rep_snap = eng.replay.snapshot_for_replay(20)
    replayed = EvolutionReplayManager.replay_snapshot_to_tick(rep_snap)
    assert replayed["target_tick"] == 20
    assert replayed["frame"]["environment"]["communication_summary"]["enabled"] is True

    # Transactional rejection of corrupt communication state / ownership / missing stream
    bad_rng = copy.deepcopy(saved)
    bad_rng["rng_streams"].pop("communication")
    with pytest.raises(SaveValidationError, match="rng_streams"):
        import_simulation_state(bad_rng)

    bad_neg = copy.deepcopy(saved)
    bad_neg["organisms"][0]["signals_emitted_count"] = -3
    with pytest.raises(SaveValidationError, match="communication counters"):
        import_simulation_state(bad_neg)

    bad_pulse = copy.deepcopy(saved)
    bad_pulse["environment"]["communication_state"]["active_signals"] = [
        {
            "id": 999999,
            "emitter_id": bad_pulse["next_org_id"] + 5,
            "emitter_lineage_id": 1,
            "x": 50.0,
            "y": 50.0,
            "intensity": 0.5,
            "radius": 60.0,
            "emitted_tick": bad_pulse["tick"],
            "duration": 4,
            "remaining_ticks": 3,
        }
    ]
    with pytest.raises(SaveValidationError, match="communication_state"):
        import_simulation_state(bad_pulse)

    # Historical 4.4.0 save migration keeps communication disabled deterministically and rejects enabling comm
    cfg_44 = _comm_cfg(seed=88, comm_enabled=False, pop=12)
    eng_44 = SimulationEngine(cfg_44, auto_checkpoints=False)
    eng_44.run_ticks(6)
    s44 = export_simulation_state(eng_44)
    s44["schema_version"] = "4.4.0"
    s44["rng_streams"].pop("communication", None)
    s44["environment"].pop("communication_state", None)
    mig = import_simulation_state(s44)
    assert mig.config.communication.enabled is False
    assert any("communication" in w.lower() for w in mig.migration_warnings)
    # Idempotent resave upgrades to 4.5.0
    resaved = export_simulation_state(mig)
    assert resaved["schema_version"] == "4.6.0"
    assert compute_canonical_state_hash(import_simulation_state(resaved)) == compute_canonical_state_hash(mig)

    s44_bad = copy.deepcopy(s44)
    s44_bad["config"]["communication"]["enabled"] = True
    with pytest.raises(SaveValidationError, match="4.5.0 communication"):
        import_simulation_state(s44_bad)


def test_p2a_05_presets_api_benchmarks_config_diff_and_p1c_readonly() -> None:
    """Preset #11 exists, API inspector exposes Communication payload, live_config rejects toggling comm.enabled, P1-C is read-only."""
    presets = get_scenario_presets()
    assert "echoes_first_language" in presets
    assert presets["echoes_first_language"].config.communication.enabled is True

    c1 = _comm_cfg(comm_enabled=True, frozen=False)
    c2 = _comm_cfg(comm_enabled=True, frozen=True)
    diff_live = classify_config_changes(c1, c2)
    assert diff_live["reset_required"] == []
    assert "communication.frozen" in diff_live["next_tick"]
    c3 = _comm_cfg(comm_enabled=False)
    diff_rst = classify_config_changes(c1, c3)
    assert "communication.enabled" in diff_rst["reset_required"]

    app = create_app()
    with TestClient(app) as client:
        r_res = client.post("/api/simulation/reset", json={"scenario_id": "echoes_first_language"})
        assert r_res.status_code == 200
        step_r = client.post("/api/simulation/step", json={"ticks": 10})
        assert step_r.status_code == 200
        frame = step_r.json()
        assert frame["environment"]["communication_summary"]["enabled"] is True
        oid = frame["organisms"][0]["id"]
        insp = client.get(f"/api/organisms/{oid}")
        assert insp.status_code == 200
        data = insp.json()
        assert data["communication"]["enabled"] is True
        assert set(data["communication"]["genotype"].keys()) == {
            "emission_gain",
            "receiver_gain",
            "range_investment",
        }
        assert len(data["neural_inputs"]) == 21
        assert len(data["neural_outputs"]) == 7

        # Toggling communication.enabled live must be rejected transactionally
        cfg_cur = client.get("/api/simulation/config").json()
        cfg_bad = copy.deepcopy(cfg_cur)
        cfg_bad["communication"]["enabled"] = False
        r_patch = client.put("/api/simulation/config", json=cfg_bad)
        assert r_patch.status_code in (400, 409)
        assert client.get("/api/simulation/config").json()["communication"]["enabled"] is True

    # Benchmark suite evaluates communication genomes cleanly
    rng = np.random.Generator(np.random.PCG64(99))
    ncfg = NeuralConfig()
    ccfg = CommunicationConfig(enabled=True)
    g = create_founder_genome(
        rng,
        role="herbivore",
        neural_enabled=True,
        neural_cfg=ncfg,
        neural_rng=rng,
        comm_cfg=ccfg,
        comm_rng=rng,
    )
    res = evaluate_genome_suite(
        g,
        brain_mode="neural",
        neural_cfg=ncfg,
        eval_seed=9001,
        max_ticks_per_trial=40,
        communication_cfg=ccfg,
    )
    assert 0.0 <= res["energy_efficiency"] <= 1.0

    # P1-C / P1-D.1 source fingerprint registered read-only in P2-A
    p1c_fp = "e38359c46b232800bc92feac838c20c30ca23ed2c1ce31600974f229ac1e23c3"
    cls_p1c = classify_artifact_compatibility(
        artifact_kind="campaign",
        code_version="4.0.0-p1c.0",
        provenance={
            "code_version": "4.0.0-p1c.0",
            "source_fingerprint": p1c_fp,
            "python_version": "3.12.10",
            "numpy_version": "2.5.5",
        },
        has_manifest_sha256=True,
        raw_status="completed",
    )
    assert cls_p1c["integrity_status"] == "verified_historical_readonly"
    assert cls_p1c["compatible_for_resume"] is False
    assert RESEARCH_CODE_VERSION == "4.0.0"
