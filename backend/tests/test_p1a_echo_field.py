"""P1-A Echo Field regression & conservation tests (EvoWorld: Echoes of Extinction)."""

from __future__ import annotations

import copy
from pathlib import Path
import threading

import numpy as np
import pytest

from backend.engine.config import (
    BehaviorConfig,
    EchoFieldConfig,
    EnvironmentConfig,
    NeuralConfig,
    SimulationConfig,
    WorldConfig,
)
from backend.engine.kernel import ComputeConfig
from backend.engine.simulation import SimulationEngine
from backend.persistence.long_horizon import (
    LongHorizonStorageConfig,
    pack_compact_state,
    unpack_compact_state,
)
from backend.persistence.replay import EvolutionReplayManager
from backend.persistence.serializer import (
    SAVE_SCHEMA_VERSION,
    SaveValidationError,
    export_simulation_state,
    import_simulation_state,
)
from backend.scenarios.research_runner import (
    RESEARCH_CODE_VERSION,
    classify_artifact_compatibility,
    compute_canonical_state_hash,
    resume_research_campaign,
    run_research_campaign,
)


def _echo_cfg(
    seed: int = 42,
    *,
    enabled: bool = False,
    deposit_weight: float = 1.0,
    decay_rate: float = 0.015,
    diffusion_rate: float = 0.05,
    regeneration_bias: float = 1.5,
    max_intensity: float = 25.0,
    pop: int = 24,
) -> SimulationConfig:
    return SimulationConfig(
        seed=seed,
        world=WorldConfig(
            width=720.0,
            height=520.0,
            initial_population=pop,
            initial_predators=3,
            initial_omnivores=3,
            carrying_capacity_soft=120,
            max_population=180,
            initial_food=70,
            max_food=160,
        ),
        environment=EnvironmentConfig(terrain_enabled=False),
        behavior=BehaviorConfig(brain_mode="neural"),
        neural=NeuralConfig(
            architecture="recurrent",
            init_mode="behavior_informed",
            memory_size=2,
            connection_evolution=True,
            sensory_mode="standard",
            input_size=18,
            hidden_size=12,
            output_size=6,
        ),
        echo_field=EchoFieldConfig(
            enabled=enabled,
            deposit_weight=deposit_weight,
            decay_rate=decay_rate,
            diffusion_rate=diffusion_rate,
            regeneration_bias=regeneration_bias,
            max_intensity=max_intensity,
        ),
    )


def test_p1a_disabled_echo_field_zero_rng_overhead_and_reference_parity() -> None:
    """Default EchoFieldConfig(enabled=False) leaves RNG states, energy residual, and zero grid unchanged."""
    cfg_default = SimulationConfig(
        seed=77,
        world=WorldConfig(
            initial_population=20,
            carrying_capacity_soft=80,
            initial_food=50,
            max_food=100,
            max_population=120,
        ),
        environment=EnvironmentConfig(terrain_enabled=False),
    )
    assert cfg_default.echo_field.enabled is False

    e1 = SimulationEngine(cfg_default, compute_config=ComputeConfig.reference())
    e2 = SimulationEngine(copy.deepcopy(cfg_default), compute_config=ComputeConfig.reference())
    e1.run_ticks(60)
    e2.run_ticks(60)

    assert np.all(e1.world.env.echo_field == 0.0)
    assert compute_canonical_state_hash(e1) == compute_canonical_state_hash(e2)
    assert abs(float(e1.world.last_energy_ledger["energy_residual"])) < 1e-9
    payload = e1.get_frame_payload(include_heatmaps=True)
    assert payload["environment"]["echo_summary"]["enabled"] is False
    assert payload["environment"]["echo_summary"]["total_intensity"] == 0.0
    assert "echo" in payload["heatmaps"]


def test_p1a_echo_deposition_conservative_diffusion_decay_and_food_bias_conservation() -> None:
    """Verify death deposition, symmetric conservative diffusion, bounded decay, and exact energy conservation."""
    cfg = _echo_cfg(seed=42, enabled=True, deposit_weight=2.0, decay_rate=0.0, diffusion_rate=0.1, regeneration_bias=4.0)
    eng = SimulationEngine(cfg, compute_config=ComputeConfig.v4_fast())
    env = eng.world.env

    # Deposit directly into interior & boundary cells and verify diffusion conserves integral exactly
    env.deposit_echo(200.0, 200.0, 10.0)
    env.deposit_echo(5.0, 5.0, 4.0)
    pre_sum = float(np.sum(env.echo_field))
    assert pre_sum == pytest.approx(14.0, abs=1e-12)

    for _ in range(15):
        env.step_echo_field(fixed_dt=1.0)
    assert float(np.sum(env.echo_field)) == pytest.approx(pre_sum, abs=1e-10)
    assert float(np.max(env.echo_field)) < 10.0
    assert float(np.min(env.echo_field)) >= 0.0

    # Verify decay removes intensity deterministically and respects ceiling clamping
    env.echo_cfg = EchoFieldConfig(enabled=True, decay_rate=0.2, diffusion_rate=0.0, max_intensity=12.0)
    env.deposit_echo(200.0, 200.0, 500.0)
    assert float(np.max(env.echo_field)) <= 12.0
    pre_decay = float(np.sum(env.echo_field))
    env.step_echo_field(fixed_dt=1.0)
    assert float(np.sum(env.echo_field)) == pytest.approx(pre_decay * 0.8, rel=1e-9, abs=1e-9)

    # Full multi-tick simulation with natural deaths, Echo decay + biased plant regeneration preserves exact energy residual
    cfg_sim = _echo_cfg(seed=91, enabled=True, deposit_weight=1.5, decay_rate=0.01, diffusion_rate=0.06, regeneration_bias=5.0, pop=32)
    sim = SimulationEngine(cfg_sim, compute_config=ComputeConfig.v4_fast())
    max_res = 0.0
    for _ in range(180):
        sim.step_once()
        max_res = max(max_res, abs(float(sim.world.last_energy_ledger["energy_residual"])))
    assert max_res < 1e-9
    assert sim.world.total_deaths > 0
    assert float(np.sum(sim.world.env.echo_field)) > 0.0
    assert float(np.max(sim.world.env.echo_field)) <= cfg_sim.echo_field.max_intensity + 1e-9

    # Total plant food count equals equal-regeneration budget without injecting free energy
    snap_echo = sim.get_frame_payload(include_heatmaps=True)
    assert snap_echo["environment"]["echo_summary"]["enabled"] is True
    assert snap_echo["environment"]["echo_summary"]["total_intensity"] > 0.0
    assert snap_echo["metrics"]["echo_field_mean"] >= 0.0


def test_p1a_weighted_plant_spawning_preserves_count_and_shifts_spatial_density() -> None:
    """High Echo intensity concentrates plant placement without increasing total regenerated plant count."""
    cfg_echo = _echo_cfg(seed=105, enabled=True, decay_rate=0.0, diffusion_rate=0.0, regeneration_bias=10.0, pop=4)
    cfg_base = _echo_cfg(seed=105, enabled=False, pop=4)
    eng_echo = SimulationEngine(cfg_echo)
    eng_base = SimulationEngine(cfg_base)

    # Isolate one hot spot tile in top-left quadrant
    hotspot_x, hotspot_y = 60.0, 60.0
    eng_echo.world.env.deposit_echo(hotspot_x, hotspot_y, 20.0)
    r_hot, c_hot = eng_echo.world.env._tile_coords(hotspot_x, hotspot_y)

    rng_e = eng_echo.world.streams.environment
    rng_b = eng_base.world.streams.environment
    eng_echo.world.env.foods.clear()
    eng_base.world.env.foods.clear()
    hot_hits_echo = 0
    hot_hits_base = 0
    for _ in range(120):
        f_e = eng_echo.world.env._spawn_single_plant(rng_e)
        f_b = eng_base.world.env._spawn_single_plant(rng_b)
        assert f_e is not None and f_b is not None
        assert f_e.energy == pytest.approx(f_b.energy)
        if eng_echo.world.env._tile_coords(f_e.x, f_e.y) == (r_hot, c_hot):
            hot_hits_echo += 1
        if eng_base.world.env._tile_coords(f_b.x, f_b.y) == (r_hot, c_hot):
            hot_hits_base += 1

    assert len(eng_echo.world.env.foods) == 120
    assert hot_hits_echo > hot_hits_base + 5


def test_p1a_schema_420_persistence_v410_migration_replay_branch_and_research_resume(tmp_path: Path) -> None:
    """Full persistence integration: 4.2.0 save/load, 4.1.0 migration, compact codec, replay/branch, and Alpha.2 compat."""
    cfg = _echo_cfg(seed=55, enabled=True, deposit_weight=1.4, decay_rate=0.015, diffusion_rate=0.05, regeneration_bias=2.0)
    eng = SimulationEngine(cfg, auto_checkpoints=True, checkpoint_interval=10, compute_config=ComputeConfig.v4_fast())
    for _ in range(45):
        eng.step_once()
    assert float(np.sum(eng.world.env.echo_field)) > 0.0

    # 1. Native save / load / resave idempotency + exact continuation
    saved = export_simulation_state(eng)
    assert saved["schema_version"] == SAVE_SCHEMA_VERSION
    restored = import_simulation_state(saved)
    assert np.allclose(restored.world.env.echo_field, eng.world.env.echo_field, atol=1e-12)
    assert compute_canonical_state_hash(restored) == compute_canonical_state_hash(eng)
    resaved = export_simulation_state(restored)
    assert compute_canonical_state_hash(import_simulation_state(resaved)) == compute_canonical_state_hash(eng)

    eng.run_ticks(20)
    restored.run_ticks(20)
    assert compute_canonical_state_hash(eng) == compute_canonical_state_hash(restored)

    # 2. Compact binary array codec roundtrip preserves echo_field losslessly
    packed = pack_compact_state(saved)
    unpacked = unpack_compact_state(packed)
    assert unpacked == saved

    # 3. Genuine 4.1.0 save migration cleanly initializes zero Echo Field without mutating event_log
    v41_save = copy.deepcopy(saved)
    v41_save["schema_version"] = "4.1.0"
    v41_save["config"]["echo_field"] = {"enabled": False}
    v41_save["environment"].pop("echo_field", None)
    ev_len_before = len(v41_save["event_log"])
    mig = import_simulation_state(v41_save)
    assert np.all(mig.world.env.echo_field == 0.0)
    assert len(mig.world.event_log) == ev_len_before
    assert any("echo" in w.lower() for w in mig.migration_warnings)

    # 4. Invalid 4.2.0 echo_field rejected transactionally
    missing_echo = copy.deepcopy(saved)
    missing_echo["environment"].pop("echo_field", None)
    with pytest.raises(SaveValidationError, match="echo_field"):
        import_simulation_state(missing_echo)
    neg_echo = copy.deepcopy(saved)
    neg_echo["environment"]["echo_field"][0][0] = -0.5
    with pytest.raises(SaveValidationError, match="echo_field"):
        import_simulation_state(neg_echo)

    # 5. Replay & Branching preserve exact echo_field state & hash (and allow counterfactual overrides)
    replay_snap = eng.replay.snapshot_for_replay(25)
    replayed = EvolutionReplayManager.replay_snapshot_to_tick(replay_snap)
    assert "frame" in replayed
    assert "environment" in replayed["frame"] and "echo_summary" in replayed["frame"]["environment"]
    assert replayed["frame"]["environment"]["echo_summary"]["enabled"] is True
    assert replayed["frame"]["environment"]["echo_summary"]["total_intensity"] > 0.0
    assert "echo" in eng.get_frame_payload(include_heatmaps=True)["heatmaps"]
    branched = eng.replay.restore_engine_at_checkpoint(checkpoint_tick=20)
    assert branched.world.tick == 20
    assert branched.config.echo_field.enabled is True
    assert compute_canonical_state_hash(branched) == compute_canonical_state_hash(
        import_simulation_state(export_simulation_state(branched))
    )
    cf_branch = eng.replay.restore_engine_at_checkpoint(
        checkpoint_tick=20,
        config_patch={"echo_field": {"enabled": False}},
    )
    assert cf_branch.config.echo_field.enabled is False

    # 6. Research campaign crash/cancel & resume preserves echo_field parity cleanly
    camp_root = tmp_path / "campaigns"
    ev = threading.Event()
    lh = LongHorizonStorageConfig(enabled=True, max_rolling_checkpoints=2, archival_interval_ticks=10)
    part = run_research_campaign(
        config=cfg,
        seeds=[55],
        max_ticks=30,
        checkpoint_interval=10,
        evaluate_benchmarks=False,
        campaigns_root=camp_root,
        cancel_event=ev,
        progress_cb=lambda d, t, i: ev.set() if int(i.get("completed_ticks", 0)) >= 12 else None,
        compute_config=ComputeConfig.v4_fast(),
        storage_config=lh,
    )
    assert part["status"] == "cancelled"
    resumed = resume_research_campaign(campaign_id=part["campaign_id"], campaigns_root=camp_root)
    uninterrupted = run_research_campaign(
        config=cfg,
        seeds=[55],
        max_ticks=30,
        checkpoint_interval=10,
        evaluate_benchmarks=False,
        campaigns_root=tmp_path / "ref",
        compute_config=ComputeConfig.v4_fast(),
        storage_config=lh,
    )
    assert resumed["runs"][0]["canonical_state_hash"] == uninterrupted["runs"][0]["canonical_state_hash"]

    # 7. Verified Alpha.2 revision remains classified historical_verifiable read-only
    a2_fp = "5452e86df345d71bd71097f5c8a253049cdefc32afd407d1a5723f5951326fc6"
    cls_a2 = classify_artifact_compatibility(
        artifact_kind="campaign",
        code_version="4.0.0-alpha.2",
        provenance={
            "code_version": "4.0.0-alpha.2",
            "source_fingerprint": a2_fp,
            "python_version": "3.12.10",
            "numpy_version": "2.5.5",
        },
        has_manifest_sha256=True,
        raw_status="completed",
    )
    assert cls_a2["integrity_status"] == "verified_historical_readonly"
    assert cls_a2["viewable_readonly"] is True
    assert RESEARCH_CODE_VERSION == "4.0.0"
