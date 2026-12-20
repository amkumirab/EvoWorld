"""Comprehensive tests for EvoWorld P1-B: The Dying Star (Sections 9.1 - 9.17)."""

from __future__ import annotations

import copy
import math
from pathlib import Path
import threading

from fastapi.testclient import TestClient
import numpy as np
import pytest

from backend.api.server import create_app
from backend.engine.config import (
    BehaviorConfig,
    EchoFieldConfig,
    EnvironmentConfig,
    NeuralConfig,
    SimulationConfig,
    StellarCycleConfig,
    StellarEraProfile,
    WorldConfig,
    classify_config_changes,
)
from backend.engine.kernel import ComputeConfig
from backend.engine.simulation import ConfigInvariantError, SimulationEngine
from backend.engine.stellar_cycles import MAX_ERA_HISTORY, _MAX_RETAINED_SEGMENTS, StellarCycleController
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
from backend.scenarios.presets import get_scenario_presets
from backend.scenarios.research_runner import (
    RESEARCH_CODE_VERSION,
    classify_artifact_compatibility,
    compute_canonical_state_hash,
    resume_research_campaign,
    run_research_campaign,
)


def _stellar_cfg(
    seed: int = 42,
    *,
    stellar_enabled: bool = True,
    echo_enabled: bool = False,
    schedule_seed: int = 1042,
    repeat_sequence: bool = True,
    duration_variation: float = 0.0,
    transition_fraction: float = 0.2,
    dur: tuple[int, int, int, int] = (40, 40, 40, 40),
    pop: int = 24,
    fixed_dt: float = 1.0,
) -> SimulationConfig:
    return SimulationConfig(
        seed=seed,
        fixed_dt=fixed_dt,
        world=WorldConfig(
            width=720.0,
            height=520.0,
            initial_population=pop,
            initial_predators=2,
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
            enabled=echo_enabled,
            deposit_weight=1.2,
            decay_rate=0.015,
            diffusion_rate=0.05,
            regeneration_bias=2.0,
        ),
        stellar_cycle=StellarCycleConfig(
            enabled=stellar_enabled,
            schedule_seed=schedule_seed,
            repeat_sequence=repeat_sequence,
            duration_variation_fraction=duration_variation,
            transition_fraction=transition_fraction,
            era_profiles={
                "awakening": StellarEraProfile(duration_ticks=dur[0], irradiance_multiplier=1.18, temperature_offset=2.5, productivity_multiplier=1.22),
                "eclipse": StellarEraProfile(duration_ticks=dur[1], irradiance_multiplier=0.58, temperature_offset=-5.0, productivity_multiplier=0.72),
                "collapse": StellarEraProfile(duration_ticks=dur[2], irradiance_multiplier=0.35, temperature_offset=-8.5, productivity_multiplier=0.38),
                "rebirth": StellarEraProfile(duration_ticks=dur[3], irradiance_multiplier=0.95, temperature_offset=0.5, productivity_multiplier=1.08),
            },
        ),
    )


def test_p1b_1_disabled_feature_parity_and_rng_isolation() -> None:
    """Disabled stellar_cycle consumes zero RandomStreams state and preserves exact deterministic baseline."""
    cfg_a = _stellar_cfg(seed=77, stellar_enabled=False, echo_enabled=False, pop=20)
    cfg_a2 = _stellar_cfg(seed=77, stellar_enabled=False, echo_enabled=False, pop=20)
    cfg_b = _stellar_cfg(seed=77, stellar_enabled=False, echo_enabled=False, pop=20, schedule_seed=999999)
    e1 = SimulationEngine(cfg_a, compute_config=ComputeConfig.reference())
    e1_dup = SimulationEngine(cfg_a2, compute_config=ComputeConfig.reference())
    e2 = SimulationEngine(cfg_b, compute_config=ComputeConfig.reference())
    e1.run_ticks(65)
    e1_dup.run_ticks(65)
    e2.run_ticks(65)

    assert e1.world.env.stellar.enabled is False
    assert compute_canonical_state_hash(e1) == compute_canonical_state_hash(e1_dup)
    assert e1.world.streams.export_states() == e2.world.streams.export_states()
    s1 = export_simulation_state(e1)
    s2 = export_simulation_state(e2)
    assert s1["organisms"] == s2["organisms"]
    assert s1["dead_records"] == s2["dead_records"]
    assert s1["environment"]["foods"] == s2["environment"]["foods"]
    assert s1["history"] == s2["history"]
    assert abs(float(e1.world.last_energy_ledger["energy_residual"])) < 1e-9

    # Enabling stellar_cycle must still keep initial World RandomStreams (terrain/genome/spawn/neural) identical at tick 0
    cfg_on = _stellar_cfg(seed=77, stellar_enabled=True, echo_enabled=False, pop=20, schedule_seed=5555)
    e_on = SimulationEngine(cfg_on, compute_config=ComputeConfig.reference())
    assert e_on.world.streams.export_states() == SimulationEngine(cfg_a, compute_config=ComputeConfig.reference()).world.streams.export_states()


def test_p1b_2_to_5_schedule_determinism_seeds_boundaries_and_smooth_interpolation() -> None:
    """Schedule seed determinism, variation diversity, exact transitions, single-sequence plateau, and continuity."""
    c1 = StellarCycleController(
        StellarCycleConfig(enabled=True, schedule_seed=42, duration_variation_fraction=0.25, transition_fraction=0.25)
    )
    c2 = StellarCycleController(
        StellarCycleConfig(enabled=True, schedule_seed=42, duration_variation_fraction=0.25, transition_fraction=0.25)
    )
    c3 = StellarCycleController(
        StellarCycleConfig(enabled=True, schedule_seed=99, duration_variation_fraction=0.25, transition_fraction=0.25)
    )
    assert c1.export_state() == c2.export_state()
    assert c1.segments[0].duration != c3.segments[0].duration or c1.segments[1].duration != c3.segments[1].duration

    # Exact boundaries + smooth interpolation across full cycle with fixed_dt=2.0
    ctrl = StellarCycleController(
        StellarCycleConfig(
            enabled=True,
            schedule_seed=11,
            repeat_sequence=True,
            duration_variation_fraction=0.0,
            transition_fraction=0.25,
            era_profiles={
                "awakening": StellarEraProfile(duration_ticks=40, irradiance_multiplier=1.2, temperature_offset=2.0, productivity_multiplier=1.2),
                "eclipse": StellarEraProfile(duration_ticks=40, irradiance_multiplier=0.6, temperature_offset=-4.0, productivity_multiplier=0.7),
                "collapse": StellarEraProfile(duration_ticks=40, irradiance_multiplier=0.4, temperature_offset=-8.0, productivity_multiplier=0.4),
                "rebirth": StellarEraProfile(duration_ticks=40, irradiance_multiplier=1.0, temperature_offset=0.0, productivity_multiplier=1.0),
            },
        )
    )
    prev_irr = ctrl.evaluate_current()["stellar_irradiance"]
    observed_order: list[str] = [ctrl.evaluate_current()["current_era"]]
    for step_idx in range(1, 101):  # 200.0 sim time with dt=2.0
        evs, vals = ctrl.step(fixed_dt=2.0, tick=step_idx)
        cur_irr = float(vals["stellar_irradiance"])
        # Smoothstep bounds discontinuity well below abrupt step size (0.60)
        assert abs(cur_irr - prev_irr) < 0.25
        prev_irr = cur_irr
        if evs:
            observed_order.append(vals["current_era"])
    assert observed_order == ["awakening", "eclipse", "collapse", "rebirth", "awakening", "eclipse"]

    # Non-repeating single sequence clamps cleanly after last era
    single = StellarCycleController(
        StellarCycleConfig(
            enabled=True,
            repeat_sequence=False,
            duration_variation_fraction=0.0,
            era_order=["awakening", "collapse"],
            era_profiles={
                "awakening": StellarEraProfile(duration_ticks=20, irradiance_multiplier=1.1, temperature_offset=1.0, productivity_multiplier=1.1),
                "eclipse": StellarEraProfile(),
                "collapse": StellarEraProfile(duration_ticks=20, irradiance_multiplier=0.4, temperature_offset=-6.0, productivity_multiplier=0.4),
                "rebirth": StellarEraProfile(),
            },
        )
    )
    for t in range(1, 60):
        _, st = single.step(fixed_dt=1.0, tick=t)
    assert st["current_era"] == "collapse"
    assert st["era_progress"] == pytest.approx(1.0)
    assert st["ticks_until_transition"] is None


def test_p1b_6_invalid_stellar_configs_and_reset_required_classification() -> None:
    """Invalid durations, non-finite parameters, empty era_order, and live config mutation checks reject loudly."""
    with pytest.raises(ValueError):
        StellarCycleConfig(enabled=True, era_order=[])
    with pytest.raises(ValueError):
        StellarEraProfile(duration_ticks=5)
    with pytest.raises(ValueError):
        StellarEraProfile(irradiance_multiplier=float("nan"))
    with pytest.raises(ValueError):
        StellarCycleConfig(enabled=True, transition_fraction=0.65)
    with pytest.raises(ValueError):
        StellarCycleConfig(
            enabled=True,
            era_order=["awakening"],
            era_profiles={"eclipse": StellarEraProfile()},  # type: ignore[dict-item]
        )

    c_off = _stellar_cfg(stellar_enabled=False)
    c_on = _stellar_cfg(stellar_enabled=True)
    diff = classify_config_changes(c_off, c_on)
    assert "stellar_cycle.enabled" in diff["reset_required"]

    eng = SimulationEngine(c_off)
    with pytest.raises(ConfigInvariantError):
        eng.apply_external_action("live_config", c_on.model_dump())


def test_p1b_7_to_10_save_load_migration_replay_forecast_branch_and_campaign_resume(tmp_path: Path) -> None:
    """Save/load across era boundary, 4.2.0 migration, replay/forecast/branch across boundaries, and campaign resume."""
    cfg = _stellar_cfg(
        seed=55,
        stellar_enabled=True,
        echo_enabled=True,
        duration_variation=0.15,
        transition_fraction=0.25,
        dur=(25, 25, 25, 25),
        pop=22,
    )
    eng = SimulationEngine(cfg, auto_checkpoints=True, checkpoint_interval=10, compute_config=ComputeConfig.v4_fast())
    seg0_end = int(round(eng.world.env.stellar.segments[0].end_time))
    assert seg0_end >= 20

    # Advance right to tick seg0_end - 1 (just before Awakening -> Eclipse transition)
    eng.run_ticks(seg0_end - 1)
    assert eng.world.env.stellar.evaluate_current()["current_era"] == "awakening"

    saved_pre = export_simulation_state(eng)
    assert saved_pre["schema_version"] == SAVE_SCHEMA_VERSION == "4.6.0"
    restored = import_simulation_state(saved_pre)
    assert compute_canonical_state_hash(restored) == compute_canonical_state_hash(eng)
    assert unpack_compact_state(pack_compact_state(saved_pre)) == saved_pre

    # Continue BOTH across the exact era boundary and transition ramp
    eng.run_ticks(12)
    restored.run_ticks(12)
    assert eng.world.env.stellar.evaluate_current()["current_era"] == "eclipse"
    assert restored.world.env.stellar.evaluate_current()["current_era"] == "eclipse"
    assert compute_canonical_state_hash(eng) == compute_canonical_state_hash(restored)

    # Corrupt stellar_state rejected transactionally; genuine 4.2.0 save migrates cleanly
    bad_stellar = copy.deepcopy(saved_pre)
    bad_stellar["environment"]["stellar_state"]["elapsed_time"] = -5.0
    with pytest.raises(SaveValidationError, match="stellar_state"):
        import_simulation_state(bad_stellar)

    v42_save = copy.deepcopy(saved_pre)
    v42_save["schema_version"] = "4.2.0"
    v42_save["config"]["stellar_cycle"]["enabled"] = False
    v42_save["environment"].pop("stellar_state", None)
    ev_len = len(v42_save["event_log"])
    mig = import_simulation_state(v42_save)
    assert mig.world.env.stellar.enabled is False
    assert len(mig.world.event_log) == ev_len
    assert any("stellar" in w.lower() for w in mig.migration_warnings)

    # Replay & Forecast across the era boundary from checkpoint at tick 20
    replay_snap = eng.replay.snapshot_for_replay(seg0_end + 3)
    replayed = EvolutionReplayManager.replay_snapshot_to_tick(replay_snap)
    assert replayed["frame"]["environment"]["stellar_summary"]["current_era"] == "eclipse"

    forecast_snap = eng.replay.snapshot_for_forecast(20, forward_ticks=(seg0_end - 20 + 6))
    forecasted = EvolutionReplayManager.run_forecast_snapshot(forecast_snap)
    assert forecasted["target_tick"] == seg0_end + 6
    assert forecasted["frame"]["environment"]["stellar_summary"]["current_era"] == "eclipse"

    # Branch restoration before boundary reproduces exact transition trajectory
    branched = eng.replay.restore_engine_at_checkpoint(checkpoint_tick=20)
    branched.run_ticks(seg0_end - 20 + 11)
    assert branched.world.env.stellar.evaluate_current()["current_era"] == "eclipse"

    # Research campaign cancel & resume across era transition matches uninterrupted run
    camp_root = tmp_path / "camps"
    ev = threading.Event()
    lh = LongHorizonStorageConfig(enabled=True, max_rolling_checkpoints=2, archival_interval_ticks=10)
    part = run_research_campaign(
        config=cfg,
        seeds=[55],
        max_ticks=seg0_end + 10,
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
        max_ticks=seg0_end + 10,
        checkpoint_interval=10,
        evaluate_benchmarks=False,
        campaigns_root=tmp_path / "ref",
        compute_config=ComputeConfig.v4_fast(),
        storage_config=lh,
    )
    assert resumed["runs"][0]["canonical_state_hash"] == uninterrupted["runs"][0]["canonical_state_hash"]

    # Verified P1-A source fingerprint remains historical_verifiable read-only
    p1a_fp = "4ca1d7eb048cc5f87c6c812d37d9410124226241ffb99fdd0cbccd2f2d11960d"
    cls_p1a = classify_artifact_compatibility(
        artifact_kind="campaign",
        code_version="4.0.0-p1a.0",
        provenance={
            "code_version": "4.0.0-p1a.0",
            "source_fingerprint": p1a_fp,
            "python_version": "3.12.10",
            "numpy_version": "2.5.5",
        },
        has_manifest_sha256=True,
        raw_status="completed",
    )
    assert cls_p1a["integrity_status"] == "verified_historical_readonly"
    assert RESEARCH_CODE_VERSION == "4.0.0"


def test_p1b_11_to_14_echo_interaction_energy_conservation_extinction_and_bounded_memory() -> None:
    """Anti-double-counting, Echo x Stellar interaction, residual < 1e-9, extinction safety, bounded history."""
    cfg = _stellar_cfg(
        seed=88,
        stellar_enabled=True,
        echo_enabled=True,
        dur=(35, 35, 35, 35),
        pop=28,
        transition_fraction=0.2,
    )
    eng = SimulationEngine(cfg, compute_config=ComputeConfig.v4_fast())
    max_res = 0.0
    for _ in range(160):
        eng.step_once()
        res = abs(float(eng.world.last_energy_ledger["energy_residual"]))
        max_res = max(max_res, res)
    assert max_res < 1e-9
    assert float(np.sum(eng.world.env.echo_field)) > 0.0
    assert len(eng.world.env.stellar.era_history) >= 4

    # Verify no double-counting: food accumulator gain uses light_mod * stellar_productivity (NOT * stellar_irradiance)
    cfg_check = _stellar_cfg(seed=1, stellar_enabled=True, dur=(20, 20, 20, 20), transition_fraction=0.0)
    cfg_check.environment.day_night_cycle_enabled = False
    cfg_check.environment.seasonal_cycle_enabled = False
    eng_chk = SimulationEngine(cfg_check)
    eng_chk.world.env.foods.clear()
    eng_chk.world.env._food_accumulator = 0.0
    eng_chk.world.organisms.clear()
    _, deltas = eng_chk.world.env.step(1, eng_chk.world.streams.environment, fixed_dt=1.0, population_count=0)
    # With day_night=False (daylight=1 -> light_mod=1.2), season=False (1.0), crowding=1.0, food_mult=1.0, rate=2.4, awakening prod=1.22:
    expected_regen = cfg_check.world.food_regeneration_rate * 1.2 * 1.22
    assert (eng_chk.world.env._food_accumulator + len(eng_chk.world.env.foods)) == pytest.approx(expected_regen, abs=1e-9)

    # Severe collapse extinction handling stays finite with zero energy residual
    cfg_ext = _stellar_cfg(seed=12, stellar_enabled=True, echo_enabled=True, dur=(20, 20, 80, 20), pop=14)
    cfg_ext.world.food_regeneration_rate = 0.01
    cfg_ext.world.initial_food = 2
    cfg_ext.stellar_cycle.era_profiles["awakening"] = StellarEraProfile(
        duration_ticks=20, irradiance_multiplier=0.2, temperature_offset=-25.0, productivity_multiplier=0.05
    )
    ext_eng = SimulationEngine(cfg_ext)
    for _ in range(120):
        ext_eng.step_once()
        assert abs(float(ext_eng.world.last_energy_ledger["energy_residual"])) < 1e-9
        assert math.isfinite(float(ext_eng.world.env.ambient_temperature))

    # Bounded long-horizon memory on direct StellarCycleController over 10,000 steps
    ctrl = StellarCycleController(
        StellarCycleConfig(
            enabled=True,
            duration_variation_fraction=0.0,
            era_profiles={
                "awakening": StellarEraProfile(duration_ticks=20),
                "eclipse": StellarEraProfile(duration_ticks=20),
                "collapse": StellarEraProfile(duration_ticks=20),
                "rebirth": StellarEraProfile(duration_ticks=20),
            },
        )
    )
    for t in range(1, 10001):
        ctrl.step(fixed_dt=1.0, tick=t)
    assert len(ctrl.era_history) <= MAX_ERA_HISTORY
    assert len(ctrl.segments) <= _MAX_RETAINED_SEGMENTS


def test_p1b_17_presets_and_api_stellar_summary() -> None:
    """Existing 8 presets stay intact alongside new 'dying_star_echoes' preset; API exposes stellar_summary."""
    presets = get_scenario_presets()
    for legacy_id in (
        "stable_selection",
        "food_scarcity",
        "predator_introduction",
        "global_warming",
        "high_vs_low_mutation",
        "disease_outbreak",
        "population_competition",
        "rule_vs_neural",
    ):
        assert legacy_id in presets
        assert presets[legacy_id].config.stellar_cycle.enabled is False

    assert "dying_star_echoes" in presets
    ds = presets["dying_star_echoes"]
    assert ds.config.stellar_cycle.enabled is True
    assert ds.config.echo_field.enabled is True

    app = create_app()
    with TestClient(app) as client:
        r_pres = client.get("/api/scenarios")
        assert r_pres.status_code == 200
        ids = {p["id"] for p in r_pres.json()}
        assert "dying_star_echoes" in ids

        r_reset = client.post(
            "/api/simulation/reset",
            json={"scenario_id": "dying_star_echoes"},
        )
        assert r_reset.status_code == 200
        frame = r_reset.json()
        assert frame["environment"]["stellar_summary"]["enabled"] is True
        assert frame["environment"]["stellar_summary"]["current_era"] == "awakening"
        assert frame["environment"]["echo_summary"]["enabled"] is True
