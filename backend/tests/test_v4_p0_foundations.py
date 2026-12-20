"""Regression and scientific verification suite for EvoWorld V4.0-alpha Phase P0."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import tempfile
import zlib
import numpy as np
import pytest

from backend.analytics.scientific import compute_neural_complexity_summary, paired_statistical_comparison
from backend.analytics.statistics import (
    SeedLeakageError,
    SeedPartitionPolicy,
    benjamini_hochberg_adjust,
    holm_bonferroni_adjust,
    paired_comparison_full,
    student_t_critical_975,
    student_t_two_tailed_p,
    wilcoxon_signed_rank,
)
from backend.engine.behavior import capture_perceptions
from backend.engine.config import (
    AnalyticsConfig,
    BehaviorConfig,
    EvolutionConfig,
    NeuralConfig,
    SimulationConfig,
    WorldConfig,
)
from backend.engine.kernel import ComputeConfig, enforce_single_thread_blas
from backend.engine.kernel.neural_batch import BatchedNeuralEvaluator
from backend.engine.kernel.spatial_csr import CSRGrid2D, capture_perceptions_batch
from backend.engine.simulation import SimulationEngine
from backend.persistence.long_horizon import (
    LongHorizonCheckpointStore,
    LongHorizonMetricLog,
    LongHorizonStorageConfig,
    enforce_in_memory_bounds,
    pack_compact_state,
    unpack_compact_state,
)
from backend.persistence.replay import EvolutionReplayManager, ReplayBoundaryError
from backend.persistence.serializer import export_simulation_state, import_simulation_state
from backend.scenarios.neuroevolution_study import (
    extract_energy_residual,
    load_persisted_ablation_result,
)
from backend.scenarios.research_runner import (
    RESEARCH_CODE_VERSION,
    classify_artifact_compatibility,
    compute_canonical_state_hash,
    run_research_campaign,
)


def _neural_cfg(arch: str = "recurrent") -> SimulationConfig:
    is_rec = arch == "recurrent"
    return SimulationConfig(
        seed=42,
        world=WorldConfig(
            width=1280.0,
            height=840.0,
            initial_population=55,
            initial_omnivores=15,
            initial_predators=10,
            max_population=300,
            carrying_capacity_soft=220,
            initial_food=220,
            max_food=420,
            food_regeneration_rate=2.8,
        ),
        evolution=EvolutionConfig(maturity_age=55, reproduction_cooldown=45),
        behavior=BehaviorConfig(brain_mode="neural"),
        neural=NeuralConfig(
            architecture="recurrent" if is_rec else "feedforward",
            sensory_mode="extended" if is_rec else "standard",
            hidden_size=12,
            memory_size=3 if is_rec else 0,
            connection_evolution=is_rec,
            initial_connection_density=0.75 if is_rec else 0.85,
            init_mode="behavior_informed",
        ),
        analytics=AnalyticsConfig(sample_interval_ticks=10, max_history_points=300, max_dead_records=600),
    )


def test_p0_batched_neural_matches_reference_single_step_and_multi_tick_trajectories() -> None:
    """Verify BatchedNeuralEvaluator matches scalar NeuralBrain.forward_with_state within machine tolerance."""
    for arch in ("feedforward", "recurrent"):
        cfg = _neural_cfg(arch)
        eng_ref = SimulationEngine(cfg, auto_checkpoints=False, compute_config=ComputeConfig.reference())
        eng_bat = SimulationEngine(
            cfg,
            auto_checkpoints=False,
            compute_config=ComputeConfig(neural_kernel="numpy_batched", lazy_neural_telemetry=False),
        )

        # Direct forward step numerical equivalence on identical initial inputs
        rng_in = np.random.default_rng(7)
        x_mat = rng_in.uniform(-1.0, 1.0, size=(len(eng_ref.world.organisms), cfg.neural.input_size))
        ref_outs = np.array(
            [
                o.brain.forward_with_state(x_mat[i], memory_retention=o.genome.memory_retention)[0]  # type: ignore[union-attr]
                for i, o in enumerate(eng_ref.world.organisms)
            ]
        )
        ev = BatchedNeuralEvaluator()
        bat_outs, _, _ = ev.evaluate_batch(eng_bat.world.organisms, x_mat, cfg, lazy_telemetry=False)
        assert np.allclose(ref_outs, bat_outs, atol=1e-12, rtol=1e-12)

        # Multi-tick trajectory & energy conservation check (fresh engines)
        eng_ref2 = SimulationEngine(cfg, auto_checkpoints=False, compute_config=ComputeConfig.reference())
        eng_fast = SimulationEngine(cfg, auto_checkpoints=False, compute_config=ComputeConfig.v4_fast())
        for _ in range(120):
            eng_ref2.step_once()
            eng_fast.step_once()
            assert abs(extract_energy_residual(eng_fast.world.last_energy_ledger)) < 1e-9

        assert abs(len(eng_ref2.world.organisms) - len(eng_fast.world.organisms)) <= 3
        e_ref = sum(o.energy for o in eng_ref2.world.organisms)
        e_fast = sum(o.energy for o in eng_fast.world.organisms)
        assert abs(e_ref - e_fast) / max(1.0, e_ref) < 0.05

        # Telemetry lazy materialization works cleanly across inspect, analytics, and save export
        insp = eng_fast.world.organisms[0].to_inspector_dict()
        assert len(insp["neural_inputs"]) == cfg.neural.input_size
        assert len(insp["neural_outputs"]) == 6
        nc = compute_neural_complexity_summary(eng_fast.world)
        assert nc["neural_population"] == len(eng_fast.world.organisms)
        exported = export_simulation_state(eng_fast)
        assert len(exported["organisms"][0]["last_neural_inputs"]) == cfg.neural.input_size


def test_p0_csr_spatial_index_exact_oracle_parity_and_incremental_determinism() -> None:
    """Verify CSRGrid2D matches brute-force queries and csr_only matches reference canonical hash bit-for-bit."""
    cfg = _neural_cfg("recurrent")
    eng_ref = SimulationEngine(cfg, auto_checkpoints=False, compute_config=ComputeConfig.reference())
    eng_csr = SimulationEngine(
        cfg,
        auto_checkpoints=False,
        compute_config=ComputeConfig(spatial_index_mode="csr_numpy", incremental_spatial_index=True),
    )

    for _ in range(120):
        eng_ref.step_once()
        eng_csr.step_once()

        # Verify CSRGrid2D matches brute force across sample organisms at end of tick
        assert isinstance(eng_csr.world.org_index, CSRGrid2D)
        living = eng_csr.world.organisms
        for probe in living[:: max(1, len(living) // 10)]:
            vr = probe.phenotype.vision_radius
            got_ids = {item.id for item, _ in eng_csr.world.org_index.query_radius(probe.x, probe.y, vr, exclude_item=probe)}
            brute_ids = {
                other.id
                for other in living
                if other is not probe and ((other.x - probe.x) ** 2 + (other.y - probe.y) ** 2) <= vr * vr
            }
            assert got_ids == brute_ids

    # Pure spatial optimization + incremental rebuild must match V3.1.6 reference bit-for-bit
    assert compute_canonical_state_hash(eng_ref) == compute_canonical_state_hash(eng_csr)

    # Direct PerceptionBatch vs reference capture_perceptions equivalence
    p_ref = capture_perceptions(eng_ref.world.organisms, eng_ref.world.org_index, eng_ref.world.env)
    pb = capture_perceptions_batch(eng_ref.world.organisms, eng_ref.world.env)
    for idx, org in enumerate(pb.living):
        pr = p_ref[org.id]
        assert bool(pb.has_food[idx]) == (pr.food_x is not None)
        assert bool(pb.has_threat[idx]) == (pr.threat_x is not None)
        assert bool(pb.has_prey[idx]) == (pr.prey_x is not None)
        assert bool(pb.has_mate[idx]) == (pr.mate_x is not None)
        assert int(pb.nearby_org_count[idx]) == pr.nearby_org_count
        assert math.isclose(float(pb.rep_x[idx]), pr.territorial_repulsion_x, abs_tol=1e-10)
        assert math.isclose(float(pb.rep_y[idx]), pr.territorial_repulsion_y, abs_tol=1e-10)
        assert bool(pb.has_hazard[idx]) == pr.has_hazard


def test_p0_long_horizon_storage_compact_codec_rolling_archival_and_crash_recovery() -> None:
    """Verify lossless compact codec, rolling/archival checkpoint eviction, replay intervals, and crash metric recovery."""
    cfg = _neural_cfg("recurrent")
    eng = SimulationEngine(cfg, auto_checkpoints=False, compute_config=ComputeConfig.v4_fast())
    eng.run_ticks(30)

    raw_state = export_simulation_state(eng)
    packed = pack_compact_state(raw_state)
    unpacked = unpack_compact_state(packed)
    assert unpacked == raw_state

    raw_bytes = zlib.compress(json.dumps(raw_state).encode("utf-8"), level=1)
    compact_bytes = zlib.compress(json.dumps(packed).encode("utf-8"), level=1)
    assert len(compact_bytes) < len(raw_bytes)
    restored = import_simulation_state(unpacked, compute_config=ComputeConfig.v4_fast())
    assert compute_canonical_state_hash(restored) == compute_canonical_state_hash(eng)

    # Test LongHorizonCheckpointStore retention & replay coverage intervals
    with tempfile.TemporaryDirectory() as td:
        lh_cfg = LongHorizonStorageConfig(
            enabled=True,
            max_rolling_checkpoints=2,
            archival_interval_ticks=100,
            compact_codec=True,
            max_in_memory_history=50,
            max_in_memory_dead_records=60,
            max_in_memory_events=40,
            metric_log_interval_ticks=25,
        )
        store = LongHorizonCheckpointStore(Path(td), lh_cfg, max_replay_offset=60)
        eng2 = SimulationEngine(cfg, auto_checkpoints=False, compute_config=ComputeConfig.v4_fast())
        enforce_in_memory_bounds(eng2, lh_cfg)
        store.save_checkpoint(export_simulation_state(eng2), head_tick=0)

        for t in range(1, 251):
            eng2.step_once()
            if t % 25 == 0:
                store.metric_log.append_metric({"tick": t, "pop": len(eng2.world.organisms)})
            if t % 50 == 0:
                store.save_checkpoint(export_simulation_state(eng2), head_tick=t)

        assert len(eng2.analytics.history) <= 50
        assert len(eng2.world.dead_records) <= 60
        assert len(eng2.world.event_log) <= 40

        all_cps, arch_cps, roll_cps = store.get_retained_ticks()
        assert arch_cps == [0, 100, 200]
        assert roll_cps == [200, 250]  # max_rolling_checkpoints=2 evicted rolling 50, 100, 150
        cov = store.get_replay_coverage(head_tick=250)
        assert cov["retained_checkpoints"] == [0, 100, 200, 250]
        assert cov["gaps"] == [[61, 99], [161, 199]]
        assert cov["complete_history"] is False

        # Corrupt rolling 250 and confirm crash-safe fallback loads archival/rolling tick 200
        bad_cp = Path(td) / "rolling" / "cp_tick_00000250.ecp.zlib"
        bad_cp.write_bytes(b"corrupted-cp")
        latest = store.load_latest_valid()
        assert latest is not None and latest["tick"] == 200

        # Crash tail recovery on append-only metrics.jsonl + resume reconciliation
        with open(store.metric_log.path, "a", encoding="utf-8") as f:
            f.write('{"tick": 999, "corrupt_partial_crash')
        kept_rows = store.metric_log.reconcile_after_resume(200)
        verified_rows = store.metric_log.read_verified(stop_on_corrupt_tail=False)
        assert kept_rows == len(verified_rows) == 8
        assert max(r["tick"] for r in verified_rows) == 200

    # Test EvolutionReplayManager archival_interval_ticks preservation (min max_checkpoints is 5)
    rm = EvolutionReplayManager(
        checkpoint_interval=20,
        max_checkpoints=5,
        max_replay_offset=50,
        archival_interval_ticks=60,
        compact_codec=True,
    )
    e_rep = SimulationEngine(cfg, auto_checkpoints=False)
    rm.reset_root(e_rep)
    for t in range(1, 161):
        e_rep.step_once()
        rm.on_tick(e_rep, [])
    tsum = rm.timeline_summary()
    assert 0 in tsum["archival_ticks"] and 60 in tsum["archival_ticks"] and 120 in tsum["archival_ticks"]
    assert tsum["history_coverage_complete"] is False
    with pytest.raises(ReplayBoundaryError):
        rm.snapshot_for_replay(55)


def test_p0_statistical_infrastructure_reference_values_and_leakage_guards() -> None:
    """Validate paired t, Student-t CIs, Wilcoxon, Holm/BH corrections, and SeedPartitionPolicy."""
    # Exact published critical t_{0.975, df} values
    assert math.isclose(student_t_critical_975(1), 12.706204736, rel_tol=0.0, abs_tol=1e-5)
    assert math.isclose(student_t_critical_975(5), 2.570581836, rel_tol=0.0, abs_tol=1e-5)
    assert math.isclose(student_t_critical_975(19), 2.093024054, rel_tol=0.0, abs_tol=1e-5)
    assert math.isclose(student_t_critical_975(100), 1.983971519, rel_tol=0.0, abs_tol=1e-5)
    assert math.isclose(student_t_two_tailed_p(2.093024054, 19), 0.05, abs_tol=1e-7)

    # Exact Wilcoxon for n=6 strictly positive diffs: 2 / 2^6 = 0.03125
    wx6 = wilcoxon_signed_rank([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2.5, 4.0, 6.0, 7.5, 9.0, 12.0])
    assert wx6["method"] == "exact"
    assert math.isclose(wx6["p_value"], 2.0 / 64.0, abs_tol=1e-9)

    # Holm-Bonferroni & Benjamini-Hochberg known reference adjustments
    raw_p = [0.001, 0.008, 0.039, 0.45]
    holm = holm_bonferroni_adjust(raw_p)
    assert [round(x, 4) for x in holm] == [0.004, 0.024, 0.078, 0.45]
    bh = benjamini_hochberg_adjust(raw_p, exploratory_ack=True)
    assert bh["exploratory_only"] is True
    assert [round(x, 4) for x in bh["q_values"]] == [0.004, 0.016, 0.052, 0.45]

    # Paired comparison integration matches closed-form calculations
    a = [10.0, 12.0, 9.0, 11.0, 13.0]
    b = [14.0, 15.0, 13.0, 16.0, 17.0]
    comp = paired_comparison_full(a, b)
    sci_comp = paired_statistical_comparison(a, b)
    assert math.isclose(comp["mean_diff"], 4.0, abs_tol=1e-6)
    assert math.isclose(comp["mean_diff"], sci_comp["mean_diff"], abs_tol=1e-4)
    assert math.isclose(comp["p_value_t"], sci_comp["p_value_t"], abs_tol=1e-6)
    assert comp["wins_b"] == 5 and comp["wins_a"] == 0

    # Confirmatory seed-leakage detection
    policy = SeedPartitionPolicy(exploratory_seeds=(42, 101, 202), confirmatory_seeds=(808, 909, 1010))
    policy.assert_confirmatory_clean((808, 909))
    with pytest.raises(SeedLeakageError):
        policy.assert_confirmatory_clean((42, 808, 909))
    with pytest.raises(SeedLeakageError):
        SeedPartitionPolicy(exploratory_seeds=(42, 101), confirmatory_seeds=(101, 808))


def test_p0_v316_historical_revision_preserved_and_mp_worker_blas_clean() -> None:
    """Verify V3.1.6 stable fingerprint stays verified_historical_readonly and MP BLAS guard executes cleanly."""
    v316_fp = "a4c1fc9a27e9059c30218c320b74bceac3989f13e25e9348dda09bba7720b6c4"
    prov = {
        "code_version": "3.1.6",
        "source_fingerprint": v316_fp,
        "python_version": "3.12.10",
        "numpy_version": "2.5.5",
        "pydantic_version": "2.14.4",
        "platform": "Windows-11-10.0.26300-SP0",
        "machine": "AMD64",
    }
    cls = classify_artifact_compatibility(
        artifact_kind="ablation study",
        code_version="3.1.6",
        provenance=prov,
        has_manifest_sha256=True,
        raw_status="completed",
    )
    assert cls["integrity_status"] == "verified_historical_readonly"
    assert cls["compatible_for_resume"] is False
    assert cls["viewable_readonly"] is True
    assert RESEARCH_CODE_VERSION == "4.0.0"

    applied = enforce_single_thread_blas()
    assert applied["OMP_NUM_THREADS"] == "1" and applied["OPENBLAS_NUM_THREADS"] == "1"

    # End-to-end campaign with v4_fast + LongHorizonStorageConfig across w=2 workers
    cfg = _neural_cfg("feedforward")
    lh = LongHorizonStorageConfig(enabled=True, max_rolling_checkpoints=2, archival_interval_ticks=40)
    with tempfile.TemporaryDirectory() as td:
        summary = run_research_campaign(
            config=cfg,
            seeds=[42, 101],
            max_ticks=60,
            parallel_workers=2,
            checkpoint_interval=20,
            campaigns_root=td,
            compute_config=ComputeConfig.v4_fast(),
            storage_config=lh,
        )
        assert summary["status"] == "completed"
        assert len(summary["runs"]) == 2
        for r in summary["runs"]:
            assert r["final_tick"] == 60

    # Verify the preserved 260-run study on disk (if present) still loads cleanly as historical read-only
    v316_study_dir = Path("research_runs/v316_full/checkpoints")
    if (v316_study_dir / "study_1797411562_7daea1e3" / "manifest.json").exists():
        loaded = load_persisted_ablation_result("study_1797411562_7daea1e3", campaigns_root=v316_study_dir)
        assert loaded["status"] == "completed"
        assert loaded["completed_runs"] == 260
