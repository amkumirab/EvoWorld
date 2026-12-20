"""Pre-fix reproduction & hardening regression suite for EvoWorld V4.0-alpha.1 (P0)."""

from __future__ import annotations

import copy
import math
from pathlib import Path
import tempfile
import threading
import time
import zlib

import numpy as np
import pytest

from backend.analytics.statistics import (
    paired_comparison_full,
    wilcoxon_signed_rank,
)
from backend.engine.config import (
    BehaviorConfig,
    EnvironmentConfig,
    NeuralConfig,
    SimulationConfig,
    WorldConfig,
)
from backend.engine.kernel import ComputeConfig
import backend.engine.kernel as kernel_pkg
import backend.analytics.statistics as stats_pkg
from backend.engine.simulation import SimulationEngine
from backend.persistence.long_horizon import (
    LongHorizonCheckpointStore,
    LongHorizonMetricLog,
    LongHorizonStorageConfig,
)
from backend.persistence.replay import EvolutionReplayManager, ReplayBoundaryError
from backend.persistence.serializer import (
    SAVE_SCHEMA_VERSION,
    SaveValidationError,
    export_simulation_state,
    import_simulation_state,
)
from backend.scenarios.neuroevolution_study import (
    resume_ablation_study,
    run_neuroevolution_ablation_study,
)
from backend.scenarios.research_runner import (
    RESEARCH_CODE_VERSION,
    ResearchCheckpointError,
    UnknownSourceRevisionError,
    classify_artifact_compatibility,
    compute_canonical_state_hash,
    resume_research_campaign,
    run_research_campaign,
)


def _recurrent_neural_cfg(seed: int = 42, pop: int = 35) -> SimulationConfig:
    return SimulationConfig(
        seed=seed,
        world=WorldConfig(
            width=800.0,
            height=600.0,
            initial_population=pop,
            initial_predators=4,
            initial_omnivores=4,
            carrying_capacity_soft=150,
            max_population=200,
            initial_food=80,
            max_food=180,
        ),
        environment=EnvironmentConfig(
            terrain_enabled=False,
        ),
        behavior=BehaviorConfig(brain_mode="neural"),
        neural=NeuralConfig(
            architecture="recurrent",
            init_mode="behavior_informed",
            memory_size=3,
            connection_evolution=True,
            sensory_mode="standard",
            input_size=18,
            hidden_size=12,
            output_size=6,
        ),
    )


def test_defect_1a_research_campaign_resume_preserves_compute_config_parity(tmp_path: Path) -> None:
    """Uninterrupted v4_fast campaign and cancelled+resumed campaign MUST match canonical hash exactly."""
    cfg = _recurrent_neural_cfg(seed=42, pop=35)
    cc = ComputeConfig.v4_fast()

    ref_root = tmp_path / "ref"
    uninterrupted = run_research_campaign(
        config=cfg,
        seeds=[42],
        max_ticks=35,
        checkpoint_interval=5,
        evaluate_benchmarks=False,
        campaigns_root=ref_root,
        compute_config=cc,
    )
    assert uninterrupted["status"] == "completed"
    ref_hash = uninterrupted["runs"][0]["canonical_state_hash"]

    res_root = tmp_path / "res"
    cancel_ev = threading.Event()

    def _on_prog(_done: int, _total: int, info: dict) -> None:
        if int(info.get("completed_ticks", 0)) >= 12:
            cancel_ev.set()

    partial = run_research_campaign(
        config=cfg,
        seeds=[42],
        max_ticks=35,
        checkpoint_interval=5,
        evaluate_benchmarks=False,
        campaigns_root=res_root,
        cancel_event=cancel_ev,
        progress_cb=_on_prog,
        compute_config=cc,
    )
    assert partial["status"] == "cancelled"
    cid = partial["campaign_id"]

    resumed = resume_research_campaign(campaign_id=cid, campaigns_root=res_root)
    assert resumed["status"] == "completed"
    assert resumed["reproducibility_guarantee"] == "same_environment_deterministic"
    assert resumed["runs"][0]["canonical_state_hash"] == ref_hash
    assert resumed["execution_config"]["compute_config"] == cc.to_dict()


def test_defect_1b_ablation_study_resume_preserves_compute_config_parity(tmp_path: Path) -> None:
    """Uninterrupted vs cancelled+resumed v4_fast ablation cell MUST execute with identical kernel & match hashes."""
    cc = ComputeConfig.v4_fast()
    ref_out = run_neuroevolution_ablation_study(
        profile="smoke",
        group_ids=["C_informed_recurrent_no_mem"],
        seeds=[42],
        max_ticks=25,
        population_size=28,
        evaluate_benchmarks=False,
        parallel_workers=1,
        checkpoint_interval=5,
        campaigns_root=tmp_path / "ab_ref",
        compute_config=cc,
    )
    assert ref_out["status"] == "completed"

    cancel_ev = threading.Event()

    def _on_prog(_done: int, _total: int, info: dict) -> None:
        if int(info.get("completed_ticks", 0)) >= 10:
            cancel_ev.set()

    part_out = run_neuroevolution_ablation_study(
        profile="smoke",
        group_ids=["C_informed_recurrent_no_mem"],
        seeds=[42],
        max_ticks=25,
        population_size=28,
        evaluate_benchmarks=False,
        parallel_workers=1,
        checkpoint_interval=5,
        campaigns_root=tmp_path / "ab_res",
        cancel_event=cancel_ev,
        progress_cb=_on_prog,
        compute_config=cc,
    )
    assert part_out["status"] == "cancelled"
    sid = part_out["study_id"]

    res_out = resume_ablation_study(study_id=sid, campaigns_root=tmp_path / "ab_res")
    assert res_out["status"] == "completed"
    assert res_out["execution_config"]["compute_config"] == cc.to_dict()
    r_ref = ref_out["raw_runs"][0]
    r_res = res_out["raw_runs"][0]
    assert r_res["final_population"] == r_ref["final_population"]
    assert r_res["total_births"] == r_ref["total_births"]
    assert r_res["total_deaths"] == r_ref["total_deaths"]
    assert r_res["canonical_state_hash"] == r_ref["canonical_state_hash"]


def test_defect_2_compressed_compact_replay_and_malformed_decoding() -> None:
    """Historical replay, forecast, and branch restore MUST work on compact_codec=True and reject invalid blobs cleanly."""
    cfg = _recurrent_neural_cfg(seed=77, pop=25)
    cc = ComputeConfig.v4_fast()
    eng = SimulationEngine(cfg, auto_checkpoints=False, compute_config=cc)
    rm = EvolutionReplayManager(
        checkpoint_interval=10,
        max_checkpoints=5,
        max_replay_offset=40,
        archival_interval_ticks=20,
        compact_codec=True,
    )
    rm.reset_root(eng)
    recorded_tick_15_hash: str | None = None
    for t in range(1, 26):
        eng.step_once()
        rm.on_tick(eng, [])
        if t == 15:
            recorded_tick_15_hash = compute_canonical_state_hash(eng)

    replayed = rm.replay_to_tick(15)
    assert replayed["mode"] == "historical_replay"
    assert replayed["frame"]["tick"] == 15
    assert len(replayed["frame"]["organisms"]) > 0
    assert replayed["execution_config"]["compute_config"] == cc.to_dict()

    # Verify corrupt compact payload raises cleanly without mutating active timeline
    br = rm.active_branch
    before_cps = list(br.checkpoints.keys())
    bad_payload = zlib.compress(b'{"__compact_format__":"unknown_format_v99","tick":0}')
    br.checkpoints[10].compressed_state = bad_payload
    with pytest.raises((SaveValidationError, ReplayBoundaryError, ValueError)):
        rm.replay_to_tick(15)
    assert list(br.checkpoints.keys()) == before_cps


def test_defect_3_compute_config_preserved_across_save_replay_forecast_branch() -> None:
    """Save->Import, Replay, Forecast, and Branch MUST preserve non-default ComputeConfig."""
    cfg = _recurrent_neural_cfg(seed=55, pop=25)
    cc = ComputeConfig.v4_fast()
    eng = SimulationEngine(cfg, auto_checkpoints=False, compute_config=cc)
    rm = EvolutionReplayManager(checkpoint_interval=10, max_checkpoints=5, compact_codec=True)
    rm.reset_root(eng)
    for _ in range(20):
        eng.step_once()
        rm.on_tick(eng, [])

    saved = export_simulation_state(eng)
    assert SAVE_SCHEMA_VERSION == "4.6.0"
    assert saved["schema_version"] == "4.6.0"
    assert saved["execution_config"]["compute_config"] == cc.to_dict()

    imported = import_simulation_state(saved)
    assert imported.compute_config == cc
    assert imported.world.compute_config == cc

    forecast = rm.forecast_from_checkpoint(10, 5)
    assert forecast["execution_config"]["compute_config"] == cc.to_dict()

    replayed = rm.replay_to_tick(15)
    assert replayed["execution_config"]["compute_config"] == cc.to_dict()

    branched = rm.restore_engine_at_checkpoint(10)
    assert branched.compute_config == cc
    assert branched.world.compute_config == cc
    branched.run_ticks(10)
    b_rep = rm.replay_to_tick(15)
    assert b_rep["execution_config"]["compute_config"] == cc.to_dict()


def test_defect_4_corrupted_primary_checkpoint_recovers_from_long_horizon_backup(tmp_path: Path) -> None:
    """Corrupting the primary seed checkpoint MUST recover seamlessly from verified LongHorizonCheckpointStore backup."""
    cfg = _recurrent_neural_cfg(seed=42, pop=28)
    cc = ComputeConfig.v4_fast()
    lh = LongHorizonStorageConfig(
        enabled=True,
        max_rolling_checkpoints=3,
        archival_interval_ticks=10,
        compact_codec=True,
    )
    cancel_ev = threading.Event()

    def _on_prog(_done: int, _total: int, info: dict) -> None:
        if int(info.get("completed_ticks", 0)) >= 22:
            cancel_ev.set()

    out = run_research_campaign(
        config=cfg,
        seeds=[42],
        max_ticks=40,
        checkpoint_interval=10,
        evaluate_benchmarks=False,
        campaigns_root=tmp_path,
        cancel_event=cancel_ev,
        progress_cb=_on_prog,
        compute_config=cc,
        storage_config=lh,
    )
    assert out["status"] == "cancelled"
    cid = out["campaign_id"]
    camp_dir = tmp_path / cid
    primary_cp = camp_dir / "checkpoints" / "seed_42_idx_0.json.zlib"
    assert primary_cp.exists()
    # Corrupt primary checkpoint bytes on disk
    primary_cp.write_bytes(b"corrupted-zlib-payload")

    resumed = resume_research_campaign(campaign_id=cid, campaigns_root=tmp_path)
    assert resumed["status"] == "completed"
    assert resumed["runs"][0]["final_tick"] == 40
    assert resumed.get("recovery_events"), "Expected explicit recovery event recorded when fallback restored backup"


def test_defect_5_replay_coverage_excludes_corrupt_and_detects_tick_mismatch(tmp_path: Path) -> None:
    """LongHorizonCheckpointStore must exclude unreadable/corrupt checkpoints from replay coverage and reject tick spoofing."""
    cfg = _recurrent_neural_cfg(seed=19, pop=20)
    eng = SimulationEngine(cfg, auto_checkpoints=False)
    store = LongHorizonCheckpointStore(
        tmp_path / "lh_store",
        LongHorizonStorageConfig(enabled=True, max_rolling_checkpoints=4, archival_interval_ticks=20, compact_codec=True),
        max_replay_offset=30,
    )
    store.save_checkpoint(export_simulation_state(eng), head_tick=0)
    for t in (10, 20, 30):
        eng.run_ticks(10)
        store.save_checkpoint(export_simulation_state(eng), head_tick=t)

    # Corrupt rolling checkpoint for tick 30
    cp30 = store.rolling_dir / f"cp_tick_{30:08d}.ecp.zlib"
    cp30.write_bytes(b"corrupt")
    # Spoof filename tick for tick 20 by renaming cp_tick_00000020 to cp_tick_00000025
    cp20 = store.rolling_dir / f"cp_tick_{20:08d}.ecp.zlib"
    cp25 = store.rolling_dir / f"cp_tick_{25:08d}.ecp.zlib"
    cp20.rename(cp25)

    cov = store.get_replay_coverage(head_tick=30)
    assert 30 not in cov["retained_checkpoints"]
    assert 25 not in cov["retained_checkpoints"]
    assert 20 in cov["archival_ticks"]
    latest = store.load_latest_valid()
    assert latest is not None and latest["tick"] == 20


def test_defect_6_statistics_rejects_unequal_lengths_and_verifies_blas_info() -> None:
    """Statistical tests must reject mismatched lengths without silent truncation, and BLAS probe must report runtime library."""
    with pytest.raises(ValueError, match="equal length"):
        paired_comparison_full([1.0, 2.0, 3.0], [1.5, 2.5])
    with pytest.raises(ValueError, match="equal length"):
        wilcoxon_signed_rank([1.0, 2.0, 3.0], [1.5, 2.5])

    align_fn = getattr(stats_pkg, "align_paired_by_seed", None)
    assert align_fn is not None, "align_paired_by_seed missing from statistics.py"
    a, b = align_fn({42: 10.0, 101: 12.0}, {101: 15.0, 42: 13.0})
    assert a == [10.0, 12.0] and b == [13.0, 15.0]
    with pytest.raises(ValueError):
        align_fn({42: 10.0, 101: 12.0}, {42: 13.0})

    blas_fn = getattr(kernel_pkg, "get_runtime_blas_info", None)
    assert blas_fn is not None, "get_runtime_blas_info missing from kernel/__init__.py"
    blas_info = blas_fn()
    assert isinstance(blas_info, dict)
    assert "blas_library" in blas_info and "active_num_threads" in blas_info



def test_kernel_modes_csr_only_and_reference_resume_parity_and_no_bypass(tmp_path: Path) -> None:
    """Both reference and csr_only resume identically; allow_mixed_environment cannot bypass kernel mismatch."""
    import json

    cfg = _recurrent_neural_cfg(seed=42, pop=26)
    for cc in (ComputeConfig.reference(), ComputeConfig.csr_only()):
        ref_root = tmp_path / f"ref_{cc.execution_mode_label()}"
        un = run_research_campaign(
            config=cfg,
            seeds=[42],
            max_ticks=25,
            checkpoint_interval=5,
            evaluate_benchmarks=False,
            campaigns_root=ref_root,
            compute_config=cc,
        )
        res_root = tmp_path / f"res_{cc.execution_mode_label()}"
        cancel_ev = threading.Event()
        partial = run_research_campaign(
            config=cfg,
            seeds=[42],
            max_ticks=25,
            checkpoint_interval=5,
            evaluate_benchmarks=False,
            campaigns_root=res_root,
            cancel_event=cancel_ev,
            progress_cb=lambda d, t, i: cancel_ev.set() if int(i.get("completed_ticks", 0)) >= 10 else None,
            compute_config=cc,
        )
        assert partial["status"] == "cancelled"
        resumed = resume_research_campaign(campaign_id=partial["campaign_id"], campaigns_root=res_root)
        assert resumed["runs"][0]["canonical_state_hash"] == un["runs"][0]["canonical_state_hash"]
        assert resumed["execution_config"]["compute_config"] == cc.to_dict()

    # Tampering execution_config compute_config inside manifest must NOT be bypassed by allow_mixed_environment=True
    res_dir = tmp_path / "res_csr_only"
    camp_dirs = list(res_dir.glob("camp_*"))
    assert camp_dirs
    mpath = camp_dirs[0] / "manifest.json"
    m = json.loads(mpath.read_text(encoding="utf-8"))
    m["execution_config"]["compute_config"] = ComputeConfig.reference().to_dict()
    m["execution_config"]["execution_mode"] = "reference"
    m["status"] = "cancelled"
    m.pop("manifest_sha256", None)
    mpath.write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(ResearchCheckpointError):
        resume_research_campaign(campaign_id=camp_dirs[0].name, campaigns_root=res_dir, allow_mixed_environment=True)


def test_alpha0_historical_artifact_readonly_non_resumable_and_mixed_study_arm_blocked(tmp_path: Path) -> None:
    """Alpha.0 incomplete artifact lacking execution_config cannot be resumed; tampering cell kernel fails loudly."""
    import json

    alpha0_fp = "f813f65837080e58833a634f86958f3799d29dc26d24392674271dd09ec7b274"
    cls = classify_artifact_compatibility(
        artifact_kind="campaign",
        code_version="4.0.0-alpha.0",
        provenance={
            "code_version": "4.0.0-alpha.0",
            "compatibility_tag": "evoworld_research_v2",
            "source_fingerprint": alpha0_fp,
            "python_version": "3.12.10",
            "numpy_version": "2.5.5",
        },
        has_manifest_sha256=True,
        raw_status="cancelled",
    )
    assert cls["integrity_status"] == "verified_historical_readonly"
    assert cls["compatible_for_resume"] is False

    # Mixing compute kernels across ablation study checkpoint is strictly rejected
    cc = ComputeConfig.v4_fast()
    study_dir_root = tmp_path / "ab"
    cancel_ev = threading.Event()
    part = run_neuroevolution_ablation_study(
        profile="smoke",
        group_ids=["B_informed_feedforward", "C_informed_recurrent_no_mem"],
        seeds=[42],
        max_ticks=20,
        population_size=24,
        evaluate_benchmarks=False,
        checkpoint_interval=5,
        campaigns_root=study_dir_root,
        cancel_event=cancel_ev,
        progress_cb=lambda d, t, i: cancel_ev.set() if int(i.get("completed_ticks", 0)) >= 10 else None,
        compute_config=cc,
    )
    assert part["status"] == "cancelled"
    sdir = study_dir_root / part["study_id"]
    cps = list((sdir / "checkpoints").glob("*.json.zlib"))
    if cps:
        cp = cps[0]
        env = json.loads(zlib.decompress(cp.read_bytes()).decode("utf-8"))
        env["execution_config"] = {
            "compute_config": ComputeConfig.reference().to_dict(),
            "execution_mode": "reference",
            "storage_config": LongHorizonStorageConfig().to_dict(),
        }
        cp.write_bytes(zlib.compress(json.dumps(env).encode("utf-8")))
        with pytest.raises(ResearchCheckpointError):
            resume_ablation_study(study_id=part["study_id"], campaigns_root=study_dir_root)


def test_schema_410_legacy_320_migration_and_strict_execution_validation() -> None:
    """Genuine V3.2.0 & V4.1.0/4.2.0/4.3.0 saves migrate cleanly to 4.4.0 while 4.4.0 rejects invalid execution_config & silent mode switches."""
    cfg = _recurrent_neural_cfg(seed=33, pop=22)
    eng = SimulationEngine(cfg, auto_checkpoints=False, compute_config=ComputeConfig.v4_fast())
    eng.run_ticks(15)
    saved_43 = export_simulation_state(eng)
    assert saved_43["schema_version"] == "4.6.0"

    # Simulate legacy 3.2.0 save without execution_config
    legacy_32 = copy.deepcopy(saved_43)
    legacy_32["schema_version"] = "3.2.0"
    legacy_32.pop("execution_config", None)
    mig = import_simulation_state(legacy_32)
    assert mig.compute_config == ComputeConfig.reference()
    assert any("3.2" in w or "execution_config" in w for w in mig.migration_warnings)
    resaved_43 = export_simulation_state(mig)
    assert resaved_43["schema_version"] == "4.6.0"
    assert compute_canonical_state_hash(import_simulation_state(resaved_43)) == compute_canonical_state_hash(mig)

    # Current 4.3.0 missing execution_config rejected
    missing_ec = copy.deepcopy(saved_43)
    missing_ec.pop("execution_config", None)
    with pytest.raises(SaveValidationError, match="execution_config"):
        import_simulation_state(missing_ec)

    # Invalid kernel value rejected
    bad_ec = copy.deepcopy(saved_43)
    bad_ec["execution_config"]["compute_config"]["neural_kernel"] = "gpu_magic"
    with pytest.raises(SaveValidationError):
        import_simulation_state(bad_ec)

    # Silent compute-mode change during 4.3.0 import rejected without explicit override
    with pytest.raises(SaveValidationError, match="allow_compute_mode_override"):
        import_simulation_state(saved_43, compute_config=ComputeConfig.reference())
    switched = import_simulation_state(
        saved_43, compute_config=ComputeConfig.reference(), allow_compute_mode_override=True
    )
    assert switched.compute_config == ComputeConfig.reference()
    assert any("override" in w.lower() for w in switched.migration_warnings)


def test_subprocess_crash_recovery_long_horizon_and_metric_streaming(tmp_path: Path) -> None:
    """Real child process termination + corrupted primary checkpoint recovers via LongHorizonCheckpointStore cleanly."""
    import json
    import os
    import subprocess
    import sys

    evo_root = Path(__file__).resolve().parents[2]
    worker_script = tmp_path / "crash_worker.py"
    camp_root = tmp_path / "campaigns"
    worker_script.write_text(
        f"""
import sys
sys.path.insert(0, {str(evo_root)!r})
from backend.engine.config import BehaviorConfig, EnvironmentConfig, NeuralConfig, SimulationConfig, WorldConfig
from backend.engine.kernel import ComputeConfig
from backend.persistence.long_horizon import LongHorizonStorageConfig
from backend.scenarios.research_runner import run_research_campaign

cfg = SimulationConfig(
    seed=42,
    world=WorldConfig(width=800.0, height=600.0, initial_population=26, initial_predators=4, initial_omnivores=4, carrying_capacity_soft=150, max_population=200, initial_food=80, max_food=180),
    environment=EnvironmentConfig(terrain_enabled=False),
    behavior=BehaviorConfig(brain_mode="neural"),
    neural=NeuralConfig(architecture="recurrent", init_mode="behavior_informed", memory_size=3, connection_evolution=True, sensory_mode="standard", input_size=18, hidden_size=12, output_size=6),
)
lh = LongHorizonStorageConfig(enabled=True, max_rolling_checkpoints=2, archival_interval_ticks=10, compact_codec=True, metric_log_interval_ticks=5)
run_research_campaign(
    config=cfg,
    seeds=[42],
    max_ticks=250,
    checkpoint_interval=10,
    evaluate_benchmarks=False,
    campaigns_root={str(camp_root)!r},
    compute_config=ComputeConfig.v4_fast(),
    storage_config=lh,
)
""",
        encoding="utf-8",
    )
    sub_env = dict(os.environ)
    sub_env["PYTHONPATH"] = str(evo_root)
    proc = subprocess.Popen([sys.executable, str(worker_script)], cwd=str(evo_root), env=sub_env)
    deadline = time.time() + 25.0
    cid: str | None = None
    try:
        while time.time() < deadline:
            cands = list(camp_root.glob("camp_*"))
            if cands:
                lh_dir = cands[0] / "lh_seed_42_idx_0"
                arch_dir = lh_dir / "archival"
                mlog = lh_dir / "metrics.jsonl"
                if arch_dir.exists() and (arch_dir / f"arch_tick_{10:08d}.ecp.zlib").exists() and mlog.exists():
                    cid = cands[0].name
                    break
            if proc.poll() is not None:
                cid = cands[0].name if cands else None
                break
            time.sleep(0.05)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)

    assert cid is not None
    camp_dir = camp_root / cid
    # Remove any lock left by SIGKILL if expired or verify stale lease recovery, corrupt primary cp if present, and append torn JSON line
    mlog_path = camp_dir / "lh_seed_42_idx_0" / "metrics.jsonl"
    mlog_path.write_text(mlog_path.read_text(encoding="utf-8") + '{"tick":999,"torn_write', encoding="utf-8")
    prim_cp = camp_dir / "checkpoints" / "seed_42_idx_0.json.zlib"
    if prim_cp.exists():
        prim_cp.write_bytes(b"corrupted-by-kill")

    resumed = resume_research_campaign(campaign_id=cid, campaigns_root=camp_root)
    assert resumed["status"] == "completed"
    assert resumed["runs"][0]["final_tick"] == 250
    rows = LongHorizonMetricLog(mlog_path).read_verified(stop_on_corrupt_tail=True)
    assert rows and all(int(r["tick"]) <= 250 for r in rows)

    # Mid-file corruption MUST raise loudly (never silently dropped)
    tampered_log = tmp_path / "mid_corrupt.jsonl"
    ml = LongHorizonMetricLog(tampered_log)
    ml.append_metric({"tick": 5, "pop": 10})
    ml.append_metric({"tick": 10, "pop": 12})
    lines = tampered_log.read_text(encoding="utf-8").splitlines()
    lines[0] = '{"tick":5,"pop":999,"row_sha256":"0000"}'
    tampered_log.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="checksum"):
        ml.read_verified(stop_on_corrupt_tail=True)


def test_statistical_oracle_cross_checks_and_confirmatory_seed_guard(tmp_path: Path) -> None:
    """Exact cross-checks for t, p, dz, Wilcoxon exact+tie-approx, Holm, BH, percentile CI label, and seed guards."""
    from backend.analytics.statistics import (
        SeedLeakageError,
        benjamini_hochberg_adjust,
        holm_bonferroni_adjust,
        student_t_two_tailed_p,
    )

    # Zero-variance non-zero diffs and zero diffs
    eq_stats = paired_comparison_full([5.0, 5.0, 5.0], [5.0, 5.0, 5.0])
    assert eq_stats["p_value_t"] == 1.0 and eq_stats["cohens_dz"] is None
    assert eq_stats["bootstrap_ci_method"] == "percentile"

    # Tied Wilcoxon n > 16 triggers tie-corrected normal approx cleanly
    a_tie = [float(i) for i in range(20)]
    b_tie = [float(i) + (1.0 if i % 2 == 0 else 2.0) for i in range(20)]
    wx_tie = wilcoxon_signed_rank(a_tie, b_tie)
    assert wx_tie["method"] == "normal_approx_tie_corrected"
    assert 0.0 <= wx_tie["p_value"] < 0.001

    # Reject NaN and bool cleanly
    with pytest.raises(ValueError):
        paired_comparison_full([1.0, float("nan")], [2.0, 3.0])
    with pytest.raises(ValueError):
        paired_comparison_full([True, False], [1.0, 2.0])  # type: ignore[list-item]

    # Insufficient n < 2 returns null parametric stats cleanly
    n1 = paired_comparison_full([10.0], [15.0])
    assert n1["n"] == 1 and n1["std_diff"] is None and n1["p_value_t"] is None

    # Closed-form check for Holm & BH & t
    assert math.isclose(student_t_two_tailed_p(2.776445105, 4), 0.05, abs_tol=1e-6)
    assert holm_bonferroni_adjust([0.01, 0.04]) == pytest.approx([0.02, 0.04], abs=1e-9)
    assert benjamini_hochberg_adjust([0.01, 0.04])["q_values"] == pytest.approx([0.02, 0.04], abs=1e-9)

    # Confirmatory preregistered run rejecting pilot seed reuse via SeedPartitionPolicy
    with pytest.raises(SeedLeakageError):
        run_neuroevolution_ablation_study(
            profile="smoke",
            group_ids=["B_informed_feedforward"],
            seeds=[42, 101],
            max_ticks=5,
            evaluate_benchmarks=False,
            campaigns_root=tmp_path / "leak",
            preregistered=True,
        )
