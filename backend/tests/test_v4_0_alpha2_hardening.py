"""Pre-fix reproduction & hardening tests for EvoWorld V4.0-alpha.2 (Phase A1-A4)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import shutil
import threading

import pytest

from backend.engine.config import BehaviorConfig, EnvironmentConfig, NeuralConfig, SimulationConfig, WorldConfig
from backend.engine.kernel import ComputeConfig, get_runtime_blas_info
from backend.persistence.long_horizon import LongHorizonMetricLog, LongHorizonStorageConfig
from backend.scenarios.neuroevolution_study import run_neuroevolution_ablation_study
import backend.scenarios.research_runner as rr


def _tiny_neural_cfg(seed: int = 42, pop: int = 18) -> SimulationConfig:
    return SimulationConfig(
        seed=seed,
        world=WorldConfig(
            width=700.0,
            height=500.0,
            initial_population=pop,
            initial_predators=2,
            initial_omnivores=2,
            carrying_capacity_soft=100,
            max_population=140,
            initial_food=60,
            max_food=120,
        ),
        environment=EnvironmentConfig(terrain_enabled=False),
        behavior=BehaviorConfig(brain_mode="neural"),
        neural=NeuralConfig(
            architecture="feedforward",
            init_mode="behavior_informed",
            memory_size=0,
            sensory_mode="standard",
            input_size=18,
            hidden_size=12,
            output_size=6,
        ),
    )


def test_a1_metric_log_rejects_complete_corrupt_final_record_and_preserves_file(tmp_path: Path) -> None:
    """Complete JSON row with bad checksum on final line MUST raise loudly and preserve original file."""
    log_path = tmp_path / "metrics.jsonl"
    ml = LongHorizonMetricLog(log_path)
    ml.append_metric({"tick": 5, "population": 20})
    ml.append_metric({"tick": 10, "population": 22})
    orig_bytes = log_path.read_bytes()

    # Complete syntactically valid JSON final record with bad checksum
    bad_final = orig_bytes + b'{"tick":15,"population":999,"row_sha256":"' + (b"0" * 64) + b'"}\n'
    log_path.write_bytes(bad_final)
    before_fail = log_path.read_bytes()

    with pytest.raises(ValueError, match="(?i)checksum|corrupt|row_sha256"):
        ml.read_verified(stop_on_corrupt_tail=True)
    with pytest.raises(ValueError, match="(?i)checksum|corrupt|row_sha256"):
        ml.reconcile_after_resume(100)
    assert log_path.read_bytes() == before_fail

    # Incomplete JSON fragment at EOF IS a genuine crash tail -> truncated cleanly
    torn = orig_bytes + b'{"tick":15,"popula'
    log_path.write_bytes(torn)
    verified = ml.read_verified(stop_on_corrupt_tail=True)
    assert [int(r["tick"]) for r in verified] == [5, 10]
    kept = ml.reconcile_after_resume(10)
    assert kept == 2
    assert log_path.read_bytes() == orig_bytes


def test_a2_ablation_rejects_unsupported_enabled_long_horizon_storage(tmp_path: Path) -> None:
    """Ablation runner MUST reject LongHorizonStorageConfig(enabled=True) explicitly instead of advertising inactive storage."""
    lh = LongHorizonStorageConfig(enabled=True, max_rolling_checkpoints=2, archival_interval_ticks=10)
    with pytest.raises(ValueError, match="(?i)not supported|storage_config|long.?horizon"):
        run_neuroevolution_ablation_study(
            profile="smoke",
            group_ids=["B_informed_feedforward"],
            seeds=[42],
            max_ticks=10,
            population_size=16,
            evaluate_benchmarks=False,
            campaigns_root=tmp_path,
            storage_config=lh,
        )
    assert list(tmp_path.glob("*")) == []


def test_a3_effective_blas_runtime_compatibility_and_path_invariance() -> None:
    """BLAS backend, version, and effective thread count must affect compatibility while ignoring filesystem paths."""
    blas = get_runtime_blas_info()
    assert "blas_identity" in blas or ("blas_library" in blas and "build_blas" in blas)
    base_prov = rr.get_runtime_provenance_metadata(rr.CAMPAIGN_COMPATIBILITY_TAG)
    assert "blas_info" in base_prov
    binfo = base_prov["blas_info"]
    assert isinstance(binfo, dict)
    # Path-free effective identity must be captured cleanly
    eff_cur = copy.deepcopy(base_prov)

    # Identical identity with differing install path MUST NOT mismatch
    alt_path_prov = copy.deepcopy(base_prov)
    alt_path_prov["blas_info"]["threadpool_info"] = [
        {"user_api": "blas", "internal_api": binfo.get("blas_library"), "filepath": "/opt/env_a/libopenblas.so", "num_threads": binfo.get("active_num_threads")}
    ]
    eff_cur["blas_info"]["threadpool_info"] = [
        {"user_api": "blas", "internal_api": binfo.get("blas_library"), "filepath": "C:\\env_b\\openblas.dll", "num_threads": binfo.get("active_num_threads")}
    ]
    assert rr.verify_runtime_provenance_compatibility(alt_path_prov, eff_cur, allow_mixed_environment=False) == []

    # Different BLAS backend MUST fail default deterministic compatibility check
    mkl_prov = copy.deepcopy(base_prov)
    mkl_prov["blas_info"]["blas_library"] = "mkl-simulated"
    mkl_prov["blas_info"]["build_blas"] = {"name": "mkl-simulated", "version": "2024.0"}
    with pytest.raises(rr.ResearchCheckpointError, match="(?i)blas|runtime|numerical"):
        rr.verify_runtime_provenance_compatibility(mkl_prov, base_prov, allow_mixed_environment=False)
    mismatches = rr.verify_runtime_provenance_compatibility(mkl_prov, base_prov, allow_mixed_environment=True)
    assert any("blas" in m.lower() for m in mismatches)

    # Unavailable BLAS info on current revision must NOT claim silent deterministic compatibility
    missing_blas_prov = copy.deepcopy(base_prov)
    missing_blas_prov.pop("blas_info", None)
    with pytest.raises(rr.ResearchCheckpointError, match="(?i)blas|unavailable|numerical"):
        rr.verify_runtime_provenance_compatibility(missing_blas_prov, base_prov, allow_mixed_environment=False)


def test_a4_foreign_checkpoint_rejected_distinctly_and_never_auto_recovered(tmp_path: Path) -> None:
    """Copying another campaign's valid checkpoint MUST raise ForeignCheckpointError and NEVER silently use backup."""
    cfg = _tiny_neural_cfg(seed=42, pop=18)
    lh = LongHorizonStorageConfig(enabled=True, max_rolling_checkpoints=3, archival_interval_ticks=10)
    cc = ComputeConfig.v4_fast()

    # Campaign A: interrupted after tick 10 checkpoint (has valid backup in lh_seed_42_idx_0)
    root_a = tmp_path / "camp_a"
    ev_a = threading.Event()
    res_a = rr.run_research_campaign(
        config=cfg,
        seeds=[42],
        max_ticks=30,
        checkpoint_interval=10,
        evaluate_benchmarks=False,
        campaigns_root=root_a,
        cancel_event=ev_a,
        progress_cb=lambda d, t, i: ev_a.set() if int(i.get("completed_ticks", 0)) >= 12 else None,
        compute_config=cc,
        storage_config=lh,
    )
    assert res_a["status"] == "cancelled"
    cid_a = res_a["campaign_id"]

    # Campaign B: valid checkpoint for same seed 42, different campaign_id
    root_b = tmp_path / "camp_b"
    ev_b = threading.Event()
    res_b = rr.run_research_campaign(
        config=cfg,
        seeds=[42],
        max_ticks=30,
        checkpoint_interval=10,
        evaluate_benchmarks=False,
        campaigns_root=root_b,
        cancel_event=ev_b,
        progress_cb=lambda d, t, i: ev_b.set() if int(i.get("completed_ticks", 0)) >= 12 else None,
        compute_config=cc,
        storage_config=lh,
    )
    cid_b = res_b["campaign_id"]

    cp_a = root_a / cid_a / "checkpoints" / "seed_42_idx_0.json.zlib"
    cp_b = root_b / cid_b / "checkpoints" / "seed_42_idx_0.json.zlib"
    assert cp_a.exists() and cp_b.exists()
    shutil.copy2(cp_b, cp_a)
    copied_bytes = cp_a.read_bytes()

    foreign_cls = getattr(rr, "ForeignCheckpointError", None)
    assert foreign_cls is not None, "ForeignCheckpointError class missing from research_runner"
    with pytest.raises(foreign_cls):
        rr.resume_research_campaign(campaign_id=cid_a, campaigns_root=root_a)
    # Foreign primary checkpoint must remain untouched (not overwritten by backup fallback)
    assert cp_a.read_bytes() == copied_bytes


def test_a1_midfile_corruption_rejected_and_preserves_file(tmp_path: Path) -> None:
    """Mid-file checksum corruption must raise loudly and never truncate valid trailing rows or alter disk."""
    log_path = tmp_path / "metrics_mid.jsonl"
    ml = LongHorizonMetricLog(log_path)
    ml.append_metric({"tick": 5, "population": 20})
    ml.append_metric({"tick": 10, "population": 21})
    ml.append_metric({"tick": 15, "population": 22})
    lines = log_path.read_text(encoding="utf-8").splitlines()
    row1 = json.loads(lines[1])
    row1["population"] = 9999  # Keep original row_sha256 -> invalid
    lines[1] = json.dumps(row1, separators=(",", ":"))
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    before = log_path.read_bytes()

    with pytest.raises(ValueError, match="(?i)checksum|corrupt|row_sha256"):
        ml.read_verified(stop_on_corrupt_tail=True)
    with pytest.raises(ValueError, match="(?i)checksum|corrupt|row_sha256"):
        ml.reconcile_after_resume(100)
    assert log_path.read_bytes() == before


def test_a3_worker_vs_parent_blas_captured_and_parent_restored(tmp_path: Path) -> None:
    """Worker BLAS clamps to 1 thread and is recorded separately while parent BLAS settings are restored."""
    before_parent = get_runtime_blas_info()
    cfg = _tiny_neural_cfg(seed=42, pop=16)
    res = rr.run_research_campaign(
        config=cfg,
        seeds=[42, 43],
        max_ticks=8,
        parallel_workers=2,
        checkpoint_interval=0,
        evaluate_benchmarks=False,
        campaigns_root=tmp_path,
        compute_config=ComputeConfig.v4_fast(),
    )
    assert res["status"] == "completed"
    after_parent = get_runtime_blas_info()
    assert after_parent.get("active_num_threads") == before_parent.get("active_num_threads")
    for run in res["runs"]:
        wblas = run.get("worker_blas_info")
        pblas = run.get("parent_blas_info")
        assert isinstance(wblas, dict) and isinstance(pblas, dict)
        assert wblas["blas_identity"]["active_num_threads"] == 1


def test_a4_incompatible_checkpoint_rejected_while_corruption_recovers(tmp_path: Path) -> None:
    """Incompatible checkpoint raises IncompatibleCheckpointError without backup fallback; accidental corruption recovers."""
    import hashlib
    import zlib

    cfg = _tiny_neural_cfg(seed=42, pop=18)
    lh = LongHorizonStorageConfig(enabled=True, max_rolling_checkpoints=3, archival_interval_ticks=10)
    cc = ComputeConfig.v4_fast()

    ev = threading.Event()
    res = rr.run_research_campaign(
        config=cfg,
        seeds=[42],
        max_ticks=25,
        checkpoint_interval=10,
        evaluate_benchmarks=False,
        campaigns_root=tmp_path,
        cancel_event=ev,
        progress_cb=lambda d, t, i: ev.set() if int(i.get("completed_ticks", 0)) >= 12 else None,
        compute_config=cc,
        storage_config=lh,
    )
    cid = res["campaign_id"]
    cp_path = tmp_path / cid / "checkpoints" / "seed_42_idx_0.json.zlib"
    orig_bytes = cp_path.read_bytes()

    # Incompatible primary checkpoint (tampered config_fingerprint with valid outer envelope sha256)
    env = json.loads(zlib.decompress(orig_bytes).decode("utf-8"))
    env["config_fingerprint"] = "deadbeef" * 8
    env.pop("envelope_sha256", None)
    env["envelope_sha256"] = hashlib.sha256(
        json.dumps(env, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    cp_path.write_bytes(zlib.compress(json.dumps(env, sort_keys=True, separators=(",", ":")).encode("utf-8")))
    incompat_bytes = cp_path.read_bytes()

    with pytest.raises(rr.IncompatibleCheckpointError):
        rr.resume_research_campaign(campaign_id=cid, campaigns_root=tmp_path)
    assert cp_path.read_bytes() == incompat_bytes

    # Accidental byte corruption MUST recover via matching long-horizon backup
    cp_path.write_bytes(b"corrupt-primary-bytes")
    resumed = rr.resume_research_campaign(campaign_id=cid, campaigns_root=tmp_path)
    assert resumed["status"] == "completed"
    assert resumed["runs"][0]["final_tick"] == 25
    assert resumed["recovery_events"] and resumed["recovery_events"][0]["source"] == "long_horizon_backup"
