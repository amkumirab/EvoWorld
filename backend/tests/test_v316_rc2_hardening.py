"""Regression tests for EvoWorld V3.1.6-rc2 Phase 1 (historical source revision separation),
Phase 2 (rigorous historical scientific result validation), and Phase 3 (edge-case manifest parity).
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
import pytest

from backend.api.server import create_app
from backend.engine.config import SimulationConfig
from backend.persistence.database import ExperimentDatabase
from backend.scenarios import neuroevolution_study as ns
from backend.scenarios import research_runner as rr

_BACKEND_DATA_DIR = Path(__file__).resolve().parents[1] / "data"

_PRE_RC1_FP = "97ded0397cd3e2e4a9f910a37743f0518f8a2c273345683c8f16353ccaca99ac"
_RC1_FP = "44ec1e0d33b87f671df5e0197ab275400f8629533131b49630febc919119f9f5"

_AFFECTED_HISTORICAL_STUDIES = (
    "study_1796996308_81796c7b",
    "study_1796996319_e460c2c5",
    "study_1796996823_59f9edca",
    "study_1796996835_ae9d4b41",
)

_AFFECTED_HISTORICAL_CAMPAIGNS = (
    "camp_1796995709_a5ecdab2",
    "camp_1796996298_fa875ad0",
    "camp_1796996359_7faa7e90",
    "camp_1796996366_83d9c729",
    "camp_1796996814_8af1d122",
    "camp_1796996875_25333c58",
    "camp_1796996882_f7348fb4",
)


def _resign_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    out = dict(manifest)
    clean = {k: v for k, v in out.items() if k != "manifest_sha256"}
    out["manifest_sha256"] = hashlib.sha256(
        json.dumps(clean, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return out


def _resign_result(res: dict[str, Any]) -> dict[str, Any]:
    out = dict(res)
    clean = {k: v for k, v in out.items() if k != "result_sha256"}
    out["result_sha256"] = hashlib.sha256(
        json.dumps(clean, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return out


def _build_seed_artifacts(tmp_path: Path) -> tuple[Path, str, Path, str]:
    """Create tiny valid baseline study and campaign directories in tmp_path (no dependency on local backend/data)."""
    ab_root = tmp_path / "seed_ab"
    camp_root = tmp_path / "seed_camp"
    res = ns.run_neuroevolution_ablation_study(
        profile="smoke",
        group_ids=["A_random_feedforward", "B_informed_feedforward"],
        seeds=[42, 101],
        max_ticks=15,
        population_size=18,
        evaluate_benchmarks=False,
        checkpoint_interval=10,
        parallel_workers=1,
        campaigns_root=ab_root,
    )
    cfg = SimulationConfig()
    cfg.world.initial_population = 18
    cfg.world.initial_omnivores = 3
    cfg.world.initial_predators = 2
    c_res = rr.run_research_campaign(
        cfg,
        seeds=[42, 101],
        max_ticks=12,
        checkpoint_interval=6,
        parallel_workers=1,
        campaigns_root=camp_root,
    )
    return ab_root, res["study_id"], camp_root, c_res["campaign_id"]


def test_phase1_historical_97ded039_and_44ec1e0d_artifacts_verified_readonly(tmp_path: Path) -> None:
    """Verify both self-contained 97ded039... / 44ec1e0d... historical revisions and (when present) real persisted
    backend/data artifacts in a read-only copy classify as verified_historical_readonly and never resume.
    """
    ab_seed_root, base_sid, camp_seed_root, base_cid = _build_seed_artifacts(tmp_path)
    ab_hist = tmp_path / "hist_ab"
    camp_hist = tmp_path / "hist_camp"

    for tag, hist_fp in (("pre_rc1", _PRE_RC1_FP), ("rc1", _RC1_FP)):
        sid = f"study_hist_{tag}"
        shutil.copytree(ab_seed_root / base_sid, ab_hist / sid)
        m_obj = json.loads((ab_hist / sid / "manifest.json").read_text(encoding="utf-8"))
        m_obj["study_id"] = sid
        m_obj["code_version"] = "3.1.6"
        m_obj["provenance"]["code_version"] = "3.1.6"
        m_obj["provenance"]["source_fingerprint"] = hist_fp
        (ab_hist / sid / "manifest.json").write_text(json.dumps(_resign_manifest(m_obj), indent=2), encoding="utf-8")

        r_obj = json.loads((ab_hist / sid / "study_result.json").read_text(encoding="utf-8"))
        r_obj["study_id"] = sid
        r_obj["provenance"]["code_version"] = "3.1.6"
        r_obj["provenance"]["source_fingerprint"] = hist_fp
        (ab_hist / sid / "study_result.json").write_text(json.dumps(_resign_result(r_obj), indent=2), encoding="utf-8")

        cid = f"camp_hist_{tag}"
        shutil.copytree(camp_seed_root / base_cid, camp_hist / cid)
        cm_obj = json.loads((camp_hist / cid / "manifest.json").read_text(encoding="utf-8"))
        cm_obj["campaign_id"] = cid
        cm_obj["code_version"] = "3.1.6"
        cm_obj["provenance"]["code_version"] = "3.1.6"
        cm_obj["provenance"]["source_fingerprint"] = hist_fp
        (camp_hist / cid / "manifest.json").write_text(json.dumps(_resign_manifest(cm_obj), indent=2), encoding="utf-8")

    # Verify self-contained historical revisions
    listed_s = {s["study_id"]: s for s in ns.list_persisted_ablation_studies(campaigns_root=ab_hist)}
    for sid, expected_fp in (("study_hist_pre_rc1", _PRE_RC1_FP), ("study_hist_rc1", _RC1_FP)):
        st = listed_s[sid]
        assert st["status"] == "completed"
        assert st["integrity_status"] == "verified_historical_readonly"
        assert st["source_compatibility"] == "historical_compatible_revision"
        assert st["integrity_ok"] is True
        assert st["viewable_readonly"] is True
        assert st["compatible_for_resume"] is False

        loaded = ns.load_persisted_ablation_result(sid, campaigns_root=ab_hist)
        assert loaded["historical_readonly"] is True
        assert loaded["provenance"]["source_fingerprint"] == expected_fp
        assert "group_id" in ns.ablation_raw_to_csv(loaded)
        assert "group_id" in ns.ablation_summary_to_csv(loaded)

        # Resume must fail even with allow_mixed_environment=True
        copy_dir = tmp_path / "resume_chk" / sid
        shutil.copytree(ab_hist / sid, copy_dir)
        m_c = json.loads((copy_dir / "manifest.json").read_text(encoding="utf-8"))
        m_c["status"] = "cancelled"
        (copy_dir / "manifest.json").write_text(json.dumps(_resign_manifest(m_c), indent=2), encoding="utf-8")
        with pytest.raises(rr.ResearchCheckpointError, match="(?i)historical|source|incompatible|version"):
            ns.resume_ablation_study(sid, campaigns_root=tmp_path / "resume_chk", allow_mixed_environment=True)

    listed_c = {c["campaign_id"]: c for c in rr.list_persisted_campaigns(campaigns_root=camp_hist)}
    for cid in ("camp_hist_pre_rc1", "camp_hist_rc1"):
        cp = listed_c[cid]
        assert cp["status"] == "completed"
        assert cp["integrity_status"] == "verified_historical_readonly"
        assert cp["source_compatibility"] == "historical_compatible_revision"
        assert cp["integrity_ok"] is True
        assert cp["compatible_for_resume"] is False

        copy_cdir = tmp_path / "camp_resume_chk" / cid
        shutil.copytree(camp_hist / cid, copy_cdir)
        cm_c = json.loads((copy_cdir / "manifest.json").read_text(encoding="utf-8"))
        cm_c["status"] = "cancelled"
        (copy_cdir / "manifest.json").write_text(json.dumps(_resign_manifest(cm_c), indent=2), encoding="utf-8")
        with pytest.raises(rr.ResearchCheckpointError, match="(?i)historical|source|incompatible|version"):
            rr.resume_research_campaign(cid, campaigns_root=tmp_path / "camp_resume_chk", allow_mixed_environment=True)

    # Also verify read-only copies of real persisted backend/data artifacts when present in workspace
    if (_BACKEND_DATA_DIR / "ablation_studies" / _AFFECTED_HISTORICAL_STUDIES[0]).exists():
        real_ab = tmp_path / "real_ab_ro"
        real_camp = tmp_path / "real_camp_ro"
        shutil.copytree(_BACKEND_DATA_DIR / "ablation_studies", real_ab)
        shutil.copytree(_BACKEND_DATA_DIR / "research_campaigns", real_camp)
        real_studies = {s["study_id"]: s for s in ns.list_persisted_ablation_studies(campaigns_root=real_ab, limit=100)}
        for sid in _AFFECTED_HISTORICAL_STUDIES:
            assert real_studies[sid]["integrity_status"] == "verified_historical_readonly"
            assert real_studies[sid]["status"] == "completed"
            loaded_real = ns.load_persisted_ablation_result(sid, campaigns_root=real_ab)
            assert loaded_real["provenance"]["source_fingerprint"] == _PRE_RC1_FP
        real_camps = {c["campaign_id"]: c for c in rr.list_persisted_campaigns(campaigns_root=real_camp, limit=100)}
        for cid in _AFFECTED_HISTORICAL_CAMPAIGNS:
            assert real_camps[cid]["integrity_status"] == "verified_historical_readonly"
            assert real_camps[cid]["status"] == "completed"


def test_phase1_unknown_source_revision_explicit_status_and_api_behavior(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Valid checksum + unrecognized 64-hex source_fingerprint must produce unknown_source_revision
    (neither verified nor mislabeled as corrupted) across both studies and campaigns and API routes.
    """
    ab_seed_root, base_sid, camp_seed_root, base_cid = _build_seed_artifacts(tmp_path)

    ab_root = tmp_path / "ab"
    camp_root = tmp_path / "camp"
    sid_hist = "study_hist_valid"
    sid_unk = "study_unknown_src_rev"
    cid_unk = "camp_unknown_src_rev"

    shutil.copytree(ab_seed_root / base_sid, ab_root / sid_hist)
    shutil.copytree(ab_seed_root / base_sid, ab_root / sid_unk)
    shutil.copytree(camp_seed_root / base_cid, camp_root / cid_unk)

    # Make sid_hist an authentic pre-RC1 historical study
    mh = json.loads((ab_root / sid_hist / "manifest.json").read_text(encoding="utf-8"))
    mh["study_id"] = sid_hist
    mh["code_version"] = "3.1.6"
    mh["provenance"]["code_version"] = "3.1.6"
    mh["provenance"]["source_fingerprint"] = _PRE_RC1_FP
    (ab_root / sid_hist / "manifest.json").write_text(json.dumps(_resign_manifest(mh), indent=2), encoding="utf-8")
    rh = json.loads((ab_root / sid_hist / "study_result.json").read_text(encoding="utf-8"))
    rh["study_id"] = sid_hist
    rh["provenance"]["code_version"] = "3.1.6"
    rh["provenance"]["source_fingerprint"] = _PRE_RC1_FP
    (ab_root / sid_hist / "study_result.json").write_text(json.dumps(_resign_result(rh), indent=2), encoding="utf-8")

    unknown_fp = "a" * 64

    # Configure unknown-source study with valid SHA-256 digests and current RESEARCH_CODE_VERSION
    m_path = ab_root / sid_unk / "manifest.json"
    m_obj = json.loads(m_path.read_text(encoding="utf-8"))
    m_obj["study_id"] = sid_unk
    m_obj["code_version"] = rr.RESEARCH_CODE_VERSION
    m_obj["provenance"]["code_version"] = rr.RESEARCH_CODE_VERSION
    m_obj["provenance"]["source_fingerprint"] = unknown_fp
    m_path.write_text(json.dumps(_resign_manifest(m_obj), indent=2), encoding="utf-8")

    r_path = ab_root / sid_unk / "study_result.json"
    r_obj = json.loads(r_path.read_text(encoding="utf-8"))
    r_obj["study_id"] = sid_unk
    r_obj["provenance"]["code_version"] = rr.RESEARCH_CODE_VERSION
    r_obj["provenance"]["source_fingerprint"] = unknown_fp
    r_path.write_text(json.dumps(_resign_result(r_obj), indent=2), encoding="utf-8")

    # Configure unknown-source campaign with valid SHA-256 digest and non-completed status
    cm_path = camp_root / cid_unk / "manifest.json"
    cm_obj = json.loads(cm_path.read_text(encoding="utf-8"))
    cm_obj["campaign_id"] = cid_unk
    cm_obj["status"] = "cancelled"
    cm_obj["code_version"] = rr.RESEARCH_CODE_VERSION
    cm_obj["provenance"]["code_version"] = rr.RESEARCH_CODE_VERSION
    cm_obj["provenance"]["source_fingerprint"] = unknown_fp
    cm_path.write_text(json.dumps(_resign_manifest(cm_obj), indent=2), encoding="utf-8")

    studies = {s["study_id"]: s for s in ns.list_persisted_ablation_studies(campaigns_root=ab_root)}
    unk_s = studies[sid_unk]
    assert unk_s["status"] == "unknown_source_revision"
    assert unk_s["integrity_status"] == "unknown_source_revision"
    assert unk_s["source_compatibility"] == "unknown_source_revision"
    assert unk_s["integrity_ok"] is False
    assert unk_s["viewable_readonly"] is False
    assert unk_s["compatible_for_resume"] is False

    with pytest.raises(rr.ResearchCheckpointError):
        ns.load_persisted_ablation_result(sid_unk, campaigns_root=ab_root)

    camps = {c["campaign_id"]: c for c in rr.list_persisted_campaigns(campaigns_root=camp_root)}
    unk_c = camps[cid_unk]
    assert unk_c["status"] == "unknown_source_revision"
    assert unk_c["integrity_status"] == "unknown_source_revision"
    assert unk_c["source_compatibility"] == "unknown_source_revision"
    assert unk_c["integrity_ok"] is False
    assert unk_c["compatible_for_resume"] is False

    monkeypatch.setattr(ns, "_default_ablation_root", lambda: ab_root)
    monkeypatch.setattr(rr, "_default_campaigns_root", lambda: camp_root)
    monkeypatch.setattr(ExperimentDatabase, "list_research_campaigns", lambda self, limit=30: [])
    app = create_app()
    with TestClient(app) as client:
        listed_api = {s["study_id"]: s for s in client.get("/api/experiments/ablation/studies").json()}
        assert listed_api[sid_hist]["integrity_status"] == "verified_historical_readonly"
        assert listed_api[sid_unk]["status"] == "unknown_source_revision"
        assert listed_api[sid_unk]["integrity_status"] == "unknown_source_revision"

        camp_api = {c["campaign_id"]: c for c in client.get("/api/research/campaigns").json()}
        assert camp_api[cid_unk]["status"] == "unknown_source_revision"

        assert client.get(f"/api/experiments/ablation/studies/{sid_hist}/result").status_code == 200
        assert client.get(f"/api/experiments/ablation/studies/{sid_hist}/csv").status_code == 200
        assert (
            client.post(f"/api/experiments/ablation/studies/{sid_unk}/resume?allow_mixed_environment=true").status_code
            == 422
        )
        assert client.get(f"/api/experiments/ablation/studies/{sid_unk}/result").status_code == 422
        assert client.get(f"/api/experiments/ablation/studies/{sid_unk}/csv").status_code == 422
        assert (
            client.post(f"/api/research/campaigns/{cid_unk}/resume?allow_mixed_environment=true").status_code
            == 422
        )


def test_phase2_historical_v315_result_without_sha256_rejects_every_tampered_metric_family(
    tmp_path: Path,
) -> None:
    """Reproduces mean_population.mean = 999999 bug on synthetic V3.1.5 artifact (without result_sha256)
    and verifies every major summary, raw metric, statistical comparison, parity check, evidence level, and NaN is rejected.
    """
    ab_seed_root, base_sid, _, _ = _build_seed_artifacts(tmp_path)
    study_id = "study_v315_full_recompute"
    work_dir = tmp_path / "v315_root" / study_id
    shutil.copytree(ab_seed_root / base_sid, work_dir)

    m_path = work_dir / "manifest.json"
    r_path = work_dir / "study_result.json"
    m_base = json.loads(m_path.read_text(encoding="utf-8"))
    r_base = json.loads(r_path.read_text(encoding="utf-8"))

    m_base["study_id"] = study_id
    m_base["code_version"] = "3.1.5"
    m_base["provenance"]["code_version"] = "3.1.5"
    m_base["provenance"]["source_fingerprint"] = "f" * 64
    m_path.write_text(json.dumps(_resign_manifest(m_base), indent=2), encoding="utf-8")

    r_base.pop("result_sha256", None)
    r_base["study_id"] = study_id
    r_base["provenance"]["code_version"] = "3.1.5"
    r_base["provenance"]["source_fingerprint"] = "f" * 64
    r_path.write_text(json.dumps(r_base, indent=2), encoding="utf-8")

    loaded = ns.load_persisted_ablation_result(study_id, campaigns_root=tmp_path / "v315_root")
    assert loaded["integrity_status"] == "verified_historical_readonly"

    first_gid = m_base["group_order"][0]

    def _expect_rejected(mutator) -> None:
        r_mod = json.loads(json.dumps(r_base))
        mutator(r_mod)
        r_path.write_text(json.dumps(r_mod, indent=2), encoding="utf-8")
        with pytest.raises(rr.ResearchCheckpointError):
            ns.load_persisted_ablation_result(study_id, campaigns_root=tmp_path / "v315_root")
        listings = ns.list_persisted_ablation_studies(campaigns_root=tmp_path / "v315_root")
        assert listings[0]["status"] == "corrupted"
        assert listings[0]["integrity_ok"] is False

    # 1. Exact external reproduction: group_summaries[gid]["mean_population"]["mean"] = 999999
    _expect_rejected(lambda r: r["group_summaries"][first_gid]["mean_population"].__setitem__("mean", 999999.0))

    # 2. Other metric summary fields (std, extinction_rate, genetic_diversity, behavioral_entropy)
    _expect_rejected(lambda r: r["group_summaries"][first_gid]["mean_population"].__setitem__("std", 123.45))
    _expect_rejected(lambda r: r["group_summaries"][first_gid].__setitem__("extinction_rate", 0.99))
    _expect_rejected(lambda r: r["group_summaries"][first_gid]["genetic_diversity"].__setitem__("median", 99.0))
    _expect_rejected(lambda r: r["group_summaries"][first_gid]["behavioral_entropy"].__setitem__("max", 99.0))

    # 3. Previously unchecked raw_runs metric fields
    _expect_rejected(lambda r: r["raw_runs"][0].__setitem__("behavioral_entropy", 99.5))
    _expect_rejected(lambda r: r["raw_runs"][0].__setitem__("genetic_diversity", 12.345))

    # 4. Paired comparisons (diffs / effect size / wins)
    def _tamper_paired(r: dict[str, Any]) -> None:
        comp = r["paired_comparisons"][0]["metrics"]["final_population"]
        comp["mean_diff"] = (float(comp.get("mean_diff") or 0.0)) + 50.0

    _expect_rejected(_tamper_paired)

    # 5. Paired initialization check & evidence_level
    _expect_rejected(lambda r: r.__setitem__("paired_initialization_verified", False))
    _expect_rejected(lambda r: r.__setitem__("evidence_level", "preregistered_multi_seed_within_model"))

    # 6. NaN / Inf rejection
    r_nan = json.loads(json.dumps(r_base))
    r_nan["group_summaries"][first_gid]["mean_population"]["mean"] = math.nan
    r_path.write_text(json.dumps(r_nan, allow_nan=True), encoding="utf-8")
    with pytest.raises(rr.ResearchCheckpointError):
        ns.load_persisted_ablation_result(study_id, campaigns_root=tmp_path / "v315_root")


def test_phase3_manifest_and_result_edge_cases_and_shared_validator_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify edge cases across studies and campaigns: overlapping completed/partial records, invalid session indices,
    status='completed' count mismatch, missing provenance fields, viewing historical artifacts under changed runtime env,
    and missing vs inconsistent study_result.json parity between listing, load, export, and resume.
    """
    ab_seed_root, base_sid, camp_seed_root, base_cid = _build_seed_artifacts(tmp_path)
    src_study = ab_seed_root / base_sid
    src_camp = camp_seed_root / base_cid

    # 1. Overlapping completed and partial cell/seed records
    ab_overlap = tmp_path / "ab_overlap" / "s1"
    shutil.copytree(src_study, ab_overlap)
    m = json.loads((ab_overlap / "manifest.json").read_text(encoding="utf-8"))
    m["study_id"] = "s1"
    m["partial_cells"] = [json.loads(json.dumps(m["completed_cells"][0]))]
    (ab_overlap / "manifest.json").write_text(json.dumps(_resign_manifest(m), indent=2), encoding="utf-8")
    st_list = ns.list_persisted_ablation_studies(campaigns_root=tmp_path / "ab_overlap")
    assert st_list[0]["status"] == "corrupted"
    with pytest.raises(rr.ResearchCheckpointError, match="overlaps"):
        ns.load_persisted_ablation_result("s1", campaigns_root=tmp_path / "ab_overlap")

    c_overlap = tmp_path / "c_overlap" / "c1"
    shutil.copytree(src_camp, c_overlap)
    cm = json.loads((c_overlap / "manifest.json").read_text(encoding="utf-8"))
    cm["campaign_id"] = "c1"
    cm["partial_runs"] = [json.loads(json.dumps(cm["completed_runs"][0]))]
    (c_overlap / "manifest.json").write_text(json.dumps(_resign_manifest(cm), indent=2), encoding="utf-8")
    cp_list = rr.list_persisted_campaigns(campaigns_root=tmp_path / "c_overlap")
    assert cp_list[0]["status"] == "corrupted"
    assert cp_list[0]["compatible_for_resume"] is False

    # 2. Invalid execution_session_index (negative or out-of-range)
    ab_sess = tmp_path / "ab_sess" / "s2"
    shutil.copytree(src_study, ab_sess)
    ms = json.loads((ab_sess / "manifest.json").read_text(encoding="utf-8"))
    ms["study_id"] = "s2"
    ms["completed_cells"][0]["execution_session_index"] = 99
    (ab_sess / "manifest.json").write_text(json.dumps(_resign_manifest(ms), indent=2), encoding="utf-8")
    assert ns.list_persisted_ablation_studies(campaigns_root=tmp_path / "ab_sess")[0]["status"] == "corrupted"

    c_sess = tmp_path / "c_sess" / "c2"
    shutil.copytree(src_camp, c_sess)
    cms = json.loads((c_sess / "manifest.json").read_text(encoding="utf-8"))
    cms["campaign_id"] = "c2"
    cms["completed_runs"][0]["execution_session_index"] = -1
    (c_sess / "manifest.json").write_text(json.dumps(_resign_manifest(cms), indent=2), encoding="utf-8")
    assert rr.list_persisted_campaigns(campaigns_root=tmp_path / "c_sess")[0]["status"] == "corrupted"

    # 3. Inconsistent status='completed' with fewer completed records than scheduled
    ab_inc = tmp_path / "ab_inc" / "s3"
    shutil.copytree(src_study, ab_inc)
    mi = json.loads((ab_inc / "manifest.json").read_text(encoding="utf-8"))
    mi["study_id"] = "s3"
    mi["completed_cells"] = mi["completed_cells"][:1]
    (ab_inc / "manifest.json").write_text(json.dumps(_resign_manifest(mi), indent=2), encoding="utf-8")
    assert ns.list_persisted_ablation_studies(campaigns_root=tmp_path / "ab_inc")[0]["status"] == "corrupted"

    # 4. Missing required provenance fields (numpy_version empty)
    ab_prov = tmp_path / "ab_prov" / "s4"
    shutil.copytree(src_study, ab_prov)
    mp = json.loads((ab_prov / "manifest.json").read_text(encoding="utf-8"))
    mp["study_id"] = "s4"
    mp["provenance"]["numpy_version"] = ""
    (ab_prov / "manifest.json").write_text(json.dumps(_resign_manifest(mp), indent=2), encoding="utf-8")
    assert ns.list_persisted_ablation_studies(campaigns_root=tmp_path / "ab_prov")[0]["status"] == "corrupted"

    # 5. Viewing historical study succeeds under changed NumPy/Python runtime, while resume stays blocked
    ab_env = tmp_path / "ab_env" / "s5"
    shutil.copytree(src_study, ab_env)
    me = json.loads((ab_env / "manifest.json").read_text(encoding="utf-8"))
    me["study_id"] = "s5"
    me["code_version"] = "3.1.6"
    me["provenance"]["code_version"] = "3.1.6"
    me["provenance"]["source_fingerprint"] = _PRE_RC1_FP
    (ab_env / "manifest.json").write_text(json.dumps(_resign_manifest(me), indent=2), encoding="utf-8")
    re_obj = json.loads((ab_env / "study_result.json").read_text(encoding="utf-8"))
    re_obj["study_id"] = "s5"
    re_obj["provenance"]["code_version"] = "3.1.6"
    re_obj["provenance"]["source_fingerprint"] = _PRE_RC1_FP
    (ab_env / "study_result.json").write_text(json.dumps(_resign_result(re_obj), indent=2), encoding="utf-8")

    orig_prov_fn = rr.get_runtime_provenance_metadata
    monkeypatch.setattr(
        rr,
        "get_runtime_provenance_metadata",
        lambda compatibility_tag=rr.CAMPAIGN_COMPATIBILITY_TAG: {
            **orig_prov_fn(compatibility_tag),
            "numpy_version": "9.9.9-simulated",
            "python_version": "3.99.0",
        },
    )
    listed_env = ns.list_persisted_ablation_studies(campaigns_root=tmp_path / "ab_env")[0]
    assert listed_env["integrity_status"] == "verified_historical_readonly"
    assert listed_env["viewable_readonly"] is True
    assert listed_env["compatible_for_resume"] is False
    loaded_env = ns.load_persisted_ablation_result("s5", campaigns_root=tmp_path / "ab_env")
    assert loaded_env["historical_readonly"] is True
    with pytest.raises(rr.ResearchCheckpointError):
        ns.resume_ablation_study("s5", campaigns_root=tmp_path / "ab_env", allow_mixed_environment=True)

    # 6. Absent study_result.json on verified historical study cleanly reassembles from trusted manifest
    (ab_env / "study_result.json").unlink()
    reassembled = ns.load_persisted_ablation_result("s5", campaigns_root=tmp_path / "ab_env")
    assert reassembled["study_id"] == "s5"
    assert reassembled["historical_readonly"] is True
    assert reassembled["completed_runs"] == len(me["completed_cells"])
    assert "group_id" in ns.ablation_summary_to_csv(reassembled)
