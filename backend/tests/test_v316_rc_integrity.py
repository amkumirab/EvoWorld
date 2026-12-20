"""Regression tests reproducing EvoWorld V3.1.6 Release Candidate P0/P1 defects before fixes."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import threading

from fastapi.testclient import TestClient
import pytest

from backend.api.server import create_app
from backend.engine.config import (
    BehaviorConfig,
    NeuralConfig,
    SimulationConfig,
    WorldConfig,
)
from backend.engine.simulation import SimulationEngine
from backend.persistence.serializer import export_simulation_state
from backend.scenarios import neuroevolution_study as ns
from backend.scenarios import research_runner as rr


def _rc_cfg(seed: int = 42) -> SimulationConfig:
    return SimulationConfig(
        seed=seed,
        world=WorldConfig(
            width=720.0,
            height=480.0,
            initial_population=16,
            initial_omnivores=4,
            initial_predators=2,
            max_population=80,
            carrying_capacity_soft=60,
            initial_food=75,
            max_food=130,
        ),
        behavior=BehaviorConfig(brain_mode="rule_based"),
    )


def test_p0_1_persisted_result_and_manifest_corruption_rejected_and_missing_result_recovers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tampered study_result.json and tampered manifest.json must be rejected across load, listings, and exports."""
    monkeypatch.setattr(ns, "_default_ablation_root", lambda: tmp_path)

    res = ns.run_neuroevolution_ablation_study(
        profile="smoke",
        group_ids=["A_random_feedforward", "B_informed_feedforward"],
        seeds=[42],
        max_ticks=25,
        population_size=16,
        evaluate_benchmarks=False,
        checkpoint_interval=10,
        parallel_workers=1,
        campaigns_root=tmp_path,
    )
    study_id = res["study_id"]
    sdir = tmp_path / study_id
    res_path = sdir / "study_result.json"
    mpath = sdir / "manifest.json"
    assert res_path.exists() and mpath.exists()

    raw_res_text = res_path.read_text(encoding="utf-8")
    raw_manifest_text = mpath.read_text(encoding="utf-8")
    orig_prov = copy.deepcopy(res["provenance"])

    # 1. Corrupt study_result.json (mean_population=99999, source_fingerprint="fake")
    bad_res = json.loads(raw_res_text)
    bad_res["group_summaries"]["A_random_feedforward"]["final_population"]["mean"] = 99999
    bad_res["provenance"]["source_fingerprint"] = "fake"
    res_path.write_text(json.dumps(bad_res), encoding="utf-8")

    with pytest.raises(rr.ResearchCheckpointError):
        ns.load_persisted_ablation_result(study_id, campaigns_root=tmp_path)

    listings = ns.list_persisted_ablation_studies(campaigns_root=tmp_path)
    assert listings and listings[0]["study_id"] == study_id
    assert listings[0]["integrity_ok"] is False
    assert listings[0]["status"] == "corrupted"

    client = TestClient(create_app())
    assert client.get(f"/api/experiments/ablation/studies/{study_id}/result").status_code >= 400
    assert client.get(f"/api/experiments/ablation/studies/{study_id}/csv?kind=raw").status_code >= 400
    assert client.get(f"/api/experiments/ablation/studies/{study_id}/csv?kind=summary").status_code >= 400
    assert client.get(f"/api/experiments/ablation/studies/{study_id}/json").status_code >= 400

    # 2. Delete study_result.json -> recovers cleanly from valid manifest AND preserves original provenance
    res_path.unlink()
    recovered = ns.load_persisted_ablation_result(study_id, campaigns_root=tmp_path)
    assert recovered["study_id"] == study_id
    assert recovered["provenance"]["source_fingerprint"] == orig_prov["source_fingerprint"]
    assert recovered["provenance"]["numpy_version"] == orig_prov["numpy_version"]

    # 3. Corrupt manifest completed_cells (mean_population=88888) -> must reject instead of accepting
    bad_man = json.loads(raw_manifest_text)
    bad_man["completed_cells"][0]["mean_population"] = 88888.0
    mpath.write_text(json.dumps(bad_man), encoding="utf-8")
    with pytest.raises(rr.ResearchCheckpointError):
        ns.load_persisted_ablation_result(study_id, campaigns_root=tmp_path)


def test_p0_2_immutable_creation_provenance_sessions_and_numpy_mismatch_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Changed NumPy runtime with unchanged source_fingerprint rejects resume by default & preserves original provenance when opted in."""
    ab_root = tmp_path / "ablation"
    rr_root = tmp_path / "research"

    # Cancelled ablation study
    ev_ab = threading.Event()
    ab_res = ns.run_neuroevolution_ablation_study(
        profile="smoke",
        group_ids=["A_random_feedforward"],
        seeds=[42],
        max_ticks=25,
        population_size=16,
        evaluate_benchmarks=False,
        checkpoint_interval=10,
        parallel_workers=1,
        campaigns_root=ab_root,
        cancel_event=ev_ab,
        progress_cb=lambda done, tot, d=None: ev_ab.set() if done >= 10 else None,
    )
    ab_id = ab_res["study_id"]
    orig_manifest = json.loads((ab_root / ab_id / "manifest.json").read_text(encoding="utf-8"))
    orig_numpy = orig_manifest["provenance"]["numpy_version"]

    # Cancelled research campaign
    ev_rr = threading.Event()
    rr_res = rr.run_research_campaign(
        _rc_cfg(seed=42),
        seeds=[42],
        max_ticks=25,
        parallel_workers=1,
        checkpoint_interval=10,
        campaigns_root=rr_root,
        cancel_event=ev_rr,
        progress_cb=lambda done, tot, d=None: ev_rr.set() if done >= 10 else None,
    )
    camp_id = rr_res["campaign_id"]

    # Simulate NumPy upgrade ONLY (source_fingerprint unchanged!)
    orig_get_prov = rr.get_runtime_provenance_metadata

    def _fake_upgraded_prov(compatibility_tag: str = rr.CAMPAIGN_COMPATIBILITY_TAG):
        d = orig_get_prov(compatibility_tag)
        d["numpy_version"] = "9.9.9-simulated"
        return d

    monkeypatch.setattr(rr, "get_runtime_provenance_metadata", _fake_upgraded_prov)

    # Strict reproducibility default must reject mismatched NumPy version cleanly
    with pytest.raises(rr.ResearchCheckpointError, match="(?i)numpy|runtime|environment"):
        ns.resume_ablation_study(ab_id, campaigns_root=ab_root, parallel_workers=1)
    with pytest.raises(rr.ResearchCheckpointError, match="(?i)numpy|runtime|environment"):
        rr.resume_research_campaign(camp_id, campaigns_root=rr_root, parallel_workers=1)

    # Explicit opt-in allows resume while preserving original creation provenance and flagging mixed environment
    resumed_ab = ns.resume_ablation_study(
        ab_id,
        campaigns_root=ab_root,
        parallel_workers=1,
        allow_mixed_environment=True,
    )
    assert resumed_ab["status"] == "completed"
    assert resumed_ab["provenance"]["numpy_version"] == orig_numpy
    assert resumed_ab["reproducibility_guarantee"] == "mixed_environment_not_bit_identical"
    assert len(resumed_ab["sessions"]) >= 2
    assert resumed_ab["sessions"][-1]["numpy_version"] == "9.9.9-simulated"

    # Re-reading persisted result never overwrites creation provenance
    reloaded_ab = ns.load_persisted_ablation_result(ab_id, campaigns_root=ab_root)
    assert reloaded_ab["provenance"]["numpy_version"] == orig_numpy
    assert reloaded_ab["reproducibility_guarantee"] == "mixed_environment_not_bit_identical"


def test_p1_3_world_id_and_monotonic_frame_seq_across_lifecycle() -> None:
    """Engine and API expose authoritative world_id and monotonic frame_seq across steps, same-tick interventions, reset, restore & import."""
    eng = SimulationEngine(_rc_cfg(seed=7), auto_checkpoints=True, checkpoint_interval=10)
    f0 = eng.get_frame_payload(include_terrain=False)
    wid0 = f0["world_id"]
    assert isinstance(wid0, str) and len(wid0) >= 8
    seq0 = f0["frame_seq"]

    # Step advances seq within same world_id
    eng.step_once()
    f1 = eng.get_frame_payload(include_terrain=False)
    assert f1["world_id"] == wid0
    assert f1["frame_seq"] > seq0

    # Same-tick sandbox intervention must advance frame_seq on identical world_id and identical tick
    eng.apply_external_action("sandbox", {"action": "spawn_food", "count": 2})
    f1_sb = eng.get_frame_payload(include_terrain=False)
    assert f1_sb["world_id"] == wid0
    assert f1_sb["tick"] == f1["tick"]
    assert f1_sb["frame_seq"] > f1["frame_seq"]

    # Reset generates brand-new world_id
    eng.reset()
    f_reset = eng.get_frame_payload(include_terrain=False)
    assert f_reset["world_id"] != wid0

    # Export/import via API issues brand-new world_id while preserving deterministic save hash
    with TestClient(create_app()) as client:
        st_a = client.get("/api/simulation/state?include_terrain=false").json()
        wid_a = st_a["world_id"]
        saved = client.get("/api/saves/export").json()
        st_b = client.post("/api/saves/import", json={"payload": saved}).json()
        assert st_b["world_id"] != wid_a
        assert st_b["tick"] == st_a["tick"]

        # Branch restore at t=0 also issues brand-new world_id
        st_c = client.post("/api/replay/restore", json={"checkpoint_tick": 0}).json()
        assert st_c["world_id"] != st_b["world_id"]


def test_p0_1_api_endpoints_reject_corrupted_ablation_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """FastAPI listing, result, csv, json, and resume routes enforce persisted ablation integrity."""
    ab_root = tmp_path / "ablation_api"
    monkeypatch.setattr(ns, "_default_ablation_root", lambda: ab_root)

    res = ns.run_neuroevolution_ablation_study(
        profile="smoke",
        group_ids=["A_random_feedforward"],
        seeds=[42],
        max_ticks=15,
        population_size=14,
        evaluate_benchmarks=False,
        checkpoint_interval=10,
        parallel_workers=1,
        campaigns_root=ab_root,
    )
    sid = res["study_id"]
    sdir = ab_root / sid
    orig_result_bytes = (sdir / "study_result.json").read_bytes()

    with TestClient(create_app()) as client:
        ok_res = client.get(f"/api/experiments/ablation/studies/{sid}/result")
        assert ok_res.status_code == 200
        ok_csv = client.get(f"/api/experiments/ablation/studies/{sid}/csv?kind=raw")
        assert ok_csv.status_code == 200

        # Tamper study_result.json -> listing shows corrupted and result/csv/json return 422
        tampered = json.loads(orig_result_bytes.decode("utf-8"))
        tampered["raw_runs"][0]["mean_population"] = 99999.0
        (sdir / "study_result.json").write_text(json.dumps(tampered), encoding="utf-8")

        listing = client.get("/api/experiments/ablation/studies").json()
        match = next(x for x in listing if x["study_id"] == sid)
        assert match["status"] == "corrupted"
        assert match["integrity_ok"] is False

        assert client.get(f"/api/experiments/ablation/studies/{sid}/result").status_code == 422
        assert client.get(f"/api/experiments/ablation/studies/{sid}/csv?kind=raw").status_code == 422
        assert client.get(f"/api/experiments/ablation/studies/{sid}/json").status_code == 422
        assert client.post(f"/api/experiments/ablation/studies/{sid}/resume").status_code == 422


def test_v315_historical_study_readonly_view_and_export_vs_unverifiable_and_corrupted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Valid completed V3.1.5 studies allow verified read-only viewing/export while blocking resume; legacy pre-checksum 3.1.4 studies are marked unverifiable_legacy rather than corrupted or silently trusted."""
    ab_root = tmp_path / "ablation_hist"
    camp_root = tmp_path / "camp_hist"
    monkeypatch.setattr(ns, "_default_ablation_root", lambda: ab_root)
    monkeypatch.setattr(rr, "_default_campaigns_root", lambda: camp_root)

    # Create a real completed study and transform its on-disk artifacts into an authentic V3.1.5 study layout
    base_res = ns.run_neuroevolution_ablation_study(
        profile="smoke",
        group_ids=["A_random_feedforward", "B_informed_feedforward"],
        seeds=[42],
        max_ticks=15,
        population_size=14,
        evaluate_benchmarks=False,
        checkpoint_interval=10,
        parallel_workers=1,
        campaigns_root=ab_root,
    )
    sid_v315 = base_res["study_id"]
    dir_v315 = ab_root / sid_v315
    v315_fp = "a" * 64

    m_315 = json.loads((dir_v315 / "manifest.json").read_text(encoding="utf-8"))
    m_315["code_version"] = "3.1.5"
    m_315["provenance"]["code_version"] = "3.1.5"
    m_315["provenance"]["source_fingerprint"] = v315_fp
    m_315.pop("sessions", None)
    m_315.pop("mixed_environment_used", None)
    m_315.pop("reproducibility_guarantee", None)
    m_315.pop("manifest_sha256", None)
    m_315["manifest_sha256"] = hashlib.sha256(
        json.dumps(m_315, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    (dir_v315 / "manifest.json").write_text(json.dumps(m_315, indent=2), encoding="utf-8")

    r_315 = json.loads((dir_v315 / "study_result.json").read_text(encoding="utf-8"))
    r_315.pop("result_sha256", None)
    r_315.pop("sessions", None)
    r_315.pop("mixed_environment_used", None)
    r_315.pop("reproducibility_guarantee", None)
    r_315["provenance"]["code_version"] = "3.1.5"
    r_315["provenance"]["source_fingerprint"] = v315_fp
    orig_r315_text = json.dumps(r_315, indent=2)
    (dir_v315 / "study_result.json").write_text(orig_r315_text, encoding="utf-8")

    # Also create an incomplete V3.1.5 study (checksum-valid manifest, not completed) -> resume MUST stay blocked
    sid_v315_inc = "study_v315_incomplete"
    dir_v315_inc = ab_root / sid_v315_inc
    dir_v315_inc.mkdir(parents=True, exist_ok=True)
    m_315_inc = copy.deepcopy(m_315)
    m_315_inc["study_id"] = sid_v315_inc
    m_315_inc["status"] = "cancelled"
    m_315_inc["completed_cells"] = m_315["completed_cells"][:1]
    m_315_inc.pop("manifest_sha256", None)
    m_315_inc["manifest_sha256"] = hashlib.sha256(
        json.dumps(m_315_inc, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    (dir_v315_inc / "manifest.json").write_text(json.dumps(m_315_inc, indent=2), encoding="utf-8")

    # Create a genuine pre-checksum V3.1.4 manifest (unverifiable_legacy: structurally valid, lacks manifest_sha256)
    sid_v314 = "study_v314_legacy"
    dir_v314 = ab_root / sid_v314
    dir_v314.mkdir(parents=True, exist_ok=True)
    m_314 = copy.deepcopy(m_315)
    m_314["study_id"] = sid_v314
    m_314["code_version"] = "3.1.4"
    m_314.pop("provenance", None)
    m_314.pop("manifest_sha256", None)
    (dir_v314 / "manifest.json").write_text(json.dumps(m_314, indent=2), encoding="utf-8")

    # Create a pre-checksum V3.1.5 research campaign manifest (no manifest_sha256 in V3.1.5 research_runner)
    cid_v315 = "camp_v315_legacy"
    cdir_v315 = camp_root / cid_v315
    cdir_v315.mkdir(parents=True, exist_ok=True)
    c_res = rr.run_research_campaign(
        _rc_cfg(seed=42),
        seeds=[42],
        max_ticks=12,
        parallel_workers=1,
        campaigns_root=camp_root,
    )
    cm = json.loads((camp_root / c_res["campaign_id"] / "manifest.json").read_text(encoding="utf-8"))
    cm["campaign_id"] = cid_v315
    cm["code_version"] = "3.1.5"
    cm["status"] = "cancelled"
    cm["provenance"]["code_version"] = "3.1.5"
    cm["provenance"]["source_fingerprint"] = v315_fp
    cm.pop("manifest_sha256", None)
    (cdir_v315 / "manifest.json").write_text(json.dumps(cm, indent=2), encoding="utf-8")
    # Remove helper V3.1.6 campaign dir so only test targets remain under camp_root
    for p in (camp_root / c_res["campaign_id"]).glob("**/*"):
        if p.is_file():
            p.unlink()

    with TestClient(create_app()) as client:
        studies = client.get("/api/experiments/ablation/studies").json()
        by_id = {s["study_id"]: s for s in studies}

        # 1. Valid completed V3.1.5 study: verified read-only, NOT corrupted, resume blocked
        st_315 = by_id[sid_v315]
        assert st_315["status"] == "completed"
        assert st_315["integrity_status"] == "verified_historical_readonly"
        assert st_315["integrity_ok"] is True
        assert st_315["viewable_readonly"] is True
        assert st_315["compatible_for_resume"] is False
        assert st_315["historical_code_version"] == "3.1.5"

        r_loaded = client.get(f"/api/experiments/ablation/studies/{sid_v315}/result")
        assert r_loaded.status_code == 200
        loaded_json = r_loaded.json()
        assert loaded_json["historical_readonly"] is True
        assert loaded_json["compatible_for_resume"] is False
        assert loaded_json["provenance"]["code_version"] == "3.1.5"
        assert loaded_json["provenance"]["source_fingerprint"] == v315_fp
        assert client.get(f"/api/experiments/ablation/studies/{sid_v315}/csv?kind=raw").status_code == 200
        assert client.get(f"/api/experiments/ablation/studies/{sid_v315}/csv?kind=summary").status_code == 200
        assert client.get(f"/api/experiments/ablation/studies/{sid_v315}/json").status_code == 200

        # Incomplete V3.1.5 study MUST remain unresumable
        assert by_id[sid_v315_inc]["compatible_for_resume"] is False
        assert client.post(f"/api/experiments/ablation/studies/{sid_v315_inc}/resume").status_code == 422

        # Deleting study_result.json on completed V3.1.5 study still recovers via manifest_sha256 keeping 3.1.5 provenance
        (dir_v315 / "study_result.json").unlink()
        rec_res = client.get(f"/api/experiments/ablation/studies/{sid_v315}/result")
        assert rec_res.status_code == 200
        assert rec_res.json()["provenance"]["source_fingerprint"] == v315_fp
        assert rec_res.json()["provenance"]["code_version"] == "3.1.5"

        # Tampering summary stats in V3.1.5 study_result.json without result_sha256 is STILL caught as corrupted
        bad_r315 = json.loads(orig_r315_text)
        bad_r315["group_summaries"]["A_random_feedforward"]["final_population"]["mean"] = 99999.0
        (dir_v315 / "study_result.json").write_text(json.dumps(bad_r315), encoding="utf-8")
        assert client.get(f"/api/experiments/ablation/studies/{sid_v315}/result").status_code == 422
        assert next(x for x in client.get("/api/experiments/ablation/studies").json() if x["study_id"] == sid_v315)["status"] == "corrupted"

        # Restore intact V3.1.5 study_result.json, then tamper manifest -> corrupted (distinct from unverifiable_legacy)
        (dir_v315 / "study_result.json").write_text(orig_r315_text, encoding="utf-8")
        bad_m315 = copy.deepcopy(m_315)
        bad_m315["max_ticks"] = 999
        (dir_v315 / "manifest.json").write_text(json.dumps(bad_m315), encoding="utf-8")
        assert next(x for x in client.get("/api/experiments/ablation/studies").json() if x["study_id"] == sid_v315)["integrity_status"] == "corrupted"

        # 2. Pre-checksum V3.1.4 study is clearly identified as unverifiable_legacy (not corrupted, not trusted)
        st_314 = by_id[sid_v314]
        assert st_314["status"] == "legacy_unverifiable"
        assert st_314["integrity_status"] == "unverifiable_legacy"
        assert st_314["integrity_ok"] is False
        assert st_314["compatible_for_resume"] is False
        assert st_314["viewable_readonly"] is False
        with pytest.raises(rr.UnverifiableLegacyArtifactError):
            ns.load_persisted_ablation_result(sid_v314, campaigns_root=ab_root)
        assert client.get(f"/api/experiments/ablation/studies/{sid_v314}/result").status_code == 422

        # 3. Pre-checksum V3.1.5 research campaign is marked legacy_unverifiable & resume blocked
        c_row = next(x for x in rr.list_persisted_campaigns(campaigns_root=camp_root) if x["campaign_id"] == cid_v315)
        assert c_row["status"] == "legacy_unverifiable"
        assert c_row["integrity_status"] == "unverifiable_legacy"
        assert c_row["integrity_ok"] is False
        assert c_row["compatible_for_resume"] is False
        with pytest.raises(rr.ResearchCheckpointError):
            rr.resume_research_campaign(cid_v315, campaigns_root=camp_root)
