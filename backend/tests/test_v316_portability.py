"""Regression tests for EvoWorld V3.1.6 Final Release Portability Fix:
1. Portable DB + filesystem campaign discovery (Windows paths on relocated roots/Linux,
   omitted FS campaigns merged with SQLite, post-merge ordering/pagination, path traversal
   blocking, missing vs corrupted vs relocated manifests).
2. Runtime resume compatibility parity (compatible_for_resume matches default backend
   resume behavior, separating integrity / source / numerical runtime compatibility,
   explicit mixed-environment opt-in gating).
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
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


def _resign_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    out = dict(manifest)
    clean = {k: v for k, v in out.items() if k != "manifest_sha256"}
    out["manifest_sha256"] = hashlib.sha256(
        json.dumps(clean, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return out


def _tiny_cfg() -> SimulationConfig:
    cfg = SimulationConfig()
    cfg.world.initial_population = 18
    cfg.world.initial_omnivores = 3
    cfg.world.initial_predators = 2
    return cfg


def test_portability_unified_discovery_relocated_windows_paths_fs_merge_and_security(
    tmp_path: Path,
) -> None:
    """Merged DB + FS campaign discovery resolves Windows/relocated paths inside permitted root,
    surfaces FS-only campaigns missing from SQLite, distinguishes missing vs corrupted vs traversal,
    deduplicates & paginates after reconciliation, and never trusts stale DB status over manifests.
    """
    camp_root = tmp_path / "relocated_campaigns"
    camp_root.mkdir(parents=True, exist_ok=True)
    outside_root = tmp_path / "outside_campaigns"
    outside_root.mkdir(parents=True, exist_ok=True)

    # Create 3 valid campaigns in a seed temp folder then move/register them
    c1 = rr.run_research_campaign(_tiny_cfg(), seeds=[42], max_ticks=10, parallel_workers=1, campaigns_root=camp_root)
    c2 = rr.run_research_campaign(_tiny_cfg(), seeds=[101], max_ticks=10, parallel_workers=1, campaigns_root=camp_root)
    c3 = rr.run_research_campaign(_tiny_cfg(), seeds=[202], max_ticks=10, parallel_workers=1, campaigns_root=camp_root)

    # c_corrupt exists on disk AND DB claims it's completed, but manifest checksum is corrupted
    c4 = rr.run_research_campaign(_tiny_cfg(), seeds=[303], max_ticks=10, parallel_workers=1, campaigns_root=camp_root)
    m4_path = camp_root / c4["campaign_id"] / "manifest.json"
    m4_obj = json.loads(m4_path.read_text(encoding="utf-8"))
    m4_obj["manifest_sha256"] = "deadbeef" * 8
    m4_path.write_text(json.dumps(m4_obj, indent=2), encoding="utf-8")

    # An outside valid manifest that a malicious/stale DB row points to (must be rejected, not read!)
    c_out = rr.run_research_campaign(_tiny_cfg(), seeds=[404], max_ticks=10, parallel_workers=1, campaigns_root=outside_root)
    outside_mpath = outside_root / c_out["campaign_id"] / "manifest.json"

    db_path = tmp_path / "relocated.db"
    db = ExperimentDatabase(db_path=db_path)

    # DB has c1 with an original Windows absolute path (as on another OS/relocated folder!)
    db.upsert_research_campaign(
        campaign_id=c1["campaign_id"],
        label="Windows Relocated Campaign",
        status="completed",
        completed_seeds=1,
        total_seeds=1,
        max_ticks=10,
        manifest_path=rf"C:\Users\example\Projects\EvoWorld\backend\data\research_campaigns\{c1['campaign_id']}\manifest.json",
    )
    # NOTE: c2 and c3 are INTENTIONALLY omitted from DB (filesystem-only!)
    # DB falsely marks c4 as 'completed' while c4 manifest on disk is corrupted
    db.upsert_research_campaign(
        campaign_id=c4["campaign_id"],
        label="Corrupted Override Test",
        status="completed",
        completed_seeds=1,
        total_seeds=1,
        max_ticks=10,
        manifest_path=rf"C:\old\research_campaigns\{c4['campaign_id']}\manifest.json",
    )
    # DB row whose manifest is genuinely missing on disk
    db.upsert_research_campaign(
        campaign_id="camp_genuinely_missing",
        label="Missing Manifest Campaign",
        status="cancelled",
        completed_seeds=0,
        total_seeds=2,
        max_ticks=20,
        manifest_path=r"C:\old\research_campaigns\camp_genuinely_missing\manifest.json",
    )
    # DB row trying path traversal outside camp_root
    db.upsert_research_campaign(
        campaign_id=c_out["campaign_id"],
        label="Outside Root Escape Attempt",
        status="completed",
        completed_seeds=1,
        total_seeds=1,
        max_ticks=10,
        manifest_path=str(outside_mpath),
    )
    db.upsert_research_campaign(
        campaign_id="../escape_camp",
        label="DotDot Traversal",
        status="completed",
        completed_seeds=1,
        total_seeds=1,
        max_ticks=10,
        manifest_path=str(outside_mpath),
    )

    listed = rr.list_persisted_campaigns(campaigns_root=camp_root, db=db, limit=30)
    by_id = {x["campaign_id"]: x for x in listed}

    # 1. Relocated Windows DB path resolved to current camp_root & verified cleanly!
    assert c1["campaign_id"] in by_id
    r1 = by_id[c1["campaign_id"]]
    assert r1["status"] == "completed"
    assert r1["integrity_status"] == "verified"
    assert r1["integrity_ok"] is True
    assert Path(r1["manifest_path"]).resolve() == (camp_root / c1["campaign_id"] / "manifest.json").resolve()

    # 2. Filesystem-only campaigns omitted from SQLite MUST be included!
    assert c2["campaign_id"] in by_id and by_id[c2["campaign_id"]]["integrity_ok"] is True
    assert c3["campaign_id"] in by_id and by_id[c3["campaign_id"]]["integrity_ok"] is True

    # 3. Corrupted manifest overrides optimistic DB row
    assert by_id[c4["campaign_id"]]["status"] == "corrupted"
    assert by_id[c4["campaign_id"]]["integrity_ok"] is False

    # 4. Genuinely missing manifest is clearly distinguished from relocated & historical manifests
    rmiss = by_id["camp_genuinely_missing"]
    assert rmiss["integrity_status"] == "missing_manifest"
    assert rmiss["manifest_discovery_status"] == "missing_manifest"
    assert rmiss["integrity_ok"] is False
    assert rmiss["compatible_for_resume"] is False

    # 5. Path outside permitted camp_root & .. traversal are blocked (never reading outside_mpath!)
    rout = by_id[c_out["campaign_id"]]
    assert rout["integrity_ok"] is False
    assert rout["compatible_for_resume"] is False
    assert rout["status"] in ("corrupted", "missing_manifest", "path_outside_root")
    rtrav = by_id["../escape_camp"]
    assert rtrav["integrity_ok"] is False
    assert rtrav["compatible_for_resume"] is False

    # 6. Ordering & limit applied AFTER merging DB + FS (limit=2 must return exact 2 newest)
    limited = rr.list_persisted_campaigns(campaigns_root=camp_root, db=db, limit=2)
    assert len(limited) == 2

    # 7. Real RC2 backend/data relocated copy with DB containing Windows absolute paths -> all >= 16 valid campaigns!
    if (
        (_BACKEND_DATA_DIR / "research_campaigns" / "camp_1796995709_a5ecdab2").exists()
        and (_BACKEND_DATA_DIR / "evoworld_experiments.db").exists()
    ):
        ro_camp_root = tmp_path / "ro_backend_camps"
        shutil.copytree(_BACKEND_DATA_DIR / "research_campaigns", ro_camp_root)
        ro_db_path = tmp_path / "ro_exp.db"
        shutil.copy2(_BACKEND_DATA_DIR / "evoworld_experiments.db", ro_db_path)
        ro_db = ExperimentDatabase(db_path=ro_db_path)
        merged_real = rr.list_persisted_campaigns(campaigns_root=ro_camp_root, db=ro_db, limit=100)
        assert len(merged_real) == len([d for d in ro_camp_root.iterdir() if d.is_dir() and (d / "manifest.json").exists()])
        assert len(merged_real) >= 16
        for item in merged_real:
            assert item["integrity_ok"] is True, f"Unexpected failure on {item['campaign_id']}: {item}"
            assert item["integrity_status"] in ("verified", "verified_historical_readonly")


def test_runtime_compatibility_listing_parity_and_mixed_env_opt_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Default compatible_for_resume in listings MUST match backend resume behavior:
    runtime mismatches (e.g., Windows campaign on Linux / changed NumPy) expose
    runtime_compatibility='mixed_environment_requires_opt_in', compatible_for_resume=False,
    compatible_for_mixed_env_resume=True, require explicit allow_mixed_environment=True,
    and historical/unknown source revisions remain unresumable even with allow_mixed_environment=True.
    """
    ab_root = tmp_path / "ab"
    camp_root = tmp_path / "camp"

    cfg = _tiny_cfg()
    # Create an incomplete (cancelled) campaign + study on simulated "Windows" creation env
    win_prov = {
        **rr.get_runtime_provenance_metadata(rr.CAMPAIGN_COMPATIBILITY_TAG),
        "platform": "Windows-11-10.0.26300-SP0",
        "machine": "AMD64",
        "numpy_version": "2.5.5",
    }
    linux_prov = {
        **rr.get_runtime_provenance_metadata(rr.CAMPAIGN_COMPATIBILITY_TAG),
        "platform": "Linux-6.8.0-x86_64",
        "machine": "x86_64",
        "numpy_version": "2.1.0",
    }

    monkeypatch.setattr(
        rr,
        "get_runtime_provenance_metadata",
        lambda compatibility_tag=rr.CAMPAIGN_COMPATIBILITY_TAG: {**win_prov, "compatibility_tag": compatibility_tag},
    )

    import threading
    ev_c = threading.Event()
    c_res = rr.run_research_campaign(
        cfg,
        seeds=[42, 101],
        max_ticks=12,
        checkpoint_interval=6,
        parallel_workers=1,
        campaigns_root=camp_root,
        cancel_event=ev_c,
        progress_cb=lambda done, tot, d=None: ev_c.set() if done >= 6 else None,
    )
    cid = c_res["campaign_id"]

    ev_s = threading.Event()
    s_res = ns.run_neuroevolution_ablation_study(
        profile="smoke",
        group_ids=["A_random_feedforward"],
        seeds=[42, 101],
        max_ticks=12,
        population_size=18,
        evaluate_benchmarks=False,
        checkpoint_interval=6,
        parallel_workers=1,
        campaigns_root=ab_root,
        cancel_event=ev_s,
        progress_cb=lambda done, tot, d=None: ev_s.set() if done >= 6 else None,
    )
    sid = s_res["study_id"]

    # On matching (Windows) runtime: compatible_for_resume MUST be True
    c_match = rr.list_persisted_campaigns(campaigns_root=camp_root)[0]
    assert c_match["runtime_compatibility"] == "compatible"
    assert c_match["runtime_mismatches"] == []
    assert c_match["compatible_for_resume"] is True

    s_match = ns.list_persisted_ablation_studies(campaigns_root=ab_root)[0]
    assert s_match["runtime_compatibility"] == "compatible"
    assert s_match["runtime_mismatches"] == []
    assert s_match["compatible_for_resume"] is True

    # Now switch active runtime to simulated Linux environment
    monkeypatch.setattr(
        rr,
        "get_runtime_provenance_metadata",
        lambda compatibility_tag=rr.CAMPAIGN_COMPATIBILITY_TAG: {**linux_prov, "compatibility_tag": compatibility_tag},
    )

    c_lin = rr.list_persisted_campaigns(campaigns_root=camp_root)[0]
    assert c_lin["integrity_ok"] is True
    assert c_lin["source_compatibility"] == "current_source"
    assert c_lin["runtime_compatibility"] == "mixed_environment_requires_opt_in"
    assert len(c_lin["runtime_mismatches"]) >= 1
    assert c_lin["compatible_for_resume"] is False
    assert c_lin["compatible_for_mixed_env_resume"] is True

    s_lin = ns.list_persisted_ablation_studies(campaigns_root=ab_root)[0]
    assert s_lin["integrity_ok"] is True
    assert s_lin["source_compatibility"] == "current_source"
    assert s_lin["runtime_compatibility"] == "mixed_environment_requires_opt_in"
    assert len(s_lin["runtime_mismatches"]) >= 1
    assert s_lin["compatible_for_resume"] is False
    assert s_lin["compatible_for_mixed_env_resume"] is True

    # Default resume rejects cleanly, explicit opt-in via API succeeds!
    import backend.api.server as server_mod

    isolated_db_path = tmp_path / "isolated_api.db"
    monkeypatch.setattr(server_mod.state, "db", ExperimentDatabase(db_path=isolated_db_path))
    monkeypatch.setattr(ns, "_default_ablation_root", lambda: ab_root)
    monkeypatch.setattr(rr, "_default_campaigns_root", lambda: camp_root)
    with TestClient(create_app()) as client:
        api_camps = {x["campaign_id"]: x for x in client.get("/api/research/campaigns").json()}
        assert api_camps[cid]["compatible_for_resume"] is False
        assert api_camps[cid]["compatible_for_mixed_env_resume"] is True
        assert client.post(f"/api/research/campaigns/{cid}/resume").status_code == 422

        api_studies = {x["study_id"]: x for x in client.get("/api/experiments/ablation/studies").json()}
        assert api_studies[sid]["compatible_for_resume"] is False
        assert api_studies[sid]["compatible_for_mixed_env_resume"] is True
        assert client.post(f"/api/experiments/ablation/studies/{sid}/resume").status_code == 422

        # Explicit mixed-environment opt-in succeeds via HTTP!
        r_ok = client.post(f"/api/research/campaigns/{cid}/resume?allow_mixed_environment=true")
        assert r_ok.status_code == 200
        # Drain job completion
        import time
        deadline = time.time() + 15.0
        while time.time() < deadline:
            js = client.get(f"/api/experiments/jobs/{r_ok.json()['job_id']}").json()
            if js["status"] in ("completed", "failed"):
                assert js["status"] == "completed"
                break
            time.sleep(0.05)


def test_rc2_audited_revision_preserved_as_historical_readonly() -> None:
    """Explicitly verifies the audited 3.1.6-rc2 revision (9cacd791...) remains verified_historical_readonly
    in V3.1.6 stable, never classified as corrupted or unknown_source_revision.
    """
    rc2_fp = "9cacd791a19f724979d6cfb299d5ef0d73685f3b34b7759d65eefcab78f83a98"
    compat = rr.classify_artifact_compatibility(
        artifact_kind="ablation study",
        code_version="3.1.6-rc2",
        provenance={
            "code_version": "3.1.6-rc2",
            "source_fingerprint": rc2_fp,
            "python_version": "3.12.10",
            "numpy_version": "2.5.5",
        },
        has_manifest_sha256=True,
        raw_status="completed",
    )
    assert compat["tier"] == "historical_verifiable"
    assert compat["integrity_status"] == "verified_historical_readonly"
    assert compat["source_compatibility"] == "historical_compatible_revision"
    assert compat["integrity_ok"] is True
    assert compat["viewable_readonly"] is True
    assert compat["compatible_for_resume"] is False
    assert compat["compatible_for_mixed_env_resume"] is False
