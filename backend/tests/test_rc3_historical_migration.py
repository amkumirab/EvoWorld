"""Regression tests for V4.0.0-RC.3 authentic historical save migration compatibility.

All fixtures under backend/tests/fixtures/rc3_migration/ were generated directly from the
historical Git tags (v4.0.0-p2a.0, v4.0.0-p2b.0, v4.0.0-rc.1) using temporary worktrees.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.api.server import create_app
from backend.persistence.serializer import (
    SAVE_SCHEMA_VERSION,
    SaveValidationError,
    export_simulation_state,
    import_simulation_state,
)
from backend.scenarios.research_runner import (
    KNOWN_HISTORICAL_SOURCE_REVISIONS,
    RESEARCH_CODE_VERSION,
    classify_artifact_compatibility,
    compute_canonical_state_hash,
)

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "rc3_migration"


def _load_fixture(name: str) -> dict:
    return json.loads((FIXTURE_DIR / name).read_text(encoding="utf-8"))


def _assert_roundtrip_and_continuation(eng, ticks: int = 12) -> None:
    exported = export_simulation_state(eng)
    assert exported["schema_version"] == SAVE_SCHEMA_VERSION == "4.6.0"
    reloaded = import_simulation_state(exported)
    assert reloaded.migration_warnings == []
    assert compute_canonical_state_hash(reloaded) == compute_canonical_state_hash(eng)

    eng.run_ticks(ticks)
    reloaded.run_ticks(ticks)
    assert compute_canonical_state_hash(reloaded) == compute_canonical_state_hash(eng)
    assert abs(float(eng.world.last_energy_ledger["energy_residual"])) < 1e-9


def test_rc3_authentic_p2a_tick0_via_rc1_migration_and_direct_p2a() -> None:
    """Case 1: Genuine P2-A tick-0 save re-exported by RC.1 (founded_tick=0 == baseline_tick=0, known=False)."""
    rc1_t0 = _load_fixture("p2a_tick0_via_rc1.json")
    assert rc1_t0["tick"] == 0
    assert rc1_t0["lost_ages"]["state_trackers"]["migrated_empty"] is True
    assert rc1_t0["lost_ages"]["state_trackers"]["baseline_tick"] == 0
    assert rc1_t0["lost_ages"]["state_trackers"]["peak_population_known"] is False

    eng = import_simulation_state(rc1_t0)
    assert eng.world.history_archive.migrated_empty is True
    assert eng.world.history_archive.baseline_tick == 0
    assert eng.world.history_archive.peak_population_known is False
    # Same-tick founder provenance stays conservatively False (never fabricated True)
    assert all(lin.peak_population_known is False for lin in eng.world.lineages.values())
    _assert_roundtrip_and_continuation(eng, ticks=12)

    # Direct P2-A tick-0 import is also conservatively marked unknown
    raw_t0 = _load_fixture("p2a_tick0_raw.json")
    eng_direct = import_simulation_state(raw_t0)
    assert eng_direct.world.history_archive.baseline_tick == 0
    assert all(lin.peak_population_known is False for lin in eng_direct.world.lineages.values())
    _assert_roundtrip_and_continuation(eng_direct, ticks=12)


def test_rc3_authentic_p2a_tick12_sandbox_via_rc1_migration_and_direct_p2a() -> None:
    """Case 2: Genuine P2-A save with Sandbox founders at tick 12 re-exported by RC.1."""
    rc1_t12 = _load_fixture("p2a_tick12_sandbox_via_rc1.json")
    assert rc1_t12["tick"] == 12
    assert rc1_t12["lost_ages"]["state_trackers"]["baseline_tick"] == 12
    same_tick_sb = [
        l for l in rc1_t12["lineages"]
        if int(l["founded_tick"]) == 12 and str(l["strain_id"]).startswith("sandbox_")
    ]
    assert len(same_tick_sb) == 2
    assert all(l["peak_population_known"] is False for l in same_tick_sb)

    eng = import_simulation_state(rc1_t12)
    assert eng.world.history_archive.baseline_tick == 12
    assert eng.world.history_archive.peak_population_known is False
    for l in same_tick_sb:
        lin = eng.world.lineages[int(l["lineage_id"])]
        assert lin.founded_tick == 12
        assert lin.peak_population_known is False
    _assert_roundtrip_and_continuation(eng, ticks=12)

    # Post-baseline lineage check: advancing creates/tracks strictly > baseline cleanly
    raw_t12 = _load_fixture("p2a_tick12_sandbox_raw.json")
    eng_direct = import_simulation_state(raw_t12)
    assert eng_direct.world.history_archive.baseline_tick == 12
    assert all(lin.peak_population_known is False for lin in eng_direct.world.lineages.values())
    _assert_roundtrip_and_continuation(eng_direct, ticks=12)


def test_rc3_authentic_p2a_t250_via_p2b_t290_via_rc1_chain_migration() -> None:
    """Case 3: Genuine P2-A (T=250) -> P2-B (T=290) -> RC.1 (baseline_tick=None, lineage pk_known=True) -> RC.3."""
    rc1_chain = _load_fixture("p2a_t250_via_p2b_t290_via_rc1.json")
    assert rc1_chain["tick"] == 290
    assert rc1_chain["lost_ages"]["state_trackers"]["migrated_empty"] is True
    assert rc1_chain["lost_ages"]["state_trackers"]["peak_population_known"] is False
    assert rc1_chain["lost_ages"]["state_trackers"]["baseline_tick"] is None
    assert len(rc1_chain["lost_ages"]["extinct_lineages"]) >= 1

    eng = import_simulation_state(rc1_chain)
    w = eng.world
    assert w.history_archive.migrated_empty is True
    assert w.history_archive.peak_population_known is False
    assert w.history_archive.baseline_tick == 250
    assert any("P2-B/RC.1" in warn for warn in eng.migration_warnings)

    for lin in w.lineages.values():
        if lin.founded_tick <= 250:
            assert lin.peak_population_known is False
            if lin.living_count > 0:
                assert lin.peak_population_tick >= 250
    for ext_r in w.history_archive.extinct_lineages:
        if ext_r.first_observed_tick <= 250:
            assert ext_r.peak_population_known is False

    _assert_roundtrip_and_continuation(eng, ticks=15)

    # Also verify direct P2-B intermediate fixture & original P2-A T=250 fixture load cleanly
    p2b_290 = _load_fixture("p2a_t250_via_p2b_t290.json")
    eng_p2b = import_simulation_state(p2b_290)
    assert eng_p2b.world.history_archive.baseline_tick == 250
    _assert_roundtrip_and_continuation(eng_p2b, ticks=15)

    p2a_250 = _load_fixture("p2a_tick250_raw.json")
    eng_p2a = import_simulation_state(p2a_250)
    assert eng_p2a.world.history_archive.baseline_tick == 250
    _assert_roundtrip_and_continuation(eng_p2a, ticks=15)


def test_rc3_strict_rejection_of_corrupted_migrated_and_native_saves() -> None:
    """Normalization must NOT weaken validation for corrupted RC.2/RC.3 saves or impossible provenance."""
    # 1. Tampering baseline_tick=None on a genuine RC.2/RC.3 migrated save (where pre-baseline lineages
    #    already carry peak_population_known=False) MUST still be rejected!
    rc3_migrated = export_simulation_state(import_simulation_state(_load_fixture("p2a_tick12_sandbox_via_rc1.json")))
    bad_wiped_baseline = copy.deepcopy(rc3_migrated)
    bad_wiped_baseline["lost_ages"]["state_trackers"]["baseline_tick"] = None
    with pytest.raises(SaveValidationError, match="requires valid baseline_tick"):
        import_simulation_state(bad_wiped_baseline)

    # 2. Out-of-range baseline_tick MUST be rejected
    bad_neg = copy.deepcopy(rc3_migrated)
    bad_neg["lost_ages"]["state_trackers"]["baseline_tick"] = -1
    with pytest.raises(SaveValidationError, match="baseline_tick"):
        import_simulation_state(bad_neg)

    bad_future = copy.deepcopy(rc3_migrated)
    bad_future["lost_ages"]["state_trackers"]["baseline_tick"] = 999
    with pytest.raises(SaveValidationError, match="baseline_tick"):
        import_simulation_state(bad_future)

    # 3. Strictly pre-migration lineage claiming peak_population_known=True MUST be rejected
    bad_pre = copy.deepcopy(rc3_migrated)
    pre_lin = next(l for l in bad_pre["lineages"] if int(l["founded_tick"]) < 12)
    pre_lin["peak_population_known"] = True
    with pytest.raises(SaveValidationError, match="Pre-migration lineage"):
        import_simulation_state(bad_pre)

    # 4. Strictly post-migration lineage (founded_tick > baseline_tick) claiming peak_population_known=False MUST be rejected
    eng_post = import_simulation_state(_load_fixture("p2a_tick0_via_rc1.json"))
    eng_post.run_ticks(5)
    eng_post.apply_external_action("sandbox", {"action": "spawn_organism", "role": "herbivore", "count": 1})
    saved_post = export_simulation_state(eng_post)
    post_lin = next(l for l in saved_post["lineages"] if int(l["founded_tick"]) > 0)
    bad_post = copy.deepcopy(saved_post)
    for l in bad_post["lineages"]:
        if int(l["lineage_id"]) == int(post_lin["lineage_id"]):
            l["peak_population_known"] = False
    with pytest.raises(SaveValidationError, match="Post-migration lineage"):
        import_simulation_state(bad_post)

    # 5. Migrated archive claiming peak_population_known=True on state_trackers MUST be rejected
    bad_trk_pk = copy.deepcopy(rc3_migrated)
    bad_trk_pk["lost_ages"]["state_trackers"]["peak_population_known"] = True
    with pytest.raises(SaveValidationError, match="cannot claim peak_population_known=True"):
        import_simulation_state(bad_trk_pk)


def test_rc3_release_consistency_and_rc2_registered_historical_readonly() -> None:
    """Verify RC.3 metadata and RC.2 source fingerprint registration as verified_historical_readonly."""
    assert RESEARCH_CODE_VERSION == "4.0.0"
    assert SAVE_SCHEMA_VERSION == "4.6.0"

    rc2_fp = "6f6408e188f1d30c36cdc7e066e870f5f632dfa4e74f6fe8c79621c6dbfc71da"
    assert rc2_fp in KNOWN_HISTORICAL_SOURCE_REVISIONS
    assert KNOWN_HISTORICAL_SOURCE_REVISIONS[rc2_fp]["code_version"] == "4.0.0-rc.2"

    cls_rc2 = classify_artifact_compatibility(
        artifact_kind="campaign",
        code_version="4.0.0-rc.2",
        provenance={
            "code_version": "4.0.0-rc.2",
            "source_fingerprint": rc2_fp,
            "python_version": "3.12.10",
            "numpy_version": "2.5.5",
        },
        has_manifest_sha256=True,
        raw_status="completed",
    )
    assert cls_rc2["integrity_status"] == "verified_historical_readonly"
    assert cls_rc2["viewable_readonly"] is True
    assert cls_rc2["compatible_for_resume"] is False

    app = create_app()
    client = TestClient(app)
    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.json()
    assert body["version"] == "4.0.0"
    assert body["schema_version"] == "4.6.0"
    assert body["research_code_version"] == "4.0.0"
