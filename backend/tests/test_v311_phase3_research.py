"""TDD tests for EvoWorld V3.1.1 Phase 3 (Reliable research campaigns, cooperative MP, recovery, telemetry)."""

from __future__ import annotations

from pathlib import Path
import time

from fastapi.testclient import TestClient
import pytest

from backend.api.server import create_app
from backend.engine.config import BehaviorConfig, NeuralConfig, SimulationConfig, WorldConfig
from backend.persistence.database import ExperimentDatabase
from backend.scenarios import research_runner
from backend.scenarios.experiment_runner import ExperimentJobManager


def _research_cfg(seed: int = 42) -> SimulationConfig:
    return SimulationConfig(
        seed=seed,
        world=WorldConfig(initial_population=18, initial_omnivores=3, initial_predators=2),
        behavior=BehaviorConfig(brain_mode="neural"),
        neural=NeuralConfig(
            architecture="recurrent",
            sensory_mode="extended",
            memory_size=2,
            connection_evolution=True,
            init_mode="behavior_informed",
        ),
    )


def test_b4_b5_deterministic_parallel_workers_canonical_hash_and_telemetry(tmp_path: Path) -> None:
    """Workers 1, 2, and 4 produce bit-identical canonical_state_hash per seed and accurate process-tree telemetry."""
    cfg = _research_cfg(seed=42)
    seeds = [42, 101, 202, 303]

    seq = research_runner.run_research_campaign(
        cfg,
        seeds=seeds,
        max_ticks=90,
        parallel_workers=1,
        checkpoint_interval=30,
        campaigns_root=tmp_path / "seq",
        label="SeqParity",
    )
    p2 = research_runner.run_research_campaign(
        cfg,
        seeds=seeds,
        max_ticks=90,
        parallel_workers=2,
        checkpoint_interval=30,
        campaigns_root=tmp_path / "p2",
        label="Par2Parity",
    )
    p4 = research_runner.run_research_campaign(
        cfg,
        seeds=seeds,
        max_ticks=90,
        parallel_workers=4,
        checkpoint_interval=30,
        campaigns_root=tmp_path / "p4",
        label="Par4Parity",
    )

    assert seq["status"] == "completed"
    assert p2["status"] == "completed"
    assert p4["status"] == "completed"

    seq_hashes = {r["seed"]: r["canonical_state_hash"] for r in seq["runs"]}
    p2_hashes = {r["seed"]: r["canonical_state_hash"] for r in p2["runs"]}
    p4_hashes = {r["seed"]: r["canonical_state_hash"] for r in p4["runs"]}
    assert seq_hashes == p2_hashes == p4_hashes
    assert len(set(seq_hashes.values())) == len(seeds)

    res2 = p2["resources"]
    assert res2["total_simulated_ticks"] == 90 * 4
    assert res2["wall_seconds"] > 0.0
    assert "parent_cpu_seconds" in res2 and res2["parent_cpu_seconds"] >= 0.0
    assert "worker_cpu_seconds" in res2 and res2["worker_cpu_seconds"] > 0.0
    assert res2["parent_rss_mb"] is None or res2["parent_rss_mb"] > 0.0
    assert res2["peak_process_tree_rss_mb"] is None or (
        res2["peak_process_tree_rss_mb"] >= (res2["parent_rss_mb"] or 0.0)
    )
    assert res2["memory_measurement_available"] is True

    # Duplicate seeds must be rejected cleanly rather than colliding checkpoints
    with pytest.raises(ValueError, match="(?i)duplicate"):
        research_runner.run_research_campaign(
            cfg, seeds=[42, 42], max_ticks=30, parallel_workers=2, campaigns_root=tmp_path / "dup"
        )


def test_b1_b2_cooperative_pause_resume_cancel_and_partial_results(tmp_path: Path) -> None:
    """Pause genuinely halts worker ticks across processes, resume restarts, and mid-seed cancel preserves partial results."""
    cfg = _research_cfg(seed=7)
    mgr = ExperimentJobManager(max_workers=2)
    camp_root = tmp_path / "campaigns"

    def _task(progress_cb, cancel_event, pause_event, state_cb=None):
        return research_runner.run_research_campaign(
            cfg,
            seeds=[11, 12, 13, 14],
            max_ticks=500,
            parallel_workers=2,
            checkpoint_interval=20,
            campaigns_root=camp_root,
            cancel_event=cancel_event,
            pause_event=pause_event,
            progress_cb=progress_cb,
            state_cb=state_cb,
        )

    job_id = mgr.submit("research", "CoopTest", _task, supports_pause=True)
    try:
        # Wait for tick progress > 0
        deadline = time.time() + 20.0
        while time.time() < deadline:
            st = mgr.get_status(job_id)
            assert st is not None
            if st["completed"] > 0:
                break
            time.sleep(0.05)

        assert mgr.pause(job_id) is True
        # Wait until status confirms workers entered paused state
        deadline = time.time() + 10.0
        while time.time() < deadline:
            st = mgr.get_status(job_id)
            if st and st["status"] == "paused":
                break
            time.sleep(0.05)
        st_paused = mgr.get_status(job_id)
        assert st_paused is not None and st_paused["status"] == "paused"
        frozen_completed = st_paused["completed"]

        # Real execution MUST remain stopped while paused
        time.sleep(0.45)
        st_still = mgr.get_status(job_id)
        assert st_still is not None
        assert st_still["completed"] == frozen_completed

        assert mgr.resume(job_id) is True
        deadline = time.time() + 10.0
        progressed = False
        while time.time() < deadline:
            st = mgr.get_status(job_id)
            if st and st["completed"] > frozen_completed:
                progressed = True
                break
            time.sleep(0.05)
        assert progressed is True

        # Now cancel mid-run and assert prompt cooperative termination
        t_cancel = time.perf_counter()
        assert mgr.cancel(job_id) is True
        st_end = None
        deadline = time.time() + 12.0
        while time.time() < deadline:
            st_end = mgr.get_status(job_id)
            if st_end and st_end["status"] == "cancelled":
                break
            time.sleep(0.05)
        assert time.perf_counter() - t_cancel < 10.0
        assert st_end is not None and st_end["status"] == "cancelled"
        res = st_end["result"]
        assert res is not None
        assert res["cancelled"] is True
        assert res["status"] == "cancelled"
        assert res["campaign_id"]
        assert "partial_runs" in res
        assert res["aggregated"]["num_runs"] == len(res["runs"])
    finally:
        mgr.shutdown()


def test_b3_durable_checkpoints_and_restart_campaign_recovery(tmp_path: Path) -> None:
    """Interrupted campaign resumes from durable atomic checkpoints across restart with identical final hashes."""
    cfg = _research_cfg(seed=21)
    seeds = [21, 22]
    camp_root = tmp_path / "recovery_camps"
    db_path = tmp_path / "evoworld_test.db"

    baseline = research_runner.run_research_campaign(
        cfg,
        seeds=seeds,
        max_ticks=80,
        parallel_workers=1,
        checkpoint_interval=20,
        campaigns_root=tmp_path / "baseline_camps",
        label="BaselineFull",
    )
    baseline_hashes = {r["seed"]: r["canonical_state_hash"] for r in baseline["runs"]}

    # Run interrupted campaign and cancel partway through (at least checkpoint tick >= 20 saved)
    mgr = ExperimentJobManager(max_workers=1)
    db1 = ExperimentDatabase(db_path=db_path)
    camp_id_holder: list[str] = []

    def _interrupt_task(progress_cb, cancel_event, pause_event, state_cb=None):
        return research_runner.run_research_campaign(
            cfg,
            seeds=seeds,
            max_ticks=80,
            parallel_workers=2,
            checkpoint_interval=20,
            campaigns_root=camp_root,
            cancel_event=cancel_event,
            pause_event=pause_event,
            progress_cb=progress_cb,
            state_cb=state_cb,
            db=db1,
        )

    jid = mgr.submit("research", "InterruptibleCamp", _interrupt_task, supports_pause=True)
    try:
        deadline = time.time() + 20.0
        while time.time() < deadline:
            st = mgr.get_status(jid)
            if st and st["completed"] >= 45:
                break
            time.sleep(0.05)
        mgr.cancel(jid)
        deadline = time.time() + 12.0
        while time.time() < deadline:
            st = mgr.get_status(jid)
            if st and st["status"] == "cancelled":
                camp_id_holder.append(st["result"]["campaign_id"])
                break
            time.sleep(0.05)
    finally:
        mgr.shutdown()

    assert camp_id_holder
    cid = camp_id_holder[0]

    # Simulate application restart: new DB handle, verify interrupted campaign listed & resume it
    db2 = ExperimentDatabase(db_path=db_path)
    listed = db2.list_research_campaigns()
    assert any(c["campaign_id"] == cid and c["status"] == "cancelled" for c in listed)

    resumed = research_runner.resume_research_campaign(
        cid,
        campaigns_root=camp_root,
        db=db2,
        parallel_workers=2,
    )
    assert resumed["status"] == "completed"
    resumed_hashes = {r["seed"]: r["canonical_state_hash"] for r in resumed["runs"]}
    assert resumed_hashes == baseline_hashes


def test_b2_repeated_fastapi_lifespan_startup_shutdown() -> None:
    """Repeated FastAPI lifespan startup/shutdown cycles clean up workers cleanly without errors."""
    app = create_app()
    for _ in range(3):
        with TestClient(app) as client:
            r = client.get("/api/health")
            assert r.status_code == 200
            r2 = client.get("/api/research/campaigns")
            assert r2.status_code == 200


def test_b2_b5_queued_state_api_duplicate_rejection_and_unavailable_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Queued state triggers under pool contention, API rejects duplicate seeds with 400, unavailable memory reports None."""
    mgr = ExperimentJobManager(max_workers=1, max_queued_jobs=4)
    try:
        release = __import__("threading").Event()

        def _hold_worker(_cb, _ce):
            release.wait(timeout=3.0)
            return {"cancelled": False}

        j1 = mgr.submit("batch", "Holder", _hold_worker)
        j2 = mgr.submit("batch", "Waiting", _hold_worker)
        st2 = mgr.get_status(j2)
        assert st2 is not None and st2["status"] == "queued"
        release.set()
        for _ in range(40):
            s2 = mgr.get_status(j2)
            if s2 and s2["status"] == "completed":
                break
            time.sleep(0.05)
        assert mgr.get_status(j1)["status"] == "completed"
        assert mgr.get_status(j2)["status"] == "completed"
    finally:
        mgr.shutdown()

    # Unavailable memory measurement must yield None + memory_measurement_available=False (never fake 0.0)
    monkeypatch.setattr(research_runner, "get_process_memory_info", lambda: (None, None, "unavailable"))
    monkeypatch.setattr(research_runner, "get_process_memory_mb", lambda: None)
    unavail = research_runner.run_research_campaign(
        _research_cfg(seed=5),
        seeds=[5],
        max_ticks=20,
        parallel_workers=1,
        campaigns_root=tmp_path / "mem_unavail",
    )
    assert unavail["resources"]["memory_measurement_available"] is False
    assert unavail["resources"]["parent_rss_mb"] is None
    assert unavail["resources"]["peak_process_tree_rss_mb"] is None
    assert unavail["resources"]["peak_rss_mb"] is None

    # API duplicate seed rejection
    with TestClient(create_app()) as client:
        dup_resp = client.post(
            "/api/research/jobs",
            json={"label": "DupTest", "seeds": [42, 42], "max_ticks": 60, "parallel_workers": 2},
        )
        assert dup_resp.status_code == 400
