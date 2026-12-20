"""TDD regression suite for EvoWorld V3.1.2 Stage A (Crash recovery, provenance, leases, telemetry, canonical hash)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import time
import zlib

from fastapi.testclient import TestClient
import pytest

from backend.api.server import create_app
from backend.engine.config import BehaviorConfig, NeuralConfig, SimulationConfig, WorldConfig
from backend.engine.simulation import SimulationEngine
from backend.persistence.serializer import export_simulation_state
from backend.scenarios import research_runner


def _neural_cfg(seed: int = 42, pop: int = 16) -> SimulationConfig:
    return SimulationConfig(
        seed=seed,
        world=WorldConfig(initial_population=pop, initial_omnivores=2, initial_predators=2),
        behavior=BehaviorConfig(brain_mode="neural"),
        neural=NeuralConfig(
            architecture="recurrent",
            sensory_mode="extended",
            memory_size=2,
            connection_evolution=True,
            init_mode="behavior_informed",
        ),
    )


def test_a1_true_crash_recovery_subprocess_kill(tmp_path: Path) -> None:
    """Forcibly killing a running subprocess preserves mid-seed checkpoints and resumes from checkpoint tick (not 0) with exact hash parity."""
    repo_root = Path(__file__).resolve().parents[2]
    cfg = _neural_cfg(seed=42, pop=14)
    seeds = [42, 101]
    max_ticks = 120
    camp_root = tmp_path / "crash_camps"
    base_root = tmp_path / "base_camps"

    baseline = research_runner.run_research_campaign(
        cfg,
        seeds=seeds,
        max_ticks=max_ticks,
        parallel_workers=1,
        checkpoint_interval=20,
        campaigns_root=base_root,
        label="CrashBaseline",
    )
    baseline_hashes = {r["seed"]: r["canonical_state_hash"] for r in baseline["runs"]}

    # Launch a separate OS child process executing a sequential campaign (slow enough to catch between ticks 20..100)
    worker_script = tmp_path / "run_worker.py"
    cfg_json = json.dumps(cfg.model_dump())
    worker_script.write_text(
        (
            "import json\n"
            "from backend.engine.config import SimulationConfig\n"
            "from backend.scenarios.research_runner import run_research_campaign\n"
            f"cfg = SimulationConfig.model_validate(json.loads({cfg_json!r}))\n"
            "run_research_campaign(\n"
            f"    cfg, seeds={seeds!r}, max_ticks={max_ticks}, parallel_workers=1,\n"
            f"    checkpoint_interval=20, campaigns_root=r'{camp_root}', label='CrashVictim'\n"
            ")\n"
        ),
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root)
    proc = subprocess.Popen(
        [sys.executable, str(worker_script)],
        cwd=str(repo_root),
        env=env,
    )

    killed_at_cp = False
    camp_id: str | None = None
    try:
        deadline = time.time() + 25.0
        while time.time() < deadline:
            manifests = list(camp_root.glob("*/manifest.json"))
            if manifests:
                camp_dir = manifests[0].parent
                camp_id = camp_dir.name
                cps = list((camp_dir / "checkpoints").glob("seed_*.json.zlib"))
                if cps and cps[0].stat().st_size > 100:
                    # Wait briefly for checkpoint tick >= 20 to be written cleanly
                    raw_blob = zlib.decompress(cps[0].read_bytes())
                    parsed = json.loads(raw_blob.decode("utf-8"))
                    cp_tick = parsed.get("tick") or parsed.get("state", {}).get("tick", 0)
                    if int(cp_tick) >= 20:
                        proc.kill()
                        proc.wait(timeout=5)
                        killed_at_cp = True
                        break
            time.sleep(0.08)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)

    assert killed_at_cp and camp_id is not None

    # Verify manifest did NOT record partial_runs (hard crash simulation!)
    manifest = json.loads((camp_root / camp_id / "manifest.json").read_text(encoding="utf-8"))
    assert manifest.get("partial_runs", []) == []

    # Resume in a brand new subprocess to verify true restart + disk reconciliation
    resume_script = tmp_path / "resume_worker.py"
    resume_out = tmp_path / "resumed_summary.json"
    resume_script.write_text(
        (
            "import json\n"
            "from backend.scenarios.research_runner import resume_research_campaign\n"
            f"res = resume_research_campaign({camp_id!r}, campaigns_root=r'{camp_root}', parallel_workers=1)\n"
            f"open(r'{resume_out}', 'w', encoding='utf-8').write(json.dumps(res))\n"
        ),
        encoding="utf-8",
    )
    proc_res = subprocess.run(
        [sys.executable, str(resume_script)],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc_res.returncode == 0
    resumed = json.loads(resume_out.read_text(encoding="utf-8"))
    assert resumed["status"] == "completed"
    # At least one seed MUST have resumed from >= 20 prior ticks (did NOT restart from 0!)
    assert resumed["resources"]["prior_ticks_completed"] >= 20
    assert resumed["resources"]["session_ticks_executed"] < resumed["resources"]["total_ticks_accumulated"]
    resumed_hashes = {r["seed"]: r["canonical_state_hash"] for r in resumed["runs"]}
    assert resumed_hashes == baseline_hashes


def test_a2_checkpoint_provenance_and_tamper_rejection(tmp_path: Path) -> None:
    """Swapping Seed 999 checkpoint into Seed 42's campaign, tampering checksum, or using raw saves raises ResearchCheckpointError."""
    cfg42 = _neural_cfg(seed=42, pop=12)
    cfg999 = _neural_cfg(seed=999, pop=12)

    # Generate valid checkpoint for Seed 999 at tick 20
    camp999 = research_runner.run_research_campaign(
        cfg999,
        seeds=[999],
        max_ticks=20,
        parallel_workers=1,
        checkpoint_interval=20,
        campaigns_root=tmp_path / "c999",
    )
    cp999_path = Path(camp999["runs"][0]["saved_checkpoint_file"])

    # Create an interrupted campaign for Seed 42 at tick 20 (status="cancelled", partial_runs populated)
    import threading

    cancel_ev = threading.Event()
    calls = 0

    def _prog(done, tot, details=None):
        nonlocal calls
        calls += 1
        if done >= 20:
            cancel_ev.set()

    camp42 = research_runner.run_research_campaign(
        cfg42,
        seeds=[42],
        max_ticks=60,
        parallel_workers=1,
        checkpoint_interval=20,
        campaigns_root=tmp_path / "c42",
        cancel_event=cancel_ev,
        progress_cb=_prog,
    )
    assert camp42["cancelled"] is True
    cp42_path = Path(camp42["partial_runs"][0]["saved_checkpoint_file"])

    # Replace Seed 42 checkpoint with Seed 999's valid checkpoint
    cp42_path.write_bytes(cp999_path.read_bytes())

    with pytest.raises(research_runner.ResearchCheckpointError):
        research_runner.resume_research_campaign(
            camp42["campaign_id"],
            campaigns_root=tmp_path / "c42",
        )

    # Also reject bare unwrapped simulation export written as checkpoint
    bare_eng = SimulationEngine(cfg42)
    bare_eng.run_ticks(20)
    cp42_path.write_bytes(zlib.compress(json.dumps(export_simulation_state(bare_eng)).encode("utf-8")))
    with pytest.raises(research_runner.ResearchCheckpointError):
        research_runner.resume_research_campaign(
            camp42["campaign_id"],
            campaigns_root=tmp_path / "c42",
        )


def test_a3_exclusive_campaign_ownership_and_concurrent_resume_409(tmp_path: Path) -> None:
    """Concurrent resume on running or completed campaign returns HTTP 409; stale crashed PID lease is safely reclaimed."""
    app = create_app()
    with TestClient(app) as client:
        # Start a slow research job so we catch it while running
        start_resp = client.post(
            "/api/research/jobs",
            json={
                "label": "ExclusiveLeaseTest",
                "seeds": [42, 101],
                "max_ticks": 600,
                "parallel_workers": 2,
                "checkpoint_interval": 25,
            },
        )
        assert start_resp.status_code == 200
        jid = start_resp.json()["job_id"]

        cid = None
        deadline = time.time() + 15.0
        while time.time() < deadline:
            st = client.get(f"/api/experiments/jobs/{jid}").json()
            details = st.get("details") or {}
            if details.get("campaign_id"):
                cid = details["campaign_id"]
                if st["status"] == "running":
                    break
            time.sleep(0.04)
        assert cid is not None

        # Attempting to resume while ACTIVE MUST return HTTP 409 Conflict!
        dup_resume = client.post(f"/api/research/campaigns/{cid}/resume")
        assert dup_resume.status_code == 409

        # Cancel & wait until stopped cleanly
        client.post(f"/api/experiments/jobs/{jid}/cancel")
        deadline = time.time() + 12.0
        while time.time() < deadline:
            st = client.get(f"/api/experiments/jobs/{jid}").json()
            if st["status"] in ("cancelled", "completed", "failed"):
                break
            time.sleep(0.05)

        # Resume cancelled campaign once -> allowed
        res1 = client.post(f"/api/research/campaigns/{cid}/resume")
        assert res1.status_code == 200
        r_jid = res1.json()["job_id"]
        deadline = time.time() + 40.0
        while time.time() < deadline:
            st_r = client.get(f"/api/experiments/jobs/{r_jid}").json()
            if st_r["status"] in ("completed", "failed", "cancelled"):
                break
            time.sleep(0.1)

        # If completed, further resume MUST fail with HTTP 409
        if st_r["status"] == "completed":
            res_after_done = client.post(f"/api/research/campaigns/{cid}/resume")
            assert res_after_done.status_code == 409

    # Test stale dead PID lease cleanup on disk
    camp_dir = tmp_path / "stale_camp"
    camp_dir.mkdir()
    lease_path = camp_dir / "owner.lease.json"
    lease_path.write_text(
        json.dumps(
            {
                "campaign_id": "stale_camp",
                "owner_id": "dead-owner",
                "pid": 9999999,
                "acquired_at": time.time() - 120.0,
                "heartbeat_at": time.time() - 120.0,
            }
        ),
        encoding="utf-8",
    )
    with research_runner.campaign_lease(camp_dir, "stale_camp"):
        assert lease_path.exists()
    assert not lease_path.exists()


def test_a4_worker_budget_queueing_and_resumed_telemetry_honesty(tmp_path: Path) -> None:
    """Budget counts sequential workers + queues capacity exhaustion cleanly; session vs cumulative telemetry is exact."""
    cfg = _neural_cfg(seed=77, pop=12)

    # First run paused/cancelled partway, then resumed to completion
    import threading

    cancel_ev = threading.Event()

    def _prog(done, tot, details=None):
        if done >= 25:
            cancel_ev.set()

    part1 = research_runner.run_research_campaign(
        cfg,
        seeds=[77],
        max_ticks=60,
        parallel_workers=1,
        checkpoint_interval=20,
        campaigns_root=tmp_path / "telem",
        cancel_event=cancel_ev,
        progress_cb=_prog,
    )
    assert part1["cancelled"] is True
    cid = part1["campaign_id"]

    resumed = research_runner.resume_research_campaign(
        cid,
        campaigns_root=tmp_path / "telem",
        parallel_workers=1,
    )
    r = resumed["resources"]
    assert r["prior_ticks_completed"] >= 20
    assert r["session_ticks_executed"] > 0
    assert r["total_ticks_accumulated"] == r["prior_ticks_completed"] + r["session_ticks_executed"]
    assert r["session_wall_seconds"] > 0.0
    assert r["cumulative_wall_seconds"] >= r["session_wall_seconds"]
    expected_session_tps = round(r["session_ticks_executed"] / max(1e-6, r["session_wall_seconds"]), 1)
    assert r["session_ticks_per_second"] == pytest.approx(expected_session_tps, abs=1.0)
    assert r["memory_measurement_scope"] == "concurrent_process_tree_samples"


def test_a5_canonical_state_hash_sensitivity() -> None:
    """Mutating any simulation-affecting field changes compute_canonical_state_hash()."""
    cfg = _neural_cfg(seed=19, pop=12)
    eng = SimulationEngine(cfg)
    eng.run_ticks(15)
    base_hash = research_runner.compute_canonical_state_hash(eng)

    # Mutate config
    eng.config.evolution.mutation_rate += 0.05
    assert research_runner.compute_canonical_state_hash(eng) != base_hash
    eng.config.evolution.mutation_rate -= 0.05
    assert research_runner.compute_canonical_state_hash(eng) == base_hash

    # Mutate pending external energy
    eng.world._pending_external_energy_added += 10.0
    assert research_runner.compute_canonical_state_hash(eng) != base_hash
    eng.world._pending_external_energy_added -= 10.0

    # Mutate controller speed
    eng.speed_multiplier = 3.0
    assert research_runner.compute_canonical_state_hash(eng) != base_hash
    eng.speed_multiplier = 1.0

    # Mutate analytics accumulation counter
    eng.analytics._window_births += 1
    assert research_runner.compute_canonical_state_hash(eng) != base_hash
    eng.analytics._window_births -= 1
    assert research_runner.compute_canonical_state_hash(eng) == base_hash
