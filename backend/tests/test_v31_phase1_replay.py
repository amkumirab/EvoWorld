"""EvoWorld V3.1 Phase 1 P0 regression tests for deterministic intervention replay, branch isolation, patch validation, replay bounds, and concurrency."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import pytest
from fastapi.testclient import TestClient

from backend.api.server import create_app


def test_deterministic_intervention_replay_exact_state() -> None:
    app = create_app()
    with TestClient(app) as client:
        r_reset = client.post("/api/simulation/reset", json={})
        assert r_reset.status_code == 200

        # Advance 10 ticks
        r10 = client.post("/api/simulation/step", json={"ticks": 10})
        assert r10.status_code == 200
        assert r10.json()["tick"] == 10

        # Spawn 3 organisms via Sandbox API + food + scarcity + live config tweak
        sb1 = client.post(
            "/api/sandbox/intervene",
            json={"action": "spawn_organism", "role": "herbivore", "count": 3},
        )
        assert sb1.status_code == 200
        sb2 = client.post(
            "/api/sandbox/intervene",
            json={"action": "spawn_food", "count": 4},
        )
        assert sb2.status_code == 200

        live_cfg = client.get("/api/simulation/config").json()
        live_cfg["evolution"]["mutation_rate"] = 0.25
        up = client.put("/api/simulation/config", json=live_cfg)
        assert up.status_code == 200

        # Advance 1 more tick (actual population around 121+)
        r11 = client.post("/api/simulation/step", json={"ticks": 1})
        assert r11.status_code == 200
        actual_11 = r11.json()
        actual_ids = [(o["id"], o["x"], o["y"], o["e"]) for o in actual_11["organisms"]]
        actual_save = client.get("/api/saves/export").json()

        # Reconstruct historical tick 11 -> must match actual live state completely!
        rep = client.post("/api/replay/inspect", json={"target_tick": 11})
        assert rep.status_code == 200
        rep_frame = rep.json()["frame"]
        rep_ids = [(o["id"], o["x"], o["y"], o["e"]) for o in rep_frame["organisms"]]

        assert len(rep_frame["organisms"]) == len(actual_11["organisms"])
        assert rep_ids == actual_ids
        assert len(rep_frame["foods"]) == len(actual_11["foods"])
        assert rep_frame["sandbox_modified"] is True
        assert actual_save["pending_external_energy_added"] == 0.0


def test_branch_isolation_never_leaks_abandoned_future_checkpoints() -> None:
    app = create_app()
    with TestClient(app) as client:
        client.post("/api/simulation/reset", json={})
        # Advance 105 ticks so checkpoints 0 and 100 exist on main branch
        client.post("/api/simulation/step", json={"ticks": 105})
        tl_main = client.get("/api/replay/timeline").json()
        main_cp_ticks = [c["tick"] for c in tl_main["checkpoints"]]
        assert 0 in main_cp_ticks
        assert 100 in main_cp_ticks
        assert tl_main["latest_tick"] == 105

        # Restore checkpoint 0 with a new branch seed -> must isolate branch history
        r_branch = client.post(
            "/api/replay/restore",
            json={"checkpoint_tick": 0, "branch_seed": 777},
        )
        assert r_branch.status_code == 200
        assert r_branch.json()["tick"] == 0

        tl_branch = client.get("/api/replay/timeline").json()
        branch_cp_ticks = [c["tick"] for c in tl_branch["checkpoints"]]
        assert branch_cp_ticks == [0], f"Leaked old timeline checkpoints: {branch_cp_ticks}"
        assert tl_branch["earliest_tick"] == 0
        assert tl_branch["latest_tick"] == 0
        assert tl_branch["active_branch_id"] != "main"
        assert tl_branch["parent_branch_id"] == "main"
        assert tl_branch["fork_tick"] == 0

        # Same-seed restore from checkpoint 0 must reproduce main's trajectory cleanly
        r_same = client.post("/api/replay/restore", json={"checkpoint_tick": 0})
        assert r_same.status_code == 200
        tl_same = client.get("/api/replay/timeline").json()
        assert [c["tick"] for c in tl_same["checkpoints"]] == [0]


def test_invalid_branch_config_overrides_rejected_transactionally() -> None:
    app = create_app()
    with TestClient(app) as client:
        client.post("/api/simulation/reset", json={})
        client.post("/api/simulation/step", json={"ticks": 8})
        before_state = client.get("/api/simulation/state").json()
        before_tick = before_state["tick"]
        before_pop = len(before_state["organisms"])

        # 1. Reset-required brain_mode switch on rule-based checkpoint must fail (not 200 -> 500!)
        bad_neural = client.post(
            "/api/replay/restore",
            json={"checkpoint_tick": 0, "config_patch": {"behavior": {"brain_mode": "neural"}}},
        )
        assert bad_neural.status_code in (400, 409)

        # 2. Living-population invariant violation (120 living > max_population=10) must fail
        bad_pop_cap = client.post(
            "/api/replay/restore",
            json={
                "checkpoint_tick": 0,
                "config_patch": {
                    "world": {
                        "initial_population": 5,
                        "initial_predators": 2,
                        "initial_omnivores": 2,
                        "max_population": 10,
                        "carrying_capacity_soft": 10,
                    }
                },
            },
        )
        assert bad_pop_cap.status_code in (400, 409)

        # 3. Unknown section / unknown field must NOT be silently ignored
        bad_unknown = client.post(
            "/api/replay/restore",
            json={"checkpoint_tick": 0, "config_patch": {"behavior": {"nonexistent_flag": True}}},
        )
        assert bad_unknown.status_code == 400

        bad_section = client.post(
            "/api/replay/restore",
            json={"checkpoint_tick": 0, "config_patch": {"unknown_section": {"foo": 1}}},
        )
        assert bad_section.status_code == 400

        # Active simulation must remain completely unchanged and step cleanly
        after_state = client.get("/api/simulation/state").json()
        assert after_state["tick"] == before_tick
        assert len(after_state["organisms"]) == before_pop
        step_ok = client.post("/api/simulation/step", json={"ticks": 1})
        assert step_ok.status_code == 200
        assert step_ok.json()["tick"] == before_tick + 1


def test_historical_replay_boundaries_and_concurrent_requests() -> None:
    app = create_app()
    with TestClient(app) as client:
        client.post("/api/simulation/reset", json={})
        client.post("/api/simulation/step", json={"ticks": 25})

        # Out-of-history future tick (50 > head_tick 25) MUST be rejected cleanly!
        future_req = client.post("/api/replay/inspect", json={"target_tick": 50})
        assert future_req.status_code == 400
        assert "history" in str(future_req.json()["detail"]).lower()

        # Valid in-history reconstruction works
        ok_req = client.post("/api/replay/inspect", json={"target_tick": 15})
        assert ok_req.status_code == 200
        assert ok_req.json()["target_tick"] == 15

        # Concurrent inspect / timeline / step calls must not raise race exceptions
        def _worker(kind: int) -> int:
            if kind % 3 == 0:
                return client.post("/api/replay/inspect", json={"target_tick": 10}).status_code
            if kind % 3 == 1:
                return client.get("/api/replay/timeline").status_code
            return client.get("/api/simulation/state?include_terrain=false").status_code

        with ThreadPoolExecutor(max_workers=4) as pool:
            statuses = list(pool.map(_worker, range(12)))
        assert all(s == 200 for s in statuses), f"Unexpected concurrent status codes: {statuses}"
