"""Retention and historical profiles must not move the active timeline."""

from fastapi.testclient import TestClient

from backend.api.server import create_app


def test_select_previous_stage_and_preserve_retention_boundaries():
    with TestClient(create_app()) as client:
        client.post("/api/simulation/reset", json={"config": {"seed": 23}})
        index = client.get("/api/specimens").json()
        assert len(index["records"]) == 16 < index["matches"]
        assert index["capacity"] >= index["retained"]
        oid = index["records"][0]["id"]
        assert client.get("/api/specimens?prefix=invalid").status_code == 422
        start = client.get(f"/api/organisms/{oid}").json()
        client.post("/api/simulation/step", json={"ticks": 5}).raise_for_status()
        live = client.get("/api/saves/export").json()
        route = f"/api/specimens/{oid}/stage"
        params = dict(world_id=index["world_id"], tick=0)
        restored = client.get(route, params=params).json()
        assert restored.pop("checkpoint_tick") == 0
        assert restored == start
        assert client.get(route, params={**params, "tick": 1000}).status_code == 400
        assert client.get(route, params={**params, "world_id": "stale"}).status_code == 409
        assert client.get("/api/specimens/1234567/stage", params=params).status_code == 404
        after = client.get("/api/saves/export").json()
        for key in ("tick", "organisms", "dead_records", "history", "rng_streams", "timeline_meta"):
            assert live[key] == after[key]
        client.post("/api/saves/import", json={"payload": live}).raise_for_status()
        latest = client.get("/api/specimens").json()
        assert latest["world_id"] != index["world_id"]
        params.update(world_id=latest["world_id"])
        assert client.get(route, params=params).status_code == 400


def test_deceased_selection_is_a_retained_record():
    with TestClient(create_app()) as client:
        config = dict(seed=9, world=dict(initial_food=0, max_food=0, food_regeneration_rate=0,
                      initial_population=20, initial_predators=0, initial_omnivores=0))
        client.post("/api/simulation/reset", json={"config": config}).raise_for_status()
        client.post("/api/simulation/step", json={"ticks": 280}).raise_for_status()
        index = client.get("/api/specimens?deceased=true").json()
        assert index["matches"] > 0
        row = index["records"][0]
        record = client.get(f"/api/organisms/{row['id']}").json()
        assert not record["alive"] and record["source_tick"] == row["tick"] == record["death_tick"]
        assert record["genome"] and record["phenotype"]["body_radius"] > 0
        assert record["cause_of_death"] == row["cause"]
