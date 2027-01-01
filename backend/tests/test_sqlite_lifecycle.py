"""Database ownership across jobs and interrupted transactions."""

from concurrent.futures import ThreadPoolExecutor
import sqlite3

import pytest

from backend.persistence.database import ExperimentDatabase


def test_memory_session_is_private_serialized_and_explicitly_closed():
    with ExperimentDatabase(":memory:") as first, ExperimentDatabase(":memory:") as other:
        with ThreadPoolExecutor(max_workers=3) as pool:
            writes = [pool.submit(first.save_experiment, "lab", str(i), 50, 1, .1, {"seed": i})
                      for i in range(10)]
            assert sorted(w.result(timeout=3) for w in writes) == list(range(1, 11))
        assert not other.list_experiments()
        first.upsert_research_campaign("a", "pilot", "paused", 1, 3, 10, "report.json")
        assert first.list_research_campaigns()[0]["campaign_id"] == "a"
        with pytest.raises(RuntimeError):
            with first._transaction() as db:
                db.execute("DELETE FROM experiments")
                raise RuntimeError("interrupted")
        assert len(first.list_experiments()) == 10
    first.close()
    with pytest.raises(RuntimeError, match="closed"):
        first.list_experiments()


def test_file_connections_are_closed_before_return_even_on_failure(tmp_path, monkeypatch):
    handles = []
    connect = sqlite3.connect

    def track(*args, **kwargs):
        conn = connect(*args, **kwargs)
        handles.append(conn)
        return conn

    monkeypatch.setattr(sqlite3, "connect", track)
    path = tmp_path / "runs.db"
    db = ExperimentDatabase(path)
    db.save_experiment("batch", "a", 30, 2, .4, {"n": 2})
    with pytest.raises(TypeError):
        db.save_experiment("batch", "bad", 10, 1, .1, {"invalid": object()})
    assert ExperimentDatabase(path).list_experiments()[0]["summary"] == {"n": 2}
    assert len(handles) == 5
    for handle in handles:
        with pytest.raises(sqlite3.ProgrammingError):
            handle.execute("SELECT 1")
