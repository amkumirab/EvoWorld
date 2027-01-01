"""Local SQLite persistence for EvoWorld experiment runs and sweeps (V2)."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import json
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any

from .paths import data_root


class ExperimentDatabase:
    """Compact SQLite storage for experiment history and summary analytics."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        if db_path is None:
            data_dir = data_root()
            data_dir.mkdir(parents=True, exist_ok=True)
            self.db_path = str(data_dir / "evoworld_experiments.db")
        else:
            self.db_path = str(db_path)
            if self.db_path != ":memory:":
                Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._closed = False
        # A private in-memory database lasts for exactly one connection. All
        # access, including shutdown, goes through the same instance lock.
        self._memory = sqlite3.connect(":memory:", check_same_thread=False) if self.db_path == ":memory:" else None
        try:
            self._init_schema()
        except BaseException:
            self.close()
            raise

    def __enter__(self) -> ExperimentDatabase:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        with self._lock:
            if not self._closed and self._memory is not None:
                self._memory.close()
            self._closed = True

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            if self._closed:
                raise RuntimeError("Experiment database is closed")
            conn = self._memory if self._memory is not None else sqlite3.connect(self.db_path)
            try:
                with conn:
                    yield conn
            finally:
                if self._memory is None:
                    conn.close()

    def _init_schema(self) -> None:
        with self._transaction() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS experiments (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at REAL NOT NULL,
                    kind TEXT NOT NULL,
                    label TEXT NOT NULL,
                    ticks INTEGER NOT NULL,
                    num_runs INTEGER NOT NULL,
                    wall_seconds REAL NOT NULL,
                    summary_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS research_campaigns (
                    campaign_id TEXT PRIMARY KEY,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    label TEXT NOT NULL,
                    status TEXT NOT NULL,
                    completed_seeds INTEGER NOT NULL,
                    total_seeds INTEGER NOT NULL,
                    max_ticks INTEGER NOT NULL,
                    manifest_path TEXT NOT NULL,
                    error TEXT
                )
                """
            )

    def save_experiment(
        self,
        kind: str,
        label: str,
        ticks: int,
        num_runs: int,
        wall_seconds: float,
        summary: dict[str, Any],
    ) -> int:
        with self._transaction() as conn:
            cur = conn.execute(
                """
                INSERT INTO experiments (created_at, kind, label, ticks, num_runs, wall_seconds, summary_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (time.time(), kind, label, ticks, num_runs, wall_seconds, json.dumps(summary)),
            )
            return int(cur.lastrowid)

    def list_experiments(self, limit: int = 30) -> list[dict[str, Any]]:
        with self._transaction() as conn:
            rows = conn.execute(
                """
                SELECT id, created_at, kind, label, ticks, num_runs, wall_seconds, summary_json
                FROM experiments
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        out: list[dict[str, Any]] = []
        for row in rows:
            out.append(
                {
                    "id": row[0],
                    "created_at": row[1],
                    "kind": row[2],
                    "label": row[3],
                    "ticks": row[4],
                    "num_runs": row[5],
                    "wall_seconds": row[6],
                    "summary": json.loads(row[7]),
                }
            )
        return out

    def upsert_research_campaign(
        self,
        campaign_id: str,
        label: str,
        status: str,
        completed_seeds: int,
        total_seeds: int,
        max_ticks: int,
        manifest_path: str,
        error: str | None = None,
    ) -> None:
        now = time.time()
        with self._transaction() as conn:
            conn.execute(
                """
                INSERT INTO research_campaigns (
                    campaign_id, created_at, updated_at, label, status,
                    completed_seeds, total_seeds, max_ticks, manifest_path, error
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(campaign_id) DO UPDATE SET
                    updated_at = excluded.updated_at,
                    label = excluded.label,
                    status = excluded.status,
                    completed_seeds = excluded.completed_seeds,
                    total_seeds = excluded.total_seeds,
                    max_ticks = excluded.max_ticks,
                    manifest_path = excluded.manifest_path,
                    error = excluded.error
                """,
                (
                    campaign_id,
                    now,
                    now,
                    label,
                    status,
                    int(completed_seeds),
                    int(total_seeds),
                    int(max_ticks),
                    manifest_path,
                    error,
                ),
            )

    def list_research_campaigns(self, limit: int | None = 30) -> list[dict[str, Any]]:
        with self._transaction() as conn:
            if limit is None:
                rows = conn.execute(
                    """
                    SELECT campaign_id, created_at, updated_at, label, status,
                           completed_seeds, total_seeds, max_ticks, manifest_path, error
                    FROM research_campaigns
                    ORDER BY updated_at DESC
                    """
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT campaign_id, created_at, updated_at, label, status,
                           completed_seeds, total_seeds, max_ticks, manifest_path, error
                    FROM research_campaigns
                    ORDER BY updated_at DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
        return [
            {
                "campaign_id": r[0],
                "created_at": r[1],
                "updated_at": r[2],
                "label": r[3],
                "status": r[4],
                "completed_seeds": r[5],
                "total_seeds": r[6],
                "max_ticks": r[7],
                "manifest_path": r[8],
                "error": r[9],
            }
            for r in rows
        ]
