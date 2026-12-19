"""SQLite incident store for NetSathi v2.0.

NetSathi v2.0 — Develop and design: Shiboshree Roy

Lifecycle: detected -> diagnosed -> fixing -> verified -> closed.
Transitions are validated: only the next step (or staying in place) is
allowed; anything else raises ValueError.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
from datetime import datetime, timezone

__all__ = ["IncidentStore", "LIFECYCLE"]

LIFECYCLE = ("detected", "diagnosed", "fixing", "verified", "closed")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class IncidentStore:
    def __init__(self, db_path: str):
        self.db_path = db_path
        directory = os.path.dirname(os.path.abspath(db_path))
        os.makedirs(directory, exist_ok=True)
        self._lock = threading.Lock()
        with self._connect() as conn:
            # WAL: agent writes while dashboard reads, without lock stalls.
            try:
                conn.execute("PRAGMA journal_mode=WAL")
            except Exception:
                pass
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS incidents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts TEXT NOT NULL,
                    updated_ts TEXT NOT NULL,
                    fault TEXT NOT NULL,
                    source TEXT NOT NULL DEFAULT 'rules',
                    detail TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'detected',
                    actions TEXT NOT NULL DEFAULT '[]'
                )
                """
            )
            # Persistent counters (checks/fixes) so the dashboard process
            # can report /metrics for work the agent process did.
            conn.execute(
                "CREATE TABLE IF NOT EXISTS agent_stats ("
                " key TEXT PRIMARY KEY, value INTEGER NOT NULL DEFAULT 0)")

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=10000")
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    def ping(self) -> bool:
        """True when the DB answers a trivial query (for /health)."""
        try:
            with self._connect() as conn:
                conn.execute("SELECT 1").fetchone()
            return True
        except Exception:
            return False

    def increment_stats(self, deltas: dict) -> None:
        clean = {str(k): int(v) for k, v in (deltas or {}).items() if v}
        if not clean:
            return
        with self._lock, self._connect() as conn:
            conn.executemany(
                "INSERT INTO agent_stats (key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = value + excluded.value",
                list(clean.items()))

    def get_stats(self) -> dict:
        try:
            with self._connect() as conn:
                return {row["key"]: row["value"] for row in conn.execute(
                    "SELECT key, value FROM agent_stats")}
        except Exception:
            return {}

    def backup_to(self, dest_path: str) -> str:
        """Consistent online backup via the SQLite backup API."""
        directory = os.path.dirname(os.path.abspath(dest_path))
        os.makedirs(directory, exist_ok=True)
        with self._connect() as src, sqlite3.connect(dest_path) as dst:
            src.backup(dst)
        return dest_path

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict:
        item = dict(row)
        try:
            item["actions"] = json.loads(item.get("actions") or "[]")
        except (ValueError, TypeError):
            item["actions"] = []
        return item

    def create(self, fault: str, source: str = "rules", detail: str = "",
               status: str = "detected", actions: list | None = None) -> int:
        if status not in LIFECYCLE:
            raise ValueError(f"status must be one of {LIFECYCLE}, got {status!r}")
        with self._lock, self._connect() as conn:
            cursor = conn.execute(
                "INSERT INTO incidents (ts, updated_ts, fault, source, detail,"
                " status, actions) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (_now(), _now(), fault, source, detail, status,
                 json.dumps(actions or [], ensure_ascii=False)),
            )
            return int(cursor.lastrowid)

    def get(self, incident_id: int) -> dict | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM incidents WHERE id = ?",
                               (incident_id,)).fetchone()
        return self._row_to_dict(row) if row else None

    def list(self, status: str | None = None, limit: int = 100) -> list[dict]:
        query = "SELECT * FROM incidents"
        params: list = []
        if status is not None:
            if status not in LIFECYCLE:
                raise ValueError(f"status must be one of {LIFECYCLE}, got {status!r}")
            query += " WHERE status = ?"
            params.append(status)
        query += " ORDER BY id DESC LIMIT ?"
        params.append(int(limit))
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [self._row_to_dict(r) for r in rows]

    # Alias that reads naturally in list contexts.
    list_incidents = list

    def update(self, incident_id: int, status: str | None = None,
               detail: str | None = None, actions: list | None = None,
               fault: str | None = None, source: str | None = None) -> dict:
        current = self.get(incident_id)
        if current is None:
            raise KeyError(f"incident {incident_id} not found")
        if status is not None:
            if status not in LIFECYCLE:
                raise ValueError(f"status must be one of {LIFECYCLE}, got {status!r}")
            cur_idx = LIFECYCLE.index(current["status"])
            new_idx = LIFECYCLE.index(status)
            if new_idx not in (cur_idx, cur_idx + 1):
                raise ValueError(
                    f"invalid transition {current['status']} -> {status}; "
                    f"lifecycle is {' -> '.join(LIFECYCLE)}")
        fields, params = ["updated_ts = ?"], [_now()]
        for column, value in (("status", status), ("detail", detail),
                              ("fault", fault), ("source", source)):
            if value is not None:
                fields.append(f"{column} = ?")
                params.append(value)
        if actions is not None:
            fields.append("actions = ?")
            params.append(json.dumps(actions, ensure_ascii=False))
        params.append(incident_id)
        with self._lock, self._connect() as conn:
            conn.execute(f"UPDATE incidents SET {', '.join(fields)} WHERE id = ?",
                         params)
        return self.get(incident_id)

    def counts_by_status(self) -> dict:
        counts = {status: 0 for status in LIFECYCLE}
        with self._connect() as conn:
            for row in conn.execute(
                    "SELECT status, COUNT(*) AS n FROM incidents GROUP BY status"):
                if row["status"] in counts:
                    counts[row["status"]] = row["n"]
        counts["total"] = sum(counts[s] for s in LIFECYCLE)
        counts["open"] = counts["total"] - counts["closed"]
        return counts
