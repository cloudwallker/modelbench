"""Local SQLite snapshots and immutable, insert-once sample results."""
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import math
import sqlite3
import uuid

from .datasets import MAX_SAMPLES, canonical_json, dataset_digest, strict_json_loads
from .models import Sample

STATUSES = frozenset({"pending", "running", "completed", "interrupted", "failed"})


class Store:
    """Each operation owns a connection and transaction, safe across threads."""

    schema_version = 1

    def __init__(self, path: Path):
        if str(path) == ":memory:":
            raise ValueError("Store requires a persistent SQLite file")
        self.path = Path(path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection(write=True) as conn:
            version = conn.execute("PRAGMA user_version").fetchone()[0]
            if version not in (0, self.schema_version):
                raise ValueError("Unsupported database schema version")
            if version == 0:
                existing = conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
                ).fetchall()
                if existing:
                    raise ValueError("Refusing to initialize an unrelated database")
                conn.execute("""CREATE TABLE runs (
                    id TEXT PRIMARY KEY,
                    config_json TEXT NOT NULL,
                    dataset_sha256 TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )""")
                conn.execute("""CREATE TABLE samples (
                    run_id TEXT NOT NULL REFERENCES runs(id),
                    sample_id TEXT NOT NULL,
                    position INTEGER NOT NULL,
                    sample_json TEXT NOT NULL,
                    PRIMARY KEY (run_id, sample_id),
                    UNIQUE (run_id, position)
                )""")
                conn.execute("""CREATE TABLE results (
                    run_id TEXT NOT NULL,
                    sample_id TEXT NOT NULL,
                    result_json TEXT NOT NULL,
                    PRIMARY KEY (run_id, sample_id),
                    FOREIGN KEY (run_id, sample_id) REFERENCES samples(run_id, sample_id)
                )""")
                conn.execute(f"PRAGMA user_version = {self.schema_version}")
            # Additive compatibility change: existing v1 run/result snapshots survive.
            conn.execute("""CREATE TABLE IF NOT EXISTS attempts (
                id INTEGER PRIMARY KEY,
                run_id TEXT NOT NULL REFERENCES runs(id),
                start_utc TEXT NOT NULL,
                elapsed_s REAL CHECK (elapsed_s IS NULL OR elapsed_s >= 0),
                status TEXT NOT NULL CHECK (status IN ('running', 'completed', 'interrupted', 'failed')),
                initial_pending INTEGER NOT NULL CHECK (initial_pending >= 0)
            )""")
            conn.execute("""CREATE TABLE IF NOT EXISTS observations (
                attempt_id INTEGER NOT NULL REFERENCES attempts(id),
                phase TEXT NOT NULL CHECK (phase IN ('before', 'after')),
                payload_json TEXT NOT NULL,
                PRIMARY KEY (attempt_id, phase)
            )""")

    @contextmanager
    def _connection(self, write=False):
        conn = sqlite3.connect(str(self.path), timeout=30, isolation_level=None)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield conn
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        finally:
            conn.close()

    @staticmethod
    def _require_run(conn, run_id):
        row = conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
        if row is None:
            raise KeyError(run_id)
        return row

    @staticmethod
    def _run_record(conn, row):
        samples = conn.execute(
            "SELECT sample_json FROM samples WHERE run_id = ? ORDER BY position", (row["id"],)
        ).fetchall()
        attempts = conn.execute("""SELECT id, start_utc AS started_at, elapsed_s, status, initial_pending
            FROM attempts WHERE run_id = ? ORDER BY id""", (row["id"],)).fetchall()
        observations = conn.execute("""SELECT o.attempt_id, o.phase, o.payload_json FROM observations o
            JOIN attempts a ON a.id=o.attempt_id WHERE a.run_id=? ORDER BY o.attempt_id,o.phase""",
            (row['id'],)).fetchall()
        return {"id": row["id"], "config": strict_json_loads(row["config_json"]),
                "dataset_sha256": row["dataset_sha256"], "status": row["status"],
                "created_at": row["created_at"],
                "samples": [strict_json_loads(sample[0]) for sample in samples],
                "attempts": [dict(attempt) for attempt in attempts],
                "observations": [{'attempt_id': o['attempt_id'], 'phase': o['phase'],
                                  'snapshot': strict_json_loads(o['payload_json'])} for o in observations]}

    def save_observation(self, attempt_id, phase, snapshot):
        if phase not in {'before', 'after'} or not isinstance(snapshot, dict):
            raise ValueError('Invalid observation')
        with self._connection(write=True) as conn:
            conn.execute('INSERT INTO observations VALUES (?, ?, ?)',
                         (attempt_id, phase, canonical_json(snapshot)))

    def create_run(self, config_dict: dict, digest: str, sample_dicts: list[dict]) -> str:
        if not isinstance(config_dict, dict):
            raise ValueError("Run configuration must be an object")
        if not isinstance(sample_dicts, list) or not 1 <= len(sample_dicts) <= MAX_SAMPLES:
            raise ValueError("Run requires 1..10000 samples")
        config_json = canonical_json(config_dict)
        try:
            samples = [Sample.from_dict(value) for value in sample_dicts]
            sample_json = [canonical_json(sample.to_dict()) for sample in samples]
        except (TypeError, ValueError, RecursionError):
            raise ValueError("Invalid run samples") from None
        if len({sample.id for sample in samples}) != len(samples):
            raise ValueError("Duplicate sample id")
        if digest != dataset_digest(samples):
            raise ValueError("Dataset digest does not match the frozen samples")
        run_id = uuid.uuid4().hex
        created_at = datetime.now(timezone.utc).isoformat()
        with self._connection(write=True) as conn:
            conn.execute("INSERT INTO runs VALUES (?, ?, ?, ?, ?)",
                         (run_id, config_json, digest, "pending", created_at))
            conn.executemany("INSERT INTO samples VALUES (?, ?, ?, ?)",
                             [(run_id, sample.id, position, payload)
                              for position, (sample, payload) in enumerate(zip(samples, sample_json))])
        return run_id

    def get_run(self, run_id: str) -> dict:
        with self._connection() as conn:
            return self._run_record(conn, self._require_run(conn, run_id))

    def save_result(self, run_id: str, sample_id: str, result_dict: dict) -> bool:
        if not isinstance(result_dict, dict) or result_dict.get("sample_id", sample_id) != sample_id:
            raise ValueError("Result sample id mismatch")
        payload = canonical_json({**result_dict, "sample_id": sample_id})
        with self._connection(write=True) as conn:
            self._require_run(conn, run_id)
            if conn.execute("SELECT 1 FROM samples WHERE run_id = ? AND sample_id = ?",
                            (run_id, sample_id)).fetchone() is None:
                raise ValueError("Sample does not belong to this run")
            inserted = conn.execute("""INSERT INTO results VALUES (?, ?, ?)
                ON CONFLICT (run_id, sample_id) DO NOTHING""", (run_id, sample_id, payload))
            return inserted.rowcount == 1

    def results(self, run_id: str) -> list[dict]:
        with self._connection() as conn:
            self._require_run(conn, run_id)
            rows = conn.execute("""SELECT results.result_json FROM results
                JOIN samples ON results.run_id = samples.run_id AND results.sample_id = samples.sample_id
                WHERE results.run_id = ? ORDER BY samples.position""", (run_id,)).fetchall()
            return [strict_json_loads(row[0]) for row in rows]

    def set_status(self, run_id: str, status: str):
        if status not in STATUSES:
            raise ValueError("Invalid run status")
        with self._connection(write=True) as conn:
            self._require_run(conn, run_id)
            conn.execute("UPDATE runs SET status = ? WHERE id = ?", (status, run_id))

    def start_attempt(self, run_id: str, initial_pending: int) -> int:
        """Record an execution start without inventing a duration after a crash."""
        if type(initial_pending) is not int or not 0 <= initial_pending <= MAX_SAMPLES:
            raise ValueError("Initial pending count must be an integer between 0 and 10000")
        started_at = datetime.now(timezone.utc).isoformat()
        with self._connection(write=True) as conn:
            self._require_run(conn, run_id)
            cursor = conn.execute("""INSERT INTO attempts
                (run_id, start_utc, elapsed_s, status, initial_pending)
                VALUES (?, ?, NULL, 'running', ?)""", (run_id, started_at, initial_pending))
            return cursor.lastrowid

    def finish_attempt(self, attempt_id: int, elapsed_s: float, status: str):
        """Freeze a monotonic-clock duration once; interrupted attempts stay distinct."""
        if type(elapsed_s) not in (int, float):
            raise ValueError("Elapsed time must be a finite nonnegative number")
        try:
            elapsed = float(elapsed_s)
        except (ValueError, OverflowError):
            raise ValueError("Elapsed time must be a finite nonnegative number") from None
        if not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError("Elapsed time must be a finite nonnegative number")
        if not isinstance(status, str) or status not in {"completed", "interrupted", "failed"}:
            raise ValueError("Attempt requires a terminal status")
        with self._connection(write=True) as conn:
            row = conn.execute("SELECT status, elapsed_s FROM attempts WHERE id = ?", (attempt_id,)).fetchone()
            if row is None:
                raise KeyError(attempt_id)
            if row["status"] != "running" or row["elapsed_s"] is not None:
                raise ValueError("Attempt timing is already finalized")
            conn.execute("UPDATE attempts SET elapsed_s = ?, status = ? WHERE id = ?",
                         (elapsed, status, attempt_id))

    def list_runs(self, limit: int = 50, status: str | None = None, *,
                  compact: bool = False, pending_only: bool = False,
                  dataset_sha256: str | None = None) -> list[dict]:
        if type(limit) is not int or not 1 <= limit <= 2**63 - 1:
            raise ValueError("Limit must be a positive signed 64-bit integer")
        if status is not None and status not in STATUSES:
            raise ValueError("Unknown run status")
        # Avoid loading prompts, observations and configuration for a progress check.
        sql = """SELECT id, created_at, status, dataset_sha256,
            (SELECT COUNT(*) FROM samples WHERE run_id = runs.id) AS sample_count,
            (SELECT COUNT(*) FROM results WHERE run_id = runs.id) AS result_count
            FROM runs""" if compact else "SELECT * FROM runs"
        params, filters = [], []
        if status is not None:
            filters.append("status = ?")
            params.append(status)
        if dataset_sha256 is not None:
            if (not isinstance(dataset_sha256, str) or len(dataset_sha256) != 64
                    or any(c not in "0123456789abcdefABCDEF" for c in dataset_sha256)):
                raise ValueError("Dataset SHA-256 must contain exactly 64 hexadecimal digits")
            filters.append("dataset_sha256 = ?")
            params.append(dataset_sha256.lower())
        if pending_only:
            # Use the same unit of progress as resume, even when a crash left
            # the run status behind the last committed sample.
            filters.append("""EXISTS (
                SELECT 1 FROM samples s WHERE s.run_id = runs.id AND NOT EXISTS (
                    SELECT 1 FROM results r
                    WHERE r.run_id = s.run_id AND r.sample_id = s.sample_id
                )
            )""")
        if filters:
            sql += " WHERE " + " AND ".join(filters)
        with self._connection() as conn:
            rows = conn.execute(sql + " ORDER BY created_at DESC, id DESC LIMIT ?", (*params, limit)).fetchall()
            if compact:
                return [dict(row, pending=row["sample_count"] - row["result_count"]) for row in rows]
            return [self._run_record(conn, row) for row in rows]

    def close(self):
        """No persistent connection is retained between operations."""
