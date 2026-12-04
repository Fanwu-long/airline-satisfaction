"""Local SQLite state with transactional review and application-append-only history.

The database contains private imported text and reviewer notes. Keep it in an
ignored local directory (for example artifacts/reviewflow/), not a published
artifact. Its owner can edit SQLite: this is not a tamper-proof audit system.
No raw records or notes are written to a logger.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from .engine import Policy, _identifier, _integer, _labels, _number, _string, plan_batch

STATUSES = ("auto_routed", "review_queued", "pending", "reviewed", "unable")


class NotFoundError(LookupError):
    """The requested batch or item does not exist."""


class ConflictError(RuntimeError):
    """A revision is stale or a transition is no longer available."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _json(value: object) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("metadata must be finite JSON-compatible data") from exc


def _revision(value: object) -> int:
    return _integer(value, "expected_revision")


class SQLiteStore:
    """Connection-per-operation store, safe for multiple local API workers.

    Write transactions acquire the SQLite write lock before reading revisions.
    The conditional UPDATE is an additional optimistic-lock guard. State and
    events commit together, or both roll back. No event update/delete API exists.
    """

    def __init__(self, path: Path):
        self.path = Path(path).expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection(write=True) as connection:
            connection.execute(
                """CREATE TABLE IF NOT EXISTS batches (
                    id TEXT PRIMARY KEY, name TEXT NOT NULL, created_at TEXT NOT NULL,
                    labels_json TEXT NOT NULL, model_json TEXT NOT NULL, policy_json TEXT NOT NULL,
                    revision INTEGER NOT NULL CHECK(revision >= 0),
                    records_total INTEGER NOT NULL CHECK(records_total > 0),
                    review_capacity INTEGER NOT NULL CHECK(review_capacity >= 0)
                )"""
            )
            connection.execute(
                """CREATE TABLE IF NOT EXISTS items (
                    batch_id TEXT NOT NULL REFERENCES batches(id), id TEXT NOT NULL,
                    position INTEGER NOT NULL, text TEXT NOT NULL, body_json TEXT NOT NULL,
                    status TEXT NOT NULL CHECK(status IN
                        ('auto_routed','review_queued','pending','reviewed','unable')),
                    final_label TEXT, decision_source TEXT, review_rank INTEGER,
                    revision INTEGER NOT NULL CHECK(revision >= 0), reviewer TEXT,
                    notes TEXT, reviewed_at TEXT, PRIMARY KEY(batch_id,id)
                )"""
            )
            connection.execute(
                """CREATE TABLE IF NOT EXISTS events (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    batch_id TEXT NOT NULL REFERENCES batches(id), item_id TEXT,
                    event TEXT NOT NULL, actor TEXT NOT NULL, created_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                )"""
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS items_queue ON items(batch_id,status,review_rank)"
            )
            connection.execute("CREATE INDEX IF NOT EXISTS events_batch ON events(batch_id,seq)")

    @contextmanager
    def _connection(self, *, write: bool = False):
        connection = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        connection.row_factory = sqlite3.Row
        try:
            connection.execute("PRAGMA foreign_keys=ON")
            connection.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield connection
            connection.commit()
        except sqlite3.OperationalError as exc:
            connection.rollback()
            if "locked" in str(exc).lower() or "busy" in str(exc).lower():
                raise ConflictError("database is busy; reload and retry") from exc
            raise
        except BaseException:
            connection.rollback()
            raise
        finally:
            connection.close()

    @staticmethod
    def _batch(row: sqlite3.Row) -> dict:
        return {
            "id": row["id"],
            "name": row["name"],
            "created_at": row["created_at"],
            "labels": json.loads(row["labels_json"]),
            "model": json.loads(row["model_json"]),
            "policy": json.loads(row["policy_json"]),
            "revision": row["revision"],
            "records_total": row["records_total"],
            "review_capacity": row["review_capacity"],
        }

    @staticmethod
    def _item(row: sqlite3.Row) -> dict:
        item = json.loads(row["body_json"])
        for key in (
            "status",
            "final_label",
            "decision_source",
            "revision",
            "reviewer",
            "notes",
            "reviewed_at",
        ):
            item[key] = row[key]
        return item

    @staticmethod
    def _require_batch(connection: sqlite3.Connection, batch_id: str) -> sqlite3.Row:
        _string(batch_id, "batch id", maximum=200)
        row = connection.execute("SELECT * FROM batches WHERE id=?", (batch_id,)).fetchone()
        if row is None:
            raise NotFoundError("batch not found")
        return row

    @staticmethod
    def _require_item(connection: sqlite3.Connection, batch_id: str, item_id: str) -> sqlite3.Row:
        _string(batch_id, "batch id", maximum=200)
        _identifier(item_id)
        row = connection.execute(
            "SELECT * FROM items WHERE batch_id=? AND id=?", (batch_id, item_id)
        ).fetchone()
        if row is None:
            raise NotFoundError("item not found")
        return row

    def _append_event(
        self,
        connection: sqlite3.Connection,
        *,
        batch_id: str,
        item_id: str | None,
        event: str,
        actor: str,
        payload: dict,
    ) -> None:
        connection.execute(
            """INSERT INTO events(batch_id,item_id,event,actor,created_at,payload_json)
               VALUES(?,?,?,?,?,?)""",
            (batch_id, item_id, event, actor, _now(), _json(payload)),
        )

    def create_batch(
        self, name: str, labels: list[str], model: dict, policy: dict, planned: list[dict]
    ) -> dict:
        _string(name, "batch name", maximum=200)
        vocabulary = _labels(labels)
        if not isinstance(model, dict) or not isinstance(policy, dict):
            raise ValueError("model and policy must be objects")
        model_json = _json(model)
        try:
            routing_policy = Policy(**policy)
        except TypeError as exc:
            raise ValueError("invalid policy fields") from exc
        if routing_policy.review_capacity > 2**63 - 1:
            raise ValueError("review_capacity exceeds SQLite integer range")
        if not isinstance(planned, list) or not planned:
            raise ValueError("planned must be a nonempty list")
        if any(not isinstance(item, dict) for item in planned):
            raise ValueError("planned rows must be objects")
        # Re-plan before opening a write transaction: reject forged states, ranks,
        # labels, original predictions, audit decisions, and over-capacity queues.
        canonical = plan_batch(
            vocabulary,
            [
                {"id": row.get("id"), "text": row.get("text"), "scores": row.get("scores")}
                for row in planned
            ],
            routing_policy,
        )
        for supplied, expected in zip(planned, canonical, strict=True):
            if not set(expected).issubset(supplied):
                raise ValueError("planned row is missing routing fields")
            _integer(supplied["revision"], "item revision")
            if not isinstance(supplied["audit_selected"], bool):
                raise ValueError("audit_selected must be a boolean")
            if supplied["review_rank"] is not None:
                _integer(supplied["review_rank"], "review_rank", minimum=1)
            _number(supplied["confidence"], "confidence")
            _number(supplied["margin"], "margin")
            if any(supplied[key] != value for key, value in expected.items()):
                raise ValueError("planned row does not match the frozen routing policy")
        batch_id, created_at = uuid4().hex, _now()
        policy_json = _json(asdict(routing_policy))
        with self._connection(write=True) as connection:
            connection.execute(
                """INSERT INTO batches(id,name,created_at,labels_json,model_json,policy_json,
                   revision,records_total,review_capacity) VALUES(?,?,?,?,?,?,0,?,?)""",
                (
                    batch_id,
                    name,
                    created_at,
                    _json(vocabulary),
                    model_json,
                    policy_json,
                    len(canonical),
                    routing_policy.review_capacity,
                ),
            )
            connection.executemany(
                """INSERT INTO items(batch_id,id,position,text,body_json,status,final_label,
                   decision_source,review_rank,revision) VALUES(?,?,?,?,?,?,?,?,?,0)""",
                [
                    (
                        batch_id,
                        row["id"],
                        position,
                        row["text"],
                        _json(row),
                        row["status"],
                        row["final_label"],
                        row["decision_source"],
                        row["review_rank"],
                    )
                    for position, row in enumerate(canonical)
                ],
            )
            self._append_event(
                connection,
                batch_id=batch_id,
                item_id=None,
                event="batch_created",
                actor="system",
                payload={
                    "records_total": len(canonical),
                    "review_capacity": routing_policy.review_capacity,
                },
            )
            return self._batch(self._require_batch(connection, batch_id))

    def list_batches(self) -> list[dict]:
        with self._connection() as connection:
            return [
                self._batch(row)
                for row in connection.execute("SELECT * FROM batches ORDER BY created_at DESC,id")
            ]

    def get_batch(self, batch_id: str) -> dict:
        with self._connection() as connection:
            return self._batch(self._require_batch(connection, batch_id))

    def list_items(
        self,
        batch_id: str,
        *,
        status: str | None = None,
        query: str = "",
        limit: int = 200,
        offset: int = 0,
    ) -> dict:
        if status is not None and status not in STATUSES:
            raise ValueError("invalid item status")
        if not isinstance(query, str) or len(query) > 20000:
            raise ValueError("query must be a string of at most 20000 characters")
        _integer(limit, "limit", minimum=1)
        _integer(offset, "offset")
        if limit > 10000 or offset > 2**63 - 1:
            raise ValueError("pagination is outside supported bounds")
        conditions = "batch_id=?"
        parameters: list = [batch_id]
        if status is not None:
            conditions += " AND status=?"
            parameters.append(status)
        if query:
            conditions += " AND (instr(lower(id),lower(?))>0 OR instr(lower(text),lower(?))>0)"
            parameters.extend([query, query])
        with self._connection() as connection:
            self._require_batch(connection, batch_id)
            total = connection.execute(
                "SELECT count(*) FROM items WHERE " + conditions, parameters
            ).fetchone()[0]
            rows = connection.execute(
                "SELECT * FROM items WHERE " + conditions + " ORDER BY position LIMIT ? OFFSET ?",
                [*parameters, limit, offset],
            ).fetchall()
            return {"items": [self._item(row) for row in rows], "total": total}

    def get_item(self, batch_id: str, item_id: str) -> dict:
        with self._connection() as connection:
            return self._item(self._require_item(connection, batch_id, item_id))

    def review(
        self,
        batch_id: str,
        item_id: str,
        *,
        action: str,
        label: str | None,
        reviewer: str,
        notes: str = "",
        expected_revision: int,
    ) -> dict:
        if action not in ("approve", "correct", "unable"):
            raise ValueError("action must be approve, correct, or unable")
        _string(reviewer, "reviewer", maximum=200)
        if not isinstance(notes, str) or len(notes) > 20000:
            raise ValueError("notes must be a string of at most 20000 characters")
        expected_revision = _revision(expected_revision)
        if action != "correct" and label is not None:
            raise ValueError("label is only accepted for correct")
        with self._connection(write=True) as connection:
            batch = self._require_batch(connection, batch_id)
            row = self._require_item(connection, batch_id, item_id)
            if row["revision"] != expected_revision or row["status"] != "review_queued":
                raise ConflictError("item changed or is not queued; reload before reviewing")
            original = self._item(row)
            if action == "correct":
                if not isinstance(label, str) or label not in json.loads(batch["labels_json"]):
                    raise ValueError("correct requires a label from the batch vocabulary")
                final_label = label
            else:
                final_label = original["predicted_label"] if action == "approve" else None
            status = "unable" if action == "unable" else "reviewed"
            reviewed_at = _now()
            changed = connection.execute(
                """UPDATE items SET status=?,final_label=?,decision_source='human',
                   reviewer=?,notes=?,reviewed_at=?,revision=revision+1
                   WHERE batch_id=? AND id=? AND revision=? AND status='review_queued'""",
                (
                    status,
                    final_label,
                    reviewer,
                    notes,
                    reviewed_at,
                    batch_id,
                    item_id,
                    expected_revision,
                ),
            ).rowcount
            if changed != 1:
                raise ConflictError("item changed; reload before reviewing")
            self._append_event(
                connection,
                batch_id=batch_id,
                item_id=item_id,
                event=f"review_{action}",
                actor=reviewer,
                payload={
                    "action": action,
                    "final_label": final_label,
                    "predicted_label": original["predicted_label"],
                    "previous_revision": expected_revision,
                    "revision": expected_revision + 1,
                },
            )
            return self._item(self._require_item(connection, batch_id, item_id))

    def add_capacity(
        self, batch_id: str, *, additional: int, actor: str, expected_revision: int
    ) -> dict:
        _integer(additional, "additional", minimum=1)
        _string(actor, "actor", maximum=200)
        expected_revision = _revision(expected_revision)
        with self._connection(write=True) as connection:
            batch = self._require_batch(connection, batch_id)
            if batch["revision"] != expected_revision:
                raise ConflictError("batch capacity changed; reload before adding capacity")
            capacity = batch["review_capacity"] + additional
            if capacity > 2**63 - 1:
                raise ValueError("review_capacity exceeds SQLite integer range")
            pending = connection.execute(
                """SELECT id,revision FROM items WHERE batch_id=? AND status='pending'
                   ORDER BY review_rank LIMIT ?""",
                (batch_id, additional),
            ).fetchall()
            changed = connection.execute(
                """UPDATE batches SET review_capacity=?,revision=revision+1
                   WHERE id=? AND revision=?""",
                (capacity, batch_id, expected_revision),
            ).rowcount
            if changed != 1:
                raise ConflictError("batch capacity changed; reload before adding capacity")
            for row in pending:
                connection.execute(
                    """UPDATE items SET status='review_queued',revision=revision+1
                       WHERE batch_id=? AND id=? AND status='pending' AND revision=?""",
                    (batch_id, row["id"], row["revision"]),
                )
            self._append_event(
                connection,
                batch_id=batch_id,
                item_id=None,
                event="capacity_added",
                actor=actor,
                payload={
                    "additional": additional,
                    "review_capacity": capacity,
                    "promoted_item_ids": [row["id"] for row in pending],
                    "previous_revision": expected_revision,
                    "revision": expected_revision + 1,
                },
            )
            return self._batch(self._require_batch(connection, batch_id))

    def events(self, batch_id: str) -> list[dict]:
        with self._connection() as connection:
            self._require_batch(connection, batch_id)
            return [
                {
                    "id": row["seq"],
                    "seq": row["seq"],
                    "batch_id": row["batch_id"],
                    "item_id": row["item_id"],
                    "event": row["event"],
                    "actor": row["actor"],
                    "created_at": row["created_at"],
                    "payload": json.loads(row["payload_json"]),
                }
                for row in connection.execute(
                    "SELECT * FROM events WHERE batch_id=? ORDER BY seq", (batch_id,)
                )
            ]

    def export_rows(self, batch_id: str) -> list[dict]:
        """Raw local rows; original model fields stay separate from human decisions.

        HTTP CSV escaping/formula neutralisation belongs to the API layer.
        """
        with self._connection() as connection:
            batch = self._batch(self._require_batch(connection, batch_id))
            return [
                {
                    "batch_id": batch_id,
                    "batch_name": batch["name"],
                    "model": batch["model"],
                    "policy": batch["policy"],
                    **self._item(row),
                }
                for row in connection.execute(
                    "SELECT * FROM items WHERE batch_id=? ORDER BY position", (batch_id,)
                )
            ]

    def stats(self, batch_id: str) -> dict:
        with self._connection() as connection:
            batch = self._require_batch(connection, batch_id)
            counts = dict.fromkeys(STATUSES, 0)
            for row in connection.execute(
                "SELECT status,count(*) AS n FROM items WHERE batch_id=? GROUP BY status",
                (batch_id,),
            ):
                counts[row["status"]] = row["n"]
            reviewed = [
                self._item(row)
                for row in connection.execute(
                    "SELECT * FROM items WHERE batch_id=? AND status='reviewed'", (batch_id,)
                )
            ]
            corrected = sum(item["final_label"] != item["predicted_label"] for item in reviewed)
            return {
                "counts": counts,
                "records_total": batch["records_total"],
                "auto_count": counts["auto_routed"],
                "human_final_count": counts["reviewed"],
                "queued_count": counts["review_queued"],
                "pending_count": counts["pending"],
                "unable_count": counts["unable"],
                "completed_count": counts["auto_routed"] + counts["reviewed"],
                "model_human_agreement": (len(reviewed) - corrected) / len(reviewed)
                if reviewed
                else None,
                "reviewed_count": counts["reviewed"],
                "corrected_count": corrected,
                "review_capacity": batch["review_capacity"],
                "used_review_slots": counts["review_queued"]
                + counts["reviewed"]
                + counts["unable"],
            }
