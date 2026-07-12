from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from config import DB_PATH, FACES_DIR


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class FaceDatabase:
    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS people (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    external_id TEXT UNIQUE,
                    notes TEXT,
                    image_path TEXT NOT NULL,
                    descriptor BLOB NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_type TEXT NOT NULL,
                    person_id INTEGER,
                    person_name TEXT,
                    confidence REAL,
                    source TEXT,
                    details TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_events_created_at
                ON events(created_at DESC);
                """
            )

    def add_person(
        self,
        name: str,
        image_bgr: np.ndarray,
        descriptor: np.ndarray,
        external_id: Optional[str] = None,
        notes: str = "",
    ) -> int:
        safe_name = "".join(ch for ch in name if ch.isalnum() or ch in ("-", "_", " ")).strip()
        safe_name = safe_name.replace(" ", "_") or "person"
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        image_path = FACES_DIR / f"{safe_name}_{stamp}.jpg"
        if not cv2.imwrite(str(image_path), image_bgr):
            raise RuntimeError("Could not save enrollment image.")

        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO people(name, external_id, notes, image_path, descriptor, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    name.strip(),
                    external_id.strip() if external_id else None,
                    notes.strip(),
                    str(image_path),
                    np.asarray(descriptor, dtype=np.float32).tobytes(),
                    utc_now(),
                ),
            )
            person_id = int(cursor.lastrowid)

        self.log_event(
            "ENROLLMENT",
            person_id=person_id,
            person_name=name,
            confidence=1.0,
            source="enrollment",
            details={"external_id": external_id or ""},
        )
        return person_id

    def list_people(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM people ORDER BY created_at DESC").fetchall()
        return [dict(row) for row in rows]

    def get_embeddings(self) -> List[Dict[str, Any]]:
        people = self.list_people()
        for person in people:
            person["descriptor"] = np.frombuffer(person["descriptor"], dtype=np.float32)
        return people

    def delete_person(self, person_id: int) -> bool:
        with self._connect() as conn:
            row = conn.execute("SELECT image_path FROM people WHERE id = ?", (person_id,)).fetchone()
            if row is None:
                return False
            conn.execute("DELETE FROM people WHERE id = ?", (person_id,))
        try:
            Path(row["image_path"]).unlink(missing_ok=True)
        except OSError:
            pass
        return True

    def log_event(
        self,
        event_type: str,
        person_id: Optional[int] = None,
        person_name: Optional[str] = None,
        confidence: Optional[float] = None,
        source: str = "",
        details: Optional[Dict[str, Any]] = None,
    ) -> int:
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO events(
                    event_type, person_id, person_name, confidence, source, details, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event_type,
                    person_id,
                    person_name,
                    confidence,
                    source,
                    json.dumps(details or {}),
                    utc_now(),
                ),
            )
            return int(cursor.lastrowid)

    def list_events(self, limit: int = 200) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM events ORDER BY created_at DESC LIMIT ?", (int(limit),)
            ).fetchall()
        data = []
        for row in rows:
            item = dict(row)
            try:
                item["details"] = json.loads(item["details"] or "{}")
            except json.JSONDecodeError:
                pass
            data.append(item)
        return data

    def stats(self) -> Dict[str, Any]:
        with self._connect() as conn:
            people = conn.execute("SELECT COUNT(*) AS c FROM people").fetchone()["c"]
            events = conn.execute("SELECT COUNT(*) AS c FROM events").fetchone()["c"]
            recognitions = conn.execute(
                "SELECT COUNT(*) AS c FROM events WHERE event_type = 'RECOGNITION'"
            ).fetchone()["c"]
            alerts = conn.execute(
                "SELECT COUNT(*) AS c FROM events WHERE event_type LIKE '%ALERT%'"
            ).fetchone()["c"]
        return {
            "people": int(people),
            "events": int(events),
            "recognitions": int(recognitions),
            "alerts": int(alerts),
        }
