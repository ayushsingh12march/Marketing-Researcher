"""SQLite-backed storage for run context and feedback lessons."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

from app.schemas import FeedbackRequest


@dataclass
class RunContext:
    request_id: str
    user_id: Optional[str]
    tone: str
    objective: str
    platforms: List[str]


class FeedbackStore:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)

    def initialize(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS run_context (
                    request_id TEXT PRIMARY KEY,
                    user_id TEXT,
                    tone TEXT NOT NULL,
                    objective TEXT NOT NULL,
                    platforms TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    request_id TEXT NOT NULL,
                    user_id TEXT,
                    overall_rating INTEGER NOT NULL,
                    tone_alignment INTEGER NOT NULL,
                    platform_fit INTEGER NOT NULL,
                    corrections TEXT,
                    lesson TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (request_id) REFERENCES run_context(request_id)
                )
                """
            )

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def save_run_context(
        self,
        request_id: str,
        user_id: Optional[str],
        tone: str,
        objective: str,
        platforms: List[str],
    ) -> None:
        created_at = datetime.now(tz=timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO run_context
                (request_id, user_id, tone, objective, platforms, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (request_id, user_id, tone, objective, ",".join(platforms), created_at),
            )

    def get_run_context(self, request_id: str) -> Optional[RunContext]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT request_id, user_id, tone, objective, platforms FROM run_context WHERE request_id = ?",
                (request_id,),
            ).fetchone()

        if row is None:
            return None

        return RunContext(
            request_id=row["request_id"],
            user_id=row["user_id"],
            tone=row["tone"],
            objective=row["objective"],
            platforms=[segment for segment in row["platforms"].split(",") if segment],
        )

    def save_feedback(self, payload: FeedbackRequest) -> tuple[bool, Optional[str]]:
        context = self.get_run_context(payload.request_id)
        if context is None:
            return False, None

        lesson = self._extract_lesson(payload)
        created_at = datetime.now(tz=timezone.utc).isoformat()

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO feedback
                (request_id, user_id, overall_rating, tone_alignment, platform_fit, corrections, lesson, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    payload.request_id,
                    payload.user_id or context.user_id,
                    payload.ratings.overall,
                    payload.ratings.tone_alignment,
                    payload.ratings.platform_fit,
                    payload.corrections,
                    lesson,
                    created_at,
                ),
            )

        return True, lesson

    def relevant_lessons(
        self,
        tone: str,
        objective: str,
        platforms: List[str],
        limit: int = 3,
    ) -> List[str]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT f.lesson, rc.platforms, f.created_at
                FROM feedback f
                JOIN run_context rc ON f.request_id = rc.request_id
                WHERE rc.tone = ? AND rc.objective = ? AND f.lesson IS NOT NULL
                ORDER BY f.created_at DESC
                LIMIT 50
                """,
                (tone, objective),
            ).fetchall()

        selected: List[str] = []
        target = set(platforms)
        for row in rows:
            lesson = row["lesson"]
            row_platforms = {segment for segment in row["platforms"].split(",") if segment}
            if target.intersection(row_platforms) and lesson and lesson not in selected:
                selected.append(lesson)
            if len(selected) >= limit:
                break

        return selected

    def _extract_lesson(self, payload: FeedbackRequest) -> Optional[str]:
        if payload.corrections and payload.corrections.strip():
            sentence = payload.corrections.strip().split(".")[0].strip()
            return sentence[:180]

        if payload.ratings.tone_alignment <= 2:
            return "Match wording more closely with the requested tone style."
        if payload.ratings.platform_fit <= 2:
            return "Respect platform-specific length and formatting preferences more strictly."
        if payload.ratings.overall <= 2:
            return "Strengthen benefit clarity and CTA specificity in final copy."
        return None
