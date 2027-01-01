"""Per-learner progress tracking store for Problem Statement #42.

Thread-safe in-memory store matching the document schema planned for MongoDB
(`progress_events` collection keyed by `user_id`).
"""

from __future__ import annotations

import threading
import uuid
from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field


class ProgressEventCreate(BaseModel):
    module: Literal["mod1", "mod2", "mod3", "mod4"]
    topic: str = Field(..., min_length=1, max_length=200)
    activity: str = Field(default="practice", min_length=1, max_length=100)
    score: float | None = Field(default=None, ge=0.0, le=1.0)
    completed: bool = True


class ProgressEvent(ProgressEventCreate):
    event_id: str
    user_id: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class LearnerProgressSummary(BaseModel):
    user_id: str
    total_events: int
    completed_events: int
    modules_practiced: list[str]
    topics_mastered: list[str]
    average_score: float | None
    events: list[ProgressEvent]


class InMemoryProgressStore:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._events_by_user: dict[str, list[ProgressEvent]] = {}

    def record(self, user_id: str, payload: ProgressEventCreate) -> ProgressEvent:
        event = ProgressEvent(
            event_id=f"prg-{uuid.uuid4().hex[:10]}",
            user_id=user_id,
            **payload.model_dump(),
        )
        with self._lock:
            self._events_by_user.setdefault(user_id, []).append(event)
        return event

    def get_summary(self, user_id: str) -> LearnerProgressSummary:
        with self._lock:
            events = list(self._events_by_user.get(user_id, []))

        completed = [e for e in events if e.completed]
        scored = [e.score for e in events if e.score is not None]
        modules = sorted({e.module for e in events})
        topics = sorted({e.topic for e in completed if (e.score is None or e.score >= 0.7)})
        avg_score = round(sum(scored) / len(scored), 4) if scored else None

        return LearnerProgressSummary(
            user_id=user_id,
            total_events=len(events),
            completed_events=len(completed),
            modules_practiced=modules,
            topics_mastered=topics,
            average_score=avg_score,
            events=events,
        )

    def clear(self) -> None:
        with self._lock:
            self._events_by_user.clear()
