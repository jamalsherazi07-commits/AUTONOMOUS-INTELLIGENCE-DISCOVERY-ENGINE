"""Typed in-process event bus for closed-loop discovery telemetry."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, Callable

from pydantic import BaseModel, Field


class AetherEvent(BaseModel):
    topic: str
    stage: str
    payload: dict[str, Any] = Field(default_factory=dict)
    timestamp_utc: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


Subscriber = Callable[[AetherEvent], None]


class EventBus:
    """Lightweight deterministic pub/sub event bus with audit history."""

    def __init__(self) -> None:
        self._subscribers: dict[str, list[Subscriber]] = defaultdict(list)
        self._history: list[AetherEvent] = []

    def subscribe(self, topic: str, handler: Subscriber) -> None:
        self._subscribers[topic].append(handler)

    def publish(self, topic: str, stage: str, payload: dict[str, Any] | None = None) -> AetherEvent:
        event = AetherEvent(topic=topic, stage=stage, payload=payload or {})
        self._history.append(event)
        for handler in self._subscribers.get(topic, []):
            handler(event)
        for handler in self._subscribers.get("*", []):
            handler(event)
        return event

    @property
    def history(self) -> list[AetherEvent]:
        return list(self._history)

    def clear(self) -> None:
        self._history.clear()
