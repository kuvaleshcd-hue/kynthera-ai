"""Typed event models shared across the pipeline, WebSocket server, and UI."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any


EVENT_TYPES = (
    "transcript.partial",
    "transcript.final",
    "answer.chunk",
    "answer.generated",
    "speech.started",
    "avatar.frame",
    "speech.finished",
    "session.status",
    "session.error",
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class CopilotEvent:
    """Event payload broadcast over WebSocket and emitted to the desktop UI."""

    type: str
    payload: dict[str, Any] = field(default_factory=dict)
    session_id: str | None = None
    turn_id: str | None = None
    timestamp: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
