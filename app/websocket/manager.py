"""WebSocket manager broadcasting typed Copilot events to connected clients."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import WebSocket

from app.events import CopilotEvent

logger = logging.getLogger(__name__)


class WebSocketManager:
    """Tracks active WebSocket clients and broadcasts JSON events safely."""

    def __init__(self) -> None:
        self._connections: set[WebSocket] = set()

    @property
    def client_count(self) -> int:
        return len(self._connections)

    async def connect(self, websocket: WebSocket) -> None:
        await websocket.accept()
        self._connections.add(websocket)
        logger.debug("WebSocket client connected (total=%d)", len(self._connections))

    def disconnect(self, websocket: WebSocket) -> None:
        self._connections.discard(websocket)
        logger.debug("WebSocket client disconnected (total=%d)", len(self._connections))

    async def broadcast(self, event: CopilotEvent | dict[str, Any]) -> None:
        payload = event.to_dict() if isinstance(event, CopilotEvent) else event
        stale: list[WebSocket] = []
        for ws in list(self._connections):
            try:
                await ws.send_json(payload)
            except Exception:
                stale.append(ws)
        for ws in stale:
            self.disconnect(ws)
