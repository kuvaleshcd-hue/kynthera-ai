"""FastAPI backend + WebSocket event server for Avatar Copilot."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app import __version__
from app.audio.capture import list_input_devices
from app.config import Settings
from app.events import CopilotEvent
from app.pipeline import CopilotPipeline
from app.websocket.manager import WebSocketManager


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    speak: bool | None = None


class SessionRequest(BaseModel):
    mode: str = "practice"
    consent_acknowledged: bool = False


class ListenRequest(BaseModel):
    device: str | int | None = None
    consent_acknowledged: bool | None = None


def create_app(
    settings: Settings | None = None,
    pipeline: CopilotPipeline | None = None,
) -> FastAPI:
    cfg = settings or Settings.from_env()
    ws_manager = WebSocketManager()
    pipe = pipeline or CopilotPipeline(cfg)

    async def _forward_event(event: CopilotEvent) -> None:
        await ws_manager.broadcast(event)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        pipe.bind_loop(asyncio.get_running_loop())
        pipe.add_listener(_forward_event)
        try:
            yield
        finally:
            pipe.stop_listening()
            await pipe.interrupt()
            pipe.remove_listener(_forward_event)

    app = FastAPI(
        title="Avatar Copilot API",
        version=__version__,
        description="Local-first real-time AI digital human interview practice backend.",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://127.0.0.1", "http://localhost"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.pipeline = pipe
    app.state.ws_manager = ws_manager

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "clients": ws_manager.client_count,
            "pipeline": pipe.get_status(),
        }

    @app.get("/status")
    async def status() -> dict[str, Any]:
        return pipe.get_status()

    @app.get("/devices")
    async def devices() -> dict[str, Any]:
        return {
            "devices": [
                {
                    "index": d.index,
                    "name": d.name,
                    "max_input_channels": d.max_input_channels,
                    "default_samplerate": d.default_samplerate,
                    "is_loopback_hint": d.is_loopback_hint,
                }
                for d in list_input_devices()
            ]
        }

    @app.post("/sessions")
    async def create_session(req: SessionRequest) -> dict[str, Any]:
        session_id = pipe.start_new_session(
            mode=req.mode,
            consent_acknowledged=req.consent_acknowledged,
        )
        return {"session_id": session_id, "status": pipe.get_status()}

    @app.get("/sessions")
    async def list_sessions(limit: int = 50) -> dict[str, Any]:
        return {"sessions": pipe.history.list_sessions(limit=limit)}

    @app.post("/listen/start")
    async def start_listening(req: ListenRequest) -> dict[str, Any]:
        if req.consent_acknowledged is not None:
            pipe.consent_acknowledged = req.consent_acknowledged
        try:
            pipe.start_listening(device=req.device)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        return {"status": pipe.get_status()}

    @app.post("/listen/stop")
    async def stop_listening() -> dict[str, Any]:
        pipe.stop_listening()
        return {"status": pipe.get_status()}

    @app.post("/ask")
    async def ask(req: AskRequest) -> dict[str, Any]:
        try:
            result = await pipe.ask(req.question, speak=req.speak)
            return result
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/interrupt")
    async def interrupt() -> dict[str, Any]:
        await pipe.interrupt()
        return {"ok": True}

    @app.post("/tts/pause")
    async def tts_pause() -> dict[str, Any]:
        pipe.tts.pause()
        return {"ok": True, "paused": True}

    @app.post("/tts/resume")
    async def tts_resume() -> dict[str, Any]:
        pipe.tts.resume()
        return {"ok": True, "paused": False}

    @app.get("/knowledge")
    async def list_knowledge() -> dict[str, Any]:
        return {
            "backend": pipe.rag.backend_name,
            "chunk_count": pipe.rag.chunk_count,
            "documents": pipe.rag.list_documents(),
        }

    @app.post("/knowledge/upload")
    async def upload_knowledge(
        file: UploadFile = File(...),
        category: str = Form("projects"),
    ) -> dict[str, Any]:
        content = await file.read()
        try:
            saved = pipe.rag.add_document(file.filename or "note.txt", content, category=category)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "saved": saved.name,
            "category": category,
            "chunk_count": pipe.rag.chunk_count,
            "documents": pipe.rag.list_documents(),
        }

    @app.post("/knowledge/reindex")
    async def reindex_knowledge() -> dict[str, Any]:
        count = pipe.rag.rebuild_index()
        return {"chunk_count": count, "backend": pipe.rag.backend_name}

    @app.get("/history")
    async def get_history(limit: int = 100, search: str = "", session_id: str | None = None) -> dict[str, Any]:
        return {"turns": pipe.history.list_turns(limit=limit, search=search, session_id=session_id)}

    @app.delete("/history/{turn_id}")
    async def delete_turn(turn_id: str) -> dict[str, Any]:
        deleted = pipe.history.delete_turn(turn_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="History entry not found.")
        return {"deleted": True, "id": turn_id}

    @app.delete("/history")
    async def clear_history() -> dict[str, Any]:
        removed = pipe.history.clear_all()
        return {"cleared": removed}

    @app.websocket("/ws")
    async def websocket_endpoint(websocket: WebSocket) -> None:
        await ws_manager.connect(websocket)
        await websocket.send_json(
            CopilotEvent(type="session.status", payload=pipe.get_status(), session_id=pipe.session_id).to_dict()
        )
        try:
            while True:
                data = await websocket.receive_json()
                action = str(data.get("action", "")).lower()
                if action == "ask":
                    question = str(data.get("question", "")).strip()
                    if question:
                        asyncio.create_task(pipe.ask(question, speak=data.get("speak")))
                elif action == "interrupt":
                    await pipe.interrupt()
                elif action == "pause":
                    pipe.tts.pause()
                elif action == "resume":
                    pipe.tts.resume()
        except WebSocketDisconnect:
            ws_manager.disconnect(websocket)
        except Exception:
            ws_manager.disconnect(websocket)

    return app
