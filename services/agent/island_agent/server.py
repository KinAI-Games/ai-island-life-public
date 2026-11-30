# -*- coding: utf-8 -*-

"""ASGI app for the stateless generation service."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from pydantic import ValidationError

from .api_ws import _extract_client_key, router as ws_router
from .core.memory import MemoryEvent, MemoryTree
from .core.schemas import TurnRequest
from .core.settings import Settings
from .core.turns import TurnService


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.memory.start()
        yield
        await app.state.memory.stop()

    app = FastAPI(title="island-agent", version="0.1.0", lifespan=lifespan)
    app.state.settings = settings
    app.state.turns = TurnService(settings)
    app.state.memory = MemoryTree(settings)
    app.include_router(ws_router)

    @app.get("/health")
    async def health(request: Request) -> dict:
        client_key = _extract_client_key(request.headers, request.client.host if request.client else None)
        meta = app.state.turns.build_runtime_metadata(client_key=client_key)
        has_api = bool(meta["channels"]["api"])
        has_local = bool(meta["channels"]["local"])
        active_model = "offline-script"
        if not settings.offline:
            if meta["active_channel"] == "fallback_api" and has_api:
                active_model = meta["api_model"] or settings.model
            elif settings.default_channel == "local" and has_local:
                active_model = meta["local_model"] or settings.model
            elif has_api:
                active_model = meta["api_model"] or settings.model
            elif has_local:
                active_model = meta["local_model"] or settings.model
        probe = app.state.turns.get_cached_llm_status(client_key=client_key)
        return {
            "status": "ok",
            "offline": settings.offline,
            "model": active_model,
            "node_label": meta["node_label"],
            "default_channel": meta["default_channel"],
            "active_channel": meta["active_channel"],
            "fallback_active": meta["fallback_active"],
            "channels": meta["channels"],
            "local_model": meta["local_model"],
            "local2_model": meta["local2_model"],
            "local2_node_label": meta["local2_node_label"],
            "local_sponsor": meta["local_sponsor"],
            "local2_sponsor": meta["local2_sponsor"],
            "api_model": meta["api_model"],
            "intent_dedicated": meta["intent_dedicated"],
            "intent_channel": meta["intent_channel"],
            "intent_model": meta["intent_model"],
            "llm_ok": probe["ok"],
            "llm_status": probe["status"],
            "llm_reason": probe["reason"],
            "api_quota": meta["api_quota"],
            "world_owner": "godot",
        }

    @app.get("/health/llm")
    async def health_llm(request: Request, force: bool = False) -> dict:
        client_key = _extract_client_key(request.headers, request.client.host if request.client else None)
        return await app.state.turns.probe_llm(force=force, client_key=client_key)

    @app.post("/agent/memory")
    async def write_memory(body: dict) -> dict:
        """Godot reports a remembered event. Derived index only, never world."""
        try:
            event = MemoryEvent.model_validate(body)
        except ValidationError as exc:
            from fastapi import HTTPException

            raise HTTPException(status_code=422, detail=str(exc)) from exc
        if event.run_epoch == "":
            return {"ok": False, "reason": "missing_run_epoch"}
        app.state.memory.enqueue(event)
        return {"ok": True, "queued": True}

    @app.post("/agent/memory/recall")
    async def recall_memory(body: dict) -> dict:
        world_id = str(body.get("world_id", ""))
        npc_id = str(body.get("npc_id", ""))
        terms = [str(t) for t in body.get("terms", []) if str(t)]
        rows = app.state.memory.recall(world_id, npc_id, terms, limit=int(body.get("limit", 3)))
        return {"ok": True, "rows": rows}

    return app
