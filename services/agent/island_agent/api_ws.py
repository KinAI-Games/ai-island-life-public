# -*- coding: utf-8 -*-

"""WebSocket + HTTP-fallback routes.

WS /agent/ws -- one long-lived connection carries submit/cancel/ping.
POST /agent/turn -- non-streaming fallback when WS is unavailable.
Both return candidates only; Godot owns the world.
"""

from __future__ import annotations

import asyncio
import json
from contextlib import suppress
from typing import Any

from fastapi import APIRouter, Request, WebSocket, WebSocketDisconnect
from pydantic import ValidationError

from .core.auth import PROTOCOL, authorize, check_token, reject
from .core.obs import log, log_event
from .core.schemas import IntentRequest, IntentResult, TurnRequest, TurnResult
from .core.session import Session

router = APIRouter()


def _services(request: Request):
    state = request.app.state
    return state.turns, state.settings


def _extract_client_key(headers: Any, client_host: str | None) -> str:
    """Resolve client identity for cloud API anti-abuse rate limiting."""
    if headers is not None:
        ms_uid = str(
            headers.get("x-modelscope-openid", "")
            or headers.get("x-modelscope-user-id", "")
            or ""
        ).strip()
        if ms_uid:
            return f"ms:{ms_uid}"
        xff = str(headers.get("x-forwarded-for", "") or "").strip()
        if xff:
            first = xff.split(",")[0].strip()
            if first:
                return first
        xri = str(headers.get("x-real-ip", "") or "").strip()
        if xri:
            return xri
    host = (client_host or "").strip()
    return host if host else "anonymous"


async def _run_probe(ws: WebSocket, session: Session, force: bool = False) -> None:
    turns = ws.app.state.turns
    client_key = _extract_client_key(ws.headers, ws.client.host if ws.client else None)
    try:
        status = await turns.probe_llm(force=force, client_key=client_key)
        with suppress(Exception):
            await ws.send_json({"type": "llm_status", **status})
    except asyncio.CancelledError:
        return
    except Exception as exc:  # noqa: BLE001
        log.warning("[ws] probe failed | err_type={}", type(exc).__name__)
        with suppress(Exception):
            await ws.send_json(
                {
                    "type": "llm_status",
                    "ok": False,
                    "status": "degraded",
                    "reason": "上游模型探测异常",
                    "model": "",
                    "latency_ms": 0,
                    "cached": False,
                }
            )
    finally:
        session.forget("__probe__")


async def _run_intent(ws: WebSocket, session: Session, request_id: str, req: IntentRequest) -> None:
    turns = ws.app.state.turns
    client_key = _extract_client_key(ws.headers, ws.client.host if ws.client else None)
    try:
        result = await turns.classify_intent(req, client_key=client_key)
        await ws.send_json({"type": "intent_result", **result.model_dump(mode="json")})
    except asyncio.CancelledError:
        with suppress(Exception):
            await ws.send_json({"type": "error", "request_id": request_id, "error_code": "cancelled"})
    except Exception:  # noqa: BLE001
        with suppress(Exception):
            await ws.send_json(
                {
                    "type": "intent_result",
                    "request_id": request_id,
                    "npc_id": req.npc_id,
                    "status": "fallback",
                    "intent": "chat",
                    "slots": {},
                    "confidence": 0.0,
                    "source": "fallback",
                    "model": "",
                    "error_code": "intent_failed",
                    "latency_ms": 0,
                }
            )
    finally:
        session.forget(request_id)


async def _run_turn(ws: WebSocket, session: Session, request_id: str, req: TurnRequest) -> None:
    turns = ws.app.state.turns
    try:
        async def _send_delta(chunk: str) -> None:
            if not chunk:
                return
            with suppress(Exception):
                await ws.send_json(
                    {
                        "type": "delta",
                        "request_id": request_id,
                        "npc_id": req.npc_id,
                        "delta": chunk,
                    }
                )

        on_delta = _send_delta if (req.stream and req.mode == "dialogue") else None
        client_key = _extract_client_key(ws.headers, ws.client.host if ws.client else None)
        result = await turns.submit(req, on_delta=on_delta, client_key=client_key)
        session.results[request_id] = result
        await ws.send_json({"type": "result", **result.model_dump(mode="json")})
        if (req.channel or "").strip().lower() == "api" or (result.error_code or "").startswith("api_"):
            with suppress(Exception):
                await ws.send_json({"type": "llm_status", **turns.get_cached_llm_status(client_key=client_key)})
        log.info(
            "[ws] result | rid={} | npc={} | status={} | source={}",
            request_id[:24],
            req.npc_id,
            result.status,
            result.source or "-",
        )
    except asyncio.CancelledError:
        cancelled = TurnResult(
            request_id=request_id, npc_id=req.npc_id, status="cancelled", error_code="cancelled"
        )
        session.results[request_id] = cancelled
        with suppress(Exception):
            await ws.send_json({"type": "error", "request_id": request_id, "error_code": "cancelled"})
    except Exception as exc:  # noqa: BLE001
        log_event(
            "request_failed",
            request_id=request_id,
            npc_id=req.npc_id,
            error_code="generation_failed",
            exception_type=type(exc).__name__,
            status="failed",
        )
        log.warning(
            "[ws] generation failed | rid={} | npc={} | err_type={}",
            request_id[:24],
            req.npc_id,
            type(exc).__name__,
        )
        with suppress(Exception):
            await ws.send_json(
                {"type": "error", "request_id": request_id, "error_code": "generation_failed"}
            )


@router.websocket("/agent/ws")
async def agent_ws(websocket: WebSocket) -> None:
    settings = websocket.app.state.settings
    # Two auth paths: browsers send the token as a subprotocol during the
    # handshake; Godot's WebSocketPeer cannot set subprotocols, so it accepts
    # first and sends {"type":"auth"} as the first frame.
    subprotocol_ok = authorize(websocket, settings.token)
    await websocket.accept(subprotocol=PROTOCOL if subprotocol_ok else None)
    session = Session()
    authenticated = subprotocol_ok
    log.info("[ws] connected | auth={} | peer={}", "ok" if authenticated else "pending", websocket.client.host if websocket.client else "-")
    if not authenticated:
        await websocket.send_json({"type": "auth_required"})

    try:
        while True:
            raw = await websocket.receive_text()
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                await websocket.send_json({"type": "error", "error_code": "bad_json"})
                continue
            if not isinstance(msg, dict):
                await websocket.send_json({"type": "error", "error_code": "bad_message"})
                continue

            kind = msg.get("type")
            if kind == "auth":
                if check_token(str(msg.get("token", "")), settings.token):
                    authenticated = True
                    log.info("[ws] auth ok | peer={}", websocket.client.host if websocket.client else "-")
                    await websocket.send_json({"type": "auth_ok"})
                else:
                    log.warning("[ws] auth rejected | peer={}", websocket.client.host if websocket.client else "-")
                    await websocket.send_json({"type": "error", "error_code": "unauthorized"})
                    await websocket.close(code=1008)
                continue

            if not authenticated:
                await websocket.send_json({"type": "error", "error_code": "unauthorized"})
                continue

            if kind == "ping":
                await websocket.send_json({"type": "pong"})
                continue

            if kind == "probe":
                force = bool(msg.get("force", False))
                prior = session.tasks.get("__probe__")
                if prior is not None and not prior.done():
                    prior.cancel()
                task = asyncio.create_task(_run_probe(websocket, session, force=force))
                session.track("__probe__", task)
                continue

            if kind == "cancel":
                request_id = str(msg.get("request_id", ""))
                task = session.tasks.get(request_id)
                if task is not None and not task.done():
                    task.cancel()
                turns = websocket.app.state.turns
                turns.cancel(request_id)
                await websocket.send_json(
                    {"type": "error", "request_id": request_id, "error_code": "cancelled"}
                )
                continue

            if kind == "intent":
                try:
                    ireq = IntentRequest.model_validate({k: v for k, v in msg.items() if k != "type"})
                except ValidationError as exc:
                    await websocket.send_json(
                        {"type": "error", "error_code": "invalid_request", "detail": str(exc)[:300]}
                    )
                    continue
                task = asyncio.create_task(_run_intent(websocket, session, ireq.request_id, ireq))
                session.track(ireq.request_id, task)
                continue

            if kind != "submit":
                await websocket.send_json({"type": "error", "error_code": "unknown_type"})
                continue

            try:
                # The wire envelope adds "type"; the domain request forbids extras.
                req = TurnRequest.model_validate({k: v for k, v in msg.items() if k != "type"})
            except ValidationError as exc:
                await websocket.send_json(
                    {"type": "error", "error_code": "invalid_request", "detail": str(exc)[:300]}
                )
                continue

            if req.request_id in session.results:
                # Replay prior result instead of re-running (idempotency).
                await websocket.send_json(
                    {"type": "result", **session.results[req.request_id].model_dump(mode="json")}
                )
                continue

            task = asyncio.create_task(_run_turn(websocket, session, req.request_id, req))
            session.track(req.request_id, task)
            await websocket.send_json({"type": "accepted", "request_id": req.request_id})
            log.info("[ws] accepted | rid={} | npc={}", req.request_id[:24], req.npc_id)
    except WebSocketDisconnect:
        pass
    finally:
        session.cancel_all()


@router.post("/agent/turn")
async def agent_turn(request: Request, body: dict) -> TurnResult:
    """Non-streaming fallback. No world read or write happens here."""
    turns, _ = _services(request)
    try:
        req = TurnRequest.model_validate(body)
    except ValidationError as exc:
        from fastapi import HTTPException

        raise HTTPException(status_code=422, detail=str(exc)) from exc
    client_key = _extract_client_key(request.headers, request.client.host if request.client else None)
    return await turns.submit(req, client_key=client_key)


@router.post("/agent/intent")
async def agent_intent(request: Request, body: dict) -> IntentResult:
    """Dedicated fast-channel intent classification endpoint (HTTP)."""
    turns, _ = _services(request)
    try:
        req = IntentRequest.model_validate(body)
    except ValidationError as exc:
        from fastapi import HTTPException

        raise HTTPException(status_code=422, detail=str(exc)) from exc
    client_key = _extract_client_key(request.headers, request.client.host if request.client else None)
    return await turns.classify_intent(req, client_key=client_key)
