# -*- coding: utf-8 -*-

"""WebSocket authentication via Sec-WebSocket-Protocol subprotocol.

Browsers cannot set custom headers on WebSocket, and query-string tokens leak
into logs/proxies. The token is passed as a subprotocol token instead:
    Sec-WebSocket-Protocol: island-agent, <token>
Godot can also set headers, but uses the same scheme for consistency.
"""

from __future__ import annotations

from secrets import compare_digest

from fastapi import HTTPException, WebSocket, WebSocketDisconnect

PROTOCOL = "island-agent"


def resolve_ws_token(websocket: WebSocket, expected: str) -> str | None:
    """Return the negotiated subprotocol token, or None if absent."""
    header = websocket.headers.get("sec-websocket-protocol", "")
    parts = [p.strip() for p in header.split(",") if p.strip()]
    for part in parts:
        # Accept both "island-agent" + token and bare token forms.
        if part.lower() == PROTOCOL:
            continue
        if compare_digest(part, expected):
            return part
    return None


def authorize(websocket: WebSocket, expected: str) -> bool:
    token = resolve_ws_token(websocket, expected)
    if token is None:
        return False
    return compare_digest(token, expected)


def check_token(token: str, expected: str) -> bool:
    """Auth used by Godot, whose WebSocketPeer cannot set subprotocols."""
    return bool(token) and compare_digest(token, expected)


async def reject(websocket: WebSocket, reason: str = "unauthorized") -> None:
    """Reject the handshake before accept, yielding HTTP 403.

    Accepting then closing would let a client believe it connected; the
    pre-accept path is unambiguous for both browsers and Godot.
    """
    try:
        await websocket.close(code=1008, reason=reason)
    except (WebSocketDisconnect, RuntimeError):
        pass
