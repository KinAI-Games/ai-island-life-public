# -*- coding: utf-8 -*-
"""Tests for Issue #284 pure-chat streaming say extraction and WS delta frames."""

from __future__ import annotations

from fastapi.testclient import TestClient

from island_agent.core.settings import Settings
from island_agent.core.turns import _SayStreamExtractor
from island_agent.server import create_app


def test_say_stream_extractor_basic_and_chunk_boundaries() -> None:
    raw = '{"say":"海风吹得真舒服呀，今天想干嘛？","intent":"chat","target_event":0,"suggested_replies":[{"text":"去逛逛","style":"normal"}]}'
    for step in (1, 2, 3, 5, 11):
        ext = _SayStreamExtractor()
        emitted: list[str] = []
        for i in range(0, len(raw), step):
            piece = ext.feed(raw[i : i + step])
            if piece:
                emitted.append(piece)
        assert "".join(emitted) == "海风吹得真舒服呀，今天想干嘛？"


def test_say_stream_extractor_escapes_and_unicode_split() -> None:
    raw = r'{"say":"她说\"早安\"\n\\ok\u4f60\u597d","intent":"chat"}'
    ext = _SayStreamExtractor()
    out = "".join(ext.feed(ch) for ch in raw)
    assert out == '她说"早安"\n\\ok你好'


def test_ws_stream_emits_deltas_before_result_and_non_stream_emits_none(tmp_path) -> None:
    settings = Settings(
        offline=True,
        offline_mode="valid_reply",
        token="test-tok",
        endpoint="",
        model="offline",
        api_key="",
        memory_root=tmp_path / "mem",
        host="127.0.0.1",
        port=8092,
        reflect_threshold=10.0,
    )
    app = create_app(settings)
    client = TestClient(app)

    with client.websocket_connect("/agent/ws") as ws:
        assert ws.receive_json()["type"] == "auth_required"
        ws.send_json({"type": "auth", "token": "test-tok"})
        assert ws.receive_json()["type"] == "auth_ok"

        # 1. stream=True -> accepted + delta(s) + result
        ws.send_json(
            {
                "type": "submit",
                "request_id": "req-stream-1",
                "turn_id": "turn-1",
                "npc_id": "bff",
                "rendered_system_prompt": "你是大肥鱼。",
                "player_text": "今天天气真好",
                "candidates": ["chat"],
                "stream": True,
            }
        )
        frames = []
        while True:
            msg = ws.receive_json()
            frames.append(msg)
            if msg.get("type") == "result":
                break
        deltas = [f["delta"] for f in frames if f.get("type") == "delta"]
        result = [f for f in frames if f.get("type") == "result"][0]
        assert len(deltas) >= 1
        assert "".join(deltas) == result["say"]

        # 2. stream=False -> no delta frames
        ws.send_json(
            {
                "type": "submit",
                "request_id": "req-nostream-2",
                "turn_id": "turn-2",
                "npc_id": "bff",
                "rendered_system_prompt": "你是大肥鱼。",
                "player_text": "跟我走",
                "candidates": ["chat", "follow_me"],
                "stream": False,
            }
        )
        frames2 = []
        while True:
            msg = ws.receive_json()
            frames2.append(msg)
            if msg.get("type") == "result":
                break
        assert not any(f.get("type") == "delta" for f in frames2)
