# -*- coding: utf-8 -*-
"""Tests for secondary sponsored local node (local2: 穗诗万段) routing & GX10 overflow failover."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import httpx
from fastapi.testclient import TestClient

from island_agent.core.schemas import TurnRequest
from island_agent.core.settings import Settings
from island_agent.core.turns import TurnService
from island_agent.server import create_app


def _settings_with_local2(tmp_path: Path) -> Settings:
    return Settings(
        offline=False,
        offline_mode="rules",
        token="tok",
        endpoint="https://api.deepseek.com/v1/chat/completions",
        model="deepseek-chat",
        api_key="sk-cloud",
        memory_root=tmp_path / "mem",
        host="127.0.0.1",
        port=8092,
        reflect_threshold=10.0,
        default_channel="local",
        local_endpoint="http://127.0.0.1:18000/v1/chat/completions",
        local_model="qwen36-35b-nvfp4",
        local_api_key="local",
        local_node_label="华硕 Ascent GX10 本地节点",
        local_sponsor="官方赞助",
        local2_endpoint="https://127.0.0.1:18443/v1/chat/completions",
        local2_model="deepseek-v4.1-flash",
        local2_api_key="sk-l2",
        local2_node_label="穗诗万段赞助节点",
        local2_sponsor="穗诗万段",
        local2_insecure_ssl=False,
        local_fallback_to_api=True,
    )


def _req(rid: str, channel: str = "local") -> TurnRequest:
    return TurnRequest(
        request_id=rid,
        turn_id=f"turn-{rid}",
        run_epoch="ep1",
        world_revision=1,
        npc_id="bff",
        mode="dialogue",
        rendered_system_prompt="你是大肥鱼。",
        player_text="你好",
        model_channel=channel,
        candidates=["chat"],
        known_event_ids=[],
        timeout_sec=5.0,
    )


def test_direct_local2_selection_and_gx10_overflow_to_local2(tmp_path: Path) -> None:
    svc = TurnService(_settings_with_local2(tmp_path))
    calls: list[str] = []

    class _FailLocal:
        async def generate_structured_output(self, messages, schema, **kwargs):
            calls.append("local_fail")
            raise httpx.ConnectTimeout("gx10 busy")

    class _OkModel:
        def __init__(self, tag: str):
            self.tag = tag

        async def generate_structured_output(self, messages, schema, **kwargs):
            calls.append(self.tag)
            return SimpleNamespace(content={"say": f"hi-from-{self.tag}", "intent": "chat", "target_event": 0})

    svc._channels["local"] = (svc._channels["local"][0], _FailLocal(), "qwen36-35b-nvfp4")
    svc._channels["local2"] = (svc._channels["local2"][0], _OkModel("local2"), "deepseek-v4.1-flash")
    svc._channels["api"] = (svc._channels["api"][0], _OkModel("api"), "deepseek-chat")
    for k in ("local", "local2", "api"):
        svc._json_mode_by_channel[k] = False

    # 1. Active selection of local2
    r_direct = asyncio.run(svc.submit(_req("r1", "local2")))
    assert r_direct.status == "succeeded" and r_direct.say == "hi-from-local2"

    # 2. GX10 (local) fails/overloads -> overflows to local2 FIRST (does NOT touch paid api!)
    r_overflow = asyncio.run(svc.submit(_req("r2", "local")))
    assert r_overflow.status == "succeeded" and r_overflow.say == "hi-from-local2"
    assert "api" not in calls
    assert calls == ["local2", "local_fail", "local2"]


def test_health_exposes_local2_sponsor_metadata(tmp_path: Path) -> None:
    app = create_app(_settings_with_local2(tmp_path))
    body = TestClient(app).get("/health").json()
    assert body["channels"]["local"] is True
    assert body["channels"]["local2"] is True
    assert body["local2_model"] == "deepseek-v4.1-flash"
    assert body["local2_sponsor"] == "穗诗万段"
    assert "sk-l2" not in str(body)
