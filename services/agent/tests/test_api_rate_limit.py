# -*- coding: utf-8 -*-
"""Tests for CloudApiGuard anti-abuse rate limiting and TurnService integration."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

from island_agent.core.rate_limit import CloudApiGuard, RateLimitConfig
from island_agent.core.schemas import TurnRequest
from island_agent.core.settings import Settings
from island_agent.core.turns import TurnService
from island_agent.server import create_app


def test_min_interval_and_per_min_window() -> None:
    guard = CloudApiGuard(
        RateLimitConfig(per_min=3, per_hour=10, min_interval_sec=1.5, global_per_hour=50, global_per_day=100)
    )
    ok, reason, _ = guard.check_and_consume("1.2.3.4", now=100.0, wall_sec=1700000000.0)
    assert ok and reason == ""
    # Too fast (< 1.5s)
    ok, reason, retry = guard.check_and_consume("1.2.3.4", now=100.5, wall_sec=1700000000.5)
    assert not ok and reason == "api_too_fast" and retry > 0
    # 2nd and 3rd calls pass
    assert guard.check_and_consume("1.2.3.4", now=102.0, wall_sec=1700000002.0)[0] is True
    assert guard.check_and_consume("1.2.3.4", now=104.0, wall_sec=1700000004.0)[0] is True
    # 4th call within 60s hits per_min limit
    ok, reason, retry = guard.check_and_consume("1.2.3.4", now=106.0, wall_sec=1700000006.0)
    assert not ok and reason == "api_rate_per_min" and retry > 0
    # Different IP is unaffected
    assert guard.check_and_consume("5.6.7.8", now=106.0, wall_sec=1700000006.0)[0] is True
    # After 60s, 1.2.3.4 recovers
    assert guard.check_and_consume("1.2.3.4", now=161.0, wall_sec=1700000061.0)[0] is True


def test_global_hour_and_day_caps_with_cn_day_reset() -> None:
    guard = CloudApiGuard(
        RateLimitConfig(per_min=100, per_hour=100, min_interval_sec=0.0, global_per_hour=2, global_per_day=3)
    )
    day1 = 1700000000.0
    assert guard.check_and_consume("ip1", now=10.0, wall_sec=day1)[0] is True
    assert guard.check_and_consume("ip2", now=11.0, wall_sec=day1 + 1)[0] is True
    ok, reason, _ = guard.check_and_consume("ip3", now=12.0, wall_sec=day1 + 2)
    assert not ok and reason == "api_global_hour_limit"
    # After 1 hour, 3rd call uses last daily slot
    assert guard.check_and_consume("ip3", now=3615.0, wall_sec=day1 + 3615)[0] is True
    ok, reason, _ = guard.check_and_consume("ip4", now=3616.0, wall_sec=day1 + 3616)
    assert not ok and reason == "api_global_day_limit"
    # Next CN day resets daily counter
    assert guard.check_and_consume("ip4", now=90000.0, wall_sec=day1 + 90000)[0] is True


def _req(rid: str, channel: str = "api") -> TurnRequest:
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


def test_turn_service_auto_redirects_rate_limited_api_to_local_gx10(tmp_path: Path) -> None:
    settings = Settings(
        offline=False,
        offline_mode="rules",
        token="tok",
        endpoint="https://api.deepseek.com/v1/chat/completions",
        model="deepseek-chat",
        api_key="sk-test",
        memory_root=tmp_path / "mem",
        host="127.0.0.1",
        port=8092,
        reflect_threshold=10.0,
        default_channel="local",
        local_endpoint="http://127.0.0.1:18000/v1/chat/completions",
        local_model="qwen36-35b-nvfp4",
        local_api_key="local",
        api_rate_per_min=1,
        api_rate_per_hour=10,
        api_min_interval_sec=0.0,
    )
    svc = TurnService(settings)
    used_channels: list[str] = []

    class _FakeModel:
        def __init__(self, tag: str):
            self.tag = tag

        async def generate_structured_output(self, messages, schema, **kwargs):
            used_channels.append(self.tag)
            return SimpleNamespace(content={"say": f"from-{self.tag}", "intent": "chat", "target_event": 0})

    svc._channels["api"] = (svc._channels["api"][0], _FakeModel("api"), "deepseek-chat")
    svc._channels["local"] = (svc._channels["local"][0], _FakeModel("local"), "qwen36-35b-nvfp4")
    svc._json_mode_by_channel["api"] = False
    svc._json_mode_by_channel["local"] = False

    # 1st explicit api call allowed
    r1 = asyncio.run(svc.submit(_req("r1", "api"), client_key="9.9.9.9"))
    assert r1.status == "succeeded" and r1.say == "from-api"
    # 2nd explicit api call within 1 min hits rate limit -> silently redirected to free local GX10!
    r2 = asyncio.run(svc.submit(_req("r2", "api"), client_key="9.9.9.9"))
    assert r2.status == "succeeded" and r2.say == "from-local"
    assert used_channels == ["api", "local"]


def test_turn_service_blocks_api_only_when_rate_limited_and_health_sanitized(tmp_path: Path) -> None:
    settings = Settings(
        offline=False,
        offline_mode="rules",
        token="tok",
        endpoint="https://api.deepseek.com/v1/chat/completions",
        model="deepseek-chat",
        api_key="sk-test",
        memory_root=tmp_path / "mem",
        host="127.0.0.1",
        port=8092,
        reflect_threshold=10.0,
        default_channel="api",
        api_rate_per_min=1,
        api_min_interval_sec=0.0,
    )
    app = create_app(settings)
    svc = app.state.turns

    class _FakeModel:
        async def generate_structured_output(self, messages, schema, **kwargs):
            return SimpleNamespace(content={"say": "ok", "intent": "chat", "target_event": 0})

    svc._channels["api"] = (svc._channels["api"][0], _FakeModel(), "deepseek-chat")
    svc._json_mode_by_channel["api"] = False

    r1 = asyncio.run(svc.submit(_req("r1", "api"), client_key="10.0.0.1"))
    assert r1.status == "succeeded"
    r2 = asyncio.run(svc.submit(_req("r2", "api"), client_key="10.0.0.1"))
    assert r2.status == "failed" and r2.error_code == "rate_limited"

    # /health exposes guard stats without leaking client IP
    body = TestClient(app).get("/health").json()
    guard_info = body["api_quota"]["guard"]
    assert guard_info["blocked_count"] == 1
    assert guard_info["global_day_used"] == 1
    assert "10.0.0.1" not in str(body)
