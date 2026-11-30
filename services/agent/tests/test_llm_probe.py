# -*- coding: utf-8 -*-

"""Tests for real LLM connectivity probe and runtime degraded self-awareness (Issue #231)."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from island_agent.core.schemas import TurnRequest
from island_agent.core.settings import Settings
from island_agent.core.turns import TurnService, format_probe_error
from island_agent.server import create_app


HEADERS = {"sec-websocket-protocol": "island-agent, local-npc-lab"}


def _online_settings(tmp_path, api_key: str = "sk-secret-do-not-leak-999") -> Settings:
    return Settings(
        offline=False,
        offline_mode="valid_reply",
        token="local-npc-lab",
        endpoint="https://api.deepseek.com/v1",
        model="deepseek-chat",
        api_key=api_key,
        memory_root=tmp_path / "mem",
        host="127.0.0.1",
        port=8092,
        reflect_threshold=10.0,
    )


def _offline_settings(tmp_path) -> Settings:
    return Settings(
        offline=True,
        offline_mode="valid_reply",
        token="local-npc-lab",
        endpoint="",
        model="offline-script",
        api_key="",
        memory_root=tmp_path / "mem",
        host="127.0.0.1",
        port=8092,
        reflect_threshold=10.0,
    )


class _FakeHttpResp:
    def __init__(self, status_code: int, payload: dict | None = None, text: str = "") -> None:
        self.status_code = status_code
        self._payload = payload or {}
        self.text = text

    def json(self) -> dict:
        return self._payload


class _FakeHttpClient:
    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)
        self.calls: list[dict] = []
        self.is_closed = False

    async def post(self, url: str, json: dict, headers: dict, timeout: float = 10.0):
        self.calls.append({"url": url, "json": json, "headers": headers, "timeout": timeout})
        item = self._responses.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


def test_probe_offline_server_reports_offline(tmp_path):
    svc = TurnService(_offline_settings(tmp_path))
    res = asyncio.run(svc.probe_llm(force=True))
    assert res["ok"] is False
    assert res["status"] == "offline"
    assert "离线" in res["reason"]

    with TestClient(create_app(_offline_settings(tmp_path))) as c:
        health = c.get("/health").json()
        assert health["llm_status"] == "offline"
        assert health["llm_ok"] is False
        with c.websocket_connect("/agent/ws", headers=HEADERS) as ws:
            ws.send_json({"type": "probe", "force": True})
            frame = ws.receive_json()
            assert frame["type"] == "llm_status"
            assert frame["status"] == "offline"
            assert frame["ok"] is False


def test_probe_online_caches_and_force_refreshes(tmp_path):
    svc = TurnService(_online_settings(tmp_path))
    fake = _FakeHttpClient(
        [
            _FakeHttpResp(200, {"choices": [{"message": {"content": "OK"}}]}),
            _FakeHttpResp(200, {"choices": [{"message": {"content": "OK"}}]}),
        ]
    )
    svc._http_client = fake

    first = asyncio.run(svc.probe_llm(force=False))
    assert first["ok"] is True
    assert first["status"] == "online"
    assert first["cached"] is False
    assert len(fake.calls) == 1
    assert fake.calls[0]["url"] == "https://api.deepseek.com/v1/chat/completions"
    assert fake.calls[0]["json"]["max_tokens"] == 8

    second = asyncio.run(svc.probe_llm(force=False))
    assert second["ok"] is True
    assert second["status"] == "online"
    assert second["cached"] is True
    assert len(fake.calls) == 1

    forced = asyncio.run(svc.probe_llm(force=True))
    assert forced["ok"] is True
    assert forced["cached"] is False
    assert len(fake.calls) == 2


@pytest.mark.parametrize(
    ("outcome", "expected_fragment"),
    [
        (_FakeHttpResp(401, text="invalid api key sk-secret-do-not-leak-999"), "HTTP 401"),
        (_FakeHttpResp(402, text="insufficient balance"), "HTTP 402"),
        (_FakeHttpResp(404, text="model not found"), "HTTP 404"),
        (_FakeHttpResp(429, text="rate limit"), "HTTP 429"),
        (_FakeHttpResp(200, {"choices": [{"message": {"content": ""}}]}), "空内容"),
        (httpx.ReadTimeout("timed out"), "超时"),
        (httpx.ConnectError("connection refused"), "无法连接"),
    ],
)
def test_probe_failure_classification_and_no_secret_leak(tmp_path, outcome, expected_fragment):
    secret = "sk-secret-do-not-leak-999"
    svc = TurnService(_online_settings(tmp_path, api_key=secret))
    svc._http_client = _FakeHttpClient([outcome])

    res = asyncio.run(svc.probe_llm(force=True))
    assert res["ok"] is False
    assert res["status"] == "degraded"
    assert expected_fragment in res["reason"]
    assert secret not in res["reason"]


def test_runtime_submit_updates_cached_llm_status(tmp_path):
    svc = TurnService(_online_settings(tmp_path))

    class _FlakyModel:
        def __init__(self) -> None:
            self.should_fail = True

        async def generate_structured_output(self, messages, schema, **extra):
            if self.should_fail:
                err = RuntimeError("http_401: invalid key")
                err.status_code = 401  # type: ignore[attr-defined]
                raise err
            return SimpleNamespace(content={"say": "海风真舒服。", "intent": "chat", "target_event": 0})

    flaky = _FlakyModel()
    ch_s, _old_m, ch_lbl = svc._channels["api"]
    svc._channels["api"] = (ch_s, flaky, ch_lbl)

    req = TurnRequest.model_validate(
        {
            "request_id": "req-probe-1",
            "turn_id": "t1",
            "npc_id": "dafeyu",
            "rendered_system_prompt": "你是大肥鱼。",
            "player_text": "你好",
            "known_event_ids": [],
            "candidates": [],
            "run_epoch": "e1",
        }
    )

    out_fail = asyncio.run(svc.submit(req))
    assert out_fail.source == "fallback"
    snap_fail = svc.get_cached_llm_status()
    assert snap_fail["status"] == "degraded"
    assert snap_fail["ok"] is False
    assert "401" in snap_fail["reason"]

    flaky.should_fail = False
    req2 = req.model_copy(update={"request_id": "req-probe-2"})
    out_ok = asyncio.run(svc.submit(req2))
    assert out_ok.source == "model"
    snap_ok = svc.get_cached_llm_status()
    assert snap_ok["status"] == "online"
    assert snap_ok["ok"] is True


def test_ws_probe_and_health_llm_endpoint(tmp_path):
    app = create_app(_online_settings(tmp_path))
    app.state.turns._http_client = _FakeHttpClient(
        [
            _FakeHttpResp(200, {"choices": [{"message": {"content": "OK"}}]}),
            _FakeHttpResp(402, text="insufficient balance"),
        ]
    )
    with TestClient(app) as c:
        with c.websocket_connect("/agent/ws", headers=HEADERS) as ws:
            ws.send_json({"type": "probe", "force": True})
            frame = ws.receive_json()
            assert frame["type"] == "llm_status"
            assert frame["status"] == "online"
            assert frame["ok"] is True

        h1 = c.get("/health").json()
        assert h1["llm_status"] == "online"
        assert h1["llm_ok"] is True

        h_llm = c.get("/health/llm?force=true").json()
        assert h_llm["status"] == "degraded"
        assert h_llm["ok"] is False
        assert "402" in h_llm["reason"]


def test_format_probe_error_helpers():
    assert "401" in format_probe_error(401)
    assert "402" in format_probe_error(402)
    assert "超时" in format_probe_error(TimeoutError())
