# -*- coding: utf-8 -*-
"""Tests for cloud API quota balance probing, caching, and /health exposure."""

from __future__ import annotations

import asyncio
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from island_agent.core.settings import Settings
from island_agent.core.turns import TurnService
from island_agent.server import create_app


def _make_settings(tmp_path: Path, endpoint: str = "https://api.deepseek.com/v1/chat/completions", api_key: str = "sk-test-secret", budget: float = 20.0) -> Settings:
    return Settings(
        offline=False,
        offline_mode="rules",
        token="test-tok",
        endpoint=endpoint,
        model="deepseek-chat",
        api_key=api_key,
        memory_root=tmp_path / "mem",
        host="127.0.0.1",
        port=8092,
        reflect_threshold=10.0,
        default_channel="local",
        local_endpoint="http://127.0.0.1:18000/v1/chat/completions",
        local_model="qwen36-35b-nvfp4",
        local_api_key="local",
        api_quota_budget=budget,
    )


def test_deepseek_quota_probe_and_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = {"n": 0}

    class _FakeResp:
        status_code = 200

        def json(self) -> dict:
            return {
                "is_available": True,
                "balance_infos": [
                    {"currency": "CNY", "total_balance": "12.50", "granted_balance": "0.00", "topped_up_balance": "12.50"}
                ],
            }

    class _FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def get(self, url: str, headers: dict | None = None):
            calls["n"] += 1
            assert url == "https://api.deepseek.com/user/balance"
            assert headers and headers.get("Authorization") == "Bearer sk-test-secret"
            return _FakeResp()

    monkeypatch.setattr(httpx, "AsyncClient", _FakeClient)

    svc = TurnService(_make_settings(tmp_path, budget=20.0))
    res1 = asyncio.run(svc.probe_api_quota())
    res2 = asyncio.run(svc.probe_api_quota())
    assert calls["n"] == 1  # cached
    assert res1["supported"] is True
    assert res1["available"] is True
    assert res1["symbol"] == "¥"
    assert res1["balance"] == 12.5
    assert res1["budget"] == 20.0
    assert res1["ratio"] == pytest.approx(0.625, rel=1e-3)
    assert res2 == res1
    assert "sk-test-secret" not in str(res1)


def test_non_deepseek_provider_graceful_unsupported(tmp_path: Path) -> None:
    svc = TurnService(_make_settings(tmp_path, endpoint="https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"))
    res = asyncio.run(svc.probe_api_quota())
    assert res["configured"] is True
    assert res["supported"] is False


def test_health_exposes_api_quota(tmp_path: Path) -> None:
    app = create_app(_make_settings(tmp_path))
    app.state.turns._api_quota_cache = {
        "supported": True,
        "configured": True,
        "available": True,
        "currency": "CNY",
        "symbol": "¥",
        "balance": 8.8,
        "budget": 20.0,
        "ratio": 0.44,
        "error": "",
    }
    client = TestClient(app)
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["api_quota"]["balance"] == 8.8
    assert body["api_quota"]["ratio"] == 0.44
