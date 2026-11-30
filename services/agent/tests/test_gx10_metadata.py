# -*- coding: utf-8 -*-
"""Tests for GX10 node metadata, dual-model auto-discovery, and honest fallback reporting."""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest
from fastapi.testclient import TestClient

from island_agent.core.settings import Settings
from island_agent.core.turns import TurnService
from island_agent.server import create_app


def _make_settings(**overrides) -> Settings:
    base = dict(
        offline=False,
        offline_mode="valid_reply",
        token="test-tok",
        endpoint="https://cloud.example/v1",
        model="deepseek-chat",
        api_key="sk-cloud",
        memory_root=Path("/tmp/island_test_mem"),
        host="127.0.0.1",
        port=8092,
        reflect_threshold=10.0,
        local_endpoint="https://gx10.example/gx10/chat/v1",
        local_model="auto",
        local_api_key="gx10-bearer-tok",
        local_node_label="华硕 Ascent GX10 本地节点",
        local_fallback_to_api=True,
        default_channel="local",
        intent_local_endpoint="https://gx10.example/gx10/intent/v1",
        intent_local_model="auto",
        intent_local_api_key="gx10-bearer-tok",
        intent_channel="local",
    )
    base.update(overrides)
    return Settings(**base)


def test_settings_from_env_infers_gx10_label():
    env = {
        "ISLAND_AGENT_OFFLINE": "0",
        "ISLAND_LOCAL_AI_ENDPOINT": "https://gx10.example:9000/gx10/chat/v1",
        "ISLAND_LOCAL_AI_MODEL": "auto",
        "ISLAND_LOCAL_AI_KEY": "tok",
    }
    with patch.dict(os.environ, env, clear=False):
        os.environ.pop("ISLAND_LOCAL_NODE_LABEL", None)
        s = Settings.from_env()
        assert s.local_node_label == "华硕 Ascent GX10 本地节点"


@pytest.mark.asyncio
async def test_probe_discovers_real_dual_models_and_reports_in_health():
    seen_auth: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_auth.append(request.headers.get("Authorization", ""))
        url = str(request.url)
        if url.endswith("/gx10/chat/v1/models"):
            return httpx.Response(200, json={"data": [{"id": "qwen36-35b-nvfp4"}]})
        if url.endswith("/gx10/intent/v1/models"):
            return httpx.Response(200, json={"data": [{"id": "qwen3-4b-instruct-q4"}]})
        if url.endswith("/gx10/chat/v1/chat/completions"):
            return httpx.Response(
                200,
                json={"choices": [{"message": {"role": "assistant", "content": "OK"}}]},
            )
        return httpx.Response(404)

    settings = _make_settings()
    app = create_app(settings)
    app.state.turns._http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))

    status = await app.state.turns.probe_llm(force=True)
    assert status["ok"] is True
    assert status["status"] == "online"
    assert status["node_label"] == "华硕 Ascent GX10 本地节点"
    assert status["active_channel"] == "local"
    assert status["fallback_active"] is False
    assert status["local_model"] == "qwen36-35b-nvfp4"
    assert status["intent_model"] == "qwen3-4b-instruct-q4"
    assert all(a == "Bearer gx10-bearer-tok" for a in seen_auth)

    client = TestClient(app)
    health = client.get("/health").json()
    assert health["node_label"] == "华硕 Ascent GX10 本地节点"
    assert health["local_model"] == "qwen36-35b-nvfp4"
    assert health["intent_model"] == "qwen3-4b-instruct-q4"
    assert health["fallback_active"] is False


@pytest.mark.asyncio
async def test_probe_reports_honest_fallback_when_gx10_unreachable():
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "gx10.example" in url:
            return httpx.Response(502, json={"error": "upstream_unavailable"})
        if url.endswith("/v1/chat/completions"):
            return httpx.Response(
                200,
                json={"choices": [{"message": {"role": "assistant", "content": "OK"}}]},
            )
        return httpx.Response(404)

    settings = _make_settings(local_model="qwen36-35b-nvfp4")
    turns = TurnService(settings)
    turns._http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))

    status = await turns.probe_llm(force=True)
    assert status["ok"] is True
    assert status["status"] == "online"
    assert status["active_channel"] == "fallback_api"
    assert status["fallback_active"] is True
    assert "回退云端 API" in status["reason"]
    assert status["api_model"] == "deepseek-chat"
