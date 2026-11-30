# -*- coding: utf-8 -*-

"""Tests for dual-channel (api / local) model routing in island_agent."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from island_agent.core.factory import normalize_base_url, thinking_kwargs
from island_agent.core.schemas import TurnRequest
from island_agent.core.settings import Settings
from island_agent.core.turns import TurnService
from island_agent.server import create_app


def _dual_settings(tmp_path: Path, default_channel: str = "local", with_local: bool = True) -> Settings:
    return Settings(
        offline=False,
        offline_mode="valid_reply",
        token="test-token",
        endpoint="https://api.deepseek.com/v1",
        model="deepseek-chat",
        api_key="sk-cloud-test",
        memory_root=tmp_path / "mem",
        host="127.0.0.1",
        port=8092,
        reflect_threshold=10.0,
        local_endpoint="http://127.0.0.1:18085/v1" if with_local else "",
        local_model="qwen36-35b-nvfp4" if with_local else "",
        local_api_key="local" if with_local else "",
        default_channel=default_channel,
    )


def test_turn_request_model_channel_validation() -> None:
    base = {
        "request_id": "req-1",
        "turn_id": "turn-1",
        "npc_id": "bff",
        "rendered_system_prompt": "hello",
    }
    assert TurnRequest.model_validate(base).model_channel == "auto"
    assert TurnRequest.model_validate({**base, "model_channel": "api"}).model_channel == "api"
    assert TurnRequest.model_validate({**base, "model_channel": "local"}).model_channel == "local"
    with pytest.raises(ValidationError):
        TurnRequest.model_validate({**base, "model_channel": "invalid_channel"})


def test_turn_service_resolves_dual_channels_and_fallback(tmp_path: Path) -> None:
    svc = TurnService(_dual_settings(tmp_path, default_channel="local", with_local=True))
    ch_auto, s_auto, _, _ = svc._resolve_channel("auto")
    assert ch_auto == "local"
    assert s_auto.model == "qwen36-35b-nvfp4"
    assert s_auto.endpoint == "http://127.0.0.1:18085/v1"

    ch_api, s_api, _, _ = svc._resolve_channel("api")
    assert ch_api == "api"
    assert s_api.model == "deepseek-chat"
    assert s_api.endpoint == "https://api.deepseek.com/v1"

    ch_local, s_local, _, _ = svc._resolve_channel("local")
    assert ch_local == "local"
    assert s_local.model == "qwen36-35b-nvfp4"

    # Server without local_endpoint must safely fall back to api when client asks for local.
    api_only = TurnService(_dual_settings(tmp_path, default_channel="api", with_local=False))
    ch_fb, s_fb, _, _ = api_only._resolve_channel("local")
    assert ch_fb == "api"
    assert s_fb.model == "deepseek-chat"

    # Server with only local_endpoint must safely fall back to local when client asks for api.
    local_only_s = Settings(
        offline=False,
        offline_mode="valid_reply",
        token="test-token",
        endpoint="",
        model="deepseek-chat",
        api_key="",
        memory_root=tmp_path / "mem2",
        host="127.0.0.1",
        port=8092,
        reflect_threshold=10.0,
        local_endpoint="http://127.0.0.1:18085/v1",
        local_model="qwen36-35b-nvfp4",
        local_api_key="local",
        default_channel="local",
    )
    local_only = TurnService(local_only_s)
    ch_lo, s_lo, _, _ = local_only._resolve_channel("api")
    assert ch_lo == "local"
    assert s_lo.model == "qwen36-35b-nvfp4"

    # Offline server cannot be bypassed by client model_channel="local".
    offline_s = Settings(
        offline=True,
        offline_mode="valid_reply",
        token="test-token",
        endpoint="",
        model="deepseek-chat",
        api_key="",
        memory_root=tmp_path / "mem3",
        host="127.0.0.1",
        port=8092,
        reflect_threshold=10.0,
        local_endpoint="http://127.0.0.1:18085/v1",
        local_model="qwen36-35b-nvfp4",
        local_api_key="local",
        default_channel="local",
    )
    offline_svc = TurnService(offline_s)
    ch_off, _, _, _ = offline_svc._resolve_channel("local")
    assert ch_off == "offline"

    # Per-channel json_object fallback stays isolated between local and api.
    svc._json_mode_by_channel["local"] = True
    assert svc._json_mode_by_channel["local"] is True
    assert svc._json_mode_by_channel["api"] is False


def test_health_reports_channels(tmp_path: Path) -> None:
    app = create_app(_dual_settings(tmp_path, default_channel="local", with_local=True))
    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["default_channel"] == "local"
    assert body["channels"] == {"api": True, "local": True, "local2": False}
    assert body["model"] == "qwen36-35b-nvfp4"
    assert body["local_model"] == "qwen36-35b-nvfp4"


def test_universal_endpoint_normalization_and_thinking_styles() -> None:
    # Bare host:port (Ollama / vLLM / llama-server) auto-appends /v1
    assert normalize_base_url("http://203.0.113.10:11434") == "http://203.0.113.10:11434/v1"
    assert normalize_base_url("http://203.0.113.10:8000/v1") == "http://203.0.113.10:8000/v1"
    assert normalize_base_url("http://203.0.113.10:8000/v1/chat/completions") == "http://203.0.113.10:8000/v1"
    assert (
        normalize_base_url("https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions")
        == "https://dashscope.aliyuncs.com/compatible-mode/v1"
    )

    # Remote public IP GPU server (friend's vLLM/SGLang) gets chat_template_kwargs
    assert thinking_kwargs("Qwen/Qwen3-32B", "auto", "http://203.0.113.10:8000/v1") == {
        "chat_template_kwargs": {"enable_thinking": False}
    }
    # DashScope cloud gets top-level enable_thinking
    assert thinking_kwargs("qwen3-max", "auto", "https://dashscope.aliyuncs.com/compatible-mode/v1") == {
        "enable_thinking": False
    }
    # Custom friend domain can force chat_template or disable with none (e.g. Ollama)
    assert thinking_kwargs("qwen3:32b", "auto", "https://gpu.friend.example/v1", style="chat_template") == {
        "chat_template_kwargs": {"enable_thinking": False}
    }
    assert thinking_kwargs("qwen3:32b", "auto", "http://203.0.113.10:11434/v1", style="none") == {}


@pytest.mark.asyncio
async def test_local_fallback_to_api_on_network_error(tmp_path: Path) -> None:
    s = Settings(
        offline=False,
        offline_mode="valid_reply",
        token="test-token",
        endpoint="https://api.deepseek.com/v1",
        model="deepseek-chat",
        api_key="sk-cloud-test",
        memory_root=tmp_path / "mem_fb",
        host="127.0.0.1",
        port=8092,
        reflect_threshold=10.0,
        local_endpoint="http://203.0.113.10:8000/v1",
        local_model="Qwen/Qwen3-32B",
        local_api_key="friend-key",
        local_fallback_to_api=True,
        default_channel="local",
    )
    svc = TurnService(s)

    class _BoomModel:
        async def generate_structured_output(self, messages, schema, **extra):
            raise TimeoutError("friend gpu node unreachable")

    class _OkResp:
        content = {"say": "云端兜底成功啦！", "intent": "chat", "target_event": 0}

    class _OkModel:
        async def generate_structured_output(self, messages, schema, **extra):
            return _OkResp()

    ls, _, ll = svc._channels["local"]
    svc._channels["local"] = (ls, _BoomModel(), ll)
    as_, _, al = svc._channels["api"]
    svc._channels["api"] = (as_, _OkModel(), al)

    req = TurnRequest(
        request_id="fb-req-1",
        turn_id="fb-turn-1",
        npc_id="bff",
        rendered_system_prompt="你是大肥鱼",
        player_text="你好",
        model_channel="local",
    )
    res = await svc.submit(req)
    assert res.status == "succeeded"
    assert res.say == "云端兜底成功啦！"

