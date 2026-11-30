# -*- coding: utf-8 -*-

"""Contract tests for the stateless generation service."""

from __future__ import annotations

import asyncio

import pytest
from fastapi.testclient import TestClient

from island_agent.core.schemas import ALLOWED_INTENTS, MAX_PLAN_WAIT, TurnRequest, plan_schema
from island_agent.core.settings import Settings
from island_agent.core.turns import (
    TurnService,
    _build_messages,
    _build_plan_messages,
    _validate_output,
    _validate_plan_output,
    classify_error,
)
from island_agent.server import create_app


def _settings(mode: str = "valid_reply", threshold: float = 10.0, root=None) -> Settings:
    return Settings(
        offline=True,
        offline_mode=mode,
        token="local-npc-lab",
        endpoint="",
        model="offline-script",
        api_key="",
        memory_root=root or __import__("pathlib").Path("runtime/pytest-memory"),
        host="127.0.0.1",
        port=8092,
        reflect_threshold=threshold,
    )


def _req(**kw) -> TurnRequest:
    base = dict(
        request_id="r1",
        turn_id="t1",
        npc_id="gardener",
        rendered_system_prompt="你是园丁。",
        player_text="你好",
        known_event_ids=[1, 2],
        candidates=["chat", "trade"],
        run_epoch="epoch-1",
    )
    base.update(kw)
    return TurnRequest.model_validate(base)


# --- output validation: format-valid JSON is not trusted -------------------

def test_validate_rejects_unknown_intent():
    with pytest.raises(ValueError, match="bad_intent"):
        _validate_output({"say": "你好", "intent": "take_over_world", "target_event": 0}, _req())


def test_validate_rejects_unknown_event():
    with pytest.raises(ValueError, match="unknown_event"):
        _validate_output({"say": "你好", "intent": "idle", "target_event": 999}, _req())


def test_validate_rejects_illegal_choice():
    with pytest.raises(ValueError, match="bad_choice"):
        _validate_output(
            {"say": "你好", "intent": "idle", "target_event": 0, "choice_id": "attack"}, _req()
        )


def test_validate_rejects_unknown_basis():
    with pytest.raises(ValueError, match="unknown_basis"):
        _validate_output(
            {"say": "你好", "intent": "idle", "target_event": 0, "basis_refs": ["777"]}, _req()
        )


def test_validate_accepts_clean_output():
    clean = _validate_output(
        {
            "say": "今天花开得不错。",
            "intent": "chat",
            "target_event": 1,
            "choice_id": "chat",
            "basis_refs": ["1"],
        },
        _req(),
    )
    assert clean["target_event"] == 1 and clean["choice_id"] == "chat"


def test_intent_whitelist_mirrors_godot_registry():
    """The two sides must agree, or a good line dies as bad_intent.

    Mirror of NpcRegistry.INTENTS in game/npcs/registry.gd. Update both in the
    same commit."""
    assert ALLOWED_INTENTS == {
        "chat",
        "answer",
        "praise",
        "warn",
        "ask_help",
        "trade",
        "refuse",
        "idle",
    }


# --- plan mode --------------------------------------------------------------

def _plan_req(**kw) -> TurnRequest:
    base = dict(
        request_id="p1",
        turn_id="t1",
        npc_id="gardener",
        rendered_system_prompt="你是阿禾。",
        player_text="",
        mode="plan",
        goal_ids=["work", "rest"],
        places=["home", "work"],
        actions=["move", "tag", "say", "wait", "rest", "water"],
        max_steps=8,
        max_tokens=420,
    )
    base.update(kw)
    return TurnRequest.model_validate(base)


def test_plan_schema_uses_godot_whitelists():
    schema = plan_schema(_plan_req())
    step_props = schema["properties"]["steps"]["items"]["properties"]
    assert schema["properties"]["goal"]["enum"] == ["work", "rest"]
    assert step_props["place"]["enum"] == ["home", "work"]
    assert step_props["action"]["enum"] == ["move", "tag", "say", "wait", "rest", "water"]
    assert schema["properties"]["steps"]["maxItems"] == 8


def test_plan_validate_accepts_and_normalises():
    clean = _validate_plan_output(
        {
            "goal": "work",
            "steps": [
                {"stage": "准备", "action": "move", "place": "work"},
                {"action": "say", "text": "先把这块地收拾好。\n今天不歇。"},
                {"action": "wait", "minutes": 900},
            ],
        },
        _plan_req(),
    )
    assert clean["goal"] == "work" and len(clean["steps"]) == 3
    # newline folded, wait clamped to the Godot cap
    assert clean["steps"][1]["text"] == "先把这块地收拾好。 今天不歇。"
    assert clean["steps"][2]["minutes"] == MAX_PLAN_WAIT


def test_plan_validate_rejects_unknown_action():
    with pytest.raises(ValueError, match="step_0_action"):
        _validate_plan_output({"goal": "work", "steps": [{"action": "dance"}]}, _plan_req())


def test_plan_validate_rejects_unknown_place():
    with pytest.raises(ValueError, match="step_0_place"):
        _validate_plan_output(
            {"goal": "work", "steps": [{"action": "move", "place": "moon"}]}, _plan_req()
        )


def test_plan_validate_rejects_too_many_steps():
    steps = [{"action": "wait", "minutes": 1}] * 9
    with pytest.raises(ValueError, match="too_many_steps"):
        _validate_plan_output({"goal": "work", "steps": steps}, _plan_req())


def test_plan_validate_unknown_goal_falls_back_to_rules_choice():
    clean = _validate_plan_output(
        {"goal": "conquer_island", "steps": [{"action": "wait", "minutes": 5}]}, _plan_req()
    )
    assert clean["goal"] == "" and clean["steps"]


def test_offline_plan_round_trip():
    out = asyncio.run(TurnService(_settings()).submit(_plan_req()))
    assert out.status == "succeeded" and out.source == "offline"
    assert out.goal == "work" and len(out.steps) == 2
    assert out.say == ""


def test_messages_dedup_godot_prompt_rules():
    """Issue #217: Python side must not duplicate Godot system prompt sections."""
    dlg_msgs = _build_messages(_req(include_suggested_replies=True))
    dlg_user = dlg_msgs[1].get_content_blocks()[0].text
    assert "【说话感觉】" not in dlg_user
    assert "suggested_replies" not in dlg_user

    plan_msgs = _build_plan_messages(_plan_req())
    plan_user = plan_msgs[1].get_content_blocks()[0].text
    assert "可选 goal" not in plan_user
    assert "可用地点 place" not in plan_user
    assert "可用 action" in plan_user


def test_ws_plan_result_carries_steps(tmp_path):
    with TestClient(create_app(_settings(root=tmp_path))) as c:
        with c.websocket_connect("/agent/ws", headers=HEADERS) as ws:
            msg = _plan_req(request_id="p2").model_dump(mode="json")
            msg["type"] = "submit"
            ws.send_json(msg)
            assert ws.receive_json()["type"] == "accepted"
            result = ws.receive_json()
            assert result["status"] == "succeeded" and result["goal"] == "work"
            assert [s["action"] for s in result["steps"]] == ["move", "wait"]


# --- generation core --------------------------------------------------------

def test_offline_valid_reply():
    out = asyncio.run(TurnService(_settings()).submit(_req()))
    assert out.status == "succeeded" and out.source == "offline" and out.say


def test_offline_wrong_intent_rejected():
    out = asyncio.run(TurnService(_settings("wrong_intent")).submit(_req()))
    assert out.status == "fallback" and out.error_code == "invalid_model_output"


def test_offline_invalid_json_fallback():
    out = asyncio.run(TurnService(_settings("invalid_json")).submit(_req()))
    assert out.status == "fallback"


def test_offline_timeout_fallback():
    out = asyncio.run(TurnService(_settings("timeout")).submit(_req()))
    assert out.status == "fallback" and out.error_code == "model_timeout"


def test_strict_mode_no_fallback():
    req = _req(allow_fallback=False)
    out = asyncio.run(TurnService(_settings("wrong_intent")).submit(req))
    assert out.status == "rejected" and out.say == ""


def test_classify_error():
    assert classify_error(TimeoutError()) == "model_timeout"
    assert classify_error(ValueError("x")) == "invalid_model_output"


# --- WS + HTTP API ----------------------------------------------------------

HEADERS = {"sec-websocket-protocol": "island-agent, local-npc-lab"}


def test_health_and_http_turn():
    with TestClient(create_app(_settings())) as c:
        assert c.get("/health").json()["world_owner"] == "godot"
        r = c.post(
            "/agent/turn",
            json=_req().model_dump(mode="json"),
        )
        assert r.status_code == 200 and r.json()["status"] == "succeeded"


def test_ws_ping_and_submit(tmp_path):
    with TestClient(create_app(_settings(root=tmp_path))) as c:
        with c.websocket_connect("/agent/ws", headers=HEADERS) as ws:
            ws.send_json({"type": "ping"})
            assert ws.receive_json() == {"type": "pong"}
            msg = _req().model_dump(mode="json")
            msg["type"] = "submit"
            ws.send_json(msg)
            assert ws.receive_json()["type"] == "accepted"
            result = ws.receive_json()
            assert result["type"] == "result" and result["status"] == "succeeded"


def test_ws_auth_frame_for_godot(tmp_path):
    with TestClient(create_app(_settings(root=tmp_path))) as c:
        with c.websocket_connect("/agent/ws") as ws:
            assert ws.receive_json()["type"] == "auth_required"
            ws.send_json({"type": "ping"})
            assert ws.receive_json()["error_code"] == "unauthorized"
            ws.send_json({"type": "auth", "token": "local-npc-lab"})
            assert ws.receive_json()["type"] == "auth_ok"
            ws.send_json({"type": "ping"})
            assert ws.receive_json() == {"type": "pong"}


def test_ws_submit_idempotent(tmp_path):
    with TestClient(create_app(_settings(root=tmp_path))) as c:
        with c.websocket_connect("/agent/ws", headers=HEADERS) as ws:
            msg = _req().model_dump(mode="json")
            msg["type"] = "submit"
            ws.send_json(msg)
            assert ws.receive_json()["type"] == "accepted"
            first = ws.receive_json()
            ws.send_json(msg)
            second = ws.receive_json()
            assert first["type"] == second["type"] == "result"
            assert first["request_id"] == second["request_id"]


def test_dynamic_story_options_schema_and_validation():
    from island_agent.core.schemas import dialogue_schema
    from island_agent.core.turns import _validate_output

    req = _req(
        option_actions=[
            {"id": "v4_food_eat", "meaning": "接过浆果并吃一颗"},
            {"id": "v4_food_skip", "meaning": "不吃浆果，直接去找落脚点"},
        ]
    )
    schema = dialogue_schema(req)
    assert "options" in schema["properties"]
    assert schema["properties"]["options"]["items"]["properties"]["id"]["enum"] == [
        "v4_food_eat",
        "v4_food_skip",
    ]
    cleaned = _validate_output(
        {
            "say": "不吃果子也行，我先替你收着，咱们直接去找落脚点。",
            "intent": "chat",
            "target_event": 0,
            "options": [
                {"id": "v4_food_skip", "text": "那你先收着，直接去找落脚点"},
                {"id": "invented_action", "text": "凭空变出一万贝币"},
                {"id": "v4_food_eat", "text": "还是先尝一颗垫垫肚子"},
            ],
        },
        req,
    )
    assert [o["id"] for o in cleaned["options"]] == ["v4_food_skip", "v4_food_eat"]

    # Missing/invalid options must NOT discard a valid NPC say line.
    cleaned_empty = _validate_output(
        {
            "say": "不吃就不吃吧，我们先往前走。",
            "intent": "chat",
            "target_event": 0,
            "options": [{"id": "bad_id", "text": "非法动作"}],
        },
        req,
    )
    assert cleaned_empty["say"] == "不吃就不吃吧，我们先往前走。"
    assert cleaned_empty["options"] == []


def test_offline_dynamic_story_options_roundtrip():
    req = _req(
        option_actions=[
            {"id": "v4_food_skip", "meaning": "不吃浆果，直接去找落脚点"},
            {"id": "v4_food_eat", "meaning": "接过浆果并吃一颗"},
        ]
    )
    out = asyncio.run(TurnService(_settings()).submit(req))
    assert out.status == "succeeded"
    assert [o["id"] for o in out.options] == ["v4_food_skip", "v4_food_eat"]


def test_summary_mode_schema_and_roundtrip():
    from island_agent.core.schemas import MAX_SUMMARY_CHARS, summary_schema
    from island_agent.core.turns import _validate_summary_output

    schema = summary_schema()
    assert schema["properties"]["say"]["maxLength"] == MAX_SUMMARY_CHARS
    long_text = "约定明天一起种南瓜，" * 25
    cleaned = _validate_summary_output({"say": long_text, "intent": "idle", "target_event": 0})
    assert len(cleaned["say"]) == MAX_SUMMARY_CHARS
    assert cleaned["intent"] == "idle"
    assert cleaned["target_event"] == 0

    req = _req(mode="summary", player_text="房间：大肥鱼\n已有摘要：（无）\n新增待压缩对话：\n你：明天一起种南瓜")
    out = asyncio.run(TurnService(_settings()).submit(req))
    assert out.status == "succeeded"
    assert out.intent == "idle"
    assert len(out.say) > 0


def test_suggested_replies_schema_validation_and_roundtrip():
    from island_agent.core.schemas import MAX_SUGGESTED_REPLY_TEXT, dialogue_schema
    from island_agent.core.turns import _validate_output

    req = _req(include_suggested_replies=True)
    schema = dialogue_schema(req)
    assert "suggested_replies" in schema["properties"]
    assert schema["properties"]["suggested_replies"]["items"]["properties"]["style"]["enum"] == [
        "normal",
        "abstract",
    ]
    cleaned = _validate_output(
        {
            "say": "明天一起种南瓜吧！",
            "intent": "chat",
            "target_event": 0,
            "suggested_replies": [
                {"text": "懂了，你是南瓜大帝派来的", "style": "abstract"},
                {"text": "那明天几点去地头？", "style": "normal"},
                {"text": "需要我带海藻肥吗？", "style": "normal"},
                {"text": "那明天几点去地头？", "style": "normal"},
                {"text": "超长测试文案" * 10, "style": "normal"},
            ],
        },
        req,
    )
    sugs = cleaned["suggested_replies"]
    assert len(sugs) == 4
    assert [s["style"] for s in sugs[:3]] == ["normal", "normal", "abstract"]
    assert all(len(s["text"]) <= MAX_SUGGESTED_REPLY_TEXT for s in sugs)

    out = asyncio.run(TurnService(_settings()).submit(req))
    assert out.status == "succeeded"
    assert len(out.suggested_replies) == 3
    assert [s["style"] for s in out.suggested_replies] == ["normal", "normal", "abstract"]
