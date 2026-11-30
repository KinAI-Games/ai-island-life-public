# -*- coding: utf-8 -*-

"""Deterministic offline model for acceptance runs.

Implements ChatModelBase so it plugs into the same structured-output chain.
The mode is selected by server config only -- a WS submit can never choose it.
"""

from __future__ import annotations

import json
from typing import Any

from agentscope.credential import CredentialBase
from agentscope.message import Msg, TextBlock, ToolCallBlock
from agentscope.model import ChatModelBase, ChatResponse, FinishedReason, StructuredResponse

OFFLINE_REPLY = {
    "say": "聊完我可以带你过去。",
    "intent": "chat",
    "choice_id": None,
    "target_event": 0,
    "basis_refs": [],
}


class OfflineCredential(CredentialBase):
    type: str = "offline_credential"

    @classmethod
    def get_chat_model_class(cls):
        return OfflineChatModel


class OfflineChatModel(ChatModelBase):
    def __init__(self, mode: str = "valid_reply", **kwargs: Any) -> None:
        super().__init__(
            credential=OfflineCredential(),
            model="offline-script",
            parameters=self.Parameters(),
            stream=False,
            max_retries=0,
            retry_delay=0.0,
            context_size=kwargs.pop("context_size", 128000),
        )
        self.mode = mode

    async def _call_api(
        self,
        model_name: str,
        messages: list[Msg],
        tools: list[dict] | None = None,
        tool_choice: Any = None,
        **kwargs: Any,
    ) -> ChatResponse:
        if self.mode == "timeout":
            raise TimeoutError("offline model timeout (configured mode)")

        payload = dict(OFFLINE_REPLY)
        if self.mode == "invalid_json":
            text = "好的，我们这就去海边吧。"  # prose, deliberately not JSON
        elif self.mode == "wrong_intent":
            payload["intent"] = "unregistered-takeover"
            text = json.dumps(payload, ensure_ascii=False)
        else:
            text = json.dumps(payload, ensure_ascii=False)

        # When AgentScope asks for structured output it looks for a ToolCallBlock
        # named "generate_structured_output". Emit one so the same validation
        # path is exercised offline.
        if tools:
            block = ToolCallBlock(
                id="offline-tool",
                name="generate_structured_output",
                input=text if text.startswith("{") else json.dumps(OFFLINE_REPLY, ensure_ascii=False),
            )
            return ChatResponse(
                content=[block],
                is_last=True,
                finished_reason=FinishedReason.COMPLETED,
                metadata={"offline_mode": self.mode},
            )
        return ChatResponse(
            content=[TextBlock(text=text)],
            is_last=True,
            finished_reason=FinishedReason.COMPLETED,
            metadata={"offline_mode": self.mode},
        )

    async def generate_structured_output(
        self,
        messages: list[Msg],
        structured_model: Any,
        **kwargs: Any,
    ) -> StructuredResponse:
        """Offline path: skip tool selection but still validate against schema."""
        if self.mode == "timeout":
            raise TimeoutError("offline model timeout (configured mode)")
        if self.mode == "invalid_json":
            from agentscope.exception import StructuredOutputError

            raise StructuredOutputError("offline invalid_json mode")
        payload = _offline_payload(structured_model)
        if self.mode == "wrong_intent":
            payload["intent"] = "unregistered-takeover"
        return StructuredResponse(content=payload, metadata={"offline_mode": self.mode})


def _offline_payload(structured_model: Any) -> dict:
    """Deterministic output for the schema we were handed.

    A plan request carries a "steps" array, so return a two-step plan built
    from its own enums instead of a line of dialogue -- otherwise every
    offline plan turn would be rejected and the rules fallback would be the
    only thing ever exercised.
    """
    if isinstance(structured_model, dict):
        props = structured_model.get("properties", {})
        if "steps" in props:
            item_props = props["steps"].get("items", {}).get("properties", {})
            goals = props.get("goal", {}).get("enum") or [""]
            actions = item_props.get("action", {}).get("enum") or ["wait"]
            places = item_props.get("place", {}).get("enum") or []
            steps: list[dict[str, Any]] = []
            if "move" in actions and places:
                steps.append({"stage": "走过去", "action": "move", "place": places[0]})
            if "wait" in actions:
                steps.append({"stage": "干一会儿", "action": "wait", "minutes": 20})
            if not steps:
                steps.append({"stage": "等待", "action": actions[0]})
            return {"goal": goals[0], "steps": steps}
        if "options" in props or "suggested_replies" in props:
            reply = dict(OFFLINE_REPLY)
            if "options" in props:
                opt_ids = props["options"].get("items", {}).get("properties", {}).get("id", {}).get("enum") or []
                reply["options"] = [{"id": oid, "text": f"继续：{oid}"} for oid in opt_ids[:2]]
            if "suggested_replies" in props:
                reply["suggested_replies"] = [
                    {"text": "好呀，那我们现在就去！", "style": "normal"},
                    {"text": "路上需要顺便带点什么吗？", "style": "normal"},
                    {"text": "走起，今天我是海岛卷王", "style": "abstract"},
                ]
            return reply
    return dict(OFFLINE_REPLY)
