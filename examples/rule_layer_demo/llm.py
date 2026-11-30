"""Optional model call for the demo (stdlib only).

If DEMO_LLM_ENDPOINT is set (a full OpenAI-compatible /v1/chat/completions URL,
e.g. a local vLLM / llama.cpp / Ollama server), the model is asked to pick one
whitelisted action and write one line in character. Otherwise a scripted
fallback is used, so the demo always runs offline.

The model output is DATA: it is parsed, then validated by the rule layer.
It can never write world state directly.
"""
from __future__ import annotations

import json
import os
import urllib.request
from typing import Any

FALLBACK_LINES = {
    "follow_me": "走呀走呀，正好去看看你的田！",
    "stop_follow": "行，那我真走了！哼。",
    "refuse": "我现在不想帮你，你先想想自己说了什么。",
    "help_farm": "交给我吧，我去浇水！",
    "relay_message": "好，我这就去帮你带话。",
    "chat": "嗯嗯，我在听呢。",
}


def _fallback(allowed: list[str], intent: str) -> dict[str, str]:
    wanted = {"follow": "follow_me", "farm": "help_farm", "relay": "relay_message",
              "stop_follow": "stop_follow"}.get(intent, "chat")
    choice = wanted if wanted in allowed else ("refuse" if intent != "chat" else "chat")
    return {"choice_id": choice, "say": FALLBACK_LINES[choice]}


def propose(persona: dict[str, Any], facts: dict[str, Any], context: list[str],
            player_text: str, intent: str, allowed: list[str]) -> tuple[dict[str, str], str]:
    """Return ({"choice_id","say"}, source) where source is "llm" or "fallback"."""
    endpoint = os.getenv("DEMO_LLM_ENDPOINT", "").strip()
    if not endpoint:
        return _fallback(allowed, intent), "fallback"
    system = (
        f"你是{persona['name']}。{persona['persona']}\n"
        f"当前事实（以此为准，不得编造）：{json.dumps(facts, ensure_ascii=False)}\n"
        f"你知道的事：{json.dumps(context, ensure_ascii=False)}\n"
        f"只能从这些动作里选一个：{allowed}。只输出 JSON：{{\"choice_id\":...,\"say\":...}}，"
        "say 不超过 40 字，不要说出动作结果以外的承诺。"
    )
    body = json.dumps({
        "model": os.getenv("DEMO_LLM_MODEL", "local-model"),
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": player_text}],
        "temperature": 0.7,
        "max_tokens": 120,
    }).encode("utf-8")
    req = urllib.request.Request(endpoint, data=body, headers={
        "Content-Type": "application/json",
        "Authorization": f"Bearer {os.getenv('DEMO_LLM_KEY', 'none')}",
    })
    try:
        with urllib.request.urlopen(req, timeout=float(os.getenv("DEMO_LLM_TIMEOUT", "15"))) as r:
            text = json.loads(r.read())["choices"][0]["message"]["content"]
        start, end = text.find("{"), text.rfind("}")
        data = json.loads(text[start:end + 1])
        return {"choice_id": str(data.get("choice_id", "")), "say": str(data.get("say", ""))[:80]}, "llm"
    except Exception as exc:  # timeout / bad JSON / network: never block the game loop
        print(f"  (model call failed: {type(exc).__name__}; using fallback)")
        return _fallback(allowed, intent), "fallback"
