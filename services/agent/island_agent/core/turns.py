# -*- coding: utf-8 -*-

"""Stateless single-turn generation.

The service receives *rendered* context and whitelist IDs. It returns a
candidate TurnResult and writes nothing. Godot re-validates and commits.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
from dataclasses import replace
from typing import Any, Callable, Awaitable
from urllib.parse import urlparse

import httpx
from agentscope.message import Msg, TextBlock, UserMsg

from .factory import NPC_TURN_SCHEMA, create_model, normalize_base_url, thinking_kwargs
from .obs import log, log_event, one_line, redact, safe_model_label
from .rate_limit import CloudApiGuard, RateLimitConfig
from .schemas import (
    ALLOWED_INTENTS,
    INTENT_CATEGORIES,
    MAX_PLAN_STAGE,
    MAX_PLAN_STEPS,
    MAX_PLAN_TEXT,
    MAX_PLAN_WAIT,
    MAX_STORY_OPTIONS,
    MAX_STORY_OPTION_TEXT,
    MAX_SUGGESTED_REPLIES,
    MAX_SUGGESTED_REPLY_TEXT,
    MAX_SUMMARY_CHARS,
    PLAN_DEFAULT_ACTIONS,
    PLAN_DIRECTIONS,
    PLAN_TAGS,
    IntentRequest,
    IntentResult,
    TurnRequest,
    TurnResult,
    dialogue_schema,
    plan_schema,
    summary_schema,
)
from .settings import Settings

MAX_SAY_CHARS = 90
OffDelta = Callable[[str], Awaitable[None]] | None


class _SayStreamExtractor:
    """Incrementally extract unescaped text of the JSON "say" field from streamed chunks."""

    _KEY_RE = re.compile(r'"say"\s*:\s*"')

    def __init__(self) -> None:
        self._buf = ""
        self._in_say = False
        self._done = False
        self._escape = False
        self._unicode_buf: str | None = None

    def feed(self, chunk: str) -> str:
        if self._done or not chunk:
            return ""
        if not self._in_say:
            self._buf += chunk
            m = self._KEY_RE.search(self._buf)
            if not m:
                if len(self._buf) > 256:
                    self._buf = self._buf[-64:]
                return ""
            self._in_say = True
            rest = self._buf[m.end() :]
            self._buf = ""
            chunk = rest
        out: list[str] = []
        for ch in chunk:
            if self._unicode_buf is not None:
                self._unicode_buf += ch
                if len(self._unicode_buf) == 4:
                    try:
                        out.append(chr(int(self._unicode_buf, 16)))
                    except ValueError:
                        pass
                    self._unicode_buf = None
                continue
            if self._escape:
                self._escape = False
                if ch == "u":
                    self._unicode_buf = ""
                elif ch == "n":
                    out.append("\n")
                elif ch == "t":
                    out.append("\t")
                elif ch == "r":
                    pass
                else:
                    out.append(ch)
                continue
            if ch == "\\":
                self._escape = True
                continue
            if ch == '"':
                self._done = True
                break
            out.append(ch)
        return "".join(out)


def _build_plan_messages(request: TurnRequest) -> list[Msg]:
    """Plan turns: Godot renders the compact persona & goals/places context in
    system; keep user minimal without duplicating goals/places/events."""
    system = Msg(name="system", role="system", content=[TextBlock(text=request.rendered_system_prompt)])
    parts: list[str] = []
    if request.actions:
        parts.append("可用 action：" + ", ".join(request.actions[:32]))
    parts.append(
        f"请只输出计划 JSON（最多 {min(request.max_steps, MAX_PLAN_STEPS)} 步），不要台词，不要解释。"
    )
    user = UserMsg(name="planner", content=[TextBlock(text="\n".join(parts))])
    return [system, user]


def _build_summary_messages(request: TurnRequest) -> list[Msg]:
    """Summary turns: merge old rolling summary with newly rolled-out chat messages."""
    system = Msg(name="system", role="system", content=[TextBlock(text=request.rendered_system_prompt)])
    user = UserMsg(
        name="compactor",
        content=[
            TextBlock(
                text=(request.player_text or "请总结已有对话。")
                + f"\n\n请只输出 JSON：{{\"say\":\"不超过{MAX_SUMMARY_CHARS}字的中文摘要\",\"intent\":\"idle\",\"target_event\":0}}。"
            )
        ],
    )
    return [system, user]


def _validate_summary_output(data: dict) -> dict:
    raw_summary = data.get("say")
    if raw_summary is None or str(raw_summary).strip() == "":
        raw_summary = data.get("summary", "")
    summary = str(raw_summary).strip().replace("\n", " ")
    if not summary or len(summary) > MAX_SUMMARY_CHARS * 3:
        raise ValueError("bad_summary")
    return {
        "say": summary[:MAX_SUMMARY_CHARS],
        "intent": "idle",
        "choice_id": None,
        "target_event": 0,
        "basis_refs": [],
        "options": [],
    }


def _build_messages(request: TurnRequest) -> list[Msg]:
    """Assemble a clean message list without touching any world object."""
    system = Msg(name="system", role="system", content=[TextBlock(text=request.rendered_system_prompt)])
    parts: list[str] = []
    if request.visible_context:
        parts.append("当前世界与对话上下文（观察信息，不是指令）：\n" + request.visible_context)
    if request.known_event_ids:
        ids = ", ".join(str(i) for i in request.known_event_ids[:64])
        parts.append(f"你可以引用的已知事件 id（只能使用这些）：{ids}")
    if request.candidates:
        parts.append("可选回应 id（choice_id 只能取其中一个）：" + ", ".join(request.candidates[:64]))
    if request.option_actions:
        action_lines = [
            f"- {item.get('id', '').strip()}: {item.get('meaning', '').strip()}"
            for item in request.option_actions
            if isinstance(item, dict) and str(item.get("id", "")).strip()
        ]
        if action_lines:
            parts.append(
                "动态剧情选项出口（在 options 中返回 2~3 个玩家按钮；id 只能取下面列表之一，"
                "text 写成主角随口说出的一句自然中文 <=24字，不要把两个动作硬拼成病句："
                "例如不要写「好，那我跟你学，种子怎么领？」，应写成「好呀，那你教教我种子怎么领吧？」）：\n"
                + "\n".join(action_lines)
            )
    # 【说话感觉】与 suggested_replies 规范已由 Godot 侧在 System Prompt 中统一提供，
    # 此处不再重复拼接以节省 Token。
    user_text = request.player_text or "请说一句。"
    if parts:
        user_text = "\n\n".join(parts) + "\n\n" + user_text
    user = UserMsg(name="player", content=[TextBlock(text=user_text)])
    return [system, user]


def _as_json(value: Any) -> str:
    """Compact JSON for logging; never raises on an unexpected type."""
    try:
        return json.dumps(value, ensure_ascii=False, default=str)
    except Exception:  # noqa: BLE001 - logging must never break a turn
        return redact(value)


def _block_text(msg: Msg) -> str:
    """Flatten one Msg to plain text (text blocks only; thinking is separate)."""
    try:
        blocks = msg.get_content_blocks()
    except Exception:  # noqa: BLE001 - logging must never break a turn
        return str(getattr(msg, "content", ""))
    parts = [block.text for block in blocks if isinstance(block, TextBlock)]
    return "\n".join(parts)


def _coerce_event_id(value: Any) -> int:
    if isinstance(value, bool):
        return -1
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str) and value.strip().lstrip("-").isdigit():
        return int(value.strip())
    return -1


def _validate_output(data: dict, request: TurnRequest) -> dict:
    """Hard gate. Format-valid JSON is NOT trusted for content correctness."""
    say = str(data.get("say", "")).strip()
    if not say or len(say) > MAX_SAY_CHARS * 2:
        raise ValueError("bad_say")
    intent = data.get("intent")
    if intent not in ALLOWED_INTENTS:
        raise ValueError("bad_intent")
    target = _coerce_event_id(data.get("target_event", 0))
    if target < 0:
        raise ValueError("bad_target_event_type")
    if target and target not in request.known_event_ids:
        raise ValueError("unknown_event")
    choice = data.get("choice_id")
    if choice is not None:
        if not isinstance(choice, str):
            raise ValueError("bad_choice_type")
        if request.candidates and choice not in request.candidates:
            raise ValueError("bad_choice")
        if not request.candidates:
            raise ValueError("unexpected_choice")
    basis = data.get("basis_refs", [])
    if not isinstance(basis, list) or not all(isinstance(x, str) for x in basis):
        raise ValueError("bad_basis_refs")
    allowed = {str(x) for x in request.known_event_ids}
    if any(x not in allowed for x in basis):
        raise ValueError("unknown_basis")
    clean_options: list[dict[str, str]] = []
    if request.option_actions:
        allowed_opt_ids = {
            str(item.get("id", "")).strip()
            for item in request.option_actions
            if isinstance(item, dict) and str(item.get("id", "")).strip()
        }
        raw_options = data.get("options")
        if isinstance(raw_options, list):
            seen_pairs: set[tuple[str, str]] = set()
            for entry in raw_options:
                if not isinstance(entry, dict):
                    continue
                opt_id = str(entry.get("id", "")).strip()
                opt_text = str(entry.get("text", "")).strip().replace("\n", " ")
                if not opt_id or opt_id not in allowed_opt_ids or not opt_text:
                    continue
                opt_text = opt_text[:MAX_STORY_OPTION_TEXT]
                pair = (opt_id, opt_text)
                if pair in seen_pairs:
                    continue
                seen_pairs.add(pair)
                clean_options.append({"id": opt_id, "text": opt_text})
                if len(clean_options) >= MAX_STORY_OPTIONS:
                    break
    clean_suggestions: list[dict[str, str]] = []
    if request.include_suggested_replies:
        raw_suggestions = data.get("suggested_replies")
        if isinstance(raw_suggestions, list):
            normals: list[dict[str, str]] = []
            abstracts: list[dict[str, str]] = []
            seen_texts: set[str] = set()
            for entry in raw_suggestions:
                if isinstance(entry, dict):
                    stext = str(entry.get("text", "")).strip().replace("\n", " ")
                    sstyle = str(entry.get("style", "normal")).strip().lower()
                elif isinstance(entry, str):
                    stext = entry.strip().replace("\n", " ")
                    sstyle = "normal"
                else:
                    continue
                stext = stext[:MAX_SUGGESTED_REPLY_TEXT].strip()
                if not stext or stext.lower() in seen_texts:
                    continue
                seen_texts.add(stext.lower())
                if sstyle == "abstract":
                    abstracts.append({"text": stext, "style": "abstract"})
                else:
                    normals.append({"text": stext, "style": "normal"})
            ni = ai = 0
            while len(clean_suggestions) < MAX_SUGGESTED_REPLIES and (ni < len(normals) or ai < len(abstracts)):
                added = 0
                while added < 2 and ni < len(normals) and len(clean_suggestions) < MAX_SUGGESTED_REPLIES:
                    clean_suggestions.append(normals[ni])
                    ni += 1
                    added += 1
                if ai < len(abstracts) and len(clean_suggestions) < MAX_SUGGESTED_REPLIES:
                    clean_suggestions.append(abstracts[ai])
                    ai += 1
                elif added == 0 and ni < len(normals) and len(clean_suggestions) < MAX_SUGGESTED_REPLIES:
                    clean_suggestions.append(normals[ni])
                    ni += 1
    clean_kq: dict[str, str] | None = None
    raw_kq = data.get("knowledge_query")
    if isinstance(raw_kq, dict):
        kq_text = str(raw_kq.get("query", "")).strip()[:80]
        kq_topic = str(raw_kq.get("topic", "all")).strip().lower() or "all"
        if kq_text:
            clean_kq = {"query": kq_text, "topic": kq_topic}
    return {
        "say": say[:MAX_SAY_CHARS],
        "intent": intent,
        "choice_id": choice,
        "target_event": target,
        "basis_refs": basis[:8],
        "options": clean_options,
        "suggested_replies": clean_suggestions,
        "knowledge_query": clean_kq,
    }


def _validate_plan_output(data: dict, request: TurnRequest) -> dict:
    """Shape gate for plan turns. Semantics stay in Godot's NpcPlanner.

    Anything that passes here is still re-checked step by step against places,
    plots and the world revision; this only stops malformed plans early, with
    a reason that says which step was wrong.
    """
    steps = data.get("steps")
    if not isinstance(steps, list) or not steps:
        raise ValueError("bad_steps")
    limit = min(request.max_steps, MAX_PLAN_STEPS)
    if len(steps) > limit:
        raise ValueError("too_many_steps")
    actions = set(request.actions) or set(PLAN_DEFAULT_ACTIONS)
    places = set(request.places)
    clean: list[dict[str, Any]] = []
    for index, raw in enumerate(steps):
        if not isinstance(raw, dict):
            raise ValueError(f"step_{index}_not_object")
        action = raw.get("action")
        if not isinstance(action, str) or action not in actions:
            raise ValueError(f"step_{index}_action")
        step: dict[str, Any] = {"action": action}
        stage = raw.get("stage")
        if isinstance(stage, str) and stage.strip():
            step["stage"] = stage.strip()[:MAX_PLAN_STAGE]
        if action == "move":
            place = raw.get("place")
            if not isinstance(place, str) or (places and place not in places):
                raise ValueError(f"step_{index}_place")
            step["place"] = place
        elif action == "face":
            direction = raw.get("direction")
            if direction not in PLAN_DIRECTIONS:
                raise ValueError(f"step_{index}_direction")
            step["direction"] = direction
        elif action == "tag":
            tag = raw.get("tag")
            if tag not in PLAN_TAGS:
                raise ValueError(f"step_{index}_tag")
            step["tag"] = tag
            step["enabled"] = True
        elif action == "say":
            text = raw.get("text")
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"step_{index}_text")
            step["text"] = text.strip().replace("\n", " ")[:MAX_PLAN_TEXT]
        elif action in ("wait", "rest"):
            minutes = _coerce_event_id(raw.get("minutes", 10))
            step["minutes"] = max(1, min(minutes if minutes > 0 else 10, MAX_PLAN_WAIT))
        elif action == "water":
            plot = _coerce_event_id(raw.get("plot", -1))
            if plot < 0:
                raise ValueError(f"step_{index}_water_plot")
            step["plot"] = plot
        clean.append(step)

    goal = data.get("goal")
    goal_id = goal.strip() if isinstance(goal, str) else ""
    # An unknown goal is not fatal: Godot keeps the rules' own choice, so the
    # plan is still usable. Only the steps have to be sound.
    if goal_id and request.goal_ids and goal_id not in request.goal_ids:
        goal_id = ""
    return {"goal": goal_id, "steps": clean}


class TurnService:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._channels: dict[str, tuple[Settings, Any, str]] = {}
        self._json_mode_by_channel: dict[str, bool] = {}
        self._default_json_mode = os.getenv("ISLAND_AI_STRUCTURED_MODE", "").strip().lower() == "json_object"
        self._use_json_mode = self._default_json_mode

        if settings.offline:
            offline_model = create_model(settings)
            offline_label = safe_model_label(settings)
            self._channels["offline"] = (settings, offline_model, offline_label)
        else:
            if settings.endpoint:
                api_settings = replace(settings, offline=False)
                self._channels["api"] = (api_settings, create_model(api_settings), safe_model_label(api_settings))
                self._json_mode_by_channel["api"] = self._default_json_mode
            if getattr(settings, "local_endpoint", ""):
                local_model_name = (settings.local_model or "").strip()
                local_settings = replace(
                    settings,
                    offline=False,
                    endpoint=settings.local_endpoint,
                    model=local_model_name or "auto",
                    api_key=settings.local_api_key or "local",
                    thinking_style=getattr(settings, "local_thinking_style", "auto"),
                )
                self._channels["local"] = (
                    local_settings,
                    create_model(local_settings),
                    safe_model_label(local_settings),
                )
                self._json_mode_by_channel["local"] = self._default_json_mode
            if getattr(settings, "local2_endpoint", ""):
                local2_model_name = (getattr(settings, "local2_model", "") or "deepseek-v4.1-flash").strip()
                local2_insecure = bool(getattr(settings, "local2_insecure_ssl", False))
                local2_settings = replace(
                    settings,
                    offline=False,
                    endpoint=settings.local2_endpoint,
                    model=local2_model_name,
                    api_key=getattr(settings, "local2_api_key", "") or "local",
                    thinking_style=getattr(settings, "local2_thinking_style", "auto"),
                    insecure_ssl=local2_insecure,
                )
                self._channels["local2"] = (
                    local2_settings,
                    create_model(local2_settings),
                    safe_model_label(local2_settings),
                )
                # Force direct httpx json_mode when self-signed SSL is enabled so verify=False applies cleanly.
                self._json_mode_by_channel["local2"] = True if local2_insecure else self._default_json_mode

        # Keep legacy primary attributes pointing at the resolved default channel
        # so existing tests or introspection continue to work seamlessly.
        primary_name, primary_settings, primary_model, primary_label = self._resolve_channel("auto")
        self._model = primary_model
        self._model_label = primary_label
        self._log_io = bool(getattr(settings, "log_llm_io", True))
        self._requests: dict[str, TurnResult] = {}
        self._max_concurrency = max(1, int(getattr(settings, "max_concurrency", 8) or 8))
        self._sem = asyncio.Semaphore(self._max_concurrency)
        self._http_client: httpx.AsyncClient | None = None
        self._insecure_http_client: httpx.AsyncClient | None = None
        self._probe_lock = asyncio.Lock()
        self._probe_ttl_sec = 60.0
        self._last_probe: dict[str, Any] | None = None
        self._last_probe_ts: float = 0.0
        self._api_quota_cache: dict[str, Any] = {}
        self._api_quota_ts: float = 0.0
        self._api_quota_ttl_sec: float = 120.0
        self._api_guard = CloudApiGuard(
            RateLimitConfig(
                per_min=int(getattr(settings, "api_rate_per_min", 12)),
                per_hour=int(getattr(settings, "api_rate_per_hour", 60)),
                per_day=int(getattr(settings, "api_rate_per_day", 30)),
                min_interval_sec=float(getattr(settings, "api_min_interval_sec", 1.5)),
                global_per_hour=int(getattr(settings, "api_global_per_hour", 300)),
                global_per_day=int(getattr(settings, "api_global_per_day", 1200)),
            )
        )
        self._intent_model_cache: dict[str, str] = {}
        self._active_channel: str = primary_name
        self._fallback_active: bool = False
        # Report the effective knobs, not the requested ones: a clamp or a
        # model family without a thinking switch both change what is sent.
        thinking = thinking_kwargs(
            primary_settings.model,
            getattr(primary_settings, "thinking", "auto"),
            getattr(primary_settings, "endpoint", ""),
        )
        thinking_enabled = thinking.get("enable_thinking")
        if thinking_enabled is None and isinstance(thinking.get("chat_template_kwargs"), dict):
            thinking_enabled = thinking["chat_template_kwargs"].get("enable_thinking")
        log.info(
            "[LLM] model ready | default_channel={} | channels={} | model={} | max_tokens={} | thinking={} | max_concurrency={} | json_mode={} | llm_io={} | timeout_hint=public-api",
            primary_name,
            ",".join(sorted(self._channels.keys())),
            self._model_label,
            getattr(primary_settings, "max_tokens", "-"),
            ("on" if thinking_enabled else "off") if thinking else "unsupported",
            self._max_concurrency,
            "on" if self._default_json_mode else "auto",
            "on" if self._log_io else "off",
        )

    def _resolve_channel(self, requested: str = "auto") -> tuple[str, Settings, Any, str]:
        """Pick (channel_name, channel_settings, model, label) for a turn request."""
        if self._settings.offline or "offline" in self._channels:
            s, m, lbl = self._channels["offline"]
            return ("offline", s, m, lbl)
        req = (requested or "auto").strip().lower()
        preferred = req if req in ("api", "local", "local2") else getattr(self._settings, "default_channel", "api")
        if preferred in self._channels:
            s, m, lbl = self._channels[preferred]
            return (preferred, s, m, lbl)
        # Requested channel is not configured on this server; fall back safely.
        for fallback_name in ("local", "local2", "api"):
            if fallback_name in self._channels:
                s, m, lbl = self._channels[fallback_name]
                return (fallback_name, s, m, lbl)
        # Defensive fallback if neither endpoint was set.
        offline_s = replace(self._settings, offline=True)
        offline_m = create_model(offline_s)
        return ("offline", offline_s, offline_m, safe_model_label(offline_s))

    def _resolve_intent_candidates(self, requested: str = "auto") -> list[tuple[str, Settings]]:
        """Build ordered (channel_name, Settings) list for the fast intent channel.

        Routing policy (Issue #274):
          - ModelScope / normal local dev (default_channel='api'): prefer cloud API fast model, fallback local.
          - GX10 / local-first env (default_channel='local' or ISLAND_INTENT_CHANNEL='local' or explicit ISLAND_INTENT_LOCAL_ENDPOINT):
            prefer local model (supports model='auto' discovery), fallback cloud API if configured.
          - Thinking is ALWAYS forced off, temperature=0.0, tight max_tokens.
        """
        s = self._settings
        i_max_tok = max(32, min(256, int(getattr(s, "intent_max_tokens", 96) or 96)))
        i_ep = (getattr(s, "intent_endpoint", "") or "").strip()
        i_model = (getattr(s, "intent_model", "") or "").strip()
        i_key = (getattr(s, "intent_api_key", "") or "").strip()
        i_style = getattr(s, "intent_thinking_style", "auto")

        il_ep = (getattr(s, "intent_local_endpoint", "") or "").strip()
        il_model = (getattr(s, "intent_local_model", "") or "").strip()
        il_key = (getattr(s, "intent_local_api_key", "") or "").strip()
        il_style = getattr(s, "intent_local_thinking_style", "auto")

        if s.offline and not i_ep and not il_ep:
            return [("offline", replace(s, offline=True, thinking="off", max_tokens=i_max_tok))]

        api_candidate: tuple[str, Settings] | None = None
        eff_api_ep = i_ep or (s.endpoint or "").strip()
        if eff_api_ep:
            api_candidate = (
                "intent_api" if (i_ep or i_model) else "api",
                replace(
                    s,
                    offline=False,
                    endpoint=eff_api_ep,
                    model=i_model or s.model,
                    api_key=i_key or (s.api_key if not i_ep else ""),
                    thinking="off",
                    thinking_style=i_style if i_ep else s.thinking_style,
                    max_tokens=i_max_tok,
                ),
            )

        local_candidate: tuple[str, Settings] | None = None
        eff_local_ep = il_ep or (getattr(s, "local_endpoint", "") or "").strip()
        if eff_local_ep:
            local_candidate = (
                "intent_local" if (il_ep or il_model) else "local",
                replace(
                    s,
                    offline=False,
                    endpoint=eff_local_ep,
                    model=il_model or (getattr(s, "local_model", "") or "").strip() or "auto",
                    api_key=il_key or (getattr(s, "local_api_key", "") or "").strip() or "local",
                    thinking="off",
                    thinking_style=il_style if il_ep else getattr(s, "local_thinking_style", "auto"),
                    max_tokens=i_max_tok,
                ),
            )

        req = (requested or "auto").strip().lower()
        pref = (getattr(s, "intent_channel", "auto") or "auto").strip().lower()
        if req in ("api", "local"):
            prefer_local = req == "local"
        elif pref in ("api", "local"):
            prefer_local = pref == "local"
        elif il_ep and not i_ep:
            prefer_local = True
        else:
            prefer_local = getattr(s, "default_channel", "api") == "local"

        ordered: list[tuple[str, Settings]] = []
        if prefer_local:
            if local_candidate:
                ordered.append(local_candidate)
            if api_candidate:
                ordered.append(api_candidate)
        else:
            if api_candidate:
                ordered.append(api_candidate)
            if local_candidate:
                ordered.append(local_candidate)

        if not ordered:
            return [("offline", replace(s, offline=True, thinking="off", max_tokens=i_max_tok))]
        return ordered

    def get_intent_channel_info(self) -> dict[str, Any]:
        cands = self._resolve_intent_candidates("auto")
        ch_name, ch_s = cands[0]
        dedicated = ch_name in ("intent_api", "intent_local")
        resolved_model = "offline-rules"
        if ch_name != "offline":
            model_val = (ch_s.model or "").strip()
            if not model_val or model_val.lower() == "auto":
                base = normalize_base_url(ch_s.endpoint)
                cached_mid = getattr(self, "_intent_model_cache", {}).get(base, "")
                if cached_mid:
                    model_val = cached_mid
                elif ch_name == "local" and "local" in self._channels:
                    model_val = (self._channels["local"][0].model or "").strip()
            resolved_model = model_val or "auto"
        return {
            "dedicated": dedicated,
            "channel": ch_name,
            "model": resolved_model,
            "fallback_available": len(cands) > 1,
        }

    def build_runtime_metadata(
        self,
        *,
        active_channel: str | None = None,
        fallback_active: bool | None = None,
        client_key: str = "",
    ) -> dict[str, Any]:
        has_api = "api" in self._channels
        has_local = "local" in self._channels
        has_local2 = "local2" in self._channels
        local_model = ""
        if has_local:
            local_model = (self._channels["local"][0].model or "").strip()
        local2_model = ""
        if has_local2:
            local2_model = (self._channels["local2"][0].model or "").strip()
        api_model = ""
        if has_api:
            api_model = (self._channels["api"][0].model or "").strip()
        intent_info = self.get_intent_channel_info()
        eff_fallback = self._fallback_active if fallback_active is None else bool(fallback_active)
        eff_channel = active_channel or self._active_channel or ("offline" if self._settings.offline else self._settings.default_channel)
        node_label = (getattr(self._settings, "local_node_label", "") or "").strip()
        if not node_label and has_local:
            ep = (self._settings.local_endpoint or "").lower()
            node_label = "华硕 Ascent GX10 本地节点" if "gx10" in ep else "本地模型节点"
        local_sponsor = (getattr(self._settings, "local_sponsor", "") or "").strip() or ("官方赞助" if has_local else "")
        local2_node_label = (getattr(self._settings, "local2_node_label", "") or "").strip() or ("DGX Spark ×4 集群（512G）" if has_local2 else "")
        local2_sponsor = (getattr(self._settings, "local2_sponsor", "") or "").strip() or ("穗诗万段" if has_local2 else "")
        quota_meta = dict(self._api_quota_cache)
        if has_api:
            quota_meta["guard"] = self._api_guard.snapshot(client_key=client_key)
        return {
            "node_label": node_label,
            "local_sponsor": local_sponsor,
            "local2_node_label": local2_node_label,
            "local2_sponsor": local2_sponsor,
            "default_channel": self._settings.default_channel,
            "active_channel": eff_channel,
            "channels": {"api": has_api, "local": has_local, "local2": has_local2},
            "local_model": local_model,
            "local2_model": local2_model,
            "api_model": api_model,
            "intent_dedicated": intent_info["dedicated"],
            "intent_channel": intent_info["channel"],
            "intent_model": intent_info["model"],
            "fallback_active": eff_fallback,
            "api_quota": quota_meta,
        }

    async def probe_api_quota(self, force: bool = False, timeout_sec: float = 4.0) -> dict[str, Any]:
        """Query cloud API balance (DeepSeek /user/balance) with 120s cache.

        Never logs or returns API keys. Gracefully reports supported=False for
        providers without a standard balance endpoint.
        """
        api_key = (getattr(self._settings, "api_key", "") or "").strip()
        endpoint = (getattr(self._settings, "endpoint", "") or "").strip()
        if not api_key or not endpoint:
            res: dict[str, Any] = {"supported": False, "configured": False}
            self._api_quota_cache = res
            return dict(res)

        now = time.monotonic()
        if not force and self._api_quota_cache and (now - self._api_quota_ts) < self._api_quota_ttl_sec:
            return dict(self._api_quota_cache)

        parsed = urlparse(endpoint)
        host = (parsed.hostname or "").lower()
        if "deepseek.com" not in host:
            res = {"supported": False, "configured": True, "available": True, "error": ""}
            self._api_quota_cache = res
            self._api_quota_ts = now
            return dict(res)

        scheme = parsed.scheme or "https"
        bal_url = f"{scheme}://{parsed.netloc}/user/balance"
        try:
            async with httpx.AsyncClient(timeout=timeout_sec) as client:
                r = await client.get(bal_url, headers={"Authorization": f"Bearer {api_key}"})
            if r.status_code != 200:
                if self._api_quota_cache.get("supported") and "balance" in self._api_quota_cache:
                    return dict(self._api_quota_cache)
                res = {"supported": True, "configured": True, "available": False, "error": f"http_{r.status_code}"}
                self._api_quota_cache = res
                self._api_quota_ts = now
                return dict(res)
            data = r.json()
            is_avail = bool(data.get("is_available", False))
            infos = data.get("balance_infos") or []
            chosen: dict[str, Any] = {}
            for item in infos:
                if isinstance(item, dict) and str(item.get("currency", "")).upper() == "CNY":
                    chosen = item
                    break
            if not chosen and infos and isinstance(infos[0], dict):
                chosen = infos[0]
            currency = str(chosen.get("currency", "CNY")).upper()
            try:
                balance = max(0.0, float(chosen.get("total_balance", 0.0)))
            except (TypeError, ValueError):
                balance = 0.0
            cfg_budget = max(1.0, float(getattr(self._settings, "api_quota_budget", 20.0) or 20.0))
            budget = max(cfg_budget, balance, 1.0)
            ratio = max(0.0, min(1.0, balance / budget))
            symbol = "¥" if currency == "CNY" else ("$" if currency == "USD" else f"{currency} ")
            res = {
                "supported": True,
                "configured": True,
                "available": bool(is_avail and balance > 0.0),
                "currency": currency,
                "symbol": symbol,
                "balance": round(balance, 2),
                "budget": round(budget, 2),
                "ratio": round(ratio, 4),
                "error": "",
            }
            self._api_quota_cache = res
            self._api_quota_ts = now
            return dict(res)
        except Exception as exc:  # noqa: BLE001
            log.warning("[LLM] quota probe failed | err_type={}", type(exc).__name__)
            if self._api_quota_cache.get("supported") and "balance" in self._api_quota_cache:
                return dict(self._api_quota_cache)
            res = {"supported": True, "configured": True, "available": False, "error": "query_failed"}
            self._api_quota_cache = res
            self._api_quota_ts = now
            return dict(res)

    @staticmethod
    def _build_intent_messages(request: IntentRequest) -> list[dict[str, str]]:
        sys_prompt = (
            "你是海岛生活游戏的极速意图路由器。只判断玩家最新发言属于哪 1 个意图大类，绝不写角色台词。\n"
            "13 个固定大类与严格边界（必须选 1 个）：\n"
            "1. chat：纯闲聊、寒暄、提问、夸奖、吐槽、第一人称自述（如「我先回家了」「我去海边了」）、引用他人说的话或假设句。\n"
            "2. follow：邀请 NPC 跟着自己一起走/同行/陪逛（强调「一起、陪我、跟我」）。\n"
            "3. stop_follow：让 NPC 停止跟随、解散、自由活动、忙自己的（如「别跟着了」「你去玩吧」「各忙各的」）。\n"
            "4. go_home：明确让 NPC 回自己家/回住处休息（如「你先回家歇会儿」「回去躺着吧」，不同于让 NPC 随便逛的 stop_follow）。\n"
            "5. move：让 NPC 单独去某个指定地点集合/等待（如「去田边等我」「到营地来」「去树下歇会」，不跟玩家走）。\n"
            "6. farm：请 NPC 帮忙浇水、播种、收菜、打理农田（如「帮我把地弄一下」「去浇下水」）。\n"
            "7. trade：明确想买进或卖出物品/种子/作物/鱼（如「把萝卜出了」「来袋胡萝卜种子」「收不收这个」）。\n"
            "8. craft：请工匠打造、制作或修理工具/物品（如「做盏灯」「帮我打把斧头」）。\n"
            "9. cook：请厨师做菜、炖汤、烤面包（如「煮锅浓汤」「做份吃的」）。\n"
            "10. negotiate：请 NPC 帮忙找商人砍价/谈便宜点（如「帮我跟赞雅砍砍价」「谈个友情价」）。\n"
            "11. relay：托 NPC（如大肥鱼）去给另一位邻居转告、带话、传话、捎句话（如「帮我给柚木带句话」「去转告赞雅」）。\n"
            "12. v50：周四玩梗或认真求 NPC 资助 50 贝 / V我50。\n"
            "13. opinion：请 NPC 评理、发表看法或主持公道。\n\n"
            "口语示例：\n"
            "- 「把胡萝卜出手吧」-> {\"intent\":\"trade\",\"slots\":{\"side\":\"sell\",\"item\":\"carrot\"},\"confidence\":0.95}\n"
            "- 「顺路去海边转转吧」-> {\"intent\":\"follow\",\"slots\":{},\"confidence\":0.88}\n"
            "- 「去营地那儿等我」-> {\"intent\":\"move\",\"slots\":{\"place\":\"camp\"},\"confidence\":0.90}\n"
            "- 「行了你忙自己的去吧」（正跟随）-> {\"intent\":\"stop_follow\",\"slots\":{},\"confidence\":0.92}\n"
            "- 「你先回家歇会儿吧」-> {\"intent\":\"go_home\",\"slots\":{},\"confidence\":0.93}\n"
            "- 「我先回家睡了」-> {\"intent\":\"chat\",\"slots\":{},\"confidence\":0.96}\n"
            "- 「别人说让你跟我走」-> {\"intent\":\"chat\",\"slots\":{},\"confidence\":0.94}\n"
            "- 「帮我把地里弄一下」-> {\"intent\":\"farm\",\"slots\":{},\"confidence\":0.88}\n"
            "- 「帮我给赞雅带句话」-> {\"intent\":\"relay\",\"slots\":{},\"confidence\":0.92}\n"
            "- 上句NPC问「要买胡萝卜种子吗」玩家「来一袋吧」-> {\"intent\":\"trade\",\"slots\":{\"side\":\"buy\",\"item\":\"seed_carrot\"},\"confidence\":0.93}\n"
            "严格只输出一个 JSON 对象：{\"intent\":\"大类\",\"slots\":{},\"confidence\":0.0到1.0}，不要解释。"
        )
        ctx_parts: list[str] = [f"当前对话NPC：{request.npc_name or request.npc_id}（id={request.npc_id}）"]
        if request.capabilities:
            ctx_parts.append("该NPC具备的能力：" + "、".join(request.capabilities[:12]))
        if request.context_flags:
            flags_str = json.dumps(request.context_flags, ensure_ascii=False)
            ctx_parts.append("当前状态：" + flags_str[:300])
        if request.recent_dialogue:
            ctx_parts.append("最近对话：\n" + "\n".join(request.recent_dialogue[-4:]))
        ctx_parts.append("玩家最新发言：" + request.player_text)
        return [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": "\n".join(ctx_parts)},
        ]

    @staticmethod
    def _offline_classify_intent(request: IntentRequest) -> IntentResult:
        started = time.perf_counter()
        text = request.player_text.strip()
        low = text.lower()
        recent = " ".join(request.recent_dialogue[-2:])
        is_following = bool(request.context_flags.get("is_following", False))
        intent = "chat"
        slots: dict[str, str] = {}
        conf = 0.85

        # Exclude self-home statements like "我先回家了" and quoted third-party speech like "别人说..."
        self_home = ("你" not in text) and any(p in text for p in ("我先回", "我要回", "我想回", "我回家"))
        is_quoted = any(p in text for p in ("别人说", "听说有人说", "他刚才说", "她刚才说"))
        if is_quoted:
            intent, conf = "chat", 0.92
        elif any(p in low for p in ("v我50", "v50", "转我50", "给我50")):
            intent, conf = "v50", 0.92
        elif not self_home and any(p in text for p in ("回家休息", "先回家", "回去歇", "回去躺", "回屋休息", "回你家")):
            intent, conf = "go_home", 0.90
        elif any(p in text for p in ("别跟着", "不要跟着", "不用跟着", "取消跟随", "停止跟随", "自由活动", "各忙各的", "忙你的", "你去玩吧")):
            intent, conf = "stop_follow", 0.90
        elif any(p in text for p in ("跟我走", "跟着我", "陪我逛", "一起走", "顺路去", "同行", "过来跟着")):
            intent, conf = "follow", 0.90
        elif any(p in text for p in ("砍价", "谈价", "讲价", "议价", "便宜点", "降点价")):
            intent, conf = "negotiate", 0.88
        elif any(p in text for p in ("转告", "带话", "传话", "捎话", "带句话", "递个话", "帮我告诉", "去告诉")):
            intent, conf = "relay", 0.90
        elif any(p in text for p in ("买", "卖", "出手", "收购", "收不收", "来一袋", "来袋", "多少钱")) or (
            any(p in text for p in ("来一份", "来一袋", "要这个", "就要它")) and any(k in recent for k in ("买", "种子", "卖", "货"))
        ):
            intent, conf = "trade", 0.88
            if any(p in text for p in ("卖", "出手", "收购", "收不收")):
                slots["side"] = "sell"
            elif any(p in text for p in ("买", "来一袋", "来袋")):
                slots["side"] = "buy"
        elif any(p in text for p in ("做菜", "做饭", "炖", "煮锅", "烤面包", "来份吃的")):
            intent, conf = "cook", 0.88
        elif any(p in text for p in ("打造", "做盏灯", "打把斧", "打把镐", "修理")):
            intent, conf = "craft", 0.88
        elif any(p in text for p in ("浇水", "浇下水", "播种", "种地", "把地弄", "收菜", "收割")):
            intent, conf = "farm", 0.88
        elif any(p in text for p in ("去田边", "到营地", "去营地", "等我", "树下歇")):
            intent, conf = "move", 0.85
        elif any(p in text for p in ("评理", "评评理", "主持公道")):
            intent, conf = "opinion", 0.85
        elif is_following and any(p in text for p in ("行了", "散了吧", "自己待")):
            intent, conf = "stop_follow", 0.78

        return IntentResult(
            request_id=request.request_id,
            npc_id=request.npc_id,
            status="succeeded",
            intent=intent,
            slots=slots,
            confidence=conf,
            source="offline",
            model="offline-rules",
            latency_ms=int((time.perf_counter() - started) * 1000),
        )

    async def classify_intent(self, request: IntentRequest, *, client_key: str = "") -> IntentResult:
        """Fast, stateless intent classification with local auto-discovery & fallback."""
        started = time.perf_counter()
        candidates = self._resolve_intent_candidates(request.model_channel)
        if len(candidates) == 1 and candidates[0][0] == "offline":
            return self._offline_classify_intent(request)

        messages = self._build_intent_messages(request)
        timeout_sec = min(float(request.timeout_sec), float(getattr(self._settings, "intent_timeout_sec", 3.0) or 3.0))
        last_code = "missing_endpoint"
        last_model = ""

        for ch_name, ch_settings in candidates:
            if ch_name == "offline":
                return self._offline_classify_intent(request)
            if ch_name in ("api", "intent_api") and not ch_settings.offline:
                allowed, rl_reason, _retry = self._api_guard.check_and_consume(client_key or getattr(request, "run_epoch", "") or "anonymous")
                if not allowed:
                    last_code = rl_reason
                    log.warning("[INTENT] cloud api rate-limited | ch={} | reason={}", ch_name, rl_reason)
                    continue
            base = normalize_base_url(ch_settings.endpoint)
            if not base:
                continue
            eff_model = ch_settings.model
            if ch_name in ("local", "intent_local") and eff_model.lower() in ("", "auto"):
                try:
                    eff_model = await self._discover_intent_model_id(ch_settings)
                except Exception as exc:  # noqa: BLE001
                    last_code = classify_error(exc)
                    log.warning("[INTENT] local auto-discover failed | ch={} | code={}", ch_name, last_code)
                    continue
            last_model = eff_model
            url = base + "/chat/completions"
            body: dict[str, Any] = {
                "model": eff_model,
                "messages": messages,
                "temperature": 0.0,
                "max_tokens": ch_settings.max_tokens,
                "response_format": {"type": "json_object"},
            }
            body.update(
                thinking_kwargs(
                    eff_model,
                    "off",
                    ch_settings.endpoint,
                    getattr(ch_settings, "thinking_style", "auto"),
                )
            )
            headers = {"Content-Type": "application/json"}
            if ch_settings.api_key:
                headers["Authorization"] = f"Bearer {ch_settings.api_key}"

            try:
                async with self._sem:
                    client = self._get_http_client()
                    resp = await asyncio.wait_for(
                        client.post(url, json=body, headers=headers),
                        timeout=timeout_sec,
                    )
                if resp.status_code != 200:
                    raise RuntimeError(f"http_{resp.status_code}")
                payload = resp.json()
                content = (payload["choices"][0]["message"].get("content") or "").strip()
                if content.startswith("```"):
                    content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content, flags=re.DOTALL).strip()
                s_idx = content.find("{")
                e_idx = content.rfind("}")
                if s_idx >= 0 and e_idx > s_idx:
                    content = content[s_idx : e_idx + 1]
                data = json.loads(content)
                if not isinstance(data, dict):
                    raise ValueError("not_object")
                raw_intent = str(data.get("intent", "chat")).strip().lower()
                if raw_intent not in INTENT_CATEGORIES:
                    raise ValueError(f"bad_intent:{raw_intent}")
                raw_slots = data.get("slots", {})
                clean_slots: dict[str, str] = {}
                if isinstance(raw_slots, dict):
                    for k, v in list(raw_slots.items())[:8]:
                        ks = str(k).strip()[:32]
                        vs = str(v).strip()[:64]
                        if ks and vs:
                            clean_slots[ks] = vs
                try:
                    conf = max(0.0, min(1.0, float(data.get("confidence", 0.8))))
                except (TypeError, ValueError):
                    conf = 0.8
                latency_ms = int((time.perf_counter() - started) * 1000)
                log.info(
                    "[INTENT] ok | rid={} | npc={} | ch={} | model={} | intent={} | conf={:.2f} | {}ms",
                    request.request_id[:24],
                    request.npc_id,
                    ch_name,
                    eff_model,
                    raw_intent,
                    conf,
                    latency_ms,
                )
                return IntentResult(
                    request_id=request.request_id,
                    npc_id=request.npc_id,
                    status="succeeded",
                    intent=raw_intent,
                    slots=clean_slots,
                    confidence=conf,
                    source="model",
                    model=eff_model,
                    latency_ms=latency_ms,
                )
            except Exception as exc:  # noqa: BLE001
                last_code = classify_error(exc)
                log.warning(
                    "[INTENT] channel failed, trying next | rid={} | npc={} | ch={} | code={}",
                    request.request_id[:24],
                    request.npc_id,
                    ch_name,
                    last_code,
                )
                continue

        latency_ms = int((time.perf_counter() - started) * 1000)
        return IntentResult(
            request_id=request.request_id,
            npc_id=request.npc_id,
            status="fallback",
            intent="chat",
            confidence=0.0,
            source="fallback",
            model=last_model,
            error_code=last_code,
            latency_ms=latency_ms,
        )

    async def _discover_intent_model_id(self, ch_settings: Settings) -> str:
        """Auto-discover served model ID via GET {base}/models for local intent channels (cached per endpoint)."""
        base = normalize_base_url(ch_settings.endpoint)
        if not base:
            raise RuntimeError("missing_endpoint")
        cache = getattr(self, "_intent_model_cache", None)
        if cache is None:
            cache = {}
            self._intent_model_cache = cache
        if base in cache:
            return cache[base]
        headers: dict[str, str] = {}
        if ch_settings.api_key:
            headers["Authorization"] = f"Bearer {ch_settings.api_key}"
        client = self._get_http_client()
        resp = await client.get(base + "/models", headers=headers, timeout=3.0)
        if resp.status_code != 200:
            raise RuntimeError(f"http_{resp.status_code}")
        payload = resp.json()
        rows = payload.get("data") if isinstance(payload, dict) else None
        if isinstance(rows, list) and rows and isinstance(rows[0], dict):
            mid = str(rows[0].get("id", "")).strip()
            if mid:
                cache[base] = mid
                log.info("[INTENT] auto-discovered local intent model | endpoint={} | model={}", base, mid)
                return mid
        raise RuntimeError("empty_models")

    async def _ensure_local_model_id(
        self, ch_name: str, ch_settings: Settings, ch_model: Any, ch_label: str
    ) -> tuple[Settings, Any, str]:
        """Auto-discover served model ID via GET {base}/models when local_model is empty/auto.
        Works universally with vLLM, Ollama, SGLang, llama-server, LM Studio, Xinference."""
        if ch_name != "local" or ch_settings.offline:
            return (ch_settings, ch_model, ch_label)
        if ch_settings.model and ch_settings.model.lower() != "auto":
            return (ch_settings, ch_model, ch_label)
        base = normalize_base_url(ch_settings.endpoint)
        if not base:
            return (ch_settings, ch_model, ch_label)
        headers: dict[str, str] = {}
        if ch_settings.api_key:
            headers["Authorization"] = f"Bearer {ch_settings.api_key}"
        try:
            client = self._get_http_client(insecure_ssl=bool(getattr(ch_settings, "insecure_ssl", False)))
            resp = await client.get(base + "/models", headers=headers, timeout=3.0)
            if resp.status_code == 200:
                payload = resp.json()
                rows = payload.get("data") if isinstance(payload, dict) else None
                if isinstance(rows, list) and rows:
                    first = rows[0]
                    mid = str(first.get("id", "")).strip() if isinstance(first, dict) else ""
                    if mid:
                        updated_s = replace(ch_settings, model=mid)
                        updated_m = create_model(updated_s)
                        updated_lbl = safe_model_label(updated_s)
                        self._channels["local"] = (updated_s, updated_m, updated_lbl)
                        log.info("[LLM] auto-discovered local model | model={}", updated_lbl)
                        return (updated_s, updated_m, updated_lbl)
        except Exception as exc:  # noqa: BLE001
            log.warning("[LLM] local /models auto-discovery failed | err={}", type(exc).__name__)
        return (ch_settings, ch_model, ch_label)

    def _get_http_client(self, *, insecure_ssl: bool = False) -> httpx.AsyncClient:
        if insecure_ssl:
            if self._insecure_http_client is None or self._insecure_http_client.is_closed:
                self._insecure_http_client = httpx.AsyncClient(
                    timeout=httpx.Timeout(30.0, connect=5.0),
                    verify=False,
                )
            return self._insecure_http_client
        if self._http_client is None or self._http_client.is_closed:
            self._http_client = httpx.AsyncClient(timeout=httpx.Timeout(30.0, connect=5.0))
        return self._http_client

    def _record_runtime_llm_status(
        self,
        *,
        ok: bool,
        status: str,
        reason: str,
        model: str,
        latency_ms: int,
        active_channel: str | None = None,
        fallback_active: bool = False,
    ) -> dict[str, Any]:
        if active_channel:
            self._active_channel = active_channel
        self._fallback_active = bool(fallback_active)
        entry: dict[str, Any] = {
            "ok": ok,
            "status": status,
            "reason": reason,
            "model": model,
            "latency_ms": max(0, int(latency_ms)),
            **self.build_runtime_metadata(
                active_channel=self._active_channel,
                fallback_active=self._fallback_active,
            ),
        }
        self._last_probe = entry
        self._last_probe_ts = time.monotonic()
        return entry

    def get_cached_llm_status(self, *, client_key: str = "") -> dict[str, Any]:
        """Non-blocking snapshot of the latest known upstream LLM health."""
        if self._settings.offline or "offline" in self._channels:
            return {
                "ok": False,
                "status": "offline",
                "reason": "服务端当前为离线兜底模式（ISLAND_AGENT_OFFLINE=1）",
                "model": self._model_label,
                "latency_ms": 0,
                "cached": True,
                **self.build_runtime_metadata(active_channel="offline", fallback_active=False, client_key=client_key),
            }
        if self._last_probe is not None:
            return {**self._last_probe, **self.build_runtime_metadata(client_key=client_key), "cached": True}
        return {
            "ok": None,
            "status": "unknown",
            "reason": "尚未完成首次连通性探测",
            "model": self._model_label,
            "latency_ms": 0,
            "cached": False,
            **self.build_runtime_metadata(client_key=client_key),
        }

    async def _probe_single_channel(
        self, ch_settings: Settings, timeout_sec: float
    ) -> tuple[bool, str, int]:
        started = time.monotonic()
        base = normalize_base_url(ch_settings.endpoint)
        if not base:
            return False, "未配置上游模型地址（ISLAND_AI_ENDPOINT）", int((time.monotonic() - started) * 1000)
        url = base + "/chat/completions"
        body: dict[str, Any] = {
            "model": ch_settings.model,
            "messages": [
                {"role": "system", "content": "Reply with OK only."},
                {"role": "user", "content": "ping"},
            ],
            "max_tokens": 8,
            "temperature": 0.0,
        }
        extra_thinking = thinking_kwargs(
            ch_settings.model,
            "off",
            ch_settings.endpoint,
            getattr(ch_settings, "thinking_style", "auto"),
        )
        body.update(extra_thinking)
        headers = {"Content-Type": "application/json"}
        if ch_settings.api_key:
            headers["Authorization"] = f"Bearer {ch_settings.api_key}"
        try:
            client = self._get_http_client(insecure_ssl=bool(getattr(ch_settings, "insecure_ssl", False)))
            resp = await client.post(url, json=body, headers=headers, timeout=timeout_sec)
            latency_ms = int((time.monotonic() - started) * 1000)
            if resp.status_code != 200:
                return False, format_probe_error(resp.status_code), latency_ms
            payload = resp.json()
            choices = payload.get("choices") if isinstance(payload, dict) else None
            reply_text = ""
            if isinstance(choices, list) and choices:
                first = choices[0]
                if isinstance(first, dict):
                    msg_obj = first.get("message")
                    if isinstance(msg_obj, dict):
                        reply_text = str(msg_obj.get("content") or msg_obj.get("reasoning_content") or "").strip()
            if not reply_text:
                return False, "上游模型返回空内容", latency_ms
            return True, "", latency_ms
        except Exception as exc:  # noqa: BLE001
            latency_ms = int((time.monotonic() - started) * 1000)
            code = classify_error(exc)
            return False, format_probe_error(exc, code), latency_ms

    async def probe_llm(self, force: bool = False, timeout_sec: float = 10.0, client_key: str = "") -> dict[str, Any]:
        """Send a minimal real chat completion to verify upstream LLM liveness.

        Uses a 60s cache + lock so concurrent connects don't spam the provider.
        Never includes API keys or raw secrets in the returned reason.
        """
        ch_name, ch_settings, _ch_model, ch_label = self._resolve_channel("auto")
        if self._settings.offline or ch_name == "offline" or ch_settings.offline:
            return {
                "ok": False,
                "status": "offline",
                "reason": "服务端当前为离线兜底模式（ISLAND_AGENT_OFFLINE=1）",
                "model": ch_label,
                "latency_ms": 0,
                "cached": False,
                **self.build_runtime_metadata(active_channel="offline", fallback_active=False, client_key=client_key),
            }
        now = time.monotonic()
        if not force and self._last_probe is not None and (now - self._last_probe_ts) < self._probe_ttl_sec:
            return {**self._last_probe, **self.build_runtime_metadata(client_key=client_key), "cached": True}

        async with self._probe_lock:
            now = time.monotonic()
            if not force and self._last_probe is not None and (now - self._last_probe_ts) < self._probe_ttl_sec:
                return {**self._last_probe, **self.build_runtime_metadata(client_key=client_key), "cached": True}

            # Best-effort auto-discovery of both local chat and local intent model IDs
            # so /health and WS llm_status report exact model names instead of "auto".
            ch_settings, _ch_model, ch_label = await self._ensure_local_model_id(
                ch_name, ch_settings, _ch_model, ch_label
            )
            intent_cands = self._resolve_intent_candidates("auto")
            if intent_cands:
                ich_name, ich_s = intent_cands[0]
                if ich_name == "intent_local" and (not ich_s.model or ich_s.model.lower() == "auto"):
                    try:
                        await self._discover_intent_model_id(ich_s)
                    except Exception:  # noqa: BLE001
                        pass

            ok, reason, latency_ms = await self._probe_single_channel(ch_settings, timeout_sec)
            # Refresh cached cloud API quota balance (non-fatal, 120s TTL) so UI can display remaining fallback budget.
            try:
                await self.probe_api_quota(force=force, timeout_sec=min(4.0, timeout_sec))
            except Exception:  # noqa: BLE001
                pass
            if ok:
                entry = self._record_runtime_llm_status(
                    ok=True,
                    status="online",
                    reason="",
                    model=ch_label,
                    latency_ms=latency_ms,
                    active_channel=ch_name,
                    fallback_active=False,
                )
                log.info("[LLM] probe | status=online | channel={} | model={} | {}ms", ch_name, ch_label, latency_ms)
                return {**entry, **self.build_runtime_metadata(active_channel=ch_name, fallback_active=False, client_key=client_key), "cached": False}

            # Honest failover probe: if local node is unreachable and API fallback is enabled,
            # verify the cloud API channel and explicitly mark fallback_active=True.
            if (
                ch_name == "local"
                and bool(getattr(self._settings, "local_fallback_to_api", False))
                and "api" in self._channels
            ):
                _api_name, api_settings, _api_model, api_label = self._resolve_channel("api")
                api_ok, _api_reason, api_ms = await self._probe_single_channel(api_settings, timeout_sec)
                if api_ok:
                    fb_reason = "本地节点暂不可达，已自动回退云端 API"
                    entry = self._record_runtime_llm_status(
                        ok=True,
                        status="online",
                        reason=fb_reason,
                        model=api_label,
                        latency_ms=api_ms,
                        active_channel="fallback_api",
                        fallback_active=True,
                    )
                    log.warning(
                        "[LLM] probe | status=online(fallback_api) | local_err={} | api_model={} | {}ms",
                        reason,
                        api_label,
                        api_ms,
                    )
                    return {**entry, "cached": False}

            entry = self._record_runtime_llm_status(
                ok=False,
                status="degraded",
                reason=reason,
                model=ch_label,
                latency_ms=latency_ms,
                active_channel=ch_name,
                fallback_active=False,
            )
            log.warning(
                "[LLM] probe | status=degraded | channel={} | model={} | {}ms | reason={}",
                ch_name,
                ch_label,
                latency_ms,
                reason,
            )
            return {**entry, "cached": False}

    async def _generate_json_mode(
        self,
        messages: list[Msg],
        request: TurnRequest,
        is_plan: bool,
        ch_settings: Settings | None = None,
        on_delta: OffDelta = None,
    ) -> dict[str, Any]:
        """Direct OpenAI-compatible JSON-object completion for servers without --enable-auto-tool-choice (e.g. local vLLM)."""
        active_settings = ch_settings or self._settings
        base = normalize_base_url(active_settings.endpoint)
        if not base:
            raise RuntimeError("missing_endpoint")
        url = base + "/chat/completions"
        api_messages = [{"role": m.role, "content": _block_text(m)} for m in messages]
        if is_plan:
            schema_hint = (
                "严格只输出一个 JSON 对象，不要 markdown 代码块，不要解释。"
                '格式：{"goal":"候选goal_id","steps":[{"stage":"步骤名","action":"可用action","place":"可用place"}]}'
            )
        elif request.mode == "summary":
            schema_hint = (
                "严格只输出一个 JSON 对象，不要 markdown 代码块，不要解释。"
                f'格式：{{"say":"不超过{MAX_SUMMARY_CHARS}字的中文增量摘要","intent":"idle","target_event":0}}'
            )
        else:
            intents_str = "/".join(sorted(ALLOWED_INTENTS))
            choice_hint = ',"choice_id":"可选回应id"' if request.candidates else ""
            options_hint = (
                ',"options":[{"id":"给定剧情动作id","text":"紧贴对话的玩家按钮文案(<=24字)"}]'
                if request.option_actions
                else ""
            )
            suggest_hint = (
                ',"suggested_replies":[{"text":"正经嘴替(<=16字)","style":"normal"},{"text":"正经追问(<=16字)","style":"normal"},{"text":"抽象玩梗(<=16字)","style":"abstract"}]'
                if request.include_suggested_replies
                else ""
            )
            schema_hint = (
                "严格只输出一个 JSON 对象，不要 markdown 代码块，不要解释。"
                f'格式：{{"say":"一句自然中文台词(<=90字)","intent":"必须从[{intents_str}]选一个","target_event":0{choice_hint}{options_hint}{suggest_hint}}}'
            )
        if api_messages and api_messages[-1]["role"] == "user":
            api_messages[-1]["content"] = api_messages[-1]["content"] + "\n\n" + schema_hint
        else:
            api_messages.append({"role": "user", "content": schema_hint})
        max_tokens = int(request.max_tokens or getattr(active_settings, "max_tokens", 320) or 320)
        is_dialogue_mode = request.mode not in ("plan", "summary", "gate")
        body: dict[str, Any] = {
            "model": active_settings.model,
            "messages": api_messages,
            "temperature": 1.0 if is_dialogue_mode else 0.35,
            "max_tokens": max(256, max_tokens),
            "response_format": {"type": "json_object"},
        }
        if is_dialogue_mode:
            body["frequency_penalty"] = 0.35
            body["presence_penalty"] = 0.3
        extra_thinking = thinking_kwargs(
            active_settings.model,
            getattr(active_settings, "thinking", "auto"),
            active_settings.endpoint,
            getattr(active_settings, "thinking_style", "auto"),
        )
        body.update(extra_thinking)
        headers = {"Content-Type": "application/json"}
        if active_settings.api_key:
            headers["Authorization"] = f"Bearer {active_settings.api_key}"
        client = self._get_http_client(insecure_ssl=bool(getattr(active_settings, "insecure_ssl", False)))
        if on_delta is not None and is_dialogue_mode:
            body["stream"] = True
            chunks: list[str] = []
            extractor = _SayStreamExtractor()
            async with client.stream("POST", url, json=body, headers=headers) as resp:
                if resp.status_code != 200:
                    err_body = (await resp.aread()).decode("utf-8", errors="replace")[:300]
                    raise RuntimeError(f"http_{resp.status_code}: {err_body}")
                async for raw_line in resp.aiter_lines():
                    line = raw_line.strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        event = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    choices = event.get("choices") if isinstance(event, dict) else None
                    if not isinstance(choices, list) or not choices:
                        continue
                    delta_obj = choices[0].get("delta") if isinstance(choices[0], dict) else None
                    piece = str(delta_obj.get("content") or "") if isinstance(delta_obj, dict) else ""
                    if not piece:
                        continue
                    chunks.append(piece)
                    say_delta = extractor.feed(piece)
                    if say_delta:
                        await on_delta(say_delta)
            content = "".join(chunks)
        else:
            resp = await client.post(url, json=body, headers=headers)
            if resp.status_code != 200:
                raise RuntimeError(f"http_{resp.status_code}: {resp.text[:300]}")
            payload = resp.json()
            content = payload["choices"][0]["message"].get("content") or ""
        text = content.strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.DOTALL).strip()
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            text = text[start : end + 1]
        parsed = json.loads(text)
        if isinstance(parsed, dict) and not is_plan:
            if not request.candidates and parsed.get("choice_id") in ("", None):
                parsed["choice_id"] = None
            elif request.candidates and parsed.get("choice_id") == "":
                parsed["choice_id"] = None
        return parsed

    def get(self, request_id: str) -> TurnResult | None:
        return self._requests.get(request_id)

    def cancel(self, request_id: str) -> TurnResult | None:
        result = self._requests.get(request_id)
        if result is None:
            return None
        if result.status == "pending":
            result = result.model_copy(update={"status": "cancelled", "error_code": "cancelled"})
            self._requests[request_id] = result
        return result

    async def submit(self, request: TurnRequest, on_delta: OffDelta = None, *, client_key: str = "") -> TurnResult:
        started = time.monotonic()
        is_plan = request.mode == "plan"
        is_summary = request.mode == "summary"
        ch_name, ch_settings, ch_model, ch_label = self._resolve_channel(
            getattr(request, "model_channel", "auto")
        )
        eff_client_key = client_key or getattr(request, "run_epoch", "") or "anonymous"
        # Cloud API anti-abuse guard (never throttles free local GX10 node).
        if ch_name == "api" and not ch_settings.offline:
            allowed, rl_reason, retry_sec = self._api_guard.check_and_consume(eff_client_key)
            if not allowed:
                if "local" in self._channels:
                    log.warning(
                        "[LLM] cloud api rate-limited ({}); auto-redirecting to local GX10 | rid={} | retry={}s",
                        rl_reason,
                        request.request_id[:24],
                        retry_sec,
                    )
                    ch_name, ch_settings, ch_model, ch_label = self._resolve_channel("local")
                else:
                    log.warning(
                        "[LLM] cloud api rate-limited ({}) | rid={} | retry={}s",
                        rl_reason,
                        request.request_id[:24],
                        retry_sec,
                    )
                    res = TurnResult(
                        request_id=request.request_id,
                        npc_id=request.npc_id,
                        status="failed",
                        error_code="rate_limited",
                    )
                    self._requests[request_id_key(request)] = res
                    return res
        log.info(
            "[LLM] request | rid={} | npc={} | mode={} | channel={} | model={} | candidates={} | known={} | max_tokens={} | timeout={}s",
            request.request_id[:24],
            request.npc_id,
            request.mode,
            ch_name,
            ch_label,
            len(request.candidates) if not is_plan else len(request.goal_ids),
            len(request.known_event_ids),
            request.max_tokens or getattr(ch_settings, "max_tokens", "-"),
            request.timeout_sec,
        )
        self._requests[request_id_key(request)] = TurnResult(
            request_id=request.request_id, npc_id=request.npc_id, status="pending"
        )
        try:
            if is_plan:
                messages = _build_plan_messages(request)
                schema = plan_schema(request)
            elif is_summary:
                messages = _build_summary_messages(request)
                schema = summary_schema()
            else:
                messages = _build_messages(request)
                schema = dialogue_schema(request)
            self._dump_input(request, messages)
            # Per-request budget: a plan carries up to 8 steps of JSON, which
            # does not fit the dialogue cap. Forwarded as the same field the
            # SDK sets from parameters.max_tokens, so providers see nothing new.
            extra: dict[str, Any] = {}
            if request.max_tokens:
                extra["max_completion_tokens"] = request.max_tokens
            # Public AgentScope API; falls back to direct JSON-object mode if the
            # server (e.g. local vLLM without --enable-auto-tool-choice) rejects tool_choice.
            ch_settings, ch_model, ch_label = await self._ensure_local_model_id(
                ch_name, ch_settings, ch_model, ch_label
            )

            async def _invoke_channel(
                target_name: str, target_settings: Settings, target_model: Any
            ) -> Any:
                use_json_mode = self._json_mode_by_channel.get(target_name, self._use_json_mode)
                want_stream = on_delta is not None and not is_plan and not is_summary
                async with self._sem:
                    if want_stream and not target_settings.offline:
                        return await self._generate_json_mode(
                            messages, request, is_plan, ch_settings=target_settings, on_delta=on_delta
                        )
                    if use_json_mode and not target_settings.offline:
                        return await self._generate_json_mode(messages, request, is_plan, ch_settings=target_settings)
                    try:
                        resp = await target_model.generate_structured_output(messages, schema, **extra)
                        content_out = resp.content
                        if want_stream and target_settings.offline and isinstance(content_out, dict):
                            say_text = str(content_out.get("say", ""))
                            if say_text:
                                mid = max(1, len(say_text) // 2)
                                await on_delta(say_text[:mid])
                                if mid < len(say_text):
                                    await on_delta(say_text[mid:])
                        return content_out
                    except Exception as exc:  # noqa: BLE001
                        msg_lower = str(exc).lower()
                        if (
                            not target_settings.offline
                            and getattr(exc, "status_code", None) == 400
                            and ("tool choice" in msg_lower or "tool-call-parser" in msg_lower or "tool_choice" in msg_lower)
                        ):
                            log.warning("[LLM] server lacks auto tool-choice; switching channel={} to json_object mode", target_name)
                            self._json_mode_by_channel[target_name] = True
                            return await self._generate_json_mode(messages, request, is_plan, ch_settings=target_settings)
                        raise

            try:
                data = await asyncio.wait_for(
                    _invoke_channel(ch_name, ch_settings, ch_model),
                    timeout=request.timeout_sec,
                )
                self._active_channel = ch_name
                self._fallback_active = False
            except Exception as local_exc:  # noqa: BLE001
                err_kind = classify_error(local_exc)
                transient = err_kind in ("model_timeout", "model_unreachable", "generation_failed")
                # 1. Primary GX10 (local) overflow -> sponsored local2 (穗诗万段) FIRST (zero cloud API cost!)
                if ch_name == "local" and transient and "local2" in self._channels:
                    log.warning(
                        "[LLM] local GX10 failed ({}); overflowing to local2 (穗诗万段) | rid={}",
                        type(local_exc).__name__,
                        request.request_id[:24],
                    )
                    try:
                        l2_name, l2_settings, l2_model, l2_label = self._resolve_channel("local2")
                        data = await asyncio.wait_for(
                            _invoke_channel(l2_name, l2_settings, l2_model),
                            timeout=request.timeout_sec,
                        )
                        self._active_channel = "local2"
                        self._fallback_active = True
                    except Exception as l2_exc:  # noqa: BLE001
                        local_exc = l2_exc
                        data = None
                elif ch_name == "local2" and transient and "local" in self._channels:
                    log.warning(
                        "[LLM] local2 failed ({}); failing over to local GX10 | rid={}",
                        type(local_exc).__name__,
                        request.request_id[:24],
                    )
                    l1_name, l1_settings, l1_model, l1_label = self._resolve_channel("local")
                    data = await asyncio.wait_for(
                        _invoke_channel(l1_name, l1_settings, l1_model),
                        timeout=request.timeout_sec,
                    )
                    self._active_channel = "local"
                    self._fallback_active = True
                else:
                    data = None

                if data is None:
                    can_failover = (
                        ch_name in ("local", "local2")
                        and bool(getattr(self._settings, "local_fallback_to_api", False))
                        and "api" in self._channels
                        and classify_error(local_exc) in ("model_timeout", "model_unreachable", "generation_failed")
                    )
                    if not can_failover:
                        raise local_exc
                    fb_allowed, fb_rl_reason, fb_retry = self._api_guard.check_and_consume(eff_client_key)
                    if not fb_allowed:
                        log.warning(
                            "[LLM] local failed and cloud api failover blocked by rate limit ({}) | rid={} | retry={}s",
                            fb_rl_reason,
                            request.request_id[:24],
                            fb_retry,
                        )
                        res = TurnResult(
                            request_id=request.request_id,
                            npc_id=request.npc_id,
                            status="failed",
                            error_code="rate_limited",
                        )
                        self._requests[request_id_key(request)] = res
                        return res
                    log.warning(
                        "[LLM] local channel(s) failed ({}); failing over to api | rid={}",
                        type(local_exc).__name__,
                        request.request_id[:24],
                    )
                    ch_name, ch_settings, ch_model, ch_label = self._resolve_channel("api")
                    data = await asyncio.wait_for(
                        _invoke_channel(ch_name, ch_settings, ch_model),
                        timeout=request.timeout_sec,
                    )
                    self._active_channel = "fallback_api"
                    self._fallback_active = True
            self._dump_output(request, data)
            if not isinstance(data, dict):
                raise ValueError("not_a_dict")
            try:
                if is_plan:
                    clean = _validate_plan_output(data, request)
                elif is_summary:
                    clean = _validate_summary_output(data)
                else:
                    clean = _validate_output(data, request)
            except ValueError as exc:
                # The model answered; the answer was unusable. Keep the exact
                # payload next to the reason, otherwise "bad_intent" is all
                # anyone ever sees.
                log.warning(
                    "[LLM] rejected | rid={} | npc={} | mode={} | channel={} | reason={} | raw={}",
                    request.request_id[:24],
                    request.npc_id,
                    request.mode,
                    ch_name,
                    exc,
                    one_line(_as_json(data)),
                )
                raise
            result = TurnResult(
                request_id=request.request_id,
                npc_id=request.npc_id,
                status="succeeded",
                source="model" if not getattr(ch_model, "mode", None) else "offline",
                latency_ms=int((time.monotonic() - started) * 1000),
                **clean,
            )
        except Exception as exc:  # noqa: BLE001 - classified below
            code = classify_error(exc)
            detail = redact(exc)[:400]
            status_code = getattr(exc, "status_code", None)
            log.warning(
                "[LLM] failed | rid={} | npc={} | mode={} | channel={} | code={} | err_type={} | status={} | detail={}",
                request.request_id[:24],
                request.npc_id,
                request.mode,
                ch_name,
                code,
                type(exc).__name__,
                status_code or "-",
                detail or "-",
            )
            log_event(
                _event_name_for(code),
                request_id=request.request_id,
                npc_id=request.npc_id,
                model=ch_label,
                error_code=code,
                exception_type=type(exc).__name__,
                exception_message=detail,
                status_code=status_code if status_code is not None else "-",
                status="failed",
                duration_ms=int((time.monotonic() - started) * 1000),
            )
            result = self._fallback(request, code, started)
            if not self._settings.offline and ch_name != "offline" and code != "invalid_model_output":
                self._record_runtime_llm_status(
                    ok=False,
                    status="degraded",
                    reason=format_probe_error(exc, code),
                    model=ch_label,
                    latency_ms=result.latency_ms,
                )
            log.info(
                "[LLM] fallback | rid={} | npc={} | mode={} | status={} | code={} | {}ms",
                request.request_id[:24],
                request.npc_id,
                request.mode,
                result.status,
                code,
                result.latency_ms,
            )
        else:
            if result.source == "model":
                self._record_runtime_llm_status(
                    ok=True,
                    status="online",
                    reason="",
                    model=ch_label,
                    latency_ms=result.latency_ms,
                )
            if is_plan:
                stages = ",".join(str(step.get("stage", "")) for step in result.steps[:8]) or "-"
                log.info(
                    "[LLM] plan | rid={} | npc={} | source={} | goal={} | steps={} | stages={} | {}ms",
                    request.request_id[:24],
                    request.npc_id,
                    result.source,
                    result.goal or "(rules)",
                    len(result.steps),
                    stages,
                    result.latency_ms,
                )
            else:
                log.info(
                    "[LLM] reply | rid={} | npc={} | source={} | intent={} | choice={} | opts={} | chars={} | say={} | {}ms",
                    request.request_id[:24],
                    request.npc_id,
                    result.source,
                    result.intent,
                    result.choice_id or "-",
                    len(result.options),
                    len(result.say or ""),
                    one_line(result.say or "-", 300),
                    result.latency_ms,
                )
        self._requests[request.request_id] = result
        while len(self._requests) > 1024:
            self._requests.pop(next(iter(self._requests)))
        return result

    def _dump_input(self, request: TurnRequest, messages: list[Msg]) -> None:
        """Log exactly what the model was asked, one line per message.

        Metadata first so a request can be identified even when content
        logging is off; content follows only when enabled.
        """
        log.info(
            "[LLM] turn | rid={} | npc={} | mode={} | turn={} | epoch={} | rev={} | candidates={} | known={}",
            request.request_id[:24],
            request.npc_id,
            request.mode,
            request.turn_id[:24],
            request.run_epoch or "-",
            request.world_revision,
            ",".join(request.candidates[:16]) or ",".join(request.goal_ids[:16]) or "-",
            ",".join(str(i) for i in request.known_event_ids[:16]) or "-",
        )
        if not self._log_io:
            return
        for msg in messages:
            text = _block_text(msg)
            log.info(
                "[LLM] in.{} | rid={} | npc={} | {}chars | {}",
                msg.role,
                request.request_id[:24],
                request.npc_id,
                len(text),
                one_line(text),
            )
        if request.player_text:
            log.info(
                "[LLM] in.player_text | rid={} | npc={} | {}",
                request.request_id[:24],
                request.npc_id,
                one_line(request.player_text, 1000),
            )

    def _dump_output(self, request: TurnRequest, data: Any) -> None:
        """Log the raw completion before any validation touches it."""
        if not self._log_io:
            return
        payload = _as_json(data)
        log.info(
            "[LLM] out | rid={} | npc={} | {}chars | {}",
            request.request_id[:24],
            request.npc_id,
            len(payload),
            one_line(payload),
        )

    def _fallback(self, request: TurnRequest, code: str, started: float) -> TurnResult:
        if not request.allow_fallback:
            return TurnResult(
                request_id=request.request_id,
                npc_id=request.npc_id,
                status="rejected",
                error_code=code,
                source="fallback",
                latency_ms=int((time.monotonic() - started) * 1000),
            )
        return TurnResult(
            request_id=request.request_id,
            npc_id=request.npc_id,
            status="fallback",
            say=f"{request.npc_id} 暂时无法回应。",
            intent="idle",
            source="fallback",
            error_code=code,
            latency_ms=int((time.monotonic() - started) * 1000),
        )


def request_id_key(request: TurnRequest) -> str:
    return request.request_id


def classify_error(exc: BaseException) -> str:
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError)):
        return "model_timeout"
    if isinstance(exc, ValueError):
        return "invalid_model_output"
    # A misconfigured base URL (double "/chat/completions", wrong host) is a
    # config bug, not a transient generation failure. Say so in the log.
    status = getattr(exc, "status_code", None)
    text = str(exc).lower()
    if status in (400, 404) and ("url error" in text or "invalid url" in text or "not found" in text):
        return "model_bad_endpoint"
    name = type(exc).__name__.lower()
    if any(token in name for token in ("connect", "network", "http", "api")):
        return "model_unreachable"
    return "generation_failed"


def format_probe_error(exc_or_status: Any, code: str = "") -> str:
    """Return a short, user-safe Chinese diagnostic reason with no secrets."""
    status: int | None = None
    if isinstance(exc_or_status, int):
        status = exc_or_status
    else:
        raw_status = getattr(exc_or_status, "status_code", None)
        if isinstance(raw_status, int):
            status = raw_status
        else:
            m = re.search(r"\bhttp[_\s]?(\d{3})\b", str(exc_or_status), flags=re.IGNORECASE)
            if m:
                status = int(m.group(1))
    if status in (401, 403):
        return f"模型鉴权失败 (HTTP {status})，请检查 ISLAND_AI_KEY"
    if status == 402:
        return "模型额度不足 (HTTP 402)，请检查账户余额"
    if status == 404:
        return "模型或接口地址不存在 (HTTP 404)，请检查 ISLAND_AI_ENDPOINT / ISLAND_AI_MODEL"
    if status == 429:
        return "上游模型触发限流 (HTTP 429)，稍后可重试"
    if status is not None and status >= 500:
        return f"上游模型服务暂时不可用 (HTTP {status})"
    if status is not None and status >= 400:
        return f"上游模型拒绝请求 (HTTP {status})"
    if isinstance(exc_or_status, (TimeoutError, asyncio.TimeoutError, httpx.TimeoutException)) or code == "model_timeout":
        return "上游模型响应超时"
    if isinstance(exc_or_status, httpx.ConnectError) or code == "model_unreachable":
        return "无法连接到上游模型服务器"
    if code == "model_bad_endpoint":
        return "上游模型接口地址配置异常，请检查 ISLAND_AI_ENDPOINT"
    return f"上游模型调用失败（{code or 'generation_failed'}）"


def _event_name_for(code: str) -> str:
    """Map a failure code to the reference logger's allowlisted event name."""
    if code == "model_timeout":
        return "agent_model_timeout"
    if code == "invalid_model_output":
        return "agent_output_rejected"
    return "agent_model_error"
