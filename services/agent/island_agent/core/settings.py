# -*- coding: utf-8 -*-

"""Server-side settings. Inflection is controlled here, never by player input.

Env vars (real environment wins; repo-root .env fills only missing values):
  ISLAND_AGENT_OFFLINE      "1" -> deterministic offline model (default when no key)
  ISLAND_AGENT_OFFLINE_MODE one of valid_reply/invalid_json/wrong_intent/timeout
  ISLAND_AGENT_TOKEN        token for Sec-WebSocket-Protocol auth (dev default below)
  ISLAND_AI_ENDPOINT        OpenAI-compatible URL; either the base
                            (.../v1) or the full .../v1/chat/completions.
                            A trailing /chat/completions is stripped so the
                            SDK never requests .../chat/completions twice.
  ISLAND_AI_MODEL           model name
  ISLAND_AI_KEY             API key (memory only; never persisted)
  ISLAND_AGENT_MEMORY_ROOT  root dir for the file-based memory tree
  ISLAND_AGENT_HOST / PORT  bind address (default 127.0.0.1:8092)
  ISLAND_AI_MAX_TOKENS      output token cap (default 512, never below 256)
  ISLAND_AI_THINKING        auto (default) | on | off. "auto" only disables
                            reasoning on model families that support the
                            toggle, so non-reasoning models are untouched.
  ISLAND_AGENT_LOG_LLM_IO   "1" (default) dumps prompt and completion text to
                            the log; "0" logs metadata only.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

OFFLINE_MODES = {"valid_reply", "invalid_json", "wrong_intent", "timeout"}
THINKING_MODES = {"auto", "on", "off"}
THINKING_STYLES = {"auto", "chat_template", "top_level", "none"}
CHANNEL_MODES = {"api", "local", "local2"}

# One NPC line is at most 90 Chinese chars; the JSON envelope adds ~40 tokens.
# 256 is the floor (never go below it), 512 the default because a reasoning
# model that ignores the toggle still has to fit its scratchpad plus the line.
MIN_OUTPUT_TOKENS = 256
DEFAULT_OUTPUT_TOKENS = 512


def _as_output_tokens(raw: str | None) -> int:
    """Parse the token cap, clamping to >= MIN_OUTPUT_TOKENS."""
    try:
        value = int(str(raw).strip())
    except (TypeError, ValueError):
        return DEFAULT_OUTPUT_TOKENS
    return max(MIN_OUTPUT_TOKENS, value)


def _load_repo_env() -> None:
    """Fill missing env vars from the repo-root .env (same file the game uses).

    The service is often started from services/agent by a bat script, where
    the root .env loaded by run-game.ps1 is not visible. Parsing it here keeps
    Godot and Python on the same configuration without duplicating the launcher
    logic. Existing process environment variables are never overwritten.
    """
    _parents = Path(__file__).resolve().parents
    env_file = (_parents[4] if len(_parents) > 4 else _parents[min(2, len(_parents) - 1)]) / ".env"
    if not env_file.is_file():
        return
    try:
        lines = env_file.read_text(encoding="utf-8").splitlines()
    except Exception:  # noqa: BLE001 - config loading must never break startup
        return
    for raw in lines:
        text = raw.strip()
        if not text or text.startswith("#"):
            continue
        if text.startswith("export "):
            text = text[7:].lstrip()
        if "=" not in text:
            continue
        key, value = text.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key.isidentifier():
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if not os.environ.get(key, ""):
            os.environ[key] = value


@dataclass(frozen=True)
class Settings:
    offline: bool
    offline_mode: str
    token: str
    endpoint: str
    model: str
    api_key: str
    memory_root: Path
    host: str
    port: int
    reflect_threshold: float
    max_tokens: int = DEFAULT_OUTPUT_TOKENS
    thinking: str = "auto"
    thinking_style: str = "auto"
    log_llm_io: bool = True
    max_concurrency: int = 8
    local_endpoint: str = ""
    local_model: str = ""
    local_api_key: str = ""
    local_node_label: str = ""
    local_sponsor: str = ""
    local_thinking_style: str = "auto"
    local_fallback_to_api: bool = False
    local2_endpoint: str = ""
    local2_model: str = ""
    local2_api_key: str = ""
    local2_node_label: str = ""
    local2_sponsor: str = ""
    local2_insecure_ssl: bool = False
    local2_thinking_style: str = "auto"
    insecure_ssl: bool = False
    default_channel: str = "api"
    api_quota_budget: float = 20.0
    api_rate_per_min: int = 12
    api_rate_per_hour: int = 60
    api_rate_per_day: int = 30
    api_min_interval_sec: float = 1.5
    api_global_per_hour: int = 300
    api_global_per_day: int = 1200
    # --- 独立意图识别快通道（仅开发者通过环境变量配置；不配时复用主通道但强制 thinking=off / temp=0） ---
    intent_endpoint: str = ""
    intent_model: str = ""
    intent_api_key: str = ""
    intent_thinking_style: str = "auto"
    intent_local_endpoint: str = ""
    intent_local_model: str = ""
    intent_local_api_key: str = ""
    intent_local_thinking_style: str = "auto"
    intent_channel: str = "auto"  # auto | api | local（魔搭/普通本地优先 api，GX10 优先 local）
    intent_max_tokens: int = 96
    intent_timeout_sec: float = 3.0

    @classmethod
    def from_env(cls) -> "Settings":
        _load_repo_env()
        endpoint = os.getenv("ISLAND_AI_ENDPOINT", "").strip()
        key = os.getenv("ISLAND_AI_KEY", "").strip()
        local_endpoint = os.getenv("ISLAND_LOCAL_AI_ENDPOINT", "").strip()
        # No vendor/hardware-specific hardcode: empty or "auto" triggers /v1/models auto-discovery.
        local_model = os.getenv("ISLAND_LOCAL_AI_MODEL", "").strip()
        local_key = os.getenv("ISLAND_LOCAL_AI_KEY", "").strip()
        local_node_label = os.getenv("ISLAND_LOCAL_NODE_LABEL", "").strip()
        if not local_node_label and local_endpoint:
            if "gx10" in local_endpoint.lower():
                local_node_label = "华硕 Ascent GX10 本地节点"
            else:
                local_node_label = "本地模型节点"
        local_sponsor = os.getenv("ISLAND_LOCAL_SPONSOR", "").strip()
        if not local_sponsor and local_endpoint:
            local_sponsor = "官方赞助"
        local2_endpoint = os.getenv("ISLAND_LOCAL2_AI_ENDPOINT", "").strip()
        local2_model = os.getenv("ISLAND_LOCAL2_AI_MODEL", "").strip()
        local2_key = os.getenv("ISLAND_LOCAL2_AI_KEY", "").strip()
        local2_node_label = os.getenv("ISLAND_LOCAL2_NODE_LABEL", "").strip()
        if not local2_node_label and local2_endpoint:
            local2_node_label = "DGX Spark ×4 集群（512G）"
        local2_sponsor = os.getenv("ISLAND_LOCAL2_SPONSOR", "").strip()
        if not local2_sponsor and local2_endpoint:
            local2_sponsor = "穗诗万段"
        local2_insecure_raw = os.getenv("ISLAND_LOCAL2_INSECURE_SSL", "0").strip().lower()
        local2_insecure_ssl = local2_insecure_raw in ("1", "true", "yes", "on")
        local2_thinking_style = os.getenv("ISLAND_LOCAL2_AI_THINKING_STYLE", "auto").strip().lower()
        if local2_thinking_style not in THINKING_STYLES:
            local2_thinking_style = "auto"
        offline_raw = os.getenv("ISLAND_AGENT_OFFLINE", "")
        # Default to offline when no usable endpoint (cloud or local) is configured.
        # A player message can never flip this; only server configuration can.
        offline = offline_raw == "1" or (offline_raw == "" and not endpoint and not local_endpoint and not local2_endpoint)
        mode = os.getenv("ISLAND_AGENT_OFFLINE_MODE", "valid_reply").strip()
        if mode not in OFFLINE_MODES:
            mode = "valid_reply"
        thinking = os.getenv("ISLAND_AI_THINKING", "auto").strip().lower()
        if thinking not in THINKING_MODES:
            thinking = "auto"
        thinking_style = os.getenv("ISLAND_AI_THINKING_STYLE", "auto").strip().lower()
        if thinking_style not in THINKING_STYLES:
            thinking_style = "auto"
        local_thinking_style = os.getenv("ISLAND_LOCAL_AI_THINKING_STYLE", "auto").strip().lower()
        if local_thinking_style not in THINKING_STYLES:
            local_thinking_style = "auto"
        fb_raw = os.getenv("ISLAND_LOCAL_FALLBACK_TO_API", "0").strip().lower()
        local_fallback_to_api = fb_raw in ("1", "true", "yes", "on")
        raw_channel = (os.getenv("ISLAND_DEFAULT_CHANNEL", "") or os.getenv("ISLAND_AI_CHANNEL", "")).strip().lower()
        if raw_channel in CHANNEL_MODES:
            default_channel = raw_channel
        else:
            default_channel = "local" if local_endpoint else "api"
        log_io_raw = os.getenv("ISLAND_AGENT_LOG_LLM_IO", "1").strip().lower()
        log_llm_io = log_io_raw in ("1", "true", "yes", "on")
        intent_endpoint = os.getenv("ISLAND_INTENT_ENDPOINT", "").strip()
        intent_model = os.getenv("ISLAND_INTENT_MODEL", "").strip()
        intent_api_key = os.getenv("ISLAND_INTENT_KEY", "").strip()
        intent_thinking_style = os.getenv("ISLAND_INTENT_THINKING_STYLE", "auto").strip().lower()
        if intent_thinking_style not in THINKING_STYLES:
            intent_thinking_style = "auto"
        intent_local_endpoint = os.getenv("ISLAND_INTENT_LOCAL_ENDPOINT", "").strip()
        intent_local_model = os.getenv("ISLAND_INTENT_LOCAL_MODEL", "").strip()
        intent_local_api_key = os.getenv("ISLAND_INTENT_LOCAL_KEY", "").strip()
        intent_local_thinking_style = os.getenv("ISLAND_INTENT_LOCAL_THINKING_STYLE", "auto").strip().lower()
        if intent_local_thinking_style not in THINKING_STYLES:
            intent_local_thinking_style = "auto"
        raw_intent_ch = os.getenv("ISLAND_INTENT_CHANNEL", "auto").strip().lower()
        intent_channel = raw_intent_ch if raw_intent_ch in ("auto", "api", "local") else "auto"
        try:
            intent_max_tokens = max(32, min(256, int(os.getenv("ISLAND_INTENT_MAX_TOKENS", "96").strip())))
        except (TypeError, ValueError):
            intent_max_tokens = 96
        try:
            intent_timeout_sec = max(0.8, min(15.0, float(os.getenv("ISLAND_INTENT_TIMEOUT_SEC", "3.0").strip())))
        except (TypeError, ValueError):
            intent_timeout_sec = 3.0
        try:
            api_quota_budget = max(1.0, float(os.getenv("ISLAND_API_QUOTA_BUDGET", "20.0").strip()))
        except (TypeError, ValueError):
            api_quota_budget = 20.0

        def _nonneg_int(env_key: str, default: int) -> int:
            try:
                return max(0, int(os.getenv(env_key, str(default)).strip()))
            except (TypeError, ValueError):
                return default

        def _nonneg_float(env_key: str, default: float) -> float:
            try:
                return max(0.0, float(os.getenv(env_key, str(default)).strip()))
            except (TypeError, ValueError):
                return default

        api_rate_per_min = _nonneg_int("ISLAND_API_RATE_PER_MIN", 12)
        api_rate_per_hour = _nonneg_int("ISLAND_API_RATE_PER_HOUR", 60)
        api_rate_per_day = _nonneg_int("ISLAND_API_RATE_PER_DAY", 30)
        api_min_interval_sec = _nonneg_float("ISLAND_API_MIN_INTERVAL_SEC", 1.5)
        api_global_per_hour = _nonneg_int("ISLAND_API_GLOBAL_PER_HOUR", 300)
        api_global_per_day = _nonneg_int("ISLAND_API_GLOBAL_PER_DAY", 1200)
        root = os.getenv("ISLAND_AGENT_MEMORY_ROOT", "").strip()
        return cls(
            offline=offline,
            offline_mode=mode,
            token=os.getenv("ISLAND_AGENT_TOKEN", "local-npc-lab").strip(),
            endpoint=endpoint,
            model=os.getenv("ISLAND_AI_MODEL", "deepseek-chat").strip(),
            api_key=key,
            memory_root=Path(root) if root else Path(__file__).resolve().parents[2] / "runtime" / "npc_memory",
            host=os.getenv("ISLAND_AGENT_HOST", "127.0.0.1").strip(),
            port=int(os.getenv("ISLAND_AGENT_PORT", "8092")),
            reflect_threshold=float(os.getenv("ISLAND_AGENT_REFLECT_THRESHOLD", "10.0")),
            max_tokens=_as_output_tokens(os.getenv("ISLAND_AI_MAX_TOKENS")),
            thinking=thinking,
            thinking_style=thinking_style,
            log_llm_io=log_llm_io,
            max_concurrency=max(1, int(os.getenv("ISLAND_AGENT_MAX_CONCURRENCY", "8") or "8")),
            local_endpoint=local_endpoint,
            local_model=local_model,
            local_api_key=local_key,
            local_node_label=local_node_label,
            local_sponsor=local_sponsor,
            local_thinking_style=local_thinking_style,
            local_fallback_to_api=local_fallback_to_api,
            local2_endpoint=local2_endpoint,
            local2_model=local2_model,
            local2_api_key=local2_key,
            local2_node_label=local2_node_label,
            local2_sponsor=local2_sponsor,
            local2_insecure_ssl=local2_insecure_ssl,
            local2_thinking_style=local2_thinking_style,
            default_channel=default_channel,
            api_quota_budget=api_quota_budget,
            api_rate_per_min=api_rate_per_min,
            api_rate_per_hour=api_rate_per_hour,
            api_rate_per_day=api_rate_per_day,
            api_min_interval_sec=api_min_interval_sec,
            api_global_per_hour=api_global_per_hour,
            api_global_per_day=api_global_per_day,
            intent_endpoint=intent_endpoint,
            intent_model=intent_model,
            intent_api_key=intent_api_key,
            intent_thinking_style=intent_thinking_style,
            intent_local_endpoint=intent_local_endpoint,
            intent_local_model=intent_local_model,
            intent_local_api_key=intent_local_api_key,
            intent_local_thinking_style=intent_local_thinking_style,
            intent_channel=intent_channel,
            intent_max_tokens=intent_max_tokens,
            intent_timeout_sec=intent_timeout_sec,
        )
