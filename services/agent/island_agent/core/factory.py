# -*- coding: utf-8 -*-

"""Generation factory: model + formatter wiring.

No execution toolkit is registered. The AgentScope model's public
``generate_structured_output`` is used by the turn layer (four-tier fallback:
forced -> auto -> no_think -> none), so schema compliance is enforced by a
function call whenever the provider supports it.
"""

from __future__ import annotations

import ipaddress
from urllib.parse import urlsplit, urlunsplit

from agentscope.credential import OpenAICredential
from agentscope.formatter import OpenAIChatFormatter
from agentscope.model import OpenAIChatModel
from pydantic import SecretStr

from .offline_model import OfflineChatModel
from .schemas import NPC_TURN_SCHEMA
from .settings import DEFAULT_OUTPUT_TOKENS, MIN_OUTPUT_TOKENS, Settings

__all__ = [
    "NPC_TURN_SCHEMA",
    "create_model",
    "normalize_base_url",
    "thinking_kwargs",
]

# Suffixes a user may paste into ISLAND_AI_ENDPOINT. The OpenAI SDK appends
# "/chat/completions" itself, so keeping these would double the path and the
# provider answers 400 "url error".
_ENDPOINT_SUFFIXES = ("/chat/completions", "/completions")

# Model families that accept an explicit thinking on/off switch. Sending the
# flag to anything else risks a 400 from a server that validates its request
# body (plain qwen-plus, gpt-4.1, deepseek-chat, local llama.cpp ...), so the
# switch is only added for these prefixes.
_THINKING_SWITCH_PREFIXES = ("qwen3", "qwen-3", "qwq")
_DEEPSEEK_THINKING_PREFIXES = ("deepseek-flash", "deepseek-v4")
_THINKING_STYLES = ("auto", "chat_template", "top_level", "none")
_CLOUD_TOP_LEVEL_THINKING_HOSTS = (
    "dashscope.aliyuncs.com",
    "dashscope-intl.aliyuncs.com",
    "api-inference.modelscope.cn",
    "api.modelscope.cn",
)


def _supports_thinking_switch(model: str) -> bool:
    name = (model or "").strip().lower()
    if not name:
        return False
    base = name.rsplit("/", 1)[-1]
    return any(name.startswith(prefix) or base.startswith(prefix) for prefix in _THINKING_SWITCH_PREFIXES)


def _is_ip_host(host: str) -> bool:
    if not host:
        return False
    try:
        ipaddress.ip_address(host.strip("[]"))
        return True
    except ValueError:
        return False


def _use_chat_template_thinking(endpoint: str) -> bool:
    """Self-hosted vLLM/SGLang/llama.cpp servers (localhost OR remote GPU IP)
    expect thinking toggle under chat_template_kwargs; DashScope/ModelScope
    cloud endpoints expect top-level enable_thinking."""
    host = (urlsplit(endpoint or "").hostname or "").lower()
    if host in _CLOUD_TOP_LEVEL_THINKING_HOSTS:
        return False
    if host in ("127.0.0.1", "localhost", "0.0.0.0", "::1") or _is_ip_host(host):
        return True
    return False


def _supports_deepseek_thinking_toggle(model: str) -> bool:
    name = (model or "").strip().lower()
    if not name:
        return False
    base = name.rsplit("/", 1)[-1]
    return any(name.startswith(prefix) or base.startswith(prefix) for prefix in _DEEPSEEK_THINKING_PREFIXES)


def thinking_kwargs(model: str, mode: str = "auto", endpoint: str = "", style: str = "auto") -> dict:
    """Return the request-body fragment that controls reasoning.

    ``mode``:
      ``auto`` / ``off`` -> disable reasoning on switch-capable families.
      ``on``             -> enable reasoning on switch-capable families.
    ``style``:
      ``auto``          -> chat_template_kwargs for localhost/IP self-hosted
                           servers; top-level enable_thinking for cloud hosts;
                           thinking.type for DeepSeek V4/Flash cloud API.
      ``chat_template`` -> always {"chat_template_kwargs": {"enable_thinking": ...}}
      ``top_level``     -> always {"enable_thinking": ...}
      ``none``          -> send no thinking toggle (safe for strict proxies/Ollama).
    """
    clean_style = (style or "auto").strip().lower()
    if clean_style not in _THINKING_STYLES:
        clean_style = "auto"
    if clean_style == "none":
        return {}
    enabled = mode == "on"
    if _supports_deepseek_thinking_toggle(model):
        return {"thinking": {"type": "enabled" if enabled else "disabled"}}
    if not _supports_thinking_switch(model):
        return {}
    if clean_style == "chat_template":
        return {"chat_template_kwargs": {"enable_thinking": enabled}}
    if clean_style == "top_level":
        return {"enable_thinking": enabled}
    if _use_chat_template_thinking(endpoint):
        return {"chat_template_kwargs": {"enable_thinking": enabled}}
    return {"enable_thinking": enabled}


def create_model(settings: Settings):
    """Build the chat model. No network request happens at construction."""
    if settings.offline:
        return OfflineChatModel(mode=settings.offline_mode)
    credential = OpenAICredential(
        api_key=SecretStr(settings.api_key or "no-key"),
        base_url=normalize_base_url(settings.endpoint),
    )
    # A capped budget plus a model that reasons first means the reasoning block
    # can consume everything and no function call is ever emitted, which
    # surfaces as "Failed to generate structured output for model". Disabling
    # the switch where it exists keeps the budget for the actual line, and the
    # floor of 256 leaves room for a reasoning model that cannot be switched.
    extra_body = thinking_kwargs(
        settings.model,
        getattr(settings, "thinking", "auto"),
        settings.endpoint,
        getattr(settings, "thinking_style", "auto"),
    )
    max_tokens = int(getattr(settings, "max_tokens", DEFAULT_OUTPUT_TOKENS) or DEFAULT_OUTPUT_TOKENS)
    return OpenAIChatModel(
        credential=credential,
        model=settings.model,
        stream=False,
        context_size=32768,
        formatter=OpenAIChatFormatter(),
        parameters=OpenAIChatModel.Parameters(
            max_tokens=max(MIN_OUTPUT_TOKENS, max_tokens),
            temperature=1.0,
        ),
        **({"extra_body": extra_body} if extra_body else {}),
    )


def normalize_base_url(endpoint: str) -> str:
    """Turn a pasted OpenAI-compatible URL into the SDK's ``base_url``.

    Accepts bare host:port, base URL, or full chat/completions URL:
      http://1.2.3.4:11434                   -> http://1.2.3.4:11434/v1
      .../compatible-mode/v1/chat/completions -> .../compatible-mode/v1
      .../compatible-mode/v1                  -> unchanged
    Query and fragment are dropped: credentials there are never needed and
    would leak into provider error messages.
    """
    raw = (endpoint or "").strip()
    if not raw:
        return ""
    parts = urlsplit(raw)
    path = parts.path.rstrip("/")
    lowered = path.lower()
    for suffix in _ENDPOINT_SUFFIXES:
        if lowered.endswith(suffix):
            path = path[: -len(suffix)].rstrip("/")
            break
    if not path:
        path = "/v1"
    return urlunsplit((parts.scheme, parts.netloc, path, "", ""))
