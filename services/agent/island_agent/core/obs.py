# -*- coding: utf-8 -*-

"""Terminal + rotating file observability for the LLM path.

Adapted from bigfish-preflight-public/core/log/logger.py:
- one loguru stderr sink and one rotating file sink per process;
- structured, allowlisted error events via ServiceLog.event();
- no third-party logging bridge.

Rule: secrets are never emitted. The API key, bearer tokens and the WS auth
token stay out of every sink; ``redact()`` is the last-resort scrub for any
free-form text. Prompt and completion *content* is logged on purpose (it is
the only way to tell "the model was dumb" apart from "the model never ran"),
and is gated by ISLAND_AGENT_LOG_LLM_IO so it can be switched off.
"""

from __future__ import annotations

import logging
import os
import re
import sys
from contextlib import suppress
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

from loguru import logger

__all__ = [
    "log",
    "ServiceLog",
    "configure_service_log",
    "log_event",
    "default_log_dir",
    "safe_endpoint",
    "safe_model_label",
    "redact",
    "one_line",
    "LOG_TEXT_LIMIT",
]

_LOG_FORMAT = "{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | {message}"
_sink_ids: list[int] = []

log = logger


class ServiceLog:
    """Stderr + rotating file sinks, plus allowlisted structured events."""

    EVENTS = frozenset(
        {
            "request_failed",
            "agent_model_error",
            "agent_model_timeout",
            "agent_output_rejected",
        }
    )
    ALLOWED_FIELDS = frozenset(
        {
            "request_id",
            "conversation_id",
            "turn_id",
            "world_id",
            "npc_id",
            "model",
            "error_code",
            "exception_type",
            "exception_message",
            "traceback",
            "status",
            "duration_ms",
            "trace_id",
            "status_code",
        }
    )

    def __init__(self, log_dir: Path | str) -> None:
        directory = Path(log_dir)
        directory.mkdir(parents=True, exist_ok=True)
        self.instance_id = uuid4().hex
        self.log_dir = directory
        self.sinks: list[int] = []
        options = dict(
            level="INFO",
            format=_LOG_FORMAT,
            diagnose=False,
            backtrace=False,
        )
        # Drop loguru's default handler and any sinks installed by an older
        # ServiceLog in this process; another process keeps its own sinks.
        with suppress(ValueError):
            logger.remove(0)
        self._remove_sinks(_sink_ids)
        self.sinks.append(logger.add(sys.stderr, **options))
        self.sinks.append(
            logger.add(
                directory / "agent-server.log",
                rotation="1 day",
                retention="30 days",
                encoding="utf-8",
                **options,
            )
        )
        _sink_ids.extend(self.sinks)
        self.logger = logger.bind(service_instance=self.instance_id)
        # The OTLP gRPC exporter may log endpoint details. Its errors are
        # counted locally instead of leaking a URL.
        for name in (
            "opentelemetry.exporter.otlp.proto.grpc.exporter",
            "opentelemetry.exporter.otlp.proto.grpc.trace_exporter",
        ):
            logging.getLogger(name).disabled = True

    @staticmethod
    def _remove_sinks(sink_ids: list[int]) -> None:
        for sink_id in sink_ids:
            with suppress(ValueError):
                logger.remove(sink_id)
        sink_ids.clear()

    def event(self, name: str, request_id: str | None = None, **fields: object) -> None:
        """Emit an allowlisted, redacted event. Unknown fields are dropped."""
        if name not in self.EVENTS:
            raise ValueError("Unknown log event")
        reference = (
            request_id
            if request_id
            and len(request_id) == 32
            and all(c in "0123456789abcdef" for c in request_id)
            else "-"
        )
        safe: dict[str, str] = {}
        for key, value in fields.items():
            if key not in self.ALLOWED_FIELDS:
                continue
            limit = 3000 if key == "traceback" else 500
            safe[key] = redact(value)[:limit]
        suffix = " ".join(f"{key}={value}" for key, value in safe.items())
        level = "WARNING" if name == "agent_output_rejected" else "ERROR"
        self.logger.log(
            level,
            "{} request_id={}{}",
            name,
            reference,
            (" " + suffix) if suffix else "",
        )

    def close(self) -> None:
        self._remove_sinks(self.sinks)
        self._remove_sinks(_sink_ids)


_service_log: ServiceLog | None = None


def configure_service_log(log_dir: Path | str) -> ServiceLog:
    """Install the reference-style sinks once and remember them for events."""
    global _service_log
    if _service_log is not None:
        _service_log.close()
    _service_log = ServiceLog(log_dir)
    return _service_log


def log_event(name: str, request_id: str | None = None, **fields: object) -> None:
    """Structured event helper; no-op when the service logger is not installed."""
    if _service_log is not None:
        _service_log.event(name, request_id, **fields)


def default_log_dir(settings) -> Path:
    """Resolve the log directory: explicit env, else repository-root logs/.

    Derive the default from this file's location instead of the current
    working directory or memory_root, so it stays stable when the service is
    started by a bat script from any directory.
    """
    raw = os.getenv("ISLAND_AGENT_LOG_DIR", "").strip()
    if raw:
        return Path(raw)
    # <repo>/services/agent/island_agent/core/obs.py -> parents[4] is <repo>;
    # in shallow container paths like /app/island_agent/core/obs.py, fall back to /app/logs.
    _parents = Path(__file__).resolve().parents
    return (_parents[4] if len(_parents) > 4 else _parents[min(2, len(_parents) - 1)]) / "logs"


def safe_endpoint(endpoint: str) -> str:
    """Return a host+path label with query/fragment/userinfo stripped.

    Endpoints can carry keys in the query string (?api_key=...) or userinfo;
    both are dropped so a copied log line can never leak a credential.
    """
    endpoint = (endpoint or "").strip()
    if not endpoint:
        return "-"
    try:
        parts = urlsplit(endpoint)
        host = parts.hostname or ""
        if parts.port:
            host = f"{host}:{parts.port}"
        path = parts.path or ""
        # Keep at most two path segments for context, drop anything query-like.
        segments = [s for s in path.split("/") if s][:2]
        label = "/".join(segments)
        return f"{host}/{label}" if label else host or "-"
    except Exception:  # noqa: BLE001 - logging must never break the request
        return "-"


def safe_model_label(settings) -> str:
    """Short mode/model label, no keys, no endpoint query."""
    if getattr(settings, "offline", False):
        return f"offline:{getattr(settings, 'offline_mode', '-')}"
    model = str(getattr(settings, "model", "") or "-")
    return model[:64]


def redact(text: object) -> str:
    """Last-resort scrub for any free-form text that must be logged."""
    s = str(text)
    # Bearer tokens and sk- style keys anywhere in a string.
    s = re.sub(r"(?i)bearer\s+[a-z0-9._\-]+", "Bearer ***", s)
    s = re.sub(r"\bsk-[a-z0-9._\-]{6,}", "sk-***", s)
    # key=value / key: value pairs with a sensitive-ish name.
    s = re.sub(
        r"(?i)(api[_-]?key|token|secret|password|authorization)(\s*[=:]\s*)(\S+)",
        r"\1\2***",
        s,
    )
    return s


# Prompts are capped when dumped: the system prompt alone may reach 20k chars,
# which would bury every other line in the rotating file.
LOG_TEXT_LIMIT = 6000


def one_line(text: object, limit: int = LOG_TEXT_LIMIT) -> str:
    """Redact, flatten and truncate free text for a single log line.

    Real newlines are escaped so one request still occupies one line: a
    multi-line prompt otherwise breaks every grep and makes the rotating file
    unreadable. The escaped form stays copy-paste reversible.
    """
    flat = redact(text).replace("\r\n", "\n").replace("\r", "\n")
    flat = flat.replace("\n", "\\n").replace("\t", "\\t")
    if len(flat) > limit:
        return f"{flat[:limit]}...<truncated {len(flat) - limit} chars>"
    return flat
