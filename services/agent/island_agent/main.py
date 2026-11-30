# -*- coding: utf-8 -*-

"""Entrypoint: uv run --frozen python -m island_agent.main"""

from __future__ import annotations

import uvicorn

from .server import create_app
from .core.factory import normalize_base_url
from .core.settings import Settings
from .core.obs import (
    configure_service_log,
    default_log_dir,
    log,
    safe_endpoint,
    safe_model_label,
)


def main() -> None:
    settings = Settings.from_env()
    log_dir = default_log_dir(settings)
    service_log = configure_service_log(log_dir)
    log.info("[boot] log_dir={}", log_dir)
    # Log the base URL actually handed to the SDK, not the raw env value: a
    # pasted ".../chat/completions" would otherwise look correct while the
    # request silently went to ".../chat/completions/chat/completions".
    log.info(
        "[boot] listening={}:{} | world_owner=godot | model={} | base_url={}",
        settings.host,
        settings.port,
        safe_model_label(settings),
        safe_endpoint(normalize_base_url(settings.endpoint)),
    )
    if settings.offline:
        log.info("[boot] OFFLINE mode - no real LLM request will be sent.")
    try:
        app = create_app(settings)
        uvicorn.run(app, host=settings.host, port=settings.port, log_level="info")
    finally:
        service_log.close()


if __name__ == "__main__":
    main()
