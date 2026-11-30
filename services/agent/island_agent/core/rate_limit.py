# -*- coding: utf-8 -*-
"""Cloud API anti-abuse rate limiter (per-client sliding window + global budget cap).

Only guards paid cloud API calls (``api`` / ``fallback_api``). Free local GPU
nodes (e.g. GX10 ``local``) are never throttled by this guard.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone, timedelta
import time
from typing import Any

_TZ_CN = timezone(timedelta(hours=8))


@dataclass(frozen=True)
class RateLimitConfig:
    per_min: int = 12
    per_hour: int = 60
    per_day: int = 30
    min_interval_sec: float = 1.5
    global_per_hour: int = 300
    global_per_day: int = 1200


class CloudApiGuard:
    """In-memory sliding-window & daily-cap guard for paid cloud API calls."""

    def __init__(self, config: RateLimitConfig | None = None) -> None:
        self._cfg = config or RateLimitConfig()
        self._client_hits: dict[str, deque[float]] = {}
        self._client_day_counts: dict[str, int] = {}
        self._global_hour_hits: deque[float] = deque()
        self._global_day_key: str = ""
        self._global_day_count: int = 0
        self._blocked_count: int = 0
        self._last_prune: float = 0.0

    @staticmethod
    def _day_key_cn(epoch_sec: float | None = None) -> str:
        dt = datetime.fromtimestamp(epoch_sec, tz=_TZ_CN) if epoch_sec is not None else datetime.now(_TZ_CN)
        return dt.strftime("%Y-%m-%d")

    def _prune_global(self, now: float, wall_sec: float) -> None:
        cutoff_hour = now - 3600.0
        while self._global_hour_hits and self._global_hour_hits[0] < cutoff_hour:
            self._global_hour_hits.popleft()
        day = self._day_key_cn(wall_sec)
        if day != self._global_day_key:
            self._global_day_key = day
            self._global_day_count = 0
            self._client_day_counts.clear()

    def _prune_stale_clients(self, now: float) -> None:
        if (now - self._last_prune) < 300.0 and len(self._client_hits) < 512:
            return
        self._last_prune = now
        cutoff = now - 7200.0
        stale = [k for k, dq in self._client_hits.items() if not dq or dq[-1] < cutoff]
        for k in stale:
            self._client_hits.pop(k, None)

    def check_and_consume(
        self,
        client_key: str,
        *,
        now: float | None = None,
        wall_sec: float | None = None,
    ) -> tuple[bool, str, float]:
        """Check limits and consume 1 token if allowed.

        Returns ``(allowed, reason_code, retry_after_sec)``.
        """
        t = time.monotonic() if now is None else float(now)
        w = time.time() if wall_sec is None else float(wall_sec)
        key = (client_key or "anonymous").strip() or "anonymous"

        self._prune_global(t, w)
        self._prune_stale_clients(t)

        # 1. Global daily budget cap
        if self._cfg.global_per_day > 0 and self._global_day_count >= self._cfg.global_per_day:
            self._blocked_count += 1
            return False, "api_global_day_limit", 3600.0

        # 2. Per-client daily budget cap
        client_day_used = self._client_day_counts.get(key, 0)
        if self._cfg.per_day > 0 and client_day_used >= self._cfg.per_day:
            self._blocked_count += 1
            return False, "api_client_day_limit", 3600.0

        # 3. Global hourly budget cap
        if self._cfg.global_per_hour > 0 and len(self._global_hour_hits) >= self._cfg.global_per_hour:
            self._blocked_count += 1
            retry = max(1.0, 3600.0 - (t - self._global_hour_hits[0]))
            return False, "api_global_hour_limit", round(retry, 1)

        dq = self._client_hits.get(key)
        if dq is None:
            dq = deque()
            self._client_hits[key] = dq
        cutoff_hour = t - 3600.0
        while dq and dq[0] < cutoff_hour:
            dq.popleft()

        # 4. Per-client minimum interval cooldown
        if self._cfg.min_interval_sec > 0.0 and dq:
            elapsed = t - dq[-1]
            if elapsed < self._cfg.min_interval_sec:
                self._blocked_count += 1
                return False, "api_too_fast", round(max(0.2, self._cfg.min_interval_sec - elapsed), 1)

        # 5. Per-client per-minute sliding window
        if self._cfg.per_min > 0:
            cutoff_min = t - 60.0
            in_min = 0
            oldest_in_min = t
            for ts in reversed(dq):
                if ts >= cutoff_min:
                    in_min += 1
                    oldest_in_min = ts
                else:
                    break
            if in_min >= self._cfg.per_min:
                self._blocked_count += 1
                retry = max(1.0, 60.0 - (t - oldest_in_min))
                return False, "api_rate_per_min", round(retry, 1)

        # 6. Per-client per-hour sliding window
        if self._cfg.per_hour > 0 and len(dq) >= self._cfg.per_hour:
            self._blocked_count += 1
            retry = max(1.0, 3600.0 - (t - dq[0]))
            return False, "api_rate_per_hour", round(retry, 1)

        # Allowed -> record usage
        dq.append(t)
        self._client_day_counts[key] = client_day_used + 1
        self._global_hour_hits.append(t)
        self._global_day_count += 1
        return True, "", 0.0

    def snapshot(
        self,
        client_key: str = "",
        *,
        now: float | None = None,
        wall_sec: float | None = None,
    ) -> dict[str, Any]:
        """Sanitized anti-abuse stats (never exposes client IPs or keys)."""
        t = time.monotonic() if now is None else float(now)
        w = time.time() if wall_sec is None else float(wall_sec)
        self._prune_global(t, w)
        key = (client_key or "").strip()
        c_day_used = self._client_day_counts.get(key, 0) if key else 0
        c_day_limit = self._cfg.per_day
        g_day_limit = self._cfg.global_per_day
        return {
            "per_min_limit": self._cfg.per_min,
            "per_hour_limit": self._cfg.per_hour,
            "client_day_used": c_day_used,
            "client_day_limit": c_day_limit,
            "client_day_exhausted": bool(c_day_limit > 0 and c_day_used >= c_day_limit),
            "min_interval_sec": self._cfg.min_interval_sec,
            "global_hour_used": len(self._global_hour_hits),
            "global_hour_limit": self._cfg.global_per_hour,
            "global_day_used": self._global_day_count,
            "global_day_limit": g_day_limit,
            "global_day_exhausted": bool(g_day_limit > 0 and self._global_day_count >= g_day_limit),
            "blocked_count": self._blocked_count,
        }
