from __future__ import annotations

from datetime import datetime, timedelta, timezone

from island_agent.core.rate_limit import CloudApiGuard, RateLimitConfig

_TZ_CN = timezone(timedelta(hours=8))


def test_per_client_and_global_daily_quota_with_midnight_reset():
    guard = CloudApiGuard(
        RateLimitConfig(
            per_min=100,
            per_hour=100,
            per_day=3,
            min_interval_sec=0.0,
            global_per_hour=100,
            global_per_day=5,
        )
    )
    day1 = datetime(2026, 11, 30, 21, 0, 0, tzinfo=_TZ_CN).timestamp()
    day2 = datetime(2026, 12, 1, 0, 1, 0, tzinfo=_TZ_CN).timestamp()

    # User A consumes 3/3 daily quota -> 4th blocked with api_client_day_limit
    for i in range(3):
        ok, reason, _ = guard.check_and_consume("ms:userA", now=10.0 + i, wall_sec=day1)
        assert ok and reason == ""
    ok, reason, _ = guard.check_and_consume("ms:userA", now=20.0, wall_sec=day1)
    assert not ok and reason == "api_client_day_limit"

    snap_a = guard.snapshot("ms:userA", now=21.0, wall_sec=day1)
    assert snap_a["client_day_used"] == 3
    assert snap_a["client_day_limit"] == 3
    assert snap_a["client_day_exhausted"] is True
    assert snap_a["global_day_used"] == 3
    assert snap_a["global_day_limit"] == 5
    assert snap_a["global_day_exhausted"] is False

    # User B still has quota until global daily cap (5) is reached
    for i in range(2):
        ok, reason, _ = guard.check_and_consume("ms:userB", now=30.0 + i, wall_sec=day1)
        assert ok and reason == ""
    ok, reason, _ = guard.check_and_consume("ms:userB", now=40.0, wall_sec=day1)
    assert not ok and reason == "api_global_day_limit"

    snap_b = guard.snapshot("ms:userB", now=41.0, wall_sec=day1)
    assert snap_b["client_day_used"] == 2
    assert snap_b["client_day_exhausted"] is False
    assert snap_b["global_day_used"] == 5
    assert snap_b["global_day_exhausted"] is True

    # Beijing midnight reset clears both per-client and global daily counts
    snap_reset = guard.snapshot("ms:userA", now=5000.0, wall_sec=day2)
    assert snap_reset["client_day_used"] == 0
    assert snap_reset["global_day_used"] == 0
    assert snap_reset["client_day_exhausted"] is False
    assert snap_reset["global_day_exhausted"] is False
    ok, reason, _ = guard.check_and_consume("ms:userA", now=5001.0, wall_sec=day2)
    assert ok and reason == ""
