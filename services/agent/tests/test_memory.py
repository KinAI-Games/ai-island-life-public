# -*- coding: utf-8 -*-

"""Memory tree tests: derived index only, never a world authority."""

from __future__ import annotations

import time

from fastapi.testclient import TestClient

from island_agent.core.settings import Settings
from island_agent.server import create_app


def _settings(root, threshold=10.0) -> Settings:
    return Settings(
        offline=True,
        offline_mode="valid_reply",
        token="local-npc-lab",
        endpoint="",
        model="offline-script",
        api_key="",
        memory_root=root,
        host="127.0.0.1",
        port=8092,
        reflect_threshold=threshold,
    )


def _event(eid, text, epoch="e1", via="witness", salience=0.2):
    return {
        "world_id": "w1",
        "npc_id": "gardener",
        "run_epoch": epoch,
        "source_event_id": eid,
        "via": via,
        "speaker": "player",
        "text": text,
        "tick": eid,
        "salience": salience,
    }


def _wait():
    time.sleep(0.4)


def test_memory_write_recall(tmp_path):
    with TestClient(create_app(_settings(tmp_path))) as c:
        assert c.post("/agent/memory", json=_event(1, "玩家给了莓果种子")).json()["queued"]
        _wait()
        rows = c.post(
            "/agent/memory/recall", json={"world_id": "w1", "npc_id": "gardener", "terms": ["莓果"]}
        ).json()["rows"]
        assert len(rows) == 1 and rows[0]["source_event_id"] == 1


def test_stale_epoch_ignored(tmp_path):
    with TestClient(create_app(_settings(tmp_path))) as c:
        c.post("/agent/memory", json=_event(1, "有效事件", epoch="e1"))
        _wait()
        c.post("/agent/memory", json=_event(2, "过期事件", epoch="e2"))
        _wait()
        rows = c.post(
            "/agent/memory/recall",
            json={"world_id": "w1", "npc_id": "gardener", "terms": ["过期"]},
        ).json()["rows"]
        assert rows == []


def test_hearsay_is_marked_unconfirmed(tmp_path):
    with TestClient(create_app(_settings(tmp_path))) as c:
        c.post("/agent/memory", json=_event(3, "听说商人来了", via="hearsay"))
        _wait()
        rows = c.post(
            "/agent/memory/recall",
            json={"world_id": "w1", "npc_id": "gardener", "terms": ["商人"]},
        ).json()["rows"]
        assert rows and rows[0]["certainty"] == "unconfirmed"


def test_reflection_tree_created_on_threshold(tmp_path):
    with TestClient(create_app(_settings(tmp_path, threshold=0.5))) as c:
        for i in range(1, 5):
            c.post("/agent/memory", json=_event(i, f"事件{i}", salience=0.2))
        _wait()
        refl = tmp_path / "w1" / "gardener" / "reflections"
        assert list(refl.glob("r-*.md")), "expected a reflection node past threshold"
        state = (tmp_path / "w1" / "gardener" / "state.json").read_text(encoding="utf-8")
        assert "salience_accum" in state
