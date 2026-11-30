# -*- coding: utf-8 -*-

"""File-based tree memory with a single background writer.

Layout per world/npc:
  <root>/<world>/<npc>/state.json          cursor: run_epoch, last_event_id, salience_accum
  <root>/<world>/<npc>/profile.md          stable persona summary
  <root>/<world>/<npc>/observations/YYYY-MM-DD.jsonl   append-only leaves
  <root>/<world>/<npc>/topics/*.md         mid-level, cites observations
  <root>/<world>/<npc>/reflections/r-*.md  high-level tree nodes, cites below
  <root>/<world>/<npc>/INDEX.md            bounded entry index

This store is DERIVED. Godot decides what is worth remembering and who may
know it. Nothing here can authorize a world write or a "I did X" claim.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import tempfile
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .settings import Settings


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".tmp-", suffix=".part")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _safe_id(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", str(value))[:64] or "unknown"


class MemoryEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    world_id: str = Field(min_length=1, max_length=64)
    npc_id: str = Field(min_length=1, max_length=64)
    run_epoch: str = Field(min_length=1, max_length=128)
    source_event_id: int = Field(gt=0)
    via: str = Field(pattern="^(witness|hearsay)$")
    speaker: str = Field(default="", max_length=64)
    text: str = Field(max_length=400)
    tick: int = Field(ge=0)
    salience: float = Field(default=0.0, ge=0.0, le=1.0)
    certainty: str = Field(default="confirmed", pattern="^(confirmed|unconfirmed)$")


@dataclass
class MemoryNode:
    lines: list[str] = field(default_factory=list)


class MemoryTree:
    def __init__(self, settings: Settings) -> None:
        self._root = settings.memory_root
        self._threshold = settings.reflect_threshold
        self._queue: asyncio.Queue[MemoryEvent] = asyncio.Queue()
        self._worker: asyncio.Task | None = None
        self._counters: dict[tuple[str, str], float] = {}
        self._writes = 0

    def start(self) -> None:
        if self._worker is None:
            self._worker = asyncio.create_task(self._run(), name="memory-writer")

    async def stop(self) -> None:
        if self._worker is not None:
            self._worker.cancel()
            with suppress(asyncio.CancelledError):
                await self._worker
            self._worker = None

    def enqueue(self, event: MemoryEvent) -> None:
        """Fire-and-forget. Never awaited by the generation path."""
        self._queue.put_nowait(event)

    def _dir(self, world_id: str, npc_id: str) -> Path:
        return self._root / _safe_id(world_id) / _safe_id(npc_id)

    async def _run(self) -> None:
        while True:
            event = await self._queue.get()
            batch = [event]
            while len(batch) < 32:
                try:
                    batch.append(self._queue.get_nowait())
                except asyncio.QueueEmpty:
                    break
            try:
                for item in batch:
                    self._write_one(item)
            finally:
                for _ in batch:
                    self._queue.task_done()

    def _write_one(self, event: MemoryEvent) -> None:
        base = self._dir(event.world_id, event.npc_id)
        state_path = base / "state.json"
        state: dict[str, Any] = {}
        if state_path.exists():
            try:
                state = json.loads(state_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                state = {}
        # Drop stale-epoch writes: a restored game must not accept old events.
        if state.get("run_epoch") and str(state.get("run_epoch")) != str(event.run_epoch):
            return
        if event.source_event_id <= 0 or event.via not in {"witness", "hearsay"}:
            return
        if event.run_epoch and not state.get("run_epoch"):
            state["run_epoch"] = event.run_epoch

        day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        obs_dir = base / "observations"
        obs_dir.mkdir(parents=True, exist_ok=True)
        obs_path = obs_dir / f"{day}.jsonl"
        # Hearsay can never be promoted to confirmed here. This is a written
        # boundary: a report of a claim only proves someone said it.
        certainty = "unconfirmed" if event.via == "hearsay" else event.certainty
        row = {
            "source_event_id": event.source_event_id,
            "via": event.via,
            "certainty": certainty,
            "speaker": event.speaker,
            "text": event.text[:400],
            "tick": event.tick,
        }
        with obs_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())

        key = (event.world_id, event.npc_id)
        acc = float(self._counters.get(key, 0.0)) + max(0.0, min(1.0, event.salience))
        self._counters[key] = acc
        state["last_event_id"] = event.source_event_id
        state["salience_accum"] = round(acc, 4)
        state["updated_at"] = datetime.now(timezone.utc).isoformat()
        _atomic_write(state_path, json.dumps(state, ensure_ascii=False, indent=2))
        _atomic_write(base / "INDEX.md", self._render_index(base, state))
        self._writes += 1

        if acc >= self._threshold:
            self._write_reflection(base, key, acc)

    def _render_index(self, base: Path, state: dict) -> str:
        topics = sorted(p.stem for p in (base / "topics").glob("*.md")) if (base / "topics").exists() else []
        reflections = sorted(p.stem for p in (base / "reflections").glob("*.md")) if (base / "reflections").exists() else []
        lines = [
            "# NPC memory index",
            "",
            f"- run_epoch: {state.get('run_epoch', '')}",
            f"- last_event_id: {state.get('last_event_id', 0)}",
            f"- salience_accum: {state.get('salience_accum', 0)}",
            "",
            "## Topics",
        ]
        lines += [f"- topics/{name}.md" for name in topics[:40]] or ["- (none)"]
        lines += ["", "## Reflections"]
        lines += [f"- reflections/{name}.md" for name in reflections[-20:]] or ["- (none)"]
        return "\n".join(lines) + "\n"

    def _write_reflection(self, base: Path, key: tuple[str, str], acc: float) -> None:
        """Deterministic reflection node: aggregates recent observation refs.

        No LLM call here -- reflection is a structural summary with full source
        references, so it cannot hallucinate. An LLM-generated insight can be
        layered on top later without changing the storage contract.
        """
        obs_dir = base / "observations"
        rows: list[dict] = []
        for path in sorted(obs_dir.glob("*.jsonl"))[-3:]:
            for line in path.read_text(encoding="utf-8").splitlines()[-40:]:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        refs = [int(r["source_event_id"]) for r in rows if str(r.get("source_event_id", "")).isdigit()]
        if not refs:
            return
        refl_dir = base / "reflections"
        refl_dir.mkdir(parents=True, exist_ok=True)
        existing = len(list(refl_dir.glob("r-*.md")))
        name = f"r-{existing + 1:04d}"
        body = [
            f"# Reflection {name}",
            "",
            f"- accumulated_salience: {round(acc, 3)}",
            f"- source_event_ids: {refs[-40:]}",
            "- certainty: derived-from-observations",
            "",
            "This node summarizes the cited observations only. It does not add new facts.",
        ]
        _atomic_write(refl_dir / f"{name}.md", "\n".join(body) + "\n")
        self._counters[key] = 0.0

    def recall(self, world_id: str, npc_id: str, terms: list[str], limit: int = 3) -> list[dict]:
        """Keyword-only retrieval. No embeddings, no vector store."""
        base = self._dir(world_id, npc_id)
        obs_dir = base / "observations"
        if not obs_dir.exists():
            return []
        scored: list[tuple[float, dict]] = []
        for path in sorted(obs_dir.glob("*.jsonl")):
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                text = str(row.get("text", ""))
                score = float(sum(text.count(t) for t in terms if t))
                if score:
                    scored.append((score, row))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [row for _, row in scored[:limit]]
