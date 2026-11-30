# -*- coding: utf-8 -*-

"""Per-connection session bookkeeping: request -> running asyncio task.

Stateless with respect to the world; only tracks in-flight generation so
cancel and disconnect can roll back cleanly.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

from .schemas import TurnResult


@dataclass
class Session:
    tasks: dict[str, asyncio.Task] = field(default_factory=dict)
    results: dict[str, TurnResult] = field(default_factory=dict)

    def track(self, request_id: str, task: asyncio.Task) -> None:
        self.tasks[request_id] = task

    def forget(self, request_id: str) -> None:
        self.tasks.pop(request_id, None)

    def cancel_all(self) -> None:
        for task in list(self.tasks.values()):
            if not task.done():
                task.cancel()
