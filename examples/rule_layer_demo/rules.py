"""Minimal reference rule layer for an AI NPC ("rules own the world, the model only acts").

This is a self-contained teaching example extracted from the design of
《爱、荒岛和大肥鱼》. It is NOT the production game code:
  * all numbers (thresholds, deltas) are placeholders chosen for readability;
  * the production game implements the same ideas in Godot (GDScript).

Core ideas demonstrated:
  1. The rule layer is the ONLY writer of world state.
  2. The model only returns a proposal: {"say": ..., "choice_id": ...}.
  3. A proposal is accepted only if request_id is new, world_revision is current,
     and choice_id is inside the whitelist computed by the rules *right now*.
  4. Result lines are shown only after the action has been committed.
  5. NPC context is filtered by who actually witnessed an event; hearsay is
     tagged "unverified" and never upgraded to fact automatically.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# ---- placeholder tuning (production values are different and kept private) ----
MOOD_MIN, MOOD_MAX = 0, 100
ANGRY_MOOD = 30          # mood below this => "upset" state
TENSION_LOCK = 2         # tension at/above this => helping actions are locked
INSULT_MOOD_DELTA = -40
APOLOGY_MOOD_DELTA = 10  # apology helps mood a bit but never raises trust
HOT_FOOD_MOOD_DELTA = 40

INSULT_WORDS = ("滚开", "滚", "闭嘴", "烦死了")
APOLOGY_WORDS = ("对不起", "抱歉", "我错了")
HOT_FOODS = ("胡萝卜浓汤", "热汤", "烤鱼")

# Actions that require goodwill. "chat" / "refuse" / "stop_follow" are always allowed.
HELP_ACTIONS = ("follow_me", "help_farm", "relay_message")
ALWAYS_ALLOWED = ("chat", "refuse", "stop_follow")


@dataclass
class NpcState:
    npc_id: str
    name: str
    trust: int = 2            # long-term relationship level (placeholder scale -1..5)
    mood: int = 70            # short-term mood 0..100
    tension: int = 0          # grudge 0..3
    following: bool = False


@dataclass
class Event:
    event_id: int
    summary: str
    witnesses: set[str]
    # npc_id -> source npc_id, for NPCs who only heard about it
    heard_from: dict[str, str] = field(default_factory=dict)


@dataclass
class Proposal:
    """What the model (or a scripted fallback) is allowed to return."""
    request_id: str
    world_revision: int
    npc_id: str
    choice_id: str
    say: str


class RuleError(Exception):
    pass


class World:
    def __init__(self, weekday: str = "周二") -> None:
        self.revision = 0
        self.weekday = weekday
        self.npcs: dict[str, NpcState] = {}
        self.events: list[Event] = []
        self._seen_requests: set[str] = set()

    # ------------------------------------------------------------------ state
    def add_npc(self, npc: NpcState) -> None:
        self.npcs[npc.npc_id] = npc
        self._bump()

    def _bump(self) -> None:
        self.revision += 1

    @staticmethod
    def _clamp(v: int) -> int:
        return max(MOOD_MIN, min(MOOD_MAX, v))

    def is_upset(self, npc_id: str) -> bool:
        n = self.npcs[npc_id]
        return n.mood < ANGRY_MOOD or n.tension >= TENSION_LOCK

    # ------------------------------------------------- deterministic reactions
    def on_player_said(self, npc_id: str, text: str) -> list[str]:
        """Deterministic state changes caused by what the player said.
        Runs BEFORE the model is asked anything. Returns a log of changes."""
        n = self.npcs[npc_id]
        log: list[str] = []
        if any(w in text for w in INSULT_WORDS):
            n.mood = self._clamp(n.mood + INSULT_MOOD_DELTA)
            n.tension = min(3, n.tension + 2)
            if n.following:
                n.following = False
                log.append("stop_follow (rule: insulted)")
            log.append(f"mood={n.mood} tension={n.tension}")
            self._bump()
        elif any(w in text for w in APOLOGY_WORDS):
            n.mood = self._clamp(n.mood + APOLOGY_MOOD_DELTA)
            n.tension = max(0, n.tension - 1)
            log.append(f"apology: mood={n.mood} tension={n.tension} trust={n.trust} (unchanged)")
            self._bump()
        return log

    def give_item(self, npc_id: str, item: str) -> list[str]:
        n = self.npcs[npc_id]
        if item in HOT_FOODS:
            n.mood = self._clamp(n.mood + HOT_FOOD_MOOD_DELTA)
            n.tension = 0
            self._bump()
            return [f"hot food: mood={n.mood} tension=0"]
        self._bump()  # the item still left the player's inventory: the world changed
        return ["gift accepted (no mood effect in demo)"]

    # ------------------------------------------------------------- whitelist
    def allowed_actions(self, npc_id: str, intent: str) -> list[str]:
        """Return the 2-5 action ids the model may choose from, right now."""
        n = self.npcs[npc_id]
        allowed = list(ALWAYS_ALLOWED)
        if not self.is_upset(npc_id) and n.trust >= 1:
            if intent == "follow" and not n.following:
                allowed.append("follow_me")
            if intent == "farm":
                allowed.append("help_farm")
            if intent == "relay":
                allowed.append("relay_message")
        return allowed[:5]

    # ---------------------------------------------------------------- commit
    def commit(self, p: Proposal, allowed: list[str]) -> str:
        """Validate and atomically apply a proposal. Returns the line to display.
        Raises RuleError if the proposal must be rejected."""
        if p.request_id in self._seen_requests:
            raise RuleError(f"duplicate request_id {p.request_id}")
        if p.world_revision != self.revision:
            raise RuleError(f"stale world_revision {p.world_revision} != {self.revision}")
        if p.choice_id not in allowed:
            raise RuleError(f"choice_id {p.choice_id!r} not in whitelist {allowed}")
        n = self.npcs[p.npc_id]
        # apply the action (single writer, all-or-nothing)
        if p.choice_id == "follow_me":
            n.following = True
        elif p.choice_id == "stop_follow":
            n.following = False
        self._seen_requests.add(p.request_id)
        self._bump()
        # the line is released only after the commit succeeded
        return p.say

    # ------------------------------------------------- witnesses & hearsay
    def record_event(self, summary: str, witnesses: set[str]) -> Event:
        ev = Event(len(self.events) + 1, summary, set(witnesses))
        self.events.append(ev)
        self._bump()
        return ev

    def tell(self, event_id: int, speaker: str, listener: str) -> None:
        """speaker passes an event on to listener (only if speaker knows it)."""
        ev = self.events[event_id - 1]
        if speaker not in ev.witnesses and speaker not in ev.heard_from:
            raise RuleError(f"{speaker} cannot spread an event they do not know")
        if listener not in ev.witnesses:
            ev.heard_from.setdefault(listener, speaker)
            self._bump()

    def context_for(self, npc_id: str) -> list[str]:
        """The ONLY event knowledge that may be sent to the model for this NPC."""
        out: list[str] = []
        for ev in self.events:
            if npc_id in ev.witnesses:
                out.append(f"[亲眼见过] {ev.summary}")
            elif npc_id in ev.heard_from:
                src = self.npcs.get(ev.heard_from[npc_id])
                out.append(f"[听{src.name if src else '别人'}说起·未核实] {ev.summary}")
        return out

    def facts_snapshot(self, npc_id: str) -> dict[str, Any]:
        n = self.npcs[npc_id]
        return {
            "weekday": self.weekday,
            "following": n.following,
            "mood": n.mood,
            "tension": n.tension,
            "trust": n.trust,
            "upset": self.is_upset(npc_id),
        }


def classify_intent(text: str) -> str:
    """Tiny keyword fallback. Production uses a small local model (see docs)."""
    if any(w in text for w in ("别跟", "滚开", "不用跟")):
        return "stop_follow"
    if any(w in text for w in ("跟我", "一起走", "陪我")):
        return "follow"
    if any(w in text for w in ("浇水", "收菜", "播种")):
        return "farm"
    if any(w in text for w in ("带话", "转告")):
        return "relay"
    return "chat"
