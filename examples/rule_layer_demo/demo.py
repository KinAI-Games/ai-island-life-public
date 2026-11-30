"""Run: python demo.py   (no dependencies; set DEMO_LLM_ENDPOINT to use a real model)

Scenario: "骂她，她真的会走" — follow, insult, refusal, stale proposal rejected,
hot soup, recovery, and witness-filtered knowledge.
"""
from __future__ import annotations

import json
import pathlib
import uuid

from llm import propose
from rules import NpcState, Proposal, RuleError, World, classify_intent

HERE = pathlib.Path(__file__).parent
PERSONA = json.loads((HERE / "persona_bff.json").read_text(encoding="utf-8"))


def turn(world: World, npc_id: str, player_text: str) -> None:
    print(f"\n玩家：{player_text}")
    for change in world.on_player_said(npc_id, player_text):   # 1. deterministic rules first
        print(f"  [规则] {change}")
    intent = classify_intent(player_text)                         # 2. intent channel
    allowed = world.allowed_actions(npc_id, intent)               # 3. whitelist from current state
    revision = world.revision
    proposal, source = propose(PERSONA, world.facts_snapshot(npc_id),
                               world.context_for(npc_id), player_text, intent, allowed)
    p = Proposal(str(uuid.uuid4()), revision, npc_id, proposal["choice_id"], proposal["say"])
    try:
        line = world.commit(p, allowed)                           # 4. validate + atomic commit
        print(f"  [意图={intent} 白名单={allowed} 选择={p.choice_id} 来源={source}]")
        print(f"{PERSONA['name']}：{line}")                       # 5. line shown only after commit
    except RuleError as e:
        print(f"  [拒绝提交] {e} -> 改用规则兜底台词")
        print(f"{PERSONA['name']}：嗯……我想想。")


def main() -> None:
    w = World(weekday="周二")
    w.add_npc(NpcState("bff", PERSONA["name"]))
    w.add_npc(NpcState("neighbor", "邻居"))

    turn(w, "bff", "跟我来，一起去海边")
    turn(w, "bff", "滚开，别跟着我了")
    turn(w, "bff", "帮我去浇水")                                   # locked while upset

    print("\n--- 过期提议演示：模型回复到达前世界已变化 ---")
    old_rev = w.revision
    w.give_item("bff", "海螺")                                     # world changes meanwhile
    try:
        w.commit(Proposal("late-1", old_rev, "bff", "chat", "（迟到的回复）"), ["chat"])
    except RuleError as e:
        print(f"  [拒绝提交] {e}")

    print("\n--- 送一碗热汤 ---")
    for change in w.give_item("bff", "胡萝卜浓汤"):
        print(f"  [规则] {change}")
    turn(w, "bff", "跟我来嘛，我们和好吧")

    print("\n--- 见证者过滤 ---")
    ev = w.record_event("玩家在海边钓到一条大鱼", witnesses={"bff"})
    print(f"  大肥鱼的上下文：{w.context_for('bff')}")
    print(f"  邻居的上下文（没在场）：{w.context_for('neighbor')}")
    w.tell(ev.event_id, "bff", "neighbor")
    print(f"  大肥鱼转告后，邻居的上下文：{w.context_for('neighbor')}")


if __name__ == "__main__":
    main()
