"""Run: python -m unittest test_rules.py   (from examples/rule_layer_demo)"""
import unittest

from rules import NpcState, Proposal, RuleError, World


def make_world() -> World:
    w = World()
    w.add_npc(NpcState("bff", "大肥鱼"))
    w.add_npc(NpcState("neighbor", "邻居"))
    return w


class RuleLayerTest(unittest.TestCase):
    def test_insult_stops_following_and_locks_help(self):
        w = make_world()
        allowed = w.allowed_actions("bff", "follow")
        w.commit(Proposal("r1", w.revision, "bff", "follow_me", "走！"), allowed)
        self.assertTrue(w.npcs["bff"].following)
        w.on_player_said("bff", "滚开")
        self.assertFalse(w.npcs["bff"].following)
        self.assertNotIn("help_farm", w.allowed_actions("bff", "farm"))
        self.assertNotIn("follow_me", w.allowed_actions("bff", "follow"))

    def test_model_cannot_pick_action_outside_whitelist(self):
        w = make_world()
        w.on_player_said("bff", "滚开")
        allowed = w.allowed_actions("bff", "follow")
        with self.assertRaises(RuleError):
            w.commit(Proposal("r2", w.revision, "bff", "follow_me", "好呀"), allowed)
        self.assertFalse(w.npcs["bff"].following)

    def test_stale_revision_and_duplicate_request_rejected(self):
        w = make_world()
        rev = w.revision
        w.give_item("bff", "海螺")
        with self.assertRaises(RuleError):
            w.commit(Proposal("r3", rev, "bff", "chat", "..."), ["chat"])
        w.commit(Proposal("r4", w.revision, "bff", "chat", "..."), ["chat"])
        with self.assertRaises(RuleError):
            w.commit(Proposal("r4", w.revision, "bff", "chat", "..."), ["chat"])

    def test_apology_does_not_raise_trust_hot_food_clears_tension(self):
        w = make_world()
        trust = w.npcs["bff"].trust
        w.on_player_said("bff", "滚开")
        w.on_player_said("bff", "对不起")
        self.assertEqual(w.npcs["bff"].trust, trust)  # apology never raises long-term trust
        w.on_player_said("bff", "滚开")                 # insulted again
        self.assertTrue(w.is_upset("bff"))
        w.give_item("bff", "胡萝卜浓汤")
        self.assertEqual(w.npcs["bff"].tension, 0)
        self.assertFalse(w.is_upset("bff"))
        self.assertIn("follow_me", w.allowed_actions("bff", "follow"))

    def test_witness_filter_and_hearsay(self):
        w = make_world()
        ev = w.record_event("玩家钓到大鱼", {"bff"})
        self.assertEqual(w.context_for("neighbor"), [])
        with self.assertRaises(RuleError):
            w.tell(ev.event_id, "neighbor", "bff")
        w.tell(ev.event_id, "bff", "neighbor")
        ctx = w.context_for("neighbor")
        self.assertEqual(len(ctx), 1)
        self.assertIn("未核实", ctx[0])
        self.assertIn("亲眼见过", w.context_for("bff")[0])


if __name__ == "__main__":
    unittest.main()
