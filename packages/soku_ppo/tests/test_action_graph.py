from dataclasses import replace
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from soku_ppo.action_level.actions import AgentAction as A, ACTION_ORDER
from soku_ppo.action_level.graph import ActionGraph, AvailabilityStatus as Status
from soku_ppo.action_level.resolver import LegalActionResolver
from soku_ppo.action_level.state import GameState, InputDebug
from soku_ppo.action_level.gate import DecisionGate
from soku_ppo.action_level.controller import ActionController


def state(**kwargs):
    return replace(GameState(in_battle=True, character=0, flags_valid=True, combat_valid=True,
        move_lock=10, action_lock=20, spirit=1000, action=300, flags=32, collision=2,
        contact=True, skills=(0, 0, 0, 0), skill_levels=(0, 0, 0, 0),
        pattern_locks=((302, 20, 30), (400, 30, 40), (500, 50, 99))), **kwargs)


class GraphTests(unittest.TestCase):
    def setUp(self):
        self.graph = ActionGraph()
        self.resolver = LegalActionResolver(self.graph)

    def test_all_edges_have_sources_and_conditions(self):
        required = {"grounded", "airborne", "contact", "cancellable", "highJumpCancellable",
                    "spirit", "skill_equipment", "weather", "input_buffer", "source_action_frame",
                    "source_action_block", "source_pose", "character_rule"}
        for edge in self.graph.data["edges"]:
            self.assertTrue(edge["source_reference"])
            self.assertTrue(required <= edge["conditions"].keys())
            self.assertIn(A(edge["target"]), ACTION_ORDER)

    def test_wait_legal_during_cancel_but_not_locked(self):
        self.assertTrue(self.resolver.resolve_legal_actions(state()).allows(A.WAIT))
        locked = state(flags=0, collision=0)
        self.assertFalse(self.resolver.resolve_legal_actions(locked).allows(A.WAIT))
        self.assertFalse(DecisionGate(self.resolver).should_request_action(locked))

    def test_current_collision_overrides_old_contact_latch(self):
        self.assertFalse(self.resolver.resolve_legal_actions(state(collision=0)).allows(A.A5A))

    def test_conflict_and_unknown_do_not_leak(self):
        self.assertEqual(self.resolver.resolve_action(A.A6, state(action=321)).verification, "CONFLICT")
        self.assertFalse(self.resolver.resolve_action(A.S214B, state(action=505, weather=3)).selectable)
        # 实机出现蓄力确认冲突后，不能继续把共享的普通 GameAction 编号当作成功依据。
        for action, source in ((A.CHARGE_6A, 300), (A.CHARGE_3A, 320)):
            result = self.resolver.resolve_action(action, state(action=source))
            self.assertEqual(result.verification, "CONFLICT")
            self.assertFalse(result.selectable)

    def test_actual_hitstop_buffer_profile(self):
        for profile in self.graph.data["buffer_profiles"]:
            if profile["status"] != "VERIFIED":
                continue
            values = {k: tuple(v) if isinstance(v, list) else v for k, v in profile["scope"].items()}
            sample = state(**values, debug=InputDebug(available=True))
            edge = next(e for e in self.graph.data["edges"] if e["id"] == profile["edge_id"])
            self.assertEqual(self.resolver.resolve_action(A(edge["target"]), sample).status, Status.BUFFERABLE)
            self.assertTrue(self.resolver.resolve_legal_actions(sample).allows(A.WAIT))
            self.assertFalse(self.resolver.resolve_action(A(edge["target"]), replace(sample, debug=InputDebug())).selectable)

    def test_hard_stun_and_busy_gate(self):
        for action in (50, 97, 150, 199):
            self.assertFalse(DecisionGate(self.resolver).should_request_action(state(action=action)))
        class Busy:
            busy = True
        self.assertFalse(DecisionGate(self.resolver).should_request_action(state(), Busy()))

    def test_false_flag_buffer_is_scoped_to_actual_fixture(self):
        profiles = [p for p in self.graph.data["buffer_profiles"]
                    if p["status"] == "VERIFIED" and not p["scope"]["flags"] & 32]
        self.assertTrue(profiles)
        for profile in profiles:
            values = {k: tuple(v) if isinstance(v, list) else v for k, v in profile["scope"].items()}
            sample = state(**values, debug=InputDebug(available=True))
            edge = next(e for e in self.graph.data["edges"] if e["id"] == profile["edge_id"])
            action = A(edge["target"])
            self.assertEqual(self.resolver.resolve_action(action, sample).status, Status.BUFFERABLE)
            self.assertFalse(self.resolver.resolve_action(action, replace(sample, opponent_x=sample.opponent_x + 100)).selectable)

    def test_wait_can_be_selected_on_consecutive_game_frames(self):
        controller = ActionController()
        sample = state(pid=1, frame=10, serial=10)
        self.assertTrue(controller.request(A.WAIT, sample))
        controller.tick(sample)
        sample = replace(sample, frame=11, serial=11)
        controller.tick(sample)
        self.assertTrue(controller.request(A.WAIT, sample))

    def test_dash_melee_does_not_require_shot_resource(self):
        sample = state(action=200, spirit=0)
        self.assertTrue(self.resolver.resolve_action(A.DB, sample).selectable)
        self.assertTrue(self.resolver.resolve_action(A.DC, sample).selectable)

    def test_rising_air_movement_requires_native_height(self):
        sample = state(action=9, flags=36, move_lock=9, action_lock=1, speed_y=2, y=100)
        for action in (A.AIR_DASH_FORWARD, A.AIR_DASH_BACK, A.FLY_6):
            self.assertFalse(self.resolver.resolve_action(action, sample).selectable)
            self.assertTrue(self.resolver.resolve_action(action, replace(sample, y=100.01)).selectable)
            self.assertTrue(self.resolver.resolve_action(action, replace(sample, speed_y=-2)).selectable)

    def test_recovery_buffer_does_not_open_whiff_cancel_globally(self):
        profile = next(p for p in self.graph.data["buffer_profiles"] if p.get("kind") == "RECOVERY_BUFFER")
        values = {k: tuple(v) if isinstance(v, list) else v for k, v in profile["scope"].items()}
        sample = state(**values, debug=InputDebug(available=True, **profile["input_scope"]))
        result = self.resolver.resolve_action(A.S236B, sample)
        self.assertEqual(result.status, Status.BUFFERABLE)
        self.assertTrue(result.edge_id.endswith(":recovery_buffer"))
        self.assertTrue(self.resolver.resolve_legal_actions(sample).allows(A.WAIT))
        self.assertFalse(self.resolver.resolve_action(A.S236B, replace(sample, action_frame=8)).selectable)
        self.assertFalse(self.resolver.resolve_action(A.S236B, replace(sample,
            debug=replace(sample.debug, command_combination=2))).selectable)


if __name__ == "__main__":
    unittest.main()
