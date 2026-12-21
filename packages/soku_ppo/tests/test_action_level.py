from dataclasses import replace
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from soku_ppo.action_level import AgentAction as A, GameState, RawKeyState, DecisionGate
from soku_ppo.action_level.actions import ACTION_ORDER
from soku_ppo.action_level.catalog import expected_actions
from soku_ppo.action_level.controller import ActionController
from soku_ppo.action_level.executor import AgentActionExecutor, ExecutionStatus
from soku_ppo.action_level.resolver import LegalActionResolver
from soku_ppo.action_level.state import InputDebug


def neutral(**kwargs):
    if kwargs.get("contact") and "collision" not in kwargs:
        kwargs["collision"] = 2
    return replace(GameState(pid=1, serial=10, frame=10, in_battle=True, character=0,
        flags_valid=True, combat_valid=True, move_lock=0, action_lock=0,
        spirit=1000, skills=(0, 0, 0, 0), skill_levels=(0, 0, 0, 0),
        pattern_locks=((500, 50, 50),)), **kwargs)


class ActionLevelTests(unittest.TestCase):
    def setUp(self):
        self.resolver = LegalActionResolver()

    def mask(self, **kwargs):
        return self.resolver.resolve_legal_actions(neutral(**kwargs))

    def test_namespaces_and_button_conversion(self):
        self.assertEqual(len(ACTION_ORDER), 56)
        self.assertEqual(RawKeyState.relative(3, 4, -1).signature, (-1, 1, 0, 1, 0, 0))
        self.assertEqual(RawKeyState(5, 2).joint144, 66)
        self.assertNotIsInstance(A.A5.value, int)

    def test_neutral_is_not_chain_or_dash_attack(self):
        m = self.mask()
        self.assertTrue(m.allows(A.A5))
        self.assertFalse(m.allows(A.A5A))
        self.assertFalse(m.allows(A.DA))
        self.assertFalse(m.allows(A.JA))

    def test_flag_does_not_open_all_edges(self):
        m = self.mask(action=300, flags=1 << 5, contact=True)
        self.assertTrue(m.allows(A.A5A))
        self.assertTrue(m.allows(A.S236B))
        self.assertFalse(m.allows(A.A5AAA))
        self.assertFalse(m.allows(A.DASH_BACK))
        self.assertFalse(m.allows(A.A5))

    def test_contact_and_window_required(self):
        self.assertFalse(self.mask(action=300, flags=1 << 5).allows(A.A5A))
        self.assertFalse(self.mask(action=300, contact=True).allows(A.A5A))

    def test_gate_disabled_states(self):
        for action in (50, 97, 150, 199, 322):
            self.assertFalse(DecisionGate().should_request_action(neutral(action=action)))

    def test_live_hjc_flag(self):
        self.assertTrue(self.mask(action=400, action_lock=40, flags=1 << 21).allows(A.HIGH_JUMP_8))
        self.assertFalse(self.mask(action=400, action_frame=99).allows(A.HIGH_JUMP_8))
        self.assertFalse(self.mask(action=300, flags=1 << 21).allows(A.HIGH_JUMP_8))

    def test_high_jump_air_window_has_nonzero_locks(self):
        self.assertTrue(self.mask(action=208, flags=36, move_lock=9, action_lock=1).allows(A.JA))
        self.assertFalse(self.mask(action=208, flags=4, move_lock=9, action_lock=1).allows(A.JA))
        self.assertFalse(self.mask(action=208, flags=36, move_lock=9, action_lock=10).allows(A.JA))

    def test_equipment_and_reimu_air_exception(self):
        self.assertEqual(expected_actions(A.S236B, neutral(skills=(1, 0, 0, 0))), (505,))
        self.assertEqual(expected_actions(A.S421B, neutral(flags=4)), (540,))
        self.assertFalse(self.mask(action=9, flags=36).allows(A.S623B))
        self.assertTrue(self.mask(action=9, flags=36, skills=(0, 0, 0, 2)).allows(A.S623B))

    def test_resources_weather_and_unknown(self):
        self.assertFalse(self.mask(spirit=0).allows(A.S236B))
        self.assertFalse(self.mask(skills=(-1, 0, 0, 0)).allows(A.S236B))
        self.assertFalse(self.mask(action=9, flags=36, air_dash_count=2).allows(A.FLY_6))
        self.assertTrue(self.mask(action=9, flags=36, air_dash_count=2, weather=10).allows(A.FLY_6))
        self.assertFalse(self.mask(combat_valid=False).allows(A.A5))

    def test_buffer_timer_is_not_permission(self):
        s = neutral(action=300, contact=True, debug=InputDebug(True, buffer_timer=10))
        self.assertFalse(self.resolver.resolve_legal_actions(s).allows(A.A5A))
        self.assertFalse(self.resolver.resolve_legal_actions(replace(s, verified_buffer_targets=frozenset(("5AA",)))).allows(A.A5A))

    def test_target_lock_blocks_even_with_flag_and_contact(self):
        locks = ((400, 30, 40),)
        self.assertTrue(self.mask(action=300, flags=32, contact=True, action_lock=20,
                                  pattern_locks=locks).allows(A.B5))
        self.assertFalse(self.mask(action=300, flags=32, contact=True, action_lock=60,
                                   pattern_locks=locks).allows(A.B5))
        self.assertFalse(self.mask(action=300, flags=32, contact=True, pattern_locks=()).allows(A.B5))

    def test_skill_cancel_requires_explicit_target_evidence(self):
        self.assertTrue(self.mask(action=300, flags=32, contact=True).allows(A.S236B))
        self.assertFalse(self.mask(action=408, flags=32, contact=True).allows(A.S236B))
        self.assertFalse(self.mask(action=321, flags=32, contact=True).allows(A.A6))

    def test_duplicate_frame_does_not_advance(self):
        e = AgentActionExecutor()
        s = neutral()
        e.start(A.S236B, s)
        self.assertEqual(e.tick(s), RawKeyState())
        e.tick(replace(s, serial=11))
        self.assertEqual(e.index, 0)
        e.tick(replace(s, frame=11, serial=12))
        self.assertEqual(e.output.direction, 2)

    def test_readback_release_then_success(self):
        e = AgentActionExecutor()
        s = neutral()
        e.start(A.A5, s)
        e.tick(s)
        self.assertEqual(e.tick(replace(s, frame=11, serial=11)).buttons, 1)
        s = replace(s, frame=12, serial=12, action=300, action_frame=0, attack_instance=1,
                    keys=(0, 0, 1, 0, 0, 0))
        self.assertEqual(e.tick(s).buttons, 0)
        self.assertEqual(e.status, ExecutionStatus.RUNNING)
        e.tick(replace(s, frame=13, serial=13, keys=(0,) * 6))
        self.assertEqual(e.status, ExecutionStatus.SUCCESS)
        self.assertEqual(e.record.actual_game_action, 300)

    def test_existing_same_action_not_false_success(self):
        e = AgentActionExecutor(timeout_frames=8)
        s = neutral(action=302, action_frame=5, attack_instance=1)
        e.start(A.A6, s)
        for frame in range(10, 21):
            s = replace(s, frame=frame, serial=frame, action_frame=frame,
                        keys=e.output.signature)
            e.tick(s)
        self.assertFalse(e.record.game_action_matched)
        self.assertEqual(e.status, ExecutionStatus.TIMEOUT)

    def test_charge_requires_charge_evidence(self):
        e = AgentActionExecutor()
        s = neutral()
        e.start(A.CHARGE_6A, s)
        e.tick(s)
        e.tick(replace(s, frame=11, serial=11))
        s = replace(s, frame=12, serial=12, action=302, attack_instance=1, keys=(1, 0, 1, 0, 0, 0))
        e.tick(s)
        self.assertTrue(e.busy)
        self.assertEqual(e.output.buttons, 1)
        e.tick(replace(s, frame=13, serial=13, charged=True))
        self.assertEqual(e.output.buttons, 1)
        e.tick(replace(s, frame=14, serial=14, charged=True, attack_flags=1 << 19))
        self.assertEqual(e.output.buttons, 0)
        e.tick(replace(s, frame=15, serial=15, keys=(0,) * 6, charged=True, attack_flags=1 << 19))
        self.assertEqual(e.status, ExecutionStatus.SUCCESS)

    def test_parser_stale_bit_is_not_new_recognition(self):
        e = AgentActionExecutor()
        s = neutral(debug=InputDebug(True, command_combination=2))
        e.start(A.S236B, s)
        for frame in range(10, 22):
            e.tick(replace(s, frame=frame, serial=frame, keys=e.output.signature))
        self.assertIs(e.record.command_recognized, False)

    def test_gap_and_interruption_release(self):
        e = AgentActionExecutor()
        s = neutral()
        e.start(A.A5, s)
        e.tick(s)
        self.assertEqual(e.tick(replace(s, frame=13, serial=13)), RawKeyState())
        e.tick(replace(s, frame=14, serial=14))
        self.assertEqual(e.status, ExecutionStatus.INTERRUPTED)

    def test_controller_prevents_overlapping_decision(self):
        c = ActionController()
        s = neutral()
        self.assertTrue(c.request(A.A5, s))
        self.assertFalse(c.gate.should_request_action(s, c.executor))
        self.assertFalse(c.request(A.S236B, s))

    def test_continuous_walk_does_not_generate_double_tap(self):
        c = ActionController()
        s = neutral()
        self.assertTrue(c.request(A.WALK_FORWARD, s))
        for frame in range(10, 15):
            s = replace(s, serial=frame, frame=frame, action=4 if frame > 10 else 0,
                        keys=c.executor.output.signature)
            c.tick(s)
        self.assertFalse(c.executor.busy)
        self.assertEqual(c.tick(replace(s, frame=15, serial=15)).direction, 6)
        self.assertTrue(c.request(A.WAIT, s))
        self.assertEqual(c.tick(s), RawKeyState())


if __name__ == "__main__":
    unittest.main()
