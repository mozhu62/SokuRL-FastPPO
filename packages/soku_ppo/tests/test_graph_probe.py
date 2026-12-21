from dataclasses import replace
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from probe_action_graph import observed_contact, window_ready, classify
from soku_ppo.action_level.actions import AgentAction as A
from soku_ppo.action_level.state import GameState
from audit_action_graph import summarize_cases


class ProbeEvidenceTests(unittest.TestCase):
    def test_projectile_owner_collision_is_not_contact_proof(self):
        state = GameState(flags_valid=True, flags=32, collision=1)
        samples = [{"opponent_action": 0, "opponent_hp": 10000}]
        self.assertEqual(observed_contact(A.B5, state, samples), "WHIFF")
        self.assertEqual(observed_contact(A.B5, state, samples + [
            {"opponent_action": 50, "opponent_hp": 9900}]), "HIT")
        self.assertEqual(observed_contact(A.B5, state, samples + [
            {"opponent_action": 150, "opponent_hp": 9980}]), "BLOCK")

    def test_movement_window_uses_high_jump_flag(self):
        state = GameState(flags_valid=True, flags=32)
        self.assertFalse(window_ready(state, A.HIGH_JUMP_8))
        self.assertTrue(window_ready(state, A.C5))
        self.assertTrue(window_ready(replace(state, flags=32 | (1 << 21)), A.HIGH_JUMP_8))
        self.assertFalse(window_ready(replace(state, flags=32 | (1 << 21), hitstop=1), A.HIGH_JUMP_8))

    def test_natural_recovery_is_not_a_cancel(self):
        record = {"expected_game_actions": [400], "result": "SUCCESS",
                  "game_samples": [{"action": 300}, {"action": 0}, {"action": 400}]}
        self.assertEqual(classify(record, [300])[0], "RECOVERY_LINK")

    def test_shared_action_id_does_not_confirm_charge_variant(self):
        record = {"requested_agent_action": "CHARGE_6A", "game_action_matched": True,
                  "charged_confirmed": False, "result": "TIMEOUT"}
        self.assertEqual(classify(record, [300])[0], "TARGET_VARIANT_UNCONFIRMED")

    def test_fixture_failure_does_not_enter_success_denominator(self):
        base = {"source_agent_action": "5B", "target_agent_action": "5C", "fixture_contact": "WHIFF",
                "requested_frame": "window", "requested_block": 0}
        rows = [dict(base, reason="fixture"), dict(base, outcome="DIRECT_TRANSITION", measurement={
            "frames_to_transition": 2, "command_recognized": None})]
        result = summarize_cases(rows)[0]
        self.assertEqual(result["attempts"], 2)
        self.assertEqual(result["requests"], 1)
        self.assertEqual(result["direct_transition_rate"], 1)


if __name__ == "__main__":
    unittest.main()
