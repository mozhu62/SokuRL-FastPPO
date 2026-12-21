from dataclasses import replace
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from soku_ppo.action_level import AgentAction as A, GameState, RawKeyState
from soku_ppo.action_level.actions import ACTION_ORDER, ACTION_DIM
from soku_ppo.action_level.executor import AgentActionExecutor, ExecutionStatus
from soku_ppo.action_level.gate import DecisionGate, FreeActionMask
from soku_ppo.action_level.resolver import LegalActionResolver


def neutral(**kwargs):
    if kwargs.get("contact") and "collision" not in kwargs:
        kwargs["collision"] = 2
    return replace(GameState(pid=1, serial=10, frame=10, in_battle=True, character=0,
        flags_valid=True, combat_valid=True, move_lock=0, action_lock=0,
        spirit=1000, skills=(0, 0, 0, 0), skill_levels=(0, 0, 0, 0),
        pattern_locks=((500, 50, 50),)), **kwargs)


class FreeSelectionTests(unittest.TestCase):
    def test_free_mask_covers_every_action(self):
        mask = FreeActionMask()
        self.assertEqual(len(mask.values), ACTION_DIM)
        self.assertTrue(all(mask.allows(a) for a in ACTION_ORDER))
        self.assertEqual(mask.availability, ())

    def test_gate_opens_where_graph_would_close(self):
        state = neutral(action=50)
        self.assertFalse(DecisionGate(LegalActionResolver()).should_request_action(state))
        gate = DecisionGate(LegalActionResolver(), free_selection=True)
        self.assertTrue(gate.should_request_action(state))
        self.assertEqual(gate.code, "FREE_SELECTION")
        self.assertIsInstance(gate.mask, FreeActionMask)

    def test_queue_waits_for_previous_command(self):
        resolver = LegalActionResolver()
        gate = DecisionGate(resolver, free_selection=True)
        executor = AgentActionExecutor()
        state = neutral()
        self.assertTrue(gate.should_request_action(state, executor))
        executor.start(A.S236B, state, resolver.execution_context(A.S236B, state))
        self.assertTrue(executor.command_busy)
        self.assertFalse(gate.should_request_action(state, executor))
        self.assertEqual(gate.code, "INPUT_TRANSACTION")

    def test_unencodable_action_fails_without_raising(self):
        state = neutral(flags=4, skills=(0, 2, 0, 0))
        executor = AgentActionExecutor()
        executor.start(A.S214B, state)
        self.assertTrue(executor.record.unencodable)
        self.assertEqual(executor.record.expected_game_actions, ())
        self.assertEqual(executor.tick(state), RawKeyState())
        executor.tick(replace(state, frame=11, serial=11))
        self.assertFalse(executor.busy)
        self.assertEqual(executor.status, ExecutionStatus.FAILED)
        self.assertEqual(executor.record.failure_reason, "该状态无法编码此动作的预期 GameAction；未发送按键")


if __name__ == "__main__":
    unittest.main()
