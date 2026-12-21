from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT.parent / "soku_ai"))

from soku_ppo.approach_reward import active_approach_distance, active_distance_change
from soku_ppo.config import load_config
from soku_ppo.rewards import RewardEngine


def frame(number, self_xy=(0.0, 0.0), opponent_xy=(100.0, 0.0)):
    def player(xy):
        return SimpleNamespace(positionX=xy[0], positionY=xy[1], hp=10000, hitstop=0, action=0,
                               inputA=0, inputB=0, inputC=0, guardSucceed=0, frameFlags=0,
                               frameDataAvailable=0, comboHits=0)
    return SimpleNamespace(gameProcessId=1, currentRound=1, battleFrame=number,
                           inBattle=True, matchState=2, left=player(self_xy), right=player(opponent_xy))


def distance_config():
    # 距离课程作为可复用模块保留，用例不依赖当前默认训练课程。
    config = load_config(PROJECT / "configs" / "cpu_reimu.yaml")["rewards"]
    config.update(approach=5.0, retreat=5.0, damage_dealt=0.0, damage_taken=0.0)
    return config


class ApproachRewardTests(unittest.TestCase):
    def test_self_approaches(self):
        self.assertEqual(active_approach_distance(frame(1), frame(2, self_xy=(3.0, 0.0))), 3.0)

    def test_vertical_distance_is_included(self):
        previous = frame(1, self_xy=(0.0, 10.0), opponent_xy=(0.0, 0.0))
        current = frame(2, self_xy=(0.0, 7.0), opponent_xy=(0.0, 0.0))
        self.assertEqual(active_approach_distance(previous, current), 3.0)

    def test_stationary_and_retreat_give_zero(self):
        self.assertEqual(active_approach_distance(frame(1), frame(2)), 0.0)
        self.assertEqual(active_approach_distance(frame(1), frame(2, self_xy=(-3.0, 0.0))), 0.0)

    def test_opponent_cannot_reward_stationary_self(self):
        self.assertEqual(active_approach_distance(frame(1), frame(2, opponent_xy=(50.0, 0.0))), 0.0)

    def test_reward_is_limited_to_self_contribution(self):
        current = frame(2, self_xy=(3.0, 0.0), opponent_xy=(90.0, 0.0))
        self.assertEqual(active_approach_distance(frame(1), current), 3.0)
        current.right.positionX = 102.0
        self.assertEqual(active_approach_distance(frame(1), current), 1.0)
        current.right.positionX = 104.0
        self.assertEqual(active_approach_distance(frame(1), current), 0.0)

    def test_hurt_and_hitstop_give_zero(self):
        for name, value in (("hp", 9990), ("action", 50), ("hitstop", 1)):
            with self.subTest(field=name):
                current = frame(2, self_xy=(3.0, 0.0))
                setattr(current.left, name, value)
                self.assertEqual(active_approach_distance(frame(1), current), 0.0)

    def test_gaps_round_reset_terminal_and_nonfinite_give_zero(self):
        previous, current = frame(1), frame(2, self_xy=(3.0, 0.0))
        self.assertEqual(active_approach_distance(None, current), 0.0)
        self.assertEqual(active_approach_distance(previous, current, terminal=True), 0.0)
        for name, value in (("battleFrame", 3), ("currentRound", 2), ("gameProcessId", 2),
                            ("inBattle", False), ("matchState", 3)):
            changed = copy.deepcopy(current)
            setattr(changed, name, value)
            self.assertEqual(active_approach_distance(previous, changed), 0.0)
        current.left.positionX = float("nan")
        self.assertEqual(active_approach_distance(previous, current), 0.0)

    def test_distance_fixture_only_rewards_distance(self):
        config = distance_config()
        names = ("attack_attempt", "melee_whiff", "attack_blocked", "guard_success", "hit_confirm",
                 "damage_dealt", "damage_taken", "combo_continue", "graze_success", "graze_estimated",
                 "no_damage_per_frame", "win", "loss", "corner_hold")
        self.assertTrue(all(config[name] == 0.0 for name in names))
        self.assertEqual(config["approach"] / config["movement_scale"], 0.05)
        self.assertEqual(config["retreat"] / config["movement_scale"], 0.05)

    def test_signed_retreat_uses_two_dimensions_and_self_contribution(self):
        self.assertEqual(active_distance_change(frame(1), frame(2, self_xy=(-3.0, 0.0))), -3.0)
        previous = frame(1, self_xy=(0.0, 10.0), opponent_xy=(0.0, 0.0))
        current = frame(2, self_xy=(0.0, 13.0), opponent_xy=(0.0, 0.0))
        self.assertEqual(active_distance_change(previous, current), -3.0)
        self.assertEqual(active_distance_change(frame(1), frame(2, opponent_xy=(105.0, 0.0))), 0.0)
        current = frame(2, self_xy=(-3.0, 0.0), opponent_xy=(98.0, 0.0))
        self.assertEqual(active_distance_change(frame(1), current), -1.0)

    def test_passive_retreat_and_discontinuities_do_not_penalize(self):
        previous, current = frame(1), frame(2, self_xy=(-3.0, 0.0))
        for name, value in (("hp", 9990), ("action", 50), ("hitstop", 1)):
            changed = copy.deepcopy(current)
            setattr(changed.left, name, value)
            self.assertEqual(active_distance_change(previous, changed), 0.0)
        for name, value in (("battleFrame", 3), ("currentRound", 2), ("gameProcessId", 2),
                            ("inBattle", False), ("matchState", 3)):
            changed = copy.deepcopy(current)
            setattr(changed, name, value)
            self.assertEqual(active_distance_change(previous, changed), 0.0)
        self.assertEqual(active_distance_change(previous, current, terminal=True), 0.0)

    def test_engine_retreat_penalty_and_event_use_same_distance(self):
        config = distance_config()
        engine = RewardEngine(config, {})
        engine.graze.between = Mock(return_value={"awarded": 0, "contacts": 0, "suppressed": 0})
        engine.moves.between = Mock(return_value=0)
        parts = engine.between(frame(1), frame(2, self_xy=(-3.0, 0.0)))
        self.assertAlmostEqual(parts["retreat"], -0.15)
        self.assertEqual(engine.last_events["retreat"], 3.0)
        self.assertTrue(all(value == 0.0 for name, value in parts.items() if name != "retreat"))

    def test_engine_keeps_events_but_not_other_rewards(self):
        config = distance_config()
        engine = RewardEngine(config, {})
        # 本用例只核对事件到奖励的系数，不依赖游戏判定框或招式检测器。
        engine.graze.between = Mock(return_value={"awarded": 3, "contacts": 3, "suppressed": 0})
        engine.moves.between = Mock(return_value=1)
        previous, current = frame(1), frame(2, self_xy=(3.0, 0.0))
        current.left.inputA = 1
        current.left.guardSucceed = 1
        current.left.comboHits = 3
        current.right.guardSucceed = 1
        current.right.hp = 9000
        parts = engine.between(previous, current)
        self.assertAlmostEqual(parts["approach"], 0.15)
        self.assertTrue(all(value == 0.0 for name, value in parts.items() if name != "approach"))
        self.assertEqual(engine.last_events["damage_dealt"], 1000.0)
        for result in ("win", "loss", "draw"):
            self.assertEqual(sum(engine.between(previous, current, result).values()), 0.0)
        current.left.hp = 9900
        self.assertEqual(sum(engine.between(previous, current).values()), 0.0)


if __name__ == "__main__":
    unittest.main()
