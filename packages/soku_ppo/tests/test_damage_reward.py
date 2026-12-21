from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT.parent / "soku_ai"))

from soku_ai.live.shared_state import StatePayload
from soku_ppo.config import load_config, validate
from soku_ppo.goal_metrics import damage_only, reward_coefficients
from soku_ppo.rewards import RewardEngine
from soku_ppo.reward_schema import REWARD_EVENT_VERSION


def damage_frames(damage=100):
    before = StatePayload()
    before.gameProcessId = 1
    before.currentRound = 1
    before.inBattle = 1
    before.matchState = 2
    before.battleFrame = 100
    before.left.hp = before.right.hp = 10000
    before.right.positionX = 100
    after = copy.deepcopy(before)
    after.battleFrame += 1
    after.right.hp -= damage
    return before, after


class DamageRewardTests(unittest.TestCase):
    def config(self):
        return load_config(PROJECT / "configs" / "cpu_reimu.yaml")

    def engine(self):
        return RewardEngine(self.config()["rewards"], {})

    def test_default_only_uses_damage_reward_and_taken_penalty(self):
        config = self.config()["rewards"]
        self.assertTrue(damage_only(config))
        self.assertEqual({name for name, value in reward_coefficients(config).items() if value}, {"damage_dealt", "damage_taken"})
        self.assertEqual(config["damage_dealt"], 0.02)
        self.assertEqual(config["damage_taken"], 0.01)
        self.assertNotIn("melee_damage", config)
        self.assertEqual(config["event_detector_version"], REWARD_EVENT_VERSION)

    def test_damage_is_linear_without_hitbox_or_hitstop(self):
        # 帧属性、攻击框、受击动作和按键全部保持零，只有 HP 改变。
        for damage in (1, 100, 1000):
            with self.subTest(damage=damage):
                engine = self.engine()
                parts = engine.between(*damage_frames(damage))
                self.assertEqual(parts["damage_dealt"], damage * 0.02)
                self.assertEqual(sum(parts.values()), damage * 0.02)
                self.assertEqual(engine.last_events["damage_ticks"], 1)

    def test_melee_projectiles_skills_and_delayed_hits_all_reward(self):
        for action in (0, 300, 306, 400, 410, 500, 600):
            before, after = damage_frames()
            before.left.action = after.left.action = action
            # 对象数据故意不完整，也不影响真实扣血计奖。
            after.left.totalObjectCount = 129
            after.left.objectCount = 1
            after.left.objects[0].frameDamage = 500
            self.assertEqual(sum(self.engine().between(before, after).values()), 2, action)

    def test_guard_chip_rewards_like_other_damage(self):
        before, after = damage_frames(20)
        after.right.action = 150
        after.right.guardSucceed = 1
        self.assertEqual(sum(self.engine().between(before, after).values()), 0.4)

    def test_same_round_interval_damage_is_not_rejected_for_missing_intermediate_frames(self):
        before, after = damage_frames(500)
        after.battleFrame += 5
        self.assertEqual(sum(self.engine().between(before, after).values()), 10)

    def test_repeated_observation_reset_and_nonbattle_do_not_reward(self):
        for name, value in (("battleFrame", 100), ("battleFrame", 99), ("gameProcessId", 2),
                            ("currentRound", 2), ("inBattle", 0)):
            before, after = damage_frames()
            after.left.hp -= 100
            setattr(after, name, value)
            self.assertEqual(sum(self.engine().between(before, after).values()), 0, name)

    def test_healing_and_unchanged_hp_are_zero_not_negative(self):
        for damage in (0, -100):
            before, after = damage_frames(damage)
            after.left.hp -= damage
            self.assertEqual(sum(self.engine().between(before, after).values()), 0)

    def test_killing_blow_counts_remaining_hp_without_win_bonus(self):
        before, after = damage_frames()
        before.right.hp = 50
        after.right.hp = -20
        after.matchState = 3
        parts = self.engine().between(before, after, "win")
        self.assertEqual(parts["damage_dealt"], 1)
        self.assertEqual(sum(parts.values()), 1)

    def test_new_hp_loss_not_combo_total_or_hitstop_is_counted(self):
        engine = self.engine()
        before, hit = damage_frames(100)
        self.assertEqual(sum(engine.between(before, hit).values()), 2)
        held = copy.deepcopy(hit)
        held.battleFrame += 1
        held.left.comboDamage = 9999
        held.right.hitstop = 10
        self.assertEqual(sum(engine.between(hit, held).values()), 0)
        next_hit = copy.deepcopy(held)
        next_hit.battleFrame += 1
        next_hit.right.hp -= 200
        self.assertEqual(sum(engine.between(held, next_hit).values()), 4)

    def test_own_damage_penalizes_but_movement_and_loss_add_nothing(self):
        for opponent_damage in (0, 100):
            before, after = damage_frames(opponent_damage)
            after.left.hp -= 1000
            after.left.positionX = -100
            parts = self.engine().between(before, after, "loss")
            self.assertEqual(parts["damage_taken"], -10)
            self.assertEqual(parts["loss"], 0)
            self.assertEqual(parts["retreat"], 0)
            self.assertEqual(sum(parts.values()), opponent_damage * 0.02 - 10)

    def test_own_damage_does_not_need_hit_feedback_and_is_not_repeated(self):
        engine = self.engine()
        before, after = damage_frames(100)
        after.left.hp -= 100
        parts = engine.between(before, after)
        self.assertEqual(parts["damage_dealt"], 2)
        self.assertEqual(parts["damage_taken"], -1)
        self.assertEqual(sum(parts.values()), 1)
        held = copy.deepcopy(after)
        held.battleFrame += 1
        self.assertEqual(sum(engine.between(after, held).values()), 0)

    def test_own_killing_blow_is_capped_and_coefficients_are_independent(self):
        before, after = damage_frames(0)
        before.left.hp = 50
        after.left.hp = -20
        engine = self.engine()
        self.assertEqual(sum(engine.between(before, after, "loss").values()), -0.5)
        engine.config["damage_taken"] = 0.0
        self.assertEqual(sum(engine.between(before, after, "loss").values()), 0)

    def test_old_melee_config_migrates_once_without_enabling_penalties(self):
        config = self.config()
        config["rewards"].update(damage_dealt=0.0, damage_taken=0.0, melee_damage=0.02, event_detector_version=7)
        validate(config)
        self.assertNotIn("melee_damage", config["rewards"])
        self.assertEqual(config["rewards"]["damage_dealt"], 0.02)
        self.assertEqual(config["rewards"]["damage_taken"], 0.0)
        self.assertTrue(damage_only(config["rewards"]))
        validate(config)
        self.assertEqual(config["rewards"]["damage_dealt"], 0.02)


if __name__ == "__main__":
    unittest.main()
