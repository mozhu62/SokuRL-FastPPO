from __future__ import annotations

from .macro_actions import COMMAND_BY_ID, command_phases
from .suika_rules import active_skill, skill_action_ids


class MacroExecution:
    """按游戏回读推进输入阶段，不用 sleep 猜按键时长，也不在积压旧帧上补发序列。"""

    def __init__(self, action_id: int, config: dict, facing_right: bool, player=None, combat=None) -> None:
        self.action = COMMAND_BY_ID[action_id]
        self.config = config
        self.facing_right = facing_right
        self.phases = command_phases(self.action, config)
        if self.action.kind == "flight" and player is not None and int(player.action) == 214:
            # 已在飞行时换方向不松D，不伪装成一次新的空中行动。
            self.phases = [(self.action.seed_raw, int(config["movement_frames"]))]
        self.index = 0
        self.matches = 0
        self.sent_after = -1
        self.sent_frame = 0
        self.send_lag = 0
        self.expected = None
        self.phase_ack = False
        self.any_ack = False
        self.done = False
        self.interrupted = False
        self.failed = ""
        self.ack_delays = []
        self.history = []
        self.recognized = False
        self.skill_started = False
        self.dash_seen = False
        self.charge_confirmed = False
        self.expected_actions = self.action.observed_actions
        self.skill_name = ""
        if self.action.kind == "skill" and player is not None:
            skill, _ = active_skill((action_id - 1140) // 2, combat)
            if skill is not None:
                self.skill_name = skill.name
                self.expected_actions = skill_action_ids(skill, self.action.button, bool(int(player.frameFlags) & (1 << 2)))

    def sent(self, expected: tuple, frame: int, barrier: int, source_serial: int) -> None:
        self.expected, self.sent_frame, self.sent_after = expected, frame, barrier
        self.send_lag = max(0, barrier - source_serial)
        self.matches, self.phase_ack = 0, False
        self.history.append({"phase": self.index, "raw": self.phases[self.index][0],
                             "min_frames": self.phases[self.index][1], "frame": frame,
                             "sent_after_serial": barrier, "ack_frame": None})

    def observe(self, serial: int, frame: int, readback: tuple, previous, player, combat=None) -> None:
        if self.done or self.failed:
            return
        changed = previous is not None and (
            int(previous.action) != int(player.action) or
            int(player.actionFrameCount) < int(previous.actionFrameCount)
        )
        # 只有实际攻击输入阶段之后的动作变化才可用来确认，不能把起手前的旧招算进去。
        trigger = len(self.phases) - (1 if self.action.kind == "flight" else 2)
        if self.action.kind == "dash_attack" and self.index == trigger - 1 and int(player.action) == 200:
            self.dash_seen = True
        if self.index >= trigger and changed:
            self.recognized |= int(player.action) in self.expected_actions
            self.skill_started |= self.action.kind == "skill" and 500 <= int(player.action) < 700
        if (self.action.charged and self.index >= trigger and int(player.action) in self.expected_actions
                and combat is not None and combat.chargedAttack):
            self.charge_confirmed = True
        if serial > self.sent_after and readback == self.expected:
            self.matches += 1
            if not self.phase_ack:
                self.phase_ack = self.any_ack = True
                delay = max(0, frame - self.sent_frame - self.send_lag)
                self.ack_delays.append(delay)
                self.history[-1]["ack_frame"] = frame
        else:
            self.matches = 0
        if (previous is not None and 50 <= int(player.action) < 150 and
                not 50 <= int(previous.action) < 150 and self.any_ack):
            self.interrupted = self.done = True
            return
        if self.matches >= self.phases[self.index][1] and self.index == len(self.phases) - 1:
            self.done = True
        if not self.done and frame - self.sent_frame > max(
                int(self.config["phase_timeout_frames"]), self.phases[self.index][1] + int(self.config["phase_timeout_frames"])):
            self.failed = "输入阶段回读/保持超时"

    def advance_ready(self) -> bool:
        dash_ready = not (self.action.kind == "dash_attack" and self.index == len(self.phases) - 3 and not self.dash_seen)
        return not self.done and not self.failed and dash_ready and self.matches >= self.phases[self.index][1]

    def next_phase(self) -> int:
        self.index += 1
        return self.phases[self.index][0]

    def report(self) -> dict:
        return {"name": self.action.name, "phase": self.index + 1, "phases": len(self.phases),
                "input_complete": self.done and not self.interrupted and not self.failed,
                "interrupted": self.interrupted, "failed": self.failed,
                "move_confirmed": self.recognized and (not self.action.charged or self.charge_confirmed),
                "charge_confirmed": self.charge_confirmed,
                "skill_start_observed_unbound": self.skill_started and not self.recognized,
                "expected_actions": list(self.expected_actions), "skill_name": self.skill_name,
                "dash_observed": self.dash_seen,
                "max_ack_frames": max(self.ack_delays, default=0), "steps": [dict(step) for step in self.history]}
