from collections import deque
import numpy as np
from soku_ppo.action_level.agent_actions import AgentAction, ACTION_DIM
from .frame_history import FrameHistory
from .projectiles import read_objects

SCHEMA = "reimu_noncard_frames256_objects_v2"
HISTORY = 12
ACTION_VOCAB = 1401
PAD_ACTION = 1400
PLAYER_FEATURES = ("x", "y", "speed_x", "speed_y", "hp", "spirit", "max_spirit",
    "action_frame", "action_block", "pose", "cancellable", "high_jump_cancellable", "airborne",
    "disabled", "hitstop", "collision", "move_lock", "action_lock", "combo_hits", "combo_damage",
    "combo_limit", "guard_succeed", "graze_timer", "air_dash_count", "object_count", "charged",
    "skill_cancel_count", "facing", "character")
SCALES = (1280, 800, 30, 30, 10000, 1000, 1000, 120, 16, 32, 1, 1, 1, 1, 30, 9,
          150, 150, 20, 5000, 100, 30, 30, 3, 64, 1, 4, 1, 21)
# 每侧补回明确的防御/擦弹 flag、数据有效位、实际输入及其方向持续时间。
EXTRA_FEATURES = ("guarding", "graze_active", "frame_flags_valid", "combat_valid", "contact",
                  "input_horizontal", "input_vertical", "input_a", "input_b", "input_c", "input_d",
                  "input_direction_duration", "skill_0_valid", "skill_1_valid", "skill_2_valid", "skill_3_valid")
RESOURCE_FEATURES = tuple(f"skill_{kind}_{slot}" for kind in ("variant", "level", "cancel_used") for slot in range(4))
RECOVERY_FEATURES = ("runtime_debug_valid", "untech", "real_limit", "blockstun", "hitstun", "be_locked")
NUMERIC_FEATURES = tuple(f"{side}_{name}" for side in ("self", "opponent")
    for name in (*PLAYER_FEATURES, *RESOURCE_FEATURES, *RECOVERY_FEATURES, *EXTRA_FEATURES)) + (
    "relative_x_facing", "relative_y", "weather", "control_direction", "control_button", "control_age")
NUMERIC_SIZE = len(NUMERIC_FEATURES)


def current_frame(states, side, objects, input_durations):
    own, other = states[side], states[1 - side]
    numeric = []
    for index in (side, 1 - side):
        s = states[index]
        numeric.extend(float(getattr(s, key)) / scale for key, scale in zip(PLAYER_FEATURES, SCALES))
        numeric.extend(v / 2 for v in s.skills)
        numeric.extend(v / 4 for v in s.skill_levels)
        numeric.extend(s.skill_cancels_used)
        numeric.extend((s.debug.runtime_available, s.debug.untech / 120, s.debug.real_limit / 100,
                        s.blockstun, s.hitstun, s.debug.be_locked))
        numeric.extend((bool(s.flags_valid and s.flags & (1 << 11)),
                        bool(s.flags_valid and s.flags & (1 << 10)),
                        s.flags_valid, s.combat_valid, s.contact, *s.keys,
                        min(600, input_durations[index]) / 600, *(v >= 0 for v in s.skills)))
    numeric.extend(((other.x - own.x) * own.facing / 1280, (other.y - own.y) / 800, own.weather / 21))
    numeric.extend((own.control_direction / 9, own.control_button / 15,
                    min(600, max(0, own.frame - own.control_started_frame)) / 600 if own.control_action else 0))
    values = np.asarray(numeric, dtype=np.float32)
    if values.shape != (NUMERIC_SIZE,) or not np.isfinite(values).all():
        raise ValueError("逐帧角色状态维度不匹配或含非有限数值")
    return {"numeric": np.clip(values, -10, 10),
        "current_action": np.asarray([s.action if 0 <= s.action < PAD_ACTION else PAD_ACTION
                                      for s in (own, other)], np.int64),
        "current_block": np.asarray([min(254, max(0, s.action_block)) for s in (own, other)], np.int64),
        "control_intent": np.asarray(AgentAction(own.control_action).stable_id if own.control_action else ACTION_DIM, np.int64),
        **objects}


class ActionHistory:
    def __init__(self):
        self.events = [deque(maxlen=HISTORY), deque(maxlen=HISTORY)]
        self.last = [None, None]
        self.frames = FrameHistory()
        self.objects = None
        self.previous_inputs = [None, None]
        self.input_durations = [0, 0]

    def push(self, states, payload=None):
        key = (states[0].pid, states[0].round, states[0].frame)
        previous_key = self.frames.last_key
        if key == previous_key:
            return
        if previous_key is not None and (key[:2] != previous_key[:2] or key[2] <= previous_key[2]):
            self.__init__()
        contiguous = previous_key is not None and key[:2] == previous_key[:2] and key[2] == previous_key[2] + 1
        for i, s in enumerate(states):
            identity = (s.action, s.action_block)
            previous = self.last[i]
            if previous is None or identity != previous[:2] or s.action_frame < previous[2]:
                self.events[i].append((s.action, s.action_block, s.frame))
            self.last[i] = (*identity, s.action_frame)
            direction = s.keys[:2]
            self.input_durations[i] = self.input_durations[i] + 1 if contiguous and direction == self.previous_inputs[i] else 1
            self.previous_inputs[i] = direction
        self.objects = [read_objects(payload, states, side) for side in (0, 1)]
        self.frames.append(key, [current_frame(states, side, self.objects[side], self.input_durations)
                                 for side in (0, 1)])

    def observation(self, states, side, mask):
        own = states[side]
        if self.objects is None or self.frames.last_key != (own.pid, own.round, own.frame):
            raise ValueError("当前决策没有同帧历史及弹幕快照")
        current = current_frame(states, side, self.objects[side], self.input_durations)
        ids = np.full((2, HISTORY), PAD_ACTION, dtype=np.int64)
        blocks = np.full((2, HISTORY), 255, dtype=np.int64)
        ages = np.zeros((2, HISTORY), dtype=np.float32)
        for target, index in enumerate((side, 1 - side)):
            events = list(self.events[index])
            for j, (action, block, frame) in enumerate(events, HISTORY - len(events)):
                ids[target, j] = action if 0 <= action < PAD_ACTION else PAD_ACTION
                blocks[target, j] = min(254, max(0, block))
                ages[target, j] = min(600, max(0, own.frame - frame)) / 600
        return {**current, "frame_history": self.frames.window(side, current),
                "history_stream": np.asarray((own.pid, own.round, side), np.int64),
                "history": ids, "history_block": blocks, "history_age": ages,
                "mask": np.asarray(mask, dtype=np.bool_)}

    def summary(self):
        result = self.frames.summary()
        if self.objects is not None:
            objects = self.objects[0]
            result.update(object_slots_per_side=objects["object_mask"].shape[-1],
                          objects_available=objects["object_available"].tolist(),
                          objects_selected=objects["object_mask"].sum(-1).tolist(),
                          objects_total=objects["object_summary"][:, 0].tolist(),
                          objects_published=objects["object_summary"][:, 1].tolist(),
                          objects_with_attack_box=objects["object_summary"][:, 3].tolist())
        return result
