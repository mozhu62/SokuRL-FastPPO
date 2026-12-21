"""沿用旧 BC 的状态、天气、技能、弹幕与归一化；历史动作 token 改为 GameAction。"""
from collections import deque
import numpy as np
from soku_iql.bc_core.dataset import ReplayStore
from soku_iql.bc_core.resources import normalization_arrays
from soku_iql.live.observation import ObservationBuilder
from .frame_history import FRAME_HISTORY
from .keyframe_events import restarted

GAME_ACTION_PAD = 2048


def native_history(cats, episodes, valid, terminated, frame_counts=None):
    previous = np.full(len(cats), GAME_ACTION_PAD, np.int64)
    age = np.zeros((len(cats), 1), np.float32)
    last, started = GAME_ACTION_PAD, 0
    for t in range(len(cats)):
        boundary = (t == 0 or episodes[t] != episodes[t-1] or not valid[t-1] or terminated[t-1])
        if boundary:
            last, started = GAME_ACTION_PAD, t
        elif cats[t, 0] != cats[t-1, 0] or (frame_counts is not None and restarted(
                int(cats[t, 0]), int(cats[t, 1]), int(frame_counts[t]),
                int(cats[t-1, 0]), int(frame_counts[t-1]))):
            last, started = int(cats[t-1, 0]), t
        previous[t] = last if 0 <= last < GAME_ACTION_PAD else GAME_ACTION_PAD
        age[t, 0] = min(60, t-started) / 60
    return previous, age


def offline_observation(shard, normalization):
    # 直接调用旧 ReplayStore 的输入转换，避免另写一份归一化或对象选择规则。
    adapter = ReplayStore.__new__(ReplayStore)
    adapter.norm = normalization_arrays(normalization)
    adapter.optional_enabled = np.asarray(normalization["optional_state"]["counts"]) > 0
    result = adapter.observation(shard, np.arange(len(shard["state_categorical"])))
    result.pop("previous_joint_action_id")
    result.pop("previous_action_duration")
    result["previous_game_action"], result["game_action_age"] = native_history(
        shard["state_categorical"], shard["episode_id"], shard["transition_valid"], shard["terminated"],
        shard["state_continuous"][:, 6])
    return result


class KeyframeHistory:
    def __init__(self, normalization):
        self.builders = [ObservationBuilder(normalization, side) for side in ("left", "right")]
        self.frames = [deque(maxlen=FRAME_HISTORY), deque(maxlen=FRAME_HISTORY)]
        self.last_key = None
        self.last_action = [None, None]
        self.last_action_frame = [0, 0]
        self.previous = [GAME_ACTION_PAD, GAME_ACTION_PAD]
        self.started = [0, 0]

    def push(self, states, payload=None):
        if payload is None or getattr(payload, "resources_frame", None) is None:
            raise ValueError("keyframe 模型需要同帧角色和技能快照")
        key = (states[0].pid, states[0].round, states[0].frame)
        if key == self.last_key:
            return
        contiguous = self.last_key is not None and key[:2] == self.last_key[:2] and key[2] == self.last_key[2]+1
        if not contiguous:
            # 不跨越回合或漏帧拼接假的连续历史。
            for builder, frames in zip(self.builders, self.frames):
                builder.reset()
                frames.clear()
            self.last_action = [None, None]
            self.last_action_frame = [0, 0]
        for side, state in enumerate(states):
            if self.last_action[side] is None:
                self.previous[side], self.started[side] = GAME_ACTION_PAD, state.frame
            elif state.action != self.last_action[side] or restarted(state.action, state.action_block,
                    state.action_frame, self.last_action[side], self.last_action_frame[side]):
                self.previous[side], self.started[side] = self.last_action[side], state.frame
            self.last_action[side] = state.action
            self.last_action_frame[side] = state.action_frame
            frame = self.builders[side].build(payload, payload.resources_frame)
            frame.pop("previous_joint_action_id")
            frame.pop("previous_action_duration")
            frame["previous_game_action"] = np.asarray(self.previous[side], np.int64)
            frame["game_action_age"] = np.asarray([min(60, state.frame-self.started[side])/60], np.float32)
            for value in frame.values():
                value.setflags(write=False)
            self.frames[side].append(frame)
        self.last_key = key

    def observation(self, states, side, mask):
        return dict(frame_history=tuple(self.frames[side]),
            history_stream=np.asarray((states[side].pid, states[side].round, side), np.int64),
            mask=np.asarray(mask, bool))

    def summary(self):
        return dict(schema="bc_baseline_native_actions_v5", history_unit="continuous_game_frame",
                    capacity=FRAME_HISTORY, available_frames=len(self.frames[0]), objects_per_side=3)


def observation_batch(observations, device="cpu"):
    import torch
    template = observations[0]["frame_history"][-1]
    result = {key: np.zeros((len(observations), FRAME_HISTORY, *value.shape), value.dtype)
              for key, value in template.items()}
    valid = np.zeros((len(observations), FRAME_HISTORY), bool)
    for i, observation in enumerate(observations):
        frames = observation["frame_history"][-FRAME_HISTORY:]
        valid[i, -len(frames):] = True
        for key in result:
            result[key][i, -len(frames):] = np.stack([f[key] for f in frames])
    result["frame_valid"] = valid
    result["mask"] = np.stack([o["mask"] for o in observations])
    return {key: torch.as_tensor(value, device=device) for key, value in result.items()}
