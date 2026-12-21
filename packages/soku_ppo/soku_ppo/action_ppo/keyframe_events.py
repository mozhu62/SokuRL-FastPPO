"""原生动作实例边界；4A 再次发动可能保持同一个 GameAction ID。"""


def restarted(action, block, frame, previous_action, previous_frame):
    return ((300 <= action < 600 or action in (202, 203, 214)) and action == previous_action and block == 0
            and frame == 0 and previous_frame > 0)


def replay_restart(shard, t):
    cats, values = shard["state_categorical"], shard["state_continuous"]
    return restarted(int(cats[t, 0]), int(cats[t, 1]), int(values[t, 6]),
                     int(cats[t-1, 0]), int(values[t-1, 6]))
