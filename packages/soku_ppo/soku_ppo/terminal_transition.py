"""保留可信终局，不把尚未执行的新动作冒充有效策略样本。"""


def close_terminal_tail(rollout, *, round_key, start_frame, end_frame,
                        reward, parts, gamma, decision_id=None):
    if not rollout.rows:
        raise RuntimeError("终局无法入库：本局没有可闭合的有效轨迹")
    row, meta = rollout.rows[-1], rollout.metadata[-1]
    if (tuple(meta.get("round", ())) != tuple(round_key) or row["boundary"] or
            row["terminated"] or meta.get("end_frame") != start_frame or
            end_frame < start_frame):
        raise RuntimeError("终局无法入库：轨迹跨局、已截断或时间不连续；拒绝静默丢弃终局")
    # reward 已相对尾段起点折扣，再平移到原决策起点；不重复结算先前奖励。
    offset = row["frames"]
    row["reward"] += gamma ** offset * reward
    row["frames"] += end_frame - start_frame
    row.update(terminated=True, boundary=True, next_value=0.0,
               next_observation_valid=False, policy_trainable=False)
    for value in rollout.next_observations[-1].values():
        value.zero_()
    meta.update(end_frame=end_frame, policy_trainable=False,
                policy_filter_reason="终局尾段无动作执行证据，仅用于价值与GAE",
                terminal_recovery={"source_decision_id": decision_id,
                                   "offset_frames": offset, "reward": reward,
                                   "reward_parts": dict(parts)})
    combined = meta.setdefault("reward_parts", {})
    for key, value in parts.items():
        combined[key] = combined.get(key, 0.0) + value
    return {"decision_id": meta.get("decision_id"), "reward": row["reward"],
            "frames": row["frames"], "terminated": True, "policy_trainable": False}
