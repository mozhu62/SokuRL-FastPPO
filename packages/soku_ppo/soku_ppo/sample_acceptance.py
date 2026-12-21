"""输入执行证据与状态转移可用性分开判定。"""


def classify_sample(pending, timing_valid, active):
    trustworthy = bool(pending.collecting and pending.frames > 0 and timing_valid and active)
    # KO、受击和输入处理可能造成回读不匹配；有发送后真实帧仍可学习状态价值。
    # 不把该动作当成已执行：Actor 遮罩关闭，奖励和终局边界保留在 GAE 链内。
    observed_unconfirmed = bool(pending.execution is None and pending.post_send_observations > 0)
    accepted = trustworthy and (pending.ack or observed_unconfirmed)
    policy_trainable = bool(accepted and pending.ack and pending.policy_trainable)
    return accepted, policy_trainable
