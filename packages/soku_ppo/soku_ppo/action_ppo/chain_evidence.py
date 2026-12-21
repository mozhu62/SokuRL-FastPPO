"""只从执行回读确认取消；选中了取消动作不等于取消已经发生。"""


def execution_evidence(row):
    source = row.get("source_game_action", -1)
    target = row.get("actual_game_action", -1)
    result = {"kind": "NOT_CANCEL", "source": source, "target": target}
    if not 300 <= source < 600 or row.get("requested_agent_action") in (
            "WAIT", "KEEP_CHARGE", "RELEASE_CHARGE", "KEEP_FLY"):
        return result
    if row.get("result") != "SUCCESS" or not row.get("game_action_transitioned"):
        return {**result, "kind": "UNCONFIRMED", "reason": "执行未成功或没有新动作转换证据"}
    if target == source or target is None:
        return {**result, "kind": "UNCONFIRMED", "reason": "相同动作 ID 不能仅凭匹配判为取消"}
    samples = row.get("game_samples", [])
    index = next((i for i, s in enumerate(samples) if s["action"] == target), None)
    if index is None or index == 0:
        return {**result, "kind": "UNCONFIRMED", "reason": "缺少转换前的连续回读"}
    path = samples[:index + 1]
    if any(b["frame"] - a["frame"] not in (0, 1) for a, b in zip(path, path[1:])):
        return {**result, "kind": "UNCONFIRMED", "reason": "转换期间缺帧"}
    if any(s["action"] != source for s in path[:-1]):
        return {**result, "kind": "RECOVERY_OR_OTHER_TRANSITION", "reason": "中间经过其他状态，不计直接取消"}
    kind = "ATTACK_CANCEL" if 300 <= target < 600 else "MOVEMENT_CANCEL" if 200 <= target <= 214 else "NOT_CANCEL"
    return {**result, "kind": kind, "transition_frame": path[-1]["frame"],
            "contact": path[-2].get("collision"), "reason": "连续回读直接从源攻击转入预期动作"}
