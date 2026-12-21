"""根据真实射击分支生成标签；持续控制观测严格只读过去输入。"""
import numpy as np
from soku_ppo.action_level.actions import AgentAction as A
from soku_ppo.action_level.shot_charge import SHOT_ACTIONS, CHARGE_SKILL_ACTIONS, B_SHOTS, C_SHOTS, branch_variant, charge_input_active
from .offline_flight import continuous


def shot_instances(shard, skipped):
    cats, values, buttons = (shard[k] for k in ("state_categorical", "state_continuous", "action_buttons"))
    ids, blocks = cats[:, 0], cats[:, 1]
    n = len(ids)
    boundaries = np.zeros(n, bool)
    boundaries[0] = True
    boundaries[1:] = ((ids[1:] != ids[:-1]) | (shard["episode_id"][1:] != shard["episode_id"][:-1])
        | ~shard["transition_valid"][:-1] | shard["terminated"][:-1]
        | ((blocks[1:] == 0) & ((blocks[:-1] != 0) | (values[1:, 6] < values[:-1, 6]))))
    points = np.r_[np.flatnonzero(boundaries), n]
    result = {}
    for entry, end in zip(points[:-1], points[1:]):
        entry, end = int(entry), int(end)
        game = int(ids[entry])
        if game not in SHOT_ACTIONS or entry == 0 or not continuous(shard, entry-1, entry):
            continue
        skipped[f"shot_observed:{SHOT_ACTIONS[game][0].value}"] += 1
        variants = {branch_variant(game, int(b)) for b in blocks[entry:end]} - {"unknown"}
        if len(variants) > 1:
            skipped["shot_conflicting_native_branches"] += 1
            continue
        variant = next(iter(variants), "unknown")
        column = 2 if game in B_SHOTS else 3
        if variant == "unknown":
            # C 普通版始终留在段 0。原生代码在 C 松开时清除 chargedAttack，
            # 松键后的同段动画必须实际推进，排除 hitstop 冻结时原生 update 尚未执行。
            released = [q for q in range(entry, end-1)
                if blocks[q] == blocks[q+1] == 0 and not buttons[q, column]
                and values[q+1, 6] > values[q, 6] and continuous(shard, q, q+1)]
            if released:
                variant = "normal"
        if variant == "unknown":
            skipped[f"shot_unresolved_branch:{SHOT_ACTIONS[game][0].value}"] += 1
            continue
        skipped[f"shot_branch:{variant}:{SHOT_ACTIONS[game][0].value}"] += 1
        result[entry] = (variant, end)
    return result


def charge_contexts(shard):
    cats, values, buttons = (shard[k] for k in ("state_categorical", "state_continuous", "action_buttons"))
    result = []
    active, direction, started, previous_game, released = "", 5, 0, -1, False
    for t in range(len(cats)):
        game, block = map(int, cats[t, :2])
        column = 2 if game in B_SHOTS else 3
        new_instance = (t == 0 or not continuous(shard, t-1, t) or game != previous_game
            or (block == 0 and (cats[t-1, 1] != 0 or values[t, 6] < values[t-1, 6])))
        if new_instance:
            active, released = "", False
        valid = (game in (*SHOT_ACTIONS, *CHARGE_SKILL_ACTIONS) and t > 0 and continuous(shard, t-1, t)
                 and charge_input_active(game, block) and buttons[t-1, column]
                 and np.count_nonzero(buttons[t-1]) == 1 and not released)
        if not valid:
            released = True
            active = ""
            result.append(("", 5, 0, 0))
            previous_game = game
            continue
        restart = not active
        if restart:
            # 当前意图仅表示已经按住且尚未结束的射击输入，不预告未来会走哪个分支。
            active = (SHOT_ACTIONS[game][1] if game in SHOT_ACTIONS else CHARGE_SKILL_ACTIONS[game]).value
            direction = int(5 + shard["action_horizontal"][t-1] - 3 * shard["action_vertical"][t-1])
            started = t-1
        result.append((active, direction, 4 if column == 2 else 8, started))
        previous_game = game
    return result


def charge_labels(shard, instances, contexts, skipped):
    cats, values, buttons = (shard[k] for k in ("state_categorical", "state_continuous", "action_buttons"))
    labels = []
    scopes = [(entry, end) for entry, (variant, end) in instances.items() if variant == "charged"]
    # 已核对技能的持续输入来自真实过去按键；不能让同一段中的 WAIT 覆盖保持/松开。
    scopes += [(q, q+1) for q, context in enumerate(contexts) if context[0]
               and int(cats[q, 0]) in CHARGE_SKILL_ACTIONS]
    for entry, end in scopes:
        game = int(cats[entry, 0])
        column = 2 if game in B_SHOTS else 3
        for q in range(entry, min(end, len(cats)-1)):
            context = contexts[q]
            if (not context[0] or not continuous(shard, q, q+1)
                    or min(values[q, 16:18]) <= 0 or np.any(buttons[max(0, q-12):q+1, 4:])):
                continue
            other = buttons[q].copy()
            other[column] = 0
            if np.any(other):
                continue
            if buttons[q, column]:
                if (q-context[3]) % 4 == 0:
                    labels.append((q, A.KEEP_CHARGE))
            elif not np.any(buttons[q]) and cats[q+1, 0] == game:
                labels.append((q, A.RELEASE_CHARGE))
    return labels
