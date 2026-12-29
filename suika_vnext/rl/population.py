"""联赛调度纯函数。正式胜率矩阵只读，训练先验沿真实继承边查找。"""
from __future__ import annotations

import random

MAIN = "main"
ME = "main_exploiter"
LE = "league_exploiter"


def series_offset(state, pool_rows):
    """只有旧 g 档容许缺少系列计数，分叉后必须能与冻结模型的全局代数对齐。"""
    prefix = state.get("agent_prefix","g")
    gen = state["gen"]
    local = state.get("series_gen",gen if prefix=="g" else None)
    if type(gen) is not int or type(local) is not int or not 0 <= local <= gen:
        raise ValueError("断点缺少有效的 series_gen 或全局代数")
    offset = gen-local
    if prefix != "g" or offset:
        for row in pool_rows:
            rid = row["rival_id"]
            for stem in (f"main_{prefix}",f"exp_{prefix}"):
                suffix = rid.removeprefix(stem)
                if suffix != rid and suffix.isdecimal() and row.get("generation") != offset+int(suffix):
                    raise ValueError(f"{rid} 与 series_gen 推导出的全局代数不一致")
    return offset


def exploiter_role(gen, schedule="1:1"):
    if schedule == "1:1":
        return LE if gen % 2 == 0 else ME
    if schedule == "3:1":
        return ME if gen % 4 == 3 else LE
    raise ValueError(f"未知的陪练排班：{schedule}")


def le_reset(seed, generation):
    # 代号独立派生随机流，崩溃重试、调整评估次数都不会导致重新抽签。
    return random.Random(f"{seed}:league-reset:{generation}").random() < 0.25


def curriculum(previous, online, stage, enter, leave):
    if stage is not None and stage <= enter:
        return True
    if online is None:
        online = stage
    if online is None:
        return previous
    if previous:
        return not (online >= leave and (stage is None or stage >= leave))
    return online <= enter


def lineage_ancestors(lineage, start):
    """遍历到底，不能因为中途碰到冻结模型就放过后面的环或断种子。"""
    chain = []
    seen = set()
    node = start
    while node is not None:
        if not isinstance(node, str) or not node.strip():
            raise ValueError(f"无效血缘节点：{node!r}")
        if node in seen:
            raise ValueError("血缘成环：" + " -> ".join(chain + [node]))
        seen.add(node)
        chain.append(node)
        node = lineage.get(node)
    return tuple(chain)


def resolve_lineage_root(lineage, start, known_agents):
    """返回最近的可信祖先。跨代种子必须独立接到种子以前的已知节点。"""
    chain = lineage_ancestors(lineage, start)
    known = set(known_agents)
    hit = None
    for node in reversed(chain):
        if node.startswith("seed_") and hit is None:
            return None
        if node in known:
            hit = node
    return hit


def main_lineage_anchor(lineage, start, main_ids, pool_ids):
    """开档和修复均拒绝把池内非 Main 冒充主线祖先。"""
    for node in lineage_ancestors(lineage, start):
        if node in pool_ids:
            if node not in main_ids:
                raise ValueError(f"祖先不是 Main：{node!r}")
            break
    return resolve_lineage_root(lineage, start, main_ids)


def guard_main_lineage(state, matrix, main_ids, parent):
    if state.get("role") != MAIN or not main_ids or not matrix.games.any():
        return
    lineage = state.get("lineage", {})
    frozen = set(matrix.agents)
    prefix = state.get("agent_prefix","g")
    series = state.get("series_gen",state.get("gen",0))
    if state.get("gen",0) > series:
        # 跨系列时不可按池中代数猜测父代，否则缺失的 r00 边会被误接到 g53。
        current = f"main_{prefix}{series:02d}"
        if state.get("learner_ckpt") and current not in lineage:
            raise ValueError(f"当前 {current} 的恢复断点缺少 PFSP 父代")
        if current in lineage and lineage[current] != parent:
            raise ValueError(f"当前 {current} 的 parent 与血缘记录不一致")
        if state.get("allow_orphan_seed") is not True:
            previous = {rid for rid in main_ids & frozen if not rid.startswith(f"main_{prefix}")}
            if previous and resolve_lineage_root(lineage,parent,previous) is None:
                raise ValueError(f"Main 血缘断开，{parent} 缺少跨系列 PFSP 祖先")
    known = frozen | {agent for agent, rows in state.get("direct", {}).items()
                      if any(k in frozen and row.get("matches", 0) > 0 for k, row in rows.items())}
    root = resolve_lineage_root(lineage, parent, known)
    # 即便当前 Main 已有几场实绩，也要查到跨系列种子以前的 Main。
    for ancestor in lineage_ancestors(lineage, parent):
        if ancestor.startswith("seed_") and main_lineage_anchor(lineage, ancestor, frozen & main_ids, frozen) is None:
            root = None
    if not root and state.get("allow_orphan_seed") is not True:
        raise ValueError(f"Main 血缘断开，无法为 {parent!r} 继承 PFSP 实绩，请离线修复")


def inherited_rate(matrix, lineage, direct, ancestor, opponent):
    for ancestor in lineage_ancestors(lineage, ancestor):
        if ancestor == opponent:
            return 0.5
        if ancestor in matrix.agents and opponent in matrix.agents:
            i, j = matrix.agents.index(ancestor), matrix.agents.index(opponent)
            if matrix.games[i, j] > 0:
                return matrix.win_rate(ancestor, opponent)
        rec = direct.get(ancestor, {}).get(opponent)
        if rec and rec["matches"]:
            return (rec["wins"] + 0.5) / (rec["matches"] + 1)
    return 0.5


def choose_main(pool, agents, probs, scores, incumbent):
    eligible = [(r, agents.index(r.rival_id)) for r in pool
                if r.kind == "vnext" and r.role == MAIN and r.rival_id in agents]
    if not eligible:
        raise ValueError("No eligible Main")
    peak = max(scores[i] for _, i in eligible)
    tied = [(r, i) for r, i in eligible if peak - scores[i] <= 1e-6]
    # 只对原始期望胜率应用一次容差，避免按遍历顺序产生链式近似并列。
    winner, idx = max(tied, key=lambda x: (
        probs[x[1]] > 1e-11, x[0].rival_id == incumbent,
        x[0].generation, x[0].rival_id))
    return winner, float(scores[idx])


def support_order(agents, probs):
    return [a for a, p in sorted(zip(agents, probs), key=lambda item: (-item[1], item[0]))
            if p > 1e-11]


def champion_gaps(matrix, probs, candidate, incumbent):
    """发布资格只看实测覆盖，绝不修改胜率矩阵或均衡分布。"""
    index = {a:i for i,a in enumerate(matrix.agents)}
    required = [a for a in support_order(matrix.agents, probs) if a != candidate][:2]
    if incumbent and incumbent != candidate:
        required.insert(0, incumbent)
    return [a for a in dict.fromkeys(required) if a not in index or
            matrix.games[index[candidate], index[a]] <= 0]


def clean_specialty(row, minimum):
    """只有完整的换边胜负能证明专项克制。旧汇总无逐场记录时校验汇总字段。"""
    n, wins, losses = row["matches"], row["wins"], row["losses"]
    if (n < minimum or n % 2 or n != row.get("scheduled", n) or wins+losses != n
            or losses < 0 or wins < losses or row.get("incomplete_pairs", 0)
            or row.get("truncated", 0) or row.get("voided", 0)):
        return False
    if "outcomes" not in row:
        return True
    outcomes = row["outcomes"]
    if len(outcomes) != n:
        return False
    sides = set()
    for game in outcomes:
        seat, rounds = game.get("cand_side"), game.get("rounds", ())
        if (not game.get("terminated") or game.get("voided") or game.get("truncated")
                or seat not in (0, 1) or sorted(rounds) not in ([0, 2], [1, 2])
                or game.get("won") != (rounds[seat] == 2)):
            return False
        sides.add((game.get("pair"), seat))
    return (sides == {(pair, s) for pair in range(n//2) for s in (0, 1)}
            and sum(g.get("won") is True for g in outcomes) == wins)


def missing_pair(matrix, probs, eligible, tried, candidate=None, incumbent=None):
    index = {a:i for i,a in enumerate(matrix.agents) if a in eligible}
    def missing(a, b):
        return (a in index and b in index and a != b and (a,b) not in tried and (b,a) not in tried
                and matrix.games[index[a], index[b]] == 0)

    if missing(candidate, incumbent):
        return candidate, incumbent
    support = support_order(matrix.agents, probs)
    leaders = sorted({a for a in (candidate, incumbent) if a is not None})
    for other in support:
        for leader in leaders:
            if missing(leader, other):
                return leader, other
    # 支持集内部按权重乘积补洞。用 ID 破同分，不依赖 JSON 中的先后顺序。
    pairs = [(a,b) for a in support for b in support if a > b and missing(a,b)]
    if pairs:
        return min(pairs, key=lambda pair: (-probs[index[pair[0]]]*probs[index[pair[1]]],
                                            pair[1], pair[0]))
    # 无现任且零实测时可能出现单点支持，保留旧版冷启动的支持集交叉探测。
    if incumbent is None and candidate is not None and len(support) == 1:
        return next(((candidate,b) for b in sorted(index)
                     if missing(candidate,b) and not matrix.games[index[b]].any()), None)
    return None
