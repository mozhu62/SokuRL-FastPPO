"""离线血缘修复计划。只读取文件，不启动训练器，不修改磁盘。"""
from __future__ import annotations

import json
from pathlib import Path
import re

import numpy as np

from .payoff import SymmetricPayoffMatrix, pfsp_probs
from .highcost_files import digest
from .population import (MAIN, ME, LE, guard_main_lineage, inherited_rate,
                         lineage_ancestors, main_lineage_anchor, series_offset)


def encode(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n").encode("utf8")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def validate_matrix(raw, ids):
    agents = raw["agents"]
    if len(ids) != len(agents) or set(agents) != set(ids) or not ids:
        raise ValueError("池和矩阵 ID 不一致")
    m = SymmetricPayoffMatrix.from_dict(raw)
    w, g = m.wins, m.games
    if (not 0 < m.decay <= 1 or w.shape != (len(ids),len(ids)) or w.shape != g.shape
            or not np.isfinite(g).all() or not np.isfinite(w).all()
            or (w < 0).any() or (g < 0).any() or g.diagonal().any()
            or not np.allclose(g,g.T,rtol=0,atol=1e-9) or not np.allclose(w+w.T,g,rtol=0,atol=1e-9)):
        raise ValueError("胜率矩阵不满足对称性或胜负总和约束")
    return m


def trim_matrix(m, keep, later):
    # Nash 补赛可能只涉及两个保留节点。调度器只补空格，核验后恢复该空格。
    for event in later:
        if event.get("phase") != "nash_fill":
            continue
        a,b = event.get("pair") or (event["cand_id"],event["opp_id"])
        if a not in keep or b not in keep or not event["wins"]+event["losses"]:
            continue
        i,j = m.agents.index(a),m.agents.index(b)
        games = event["wins"] + event["losses"]
        actual = (m.wins[i,j], m.wins[j,i], m.games[i,j], m.games[j,i])
        expected = (event["wins"], event["losses"], games, games)
        if not np.isclose(actual, expected, rtol=0, atol=1e-9).all():
            raise ValueError(f"无法安全撤销后续补赛 {a}/{b}")
        m.wins[i,j] = m.wins[j,i] = m.games[i,j] = m.games[j,i] = 0
    indices = [i for i,rid in enumerate(m.agents) if rid in keep]
    m.agents = [m.agents[i] for i in indices]
    m.wins = m.wins[np.ix_(indices,indices)]
    m.games = m.games[np.ix_(indices,indices)]
    return m


def trim_log(path, target, main_id, offset):
    """按实际全局 update 去重；恢复断点后的重复采样不能重复增加角色步数。"""
    kept, later, updates, starts = [], [], {}, []
    for line in path.read_bytes().splitlines(keepends=True):
        if not line.strip():
            continue
        row = json.loads(line)
        st = row.get("state", {})
        gen = row.get("gen", st.get("gen"))
        if type(gen) is not int:
            raise ValueError("日志缺少代数，无法安全裁切")
        if gen > target:
            later.append(row)
            continue
        kept.append(line)
        if row["phase"] in (MAIN,"exploiter"):
            step = row.get("update")
            if type(step) is not int or type(row.get("frames_seen")) is not int:
                raise ValueError("训练日志缺少 update 或 frames_seen")
            prior = updates.get(step)
            if prior and any(prior.get(k) != row.get(k) for k in ("gen","phase","agent_id","frames_seen","role_step")):
                raise ValueError("同一 update 对应不同角色或计数，无法确定恢复点")
            updates[step] = row
        elif row["phase"] == "start":
            starts.append(st)
    if not updates:
        raise ValueError("缺少训练更新日志")
    records = [updates[k] for k in sorted(updates)]
    final = records[-1]
    if any(b["update"] != a["update"]+1 or b["frames_seen"] <= a["frames_seen"]
           or b["gen"] < a["gen"] for a,b in zip(records,records[1:])):
        raise ValueError("保留日志的更新序号、帧数或代数不连续")
    following = [r["update"] for r in later if r["phase"] in (MAIN, "exploiter") and "update" in r]
    if following and min(following) != final["update"]+1:
        raise ValueError("保留代与后续代更新序号不连续，不能核实截点")
    mains = [r for r in records if r["phase"] == MAIN]
    if final["gen"] != target or not mains or mains[-1]["gen"] != target or mains[-1]["agent_id"] != main_id:
        raise ValueError("目标代日志与保留 Main 不一致")
    step = mains[-1].get("role_step")
    if step is None:
        # 旧日志按最近一次可信恢复点的角色计数 + 后续去重的 Main 更新数重建。
        anchors = [(s["total_updates"],s["roles"][MAIN]["role_step"]) for s in starts
                   if "total_updates" in s and "role_step" in s.get("roles",{}).get(MAIN,{})
                   and s["total_updates"] <= final["update"]]
        if anchors:
            first, base = max(anchors)
        elif min(r["gen"] for r in mains) == offset:
            first, base = min(updates)-1, 0
        else:
            raise ValueError("缺少可核实的 Main 计数起点")
        if sum(k > first for k in updates) != final["update"]-first:
            raise ValueError("全局更新日志不连续，无法恢复 role_step")
        step = base + sum(r["update"] > first for r in mains)
    if type(step) is not int or step <= 0 or final["update"] < step or final["frames_seen"] <= 0:
        raise ValueError("目标代计数异常")
    return b"".join(kept),later,step,final["update"],final["frames_seen"]


def preview(state, pool, matrix, parent):
    ids = [r["rival_id"] for r in pool if not r.get("fixed_anchor")]
    rates = [inherited_rate(matrix,state["lineage"],state.get("direct",{}),parent,r) for r in ids]
    probs = pfsp_probs(rates,weighting="squared")
    rows = sorted((dict(rival_id=r, win_rate=round(float(p),6), weight=round(float(w),8))
                   for r,p,w in zip(ids,rates,probs)),key=lambda x:(-x["weight"],x["rival_id"]))
    return dict(parent=parent, top10=rows[:10], bottom5=rows[-5:], opponents=len(rows))


def _check_later_le(later, state, prefix, offset, target):
    # 角色按全局代数排班，但文件名使用系列内代数。优先信任实际角色记录。
    roles = state["roles"]
    if state.get("phase") == "exploiter" and state.get("role") == LE:
        raise ValueError("当前代已进入 LE 阶段，无法证明原断点未被覆写")
    le_ids = {LE, roles.get(LE, {}).get("agent_id")} - {None}
    me_ids = {ME, roles.get(ME, {}).get("agent_id")} - {None}
    for row in state.get("reset_history", []):
        if row.get("gen", -1) >= offset and row.get("role") in (LE, ME):
            if row["role"] == LE and row["gen"] > target:
                raise ValueError("重置历史显示后续代已保存 LE，必须从更早备份恢复")
            ids = le_ids if row["role"] == LE else me_ids
            ids.add(f"exp_{prefix}{row['gen']-offset:02d}")
    for event in later:
        role = event.get("role")
        saved = event.get("state",{})
        if event["phase"] == "le_specialty" or (saved.get("phase") == "exploiter" and saved.get("role") == LE):
            raise ValueError("后续代已开始 LE 阶段，必须从更早备份恢复")
        if event["phase"] in ("reset_decision", "gen_summary") and role == LE:
            raise ValueError("后续代已保存 LE，必须从更早备份恢复")
        if event["phase"] == "exploiter":
            rid = (event.get("agent_id") or "").removesuffix(":latest")
            if role == LE or rid in le_ids:
                raise ValueError("后续代已有 LE 训练记录，无法证明原断点未被覆写")
            if role != ME and rid not in me_ids:
                raise ValueError("后续陪练身份不明，不能排除 LE 断点已被覆写")


def plan(root: Path, edits, target):
    root = Path(root).resolve()
    state = read(root/"league_state.json")
    pool = read(root/"pool.json")
    ids = {r["rival_id"]:r for r in pool}
    if len({key.casefold() for key in ids}) != len(pool) or any(not re.fullmatch(r"[\w-]+",key) for key in ids):
        raise ValueError("对手 ID 冲突或非法")
    matrix = validate_matrix(read(root/"payoff_matrix.json"),ids)
    champion = read(root/"CHAMPION.json")["champion_id"]
    if ids.get(champion,{}).get("role") != MAIN or not (root/"CHAMPION_SUIKA_MIRROR.pt").is_file():
        raise ValueError("正式冠军不完整")
    champ_file = root/ids[champion]["ckpt_path"]
    if not champ_file.is_file() or digest(champ_file) != digest(root/"CHAMPION_SUIKA_MIRROR.pt"):
        raise ValueError("正式冠军与冻结快照指纹不一致")
    prefix = state.get("agent_prefix","g")
    offset = series_offset(state, pool)
    if not re.fullmatch("[a-z]",prefix) or offset < 0:
        raise ValueError("系列或全局代数无效")
    writes, deletes, directories = {}, set(), set()
    if target is not None:
        if not offset <= target < state["gen"]:
            raise ValueError("回滚必须保留本系列已结束的一代")
        keep = {k:v for k,v in ids.items() if v.get("generation",0) <= target}
        main_id = f"main_{prefix}{target-offset:02d}"
        main_file = root/"pool"/f"{main_id}.pt"
        if (keep.get(main_id,{}).get("role") != MAIN or keep[main_id]["generation"] != target
                or not main_file.is_file() or not main_file.stat().st_size):
            raise ValueError("目标代冻结 Main 不存在或代数不匹配")
        if (root/keep[main_id]["ckpt_path"]).resolve() != main_file:
            raise ValueError("目标代权重路径与池记录不一致")
        if champion not in keep:
            raise ValueError("回滚会删除正式冠军，拒绝执行")
        removed = set(ids)-set(keep)
        def stale(key):
            key = key.removesuffix(":latest")
            match = re.fullmatch(fr"(?:main|exp)_{prefix}(\d+)",key)
            return key in removed or bool(match and int(match[1])+offset > target)
        if any(stale(k) for k in keep):
            raise ValueError("冻结模型系列编号与全局代数冲突")
        log, later, step, updates, frames = trim_log(root/"league_log.jsonl",target,main_id,offset)
        writes["league_log.jsonl"] = log
        trim_matrix(matrix, keep, later)
        pool = list(keep.values())
        writes["pool.json"] = encode(pool)
        writes["payoff_matrix.json"] = encode(matrix.to_dict())
        validate_matrix(json.loads(writes["payoff_matrix.json"]),keep)

        # 只按已知目录和模型 ID 定位文件，绝不沿 pool.json 中的外部路径删除。
        for p in (root/"pool").iterdir():
            rid = p.name.removesuffix("_decks.json") if p.name.endswith("_decks.json") else p.stem
            if stale(rid) and p.is_file() and (p.suffix==".pt" or p.name.endswith("_decks.json")):
                deletes.add(p.relative_to(root).as_posix())
        deleted_paths = {root/p for p in deletes}
        for p in (root/"generations").glob("gen_*"):
            match = re.fullmatch(r"gen_(\d+)",p.name)
            if match and int(match[1]) > target:
                directories.add(p.relative_to(root).as_posix())
        for row in pool:
            for key in ("ckpt_path","deck_config"):
                if row.get(key):
                    path = (root/row[key]).resolve()
                    if (path in deleted_paths or any(path.is_relative_to(root/d) for d in directories)
                            or not path.is_file() or not path.stat().st_size):
                        raise ValueError(f"保留项引用不存在或待删除的文件：{path}")

        roles = state["roles"]
        _check_later_le(later, state, prefix, offset, target)
        for role,info in list(roles.items()):
            if role == MAIN:
                continue
            if role not in (LE,ME):
                raise ValueError("无法识别的角色断点")
            resume = f"active_learner/{role}_resume.pt"
            newer = info.get("generation",-1) > target or stale(info.get("agent_id",""))
            if role == LE and (newer or not info.get("agent_id") or not (root/resume).is_file()
                               or not (root/resume).stat().st_size):
                raise ValueError("无法安全恢复 LE 学习器，禁止使用冻结最佳快照代替")
            if newer:
                deletes.add(resume)
                del roles[role]
        if LE not in roles and (root/f"active_learner/{LE}_resume.pt").exists():
            raise ValueError("LE 学习器没有可验证的角色记录")
        if ME not in roles:
            deletes.add(f"active_learner/{ME}_resume.pt")
        roles[MAIN] = dict(agent_id=main_id,generation=target,role_step=step)
        writes["active_learner/main_resume.pt"] = main_file
        state["lineage"] = {k:v for k,v in state["lineage"].items() if not stale(k)}
        if any(v and stale(v) for v in state["lineage"].values()):
            raise ValueError("保留血缘指向已删除代")
        state["direct"] = {k:{opp:r for opp,r in row.items() if not stale(opp)}
                           for k,row in state.get("direct",{}).items() if not stale(k)}
        state["registered_sparring"] = {k:v for k,v in state.get("registered_sparring",{}).items() if not stale(k)}
        state["reset_history"] = [e for e in state.get("reset_history",[]) if e.get("gen",-1)<=target]
        for key in ("main_eval_panel","base_role_step","legacy_resume","le_panel","exp_review",
                    "exp_best_eval","confirmed_early","reset_decided","curriculum","exp_next_eval_frames"):
            state.pop(key,None)
        state.update(gen=target+1, series_gen=target+1-offset, phase=MAIN, role=MAIN, parent=main_id,
                     phase_frames=0,phase_updates=0,learner_ckpt=None,live_pfsp={},nash_tried=[],
                     exp_last_eval=None,total_updates=updates,total_frames_seen=frames)
        ids = keep
        # 盲测按 cand_id 去重。重跑同名模型前，去掉旧副本对应的考试记录。
        blind_log = root/"blind_exam_log.jsonl"
        if blind_log.exists():
            lines = blind_log.read_bytes().splitlines(keepends=True)
            retained = [line for line in lines if not line.strip() or not stale(json.loads(line)["cand_id"])]
            if len(retained) != len(lines):
                writes[blind_log.name] = b"".join(retained)
        summary = root/"blind_exam_summary.json"
        if summary.exists():
            data = read(summary)
            retained = [r for r in data["exams"] if not stale(r["cand_id"])]
            if len(retained) != len(data["exams"]):
                data["exams"] = retained
                writes[summary.name] = encode(data)

    lineage = state["lineage"]
    mains = {k for k,v in ids.items() if v["role"]==MAIN}
    for child,parent in edits.items():
        if child not in lineage or parent not in ids and parent not in lineage:
            raise ValueError("血缘修正必须指向现有节点")
        lineage[child] = parent
    for child,parent in edits.items():
        if main_lineage_anchor(lineage,parent,mains,ids) is None:
            raise ValueError(f"修正项 {child} 无法抵达冻结 Main")
    for child in lineage:
        lineage_ancestors(lineage,child)
    if edits:
        state.pop("allow_orphan_seed",None)
        # 刚开档时 roles.main.agent_id 仍指向种子，只有本代自身的边能改变直属父节点。
        kind = MAIN if state["role"] == MAIN else "exp"
        active = f"{kind}_{prefix}{state['gen']-offset:02d}"
        if state["phase"] in (MAIN, "exploiter") and active in edits:
            state["parent"] = edits[active]
    parent = state.get("parent") if state["role"] == MAIN else None
    parent = parent or state["roles"][MAIN]["agent_id"]
    guard_main_lineage(state,matrix,mains,parent)
    if main_lineage_anchor(lineage,parent,mains,ids) is None:
        raise ValueError("修复后的 Main 仍缺少历史祖先")
    writes["league_state.json"] = encode(state)
    return writes, deletes, directories, preview(state,pool,matrix,parent)
