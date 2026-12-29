"""离线开档。源档只读，不加载模型，不启动训练器或游戏。"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from suika_vnext.rl.highcost_files import LEAGUE, check_paused, digest
from suika_vnext.rl.lineage_repair import validate_matrix
from suika_vnext.rl.population import MAIN, LE, main_lineage_anchor

TARGET = ROOT/"runs/league_suika_r_v1"
CHAMPION = "CHAMPION_SUIKA_MIRROR.pt"


def fork(source, target, *, seed_main_ckpt=None, inherit_le=False, snapshot=False, prefix="r",
         seed_ancestor=None, allow_orphan_seed=False):
    source = Path(source).resolve(strict=True)
    target = Path(target).absolute()
    if not re.fullmatch("[a-z]",prefix):
        raise ValueError("系列必须为单个小写英文字母")
    if target.resolve() != target or source.is_relative_to(target) or target.is_relative_to(source):
        raise ValueError("源和目标必须是互不嵌套的独立目录")
    if target.exists() and (not target.is_dir() or any(target.iterdir())):
        raise FileExistsError(f"目标目录非空：{target}")
    if any((source/p).exists() for p in (".highcost-pending",".lineage-repair-pending.json")):
        raise RuntimeError("源档有未完成的离线事务")
    if not snapshot or source == LEAGUE.resolve() or any(source.glob("*.pid")):
        check_paused(source)
    inputs = {}
    def read(p):
        inputs[str(p)] = digest(p)
        return json.loads(p.read_text(encoding="utf-8-sig"))

    old = read(source/"league_state.json")
    pool = read(source/"pool.json")
    matrix = read(source/"payoff_matrix.json")
    champion = read(source/"CHAMPION.json")
    ids = {r["rival_id"]:r for r in pool}
    size = len(pool)
    if len({k.casefold() for k in ids}) != size:
        raise ValueError("冻结池与实测矩阵不一致")
    validate_matrix(matrix,ids)
    if ids.get(champion["champion_id"],{}).get("role") != MAIN:
        raise ValueError("源档冠军不在 Main 池中")
    if old.get("agent_prefix","g") == prefix or any(re.fullmatch(fr"(main|exp)_{prefix}\d+",rid) for rid in ids):
        raise ValueError("目标系列已存在，不能重新从 00 开始")
    if any(not re.fullmatch(r"[\w-]+",rid) for rid in ids):
        raise ValueError("冻结对手代号不合法")
    generation = max(int(r.get("generation",0)) for r in pool)+1
    latest = max((r for r in pool if r["role"] == MAIN),key=lambda r:r.get("generation",0))
    target.parent.mkdir(parents=True,exist_ok=True)
    # 与目标同一父目录，继承 NTFS 权限。全部校验通过后才一次性发布。
    stage = target.parent/f".fork-{os.getpid()}-{time.time_ns()}"
    stage.mkdir(exist_ok=False)
    outputs = {}

    def copy(src, rel):
        src = Path(src).resolve(strict=True)
        dst = stage/rel
        if not src.is_file() or not src.stat().st_size:
            raise ValueError(f"无效来源：{src}")
        if str(src) not in inputs:
            inputs[str(src)] = digest(src)
        if not dst.exists():
            shutil.copyfile(src,dst)
        actual = digest(dst)
        if inputs[str(src)] != actual:
            raise ValueError(f"复制校验失败或同名冲突：{rel}")
        outputs[rel] = actual
        return str(target/rel)

    def write(rel, obj):
        p = stage/rel
        with p.open("x",encoding="utf8") as f:
            json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        outputs[rel] = digest(p)

    try:
        for name in ("pool","active_learner","generations"):
            (stage/name).mkdir()
        for name in ("payoff_matrix.json","CHAMPION.json",CHAMPION):
            copy(source/name,name)
        for pattern in ("*.pt","*_decks.json"):
            for file in (source/"pool").glob(pattern):
                if re.fullmatch(fr"(main|exp)_{prefix}\d+\.pt",file.name):
                    raise ValueError("源池存在目标系列遗留快照")
                copy(file,"pool/"+file.name)
        originals = {}
        for rid,row in ids.items():
            for key,suffix in (("ckpt_path",".pt"),("deck_config","_decks.json")):
                if key == "deck_config" and not row.get(key):
                    continue
                raw = Path(row[key])
                # 只读快照中的绝对路径可能还指向原机，优先读随快照保存的文件。
                local = source/"pool"/(rid+suffix)
                if not local.is_file() and raw.name:
                    local = source/"pool"/raw.name
                original = local if local.is_file() else source/raw
                if key == "ckpt_path":
                    originals[rid] = original
                row[key] = copy(original,"pool/"+rid+suffix)
        if outputs[CHAMPION] != outputs["pool/"+champion["champion_id"]+".pt"]:
            raise ValueError("正式冠军与冻结快照指纹不一致")
        write("pool.json",pool)

        # 新种子未参赛，不把它伪装成上一代，也不提前生成 main_r00 或改写冠军。
        seed = Path(seed_main_ckpt) if seed_main_ckpt else source/"active_learner/main_resume.pt"
        if seed_main_ckpt is None and not seed.is_file():
            seed = originals[latest["rival_id"]]
        start = copy(seed,"active_learner/main_resume.pt")
        main_hash = outputs["active_learner/main_resume.pt"]
        def find_main(sha):
            matches = [rid for rid,r in ids.items() if r["role"] == MAIN
                       and outputs["pool/"+rid+".pt"] == sha]
            if len(matches)>1:
                if seed_ancestor in matches:
                    return seed_ancestor
                raise ValueError("多个冻结 Main 指纹相同，请指定 --seed-ancestor")
            return next(iter(matches),None)
        mains = {rid for rid,r in ids.items() if r["role"] == MAIN}
        lineage = dict(old.get("lineage",{}))
        frozen = find_main(main_hash)
        ancestor = frozen
        resume = source/"active_learner/main_resume.pt"
        experiment = seed.parent/"experiment_meta.json"
        resume_id = old.get("roles",{}).get(MAIN,{}).get("agent_id")
        meta = None
        if seed_main_ckpt and experiment.is_file():
            # 旧实验只为 final.pt 提供凭据，同目录的其他快照必须有独立的指纹匹配。
            experiment = experiment.resolve()
            candidate = read(experiment)
            if seed.name.casefold() == "final.pt" or candidate.get("final_sha256") == main_hash:
                if candidate.get("status") not in (None,"completed"):
                    raise ValueError("实验尚未完成，不能作为接棒种子")
                if "final_sha256" in candidate and candidate["final_sha256"] != main_hash:
                    raise ValueError("实验元数据与实际种子指纹冲突")
                if candidate.get("role") not in (None, MAIN):
                    raise ValueError("非 Main 实验产物不能作为主线种子")
                meta = candidate
            else:
                inputs.pop(str(experiment))
        if not frozen and meta is not None:
            initial = meta["inputs"]["init"]["sha256"]
            ancestor = find_main(initial)
            claimed = meta.get("init_agent_id")
            if claimed is not None:
                if ancestor is not None and claimed != ancestor:
                    raise ValueError("实验起点 ID 与冻结模型指纹冲突")
                ancestor = claimed
            if ancestor is None and resume.is_file():
                resume_sha = digest(resume)
                if resume_sha == initial:
                    inputs[str(resume)] = resume_sha
                    ancestor = resume_id
        elif not frozen and not seed_main_ckpt:
            ancestor = resume_id
        if seed_ancestor is not None:
            if main_lineage_anchor(lineage,seed_ancestor,mains,ids) is None:
                raise ValueError("--seed-ancestor 不能抵达已知 Main")
            if ancestor is not None and ancestor != seed_ancestor:
                raise ValueError("--seed-ancestor 与自动解析的祖先冲突")
            ancestor = seed_ancestor
        if ancestor is not None and main_lineage_anchor(lineage,ancestor,mains,ids) is None:
            raise ValueError("种子祖先无效，请核对 --seed-ancestor 和源档血缘")
        parent = frozen or "seed_"+prefix
        first = f"main_{prefix}00"
        if not frozen:
            lineage[parent] = ancestor
        lineage[first] = parent
        anchor = main_lineage_anchor(lineage,first,mains,ids)
        if anchor is None and not allow_orphan_seed:
            raise ValueError("无法证明种子与冻结 Main 的血缘，请显式提供 --seed-ancestor")
        roles = {MAIN:dict(agent_id=parent,role_step=0)}
        if inherit_le:
            info = dict(old.get("roles",{}).get(LE,{}))
            if not info.get("agent_id"):
                raise ValueError("缺少 LE 血缘，不能安全继承")
            copy(source/"active_learner/league_exploiter_resume.pt","active_learner/league_exploiter_resume.pt")
            roles[LE] = dict(info,reset_next=False)
        state = dict(version=3,agent_prefix=prefix,series_gen=0,gen=generation,phase=MAIN,role=MAIN,
                     roles=roles,lineage=lineage,parent=parent,learner_ckpt=start,base_role_step=0,
                     direct=old.get("direct",{}),registered_sparring=old.get("registered_sparring",{}),
                     reset_history=old.get("reset_history",[]),phase_frames=0,phase_updates=0,
                     live_pfsp={},exp_last_eval=None,nash_tried=[],restarts=0,
                     total_updates=old.get("total_updates",0),total_frames_seen=old.get("total_frames_seen",0))
        if allow_orphan_seed:
            state["allow_orphan_seed"] = True
        write("league_state.json",state)
        if not snapshot:
            check_paused(source)
        if any(digest(path)!=sha for path,sha in inputs.items()):
            raise RuntimeError("复制期间源档发生变化，取消发布")
        write("fork_meta.json",dict(source=str(source),seed=str(seed.resolve()),prefix=prefix,
              seed_ancestor=ancestor,lineage_anchor_main=anchor,allow_orphan_seed=allow_orphan_seed,
              global_gen=generation,series_gen=0,inherit_le=inherit_le,created_at=time.time(),
              inputs_sha256=inputs,outputs_sha256=dict(outputs)))
        if target.exists():
            target.rmdir()
        os.rename(stage,target)
        return state
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--source","--src",type=Path,default=LEAGUE)
    group.add_argument("--snapshot",type=Path,help="明确指定独立只读快照，禁止指向现网目录")
    p.add_argument("--target","--out",type=Path,default=TARGET)
    p.add_argument("--agent-prefix",default="r")
    p.add_argument("--seed-main-ckpt",type=Path)
    p.add_argument("--seed-ancestor", help="旧实验或里程碑的已核实 Main 祖先")
    p.add_argument("--allow-orphan-seed", action="store_true", help="仅在明确放弃历史先验的隔离实验中使用")
    p.add_argument("--inherit-le",action="store_true",help="明确续接 LE，覆盖旧档的下次重置标记")
    a = p.parse_args(argv)
    state = fork(a.snapshot or a.source,a.target,seed_main_ckpt=a.seed_main_ckpt,
               inherit_le=a.inherit_le,snapshot=bool(a.snapshot),prefix=a.agent_prefix,
               seed_ancestor=a.seed_ancestor,allow_orphan_seed=a.allow_orphan_seed)
    print(json.dumps(dict(out=str(a.target),gen=state["gen"],agent_prefix=state["agent_prefix"],
                          series_gen=0,parent=state["parent"]),ensure_ascii=False))


if __name__ == "__main__":
    main()
