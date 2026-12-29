"""固定实验输入。只读取联赛，所有副本和训练结果写入独立运行目录。"""
from __future__ import annotations

from dataclasses import asdict
import json
import math
from pathlib import Path
import shutil

from .highcost_files import ROOT, digest, fresh_output
from .milestones import MilestoneRegistry
from .payoff import SymmetricPayoffMatrix, pfsp_probs
from .population import MAIN, LE, inherited_rate, resolve_lineage_root, lineage_ancestors
from .ppo_trainer import PPOTrainConfig, RivalSpec


def read(path):
    return Path(path).read_text(encoding="utf-8-sig")


def write(path, obj):
    with path.open("x", encoding="utf8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=False)


def load_profile(path):
    cfg = json.loads(read(path))
    character = cfg["character"]
    if (cfg["schema_version"] != 1 or type(character["char_id"]) is not int
            or not 0 <= character["char_id"] < 20 or character["opponent_id"] != character["char_id"]):
        raise ValueError("不支持的配置版本或镜像角色")
    s2, s3 = cfg["stage2"], cfg["stage3"]
    if (not 0 < s2["gamma"] <= 1 or not 0 <= s2["gae_lambda"] <= 1
            or set(s3["experiments"]) != {"P2", "P3", "P4"}
            or [s["stage"] for s in cfg["stage1"]["curriculum"]] != [1,2,3]
            or s3["recommended_schedule"] not in ("1:1","3:1")
            or not 1 <= s2["workers"] <= 16 or s3["frames"] <= 0
            or not 0 <= s2["main_anchor_prob"] <= 1-s2["main_selfplay_prob"]
            or not 0 <= s2["main_selfplay_prob"] < 1 or s3["entropy_ref"] != "bc"
            or s2["reward_profile"] != "zero_sum_v1"):
        raise ValueError("训练配置越界")
    for name,experiment in s3["experiments"].items():
        if experiment["role"] != (LE if name=="P3" else MAIN) or not experiment["arms"]:
            raise ValueError("无效的实验角色或分支")
        for arm in experiment["arms"].values():
            primary = arm["kl_coef"]
            secondary = arm.get("secondary_kl_coef", 0)
            if (arm["teacher"] not in ("bc","milestone","none")
                    or (arm["teacher"] == "none") != (primary == 0)
                    or arm.get("secondary") not in (None,"bc")
                    or (secondary > 0) != ("secondary" in arm)
                    or not all(0 <= v < math.inf for v in (primary,secondary))):
                raise ValueError("教师与 KL 系数不匹配")
    return cfg


def experiment_output(out, sources, league_dir, pool_file):
    out = Path(out).resolve()
    protected = (Path(league_dir).resolve(), Path(pool_file).resolve().parent)
    if (any(out.is_relative_to(p) for p in protected)
            or any((p/"league_state.json").exists() or (p/"experiment_meta.json").exists()
                   for p in out.parents)):
        raise ValueError("不得在联赛、已有实验或对手池目录内创建分支")
    return fresh_output(out, sources)


def fixed_pool(pool_file, role, agent, weights_file=None):
    """首次从冻结的矩阵和继承链计算分布，后续分支可直接读取首支快照。"""
    pool_file = Path(pool_file).resolve(strict=True)
    doc = json.loads(read(pool_file))
    root = pool_file.parent
    frozen = isinstance(doc, dict)
    if frozen and (doc.get("role") != role or weights_file is not None):
        raise ValueError("快照角色不匹配或试图覆盖冻结权重")
    if frozen and (root/"experiment_meta.json").exists():
        prior = json.loads(read(root/"experiment_meta.json"))
        if prior["frozen_pool_sha256"] != digest(pool_file):
            raise ValueError("冻结对手名单或抽样分布已变化")
    rows = doc["rivals"] if frozen else doc
    specs = []
    for raw in rows:
        item = dict(raw)
        if not frozen and role == MAIN and item.get("fixed_anchor"):
            continue
        if not frozen and role == LE:
            item["fixed_anchor"] = False
        p = (root/item["ckpt_path"]).resolve(strict=True)
        item["ckpt_path"] = str(p)
        if item.get("deck_config") and not item.get("deck_pool"):
            item["deck_config"] = str(root/item["deck_config"])
        spec = RivalSpec(**item)
        if spec.kind != "vnext" or spec.fixed_anchor:
            raise ValueError("独立实验只支持冻结 V-Next 模型，外部盲测请单独运行")
        specs.append(spec)
    ids = [r.rival_id for r in specs]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("对手池为空或 ID 重复")
    if frozen:
        weights = doc["weights"]
        if set(doc["sha256"]) != set(ids) or any(digest(s.ckpt_path) != doc["sha256"][s.rival_id] for s in specs):
            raise ValueError("冻结对手权重已变化")
    elif weights_file:
        weights = json.loads(read(weights_file))
    else:
        matrix_file, state_file = root/"payoff_matrix.json", root/"league_state.json"
        if not matrix_file.is_file():
            raise ValueError("缺少正式矩阵，请显式提供 --weights-json")
        matrix = SymmetricPayoffMatrix.from_dict(json.loads(read(matrix_file)))
        state = json.loads(read(state_file)) if state_file.exists() else {}
        if resolve_lineage_root(state.get("lineage", {}), agent, matrix.agents) is None:
            raise ValueError("无法确定起点模型的历史战绩，请传 --agent-id 或 --weights-json")
        rates = [inherited_rate(matrix, state.get("lineage",{}), state.get("direct",{}), agent, rid)
                 for rid in ids]
        weights = dict(zip(ids, pfsp_probs(rates, weighting="squared" if role == MAIN else "linear_capped").tolist()))
    if (not isinstance(weights,dict) or set(weights) != set(ids)
            or not all(type(w) in (int,float) and 0 <= w < math.inf for w in weights.values())
            or not 0 < sum(weights.values()) < math.inf):
        raise ValueError("冻结权重需完整覆盖对手、非负、有限且总和为正")
    total = sum(weights.values())
    if frozen:
        if not math.isclose(total, 1., abs_tol=1e-10):
            raise ValueError("冻结分布未归一化")
        return specs, weights
    return specs, {rid:weights[rid]/total for rid in ids}


def experiment_origin(pool_file, init, agent_id, role, specs, weights_file, league_dir=None):
    """文件指纹标识版本，模型 ID 标识血缘。恢复断点和冻结快照可有不同指纹。"""
    path = Path(pool_file).resolve()
    doc = json.loads(read(path))
    frozen = isinstance(doc, dict)
    sha = digest(init)
    known = {s.rival_id for s in specs if role != MAIN or s.role == MAIN}
    # 对战抽样会排除固定 BC，但血缘和起点身份仍需包含该锚点。
    source = Path(league_dir) if frozen and league_dir is not None else path.parent
    raw_pool = source/"pool.json"
    rows = json.loads(read(raw_pool)) if frozen and raw_pool.is_file() else doc
    anchors = {r["rival_id"]:source/r["ckpt_path"] for r in rows
               if r.get("fixed_anchor")} if isinstance(rows,list) else {}
    lineage = {}
    prior_id = None
    if frozen:
        prior_file = path.parent/"experiment_meta.json"
        if prior_file.is_file():
            prior = json.loads(read(prior_file))
            if digest(path) != prior["frozen_pool_sha256"]:
                raise ValueError("对手快照校验失败")
            if prior["inputs"]["init"]["sha256"] == sha:
                prior_id = prior.get("init_agent_id")
                lineage = prior.get("init_lineage", {})
                if agent_id is not None and prior_id is not None and agent_id != prior_id:
                    raise ValueError("--agent-id 与同一权重的历史起点冲突")
    if not frozen or prior_id is None:
        state_file = source/"league_state.json"
        if state_file.is_file():
            lineage = json.loads(read(state_file)).get("lineage", {})
        matrix_file = source/"payoff_matrix.json"
        if matrix_file.is_file():
            agents = set(json.loads(read(matrix_file))["agents"])
            # 外部联赛可能还是 g 系列。冻结池自带指纹，外部矩阵只能约束额外引入的锚点。
            if not frozen:
                known.intersection_update(agents)
            anchors = {rid:p for rid,p in anchors.items() if rid in agents}
    known.update(anchors)
    exact = {s.rival_id for s in specs if s.rival_id in known and
             (doc["sha256"][s.rival_id] if frozen else digest(s.ckpt_path)) == sha}
    exact.update(rid for rid,p in anchors.items() if rid in known and p.is_file() and digest(p)==sha)
    agent = agent_id if agent_id is not None else prior_id
    if agent is None:
        if not frozen and weights_file is None:
            agent = init.stem
        elif len(exact) == 1:
            agent = next(iter(exact))
        elif weights_file is not None and not exact:
            # 自定义权重允许独立起点。没有证据时保存 null，后续开档必须另行核实。
            return None, {}, sha
    if (not agent or (exact and agent not in exact)
            or resolve_lineage_root(lineage, agent, known) is None):
        raise ValueError("无法核实实验起点血缘，请检查 --agent-id 与冻结对手池")
    chain = {a:lineage[a] for a in lineage_ancestors(lineage, agent) if a in lineage}
    return agent, chain, sha


def prepare(args):
    profile = load_profile(args.profile)
    from ..config import SUIKA_CHAR_ID
    if profile["character"]["char_id"] != SUIKA_CHAR_ID:
        raise ValueError("当前游戏适配器仅支持萃香，先接入对应角色资产")
    s2, s3 = profile["stage2"], profile["stage3"]
    exp = s3["experiments"][args.experiment]
    role = exp["role"]
    arm = args.arm or next(iter(exp["arms"]))
    if arm not in exp["arms"]:
        raise ValueError(f"未知实验分支 {args.experiment}/{arm}")
    preset = exp["arms"][arm]
    root = (args.league_dir or ROOT/s2["league_dir"]).resolve()
    pool_file = args.pool_json or root/"pool.json"
    init = args.init_ckpt.resolve(strict=True)
    anchor = (args.anchor_ckpt or ROOT/profile["stage1"]["human_bc_ckpt"]).resolve(strict=True)
    entropy = (args.entropy_ref_ckpt or anchor).resolve(strict=True)
    kl = args.kl_coef if args.kl_coef is not None else preset["kl_coef"]
    kl2 = args.secondary_kl_coef if args.secondary_kl_coef is not None else preset.get("secondary_kl_coef",0.)
    teacher = args.kl_teacher_ckpt
    if args.use_active_milestone_teacher or (kl and not teacher and preset["teacher"] == "milestone"):
        teacher = MilestoneRegistry(root).active_checkpoint()
        if teacher is None:
            raise ValueError("没有已通过校验的 active 里程碑")
    second = args.secondary_kl_teacher_ckpt or (anchor if preset.get("secondary") == "bc" else None)
    frames = s3["frames"] if args.frames is None else args.frames
    workers = s2["workers"] if args.workers is None else args.workers
    if (type(workers) is not int or type(frames) is not int or type(s3["base_port"]) is not int
            or not 1 <= workers <= 16 or frames <= 0 or not 17400 <= s3["base_port"] <= 65535-workers+1):
        raise ValueError("实验需 1～16 个独立 worker、正帧数和独立端口")
    sources = dict(init=init, anchor=anchor, entropy_ref=entropy)
    if kl:
        sources["primary"] = Path(teacher or anchor).resolve(strict=True)
    if kl2:
        if second is None:
            raise ValueError("非零第二 KL 必须指定教师")
        sources["secondary"] = Path(second).resolve(strict=True)
    if not all(0 <= c < math.inf for c in (kl,kl2)):
        raise ValueError("KL 系数越界")
    agent_id = args.agent_id
    pool_sha = digest(pool_file)
    rows = json.loads(read(pool_file))
    if agent_id is None and args.weights_json is None and isinstance(rows,list):
        # 开档会把 BC 复制进新池，路径改变但文件指纹不变。
        sha = digest(init)
        matches = [r["rival_id"] for r in rows if r.get("fixed_anchor")
                   and digest(pool_file.parent/r["ckpt_path"]) == sha]
        if len(matches) > 1:
            raise ValueError("多个固定锚点指纹相同，请显式指定 --agent-id")
        if matches:
            agent_id = matches[0]
    specs, weights = fixed_pool(pool_file, role, agent_id or init.stem, args.weights_json)
    init_id, init_lineage, init_sha = experiment_origin(pool_file, init, agent_id, role, specs,
                                                        args.weights_json, league_dir=root)
    out = experiment_output(args.out, [*sources.values(), *(s.ckpt_path for s in specs)], root, pool_file)
    inputs = out/"inputs"
    inputs.mkdir()
    records = {}
    def freeze(key, source):
        source = Path(source)
        sha = digest(source)
        dest = inputs/(sha+".pt")
        if not dest.exists():
            shutil.copyfile(source,dest)
            if digest(dest) != sha:
                raise RuntimeError("复制期间输入权重发生变化")
        records[key] = dict(source=str(source), sha256=sha, file=str(dest.relative_to(out)))
        return str(dest)
    frozen = {key:freeze(key,src) for key,src in sources.items()}
    if records["init"]["sha256"] != init_sha:
        raise RuntimeError("起始权重在实验准备期间发生变化")
    for spec in specs:
        spec.ckpt_path = freeze("rival:"+spec.rival_id, spec.ckpt_path)
        if spec.deck_pool:
            spec.deck_config = None
    snapshot = dict(role=role, weights=weights, rivals=[{**asdict(s),
                    "ckpt_path":str(Path(s.ckpt_path).relative_to(out))} for s in specs],
                    sha256={s.rival_id:records["rival:"+s.rival_id]["sha256"] for s in specs})
    if digest(pool_file) != pool_sha or isinstance(rows,dict) and snapshot["sha256"] != rows["sha256"]:
        raise RuntimeError("准备期间冻结对手池发生变化，拒绝使用不一致的快照")
    write(out/"frozen_pool.json",snapshot)
    cfg = PPOTrainConfig(
        init_ckpt=frozen["init"], anchor_ckpt=frozen["anchor"], out_dir=str(out),
        workers_root=str(out/"workers"), base_port=s3["base_port"], num_workers=workers,
        seed=args.seed if args.seed is not None else 2026, device=args.device,
        gamma=s2["gamma"], gae_lambda=s2["gae_lambda"], reward_profile=s2["reward_profile"],
        rollout_steps=s2["rollout_steps"], kl_coef=kl, kl_teacher_ckpt=frozen.get("primary"),
        secondary_kl_coef=kl2, secondary_kl_teacher_ckpt=frozen.get("secondary"),
        entropy_ref_ckpt=frozen["entropy_ref"], selfplay_prob=s2["main_selfplay_prob"] if role==MAIN else 0.,
        anchor_prob=s2["main_anchor_prob"] if role==MAIN else 0.)
    cfg.validate()
    updates = math.ceil(frames/(workers*cfg.rollout_steps))
    meta = dict(experiment=args.experiment, arm=arm, role=role, profile=profile, status="prepared",
                init_agent_id=init_id, init_lineage=init_lineage,
                requested_frames=frames, updates=updates, env_frames=updates*workers*cfg.rollout_steps,
                reset_optimizers=args.reset_optimizers, reset_entropy=args.reset_entropy,
                explicit_seed=args.seed, train_cfg=asdict(cfg), inputs=records, fixed_weights=weights,
                frozen_pool_sha256=digest(out/"frozen_pool.json"))
    write(out/"experiment_meta.json",meta)
    return cfg, specs, weights, updates, meta
