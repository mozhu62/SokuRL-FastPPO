"""停机修复。--dry-run 仅读；正式执行先备份全档，保留 STOP，不启动任何训练进程。"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from suika_vnext.rl.highcost_files import check_paused, digest, paused_transaction
from suika_vnext.rl.lineage_repair import encode, plan, read
from suika_vnext.rl.population import MAIN

MARKER = ".lineage-repair-pending.json"


def inventory(root):
    """拒绝软链接和目录联接。所有清理均限定在已核实的本档内部。"""
    files, dirs = {}, []
    for base,names,leaves in os.walk(root, onerror=_raise):
        for name in sorted(names+leaves):
            p = Path(base)/name
            if p.is_symlink() or getattr(p,"is_junction",lambda:False)() or p.resolve()!=p:
                raise ValueError(f"禁止重定向路径：{p}")
            key = p.relative_to(root).as_posix()
            if name in names:
                dirs.append(key)
            else:
                files[key] = digest(p)
    return files, sorted(dirs)


def _raise(error):
    raise error


def check_space(root,backup,files,writes):
    # 全档复制占用备份卷，同目录替换及中断恢复占用运行卷。两卷相同时要合并计算。
    parent = next(p for p in backup.parents if p.exists())
    if not parent.is_dir():
        raise ValueError("备份路径的上级不是目录")
    same = root.stat().st_dev == parent.stat().st_dev
    sizes = {k:(root/k).stat().st_size for k in files}
    reserve = 64 * 1024**2
    archive = sum(sizes.values()) + reserve + 4096 * len(files)
    new = {k:v.stat().st_size if isinstance(v,Path) else len(v) for k,v in writes.items()}
    growth = sum(max(0,n-sizes.get(k,0)) for k,n in new.items())
    scratch = reserve + growth + max(max(new.values()),max(sizes.get(k,0) for k in new))
    available = shutil.disk_usage(parent).free
    local = shutil.disk_usage(root).free
    if available < archive + (scratch if same else 0) or local < scratch:
        raise OSError(f"空间不足，备份需 {archive} 字节，运行目录另需 {scratch} 字节")
    return dict(backup_bytes=archive,backup_free=available,work_bytes=scratch,work_free=local,same_volume=same)


def replace_file(path, value, nonce=None):
    # 普通同目录新文件继承目标父目录 ACL。绝不通过现有硬链接就地写权重。
    tmp = path.with_name(f".{path.name}.{nonce or time.time_ns()}.tmp")
    stream = tmp.open("xb")
    try:
        with stream as f:
            if isinstance(value,Path):
                with value.open("rb") as src:
                    shutil.copyfileobj(src,f,1024*1024)
            else:
                f.write(value)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        tmp.unlink(missing_ok=True)


def backup_tree(root,backup,files,dirs):
    backup.mkdir(parents=True,exist_ok=False)
    try:
        original = backup/"original"
        original.mkdir()
        for d in dirs:
            (original/d).mkdir(parents=True,exist_ok=True)
        for key in files:
            shutil.copyfile(root/key,original/key)
        if inventory(original)!=(files,dirs):
            raise ValueError("完整备份校验失败，未修改原档")
    except BaseException:
        # 仅清理本次独占创建、尚未通过校验的备份，绝不能移除已提交的恢复凭据。
        shutil.rmtree(backup)
        raise


def recover(root, backup):
    marker = root/MARKER
    ticket = read(marker)
    if (ticket["backup"] != str(backup) or digest(backup/"audit.json") != ticket["audit_sha256"]):
        raise ValueError("恢复标记与备份不匹配")
    audit = read(backup/"audit.json")
    original = backup/"original"
    files, dirs = audit["inputs_sha256"], audit["directories"]
    if audit["league"] != str(root) or inventory(original)!=(files,sorted(dirs)):
        raise ValueError("恢复备份校验失败")
    current,current_dirs = inventory(root)
    check_paused(root)
    expected = audit["outputs_sha256"]
    changed = {key for key in files.keys() | expected.keys() if files.get(key) != expected.get(key)}
    keys = changed | set(audit["writes"])
    if (not set(audit["writes"]) <= expected.keys() or type(audit["nonce"]) is not int
            or any(Path(k).anchor or ".." in Path(k).parts or not k for k in keys)
            or {"CHAMPION.json","CHAMPION_SUIKA_MIRROR.pt","STOP"} & keys):
        raise ValueError("清单包含越界路径")
    nonce = audit["nonce"]
    temps = {Path(key).with_name(f".{Path(key).name}.{nonce}.tmp").as_posix() for key in keys}
    if (any(current.get(k)!=v for k,v in files.items() if k not in changed)
            or set(current)-set(files)-set(expected)-temps-{MARKER}
            or set(current_dirs)-set(dirs)):
        raise ValueError("检测到事务之外的改动，拒绝覆盖冠军或其他文件")
    for key in changed:
        if current.get(key) not in (files.get(key),expected.get(key)):
            raise ValueError(f"文件已被外部修改：{key}")
    for key in temps:
        (root/key).unlink(missing_ok=True)
    for key in dirs:
        (root/key).mkdir(parents=True,exist_ok=True)
    for key in changed & files.keys():
        if current.get(key) != files[key]:
            replace_file(root/key,original/key,nonce)
    for key in expected.keys()-files.keys():
        (root/key).unlink(missing_ok=True)
    actual, restored_dirs = inventory(root)
    actual.pop(MARKER)
    if (actual,restored_dirs)!=(files,sorted(dirs)):
        raise RuntimeError("回滚核验未通过，请保留 STOP 与恢复标记")
    marker.unlink()


def repair(league, backup_dir, *, edits=None, target=None, dry_run=False, recovery=False,
           expect_plan_sha256=None):
    root = Path(os.path.abspath(league))
    backup = Path(os.path.abspath(backup_dir))
    if root.resolve(strict=True) != root or backup.resolve() != backup:
        raise ValueError("联赛或备份路径经过重定向，须直接指定真实目录")
    if root.is_relative_to(backup) or backup.is_relative_to(root):
        raise ValueError("备份目录必须位于运行目录之外")
    with paused_transaction(root, recovering=recovery):
        return _repair(root, backup, edits, target, dry_run, recovery, expect_plan_sha256)


def _repair(root, backup, edits, target, dry_run, recovery, expect_plan_sha256):
    if (root/".highcost-pending").exists():
        raise RuntimeError("请先处理未完成的注册事务")
    if recovery:
        if dry_run or edits or target is not None or expect_plan_sha256 is not None:
            raise ValueError("恢复模式不能同时执行新修复")
        recover(root,backup)
        return {"restored":str(root)}
    if not edits and target is None:
        raise ValueError("未指定修复内容")
    if backup.exists():
        raise FileExistsError("请指定尚不存在的独立备份目录")
    marker = root/MARKER
    if marker.exists():
        raise RuntimeError("存在未完成的修复，请保持 STOP 并执行 --recover")
    files,dirs = inventory(root)
    writes, deletes, folders, preview = plan(root,edits or {},target)
    expected = dict(files)
    remove = {k for k in files if k in deletes or any(k.startswith(d+"/") for d in folders)}
    for key in remove:
        del expected[key]
    for key,value in writes.items():
        if not (root/key).parent.is_dir():
            raise ValueError(f"目标父目录缺失：{key}")
        expected[key] = files[value.relative_to(root).as_posix()] if isinstance(value,Path) else hashlib.sha256(value).hexdigest()
    new_dirs = [d for d in dirs if not any(d==p or d.startswith(p+"/") for p in folders)]
    new_state = json.loads(writes["league_state.json"])
    # 将审批的预演绑定到同一份源档和预期结果；容量信息不参与指纹。
    manifest = [str(root),str(backup),files,dirs,expected,new_dirs,edits,target]
    plan_sha = hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
    if expect_plan_sha256 is not None and expect_plan_sha256 != plan_sha:
        raise ValueError("与预演指纹不符，拒绝提交，请重新 --dry-run")
    space = check_space(root,backup,files,writes)
    result = dict(league=str(root), backup=str(backup), dry_run=dry_run, edits=edits or {},
                  plan_sha256=plan_sha, space=space,
                  rollback_after_gen=target, removed=sorted(remove), removed_folders=sorted(folders),
                  next_main=f"main_{new_state.get('agent_prefix','g')}{new_state.get('series_gen',new_state['gen']):02d}",
                  counters={k:new_state.get(k) for k in ("gen","series_gen","total_updates","total_frames_seen")},
                  main_role=new_state["roles"][MAIN], pfsp=preview)
    if dry_run:
        check_paused(root)
        return result
    backup_tree(root,backup,files,dirs)
    nonce = time.time_ns()
    audit = dict(result,inputs_sha256=files,outputs_sha256=expected,directories=dirs,
                 writes=sorted(writes),nonce=nonce,ts=time.time())
    replace_file(backup/"audit.json",encode(audit))
    if inventory(root)!=(files,dirs):
        raise RuntimeError("备份期间源档已变化，取消提交")
    check_paused(root)
    replace_file(marker, encode(dict(backup=str(backup),audit_sha256=digest(backup/"audit.json"))))
    try:
        # 每个文件同卷原子替换，状态最后发布。失败时从已经校验的全档备份还原。
        for key,value in writes.items():
            if key != "league_state.json":
                replace_file(root/key,value,nonce)
        for key in sorted(remove):
            (root/key).unlink()
        for key in sorted(set(dirs)-set(new_dirs),key=lambda d:-len(d)):
            (root/key).rmdir()
        replace_file(root/"league_state.json",writes["league_state.json"],nonce)
        actual,actual_dirs = inventory(root)
        actual.pop(MARKER)
        if (actual,actual_dirs)!=(expected,new_dirs):
            raise RuntimeError("修复后 SHA-256 或目录清单不匹配")
        check_paused(root)
        marker.unlink()
    except BaseException:
        recover(root,backup)
        raise
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--league",type=Path,required=True)
    p.add_argument("--backup-dir",type=Path,required=True)
    p.add_argument("--rollback-after-gen",type=int)
    p.add_argument("--set-lineage",action="append",default=[],metavar="CHILD=PARENT")
    p.add_argument("--dry-run",action="store_true")
    p.add_argument("--expect-plan-sha256",help="仅提交与 --dry-run 输出完全一致的计划")
    p.add_argument("--recover",action="store_true")
    a=p.parse_args(argv)
    edits={}
    for item in a.set_lineage:
        child,sep,parent=item.partition("=")
        if not child or not parent or not sep or child in edits or "=" in parent:
            p.error("血缘参数须为不重复的 child=parent")
        edits[child]=parent
    kwargs=dict(edits=edits,target=a.rollback_after_gen,dry_run=a.dry_run,recovery=a.recover)
    result=repair(a.league,a.backup_dir,expect_plan_sha256=a.expect_plan_sha256,**kwargs)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
