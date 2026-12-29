"""里程碑只供显式验收与切换。训练、换冠和加载旧断点均不触发晋升。"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import time


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class MilestoneRegistry:
    """验收报告须含 accepted=true、independent=true、generation 和 candidate_sha256。"""

    def __init__(self, run_dir):
        self.directory = Path(run_dir)/"milestones"
        self.path = self.directory/"registry.json"

    def read(self):
        if not self.path.exists():
            return {"version": 1, "active": None, "entries": {}, "history": []}
        data = json.loads(self.path.read_text(encoding="utf-8"))
        if data["version"] != 1:
            raise ValueError("不支持的里程碑版本")
        return data

    @contextmanager
    def _edit(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        with (self.directory/".lock").open("a+b") as lock:
            if lock.tell() == 0:
                lock.write(b"0")
                lock.flush()
            lock.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            data = self.read()
            yield data
            tmp = self.path.with_suffix(f".{os.getpid()}.tmp")
            try:
                with tmp.open("w", encoding="utf-8") as f:
                    json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp, self.path)
            finally:
                tmp.unlink(missing_ok=True)

    def _verify(self, entry):
        model = self.directory/entry["checkpoint"]
        report = self.directory/entry["report"]
        for path in (model, report):
            if not path.resolve().is_relative_to(self.directory.resolve()) or not path.is_file():
                raise ValueError("里程碑文件缺失或路径越界")
        if model.stat().st_size == 0 or sha256(model) != entry["sha256"]:
            raise ValueError("里程碑模型 SHA-256 校验失败")
        if sha256(report) != entry["report_sha256"]:
            raise ValueError("验收报告 SHA-256 校验失败")
        verdict = json.loads(report.read_text(encoding="utf-8-sig"))
        if (verdict.get("accepted") is not True or verdict.get("independent") is not True
                or verdict.get("candidate_sha256") != entry["sha256"]
                or verdict.get("generation") != entry["generation"]):
            raise ValueError("独立验收未通过或与候选不匹配")
        return model

    def register(self, milestone_id, checkpoint, *, generation, report, expected_sha256):
        """复制冻结快照与验收凭据，不引用之后可能被覆盖的冠军或学习器路径。"""
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", milestone_id) or type(generation) is not int or generation < 0:
            raise ValueError("无效的里程碑 ID 或代数")
        folder = self.directory/milestone_id
        with self._edit() as data:
            if milestone_id in data["entries"] or folder.exists():
                raise FileExistsError(milestone_id)
            folder.mkdir()
            try:
                model = folder/"model.pt"
                evidence = folder/"acceptance.json"
                shutil.copyfile(checkpoint, model)
                shutil.copyfile(report, evidence)
                entry = dict(generation=generation, sha256=expected_sha256,
                             checkpoint=model.relative_to(self.directory).as_posix(),
                             report=evidence.relative_to(self.directory).as_posix(),
                             report_sha256=sha256(evidence), registered_at=time.time())
                self._verify(entry)
                data["entries"][milestone_id] = entry
            except BaseException:
                shutil.rmtree(folder)
                raise
        return entry

    def active_checkpoint(self):
        data = self.read()
        if data["active"] is None:
            return None
        return self._verify(data["entries"][data["active"]])

    def promote(self, milestone_id):
        return self._switch(milestone_id, "promote")

    def rollback(self, milestone_id):
        return self._switch(milestone_id, "rollback")

    def _switch(self, target, action):
        with self._edit() as data:
            entries = data["entries"]
            if target not in entries:
                raise ValueError("未注册的里程碑")
            prev = data["active"]
            current = entries[prev]["generation"] if prev is not None else -1
            generation = entries[target]["generation"]
            if action == "promote" and generation <= current:
                raise ValueError("晋升必须前进到更高代")
            if action == "rollback" and (generation >= current or
                    not any(e["to"] == target for e in data["history"])):
                raise ValueError("只能回滚到曾经启用的较早里程碑")
            model = self._verify(entries[target])
            data["active"] = target
            data["history"].append({"action": action, "from": prev, "to": target, "ts": time.time()})
        return model
