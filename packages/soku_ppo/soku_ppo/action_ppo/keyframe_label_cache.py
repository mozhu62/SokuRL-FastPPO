"""训练使用通过全量审计的冻结标签；缓存缺失或校验失败时拒绝静默重标。"""
import hashlib
import json
from pathlib import Path
import numpy as np
from .keyframe_labels import SCHEMA

FORMAT = "audited_keyframe_labels_v1"


def write_labels(directory, name, labels, graph_hash):
    if Path(name).name != name:
        raise ValueError("标签缓存只接受数据集内的文件名")
    directory.mkdir(exist_ok=True)
    target = directory / (name + ".labels.npz")
    temporary = target.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez(stream, targets=labels["targets"], keyframes=labels["keyframes"],
            stats=json.dumps(labels["stats"], ensure_ascii=False), source=name, schema=SCHEMA,
            graph_sha256=graph_hash, format=FORMAT)
    temporary.replace(target)
    return dict(file=target.name, sha256=hashlib.sha256(target.read_bytes()).hexdigest())


class AuditedLabelCache:
    def __init__(self, report_path, graph_hash):
        report_path = Path(report_path).resolve()
        report = json.loads(report_path.read_text(encoding="utf-8"))
        cache = report["label_cache"]
        if report["state"] != "passed" or report["issues"] or report["graph_sha256"] != graph_hash:
            raise ValueError("冻结标签的全量审计没有通过")
        # 最终报告可以复制，但缓存路径必须指向原审计目录，不能依赖当前工作目录。
        self.root = Path(cache["directory"])
        index = Path(cache["index"])
        if hashlib.sha256(index.read_bytes()).hexdigest() != cache["index_sha256"]:
            raise ValueError("标签缓存索引发生变化")
        self.entries = json.loads(index.read_text(encoding="utf-8"))
        self.graph_hash = graph_hash
        if len(self.entries) != report["total"]:
            raise ValueError("冻结标签没有覆盖完整数据集")

    def get(self, name):
        item = self.entries[name]
        path = (self.root / item["file"]).resolve()
        if not path.is_relative_to(self.root.resolve()):
            raise ValueError("标签缓存路径超出审计目录")
        if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError("冻结标签内容发生变化：" + name)
        with np.load(path, allow_pickle=False) as data:
            if (str(data["schema"].item()) != SCHEMA or str(data["source"].item()) != name
                    or str(data["graph_sha256"].item()) != self.graph_hash or str(data["format"].item()) != FORMAT):
                raise ValueError("冻结标签合同不匹配：" + name)
            return dict(targets=data["targets"], keyframes=data["keyframes"],
                stats=json.loads(str(data["stats"].item())), runtime_execution_certified=False)
