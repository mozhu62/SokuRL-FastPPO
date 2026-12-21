"""可选的只读决策采集：保存真实输入与未掩码输出，不参与动作选择。"""
import json
from pathlib import Path
from queue import Full, Queue
from threading import Thread

import torch


class DecisionProbe:
    def __init__(self, policy, directory, chunk_size=64):
        self.policy = policy
        self.root = Path(directory) / "decision_probe"
        self.root.mkdir()
        self.chunk_size = chunk_size
        self.queue = Queue(maxsize=256)
        self.calls = self.recorded = self.dropped = self.files = 0
        self.error = None
        self.worker = Thread(target=self._write, daemon=True, name="decision-probe")
        self.worker.start()

    def __getattr__(self, name):
        return getattr(self.policy, name)

    def act(self, observation):
        result = self.policy.act(observation)
        self.calls += 1
        try:
            key = tuple(map(int, observation["history_stream"]))
            logits = self.policy._live_cache[key]["logits"][0].detach().cpu().numpy().copy()
            # 帧数组由 KeyframeHistory 创建后只读；后台序列化不修改策略的历史或缓存。
            row = dict(decision_index=self.calls-1, observation=observation,
                       raw_logits=logits, chosen_index=int(result[0]))
            self.queue.put_nowait(row)
            self.recorded += 1
        except Full:
            self.dropped += 1
        except Exception as error:
            self.dropped += 1
            self.error = repr(error)
        return result

    def _save(self, rows):
        target = self.root / f"chunk_{self.files:05d}.pt"
        temporary = target.with_suffix(".tmp")
        torch.save(dict(format="readonly_decision_probe_v1", rows=rows),
                   temporary)
        temporary.replace(target)
        self.files += 1

    def _write(self):
        rows = []
        try:
            while True:
                row = self.queue.get()
                if row is None:
                    if rows:
                        self._save(rows)
                    return
                rows.append(row)
                if len(rows) >= self.chunk_size:
                    self._save(rows)
                    rows = []
        except Exception as error:
            self.error = repr(error)

    def close(self):
        if self.worker.is_alive():
            # 停止游戏输入后才等待文件写完，磁盘速度不会延长某个战斗指令。
            while self.worker.is_alive():
                try:
                    self.queue.put(None, timeout=.2)
                    break
                except Full:
                    continue
            self.worker.join()
        summary = dict(calls=self.calls, recorded=self.recorded, dropped=self.dropped,
                       files=self.files, error=self.error, policy_changed=False, training_updates=0)
        (self.root / "manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        return summary
