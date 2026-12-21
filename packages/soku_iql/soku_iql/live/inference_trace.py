"""有上限的观测录制；停止录制后后台一次写盘，不在每帧压缩数据。"""
import json
import threading
from pathlib import Path
from uuid import uuid4

import numpy as np


class InferenceTrace:
    def __init__(self, directory, max_frames, agent, config):
        self.path = Path(directory) / ("trace-" + uuid4().hex[:12])
        self.path.mkdir(parents=True, exist_ok=False)
        self.limit = max_frames
        self.rows, self.keys, self.events, self.logits = [], [], [], []
        self.state, self.error, self.thread = "armed", None, None
        self.metadata = {"schema": "iql_inference_trace_v1", "checkpoint": agent.path,
                         "checkpoint_sha256": agent.sha256, "spec": agent.model.spec,
                         "config": config, "scope": "normalized_observations_not_game_io"}

    def begin(self):
        if self.state == "armed":
            self.state = "recording"
            print(f"IQL开始录制模型观测，最多 {self.limit} 帧：{self.path}", flush=True)

    def reset(self):
        if self.state == "recording" and self.events and self.events[-1][0] != 0:
            self.events.append((0, -1))

    def observe(self, key, obs):
        if self.state != "recording":
            return
        if len(self.rows) >= self.limit:
            self.finish()
            return
        self.keys.append(key)
        # ObservationBuilder 每帧新建数组，之后不修改；只保存引用避免逐帧深拷贝。
        self.rows.append(obs)
        self.events.append((1, len(self.rows) - 1))

    def decision(self, key, logits):
        if self.state == "recording" and self.keys and self.keys[-1] == key:
            self.events.append((2, len(self.logits)))
            self.logits.append(logits.copy())
            if len(self.rows) >= self.limit:
                self.finish()

    def finish(self):
        if self.state != "recording":
            return
        self.state = "saving"
        self.thread = threading.Thread(target=self._save, name="iql-trace-writer", daemon=False)
        self.thread.start()

    def _save(self):
        try:
            arrays = {"keys": np.asarray(self.keys, np.int64).reshape(-1, 3),
                      "events": np.asarray(self.events, np.int64).reshape(-1, 2),
                      "logits": np.asarray(self.logits, np.float32).reshape(-1, 144)}
            if self.rows:
                arrays.update({name: np.stack([row[name] for row in self.rows]) for name in self.rows[0]})
            temporary = self.path / "observations.tmp.npz"
            np.savez(temporary, **arrays)
            temporary.replace(self.path / "observations.npz")
            self.metadata.update(frames=len(self.rows), decisions=len(self.logits), complete=True)
            manifest = self.path / "manifest.tmp.json"
            manifest.write_text(json.dumps(self.metadata, ensure_ascii=False, indent=2), encoding="utf-8")
            manifest.replace(self.path / "manifest.json")
            self.state = "complete"
            print(f"IQL观测已保存：{self.path}（{len(self.rows)} 帧，{len(self.logits)} 次推理）", flush=True)
        except Exception as exc:
            self.error, self.state = str(exc), "error"
            print(f"IQL观测保存失败：{exc}", flush=True)
        finally:
            self.rows.clear()
            self.keys.clear()
            self.events.clear()
            self.logits.clear()

    def snapshot(self):
        return {"state": self.state, "path": str(self.path), "error": self.error,
                "frames": self.metadata.get("frames", len(self.rows)),
                "decisions": self.metadata.get("decisions", len(self.logits)), "max_frames": self.limit}

    def close(self):
        if self.state == "armed":
            self.state = "recording"
        self.finish()
        if self.thread:
            self.thread.join()
