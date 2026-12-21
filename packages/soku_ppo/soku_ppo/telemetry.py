from __future__ import annotations

import ctypes
import gzip
import json
import logging
import queue
import struct
import threading
import time
from pathlib import Path

from .movement_state import movement_state


def plain(value):
    if isinstance(value, ctypes.Structure):
        return {name: plain(getattr(value, name)) for name, *_ in value._fields_}
    if isinstance(value, ctypes.Array):
        return [plain(item) for item in value]
    return value


def summarize(payload) -> dict:
    result = {
        name: int(getattr(payload, name))
        for name in (
            "initialized",
            "inBattle",
            "sceneId",
            "matchState",
            "currentRound",
            "battleFrame",
            "battleMode",
            "battleSubMode",
            "activeWeather",
            "stageId",
        )
    }
    for side in ("left", "right"):
        player = getattr(payload, side)
        value = {name: plain(getattr(player, name)) for name in ("characterId", "hp", "positionX", "positionY", "currentSpirit", "score", "action", "frameFlags", "guardSucceed", "grazeTimer", "comboHits", "comboDamage", "comboLimit", "cardGauge", "selectedCard", "handCount", "objectCount", "totalObjectCount", "frameDataAvailable", "collisionBox", "hurtBoxes", "hitBoxes", "hurtRotationBoxes", "hitRotationBoxes")}
        value["handCards"] = [plain(card) for card in player.handCards[:min(max(0, player.handCount), len(player.handCards))]]
        value["objects"] = [plain(obj) for obj in player.objects[:min(player.objectCount, len(player.objects))]]
        value["movement"] = movement_state(player)
        result[side] = value
    combat = getattr(payload, "combat", None)
    if combat is not None:
        result["combat_evidence"] = {
            "version": int(combat.version), "available": bool(combat.available),
            "capabilities": int(combat.capabilities),
            "players": [plain(player) for player in combat.players],
            "objects": [[plain(obj) for obj in combat.objects[side][:int(combat.objectCounts[side])]]
                        for side in range(2)],
        }
    return result


class Recorder:
    def __init__(self, directory: Path, config: dict) -> None:
        self.directory = directory
        directory.mkdir(parents=True, exist_ok=True)
        self.config = config
        self.events = (directory / "events.jsonl").open("a", encoding="utf-8")
        self.event_lock = threading.RLock()
        self.event_count = 0
        self.event_failures = 0
        self.event_error = ""
        self.event_closed = False
        self.event_bytes = 0
        self.event_expected_bytes = self.events.tell()
        self.event_check_at = 0.0
        self.queue = queue.Queue(maxsize=int(config["raw_queue_frames"]))
        self.stop = threading.Event()
        self.dropped = 0
        self.error = ""
        self.thread = threading.Thread(target=self._write_frames, name="ppo-raw-writer", daemon=True)
        self.thread.start()
        self.event("recorder_opened", format="soku_events_v2")

    def event(self, kind: str, **values) -> bool:
        with self.event_lock:
            if self.event_closed:
                return False
            try:
                line = json.dumps(dict(time=time.time(), kind=kind, **values),
                                  ensure_ascii=False, allow_nan=False) + "\n"
                self.events.write(line)
                self.events.flush()
                self.event_expected_bytes = self.events.tell()
                self.event_count += 1
                return True
            except (OSError, ValueError, TypeError) as error:
                # 日志失败必须可见，但不能把一次记录错误升级成整个训练退出。
                self.event_failures += 1
                self.event_error = f"{type(error).__name__}: {error}"
                if self.event_failures == 1 or self.event_failures % 100 == 0:
                    logging.error("事件日志写入失败（累计 %s 次）：%s", self.event_failures, error)
                return False

    def event_status(self) -> dict:
        with self.event_lock:
            if time.monotonic() - self.event_check_at > 3:
                self.event_check_at = time.monotonic()
                try:
                    self.event_bytes = (self.directory / "events.jsonl").stat().st_size
                    if self.event_bytes < self.event_expected_bytes:
                        self.event_error = "事件文件小于已写入长度，存在截断或外部替换；缺失事件无法自动恢复。"
                except OSError as error:
                    self.event_error = str(error)
            return {"path": str(self.directory / "events.jsonl"), "written": self.event_count,
                    "failed": self.event_failures, "bytes": self.event_bytes, "error": self.event_error}

    def frame(self, serial: int, raw: bytes) -> None:
        if not self.config["raw_frames"]:
            return
        try:
            self.queue.put_nowait((serial, raw))
        except queue.Full:
            self.dropped += 1

    def _write_frames(self) -> None:
        chunk = []
        number = 0
        try:
            while not self.stop.is_set() or not self.queue.empty() or chunk:
                try:
                    chunk.append(self.queue.get(timeout=0.1))
                except queue.Empty:
                    pass
                if chunk and (len(chunk) >= self.config["raw_chunk_frames"] or self.stop.is_set()):
                    with gzip.open(self.directory / f"raw_{number:06d}.bin.gz", "wb", compresslevel=1) as file:
                        file.write((json.dumps({"format": "soku_raw_v1", "payload_bytes": len(chunk[0][1]), "count": len(chunk)}) + "\n").encode())
                        for serial, raw in chunk:
                            file.write(struct.pack("<Q", serial))
                            file.write(raw)
                    number += 1
                    chunk.clear()
        except Exception as error:
            self.error = str(error)

    def close(self) -> None:
        self.stop.set()
        self.thread.join(timeout=5)
        with self.event_lock:
            self.event_closed = True
            try:
                self.events.close()
            except OSError as error:
                self.event_error = str(error)
