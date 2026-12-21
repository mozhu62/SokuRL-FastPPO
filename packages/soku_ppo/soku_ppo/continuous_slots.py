"""观测环和最新结果槽独立推进；结果消费不再阻塞中央计算。"""
import json
import time
import torch

# stream_meta: 模式、启用、代次、策略版本、发布序号、消费序号、PID、回合、帧。


def publish_frame(slot, observation, key, generation, version, size):
    with slot["lock"]:
        meta = slot["stream_meta"]
        if int(meta[2]) != generation:
            meta[4:6].zero_()
        sequence = int(meta[4]) + 1
        index = (sequence - 1) % size
        for name, target in slot["inputs"].items():
            target[0 if "_object_" in name else index].copy_(observation[name])
        meta.copy_(torch.tensor([1, 1, generation, version, sequence, int(meta[5]), *key]))
        slot["stream_time"][0] = time.perf_counter()
        return sequence


def claim_frames(slot, env_id, version, previous_generation, size):
    with slot["lock"]:
        mode, enabled, generation, policy, written, consumed, pid, round_id, frame = slot["stream_meta"].tolist()
        if not mode or not enabled or policy != version or written < size or written == consumed:
            return None
        reseed = generation != previous_generation or written - consumed > size
        first = written - size + 1 if reseed else consumed + 1
        indices = torch.tensor([(seq - 1) % size for seq in range(first, written + 1)])
        columns = {name: value.index_select(0, indices) for name, value in slot["inputs"].items()
                   if "_object_" not in name}
        objects = {name: value[0].clone() for name, value in slot["inputs"].items() if "_object_" in name}
        slot["stream_meta"][5] = written
        published = float(slot["stream_time"][0])
    rows = [{name: values[i] for name, values in columns.items()} for i in range(len(indices))]
    rows[-1].update(objects)
    return {"kind": "forward", "env_id": env_id, "length": len(rows), "version": policy,
            "generation": generation, "request_id": written, "frame_key": (pid, round_id, frame),
            "reseed": reseed, "sent_at": published, "stream_rows": rows}


def publish_result(slot, result, memory, logits, value):
    started = time.perf_counter()
    encoded = json.dumps(result).encode("utf-8")
    if len(encoded) > slot["result_bytes"].numel():
        raise RuntimeError("中央推理结果元数据超出固定缓冲")
    lock_started = time.perf_counter()
    with slot["lock"]:
        acquired = time.perf_counter()
        slot["stream_counts"][0] += 1
        slot["stream_counts"][1] += int(slot["result_length"][0] > 0)
        slot["memory"].copy_(memory)
        slot["logits"].copy_(logits)
        slot["value"].copy_(value)
        slot["result_bytes"][:len(encoded)].copy_(torch.tensor(list(encoded), dtype=torch.uint8))
        slot["result_length"][0] = len(encoded)
        # 独立时间戳区分“GPU 已完成”和“共享结果真正可读取”，不重复序列化元数据。
        ready_at = time.perf_counter()
        slot["result_clock"].copy_(torch.tensor([ready_at, (acquired - lock_started) * 1000,
                                               (ready_at - started) * 1000], dtype=torch.float64))


def consume_result(slot, diagnostics=None):
    started = time.perf_counter()
    with slot["lock"]:
        acquired = time.perf_counter()
        length = int(slot["result_length"][0])
        if not length:
            if diagnostics is not None:
                diagnostics.observe(result_empty_lock_ms=(acquired - started) * 1000)
            return None
        decode_started = time.perf_counter()
        result = json.loads(bytes(slot["result_bytes"][:length].tolist()).decode("utf-8"))
        decoded = time.perf_counter()
        slot["result_length"].zero_()
        # 结果与历史一并复制，后续中央覆盖共享槽不会改变已采用动作的训练输入。
        memory, logits, value = slot["memory"].clone(), slot["logits"].clone()[None], slot["value"].clone()[None]
        ready_at, publish_lock, publish_total = slot["result_clock"].tolist()
    finished = time.perf_counter()
    if diagnostics is not None:
        diagnostics.observe(result_lock_ms=(acquired - started) * 1000,
                            result_decode_ms=(decoded - decode_started) * 1000,
                            result_copy_ms=(finished - decoded) * 1000,
                            result_consume_ms=(finished - started) * 1000,
                            result_slot_wait_ms=max(0, acquired - ready_at) * 1000,
                            result_publish_lock_ms=publish_lock, result_publish_ms=publish_total,
                            result_compute_to_ready_ms=(ready_at - result["completed_at"]) * 1000)
    return result, memory, logits, value
