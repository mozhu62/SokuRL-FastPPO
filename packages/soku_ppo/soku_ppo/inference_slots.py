"""每环境一个邮箱：待领取时可刷新，领取后锁定到响应消费完毕。"""
import torch

from soku_iql.bc_core.config import context_frames_for
from .input_schema import observation_shapes, observation_dtype
from .network_config import memory_dim


def create_slots(context, spec, count):
    frames = context_frames_for(spec["model_config"])
    slots = []
    for _ in range(count):
        inputs = {name: torch.empty(((1 if "_object_" in name else frames), *shape),
                                   dtype=observation_dtype(name)).share_memory_()
                  for name, shape in observation_shapes(spec).items()}
        slots.append({"lock": context.Lock(), "inputs": inputs,
                      "publication": torch.zeros(6, dtype=torch.int64).share_memory_(),
                      "stream_meta": torch.zeros(9, dtype=torch.int64).share_memory_(),
                      "stream_time": torch.zeros(1, dtype=torch.float64).share_memory_(),
                      "result_bytes": torch.zeros(16384, dtype=torch.uint8).share_memory_(),
                      "result_length": torch.zeros(1, dtype=torch.int64).share_memory_(),
                      "result_clock": torch.zeros(3, dtype=torch.float64).share_memory_(),
                      "stream_counts": torch.zeros(2, dtype=torch.int64).share_memory_(),
                      "memory": torch.empty(memory_dim(spec["model_config"])).share_memory_(),
                      "logits": torch.empty(len(spec["action_ids"])).share_memory_(),
                      "value": torch.empty(()).share_memory_()})
    return slots


def write_observations(slot, rows):
    with slot["lock"]:
        for name, target in slot["inputs"].items():
            source = [rows[-1][name]] if "_object_" in name else [row[name] for row in rows]
            target[:len(source)].copy_(torch.stack(source))


def publish_observations(slot, rows, frame_key, reseed, *, refresh=False):
    with slot["lock"]:
        # 1=待领取，2=中央已领取。中央领取后，即使新帧到达也不能覆盖输入。
        if refresh and int(slot["publication"][0]) != 1:
            return False
        for name, target in slot["inputs"].items():
            source = [rows[-1][name]] if "_object_" in name else [row[name] for row in rows]
            target[:len(source)].copy_(torch.stack(source))
        slot["publication"].copy_(torch.tensor([1, len(rows), int(reseed), *frame_key]))
        return True


def claim_observations(slot, message):
    with slot["lock"]:
        state, length, reseed, pid, round_id, frame = slot["publication"].tolist()
        capacity = next(value.shape[0] for name, value in slot["inputs"].items() if "_object_" not in name)
        if state != 1 or not 1 <= length <= capacity:
            raise RuntimeError("中央读取到未发布或重复领取的推理邮箱")
        message.update(length=length, reseed=bool(reseed), frame_key=(pid, round_id, frame))
        columns = {name: value[:length].clone() for name, value in slot["inputs"].items()
                   if "_object_" not in name}
        objects = {name: value[0].clone() for name, value in slot["inputs"].items()
                   if "_object_" in name}
        slot["publication"][0] = 2
    rows = [{name: values[index] for name, values in columns.items()} for index in range(length)]
    rows[-1].update(objects)
    return rows


def read_observations(slot, length):
    # Worker 在收到响应前不会再次写入；复制到本进程后立即释放锁。
    with slot["lock"]:
        columns = {name: value[:length].clone() for name, value in slot["inputs"].items()
                   if "_object_" not in name}
        objects = {name: value[0].clone() for name, value in slot["inputs"].items()
                   if "_object_" in name}
    rows = [{name: values[index] for name, values in columns.items()} for index in range(length)]
    rows[-1].update(objects)
    return rows
