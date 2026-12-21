"""去重连续帧，远端只传张量和基础类型，不反序列化任意 Python 对象。"""
import numpy as np
import torch


def pack_observations(observations):
    frames, positions, lookup = [], [], {}
    for observation in observations:
        indices = []
        for frame in observation["frame_history"]:
            key = id(frame)
            if key not in lookup:
                lookup[key] = len(frames)
                frames.append(frame)
            indices.append(lookup[key])
        positions.append(torch.tensor(indices, dtype=torch.int64))
    if not frames:
        return None
    return dict(format="keyframe_observations_v1", indices=positions,
                frames={key: torch.from_numpy(np.stack([f[key] for f in frames])) for key in frames[0]},
                masks=torch.from_numpy(np.stack([o["mask"] for o in observations])),
                streams=[torch.as_tensor(o.get("history_stream", (0, 0, 0))) for o in observations])


def unpack_observations(package):
    if package is None:
        return []
    if package["format"] != "keyframe_observations_v1":
        raise ValueError("不支持的连续帧传输合同")
    arrays = {k: v.cpu().numpy() for k, v in package["frames"].items()}
    length = len(next(iter(arrays.values())))
    frames = [{key: values[i] for key, values in arrays.items()} for i in range(length)]
    observations = []
    for indices, mask, stream in zip(package["indices"], package["masks"], package["streams"]):
        if not 1 <= len(indices) <= 256 or (indices < 0).any() or (indices >= length).any():
            raise ValueError("连续帧索引超出当前观测合同")
        observations.append(dict(frame_history=tuple(frames[i] for i in indices.tolist()),
                                 mask=mask.cpu().numpy().astype(bool), history_stream=stream.cpu().numpy()))
    return observations


def pack_rows(rows):
    return dict(observations=pack_observations([r["obs"] for r in rows]),
                rows=[{k: v.item() if isinstance(v, np.generic) else v for k, v in row.items()
                       if k not in ("obs", "next_obs", "mask")} for row in rows])


def unpack_rows(package):
    observations = unpack_observations(package["observations"])
    if len(observations) != len(package["rows"]):
        raise ValueError("轨迹与连续帧数量不一致")
    return [dict(row, obs=obs) for row, obs in zip(package["rows"], observations)]
