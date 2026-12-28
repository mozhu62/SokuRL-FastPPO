"""V-Next 的可选对象序列尾段。对外仍返回原版协议的 Ext、ConfirmedFrame。"""
from __future__ import annotations

import struct
from dataclasses import replace

EXT_OBJ_SEQ = 0x10
FLAGS_OFFSET = 7


def max_ext_size(w):
    return w.EXT_MAX + 4 * w.EXT_OBJ_CAP


def _decode(w, seq, data):
    if not w.EXT_MIN <= len(data) <= max_ext_size(w):
        raise ValueError("invalid extension size")
    _, _, _, _, flags, total0, total1, n0, n1 = w.EXT_HEAD.unpack_from(data)
    if n0 > min(total0, w.EXT_OBJ_CAP) or n1 > min(total1, w.EXT_OBJ_CAP):
        raise ValueError("invalid object counts")
    count = n0 + n1
    if not flags & EXT_OBJ_SEQ:
        return w.decode_ext(seq, data)
    end = len(data) - 2 * count
    if end < w.EXT_MIN:
        raise ValueError("short sequence trailer")
    body = bytearray(data[:end])
    body[FLAGS_OFFSET] &= ~EXT_OBJ_SEQ
    ext = w.decode_ext(seq, body)
    values = struct.unpack_from(f"<{count}h", data, end)
    if any(v < -1 for v in values):
        raise ValueError("object sequence exceeds int16")
    # Ext 是 frozen dataclass，只给当前新实例附加元数据，不改公共协议类型。
    object.__setattr__(ext, "object_sequences", (values[:n0], values[n0:]))
    return ext


def decode_ext_vnext(seq, data):
    from soku_ai import protocol as w
    return _decode(w, seq, data)


def decode_confirmed_vnext(seq, data):
    from soku_ai import protocol as w
    start = w.CONFIRMED_HEAD.size
    if len(data) < start:
        raise ValueError("short confirmed snapshot")
    frame, size = w.CONFIRMED_HEAD.unpack_from(data)
    if not w.FRAME_SIZE <= size <= w.FRAME_SIZE + w.CAP * w.OBJECT.size:
        raise ValueError("invalid confirmed frame size")
    ext = _decode(w, seq, data[start + size:])
    if ext.flags & (w.EXT_NET | w.EXT_CONFIRMED) or ext.time != frame:
        raise ValueError("invalid confirmed extension")
    return w.ConfirmedFrame(frame, w.decode(seq, data[start:start + size]), ext)


def _receive(sock, w, seq, kind):
    magic, version, actual, size, number = w.HEADER.unpack(w.exact(sock, w.HEADER.size))
    if (magic, version, actual, number) != (w.MAGIC, w.VERSION, kind, seq):
        raise ValueError("unexpected extension packet")
    limit = max_ext_size(w)
    if kind == w.CONFIRMED_KIND:
        limit += w.CONFIRMED_HEAD.size + w.FRAME_SIZE + w.CAP * w.OBJECT.size
    if not w.EXT_MIN <= size <= limit:
        raise ValueError("bad extension size")
    return w.exact(sock, size)


def with_confirmed(sock, w, ext):
    if not ext.flags & w.EXT_CONFIRMED or not ext.net.confirmed_count:
        return ext
    snaps = tuple(decode_confirmed_vnext(ext.seq, _receive(sock, w, ext.seq, w.CONFIRMED_KIND))
                  for _ in range(ext.net.confirmed_count))
    updated = replace(ext, confirmed=snaps)
    if hasattr(ext, "object_sequences"):
        object.__setattr__(updated, "object_sequences", ext.object_sequences)
    return updated


def read_ext_vnext(sock, seq):
    from soku_ai import protocol as w
    return with_confirmed(sock, w, _decode(w, seq, _receive(sock, w, seq, w.EXT_KIND)))


def frame_ext_vnext(sock, history=None):
    from soku_ai import protocol as w
    frame = w.frame(sock)
    ext = read_ext_vnext(sock, frame.seq)
    if history is not None:
        history.push(ext)
    return frame, ext
