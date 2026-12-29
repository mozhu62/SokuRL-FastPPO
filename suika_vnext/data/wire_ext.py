"""V-Next 的可选对象序列尾段。对外仍返回原版协议的 Ext、ConfirmedFrame。"""
from __future__ import annotations

import struct
from dataclasses import replace

EXT_OBJ_SEQ = 0x10
FLAGS_OFFSET = 7


def max_ext_size(w):
    # 有些旧适配器的 EXT_MAX 未计入两个网络尾段。保留其原有大包上限。
    cap = min(256, w.EXT_OBJ_CAP)
    body = w.EXT_MIN + 2 * cap * (48 + 15 * 16) + 8 + 5
    return max(w.EXT_MAX, body) + 4 * cap


def _body(w, seq, data):
    if len(data) <= w.EXT_MAX:
        return w.decode_ext(seq, data)
    # 极端满框包单独解析元数据，不改第三方模块的常量。
    flags = data[FLAGS_OFFSET]
    if not flags & w.EXT_NET:
        raise ValueError("oversized extension body")
    pos = len(data) - (13 if flags & w.EXT_CONFIRMED else 8)
    raw = bytearray(data[:pos])
    raw[FLAGS_OFFSET] &= ~(w.EXT_NET | w.EXT_CONFIRMED)
    base = w.decode_ext(seq, raw)
    net = w.ExtNet(*struct.unpack_from("<4BH2B", data, pos))
    if flags & w.EXT_CONFIRMED:
        frame, count = struct.unpack_from("<IB", data, pos + 8)
        net = replace(net, confirmed_frame=frame, confirmed_count=count)
    return replace(base, flags=flags, net=net)


def _decode(w, seq, data):
    if not w.EXT_MIN <= len(data) <= max_ext_size(w):
        raise ValueError("invalid extension size")
    _, _, _, _, flags, total0, total1, n0, n1 = w.EXT_HEAD.unpack_from(data)
    if flags & w.EXT_CONFIRMED and not flags & w.EXT_NET:
        raise ValueError("confirmed frames require network metadata")
    cap = min(w.EXT_OBJ_CAP, 256)
    if n0 > min(total0, cap) or n1 > min(total1, cap):
        raise ValueError("invalid object counts")
    count = n0 + n1
    if not flags & EXT_OBJ_SEQ:
        return _body(w, seq, data)
    end = len(data) - 2 * count
    if end < w.EXT_MIN:
        raise ValueError("short sequence trailer")
    body = bytearray(data[:end])
    body[FLAGS_OFFSET] &= ~EXT_OBJ_SEQ
    ext = _body(w, seq, body)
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
    if not ext.flags & w.EXT_CONFIRMED:
        return ext
    if ext.net is None or not 0 <= ext.net.confirmed_count <= 16:
        raise ValueError("invalid confirmed count")
    if not ext.net.confirmed_count:
        return ext
    snaps = tuple(decode_confirmed_vnext(ext.seq, _receive(sock, w, ext.seq, w.CONFIRMED_KIND))
                  for _ in range(ext.net.confirmed_count))
    if (snaps[-1].frame != ext.net.confirmed_frame or
            any(a.frame >= b.frame for a,b in zip(snaps,snaps[1:]))):
        raise ValueError("confirmed snapshot order mismatch")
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
