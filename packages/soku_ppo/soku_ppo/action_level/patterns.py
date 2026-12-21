"""读取已加载招式表的锁层级；不读取固定 Wiki 帧数，不写游戏内存。"""
import ctypes as ct
from ctypes import wintypes as wt
import struct
import math


class PatternLockReader:
    def __init__(self, pid):
        self.kernel = ct.WinDLL("kernel32", use_last_error=True)
        self.kernel.OpenProcess.argtypes = [wt.DWORD, wt.BOOL, wt.DWORD]
        self.kernel.OpenProcess.restype = wt.HANDLE
        self.kernel.ReadProcessMemory.argtypes = [wt.HANDLE, ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.POINTER(ct.c_size_t)]
        self.kernel.CloseHandle.argtypes = [wt.HANDLE]
        self.handle = self.kernel.OpenProcess(0x10, False, pid)
        self.identity = None
        self.cache = ()
        self.sequence_cache = {}
        self.action_sequences = {}

    def _read(self, address, size):
        raw, read = ct.create_string_buffer(size), ct.c_size_t()
        if not self.handle or not self.kernel.ReadProcessMemory(self.handle, address, raw, size, ct.byref(read)) or read.value != size:
            raise OSError("招式表只读采集失败")
        return raw.raw

    def read(self, player_address, round_number):
        try:
            # 偏移来自 SokuLib 1.10a GameObjectBase::gameData 与 Map<int, CharacterSequenceData*>。
            pointer = struct.unpack("<I", self._read(player_address + 0x160, 4))[0]
            identity = player_address, pointer, round_number
            if identity == self.identity:
                return self.cache
            self.sequence_cache.clear()
            self.action_sequences.clear()
            header = self._read(pointer, 12)
            _, head, count = struct.unpack("<III", header)
            if not head or not 1 <= count <= 2048:
                return ()
            root = struct.unpack_from("<I", self._read(head, 24), 4)[0]
            pending, visited, entries, sequences = [root], set(), [], {}
            while pending:
                node = pending.pop()
                if node == head:
                    continue
                if node in visited or len(visited) >= count:
                    return ()
                visited.add(node)
                raw = self._read(node, 24)
                left, _, right, action, sequence = struct.unpack_from("<IIIiI", raw)
                if raw[21] or not sequence or not 0 <= action < 10000:
                    return ()
                move, lock = struct.unpack("<hh", self._read(sequence + 0x10, 4))
                entries.append((action, move, lock))
                sequences[action] = sequence
                pending.extend((left, right))
            if len(visited) != count or self._read(pointer, 12) != header:
                return ()
            self.identity, self.cache = identity, tuple(sorted(entries))
            self.action_sequences = sequences
            return self.cache
        except (OSError, struct.error):
            self.identity, self.cache = None, ()
            self.action_sequences.clear()
            return ()

    def close(self):
        if self.handle:
            self.kernel.CloseHandle(self.handle)
            self.handle = None

    def input_phase_data(self, player_address, action, block, x, pose, action_frame, *, snapshot_pose_frame=None):
        try:
            cursor = struct.unpack("<HHHHi", self._read(player_address+0x13C, 12))
            matching = (cursor[0], cursor[1], cursor[2], cursor[4]) == (action, block, pose, action_frame)
            pose_frame = snapshot_pose_frame if snapshot_pose_frame is not None else cursor[3] if matching else None
            if snapshot_pose_frame is not None:
                # 游标直接使用 DLL 同帧快照；静态动画表按该快照的 action/block 查找，
                # 不把“进程已经进入下一帧/下一招式”误当作当前快照缺少取消窗口。
                if not self.identity or self.identity[0] != player_address or not 0 <= block < 64:
                    return (), None, None, None
                pointer = self.action_sequences.get(action, 0)
                seen = set()
                for _ in range(block):
                    if not pointer or pointer in seen:
                        return (), None, None, None
                    seen.add(pointer)
                    pointer = struct.unpack("<I", self._read(pointer+28, 4))[0]
            else:
                pointer = struct.unpack("<I", self._read(player_address + 0x15C, 4))[0]
            key = player_address, pointer, action, block
            rows = self.sequence_cache.get(key)
            if rows is None:
                rows = []
                seen = set()
                for index in range(16):
                    if pointer in seen:
                        break
                    seen.add(pointer)
                    _, first, last, end, move, lock, loop, previous, following = struct.unpack(
                        "<IIIIhhB3xII", self._read(pointer, 32))
                    if not first < last <= end or (last-first) % 0xA8 or (last-first)//0xA8 > 2048:
                        return (), None, None, None
                    raw = self._read(first, last-first)
                    poses = tuple((struct.unpack_from("<h", raw, offset+8)[0],
                                   struct.unpack_from("<I", raw, offset+0x4C)[0])
                                  for offset in range(0, len(raw), 0xA8))
                    # 0 帧姿势是合法原表值；推演模块会按原生 advanceFrame 换算实际占用帧。
                    if any(duration < 0 for duration, _ in poses) or sum(d for d, _ in poses) <= 0:
                        return (), None, None, None
                    rows.append((block+index, move, lock, bool(loop), poses))
                    # 原生链尾可回到首段；不能把首段伪装成 block+index 的新恢复段。
                    if not following or following == pointer or following == self.action_sequences.get(action):
                        break
                    pointer = following
                rows = tuple(rows)
                if len(self.sequence_cache) > 512:
                    self.sequence_cache.clear()
                self.sequence_cache[key] = rows
            # 原生 getGroundHeight 0x4397F0：按实际横坐标采样 1280 格地面高度。
            index = max(0, min(1279, int(float(x)+.5)))
            height = struct.unpack("<f", self._read(0x8971D8+index*4, 4))[0]
            gravity = struct.unpack("<f", self._read(player_address+0x100, 4))[0]
            if struct.unpack("<HHHHi", self._read(player_address+0x13C, 12)) != cursor or not matching:
                gravity = float('nan')
                if snapshot_pose_frame is None:
                    pose_frame = None
            return rows, height if math.isfinite(height) else None, gravity if math.isfinite(gravity) else None, pose_frame
        except (OSError, struct.error, ValueError, OverflowError):
            return (), None, None, None
