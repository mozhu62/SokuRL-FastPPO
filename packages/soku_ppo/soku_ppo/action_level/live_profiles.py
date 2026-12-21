"""只读检查双方实际加载的机签，不改机签文件或游戏内选择。"""
import struct
from .patterns import PatternLockReader


PROFILE_ADDRESSES = (0x898868, 0x899054)


def _read_string(reader, address):
    # SokuLib 1.10a Profile::file/name 使用 28 字节 String，16 字节以上走堆指针。
    raw = reader._read(address, 28)
    size, capacity = struct.unpack_from("<II", raw, 20)
    if not 0 < size <= 4096 or not size <= capacity <= 65536:
        raise RuntimeError("机签字符串不完整，拒绝在未知机签下启动神 AI")
    value = (reader._read(struct.unpack_from("<I", raw, 4)[0], size)
             if capacity >= 16 else raw[4:4 + size])
    if reader._read(address, 28) != raw:
        raise RuntimeError("机签正在切换，请等待选择完成")
    return value


def require_distinct_profiles(pid, expected_files=None):
    reader = PatternLockReader(pid)
    try:
        profiles = []
        filenames = []
        for side, base in enumerate(PROFILE_ADDRESSES, 1):
            filename = _read_string(reader, base + 0x98)
            name = _read_string(reader, base + 0xB4)
            filenames.append(filename.lower())
            profiles.append(dict(player=side, file=filename.decode("gbk", errors="replace"),
                name=name.decode("gbk", errors="replace"), file_bytes=filename.hex(),
                keymap_address=base + 0xD0,
                keyboard_bindings=reader._read(base + 0x140, 52).hex()))
        if filenames[0] == filenames[1]:
            raise RuntimeError(f"双方正在使用同一机签 {profiles[0]['file']}，拒绝启动神 AI；"
                               "请将 1P 改为模型专用机签，2P 使用神 AI 机签")
        if expected_files is not None:
            if len(expected_files) != 2:
                raise ValueError("神 AI 配置必须分别指定 1P 和 2P 机签")
            for profile, expected in zip(profiles, expected_files):
                if profile["file"].casefold() != expected.casefold():
                    raise RuntimeError(f"游戏 {pid} 的 {profile['player']}P 机签为 {profile['file']}，"
                                       f"需要 {expected}；请在游戏菜单选择正确机签")
        return profiles
    except (OSError, struct.error) as error:
        raise RuntimeError("无法可靠读取双方机签，拒绝启动神 AI") from error
    finally:
        reader.close()
