"""读取 DLL 同步录制的 Mask 证据；禁止用旧帧表补造实时取消或碰撞。"""
import json
import gzip
import hashlib
from pathlib import Path
import struct

import numpy as np

from soku_ppo.action_level.state import GameState, InputDebug


COMBAT = np.dtype([
    *((name, '<u4') for name in ('address', 'instance', 'started', 'action')),
    *((name, '<i4') for name in ('collision', 'previous_collision', 'limit', 'previous_limit')),
    *((name, '<u4') for name in ('contact', 'air_dash', 'ground_dash', 'charged')),
    *((name, '<i4') for name in ('move_lock', 'action_lock', 'loop', 'skill_cancel_count')),
    ('effective_levels', '<i4', (12,)), ('learned_levels', '<i4', (12,)),
    ('skill_cancels_used', '<u4', (4,))])
DEBUG = np.dtype([
    ('available', '<u4'), ('keys', '<i4', (8,)), ('buffered_keys', '<i4', (8,)),
    ('buffer_timer', '<i4'), ('movement', '<u4'), ('command', '<u4'),
    ('command_size', '<u4'), ('copied', '<u4'), ('command_buffer', '<u2', (32,)),
    *((name, '<i4') for name in ('untech', 'real_limit', 'kd_finished', 'be_locked', 'weather', 'airborne')),
    ('gp_short', '<i4', (5,))])
FRAME = np.dtype([('serial', '<u8'), ('fields', '<i4', (33,)), ('values', '<f4', (10,)),
                  ('skills', '<i4', (4,)), ('levels', '<i4', (4,)), ('combat', COMBAT), ('debug', DEBUG)])
assert COMBAT.itemsize == 176 and DEBUG.itemsize == 196 and FRAME.itemsize == 584


class RuntimeEvidence:
    def __init__(self, prefix, mirrored=False):
        prefix = Path(prefix)
        done = json.loads(Path(str(prefix)+'.done.json').read_text(encoding='utf-8'))
        binary = Path(str(prefix)+'.bin')
        compressed = Path(str(binary)+'.gz')
        if binary.exists():
            with binary.open('rb') as stream:
                header = stream.read(16)
            byte_count = binary.stat().st_size
        else:
            content = gzip.decompress(compressed.read_bytes())
            header, byte_count = content[:16], len(content)
        if (len(header) != 16 or struct.unpack('<8sII', header) != (b'SOKUMSK1', 1, FRAME.itemsize)
                or done.get('complete') is not True or done.get('row_bytes') != FRAME.itemsize
                or byte_count != 16+int(done['frames'])*FRAME.itemsize):
            raise ValueError('实时核验档案不完整或协议不匹配')
        self.rows = (np.memmap(binary, mode='r', dtype=FRAME, offset=16) if binary.exists()
                     else np.frombuffer(content, dtype=FRAME, offset=16))
        receipt = prefix.parent/'capture.json'
        if receipt.exists():
            expected = json.loads(receipt.read_text(encoding='utf-8')).get('evidence_sha256')
            if expected:
                if binary.exists():
                    with binary.open('rb') as stream:
                        checksum = hashlib.file_digest(stream, 'sha256').hexdigest()
                else:
                    checksum = hashlib.sha256(content).hexdigest()
                if checksum != expected:
                    raise ValueError('实时采集文件 SHA256 与完成凭据不符')
        self.mirrored = mirrored
        if mirrored:
            # 镜像分片不是另一场 REP；按数据增强的同一水平反射规则推导，单独标明证据类型。
            self.rows = self.rows.copy()
            self.rows['fields'][:, 16] *= -1
            for column in (0, 4):
                self.rows['values'][:, column] = 1280-self.rows['values'][:, column]
            self.rows['values'][:, [2, 9]] *= -1
            for group in ('keys', 'buffered_keys'):
                self.rows['debug'][group][:, 0] *= -1
            history = self.rows['debug']['command_buffer']
            history[:] = (history & 0xFFFC) | ((history & 1) << 1) | ((history & 2) >> 1)
            movement = self.rows['debug']['movement']
            movement[:] = ((movement & 0xFFFFFFF0) | ((movement & 1) << 1) | ((movement & 2) >> 1)
                           | ((movement & 4) << 1) | ((movement & 8) >> 1))
        self.locks, self.sequences = {}, {}
        for line in Path(str(prefix)+'.meta.jsonl').read_text(encoding='utf-8').splitlines():
            item = json.loads(line)
            if item['kind'] == 'locks':
                self.locks[item['key']] = tuple(tuple(row) for row in item['rows'])
            elif item['kind'] == 'sequences':
                self.sequences[item['key']] = tuple((a, b, c, loop, tuple(map(tuple, poses)))
                                                    for a, b, c, loop, poses in item['rows'])
            else:
                raise ValueError('采集中存在未解决的读取失败：'+line)
        f = self.rows['fields']
        if (not np.all(f[:, 26]) or not np.all(self.rows['debug']['available'])
                or not np.isfinite(self.rows['values']).all()
                or np.any(self.rows['debug']['copied'] > 32)
                or np.any(np.diff(self.rows['serial'].astype(np.int64)) <= 0)):
            raise ValueError('实时字段缺失、非有限值或采样顺序异常')
        for key in set(map(int, f[:, 24])):
            if key not in self.sequences:
                raise ValueError('缺少实际加载动画段')
        for key in set(map(int, f[:, 25])):
            if key not in self.locks:
                raise ValueError('缺少实际加载招式锁表')

    def align(self, raw):
        # 当前训练分片只过滤 matchState=2；先严格核对整条轨迹，不能拿相似状态拼接。
        selected = np.flatnonzero(self.rows['fields'][:, 20] == 2)
        rows = self.rows[selected]
        f, v = rows['fields'], rows['values']
        cats, continuous = raw['state_categorical'], raw['state_continuous']
        if len(rows) != len(cats):
            raise ValueError(f'重放与训练分片长度不同：{len(rows)} / {len(cats)}')
        checks = [f[:, 3] == cats[:, 0], f[:, 4] == cats[:, 1], f[:, 27] == cats[:, 2],
                  f[:, 17] == cats[:, 4], f[:, 5] == continuous[:, 6],
                  f[:, 12] == continuous[:, 5], f[:, 14] == continuous[:, 16],
                  f[:, 15] == continuous[:, 17], v[:, 0] == continuous[:, 0],
                  v[:, 1] == continuous[:, 1], v[:, 2] == continuous[:, 2],
                  v[:, 3] == continuous[:, 3], v[:, 4] == continuous[:, 7],
                  v[:, 5] == continuous[:, 8],
                  np.all(rows['skills'] == raw['self_skill_variants'], axis=1)]
        if 'spell_game_frame' in raw:
            checks.append(f[:, 0] == raw['spell_game_frame'])
        good = np.logical_and.reduce(checks)
        if not np.all(good):
            raise ValueError('原 REP 重放轨迹与训练分片不一致，首个差异行：'+str(int(np.flatnonzero(~good)[0])))
        # 按键同样核对；NPZ 的 action[t] 保存真实下一帧输入，不能错移一帧。
        valid = np.flatnonzero(raw['transition_valid'][:-1])
        if np.any(f[valid+1, 1] != f[valid, 1]) or np.any(f[valid+1, 0] != f[valid, 0]+1):
            raise ValueError('训练中的有效 transition 跨越真实回合边界或游戏帧缺口')
        actual = rows['debug']['keys'][valid+1]
        sign = np.sign(actual)
        a = raw['action_buttons'][valid]
        if not (np.array_equal(sign[:, 0], raw['action_horizontal'][valid])
                and np.array_equal(sign[:, 1], raw['action_vertical'][valid])
                and np.array_equal((actual[:, [2, 5, 3, 4]] > 0), a[:, :4].astype(bool))):
            raise ValueError('重放按键与旧训练分片的下一帧输入不一致')
        return selected

    def state(self, index, context=('', 5, 0, 0)):
        row = self.rows[index]
        f, v, c, d = row['fields'], row['values'], row['combat'], row['debug']
        ints = lambda values: tuple(map(int, values))
        keys = d['keys']
        debug = InputDebug(available=True, keys=ints(keys), buffered_keys=ints(d['buffered_keys']),
            buffer_timer=int(d['buffer_timer']), command_buffer=ints(d['command_buffer'][:int(d['copied'])]),
            command_buffer_size=int(d['command_size']), movement_combination=int(d['movement']),
            command_combination=int(d['command']), runtime_available=True, untech=int(d['untech']),
            real_limit=int(d['real_limit']), kd_finished=int(d['kd_finished']), be_locked=bool(d['be_locked']),
            effective_weather=int(d['weather']), airborne_mechanics=int(d['airborne']), gp_short=ints(d['gp_short']))
        return GameState(serial=int(row['serial']), frame=int(f[0]), round=int(f[1]),
            in_battle=f[20] == 2, scene=int(f[30]), match_state=int(f[20]), character=int(f[22]),
            action=int(f[3]), action_frame=int(f[5]), action_block=int(f[4]), pose=int(f[6]), pose_frame=int(f[7]),
            flags=int(f[8]), flags_valid=bool(f[9]), attack_flags=int(f[10]), hitstop=int(f[11]),
            combat_valid=True, attack_instance=int(c['instance']), move_lock=int(c['move_lock']),
            action_lock=int(c['action_lock']), collision=int(c['collision']), contact=bool(c['contact']),
            charged=bool(c['charged']), spirit=int(f[12]), max_spirit=int(f[13]), hp=int(f[14]),
            opponent_hp=int(f[15]), facing=int(f[16]), weather=int(f[17]), object_count=int(f[18]),
            score=int(f[19]), air_dash_count=int(c['air_dash']), skills=ints(row['skills']),
            skill_levels=ints(row['levels']), skill_cancels_used=ints(c['skill_cancels_used']), debug=debug,
            keys=ints(np.r_[np.sign(keys[:2]), keys[2:6] > 0]), x=float(v[0]), y=float(v[1]),
            speed_x=float(v[2]), speed_y=float(v[3]), opponent_x=float(v[4]), opponent_y=float(v[5]),
            opponent_speed_y=float(v[6]), ground_height=float(v[7]), gravity_y=float(v[8]),
            opponent_action=int(f[27]), opponent_flags=int(f[28]), opponent_flags_valid=bool(f[29]),
            opponent_character=int(f[23]), battle_mode=int(f[21]), combo_limit=int(f[32]),
            skill_cancel_count=int(c['skill_cancel_count']), pattern_locks=self.locks[int(f[25])],
            loaded_sequences=self.sequences[int(f[24])], control_action=context[0],
            control_direction=context[1], control_button=context[2], control_started_frame=context[3])
