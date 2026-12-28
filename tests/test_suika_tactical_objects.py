"""战术对象回归。加 --reference 可用已挂载的只读协议与真实特征库跑集成检查。"""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch, Mock
import struct
import sys
from importlib.util import find_spec
import tempfile
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from suika_vnext.data import wire_ext as we, capture, shard_io
from suika_vnext.data.suika_objects import (
    OWNER, OPPONENT, RULES, SOURCE, apply_suika_rules, fill_unboxed_object_geometry, object_rules,
)
from suika_vnext.features import partition_tactical_object_pools
from suika_vnext.rl import headless_env as he
from suika_vnext.rl.mp_env import _SHM_KEY_SPECS
from suika_vnext.fast_infer import VNextFastInferLib, pack_vnext_weights
from suika_vnext.model import SuikaPolicyVNext
from suika_vnext.config import SuikaVNextConfig


def parity(net, frames, limit=1e-5):
    lib = VNextFastInferLib.get()
    buf = np.frombuffer(pack_vnext_weights(net, version=1, expected_size=lib.weights_size), dtype=np.uint8)
    state = net.init_live_state(1, device=torch.device("cpu"), dtype=torch.float32)
    handle = lib.create_state(seed=724)
    worst = 0.
    try:
        with torch.no_grad():
            for x in frames:
                core = np.empty(net.cfg.d_model, dtype=np.float32)
                y, state, _, _ = net.step_features({k:torch.from_numpy(v) for k,v in x.items()}, state,
                                                    in_place_cache=False)
                action = lib.step_and_act(buf.ctypes.data, handle, x, skip_action=False, greedy=True,
                                          charge_continue_threshold=2., compute_log_prob=True, out_core=core)
                by = torch.tensor([[action.buttons_vec[i] for i in range(6)]], dtype=torch.float32)
                lp, ent = net.evaluate_actions(
                    y, torch.tensor([action.intent]), torch.tensor([action.eff_dir]), by,
                    torch.tensor([action.trig]), torch.tensor([action.hold]), charge_continue_threshold=2.)
                err = max(np.max(np.abs(core - y.numpy()[0])).item(),
                          abs(lp.item()-action.log_prob), abs(ent.item()-action.entropy))
                if not np.isfinite(err) or err >= limit:
                    raise AssertionError(f"AVX2 discrepancy {err}")
                worst = max(worst, err)
    finally:
        lib.destroy_state(handle)
    return worst


def tokens():
    pairs = list(RULES) + [(801,4),(801,3),(815,10),(818,2),(823,1),(811,1)]
    a, s = np.array(pairs).T
    n = len(a)
    zeros = np.zeros(n, dtype=int)
    f = dict(action=a, image=zeros+187, frame=zeros+3, frame_flags=zeros, attack_flags=zeros,
             active=zeros+1, n_hurt=zeros)
    tok = np.zeros((n,56),np.float32)
    tok[:,0:2] = 1
    apply_suika_rules(zeros+9, f, s, np.zeros((n,8)),tok[:,45:48],tok[:,48:56])
    return tok


class TacticalTests(unittest.TestCase):
    def test_all_rules_and_pools(self):
        tok = tokens()
        self.assertEqual(len(RULES),14)
        for i, (key, code) in enumerate(RULES.items()):
            self.assertEqual(tok[i,45],1)
            self.assertEqual(tok[i,46], code > 0 or code == OWNER)
            self.assertEqual(tok[i,48],code in (SOURCE, OPPONENT))
            self.assertAlmostEqual(tok[i,47],max(0,code-3)/60)
            self.assertEqual(tok[i,47],tok[i,49])
            kind = {OWNER:3, SOURCE:1, OPPONENT:4}.get(code,2)
            self.assertEqual(tok[i,50+kind],1)
            self.assertEqual(tok[i,50:].sum(),1)
        for own in (False, True):
            tok[:,0] = int(not own)
            pools = partition_tactical_object_pools(torch.from_numpy(tok),torch.arange(len(tok)))
            self.assertEqual(int(pools[2].sum()),0 if own else 14)
            self.assertEqual(int(pools[5].sum()),14 if own else 0)
            self.assertEqual(set(pools[4 if own else 1][:14].tolist()),set(range(14)))

    def test_timer_and_legacy(self):
        seq = np.array([-1,-1,4,0,0,-1,-1,-1,-1])
        action = np.array([801]*5+[813,815,818,855])
        n = len(seq)
        z = np.zeros(n,dtype=int)
        f = dict(action=action, image=np.array([187]*5+[190,265,188,187]),
                 frame=np.array([12,13,20,30,30,20,20,20,5]), frame_flags=z, attack_flags=z,
                 active=z+1, n_hurt=z)
        a,t = np.zeros((n,3)),np.zeros((n,8))
        char = z+9
        char[4] = 8
        apply_suika_rules(char,f,seq,np.zeros((n,8)),a,t)
        np.testing.assert_array_equal(a[:,0],[0,1,0,1,0,0,1,1,0])
        self.assertEqual(t[3,0],1)
        self.assertEqual(t[3,1],0)
        self.assertFalse(object_rules(char,action,seq,f["image"],f["frame"],z,z,z,z,z).any())

    def test_geometry(self):
        raw = np.zeros((5,8),dtype=int)
        raw[:,5] = [1,-1,1,1,1]
        raw[-1,7] = 1
        geo = np.zeros((5,10))
        geo[-1] = np.linspace(1,8,10)
        original = geo[-1].tobytes()
        xy = np.array([[103,64,-5,0],[97,64,-5,0],[103,64,5,0],[100,60,0,0],[44,54,1,0]])
        fill_unboxed_object_geometry(geo,raw,xy,np.array([[100,0,0,0]]),[1,-1,1,1,1])
        np.testing.assert_array_equal(geo[0],geo[1])
        np.testing.assert_allclose(geo[0],[0,3,64,0,0,5,-5,0,3,5/3])
        self.assertTrue(np.isfinite(geo).all())
        self.assertEqual(geo[2,9],999)
        self.assertEqual(geo[3,9],0)
        self.assertEqual(geo[3,8],0)
        self.assertEqual(original,geo[-1].tobytes())

    def test_geometry_thresholds_and_transition(self):
        raw = np.zeros((5,8), dtype=int)
        raw[:,5] = [1,1,0,1,1]
        raw[-1,7] = 1
        geo = np.zeros((5,10))
        geo[-1] = [1,10,60,4,6,8,-2,0,2,4]
        xy = np.array([[10,90,-1,0],[.5,90,-3,0],[10,90,-4,0],
                       [10,90,-2,0],[10,90,-2,0]])
        fill_unboxed_object_geometry(geo,raw,xy,[[0,30,0,0]],[1])
        np.testing.assert_allclose(geo[:4,8],[1,1.5,0,2])
        np.testing.assert_allclose(geo[:4,9],[999,1/3,999,5])
        np.testing.assert_array_equal(geo[3,1:3],geo[4,1:3])

    def test_pool_edge_precedence(self):
        tok = torch.from_numpy(tokens()[:4])
        tok[:,12] = torch.tensor([900.,0.,0.,900.])/1280
        tok[:,13] = torch.tensor([60.,60.,10.,60.])/1000
        tok[:,16] = torch.tensor([20.,0.,0.,0.])/1280
        tok[3,11] = 1
        # 有框零边距和身体中心均为 0，再按显式 20、回退 50 排序。
        _, ids, *_ = partition_tactical_object_pools(tok,torch.arange(4))
        self.assertEqual(ids[:4].tolist(),[1,3,0,2])

    def test_protocol_tail(self):
        # 无外部数据时验证包装层长度与交接契约，真实协议另由 reference 用例覆盖。
        @dataclass(frozen=True)
        class Ext:
            time:int
            flags:int

        def decode(seq, b):
            if len(b) != 16+3*48:
                raise ValueError("body")
            return Ext(12,b[7])
        w = NS(EXT_HEAD=struct.Struct("<I4B4H"), EXT_MIN=16, EXT_MAX=1024, EXT_OBJ_CAP=256,
               EXT_TRUNCATED=8, EXT_NET=2, EXT_CONFIRMED=4, FRAME_SIZE=4, CAP=128,
               OBJECT=struct.Struct("B"), CONFIRMED_HEAD=struct.Struct("<II"),
               decode_ext=decode, decode=lambda seq,b: b, ConfirmedFrame=lambda n,f,e:e)
        self.assertEqual(we.EXT_OBJ_SEQ,0x10)
        h = w.EXT_HEAD.pack(12,0,0,0,0x10,2,1,2,1)+bytes(144)
        data = h+struct.pack("<3H",0,4,65535)
        with patch.dict(sys.modules, {"soku_ai":NS(protocol=w)}):
            ext = we.decode_ext_vnext(5,data)
            self.assertEqual(ext.object_sequences,((0,4),(-1,)))
            self.assertEqual(ext.flags,0)
            old = h[:7]+bytes(1)+h[8:]
            self.assertIsNone(getattr(we.decode_ext_vnext(5,old),"object_sequences",None))
            head = w.CONFIRMED_HEAD.pack(12,4)+bytes(4)
            self.assertEqual(we.decode_confirmed_vnext(5,head+data).object_sequences,ext.object_sequences)
            for flags in (0x08, 0x18):
                b = h[:7]+bytes([flags])+h[8:]
                if flags & 0x10:
                    b += data[len(h):]
                for item in (we.decode_ext_vnext(5,b), we.decode_confirmed_vnext(5,head+b)):
                    self.assertEqual(item.flags,0x08)
                    self.assertEqual(getattr(item,"object_sequences",None),
                                     ext.object_sequences if flags == 0x18 else None)
            with self.assertRaises(ValueError):
                we.decode_confirmed_vnext(5,head+h)
            with self.assertRaises(ValueError):
                we.decode_ext_vnext(5,data[:-1])

    def test_yidhar(self):
        for enabled in (True,False):
            pred = Mock(hold_durations=(1,2,3,4), air_frame_control=enabled, return_value=((0,0,0,0),None))
            macro = Mock()
            macro.tick.return_value = (0,0,0)
            env = NS(Macro=Mock(return_value=macro),air_combo_lock=Mock(return_value=True))
            mod = NS(make_predictor_v13=Mock(return_value=pred))
            with patch.dict(sys.modules,{"soku_ai":NS(),"soku_ai.env":env,"soku_ai.predict_v13":mod}), \
                 patch.object(he,"ensure_soku_ref_path"), patch.object(torch,"load",return_value={"config":{"hold_durations":(1,2,3,6)}}):
                player = he.YidharV13SuikaRival(__file__)
                self.assertEqual(env.Macro.call_args.kwargs["hold_durations"],(1,2,3,4))
                player.step_obs(NS(is_new_match=True,is_new_round=False,fair_view=1,k_delay=0,
                                  raw_frame=1,side=0,raw_ext=None,lag=0,lag_ready=True,face=1))
                self.assertEqual(macro.set_frame_control.called,enabled)

    def test_avx2(self):
        if not VNextFastInferLib.is_available():
            self.skipTest("需先运行 suika_vnext/cpp/build_infer.bat 编译 VNextFastInfer.dll")
        torch.manual_seed(983)
        net = SuikaPolicyVNext(SuikaVNextConfig()).eval()
        x = {k:np.zeros(shape,dtype=dtype) for k,shape,dtype in _SHM_KEY_SPECS}
        x["obj_e"][0,:14] = tokens()[:14]
        x["obj_e_mask"][0,:14] = True
        self.assertLess(parity(net,[x]*4),1e-5)

    def test_prune_without_storage(self):
        self._prune_fixture()

    def test_prune_and_old_shard(self):
        if find_spec("pyarrow") is None:
            self.skipTest("需要安装 pyarrow")
        self._prune_fixture(roundtrip=True)

    def _prune_fixture(self, roundtrip=False):
        # 仅替换第三方空规则表，保留生产裁剪、CSR、分片写入与加载。
        with patch.dict(sys.modules,{
            "soku_ai": NS(), "soku_ai.game_knowledge": NS(knowledge=lambda:NS(objects=lambda *args:np.zeros((2,4)))),
            "soku_ai.object_triggers": NS(trigger_rules=lambda:NS(phase_ids=lambda raw:np.zeros(len(raw)))),
            "soku_ai.wire_cache": NS(gather_csr_indices=lambda *a:(None,[])),
        }), patch.object(shard_io,"ensure_soku_ref_path"):
            class Blank:
                def __getattr__(self,k):
                    return 0
            pl = Blank()
            pl.cards = [65535]*5
            pl.character = 9
            ep = Blank()
            ep.card_cost,ep.skills,ep.keys = [0]*5,bytes(16),[0]*8
            o = Blank()
            o.hurt = o.attack = o.attack_rot_box = ()
            o.action,o.image,o.frame,o.active = 801,187,1,1
            f = NS(seq=1,players=[pl,pl],objects=[],weather=0,displayed_weather=0,weather_counter=0,
                   scene_id=5,sub_mode=2,match_state=2,current_round=0,p1_wins=0,p2_wins=0)
            ext = NS(players=[ep,ep], flags=0, objects=[[o,o],[]],object_sequences=((0,4),()))
            block = capture.frames_exts_to_memory_block([f],[ext])
            trimmed,_ = shard_io.prune_vfx_objects_in_block(block)
            self.assertEqual(trimmed.x.o_sequence.tolist(),[0])
            self.assertEqual(trimmed.x.obj_count.tolist(),[[1,0]])
            if not roundtrip:
                return
            with tempfile.TemporaryDirectory() as td:
                fpath=Path(td)/"a.zst"
                for expected in (0,-1):
                    if expected<0:
                        del trimmed.x.o_sequence
                    shard_io.save_vnext_shard_zst(fpath,trimmed,{})
                    recovered,_ = shard_io.load_vnext_shard_zst(fpath)
                    self.assertEqual(recovered.x.o_sequence.tolist(),[expected])


def reference_checks():
    """在具备只读参考库的隔离环境执行真实双路径、延迟和 DLL 比对。"""
    from soku_ai import protocol as w
    from suika_vnext.data.dataset import assemble_vnext
    from suika_vnext.data.live_features import LiveFeatureBuilderVNext
    from io import BytesIO
    frames,exts = [],[]
    stream=bytearray()
    for i in range(1,17):
        f=w.Frame(i,0,(w.Fighter(x=500,character=9),w.Fighter(x=900,face=-1,character=9)),
                  scene_id=5,sub_mode=2,match_state=2)
        obj=w.ExtObject(id=1,action=801,image=187,x=540+i,y=98,vx=5,frame=i,active=1,direction=1)
        other=replace(obj,id=4,action=813,image=191,x=727,direction=-1)
        # inactive 位于队首。母弹与尾迹逐帧换位，使误取最新序列的错误立即可见。
        objects=((replace(obj,active=0),obj,replace(obj,id=2,x=594)),(other,))
        flags=we.EXT_OBJ_SEQ | (i%2) | (0x08 if i==2 else 0)
        new = i != 1
        ext=w.Ext(i,time=i,objects=objects,object_totals=(3,1),flags=flags if new else 0x08)
        b=w.encode_ext(ext)[16:]
        if new:
            b+=struct.pack("<4h",4,0 if i%2 else 4,4 if i%2 else 0,1)
        ext=we.decode_ext_vnext(i,b)
        stream+=w.encode(f)+w.packet(6,i,b)
        frames.append(f)
        exts.append(ext)
    block=capture.frames_exts_to_memory_block(frames,exts)
    fast=capture.unpack_raw_wire_stream_to_block(stream,len(stream))
    for key in ("o_sequence","o_action","o_image","o_frame","obj_count","flags"):
        np.testing.assert_array_equal(getattr(block.x,key),getattr(fast.x,key))
    assert fast.x.o_sequence[:4].tolist()==[-1]*4
    assert fast.x.flags[:2].tolist()==[0x08,0x08]
    assert fast.x.o_sequence[4:8].tolist()==[4,4,0,1]
    broken=stream[:-1]
    with np.testing.assert_raises(ValueError):
        capture.unpack_raw_wire_stream_to_block(broken,len(broken))
    slim,_=shard_io.prune_vfx_objects_in_block(fast)
    with tempfile.TemporaryDirectory() as td:
        path=Path(td)/"paired.zst"
        shard_io.save_vnext_shard_zst(path,slim,{})
        slim,_=shard_io.load_vnext_shard_zst(path)
    all_pairs={}
    for side in (0,1):
        for lag in (0,2):
            lb=LiveFeatureBuilderVNext(max_lag=24)
            g=np.arange(len(frames))
            batch=assemble_vnext(slim,g,np.full_like(g,side),np.maximum(0,g-lag),g>=lag,g*0)
            for i,(f,e) in enumerate(zip(frames,exts)):
                lb.push(f,e)
                if i<lag:continue
                live=lb.features(side,lag=lag)
                for k,v in live.items():
                    np.testing.assert_allclose(v[0],batch[k][i],rtol=0,atol=1e-6,err_msg=f"{i} {side} {lag} {k}")
                if side==1 and i>=lag+1:
                    assert live["obj_e_mask"].sum()==1 and live["obj_b_mask"].sum()==1
            all_pairs[side,lag] = len(frames)-lag
    print("PASS live/dataset",all_pairs)
    f=frames[-1]
    ext=w.Ext(f.seq,time=f.seq,flags=8,objects=objects,object_totals=(3,1))
    old=w.encode_confirmed(f.seq,w.ConfirmedFrame(f.seq,f,ext))[16:]
    assert we.decode_confirmed_vnext(f.seq,old).truncated
    def snapshot(flags):
        return w.encode_confirmed(f.seq,w.ConfirmedFrame(f.seq,f,replace(ext,flags=flags)))[16:] + struct.pack("<4h",4,0,4,1)
    body=snapshot(0x10)
    snap=we.decode_confirmed_vnext(f.seq,body)
    assert not snap.truncated and snap.ext.object_sequences==((4,0,4),(1,))
    both=we.decode_confirmed_vnext(f.seq,snapshot(0x18))
    assert both.truncated and both.ext.object_sequences==snap.ext.object_sequences
    net=w.ExtNet(confirmed_count=1,confirmed_frame=f.seq)
    main=w.encode_ext(replace(ext,flags=we.EXT_OBJ_SEQ|w.EXT_NET|w.EXT_CONFIRMED,net=net))[16:]+struct.pack("<4h",4,0,4,1)
    data=w.encode(f)+w.packet(6,f.seq,main)+w.packet(7,f.seq,body)
    class Reader(BytesIO):
        recv=BytesIO.read
    _,ex=we.frame_ext_vnext(Reader(data))
    assert ex.object_sequences==snap.ext.object_sequences==ex.confirmed[0].ext.object_sequences
    print("PASS real protocol, legacy truncated and nested seq")


if __name__ == "__main__":
    torch.set_num_threads(2)
    if "--reference" in sys.argv:
        sys.argv.remove("--reference")
        reference_checks()
    unittest.main(verbosity=2)
