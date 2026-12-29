"""独立运行时设置 SOKU_AI_PYTHON_DIR 指向参考库的 python 目录。全程不启动游戏。"""
import collections
import contextlib
import io
from pathlib import Path
import struct
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/"tests"))
from scripts import battle_web as web, play_live as live
from suika_vnext.controller import MacroExecutorVNext, rollback_action_class
from suika_vnext.data import wire_ext as wire
from suika_vnext.data.live_features import LiveFeatureBuilderVNext
from suika_vnext.session import CppLiveAgentSession, LiveAgentSession
from test_play_live_cpp import inputs


class StateTests(unittest.TestCase):
    def test_hold(self):
        def frame(act, face=1):
            return NS(players=[NS(action=act, face=face)]*2)
        m = MacroExecutorVNext()
        m.tick(0, 2, 8, 0, 3)
        saved = m.clone_state()
        self.assertFalse(m.reconcile_silent_hold(None, frame(52), 0))
        self.assertFalse(m.reconcile_silent_hold(frame(150), frame(151), 0))
        self.assertTrue(m.reconcile_silent_hold(frame(214), frame(52), 0))
        self.assertFalse(m.q)
        m.restore_state(saved)
        self.assertTrue(m.reconcile_silent_hold(frame(150), frame(150,-1), 1))
        m.restore_state(saved)
        self.assertEqual(m.clone_state(), saved)
        self.assertNotEqual(rollback_action_class(214), rollback_action_class(213))
        self.assertEqual(len({rollback_action_class(i) for i in (0,52,97,143,150,197,214,220,300)}),9)
        m.clear()
        m.tick(1,0,0,1,3)
        self.assertTrue(m.in_locked_motion)
        saved=m.clone_state()
        self.assertFalse(m.reconcile_silent_hold(frame(214),frame(52,-1),0))
        self.assertEqual(m.clone_state(),saved)

    def test_feature_rewind(self):
        with patch("suika_vnext.data.live_features.ensure_soku_ref_path"):
            fb = LiveFeatureBuilderVNext(max_lag=3)
        for t in (6,7,8,8,9):
            fb.push(t, NS(time=t))
        fb.rewind_to(8)
        self.assertEqual(([f for f,e in fb.seg],fb.t),([6,7],1))
        self.assertIs(fb.seg_first,fb.seg[0])
        fb.push("fixed",NS(time=8))
        fb.rewind_to(6)
        self.assertEqual((fb.t,fb.seg_first,len(fb.seg)),(-1,None,0))
        fb.push("new",NS(time=6))
        self.assertEqual(fb.seg_first[0],"new")

    def check_backend(self, native):
        torch.manual_seed(71)
        torch.set_num_threads(2)
        net=live.SuikaPolicyVNext(live.SuikaVNextConfig()).eval()
        session=(CppLiveAgentSession if native else LiveAgentSession)(net,greedy=True)
        if native:
            self.addCleanup(session.close)
            # 通过已有 out_core 接口在测试中回读，不增加实战回传量。
            core=np.empty((1,net.cfg.d_model),np.float32)
            original=session._lib.step_and_act
            hooks=patch.object(session._lib,"step_and_act",
                              side_effect=lambda *a,**kw:original(*a,out_core=core,**kw))
        else:
            hooks=contextlib.nullcontext()
        def step(i):
            tick=session.step_frame(inputs(i),face=(-1)**i)
            feat=torch.from_numpy(core.copy()) if native else tick.core_feat
            return ((tick.kx,tick.ky,tick.buttons_mask,tick.decision_made,tick.intent,tick.hold_idx),
                    net.intent_logits(feat).detach().clone(),session.clone_state())
        def memory(s):
            t=s["temporal"]
            return t if native else (t.rglru_h,*t.kv_cache)
        with hooks, torch.no_grad():
            ref=[step(i) for i in range(6)]
            snap=ref[2][2]
            for _ in range(2):
                session.restore_state(snap)
                for i in range(3,6):
                    act,logits,st=step(i)
                    expect,logits0,st0=ref[i]
                    self.assertEqual(act,expect)
                    self.assertTrue(torch.equal(logits,logits0))
                    for a,b in zip(memory(st),memory(st0)):
                        np.testing.assert_array_equal(a,b)
                    for key in set(st)-{"temporal"}:
                        self.assertEqual(st[key],st0[key])
            previous=session.clone_state()
            session.restore_temporal_state(snap)
            restored=session.clone_state()
            for a,b in zip(memory(restored),memory(snap)):
                np.testing.assert_array_equal(a,b)
            for key in set(restored)-{"temporal"}:
                self.assertEqual(restored[key],previous[key])

    def test_torch(self):
        self.check_backend(False)

    @unittest.skipUnless(live.VNextFastInferLib.is_available(),"需要本地推理 DLL")
    def test_cpp(self):
        self.check_backend(True)

    def test_invalid_web_state(self):
        base="[LIVE_STATE] stage=in_match seat=P1 me_id=9 me_name=萃香 opp_id=0 opp_name=灵梦 raw_p1=9 raw_p2=0 scene=13"
        self.assertIsNone(web.parse_live_state(base)["confirmed"])
        for tail in ("confirmed=2","confirmed=1.0","confirmed=true","net_lag=3",
                     "confirmed=0 net_lag=2","confirmed=1 net_lag=-1","rb_max=256",
                     "rb_total=4294967296","rb_total=1 rb_total=2","rb_max=+2"):
            self.assertIsNone(web.parse_live_state(base+" "+tail),tail)

    def test_ring_paths_and_stalls(self):
        session=Mock()
        fb=Mock()
        clock=live._BattleClock()
        f=NS(scene_id=13,seq=8,match_state=2)
        clock.advance(f,None,1.,4,None)
        f2=NS(scene_id=13,seq=9,match_state=2)
        self.assertEqual(clock.advance(f2,f,2.,5,4),"advance")
        self.assertEqual((clock.wall_stalls,clock.pauses),(1,0))
        ring=collections.OrderedDict([(1,"a"),(3,"b"),(4,"c")])
        delay=NS(history=[])
        live._rewind_netplay(ring,session,fb,delay,2,4,0,False,None,f2,0,clock)
        session.restore_state.assert_called_once_with("b")
        self.assertEqual(list(ring),[1])
        fb.rewind_to.assert_called_once_with(2)


class Stream(io.BytesIO):
    def recv(self,n):
        return self.read(min(37,n))


class ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from suika_vnext.data.types import ensure_soku_ref_path
        try:
            ensure_soku_ref_path()
        except ImportError as exc:
            raise unittest.SkipTest(str(exc)) from exc
        from soku_ai import protocol
        cls.w=protocol

    def frame(self,seq,stamp,action=214,done=False):
        w=self.w
        return w.Frame(seq,0,(w.Fighter(x=300,character=9,action=action),w.Fighter(x=900+stamp,face=-1)),
                       scene_id=13,sub_mode=1,match_state=2,p1_wins=2 if done else 0)

    def body(self,time,flags=0,net=None,full=False):
        w=self.w
        n=256 if full else 1
        h=w.EXT_HEAD.pack(time,0,0,0,flags|0x10,n,n,n,n)
        data=h+bytes(2*w.EXT_PLAYER.size)
        obj=w.EXT_OBJECT.pack(1,0,0,0,0,1,187,0,0,801,0,0,1,5,5,0,31,1)+bytes(15*16)
        data+=obj*(2*n)
        if net:
            data+=struct.pack("<4BH2B",*net[:7])
            if flags&4:
                data+=struct.pack("<IB",*net[7:])
        return data+struct.pack("<2H",0,4)*n

    def snapshot(self,seq,time,flags=0):
        w=self.w
        fb=w.encode(self.frame(seq,time))[16:]
        return struct.pack("<II",time,len(fb))+fb+self.body(time,flags)

    def test_confirmed_and_truncated(self):
        w=self.w
        h=w.ConfirmedHistory()
        payload=self.body(25,6,(2,3,3,1,120,3,1,10,2))
        stream=Stream(w.packet(6,7,payload)+w.packet(7,7,self.snapshot(7,9,8))+
                      w.packet(7,7,self.snapshot(7,10)))
        ext=wire.read_ext_vnext(stream,7)
        self.assertEqual(ext.net,w.ExtNet(2,3,3,1,120,3,1,10,2))
        self.assertEqual(ext.object_sequences,((0,),(4,)))
        self.assertTrue(ext.confirmed[0].truncated)
        h.push(ext)
        for t in (9,10):
            self.assertEqual(h.get(t).ext.object_sequences,((0,),(4,)))
        c=object.__new__(live.SuikaVNextLiveClient)
        c.cur_ext,c.confirmed=ext,h
        v=c._netplay_confirmed_view(25,1)
        self.assertEqual((v["raw_lag"],v["lag"],v["replace"],v["opp_prev"].seq),(15,9,True,7))
        self.assertEqual((v["rb_depth"],v["rollbacks"],v["spec_frames"],v["giuroll_flags"]),(3,1,3,3))
        self.assertIsNone(c._netplay_confirmed_view(24,1,clamp_stall=False))
        self.assertIsNone(c._netplay_confirmed_view(24,11))
        self.assertEqual(stream.read(),b"")

    def test_capacity_and_errors(self):
        w=self.w
        data=self.body(25,6,(2,3,3,1,120,3,1,10,0),True)
        self.assertEqual(len(data),149565)
        with patch.object(w,"EXT_MAX",w.EXT_MIN+512*288):
            self.assertEqual(wire.max_ext_size(w),len(data))
            ext=wire.decode_ext_vnext(8,data)
            self.assertEqual((len(ext.object_sequences[1]),ext.net.stall_ticks),(256,120))
        for invalid in (data[:-1],data+b"x",self.body(5,4)):
            self.assertRaises(ValueError,wire.decode_ext_vnext,8,invalid)
        fb=w.encode(self.frame(8,25))[16:]
        self.assertRaises(ValueError,wire.decode_confirmed_vnext,8,struct.pack("<II",25,len(fb))+fb+data)
        self.assertRaises(ValueError,wire.decode_confirmed_vnext,8,b"\0"*4+self.snapshot(8,25)[4:])
        bad=w.packet(6,7,self.body(25,6,(2,3,3,1,0,3,1,10,17)))
        self.assertRaises(ValueError,wire.read_ext_vnext,Stream(bad),7)

    def test_no_confirmation_or_lost_seat(self):
        w=self.w
        h=w.ConfirmedHistory()
        live_ext=wire.decode_ext_vnext(7,self.body(25,6,(2,3,3,1,120,3,1,10,1)))
        packet=w.packet(7,7,self.snapshot(7,10,8))
        h.push(wire.with_confirmed(Stream(packet),w,live_ext))
        c=object.__new__(live.SuikaVNextLiveClient)
        c.cur_ext,c.confirmed=live_ext,h
        state=c._netplay_confirmed_view(24,10)
        self.assertIsNone(state["opp_snapshot"][1])
        self.assertIsNone(state["opp_prev"])
        c.cur_ext=wire.decode_ext_vnext(8,self.body(26,2,(3,0,0,0,0,1,1)))
        self.assertIsNone(c._netplay_confirmed_view(25,10))
        self.assertEqual(live._resolve_k(True,c.cur_ext,1,2),(3,"ext_net"))
        self.assertRaises(ValueError,wire.with_confirmed,Stream(w.packet(7,8,self.snapshot(7,10))),w,live_ext)
        self.assertRaises(ValueError,wire.with_confirmed,Stream(w.packet(7,7,self.snapshot(7,9))),w,live_ext)

    def test_tcp_sequence(self):
        w=self.w
        # 第一帧仅有 K；随后确认帧停在 10，模拟重复、回退与内部重演。
        times=[10,11,12,13,13,12,13,14,15,16,25]+list(range(26,141))
        stream=bytearray()
        for seq,t in enumerate(times,1):
            rb=seq==10
            k=1 if seq<3 else 3
            net=(k,2,3 if rb else 0,int(rb),37 if rb else 0,3,1,10,int(seq==3))
            f=self.frame(seq,t,52 if seq>=10 else 214,seq==len(times))
            stream+=w.encode(f)+w.packet(6,seq,self.body(t,6 if seq>=3 else 2,net))
            if seq==3:
                stream+=w.packet(7,seq,self.snapshot(seq,10))
        reader=Stream(stream)
        client=object.__new__(live.SuikaVNextLiveClient)
        client.mode,client.loop,client.ckpt_label="netplay",False,"fixture"
        client.w,client.confirmed,client.net_side=w,w.ConfirmedHistory(),{}
        client.k_fallback,client.configured_k=4,4
        with patch("suika_vnext.data.live_features.ensure_soku_ref_path"):
            client.live_fb=LiveFeatureBuilderVNext()
        captured=[]
        def features(side,**kw):
            captured.append(kw)
            return inputs(0)
        client.live_fb.features=features
        class Session:
            temperature=btn_temp=intent_temp=1.
            def __init__(self):
                self.total_frames=self.busy_frames=0
                self.restored=[]
                self.temporal=[]
                self.executor=MacroExecutorVNext()
                self.resets=0
            def reset_match(self):
                self.resets+=1
            def clone_state(self):
                return self.total_frames
            def restore_state(self,state):
                self.restored.append(state)
                self.total_frames=state
            def restore_temporal_state(self,state):
                self.temporal.append(state)
            def reconcile_silent_hold(self,*args):
                return self.executor.reconcile_silent_hold(*args)
            def step_frame(self,x,**kw):
                self.total_frames+=1
                self.executor.q.clear()
                self.executor.tick(0,1,8,0,3)
                return NS(kx=0,ky=0,buttons_mask=8)
            def inflight_pend_world(self,k):
                return [[[0,0,0]]*4]
        session=client.session=Session()
        sock=Mock()
        with contextlib.redirect_stdout(io.StringIO()) as log:
            client.play_match(sock,reader,1,0,client._read_frame(reader))
        self.assertEqual(reader.read(),b"")
        self.assertEqual(sock.sendall.call_count,len(times)-1)
        self.assertEqual(session.resets,1)
        self.assertEqual(session.restored,[3,2])
        self.assertEqual(session.temporal,[3])
        self.assertEqual([kw["K"] for kw in captured[:3]],[1,1,3])
        self.assertEqual(captured[10]["lag"],9)
        self.assertEqual(captured[10]["opp_snapshot"][0].players[1].x,910)
        self.assertEqual(captured[10]["opp_snapshot"][1].object_sequences,((0,),(4,)))
        self.assertEqual(client.live_fb.t,len(times)-5)
        output=log.getvalue()
        states=[web.parse_live_state(l) for l in output.splitlines() if l.startswith("[LIVE_STATE] stage=in_match")]
        self.assertTrue(all(states))
        self.assertLess(len(states),15)
        self.assertEqual((states[0]["k_source"],states[0]["k_eff"],states[0]["confirmed"]),("ext_net",1,0))
        self.assertEqual((states[-1]["confirmed"],states[-1]["rb_total"],states[-1]["rb_max"]),(1,1,3))
        self.assertGreater(states[-1]["net_lag"],9)
        self.assertIn("回滚解宏=1",output)
        self.assertIn("clamp_stall=",output)
        self.assertIn("实战 60fps",output)
        controller=web.Controller()
        proc=Mock(pid=101,stdout=io.StringIO(output.split("[LIVE_STATE] stage=connected")[0]))
        proc.poll.return_value=None
        controller.mode="netplay"
        controller.process=proc
        controller._collect(proc)
        report=controller.status()
        for k in ("confirmed","net_lag","rb_total","rb_max"):
            self.assertEqual(report[k],states[-1][k])


if __name__ == "__main__":
    unittest.main(verbosity=2)
