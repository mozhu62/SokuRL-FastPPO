"""本地双后端一致性和开战入口回归，不启动游戏。"""
from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import socket
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import battle_hub as hub, play_live as live
from suika_vnext import CppLiveAgentSession, LiveAgentSession, SuikaPolicyVNext, SuikaVNextConfig
from suika_vnext import live_catalog as catalog
from suika_vnext.data import live_features
from suika_vnext.rl.mp_env import _SHM_KEY_SPECS


def inputs(seed):
    rng = np.random.default_rng(seed)
    x = {key:np.zeros(shape,dtype=dtype) for key,shape,dtype in _SHM_KEY_SPECS}
    for v in x.values():
        if v.dtype == np.float32:
            v[:] = rng.normal(0,.17,v.shape)
    x["ids"][:] = [[23,407,10,10]]
    x["card_idx"][:] = rng.integers(0,400,(1,10))
    x["weather_ids"][:] = [[22,22]]
    for tag in ("obj_e","obj_b"):
        n = seed % 7
        x[tag+"_mask"][0,:n] = True
        x[tag+"_act"][:] = rng.integers(0,880,(1,24))
        x[tag][0,:n,1] = x[tag][0,:n,46] = 1.
    return x


class CharacterFeatures(unittest.TestCase):
    """使用严格的本地查表替身，覆盖真实特征构建和 DLL 接口，无需挂载旧项目。"""

    def setUp(self):
        class Blank(NS):
            def __getattr__(self, name):
                return 0

        def check(chars):
            for ch in chars:
                self.assertIn(int(ch), range(20))

        def fighter_rows(rows):
            check(r[1] for r in rows)
            return np.array([[r[1]+1.] * 40 for r in rows])

        def object_rows(of, raw, chars, sample, sides, ctx, xy, pos):
            check(chars)
            self.assertEqual(len(chars), len(of["action"]))
            return tuple(np.full((len(chars),n),.25,np.float32) for n in (4,3,8))

        def object_ids(chars, actions):
            check(chars)
            return chars+1

        refs = dict(
            A=NS(_lg=np.zeros_like, _object_knowledge=object_rows, T=NS(obj_act_index=object_ids)),
            kn=NS(fighter_rows=fighter_rows), kn_n_chars=20, kn_n_actions=8,
            zero_na=[0.]*20, zero_kn_pose=[0.]*40,
            act_mat_lists=[[c+1.]*20 for c in range(20) for _ in range(8)],
            act_lut={(c<<16)|1:c+1 for c in range(20)}, card_lut={},
            card_sem3=[(0.,)*3], card_func=[(0.,)*5], card_cost=[0], card_slot_zeros=[0.]*10,
            no_card=65535, sys_key=20, x_max=1280., fighter_dim=108,
            clear_w=21, aurora_w=19, aurora_mask=False, cloudy_w=1, mv_w=10, n_weathers=21,
            eff_rows=[[0.]*18]*22, zero_eff=[0.]*18, ext_obj_v2=1,
            vert_scale=100., vert_clip=4., stand_box_h=120., vert_horizon=4.,
            FC_ACT=1, FC_DIM=11, FC_FRAME=4, FC_TS=5, FC_LV0=6, FC_VIS=0, TS_MAX=255,
            GEO=NS(fighter_box_features_one=lambda *a:[0.]*8, GEO_RAW_COLS=range(8),
                   object_geo_raw=lambda *a:[0,0,0,0,1,1,0,1],
                   object_geometry=lambda raw,*a:np.ones((len(raw),10))),
            FL=NS(attack_flag_features=lambda flags:np.zeros((len(flags),10))),
            TH=NS(live_threat=lambda raw,own:~own, contact_inputs=lambda raw:np.zeros((len(raw),10))),
        )
        for target, value in (("_get_soku_refs", lambda:refs),("ensure_soku_ref_path",lambda:None)):
            mock = patch.object(live_features,target,value)
            mock.start()
            self.addCleanup(mock.stop)
        self.builder = live_features.LiveFeatureBuilderVNext()
        ep=Blank(skills=bytes(16),card_cost=[0]*5)
        obj=Blank(active=1, action=801, image=187, x=600, y=40, frame=5)
        self.ext=NS(flags=0, players=(ep,ep), objects=((obj,),(obj,)), object_sequences=((1,),(1,)))
        self.player=lambda c:Blank(character=c,action=1,x=500,face=1,hp=9000,spirit=500,cards=[65535]*5)

    def frame(self, first, second):
        return NS(weather=21,displayed_weather=21,weather_counter=0,
                  players=(self.player(first),self.player(second)))

    def test_original_roster_bit_exact(self):
        import hashlib
        digest = hashlib.sha256()
        for c in range(20):
            self.builder.push(self.frame(c,19-c), self.ext)
            for side in (0,1):
                features = self.builder.features(side)
                for k in sorted(features):
                    digest.update(features[k].tobytes())
        # 改动前同一组 40 个双席位样本、全部 15 个输入张量的逐字节摘要。
        self.assertEqual(digest.hexdigest(), "550ae5114616a0691b755a64f21356227617fbe03932a8d7fcbbca442e19f1d3")

    def test_unknown_characters_in_cpp(self):
        if not live.VNextFastInferLib.is_available():
            self.skipTest("需先运行 suika_vnext/cpp/build_infer.bat 编译 VNextFastInfer.dll")
        net=SuikaPolicyVNext(SuikaVNextConfig()).eval()
        with CppLiveAgentSession(net,greedy=True) as session:
            for bad in (-1,20,25):
                for a,b in ((bad,9),(9,bad),(bad,bad)):
                    self.builder.push(self.frame(a,b),self.ext)
                    x=self.builder.features(0)
                    self.assertTrue(np.all((x["ids"]>=0)&(x["ids"]<=20)))
                    expected=[10 if c==9 else 0 for c in (a,b)]
                    self.assertEqual(x["ids"].tolist(),[expected*2])
                    for i,(field,pool) in enumerate((("self","obj_b"),("opp","obj_e"))):
                        self.assertEqual(int(x[pool+"_act"][0,0]),expected[i])
                        self.assertEqual(bool(x[pool+"_mask"][0,0]),True)
                        if not expected[i]:
                            self.assertFalse(x[field][0,108:168].any())
                            self.assertFalse(x[pool][0,0,41:].any())
                    session.step_frame(x)
            self.builder.push(self.frame(9,0),self.ext)
            self.builder.push(self.frame(9,25),self.ext)
            x=self.builder.features(0,lag=1)
            self.assertEqual(x["ids"].tolist(),[[10,1,10,0]])
            self.assertEqual(x["obj_e_act"][0,0],1)
            self.builder.push(self.frame(9,19),self.ext)
            x=self.builder.features(0,lag=1)
            self.assertEqual(x["ids"].tolist(),[[10,0,10,20]])
            self.assertEqual(x["obj_e_act"][0,0],0)
            self.assertEqual(self.builder.features(0,ready_override=False)["ids"][0,3],0)


class Backend(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def _compare(self, threshold, bias):
        torch.manual_seed(849)
        net = SuikaPolicyVNext(SuikaVNextConfig()).eval()
        # 固定一个直接长按头以确保触发真实打断和蓄力检测，另一轮保留完全随机权重。
        if bias:
            with torch.no_grad():
                net.h_intent.bias[0] += 10
                net.h_hold[-1].bias[3] += 10
                net.h_btn[-1].bias[1] += 10
        opts = dict(greedy=True, charge_continue_threshold=threshold)
        ref = LiveAgentSession(net,**opts)
        fields = ("kx","ky","buttons_mask","decision_made","reflex_interrupted",
                  "charge_lock_btn","intent","direction","trig","hold_idx")
        interrupts = locks = 0
        with CppLiveAgentSession(net,**opts) as cpp:
            ref.reset_match()
            cpp.reset_match()
            for rnd in range(2):
                if rnd:
                    before = cpp.rglru_norm()
                    self.assertGreater(before,0.)
                    cpp.reset_round()
                    ref.reset_round()
                    self.assertEqual(before,cpp.rglru_norm())
                    self.assertLess(abs(cpp.rglru_norm()-ref.rglru_norm()),1e-4)
                    self.assertEqual(cpp.inflight_pend_world(3),[[[0,0,0]]*4])
                for i in range(76):
                    face = 1 if (i//5+rnd)%2==0 else -1
                    me = NS(face=face,x=400,y=0,action=400,hits=0)
                    opp = NS(face=-face,x=610,y=0,action=303 if i%9==1 else 0,hits=0)
                    view = NS(players=(me,opp) if rnd==0 else (opp,me),objects=())
                    kwargs = dict(face=face,action_id=400,sequence=0,pose=1,inflight_delay=3,
                                  side=rnd,cur_view=view)
                    x = inputs(i+rnd*76)
                    a = ref.step_frame(x,**kwargs)
                    # 非连续数组、无 batch 维、异构输入均应在 DLL 边界安全转换。
                    y = x if i%2 else {k:v[0] for k,v in x.items()}
                    if not i%2:
                        y["extra"] = np.repeat(y["extra"].astype(np.float64),2)[::2]
                        y["ids"] = y["ids"].astype(np.int32)
                    b = cpp.step_frame(y,**kwargs)
                    self.assertEqual(tuple(getattr(a,k) for k in fields),tuple(getattr(b,k) for k in fields),
                                     (threshold,rnd,i))
                    self.assertEqual(ref.inflight_pend_world(3),cpp.inflight_pend_world(3))
                    self.assertLess(abs(ref.rglru_norm()-cpp.rglru_norm()),1e-4)
                    interrupts += b.reflex_interrupted
                    locks += int(b.charge_lock_btn >= 0)
            self.assertEqual(cpp.total_frames,152)
            self.assertEqual(cpp.total_frames,cpp.decision_frames+cpp.busy_frames)
            if bias:
                self.assertGreater(min(cpp.decision_frames,cpp.busy_frames,interrupts),0)
                self.assertEqual(locks>0,threshold==.55)
            cpp.reset_match()
            self.assertEqual((cpp.rglru_norm(),cpp.total_frames),(0.,0))
        cpp.close()
        self.assertRaises(RuntimeError,cpp.step_frame,x)

    def test_both_thresholds(self):
        if not live.VNextFastInferLib.is_available():
            self.skipTest("需先运行 suika_vnext/cpp/build_infer.bat 编译 VNextFastInfer.dll")
        for t in (.55,2.):
            with self.subTest(threshold=t):
                self._compare(t,True)

    def test_random_policy(self):
        if not live.VNextFastInferLib.is_available():
            self.skipTest("需先运行 suika_vnext/cpp/build_infer.bat 编译 VNextFastInfer.dll")
        self._compare(2.,False)

    def test_prewarm_lifecycle_and_input_validation(self):
        if not live.VNextFastInferLib.is_available():
            self.skipTest("需先运行 suika_vnext/cpp/build_infer.bat 编译 VNextFastInfer.dll")
        net = SuikaPolicyVNext(SuikaVNextConfig()).eval()
        args = live.build_arg_parser().parse_args([])
        session = live.make_session(net,{"algorithm":"suika_vnext_ppo"},args)
        self.assertIsInstance(session,CppLiveAgentSession)
        with session as cpp:
            live.prewarm_session(cpp,net.cfg)
            self.assertEqual(cpp.total_frames,0)
            self.assertEqual(cpp.charge_continue_threshold,2.)
            x = inputs(2)
            with patch.object(torch,"from_numpy",side_effect=AssertionError), \
                 patch.object(net,"step_features",side_effect=AssertionError):
                cpp.step_frame(x)
            self.assertRaises(ValueError,cpp.step_frame,{**x,"obj_e":x["obj_e"][:,:23]})

    def test_auto_fallback_without_dll(self):
        net = SuikaPolicyVNext(SuikaVNextConfig()).eval()
        args = live.build_arg_parser().parse_args([])
        with patch.object(live.VNextFastInferLib,"is_available",return_value=False):
            fallback=live.make_session(net,{},args)
            self.assertIsInstance(fallback,LiveAgentSession)
            self.assertEqual(fallback.device.type,"cpu")
            args.backend="cpp"
            self.assertRaises(RuntimeError,live.make_session,net,{},args)

    def test_temperature_cli(self):
        p=live.build_arg_parser()
        bc,ppo={"algorithm":"suika_vnext_bc"},{"algorithm":"suika_vnext_ppo"}
        self.assertEqual(live.resolve_temperatures(ppo,p.parse_args([])),(1.,1.,1.,1.))
        self.assertEqual(live.resolve_temperatures(bc,p.parse_args([])),(.85,1.,1.,.9))
        for flag in ("--model","--checkpoint","--ckpt"):
            a=p.parse_args([flag,"g20","--temperature",".7","--btn-temp",".8","--hold-temp",".4"])
            self.assertEqual(a.checkpoint,"g20")
            self.assertEqual(live.resolve_temperatures(bc,a),(.7,.8,1.,.4))
        self.assertRaises(ValueError,live.resolve_temperatures,bc,p.parse_args(["--intent-temp","nan"]))

    def test_netplay_local_delay_without_confirmed_history(self):
        if not live.VNextFastInferLib.is_available():
            self.skipTest("需先运行 suika_vnext/cpp/build_infer.bat 编译 VNextFastInfer.dll")
        # 模拟只上报 local_delay 的 giuroll 桥，确认延迟队列在下一帧进入特征层。
        client = object.__new__(live.SuikaVNextLiveClient)
        client.mode, client.loop = "netplay", False
        client.ckpt_label = "fixture"
        client.net_side = {}
        client.confirmed = None
        client.cur_ext = NS(net=NS(local_delay=3),time=100)
        client.w = NS(INPUT=NS(pack=lambda *a:bytes(3)),packet=lambda *a:bytes(19))
        client.live_fb = Mock()
        client.live_fb.features.return_value = inputs(8)
        frames = [NS(seq=i,scene_id=14,sub_mode=1,match_state=2,p1_wins=2 if i==3 else 0,
                     p2_wins=0,current_round=0,objects=(),players=[
                         NS(kx=0,ky=0,buttons=0,face=face,x=500,y=0,action=0,hits=0,
                            character=9,sequence=0,pose=0,hp=10000) for face in (1,-1)])
                  for i in (1,2,3)]
        client._read_frame = Mock(side_effect=frames[1:])
        delay = NS(lag=2,history=[],push=lambda f,e:f)
        modules = {"soku_ai":NS(),"soku_ai.env":NS(Delay=lambda *a,**kw:delay,
                                                   is_true_round_start=lambda *a:False)}
        net = SuikaPolicyVNext(SuikaVNextConfig()).eval()
        with torch.no_grad():
            net.h_intent.bias[0] += 10
            net.h_btn[-1].bias[1] += 10
        with CppLiveAgentSession(net,greedy=True) as cpp, patch.dict(sys.modules,modules), \
             contextlib.redirect_stdout(io.StringIO()):
            client.session = cpp
            client.play_match(Mock(),None,1,0,frames[0])
            call = client.live_fb.features.call_args
            self.assertEqual(call.args,(1,))
            self.assertEqual(call.kwargs["K"],3)
            self.assertEqual(call.kwargs["pend_world"][2], cpp.inflight_pend_world(3)[0][1])
            self.assertTrue(call.kwargs["pend_world"][2][2] & 2)
            self.assertEqual(cpp.total_frames,2)
            client.mode = "local"
            with self.assertRaises(RuntimeError):
                client.play_match(Mock(),None,1,0,frames[0])


    def test_first_frame_seat_and_raw_id_changes(self):
        client = object.__new__(live.SuikaVNextLiveClient)
        client.mode, client.loop, client.port = "netplay", False, 17023
        client.k_fallback = 2
        client.ckpt_label, client.net_side, client.confirmed = "fixture", {14:1}, None
        client.cur_ext = NS(net=NS(local_delay=0), time=100)
        client.w = NS(INPUT=NS(pack=lambda *a: bytes(3)), packet=lambda *a: bytes(19),
                      handshake=Mock(return_value=(1,1)))
        client.live_fb = Mock()
        client.live_fb.features.return_value = inputs(8)
        client.session = Mock(temperature=1., btn_temp=1., intent_temp=1.)
        client.session.step_frame.return_value = NS(kx=0, ky=0, buttons_mask=0)
        ids = [(9,0), (9,25), (9,25), (9,25), (9,25), (9,-1), (9,-1)]
        frames = [NS(seq=i, scene_id=14, sub_mode=1, match_state=2, current_round=0, objects=(),
                     p1_wins=2 if i==7 else 0, p2_wins=1 if i==7 else 0, players=[
                         NS(kx=0, ky=0, buttons=0, face=face, x=500, y=0, action=0, hits=0,
                            character=c, sequence=0, pose=0, hp=10000)
                         for face,c in zip((1,-1), chars)])
                  for i, chars in enumerate(ids,1)]
        client._read_frame = Mock(side_effect=frames)
        delay = NS(lag=2, history=[], push=lambda f,e:f)
        modules = {"soku_ai":NS(), "soku_ai.env":NS(Delay=lambda *a,**kw:delay,
                                                     is_true_round_start=lambda *a:False)}
        with patch.dict(sys.modules,modules), patch.object(live,"_SideEcho") as echo, \
             contextlib.redirect_stdout(io.StringIO()) as output:
            # 第四帧实际回读纠偏，后续不应重新按角色猜测席位。
            echo.return_value.feed.side_effect = [None,None,None,1,None,None]
            client.play_connection(Mock())
        self.assertEqual([c.args[0] for c in client.live_fb.features.call_args_list], [0,0,0,1,1,1])
        lines = [s for s in output.getvalue().splitlines() if s.startswith("[LIVE_STATE]")]
        self.assertEqual(len(lines),6)
        self.assertEqual(lines[0],"[LIVE_STATE] stage=connected port=17023")
        self.assertEqual(lines[1],"[LIVE_STATE] stage=in_match seat=P1 me_id=9 me_name=萃香 "
                                  "opp_id=0 opp_name=灵梦 raw_p1=9 raw_p2=0 scene=14 k_eff=0 k_source=ext_net")
        self.assertIn("opp_id=25 opp_name=未知 raw_p1=9 raw_p2=25",lines[2])
        self.assertIn("seat=P2 me_id=25 me_name=未知 opp_id=9",lines[3])
        self.assertIn("seat=P2 me_id=-1 me_name=未知",lines[4])
        self.assertEqual(lines[-1],"[LIVE_STATE] stage=connected last_score=P1 2:1 P2")
        self.assertEqual(output.getvalue().count("[角色 ID 变化]"),2)

    def test_connected_before_lobby_handshake_eof(self):
        client = object.__new__(live.SuikaVNextLiveClient)
        client.mode, client.loop, client.port = "netplay", True, 17023
        client.k_fallback = 2
        client._last_wait_msg = "等待游戏窗口"
        output = io.StringIO()
        connected = "[LIVE_STATE] stage=connected port=17023"

        def handshake(reader, control):
            self.assertIsNone(client._last_wait_msg)
            self.assertIn(connected, output.getvalue().splitlines())
            raise EOFError()

        client.w = NS(handshake=handshake)
        responses = [contextlib.nullcontext(Mock()), KeyboardInterrupt()]
        with patch.object(live.socket, "create_connection", side_effect=responses), \
             patch.object(live.time, "sleep"), contextlib.redirect_stdout(output):
            self.assertRaises(KeyboardInterrupt, client.run_forever)
        lines = [s for s in output.getvalue().splitlines() if s.startswith("[LIVE_STATE]")]
        self.assertEqual(lines, [connected, "[LIVE_STATE] stage=waiting_game port=17023"])

    def test_reconnect_reports_once_per_transition(self):
        client = object.__new__(live.SuikaVNextLiveClient)
        client.mode, client.loop, client.port = "netplay", True, 17023
        client.k_fallback = 2
        client._last_wait_msg = None
        client.w = NS(handshake=Mock(return_value=(1,1)))
        client._read_frame = Mock(side_effect=EOFError())
        responses = [ConnectionRefusedError(), ConnectionRefusedError(), contextlib.nullcontext(Mock()),
                     ConnectionRefusedError(), KeyboardInterrupt()]
        with patch.object(live.socket,"create_connection",side_effect=responses), \
             patch.object(live.time,"sleep"), contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertRaises(KeyboardInterrupt, client.run_forever)
        lines = [s for s in output.getvalue().splitlines() if s.startswith("[LIVE_STATE]")]
        self.assertEqual(lines, [f"[LIVE_STATE] stage={s} port=17023"
                                 for s in ("waiting_game","connected","waiting_game")])


class LiveTiming(unittest.TestCase):
    def test_real_client_config_overrides_launch_directory(self):
        client = object.__new__(live.SuikaVNextLiveClient)
        client.port,client.game_dir = 17023,Path("launcher")
        jobs = []
        with patch.object(live.threading,"Thread",side_effect=lambda **kw:NS(start=lambda:jobs.append(kw["target"]))), \
             patch.object(live,"bridge_game_dir",side_effect=[Path("old"),Path("game")]), \
             patch.object(live,"giuroll_delay",side_effect=lambda p:{"launcher":2,"old":4,"game":0}[p.name]):
            client._load_netplay_settings()
            client._load_netplay_settings()
            jobs[0]()
            self.assertEqual(client.configured_k,2)
            jobs[1]()
            self.assertEqual(client.configured_k,0)

    def test_reader_times_from_first_packet(self):
        sock=Mock()
        reader=live._InterruptibleReader(sock)
        with patch.object(live.select,"select",return_value=([sock],[],[])), \
             patch.object(live.time,"perf_counter",side_effect=[1.,2.]):
            reader.recv(16)
            reader.recv(100)
            self.assertEqual(reader.frame_start,1.)
            reader.frame_start=None
            reader.recv(16)
            self.assertEqual(reader.frame_start,2.)

    def test_k_precedence_and_local_zero(self):
        packet = NS(net=NS(local_delay=0))
        args = live.build_arg_parser().parse_args(["--netplay-k-fallback","3"])
        self.assertEqual(live._resolve_k(True,packet,3,1),(0,"ext_net"))
        self.assertEqual(live._resolve_k(True,None,args.netplay_k_fallback,1),(3,"cli"))
        self.assertEqual(live._resolve_k(True,None,None,0),(0,"ini"))
        self.assertEqual(live._resolve_k(True,None,None,None),(2,"default"))
        self.assertEqual(live._resolve_k(True,None,-5,None),(0,"cli"))
        packet.net.local_delay = 7
        self.assertEqual(live._resolve_k(True,packet,None,None),(4,"ext_net"))
        self.assertEqual(live._resolve_k(False,packet,3,2),(0,"local"))

    def test_echo_delay_needs_unique_signal(self):
        echo = live._SideEcho()
        sent = [(0,0,0)]*3
        rng = np.random.default_rng(19)
        for i in range(106):
            p = NS(kx=0,ky=0,buttons=sent[-3][2])
            seat = echo.feed(NS(players=[NS(kx=0,ky=0,buttons=0),p]))
            sent.append((0,0,int(rng.integers(1,64))))
            echo.push(sent[-1])
            if i==104:
                self.assertEqual((seat,echo.lag),(1,3))
        for i in range(110):
            echo.feed(NS(players=[p,p]))
            echo.push((0,0,0))
        self.assertIsNone(echo.lag)

    def test_clock_excludes_pause_opening_and_ko(self):
        clock = live._BattleClock()
        prev = None
        for seq,ms,now in [(1,0,0.),(2,1,3.),(3,2,5.),(4,2,5.02),(5,2,6.02),
                           (6,4,6.04),(7,2,6.06),(9,2,6.08),(10,3,6.1)]:
            f=NS(seq=seq,scene_id=13,match_state=ms)
            if clock.advance(f,prev,now,seq,prev.seq if prev else None)!="skip":
                prev=f
        self.assertAlmostEqual(clock.hz,50.)
        self.assertEqual((clock.active_frames,clock.stalls,clock.gaps),(5,1,2))
        self.assertEqual(clock.phase,"ko")

    def test_opening_hitstop_duplicate_and_new_round(self):
        client = object.__new__(live.SuikaVNextLiveClient)
        client.mode, client.loop, client.ckpt_label = "netplay",False,"test"
        client.configured_k, client.k_fallback = 1,None
        client.net_side,client.confirmed = {},None
        client.w = NS(INPUT=NS(pack=lambda *a:bytes(3)),packet=lambda *a:bytes(19))
        client.live_fb = Mock()
        client.live_fb.features.return_value = inputs(5)
        client.session = Mock(temperature=1.,btn_temp=1.,intent_temp=1.)
        client.session.step_frame.return_value = NS(kx=0,ky=0,buttons_mask=0)
        client.session.inflight_pend_world.return_value = ([(0,0,0)],None)
        client.session.rglru_norm.return_value = 3.
        trace = iter([(1,0,0,1),(2,1,0,2),(3,2,0,3),(3,2,0,3),(4,2,0,3),
                      (5,2,0,2),(8,2,0,5),(9,3,1,6),(10,1,1,7),(11,2,1,8),(12,5,2,9)])

        def read(reader):
            seq,ms,wins,stamp=next(trace)
            client.cur_ext=NS(net=None,time=stamp,players=[NS(hitstop=1,time_stop=3)]*2)
            return NS(seq=seq,scene_id=13,sub_mode=1,match_state=ms,current_round=wins,
                      p1_wins=wins,p2_wins=0,players=[NS(character=c,action=0,face=1,sequence=0,
                      pose=0,kx=0,ky=0,buttons=0,hp=10000) for c in (9,0)])

        client._read_frame = read
        delay=NS(lag=2,history=[],push=lambda f,e:f)
        env=NS(Delay=lambda *a,**k:delay,is_true_round_start=lambda p,f:
               p.match_state in (0,3) and f.match_state==1)
        with patch.dict(sys.modules,{"soku_ai":NS(),"soku_ai.env":env}), \
             contextlib.redirect_stdout(io.StringIO()) as cap:
            client.play_match(Mock(),None,1,0,read(None))
        log=cap.getvalue()
        self.assertNotIn("[下一小局 R1]",log)
        self.assertEqual(log.count("[下一小局 R2]"),1)
        self.assertIn("重复包=1，跳号=1，同时间=1，时间回退=1",log)
        self.assertIn("k_eff=1 k_source=ini",log)
        self.assertEqual(client.session.step_frame.call_count,9)
        self.assertEqual(client.live_fb.push.call_count,9)
        self.assertEqual(client.session.reset_match.call_count,1)
        self.assertEqual(client.live_fb.features.call_args.kwargs["K"],1)

    def test_gc_restored_on_disconnect(self):
        before=live.gc.isenabled()
        with self.assertRaises(EOFError),live._match_gc():
            self.assertFalse(live.gc.isenabled())
            raise EOFError()
        self.assertEqual(live.gc.isenabled(),before)


class Launch(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.game=self.root/"Client with spaces"
        self.game.mkdir()
        self.bridge=self.game/"modules"/"soku_bridge"
        self.bridge.mkdir(parents=True)
        self.dll=self.bridge/"soku_bridge.dll"
        self.ini=self.bridge/"soku_bridge.ini"
        self.mods=self.game/"SWRSToys.ini"

    def test_aliases(self):
        root=self.root
        pool=root/catalog.LEAGUE/"pool"
        pool.mkdir(parents=True)
        bc=root/catalog.BC
        bc.parent.mkdir(parents=True)
        bc.touch()
        def find(alias):
            return catalog.resolve_model(alias,root)
        for name in ("champion","bc","s4"):
            self.assertEqual(find(name),bc)
        for name in ("main_g20","main_g99","main_g100","exp_g20","exp_g300","main_g20_bad"):
            (pool/(name+".pt")).touch()
        for name in ("latest","champion"):
            self.assertEqual(find(name),pool/"main_g100.pt")
        for name in ("g20","main_g20"):
            self.assertEqual(find(name),pool/"main_g20.pt")
        for name in ("exp20","exp_g20"):
            self.assertEqual(find(name),pool/"exp_g20.pt")
        champion=pool.parent/catalog.CHAMPION
        champion.touch()
        (pool.parent/"CHAMPION.json").write_text('{"champion_id":"main_g99","nash_expected_wr":0.5}')
        self.assertEqual(find("champion"),champion)
        self.assertEqual(find("yidhar"),find("yidhar_b88"))
        self.assertEqual(find(str(bc)),bc)
        self.assertIn("main_g99 · Nash 50.0%",catalog.model_listing(root,include_yidhar=False))
        self.assertRaises(ValueError,find,"not-a-model")

    def _valid(self):
        (self.game/"th123.exe").touch()
        ref=self.root/"build/vnext_soku_bridge.dll"
        ref.parent.mkdir(exist_ok=True)
        ref.write_bytes(b"vnext")
        self.dll.write_bytes(b"vnext")
        self.ini.write_text("[bridge]\nenabled=1\nmode=agent_control\nside=1\nport=17023\next=1\next_seq=1\nallow_netplay=1\n")
        self.mods.write_text("[Module]\nMod2=modules\\soku_bridge\\soku_bridge.dll\n")

    def _check(self):
        def snapshot():
            return [(f.relative_to(self.game),f.stat().st_mtime_ns,f.read_bytes())
                    for f in sorted(self.game.rglob("*")) if f.is_file()]
        before=snapshot()
        result=catalog.check_bridge_dir(self.game,root=self.root,mode="netplay")
        self.assertEqual(before,snapshot())
        return result

    def test_bridge_read_only(self):
        absent=self._check()
        self.assertFalse(absent["dll_exists"])
        self.assertIn("SWRSToys.ini",str(absent["errors"]))
        self._valid()
        self.assertTrue(self._check()["ok"])
        self.dll.write_bytes(b"wrong")
        self.assertFalse(self._check()["sha_match"])
        self.dll.write_bytes(b"vnext")
        self.ini.write_text("[bridge]\nmode=agent_control\nenabled=1\next=1\nside=1\nport=17023\n")
        for msg in ("ext_seq=1","allow_netplay=1"):
            self.assertIn(msg,str(self._check()["errors"]))
        self.mods.write_text("[Module]\n;Mod=modules/soku_bridge/soku_bridge.dll")
        self.assertFalse(self._check()["module_enabled"])

    def test_modloader_precedence(self):
        self._valid()
        self.mods.write_text("[Module]\n")
        settings = self.game/"ModLoaderSettings.json"
        name = r".\Modules\SOKU_bridge\soku_bridge.dll"
        settings.write_text(json.dumps({"modules":{name:{"enabled":True}}}),encoding="utf-8-sig")
        self.assertTrue(self._check()["ok"])
        self._valid()
        for modules in ({name:{"enabled":False}}, {}, {name:{"enabled":"false"}}):
            settings.write_text(json.dumps({"modules":modules}),encoding="utf-8")
            result = self._check()
            self.assertFalse(result["module_enabled"])
            self.assertIn("ModLoaderSettings.json 未启用 modules/soku_bridge/soku_bridge.dll",result["errors"])
        settings.write_text("{",encoding="utf-8")
        self.assertFalse(self._check()["ok"])

    def test_giuroll_ini_and_process_owner(self):
        exe=self.game/"th123.exe"
        exe.touch()
        folder=self.game/"modules/giuroll"
        folder.mkdir()
        path=folder/"giuroll.ini"
        for content,want in [("[Netplay]\ndefault_delay=3 ; delay\n[Takeover]\ndefault_delay=0",3),
                             ("[Takeover]\ndefault_delay=0",None),
                             ("[DEFAULT]\ndefault_delay=1\n[Netplay]\n",None),
                             ("[Netplay]\ndefault_delay=99",4),
                             ("[Netplay]\ndefault_delay=-3",0),
                             ("[Netplay]\ndefault_delay=bad",None)]:
            path.write_text(content,encoding="utf-8-sig")
            self.assertEqual(catalog.giuroll_delay(self.game),want)
            self.assertEqual(path.read_text(encoding="utf-8-sig"),content)
        if os.name=="nt":
            with patch.object(catalog.subprocess,"run",return_value=NS(stdout=str(exe))) as run:
                self.assertEqual(catalog.bridge_game_dir(17023),self.game)
                self.assertEqual(run.call_args.kwargs["env"]["VNEXT_BRIDGE_PORT"],"17023")
                run.return_value.stdout = str(exe)+"\n"+str(self.root/"th123.exe")
                self.assertIsNone(catalog.bridge_game_dir(17023))
                run.side_effect = OSError()
                self.assertIsNone(catalog.bridge_game_dir(17023))

    def test_local_port(self):
        with socket.socket() as server:
            server.bind(("127.0.0.1",0))
            server.listen()
            port=server.getsockname()[1]
            self.assertTrue(live.port_listening(port))
        self.assertFalse(live.port_listening(port))

    def test_launch_and_attach(self):
        self._valid()
        for mode in ("local","netplay"):
            args=live.build_arg_parser().parse_args(["--mode",mode,"--game-dir",str(self.game),
                                                     "--side","0","--launch-game"])
            with patch.dict(os.environ,SOKU_BRIDGE_MATCH_MODE="selfplay",SOKU_BRIDGE_HEADLESS="1",
                            SOKU_BRIDGE_RL_LOCKSTEP="1",SOKU_BATCH_REP="abc"), \
                 patch.object(live,"port_listening",return_value=False) as listen, \
                 patch.object(live,"game_running",return_value=False) as running, \
                 patch.object(live.subprocess,"Popen") as launched, \
                 patch.object(live,"check_bridge_dir",return_value=self._check()):
                live.start_or_attach(args)
                call=launched.call_args
                self.assertEqual(call.args[0],[str(self.game/"th123.exe")])
                env=call.kwargs["env"]
                for key,value in dict(MODE="agent_control",SIDE="0",PORT="17023",EXT="1",EXT_SEQ="1",
                                      HEADLESS="0",RL_LOCKSTEP="0",ALLOW_NETPLAY=str(int(mode=="netplay"))).items():
                    self.assertEqual(env["SOKU_BRIDGE_"+key],value)
                self.assertNotIn("SOKU_BATCH_REP",env)
                running.assert_called_once_with(self.game)
                running.return_value=True
                live.start_or_attach(args)
                running.return_value=False
                listen.return_value=True
                live.start_or_attach(args)
                listen.return_value=False
                args.launch_game=False
                args.attach_only=True
                live.start_or_attach(args)
                launched.assert_called_once()

    def test_existing_client_path_only(self):
        with patch.object(live.subprocess, "run", return_value=NS(returncode=0)) as query:
            self.assertFalse(live.game_running(self.game))
            if os.name == "nt":
                self.assertEqual(query.call_args.kwargs["env"]["VNEXT_TARGET_EXE"],
                                 str(self.game/"th123.exe"))
                self.assertIn("ExecutablePath -eq",query.call_args.args[0][-1])
                query.return_value = NS(returncode=10)
                self.assertTrue(live.game_running(self.game))
        for f in ROOT.glob("*一键开打*bat"):
            data=f.read_bytes().lower()
            for forbidden in (b"stop-process",b"taskkill",b"tasklist"):
                self.assertNotIn(forbidden,data)

    def test_hub(self):
        def cmd(*args):
            return hub.build_command(hub.build_parser().parse_args(["--non-interactive",*args]))
        local=cmd("--mode","local","--side","0","--greedy")
        self.assertIn("--launch-game",local)
        self.assertIn("--greedy",local)
        self.assertEqual(local[local.index("--side")+1],"0")
        self.assertIn("--attach-only",cmd("--mode","netplay"))
        self.assertIn("--launch-game",cmd("--mode","netplay","--launch-game"))
        obs=cmd("--mode","duel","--p1","yidhar","--p2","exp20")
        self.assertEqual(obs[obs.index("--p1-kind")+1],"yidhar_v13")
        self.assertEqual(obs[obs.index("--p2-kind")+1],"vnext")
        with patch.object(hub.subprocess,"run") as sp,contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(hub.main(["--non-interactive","--mode","local","--dry-run"]),0)
            sp.assert_not_called()

    def test_duel_model_kinds(self):
        with patch.dict(os.environ):
            from scripts.watch_duel import arguments
            opt=arguments(["--p1","yidhar","--p2","g20","--no-swap-sides"])
            self.assertEqual((opt.p1_kind,opt.p2_kind),("yidhar_v13","vnext"))
            self.assertEqual(opt.p2.name,"main_g20.pt")
            opt=arguments(["--p1","a.pt","--p2","b.pt","--p2-kind","vnext"])
            self.assertEqual((opt.p1,opt.p2_kind),(Path("a.pt"),"vnext"))
            self.assertEqual(arguments(["--p2","main_g10.pt"]).p2_kind,"vnext")


if __name__ == "__main__":
    unittest.main(verbosity=2)
