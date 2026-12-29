import io
import sys
import unittest
from pathlib import Path
from contextlib import redirect_stdout, redirect_stderr
from unittest.mock import Mock, patch
from types import SimpleNamespace as NS
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/"tests"))
import test_play_live_cpp as fixtures
from scripts import play_live as live, battle_web as web


class Reaction(unittest.TestCase):
    def test_features(self):
        f = fixtures.CharacterFeatures()
        f.setUp()
        self.addCleanup(f.doCleanups)
        fb = f.builder
        refs = fixtures.live_features._get_soku_refs()
        refs["card_func"] = [(0.,)*4]*2
        refs["card_sem3"] = [(0.,)*3]*2
        refs["card_cost"] = [0,4]
        refs["card_lut"] = {(1<<16)|205:1}
        for t in range(21):
            frame=f.frame(9,1)
            opp=frame.players[1]
            opp.x=600+t
            opp.vy=3.
            opp.y=50
            opp.cards=[205]+[65535]*4
            ep=type(f.ext.players[1])(skills=bytes(16), card_cost=[4]*5,card_gauge=250,card_count=1)
            ext=NS(**vars(f.ext))
            ext.players=(f.ext.players[0],ep)
            fb.push(frame,ext)
            if not t:
                warm=fb.features(0,lag=20,strict_opp_delay=True)
                self.assertFalse(warm["opp"].any())
                self.assertFalse(warm["card_idx"][0,5:].any())
                self.assertFalse(warm["card"][0,50:100].any())
                self.assertFalse(warm["card"][0,104:].any())
        get=lambda:fb.features(0,lag=20,feature_lag=20,strict_opp_delay=True)
        legacy=fb.features(0,lag=4)
        off=fb.features(0,lag=4,strict_opp_delay=False,feature_lag=None)
        for key in legacy:
            self.assertEqual(legacy[key].tobytes(),off[key].tobytes())
        x=get()
        self.assertEqual(x["ids"][0,3],2)
        self.assertEqual(x["card_idx"][0,5],1)
        self.assertAlmostEqual(x["card"][0,51],.8)
        np.testing.assert_allclose(x["card"][0,104:],[.5,.2,.5,0])
        self.assertEqual(x["extra"][0,25],9/8)
        self.assertAlmostEqual(x["rel"][0,-2],.77)
        self.assertAlmostEqual(x["rel"][0,-1],.89)
        opp.hp=30
        opp.spirit=2
        opp.hits=15
        opp.character=17
        opp.cards=[203]*5
        ep.card_cost=[1]*5
        ep.card_count=5
        ep.card_gauge=500
        y=get()
        for key in x:
            self.assertEqual(x[key].tobytes(),y[key].tobytes(),key)
        self.assertEqual(fb.features(0,lag=20)["ids"][0,3],18)
        frame.players[0].hp=10
        self.assertFalse(np.array_equal(x["self"],get()["self"]))

    def test_api(self):
        cli=live.build_arg_parser()
        self.assertEqual(cli.parse_args([]).reaction_frames,0)
        with patch.object(web,"checked_model",return_value=("bc","BC")):
            for r in range(31):
                for mode in ("local","netplay"):
                    cmd,_=web.command_for(dict(mode=mode,reaction_frames=r))
                    self.assertEqual("--reaction-frames" in cmd, bool(r))
                    if r:
                        self.assertEqual(cli.parse_args(cmd[4:]).reaction_frames,r)
            for bad in (True,False,None,1.0,"12",-1,31):
                self.assertRaises(web.RequestError,web.command_for,dict(mode="local",reaction_frames=bad))
            for r in (0,1):
                self.assertRaises(web.RequestError,web.command_for,dict(mode="duel",reaction_frames=r))
        with redirect_stderr(io.StringIO()):
            for bad in ("-1","31","1.5"):
                self.assertRaises(SystemExit,cli.parse_args,["--reaction-frames",bad])
        line="[LIVE_STATE] stage=in_match seat=P1 me_id=9 me_name=萃香 opp_id=0 opp_name=灵梦 raw_p1=9 raw_p2=0 scene=13"
        self.assertIsNone(web.parse_live_state(line)["reaction"])
        for bad in ("-1","0","31","1.5","True"):
            self.assertIsNone(web.parse_live_state(line+" reaction="+bad))
        for r in range(1,31):
            self.assertEqual(web.parse_live_state(line+f" reaction={r}")["reaction"],r)

    def test_live(self):
        from suika_vnext.data.types import ensure_soku_ref_path
        try:
            ensure_soku_ref_path()
        except ImportError as exc:
            self.skipTest(str(exc))
        from soku_ai import protocol as w
        for R,scene,lag in ((14,5,None),(20,13,None),(14,13,3),(20,13,23),(30,13,2)):
            with self.subTest(R=R,scene=scene,lag=lag):
                self.run_match(w,R,scene,lag)

    def run_match(self,w,R,scene,lag):
        session=Mock(temperature=1.,btn_temp=1.,intent_temp=1.)
        session.step_frame.return_value=NS(kx=1,ky=0,buttons_mask=8)
        session.inflight_pend_world.return_value=[[(1,0,8)]*4]
        with patch.object(live,"ensure_soku_ref_path"),patch.object(fixtures.live_features,"ensure_soku_ref_path"):
            c=live.SuikaVNextLiveClient(session,side=0,mode="local" if scene==5 else "netplay",reaction_frames=R)
        self.assertGreaterEqual(c.confirmed.maxlen,R+48)
        self.assertGreaterEqual(c.live_fb.max_lag,R+4)
        c.live_fb.features=Mock(return_value={})
        def frame(i):
            return w.Frame(i,0,(w.Fighter(character=9,x=i),w.Fighter(x=600+i,face=-1,hp=9000-i)),
                           scene_id=scene,match_state=2,p1_wins=2 if i==36 else 0)
        def read(_):
            i=next(times)
            net=w.ExtNet(local_delay=3,confirmed_frame=max(0,i-(lag or 0)))
            snaps=(w.ConfirmedFrame(i-lag,frame(i-lag),w.Ext(i,time=i-lag)),) if lag and i>=lag else ()
            c.cur_ext=w.Ext(i,time=i,flags=6 if lag else 2,net=net,confirmed=snaps)
            c.confirmed.push(c.cur_ext)
            return frame(i)
        times=iter(range(37))
        c._read_frame=read
        sock=Mock()
        with redirect_stdout(io.StringIO()) as logs:
            c.play_match(sock,None,1,0,read(None))
        self.assertIn("reaction="+str(R),logs.getvalue())
        self.assertEqual(sock.sendall.call_count,36)
        if scene==13:
            self.assertIn("clamp_stall="+str(36-lag if lag and lag>9 else 0),logs.getvalue())
        for i,(call,step) in enumerate(zip(c.live_fb.features.call_args_list,session.step_frame.call_args_list)):
            kw=call.kwargs
            me,opp=step.kwargs["cur_view"].players
            self.assertEqual(me.x,i)
            self.assertEqual(kw["K"],0 if scene==5 else 3)
            self.assertTrue(kw["strict_opp_delay"])
            self.assertEqual(kw["feature_lag"],9)
            if i<R:
                self.assertFalse(kw["ready_override"])
                self.assertEqual((opp.face,opp.hp),(0,0))
            else:
                expected=max(lag or 0,R) if lag and i>=lag else R
                self.assertEqual(kw["lag"],expected)
                self.assertEqual((opp.x,opp.hp),(600+i-expected,9000-i+expected))
                if lag and i>=expected and i>=lag:
                    self.assertEqual(kw["opp_snapshot"][0].seq,i-expected)


if __name__=="__main__":
    unittest.main()
