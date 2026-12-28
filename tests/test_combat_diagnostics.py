"""战斗诊断只读回归，使用合成观测，不启动游戏。"""
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from suika_vnext.rl.combat_diagnostics import CombatDiagnostics, fighter_info, merge_rollouts
from suika_vnext.rl.evaluation import Behavior, PairedResults
from suika_vnext.rl.mp_env import _pack_side_meta, _unpack_side_obs


def pair(actions=(0, 0), cards=((), ()), y=0., spirit=100, ready=True, active=True):
    players = [NS(character=9, cards=hand, y=y) for hand in cards]
    raw = NS(players=players)
    return [NS(action_id=a, active_battle=active, hp=10000, spirit=spirit, world_x=500,
               raw_frame=raw, raw_ext=None, side=i, x_step={"card": np.array([[1., .8, float(ready)]])},
               is_new_round=False, is_new_match=False, face=1, lag=0, k_delay=0, lag_ready=True,
               defense_threat=False, fair_view=None, sequence=0, pose=0)
            for i, a in enumerate(actions)]


def result(after, a=0, b=0, done=False):
    return NS(obs=after, events=[NS(dealt=a),NS(dealt=b)], round_done=done, match_done=False,
              rewards=(.1,-.1), voided=False)


class CombatTests(unittest.TestCase):
    def test_flight_windows_and_drain(self):
        c=CombatDiagnostics()
        airborne=pair((214,0),y=501)
        for _ in range(20):
            c.step(airborne,result(airborne))
        chunk=c.drain()
        for _ in range(9):
            c.step(airborne,result(airborne))
        c.step(airborne,result(pair(spirit=0)))
        c.step(pair(),result(pair(),30,100))
        for _ in range(59):
            c.step(pair(),result(pair()))
        c.step(pair(),result(pair(),400,0))
        row=merge_rollouts([chunk,c.drain()])["learner"]
        self.assertEqual(row["flight_frames"],30)
        self.assertEqual(row["above_500_frames"],30)
        self.assertEqual(row["flight_rate"],round(30/91,6))
        self.assertEqual(row["longest_flight"],30)
        self.assertEqual(row["flight_exhaustions"],1)
        self.assertEqual(row["after_flight_frames"],60)
        self.assertEqual(row["after_flight_net_hp"],-70)
        json.dumps(row)

    def test_declaration_and_exposure(self):
        c=CombatDiagnostics()
        cards=((205,205,202,104,65535),())
        f=pair(cards=cards)
        giant=pair((605,0))
        c.step(pair(cards=cards,ready=False),result(f))
        c.step(f,result(giant))
        for _ in range(3):
            c.step(giant,result(giant,150,30))
        c.step(giant,result(pair(),0,60,True))
        a,b=c.export()
        self.assertEqual(a["held_205_frames"],2)
        self.assertEqual(a["held_202_frames"],2)
        self.assertEqual(a["ready_205_frames"],1)
        self.assertNotIn("ready_202_frames",a)
        self.assertEqual(a["cast_205"],1)
        self.assertEqual(a["giant_frames"],4)
        self.assertEqual(b["vs_giant_frames"],4)
        self.assertEqual(a["giant_net_hp"],300)
        self.assertEqual(b["vs_giant_net_hp"],-300)

    def test_no_false_cast_or_leak_between_rounds(self):
        c=CombatDiagnostics()
        f=pair((214,0),cards=((204,),()),y=500)
        c.step(f,result(pair((605,0)),done=True))
        c.step(f,result(f))
        c.step(f,result(f))
        c.step(pair(active=False),result(f))
        c.step(f,result(f))
        f[0].raw_frame.players[0].character=2
        c.step(pair((605,0),active=False),result(f))
        c.step(f,result(pair((604,0))))
        row=c.export()[0]
        self.assertNotIn("cast_205",row)
        self.assertNotIn("cast_204",row)
        self.assertNotIn("above_500_frames",row)
        self.assertEqual(row["longest_flight"],2)
        self.assertEqual(row["frames"],5)

    def test_worker_meta_legacy_and_current(self):
        f=pair(cards=((205,),()),y=555)[0]
        meta=_pack_side_meta(f,False,False)
        self.assertIsNone(meta[16])
        obs=_unpack_side_obs(meta,f.x_step)
        self.assertEqual(fighter_info(obs),(9,555,(205,)))
        self.assertEqual(fighter_info(_unpack_side_obs(meta[:19],f.x_step)),(None,None,()))
        self.assertEqual(fighter_info(_unpack_side_obs(_pack_side_meta(f,False,True),f.x_step)),
                         fighter_info(obs))

    def test_rollout_roles_and_unchanged_rewards(self):
        c=CombatDiagnostics()
        giant=pair((605,214))
        step=result(giant,100,0)
        for _ in range(3):
            c.step(giant,step,rollout=True,learner_side=1)
        row=merge_rollouts([c.drain(),()])
        self.assertEqual(row["learner"]["vs_giant_net_hp"],-300)
        self.assertEqual(row["opponent"]["giant_net_hp"],300)
        self.assertEqual(row["learner"]["flight_rate"],1.)
        self.assertEqual(step.rewards,(.1,-.1))
        c.step(giant,step,rollout=True)
        both=merge_rollouts([c.drain()])
        self.assertEqual(both["learner"]["frames"],2)
        self.assertEqual(both["learner"]["flight_rate"],.5)
        self.assertEqual(both["learner"]["vs_giant_net_hp"],-100)

    def test_evaluation_seat_swap_and_maximum(self):
        results=PairedResults(2,0)
        for seat in (0,1):
            behavior=Behavior()
            f=pair((214,605) if seat==0 else (605,214))
            for _ in range(2+seat):
                behavior.step(f,[(0,0,0)]*2,result(f))
            results.finish(dict(pair=0,cand_side=seat,retries=0),
                           dict(p1_wins=2,p2_wins=0,behavior=behavior.export()))
        report=results.summary()
        self.assertEqual(report["sym_win_rate"],.5)
        row=report["behavior"]["combat"]["candidate"]
        self.assertEqual(row["longest_flight"],3)
        self.assertEqual(row["vs_giant_frames"],5)
        self.assertEqual(row["flight_rate"],1.)


if __name__=="__main__":
    unittest.main(verbosity=2)
