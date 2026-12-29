"""只在临时目录内验证联赛调度、发布资格和里程碑，不启动游戏或 GPU。"""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_suika_league as cli
from suika_vnext.rl import league
from suika_vnext.rl.evaluation import PairedResults
from suika_vnext.rl.milestones import MilestoneRegistry, sha256
from suika_vnext.rl.population import (LE, MAIN, ME, champion_gaps, clean_specialty,
                                       exploiter_role, missing_pair)
from suika_vnext.rl.ppo_trainer import RivalSpec


def evaluation(opp, n=16):
    ledger = PairedResults(n, 0)
    for i in range(n):
        ledger.finish(dict(pair=i//2, cand_side=i%2, retries=0), dict(p1_wins=2, p2_wins=0, frames=10))
    return dict(opp_id=opp, **ledger.summary())


class Foundation(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cfg = league.SuikaLeagueConfig(str(self.root), str(self.root/"bc.pt"))
        self.factory = patch.object(league, "SuikaMirrorPPOTrainer")
        self.trainer = self.factory.start().return_value
        self.addCleanup(self.factory.stop)
        self.trainer.anchor_spec = RivalSpec("bc", self.cfg.anchor_ckpt, fixed_anchor=True, role="anchor")
        self.c = self.reload()
        self.meta = self.root/"CHAMPION.json"

    def reload(self):
        return league.SuikaMirrorLeagueCoordinator(self.cfg)

    def add(self, name, generation=0, role=MAIN):
        ck = self.root/"pool"/(name+".pt")
        ck.write_bytes(name.encode())
        spec = RivalSpec(name, str(ck), role=role, generation=generation)
        self.c.pool.append(spec)
        self.c.payoff.ensure_agent(name)
        return spec

    def incumbent(self, rid):
        self.c.champion_path.write_bytes(b"incumbent")
        self.meta.write_text(json.dumps(dict(champion_id=rid)), encoding="utf8")

    def test_old_state_pool_and_resume(self):
        c = self.c
        ck = c.role_paths[ME]
        ck.write_bytes(b"training")
        old = dict(version=3, phase="exploiter", gen=53, role=ME, learner_ckpt=str(ck),
                   phase_updates=12, phase_frames=196608, total_updates=121, total_frames_seen=4000,
                   roles={ME:dict(role_step=50)}, lineage={}, registered_sparring={"old":{}})
        pool = [{"rival_id":"main_g53","ckpt_path":"main_g53.pt","generation":53}]
        matrix = league.SymmetricPayoffMatrix(["main_g53"]).to_dict()
        paths = [c.state_path, c.pool_path, c.payoff_path]
        for p, row in zip(paths, (old,pool,matrix)):
            p.write_text(json.dumps(row), encoding="utf8")
        before = [p.read_bytes() for p in paths]
        self.cfg.exploiter_schedule = "3:1"
        self.cfg.le_kl_coef, self.cfg.me_kl_coef = 0., .009
        resumed = self.reload()
        self.assertEqual([p.read_bytes() for p in paths],before)
        self.assertEqual(resumed.state["phase"],"exploiter")
        self.assertEqual(resumed.state["role"],ME)
        self.assertEqual(resumed.state["roles"],old["roles"])
        self.assertEqual(resumed.trainer.update_idx,121)
        self.assertIsNone(resumed.pool[0].deck_pool)
        self.assertIsNone(resumed.milestones.active_checkpoint())
        fresh = resumed._fresh_phase_state(53,"exploiter")
        self.assertEqual(fresh["role"],LE)
        self.assertIn("registered_sparring",fresh)
        self.assertEqual(resumed._start_role(ME,"exp_g53"),ck)
        self.assertEqual(ck.read_bytes(),b"training")
        old.update(version=2)
        old.pop("role")
        c.state_path.write_text(json.dumps(old),encoding="utf8")
        self.assertEqual(self.reload().state["role"],ME)
        old["role"]="exploiter"
        c.state_path.write_text(json.dumps(old),encoding="utf8")
        self.assertEqual(self.reload().state["role"],ME)

    def test_cli_schedule_and_kl(self):
        parser = cli.build_parser()
        old = cli.build_config(parser.parse_args([]))
        self.assertEqual((old.exploiter_schedule,old.le_specialty_min_matches),("1:1",16))
        self.assertEqual([old.kl_for_role(r) for r in (ME,LE)],[.015,.015])
        self.assertEqual([exploiter_role(i) for i in range(8)],[LE,ME]*4)
        new = cli.build_config(parser.parse_args(["--exploiter-schedule","3:1","--le-kl-coef","0",
                "--me-kl-coef",".011","--le-specialty-min-matches","20"]))
        self.assertEqual([exploiter_role(i,new.exploiter_schedule) for i in range(8)],[LE,LE,LE,ME]*2)
        self.assertEqual(new.le_specialty_min_matches,20)
        self.assertEqual([new.kl_for_role(r) for r in (LE,ME)],[0.,.011])
        self.assertRaises(ValueError,exploiter_role,5,"2:1")
        self.assertRaises(ValueError,league.SuikaLeagueConfig,"x","y",le_specialty_min_matches=3)
        self.assertRaises(ValueError,league.SuikaLeagueConfig,"x","y",me_kl_coef=float("nan"))

    def test_saved_role_selects_optimizer_kl(self):
        c = self.c
        c.cfg.le_kl_coef, c.cfg.me_kl_coef = .0, .009
        self.add("main_g51",51)
        for role, coef in ((LE,0.),(ME,.009)):
            c.state=c._fresh_phase_state(51,"exploiter")
            c.state["role"]=role
            c.trainer.reset_learner_to_checkpoint.side_effect=InterruptedError
            self.assertRaises(InterruptedError,c._run_exploiter_phase)
            self.assertEqual(c.trainer.reset_learner_to_checkpoint.call_args.kwargs["kl_coef"],coef)

    def test_priority_and_duplicate(self):
        c = self.c
        self.add("a",1)
        self.add("e",1,"exploiter")
        self.add("champ",2)
        self.add("prev",3)
        self.add("new_exp",3,"exploiter")
        new=self.add("new",4)
        self.incumbent("champ")
        self.assertEqual([r.rival_id for r in c._select_eval_prior_rivals(new)],["champ","prev","new_exp"])
        self.incumbent("prev")
        p=np.array([0.,.7,.3,0.,0.,0.,0.])
        with patch.object(league,"solve_symmetric_nash",return_value=(p,.5)):
            self.assertEqual([r.rival_id for r in c._select_eval_prior_rivals(new)],["prev","new_exp","a"])

    def test_cycle_and_first_publication(self):
        c=self.c
        for rid in ("a","b","c"):
            self.add(rid)
        for a,b in (("a","b"),("b","c"),("c","a")):
            c.payoff.record_matches(a,b,wins_a=13,losses_a=3)
            c.payoff.record_matches(a,"bc",wins_a=16,losses_a=0)
        self.assertEqual(c._update_champion()[0],"c")
        self.assertEqual(c.champion_path.read_bytes(),b"c")
        self.incumbent("a")
        self.assertEqual(c._update_champion()[0],"a")

    def test_support_order_ties_and_reverse_exclusion(self):
        matrix=league.SymmetricPayoffMatrix(["b","a","z","x","old","new"])
        p=[.3,.3,.4,0,0,0]
        def next_pair():
            return missing_pair(matrix,p,matrix.agents,tried,"new","old")
        tried=set()
        self.assertEqual(next_pair(),("new","old"))
        tried.add(("old","new"))
        self.assertEqual(next_pair(),("new","z"))
        self.assertEqual(champion_gaps(matrix,p,"new","old"),["old","z","a"])
        for leader in ("new","old"):
            for other in ("z","a","b"):
                matrix.record_matches(leader,other,wins_a=1,losses_a=1)
        self.assertEqual(set(next_pair()),{"a","z"})
        self.assertEqual(champion_gaps(matrix,p,"new","old"),["old"])

    def test_budget_failure_stop_and_restart(self):
        c=self.c
        for rid in ("new","old","x","y"):
            self.add(rid)
        self.incumbent("old")
        c.state=c._fresh_phase_state(7,"main_eval")
        c.cfg.nash_pair_budget=12
        c.stop_path.touch()
        c._complete_support()
        c.trainer.evaluate_symmetric_bo3.assert_not_called()
        c.stop_path.unlink()
        calls=[]
        def play(a,b,n_pairs):
            calls.append((a.rival_id,b.rival_id,n_pairs))
            if len(calls)==1:
                c.stop_path.touch()
                raise TimeoutError("no games")
            return evaluation(b.rival_id)
        c.trainer.evaluate_symmetric_bo3.side_effect=play
        p=np.array([0,.25,0,.5,.25])
        with patch.object(league,"solve_symmetric_nash",return_value=(p,.5)):
            with patch.object(league,"choose_main",return_value=(c.pool[1],.5)):
                c._complete_support()
                self.assertEqual(calls,[("new","old",8)])
                c.stop_path.unlink()
                resumed=self.reload()
                resumed._complete_support()
                resumed._complete_support()
        self.assertEqual(calls,[("new","old",8),("new","x",8)])
        self.assertEqual(resumed.payoff.games[1,2],0)
        self.assertEqual(resumed.payoff.games[1,3],16)
        self.assertNotIn("nash_tried",resumed._fresh_phase_state(8,"main"))

    def test_hold_until_both_support_opponents_played(self):
        c=self.c
        for name in ("old","new","x","y"):
            self.add(name)
        self.incumbent("old")
        before=self.meta.read_bytes()
        idx=c.payoff.agents.index("new")
        with patch.object(league,"solve_symmetric_nash",return_value=(np.array([0,0,.1,.6,.3]),.5)), \
             patch.object(league,"choose_main",return_value=(c.pool[2],.6)):
            for rival in ("old","x","y"):
                games=c.payoff.games.copy()
                self.assertEqual(c._update_champion()[0],"old")
                self.assertEqual(c.champion_path.read_bytes(),b"incumbent")
                self.assertEqual(self.meta.read_bytes(),before)
                np.testing.assert_array_equal(c.payoff.games,games)
                c.payoff.record_matches("new",rival,wins_a=9,losses_a=7)
            self.assertEqual(c._update_champion()[0],"new")
            self.assertEqual(c.champion_path.read_bytes(),b"new")
        self.assertEqual(c.payoff.games[idx].sum(),48)
        self.assertIn('"missing": ["old", "x", "y"]',c.log_path.read_text(encoding="utf8"))

    def test_failed_regular_panel_not_retried_from_fill(self):
        c = self.c
        self.add("old",0)
        new=self.add("main_g01",1)
        c.state=c._fresh_phase_state(1,"main_eval")
        self.incumbent("old")
        c.state["main_eval_panel"]=[{},[dict(cand_id="main_g01",opp_id="old",matches=0)],None]
        c.trainer.evaluate_symmetric_bo3.return_value=dict(wins=0,losses=0)
        with patch.object(league,"choose_main",return_value=(new,.6)):
            c._run_main_eval()
        for call in c.trainer.evaluate_symmetric_bo3.call_args_list:
            self.assertNotEqual({x.rival_id for x in call.args},{"old","main_g01"})
        self.assertEqual(c.champion_path.read_bytes(),b"incumbent")
        self.assertEqual(c.state["phase"],"exploiter")
        self.assertNotIn("main_eval_panel",c.state)

    def test_first_champion_needs_support(self):
        c=self.c
        self.add("candidate")
        self.add("other",1,"exploiter")
        c.payoff.record_matches("candidate","bc",wins_a=8,losses_a=8)
        with patch.object(league,"solve_symmetric_nash",return_value=(np.array([.1,0.,.9]),.5)):
            self.assertEqual(c._update_champion(),(None,None))
            self.assertFalse(self.meta.exists())
            c.payoff.record_matches("candidate","other",wins_a=8,losses_a=8)
            self.assertEqual(c._update_champion()[0],"candidate")

    def test_unknown_champion_and_unmeasured_first(self):
        c=self.c
        self.add("new")
        self.assertIsNone(c._update_champion()[0])
        self.assertFalse(c.champion_path.exists())
        self.incumbent("not_in_pool")
        with self.assertLogs(league.__name__,"WARNING"):
            self.assertEqual(c._update_champion(),("not_in_pool",None))
        self.assertEqual(c.champion_path.read_bytes(),b"incumbent")

    def test_specialty_threshold_and_integrity(self):
        c=self.c
        self.add("old")
        def admit(row):
            return c._admit_on_timeout(LE,dict(matches=64,scheduled=64,sym_win_rate=.25,by_rival=[row]))
        self.assertFalse(admit(evaluation("old",4)))
        self.assertTrue(admit(evaluation("old")))
        self.assertFalse(admit(evaluation("bc")))
        for field in ("truncated","voided","incomplete_pairs"):
            self.assertFalse(admit({**evaluation("old"),field:1}))
        self.assertFalse(admit({**evaluation("old"),"scheduled":18}))
        row=evaluation("old")
        row["outcomes"][0]["cand_side"]=1
        self.assertFalse(admit(row))
        row=evaluation("old")
        row["outcomes"][0]["rounds"]=[0,0]
        self.assertFalse(admit(row))
        c.cfg.le_specialty_min_matches=4
        self.assertTrue(admit(evaluation("old",4)))

    def test_le_specialty_recheck_independent(self):
        c=self.c
        c.state=c._fresh_phase_state(2,"exploiter")
        old=self.add("old")
        spec=RivalSpec("exp","candidate.pt",role="exploiter")
        row=evaluation("old",4)
        review=dict(matches=16,scheduled=16,sym_win_rate=.25,by_rival=[row])
        c.trainer.evaluate_symmetric_bo3.return_value=evaluation("old")
        c._check_specialty(spec,review)
        c._check_specialty(spec,review)
        c.trainer.evaluate_symmetric_bo3.assert_called_once_with(spec,old,n_pairs=8)
        self.assertTrue(c._admit_on_timeout(LE,review))
        self.assertEqual(review["matches"],16)
        self.assertFalse(c._admit_on_timeout(ME,review))
        self.assertEqual(c.state["role"],LE)

    def test_milestone_promotion_validation_and_rollback(self):
        c=self.c
        r=c.milestones
        self.incumbent("official")
        for i in (1,2,3):
            model=self.root/f"model{i}.pt"
            model.write_bytes(bytes([i]))
            report=self.root/"report.json"
            doc=dict(candidate_sha256=sha256(model),generation=i,accepted=True,independent=True)
            report.write_text(json.dumps(doc))
            r.register(f"m{i}",model,generation=i,report=report,expected_sha256=sha256(model))
        self.assertIsNone(r.active_checkpoint())
        self.assertRaises(FileExistsError,r.register,"m3",model,generation=3,report=report,expected_sha256=sha256(model))
        self.assertRaises(ValueError,r.register,"bad",model,generation=3,report=report,expected_sha256="0"*64)
        report.write_text(json.dumps({**doc,"accepted":False}))
        self.assertRaises(ValueError,r.register,"unverified",model,generation=3,report=report,expected_sha256=sha256(model))
        r.promote("m1")
        r.promote("m3")
        self.assertRaises(ValueError,r.promote,"m2")
        self.assertRaises(ValueError,r.rollback,"m2")
        self.assertEqual(r.rollback("m1").read_bytes(),b"\x01")
        self.assertEqual(r.active_checkpoint().read_bytes(),b"\x01")
        (r.directory/"m3"/"model.pt").write_bytes(b"changed")
        self.assertRaises(ValueError,r.promote,"m3")
        (r.directory/"m2"/"acceptance.json").write_text("{}")
        self.assertRaises(ValueError,r.promote,"m2")
        self.assertEqual(r.read()["active"],"m1")
        c._save_league_state()
        self.assertEqual(self.reload().state["milestone_registry"],"milestones/registry.json")
        self.assertEqual(c.champion_path.read_bytes(),b"incumbent")
        self.assertEqual(len(r.read()["history"]),3)

    def test_registry_without_torch(self):
        subprocess.run([sys.executable,"-B","-c",
                        "import sys;from suika_vnext.rl.milestones import MilestoneRegistry;"
                        "assert 'torch' not in sys.modules"],cwd=ROOT,check=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
