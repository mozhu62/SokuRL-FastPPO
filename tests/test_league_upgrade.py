"""本地回归检查。只用合成观测、临时快照与本地模型，不拉起游戏。"""
from pathlib import Path
from types import SimpleNamespace as NS
import json
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from suika_vnext import SuikaPolicyVNext, SuikaVNextConfig, build_adamw
from suika_vnext.rl import league, mp_env
from suika_vnext.fast_infer import VNextFastInferLib
from suika_vnext.rl.evaluation import Behavior, PairedResults
from suika_vnext.rl.headless_env import MirrorStepOutcome, SideObs
from suika_vnext.rl.population import (LE, MAIN, ME, choose_main, curriculum, exploiter_role,
                                      inherited_rate, le_reset, missing_pair)
from suika_vnext.rl.ppo_loss import compute_segmented_gae
from suika_vnext.rl.ppo_trainer import PPOTrainConfig, RivalSpec, SuikaMirrorPPOTrainer
from suika_vnext.rl.rewards import CombatFrameEvent, SuikaCombatDetector, SuikaMirrorReward
from suika_vnext.training.checkpoint import save_bc_checkpoint
from scripts import blind_exam_watcher, run_suika_league


class LimitTests(unittest.TestCase):
    def test_cut_inside_and_at_tail(self):
        r = torch.tensor([[0., 1., 3., 0.]])
        v = torch.zeros_like(r)
        trunc = torch.tensor([[0, 1, 0, 1]], dtype=torch.bool)
        done = torch.tensor([[0, 1, 1, 1]], dtype=torch.bool)
        adv, _ = compute_segmented_gae(r, v, done, torch.tensor([80.]), gamma=.5, gae_lambda=.8,
                                       truncated=trunc, trunc_values=torch.tensor([[0., 2., 9., 4.]]))
        torch.testing.assert_close(adv, torch.tensor([[.8, 2., 3., 2.]]))
        with self.assertRaises(ValueError):
            compute_segmented_gae(r, v, done, torch.tensor([80.]), truncated=trunc)

    def test_hp_lead_not_win_and_ko_priority(self):
        def frame(hp):
            return NS(players=[NS(x=50, hp=8000, max_spirit=1000), NS(x=200, hp=hp, max_spirit=1000)],
                      p1_wins=1, p2_wins=0, scene_id=0, match_state=2)
        det = SuikaCombatDetector()
        ev = det.update(frame(4000), frame(3900), trunc_timeout=True)
        self.assertTrue(ev.time_up)
        self.assertEqual((ev.round_result, ev.match_result), (0, 0))
        self.assertAlmostEqual(SuikaMirrorReward()(ev), .01)
        ko = det.update(frame(3900), frame(0), trunc_timeout=True)
        self.assertEqual((ko.round_result, ko.match_result, ko.time_up), (1, 1, False))

    def test_retry_and_pair_filter(self):
        stats = PairedResults(4, 1)
        jobs = [dict(pair=i//2, cand_side=i%2, retries=0) for i in range(4)]
        good = dict(p1_wins=2, p2_wins=1, hp_dealt=(100, 9000), frames=10)
        self.assertTrue(stats.finish(jobs[0], dict(p1_wins=1, p2_wins=0, truncated=True)))
        for job in jobs[:3]:
            self.assertFalse(stats.finish(job, good))
        self.assertTrue(stats.finish(jobs[3], error="lost"))
        self.assertFalse(stats.finish(jobs[3], dict(p1_wins=1, p2_wins=1)))
        out = stats.summary()
        self.assertEqual((out["wins"], out["losses"], out["round_score"]), (1, 1, "3:3"))
        self.assertEqual((out["attempts"], out["voided"], out["incomplete_pairs"]), (6, 2, 1))
        self.assertAlmostEqual(out["trunc_rate"], 1/6, places=5)

    def test_behavior(self):
        trace = Behavior()
        obs = [NS(world_x=x, hp=40, face=1, active_battle=True) for x in [500, 1240]]
        trace.step(obs, [(0,0,1), (-1,0,0)], NS(events=[CombatFrameEvent()]*2, obs=obs))
        self.assertEqual(trace.export()["sides"][1]["corner_frames"], 1)
        self.assertEqual(trace.export()["longest_no_damage"], 1)


class PopulationTests(unittest.TestCase):
    def test_le_panel_support_main_and_resume(self):
        c = object.__new__(league.SuikaMirrorLeagueCoordinator)
        c.cfg = NS(seed=23, eval_pairs=8, recheck_pairs=8)
        c.state = {"gen": 20, "role": LE}
        c.pool = [RivalSpec("bc", "", role="anchor", fixed_anchor=True)]
        c.pool += [RivalSpec(f"m{i}", "", generation=i) for i in range(21)]
        c.payoff = league.SymmetricPayoffMatrix([r.rival_id for r in c.pool])
        p = np.zeros(len(c.pool))
        p[[0, 9, 11, 15, 18]] = [.30, .05, .20, .10, .35]
        with patch.object(league, "solve_symmetric_nash", return_value=(p, .5)) as solve:
            panel = c._league_panel(c.pool[-1], 8)
            self.assertEqual([(r.rival_id,n) for r,n in panel],
                             [("m17",2),("m10",2),("m14",2),("m20",2)])
            c.state = json.loads(json.dumps(c.state))
            p[:] = 0
            self.assertEqual(c._league_panel(c.pool[-1],8),panel)
            self.assertEqual(solve.call_count,1)
            c.state = {"gen": 22, "role": LE}
            panel = c._league_panel(c.pool[-1],7)
            self.assertEqual([n for _,n in panel],[2,2,2,1])
            self.assertEqual(len({r.rival_id for r,_ in panel}),4)
            self.assertFalse(any(r.fixed_anchor for r,_ in panel))

    def test_le_specialist_and_minimum_samples(self):
        c = object.__new__(league.SuikaMirrorLeagueCoordinator)
        c.cfg = NS(exploiter_admit_on_timeout=True, exploiter_timeout_min_wr=.35)
        c.pool = [RivalSpec("bc","",role="anchor",fixed_anchor=True), RivalSpec("old","")]
        row = dict(opp_id="old", matches=4, wins=2, losses=2)
        review = dict(matches=8, scheduled=16, sym_win_rate=.25, by_rival=[row])
        self.assertTrue(c._admit_on_timeout(LE,review))
        self.assertFalse(c._admit_on_timeout(ME,review))
        self.assertFalse(c._admit_on_timeout(LE,dict(review,matches=6)))
        row.update(opp_id="bc")
        self.assertFalse(c._admit_on_timeout(LE,review))
        row.update(opp_id="old",matches=2,wins=2,losses=0)
        self.assertFalse(c._admit_on_timeout(LE,review))
        self.assertTrue(c._admit_on_timeout(LE,dict(review,sym_win_rate=.35)))

    def test_candidate_rank(self):
        rank = league.SuikaMirrorLeagueCoordinator._candidate_rank
        best = dict(sym_win_rate=1.,wins=14,mean_hp_diff=-500)
        self.assertGreater(rank(best),rank(dict(best,sym_win_rate=15/16,wins=15)))
        self.assertGreater(rank(best),rank(dict(best,wins=12,mean_hp_diff=100)))
        self.assertGreater(rank(best),rank(dict(best,mean_hp_diff=-600)))

    def test_nash_cycle_tie_and_missing(self):
        M = league.SymmetricPayoffMatrix(["a","b","c"])
        specs = [RivalSpec(k, "", generation=i) for i,k in enumerate(M.agents)]
        for a,b in (("a","b"), ("b","c"), ("c","a")):
            M.record_matches(a,b,wins_a=13,losses_a=3)
        mat = M.win_rate_matrix()
        p,_ = league.solve_symmetric_nash(mat)
        np.testing.assert_allclose(p, np.ones(3)/3)
        self.assertEqual(choose_main(specs, M.agents, p, mat@p, "a")[0].rival_id, "a")
        self.assertEqual(choose_main(specs, M.agents, p, mat@p, None)[0].rival_id, "c")
        self.assertEqual(choose_main(specs, M.agents,[0,1,0],[.5000009,.5,.49],"a")[0].rival_id,"b")
        self.assertEqual(choose_main(specs, M.agents,[0,1,0],[.500002,.5,.49],"b")[0].rival_id,"a")
        self.assertIsNone(missing_pair(M,p,M.agents,set()))
        M.ensure_agent("d")
        pair = missing_pair(M,[.1,.2,.3,.4],M.agents,set())
        self.assertEqual(pair, ("d","c"))
        self.assertNotEqual(missing_pair(M,[.1,.2,.3,.4],M.agents,{pair}),pair)

    def test_support_budget(self):
        c = object.__new__(league.SuikaMirrorLeagueCoordinator)
        c.pool = [RivalSpec(k,"") for k in "abcd"]
        c.payoff = league.SymmetricPayoffMatrix(list("abcd"))
        c.state = {"gen": 7}
        c.cfg = NS(nash_pair_budget=2, eval_pairs=8)
        c.stop_requested = lambda: False
        logged = []
        c._append_log = logged.append
        c.trainer = NS(evaluate_symmetric_bo3=lambda *a,**k: dict(wins=8,losses=8))
        c._complete_support()
        self.assertEqual(len(logged), 2)
        self.assertEqual(np.count_nonzero(c.payoff.games), 4)

    def test_ancestry_and_reset(self):
        m = league.SymmetricPayoffMatrix(["old","target","middle","current"])
        m.record_matches("old","target",wins_a=14,losses_a=2)
        m.record_matches("current","middle",wins_a=0,losses_a=16)
        before = m.wins.copy()
        chain = {"current":"middle","middle":"old"}
        self.assertEqual(inherited_rate(m,chain,{},"current","target"), m.win_rate("old","target"))
        self.assertEqual(inherited_rate(m,chain,{},"current","current"),.5)
        self.assertEqual(inherited_rate(m,{},{},"current","target"),.5)
        self.assertEqual(inherited_rate(m,{},{"le":{"target":dict(wins=1,matches=4)}},"le","target"),.3)
        np.testing.assert_array_equal(before,m.wins)
        self.assertEqual([exploiter_role(g) for g in (10,11,12)], [LE,ME,LE])
        draws = [le_reset(2026,i*2) for i in range(4000)]
        self.assertTrue(.22 < sum(draws)/len(draws) < .28)
        self.assertEqual(draws[:50], [le_reset(2026,i*2) for i in range(50)])

    def test_hysteresis(self):
        for old, p, check, expected in [(False,.10,None,True),(True,.15,None,True),
                (False,.15,None,False),(True,.32,.07,True),(True,.20,.25,False)]:
            self.assertEqual(curriculum(old,p,check,.1,.2), expected)

    def test_cli(self):
        args = run_suika_league.build_parser().parse_args([])
        cfg = run_suika_league.build_config(args)
        self.assertEqual((cfg.gamma,cfg.gae_lambda,cfg.main_anchor_prob,cfg.num_workers),(.999,.97,.05,16))
        self.assertEqual((cfg.eval_round_frames,cfg.recheck_pairs,cfg.exploiter_timeout_min_wr),(18000,8,.35))
        parser = blind_exam_watcher.build_parser()
        self.assertEqual(parser.parse_args([]).pairs,4)
        self.assertEqual(parser.parse_args(["--pairs","8","--benchmark","b","vnext","a.pt"]).pairs,8)


class TinyEnv:
    def __init__(self, *args, **kw):
        self.n = 0

    def obs(self):
        x = {k: np.zeros(shape,dtype=dtype) for k,shape,dtype in mp_env._SHM_KEY_SPECS}
        return tuple(SideObs(i, x, None, None, None, 1, 0, 0, 0, 5000, 1000, 0, True, 0,
                             not self.n, False, True, False, world_x=1240) for i in (0,1))

    def reset(self, **kwargs):
        self.n = 0
        return self.obs()

    def step(self, *args, **kwargs):
        self.n += 1
        cut = self.n == 5
        return MirrorStepOutcome(self.obs(), (0.,0.), (CombatFrameEvent(),CombatFrameEvent()),
                                 cut, cut, 0, 0, self.n, truncated=cut)

    def close(self):
        pass

    _close_active_game = close


class LearnerTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.anchor = self.root/"bc.pt"
        net = SuikaPolicyVNext(SuikaVNextConfig())
        save_bc_checkpoint(self.anchor,net,build_adamw(net,lr=1e-4),step=1,stage=3,frames_seen=1,
                           best_val_nll=1., train_cfg={})

    def trainer(self):
        tr = SuikaMirrorPPOTrainer(PPOTrainConfig(str(self.anchor),str(self.anchor),str(self.root),
            num_workers=1, rollout_steps=16, chunk_len=8, selfplay_prob=1., device="cpu",
            use_rollout_jit=False), env_factory=TinyEnv)
        self.addCleanup(tr.close)
        return tr

    def test_timeout_features_and_post_critic(self):
        tr = self.trainer()
        acc, matches = tr._collect_batched_rollout()
        self.assertFalse(matches)
        batch = tr._assemble_gpu_chunk_batch(acc)
        self.assertIn(4,batch.trunc_indices.tolist())
        self.assertIn(20,batch.trunc_indices.tolist())
        from suika_vnext.rl.ppo_loss import ppo_update_chunks
        with patch("suika_vnext.rl.ppo_loss.compute_segmented_gae", wraps=compute_segmented_gae) as gae:
            ppo_update_chunks(tr.net,tr.anchor_net,tr.actor_opt,tr.critic_opt,batch,tr.entropy_ctrl,
                              critic_epochs=1, actor_epochs=1, is_critic_warmup=True)
            self.assertEqual(gae.call_count,2)
            for call in gae.call_args_list:
                self.assertEqual(call.kwargs["truncated"].sum().item(),len(batch.trunc_indices))
                self.assertTrue(torch.isfinite(call.kwargs["trunc_values"]).all())

    def test_cpp_timeout_pipe_and_eval(self):
        if not VNextFastInferLib.is_available():
            self.skipTest("需先运行 suika_vnext/cpp/build_infer.bat 编译 VNextFastInfer.dll")
        # 真实 Pipe、共享内存、AVX2 和状态快照。只替换游戏对象和进程启动器。
        def spawn(worker):
            worker._conn, child = worker._ctx.Pipe(duplex=True)
            worker._proc = threading.Thread(target=mp_env._worker_main,
                args=(child, worker._shm.name, worker._init_kwargs), daemon=True)
            worker._proc.start()
            self.assertTrue(worker._conn.poll(10))
            self.assertEqual(worker._conn.recv(), ("READY", None))

        with patch.object(mp_env, "HeadlessSuikaMirrorEnv", TinyEnv), \
             patch.object(mp_env.SubprocSuikaMirrorEnv, "_spawn_worker", spawn):
            tr = SuikaMirrorPPOTrainer(PPOTrainConfig(str(self.anchor),str(self.anchor),str(self.root),
                num_workers=1,rollout_steps=20,chunk_len=10,selfplay_prob=1.,device="cpu"))
            try:
                self.assertTrue(tr._use_cpp_rollout)
                acc, matches = tr._collect_batched_rollout()
                self.assertEqual(matches, [])
                batch = tr._assemble_gpu_chunk_batch(acc)
                self.assertEqual(batch.trunc_indices.tolist(), [4,9,14,19,24,29,34,39])
                self.assertFalse(batch.tail_bootstrap.any())
                self.assertEqual(tr._last_collect_timing["truncated"], 4)
                result = tr.evaluate_symmetric_bo3(tr.anchor_spec,tr.anchor_spec,n_pairs=1,max_job_retries=1)
                self.assertEqual((result["matches"], result["truncated"], result["trunc_rate"]), (0,4,1.0))
                self.assertEqual(result["behavior"]["opponent"]["corner_frames"], 20)
            finally:
                tr.close()

    def test_old_gamma_and_role_guard(self):
        tr = self.trainer()
        tr.cfg.gamma = .995
        old = tr.save_checkpoint(self.root/"old.pt",extra={"role":MAIN})
        tr.cfg.gamma = .999
        with self.assertRaises(ValueError):
            tr.reset_learner_to_checkpoint(old,expected_role=LE)
        tr.reset_learner_to_checkpoint(old,expected_role=MAIN)
        self.assertEqual(tr.warmup_remaining,3)
        before = {n:p.clone() for n,p in tr.net.named_parameters() if not n.startswith("critic.")}
        self.assertTrue(tr.step_update()["warmup_only"])
        self.assertTrue(all(torch.equal(before[n],p) for n,p in tr.net.named_parameters() if n in before))
        new = tr.save_checkpoint(self.root/"new.pt",extra={"role":MAIN})
        tr.reset_learner_to_checkpoint(new,expected_role=MAIN)
        self.assertEqual(tr.warmup_remaining,2)
        self.assertTrue(tr.critic_opt.state)

    def test_blind_replay_same_seat_and_decks(self):
        calls = []

        def play(_seat, **kw):
            calls.append(kw)
            if len(calls) == 1:
                return dict(truncated=True, p1_wins=1, p2_wins=0)
            return dict(p1_wins=2, p2_wins=0, frames=25)

        slot = NS(play_bo3=play)
        rec = blind_exam_watcher.run_symmetric_blind_exam(
            [slot], cand_id="m", cand_ckpt=self.anchor, opp_id="ref", n_pairs=1,
            skill_variant_mix_prob=1., k_delay=2, delay_range=(6, 3))
        self.assertEqual((rec["matches"],rec["wins"],rec["truncated"]),(2,1,1))
        first, retry = [c for c in calls if c["cand_side"] == 0]
        other, = [c for c in calls if c["cand_side"] == 1]
        for own, swapped in (("p1_deck","p2_deck"), ("p2_deck","p1_deck")):
            self.assertEqual(first[own], retry[own])
            self.assertEqual(first[own], other[swapped])
        self.assertTrue(all(c["max_round_frames"]==18000 and c["k_delay"]==2 for c in calls))

    def test_pytorch_eval_excludes_timeouts(self):
        tr = self.trainer()
        rec = tr.evaluate_symmetric_bo3(tr.anchor_spec,tr.anchor_spec,n_pairs=1,max_job_retries=1)
        self.assertEqual((rec["matches"],rec["attempts"],rec["truncated"]),(0,4,4))
        self.assertEqual(rec["incomplete_pairs"],1)

    def _run_generations(self, count=3, outcome=None, on_step=None, eval_pairs=1):
        # 调度集成检查使用真实检查点，固定评估结果，避免启动外部游戏。
        cfg = league.SuikaLeagueConfig(str(self.root),str(self.anchor),num_workers=1,rollout_steps=16,
                chunk_len=8, main_phase_frames=16, exploiter_max_frames=32,
                exploiter_eval_every_frames=16, generations=1, device="cpu", eval_pairs=eval_pairs,
                nash_pair_budget=0, exploiter_critic_warmup_updates=0, diagnostic_ckpt=str(self.anchor))
        calls = []
        def evaluate(cand, opp, n_pairs):
            calls.append((cand.ckpt_path,opp.rival_id,n_pairs))
            stats = PairedResults(2*n_pairs,0)
            for i in range(2*n_pairs):
                rep = outcome(cand, i) if outcome else dict(p1_wins=2,p2_wins=0)
                stats.finish(dict(pair=i//2,cand_side=i%2,retries=0), rep)
            return dict(cand_id=cand.rival_id,opp_id=opp.rival_id,**stats.summary())
        with patch("suika_vnext.rl.ppo_trainer.compile_step_features_jit",return_value=None), \
             patch("suika_vnext.rl.league.le_reset",return_value=False):
            for g in range(count):
                c = league.SuikaMirrorLeagueCoordinator(cfg,env_factory=TinyEnv)
                try:
                    c.trainer.evaluate_symmetric_bo3 = evaluate
                    def step(**kw):
                        if on_step:
                            on_step(c)
                        c.trainer.update_idx += 1
                        c.trainer.frames_seen += 16
                        return dict(matches=[],warmup_only=False)
                    c.trainer.step_update = step
                    c._print_update = lambda *args: None
                    c.run()
                    self.assertEqual(c.state["gen"],g+1)
                finally:
                    c.close()
        return c, calls

    def test_zero_win_le_keeps_training_checkpoint(self):
        def lose(cand, i):
            if cand.rival_id == "exp_g00" and i % 2 == 0:
                return dict(p1_wins=0, p2_wins=2)
            return dict(p1_wins=2, p2_wins=0)

        restored = []
        def mark(c):
            if c.state["role"] != LE:
                return
            param = next(c.trainer.net.parameters())
            if c.state["gen"] == 0:
                with torch.no_grad():
                    param.fill_(.125)
            elif c.state["phase_updates"] == 0:
                restored.append(float(param.detach().flatten()[0]))

        c, calls = self._run_generations(outcome=lose, on_step=mark, eval_pairs=8)
        self.assertTrue(any(path.endswith("exp_g00_best.pt") for path,_,_ in calls))
        self.assertNotIn("exp_g00", [r.rival_id for r in c.pool])
        self.assertNotIn("exp_g00", c.payoff.agents)
        self.assertFalse((self.root/"pool"/"exp_g00.pt").exists())
        self.assertTrue(c.role_paths[LE].is_file())
        self.assertEqual(restored, [.125])
        self.assertEqual(c.state["roles"][LE]["role_step"],4)

    def test_partial_review_saves_best_and_admits(self):
        def play(cand, i):
            if cand.rival_id != "exp_g01":
                return dict(p1_wins=2,p2_wins=0)
            if i >= 14:
                return dict(truncated=True)
            return dict(p1_wins=2*(1-i%2),p2_wins=2*(i%2))

        c, _ = self._run_generations(count=2,outcome=play,eval_pairs=8)
        summary = [json.loads(line) for line in c.log_path.read_text(encoding="utf8").splitlines()
                   if json.loads(line)["phase"] == "gen_summary"][-1]
        for key in ("best_eval","review"):
            ev = summary[key]
            self.assertEqual((ev["matches"],ev["scheduled"],ev["wins"]),(14,16,14))
        self.assertTrue(summary["graduated"] and summary["admitted"])
        self.assertEqual(c.state["roles"][ME]["role_step"],1)
        best = self.root/"generations"/"gen_01"/"exp_g01_best.pt"
        self.assertEqual(best.read_bytes(),(self.root/"pool"/"exp_g01.pt").read_bytes())
        i,j = [c.payoff.agents.index(key) for key in ("exp_g01","main_g01")]
        self.assertEqual(c.payoff.games[i,j],14)

    def test_role_files_resume_and_review(self):
        c, calls = self._run_generations()
        book = c.state["roles"]
        self.assertEqual([book[k]["role_step"] for k in (MAIN,ME,LE)],[3,2,4])
        self.assertEqual(c.state["lineage"]["exp_g02"],"exp_g00:latest")
        self.assertEqual(c.state["lineage"]["exp_g01"],"anchor_s4_bc")
        self.assertEqual(len(c.state["reset_history"]),3)
        for role in (MAIN,ME,LE):
            payload = torch.load(c.role_paths[role],map_location="cpu",weights_only=False)
            self.assertEqual(payload["extra"]["role"],role)
            for key in ("optimizer","critic_optimizer","entropy_ctrl","model"):
                self.assertIn(key,payload)
        self.assertEqual(sum(n for path,_,n in calls if path.endswith("_best.pt")),3*8)
        self.assertTrue(any(path.endswith("exp_g01_best.pt") and n==8 for path,_,n in calls))
        self.assertNotIn("defense_diagnostic", c.payoff.agents)
        self.assertTrue(any(opp=="defense_diagnostic" for _,opp,_ in calls))
        # 两次筛选同分时保留首个最佳，续训权重则取最后一步。
        latest = torch.load(c.role_paths[LE],map_location="cpu",weights_only=False)
        best = torch.load(self.root/"pool"/"exp_g02.pt",map_location="cpu",weights_only=False)
        self.assertEqual(latest["step"],best["step"]+1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
