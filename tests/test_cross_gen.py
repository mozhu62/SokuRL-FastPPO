"""跨代复评入口、配对和报告回归。只使用本地临时目录与合成对局。"""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import random
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import eval_cross_gen as cross
from scripts import eval_highcost_sparring as base


def game(side, *, truncated=False):
    stats = [dict(frames=10, flight_frames=9), dict(frames=10, flight_frames=9)]
    stats[side] = dict(frames=10, flight_frames=1+2*side)
    scores = (2, 1) if side == 0 else (1, 2)
    return dict(p1_wins=scores[0], p2_wins=scores[1], hp_dealt=(1000, 100),
                frames=10, truncated=truncated,
                behavior=dict(active_frames=10, no_damage_frames=0, longest_no_damage=0,
                              sides=[{},{}], special={}, combat=stats))


class CrossGen(unittest.TestCase):
    def test_real_play_swaps_players_with_identical_decks(self):
        class Agent:
            def __init__(self, net, **kw):
                self.button = net
            def __enter__(self):
                return self
            def __exit__(self, *args):
                pass
            def step_frame(self, *args, **kwargs):
                return NS(kx=0, ky=0, buttons_mask=self.button)

        class Env:
            rng = random.Random()
            def reset(self, **kw):
                resets.append(kw)
                self.obs = [NS(is_new_match=False, is_new_round=False, active_battle=False,
                               x_step={}, action_id=0, sequence=0, pose=0, face=1, fair_view=None)]*2
                return self.obs
            def step(self, *keys):
                pressed.append(tuple(k[2] for k in keys))
                return NS(p1_wins=2,p2_wins=0,match_done=True,truncated=False,voided=False,
                          events=[NS(dealt=0)]*2,obs=self.obs)

        resets, pressed = [], []
        args = cross.arguments(["--matches","2"])
        deck = cross.draw_suika_deck(random.Random(1),skill_variant_mix_prob=0.)
        with patch("suika_vnext.CppLiveAgentSession", Agent):
            result = cross.evaluate(Env(), (1,.55), (2,.55), [deck], args)
        self.assertEqual(pressed,[(1,2),(2,1)])
        self.assertEqual(result["win_rate"],.5)
        self.assertTrue(all(r["p1_deck"]==r["p2_deck"]==deck for r in resets))

    def test_multiple_opponents_and_report_before_locked_cleanup(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            src = root/"worker18"
            src.mkdir()
            (src/".vnext-worker-ready").touch()
            (src/".rl-worker.lock").write_bytes(b"0")
            path = root/"report.json"
            calls, order = [], []
            def before_exit(event):
                self.assertEqual(len(json.loads(path.read_text(encoding="utf8"))["results"]),2)
                order.append(event)
            def busy(tmp):
                self.assertEqual(tmp.parent,src)
                before_exit("cleanup")
                raise PermissionError("DLL busy")
            def fake(env, players, side, decks, seed):
                calls.append((players,side,decks,seed))
                return game(side)
            args = ["--workers-root",folder,"--candidate","main_g49","--matches","4","--seed","123",
                    "--opponent","main_g28","--opponent","main_g33","--report",str(path)]
            output, err = io.StringIO(), io.StringIO()
            with patch("torch.set_num_threads"), patch("torch.set_num_interop_threads"), \
                 patch.object(base.socket,"socket"), patch.object(base.time,"sleep"), \
                 patch.object(base.shutil,"rmtree",side_effect=busy), \
                 patch.object(cross,"load_cpu",side_effect=lambda p:p.stem), \
                 patch.object(cross,"digest",return_value="test"), \
                 patch.object(cross,"HeadlessSuikaMirrorEnv",return_value=NS(close=lambda:before_exit("close"))) as env, \
                 patch.object(cross,"play",side_effect=fake), redirect_stdout(output), redirect_stderr(err):
                self.assertEqual(cross.main(args),0)
            self.assertEqual(order,["close"]+["cleanup"]*4)
            self.assertTrue(env.call_args.kwargs["existing_worker_only"])
            self.assertIn("警告",err.getvalue())
            rows = [json.loads(line) for line in output.getvalue().splitlines()]
            self.assertEqual([r["opponent"] for r in rows],["main_g28","main_g33"])
            self.assertEqual([r[1:] for r in calls[:4]],[r[1:] for r in calls[4:]])
            rng=random.Random(123)
            for i in (0,2):
                deck=cross.draw_suika_deck(rng,skill_variant_mix_prob=0.)
                self.assertEqual(calls[i][2],(deck,deck))
                self.assertEqual(calls[i][2:],calls[i+1][2:])
            for r in rows:
                self.assertEqual((r["wins"],r["matches"],r["avg_hp_diff"]),(4,4,0.))
                self.assertEqual((r["rounds_won"],r["rounds_lost"],r["flight_rate"]),(8,4,.2))

    def test_retries_exclude_unpaired_games(self):
        args=cross.arguments(["--matches","4","--retries","1"])
        def play(env,players,side,decks,seed):
            if decks[0]==1 and side:
                if seed==args.seed+2:
                    raise EOFError()
                return game(side,truncated=True)
            return game(side)
        with patch.object(cross,"play",side_effect=play):
            row=cross.evaluate(None,"a","b",[0,1],args)
        self.assertEqual((row["matches"],row["incomplete_pairs"],row["attempts"]),(2,1,5))
        self.assertEqual((row["voided"],row["truncated"],row["flight_rate"]),(1,1,.2))
        self.assertEqual(row["active_frames"],20)

    def test_guards(self):
        for argv in (["--worker","17"],["--worker","20"],["--matches","3"],["--report",__file__]):
            with self.subTest(argv=argv),redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
                cross.arguments(argv)


if __name__=="__main__":
    unittest.main(verbosity=2)
