"""单次盲测与新模型目录。用临时文件和模拟回包，不启动游戏或常驻服务。"""
from contextlib import redirect_stdout, redirect_stderr
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import battle_web as web, eval_blind_once as once, eval_highcost_sparring as base
from suika_vnext import live_catalog as catalog
from suika_vnext.rl.milestones import MilestoneRegistry, sha256


class LocalTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.trial=self.file("runs/stage3_trials/p2_b_kl003/final.pt")
        self.opponent=self.file("yidhar_b88.pt")

    def file(self, name):
        path = self.root/name
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(str(name).encode())
        return path

    def test_catalog_namespaces_and_fallback(self):
        legacy=self.file(catalog.LEAGUE/"pool/main_g49.pt")
        specialist=self.file(catalog.LEAGUE/"pool/exp_highcost_v1.pt")
        milestone=self.file("runs/milestones/m52.pt")
        newer=self.file("runs/league_suika_s3_v1/pool/main_g49.pt")
        champ=self.file("runs/league_suika_s3_v1/"+catalog.CHAMPION)
        (champ.parent/"CHAMPION.json").write_text('{"champion_id":"main_g49"}')
        self.file("runs/stage3_trials/p2_b_kl003/inputs/internal.pt")
        self.file("runs/stage3_trials/incomplete/interrupted.pt")
        self.file("runs/league_suika_s3_v1/active_learner/main_resume.pt")
        for key,path in [("latest",legacy),("g49",legacy),("champion",legacy),
                         ("stage3",self.root/catalog.BC),("s3:p2_b_kl003",self.trial),
                         ("p2_b_kl003",self.trial),("exp_highcost_v1",specialist),
                         ("m52",milestone),("milestone:m52",milestone),
                         ("s3:v1:main_g49",newer),("s3:v1:champion",champ),(str(self.trial),self.trial)]:
            self.assertEqual(catalog.resolve_model(key,self.root),path)
        listing=web.model_list(self.root)
        self.assertEqual(listing["mains"],["main_g49"])
        self.assertEqual(listing["exploiters"],[])
        self.assertEqual(len(listing["extra_models"]),5)
        labels=catalog.model_listing(self.root)
        for text in ("[S3] p2_b_kl003","[里程碑] m52","[专项] exp_highcost_v1","v1 冠军（main_g49）"):
            self.assertIn(text,labels)
        self.assertNotIn("interrupted",labels)
        self.assertNotIn("internal",labels)

    def test_specialist_removed_and_invalid_names(self):
        specialist = self.file(catalog.LEAGUE/"pool/exp_highcost_v1.pt")
        self.assertRaises(ValueError,catalog.resolve_model,"exp_../bad",self.root)
        specialist.unlink()
        self.assertRaises(ValueError,catalog.resolve_model,"exp_highcost_v1",self.root)

    def test_registered_teacher_and_ambiguous_name(self):
        run=self.root/catalog.LEAGUE
        report=self.root/"accept.json"
        report.write_text(json.dumps(dict(accepted=True,independent=True,generation=52,
                                          candidate_sha256=sha256(self.trial))))
        reg=MilestoneRegistry(run)
        reg.register("m52",self.trial,generation=52,report=report,expected_sha256=sha256(self.trial))
        path=reg.promote("m52")
        self.assertEqual(catalog.resolve_model("milestone:m52",self.root),path)
        self.assertIn("当前教师",catalog.model_listing(self.root))
        self.file("runs/stage3_trials/m52/final.pt")
        self.assertRaises(ValueError,catalog.resolve_model,"m52",self.root)
        self.assertEqual(catalog.resolve_model("milestone:mirror:m52",self.root),path)
        path.write_bytes(b"changed")
        self.assertRaises(ValueError,catalog.resolve_model,"milestone:mirror:m52",self.root)

    def test_launch_in_three_modes(self):
        for mode in ("local","netplay","duel"):
            data=dict(mode=mode)
            if mode=="duel":
                data.update(p1="s3:p2_b_kl003",p2="s3:p2_b_kl003")
            else:
                data["model"]="s3:p2_b_kl003"
            cmd,label=web.command_for(data,self.root)
            self.assertIn(str(self.trial),cmd)
            self.assertIn("[S3] p2_b_kl003",label)
            if mode=="duel":
                self.assertEqual(cmd[cmd.index("--p2-kind")+1],"vnext")
        for bad in ("s3:../leak", "s3:missing", "exp_highcost_fake", "--model"):
            self.assertRaises(web.RequestError,web.checked_model,bad,self.root,False)
        self.trial.unlink()
        self.assertFalse(web.model_list(self.root)["extra_models"])

    def test_worker_and_match_guards(self):
        for args in (["--worker","0"],["--worker","16"],["--worker","17"],["--worker","20"],
                     ["--matches","3"],["--matches","0"],["--report",str(self.trial)]):
            with self.assertRaises(SystemExit),redirect_stderr(io.StringIO()):
                once.arguments(["--candidate","s3:p2_b_kl003",*args])

    def run_exam(self, *, missing=False):
        worker=self.root/"worker18"
        worker.mkdir()
        (worker/".vnext-worker-ready").touch()
        (worker/".rl-worker.lock").write_bytes(b"0")
        report=self.root/"blind.json"
        calls=[]
        order=[]
        def check_report(event):
            self.assertEqual(json.loads(report.read_text(encoding="utf8"))["candidate_sha256"],sha256(self.trial))
            order.append(event)
        def play(slot,cand,**kw):
            side=kw["cand_side"]
            calls.append(kw)
            if missing and side and len(calls)<=4:
                return dict(truncated=True, p1_wins=1,p2_wins=0)
            combat=[dict(frames=100,flight_frames=99) for _ in range(2)]
            combat[side]["flight_frames"]=10 if side==0 else 20
            success=len(calls)<=14
            score=(2,0) if success != bool(side) else (0,2)
            return dict(p1_wins=score[0],p2_wins=score[1],frames=100,hp_dealt=(300,150),
                        behavior=dict(sides=[{},{}],active_frames=100,no_damage_frames=0,
                                      longest_no_damage=0,combat=combat))
        stdout=io.StringIO()
        env=Mock()
        env.close.side_effect=lambda:check_report("close")
        with patch.object(once.blind.torch,"set_num_threads"), \
             patch.object(base.socket,"socket"),patch.object(base.time,"sleep"), \
             patch.object(base.shutil,"rmtree",side_effect=PermissionError("busy")), \
             patch.object(once.blind,"HeadlessSuikaMirrorEnv",return_value=env) as make, \
             patch.object(once.blind,"YidharV13SuikaRival") as rival, \
             patch.object(once.blind,"load_bc_checkpoint",return_value={"model_cfg":{},"model":{}}), \
             patch.object(once.blind,"SuikaPolicyVNext"), \
             patch.object(once.blind.VNextFastInferLib,"is_available",return_value=False), \
             patch.object(once.blind,"_PyTorchVNextSeat"), \
             patch.object(once.blind._EvalWorkerSlot,"play_bo3",play), \
             patch.object(once,"resolve_model",side_effect=lambda name: self.trial if name.startswith("s3:") else self.opponent), \
             redirect_stdout(stdout),redirect_stderr(io.StringIO()) as err:
            rc=once.main(["--candidate","s3:p2_b_kl003","--workers-root",str(self.root),"--report",str(report)])
        self.assertEqual(rc,int(missing))
        self.assertEqual(order,["close"])
        self.assertIn("警告",err.getvalue())
        self.assertEqual(make.call_count,1)
        self.assertTrue(make.call_args.kwargs["existing_worker_only"])
        self.assertTrue(make.call_args.kwargs["persistent_batch"])
        self.assertEqual(make.call_args.kwargs["workers_root"].parent,worker)
        rival.assert_called_once_with(self.opponent,temperature=1.,greedy=False)
        result=json.loads(stdout.getvalue())
        self.assertEqual(result,json.loads(report.read_text(encoding="utf8")))
        self.assertEqual(calls[0]["p1_deck"],calls[1]["p2_deck"])
        self.assertEqual(calls[0]["p2_deck"],calls[1]["p1_deck"])
        self.assertEqual(calls[0]["seed"],calls[1]["seed"])
        return result

    def test_complete_blind_gate(self):
        r=self.run_exam()
        self.assertEqual((r["wins"],r["matches"],r["sym_win_rate"]),(14,16,.875))
        self.assertEqual((r["p1_win_rate"],r["p2_win_rate"]),(.875,.875))
        self.assertEqual((r["round_score"],r["mean_hp_diff"],r["flight_rate"]),("28:4",0.,.15))
        self.assertEqual((r["voided"],r["truncated"]),(0,0))
        self.assertTrue(r["passed_14_of_16"])

    def test_missing_pair_fails_gate(self):
        r=self.run_exam(missing=True)
        self.assertEqual((r["matches"],r["truncated"],r["incomplete_pairs"]),(14,3,1))
        self.assertFalse(r["passed_14_of_16"])
        self.assertAlmostEqual(r["flight_rate"],.15)


if __name__=="__main__":
    unittest.main(verbosity=2)
