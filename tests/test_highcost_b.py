"""阶段 B 本地回归。使用真实策略、优化器、检查点及文件事务，游戏回包使用合成数据。"""
from collections import Counter
from contextlib import closing
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from importlib.util import find_spec
import tempfile
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/"tests"))

from test_highcost_p1 import blank_input, fake_meta, shard
from scripts import wakeup_highcost_sparring as wake, train_highcost_ppo as ppo
from scripts import register_highcost_sparring as reg
from scripts import eval_highcost_sparring as exam
from suika_vnext.data import tbptt_loader as tb, highcost as hc
from suika_vnext.rl import ppo_trainer as pt
from suika_vnext.rl.evaluation import PairedResults
from suika_vnext.rl.headless_env import SideObs, MirrorStepOutcome
from suika_vnext.rl.highcost_files import DECKS, deck_digest, digest
from suika_vnext.rl.rewards import CombatFrameEvent
from suika_vnext.training.checkpoint import save_bc_checkpoint, load_bc_checkpoint


def inputs(side):
    data = blank_input(None,0,1)
    data["ids"][0,2:] = 10
    return SideObs(side=side, x_step=data, fair_view=None, raw_frame=None, raw_ext=None,
                   face=1 if side==0 else -1, action_id=0, sequence=0, pose=0, hp=9000,
                   spirit=1000, lag=3, lag_ready=True, k_delay=0, is_new_match=False,
                   is_new_round=False, active_battle=True, defense_threat=False)


class Game:
    def __init__(self):
        self.boots = []

    def reset(self, **kw):
        self.boots.append(kw)
        self.t = 0
        obs = (inputs(0), inputs(1))
        obs[0].is_new_match = obs[1].is_new_match = True
        return obs

    def step(self, *cmd, **kw):
        self.t += 1
        end = self.t == 12
        return MirrorStepOutcome((inputs(0),inputs(1)), (.01,-.01),
                    (CombatFrameEvent(dealt=10),CombatFrameEvent(taken=10)),
                    end,end,2 if end else 0,0,self.t)

    def close(self):
        pass


def block(path):
    p=Path(path)
    c = np.full((2400,2,5),65535,np.uint16)
    a = np.zeros((2400,2,13),np.uint16)
    for card,k in [(203,2000),(205,1300)]:
        c[k-100:k,0,0] = card
        a[k:k+160,0,0] = card+400
    return NS(cache=NS(p_cards=c,p_u16=a),
              meta=dict(match_id=p.name.split(".")[0],split=p.parent.parent.name)), {}


def meta(*args, **kwargs):
    m=fake_meta(*args, **kwargs)
    k=kwargs["K_val"]
    m.targets["btn"][1999-k,5]=1
    m.targets["btn"][1288-k,4]=1
    m.targets["legal_change"][:]=True
    return m


class EvaluationCleanup(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.worker = self.root/"worker18"
        self.worker.mkdir()
        (self.worker/".rl-worker.lock").write_bytes(b"0")
        (self.worker/".vnext-worker-ready").touch()
        self.report = self.root/"results"/"armc.json"

    def test_transient_dll_lock(self):
        remove = exam.shutil.rmtree
        calls = []

        def locked(path):
            calls.append(path)
            if len(calls) < 3:
                raise PermissionError("DLL in use")
            remove(path)

        with patch.object(exam.socket,"socket"), patch.object(exam.time,"sleep") as sleep, \
             patch.object(exam.shutil,"rmtree",side_effect=locked), patch("sys.stderr",new=io.StringIO()) as err:
            with exam.isolated_copy(self.root,18) as tmp:
                self.assertEqual(tmp.parent,self.worker)
        self.assertEqual(calls,[tmp]*3)
        self.assertEqual([c.args[0] for c in sleep.call_args_list],[.2,.5])
        self.assertFalse(tmp.exists())
        self.assertEqual(err.getvalue(),"")

    def test_report_precedes_persistent_lock_and_preserves_exit_code(self):
        for completed, expected in ((16,0),(14,1)):
            with self.subTest(completed=completed):
                report = self.report.with_name(f"{completed}.json")
                def locked(path):
                    self.assertEqual(path.parent,self.worker)
                    self.assertEqual(reg.read_json(report)["matches"],completed)
                    raise OSError("DLL in use")

                argv = ["eval","--workers-root",str(self.root),"--report",str(report)]
                with patch.object(sys,"argv",argv), patch.object(exam.socket,"socket"), \
                     patch.object(torch,"set_num_threads"),patch.object(torch,"set_num_interop_threads"), \
                     patch.object(exam,"load_cpu"),patch.object(exam,"resolve_model",return_value=DECKS), \
                     patch.object(exam,"HeadlessSuikaMirrorEnv"), \
                     patch.object(exam,"evaluate",return_value={"matches":completed}), \
                     patch.object(exam.shutil,"rmtree",side_effect=locked) as remove, \
                     patch.object(exam.time,"sleep") as sleep,patch("sys.stdout",new=io.StringIO()), \
                     patch("sys.stderr",new=io.StringIO()) as err:
                    self.assertEqual(exam.main(),expected)
                self.assertEqual(remove.call_count,4)
                self.assertEqual([c.args[0] for c in sleep.call_args_list],[.2,.5,1.])
                self.assertEqual(len(err.getvalue().splitlines()),1)
                self.assertIn(str(remove.call_args.args[0]),err.getvalue())
                self.assertEqual(reg.read_json(report)["candidate_sha256"],digest(DECKS))

    def test_cleanup_does_not_mask_evaluation_failure(self):
        with patch.object(exam.socket,"socket"),patch.object(exam.time,"sleep"), \
             patch.object(exam.shutil,"rmtree",side_effect=PermissionError("DLL in use")), \
             patch("sys.stderr",new=io.StringIO()),self.assertRaisesRegex(RuntimeError,"evaluation failed"):
            with exam.isolated_copy(self.root,18):
                raise RuntimeError("evaluation failed")


class PhaseB(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base=tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.base.cleanup)
        root=Path(cls.base.name)
        cls.source=root/"exp_g30.pt"
        cls.bc=root/"best_calibrated.pt"
        net=wake.SuikaPolicyVNext(wake.SuikaVNextConfig())
        actor, critic=pt.build_actor_and_critic_optimizers(net, actor_lr=3e-5,critic_lr=3e-4,weight_decay=1e-4)
        pt.save_ppo_checkpoint(cls.source,net,actor,critic,pt.DualAdaptiveEntropy(),step=368,
                               frames_seen=1000,source_val_nll=1.,train_cfg={})
        save_bc_checkpoint(cls.bc,net,actor,step=123,stage=3,frames_seen=100,
                           best_val_nll=1.,train_cfg={})

    def setUp(self):
        tmp=tempfile.TemporaryDirectory(dir=self.base.name)
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.decks=reg.load_deck_file(DECKS)

    def test_press_offset_masks_and_giant(self):
        for k in range(5):
            b,_ = block(self.root/"train/aa/game.vnext.zst")
            entry = tb.PerspectiveEntry("f","game",0,9,1.,(1108,1172,1900),(205,1300))
            with patch.object(tb,"prepare_match_tbptt_meta",meta):
                m=tb._prepare_entry(b,entry,k,NS(importance_sample_weights=True,stage=3,split="train"))
            w=m.targets["weight"]
            self.assertEqual(w[1299-k-1108],32)
            self.assertEqual(w[1288-k-1108],8)
            self.assertEqual(w[1350-k-1108],3)
            self.assertFalse(w[:64].any())
            self.assertEqual(w[65],1)
            valid,key,protect=wake.key_masks({j:torch.from_numpy(x) for j,x in m.targets.items()})
            self.assertEqual(key.sum().item(),1)
            self.assertFalse((key&protect).any())
            self.assertTrue((protect[valid] == torch.tensor(w[valid.numpy()]==1)).all())

    def test_ppo_and_bc_teacher_smoke(self):
        if find_spec("pyarrow") is None:
            self.skipTest("需要安装 pyarrow")
        for split in ("train","val"):
            shard(self.root/"data",split,split)
        idx=self.root/"events.jsonl"
        hc.build_index(self.root/"data",idx)
        for src in (self.source,self.bc):
            dest=self.root/src.stem
            args=wake.arguments(["--anchor",str(self.bc),"--init",str(src),"--out",str(dest),"--index",str(idx),
                  "--shards-root",str(self.root/"data"),"--in-process","--steps","2",
                  "--val-steps","1","--device","cpu","--slots","1","1","1"])
            before=digest(src)
            with patch.object(tb,"load_vnext_shard_zst",block),patch.object(tb,"prepare_match_tbptt_meta",meta), \
                 patch.object(tb,"assemble_match_tbptt_window",blank_input):
                wake.train(args)
            self.assertEqual(digest(src),before)
            rows=[json.loads(s) for s in (dest/"metrics.jsonl").read_text().splitlines()]
            self.assertEqual([r["step"] for r in rows],[0,2])
            self.assertAlmostEqual(rows[0]["regular"]["bc_kl"],0,places=6)
            self.assertGreater(rows[-1]["regular"]["bc_kl"],0)
            for card in ("203","205"):
                self.assertEqual(rows[-1][card]["key_frames"],2)
                self.assertTrue(0<rows[-1][card]["spell_probability"]<1)
                self.assertTrue(np.isfinite(rows[-1][card]["key_nll"]))
            ck=load_bc_checkpoint(dest/"ckpt_0000002.pt")
            self.assertEqual(ck["train_cfg"]["init_sha256"],before)
            self.assertEqual(ck["train_cfg"]["anchor_sha256"],digest(self.bc))
            self.assertRaises(FileExistsError,wake.train,args)

    def test_ppo_single_update(self):
        args=ppo.arguments(["--anchor",str(self.bc),"--init",str(self.source),"--opponents",str(self.bc),"--out",
                            str(self.root/"ppo"),"--workers","1","--device","cpu","--frames","32"])
        cfg, decks, rivals, _=ppo.plan(args)
        cfg.rollout_steps=32
        cfg.chunk_len=8
        cfg.use_cpp_rollout=cfg.use_mp_env=cfg.use_rollout_jit=False
        cfg.actor_epochs=cfg.critic_epochs=1
        cfg.critic_warmup_updates=0
        game=Game()
        cfg.anchor_ckpt=str(self.source)
        with self.assertRaisesRegex(ValueError,"BC"):
            ppo.SpecialistTrainer(cfg,decks,rivals,env_factory=lambda wid:game)
        cfg.anchor_ckpt=str(self.bc)
        with closing(ppo.SpecialistTrainer(cfg,decks,rivals,env_factory=lambda wid:game)) as t:
            metrics=t.step_update()
            line=ppo.update_report(metrics,Counter())
            self.assertEqual(line["frames"],32)
            self.assertTrue(np.isfinite(line["forward_kl"]))
            self.assertGreaterEqual(len(game.boots),1)
            self.assertIn(game.boots[0]["p1_deck"],decks)
            self.assertNotIn("p2_deck",game.boots[0])
            for seat in (0,1):
                a=t._sample_slot_assignment(NS(worker_id=0,matches_completed=seat))
                d=a.worker_request()
                self.assertIn(d[f"p{seat+1}_deck"],decks)
                self.assertNotIn(f"p{2-seat}_deck",d)

    def test_arm_configs(self):
        for arm,src in [("A",self.source),("B",self.bc)]:
            args=ppo.arguments(["--anchor",str(self.bc),"--arm",arm,"--init",str(src),"--opponents",f"{self.bc},{self.source}"])
            cfg,decks,mains,n=ppo.plan(args)
            self.assertEqual((len(mains),n),(2,31))
            self.assertEqual(cfg.anchor_ckpt,str(self.bc))
            self.assertEqual((cfg.selfplay_prob,cfg.anchor_prob,cfg.kl_coef,cfg.reward_profile),(0.,0.,.02,"zero_sum_v1"))
            self.assertEqual(decks,self.decks)
            self.assertEqual(n*cfg.num_workers*cfg.rollout_steps,507904)
        self.assertRaises(ValueError,ppo.fresh_output,ppo.LEAGUE/"pool",[self.source])
        self.assertRaises(RuntimeError,reg.check_paused,self.root)

    def setup_league(self):
        (self.root/"pool").mkdir()
        (self.root/"STOP").touch()
        pool=[dict(rival_id=f"main_g{g:02d}",ckpt_path=str(self.bc)) for g in range(42)]
        state=dict(gen=35,phase="main",phase_updates=52,learner_ckpt="keep.pt",roles={"main":{"role_step":18}})
        matrix=reg.SymmetricPayoffMatrix([r["rival_id"] for r in pool])
        for i, x in enumerate(pool):
            for j, y in enumerate(pool[:i]):
                w=(3*i+5*j)%17
                matrix.record_matches(x["rival_id"],y["rival_id"],wins_a=w,losses_a=16-w)
        for f,d in zip(reg.FILES,(pool,matrix.to_dict(),state)):
            reg.write_json(self.root/f,d)
        return state

    def report(self,opp):
        ledger=PairedResults(4,1)
        for i in range(4):
            ledger.finish(dict(pair=i//2,cand_side=i%2,retries=0),
                          dict(p1_wins=2,p2_wins=0,frames=100,hp_dealt=[20000,10]))
        report=dict(opponent_id=opp,opponent=opp,candidate=str(self.source),seed=456,
                    candidate_sha256=digest(self.source),opponent_sha256=digest(self.bc),
                    decks_sha256=deck_digest(self.decks),**ledger.summary())
        p=self.root/(opp+".json")
        reg.write_json(p,report)
        return p

    def register(self,*paths):
        return reg.register(self.root,"exp_highcost_v1",self.source,DECKS,paths)

    def test_registration_without_workers(self):
        state=self.setup_league()
        tests=[self.report(x) for x in ("main_g29","main_g33")]
        t=time.perf_counter()
        result=subprocess.run([sys.executable,"-B","-c",
             "from scripts.register_highcost_sparring import main;import sys;main();assert 'torch' not in sys.modules",
             "--league",str(self.root),"--checkpoint",str(self.source),"--eval-json",*map(str,tests)],
             cwd=ROOT,capture_output=True,text=True,encoding="utf-8",timeout=20)
        print("offline_seconds",round(time.perf_counter()-t,3))
        self.assertEqual(result.returncode,0,result.stderr)
        pool,matrix,current=(reg.read_json(self.root/f) for f in reg.FILES)
        self.assertEqual([current[k] for k in state],[state[k] for k in state])
        self.assertEqual(len(pool),43)
        self.assertEqual(sum(matrix["games"][-1]),8.)
        self.assertEqual([matrix["games"][-1][i] for i in (29,33)],[4.,4.])
        self.assertEqual(reg.load_deck_file(pool[-1]["deck_config"]),self.decks)
        self.assertEqual(digest(pool[-1]["ckpt_path"]),digest(self.source))
        self.assertRaises(FileExistsError,self.register,*tests)

    @unittest.skipUnless(os.name == "nt", "需要 Windows NTFS")
    def test_commit_and_old_journal_restore_inherit_acl(self):
        # 外层 TemporaryDirectory 自身也可能受 0700 限制，单独建普通联赛根目录。
        self.root = Path(tempfile.gettempdir())/f"acl-league-{os.getpid()}-{time.time_ns()}"
        self.root.mkdir()
        self.addCleanup(reg.shutil.rmtree, self.root)
        self.setup_league()
        model, decks = reg.destinations(self.root,"exp_highcost_v1")
        for parent in (self.root,model.parent):
            (parent/"reference.tmp").touch()

        def check_acl(files):
            import ctypes
            from ctypes import wintypes

            # 直接读取 DACL，避免依赖系统的 PowerShell 安全模块。
            read = ctypes.WinDLL("advapi32",use_last_error=True).GetFileSecurityW
            read.argtypes = (wintypes.LPCWSTR,wintypes.DWORD,ctypes.c_void_p,wintypes.DWORD,
                             ctypes.POINTER(wintypes.DWORD))
            read.restype = wintypes.BOOL

            def dacl(path):
                size = wintypes.DWORD()
                read(str(path),4,None,0,ctypes.byref(size))  # DACL_SECURITY_INFORMATION
                buf = ctypes.create_string_buffer(size.value)
                if not read(str(path),4,buf,len(buf),ctypes.byref(size)):
                    raise ctypes.WinError(ctypes.get_last_error())
                return buf.raw[:size.value]

            for file in files:
                self.assertEqual(dacl(file),dacl(file.parent/"reference.tmp"),file.name)

        state_files = [self.root/f for f in reg.FILES]
        old = [p.read_bytes() for p in state_files]
        report = self.report("main_g29")
        with patch.object(tempfile,"mkdtemp",side_effect=AssertionError("受限暂存目录")):
            self.register(report)
        check_acl([*state_files,model,decks])

        # 模拟旧注册器中断，恢复时不能沿用旧事务目录的 ACL。
        pending = self.root/reg.JOURNAL
        pending.mkdir(mode=0o700)
        reg.write_json(pending/"journal.json",dict(rival_id="exp_highcost_v1"))
        for file,data in zip(reg.FILES,old):
            (pending/("old-"+file)).write_bytes(data)
        reg.restore(self.root)
        check_acl(state_files)
        self.assertEqual([p.read_bytes() for p in state_files],old)
        self.assertFalse(list(self.root.rglob(".highcost-stage-*")))

    def test_invalid_reviews_rejected(self):
        self.setup_league()
        path=self.report("main_g29")
        self.assertRaises(ValueError,self.register,path,path)
        self.assertRaises(ValueError,self.register,self.report("main_g99"))
        original=path.read_text()
        for key,value in [("candidate_sha256","bad"),("decks_sha256","bad"),("opponent_sha256","bad"),
                          ("matches",2),("incomplete_pairs",1),("wins",3)]:
            path.write_text(json.dumps({**json.loads(original),key:value}))
            self.assertRaises(ValueError,self.register,path)
        data=json.loads(original)
        data["outcomes"][0]["cand_side"]=1
        path.write_text(json.dumps(data))
        self.assertRaises(ValueError,self.register,path)
        self.assertFalse(list((self.root/"pool").iterdir()))

    def test_registration_rolls_back(self):
        self.setup_league()
        path=self.report("main_g29")
        old=[(self.root/f).read_bytes() for f in reg.FILES]
        replace=reg.os.replace
        def fail(src,dst):
            if Path(src).name=="payoff_matrix.json" and Path(dst).parent==self.root:
                raise OSError("simulated")
            return replace(src,dst)
        with patch.object(reg.os,"replace",fail), self.assertRaisesRegex(OSError,"simulated"):
            self.register(path)
        self.assertEqual(old,[(self.root/f).read_bytes() for f in reg.FILES])
        self.assertFalse((self.root/reg.JOURNAL).exists())
        self.assertFalse(list((self.root/"pool").iterdir()))

    def test_recovery_required_before_retry(self):
        self.setup_league()
        path=self.report("main_g29")
        old=[(self.root/f).read_bytes() for f in reg.FILES]
        replace=reg.os.replace
        def fail(src,dst):
            if Path(src).name in ("payoff_matrix.json","restore-pool.json"):
                raise OSError("interruption")
            return replace(src,dst)
        with patch.object(reg.os,"replace",fail), self.assertRaises(OSError):
            self.register(path)
        self.assertTrue((self.root/reg.JOURNAL).is_dir())
        self.assertRaises(RuntimeError,self.register,path)
        reg.restore(self.root)
        self.assertEqual(old,[(self.root/f).read_bytes() for f in reg.FILES])
        self.assertFalse(list((self.root/"pool").iterdir()))


if __name__=="__main__":
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
