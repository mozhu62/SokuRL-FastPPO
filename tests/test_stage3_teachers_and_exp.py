"""三教师与对照实验的 CPU 回归。实际策略、PPO 和文件快照，使用合成对局。"""
from contextlib import closing, redirect_stdout
from dataclasses import asdict
import io
import json
import math
import shutil
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"tests")]
from scripts import run_stage3_experiment as runner, run_suika_league as cli
from suika_vnext import SuikaPolicyVNext, SuikaVNextConfig
from suika_vnext.rl import experiments as exp, ppo_loss as loss
from suika_vnext.rl.highcost_files import LEAGUE, digest
from suika_vnext.rl.milestones import MilestoneRegistry
from suika_vnext.rl.payoff import SymmetricPayoffMatrix
from suika_vnext.rl.ppo_trainer import PPOTrainConfig, RivalSpec, SuikaMirrorPPOTrainer
from suika_vnext.training.checkpoint import save_bc_checkpoint
from test_highcost_b import Game, inputs


class Stage3(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(2026)
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.base = Path(tmp.name)
        cls.source = cls.base/"source"
        cls.source.mkdir()
        cls.bc, cls.main, cls.prev = [cls.source/f"{s}.pt" for s in ("bc","main_g50","main_g49")]
        net = SuikaPolicyVNext(SuikaVNextConfig())
        opt = torch.optim.AdamW(net.parameters())
        for i,path in enumerate((cls.bc,cls.main,cls.prev)):
            with torch.no_grad():
                net.h_intent.bias[0] += .4
                net.final_norm.weight.mul_(1.05)
            save_bc_checkpoint(path,net,opt,step=i,stage=3,frames_seen=20,best_val_nll=1.,train_cfg={})
        cls.profile = ROOT/"configs/profiles/suika_mirror.json"
        cls.rows = [RivalSpec("anchor_s4_bc",str(cls.bc),fixed_anchor=True,role="anchor"),
                    RivalSpec(cls.main.stem,str(cls.main)),RivalSpec(cls.prev.stem,str(cls.prev))]
        exp.write(cls.source/"pool.json",[asdict(x) for x in cls.rows])
        pm = SymmetricPayoffMatrix([r.rival_id for r in cls.rows])
        pm.record_matches(cls.main.stem,cls.prev.stem,wins_a=12,losses_a=4)
        exp.write(cls.source/"payoff_matrix.json",pm.to_dict())

    def setUp(self):
        td = tempfile.TemporaryDirectory(dir=self.base)
        self.addCleanup(td.cleanup)
        self.out = Path(td.name)/"branch"

    def args(self,*extra):
        return runner.arguments(["--init-ckpt",str(self.main),"--anchor-ckpt",str(self.bc),
            "--league-dir",str(self.source),"--out",str(self.out),"--device","cpu",
            "--workers","1","--frames","24",*map(str,extra)])

    def trainer(self, cfg=None, **kw):
        if cfg is None:
            cfg = PPOTrainConfig(init_ckpt=str(self.main),anchor_ckpt=str(self.bc),
                                 out_dir=str(self.out),num_workers=1,device="cpu",**kw)
        cfg.rollout_steps, cfg.chunk_len = 24,8
        cfg.use_cpp_rollout = cfg.use_mp_env = cfg.use_rollout_jit = False
        cfg.critic_epochs = cfg.actor_epochs = 1
        cfg.critic_warmup_updates = 0
        cfg.minibatch_chunks = 4
        return SuikaMirrorPPOTrainer(cfg,env_factory=lambda _:Game())

    def test_gradient_probe_sign_and_no_mutation(self):
        x=torch.nn.Parameter(torch.tensor([3.,4.]))
        unused=torch.nn.Parameter(torch.ones(2))
        x.grad=torch.tensor([7.,9.])
        f=(x*x).sum()/2
        for scale in (1.,-1.,0.):
            r=loss.gradient_probe(f,scale*f,[x,unused])
            self.assertEqual(r["ppo_grad_norm"],5.)
            self.assertEqual(r["kl_grad_norm"],5.*abs(scale))
            self.assertAlmostEqual(r["ppo_kl_grad_cos"],scale)
            self.assertTrue(all(math.isfinite(v) for v in r.values()))
        torch.testing.assert_close(x.grad,torch.tensor([7.,9.]))
        self.assertIsNone(unused.grad)
        self.assertEqual(loss.gradient_probe(f,None,[x])["ppo_kl_grad_cos"],0.)

    def test_probe_skips_empty_chunks(self):
        def sample(indices, active, *, measuring):
            self.assertTrue(measuring)
            self.assertEqual(indices.tolist(),[7])
            self.assertEqual(active.tolist(),[[True,False]])
            return "one chunk"
        active=torch.tensor([[False,False],[True,False],[True,True]])
        self.assertEqual(loss._probe_chunk(sample,torch.tensor([2,7,1]),active),"one chunk")

    def test_prepare_only_no_game_or_training(self):
        argv=["--init-ckpt",str(self.main),"--anchor-ckpt",str(self.bc),
              "--league-dir",str(self.source),"--out",str(self.out),"--prepare-only",
              "--seed","2026","--experiment","P2","--arm","baseline"]
        with patch.object(runner,"ensure_private_workers",side_effect=AssertionError("workers")), \
             patch.object(runner,"SuikaMirrorPPOTrainer",side_effect=AssertionError("training")), \
             redirect_stdout(io.StringIO()):
            self.assertEqual(runner.main(argv),0)
        doc=json.loads((self.out/"experiment_meta.json").read_text())
        self.assertEqual((doc["env_frames"],doc["updates"]),(1507328,92))
        self.assertEqual(doc["train_cfg"]["kl_coef"],.06)
        self.assertTrue(all(digest(self.out/v["file"])==v["sha256"] for v in doc["inputs"].values()))
        self.assertFalse((self.out/"workers").exists())

    def test_default_calibration_and_switch(self):
        with closing(self.trainer()) as tr:
            bank=tr.teachers
            self.assertIs(bank.primary,tr.anchor_net)
            self.assertIsNone(bank.secondary)
            metrics=tr.step_update()
            target=tr.entropy_ctrl.target_entropy
            self.assertGreater(target,0)
            for head in ("intent","dir","btn","trig","hold"):
                self.assertGreaterEqual(metrics["ent_"+head],0.)
            self.assertGreater(metrics["ent_intent"],0.)
            self.assertEqual(metrics["alpha_ent_bound"],"ok")
            tr.cfg.kl_teacher_ckpt=str(self.prev)
            bank.bind()
            self.assertIsNot(bank.primary,tr.anchor_net)
            self.assertEqual(tr.anchor_spec.ckpt_path,str(self.bc.resolve()))
            self.assertFalse(any(p.requires_grad for p in bank.primary.parameters()))
            with patch.object(tr.anchor_net,"evaluate_actions",side_effect=AssertionError("recalibrated")):
                tr.step_update()
            self.assertEqual(target,tr.entropy_ctrl.target_entropy)
            self.assertIsNone(bank.entropy_ref)

    def test_zero_kl_and_entropy_reference_only_once(self):
        with closing(self.trainer(kl_coef=0.,entropy_ref_ckpt=str(self.prev))) as tr:
            bank=tr.teachers
            self.assertIsNone(bank.primary)
            with patch.object(loss,"compute_tree_forward_kl",side_effect=AssertionError("KL at zero")):
                with patch.object(bank,"_get",wraps=bank._get) as get:
                    m=tr.step_update()
                    get.assert_called_once_with(str(self.prev))
                self.assertEqual(m["kl_grad_norm"],0.)
                self.assertEqual(m["ppo_kl_grad_cos"],0.)
                self.assertTrue(tr.entropy_ctrl.target_entropy>0)
                self.assertEqual(bank._models,{})
                with patch.object(bank,"_get",side_effect=AssertionError("late teacher")), \
                     patch.object(tr.anchor_net,"forward_sequence",side_effect=AssertionError("forward")):
                    m=tr.step_update()
                self.assertEqual(m["forward_kl"],0.)
                self.assertEqual(bank.primary_states,{})
                self.assertEqual(bank.secondary_states,{})

    def test_double_memory_and_weighted_loss(self):
        with closing(self.trainer(kl_teacher_ckpt=str(self.prev),kl_coef=.025,
                     secondary_kl_teacher_ckpt=str(self.bc),secondary_kl_coef=.005,
                     entropy_ref_ckpt=str(self.main))) as tr:
            b=tr.teachers
            self.assertIsNot(b.primary,b.secondary)
            with patch.object(loss,"gradient_probe",wraps=loss.gradient_probe) as probe:
                m=tr.step_update()
                self.assertEqual(probe.call_count,1)
            self.assertGreater(m["secondary_forward_kl"],0.)
            self.assertAlmostEqual(m["kl_regularizer"],.025*m["forward_kl"]+.005*m["secondary_forward_kl"],places=6)
            self.assertTrue(b.primary_states)
            for k, s in b.primary_states.items():
                other=b.secondary_states[k]
                self.assertNotEqual(s.rglru_h.data_ptr(),other.rglru_h.data_ptr())
                self.assertNotEqual(s.kv_cache[0].data_ptr(),other.kv_cache[0].data_ptr())
                before=other.rglru_h.clone()
                s.rglru_h.zero_()
                torch.testing.assert_close(other.rglru_h,before)
            tr.cfg.kl_teacher_ckpt=str(self.bc)
            b.bind()
            self.assertFalse(b.primary_states or b.secondary_states)
            tr.step_update()
            for k,s in b.primary_states.items():
                other=b.secondary_states[k]
                self.assertNotEqual(s.rglru_h.data_ptr(),other.rglru_h.data_ptr())
                torch.testing.assert_close(s.rglru_h,other.rglru_h)

    def test_kl_threat_weight_and_bounds(self):
        p=torch.tensor([1.,4.])
        s=torch.tensor([2.,3.])
        total=loss.weighted_kl(p,s,.025,.005,torch.tensor([False,True]),2.)
        self.assertAlmostEqual(float(total),.025*4.5+.005*4.)
        c=loss.DualAdaptiveEntropy(target_entropy=2.)
        c.update(1000.)
        self.assertEqual(c.alpha_bound,"min")
        c.update(-1000.)
        self.assertEqual(c.alpha_bound,"max")

    def test_frozen_distribution_and_integrity(self):
        args=self.args("--arm","relaxed")
        cfg,specs,weights,_,meta=exp.prepare(args)
        self.assertEqual(cfg.kl_coef,.03)
        self.assertAlmostEqual(sum(weights.values()),1.)
        self.assertGreater(weights["main_g50"],weights["main_g49"])
        self.assertEqual(meta["inputs"]["primary"]["sha256"],digest(self.bc))
        self.assertTrue(all(Path(r.ckpt_path).is_relative_to(self.out) for r in specs))
        snapshot=self.out/"frozen_pool.json"
        _,again=exp.fixed_pool(snapshot,"main","main_g50")
        self.assertEqual(again,weights)
        self.assertRaises(FileExistsError,exp.prepare,args)
        original = snapshot.read_bytes()
        snapshot.write_bytes(original+b" ")
        self.assertRaises(ValueError,exp.fixed_pool,snapshot,"main","main_g50")
        snapshot.write_bytes(original)
        Path(specs[0].ckpt_path).write_bytes(b"changed")
        self.assertRaises(ValueError,exp.fixed_pool,snapshot,"main","main_g50")

    def test_profile_and_kl_options(self):
        doc=exp.load_profile(self.profile)
        self.assertEqual(doc["character"]["char_id"],9)
        self.assertEqual(set(doc["stage3"]["experiments"]),{"P2","P3","P4"})
        self.assertTrue((ROOT/doc["character"]["special_decks"]).is_file())
        self.assertEqual([e["stage"] for e in doc["stage1"]["curriculum"]],[1,2,3])
        cfg,specs,_,_,_=exp.prepare(self.args("--experiment","P3","--arm","free"))
        self.assertEqual((cfg.kl_coef,cfg.selfplay_prob,cfg.anchor_prob),(0.,0.,0.))
        self.assertEqual(len(specs),3)
        self.assertFalse(any(s.fixed_anchor for s in specs))
        cfg.secondary_kl_coef=.005
        self.assertRaises(ValueError,cfg.validate)
        doc["character"]["char_id"]=20
        bad=self.out/"bad.json"
        exp.write(bad,doc)
        self.assertRaises(ValueError,exp.load_profile,bad)

    def test_verified_resume_origin_across_arms(self):
        resume=self.out.parent/"main_g50_resume.pt"
        resume.write_bytes(b"different optimizer checkpoint")
        args=self.args("--init-ckpt",resume,"--agent-id","main_g50")
        _,_,_,_,meta=exp.prepare(args)
        self.assertEqual(meta["init_agent_id"],"main_g50")
        shared=self.out/"frozen_pool.json"
        def reuse(*flags):
            return exp.prepare(self.args("--init-ckpt",resume,"--pool-json",shared,
                                        "--out",self.out.parent/"second",*flags))
        self.assertRaises(ValueError,reuse,"--agent-id","main_g49")
        self.assertRaises(ValueError,reuse,"--agent-id","main_g50_resume")
        self.assertEqual(reuse()[-1]["init_agent_id"],"main_g50")
        resume.write_bytes(b"changed")
        self.assertRaises(ValueError,reuse)

    def test_untrusted_agent_rejected(self):
        weights=self.out.parent/"weights.json"
        exp.write(weights,{"main_g50":1,"main_g49":2})
        for flags in [[],["--weights-json",weights]]:
            with self.assertRaises(ValueError):
                exp.prepare(self.args("--agent-id","not_in_pool",*flags))
        self.assertFalse(self.out.exists())

    def test_bc_can_start_main_but_is_not_a_sampled_rival(self):
        _,specs,_,_,meta=exp.prepare(self.args("--init-ckpt",self.bc,"--agent-id","anchor_s4_bc"))
        self.assertEqual(meta["init_agent_id"],"anchor_s4_bc")
        self.assertNotIn("anchor_s4_bc",{s.rival_id for s in specs})
        args=self.args("--pool-json",self.out/"frozen_pool.json","--out",self.out.parent/"again",
                       "--init-ckpt",self.bc)
        self.assertEqual(exp.prepare(args)[-1]["init_agent_id"],"anchor_s4_bc")

    def test_frozen_r_pool_survives_unrelated_g_matrix(self):
        root=self.out.parent/"r_league"
        root.mkdir()
        rows=[asdict(s) for s in self.rows]
        rows[-1]["rival_id"]="main_r00"
        exp.write(root/"pool.json",rows)
        exp.write(root/"payoff_matrix.json",SymmetricPayoffMatrix([r["rival_id"] for r in rows]).to_dict())
        exp.prepare(self.args("--league-dir",root))
        args=self.args("--pool-json",self.out/"frozen_pool.json","--init-ckpt",self.prev,
                       "--out",self.out.parent/"b")
        self.assertEqual(exp.prepare(args)[-1]["init_agent_id"],"main_r00")

    def test_forked_bc_copy_recognized_by_sha(self):
        root=self.out.parent/"r_league"
        (root/"pool").mkdir(parents=True)
        rows=[asdict(s) for s in self.rows]
        rows[0]["ckpt_path"]="pool/anchor_s4_bc.pt"
        shutil.copyfile(self.bc,root/rows[0]["ckpt_path"])
        exp.write(root/"pool.json",rows)
        shutil.copyfile(self.source/"payoff_matrix.json",root/"payoff_matrix.json")
        args=self.args("--league-dir",root,"--init-ckpt",self.bc)
        self.assertEqual(exp.prepare(args)[-1]["init_agent_id"],"anchor_s4_bc")

    def test_custom_weights_do_not_invent_origin(self):
        weights=self.out.parent/"weights.json"
        exp.write(weights,{"main_g50":1,"main_g49":2})
        other=self.out.parent/"model.pt"
        other.write_bytes(b"independent milestone")
        args=self.args("--init-ckpt",other,"--weights-json",weights)
        self.assertIsNone(exp.prepare(args)[-1]["init_agent_id"])
        args.out=self.out.parent/"bad"
        args.agent_id="model"
        self.assertRaises(ValueError,exp.prepare,args)

    def test_frozen_le_alias_reaches_bc(self):
        league_dir=self.out.parent/"le_source"
        league_dir.mkdir()
        for name in ("pool.json","payoff_matrix.json"):
            shutil.copyfile(self.source/name,league_dir/name)
        alias="exp_g53:latest"
        exp.write(league_dir/"league_state.json",{"lineage":{alias:"anchor_s4_bc"}})
        args=self.args("--experiment","P3","--league-dir",league_dir)
        exp.prepare(args)
        args.pool_json=self.out/"frozen_pool.json"
        args.init_ckpt=league_dir/"league_exploiter_resume.pt"
        args.init_ckpt.write_bytes(b"new LE resume")
        args.out=self.out.parent/"next"
        args.agent_id=alias
        meta=exp.prepare(args)[-1]
        self.assertEqual(meta["init_agent_id"],alias)
        self.assertEqual(meta["init_lineage"],{alias:"anchor_s4_bc"})

    def test_frozen_rival_changed_between_validation_and_copy(self):
        _,specs,*_=exp.prepare(self.args())
        args=self.args("--pool-json",self.out/"frozen_pool.json","--out",self.out.parent/"again")
        original=exp.experiment_origin
        def swap(*a,**kw):
            result=original(*a,**kw)
            Path(specs[-1].ckpt_path).write_bytes(b"changed")
            return result
        with patch.object(exp,"experiment_origin",side_effect=swap):
            self.assertRaisesRegex(RuntimeError,"冻结对手池",exp.prepare,args)
        self.assertFalse((args.out/"experiment_meta.json").exists())

    def test_changed_frozen_origin_uses_source_lineage(self):
        exp.prepare(self.args())
        league_dir=self.out.parent/"reference"
        league_dir.mkdir()
        for name in ("pool.json","payoff_matrix.json"):
            shutil.copyfile(self.source/name,league_dir/name)
        exp.write(league_dir/"league_state.json",{"lineage":{"seed_r":"main_g49","bad":None}})
        other=league_dir/"resume.pt"
        other.write_bytes(b"alternative start")
        args=self.args("--init-ckpt",other,"--league-dir",league_dir,"--pool-json",self.out/"frozen_pool.json",
                       "--agent-id","bad","--out",self.out.parent/"b")
        self.assertRaises(ValueError,exp.prepare,args)
        args.agent_id="seed_r"
        meta=exp.prepare(args)[-1]
        self.assertEqual(meta["init_agent_id"],"seed_r")
        self.assertEqual(meta["init_lineage"],{"seed_r":"main_g49"})

    def test_final_metadata_atomic_and_cleanup(self):
        path=self.out.parent/"experiment_meta.json"
        path.write_bytes(b"old")
        with patch.object(runner.os,"fsync",side_effect=OSError("disk failure")):
            self.assertRaises(OSError,runner.write_final_metadata,path,{"step":1})
        self.assertEqual(path.read_bytes(),b"old")
        self.assertFalse(list(path.parent.glob("*.tmp")))
        with patch.object(Path,"replace",side_effect=OSError("locked")):
            self.assertRaises(OSError,runner.write_final_metadata,path,{"step":1})
        self.assertFalse(list(path.parent.glob("*.tmp")))
        with patch.object(runner.os,"fsync",wraps=runner.os.fsync) as sync:
            runner.write_final_metadata(path,{"step":2})
            sync.assert_called_once()
        self.assertEqual(json.loads(path.read_bytes()),{"step":2})

    def test_output_guards_and_invalid_weights(self):
        for path in (LEAGUE/"branch", ROOT/"runs/bc_v1_curriculum/branch",self.source/"sub"):
            self.assertRaises(ValueError,exp.experiment_output,path,[],self.source,self.source/"pool.json")
        self.out.mkdir()
        (self.out/"important").touch()
        self.assertRaises(FileExistsError,exp.experiment_output,self.out,[],self.source,self.source/"pool.json")
        self.assertRaises(ValueError,exp.prepare,self.args("--kl-coef","-1"))
        bad=self.out/"weights.json"
        exp.write(bad,{"main_g50":1,"main_g49":-1})
        self.assertRaises(ValueError,exp.fixed_pool,self.source/"pool.json","main","main_g50",bad)

    def test_milestone_cli_and_dual(self):
        root=self.base/"governed"
        root.mkdir()
        shutil.copyfile(self.source/"pool.json",root/"pool.json")
        shutil.copyfile(self.source/"payoff_matrix.json",root/"payoff_matrix.json")
        parser=cli.build_parser()
        args=parser.parse_args(["--out",str(root),"--use-active-milestone-teacher",
                                "--entropy-ref-ckpt",str(self.main),"--secondary-kl-coef",".005",
                                "--secondary-kl-teacher-ckpt",str(self.bc)])
        self.assertRaises(ValueError,cli.build_config,args)
        registry=MilestoneRegistry(root)
        h=digest(self.prev)
        report=root/"report.json"
        exp.write(report,dict(accepted=True,independent=True,candidate_sha256=h,generation=49))
        registry.register("m49",self.prev,generation=49,report=report,expected_sha256=h)
        registry.promote("m49")
        cfg=cli.build_config(args)
        self.assertEqual(Path(cfg.kl_teacher_ckpt),registry.active_checkpoint())
        self.assertEqual(cfg.entropy_ref_ckpt,str(self.main))
        self.assertEqual(cfg.secondary_kl_coef,.005)
        ppo,_,_,_,_=exp.prepare(self.args("--league-dir",root,"--experiment","P4","--arm","dual"))
        self.assertEqual(digest(ppo.kl_teacher_ckpt),h)
        self.assertEqual(digest(ppo.secondary_kl_teacher_ckpt),digest(self.bc))
        self.assertEqual((ppo.kl_coef,ppo.secondary_kl_coef),(.025,.005))

    def test_log_checkpoint_and_branch_restore(self):
        args=self.args()
        cfg,rivals,weights,_,meta=exp.prepare(args)
        self.assertEqual(meta["status"],"prepared")
        with closing(self.trainer(cfg)) as first, redirect_stdout(io.StringIO()):
            self.assertTrue(runner.train(first,args,rivals,weights,1,meta))
            target=first.entropy_ctrl.target_entropy
            steps=first.update_idx
        line=json.loads((self.out/"train_log.jsonl").read_text())
        checkpoint=torch.load(self.out/"final.pt",weights_only=False,map_location="cpu")
        self.assertEqual(checkpoint["extra"]["init_agent_id"],"main_g50")
        self.assertEqual(json.loads((self.out/"experiment_meta.json").read_text())["status"],"completed")
        self.assertEqual(json.loads((self.out/"experiment_meta.json").read_text())["final_sha256"],
                         digest(self.out/"final.pt"))
        self.assertIn("ppo_kl_grad_cos",line)
        self.assertIn("ent_btn",line)
        cfg.init_ckpt=str(self.out/"final.pt")
        with closing(self.trainer(cfg)) as second:
            runner.restore(second,args)
            self.assertEqual(second.update_idx,steps)
            self.assertEqual(second.entropy_ctrl.target_entropy,target)
            self.assertTrue(second.actor_opt.state and second.critic_opt.state)
        args.reset_entropy=args.reset_optimizers=True
        with closing(self.trainer(cfg)) as reset:
            runner.restore(reset,args)
            self.assertIsNone(reset.entropy_ctrl.target_entropy)
            self.assertFalse(reset.actor_opt.state or reset.critic_opt.state)

    def test_entropy_target_not_recalibrated_after_restore(self):
        args=self.args("--kl-coef","0")
        cfg,_,_,_,_=exp.prepare(args)
        with closing(self.trainer(cfg)) as tr:
            tr.entropy_ctrl.maybe_calibrate_target(3.7)
            tr.entropy_ctrl.lr_alpha=.11
            tr.save_checkpoint(self.out/"saved.pt")
            cfg.init_ckpt=str(self.out/"saved.pt")
        cfg.entropy_ref_ckpt=str(self.prev)
        with closing(self.trainer(cfg)) as tr:
            runner.restore(tr,args)
            with patch.object(tr.teachers,"_get",side_effect=AssertionError("unexpected calibration")):
                m=tr.step_update()
            self.assertAlmostEqual(m["target_entropy"],3.7*.78)
            self.assertEqual(tr.entropy_ctrl.lr_alpha,.11)
            self.assertEqual(m["kl_grad_norm"],0.)

    def test_secondary_only_on_explicit_opt_in(self):
        with closing(self.trainer(kl_coef=0.,secondary_kl_teacher_ckpt=str(self.prev),
                                  secondary_kl_coef=.02)) as tr:
            self.assertIsNone(tr.teachers.primary)
            m=tr.step_update()
            self.assertGreater(m["secondary_forward_kl"],0.)
            self.assertEqual(m["forward_kl"],0.)
            self.assertAlmostEqual(m["kl_regularizer"],.02*m["secondary_forward_kl"],places=6)
            self.assertFalse(tr.teachers.primary_states)
            self.assertTrue(tr.teachers.secondary_states)


if __name__=="__main__":
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
