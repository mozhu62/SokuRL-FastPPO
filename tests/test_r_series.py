"""r 系列离线接棒回归。文件、对局与训练器均在本地临时环境中模拟。"""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import battle_web, blind_exam_watcher, fork_stage3_league as tool, run_suika_league
from suika_vnext import live_catalog as catalog
from suika_vnext.rl import league
from suika_vnext.rl.evaluation import PairedResults
from suika_vnext.rl.population import LE, MAIN, choose_main, resolve_lineage_root, guard_main_lineage
from suika_vnext.rl.ppo_trainer import RivalSpec


def write(path,data):
    path.write_text(json.dumps(data),encoding="utf8")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def snapshot(path):
    return {p.relative_to(path):(p.stat().st_mtime_ns,tool.digest(p))
            for p in path.rglob("*") if p.is_file()}


class SeriesTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name).resolve()
        self.src=self.root/catalog.LEAGUE
        self.dst=self.root/"runs/league_suika_r_v1"
        pool=self.src/"pool"
        pool.mkdir(parents=True)
        (self.src/"STOP").touch()
        learner=self.src/"active_learner"
        learner.mkdir()
        (learner/"main_resume.pt").write_bytes(b"old resume")
        (learner/"league_exploiter_resume.pt").write_bytes(b"le")
        self.seed=self.root/"final.pt"
        self.seed.write_bytes(b"verified P2")
        rows=[]
        for name,role,g in [("anchor_s4_bc","anchor",0),("main_g53",MAIN,53),
                            ("exp_highcost_v1","exploiter",50),("main_g52",MAIN,52)]:
            p=pool/(name+".pt") if g else self.root/"best_calibrated.pt"
            p.write_bytes(name.encode())
            row=dict(rival_id=name,role=role,ckpt_path=str(p),generation=g,fixed_anchor=not g)
            if role=="exploiter":
                d=pool/(name+"_decks.json")
                d.write_bytes((ROOT/"configs/high_cost_decks.json").read_bytes())
                row["deck_config"]=str(d)
            rows.append(row)
        (pool/"extra.pt").write_bytes(b"other")
        write(self.src/"pool.json",rows)
        pm=league.SymmetricPayoffMatrix([r["rival_id"] for r in rows])
        pm.record_matches("main_g53","main_g52",wins_a=10,losses_a=6)
        write(self.src/"payoff_matrix.json",pm.to_dict())
        write(self.src/"league_state.json",dict(gen=53,phase="exploiter",role=LE,phase_frames=42,
              roles={MAIN:dict(agent_id="main_g53"), LE:dict(agent_id="exp_g52",reset_next=True,role_step=52)},
              direct={"a":{}},registered_sparring={"exp_highcost_v1":{}},
              lineage={"main_g53":"main_g52"},nash_tried=[["a","b"]],live_pfsp={"x":{}}))
        write(self.src/"CHAMPION.json",dict(champion_id="main_g52",nash_expected_wr=.5))
        (self.src/tool.CHAMPION).write_bytes(b"main_g52")
        write(self.root/"experiment_meta.json",dict(inputs={"init":{"sha256":tool.digest(pool/"main_g52.pt")}}))

    def test_zero_torch_and_verified_copies(self):
        self.dst.mkdir()
        before=snapshot(self.src)
        p=subprocess.run([sys.executable,"-B","-c",
            "from scripts.fork_stage3_league import main;import sys;main();assert 'torch' not in sys.modules",
            "--source",str(self.src),"--target",str(self.dst),"--seed-main-ckpt",str(self.seed),"--inherit-le"],
            cwd=ROOT,timeout=20,capture_output=True)
        self.assertEqual(p.returncode,0,p.stderr)
        self.assertEqual(snapshot(self.src),before)
        state=read(self.dst/"league_state.json")
        self.assertEqual((state["agent_prefix"],state["gen"],state["series_gen"]),("r",54,0))
        self.assertEqual((state["role"],state["phase_frames"],state["nash_tried"]),(MAIN,0,[]))
        self.assertEqual(state["lineage"]["main_g53"],"main_g52")
        self.assertEqual(state["lineage"][state["lineage"]["main_r00"]],"main_g52")
        for field in ("direct","registered_sparring"):
            self.assertEqual(state[field],read(self.src/"league_state.json")[field])
        self.assertFalse(state["roles"][LE]["reset_next"])
        self.assertFalse((self.dst/"STOP").exists())
        self.assertEqual(Path(state["learner_ckpt"]).read_bytes(),self.seed.read_bytes())
        self.assertEqual((self.dst/"active_learner/league_exploiter_resume.pt").read_bytes(),b"le")
        for name in ("payoff_matrix.json","CHAMPION.json",tool.CHAMPION,"pool/extra.pt"):
            self.assertEqual((self.src/name).read_bytes(),(self.dst/name).read_bytes())
        for row in read(self.dst/"pool.json"):
            for field in ("ckpt_path","deck_config"):
                if row.get(field):
                    path=Path(row[field])
                    self.assertEqual(path.parent,self.dst/"pool")
                    self.assertTrue(path.is_file())
        meta=read(self.dst/"fork_meta.json")
        for rel,sha in meta["outputs_sha256"].items():
            self.assertEqual(tool.digest(self.dst/rel),sha)
        for src,sha in meta["inputs_sha256"].items():
            self.assertEqual(tool.digest(src),sha)
        (self.dst/"pool/main_g53.pt").write_bytes(b"isolated")
        self.assertEqual(snapshot(self.src),before)

    def test_fail_closed(self):
        self.assertRaises(ValueError,tool.fork,self.src,self.src/"inside")
        self.assertRaises(ValueError,tool.fork,self.src,self.dst,prefix="g")
        self.assertRaises(FileNotFoundError,tool.fork,self.src,self.dst,seed_main_ckpt=self.root/"missing.pt")
        self.assertFalse(self.dst.exists())
        self.assertFalse(list(self.dst.parent.glob(".fork-*")))
        (self.src/"STOP").unlink()
        self.assertRaises(RuntimeError,tool.fork,self.src,self.dst)
        state=tool.fork(self.src,self.dst,snapshot=True)
        self.assertEqual(Path(state["learner_ckpt"]).read_bytes(),b"old resume")
        self.assertNotIn(LE,state["roles"])
        self.assertRaises(FileExistsError,tool.fork,self.src,self.dst,snapshot=True)

    def test_bad_matrix(self):
        raw=read(self.src/"payoff_matrix.json")
        raw["agents"].pop()
        write(self.src/"payoff_matrix.json",raw)
        self.assertRaises(ValueError,tool.fork,self.src,self.dst)
        self.assertFalse(self.dst.exists())

    def test_fork_rejects_partial_or_mixed_sources(self):
        marker=self.src/".lineage-repair-pending.json"
        marker.touch()
        self.assertRaisesRegex(RuntimeError,"离线",tool.fork,self.src,self.dst)
        marker.unlink()
        meta=self.root/"experiment_meta.json"
        write(meta,dict(read(meta),status="prepared"))
        self.assertRaisesRegex(ValueError,"完成",tool.fork,self.src,self.dst,seed_main_ckpt=self.seed)
        (self.src/tool.CHAMPION).write_bytes(b"mismatch")
        self.assertRaisesRegex(ValueError,"冠军",tool.fork,self.src,self.dst)
        self.assertFalse(self.dst.exists())

    def test_duplicate_seed_fingerprint_requires_explicit_id(self):
        path=self.src/"pool/main_g53.pt"
        path.write_bytes((self.src/"pool/main_g52.pt").read_bytes())
        self.assertRaisesRegex(ValueError,"seed-ancestor",tool.fork,self.src,self.dst,seed_main_ckpt=path)
        st=tool.fork(self.src,self.dst,seed_main_ckpt=path,seed_ancestor="main_g52")
        self.assertEqual(st["parent"],"main_g52")

    def test_no_silent_guess_when_series_edge_missing(self):
        m=league.SymmetricPayoffMatrix(["main_g52","main_r00","exp_highcost_v1"])
        m.record_matches("main_g52","main_r00",wins_a=2,losses_a=2)
        mains={"main_g52","main_r00"}
        state=dict(role=MAIN,agent_prefix="r",gen=55,series_gen=1,lineage={"seed_r":"main_g52"})
        self.assertRaisesRegex(ValueError,"PFSP",guard_main_lineage,state,m,mains,"main_r00")
        state["lineage"]["main_r00"]="missing"
        self.assertRaisesRegex(ValueError,"PFSP",guard_main_lineage,state,m,mains,"main_r00")
        state["lineage"].update(main_r00="seed_r",main_r01="main_r00")
        self.assertRaisesRegex(ValueError,"parent",guard_main_lineage,state,m,mains,"main_g52")
        state["lineage"].update(seed_r="exp_highcost_v1",exp_highcost_v1="main_g52")
        self.assertRaisesRegex(ValueError,"Main",guard_main_lineage,state,m,mains,"main_r00")

    def test_resume_missing_parent_uses_own_edge_and_failed_load_closes_trainer(self):
        st=tool.fork(self.src,self.dst,seed_main_ckpt=self.seed)
        st.pop("parent")
        st["roles"][MAIN]["agent_id"]="main_r00"
        write(self.dst/"league_state.json",st)
        cfg=league.SuikaLeagueConfig(str(self.dst),"x",agent_prefix="r")
        with patch.object(league,"SuikaMirrorPPOTrainer") as trainer:
            trainer.return_value.anchor_spec=RivalSpec("anchor_s4_bc","bc")
            c=league.SuikaMirrorLeagueCoordinator(cfg)
            c._start_role(MAIN,"main_r00",c._latest_main())
            self.assertEqual(c.state["parent"],"seed_r")
            c.close()
            trainer.return_value.close.reset_mock()
            (self.dst/"active_learner/main_resume.pt").unlink()
            self.assertRaises(FileNotFoundError,league.SuikaMirrorLeagueCoordinator,cfg)
            trainer.return_value.close.assert_called_once()

    def test_legacy_experiment_bom(self):
        meta=self.root/"experiment_meta.json"
        meta.write_text(meta.read_text(encoding="utf8"),encoding="utf-8-sig")
        state=tool.fork(self.src,self.dst,seed_main_ckpt=self.seed)
        self.assertEqual(state["lineage"]["seed_r"],"main_g52")

    def test_resume_hash_and_trusted_id(self):
        meta=self.root/"experiment_meta.json"
        write(meta,dict(inputs={"init":{"sha256":"1"*64}},init_agent_id="main_g52"))
        state=tool.fork(self.src,self.dst,seed_main_ckpt=self.seed)
        self.assertEqual(state["lineage"]["seed_r"],"main_g52")
        audit=read(self.dst/"fork_meta.json")
        self.assertEqual((audit["lineage_anchor_main"],audit["seed_ancestor"]),("main_g52","main_g52"))
        write(meta,dict(inputs={"init":{"sha256":tool.digest(self.src/"active_learner/main_resume.pt")}}))
        state=tool.fork(self.src,self.root/"resume",seed_main_ckpt=self.seed)
        self.assertEqual(state["lineage"]["seed_r"],"main_g53")

    def test_seed_must_match_experiment_role_and_file(self):
        meta=self.root/"experiment_meta.json"
        original=read(meta)
        write(meta,dict(original,role=LE))
        with self.assertRaisesRegex(ValueError,"Main"):
            tool.fork(self.src,self.dst,seed_main_ckpt=self.seed,seed_ancestor="main_g52")
        other=self.root/"other.pt"
        other.write_bytes(b"unrelated")
        write(meta,original)
        self.assertRaises(ValueError,tool.fork,self.src,self.dst,seed_main_ckpt=other)
        write(meta,dict(original,final_sha256=tool.digest(other)))
        self.assertRaises(ValueError,tool.fork,self.src,self.dst,seed_main_ckpt=self.seed)
        state=tool.fork(self.src,self.dst,seed_main_ckpt=other)
        self.assertEqual(state["lineage"]["seed_r"],"main_g52")

    def test_unused_resume_not_in_fork_audit(self):
        write(self.root/"experiment_meta.json",dict(inputs={"init":{"sha256":"1"*64}}))
        tool.fork(self.src,self.dst,seed_main_ckpt=self.seed,seed_ancestor="main_g52")
        inputs=read(self.dst/"fork_meta.json")["inputs_sha256"]
        self.assertNotIn(str(self.src/"active_learner/main_resume.pt"),inputs)

    def test_new_main_no_parent_and_partial_state_fail_before_trainer(self):
        tool.fork(self.src,self.dst,seed_main_ckpt=self.seed)
        st=read(self.dst/"league_state.json")
        st.pop("parent")
        st.update(gen=55,series_gen=1,learner_ckpt=None,roles={MAIN:dict(agent_id="main_r00")})
        st["lineage"]["seed_r"]=None
        write(self.dst/"league_state.json",st)
        cfg=league.SuikaLeagueConfig(str(self.dst),"x",agent_prefix="r")
        with patch.object(league,"SuikaMirrorPPOTrainer") as factory:
            with self.assertRaisesRegex(ValueError,"PFSP"):
                league.SuikaMirrorLeagueCoordinator(cfg)
            factory.assert_not_called()
            for key in ("pool.json","payoff_matrix.json"):
                path=self.dst/key
                old=path.read_bytes()
                path.unlink()
                with self.assertRaisesRegex(ValueError,key):
                    league.SuikaMirrorLeagueCoordinator(cfg)
                path.write_bytes(old)
                factory.assert_not_called()

    def test_orphan_conflict_and_cycle(self):
        kwargs=dict(seed_main_ckpt=self.seed)
        self.assertRaises(ValueError,tool.fork,self.src,self.dst,seed_ancestor="main_g53",**kwargs)
        (self.root/"experiment_meta.json").unlink()
        with self.assertRaisesRegex(ValueError,"seed-ancestor"):
            tool.fork(self.src,self.dst,**kwargs)
        for bad in ("missing","exp_highcost_v1","anchor_s4_bc"):
            self.assertRaises(ValueError,tool.fork,self.src,self.dst,seed_ancestor=bad,**kwargs)
        old=read(self.src/"league_state.json")
        old["lineage"].update(alias="main_g52",loop="loop")
        write(self.src/"league_state.json",old)
        self.assertRaises(ValueError,tool.fork,self.src,self.dst,seed_ancestor="loop",**kwargs)
        self.assertFalse(self.dst.exists())
        state=tool.fork(self.src,self.dst,seed_ancestor="alias",**kwargs)
        self.assertEqual(state["lineage"]["seed_r"],"alias")
        self.assertEqual(read(self.dst/"fork_meta.json")["lineage_anchor_main"],"main_g52")
        orphan=tool.fork(self.src,self.root/"orphan",allow_orphan_seed=True,**kwargs)
        self.assertIs(orphan["allow_orphan_seed"],True)
        self.assertIsNone(orphan["lineage"]["seed_r"])

    def test_guard_through_already_known_r00(self):
        matrix=league.SymmetricPayoffMatrix(["main_r00","main_g52"])
        mains=set(matrix.agents)
        state=dict(role=MAIN,lineage={"main_r00":"seed_r","seed_r":None})
        guard_main_lineage(state,matrix,mains,"main_r00")
        matrix.record_matches("main_r00","main_g52",wins_a=4,losses_a=2)
        self.assertRaises(ValueError,guard_main_lineage,state,matrix,mains,"main_r00")
        guard_main_lineage(dict(state,allow_orphan_seed=True),matrix,mains,"main_r00")
        guard_main_lineage(dict(state,role=LE),matrix,mains,"other")
        state["lineage"]["seed_r"]="main_g52"
        guard_main_lineage(state,matrix,mains,"main_r00")
        state["direct"]={"agent":{"main_g52":{"matches":2,"wins":1}}}
        guard_main_lineage(state,matrix,mains,"agent")
        self.assertRaises(ValueError,guard_main_lineage,state,matrix,mains,"missing")
        state["lineage"]["main_g52"]="main_r00"
        self.assertRaises(ValueError,resolve_lineage_root,state["lineage"],"main_r00",mains)

    def test_damaged_state_blocks_before_pfsp(self):
        tool.fork(self.src,self.dst,seed_main_ckpt=self.seed)
        st=read(self.dst/"league_state.json")
        st["lineage"]["seed_r"]=None
        write(self.dst/"league_state.json",st)
        cfg=league.SuikaLeagueConfig(str(self.dst),"x",agent_prefix="r")
        with patch.object(league,"SuikaMirrorPPOTrainer") as trainer:
            trainer.return_value.anchor_spec=RivalSpec("anchor_s4_bc","bc")
            with self.assertRaisesRegex(ValueError,"PFSP"):
                league.SuikaMirrorLeagueCoordinator(cfg)
            trainer.assert_not_called()
            st["lineage"].pop("main_r00")
            st["lineage"]["seed_r"]="main_g52"
            write(self.dst/"league_state.json",st)
            with self.assertRaisesRegex(ValueError,"PFSP"):
                league.SuikaMirrorLeagueCoordinator(cfg)
            st.pop("series_gen")
            write(self.dst/"league_state.json",st)
            with self.assertRaisesRegex(ValueError,"series_gen"):
                league.SuikaMirrorLeagueCoordinator(cfg)
            trainer.assert_not_called()

    def test_prefix_cli_and_resume_guard(self):
        parser=run_suika_league.build_parser()
        self.assertEqual(run_suika_league.build_config(parser.parse_args([])).agent_prefix,"g")
        for value in ("","R","rr","3","r/","汉"):
            self.assertRaises(ValueError,league.SuikaLeagueConfig,"d","a",agent_prefix=value)
        tool.fork(self.src,self.dst)
        args=parser.parse_args(["--out",str(self.dst),"--agent-prefix","r"])
        self.assertEqual(Path(run_suika_league.build_config(args).anchor_ckpt),self.dst/"pool/anchor_s4_bc.pt")
        with patch.object(league,"SuikaMirrorPPOTrainer") as trainer:
            self.assertRaises(ValueError,league.SuikaMirrorLeagueCoordinator,league.SuikaLeagueConfig(str(self.dst),"x"))
            self.assertRaises(ValueError,league.SuikaMirrorLeagueCoordinator,
                              league.SuikaLeagueConfig(str(self.src),"x",agent_prefix="r"))
            trainer.assert_not_called()

    def test_main_and_exploiter_across_restarts(self):
        before=snapshot(self.src)
        tool.fork(self.src,self.dst,seed_main_ckpt=self.seed,inherit_le=True)
        for name in ("pool.json","league_state.json","payoff_matrix.json"):
            p=self.dst/name
            p.write_text(p.read_text(encoding="utf8"),encoding="utf-8-sig")
        self.assertEqual(blind_exam_watcher.discover_exam_candidates(self.dst/"pool"),[])
        cfg=league.SuikaLeagueConfig(str(self.dst),str(self.dst/"pool/anchor_s4_bc.pt"),
            agent_prefix="r",main_phase_frames=0,exploiter_max_frames=1,nash_pair_budget=0,
            eval_pairs=1,recheck_pairs=1,exploiter_schedule="3:1")
        loaded=[]
        def load(path,**kw):
            loaded.append(Path(path).read_bytes())
        def save(path,*,extra):
            Path(path).write_bytes(extra["agent_id"].encode())
        def evaluate(a,b,n_pairs):
            results=PairedResults(2*n_pairs,0)
            for i in range(2*n_pairs):
                results.finish(dict(pair=i//2,cand_side=i%2,retries=0),dict(p1_wins=2,p2_wins=0,frames=40))
            return dict(cand_id=a.rival_id,opp_id=b.rival_id,**results.summary())
        with patch.object(league,"SuikaMirrorPPOTrainer") as trainer, redirect_stdout(io.StringIO()):
            t=trainer.return_value
            t.anchor_spec=RivalSpec("anchor_s4_bc",cfg.anchor_ckpt,role="anchor",fixed_anchor=True)
            t.reset_learner_to_checkpoint.side_effect=load
            t.save_checkpoint.side_effect=save
            t.evaluate_symmetric_bo3.side_effect=evaluate
            c=league.SuikaMirrorLeagueCoordinator(cfg)
            self.assertEqual(c._latest_main(before_gen=54).rival_id,"main_g53")
            c._run_main_phase()
            self.assertEqual(loaded,[b"verified P2"])
            c=league.SuikaMirrorLeagueCoordinator(cfg)
            self.assertEqual(c._run_main_eval()["main_id"],"main_r00")
            self.assertEqual(c.state["role"],LE)
            c.state["phase_frames"]=1
            c._run_exploiter_phase()
            self.assertEqual(loaded[-1],b"le")
            self.assertTrue((self.dst/"pool/exp_r00.pt").exists())
            c=league.SuikaMirrorLeagueCoordinator(cfg)
            self.assertEqual((c.state["gen"],c.state["series_gen"]),(55,1))
            self.assertEqual(c._latest_main(before_gen=55).rival_id,"main_r00")
            c._run_main_phase()
            self.assertEqual(loaded[-1],b"main_r00")
            self.assertEqual(c.state["lineage"]["main_r01"],"main_r00")
            self.assertEqual(c._spec_by_id("main_r01").generation,55)
            mains=[r for r in c.pool if r.role==MAIN]
            tied=[1/len(mains)]*len(mains)
            self.assertEqual(choose_main(mains,[r.rival_id for r in mains],tied,tied,None)[0].rival_id,"main_r01")
        self.assertEqual(snapshot(self.src),before)

    def test_catalog_and_blind_filter(self):
        tool.fork(self.src,self.dst)
        for name in ("main_r00","main_r01","exp_r00","main_r05"):
            (self.dst/"pool"/(name+".pt")).write_bytes(b"r")
        for alias,relative in (("r:champion",tool.CHAMPION),("r00","pool/main_r00.pt"),
                     ("main_r00","pool/main_r00.pt"),("exp_r00","pool/exp_r00.pt"),
                     ("r:v1:main_r01","pool/main_r01.pt"),("r:latest","pool/main_r05.pt")):
            self.assertEqual(catalog.resolve_model(alias,self.root),self.dst/relative)
        self.assertEqual(catalog.resolve_model("champion",self.root),self.src/tool.CHAMPION)
        self.assertEqual(catalog.resolve_model("latest",self.root),self.src/"pool/main_g53.pt")
        cmd,label=battle_web.command_for(dict(mode="local",model="r00"),self.root)
        self.assertIn(str(self.dst/"pool/main_r00.pt"),cmd)
        self.assertIn("[r]",label)
        names=[r["alias"] for r in battle_web.model_list(self.root)["extra_models"]]
        self.assertEqual(names[0],"r:v1:champion")
        self.assertNotIn("r:v1:main_g53",names)
        pending=blind_exam_watcher.discover_exam_candidates(self.dst/"pool")
        self.assertEqual([p[1] for p in pending],["main_r00","main_r05"])
        newer=self.root/"runs/league_suika_r_v10/pool"
        newer.mkdir(parents=True)
        (newer/"main_r00.pt").touch()
        self.assertEqual(catalog.resolve_model("r00",self.root),newer/"main_r00.pt")
        self.assertEqual(catalog.resolve_model("r:v1:main_r00",self.root),self.dst/"pool/main_r00.pt")


if __name__ == "__main__":
    unittest.main(verbosity=2)
