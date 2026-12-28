"""P1 本地回归。真实分片格式、策略与优化器，不启动游戏。"""
import hashlib
import json
from pathlib import Path
import random
import struct
import sys
from importlib.util import find_spec
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import finetune_highcost_seed as seed, eval_highcost_sparring as exam
from suika_vnext import SuikaVNextConfig, SuikaPolicyVNext
from suika_vnext.data import highcost as hc, tbptt_loader as tb
from suika_vnext.data.dataset import PreparedMatchTBPTTMeta
from suika_vnext.data.types import SHARD_MAGIC
from suika_vnext.rl.decks import load_deck_file, validate_deck_20, SUIKA_PRO_DECKS
from suika_vnext.rl.ppo_trainer import RivalSpec, SuikaMirrorPPOTrainer
from suika_vnext.rl.league import SuikaMirrorLeagueCoordinator, SymmetricPayoffMatrix
from suika_vnext.rl.evaluation import PairedResults
from suika_vnext.training.checkpoint import load_bc_checkpoint, save_bc_checkpoint

DECKS = ROOT/"configs/high_cost_decks.json"


def shard(root, split, name, elo=2300, group=None):
    import pyarrow as pa
    p = root/split/"aa"/(name+".vnext.zst")
    p.parent.mkdir(parents=True, exist_ok=True)
    a = np.zeros((2400,2,13),dtype="<u2")
    c = np.full((2400,2,5),65535,dtype="<u2")
    c[:1300,0,0]=205
    c[50:1300,0,1]=0
    c[190:1300,0,2:4]=1
    c[1300:1700,0]=65535
    c[1700:2000,0]=[203,1,2,3,4]
    a[1300:1650,0,0]=605
    a[2000:2200,0,0]=603
    a[2270,0,0]=605  # 无首卡证据
    a[200:205,1,0]=605  # 非监督视角
    m=dict(split=split,match_id=name,group_key=group or name,p1_char=9,p2_char=9,p1_elo=elo,
           p2_elo=2300,stage1_sides=[0],stage2_sides=[0],segments=[[0,2350]])
    raw=a.tobytes()+c.tobytes()
    head=json.dumps(dict(meta=m,raw_bytes=len(raw),columns=[
        dict(name="c.p_u16",shape=a.shape,dtype="<u2",offset=0),
        dict(name="c.p_cards",shape=c.shape,dtype="<u2",offset=a.nbytes)])).encode()
    p.write_bytes(SHARD_MAGIC+struct.pack("<I",len(head))+head+bytes(pa.Codec("zstd").compress(raw)))


def fake_meta(block,side,*,K_val,stage):
    n=2400
    t={k:np.zeros((n,*shape),dtype=dtype) for k,shape,dtype in tb.TARGET_FIELD_SPECS}
    t["weight"][:]=1
    t["sup"][:]=True
    t["h_sup"][:]=True
    t["legal_spell"][:]=True
    t["reset_mask"][0]=True
    t["btn"][1299-K_val,5]=1
    g=np.arange(n)
    return PreparedMatchTBPTTMeta(block,side,n,g,g,g>=0,np.full(n,K_val),
                                  np.zeros((n,4,3)),g>=0,t)


def blank_input(meta,lo,hi):
    return {k:np.zeros((hi-lo,*shape),dtype=dtype) for k,shape,dtype in tb.INPUT_FIELD_SPECS}


class P1(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.data=self.root/"shards"
        self.index=self.root/"events.jsonl"

    def test_formats_and_strict_cards(self):
        decks=load_deck_file(DECKS)
        self.assertEqual(len(decks),2)
        for d in decks:
            self.assertEqual((d.count(203),d.count(205)),(4,4))
        for deck in SUIKA_PRO_DECKS:
            self.assertEqual(validate_deck_20(deck),deck)
        p=self.root/"list.txt"
        p.write_text("# cards\n"+", ".join(map(str,decks[0]))+"\n"+" ".join(map(str,decks[1])),encoding="utf-8-sig")
        self.assertEqual(load_deck_file(p),decks)
        for value in [decks, decks[0], {"a":decks[0]}]:
            p.write_text(json.dumps(value))
            self.assertEqual(load_deck_file(p)[0],decks[0])
        for bad in [-1,21,99,112,199,209,210,211,213,False,1.5,"200",205]:
            with self.subTest(card=bad),self.assertRaises(ValueError):
                validate_deck_20([bad,*decks[0][1:]])
        self.assertRaises(ValueError,validate_deck_20,decks[0][1:])

    def test_index_stages_and_leakage(self):
        if find_spec("pyarrow") is None:
            self.skipTest("需要安装 pyarrow")
        shard(self.data,"train","s4")
        shard(self.data,"train","s2",2050)
        shard(self.data,"val","valid")
        stats=hc.build_index(self.data,self.index)
        self.assertEqual(stats["train/205/cast"],1)
        self.assertEqual(stats["train/203/cast"],1)
        rows=[json.loads(line) for line in self.index.read_text().splitlines()]
        growth=next(r for r in rows if r["kind"]=="save" and r["card"]==205)
        self.assertLess(growth["window"][2],growth["cast"]-720)
        self.assertIn("hold",{r["kind"] for r in rows})
        hc.build_index(self.data,self.index,2)
        groups=hc.read_index(self.index,self.data)
        self.assertEqual({e.match_id for e in groups["train",205].entries},{"s4","s2"})
        self.assertEqual({e.match_id for e in groups["val",205].entries},{"valid"})
        self.assertEqual(len(groups["train",0].entries),1)
        before=self.index.read_bytes()
        shard(self.data,"val","leak",group="s4")
        self.assertRaises(ValueError,hc.build_index,self.data,self.index)
        self.assertEqual(self.index.read_bytes(),before)

    def test_warmup_and_k(self):
        idx=NS(stage=3,importance_sample_weights=True,split="train")
        entry=tb.PerspectiveEntry("f","mid",0,9,1.,(1108,1172,1900))
        block=NS(meta=dict(split="train",match_id="mid"))
        with patch.object(tb,"prepare_match_tbptt_meta",fake_meta):
            meta=tb._prepare_entry(block,entry,3,idx)
            self.assertEqual(meta.g_me[0],1108)
            self.assertTrue(meta.targets["reset_mask"][0])
            self.assertTrue((meta.targets["weight"][:64]==0).all())
            self.assertTrue((meta.targets["weight"][64:]==1).all())
            self.assertEqual(meta.targets["btn"][1296-1108,5],1)
            self.assertTrue(meta.targets["legal_spell"].all())
            block.meta["split"]="val"
            self.assertRaises(RuntimeError,tb._prepare_entry,block,entry,3,idx)

    def test_two_step_checkpoint_and_frozen_registration(self):
        if find_spec("pyarrow") is None:
            self.skipTest("需要安装 pyarrow")
        shard(self.data,"train","train")
        shard(self.data,"val","valid")
        hc.build_index(self.data,self.index)
        source=self.root/"best_calibrated.pt"
        net=SuikaPolicyVNext(SuikaVNextConfig())
        save_bc_checkpoint(source,net,torch.optim.AdamW(net.parameters()),step=10000,stage=3,
                           frames_seen=100,best_val_nll=2.,train_cfg={})
        before=hashlib.sha256(source.read_bytes()).digest()
        args=seed.arguments(["--steps","2","--device","cpu","--in-process","--val-steps","2",
            "--init",str(source),"--out",str(self.root/"bc_seed"),"--index",str(self.index),
            "--shards-root",str(self.data)])
        def block(path):
            p=Path(path)
            return NS(meta=dict(split=p.parent.parent.name,match_id=p.name.split(".")[0])),{}
        with patch.object(tb,"load_vnext_shard_zst",block),patch.object(tb,"prepare_match_tbptt_meta",fake_meta), \
             patch.object(tb,"assemble_match_tbptt_window",blank_input):
            best=seed.train(args)
        pkg=load_bc_checkpoint(best,expected_cfg=net.cfg)
        self.assertEqual(pkg["step"],2)
        self.assertEqual(pkg["frames_seen"],16384)
        self.assertEqual(pkg["train_cfg"]["seq_len"],256)
        self.assertEqual(pkg["train_cfg"]["slots"],[20,6,6])
        self.assertEqual(set(pkg["extra"]["val_nll"]),{"regular","203","205"})
        self.assertTrue(pkg["optimizer"]["state"])
        self.assertTrue((args.out/"ckpt_0000002.pt").exists())
        self.assertTrue(any(not torch.equal(v,pkg["model"][k]) for k,v in net.state_dict().items()))
        self.assertEqual(hashlib.sha256(source.read_bytes()).digest(),before)
        self.assertRaises(FileExistsError,seed.train,args)
        args.out=source.parent
        self.assertRaises(ValueError,seed.train,args)
        co=object.__new__(SuikaMirrorLeagueCoordinator)
        co.out_dir=self.root
        (self.root/"pool").mkdir()
        co.pool_path,co.payoff_path,co.state_path=(self.root/x for x in ["pool.json","payoff.json","state.json"])
        co.state={"gen":33}
        co.trainer=NS(model_cfg=net.cfg)
        co.pool=[RivalSpec(**{"rival_id":"main_g29","ckpt_path":"main.pt"})]
        co.payoff=SymmetricPayoffMatrix()
        spec=co.register_frozen_sparring("exp_highcost_v1",best,DECKS,
              results=[dict(opp_id="main_g29",wins=6,losses=10,matches=16)])
        saved=json.loads(co.pool_path.read_text())
        saved[-1]["deck_config"]="missing.json"
        self.assertEqual(RivalSpec(**saved[-1]).deck_pool,spec.deck_pool)
        self.assertIsNone(RivalSpec(**saved[0]).deck_pool)
        self.assertEqual(co.payoff.games.sum(),32)
        self.assertRaises(ValueError,co.register_frozen_sparring,"exp_highcost_v1",best,DECKS)

    def test_assignment_both_paths(self):
        trainer=object.__new__(SuikaMirrorPPOTrainer)
        trainer.rng=random.Random(12)
        trainer._forced_probe_rival=None
        trainer.cfg=NS(selfplay_prob=0.,anchor_prob=0.,rival_human_delay_prob=0.,native_delay_range=(4,2),
                       k_delay_choices=(0,),k_delay_probs=(1.,),env_boot_retries=1)
        trainer.rival_weights=[1.]
        slot=NS(worker_id=0,env=NS(reset=lambda **kw:kw))
        for cfg in [None,DECKS]:
            spec=RivalSpec("r","f",deck_config=cfg)
            trainer.rivals=trainer._rival_draws=[spec]
            for seat in (0,1):
                slot.matches_completed=seat
                a=trainer._sample_slot_assignment(slot,fixed_mode="pool_rival")
                py=trainer._reset_env_with_retry(slot,a)
                cpp=a.worker_request()
                for kw in (py,cpp):
                    self.assertNotIn(f"p{seat+1}_deck",kw)
                    other=f"p{2-seat}_deck"
                    if cfg:
                        self.assertIn(kw[other],spec.deck_pool)
                        self.assertEqual(py[other],cpp[other])
                    else:
                        self.assertNotIn(other,kw)

    def test_worker_restored_even_on_error(self):
        src=self.root/"worker18"
        (src/"profile").mkdir(parents=True)
        (src/".rl-worker.lock").write_bytes(b"0")
        (src/".vnext-worker-ready").touch()
        original=src/"profile/a.pf"
        original.write_bytes(b"original")
        contents=set(src.iterdir())
        with self.assertRaisesRegex(RuntimeError,"simulated"):
            with exam.isolated_copy(self.root,18) as temp:
                (temp/"worker18/profile/a.pf").write_bytes(b"new")
                raise RuntimeError("simulated")
        self.assertEqual(original.read_bytes(),b"original")
        self.assertEqual(contents,set(src.iterdir()))
        with self.assertRaises(ValueError),exam.isolated_copy(self.root,17):
            pass

    def test_metrics_denominators(self):
        ledger=PairedResults(2,0)
        for i in (0,1):
            special=exam.SpellStats()
            o=NS(is_new_round=False,is_new_match=False,active_battle=True,
                 raw_frame=NS(players=[NS(cards=(203,1,1,1,1))]*2),x_step={"card":np.array([[1,1,1]])},action_id=0)
            outcome=NS(obs=[NS(action_id=603)]*2,events=[NS(dealt=0)]*2,round_done=False)
            special.step([o,o],outcome,i)
            o.action_id=603
            outcome.events[i].dealt=350
            for _ in range(3):
                special.step([o,o],outcome,i)
            report=dict(active_frames=4,no_damage_frames=1,longest_no_damage=1,sides=[{},{}],
                        special=dict(special.totals),combat=[dict(cast_203=1,giant_net_hp=-5)]*2)
            ledger.finish(dict(pair=0,cand_side=i,retries=0),dict(behavior=report,p1_wins=2,p2_wins=0))
        summary=exam.summarize(ledger)
        self.assertEqual((summary["p1_win_rate"],summary["p2_win_rate"]),(1.,0.))
        s=summary["special"]
        self.assertEqual((s["throw_hit_rate"],s["throw_damage"],s["giant_net_hp"]),(1.,2100,-10))
        self.assertEqual(s["cast_203_rate"],1.)
        self.assertIsNone(s["cast_205_rate"])

    def test_paired_deck_retry_and_incomplete_exclusion(self):
        args=NS(seed=7,matches=4,retries=1)
        attempts=[]
        def fake(env,players,side,decks,seed):
            attempts.append((side,decks))
            if len(attempts) in (1,5,6):
                return dict(truncated=True)
            row=dict(active_frames=1,no_damage_frames=0,longest_no_damage=0,
                     sides=[{},{}],special={"rounds":1},combat=[{},{}])
            return dict(p1_wins=2,p2_wins=0,behavior=row)
        pool=load_deck_file(DECKS)
        with patch.object(exam,"play",fake),patch("builtins.print"):
            report=exam.evaluate(None,None,None,pool,args)
        self.assertEqual([s for s,_ in attempts],[0,0,1,0,1,1])
        self.assertEqual(attempts[0][1],attempts[2][1])
        self.assertEqual(attempts[-1][1][0],pool[1])
        self.assertEqual(report["matches"],2)
        self.assertEqual(report["incomplete_pairs"],1)
        self.assertEqual(report["special"]["counts"]["rounds"],2)


if __name__=="__main__":
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
