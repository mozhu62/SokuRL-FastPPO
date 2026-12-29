"""模拟 R02 暂停现场；所有危险路径都只运行在本地临时目录。"""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import repair_league_lineage as repair
from suika_vnext.rl.highcost_files import digest
from suika_vnext.rl.lineage_repair import encode, read, plan, trim_matrix
from suika_vnext.rl.payoff import SymmetricPayoffMatrix
from suika_vnext.rl.population import LE, ME, MAIN


class Rollback(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name).resolve()
        self.run=self.root/"league_suika_r_v1"
        self.backup=self.root/"backups"/"before"
        self.pool=self.run/"pool"
        self.pool.mkdir(parents=True)
        self.active=self.run/"active_learner"
        self.active.mkdir()
        self.log=self.run/"league_log.jsonl"
        self.state=self.run/"league_state.json"
        self.matrix=self.run/"payoff_matrix.json"
        (self.run/"STOP").touch()
        ids={"bc":0,"main_g00":0,"main_g42":42,"main_g52":52,"main_g53":53,
             "exp_highcost_v1":50,"main_r00":54,"main_r01":55}
        pool=[]
        for name,g in ids.items():
            p=self.pool/(name+".pt")
            p.write_bytes(name.encode())
            role="anchor" if name=="bc" else ("exploiter" if name.startswith("exp") else MAIN)
            pool.append(dict(rival_id=name,generation=g,role=role,ckpt_path=str(p),fixed_anchor=role=="anchor"))
        (self.run/"pool.json").write_bytes(encode(pool))
        (self.run/"CHAMPION.json").write_bytes(encode({"champion_id":"main_g42"}))
        (self.run/"CHAMPION_SUIKA_MIRROR.pt").write_bytes(b"main_g42")
        m=SymmetricPayoffMatrix(list(reversed(ids)))
        m.record_matches("main_g52","main_g00",wins_a=16,losses_a=0)
        m.record_matches("main_g52","main_g42",wins_a=2,losses_a=14)
        m.record_matches("main_r00","main_g53",wins_a=10,losses_a=6)
        m.record_matches("main_r01","main_r00",wins_a=6,losses_a=10)
        m.record_matches("main_g42","main_g00",wins_a=12,losses_a=4)
        self.matrix.write_bytes(encode(m.to_dict()))
        for g in (54,55,56):
            folder=self.run/"generations"/f"gen_{g}"
            folder.mkdir(parents=True)
            (folder/f"exp_r{g-54:02}_best.pt").write_bytes(b"best")
        for role in (MAIN,LE,ME):
            (self.active/f"{role}_resume.pt").write_bytes(role.encode())
        self.state.write_bytes(encode(dict(version=3,gen=56,agent_prefix="r",series_gen=2,phase=MAIN,role=MAIN,
           roles={MAIN:dict(agent_id="main_r02",generation=56,role_step=5),
                  ME:dict(agent_id="exp_r01",generation=55,role_step=2),
                  LE:dict(agent_id="exp_r00",generation=54,role_step=276,reset_next=False)},
           lineage={"main_r02":"main_r01","main_r01":"main_r00","main_r00":"seed_r","seed_r":None,
                    "main_g52":"main_g42","exp_r01":"bc","exp_r01:latest":"bc","exp_r00:latest":"bc"},
           direct={"exp_r01:latest":{},"exp_r00:latest":{"main_r01":{},"main_g42":{"matches":2,"wins":1}}},
           reset_history=[{"gen":i} for i in (54,55)],main_eval_panel=[1],nash_tried=[["a","b"]],
           parent="main_r01",live_pfsp={"main_g00":{}},base_role_step=4,learner_ckpt="partial",
           total_updates=109,total_frames_seen=1090,phase_frames=10,phase_updates=1)))
        self.rows=[dict(phase="start",state=dict(gen=54,total_updates=100,roles={MAIN:dict(role_step=0)}))]
        for g in (54,55):
            for j in range(4):
                u=100+(g-54)*4+j+1
                self.rows.append(dict(phase=MAIN if j<2 else "exploiter",gen=g,update=u,frames_seen=u*10,
                                      agent_id=("main" if j<2 else "exp")+f"_r{g-54:02}"))
            self.rows.append(dict(phase="gen_summary",gen=g))
        self.rows.extend([dict(phase="nash_fill",gen=55,pair=["main_g42","main_g00"],wins=12,losses=4),
                          dict(phase="main",gen=56,agent_id="main_r02",update=109,frames_seen=1090),
                          dict(phase="exit",state={"gen":56})])
        self.write_log()
        exams=[dict(cand_id=rid) for rid in ("main_r00","main_r01")]
        (self.run/"blind_exam_log.jsonl").write_text("".join(json.dumps(e)+"\n" for e in exams))
        (self.run/"blind_exam_summary.json").write_bytes(encode(dict(exams=exams)))

    def write_log(self):
        self.log.write_bytes(b"".join(json.dumps(r).encode()+b"\n" for r in self.rows))

    def repair(self,**kw):
        return repair.repair(self.run,self.backup,target=54,edits={"seed_r":"main_g52"},**kw)

    def change(self,fn):
        state=read(self.state)
        fn(state)
        self.state.write_bytes(encode(state))

    def test_prefork_reset_history_and_windows_bom(self):
        self.change(lambda st:st["reset_history"].extend([{"gen":51,"role":LE},{"role":ME}]))
        self.state.write_text(self.state.read_text(encoding="utf8"),encoding="utf-8-sig")
        writes,*_=plan(self.run,{"seed_r":"main_g52"},54)
        self.assertIn({"gen":51,"role":LE},json.loads(writes["league_state.json"])["reset_history"])

    def test_watcher_lock_and_plan_pin(self):
        from scripts import register_highcost_sparring as register
        pid=self.run/"blind_exam_watcher.pid"
        pid.write_text(str(os.getpid()),encoding="utf-8-sig")
        self.assertRaisesRegex(RuntimeError,"blind_exam",self.repair,dry_run=True)
        pid.unlink()
        with repair.paused_transaction(self.run):
            self.assertRaises(OSError,register.register,self.run,"exp_busy",None,None,[])
        before=self.repair(dry_run=True)
        self.assertGreater(before["space"]["backup_bytes"],0)
        log=self.run/"console.log"
        log.write_bytes(b"new")
        self.assertRaisesRegex(ValueError,"指纹",self.repair,expect_plan_sha256=before["plan_sha256"])
        self.assertFalse(self.backup.exists())
        log.unlink()
        self.repair(expect_plan_sha256=before["plan_sha256"])

    def test_wrong_series_number_rejected_before_backup(self):
        self.change(lambda st:st.pop("series_gen"))
        self.assertRaisesRegex(ValueError,"series_gen",self.repair)
        self.change(lambda st:st.update(series_gen=3))
        self.assertRaisesRegex(ValueError,"series_gen",self.repair)
        self.assertFalse(self.backup.exists())

    def test_space_and_temp_ownership(self):
        with patch.object(repair.shutil,"disk_usage") as usage:
            usage.return_value.free=1
            self.assertRaisesRegex(OSError,"空间不足",self.repair)
        self.assertFalse(self.backup.exists())
        collision=self.run/".test.123.tmp"
        collision.write_bytes(b"keep")
        self.assertRaises(FileExistsError,repair.replace_file,self.run/"test",b"new",123)
        self.assertEqual(collision.read_bytes(),b"keep")

    def test_later_le_history_and_stale_latest(self):
        self.change(lambda st:st.update(phase="exploiter",role=LE))
        self.assertRaisesRegex(ValueError,"LE",self.repair)
        self.change(lambda st:st.update(phase=MAIN,role=MAIN))
        self.rows.append(dict(phase="start",state=dict(gen=56,phase="exploiter",role=LE)))
        self.write_log()
        self.assertRaisesRegex(ValueError,"LE",self.repair)
        self.rows.pop()
        self.write_log()
        self.change(lambda st:st["reset_history"].append(dict(gen=55,role=LE)))
        self.assertRaisesRegex(ValueError,"LE",self.repair)
        self.change(lambda st:st["reset_history"].pop())
        self.rows.append(dict(phase="exploiter",gen=56,agent_id="exp_r00:latest",role=ME))
        self.write_log()
        self.assertRaisesRegex(ValueError,"LE",self.repair)

    def test_conflicting_counters_and_champion_copy(self):
        self.rows.append(dict(self.rows[1],frames_seen=300))
        self.write_log()
        self.assertRaisesRegex(ValueError,"update",self.repair)
        self.rows.pop()
        self.write_log()
        (self.run/"CHAMPION_SUIKA_MIRROR.pt").write_bytes(b"wrong")
        self.assertRaisesRegex(ValueError,"冠军",self.repair)
        self.assertFalse(self.backup.exists())

    def test_kept_reference_to_removed_generation(self):
        doc=self.run/"pool.json"
        rows=read(doc)
        rows[0]["ckpt_path"]="generations/gen_55/exp_r01_best.pt"
        doc.write_bytes(encode(rows))
        self.assertRaisesRegex(ValueError,"保留项",self.repair)

    def test_dry_run_and_verified_transaction(self):
        files=repair.inventory(self.run)
        result=self.repair(dry_run=True)
        self.assertEqual(result["next_main"],"main_r01")
        self.assertEqual(repair.inventory(self.run),files)
        self.assertFalse(self.backup.exists())
        cmd=[sys.executable,"-B","-c",
            "from scripts.repair_league_lineage import main;import sys;main();assert 'torch' not in sys.modules",
            "--league",str(self.run),"--backup-dir",str(self.backup),"--set-lineage","seed_r=main_g52",
            "--rollback-after-gen","54"]
        p=subprocess.run(cmd,cwd=ROOT,capture_output=True,timeout=30)
        self.assertEqual(p.returncode,0,p.stderr)
        self.assertEqual(repair.inventory(self.backup/"original"),files)
        audit=read(self.backup/"audit.json")
        self.assertEqual(audit["outputs_sha256"],repair.inventory(self.run)[0])
        self.assertEqual(audit["pfsp"],result["pfsp"])
        scores={r["rival_id"]:r["weight"] for r in result["pfsp"]["top10"]}
        self.assertGreater(scores["main_g42"],100*scores["main_g00"])
        state=read(self.state)
        self.assertEqual((state["gen"],state["series_gen"],state["phase"],state["parent"]),(55,1,MAIN,"main_r00"))
        self.assertEqual((state["total_updates"],state["total_frames_seen"],state["roles"][MAIN]["role_step"]),(104,1040,2))
        self.assertEqual(state["roles"][LE]["role_step"],276)
        self.assertNotIn(ME,state["roles"])
        self.assertFalse((self.active/f"{ME}_resume.pt").exists())
        self.assertEqual((self.active/"main_resume.pt").read_bytes(),b"main_r00")
        self.assertEqual((self.active/f"{LE}_resume.pt").read_bytes(),LE.encode())
        self.assertFalse((self.pool/"main_r01.pt").exists())
        self.assertEqual(state["lineage"]["seed_r"],"main_g52")
        self.assertEqual(state["direct"],{"exp_r00:latest":{"main_g42":{"matches":2,"wins":1}}})
        self.assertEqual(state["reset_history"],[{"gen":54}])
        self.assertFalse(state["nash_tried"] or state["live_pfsp"] or state["learner_ckpt"])
        for key in ("main_eval_panel","base_role_step"):
            self.assertNotIn(key,state)
        self.assertFalse(any(k in self.state.read_text() for k in ("main_r02","exp_r01","main_r01")))
        self.assertEqual([p.name for p in (self.run/"generations").iterdir()],["gen_54"])
        self.assertEqual(len(self.log.read_text().splitlines()),6)
        self.assertEqual(read(self.run/"blind_exam_summary.json")["exams"],[dict(cand_id="main_r00")])
        self.assertTrue((self.run/"STOP").exists())
        m=SymmetricPayoffMatrix.from_dict(read(self.matrix))
        self.assertNotIn("main_r01",m.agents)
        self.assertEqual(m.win_rate("main_g42","main_g00"),.5)
        self.assertAlmostEqual(m.win_rate("main_g52","main_g00"),16.5/17)
        self.assertEqual(files[0]["CHAMPION.json"],digest(self.run/"CHAMPION.json"))

    def test_pause_and_directory_guards(self):
        self.assertRaises(ValueError,repair.repair,self.run,self.run/"backup",target=54)
        self.backup.mkdir(parents=True)
        self.assertRaises(FileExistsError,self.repair)
        (self.run/"STOP").unlink()
        self.assertRaises(RuntimeError,self.repair)

    def test_reject_champion_and_missing_weights(self):
        champion=self.run/"CHAMPION.json"
        original=champion.read_bytes()
        champion.write_bytes(encode(dict(champion_id="main_r01")))
        self.assertRaises(ValueError,self.repair)
        champion.write_bytes(original)
        (self.pool/"main_r00.pt").unlink()
        self.assertRaises(ValueError,self.repair)
        self.assertFalse(self.backup.exists())

    def test_orphan_cycle_and_unknown(self):
        for edits in ({},{"seed_r":"main_r00"},{"seed_r":"main_r01"},{"missing":"main_g52"},
                      {"seed_r":"bc"},{"seed_r":"nope"}):
            with self.assertRaises(ValueError):
                repair.repair(self.run,self.backup,target=54,edits=edits)
        self.assertFalse(self.backup.exists())

    def test_unsafe_le_and_missing_log(self):
        self.change(lambda d:d["roles"][LE].update(generation=55))
        self.assertRaises(ValueError,self.repair)
        self.change(lambda d:d["roles"][LE].update(generation=54))
        del self.rows[2]
        self.write_log()
        self.assertRaises(ValueError,self.repair)
        self.assertFalse(self.backup.exists())

    def test_backup_corruption_and_failed_commit(self):
        original=repair.inventory(self.run)
        with patch.object(repair.shutil,"copyfile",return_value=None), self.assertRaises(ValueError):
            self.repair()
        self.assertFalse(self.backup.exists())
        self.assertEqual(original,repair.inventory(self.run))
        self.backup=self.root/"safe"
        replace=repair.os.replace
        def fail(src,dst):
            if Path(dst)==self.state:
                raise OSError("simulated")
            return replace(src,dst)
        with patch.object(repair.os,"replace",fail), self.assertRaisesRegex(OSError,"simulated"):
            self.repair()
        self.assertEqual(original,repair.inventory(self.run))
        self.assertFalse((self.run/repair.MARKER).exists())

    def test_interrupted_recovery_tamper(self):
        nested=self.run/"generations/gen_55/details/deeper"
        nested.mkdir(parents=True)
        (nested/"scores.json").write_bytes(b"{}")
        original=repair.inventory(self.run)
        replace=repair.os.replace
        def fail(src,dst):
            if Path(dst)==self.state:
                raise OSError("simulated")
            return replace(src,dst)
        with patch.object(repair,"recover",side_effect=OSError("interrupted")), \
                patch.object(repair.os,"replace",fail):
            self.assertRaises(OSError,self.repair)
        if not (self.run/repair.MARKER).exists():
            self.fail("没有留下可恢复的事务")
        backup=self.backup/"original/pool.json"
        raw=backup.read_bytes()
        backup.write_bytes(b"modified")
        self.assertRaises(ValueError,repair.repair,self.run,self.backup,recovery=True)
        backup.write_bytes(raw)
        champion=self.run/"CHAMPION.json"
        champion_raw=champion.read_bytes()
        champion.write_bytes(b"external")
        self.assertRaises(ValueError,repair.repair,self.run,self.backup,recovery=True)
        self.assertEqual(champion.read_bytes(),b"external")
        champion.write_bytes(champion_raw)
        # 目录清单与指纹一致即可恢复，不假定父目录先于子目录出现。
        manifest=self.backup/"audit.json"
        data=read(manifest)
        data["directories"].reverse()
        manifest.write_bytes(encode(data))
        ticket=self.run/repair.MARKER
        ticket.write_bytes(encode(dict(read(ticket),audit_sha256=digest(manifest))))
        repair.repair(self.run,self.backup,recovery=True)
        self.assertEqual(original,repair.inventory(self.run))

    def test_edit_only(self):
        old=digest(self.log)
        repair.repair(self.run,self.backup,edits={"seed_r":"main_g52"})
        self.assertEqual(read(self.state)["gen"],56)
        self.assertEqual(old,digest(self.log))
        self.assertTrue((self.pool/"main_r01.pt").exists())

    def test_seed_edit_keeps_immediate_parent_after_fork(self):
        def fresh(d):
            d.update(gen=54,series_gen=0,parent="seed_r",roles={MAIN:dict(agent_id="seed_r")},
                     learner_ckpt=str(self.active/"main_resume.pt"),
                     lineage={"main_r00":"seed_r","seed_r":None})
        self.change(fresh)
        repair.repair(self.run,self.backup,edits={"seed_r":"main_g52"})
        st=read(self.state)
        self.assertEqual(st["parent"],"seed_r")
        self.assertEqual(st["lineage"],{"main_r00":"seed_r","seed_r":"main_g52"})

    def test_current_generation_edit_changes_parent(self):
        repair.repair(self.run,self.backup,edits={"main_r02":"main_g52"})
        self.assertEqual(read(self.state)["parent"],"main_g52")

    def test_relative_plan_and_untouched_blind_files(self):
        log=self.run/"blind_exam_log.jsonl"
        summary=self.run/"blind_exam_summary.json"
        log.write_bytes(b'{"cand_id":"main_r00"}\r\n\r\n')
        summary.write_bytes(b'{"exams":[{"cand_id":"main_r00"}]}')
        before=[(p.stat().st_mtime_ns,p.read_bytes()) for p in (log,summary)]
        writes,*_=plan(Path(os.path.relpath(self.run)),{"seed_r":"main_g52"},54)
        self.assertTrue({log.name,summary.name}.isdisjoint(writes))
        self.repair()
        self.assertEqual(before,[(p.stat().st_mtime_ns,p.read_bytes()) for p in (log,summary)])

    def test_relative_plan_rejects_kept_reference_to_stale_file(self):
        p=self.run/"pool.json"
        rows=read(p)
        rows[0]["deck_config"]="pool/main_r01.pt"
        p.write_bytes(encode(rows))
        with self.assertRaisesRegex(ValueError,"保留项"):
            plan(Path(os.path.relpath(self.run)),{"seed_r":"main_g52"},54)

    def test_matrix_reversal_tolerance_and_games(self):
        event=dict(phase="nash_fill",pair=["a","b"],wins=12,losses=4)
        for delta,invalid in ((5e-10,False),(1e-6,True)):
            m=SymmetricPayoffMatrix(["a","b"])
            m.record_matches("a","b",wins_a=12,losses_a=4)
            m.games[0,1]+=delta
            if invalid:
                self.assertRaises(ValueError,trim_matrix,m,{"a","b"},[event])
            else:
                m.wins[0,1]+=delta
                trim_matrix(m,{"a","b"},[event])
                self.assertFalse(m.games.any() or m.wins.any())

    def test_le_interrupted_before_summary(self):
        for extra in (dict(role=LE,agent_id="exp_r02"),dict(agent_id="exp_r00"),
                      dict(agent_id="exp_r02"),dict(agent_id=LE)):
            with self.subTest(extra=extra):
                self.rows.append(dict(phase="exploiter",gen=56,update=110,**extra))
                self.write_log()
                with self.assertRaisesRegex(ValueError,"LE"):
                    self.repair()
                self.rows.pop()
        self.assertFalse(self.backup.exists())

    def test_backup_copy_failure_can_retry(self):
        before=repair.inventory(self.run)
        with patch.object(repair.shutil,"copyfile",side_effect=OSError("disk full")):
            with self.assertRaisesRegex(OSError,"disk full"):
                self.repair()
        self.assertFalse(self.backup.exists())
        self.assertEqual(repair.inventory(self.run),before)
        self.repair()
        self.assertEqual(repair.inventory(self.backup/"original"),before)

    def test_resume_matches_preview(self):
        from suika_vnext.rl import league
        from suika_vnext.rl.ppo_trainer import RivalSpec
        result=self.repair()
        cfg=league.SuikaLeagueConfig(str(self.run),str(self.pool/"bc.pt"),agent_prefix="r")
        with patch.object(league,"SuikaMirrorPPOTrainer") as factory:
            tr=factory.return_value
            tr.anchor_spec=RivalSpec("bc",cfg.anchor_ckpt,role="anchor",fixed_anchor=True)
            c=league.SuikaMirrorLeagueCoordinator(cfg)
            self.assertEqual((tr.update_idx,tr.frames_seen),(104,1040))
            mid=c._agent_id("main")
            self.assertEqual(mid,"main_r01")
            prev=c._latest_main(before_gen=c.state["gen"])
            start=c._start_role(MAIN,mid,prev)
            self.assertEqual(start.read_bytes(),b"main_r00")
            self.assertEqual(c.state["lineage"][mid],"main_r00")
            c._configure_main_opponents(mid,prev.rival_id)
            specs,weights=tr.set_opponent_distribution.call_args.args
            real={r.rival_id:w for r,w in zip(specs,weights) if not r.fixed_anchor}
            for row in result["pfsp"]["top10"]:
                self.assertAlmostEqual(real[row["rival_id"]],row["weight"],places=7)

    def test_missing_tail_and_corrupt_matrix(self):
        self.rows=[r for r in self.rows if r.get("update")!=104]
        self.write_log()
        self.assertRaises(ValueError,self.repair)
        matrix=read(self.matrix)
        matrix["games"][0][1]+=1
        self.matrix.write_bytes(encode(matrix))
        self.assertRaisesRegex(ValueError,"对称",self.repair)
        self.assertFalse(self.backup.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
