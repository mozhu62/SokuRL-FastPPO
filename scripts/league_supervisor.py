"""
Layer 4 (`scripts/league_supervisor.py`): watchdog that keeps `scripts/run_suika_league.py` running unattended.

  - Launches the league as a child process (stdout/stderr appended to `<out>/console.log`).
  - Child exits with code 0 (STOP file or generation limit reached)  -> supervisor exits 0.
  - Child crashes (non-zero exit)                                     -> restart after `--restart-delay` s;
    the league resumes from `<out>/league_state.json` + `active_learner/resume.pt`.
  - Child hangs (`<out>/heartbeat.txt` older than `--hang-timeout` s) -> child is killed, then restarted.
    Headless th123 children die with it (Job Object `KILL_ON_JOB_CLOSE`).
  - More than `--max-restarts-per-hour` crashes within one hour        -> writes `<out>/SUPERVISOR_GAVE_UP`
    and exits 3 (something is systematically broken; needs a human).

Every argument after `--` is forwarded verbatim to `run_suika_league.py` (`--out` is shared).
Stop everything gracefully: create `<out>/STOP`.
"""
from __future__ import annotations

import argparse
from collections import deque
import json
import os
from pathlib import Path
import subprocess
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LEAGUE_SCRIPT = PROJECT_ROOT / "scripts" / "run_suika_league.py"


def _log(path: Path, msg: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def main() -> int:
    p = argparse.ArgumentParser(description="Auto-restart + hang watchdog for run_suika_league.py")
    p.add_argument("--out", default=str(PROJECT_ROOT / "runs" / "league_suika_mirror_v1"))
    p.add_argument("--restart-delay", type=float, default=30.0)
    p.add_argument("--hang-timeout", type=float, default=900.0, help="Seconds without heartbeat before killing the child")
    p.add_argument("--startup-grace", type=float, default=600.0, help="Seconds after launch before hang checks start")
    p.add_argument("--max-restarts-per-hour", type=int, default=6)
    p.add_argument("--python", default=sys.executable)
    args, rest = p.parse_known_args()
    if rest and rest[0] == "--":
        rest = rest[1:]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sup_log = out / "supervisor.log"
    console = out / "console.log"
    stop_file = out / "STOP"
    heartbeat = out / "heartbeat.txt"
    (out / "supervisor.pid").write_text(str(os.getpid()), encoding="utf-8")

    crash_times: deque[float] = deque()
    launches = 0
    while True:
        if stop_file.is_file():
            _log(sup_log, "STOP file present -> supervisor exiting")
            return 0
        cmd = [args.python, "-B", str(LEAGUE_SCRIPT), "--out", str(out), *rest]
        launches += 1
        _log(sup_log, f"launch #{launches}: {json.dumps(cmd, ensure_ascii=False)}")
        t_launch = time.time()
        with open(console, "ab") as con:
            env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
            child = subprocess.Popen(cmd, stdout=con, stderr=subprocess.STDOUT, cwd=str(PROJECT_ROOT), env=env)
            (out / "league_child.pid").write_text(str(child.pid), encoding="utf-8")
            hung = False
            while child.poll() is None:
                time.sleep(10.0)
                now = time.time()
                if now - t_launch < args.startup_grace:
                    continue
                try:
                    last_beat = float(heartbeat.read_text(encoding="utf-8").strip())
                except (OSError, ValueError):
                    last_beat = t_launch
                if now - max(last_beat, t_launch) > args.hang_timeout:
                    _log(sup_log, f"no heartbeat for {now - max(last_beat, t_launch):.0f}s -> killing child pid={child.pid}")
                    hung = True
                    child.kill()
                    child.wait(timeout=60)
                    break
            rc = child.returncode

        if (rc == 0 and not hung) or stop_file.is_file():
            _log(sup_log, f"league exited (rc={rc}, stop={stop_file.is_file()}) -> supervisor exiting")
            return 0

        now = time.time()
        crash_times.append(now)
        while crash_times and now - crash_times[0] > 3600.0:
            crash_times.popleft()
        _log(sup_log, f"league {'HUNG' if hung else 'CRASHED'} rc={rc}; crashes in last hour = {len(crash_times)}")
        if len(crash_times) > args.max_restarts_per_hour:
            (out / "SUPERVISOR_GAVE_UP").write_text(
                f"{time.strftime('%Y-%m-%d %H:%M:%S')} {len(crash_times)} crashes within 1h; see console.log\n",
                encoding="utf-8",
            )
            _log(sup_log, "too many crashes -> giving up (SUPERVISOR_GAVE_UP written)")
            return 3
        time.sleep(args.restart_delay)


if __name__ == "__main__":
    raise SystemExit(main())
