"""统一开战入口。目录展示、命令预览和桥接诊断只依赖标准库。"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from suika_vnext.live_catalog import bridge_report, check_bridge_dir, model_kind, model_listing


def build_parser():
    parser = argparse.ArgumentParser(description="Suika V-Next 开战中心")
    parser.add_argument("--non-interactive", action="store_true", help="不提示输入，省略模式时只列出模型")
    parser.add_argument("--dry-run", action="store_true", help="打印命令，不启动客户端")
    parser.add_argument("--mode", choices=["local","netplay","duel","check"])
    parser.add_argument("--model", default="champion")
    parser.add_argument("--side", type=int, choices=[0,1], default=1)
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--reaction-frames", type=int, choices=range(31), default=0, metavar="0..30",
                        help="本地或网战时延迟对手观测的帧数")
    start = parser.add_mutually_exclusive_group()
    start.add_argument("--attach-only", dest="launch", action="store_false")
    start.add_argument("--launch-game", dest="launch", action="store_true")
    parser.set_defaults(launch=None)
    parser.add_argument("--game-dir", type=Path, default=Path(os.environ.get("SOKU_GAME_DIR", ROOT/"runtime_gui")).resolve())
    parser.add_argument("--p1", default="champion")
    parser.add_argument("--p2", default="yidhar")
    parser.add_argument("--swap-sides", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--matches", type=int, default=0)
    return parser


def build_command(args):
    prefix = [sys.executable, "-B", "-u"]
    if args.mode == "duel":
        if args.reaction_frames:
            raise ValueError("双 AI 观战不支持反应帧设置")
        cmd = prefix + [str(ROOT/"scripts/watch_duel.py")]
        for key in ("p1", "p2"):
            value = getattr(args, key)
            cmd += ["--"+key, value, "--"+key+"-kind", model_kind(value)]
        if not args.swap_sides:
            cmd.append("--no-swap-sides")
        return cmd + ["--matches", str(args.matches), "--game-dir", str(args.game_dir)]
    if args.mode not in ("local", "netplay"):
        raise ValueError("请选择本地、网战或观战模式")
    launch = args.launch if args.launch is not None else args.mode == "local"
    cmd = prefix + [str(ROOT/"scripts/play_live.py"), "--mode",args.mode,
                    "--launch-game" if launch else "--attach-only", "--backend","auto",
                    "--model",args.model,"--game-dir",str(args.game_dir),"--port","17023"]
    if args.mode == "local":
        cmd += ["--side", str(args.side)]
    if args.greedy:
        cmd.append("--greedy")
    if args.reaction_frames:
        cmd += ["--reaction-frames", str(args.reaction_frames)]
    return cmd


def listen_for_web_stop():
    """网页控制器专用。管道关闭时走现有 Ctrl+C 清理路径，普通命令行不读取 stdin。"""
    if os.environ.pop("SUIKA_WEB_CHILD", None) != "1":
        return False
    import _thread
    import threading

    def wait_for_close():
        try:
            os.read(0, 1)
        except OSError:
            return
        _thread.interrupt_main()

    threading.Thread(target=wait_for_close, daemon=True).start()
    return True


def execute(args):
    if args.mode == "check":
        result = check_bridge_dir(args.game_dir, mode="netplay")
        print(bridge_report(result))
        return 0 if result["ok"] else 1
    cmd = build_command(args)
    if args.dry_run:
        print(subprocess.list2cmdline(cmd))
        return 0
    return subprocess.run(cmd, cwd=ROOT).returncode


def ask(prompt, default):
    return input(f"{prompt} [{default}]  ").strip().strip('"') or default


def pick(prompt, default):
    while True:
        value = ask(prompt, default)
        if value in ("1","2"):
            return value
        print("请输入 1 或 2。")


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.mode:
        return execute(args)
    if args.non_interactive or args.dry_run:
        print(model_listing())
        return 0
    while True:
        print("\n  萃香  ·  Suika V-Next 开战中心\n"
              "  1  本地真人 vs AI\n"
              "  2  联机网战 · giuroll / SokuLauncher\n"
              "  3  双 AI 实机观战\n"
              "  4  检查客户端桥接（只读，按网战要求）\n"
              "  0  退出")
        choice = input("请选择  ").strip()
        if choice == "0":
            return 0
        if choice not in ("1","2","3","4"):
            continue
        opt = argparse.Namespace(**vars(args))
        opt.mode = {"1":"local","2":"netplay","3":"duel","4":"check"}[choice]
        if opt.mode == "check":
            opt.game_dir = Path(ask("th123.exe 所在目录", str(opt.game_dir)))
        else:
            print(model_listing(short=True, include_yidhar=opt.mode=="duel"))
            print("可输入别名、代号（例如 g20、exp20）或完整 .pt 路径，回车采用默认值。")
            if opt.mode == "duel":
                opt.p1 = ask("1P 模型", opt.p1)
                opt.p2 = ask("2P 模型", opt.p2)
                print("默认每场换边，按 Ctrl+C 结束观战。")
            else:
                opt.model = ask("模型", opt.model)
                if opt.mode == "local":
                    opt.side = int(pick("AI 席位  1 = 1P  2 = 2P", "2"))-1
                    opt.launch = True
                    opt.greedy = pick("采样  1 = 标准  2 = 贪婪", "1") == "2"
                else:
                    opt.launch = pick("网战  1 = 接入已打开客户端  2 = 启动项目 GUI", "1") == "2"
        try:
            if execute(opt):
                print("请根据以上提示检查后重试。")
        except KeyboardInterrupt:
            print("\n已返回开战中心。")
        except (OSError, ValueError) as exc:
            print(f"启动失败  {exc}")


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (KeyboardInterrupt, EOFError):
        print("\n已退出。")
