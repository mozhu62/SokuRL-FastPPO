"""实机模型目录和客户端检查。只用标准库，列出模型、检查配置时不初始化推理引擎。"""
from __future__ import annotations

import configparser
import hashlib
import json
import os
import posixpath
from pathlib import Path
import re
import subprocess
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[1]
LEAGUE = Path("runs/league_suika_mirror_v1")
BC = Path("runs/bc_v1_curriculum/s4/best_calibrated.pt")
STAGE2 = Path("runs/bc_v1_curriculum/stage2/best_calibrated.pt")
CHAMPION = "CHAMPION_SUIKA_MIRROR.pt"
YIDHAR = Path(os.environ.get("SOKU_BLIND_OPPONENT_CKPT", Path(__file__).resolve().parents[1]/"external/yidhar_b88.pt"))
MODEL_PATTERN = re.compile(r"((?:main|exp)_[gr])(\d+)", re.I)


def bridge_game_dir(port: int) -> Path | None:
    """只认目标端口的服务端进程，避免把并行运行的训练客户端当作网战窗口。"""
    if os.name != "nt" or not 1 <= port <= 65535:
        return None
    query = """
    [Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
    $owners = Get-NetTCPConnection -LocalPort ([int]$env:VNEXT_BRIDGE_PORT) -ErrorAction Stop |
        Where-Object { $_.State -in 'Listen','Established' } |
        Select-Object -ExpandProperty OwningProcess -Unique
    foreach ($owner in $owners) {
        $p = Get-Process -Id $owner -ErrorAction SilentlyContinue
        if ($p.ProcessName -eq 'th123' -and $p.Path) { $p.Path }
    }
    """
    try:
        out = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", query],
            env=dict(os.environ, VNEXT_BRIDGE_PORT=str(port)), capture_output=True,
            encoding="utf-8", timeout=5, check=True, creationflags=subprocess.CREATE_NO_WINDOW,
        )
        paths = {Path(p.strip()) for p in out.stdout.splitlines() if p.strip()}
        if len(paths) == 1:
            exe = paths.pop()
            if exe.name.lower() == "th123.exe" and exe.is_absolute() and exe.is_file():
                return exe.resolve().parent
    except (OSError, subprocess.SubprocessError, UnicodeError):
        pass
    return None


def giuroll_delay(game_dir: Path | None) -> int | None:
    """只读网战配置。拒绝继承 DEFAULT 或接管回放时的延迟。"""
    if game_dir is None:
        return None
    for rel in ("modules/giuroll/giuroll.ini", "giuroll/giuroll.ini", "giuroll.ini"):
        path = Path(game_dir) / rel
        try:
            raw = path.read_bytes()
            encoding = "utf-16" if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
            ini = configparser.ConfigParser(interpolation=None, inline_comment_prefixes=(";", "#"),
                                             default_section="__unused__", strict=False)
            ini.read_string(raw.decode(encoding, errors="replace"))
            section = next((s for s in ini.sections() if s.casefold() == "netplay"), None)
            if section is not None:
                return min(4, max(0, ini.getint(section, "default_delay")))
        except FileNotFoundError:
            continue
        except (OSError, ValueError, configparser.Error):
            return None
        return None
    return None


def champion_info(root=ROOT):
    return champion_info_for_dir(Path(root)/LEAGUE)


def champion_info_for_dir(directory):
    try:
        info = json.loads((directory/"CHAMPION.json").read_text(encoding="utf-8-sig"))
        return info if isinstance(info, dict) else {}
    except (ValueError, OSError):
        return {}


def champion_label(root=ROOT):
    info = champion_info(root)
    score = info.get("nash_expected_wr")
    wr = f" · Nash {score:.1%}" if isinstance(score, (int, float)) else ""
    return f"{info.get('champion_id') or '代数未知'}{wr}"


def pool_models(root=ROOT):
    found = []
    for path in (Path(root)/LEAGUE/"pool").glob("*.pt"):
        m = MODEL_PATTERN.fullmatch(path.stem)
        if m and path.is_file():
            found.append((int(m[2]), m[1].lower(), path))
    return sorted(found, key=lambda t: (-t[0], t[1] != "main_g", t[2].name))


class CatalogModel(NamedTuple):
    alias: str
    label: str
    path: Path
    short: str = ""


def extra_models(root=ROOT):
    """只枚举可发布的文件。分支输入、训练断点与旧池的代号互不覆盖。"""
    runs = Path(root)/"runs"
    rows = []
    def add(alias, label, path, short=""):
        if path.is_file() and path.resolve().is_relative_to(runs.resolve()):
            rows.append(CatalogModel(alias, label, path, short))

    def milestones(base, series=""):
        directory = base/"milestones"
        prefix = series + ":" if series else ""
        registry = directory/"registry.json"
        active = None
        if registry.is_file():
            try:
                data = json.loads(registry.read_text(encoding="utf-8-sig"))
                active = data.get("active") if isinstance(data,dict) else None
                entries = data.get("entries") if isinstance(data,dict) else None
            except (OSError, ValueError):
                entries = None
            if isinstance(entries,dict):
                for key, item in entries.items():
                    if not isinstance(item,dict) or not isinstance(item.get("checkpoint"),str):
                        continue
                    path = directory/item["checkpoint"]
                    if not path.resolve().is_relative_to(directory.resolve()):
                        continue
                    tag = "（当前教师）" if key == active else ""
                    add(f"milestone:{prefix}{key}", f"[里程碑] {prefix}{key}{tag}", path, key)
        else:
            for path in sorted(directory.glob("*/model.pt")):
                key = path.parent.name
                add(f"milestone:{prefix}{key}", f"[里程碑] {prefix}{key}", path, key)
        for path in sorted(directory.glob("*.pt")):
            add(f"milestone:{prefix}{path.stem}", f"[里程碑] {prefix}{path.stem}", path, path.stem)

    # 系列短名优先指向最新版本。只列本系列新模型，继承的 g 历史池不重复展示。
    def version_key(base):
        ver = base.name.removeprefix("league_suika_r_")
        return (int(ver[1:]) if re.fullmatch(r"v\d+",ver) else -1, ver)

    for base in sorted(runs.glob("league_suika_r_*"), key=version_key, reverse=True):
        version = version_key(base)[1]
        if not version:
            continue
        prefix = f"r:{version}:"
        current = champion_info_for_dir(base).get("champion_id")
        tag = f"（{current}）" if current else ""
        add(prefix+"champion", f"[r] {version} 冠军{tag}", base/CHAMPION)
        models = []
        for path in (base/"pool").glob("*.pt"):
            match = MODEL_PATTERN.fullmatch(path.stem)
            if match and match[1].lower().endswith("_r"):
                models.append((-int(match[2]), match[1].lower() != "main_r", path))
            elif not match and path.stem.startswith("exp_"):
                models.append((1, True, path))
        for _, _, path in sorted(models):
            add(prefix+path.stem, f"[r] {version} {path.stem}", path)
        milestones(base, f"r:{version}")
    milestones(runs)
    milestones(Path(root)/LEAGUE, "mirror")
    for path in sorted((runs/"stage3_trials").glob("*/final.pt"),
                       key=lambda p: p.stat().st_mtime_ns, reverse=True):
        key = path.parent.name
        add("s3:"+key, "[S3] "+key, path, key)
    for path in sorted((Path(root)/LEAGUE/"pool").glob("exp_*.pt")):
        if not MODEL_PATTERN.fullmatch(path.stem):
            add(path.stem, "[专项] "+path.stem, path)
    for base in sorted(runs.glob("league_suika_s3_*"), reverse=True):
        series = base.name.removeprefix("league_suika_s3_")
        if not series:
            continue
        milestones(base, series)
        info = champion_info_for_dir(base)
        tag = f"（{info['champion_id']}）" if info.get("champion_id") else ""
        add(f"s3:{series}:champion", f"[S3] {series} 冠军{tag}", base/CHAMPION)
        def order(path):
            match = MODEL_PATTERN.fullmatch(path.stem)
            return (-int(match[2]) if match else 0, path.name)
        for path in sorted((base/"pool").glob("*.pt"), key=order):
            if MODEL_PATTERN.fullmatch(path.stem) or path.stem.startswith("exp_"):
                tag = "S3" if MODEL_PATTERN.fullmatch(path.stem) else "专项"
                add(f"s3:{series}:{path.stem}", f"[{tag}] {series} {path.stem}", path)
    return rows


def extra_model(alias, root=ROOT):
    name = alias.casefold()
    rows = extra_models(root)
    matches = [r for r in rows if r.alias.casefold() == name]
    if not matches:
        ref = re.fullmatch(r"(?:r:)?(r|main_r|exp_r)(\d+)", name)
        if ref:
            role = "exp_r" if ref[1] == "exp_r" else "main_r"
            name = f"r:{role}{int(ref[2]):02d}"
        if name.startswith("r:") and name.count(":") == 1:
            key = name[2:]
            for row in rows:
                if not row.alias.startswith("r:"):
                    continue
                label = row.alias.rsplit(":", 1)[-1].casefold()
                if label == key or (key == "latest" and label.startswith("main_r")):
                    return row
    if not matches and name.startswith("milestone:"):
        matches = [r for r in rows if r.alias.startswith("milestone:") and
                   r.short.casefold() == name.removeprefix("milestone:")]
    if not matches:
        matches = [r for r in rows if r.short and r.short.casefold() == name]
    if len(matches) != 1:
        raise ValueError(f"无法唯一识别模型 {alias!r}，可用 --list-models 查询完整代号")
    selected = matches[0]
    # 列表刷新时不读取大权重，选中已登记里程碑后再核验快照与独立验收报告。
    if selected.alias.startswith("milestone:") and selected.path.name == "model.pt":
        from .rl.milestones import MilestoneRegistry
        reg = MilestoneRegistry(selected.path.parents[2])
        if reg.path.is_file():
            item = reg.read()["entries"].get(selected.short)
            if not item or reg._verify(item).resolve() != selected.path.resolve():
                raise ValueError("里程碑记录发生变化，请刷新列表")
    return selected


def resolve_model(alias="champion", root=ROOT):
    root = Path(root)
    raw = str(alias).strip().strip('"')
    name = raw.lower()
    if name.endswith(".pt"):
        return Path(raw).expanduser()
    if name in ("bc", "s4", "stage3"):
        return root/BC if (root/BC).is_file() or not (root/STAGE2).is_file() else root/STAGE2
    if name in ("yidhar", "yidhar_b88"):
        return YIDHAR
    if name in ("champion", "latest"):
        champion = root/LEAGUE/CHAMPION
        if name == "champion" and champion.is_file():
            return champion
        latest = next((path for _, tag, path in pool_models(root) if tag == "main_g"), None)
        if latest:
            return latest
        if name == "latest":
            raise FileNotFoundError("未找到任何 main_gXX.pt")
        return resolve_model("bc",root)
    m = re.fullmatch(r"(main_g|g|exp_g|exp)(\d+)", name)
    if not m:
        return extra_model(raw, root).path
    tag = "exp_g" if m[1].startswith("exp") else "main_g"
    gen = int(m[2])
    return next((f for n, k, f in pool_models(root) if n == gen and k == tag),
                root/LEAGUE/"pool"/f"{tag}{gen:02d}.pt")


def model_kind(alias, default="vnext"):
    name = str(alias).strip().strip('"').lower()
    if name in ("yidhar", "yidhar_b88") or Path(name).name == YIDHAR.name:
        return "yidhar_v13"
    if MODEL_PATTERN.fullmatch(Path(name).stem) or Path(name).name in (CHAMPION.lower(), BC.name):
        return "vnext"
    return default if name.endswith(".pt") else "vnext"


def model_listing(root=ROOT, *, short=False, include_yidhar=True):
    root = Path(root)
    champion = root/LEAGUE/CHAMPION
    fallback = resolve_model("champion", root)
    label = champion_label(root) if champion.is_file() else (
        f"回退到 {fallback.name}" if fallback.is_file() else "本机尚无可用权重")
    lines = [f"champion  冠军 · {label}"]
    models = pool_models(root)
    for kind in ("main_g", "exp_g"):
        paths = [f.stem for _, k, f in models if k == kind]
        if kind == "main_g":
            lines.append("latest    最新 Main · " + (paths[0] if paths else "暂无"))
        if paths:
            lines.append("  ".join(paths[:5] if short else paths) + (" …" if short and len(paths)>5 else ""))
    lines.extend(f"{r.alias}  {r.label}" for r in extra_models(root))
    for alias, path in [("bc / s4",resolve_model("bc",root))] + ([("yidhar / yidhar_b88（仅观战）",YIDHAR)] if include_yidhar else []):
        lines.append(f"{alias}  {path}" + ("" if path.is_file() else "  [未找到]"))
    return "\n".join(lines)


def _ini(path):
    data = path.read_bytes()
    encoding = "utf-16" if data[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig"
    parser = configparser.ConfigParser(interpolation=None, strict=False, inline_comment_prefixes=(";", "#"))
    parser.read_string(data.decode(encoding, errors="replace"))
    return {s.lower():dict(parser[s]) for s in parser.sections()}


def check_bridge_dir(game_dir, *, root=ROOT, mode="local", port=17023, side=None):
    """检查磁盘配置。进程启动时的环境变量可能覆盖 INI，握手无法直接反查全部开关。"""
    game = Path(game_dir)
    bridge = game/"modules/soku_bridge"
    dll = bridge/"soku_bridge.dll"
    reference = Path(root)/"build/vnext_soku_bridge.dll"
    errors, warnings = [], []

    def digest(path):
        try:
            return hashlib.sha256(path.read_bytes()).hexdigest()
        except OSError:
            errors.append(f"缺少或无法读取 {path}")
            return None

    def section(path, key):
        try:
            return _ini(path).get(key, {})
        except (OSError, configparser.Error):
            errors.append(f"缺少或无法解析 {path}")
            return {}

    actual, expected = digest(dll), digest(reference)
    if actual and expected and actual != expected:
        errors.append("soku_bridge.dll SHA-256 与项目构建不一致，请确认 EXT_OBJ_SEQ=0x10 版本")
    config = section(bridge/"soku_bridge.ini", "bridge")
    expect = dict(enabled="1", mode="agent_control", port=str(port), ext="1", ext_seq="1")
    for key, value in expect.items():
        if config.get(key) != value:
            errors.append(f"soku_bridge.ini 需要 {key}={value}（当前 {config.get(key,'缺失')}）")
    if config.get("side") not in ("0","1") or (mode == "local" and side is not None and config.get("side") != str(side)):
        errors.append("soku_bridge.ini 需要 side=" + (str(side) if side is not None else "0 或 1"))
    if config.get("allow_netplay") != "1":
        (errors if mode == "netplay" else warnings).append("网战需要 allow_netplay=1，修改后须重启游戏")
    target = "modules/soku_bridge/soku_bridge.dll"

    def is_bridge(value):
        return posixpath.normpath(value.strip().strip('"').replace("\\", "/")).casefold() == target

    # ModLoader 会重新生成 SWRSToys.ini，不能让旧 INI 掩盖 JSON 中的关闭状态。
    loader = game/"ModLoaderSettings.json"
    if loader.exists():
        enabled = False
        try:
            settings = json.loads(loader.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            errors.append("无法读取 ModLoaderSettings.json，请检查文件格式。")
        else:
            modules = settings.get("modules") if isinstance(settings, dict) else None
            enabled = isinstance(modules, dict) and any(
                is_bridge(key) and isinstance(entry, dict) and entry.get("enabled") is True
                for key, entry in modules.items())
            if not enabled:
                errors.append(f"ModLoaderSettings.json 未启用 {target}")
    else:
        mods = section(game/"SWRSToys.ini", "module")
        enabled = any(is_bridge(value) for value in mods.values())
        if not enabled:
            errors.append(f"SWRSToys.ini 的 [Module] 未启用 {target}")
    return dict(game_dir=str(game), ok=not errors, dll_exists=dll.is_file(), sha256=actual,
                expected_sha256=expected, sha_match=bool(actual and actual==expected),
                config=config, module_enabled=enabled, errors=errors, warnings=warnings)


def bridge_report(result):
    lines = [f"桥接检查  {result['game_dir']}", f"DLL SHA-256  {result['sha256'] or '不可用'}",
             "配置  " + "  ".join(f"{k}={result['config'].get(k,'缺失')}" for k in
                                  ("enabled","mode","port","side","ext","ext_seq","allow_netplay"))]
    lines.extend("需检查  "+msg for msg in result["errors"])
    lines.extend("提示  "+msg for msg in result["warnings"])
    lines.append("检查通过" if result["ok"] else "发现配置问题")
    return "\n".join(lines)
