"""对手模式与神 AI 生命周期；默认 CPU 分支不创建任何外部进程。"""
from datetime import datetime
from pathlib import Path


MODES = ("cpu", "external_ai", "selfplay")


class OpponentSpec:
    def __init__(self, config):
        self.config = config
        self.mode = config.get("mode", "cpu")
        if self.mode not in MODES:
            raise ValueError(f"未知对手模式：{self.mode}")
        self.battle_mode = 2 if self.mode == "cpu" else 3
        # 本机实测放开：cpu 模式同时接受 VS COM(2) 与 VS PLAYER(3)，便于人机对打。
        # DLL 侧 PpoControl 只校验 matchState==2，不含 battleMode 门槛。
        self.battle_modes = (2, 3) if self.mode == "cpu" else (3,)
        # 本机 VS COM 实测回读为 PLAYING2；同时兼容 PLAYING1，排除 REPLAY=2。
        self.submodes = (0, 1) if self.mode == "cpu" else (1,)
        self.character = None
        if self.mode == "cpu":
            # 评估指定对手时同时约束等待和接管；普通训练未配置角色仍可任选 CPU。
            self.character = config.get("character")
        elif self.mode == "selfplay":
            self.character = 0
        elif self.mode == "external_ai":
            settings = config.get("external_ai", {})
            self.character = settings.get("character")
            if any(not settings.get(key) for key in ("source", "exe", "script")) or self.character is None:
                raise ValueError("神 AI 模式需要 source、exe、script 及脚本对应的 character")
        self.label = {"cpu": "游戏 CPU（难度由游戏菜单决定）", "external_ai": "神 AI", "selfplay": "灵梦 self-play"}[self.mode]

    def accepts(self, payload):
        playable = payload.matchState == 2 and payload.inBattle
        # 等待期间可能已被 CPU 打到结算；允许接管续局，避免永远等不到新战斗。
        recoverable_result = self.mode in ("cpu", "selfplay") and payload.matchState in (6, 7)
        return (payload.battleMode in self.battle_modes and payload.battleSubMode in self.submodes
                and payload.sceneId == 5 and (playable or recoverable_result)
                and payload.left.characterId == 0
                and (self.character is None or payload.right.characterId == self.character))

    def waiting_reason(self, payload):
        if payload is None:
            return "尚未读到 DLL 状态"
        if payload.battleMode not in self.battle_modes:
            return f"游戏模式不匹配：需要 {self.battle_modes}，实际 {payload.battleMode}"
        if payload.battleSubMode not in self.submodes:
            return f"子模式不匹配：允许 {self.submodes}，实际 {payload.battleSubMode}"
        if payload.left.characterId != 0:
            return "1P 需要选择灵梦"
        if self.character is not None and payload.right.characterId != self.character:
            expected = "妖梦" if self.character == 5 else str(self.character)
            actual = "灵梦" if payload.right.characterId == 0 else str(payload.right.characterId)
            return f"CPU/2P 角色需要 {expected}，实际 {actual}"
        return "已就绪" if self.accepts(payload) else f"等待战斗或 CPU 结算：scene={payload.sceneId}, match={payload.matchState}"


class ExternalOpponents:
    """同一批采样窗口统一启动神 AI，握手完成后同时放行。"""

    def __init__(self, spec, pids, output):
        self.spec, self.pids, self.output = spec, tuple(pids), output
        self.group = None
        self.handshake = False

    def start(self):
        if self.spec.mode != "external_ai":
            return
        # 只有显式选择神 AI 才导入并启动桥接程序；每次运行创建独立脚本副本。
        from soku_ppo.external_ai import ExternalAIGroup, prepare
        from soku_ppo.opponent_bridge import OpponentBridge
        from soku_ppo.action_level.live_profiles import require_distinct_profiles
        settings = self.spec.config["external_ai"]
        for pid in self.pids:
            require_distinct_profiles(pid, settings.get("profiles"))
            bridge = OpponentBridge(pid)
            try:
                snapshot = bridge.snapshot()
                if snapshot["enabled"] and snapshot["heartbeat_age_ms"] < 2000:
                    raise RuntimeError(f"游戏 {pid} 的 2P 已有活跃控制器，拒绝覆盖输入")
            finally:
                bridge.close()
        directory = self.output / ("external_ai_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
        manifest = prepare(Path(settings["source"]), directory, list(self.pids), settings["script"], Path(settings["exe"]))
        group = ExternalAIGroup(manifest)
        group.__enter__()
        self.group = group
        group.release()
        group.wait_active()
        self.handshake = True

    def check(self):
        if self.group:
            self.group.check()

    def close(self):
        if self.group:
            self.group.__exit__(None, None, None)
            self.group = None


class ExternalOpponent(ExternalOpponents):
    def __init__(self, spec, pid, output):
        super().__init__(spec, (pid,), output)
