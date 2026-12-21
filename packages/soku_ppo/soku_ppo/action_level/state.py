from dataclasses import dataclass
from .native_evidence import NativeEvidence


@dataclass(frozen=True)
class InputDebug:
    available: bool = False
    keys: tuple[int, ...] = (0,) * 8
    buffered_keys: tuple[int, ...] = (0,) * 8
    buffer_timer: int = 0
    command_buffer: tuple[int, ...] = ()
    command_buffer_size: int = 0
    movement_combination: int = 0
    command_combination: int = 0
    runtime_available: bool = False
    untech: int = -1
    real_limit: int = -1
    kd_finished: int = -1
    be_locked: bool = True
    effective_weather: int = -1
    airborne_mechanics: int = -1
    gp_short: tuple[int, ...] = (0,) * 5
    native: NativeEvidence = NativeEvidence()


@dataclass(frozen=True)
class GameState:
    pid: int = 0
    serial: int = 0
    frame: int = 0
    round: int = 0
    in_battle: bool = False
    scene: int = 0
    match_state: int = 0
    character: int = -1
    action: int = 0
    action_frame: int = 0
    action_block: int = 0
    pose: int = 0
    attack_flags: int = 0
    attack_instance: int = 0
    flags_valid: bool = False
    flags: int = 0
    combat_valid: bool = False
    move_lock: int = -1
    action_lock: int = -1
    facing: int = 1
    hitstop: int = 0
    contact: bool = False
    collision: int = 0
    charged: bool = False
    spirit: int = 0
    air_dash_count: int = 0
    weather: int = -1
    skills: tuple[int, ...] = (-1,) * 4
    skill_levels: tuple[int, ...] = (-1,) * 4
    skill_cancels_used: tuple[int, ...] = (0,) * 4
    native_skill_levels: tuple[int, ...] = ()
    keys: tuple[int, ...] = (0,) * 6
    debug: InputDebug = InputDebug()
    x: float = 0
    y: float = 0
    speed_x: float = 0
    speed_y: float = 0
    object_count: int = 0
    opponent_x: float = 0
    opponent_action: int = 0
    opponent_y: float = 0
    opponent_speed_y: float = 0
    opponent_flags_valid: bool = False
    opponent_flags: int = 0
    opponent_character: int = -1
    battle_mode: int = -1
    hp: int = 0
    opponent_hp: int = 0
    score: int = 0
    combo_hits: int = 0
    combo_damage: int = 0
    combo_limit: int = 0
    max_spirit: int = 1000
    guard_succeed: int = 0
    graze_timer: int = 0
    skill_cancel_count: int = 0
    pattern_locks: tuple[tuple[int, int, int], ...] = ()
    # 仅供 Resolver 的输入阶段推演，均来自当前进程只读采集，不进入策略输入。
    loaded_sequences: tuple = ()
    ground_height: float | None = None
    gravity_y: float | None = None
    pose_frame: int | None = None
    offline_evidence: bool = False
    projected_input: bool = False
    projected_stopwatch: int | None = None
    timer_projection_basis: str = "NOT_PROJECTED"
    # 先行窗口只能由经过实机校准的提供者填写；bufferTimer 本身不能证明可取消。
    verified_buffer_targets: frozenset[str] = frozenset()
    control_action: str = ""
    control_direction: int = 5
    control_button: int = 0
    control_started_frame: int = 0

    @property
    def blockstun(self):
        return 150 <= self.action <= 166

    @property
    def hitstun(self):
        return 50 <= self.action <= 149

    @property
    def effective_weather(self):
        return self.debug.effective_weather if self.debug.runtime_available else self.weather

    @property
    def airborne(self):
        # 动画的空中标志不能代替原生输入域；落地后动画可能仍保留空中标志。
        if self.debug.runtime_available and self.debug.airborne_mechanics in (0, 1):
            return bool(self.debug.airborne_mechanics)
        return bool(self.flags & (1 << 2))

    @property
    def cancellable(self):
        return self.flags_valid and bool(self.flags & (1 << 5))

    @property
    def high_jump_cancellable(self):
        return self.flags_valid and bool(self.flags & (1 << 21))

    @property
    def disabled(self):
        return 50 <= self.action <= 199 or bool(self.flags & (1 << 11))

    @property
    def token(self):
        return self.pid, self.round, self.serial, self.frame


def from_payload(payload, debug=None, side=0):
    if side not in (0, 1):
        raise ValueError("角色视角必须为 0 或 1")
    p, opponent = (payload.left, payload.right) if side == 0 else (payload.right, payload.left)
    evidence = getattr(payload, "combat", None)
    valid = evidence is not None and bool(evidence.available)
    c = evidence.players[side] if valid else None
    rf = getattr(payload, "resources_frame", None)
    resource = (rf.resources.left if side == 0 else rf.resources.right) if rf is not None else None
    skills, levels = [], []
    for slot in range(4):
        ok = resource is not None and bool(resource.validMask & (1 << slot))
        skills.append(int(resource.skills[slot].variant) if ok else -1)
        levels.append(int(resource.skills[slot].effectiveLevel) if ok else -1)
    sign = lambda value: (value > 0) - (value < 0)
    return GameState(
        pid=int(payload.gameProcessId), serial=int(payload.sampleSerial),
        frame=int(payload.battleFrame), round=int(payload.currentRound),
        in_battle=bool(payload.inBattle and payload.matchState == 2), character=int(p.characterId),
        scene=int(payload.sceneId), match_state=int(payload.matchState),
        action=int(p.action), action_frame=int(p.actionFrameCount),
        action_block=int(p.actionBlockId), pose=int(p.animationCounter), attack_flags=int(p.attackFlags),
        pose_frame=int(p.animationSubFrame),
        attack_instance=int(c.attackInstance) if c else 0,
        flags_valid=bool(p.frameDataAvailable), flags=int(p.frameFlags), combat_valid=valid,
        move_lock=int(c.moveLock) if c else -1, action_lock=int(c.actionLock) if c else -1,
        facing=int(p.direction), hitstop=int(p.hitstop), contact=bool(c and c.contactInMove),
        collision=int(c.collisionType) if c else 0, charged=bool(c and c.chargedAttack),
        spirit=int(p.currentSpirit), air_dash_count=int(c.airDashCount) if c else 0,
        weather=int(payload.activeWeather), skills=tuple(skills), skill_levels=tuple(levels),
        skill_cancels_used=tuple(c.skillCancelsUsed) if c else (0,) * 4,
        native_skill_levels=tuple(int(v) for v in c.effectiveLevels) if c else (),
        keys=(sign(p.inputHorizontal), sign(p.inputVertical),
              *(int(getattr(p, name) > 0) for name in ("inputA", "inputB", "inputC", "inputD"))),
        debug=debug or InputDebug(), x=float(p.positionX), y=float(p.positionY),
        speed_x=float(p.speedX), speed_y=float(p.speedY), opponent_x=float(opponent.positionX),
        object_count=int(p.totalObjectCount),
        opponent_action=int(opponent.action), opponent_y=float(opponent.positionY),
        opponent_speed_y=float(opponent.speedY),
        opponent_flags_valid=bool(opponent.frameDataAvailable), opponent_flags=int(opponent.frameFlags),
        opponent_character=int(opponent.characterId), battle_mode=int(payload.battleMode),
        hp=int(p.hp), opponent_hp=int(opponent.hp), score=int(p.score),
        combo_hits=int(p.comboHits), combo_damage=int(p.comboDamage), combo_limit=int(p.comboLimit),
        max_spirit=int(p.maxSpirit), guard_succeed=int(p.guardSucceed), graze_timer=int(p.grazeTimer),
        skill_cancel_count=int(c.skillCancelCount) if c else 0)
