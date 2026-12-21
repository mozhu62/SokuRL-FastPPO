from dataclasses import dataclass, field


@dataclass(frozen=True)
class NativeInputState:
    action: int
    action_lock: int
    frame_flags: int
    collision: int
    facing: int
    # 这里是游戏内部有符号计数，不是 Joint144 的 0/1 按键。
    horizontal: int = 0
    vertical: int = 0
    d: int = 0
    movement: int = 0
    target_move_locks: dict[int, int] = field(default_factory=dict)
    action_block: int = 0
    air_dash_count: int | None = None
    y: float | None = None
    speed_y: float | None = None
    effective_weather: int = -1
    max_spirit: int | None = None
    border_escape_locked: bool | None = None
    a: int = 0
    b: int = 0
    c: int = 0
    key_up_counts: tuple[int, ...] | None = None
    buffered_keys: tuple[int, ...] = (0,) * 8
    current_spirit: int | None = None
    grounded: bool | None = None
    distance_x: float | None = None
    close_a_distance: float | None = None
    command: int = 0
    effective_skill_levels: tuple[int, ...] | None = None
    skill_cancels_used: tuple[int, ...] | None = None
    reimu_8ba: int | None = None
    confusion_524: int | None = None
    stopwatch_84c: int | None = None
    e: int = 0
    f: int = 0
    source_move_lock: int | None = None
    position_x: float | None = None
    opponent_x: float | None = None


@dataclass(frozen=True)
class NativeDecision:
    status: str
    action: int | None
    reason: str
    branch_address: str
    scope: str = "handleGroundDash 内部；调用方的地面/优先级条件须另行核验"

