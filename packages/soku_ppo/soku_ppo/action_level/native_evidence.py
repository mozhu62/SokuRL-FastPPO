"""原生旁路证据：只观察自然调用，不调用 setAction 探测合法性。"""
from dataclasses import dataclass

ACTION_APPLIED, PARSED, BUFFERED, OBJECT_CREATED, INPUT_DISPATCHED = range(1, 6)
MOVE_LOCK_QUERIED, AIR_TECH_ATTEMPTED = 6, 7
INPUT_RETURNED = 8
PHYSICS_ENTERED, PHYSICS_RETURNED = 9, 10


@dataclass(frozen=True)
class NativeEvent:
    sequence: int
    kind: int
    action_serial: int
    source_action: int
    target_action: int
    block: int
    pose: int
    command: int
    movement: int
    buffer_timer: int
    horizontal: int
    vertical: int
    buttons: int
    presses: int
    buffered_buttons: int
    object_action: int
    extra_count: int
    extra: tuple[int, ...]
    caller: int
    created: int
    action_frame: int
    conditions_valid: bool = False
    flags: int = 0
    move_lock: int = -1
    action_lock: int = -1
    collision: int = -1
    spirit: int = -1
    facing: int = 0
    grounded: int = -1
    airborne_mechanics: int = -1
    untech: int = -1
    real_limit: int = -1
    opponent_time_stop: int = -1
    hitstop: int = -1
    flight_counter: int = -1
    confusion: int = -1
    target_move_lock: int = -1
    released_buttons: int = 0
    stopwatch: int = -1
    own_time_stop: int = -1


@dataclass(frozen=True)
class NativeEvidence:
    available: bool = False
    observer_available: bool = False
    identity: int = 0
    action_serial: int = 0
    event_sequence: int = 0
    keys: tuple[int, ...] = (0,) * 8
    key_up: tuple[int, ...] = (0,) * 6
    buffered_keys: tuple[int, ...] = (0,) * 8
    buffer_timer: int = 0
    grounded: int = -1
    airborne_mechanics: int = -1
    reimu_8ba: int = -1
    confusion: int = -1
    opponent_time_stop: int = -1
    events: tuple[NativeEvent, ...] = ()
    protocol_version: int = 0
    capabilities: int = 0
    stopwatch: int = -1
    own_time_stop: int = -1
    input_type: int = -1
    opponent_input_type: int = -1
    close_a_distance: float | None = None
    parser_codes: tuple[tuple[int, ...], ...] = ()


def events_after(evidence, sequence, identity):
    if not evidence.observer_available or evidence.identity != identity:
        return (), False
    events = tuple(e for e in evidence.events if e.sequence > sequence)
    # 环覆盖、身份变化或计数回退必须显式失去证据，不能推测缺帧期间发生了什么。
    complete = (evidence.event_sequence >= sequence and
                (evidence.event_sequence == sequence or bool(events) and events[0].sequence == sequence+1))
    return events, complete
