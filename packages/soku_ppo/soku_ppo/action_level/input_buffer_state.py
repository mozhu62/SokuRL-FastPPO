"""区分预输入计划、真实送达和缓存消失；发送时间不等于游戏接收时间。"""
from dataclasses import dataclass
from enum import Enum

from .native_buffer import buffered_button_present


class BufferPhase(str, Enum):
    NOT_SENT = "NOT_SENT"
    UNACKNOWLEDGED = "UNACKNOWLEDGED"
    OWNED = "OWNED"
    ENDED = "ENDED"
    ACCEPTED = "ACCEPTED"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class BufferObservation:
    phase: BufferPhase
    basis: str

    @property
    def wait(self):
        return self.phase in (BufferPhase.OWNED, BufferPhase.UNKNOWN)


def observe_input_buffer(action, state, record, trigger_frame, owned):
    if record.game_action_matched:
        return BufferObservation(BufferPhase.ACCEPTED, "EXPECTED_GAME_ACTION_OBSERVED")
    if trigger_frame is None:
        return BufferObservation(BufferPhase.NOT_SENT, "NO_TRIGGER_SENT")
    if not state.debug.available or (record.native_observer_available and (
            not state.debug.native.observer_available or not record.native_evidence_complete)):
        return BufferObservation(BufferPhase.UNKNOWN, "MISSING_INPUT_EVIDENCE")
    if owned and buffered_button_present(action, state):
        return BufferObservation(BufferPhase.OWNED, "REQUEST_PRESS_AND_NATIVE_BUFFER")
    if record.native_buffer_acknowledged:
        # 消失可能是耗尽、消费或被后续输入替换；这里不能一概声称 timer 到期。
        return BufferObservation(BufferPhase.ENDED, "ACKNOWLEDGED_BUFFER_NO_LONGER_OWNED")
    # 不从发送帧推算过期。实际到达延迟由输入事务及独立总超时负责处理。
    return BufferObservation(BufferPhase.UNACKNOWLEDGED, "NO_REQUEST_BUFFER_ACK")
