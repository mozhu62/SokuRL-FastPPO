"""松 D 的原生结果异步观察；退出动画不能阻塞下一次合法输入。"""
from collections import deque
from dataclasses import replace


def released_flight_input_state(state, advance):
    """493689/493953：实际松 D 的飞翔越过计数门槛后，先进入结束段再读取攻击。"""
    if (state.action != 214 or state.action_block not in (1, 2, 3, 4)
            or not state.debug.runtime_available or advance <= 0):
        return None
    following = (state.debug.gp_short[3]+advance+32768) % 65536-32768
    if state.spirit > 0 and (state.keys[5] or following <= 10):
        return None
    # 结束段会按对手位置转身；当前位置只用于原生方向关系，不添加距离战术规则。
    facing = state.facing if state.opponent_x == state.x else 1 if state.opponent_x > state.x else -1
    block = (6 if facing != state.facing else 5) if state.action_block in (1, 2) else (5 if facing != state.facing else 6)
    row = next((r for r in state.loaded_sequences if r[0] == block), None)
    if row is None or not row[4]:
        return None
    return replace(state, action_block=block, action_frame=0, pose=0, pose_frame=0,
        flags=row[4][0][1], move_lock=row[1], action_lock=row[2], facing=facing, hitstop=0)


class FlightReleaseTracker:
    def __init__(self):
        self.pending = None
        self.previous = None
        self.events = deque(maxlen=64)

    def acknowledged(self, source, state):
        if self.pending:
            self._finish("SUPERSEDED_RELEASE", state)
        self.pending = dict(request_token=source.token, source_frame=source.frame,
            release_ack_frame=state.frame, release_ack_token=state.token,
            air_dash_count=state.air_dash_count, source_spirit=source.spirit)
        self.previous = state
        if state.action != 214:
            self.observe(state)

    def _finish(self, outcome, state):
        self.events.append(dict(self.pending, outcome=outcome, actual_game_action=state.action,
            actual_action_block=state.action_block, observed_token=state.token,
            frames_after_release=state.frame-self.pending["release_ack_frame"]))
        self.pending = None

    def observe(self, state):
        if not self.pending:
            return
        old = self.previous
        self.previous = state
        if state.token[:2] != self.pending["release_ack_token"][:2] or not state.in_battle:
            self._finish("SCENE_OR_ROUND_CHANGED", state)
        elif state.action != 214:
            outcome = ("AIR_NEUTRAL" if state.action == 9 else "AIR_DASH" if state.action in (202, 203)
                else "ATTACK" if 300 <= state.action < 600 else "HIT_OR_GUARD" if state.disabled else "LANDING_OR_OTHER")
            self._finish(outcome, state)
        elif (old is not None and state.action_block == 0
              and (old.action_block != 0 or state.action_frame < old.action_frame)
              and state.air_dash_count > self.pending["air_dash_count"]):
            self._finish("RESTARTED_BEFORE_NEUTRAL", state)
        elif state.frame-self.pending["release_ack_frame"] >= 120:
            # 只结束观察，不强制松键、不伪造游戏已退出，也不阻塞后续事务。
            self._finish("OBSERVATION_TIMEOUT", state)

    def drain(self):
        events = list(self.events)
        self.events.clear()
        return events

    def cancel(self, state, reason):
        if self.pending:
            self.pending["observation_end_reason"] = reason
            self._finish("OBSERVATION_ABORTED", state)
