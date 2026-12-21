"""异步核对射击的松键与发射，开始输入不等于弹幕已经发出。"""
from collections import deque
from .shot_charge import SHOT_ACTIONS, branch_variant, shot_emitted
from .native_evidence import OBJECT_CREATED, events_after
from .native_shot_sites import SHOT_SITES


class ShotOutcomeTracker:
    def __init__(self):
        self.pending = None
        self.events = deque(maxlen=64)
        self.last_token = None

    def _emit(self, kind, state, **fields):
        self.events.append(dict(type=kind, **self.pending, observed_token=state.token, **fields))

    def begin(self, record, button, state):
        if button not in (4, 8):
            return
        if self.pending:
            self._finish("REPLACED_BY_NEW_SHOT", state)
        self.pending = dict(request_token=record.source_token, requested=record.requested_agent_action,
            game_action=state.action, start_frame=state.frame, button=button,
            source_object_count=record.source_state.get("object_count", state.object_count),
            last_object_count=record.source_state.get("object_count", state.object_count),
            release_ack_frame=None, native_emission_phase_seen=False,
            object_generation_seen=False, emission_confirmed=False, variant="unknown",
            native_identity=state.debug.native.identity,
            native_action_serial=record.accepted_action_serial,
            native_sequence=record.trigger_native_sequence if record.trigger_native_sequence is not None else state.debug.native.event_sequence,
            native_observer_available=record.native_observer_available,
            native_evidence_complete=True, evidence="NO_DIRECT_EMISSION_EVENT")
        self.last_token = None
        self._emit("shot_input_started", state)
        self.observe(state)

    def _finish(self, outcome, state):
        self._emit("shot_outcome", state, outcome=outcome,
            final_game_action=state.action, frames_observed=state.frame-self.pending["start_frame"])
        self.pending = None

    def observe(self, state):
        p = self.pending
        if p is None or self.last_token == state.token:
            return
        self.last_token = state.token
        if state.token[:2] != p["request_token"][:2] or not state.in_battle:
            self._finish("SCENE_OR_ROUND_CHANGED", state)
            return
        column = 3 if p["button"] == 4 else 4
        if p["release_ack_frame"] is None and not state.keys[column]:
            p["release_ack_frame"] = state.frame
            self._emit("shot_button_released", state)
        if p["native_observer_available"]:
            events, complete = events_after(state.debug.native, p["native_sequence"], p["native_identity"])
            p["native_sequence"] = state.debug.native.event_sequence
            p["native_evidence_complete"] &= complete
            for event in events:
                site = SHOT_SITES.get((event.source_action, event.caller))
                if (p["native_evidence_complete"] and event.kind == OBJECT_CREATED and event.created
                        and event.source_action == p["game_action"]
                        and event.action_serial == p["native_action_serial"]
                        and site and site[0] == event.object_action):
                    p["variant"] = site[1]
                    p["emission_confirmed"] = True
                    p["evidence"] = "NATIVE_CREATE_OBJECT_CALL"
                    self._emit("shot_emission_observed", state, emission_frame=state.frame,
                        object_identity=event.created, native_event_sequence=event.sequence,
                        native_caller=event.caller, projectile_action=event.object_action)
                    break
        epoch_changed = (p["native_observer_available"] and state.debug.native.observer_available
                         and state.debug.native.action_serial != p["native_action_serial"])
        if state.action != p["game_action"] or epoch_changed:
            outcome = ("EMISSION_CONFIRMED" if p["emission_confirmed"] else
                "INTERRUPTED_BEFORE_EMISSION" if state.disabled else "LEFT_ACTION_WITHOUT_EMISSION_EVIDENCE")
            self._finish(outcome, state)
            return
        if state.action in SHOT_ACTIONS:
            variant = branch_variant(state.action, state.action_block, state.pose)
            if variant != "unknown":
                p["variant"] = variant
            native_phase = shot_emitted(state.action, state.action_block, state.pose)
        else:
            # 49B041..49B13B：508 的第 2 段 pose=1 创建弹丸；其余技能保留未确认。
            native_phase = state.action == 508 and state.action_block == 2 and state.pose >= 1
        p["native_emission_phase_seen"] |= native_phase
        p["object_generation_seen"] |= state.object_count > p["last_object_count"]
        p["last_object_count"] = state.object_count
        # 旧 DLL 的动画与对象总数仅保留为候选证据，绝不标记“真实创建已确认”。
        if not p["emission_confirmed"] and p["native_emission_phase_seen"] and p["object_generation_seen"]:
            if p["evidence"] == "NO_DIRECT_EMISSION_EVENT":
                p["evidence"] = "ANIMATION_AND_OBJECT_COUNT_CANDIDATE_ONLY"
                self._emit("shot_emission_candidate", state, emission_frame=state.frame)
        if state.frame-p["start_frame"] >= 300:
            self._finish("OBSERVATION_TIMEOUT", state)

    def cancel(self, state, reason):
        if self.pending:
            self.pending["observation_end_reason"] = reason
            self._finish("OBSERVATION_ABORTED", state)

    def drain(self):
        events = list(self.events)
        self.events.clear()
        return events
