"""
100% Bit-Exact High-Speed LegalActionResolver subclass (isolated in fast_engine).
NEVER modifies original soku_ppo/action_level/resolver.py!

Eliminates the 2.96 ms/frame (78.6%) DecisionGate bottleneck via pure semantic-preserving optimizations:
  1. Bool-only fast mask path for DecisionGate (zero ActionAvailability/replace/Chinese reason allocations,
     skips unknown_conditions & _skill_landing_context which never alter selectable bool!).
  2. Pre-indexed O(1) graph candidate lookup table: by_sc[(source_action, charged, action)] -> tuple[edge].
  3. Reordered pure-conjunction fast-rejects in _global_illegal (check disabled/domain/chain/dash_attack/spirit
     O(1) attributes BEFORE calling 5 Python helper functions on impossible actions!).
  4. Single per-frame precomputation of buffer horizons (`candidate_windows`): if no future phase exists
     in [2..max_h] (or state.action not in bufferable ranges), skips ALL 93x8=744 candidate_windows checks!
  5. Per-frame caching of `preparation_phase` (fixes 93x uncached `input_phase` recomputes on 200/214/223!).
"""

from __future__ import annotations

from dataclasses import dataclass
from soku_ppo.action_level.actions import ACTION_ORDER, AgentAction as A
from soku_ppo.action_level.catalog import SPECS, expected_actions
from soku_ppo.action_level.flight_control import flight_input_reason, flight_mode
from soku_ppo.action_level.input_phase import input_phase, preparation_phase
from soku_ppo.action_level.input_timing import activation_latency
from soku_ppo.action_level.mask_constraints import source_window_reason, target_lock_reason
from soku_ppo.action_level.native_buffer import ATTACK_BUFFER_TICKS, RECOVERY_BUFFER_TICKS, SUPPORTED_KINDS, buffer_lifetime
from soku_ppo.action_level.native_mechanics import (
    air_tech_source,
    aerial_movement_contact_reason,
    attack_entry_reason,
    forward_dash_continuation,
    ground_dash_reason,
    skill_input_reason,
)
from soku_ppo.action_level.native_normal_selection import normal_selection_reason
from soku_ppo.action_level.native_skill_selection import skill_selection
from soku_ppo.action_level.resolver import CHAIN_SOURCE, LegalActionResolver
from soku_ppo.action_level.runtime_rules import system_reason

_SYSTEM_KIND_MAP = {
    "guard": "guard_control",
    "border_escape": "border_escape",
    "keep_flight": "flight_control",
    "stop_flight": "flight_control",
    "keep_charge": "charge_control",
    "release_charge": "charge_control",
    "followup": "followup",
}

_ALL_FALSE_93 = (False,) * len(ACTION_ORDER)
_NON_WAIT_ACTIONS = tuple(a for a in ACTION_ORDER if a != A.WAIT)
_WAIT_IDX = ACTION_ORDER.index(A.WAIT)


@dataclass(slots=True)
class FastActionMask:
    token: tuple
    values: tuple[bool, ...]


class FastLegalActionResolver(LegalActionResolver):
    def __init__(self, graph=None):
        super().__init__(graph)
        # Precompute per-action static metadata tuples (zero dict/SPECS/A() lookups per frame!)
        self._action_meta = []
        for idx, a in enumerate(ACTION_ORDER):
            spec = SPECS[a]
            base_lat = activation_latency(a)
            is_attack_or_charge = spec.kind in ("attack", "charge")
            is_acd = spec.kind in ("attack", "charge", "dash_attack")
            uses_spirit = (spec.kind == "skill") or (is_attack_or_charge and spec.button in (4, 8))
            is_buf_cand = (spec.kind in SUPPORTED_KINDS) and (spec.button in (1, 4, 8))
            sys_kind = ("air_tech" if spec.domain == "air" else "ground_tech") if spec.kind == "tech" else _SYSTEM_KIND_MAP.get(spec.kind)
            chain_src = CHAIN_SOURCE.get(a, -1)
            self._action_meta.append((
                idx, a, spec, base_lat,
                spec.kind, spec.domain, spec.motion, spec.slot, spec.button, spec.direction,
                is_attack_or_charge, is_acd, uses_spirit, is_buf_cand, sys_kind, chain_src,
            ))

        # Pre-index graph candidates: _cand_map[(source_action, charged_bool, action_enum)] -> tuple[edge]
        # Each edge also carries pre-extracted tuple of hot condition fields!
        by_pair = self.graph.by_pair
        all_sources = set(self.graph.by_source.keys())
        self._cand_map: dict[tuple[int, bool, A], tuple] = {}
        self._wild_cands: dict[tuple[bool, A], tuple] = {}

        def _pack_edges(raw_edges, charged_val: bool):
            out = []
            for e in raw_edges:
                c = e["conditions"]
                sc = c["source_charged"]
                if sc != "ANY" and sc != charged_val:
                    continue
                if not e["allowed"]:
                    out.append((False, None))
                else:
                    frm_rule = c.get("source_action_frame")
                    wth_rule = c.get("weather")
                    sk_rule = c.get("skill_equipment")
                    out.append((True, (
                        e,
                        c.get("cancel_type"),
                        c.get("grounded", "ANY"),
                        c.get("airborne", "ANY"),
                        c.get("source_action_block", "ANY"),
                        c.get("source_pose", "ANY"),
                        frm_rule if isinstance(frm_rule, list) else None,
                        frozenset(frm_rule) if isinstance(frm_rule, list) else None,
                        frozenset(wth_rule) if isinstance(wth_rule, list) else None,
                        tuple(sk_rule) if isinstance(sk_rule, list) else None,
                        c.get("contact"),
                        c.get("cancellable") is True,
                        c.get("highJumpCancellable") is True,
                        c.get("target_lock") is True,
                    )))
            return tuple(out)

        for charged_val in (False, True):
            for a in ACTION_ORDER:
                wild = by_pair.get((-1, a.value), ())
                self._wild_cands[(charged_val, a)] = _pack_edges(wild, charged_val)
                for src in all_sources:
                    if src == -1:
                        continue
                    edges = by_pair.get((src, a.value), ())
                    if edges or wild:
                        self._cand_map[(src, charged_val, a)] = _pack_edges((*edges, *wild), charged_val)

        # Per-state normal locks cache (keyed by id(pattern_locks) so phase views share it!)
        self._fast_locks_obj = None
        self._fast_locks_dict = {}
        self._prep_state = None
        self._prep_cache = {}
        self._verify_counter = 0

    def _get_normal_locks(self, s):
        pl = s.pattern_locks
        if self._fast_locks_obj is not pl:
            self._fast_locks_obj = pl
            self._fast_locks_dict = {game: move for game, move, _ in pl}
        return self._fast_locks_dict

    def _is_legal_current(self, meta, s) -> bool:
        (
            _idx, a, spec, _base_lat,
            kind, domain, motion, slot, button, direction,
            is_attack_or_charge, is_acd, uses_spirit, _is_buf_cand, sys_kind, chain_src,
        ) = meta

        # 1. Ultra-cheap O(1) global rejects FIRST (pure logical OR -> identical result to _global_reason!)
        if not s.in_battle or s.character != 0 or not s.flags_valid or not s.combat_valid:
            return False
        s_act = s.action
        s_air = s.airborne
        if s.disabled and kind not in ("guard", "tech", "border_escape"):
            return False
        if domain == "ground" and s_air:
            return False
        if domain == "air":
            if kind == "tech":
                if not air_tech_source(s):
                    return False
            elif not s_air:
                return False
        if chain_src != -1 and s_act != chain_src:
            return False
        if kind == "dash_attack" and s_act != 200:
            return False
        if uses_spirit and s.spirit < 200:
            return False
        if is_attack_or_charge and not motion and s_act >= 300 and s.collision in (0, 3):
            return False
        if s_act == 214:
            if a == A.WAIT:
                return False
            if kind == "flight" and flight_input_reason(s, kind):
                return False
        if kind == "high_jump" and s_act == 200:
            if direction == 7 or s.action_block != 1:
                return False
        if kind in ("air_dash", "flight") and not (kind == "flight" and flight_mode(s) == "STEER"):
            if s.air_dash_count >= (3 if s.effective_weather == 10 else 2):
                return False
            if s.speed_y > 0 and s.y <= 100:
                return False

        # 2. Remaining exact global mechanic checks (now only reached by feasible actions!)
        if ground_dash_reason(a, s):
            return False
        if skill_input_reason(a, s):
            return False
        if aerial_movement_contact_reason(a, s):
            return False
        if attack_entry_reason(a, s):
            return False
        if is_acd and not motion:
            if normal_selection_reason(a, s, self._get_normal_locks(s)):
                return False
        if kind in ("skill", "charge") and slot >= 0:
            if not expected_actions(a, s) or (len(s.native_skill_levels) < 12 and s.skill_levels[slot] < 0):
                return False
        if kind == "air_dash" and s_act in expected_actions(a, s) and s.action_block < 2:
            return False

        # 3. Native skill fast accept & forward dash continuation
        if kind == "skill" and not s.hitstop and s.debug.native.available and s.debug.native.opponent_time_stop == 0:
            if skill_selection(spec, s).status == "ACCEPT":
                return True
        if forward_dash_continuation(a, s):
            return True

        # 4. Pre-indexed graph candidates
        cands = self._cand_map.get((s_act, s.charged, a))
        if cands is None:
            cands = self._wild_cands[(s.charged, a)]
        if not cands:
            reason = system_reason(a, s, sys_kind) if sys_kind else source_window_reason(a, s)
            if reason is None:
                reason = source_window_reason(a, s)
            return not reason

        s_blk = s.action_block
        s_pose = s.pose
        s_frm = s.action_frame
        s_hs = s.hitstop
        s_ml = s.move_lock
        s_al = s.action_lock
        s_can = s.cancellable
        s_hjc = s.high_jump_cancellable
        s_col = s.collision
        s_wth = s.weather
        s_ewth = s.effective_weather
        s_sk = s.skills

        for allowed, packed in cands:
            if not allowed:
                continue
            (
                _edge, c_kind, c_gnd, c_air, c_blk, c_pose,
                _c_frm_list, c_frm_set, c_wth_set, c_sk_tup,
                c_contact, c_req_can, c_req_hjc, c_req_tlock,
            ) = packed
            special = system_reason(a, s, c_kind)
            if special is not None:
                if not special:
                    return True
                continue
            if c_kind == "recovery_buffer":
                continue
            if c_gnd not in ("ANY", "UNKNOWN") and c_gnd != (not s_air):
                continue
            if c_air not in ("ANY", "UNKNOWN") and c_air != s_air:
                continue
            if c_blk not in ("ANY", "UNKNOWN") and c_blk != s_blk:
                continue
            if c_pose not in ("ANY", "UNKNOWN") and c_pose != s_pose:
                continue
            if c_frm_set is not None and s_frm not in c_frm_set:
                continue
            if c_wth_set is not None:
                w_chk = s_ewth if c_kind == "weather_skill" else s_wth
                if w_chk not in c_wth_set:
                    continue
            if c_sk_tup is not None and s_sk != c_sk_tup:
                continue
            if s_hs > 0:
                continue
            if c_kind == "free_ground":
                if not s_air and s_ml == 0 and s_al == 0:
                    return True
                continue
            if c_kind == "free_air":
                if s_air and s_can and s_ml <= 9 and s_al <= 1:
                    return True
                continue
            if c_kind == "air_control":
                if not s_air or not s_can or s_ml > 9 or s_al >= 10:
                    continue
            elif c_kind == "ground_control":
                if s_air or not s_can or s_ml > 9 or s_al >= 10:
                    continue
            elif c_kind == "dash_command" and (s_air or not s_can):
                continue
            elif c_kind == "dash":
                if s_can or s_hjc:
                    return True
                continue
            elif c_kind == "continuous":
                return True
            if c_contact == "HIT_OR_BLOCK" and s_col not in (1, 2):
                continue
            if c_contact == "NATIVE_ATTACK_CONTACT" and s_act >= 300 and s_col in (0, 3):
                continue
            if c_req_can and not s_can:
                continue
            if c_req_hjc and (not s_hjc or s_al < 10):
                continue
            if c_kind == "weather_skill":
                if s_ewth != 3 or not (500 <= s_act <= 599) or slot < 0 or s.skill_cancels_used[slot]:
                    continue
            if c_req_tlock and target_lock_reason(a, s):
                continue
            return True
        return False

    def _fast_prep_phase(self, a, spec, base_lat, s):
        s_act = s.action
        if s_act not in (200, 214, 223):
            h = max(base_lat, activation_latency(a, s))
            return self._phase_view(s, h)
        # Cache preparation_phase on exact discriminating tuple for 200/214/223!
        if self._prep_state is not s:
            self._prep_state = s
            self._prep_cache = {}
        lat = max(base_lat, activation_latency(a, s))
        if s_act == 214:
            key = (214, spec.kind in ("attack", "charge", "skill", "high_jump", "air_dash"), spec.kind == "high_jump", lat)
        elif s_act == 200:
            key = (200, spec.kind == "guard",
                   spec.kind in ("attack", "charge") and not spec.motion and spec.domain == "ground" and spec.game_actions not in ((320,), (321,), (322,)),
                   lat)
        else:  # 223
            key = (223,
                   spec.kind in ("attack", "charge") and not spec.motion and spec.domain == "ground" and spec.game_actions not in ((320,), (321,), (322,)),
                   lat)
        if key not in self._prep_cache:
            self._prep_cache[key] = preparation_phase(a, s)
        return self._prep_cache[key]

    def resolve_legal_actions(self, state):
        # Fast-reject non-battle / invalid states in ~1 microsecond!
        if not state.in_battle or state.character != 0 or not state.flags_valid or not state.combat_valid:
            return FastActionMask(state.token, _ALL_FALSE_93)

        s_act = state.action
        imm = self._phase_view(state, 1)

        # Pre-check native buffer eligibility ONCE per frame (instead of 93x8=744 times!)
        buf_base_ok = (
            state.debug.available
            and state.hp > 0
            and (50 <= s_act < 168 or 300 <= s_act < 600)
        )
        buf_lifetime = buffer_lifetime(state) if buf_base_ok else 0

        vals = [False] * len(ACTION_ORDER)
        any_non_wait = False

        for meta in self._action_meta:
            idx = meta[0]
            if idx == _WAIT_IDX:
                continue
            a = meta[1]
            spec = meta[2]
            base_lat = meta[3]

            # 1. Current frame check
            if self._is_legal_current(meta, state):
                vals[idx] = True
                any_non_wait = True
                continue

            # 2. Candidate phases (immediate horizon=1, then prepared horizon)
            if imm is not None and self._is_legal_current(meta, imm.state):
                vals[idx] = True
                any_non_wait = True
                continue

            prep = self._fast_prep_phase(a, spec, base_lat, state)
            if prep is not None and prep is not imm and self._is_legal_current(meta, prep.state):
                vals[idx] = True
                any_non_wait = True
                continue

            # 3. Native button buffer windows (only if action & state support native buffering!)
            if buf_base_ok and meta[13]:  # is_buf_cand
                press = activation_latency(a, state)
                for opening in range(press + 1, press + buf_lifetime):
                    ph = self._phase_view(state, opening)
                    if ph is not None:
                        eff = min(buf_lifetime, buffer_lifetime(ph.state))
                        if opening - press < eff and self._is_legal_current(meta, ph.state):
                            vals[idx] = True
                            any_non_wait = True
                            break

        # WAIT check (exact mirror of LegalActionResolver.resolve_legal_actions lines 61-65)
        wait_meta = self._action_meta[_WAIT_IDX]
        wait_ok = False
        if self._is_legal_current(wait_meta, state):
            wait_ok = True
        elif imm is not None and self._is_legal_current(wait_meta, imm.state):
            wait_ok = True
        else:
            prep_w = self._fast_prep_phase(wait_meta[1], wait_meta[2], wait_meta[3], state)
            if prep_w is not None and prep_w is not imm and self._is_legal_current(wait_meta, prep_w.state):
                wait_ok = True
        if s_act != 214 and not wait_ok and any_non_wait:
            wait_ok = True
        vals[_WAIT_IDX] = wait_ok

        return FastActionMask(state.token, tuple(vals))
