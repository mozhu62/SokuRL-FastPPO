"""
Layer 3 (`suika_vnext.rl.rewards`): Strictly Antisymmetric Zero-Sum Combat Event Detector
& Potential-Based Reward Function for `SuikaPolicyVNext` (`[-3.25, +3.25]` inside `HLGaussCritic([-5, +5])`).

Design Principles (Ng, Harada & Russell *ICML 1999*; AlphaStar *Nature* 2019):
  - Every frame satisfies exact two-player zero-sum antisymmetry (`r_p1 + r_p2 == 0.0`) under `'zero_sum_v1'`:
      1. Terminal Round Outcome: `+/- 1.50` (`0.0` on draw)
      2. Terminal BO3 Match Clinch: `+/- 0.50`
      3. Dense Net HP Delta (telescoping potential): `1.00 * (dealt - taken) / 10000.0`
         (integrates over an entire 10,000-HP round to at most `+/- 1.00 < 1.50`, so winning the round
         always strictly dominates farming HP)
      4. Dense Permanent Spirit-Orb Break Delta: `0.05 * (opp_orb_breaks - self_orb_breaks)`
         (each guard crush or Border Escape permanently reduces `max_spirit` by 200 for the round;
         5 orbs max -> at most `+/- 0.25`)
  - Zero hand-crafted move-repeat discounts, zero combo-hit / blockstun vanity bonuses, and zero
    arbitrary distance/retreat penalties (preserving legitimate spacing, life-lead clock control,
    frame traps, and repeated projectile/combo routes).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

WEATHER_TYPHOON: int = 13


def is_in_hit_combo(action_id: int) -> bool:
    a = int(action_id)
    return (50 <= a <= 99) or (a == 100)


def is_crushed(action_id: int) -> bool:
    return int(action_id) in (143, 145)


def is_blockstun(action_id: int) -> bool:
    return 150 <= int(action_id) <= 166


def is_border_escape(action_id: int) -> bool:
    return 220 <= int(action_id) <= 226


def safe_spirit(raw_spirit: int) -> int:
    s = int(raw_spirit)
    return 0 if (s < 0 or s > 1000) else s


def is_sentinel_object(obj: Any) -> bool:
    return float(obj.w) == 0.0 and float(obj.h) == 0.0 and (abs(float(obj.x)) > 3000.0 or abs(float(obj.y)) > 3000.0)


def is_active_battle_transition(prev_f: Any, cur_f: Any) -> bool:
    p_sc = int(getattr(prev_f, "scene_id", 0))
    c_sc = int(getattr(cur_f, "scene_id", 0))
    p_ms = int(getattr(prev_f, "match_state", 0))
    c_ms = int(getattr(cur_f, "match_state", 0))
    if p_sc == 0 and c_sc == 0 and p_ms == 0 and c_ms == 0:
        return True
    return p_ms in (1, 2)


def is_true_round_start_vnext(prev_f: Any, cur_f: Any) -> bool:
    """True on actual Round 1/2/3 start (`ms >= 3 -> 1/2` or `0 -> 1/2`), NEVER on the KO frame itself."""
    if prev_f is None or cur_f is None:
        return False
    pms = int(getattr(prev_f, "match_state", 0))
    cms = int(getattr(cur_f, "match_state", 0))
    if pms >= 3 and cms in (1, 2):
        return True
    if pms == 0 and cms in (1, 2):
        return True
    if any(int(p.hp) <= 0 for p in prev_f.players) and all(int(p.hp) > 0 for p in cur_f.players):
        if cms in (1, 2) or (int(getattr(prev_f, "scene_id", 0)) == 0 and int(getattr(cur_f, "scene_id", 0)) == 0):
            return True
    if (
        int(getattr(prev_f, "scene_id", 0)) == 0
        and int(getattr(cur_f, "scene_id", 0))
        and pms == 0
        and cms == 0
    ):
        pass
    if (
        int(getattr(prev_f, "scene_id", 0)) == 0
        and int(getattr(cur_f, "scene_id", 0)) == 0
        and pms == 0
        and cms == 0
        and int(getattr(prev_f, "current_round", 0)) != int(getattr(cur_f, "current_round", 0))
        and all(int(p.hp) > 0 for p in cur_f.players)
    ):
        return True
    return False


def is_defense_threat_vnext(view: Any, side: int) -> bool:
    """Optional diagnostic predicate for close-range/projectile pressure telemetry (`kl_threat_scale` defaults to `1.0`)."""
    if view is None:
        return False
    s = int(side)
    me = view.players[s]
    if is_blockstun(me.action):
        return True
    if int(getattr(view, "weather", -1)) == WEATHER_TYPHOON:
        return False
    opp = view.players[1 - s]
    if int(opp.face) == 0:
        return False
    ego = 1.0 if int(me.face) >= 0 else -1.0
    dist = abs(float(opp.x) - float(me.x))
    if int(opp.action) >= 300 and dist < 350.0:
        return True
    for o in getattr(view, "objects", ()):
        if (
            int(o.owner) == s
            or int(o.collision) != 0
            or float(o.w) <= 0.0
            or float(o.h) <= 0.0
            or is_sentinel_object(o)
        ):
            continue
        odx = (float(o.x) - float(me.x)) * ego
        ody = float(o.y) - float(me.y)
        if abs(odx) < 250.0 and abs(ody) < 180.0:
            return True
    return False


@dataclass
class CombatFrameEvent:
    """Per-frame combat transition event emitted by `SuikaCombatDetector`."""

    active_match: bool = True
    round_done: bool = False
    dealt: int = 0
    taken: int = 0
    opp_orb_breaks: int = 0
    self_orb_breaks: int = 0
    round_result: int = 0   # +1 won round, -1 lost round, 0 ongoing / draw
    match_result: int = 0   # +1 clinched BO3, -1 lost BO3, 0 ongoing
    time_up: bool = False
    hp_remaining: int = 10000
    distance: float = 320.0


class SuikaCombatDetector:
    """Stateful per-side BO3 combat event detector with zero double-counting on KO transitions."""

    def __init__(self, side: int = 0) -> None:
        self.side = int(side)
        self.match_paid = False
        self.reset_round()

    def reset_match(self) -> None:
        self.match_paid = False
        self.reset_round()

    def reset_round(self) -> None:
        self.scored = False

    def update(self, prev_f: Any, cur_f: Any, *, trunc_timeout: bool = False) -> CombatFrameEvent:
        i = self.side
        p, q = cur_f.players[i], cur_f.players[1 - i]
        a, b = prev_f.players[i], prev_f.players[1 - i]

        if is_true_round_start_vnext(prev_f, cur_f):
            self.reset_round()
            return CombatFrameEvent(
                active_match=is_active_battle_transition(prev_f, cur_f),
                hp_remaining=max(0, int(p.hp)),
                distance=abs(float(q.x) - float(p.x)),
            )

        active_m = is_active_battle_transition(prev_f, cur_f)
        dist_now = abs(float(q.x) - float(p.x))
        dealt = max(0, int(b.hp) - int(q.hp))
        taken = max(0, int(a.hp) - int(p.hp))

        # Max spirit drops by 200 each time a spirit orb shatters (guard crush or Border Escape)
        opp_orbs = max(0, (int(b.max_spirit) - int(q.max_spirit)) // 180)
        self_orbs = max(0, (int(a.max_spirit) - int(p.max_spirit)) // 180)

        ko_res = int(int(b.hp) > 0 >= int(q.hp)) - int(int(a.hp) > 0 >= int(p.hp))
        scores = (int(cur_f.p1_wins), int(cur_f.p2_wins))
        old_scores = (int(prev_f.p1_wins), int(prev_f.p2_wins))
        score_res = int(scores[i] > old_scores[i]) - int(scores[1 - i] > old_scores[1 - i])

        round_res = 0
        if not self.scored:
            round_res = ko_res or score_res
            # 外部时间上限不产生小局胜负，真实 KO 或引擎比分优先。
            if round_res != 0:
                self.scored = True

        match_res = 0
        if not self.match_paid:
            if round_res != 0 and old_scores[i if round_res > 0 else (1 - i)] == 1:
                match_res = round_res
            elif max(old_scores) < 2:
                match_res = int(scores[i] >= 2) - int(scores[1 - i] >= 2)
            if match_res != 0:
                self.match_paid = True

        round_done = bool(
            round_res != 0
            or trunc_timeout
            or (int(getattr(prev_f, "match_state", 2)) == 2 and int(getattr(cur_f, "match_state", 2)) >= 3)
        )

        return CombatFrameEvent(
            active_match=active_m,
            round_done=round_done,
            dealt=dealt,
            taken=taken,
            opp_orb_breaks=opp_orbs,
            self_orb_breaks=self_orbs,
            round_result=round_res,
            match_result=match_res,
            time_up=bool(trunc_timeout and not (round_res or match_res)),
            hp_remaining=max(0, int(p.hp)),
            distance=dist_now,
        )


class SuikaMirrorReward:
    """
    Strictly antisymmetric zero-sum outcome + potential reward (`r_p1 + r_p2 == 0.0` on every frame),
    bounded inside `[-3.25, +3.25]` for `HLGaussCritic([-5.0, +5.0], 81 bins)`.
    """

    def __init__(self, profile: str = "zero_sum_v1") -> None:
        if profile in ("zero_sum_v1", "minimal_v1"):
            self.taken_weight = 1.0
        elif profile in ("minimal_t120", "minimal_t125"):
            self.taken_weight = 1.20 if profile == "minimal_t120" else 1.25
        else:
            raise ValueError(f"Unknown reward profile {profile!r}; expected 'zero_sum_v1' or 'minimal_v1'")
        self.profile = profile

    def reset_round(self) -> None:
        pass

    def __call__(self, ev: CombatFrameEvent) -> float:
        r_terminal = 1.50 * float(ev.round_result) + 0.50 * float(ev.match_result)
        r_hp = (float(ev.dealt) - self.taken_weight * float(ev.taken)) / 10000.0
        r_orb = 0.05 * float(ev.opp_orb_breaks - ev.self_orb_breaks)
        return float(r_terminal + r_hp + r_orb)
