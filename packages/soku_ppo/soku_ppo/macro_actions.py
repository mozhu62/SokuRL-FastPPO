from __future__ import annotations

from dataclasses import asdict, dataclass

from soku_ai.data.action_space import encode_action


MACRO_SCHEMA = "suika_command_actions_v2"
BUTTON_SCHEMA = "egocentric_buttons_v1"
MACRO_DEFAULTS = {
    "mode": "buttons", "direction_frames": 2, "button_frames": 2,
    "release_frames": 1, "movement_frames": 6,
    "phase_timeout_frames": 12, "max_macro_frames": 120,
    "charge_frames": 60,
}


def raw_input(direction: int, button: str = "") -> int:
    horizontal = 1 if direction in (3, 6, 9) else 2 if direction in (1, 4, 7) else 0
    vertical = 1 if direction in (7, 8, 9) else 2 if direction in (1, 2, 3) else 0
    return encode_action(horizontal, vertical, *(name in button for name in "ABCD"))


@dataclass(frozen=True)
class CommandAction:
    id: int
    name: str
    domain: str
    kind: str
    role: str
    directions: tuple[int, ...]
    button: str = ""
    observed_actions: tuple[int, ...] = ()
    charged: bool = False

    @property
    def seed_raw(self) -> int:
        return raw_input(self.directions[-1], self.button)


# 编号与旧 0..143 按键编号分离；0 仍表示等待/松键，不把技能命令冒充旧按键动作。
COMMANDS = (
    CommandAction(0, "Wait / 松键", "any", "hold", "无动作", (5,)),
    CommandAction(1001, "Walk Forward", "ground", "hold", "普通移动", (6,)),
    CommandAction(1002, "Stand Guard / 站防", "any", "hold", "站防", (4,)),
    CommandAction(1003, "Crouch Guard / 下防", "ground", "hold", "下防", (1,)),
    CommandAction(1004, "Crouch", "ground", "hold", "普通移动", (2,)),
    *(CommandAction(1010 + i, f"Jump {d}", "ground", "jump", "普通移动", (d,))
      for i, d in enumerate((7, 8, 9))),
    CommandAction(1020, "Dash Forward", "ground", "dash", "DASH/擦弹移动", (6,), "D", (200,)),
    CommandAction(1021, "Backdash", "ground", "dash", "DASH/擦弹移动", (4,), "D", (201,)),
    *(CommandAction(1030 + i, f"High Jump {d}", "ground", "high_jump", "DASH/擦弹移动", (2, d),
                    observed_actions=(208, 209, 210, 211, 212)) for i, d in enumerate((7, 8, 9))),
    CommandAction(1040, "Air Dash 66", "air", "air_dash", "DASH/擦弹移动", (6, 5, 6), observed_actions=(202,)),
    CommandAction(1041, "Air Dash 44", "air", "air_dash", "DASH/擦弹移动", (4, 5, 4), observed_actions=(203,)),
    *(CommandAction(1050 + d, f"Flight {d}", "air", "flight", "DASH/擦弹移动", (d,), "D", (214,))
      for d in (1, 2, 3, 4, 6, 7, 8, 9)),
    CommandAction(1100, "5A", "ground", "normal", "体术", (5,), "A", (300, 301, 320, 321, 322)),
    CommandAction(1101, "6A", "ground", "normal", "体术", (6,), "A", (302,)),
    CommandAction(1102, "2A", "ground", "normal", "体术", (2,), "A", (303, 311)),
    CommandAction(1110, "jA", "air", "normal", "体术", (5,), "A", (306,)),
    CommandAction(1111, "j6A", "air", "normal", "体术", (6,), "A", (307,)),
    CommandAction(1112, "j2A", "air", "normal", "体术", (2,), "A", (308,)),
    CommandAction(1120, "5B", "ground", "normal", "小弹幕", (5,), "B", (400,)),
    CommandAction(1121, "6B", "ground", "normal", "小弹幕", (6,), "B", (401,)),
    CommandAction(1122, "2B", "ground", "normal", "体术", (2,), "B", (402,)),
    CommandAction(1123, "jB", "air", "normal", "小弹幕", (5,), "B", (404,)),
    CommandAction(1130, "5C", "ground", "normal", "重弹幕", (5,), "C", (410,)),
    CommandAction(1131, "6C", "ground", "normal", "重弹幕", (6,), "C", (411,)),
    CommandAction(1132, "2C", "ground", "normal", "重弹幕", (2,), "C", (412,)),
    CommandAction(1133, "jC", "air", "normal", "重弹幕", (5,), "C", (414,)),
    *(CommandAction(1140 + 2 * i + j, f"{command}{button}", "skill", "skill",
                    "技能",
                    tuple(int(d) for d in command) if command != "22" else (2, 5, 2), button)
      for i, command in enumerate(("236", "623", "214", "22")) for j, button in enumerate(("B", "C"))),
    # 新命令只追加，旧命令 ID 和输出顺序保持稳定，迁移时按 ID 对齐策略头。
    CommandAction(1160, "3A", "ground", "normal", "体术", (3,), "A", (304,)),
    CommandAction(1161, "4A", "ground", "normal", "体术", (4,), "A", (330,)),
    CommandAction(1162, "j8A", "air", "normal", "体术", (8,), "A", (309,)),
    *(CommandAction(1170 + i, f"66{button}", "ground", "dash_attack", "体术", (6, 5, 6), button, (observed,))
      for i, (button, observed) in enumerate((("A", 305), ("B", 408), ("C", 418)))),
    CommandAction(1180, "j6B", "air", "normal", "小弹幕", (6,), "B", (405,)),
    CommandAction(1181, "j2B", "air", "normal", "小弹幕", (2,), "B", (406,)),
    CommandAction(1182, "j6C", "air", "normal", "重弹幕", (6,), "C", (415,)),
    *(CommandAction(1190 + i, name, domain, "normal", role, (direction,), button, (observed,), True)
      for i, (name, domain, role, direction, button, observed) in enumerate((
          ("[6A]", "ground", "体术", 6, "A", 302),
          ("[3A]", "ground", "体术", 3, "A", 304),
          ("[2B]", "ground", "体术", 2, "B", 402),
          ("[5B]", "ground", "小弹幕", 5, "B", 400),
          ("[jB]", "air", "小弹幕", 5, "B", 404),
      ))),
)
COMMAND_BY_ID = {action.id: action for action in COMMANDS}
COMMAND_IDS = [action.id for action in COMMANDS]


def command_manifest() -> list[dict]:
    return [asdict(action) for action in COMMANDS]


def command_phases(action: CommandAction, config: dict) -> list[tuple[int, int]]:
    if action.kind == "hold":
        return [(action.seed_raw, int(config["movement_frames"]))]
    # 起手前先松键，保证重复 A、重复 D 和 22 指令都有真正的按下边沿。
    phases = [(0, int(config["release_frames"]))]
    if action.kind == "flight":
        return phases + [(action.seed_raw, int(config["movement_frames"]))]
    if action.kind == "dash_attack":
        # 必须先进入前冲，再叠加攻击；不能把 66A 简化成同时按 6+A。
        return phases + [(raw_input(6), int(config["direction_frames"])),
                         (0, int(config["release_frames"])),
                         (raw_input(6), int(config["movement_frames"])),
                         (raw_input(6, action.button), int(config["button_frames"])),
                         (0, int(config["release_frames"]))]
    phases += [(raw_input(d), int(config["direction_frames"])) for d in action.directions[:-1]]
    hold = config["button_frames"] if action.kind in ("normal", "skill") else config["movement_frames"]
    if action.charged:
        hold = config["charge_frames"]
    phases.append((action.seed_raw, int(hold)))
    phases.append((0, int(config["release_frames"])))
    return phases


def macro_mask(action_ids: list[int], player, combat=None, weather: int = -1) -> tuple[list[bool], dict[int, str]]:
    from .suika_rules import command_block_reason

    reasons = {action_id: reason for action_id in action_ids
               if (reason := command_block_reason(COMMAND_BY_ID[action_id], player, combat, weather))}
    return [action_id not in reasons for action_id in action_ids], reasons


def decision_window_open(player, combat=None, weather: int = -1) -> bool:
    if not player.frameDataAvailable:
        return True
    action, flags = int(player.action), int(player.frameFlags)
    if 50 <= action < 167:
        return False
    if 300 <= action < 700:
        mask, _ = macro_mask(COMMAND_IDS, player, combat, weather)
        return any(allowed and command_id not in (0, 1002, 1003)
                   for command_id, allowed in zip(COMMAND_IDS, mask))
    return True
