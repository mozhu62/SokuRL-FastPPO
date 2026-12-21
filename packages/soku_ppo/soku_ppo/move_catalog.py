from __future__ import annotations


# 通用动作号取自 tools/SokuLib-dev/src/Action.hpp；技能换卡后不能仅凭输入猜招式。
NORMAL_MOVES = {
    300: "5A", 301: "远5A", 302: "6A", 303: "2A", 304: "3A", 305: "66A",
    306: "JA", 307: "J6A", 308: "J2A", 309: "J8A", 311: "远2A",
    320: "5AA", 321: "5AAA", 322: "5AAAA", 323: "5AAAAA", 324: "5AAA3A",
    325: "JAA", 330: "4A", 400: "5B", 401: "6B", 402: "2B", 403: "3B",
    404: "JB", 405: "J6B", 406: "J2B", 407: "4B", 408: "66B", 409: "J4B",
    410: "5C", 411: "6C", 412: "2C", 413: "4C", 414: "JC", 415: "J6C",
    416: "J2C", 417: "J1C", 418: "66C",
}
MELEE_ACTIONS = frozenset(action for action in NORMAL_MOVES if action < 400) | {402, 408, 418}


def is_attack_action(action: int) -> bool:
    return action in NORMAL_MOVES or 500 <= action < 700


def move_label(action: int) -> str:
    name = NORMAL_MOVES.get(action, "技能/符卡（未绑定招式名）")
    return f"{name} · action {action}"
