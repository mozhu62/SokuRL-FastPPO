"""动作清单的可读描述；只用于文档与协议清单，不参与运行时合法性裁决。"""
from .agent_actions import ACTION_ORDER
from .catalog import SPECS, expected_actions
from .state import GameState


CATEGORIES = {
    "wait": "等待", "hold": "移动/蹲伏", "jump": "普通跳跃", "high_jump": "高跳",
    "dash": "地面冲刺", "air_dash": "空中冲刺", "flight": "飞翔启动/改向",
    "attack": "普通技/射击", "dash_attack": "冲刺攻击", "skill": "当前装备技能",
    "charge": "开始蓄力", "keep_charge": "保持蓄力", "release_charge": "释放蓄力",
    "guard": "防御意图", "tech": "受身选择", "border_escape": "防御结界",
    "keep_flight": "保持飞翔", "stop_flight": "结束飞翔", "followup": "技能追加输入",
}
SOURCES = {
    "normals": "https://w.atwiki.jp/hisou_reimu/pages/34.html",
    "skills": "https://w.atwiki.jp/hisou_reimu/pages/35.html",
    "systems": "https://w.atwiki.jp/hisoutensoku/pages/14.html",
    "tech": "https://wikiwiki.jp/chirno123/info/system",
}


def describe(action):
    spec = SPECS[action]
    kind = spec.kind
    button = {0: "", 1: "A", 2: "D", 4: "B", 8: "C"}[spec.button]
    raw = f"{spec.direction}{button} 按下→松开"
    if spec.motion:
        raw = "→".join(map(str, spec.motion)) + (f"→{spec.direction}{button}" if button else "") + "→松开"
    if kind in ("hold", "flight", "guard"):
        raw = f"保持 {spec.direction}{button}"
    elif kind == "charge":
        raw = raw.replace("→松开", "→保持攻击键，等待策略释放")
    elif kind in ("keep_charge", "keep_flight"):
        raw = "保持执行器已确认的方向和按键"
    elif kind == "stop_flight":
        raw = f"方向 {spec.direction}，松 D；收到松键回执后恢复决策，原生结果异步观察"
    elif kind == "release_charge":
        raw = "全部松开"
    elif kind == "border_escape":
        raw = f"{spec.direction}DD：两次 D 按下，中间松开"
    elif kind == "tech":
        raw = "中立松键，等待原地起身" if spec.direction == 5 else f"{spec.direction}D 保持至恢复动作→松开"
    elif kind == "wait":
        raw = "延迟一帧；有蓄力/飞翔上下文则保持，否则松键"
    elif kind == "followup":
        raw = f"{button} 松开→按下→松开；仅一个追加输入"

    equipment = "无"
    expected = "/".join(map(str, spec.game_actions)) or "依上下文"
    if spec.slot >= 0 and kind != "followup":
        equipment = f"槽 {('236', '214', '421', '623')[spec.slot]} 已装备且等级有效；运行时读 DEFAULT/ALT1/ALT2"
        mappings = []
        for airborne in (False, True):
            values = []
            for variant in range(3):
                s = GameState(flags=4 if airborne else 0, skills=(variant,) * 4)
                ids = expected_actions(action, s)
                values.append(str(ids[0]) if ids else "不可用")
            mappings.append(("空" if airborne else "地") + ":" + "/".join(values))
        expected = "; ".join(mappings)
    if kind == "high_jump" and spec.direction in (8, 9):
        expected += f"；前冲派生 {211 if spec.direction == 8 else 212}"
    if kind == "followup":
        equipment = "623 ALT1；同 B/C 追加，段数与等级限制待窗口核实"
        expected += " 的追加段，不要求改变 Action ID"
    if kind in ("keep_charge", "release_charge"):
        expected = "当前蓄力 GameAction；仅按键回执证明控制意图"
    if kind == "guard":
        expected = "姿态/移动或防御状态；不承诺产生实际格挡"
    if kind == "stop_flight":
        expected = "输入回执证明 D 已释放；9/攻击/落地/再次飞翔分别异步记录，不承诺立即进入 9"
    if kind == "wait":
        expected = "无指定转换"
    resource = "运行时锁/取消窗口"
    if spec.slot >= 0 or kind == "charge" and button in ("B", "C") or kind in ("attack", "dash_attack") and button in ("B", "C"):
        resource += "；当前灵力≥200（原生输入门槛）" if kind != "dash_attack" else "；当前灵力>0，另查冲刺分支"
    if kind in ("flight", "keep_flight"):
        resource += "；灵力>0；启动另查空中次数/上升高度"
    if kind == "border_escape":
        resource = "正防御、结界未锁；maxSpirit≥200 或快晴；实时取消旗标"
    elif kind == "tech":
        resource = "InputDebug v2；空受身查 untech/Limit，移动起身查钻石尘"
    elif kind in ("keep_charge", "release_charge"):
        resource = "已确认的本执行器蓄力上下文"
    source = "skills" if spec.slot >= 0 else "normals" if kind in ("attack", "charge", "dash_attack", "keep_charge", "release_charge") else "tech" if kind == "tech" else "systems"
    continuous = kind in ("hold", "flight", "keep_flight", "guard", "charge", "keep_charge")
    release = kind in ("charge", "keep_charge", "release_charge", "flight", "keep_flight", "stop_flight", "guard", "hold")
    return {
        "id": action.stable_id, "name": action.value, "category": CATEGORIES[kind],
        "player_intent": CATEGORIES[kind] + "：" + action.value,
        "raw_command": raw, "ground_air": {"ground": "地", "air": "空", "both": "地/空（按装备过滤）"}[spec.domain],
        "expected_game_actions": expected, "equipment_condition": equipment, "resource_condition": resource,
        "continuous": continuous, "charge_hold": continuous, "release_controlled_by_policy": release,
        "executor_status": "已编码；窗口 UNKNOWN，Mask 禁用" if kind == "followup" else "已编码；本版本未实机验收",
        "source": SOURCES[source] + "；SokuLib/本地映射；系统操作另见 research 原生分支",
    }


def manifest_details():
    return [describe(action) for action in ACTION_ORDER]
