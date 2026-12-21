"""对应 0x48A220..0x48A37A，明确区分前冲和后撤的锁条件。"""
from .state import NativeDecision, NativeInputState


def _contact_allowed(s: NativeInputState):
    # 0x48A288..0x48A2AA：攻击动作要求非零且非 INVUL 的碰撞值。
    return s.action < 300 or s.collision not in (0, 3)


def _motion(s: NativeInputState, forward: bool):
    if forward:
        matched = bool(s.movement & (1 if s.facing == 1 else 2))
        held = s.horizontal * s.facing > 0
    else:
        matched = bool(s.movement & (2 if s.facing == 1 else 1))
        held = s.horizontal * s.facing < 0
    return matched or (s.d != 0 and s.vertical == 0 and held)


def handle_ground_dash(s: NativeInputState, hj_cancelable: int | None = None):
    """返回原生辅助函数会选择的分支，不把 AgentAction 意图当成执行结果。"""
    rejected = []
    if _motion(s, True):
        if s.action == 204:
            rejected.append("前冲收招204禁止直接重入前冲")
        elif 200 not in s.target_move_locks:
            return NativeDecision("UNKNOWN", None, "缺少 getMoveLock(200) 的实际表值", "0x48A27C")
        elif s.action_lock > s.target_move_locks[200]:
            rejected.append("前冲锁不满足；highJumpCancellable 不豁免此前冲比较")
        elif not _contact_allowed(s):
            rejected.append("前冲攻击接触条件不满足")
        else:
            return NativeDecision("ACCEPT", 200, "原生前冲分支条件通过", "0x48A2C7")
    if _motion(s, False):
        if 201 not in s.target_move_locks:
            return NativeDecision("UNKNOWN", None, "缺少 getMoveLock(201) 的实际表值", "0x48A31B")
        # 0x48A323..0x48A32C：后撤才有第二参数 hjCancelable 的锁豁免。
        hj_allowed = s.frame_flags & 0x200000 if hj_cancelable is None else hj_cancelable
        if s.action_lock > s.target_move_locks[201] and not hj_allowed:
            rejected.append("后撤锁不满足且没有高跳取消标志")
        elif not _contact_allowed(s):
            rejected.append("后撤攻击接触条件不满足")
        else:
            return NativeDecision("ACCEPT", 201, "原生后撤分支条件通过", "0x48A36D")
    return NativeDecision("REJECT", None, "；".join(rejected) if rejected else "没有识别出前后双击或对应方向+D", "0x48A376")
