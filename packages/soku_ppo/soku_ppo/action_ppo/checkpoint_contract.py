"""网络合同保持严格；只推理或显式离线迁移时记录规则版本差异。"""


INFERENCE_METADATA = frozenset(("label_schema", "input_phase_rules"))


def validate_policy_contract(source, expected, *, inference_only=False, offline_transfer=False):
    if not isinstance(source, dict) or source.keys() != expected.keys():
        raise ValueError("模型合同字段不完整")
    revisions = {key: dict(checkpoint=source[key], runtime=expected[key])
                 for key in source if source[key] != expected[key]}
    incompatible = set(revisions)
    if inference_only or offline_transfer:
        # 这些字段描述标签生成与合法性规则，不改变 Actor 参数、观测编码或动作编号。
        # 新 PPO 实验可显式迁移离线权重；旧 PPO 续训仍严格核对，源检查点不改写。
        for key in INFERENCE_METADATA:
            if (isinstance(source.get(key), str) and source[key]
                    and isinstance(expected.get(key), str) and expected[key]):
                incompatible.discard(key)
        # 只允许这条已审阅的控制迁移；PPO 续训不能借用离线初始化的例外。
        if (source.get("control_semantics") == "reimu_flight_charge_control_v5"
                and expected.get("control_semantics") == "reimu_flight_charge_control_v6_explicit_hold_neutral_wait"):
            incompatible.discard("control_semantics")
    if incompatible:
        raise ValueError("模型网络/输入/动作合同不兼容：" + ", ".join(sorted(incompatible)))
    return revisions
