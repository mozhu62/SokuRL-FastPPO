"""在实战的同一份真实输入上，离线对照 BC/IQL 与增量推理结果。"""
import argparse
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np
import torch

from soku_ppo.action_level.actions import ACTION_ORDER
from soku_ppo.action_ppo.keyframe_iql_model import selected_forward
from soku_ppo.action_ppo.keyframe_model import KeyframeActorCritic
from soku_ppo.action_ppo.frame_history import FRAME_HISTORY
from soku_ppo.action_ppo.keyframe_observation import observation_batch


def read_jsonl(path):
    rows = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


@torch.inference_mode()
def audit(training_root, recording, output, device="cuda:1"):
    training_root, recording, output = map(Path, (training_root, recording, output))
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    experiment = training_root / "outputs/action_level/reimu_keyframe_iql_from_bc_v7"
    paths = dict(BC=training_root / "initialization/bc_best_31000.pt",
                 IQL20000=experiment / "actor_20000.pt", IQL40000=experiment / "actor_40000.pt")
    models = {}
    for name, path in paths.items():
        package = torch.load(path, map_location="cpu", weights_only=True)
        model = KeyframeActorCritic(package["normalization"])
        model.load_state_dict(package["weights"], strict=True)
        models[name] = model.to(device).eval().requires_grad_(False)
    decisions = read_jsonl(recording / "decisions.jsonl")
    executions = {tuple(r["source_token"]): r for r in read_jsonl(recording / "transition_audit.jsonl")}
    result_rows = []
    action_names = [a.value for a in ACTION_ORDER]
    normal = models["IQL40000"].normalization
    from soku_iql.bc_core.resources import normalization_arrays
    mean, std = normalization_arrays(normal)["state"]
    # 只读自己的采集文件；文件含共享 NumPy 历史对象，需要完整 pickle 还原。
    files = sorted((recording / "decision_probe").glob("chunk_*.pt"))
    started = time.time()
    for file in files:
        rows = torch.load(file, map_location="cpu", weights_only=False)["rows"]
        for begin in range(0, len(rows), 16):
            batch = rows[begin:begin+16]
            obs = observation_batch([r["observation"] for r in batch], device)
            for key in tuple(obs):
                if "_object_" in key:
                    obs[key] = obs[key][:, -1:]
            indices = torch.full((len(batch), 1), FRAME_HISTORY-1, dtype=torch.int64, device=device)
            logits = {name: selected_forward(model, obs, indices)[:, 0].float().cpu().numpy()
                      for name, model in models.items()}
            for i, recorded in enumerate(batch):
                number = recorded["decision_index"]
                decision = decisions[number] if number < len(decisions) else {}
                mask = np.asarray(recorded["observation"]["mask"], bool)
                source = executions.get(tuple(decision.get("token", ())), {}).get("source_state", {})
                row = dict(decision_index=number, actual=action_names[recorded["chosen_index"]],
                           source_action=decision.get("source_action"), source_frame=decision.get("source_frame"),
                           distance_x=decision.get("distance_x"), opponent_action=decision.get("opponent_action"),
                           previous_game_action=int(recorded["observation"]["frame_history"][-1]["previous_game_action"]),
                           token=decision.get("token"))
                row["raw_live_top"] = action_names[int(recorded["raw_logits"].argmax())]
                row["max_reference_logit_error"] = float(np.abs(logits["IQL40000"][i]-recorded["raw_logits"]).max())
                for name, values in logits.items():
                    raw = values[i]
                    row[name+"_raw_top"] = action_names[int(raw.argmax())]
                    row[name+"_masked_top"] = action_names[int(np.where(mask, raw, -np.inf).argmax())]
                    row[name+"_top5"] = [[action_names[j], float(raw[j]), bool(mask[j])]
                                         for j in np.argsort(raw)[-5:][::-1]]
                # 核对可从原始执行日志还原的观测字段，不能拿猜出的缺失字段冒充实时输入。
                frame = recorded["observation"]["frame_history"][-1]
                expected = {0: source.get("x"), 1: source.get("y"), 2: source.get("speed_x"),
                            3: source.get("speed_y"), 4: source.get("facing"), 5: source.get("spirit"),
                            6: source.get("action_frame"), 7: source.get("opponent_x"),
                            8: source.get("opponent_y"), 10: source.get("opponent_speed_y"),
                            16: source.get("hp"), 17: source.get("opponent_hp")}
                if source:
                    expected[14] = source["opponent_x"]-source["x"]
                    expected[15] = source["opponent_y"]-source["y"]
                errors = [abs(float(frame["state_continuous"][j])-float(np.clip((value-mean[j])/std[j], -10, 10)))
                          for j, value in expected.items() if value is not None]
                row["known_observation_max_error"] = max(errors, default=None)
                result_rows.append(row)
        if len(result_rows) % 256 == 0:
            print(json.dumps(dict(rows=len(result_rows), files=len(files), seconds=time.time()-started)), flush=True)
    da = [r for r in result_rows if r["actual"] == "DA"]
    dash = [r for r in result_rows if r["actual"] == "DASH_FORWARD"]
    result = dict(state="completed", rows=len(result_rows), seconds=time.time()-started,
        da_requests=len(da), da_raw_live_top=dict(Counter(r["raw_live_top"] for r in da)),
        da_same_input_bc_choices=dict(Counter(r["BC_masked_top"] for r in da)),
        da_same_input_iql20000_choices=dict(Counter(r["IQL20000_masked_top"] for r in da)),
        da_previous_game_action=dict(Counter(str(r["previous_game_action"]) for r in da)),
        dash_source_actions=dict(Counter(str(r["source_action"]) for r in dash)),
        actual_vs_full_reference_disagreements=sum(r["actual"] != r["IQL40000_masked_top"] for r in result_rows),
        max_reference_logit_error=max((r["max_reference_logit_error"] for r in result_rows), default=None),
        known_observation_max_error=max((r["known_observation_max_error"] for r in result_rows
                                         if r["known_observation_max_error"] is not None), default=None),
        training_updates=0, policy_changed=False,
        limitations=["同状态反事实不等于其他模型独立对战的表现或胜率。",
                     "增量推理在本机 CPU，完整参考前向在服务器 GPU，需结合误差和选择一致性判断。",
                     "只核对日志中真实存在的观测字段，未覆盖全部弹幕及资源原始字段。"])
    (output / "probe_summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    with (output / "probe_rows.jsonl").open("w", encoding="utf-8") as stream:
        for row in result_rows:
            stream.write(json.dumps(row, ensure_ascii=False)+"\n")
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-root", type=Path, required=True)
    parser.add_argument("--recording", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:1")
    args = parser.parse_args()
    audit(args.training_root, args.recording, args.output, args.device)
