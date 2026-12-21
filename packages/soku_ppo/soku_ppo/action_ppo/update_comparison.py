"""在服务器复用同一份未完成更新的实战数据，对比旧 KL 与精确 KL；不追加本机训练。"""
import argparse
import copy
import json
import os
from pathlib import Path
import time
import torch
from .remote_learner import perform_update, encode, decode
from .rollout_codec import pack_rows, unpack_rows
from .update_validation import split_rounds, evaluate_weights


def main():
    if os.name == "nt":
        raise SystemExit("此程序只允许在训练服务器运行，本机不得更新模型参数")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--modes", nargs="+", default=["sampled_minibatch", "exact_epoch"],
                        choices=("sampled_minibatch", "exact_epoch", "frozen_head_exact", "frozen_head_value_fit"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    body = args.request.read_bytes()
    original = decode(body)
    rows = unpack_rows(original["rows"])
    train, heldout, heldout_adv, heldout_returns, split = split_rounds(rows, original["config"])
    reference_metrics, reference = evaluate_weights(original["weights"], original["normalization"],
        original["config"], heldout, heldout_adv, heldout_returns, args.device)
    (args.output/"validation_split.json").write_text(json.dumps(dict(split=split,
        reference=reference_metrics, production_ready=False), ensure_ascii=False, indent=2), encoding="utf-8")
    summaries = []
    for mode in args.modes:
        # 每次重新解码，防止 Adam 的 step 张量或状态被前一个候选更新原地修改。
        request = decode(body)
        request["config"] = copy.deepcopy(request["config"])
        request["config"].update(kl_control_mode="exact_epoch" if mode.startswith("frozen_head_") else mode,
                                 hard_kl_multiplier=2., minibatch_kl_hard_multiplier=4.)
        if mode.startswith("frozen_head_"):
            request["config"]["backbone_learning_rate"] = 0.
        if mode == "frozen_head_value_fit":
            request["config"].update(critic_learning_rate=.001, critic_fit_epochs=16)
        request["rows"] = pack_rows(train)
        started = time.perf_counter()
        result = perform_update(request, args.device)
        (args.output/(mode+".pt")).write_bytes(encode(result))
        validation, _ = evaluate_weights(result["weights"], request["normalization"],
            request["config"], heldout, heldout_adv, heldout_returns, args.device, reference=reference)
        validation["surrogate_gain"] = validation["clipped_surrogate"]-reference_metrics["clipped_surrogate"]
        summary = dict(mode=mode, elapsed=time.perf_counter()-started, metrics=result["metrics"],
                       heldout=validation, split=split, production_ready=False)
        summaries.append(summary)
        (args.output/"comparison.json").write_text(json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(dict(mode=mode, seconds=summary["elapsed"],
            probe_l1=result["metrics"]["policy_probe"]["mean_probability_l1"],
            heldout=validation, exact_kl=result["metrics"]["exact_policy_kl"],
            stop_reason=result["metrics"]["kl_stop_reason"]), ensure_ascii=False), flush=True)
        del result, request
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
