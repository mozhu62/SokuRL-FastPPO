from __future__ import annotations

import csv
from pathlib import Path

import torch


def gradient_norms(model) -> dict:
    result = {}
    for name, module in model.module_groups().items():
        squares = [parameter.grad.detach().float().square().sum() for parameter in module.parameters()
                   if parameter.grad is not None]
        result[name + "_grad_norm"] = (torch.stack(squares).sum().sqrt() if squares
                                        else next(model.parameters()).new_zeros(()))
    return result


def _append(path: Path, rows: list[dict], fields: list[str]) -> None:
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        if new:
            writer.writeheader()
        writer.writerows(rows)


def write_update_diagnostics(writer, session: Path, update: int, metrics: dict) -> None:
    # 长表避免周期性 feature 指标导致 CSV 列数变化；每行始终为 update/name/value。
    rows = [{"update": update, "name": name, "value": value} for name, value in metrics.items()
            if isinstance(value, (int, float))]
    _append(session / "training_metrics.csv", rows, ["update", "name", "value"])
    exploration = metrics.get("action_exploration", [])
    if exploration:
        _append(session / "action_exploration.csv", [{"update": update, **row} for row in exploration],
                ["update", "action_id", "available", "sampled", "selected_when_available",
                 "raw_probability_when_available", "sampling_probability_when_available"])
    histogram = metrics.get("action_histogram", [])
    if histogram:
        _append(session / "action_usage.csv", [{"update": update, **row} for row in histogram],
                ["update", "action_index", "action_id", "count", "frequency"])
        for row in histogram:
            writer.add_scalar(f"action_usage/{row['action_id']}/frequency", row["frequency"], update)
        ids = torch.tensor([row["action_id"] for row in histogram])
        counts = torch.tensor([row["count"] for row in histogram])
        writer.add_histogram("policy/action_usage", torch.repeat_interleave(ids, counts), update)
