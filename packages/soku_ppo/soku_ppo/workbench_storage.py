from __future__ import annotations

import copy
import json
import uuid
from pathlib import Path


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def json_safe(value):
    import math
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def config_diff(old: dict, new: dict, prefix: str = "") -> list[dict]:
    result = []
    for name in sorted(set(old) | set(new)):
        key = f"{prefix}.{name}" if prefix else name
        a, b = old.get(name), new.get(name)
        if isinstance(a, dict) and isinstance(b, dict):
            result.extend(config_diff(a, b, key))
        elif a != b:
            result.append({"path": key, "before": copy.deepcopy(a), "after": copy.deepcopy(b)})
    return result
