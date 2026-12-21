from __future__ import annotations

from collections import deque


class TimingQuality:
    """保留有限窗口的输入时序指标；回读确认与实际变招分别统计。"""

    def __init__(self) -> None:
        self.observation_age_ms = deque(maxlen=512)
        self.send_lag_frames = deque(maxlen=512)
        self.ack_delay_frames = deque(maxlen=512)
        self.action_duration_frames = deque(maxlen=512)
        self.deferred_inferences = 0
        self.rejected_timing_samples = 0
        self.last_inference_ms = 0.0
        self.inference_ms = deque(maxlen=512)
        self.last_ack_frames = 0

    def snapshot(self) -> dict:
        result = {
            "deferred_inferences": self.deferred_inferences,
            "rejected_timing_samples": self.rejected_timing_samples,
        }
        inference = sorted(self.inference_ms)
        result["inference_ms_p50"] = inference[len(inference) // 2] if inference else None
        result["inference_ms_p95"] = inference[min(len(inference) - 1, int(len(inference) * .95))] if inference else None
        for name in ("observation_age_ms", "send_lag_frames", "ack_delay_frames", "action_duration_frames"):
            values = sorted(getattr(self, name))
            result[name + "_mean"] = sum(values) / len(values) if values else 0.0
            result[name + "_p95"] = values[min(len(values) - 1, int(len(values) * 0.95))] if values else 0.0
        return result
