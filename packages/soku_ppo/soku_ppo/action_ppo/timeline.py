"""按发布顺序还原采样间隔；不插值、不用最新状态填补缺帧。"""
from soku_ppo.action_level.state import from_payload


def observed_frames(session, current, previous):
    if previous is not None and current[0].pid == previous[0].pid and current[0].serial > previous[0].serial:
        for payload in session.history_payloads:
            if int(payload.gameProcessId) != current[0].pid:
                continue
            if not previous[0].serial < int(payload.sampleSerial) < current[0].serial:
                continue
            # 资源/调试旁路允许缺失并保持未知；历史帧只做回读，绝不参与 Mask 放行。
            if payload.resources_frame is None:
                payload.resources_frame = session.base.stream._read_matching_resources(payload)
            states = tuple(from_payload(payload, session.base.debug.read_matching(payload, side), side)
                           for side in (0, 1))
            yield states, payload, False
    yield current, session.payload, True
