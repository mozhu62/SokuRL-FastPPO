from __future__ import annotations


# 沿用工作区 soku_ppo/configs/cpu_reimu.yaml 的场地边界，不能把角色坐标当作窗口像素。
STAGE_LEFT = 40.0
STAGE_RIGHT = 1240.0

# tools/SokuLib-dev/src/CharacterManager.hpp 的 Direction；采集端原样写入 REP CSV。
FACING_LEFT = -1
FACING_RIGHT = 1
