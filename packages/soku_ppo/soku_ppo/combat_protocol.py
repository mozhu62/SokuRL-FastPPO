from __future__ import annotations

import ctypes


class PlayerCombat(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint32) for name in
                ("address", "attackInstance", "attackStartedFrame", "action")]
    _fields_ += [(name, ctypes.c_int32) for name in
                ("collisionType", "previousCollisionType", "collisionLimit", "previousCollisionLimit")]
    _fields_ += [(name, ctypes.c_uint32) for name in
                ("contactInMove", "airDashCount", "groundDashCount", "chargedAttack")]
    _fields_ += [(name, ctypes.c_int32) for name in
                ("moveLock", "actionLock", "sequenceLoop", "skillCancelCount")]
    _fields_ += [("effectiveLevels", ctypes.c_int32 * 12), ("learnedLevels", ctypes.c_int32 * 12),
                ("skillCancelsUsed", ctypes.c_uint32 * 4)]


class ObjectCombat(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint32) for name in
                ("address", "spawnId", "parentAddress", "parentSpawnId", "rootAttackId", "rootPlayer", "action")]
    _fields_ += [(name, ctypes.c_int32) for name in
                ("lifetime", "handleId", "collisionType", "previousCollisionType",
                 "collisionLimit", "previousCollisionLimit", "hitstop")]
    _fields_ += [("lineage", ctypes.c_uint32), ("ownerAddress", ctypes.c_uint32)]


class CombatEvidence(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint32) for name in
                ("version", "available", "sampleSerialLow", "battleFrame", "currentRound", "capabilities")]
    _fields_ += [("objectCounts", ctypes.c_uint32 * 2), ("players", PlayerCombat * 2),
                ("objects", (ObjectCombat * 128) * 2)]


def decode_evidence(raw: bytes, payload) -> CombatEvidence:
    if ctypes.sizeof(CombatEvidence) != 16768 or len(raw) != 16768:
        raise RuntimeError("PPO战斗扩展布局尺寸不一致")
    result = CombatEvidence.from_buffer_copy(raw)
    if (result.version != 1 or result.sampleSerialLow != (int(payload.sampleSerial) & 0xFFFFFFFF) or
            result.battleFrame != payload.battleFrame or result.currentRound != payload.currentRound):
        raise RuntimeError("PPO战斗扩展与基础帧不一致，拒绝使用错帧资源/伤害来源")
    if any(count > 128 for count in result.objectCounts):
        raise RuntimeError("PPO战斗扩展对象数量越界")
    return result
