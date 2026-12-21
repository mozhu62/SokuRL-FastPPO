#pragma once
#include <cstdint>
#include "SharedState.hpp"

namespace SokuPpo {
    // PPO 独立扩展，不改变 DQN/查看器使用的 State.v3 布局。全部字段采用固定宽度。
    struct PlayerCombat {
        std::uint32_t address, attackInstance, attackStartedFrame, action;
        std::int32_t collisionType, previousCollisionType, collisionLimit, previousCollisionLimit;
        std::uint32_t contactInMove, airDashCount, groundDashCount, chargedAttack;
        std::int32_t moveLock, actionLock, sequenceLoop, skillCancelCount;
        std::int32_t effectiveLevels[12], learnedLevels[12];
        std::uint32_t skillCancelsUsed[4];
    };
    struct ObjectCombat {
        std::uint32_t address, spawnId, parentAddress, parentSpawnId;
        std::uint32_t rootAttackId, rootPlayer, action;
        std::int32_t lifetime, handleId, collisionType, previousCollisionType;
        std::int32_t collisionLimit, previousCollisionLimit, hitstop;
        std::uint32_t lineage, ownerAddress;
    };
    struct CombatEvidence {
        std::uint32_t version, available, sampleSerialLow, battleFrame, currentRound, capabilities;
        std::uint32_t objectCounts[2];
        PlayerCombat players[2];
        ObjectCombat objects[2][SokuData::MaxObjectsPerPlayer];
    };
    static_assert(sizeof(PlayerCombat) == 176);
    static_assert(sizeof(ObjectCombat) == 64);
    static_assert(sizeof(CombatEvidence) == 16768);

    void resetCombatCapture();
    CombatEvidence captureCombatEvidence(const SokuData::StatePayload &payload);
}
