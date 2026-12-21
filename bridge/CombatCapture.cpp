#include "CombatEvidence.hpp"
#include "NativeInputObserver.hpp"
#include <Windows.h>
#include <BattleManager.hpp>
#include <SokuAddresses.hpp>
#include <Player.hpp>
#include <algorithm>
#include <unordered_map>

namespace {
    struct PlayerTrack {
        std::uint32_t address = 0, action = 0, frame = 0, instance = 0, start = 0, contact = 0;
        std::uint32_t nativeIdentity = 0, nativeGeneration = 0;
        bool nativeValid = false;
        int collision = 0, limit = 0;
    };
    struct ObjectTrack {
        SokuPpo::ObjectCombat value{};
        std::uint32_t seen = 0;
        std::uint32_t born = 0;
    };
    PlayerTrack players[2];
    std::unordered_map<std::uint32_t, ObjectTrack> objects;
    std::uint32_t nextInstance = 0, nextSpawn = 0, lastRound = 0, lastFrame = 0, generation = 0;
    bool wasBattle = false;
    SokuPpo::CombatEvidence lastEvidence{};

    std::uint32_t addressOf(const void *p) {
        return static_cast<std::uint32_t>(reinterpret_cast<std::uintptr_t>(p));
    }

    bool readPlayer(const SokuLib::CharacterManager *source, SokuPpo::PlayerCombat &out) {
        // 只读取已在 SokuLib v2 声明的布局；边界异常使整帧扩展失效，不返回猜测资源。
        __try {
            const auto *p = reinterpret_cast<const SokuLib::v2::Player *>(source);
            if (!p->gameData.sequenceData || !p->gameData.frameData) return false;
            out.address = addressOf(source);
            out.action = p->frameState.actionId;
            out.collisionType = p->collisionType;
            out.collisionLimit = p->collisionLimit;
            out.airDashCount = static_cast<unsigned char>(p->airDashCount);
            out.groundDashCount = static_cast<unsigned char>(p->groundDashCount);
            out.chargedAttack = p->chargedAttack;
            out.skillCancelCount = p->skillCancelCount;
            out.moveLock = p->gameData.sequenceData ? p->gameData.sequenceData->moveLock : -1;
            out.actionLock = p->gameData.sequenceData ? p->gameData.sequenceData->actionLock : -1;
            out.sequenceLoop = p->gameData.sequenceData ? p->gameData.sequenceData->isLoop : -1;
            for (int i = 0; i < 12; ++i) {
                out.effectiveLevels[i] = static_cast<signed char>(p->effectiveSkillLevel[i]);
                out.learnedLevels[i] = static_cast<signed char>(p->skilledSkillLevel[i]);
                if (out.learnedLevels[i] < -1 || out.learnedLevels[i] > 4 ||
                    out.effectiveLevels[i] < -1 || out.effectiveLevels[i] > 4) return false;
            }
            for (int i = 0; i < 4; ++i) out.skillCancelsUsed[i] = p->skillCancelsUsed[i];
            return out.action == static_cast<std::uint32_t>(source->objectBase.action) &&
                   out.collisionType >= 0 && out.collisionType <= 9 && out.airDashCount <= 8;
        } __except (EXCEPTION_EXECUTE_HANDLER) { return false; }
    }

    bool readObject(std::uint32_t address, SokuPpo::ObjectCombat &out) {
        __try {
            const auto *p = reinterpret_cast<const SokuLib::v2::GameObject *>(address);
            out.address = address;
            out.parentAddress = addressOf(p->parentObject);
            out.ownerAddress = addressOf(p->gameData.owner);
            out.action = p->frameState.actionId;
            out.lifetime = p->lifetime;
            out.handleId = p->handleId;
            out.collisionType = p->collisionType;
            out.collisionLimit = p->collisionLimit;
            out.hitstop = p->hitStop;
            return out.lifetime >= 0 && out.collisionType >= 0 && out.collisionType <= 9;
        } __except (EXCEPTION_EXECUTE_HANDLER) { return false; }
    }
}

namespace SokuPpo {
    void resetCombatCapture() {
        players[0] = {}; players[1] = {};
        objects.clear();
        wasBattle = false;
        lastEvidence = {};
        // ID 在整个 DLL 生命周期中不复用，避免下一小局关联到上一小局对象。
    }

    CombatEvidence captureCombatEvidence(const SokuData::StatePayload &payload) {
        CombatEvidence out{};
        out.version = 1;
        out.sampleSerialLow = static_cast<std::uint32_t>(payload.sampleSerial);
        out.battleFrame = payload.battleFrame;
        out.currentRound = payload.currentRound;
        out.capabilities = 1; // 逐帧碰撞快照，不冒充逐次伤害结算 Hook。
        if (!payload.inBattle) { resetCombatCapture(); return out; }
        if (wasBattle && payload.currentRound == lastRound && payload.battleFrame == lastFrame) {
            out = lastEvidence;
            out.sampleSerialLow = static_cast<std::uint32_t>(payload.sampleSerial);
            return out;
        }
        if (!wasBattle || payload.currentRound != lastRound || payload.battleFrame < lastFrame)
            resetCombatCapture();
        const bool continuous = wasBattle && payload.battleFrame == lastFrame + 1;
        wasBattle = true; lastRound = payload.currentRound; lastFrame = payload.battleFrame;
        ++generation;
        auto manager = *reinterpret_cast<SokuLib::BattleManager **>(SokuLib::ADDR_BATTLE_MANAGER);
        if (!manager) return out;
        const SokuLib::CharacterManager *sources[] = {&manager->leftCharacterManager, &manager->rightCharacterManager};
        const SokuData::PlayerState *states[] = {&payload.left, &payload.right};
        for (int side = 0; side < 2; ++side) {
            auto &target = out.players[side];
            if (!readPlayer(sources[side], target)) { resetCombatCapture(); out.capabilities |= 0x100 + side * 0x100; return out; }
            auto &track = players[side];
            const auto &state = *states[side];
            std::uint32_t nativeIdentity = 0, nativeGeneration = 0;
            const bool nativeValid = NativeInput::actionGeneration(sources[side], nativeIdentity, nativeGeneration);
            // 角色内部换段会重置 currentFrame；有原生代次时不能据此拆成新的攻击实例。
            const bool changed = !continuous || track.address != target.address || track.action != state.action ||
                (nativeValid ? !track.nativeValid || track.nativeIdentity != nativeIdentity ||
                    track.nativeGeneration != nativeGeneration : state.actionFrameCount < track.frame);
            if (changed) {
                track.instance = state.action >= 300 && state.action < 700 ? ++nextInstance : 0;
                track.start = payload.battleFrame; track.contact = 0;
            }
            target.previousCollisionType = continuous && !changed ? track.collision : 0;
            target.previousCollisionLimit = continuous && !changed ? track.limit : target.collisionLimit;
            if (target.collisionType == 1 || target.collisionType == 2 || target.collisionType == 7)
                track.contact = 1;
            target.contactInMove = track.contact;
            target.attackInstance = track.instance;
            target.attackStartedFrame = track.start;
            track.address = target.address; track.action = state.action; track.frame = state.actionFrameCount;
            track.nativeIdentity = nativeIdentity; track.nativeGeneration = nativeGeneration; track.nativeValid = nativeValid;
            track.collision = target.collisionType; track.limit = target.collisionLimit;
            out.objectCounts[side] = std::min<std::uint32_t>(state.objectCount, SokuData::MaxObjectsPerPlayer);
            for (std::uint32_t i = 0; i < out.objectCounts[side]; ++i) {
                auto &entity = out.objects[side][i];
                if (!readObject(state.objects[i].objectAddress, entity) || entity.action != state.objects[i].action) {
                    resetCombatCapture(); out.capabilities |= 0x400 + side * 0x400; return out;
                }
                auto found = objects.find(entity.address);
                const bool fresh = found == objects.end() || found->second.seen + 1 != generation ||
                    found->second.value.handleId != entity.handleId || found->second.value.lifetime > entity.lifetime;
                if (fresh) {
                    entity.spawnId = ++nextSpawn;
                    // 初次连接时已经存在的对象不能挂到当前招式；生成关系只是候选证据。
                    if (continuous && entity.lifetime <= 2 && !entity.parentAddress &&
                        state.objects[i].ownerAddress == target.address) {
                        entity.rootAttackId = track.instance;
                        entity.rootPlayer = target.address;
                        entity.lineage = track.instance ? 1 : 0;
                    }
                    entity.previousCollisionType = 0;
                    entity.previousCollisionLimit = entity.collisionLimit;
                } else {
                    const auto &old = found->second.value;
                    entity.spawnId = old.spawnId; entity.rootAttackId = old.rootAttackId;
                    entity.rootPlayer = old.rootPlayer; entity.lineage = old.lineage;
                    entity.parentSpawnId = old.parentSpawnId;
                    entity.previousCollisionType = old.collisionType;
                    entity.previousCollisionLimit = old.collisionLimit;
                }
                const auto born = fresh ? generation : found->second.born;
                objects[entity.address] = {entity, generation, born};
            }
        }
        // 父对象可能排在子对象后面，迭代传播；未找到父代或检测到循环就保持未知。
        for (int pass = 0; pass < 8; ++pass) {
            bool progress = false;
            for (int side = 0; side < 2; ++side) for (std::uint32_t i = 0; i < out.objectCounts[side]; ++i) {
                auto &entity = out.objects[side][i];
                if (!entity.parentAddress || entity.rootAttackId) continue;
                auto parent = objects.find(entity.parentAddress);
                if (parent == objects.end() || parent->second.seen != generation ||
                    parent->second.value.spawnId == entity.spawnId) continue;
                if (parent->second.born > objects[entity.address].born) continue;
                if (entity.parentSpawnId && entity.parentSpawnId != parent->second.value.spawnId) continue;
                entity.parentSpawnId = parent->second.value.spawnId;
                objects[entity.address].value.parentSpawnId = entity.parentSpawnId;
                if (!parent->second.value.rootAttackId) continue;
                entity.rootAttackId = parent->second.value.rootAttackId;
                entity.rootPlayer = parent->second.value.rootPlayer;
                entity.lineage = 2;
                objects[entity.address].value = entity;
                progress = true;
            }
            if (!progress) break;
        }
        for (auto it = objects.begin(); it != objects.end();) {
            if (it->second.seen != generation) it = objects.erase(it); else ++it;
        }
        out.available = 1;
        lastEvidence = out;
        return out;
    }
}
