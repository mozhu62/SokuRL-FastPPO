#include "InputDebugPublisher.hpp"
#include <BattleManager.hpp>
#include <SokuAddresses.hpp>
#include <Player.hpp>
#include <cstring>
#include <string>

namespace {
    HANDLE mapping = nullptr;
    SokuPpo::InputDebugStream *stream = nullptr;

    bool readInput(const SokuLib::CharacterManager *source, SokuPpo::InputDebugPlayer &out) {
        // 容器只复制有界的末尾数据；读取失败整侧作废，绝不传播半份解析状态。
        __try {
            const auto *player = reinterpret_cast<const SokuLib::v2::Player *>(source);
            const auto &input = player->inputData;
            static_assert(sizeof(input.keyInput) == sizeof(out.keys));
            std::memcpy(out.keys, &input.keyInput, sizeof(out.keys));
            std::memcpy(out.bufferedKeys, &input.bufferedKeyInput, sizeof(out.bufferedKeys));
            out.bufferTimer = static_cast<signed char>(input.bufferTimer);
            out.movementCombination = input.movementCombination.value;
            out.commandCombination = input.commandCombination.value;
            out.untech = player->untech;
            out.realLimit = player->realLimit;
            out.kdAnimationFinished = player->kdAnimationFinished;
            out.isBELocked = player->isBELocked;
            out.effectiveWeather = player->weatherId;
            out.airborneMechanics = !player->isOnGround() || player->unknown4C4 != 0;
            for (int i = 0; i < 5; ++i) out.gpShort[i] = player->gpShort[i];
            const auto &buffer = input.commandInputBuffer;
            if (buffer.m_size > 4096 || buffer.m_blockCount > 4096) return false;
            if (buffer.m_size && (!buffer.m_table || !buffer.m_blockCount ||
                buffer.m_size > buffer.m_blockCount * 8)) return false;
            out.commandBufferSize = static_cast<std::uint32_t>(buffer.m_size);
            out.copiedCount = out.commandBufferSize < 32 ? out.commandBufferSize : 32;
            for (std::uint32_t i = 0; i < out.copiedCount; ++i) {
                const auto offset = buffer.m_offset + buffer.m_size - out.copiedCount + i;
                const auto block = (offset / 8) % buffer.m_blockCount;
                if (!buffer.m_table[block]) return false;
                out.commandBuffer[i] = buffer.m_table[block][offset % 8];
            }
            out.available = 1;
            return true;
        } __except (EXCEPTION_EXECUTE_HANDLER) { return false; }
    }
}

namespace SokuPpo {
    void initializeInputDebug() {
        closeInputDebug();
        const auto name = L"Local\\SokuDataBridge.InputDebug.v2." + std::to_wstring(GetCurrentProcessId());
        mapping = CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, 0, sizeof(InputDebugStream), name.c_str());
        if (!mapping) return;
        stream = static_cast<InputDebugStream *>(MapViewOfFile(mapping, FILE_MAP_ALL_ACCESS, 0, 0, sizeof(InputDebugStream)));
        if (!stream) { closeInputDebug(); return; }
        std::memset(stream, 0, sizeof(*stream));
        stream->version = 2;
        stream->structureSize = sizeof(*stream);
        stream->processId = GetCurrentProcessId();
        stream->capacity = 128;
        stream->slotBytes = sizeof(InputDebugSlot);
        MemoryBarrier();
        stream->magic = 0x53494431;
    }

    InputDebugSlot captureInputDebug(const SokuData::StatePayload &payload) {
        InputDebugSlot captured{};
        captured.serialLow = static_cast<std::uint32_t>(payload.sampleSerial);
        captured.serialHigh = static_cast<std::uint32_t>(payload.sampleSerial >> 32);
        captured.battleFrame = payload.battleFrame;
        captured.currentRound = payload.currentRound;
        if (payload.inBattle) {
            auto manager = *reinterpret_cast<SokuLib::BattleManager **>(SokuLib::ADDR_BATTLE_MANAGER);
            if (manager) {
                const SokuLib::CharacterManager *players[] = {&manager->leftCharacterManager, &manager->rightCharacterManager};
                for (int side = 0; side < 2; ++side)
                    if (!readInput(players[side], captured.players[side])) captured.players[side] = {};
            }
        }
        return captured;
    }

    void publishInputDebug(const SokuData::StatePayload &payload) {
        if (!stream) return;
        const auto captured = captureInputDebug(payload);
        auto &slot = stream->slots[payload.sampleSerial % 128];
        InterlockedIncrement(&slot.guard);
        MemoryBarrier();
        // 保持原有 PPO v3 ABI，调试环按同一 sampleSerial 对齐。
        std::memcpy(reinterpret_cast<char *>(&slot) + 4, reinterpret_cast<const char *>(&captured) + 4, sizeof(slot) - 4);
        MemoryBarrier();
        InterlockedIncrement(&slot.guard);
    }

    void closeInputDebug() {
        if (stream) UnmapViewOfFile(stream);
        if (mapping) CloseHandle(mapping);
        stream = nullptr;
        mapping = nullptr;
    }
}
