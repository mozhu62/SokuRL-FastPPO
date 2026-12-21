#pragma once
#include <Windows.h>
#include <cstdint>
#include "SharedState.hpp"

namespace SokuPpo {
    struct InputDebugPlayer {
        std::uint32_t available;
        std::int32_t keys[8], bufferedKeys[8];
        std::int32_t bufferTimer;
        std::uint32_t movementCombination, commandCombination, commandBufferSize, copiedCount;
        std::uint16_t commandBuffer[32];
        // 同一采样帧的恢复窗口字段；不能把 untech 未读取伪装成 0。
        std::int32_t untech, realLimit, kdAnimationFinished, isBELocked, effectiveWeather, airborneMechanics;
        std::int32_t gpShort[5];
    };
    struct InputDebugSlot {
        volatile LONG guard;
        std::uint32_t serialLow, serialHigh, battleFrame, currentRound;
        InputDebugPlayer players[2];
    };
    struct InputDebugStream {
        std::uint32_t magic, version, structureSize, processId, capacity, slotBytes;
        InputDebugSlot slots[128];
    };
    static_assert(sizeof(InputDebugPlayer) == 196);
    static_assert(sizeof(InputDebugSlot) == 412);
    static_assert(sizeof(InputDebugStream) == 52760);
    void initializeInputDebug();
    InputDebugSlot captureInputDebug(const SokuData::StatePayload &payload);
    void publishInputDebug(const SokuData::StatePayload &payload);
    void closeInputDebug();
}
