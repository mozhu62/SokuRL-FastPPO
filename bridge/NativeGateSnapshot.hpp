#pragma once
#include <Windows.h>
#include <cstdint>
#include "SharedState.hpp"

namespace SokuPpo::NativeGate {
    constexpr unsigned Capacity = 128, LockCapacity = 64, SelectionCapacity = 8, TableCapacity = 96;
    struct LockQuery { std::int32_t target, value; };
    struct Snapshot {
        std::uint32_t available, captureCount, identity, entrySequence, returnSequence;
        std::uint32_t entryActionSerial, returnActionSerial, errors, observerCapabilities;
        std::int32_t action, block, actionFrame, actionLock, moveLock, flags, collision, facing;
        std::int32_t keys[8], bufferedKeys[8], keyUp[6];
        std::uint32_t movement, command;
        std::int32_t bufferTimer, grounded, airDashCount, effectiveWeather, maxSpirit, beLocked, spirit;
        std::int32_t reimu8ba, confusion, stopwatch, hitstop, opponentTimeStop;
        std::int32_t effectiveLevels[12], cancels[4];
        std::uint32_t closeADistanceBits[2], xBits, opponentXBits, yBits, speedYBits, fpuControl;
        std::uint32_t selectedCount, selected[SelectionCapacity], lockCount;
        LockQuery locks[LockCapacity];
        std::uint32_t actualAction, actualBlock, actualFrame;
        std::uint32_t tableCount;
        LockQuery tableLocks[TableCapacity];
    };
    struct Slot {
        volatile LONG guard;
        std::uint32_t serialLow, serialHigh, battleFrame, currentRound;
        Snapshot players[2];
        struct Dispatch {
            std::uint32_t available, captureCount, identity, returned, errors;
            std::int32_t action, hitstop, opponentTimeStop, bufferTimer;
            std::uint32_t handlerAddress, handlerCalls;
            std::int32_t afterAction, afterBufferTimer;
            std::int32_t bufferedKeys[8], keyUp[6], afterBufferedKeys[8], afterKeyUp[6];
            std::uint32_t actionFrame, afterActionFrame, observerCapabilities;
        } dispatch[2];
    };
    struct Stream {
        std::uint32_t magic, version, structureSize, processId, capacity, slotBytes;
        Slot slots[Capacity];
    };
    static_assert(sizeof(Snapshot) == 1640);
    static_assert(sizeof(Slot::Dispatch) == 176);
    static_assert(sizeof(Slot) == 3652);
    bool initialize();
    void beginFrame();
    void enter(int side, const void *player, std::uint32_t identity, std::uint32_t sequence,
               std::uint32_t serial, std::uint32_t capabilities);
    void queried(int side, short target, short value);
    void selected(int side, short target);
    void returned(int side, const void *player, std::uint32_t sequence, std::uint32_t serial);
    void dispatchEnter(int side, const void *player, std::uint32_t identity, std::uint32_t capabilities);
    void dispatchReturn(int side, const void *player);
    void publish(const SokuData::StatePayload &payload, std::uint32_t observerCapabilities);
    void close();
}
