#pragma once
#include <Windows.h>
#include <cstdint>
#include "SharedState.hpp"

namespace SokuPpo::NativeInput {
    constexpr unsigned Capacity = 128, EventCapacity = 128;
    enum EventKind : std::uint32_t { ActionApplied = 1, Parsed = 2, Buffered = 3, ObjectCreated = 4,
        InputDispatched = 5, MoveLockQueried = 6, AirTechAttempted = 7, InputReturned = 8,
        PhysicsEntered = 9, PhysicsReturned = 10 };
    // 独立旁路协议：保留真实调用顺序与动作代次，不改变 PPO/REP 的既有布局。
    struct Event {
        std::uint32_t sequence, kind, actionSerial, sourceAction, targetAction, block, pose;
        std::uint32_t command, movement;
        std::int32_t bufferTimer, horizontal, vertical;
        std::uint32_t buttons, presses, bufferedButtons, objectAction;
        std::int32_t extraCount;
        std::uint32_t extra[4], caller, created, actionFrame;
        // 所有条件来自此自然调用点；未知字段必须以conditionsValid区分，不能混用帧末值。
        std::uint32_t conditionsValid, flags;
        std::int32_t moveLock, actionLock, collision, spirit, facing, grounded, airborneMechanics;
        std::int32_t untech, realLimit, opponentTimeStop, hitstop, flightCounter, confusion, targetMoveLock;
        std::uint32_t releasedButtons;
        std::int32_t stopwatch, ownTimeStop;
    };
    struct Player {
        std::uint32_t available, observerAvailable, identity, actionSerial, eventSequence, eventCount;
        std::int32_t keys[8], keyUp[6], bufferedKeys[8];
        std::int32_t bufferTimer, grounded, airborneMechanics, reimu8ba, confusion, opponentTimeStop;
        std::int32_t stopwatch, ownTimeStop;
        std::int32_t inputType, opponentInputType;
        std::uint32_t closeADistanceBits[2];
        std::uint8_t parserCodes[2][16];
        Event events[EventCapacity];
    };
    struct Slot {
        volatile LONG guard;
        std::uint32_t serialLow, serialHigh, battleFrame, currentRound;
        Player players[2];
    };
    struct Stream {
        std::uint32_t magic, version, structureSize, processId, capacity, slotBytes;
        Slot slots[Capacity];
    };
    static_assert(sizeof(Event) == 172);
    static_assert(sizeof(Player) == 22208);
    static_assert(sizeof(Slot) == 44436);
    bool initialize();
    void beginFrame();
    bool actionGeneration(const void *player, std::uint32_t &identity, std::uint32_t &generation);
    void publish(const SokuData::StatePayload &payload);
    void close();
}
