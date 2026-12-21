#include "NativeInputObserver.hpp"
#include "NativeCodeHooks.hpp"
#include "NativeGateSnapshot.hpp"
#include <BattleManager.hpp>
#include <Player.hpp>
#include <Scenes.hpp>
#include <SokuAddresses.hpp>
#include <intrin.h>
#include <algorithm>
#include <cstring>
#include <string>

namespace {
    using namespace SokuPpo::NativeInput;
    using NativePlayer = SokuLib::v2::Player;
    using NativeVoid = void(__thiscall *)(void *);
    using NativeApply = std::uint32_t(__thiscall *)(void *, short);
    using NativeCreate = void *(__thiscall *)(void *, short, float, float, char, char, float *, unsigned);
    using NativeGetLock = std::uint32_t(__thiscall *)(void *, short);
    NativeVoid originalParser = nullptr, originalBuffer = nullptr, originalInput = nullptr;
    NativeApply originalApply = nullptr;
    NativeCreate originalCreate = nullptr;
    NativeGetLock originalGetLock = nullptr;
    NativeVoid originalAirTech = nullptr;
    NativeVoid originalPhysics = nullptr;
    NativeVoid originalDispatch = nullptr;
    Detour parserHook, bufferHook, inputHook, applyHook, createHook;
    Detour lockHook, airTechHook, physicsHook, dispatchHook;
    HANDLE mapping = nullptr;
    Stream *stream = nullptr;
    NativePlayer *players[2]{};
    Player captured[2]{};
    bool hooksReady = false;
    std::uint32_t identityCounter = 0;
    std::uint32_t capabilities() {
        return hooksReady ? 9u | (lockHook.entry ? 2u : 0u) | (airTechHook.entry ? 4u : 0u)
            | (physicsHook.entry ? 16u : 0u) | (dispatchHook.entry ? 32u : 0u) : 0u;
    }

    int sideOf(void *player) {
        for (int side = 0; side < 2; ++side)
            if (players[side] == player && players[side]->characterIndex == 0) return side;
        return -1;
    }
    template<typename T> T at(const void *player, unsigned offset) {
        T value{};
        std::memcpy(&value, static_cast<const char *>(player)+offset, sizeof(value));
        return value;
    }
    std::uint32_t buttons(const std::int32_t *keys, bool edge = false) {
        return ((edge ? keys[2] == 1 : keys[2] > 0) ? 1u : 0u)
             | ((edge ? keys[5] == 1 : keys[5] > 0) ? 2u : 0u)
             | ((edge ? keys[3] == 1 : keys[3] > 0) ? 4u : 0u)
             | ((edge ? keys[4] == 1 : keys[4] > 0) ? 8u : 0u)
             | ((edge ? keys[6] == 1 : keys[6] > 0) ? 16u : 0u)
             | ((edge ? keys[7] == 1 : keys[7] > 0) ? 32u : 0u);
    }
    bool readState(int side) {
        auto &out = captured[side];
        __try {
            const auto *p = players[side];
            std::memcpy(out.keys, &p->inputData.keyInput, sizeof(out.keys));
            std::memcpy(out.keyUp, &p->inputData.keyUpA, sizeof(out.keyUp));
            std::memcpy(out.bufferedKeys, &p->inputData.bufferedKeyInput, sizeof(out.bufferedKeys));
            out.bufferTimer = static_cast<signed char>(p->inputData.bufferTimer);
            out.grounded = p->isOnGround();
            out.airborneMechanics = !out.grounded || p->unknown4C4 != 0;
            out.reimu8ba = p->characterIndex == 0 ? at<std::uint8_t>(p, 0x8BA) : -1;
            out.confusion = at<std::int16_t>(p, 0x524);
            out.stopwatch = p->stopwatchTimeLeft;
            out.ownTimeStop = at<std::int16_t>(p, 0x4A8);
            const auto *opponent = at<const void *>(p, 0x170);
            out.opponentTimeStop = opponent ? at<std::int16_t>(opponent, 0x4A8) : -1;
            out.inputType = at<std::uint8_t>(p, 0x7CC);
            out.opponentInputType = opponent ? at<std::uint8_t>(opponent, 0x7CC) : -1;
            // 4B0623比较此实际double阈值；分两DWORD传输，保持跨进程结构4字节对齐。
            std::memcpy(out.closeADistanceBits, reinterpret_cast<const void *>(0x85B900), sizeof(out.closeADistanceBits));
            constexpr char parserCharacters[] = "NLRD0123456789X";
            constexpr unsigned parserTables[] = {0x883ADC, 0x883B08};
            static_assert(sizeof(parserCharacters) == 16);
            for (unsigned direction = 0; direction < 2; ++direction) {
                for (unsigned i = 0; i < sizeof(parserCharacters)-1; ++i)
                    out.parserCodes[direction][i] = *reinterpret_cast<const std::uint8_t *>(parserTables[direction]+parserCharacters[i]);
                out.parserCodes[direction][15] = 0;
            }
            out.available = 1;
            out.observerAvailable = p->characterIndex == 0 ? capabilities() : 0u;
            return true;
        } __except(EXCEPTION_EXECUTE_HANDLER) { out.available = 0; out.observerAvailable = 0; return false; }
    }
    void readConditions(const NativePlayer *p, Event &e) noexcept {
        e.targetMoveLock = -1;
        __try {
            const auto *frame = at<const std::uint8_t *>(p, 0x158);
            const auto *segment = at<const std::uint8_t *>(p, 0x15C);
            const auto *opponent = at<const void *>(p, 0x170);
            if (!frame || !segment || !opponent) return;
            e.flags = at<std::uint32_t>(frame, 0x4C);
            e.moveLock = at<std::int16_t>(segment, 0x10);
            e.actionLock = at<std::int16_t>(segment, 0x12);
            e.collision = at<std::int32_t>(p, 0x190);
            e.spirit = at<std::int16_t>(p, 0x49E);
            e.facing = at<std::int8_t>(p, 0x104);
            e.grounded = p->isOnGround();
            e.airborneMechanics = !e.grounded || p->unknown4C4 != 0;
            e.untech = p->untech; e.realLimit = p->realLimit;
            e.opponentTimeStop = at<std::int16_t>(opponent, 0x4A8);
            e.hitstop = at<std::int16_t>(p, 0x196);
            e.flightCounter = p->gpShort[3]; e.confusion = at<std::int16_t>(p, 0x524);
            e.stopwatch = p->stopwatchTimeLeft;
            e.ownTimeStop = at<std::int16_t>(p, 0x4A8);
            const auto &input = p->inputData;
            const auto released = [](int value) { return value > 0 && value < 3; };
            e.releasedButtons = (released(input.keyUpA) ? 1u : 0u) | (released(input.keyUpD) ? 2u : 0u)
                | (released(input.keyUpB) ? 4u : 0u) | (released(input.keyUpC) ? 8u : 0u);
            e.conditionsValid = 1;
        } __except(EXCEPTION_EXECUTE_HANDLER) { e.conditionsValid = 0; }
    }
    Event makeEvent(int side, EventKind kind, std::uint32_t source) {
        Event e{};
        const auto *p = players[side];
        e.kind = kind; e.actionSerial = captured[side].actionSerial;
        e.sourceAction = source; e.targetAction = at<std::uint16_t>(p, 0x13C);
        e.block = at<std::uint16_t>(p, 0x13E); e.pose = at<std::uint16_t>(p, 0x140);
        e.actionFrame = at<std::uint32_t>(p, 0x144);
        e.command = p->inputData.commandCombination.value;
        e.movement = p->inputData.movementCombination.value;
        e.bufferTimer = static_cast<signed char>(p->inputData.bufferTimer);
        std::int32_t keys[8], buffered[8];
        std::memcpy(keys, &p->inputData.keyInput, sizeof(keys));
        std::memcpy(buffered, &p->inputData.bufferedKeyInput, sizeof(buffered));
        e.horizontal = keys[0]; e.vertical = keys[1];
        e.buttons = buttons(keys); e.presses = buttons(keys, true); e.bufferedButtons = buttons(buffered);
        readConditions(p, e);
        return e;
    }
    void record(int side, Event e) {
        auto &out = captured[side];
        e.sequence = ++out.eventSequence;
        out.events[(e.sequence-1) % EventCapacity] = e;
        out.eventCount = std::min(out.eventCount+1, EventCapacity);
    }
    void __fastcall onParser(void *p, void *) {
        originalParser(p);
        const auto side = sideOf(p);
        if (side >= 0) record(side, makeEvent(side, Parsed, at<std::uint16_t>(p, 0x13C)));
    }
    void __fastcall onBuffer(void *p, void *) {
        originalBuffer(p);
        const auto side = sideOf(p);
        if (side >= 0) record(side, makeEvent(side, Buffered, at<std::uint16_t>(p, 0x13C)));
    }
    void __fastcall onInput(void *p, void *) {
        const auto side = sideOf(p);
        std::uint32_t beginSequence = 0, beginSerial = 0, source = 0;
        if (side >= 0) {
            source = at<std::uint16_t>(p, 0x13C);
            beginSerial = captured[side].actionSerial;
            auto entry = makeEvent(side, InputDispatched, source);
            // 保存真实handleInputs入口的门禁字段；只读，不调用原生选择函数作探测。
            entry.extraCount = 3;
            entry.extra[0] = static_cast<std::uint16_t>(at<std::int16_t>(p, 0x84C));
            entry.extra[1] = static_cast<std::uint16_t>(at<std::int16_t>(p, 0x4A8));
            entry.extra[2] = at<std::uint8_t>(p, 0x8BA);
            record(side, entry);
            beginSequence = captured[side].eventSequence;
            SokuPpo::NativeGate::enter(side, p, captured[side].identity, beginSequence, beginSerial,
                capabilities());
        }
        originalInput(p);
        if (side >= 0) {
            auto returned = makeEvent(side, InputReturned, source);
            // 用入口事件号配对完整调用；没有setAction只说明本次没有应用动作，不能冒充拒绝原因。
            returned.extraCount = 2;
            returned.extra[0] = beginSequence;
            returned.extra[1] = beginSerial;
            record(side, returned);
            SokuPpo::NativeGate::returned(side, p, captured[side].eventSequence, captured[side].actionSerial);
        }
    }
    std::uint32_t __fastcall onGetLock(void *p, void *, short action) {
        const auto result = originalGetLock(p, action);
        const auto side = sideOf(p);
        if (side >= 0) {
            SokuPpo::NativeGate::queried(side, action, static_cast<short>(result));
            auto e = makeEvent(side, MoveLockQueried, at<std::uint16_t>(p, 0x13C));
            e.objectAction = static_cast<std::uint16_t>(action);
            // 锁值使用AX；返回时仍保留原始完整EAX，避免观测改变调用方的寄存器结果。
            e.targetMoveLock = static_cast<short>(result);
            e.caller = reinterpret_cast<std::uint32_t>(_ReturnAddress());
            record(side, e);
        }
        return result;
    }
    void __fastcall onAirTech(void *p, void *) {
        const auto side = sideOf(p);
        if (side >= 0) record(side, makeEvent(side, AirTechAttempted, at<std::uint16_t>(p, 0x13C)));
        originalAirTech(p);
    }
    void __fastcall onDispatch(void *p, void *) {
        const auto side = sideOf(p);
        if (side >= 0) SokuPpo::NativeGate::dispatchEnter(side, p, captured[side].identity, capabilities());
        originalDispatch(p);
        if (side >= 0) SokuPpo::NativeGate::dispatchReturn(side, p);
    }
    void __fastcall onPhysics(void *p, void *) {
        const auto side = sideOf(p);
        std::uint32_t entry = 0;
        if (side >= 0) {
            auto event = makeEvent(side, PhysicsEntered, at<std::uint16_t>(p, 0x13C));
            const auto *opponent = at<const void *>(p, 0x170);
            event.extraCount = 2;
            event.extra[0] = at<std::uint8_t>(p, 0x7CC);
            event.extra[1] = opponent ? at<std::uint8_t>(opponent, 0x7CC) : 0xFFFFFFFFu;
            record(side, event); entry = captured[side].eventSequence;
        }
        originalPhysics(p);
        if (side >= 0) {
            auto event = makeEvent(side, PhysicsReturned, at<std::uint16_t>(p, 0x13C));
            event.extraCount = 1; event.extra[0] = entry;
            record(side, event);
        }
    }
    std::uint32_t __fastcall onApply(void *p, void *, short requested) {
        const auto side = sideOf(p);
        const auto source = side >= 0 ? at<std::uint16_t>(p, 0x13C) : 0;
        const auto caller = reinterpret_cast<std::uint32_t>(_ReturnAddress());
        if (side >= 0) {
            SokuPpo::NativeGate::selected(side, requested);
            ++captured[side].actionSerial;
        }
        // 只观察游戏自然调用，保留原始 EAX；它不是统一的成功布尔值。
        const auto opaque = originalApply(p, requested);
        if (side >= 0) {
            auto e = makeEvent(side, ActionApplied, source);
            e.objectAction = static_cast<std::uint16_t>(requested); e.caller = caller;
            record(side, e);
        }
        return opaque;
    }
    void *__fastcall onCreate(void *p, void *, short action, float x, float y,
                              char direction, char layer, float *extra, unsigned count) {
        const auto side = sideOf(p);
        Event e{};
        if (side >= 0) {
            e = makeEvent(side, ObjectCreated, at<std::uint16_t>(p, 0x13C));
            e.objectAction = static_cast<std::uint16_t>(action);
            e.caller = reinterpret_cast<std::uint32_t>(_ReturnAddress());
            e.extraCount = -1;
            __try {
                if (extra || !count) {
                    e.extraCount = static_cast<int>(std::min(count, 4u));
                    if (e.extraCount) std::memcpy(e.extra, extra, e.extraCount*sizeof(float));
                }
            } __except(EXCEPTION_EXECUTE_HANDLER) { e.extraCount = -1; }
        }
        void *created = originalCreate(p, action, x, y, direction, layer, extra, count);
        if (side >= 0) {
            // 记录工厂真实返回的对象身份，不通过对象总数猜测是否发弹。
            e.created = reinterpret_cast<std::uint32_t>(created);
            record(side, e);
        }
        return created;
    }
    bool removeHooks() {
        bool ok = restore(dispatchHook);
        ok = restore(physicsHook) && ok;
        ok = restore(airTechHook) && ok;
        ok = restore(lockHook) && ok; ok = restore(inputHook) && ok;
        ok = restore(createHook) && ok; ok = restore(applyHook) && ok;
        ok = restore(bufferHook) && ok; ok = restore(parserHook) && ok;
        hooksReady = false;
        return ok;
    }
    bool installHooks() {
        if (install<5>(parserHook, 0x487020, reinterpret_cast<void *>(&onParser), {0x56,0x6A,0x0F,0x8B,0xF1}, originalParser)
            && install<5>(bufferHook, 0x46D5D0, reinterpret_cast<void *>(&onBuffer), {0x51,0x56,0x57,0x8B,0xF1}, originalBuffer)
            && install<5>(applyHook, 0x464930, reinterpret_cast<void *>(&onApply), {0x8B,0x44,0x24,0x04,0x56}, originalApply)
            && install<5>(createHook, 0x46EB30, reinterpret_cast<void *>(&onCreate), {0xD9,0x44,0x24,0x0C,0x56}, originalCreate)
            && install<5>(inputHook, 0x4AE670, reinterpret_cast<void *>(&onInput), {0x83,0xEC,0x08,0x53,0x56}, originalInput)) {
            hooksReady = true;
            // 辅助观测可单独不可用；不能因第三方改写纯查询入口而破坏已经可用的核心旁路。
            if (!install<8>(lockHook, 0x489610, reinterpret_cast<void *>(&onGetLock),
                    {0x83,0xEC,0x08,0x0F,0xBF,0x44,0x24,0x0C}, originalGetLock))
                OutputDebugStringW(L"SokuDataBridge: native move-lock observer unavailable\n");
            if (!install<9>(airTechHook, 0x463890, reinterpret_cast<void *>(&onAirTech),
                    {0x56,0x8B,0xF1,0x8B,0x86,0x58,0x01,0x00,0x00}, originalAirTech))
                OutputDebugStringW(L"SokuDataBridge: native air-tech observer unavailable\n");
            if (!install<11>(dispatchHook, 0x463CE0, reinterpret_cast<void *>(&onDispatch),
                    {0x56,0x8B,0xF1,0x66,0x83,0xBE,0x96,0x01,0x00,0x00,0x00}, originalDispatch))
                OutputDebugStringW(L"SokuDataBridge: outer input dispatcher observer unavailable\n");
            // 定时器逐调用取证按需启用，默认训练不增加这两个事件的采集负担。
            wchar_t timerTrace[2]{};
            if (GetEnvironmentVariableW(L"SOKU_NATIVE_TIMER_TRACE", timerTrace, 2) == 1 && timerTrace[0] == L'1')
                if (!install<5>(physicsHook, 0x487EF0, reinterpret_cast<void *>(&onPhysics),
                        {0xD9,0xEE,0x83,0xEC,0x1C}, originalPhysics))
                    OutputDebugStringW(L"SokuDataBridge: native timer observer unavailable\n");
            return true;
        }
        removeHooks();
        OutputDebugStringW(L"SokuDataBridge: native observer unavailable; entry bytes differ\n");
        return false;
    }
}

namespace SokuPpo::NativeInput {
    bool actionGeneration(const void *player, std::uint32_t &identity, std::uint32_t &generation) {
        if (!hooksReady) return false;
        const auto side = sideOf(const_cast<void *>(player));
        if (side < 0) return false;
        identity = captured[side].identity; generation = captured[side].actionSerial;
        return true;
    }
    bool initialize() {
        close();
        const auto name = L"Local\\SokuDataBridge.NativeInput.v3."+std::to_wstring(GetCurrentProcessId());
        mapping = CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, 0, sizeof(Stream), name.c_str());
        if (!mapping) return false;
        stream = static_cast<Stream *>(MapViewOfFile(mapping, FILE_MAP_ALL_ACCESS, 0, 0, sizeof(Stream)));
        if (!stream) { close(); return false; }
        std::memset(stream, 0, sizeof(*stream));
        stream->version = 3; stream->structureSize = sizeof(Stream); stream->processId = GetCurrentProcessId();
        stream->capacity = Capacity; stream->slotBytes = sizeof(Slot);
        installHooks();
        if (!SokuPpo::NativeGate::initialize())
            OutputDebugStringW(L"SokuDataBridge: synchronized native gate snapshot unavailable\n");
        MemoryBarrier(); stream->magic = 0x534E4931;
        return true;
    }
    void beginFrame() {
        SokuPpo::NativeGate::beginFrame();
        if (!stream) return;
        const auto scene = SokuLib::sceneId;
        if (scene != SokuLib::SCENE_BATTLE && scene != SokuLib::SCENE_BATTLESV
            && scene != SokuLib::SCENE_BATTLECL && scene != SokuLib::SCENE_BATTLEWATCH) {
            players[0] = players[1] = nullptr; return;
        }
        auto *manager = *reinterpret_cast<SokuLib::BattleManager **>(SokuLib::ADDR_BATTLE_MANAGER);
        if (!manager) { players[0] = players[1] = nullptr; return; }
        NativePlayer *now[] = {reinterpret_cast<NativePlayer *>(&manager->leftCharacterManager),
                              reinterpret_cast<NativePlayer *>(&manager->rightCharacterManager)};
        for (int side = 0; side < 2; ++side) {
            if (players[side] != now[side]) {
                captured[side] = {}; captured[side].identity = ++identityCounter;
                players[side] = now[side];
            }
        }
    }
    void publish(const SokuData::StatePayload &payload) {
        if (!stream) return;
        auto &slot = stream->slots[payload.sampleSerial % Capacity];
        InterlockedIncrement(&slot.guard); MemoryBarrier();
        slot.serialLow = static_cast<std::uint32_t>(payload.sampleSerial);
        slot.serialHigh = static_cast<std::uint32_t>(payload.sampleSerial >> 32);
        slot.battleFrame = payload.battleFrame; slot.currentRound = payload.currentRound;
        for (int side = 0; side < 2; ++side) {
            if (payload.inBattle && players[side] && readState(side)) slot.players[side] = captured[side];
            else slot.players[side] = {};
        }
        MemoryBarrier(); InterlockedIncrement(&slot.guard);
        SokuPpo::NativeGate::publish(payload, capabilities());
    }
    void close() {
        removeHooks();
        SokuPpo::NativeGate::close();
        if (stream) UnmapViewOfFile(stream);
        if (mapping) CloseHandle(mapping);
        stream = nullptr; mapping = nullptr;
        players[0] = players[1] = nullptr;
        captured[0] = {}; captured[1] = {};
    }
}
