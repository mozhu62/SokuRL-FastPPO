#include "NativeGateSnapshot.hpp"
#include <Player.hpp>
#include <cstring>
#include <string>

namespace {
    using namespace SokuPpo::NativeGate;
    HANDLE mapping = nullptr;
    Stream *stream = nullptr;
    Snapshot captured[2]{};
    bool active[2]{};
    Slot::Dispatch dispatched[2]{};
    bool dispatchActive[2]{};
    constexpr short targets[] = {
#include "NativeGateTargets.inc"
    };
    static_assert(sizeof(targets)/sizeof(targets[0]) <= TableCapacity);
    template<typename T> T at(const void *p, unsigned offset) {
        T value{};
        std::memcpy(&value, static_cast<const char *>(p)+offset, sizeof(value));
        return value;
    }
    bool capture(const void *raw, Snapshot &out) noexcept {
        __try {
            const auto *p = static_cast<const SokuLib::v2::Player *>(raw);
            const auto *opponent = at<const void *>(p, 0x170);
            const auto *frame = at<const void *>(p, 0x158);
            const auto *segment = at<const void *>(p, 0x15C);
            if (!opponent || !frame || !segment) return false;
            out.action = at<std::uint16_t>(p, 0x13C); out.block = at<std::uint16_t>(p, 0x13E);
            out.actionFrame = at<std::uint32_t>(p, 0x144);
            out.actionLock = at<std::int16_t>(segment, 0x12); out.moveLock = at<std::int16_t>(segment, 0x10);
            out.flags = at<std::uint32_t>(frame, 0x4C); out.collision = at<std::int32_t>(p, 0x190);
            out.facing = at<std::int8_t>(p, 0x104);
            const auto &input = p->inputData;
            std::memcpy(out.keys, &input.keyInput, sizeof(out.keys));
            std::memcpy(out.bufferedKeys, &input.bufferedKeyInput, sizeof(out.bufferedKeys));
            std::memcpy(out.keyUp, &input.keyUpA, sizeof(out.keyUp));
            out.movement = input.movementCombination.value; out.command = input.commandCombination.value;
            out.bufferTimer = static_cast<signed char>(input.bufferTimer);
            out.grounded = p->isOnGround() && !p->unknown4C4;
            out.airDashCount = at<std::int8_t>(p, 0x49B); out.effectiveWeather = p->weatherId;
            out.maxSpirit = at<std::int16_t>(p, 0x4A0); out.beLocked = p->isBELocked;
            out.spirit = at<std::int16_t>(p, 0x49E); out.reimu8ba = at<std::uint8_t>(p, 0x8BA);
            out.confusion = at<std::int16_t>(p, 0x524); out.stopwatch = p->stopwatchTimeLeft;
            out.hitstop = p->hitStop; out.opponentTimeStop = at<std::int16_t>(opponent, 0x4A8);
            for (unsigned i = 0; i < 12; ++i) out.effectiveLevels[i] = static_cast<signed char>(p->effectiveSkillLevel[i]);
            for (unsigned i = 0; i < 4; ++i) out.cancels[i] = p->skillCancelsUsed[i];
            std::memcpy(out.closeADistanceBits, reinterpret_cast<const void *>(0x85B900), sizeof(out.closeADistanceBits));
            out.xBits = at<std::uint32_t>(p, 0xEC); out.opponentXBits = at<std::uint32_t>(opponent, 0xEC);
            out.yBits = at<std::uint32_t>(p, 0xF0); out.speedYBits = at<std::uint32_t>(p, 0xF8);
            unsigned short controlWord;
            __asm fnstcw controlWord
            out.fpuControl = controlWord;
            // 直接只读已加载表，不额外调用getMoveLock，更不调用选择函数或setAction。
            const auto *table = p->gameData.patternMap;
            if (!table || !table->head || table->size < 1 || table->size > 2048) return false;
            for (const auto target : targets) {
                auto *node = table->head->parent;
                unsigned steps = 0;
                while (node != table->head) {
                    if (!node || node->isNil || ++steps > 64) return false;
                    if (target == node->val.first) {
                        if (!node->val.second) return false;
                        out.tableLocks[out.tableCount++] = {target, at<std::int16_t>(node->val.second, 0x10)};
                        break;
                    }
                    node = target < node->val.first ? node->left : node->right;
                }
            }
            return true;
        } __except(EXCEPTION_EXECUTE_HANDLER) { return false; }
    }
}

namespace SokuPpo::NativeGate {
    bool initialize() {
        close();
        const auto name = L"Local\\SokuDataBridge.NativeGate.v2."+std::to_wstring(GetCurrentProcessId());
        mapping = CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, 0, sizeof(Stream), name.c_str());
        if (!mapping) return false;
        stream = static_cast<Stream *>(MapViewOfFile(mapping, FILE_MAP_ALL_ACCESS, 0, 0, sizeof(Stream)));
        if (!stream) { close(); return false; }
        std::memset(stream, 0, sizeof(*stream));
        stream->version = 2; stream->structureSize = sizeof(Stream); stream->processId = GetCurrentProcessId();
        stream->capacity = Capacity; stream->slotBytes = sizeof(Slot);
        MemoryBarrier(); stream->magic = 0x53474F31;
        return true;
    }
    void beginFrame() {
        captured[0] = {}; captured[1] = {}; active[0] = active[1] = false;
        dispatched[0] = {}; dispatched[1] = {}; dispatchActive[0] = dispatchActive[1] = false;
    }
    void enter(int side, const void *player, std::uint32_t identity, std::uint32_t sequence,
               std::uint32_t serial, std::uint32_t capabilities) {
        if (!stream || side < 0 || side > 1) return;
        if (dispatchActive[side]) ++dispatched[side].handlerCalls;
        const auto count = captured[side].captureCount+1;
        captured[side] = {};
        auto &out = captured[side];
        out.captureCount = count; out.identity = identity; out.entrySequence = sequence;
        out.entryActionSerial = serial; out.observerCapabilities = capabilities;
        out.available = capture(player, out);
        if (!out.available) out.errors |= 1;
        active[side] = out.available != 0;
    }
    void queried(int side, short target, short value) {
        if (side < 0 || side > 1 || !active[side]) return;
        auto &out = captured[side];
        if (out.lockCount == LockCapacity) { out.errors |= 2; return; }
        out.locks[out.lockCount++] = {target, value};
    }
    void selected(int side, short target) {
        if (side < 0 || side > 1 || !active[side]) return;
        auto &out = captured[side];
        if (out.selectedCount == SelectionCapacity) { out.errors |= 4; return; }
        out.selected[out.selectedCount++] = static_cast<unsigned short>(target);
    }
    void returned(int side, const void *player, std::uint32_t sequence, std::uint32_t serial) {
        if (side < 0 || side > 1 || !active[side]) return;
        auto &out = captured[side];
        out.returnSequence = sequence; out.returnActionSerial = serial;
        __try {
            out.actualAction = at<std::uint16_t>(player, 0x13C);
            out.actualBlock = at<std::uint16_t>(player, 0x13E);
            out.actualFrame = at<std::uint32_t>(player, 0x144);
        } __except(EXCEPTION_EXECUTE_HANDLER) { out.errors |= 8; }
        active[side] = false;
    }
    void dispatchEnter(int side, const void *raw, std::uint32_t identity, std::uint32_t capabilities) {
        if (!stream || side < 0 || side > 1) return;
        const auto count = dispatched[side].captureCount+1;
        auto &out = dispatched[side]; out = {};
        out.captureCount = count; out.identity = identity; out.observerCapabilities = capabilities;
        __try {
            const auto *p = static_cast<const SokuLib::v2::Player *>(raw);
            const auto *opponent = at<const void *>(p, 0x170);
            const auto *vtable = at<const void *>(p, 0);
            if (!opponent || !vtable) { out.errors |= 1; return; }
            out.action = at<std::uint16_t>(p, 0x13C); out.actionFrame = at<std::uint32_t>(p, 0x144);
            out.hitstop = at<std::int16_t>(p, 0x196); out.opponentTimeStop = at<std::int16_t>(opponent, 0x4A8);
            out.handlerAddress = at<std::uint32_t>(vtable, 0x50);
            out.bufferTimer = static_cast<signed char>(p->inputData.bufferTimer);
            std::memcpy(out.bufferedKeys, &p->inputData.bufferedKeyInput, sizeof(out.bufferedKeys));
            std::memcpy(out.keyUp, &p->inputData.keyUpA, sizeof(out.keyUp));
            out.available = 1; dispatchActive[side] = true;
        } __except(EXCEPTION_EXECUTE_HANDLER) { out.errors |= 1; }
    }
    void dispatchReturn(int side, const void *raw) {
        if (side < 0 || side > 1 || !dispatchActive[side]) return;
        auto &out = dispatched[side];
        __try {
            const auto *p = static_cast<const SokuLib::v2::Player *>(raw);
            out.afterAction = at<std::uint16_t>(p, 0x13C); out.afterActionFrame = at<std::uint32_t>(p, 0x144);
            out.afterBufferTimer = static_cast<signed char>(p->inputData.bufferTimer);
            std::memcpy(out.afterBufferedKeys, &p->inputData.bufferedKeyInput, sizeof(out.afterBufferedKeys));
            std::memcpy(out.afterKeyUp, &p->inputData.keyUpA, sizeof(out.afterKeyUp));
            out.returned = 1;
        } __except(EXCEPTION_EXECUTE_HANDLER) { out.errors |= 2; }
        dispatchActive[side] = false;
    }
    void publish(const SokuData::StatePayload &payload, std::uint32_t observerCapabilities) {
        if (!stream) return;
        auto &slot = stream->slots[payload.sampleSerial % Capacity];
        InterlockedIncrement(&slot.guard); MemoryBarrier();
        slot.serialLow = static_cast<std::uint32_t>(payload.sampleSerial);
        slot.serialHigh = static_cast<std::uint32_t>(payload.sampleSerial >> 32);
        slot.battleFrame = payload.battleFrame; slot.currentRound = payload.currentRound;
        for (int side = 0; side < 2; ++side) {
            slot.players[side] = payload.inBattle ? captured[side] : Snapshot{};
            slot.dispatch[side] = payload.inBattle ? dispatched[side] : Slot::Dispatch{};
            slot.dispatch[side].observerCapabilities = observerCapabilities;
        }
        MemoryBarrier(); InterlockedIncrement(&slot.guard);
    }
    void close() {
        if (stream) UnmapViewOfFile(stream);
        if (mapping) CloseHandle(mapping);
        stream = nullptr; mapping = nullptr; beginFrame();
    }
}
