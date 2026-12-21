#include "PpoFramePublisher.hpp"
#include "InputDebugPublisher.hpp"
#include "NativeInputObserver.hpp"
#include "ReplayMaskRecorder.hpp"
#include <cstring>
#include <string>

namespace SokuPpo {
    bool PpoFramePublisher::initialize() {
        close();
        if (!maskRecorder_.initialize()) return false;
        resetCombatCapture();
        initializeInputDebug();
        if (!NativeInput::initialize())
            OutputDebugStringW(L"SokuDataBridge: native input mapping initialization failed\n");
        const auto name = L"Local\\SokuDataBridge.PPO.v3." + std::to_wstring(GetCurrentProcessId());
        mapping_ = CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, 0,
            static_cast<DWORD>(sizeof(Stream)), name.c_str());
        if (!mapping_) return false;
        stream_ = static_cast<Stream *>(MapViewOfFile(mapping_, FILE_MAP_ALL_ACCESS, 0, 0, sizeof(Stream)));
        if (!stream_) { close(); return false; }
        std::memset(stream_, 0, sizeof(Stream));
        stream_->header.version = 3;
        stream_->header.payloadBytes = sizeof(SokuData::StatePayload);
        stream_->header.capacity = Capacity;
        stream_->header.slotBytes = sizeof(Slot);
        stream_->header.processId = GetCurrentProcessId();
        MemoryBarrier();
        stream_->header.magic = Magic;
        return true;
    }

    void PpoFramePublisher::publish(const SokuData::StatePayload &payload, const SokuDataBridge::ReplayResources *resources) {
        if (!stream_) return;
        publishInputDebug(payload);
        NativeInput::publish(payload);
        CombatEvidence combat{};
        try {
            combat = captureCombatEvidence(payload);
        } catch (...) {
            // 扩展采集失败不让序列锁停在写入中；Python收到无效扩展会停止采样。
            resetCombatCapture();
            combat.version = 1;
            combat.sampleSerialLow = static_cast<std::uint32_t>(payload.sampleSerial);
            combat.battleFrame = payload.battleFrame;
            combat.currentRound = payload.currentRound;
            combat.capabilities = 0x1000;
        }
        if (maskRecorder_.enabled() && resources) maskRecorder_.observe(payload, *resources, combat);
        const auto serial = ++serial_;
        auto &slot = stream_->slots[(serial - 1) % Capacity];
        // 每个槽单独使用序列锁；消费者发现覆盖后必须切断轨迹，不能伪造中间帧。
        InterlockedIncrement(&slot.guard);
        MemoryBarrier();
        slot.serial = serial;
        std::memcpy(&slot.payload, &payload, sizeof(payload));
        slot.combat = combat;
        MemoryBarrier();
        InterlockedIncrement(&slot.guard);
        InterlockedExchange(&stream_->header.written, static_cast<LONG>(serial));
    }

    void PpoFramePublisher::close() {
        maskRecorder_.close();
        closeInputDebug();
        NativeInput::close();
        if (stream_) UnmapViewOfFile(stream_);
        if (mapping_) CloseHandle(mapping_);
        stream_ = nullptr;
        mapping_ = nullptr;
        serial_ = 0;
    }
}
