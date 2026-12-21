#pragma once
#include <Windows.h>
#include <cstdint>
#include <cstddef>
#include "SharedState.hpp"
#include "CombatEvidence.hpp"
#include "ReplayResources.hpp"
#include "ReplayMaskRecorder.hpp"

namespace SokuPpo {
    inline constexpr std::uint32_t Magic = 0x53505031;
    inline constexpr std::uint32_t Capacity = 128;
    struct Header {
        std::uint32_t magic, version, payloadBytes, capacity, slotBytes, processId;
        volatile LONG written;
        std::uint32_t reserved;
    };
    struct Slot {
        volatile LONG guard;
        std::uint32_t serial;
        SokuData::StatePayload payload;
        CombatEvidence combat;
    };
    struct Stream { Header header; Slot slots[Capacity]; };
    static_assert(sizeof(Header) == 32);
    static_assert(offsetof(Slot, payload) == 8);

    class PpoFramePublisher {
    public:
        ~PpoFramePublisher() { close(); }
        bool initialize();
        void publish(const SokuData::StatePayload &payload, const SokuDataBridge::ReplayResources *resources = nullptr);
        bool finishReplayRecording(bool complete) { return maskRecorder_.finish(complete); }
        void close();
    private:
        HANDLE mapping_ = nullptr;
        Stream *stream_ = nullptr;
        std::uint32_t serial_ = 0;
        ReplayMaskRecorder maskRecorder_;
    };
}
