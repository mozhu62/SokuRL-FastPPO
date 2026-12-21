#pragma once
#include <cstdio>
#include <string>
#include <unordered_map>
#include "CombatEvidence.hpp"
#include "InputDebugPublisher.hpp"
#include "ReplayResources.hpp"

namespace SokuPpo {
#pragma pack(push, 1)
    struct ReplayMaskFrame {
        std::uint64_t serial;
        std::int32_t fields[33];
        float values[10];
        std::int32_t skills[4], levels[4];
        PlayerCombat combat;
        InputDebugPlayer input;
    };
#pragma pack(pop)
    static_assert(sizeof(ReplayMaskFrame) == 584);

    class ReplayMaskRecorder {
    public:
        bool initialize();
        bool enabled() const { return enabled_; }
        void observe(const SokuData::StatePayload &, const SokuDataBridge::ReplayResources &, const CombatEvidence &);
        bool finish(bool complete);
        void close();
    private:
        std::uint32_t patterns(std::uint32_t player, std::uint32_t round);
        std::uint32_t sequences(std::uint32_t player, int block, std::uint32_t round);
        bool enabled_ = false, failed_ = false;
        FILE *frames_ = nullptr, *metadata_ = nullptr;
        std::wstring path_;
        std::uint64_t count_ = 0;
        std::uint32_t nextKey_ = 0;
        std::unordered_map<std::uint64_t, std::uint32_t> patternKeys_, sequenceKeys_;
    };
}
