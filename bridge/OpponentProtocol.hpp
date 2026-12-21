#pragma once
#include <cstdint>
#include <cstddef>

namespace SokuOpponent {
// 两端共用的线协议；不放指针、bool、size_t，Python 也按小端 32 位读取。
constexpr std::uint32_t Magic = 0x534F5031;
constexpr std::uint32_t Version = 1;
constexpr std::uint32_t GameVersion = 0x110A;
constexpr std::uint32_t TimeoutMs = 1000;
struct Channel {
    std::uint32_t magic, version, bytes, gamePid;
    std::uint32_t gameCreationLow, gameCreationHigh, gameVersion, player;
    volatile std::int32_t commandGuard;
    std::uint32_t sequence, senderPid, heartbeat, enabled;
    std::int32_t horizontal, vertical;
    std::uint32_t buttons;
    volatile std::int32_t receiptGuard;
    std::uint32_t appliedSequence, acceptedSender, status, bridgeTick;
    std::uint32_t scene, battleMode, battleSubMode;
    // 回读来自角色实际输入，绝不复制发送命令冒充执行证据。
    std::int32_t actualHorizontal, actualVertical, actualA, actualB;
    std::int32_t actualC, actualD, actualChangeCard, actualSpellcard;
};
static_assert(sizeof(Channel) == 128, "Opponent protocol layout changed");
static_assert(offsetof(Channel, receiptGuard) == 64, "Receipt offset changed");
}
