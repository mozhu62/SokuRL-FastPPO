#include "PpoControl.hpp"
#include "OpponentControl.hpp"
#include <Windows.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <string>
#include <BattleManager.hpp>
#include <BattleMode.hpp>
#include <InputManager.hpp>
#include <Scenes.hpp>

namespace {
    // 单写者命令区与 DLL 回执区分离；字段全部为 32 位，兼容 64 位 Python。
    struct Channel {
        std::uint32_t magic, version, bytes, pid;
        volatile LONG guard;
        std::uint32_t sequence, owner, heartbeat, enabled;
        std::int32_t horizontal, vertical;
        std::uint32_t buttons, confirm;
        volatile LONG appliedSequence;
        std::uint32_t status, bridgeTick;
    };
    static_assert(sizeof(Channel) == 64);
    HANDLE mapping = nullptr;
    Channel *channel = nullptr;
    SokuLib::KeyInput held{};
    bool wasDriving = false;
    bool menuWasDriving = false;
    SokuLib::KeymapManager *controlledManager = nullptr;
    bool previousReadInKeys = false;
    Channel lastStableCommand{};
    bool hasStableCommand = false;

    bool validCommand(const Channel &copy) {
        return copy.owner != 0 && (copy.enabled == 1 || copy.enabled == 2) &&
            GetTickCount() - copy.heartbeat <= 1000 &&
            copy.horizontal >= -1 && copy.horizontal <= 1 &&
            copy.vertical >= -1 && copy.vertical <= 1 &&
            copy.buttons <= 15 && copy.confirm <= 1;
    }

    int advance(int previous, int direction) {
        if (!direction) return 0;
        if ((previous > 0) != (direction > 0) || previous == 0) return direction;
        return direction * std::min(32767, std::abs(previous) + 1);
    }

    bool read(Channel &copy) {
        if (!channel) return false;
        channel->bridgeTick = GetTickCount();
        for (int attempt = 0; attempt < 3; ++attempt) {
            const LONG before = channel->guard;
            if (before & 1) continue;
            MemoryBarrier();
            std::memcpy(&copy, channel, sizeof(copy));
            MemoryBarrier();
            if (before != channel->guard) continue;
            hasStableCommand = validCommand(copy);
            if (hasStableCommand) std::memcpy(&lastStableCommand, &copy, sizeof(copy));
            return hasStableCommand;
        }
        // 写者可能在 guard 为奇数时被系统挂起；竞争不是松键命令。
        // 仅延续仍在原有心跳期限内的完整命令；明确停用、非法值和超时仍立即释放。
        if (hasStableCommand && validCommand(lastStableCommand)) {
            std::memcpy(&copy, &lastStableCommand, sizeof(copy));
            return true;
        }
        hasStableCommand = false;
        return false;
    }

    bool battleAllowed() {
        // VS COM 实机存在 PLAYING2；两个本地子模式均只接管左侧 1P，排除录像。
        // 练习模式用于逐帧图验证；练习木偶没有 2P KeyManager。
        return (SokuLib::mainMode == SokuLib::BATTLE_MODE_VSCOM &&
                (SokuLib::subMode == SokuLib::BATTLE_SUBMODE_PLAYING1 ||
                 SokuLib::subMode == SokuLib::BATTLE_SUBMODE_PLAYING2)) ||
            (SokuLib::mainMode == SokuLib::BATTLE_MODE_PRACTICE &&
                SokuLib::subMode == SokuLib::BATTLE_SUBMODE_PLAYING1) ||
            (SokuLib::mainMode == SokuLib::BATTLE_MODE_VSPLAYER &&
                SokuLib::subMode == SokuLib::BATTLE_SUBMODE_PLAYING2);
    }

    void setManager(SokuLib::KeymapManager *manager, const SokuLib::KeyInput &keys) {
        if (!manager) return;
        if (controlledManager != manager) {
            if (controlledManager) {
                controlledManager->input = {};
                controlledManager->inKeys = {};
                controlledManager->outKeys = {};
                controlledManager->readInKeys = previousReadInKeys;
            }
            controlledManager = manager;
            previousReadInKeys = manager->readInKeys;
            manager->input = {};
        }
        // 战斗主循环会从 inKeys 推进 input 的按住计数；这里再次赋值会令首次按下变成 2，
        // 从而丢失只接受新按下边沿的指令解析和连段先行输入。这里只提供原始按键位。
        SokuLib::Inputs raw{};
        raw.battle.left = keys.horizontalAxis < 0;
        raw.battle.right = keys.horizontalAxis > 0;
        raw.battle.up = keys.verticalAxis < 0;
        raw.battle.down = keys.verticalAxis > 0;
        raw.battle.A = keys.a > 0;
        raw.battle.B = keys.b > 0;
        raw.battle.C = keys.c > 0;
        raw.battle.dash = keys.d > 0;
        manager->inKeys = raw;
        manager->outKeys = raw;
        // 本地对战必须选择 inKeys 输入源，避免原始物理设备轮询覆盖桥接动作。
        manager->readInKeys = true;
    }

    void releaseManager() {
        if (!controlledManager) return;
        setManager(controlledManager, SokuLib::KeyInput{});
        controlledManager->input = {};
        controlledManager->readInKeys = previousReadInKeys;
        controlledManager = nullptr;
    }

    void apply() {
        if (!channel) return;
        Channel command{};
        const bool permitted = battleAllowed() && SokuLib::sceneId == SokuLib::SCENE_BATTLE;
        auto manager = permitted ? *reinterpret_cast<SokuLib::BattleManager **>(SokuLib::ADDR_BATTLE_MANAGER) : nullptr;
        // 普通训练命令仅接管实际对战；结算和选角必须保留游戏的物理键盘轮询。
        const bool enabled = read(command) && command.enabled == 1 && manager && manager->matchState == 2;
        if (!enabled) {
            if (wasDriving) releaseManager();
            held = {};
            wasDriving = false;
            channel->status = 0;
            return;
        }
        held.horizontalAxis = advance(held.horizontalAxis, command.horizontal);
        held.verticalAxis = advance(held.verticalAxis, command.vertical);
        held.a = advance(held.a, command.buttons & 1);
        held.b = advance(held.b, (command.buttons >> 1) & 1);
        held.c = advance(held.c, (command.buttons >> 2) & 1);
        held.d = advance(held.d, (command.buttons >> 3) & 1);
        {
            auto &player = manager->leftCharacterManager;
            if (!player.keyManager || !player.keyManager->keymapManager) {
                releaseManager();
                channel->status = 2;
                return;
            }
            if (SokuLib::mainMode == SokuLib::BATTLE_MODE_VSPLAYER &&
                manager->rightCharacterManager.keyManager &&
                player.keyManager->keymapManager == manager->rightCharacterManager.keyManager->keymapManager) {
                held = {}; wasDriving = false; releaseManager(); channel->status = 2;
                return;
            }
            // 只修改输入源，由原游戏更新角色输入和指令缓冲。
            // 不写 player.keyMap：它是采样端验证游戏实际消费动作的回读证据。
            setManager(player.keyManager->keymapManager, held);
        }
        wasDriving = enabled;
        channel->status = enabled ? 1 : 0;
        if (enabled) InterlockedExchange(&channel->appliedSequence, command.sequence);
    }
}

namespace SokuPpo {
    bool initializeControl() {
        if (channel) return true;
        hasStableCommand = false;
        const auto name = L"Local\\SokuDataBridge.PPOControl.v1." + std::to_wstring(GetCurrentProcessId());
        mapping = CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, 0, sizeof(Channel), name.c_str());
        if (!mapping) return false;
        channel = static_cast<Channel *>(MapViewOfFile(mapping, FILE_MAP_ALL_ACCESS, 0, 0, sizeof(Channel)));
        if (!channel) { CloseHandle(mapping); mapping = nullptr; return false; }
        std::memset(channel, 0, sizeof(Channel));
        channel->magic = 0x53504331;
        // v3：普通训练仅接管战斗，菜单由前台实际按键确认，不再写结算菜单内存。
        channel->version = 3;
        channel->bytes = sizeof(Channel);
        channel->pid = GetCurrentProcessId();
        if (!SokuOpponent::initialize()) { closeControl(); return false; }
        return true;
    }

    void applyBattleControl() { apply(); SokuOpponent::apply(); }
    void applyResultControl() {
        if (wasDriving) releaseManager();
        held = {};
        wasDriving = false;
        if (channel) { channel->bridgeTick = GetTickCount(); channel->status = 0; }
        SokuOpponent::apply(true);
    }
    void applyMenuControl(SokuLib::KeymapManager *manager) {
        if (!channel) return;
        if (wasDriving) releaseManager();
        wasDriving = false;
        if (!manager) manager = &SokuLib::inputMgrs;
        Channel command{};
        // enabled=2 只供显式选角工具使用；训练心跳 enabled=1 不拥有菜单输入。
        const bool enabled = read(command) && command.enabled == 2;
        // 未接管时不覆盖游戏刚轮询到的键盘；停用后仅用一帧清理桥接的旧按键。
        if (!enabled && !menuWasDriving) {
            channel->status = 0;
            return;
        }
        if (enabled) {
            held.horizontalAxis = advance(held.horizontalAxis, command.horizontal);
            held.verticalAxis = advance(held.verticalAxis, command.vertical);
            held.a = advance(held.a, (command.buttons & 1) || command.confirm);
            held.b = advance(held.b, (command.buttons >> 1) & 1);
            held.c = advance(held.c, (command.buttons >> 2) & 1);
            held.d = advance(held.d, (command.buttons >> 3) & 1);
            // 标题和选人场景直接读取 KeyInput；不要切换 readInKeys 或覆盖联合体。
            manager->input = held;
            channel->status = 1;
            InterlockedExchange(&channel->appliedSequence, command.sequence);
        } else {
            held = {};
            manager->input = {};
            channel->status = 0;
        }
        menuWasDriving = enabled;
    }

    void closeControl() {
        hasStableCommand = false;
        releaseManager();
        held = {};
        menuWasDriving = false;
        SokuOpponent::close();
        if (channel) UnmapViewOfFile(channel);
        if (mapping) CloseHandle(mapping);
        channel = nullptr;
        mapping = nullptr;
        held = {};
        wasDriving = false;
    }
}
