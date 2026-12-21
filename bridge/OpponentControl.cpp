#include "OpponentControl.hpp"
#include "OpponentProtocol.hpp"
#include <Windows.h>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <string>
#include <BattleManager.hpp>
#include <BattleMode.hpp>
#include <InputManager.hpp>
#include <Scenes.hpp>

namespace SokuOpponent {
namespace {
HANDLE mapping = nullptr;
Channel *channel = nullptr;
SokuLib::KeyInput held{};
bool driving = false;
bool menuDriving = false;
SokuLib::KeymapManager *controlledManager = nullptr;
bool previousReadInKeys = false;
int advance(int old, int direction) {
    if (!direction) return 0;
    return direction * ((old == 0 || (old > 0) != (direction > 0)) ? 1 : std::min(32767, std::abs(old) + 1));
}
void writeInput(SokuLib::KeymapManager *manager) {
    if (controlledManager != manager) {
        if (controlledManager) {
            controlledManager->input = {};
            controlledManager->inKeys = {};
            controlledManager->outKeys = {};
            controlledManager->readInKeys = previousReadInKeys;
        }
        controlledManager = manager;
        previousReadInKeys = manager->readInKeys;
    }
    manager->input = held;
    SokuLib::Inputs raw{};
    raw.battle.left = held.horizontalAxis < 0;
    raw.battle.right = held.horizontalAxis > 0;
    raw.battle.up = held.verticalAxis < 0;
    raw.battle.down = held.verticalAxis > 0;
    raw.battle.A = held.a > 0;
    raw.battle.B = held.b > 0;
    raw.battle.C = held.c > 0;
    raw.battle.dash = held.d > 0;
    raw.battle.AandB = held.changeCard > 0;
    raw.battle.BandC = held.spellcard > 0;
    manager->inKeys = manager->outKeys = raw;
    // 本地对战默认轮询物理设备；必须显式切换到 inKeys，否则本帧命令会被键盘状态覆盖。
    manager->readInKeys = true;
}
void releaseInput() {
    if (!controlledManager) return;
    held = {};
    writeInput(controlledManager);
    controlledManager->readInKeys = previousReadInKeys;
    controlledManager = nullptr;
}

bool readCommand(Channel &command, const std::uint32_t now) {
    bool coherent = false;
    for (int i = 0; i < 3; ++i) {
        const auto guard = channel->commandGuard;
        if (guard & 1) continue;
        MemoryBarrier(); std::memcpy(&command, channel, 64); MemoryBarrier();
        if (guard == channel->commandGuard) { coherent = true; break; }
    }
    return coherent && command.senderPid && command.enabled == 2 &&
        now - command.heartbeat <= TimeoutMs && command.horizontal >= -1 && command.horizontal <= 1 &&
        command.vertical >= -1 && command.vertical <= 1 && command.buttons <= 63;
}
}
bool initialize() {
    if (channel) return true;
    auto name = L"Local\\SokuDataBridge.OpponentControl.v1." + std::to_wstring(GetCurrentProcessId());
    mapping = CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, 0, sizeof(Channel), name.c_str());
    if (!mapping) return false;
    channel = static_cast<Channel *>(MapViewOfFile(mapping, FILE_MAP_ALL_ACCESS, 0, 0, sizeof(Channel)));
    if (!channel) { close(); return false; }
    std::memset(channel, 0, sizeof(*channel));
    FILETIME created{}, exited{}, kernel{}, user{};
    if (!GetProcessTimes(GetCurrentProcess(), &created, &exited, &kernel, &user)) { close(); return false; }
    channel->magic = Magic; channel->version = Version; channel->bytes = sizeof(Channel);
    channel->gamePid = GetCurrentProcessId(); channel->player = 2;
    channel->gameCreationLow = created.dwLowDateTime; channel->gameCreationHigh = created.dwHighDateTime;
    channel->gameVersion = GameVersion;
    return true;
}
void apply(bool menu) {
    if (!channel) return;
    Channel command{};
    bool coherent = false;
    for (int i = 0; i < 3; ++i) {
        const auto guard = channel->commandGuard;
        if (guard & 1) continue;
        MemoryBarrier(); std::memcpy(&command, channel, 64); MemoryBarrier();
        if (guard == channel->commandGuard) { coherent = true; break; }
    }
    const auto now = GetTickCount();
    const bool localBattle = SokuLib::mainMode == SokuLib::BATTLE_MODE_VSPLAYER &&
        SokuLib::subMode == SokuLib::BATTLE_SUBMODE_PLAYING2 && SokuLib::sceneId == SokuLib::SCENE_BATTLE;
    const auto battleManager = localBattle ? *reinterpret_cast<SokuLib::BattleManager **>(SokuLib::ADDR_BATTLE_MANAGER) : nullptr;
    const bool allowed = !menu && battleManager && battleManager->matchState == 2;
    menuDriving = false;
    const bool valid = coherent && command.senderPid && command.enabled == 1 &&
        now - command.heartbeat <= TimeoutMs && command.horizontal >= -1 && command.horizontal <= 1 &&
        command.vertical >= -1 && command.vertical <= 1 && command.buttons <= 63;
    InterlockedIncrement(reinterpret_cast<volatile LONG *>(&channel->receiptGuard));
    channel->bridgeTick = now; channel->scene = SokuLib::sceneId;
    channel->battleMode = SokuLib::mainMode; channel->battleSubMode = SokuLib::subMode;
    channel->status = allowed ? 0 : 2;
    channel->actualHorizontal = channel->actualVertical = channel->actualA = channel->actualB = 0;
    channel->actualC = channel->actualD = channel->actualChangeCard = channel->actualSpellcard = 0;
    if (allowed) {
        auto battle = *reinterpret_cast<SokuLib::BattleManager **>(SokuLib::ADDR_BATTLE_MANAGER);
        if (battle) {
            auto &player = battle->rightCharacterManager;
            // 此处是原逻辑执行前读取，代表上一游戏帧真实消耗的输入。
            const auto &actual = player.keyMap;
            channel->actualHorizontal = actual.horizontalAxis; channel->actualVertical = actual.verticalAxis;
            channel->actualA = actual.a; channel->actualB = actual.b; channel->actualC = actual.c;
            channel->actualD = actual.d; channel->actualChangeCard = actual.changeCard; channel->actualSpellcard = actual.spellcard;
            if (valid) {
                held.horizontalAxis = advance(held.horizontalAxis, command.horizontal);
                held.verticalAxis = advance(held.verticalAxis, command.vertical);
                held.a = advance(held.a, command.buttons & 1);
                held.b = advance(held.b, (command.buttons >> 1) & 1);
                held.c = advance(held.c, (command.buttons >> 2) & 1);
                held.d = advance(held.d, (command.buttons >> 3) & 1);
                held.changeCard = advance(held.changeCard, (command.buttons >> 4) & 1);
                held.spellcard = advance(held.spellcard, (command.buttons >> 5) & 1);
            } else held = {};
            if (player.keyManager && player.keyManager->keymapManager &&
                (!battle->leftCharacterManager.keyManager || player.keyManager->keymapManager != battle->leftCharacterManager.keyManager->keymapManager)) {
                if (valid || driving) writeInput(player.keyManager->keymapManager);
                if (valid) {
                    channel->appliedSequence = command.sequence;
                    channel->acceptedSender = command.senderPid;
                    channel->status = 1;
                } else if (driving) releaseInput();
            } else {
                releaseInput();
                channel->status = 3;
            }
        }
    } else {
        held = {};
        // 结果菜单仍可能挂在战斗场景中，进入菜单时松开 2P，不发送确认。
        if (driving && SokuLib::sceneId == SokuLib::SCENE_BATTLE &&
            SokuLib::mainMode == SokuLib::BATTLE_MODE_VSPLAYER &&
            SokuLib::subMode == SokuLib::BATTLE_SUBMODE_PLAYING2) {
            auto battle = *reinterpret_cast<SokuLib::BattleManager **>(SokuLib::ADDR_BATTLE_MANAGER);
            if (battle && battle->rightCharacterManager.keyManager) {
                auto target = battle->rightCharacterManager.keyManager->keymapManager;
                if (target && (!battle->leftCharacterManager.keyManager ||
                    target != battle->leftCharacterManager.keyManager->keymapManager)) releaseInput();
            }
        }
    }
    if (!valid && driving) releaseInput();
    driving = allowed && valid && channel->status == 1;
    MemoryBarrier();
    InterlockedIncrement(reinterpret_cast<volatile LONG *>(&channel->receiptGuard));
}

void applySelect(SokuLib::Select *scene) {
    if (!channel || !scene) return;
    // 神 AI 的战斗心跳不能接管选角；进入菜单先归还此前切换过的物理输入源。
    if (controlledManager) releaseInput();
    driving = false;
    Channel command{};
    const auto now = GetTickCount();
    const bool allowed = SokuLib::sceneId == SokuLib::SCENE_SELECT &&
        SokuLib::mainMode == SokuLib::BATTLE_MODE_VSPLAYER && scene->rightKeys;
    const bool valid = readCommand(command, now) && allowed;
    InterlockedIncrement(reinterpret_cast<volatile LONG *>(&channel->receiptGuard));
    channel->bridgeTick = now; channel->scene = SokuLib::sceneId;
    channel->battleMode = SokuLib::mainMode; channel->battleSubMode = SokuLib::subMode;
    channel->status = allowed ? 0 : 2;
    if (valid) {
        held.horizontalAxis = advance(held.horizontalAxis, command.horizontal);
        held.verticalAxis = advance(held.verticalAxis, command.vertical);
        held.a = advance(held.a, command.buttons & 1);
        held.b = advance(held.b, (command.buttons >> 1) & 1);
        held.c = advance(held.c, (command.buttons >> 2) & 1);
        held.d = advance(held.d, (command.buttons >> 3) & 1);
        // 角色选择只读取 KeyInput；完整 KeymapManager 接管仅用于战斗。
        scene->rightKeys->input = held;
        channel->appliedSequence = command.sequence;
        channel->acceptedSender = command.senderPid;
        channel->status = 1;
    } else if (menuDriving && scene->rightKeys) {
        scene->rightKeys->input = {};
    }
    if (!valid) held = {};
    menuDriving = valid;
    MemoryBarrier();
    InterlockedIncrement(reinterpret_cast<volatile LONG *>(&channel->receiptGuard));
}
void close() {
    releaseInput();
    if (channel) UnmapViewOfFile(channel);
    if (mapping) CloseHandle(mapping);
    channel = nullptr; mapping = nullptr; held = {}; driving = false; menuDriving = false;
}
}
