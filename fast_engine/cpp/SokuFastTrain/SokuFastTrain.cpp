#include <Windows.h>
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

#include <BattleManager.hpp>
#include <BattleMode.hpp>
#include <Character.hpp>
#include <InputManager.hpp>
#include <Scenes.hpp>
#include <SokuAddresses.hpp>
#include <Stage.hpp>
#include <Tamper.hpp>
#include <TextureManager.hpp>
#include <VTables.hpp>
#include <Weather.hpp>

namespace {

constexpr std::uint32_t kMagic = 0x53465431u; // "SFT1"
constexpr std::uint32_t kVersion = 1u;
constexpr std::uint32_t kMaxFastObjects = 16u;

#pragma pack(push, 4)
struct FastObject {
    float posX;
    float posY;
    float speedX;
    float speedY;
    std::uint32_t action;
    std::uint32_t frameFlags;
    std::uint32_t attackFlags;
    std::int32_t direction;
    std::int32_t hitBoxCount;
    std::int32_t hitLeft;
    std::int32_t hitTop;
    std::int32_t hitRight;
    std::int32_t hitBottom;
};

struct FastPlayer {
    std::int32_t characterId;
    std::int32_t direction;
    float posX;
    float posY;
    float speedX;
    float speedY;
    std::int32_t hp;
    std::int32_t currentSpirit;
    std::int32_t maxSpirit;
    std::uint32_t action;
    std::int32_t actionBlockId;
    std::uint32_t actionFrameCount;
    std::int32_t hitstop;
    std::uint32_t guardSucceed;
    std::int32_t grazeTimer;
    std::int32_t comboHits;
    std::int32_t comboDamage;
    std::int32_t score;
    std::uint32_t frameFlags;
    std::uint32_t attackFlags;
    std::int32_t frameDamage;
    std::int32_t frameSpiritDamage;
    std::uint32_t objectCount;
    std::uint32_t totalObjectCount;
    FastObject objects[kMaxFastObjects];
};

struct FastSharedMemory {
    std::uint32_t magic;
    std::uint32_t version;
    std::uint32_t pid;
    std::uint32_t patchFlags;

    // Live diagnostics
    std::int32_t sceneId;
    std::int32_t newSceneId;
    std::int32_t mainMode;
    std::int32_t subMode;
    std::int32_t matchState;
    std::int32_t currentRound;
    std::int32_t stageId;
    std::int32_t activeWeather;
    std::int32_t weatherCounter;
    std::uint32_t battleFrameCount;
    std::uint64_t totalTicks;
    std::uint64_t waitHookCount;
    std::uint64_t totalBattleFrames;
    std::uint32_t rematchCount;
    std::uint32_t p2KeyDistinct;
    std::int32_t titlePos;
    std::int32_t titleState;
    std::int32_t selectLeftPos;
    std::int32_t selectRightPos;
    std::int32_t selectLeftStage;
    std::int32_t selectRightStage;
    std::uint32_t k1Ptr;
    std::uint32_t k2Ptr;

    // Config & lockstep controls (written by Python)
    volatile LONG lockstepEnabled;   // 0 = uncapped free-run, 1 = lockstep handshake
    volatile LONG stepInterval;      // frames between lockstep handshakes (>=1)
    volatile LONG desiredMode;       // 0 = VS PLAYER, 1 = VS COM
    volatile LONG desiredLeftChar;   // 0 = Reimu
    volatile LONG desiredRightChar;  // 5 = Youmu
    volatile LONG hideWindow;        // 1 = hide window once created

    // Action inputs written by Python before bumping actSeq
    std::int32_t p1Horiz;
    std::int32_t p1Vert;
    std::uint32_t p1Buttons; // bit0=A, bit1=B, bit2=C, bit3=D, bit4=ChangeCard, bit5=Spell
    std::int32_t p2Horiz;
    std::int32_t p2Vert;
    std::uint32_t p2Buttons;

    volatile LONG obsSeq;
    volatile LONG actSeq;
    volatile LONG aiLockstepEnabled;
    volatile LONG aiActSeq;
    volatile LONG passthroughMode;
    std::int32_t lastMatchWinner;
    std::int32_t lastRoundWinner;

    FastPlayer p1;
    FastPlayer p2;
};
#pragma pack(pop)

HANDLE gShmHandle = nullptr;
FastSharedMemory *gShm = nullptr;
HANDLE gObsEvent = nullptr;
HANDLE gActEvent = nullptr;
HANDLE gAiObsEvent = nullptr;
HANDLE gAiActEvent = nullptr;
bool gWasActiveRound = false;
int gTerminalFramesLeft = 0;
int gLastObservedScoreL = 0;
int gLastObservedScoreR = 0;

std::uint32_t gPatchFlags = 0;
bool gInstalled = false;
bool gWindowHidden = false;
std::uint32_t gMenuPulse = 0;
std::uint32_t gTitleTicks = 0;
std::uint32_t gSelectTicks = 0;
std::uint64_t gBattleStepCounter = 0;
bool gWasInResult = false;
bool gVirtualP2Enabled = true;
SokuLib::KeymapManager gVirtualP2Keymap{};
bool gVirtualP2Init = false;
SokuLib::KeymapManager *gOrigK2 = nullptr;

int (SokuLib::Logo::*origLogoProcess)() = nullptr;
int (SokuLib::Title::*origTitleProcess)() = nullptr;
int (SokuLib::Select::*origSelectProcess)() = nullptr;
int (SokuLib::Loading::*origLoadingProcess)() = nullptr;
int (SokuLib::Battle::*origBattleProcess)() = nullptr;
int (SokuLib::MenuResult::*origResultProcess)() = nullptr;
int (__thiscall *origBattleEndMenuProcess)(void *) = nullptr;

bool verifyAndPatch(std::uintptr_t addr, const unsigned char *expected, const unsigned char *replacement, std::size_t len) {
    auto *ptr = reinterpret_cast<unsigned char *>(addr);
    if (std::memcmp(ptr, expected, len) != 0) {
        return false;
    }
    DWORD oldProt = 0;
    if (!VirtualProtect(ptr, len, PAGE_EXECUTE_READWRITE, &oldProt)) {
        return false;
    }
    std::memcpy(ptr, replacement, len);
    DWORD ignored = 0;
    VirtualProtect(ptr, len, oldProt, &ignored);
    FlushInstructionCache(GetCurrentProcess(), ptr, len);
    return true;
}

int readEnvInt(const char *name, int fallback) {
    char buf[32]{};
    DWORD n = GetEnvironmentVariableA(name, buf, sizeof(buf));
    if (n == 0 || n >= sizeof(buf)) return fallback;
    return std::atoi(buf);
}

bool gUncapEnabled = false;

DWORD __stdcall fastWaitHook(HANDLE hHandle, DWORD dwMilliseconds) {
    if (gShm) {
        gShm->waitHookCount++;
        gShm->sceneId = static_cast<std::int32_t>(SokuLib::sceneId);
        gShm->newSceneId = static_cast<std::int32_t>(SokuLib::newSceneId);
        gShm->mainMode = static_cast<std::int32_t>(SokuLib::mainMode);
        gShm->subMode = static_cast<std::int32_t>(SokuLib::subMode);
    }
    // Only bypass 60fps wait when stably inside active SCENE_BATTLE (never race LGThread during boot/scene loads!)
    if (gUncapEnabled &&
        SokuLib::sceneId == SokuLib::SCENE_BATTLE &&
        SokuLib::newSceneId == SokuLib::SCENE_BATTLE) {
        return WAIT_OBJECT_0;
    }
    return WaitForSingleObject(hHandle, dwMilliseconds);
}

bool patchCall6(std::uintptr_t addr, const unsigned char *expected6, void *targetFn) {
    auto *ptr = reinterpret_cast<unsigned char *>(addr);
    if (std::memcmp(ptr, expected6, 6) != 0) return false;
    unsigned char rep[6];
    rep[0] = 0x90; // nop
    rep[1] = 0xE8; // call rel32 (from addr+6)
    const std::intptr_t rel = reinterpret_cast<std::intptr_t>(targetFn) - static_cast<std::intptr_t>(addr + 6);
    std::memcpy(rep + 2, &rel, 4);
    return verifyAndPatch(addr, expected6, rep, 6);
}

void applyRuntimePatches() {
    // 1. Multi-instance mutex bypass: 0x007FB5C8 (cmp eax, 0xB7 -> 0xB8)
    {
        const unsigned char exp[1] = {0xB7};
        const unsigned char rep[1] = {0xB8};
        if (verifyAndPatch(0x007FB5C8, exp, rep, 1)) gPatchFlags |= 1u;
    }
    // 2. Skip D3D9 render block: 0x00407FAE (jnz +0x94 -> nop; jmp +0x94)
    if (readEnvInt("SOKU_PATCH_NORENDER", 1) != 0) {
        const unsigned char exp[6] = {0x0F, 0x85, 0x94, 0x00, 0x00, 0x00};
        const unsigned char rep[6] = {0x90, 0xE9, 0x94, 0x00, 0x00, 0x00};
        if (verifyAndPatch(0x00407FAE, exp, rep, 6)) gPatchFlags |= 2u;
    }
    // 3. Battle-only conditional uncap hook on WaitForSingleObject: 0x00419687
    if (readEnvInt("SOKU_PATCH_UNCAP", 1) != 0) {
        gUncapEnabled = true;
        const unsigned char exp[6] = {0xFF, 0x15, 0xA0, 0x70, 0x85, 0x00};
        if (patchCall6(0x00419687, exp, reinterpret_cast<void *>(&fastWaitHook))) gPatchFlags |= 4u;
    }
    // 4. Force Title mode-confirm to always select keyboard input manager (0x008986A8)
    // instead of indexing empty gamepad vector 0x00899CEC[0] when confirming via memory input:
    // 0x0043EA49: 7C 10 (jl +0x10) -> EB 10 (jmp +0x10)
    {
        const unsigned char exp[2] = {0x7C, 0x10};
        const unsigned char rep[2] = {0xEB, 0x10};
        if (verifyAndPatch(0x0043EA49, exp, rep, 2)) gPatchFlags |= 8u;
    }
}

void maybeHideWindow() {
    if (gWindowHidden || !gShm || !gShm->hideWindow) return;
    if (SokuLib::window && IsWindow(SokuLib::window)) {
        // Move off-screen instead of SW_HIDE so th123 never pauses on minimize/hide
        SetWindowPos(SokuLib::window, nullptr, -2400, -2400, 0, 0, SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE);
        gWindowHidden = true;
    }
}

void writeRawBattleInput(SokuLib::KeymapManager *mgr, int horiz, int vert, std::uint32_t buttons) {
    if (!mgr) return;
    SokuLib::Inputs raw{};
    raw.battle.left = horiz < 0;
    raw.battle.right = horiz > 0;
    raw.battle.up = vert < 0;
    raw.battle.down = vert > 0;
    raw.battle.A = (buttons & 1u) != 0;
    raw.battle.B = (buttons & 2u) != 0;
    raw.battle.C = (buttons & 4u) != 0;
    raw.battle.dash = (buttons & 8u) != 0;
    raw.battle.AandB = (buttons & 16u) != 0;
    raw.battle.BandC = (buttons & 32u) != 0;
    mgr->inKeys = raw;
    mgr->outKeys = raw;
    mgr->readInKeys = true;
}

void writeMenuInput(SokuLib::KeymapManager *mgr, int horiz, int vert, bool confirm) {
    if (!mgr) return;
    // CRITICAL: Global menu inputMgrs has a deque map pointer at +0x64!
    // NEVER touch readInKeys / inKeys / outKeys on menu managers; only write input!
    mgr->input = {};
    mgr->input.horizontalAxis = horiz;
    mgr->input.verticalAxis = vert;
    mgr->input.a = confirm ? 1 : 0;
}

void pulseMenuConfirm(SokuLib::KeymapManager *mgr, bool press) {
    writeMenuInput(mgr, 0, 0, press);
}

void captureFastPlayer(const SokuLib::CharacterManager &src, FastPlayer &dst) {
    dst.characterId = static_cast<std::int32_t>(src.characterIndex);
    dst.direction = static_cast<std::int32_t>(src.objectBase.direction);
    dst.posX = src.objectBase.position.x;
    dst.posY = src.objectBase.position.y;
    dst.speedX = src.objectBase.speed.x;
    dst.speedY = src.objectBase.speed.y;
    dst.hp = src.objectBase.hp;
    dst.currentSpirit = src.currentSpirit;
    dst.maxSpirit = src.maxSpirit;
    dst.action = static_cast<std::uint32_t>(src.objectBase.action);
    dst.actionBlockId = src.objectBase.actionBlockId;
    dst.actionFrameCount = src.objectBase.frameCount;
    dst.hitstop = src.objectBase.hitstop;
    dst.guardSucceed = src.guardSucceed ? 1u : 0u;
    dst.grazeTimer = src.grazeTimer;
    dst.comboHits = src.combo.nbHits;
    dst.comboDamage = src.combo.damages;
    dst.score = static_cast<unsigned char>(src.score);

    if (src.objectBase.frameData) {
        dst.frameFlags = src.objectBase.frameData->frameFlags.value;
        dst.attackFlags = src.objectBase.frameData->attackFlags.value;
        dst.frameDamage = src.objectBase.frameData->damage;
        dst.frameSpiritDamage = src.objectBase.frameData->spiritDamage;
    } else {
        dst.frameFlags = 0;
        dst.attackFlags = 0;
        dst.frameDamage = 0;
        dst.frameSpiritDamage = 0;
    }

    const auto &list = src.objects.list;
    dst.totalObjectCount = list.size;
    dst.objectCount = 0;
    if (list.head && list.size > 0) {
        auto node = list.head->next;
        std::uint32_t visited = 0;
        while (node && visited < list.size && dst.objectCount < kMaxFastObjects) {
            if (node->val) {
                const auto &o = *node->val;
                auto &out = dst.objects[dst.objectCount++];
                out.posX = o.position.x;
                out.posY = o.position.y;
                out.speedX = o.speed.x;
                out.speedY = o.speed.y;
                out.action = static_cast<std::uint32_t>(o.action);
                out.direction = static_cast<std::int32_t>(o.direction);
                if (o.frameData) {
                    out.frameFlags = o.frameData->frameFlags.value;
                    out.attackFlags = o.frameData->attackFlags.value;
                } else {
                    out.frameFlags = 0;
                    out.attackFlags = 0;
                }
                out.hitBoxCount = static_cast<std::int32_t>(o.hitBoxCount);
                if (o.hitBoxCount > 0) {
                    out.hitLeft = o.hitBoxes[0].left;
                    out.hitTop = o.hitBoxes[0].top;
                    out.hitRight = o.hitBoxes[0].right;
                    out.hitBottom = o.hitBoxes[0].bottom;
                } else {
                    out.hitLeft = out.hitTop = out.hitRight = out.hitBottom = 0;
                }
            }
            node = node->next;
            ++visited;
        }
    }
}

void updateDiagnosticsHeader() {
    if (!gShm) return;
    gShm->totalTicks++;
    gShm->sceneId = static_cast<std::int32_t>(SokuLib::sceneId);
    gShm->newSceneId = static_cast<std::int32_t>(SokuLib::newSceneId);
    gShm->mainMode = static_cast<std::int32_t>(SokuLib::mainMode);
    gShm->subMode = static_cast<std::int32_t>(SokuLib::subMode);
    gShm->stageId = static_cast<std::int32_t>(SokuLib::stageId);
    gShm->activeWeather = static_cast<std::int32_t>(SokuLib::activeWeather);
    gShm->weatherCounter = SokuLib::weatherCounter;
}

int __fastcall onLogoProcess(SokuLib::Logo *self, void *) {
    maybeHideWindow();
    updateDiagnosticsHeader();
    pulseMenuConfirm(&SokuLib::inputMgrs, ((++gMenuPulse) & 1u) != 0);
    return (self->*origLogoProcess)();
}

void ensureP2KeyboardConfigured() {
    // Match enter_four_games.py verbatim: ONLY write the 10 DIK scancodes at 0x0089912C (never touch 0x00899128)
    auto *p2Keys = reinterpret_cast<int *>(0x0089912C);
    static constexpr int kScancodes[10] = {0x14, 0x22, 0x21, 0x23, 0x16, 0x17, 0x18, 0x19, 0x15, 0x13};
    for (int i = 0; i < 10; ++i) p2Keys[i] = kScancodes[i];
}

int __fastcall onTitleProcess(SokuLib::Title *self, void *) {
    maybeHideWindow();
    updateDiagnosticsHeader();
    ensureP2KeyboardConfigured();
    if (gShm) {
        gShm->titlePos = self->menuInputHandler.pos;
        gShm->titleState = self->menuState;
    }
    const std::uint32_t t = ++gTitleTicks;
    if (t >= 10) {
        // Exact equivalent of Title::onProcess case 2 (VS COM) / case 3 (VS PLAYER) at 0x004279B6 / 0x004279D9
        const auto mode = (gShm && gShm->desiredMode == 1)
            ? SokuLib::BATTLE_MODE_VSCOM
            : SokuLib::BATTLE_MODE_VSPLAYER;
        SokuLib::setBattleMode(mode, SokuLib::BATTLE_SUBMODE_PLAYING2);
        // Bind real human keyboard device indices & distinct KeymapManagers for 1P and 2P!
        auto *kbd1 = reinterpret_cast<SokuLib::KeymapManager *>(0x008986A8);
        *reinterpret_cast<signed char *>(0x00898678) = -1;
        *reinterpret_cast<SokuLib::KeymapManager **>(0x00898680) = kbd1;
        if (mode == SokuLib::BATTLE_MODE_VSPLAYER && gVirtualP2Enabled) {
            if (!gVirtualP2Init) {
                std::memcpy(&gVirtualP2Keymap, kbd1, sizeof(SokuLib::KeymapManager));
                gVirtualP2Keymap.input = {};
                gVirtualP2Keymap.inKeys = {};
                gVirtualP2Keymap.outKeys = {};
                gVirtualP2Keymap.readInKeys = false;
                gVirtualP2Init = true;
            }
            *reinterpret_cast<signed char *>(0x00898679) = -1;
            *reinterpret_cast<SokuLib::KeymapManager **>(0x00898684) = &gVirtualP2Keymap;
        }
        return SokuLib::SCENE_SELECT;
    }
    return (self->*origTitleProcess)();
}

int __fastcall onSelectProcess(SokuLib::Select *self, void *) {
    maybeHideWindow();
    updateDiagnosticsHeader();
    const std::uint32_t t = ++gSelectTicks;
    const int wantL = gShm ? static_cast<int>(gShm->desiredLeftChar) : 0;
    const int wantR = gShm ? static_cast<int>(gShm->desiredRightChar) : 5;
    const int posL = self->leftCharInput.pos;
    const int posR = self->rightCharInput.pos;
    const int stgL = static_cast<int>(self->leftSelectionStage);
    const int stgR = static_cast<int>(self->rightSelectionStage);
    if (gShm) {
        gShm->selectLeftPos = posL;
        gShm->selectRightPos = posR;
        gShm->selectLeftStage = stgL;
        gShm->selectRightStage = stgR;
        gShm->p2KeyDistinct = (self->rightKeys && self->rightKeys != self->leftKeys) ? 1u : 0u;
    }

    int lh = 0; bool lc = false;
    int rh = 0; bool rc = false;
    const int nChars = static_cast<int>(self->characterIndices.size());
    const int curCharL = (posL >= 0 && posL < nChars) ? static_cast<int>(self->characterIndices[posL]) : posL;
    const int curCharR = (posR >= 0 && posR < nChars) ? static_cast<int>(self->characterIndices[posR]) : posR;
    if (gShm) {
        gShm->selectLeftPos = curCharL;
        gShm->selectRightPos = curCharR;
    }
    if (t >= 20) {
        if (stgL == 0 && curCharL != wantL) {
            if ((t % 6) == 0) lh = 1;
        } else if (stgL >= 3 && stgR == 0 && (!self->rightKeys || self->rightKeys == self->leftKeys) && curCharR != wantR) {
            if ((t % 6) == 0) lh = 1;
        } else {
            if ((t % 8) == 0) lc = true;
        }
        if (self->rightKeys && self->rightKeys != self->leftKeys) {
            if (stgR == 0 && curCharR != wantR) {
                if ((t % 6) == 0) rh = 1;
            } else {
                if ((t % 8) == 0) rc = true;
            }
        }
    }

    if (self->leftKeys) writeMenuInput(self->leftKeys, lh, 0, lc);
    if (self->rightKeys && self->rightKeys != self->leftKeys) {
        writeMenuInput(self->rightKeys, rh, 0, rc);
    }
    return (self->*origSelectProcess)();
}

int __fastcall onLoadingProcess(SokuLib::Loading *self, void *) {
    maybeHideWindow();
    updateDiagnosticsHeader();
    gWasInResult = false;
    return (self->*origLoadingProcess)();
}

int __fastcall onBattleEndMenuProcess(void *self, void *) {
    maybeHideWindow();
    updateDiagnosticsHeader();
    if (!gWasInResult) {
        gWasInResult = true;
        if (gShm) gShm->rematchCount++;
    }
    const bool press = ((++gMenuPulse) % 4u) == 0u;
    pulseMenuConfirm(&SokuLib::inputMgrs, press);
    return origBattleEndMenuProcess(self);
}

int __fastcall onResultProcess(SokuLib::MenuResult *self, void *) {
    maybeHideWindow();
    updateDiagnosticsHeader();
    if (!gWasInResult) {
        gWasInResult = true;
        if (gShm) gShm->rematchCount++;
    }
    auto *bm = *reinterpret_cast<SokuLib::BattleManager **>(SokuLib::ADDR_BATTLE_MANAGER);
    const bool press = ((++gMenuPulse) % 4u) == 0u;
    if (bm && bm->leftCharacterManager.keyManager && bm->leftCharacterManager.keyManager->keymapManager) {
        auto *k1 = bm->leftCharacterManager.keyManager->keymapManager;
        k1->readInKeys = false;
        writeMenuInput(k1, 0, 0, press);
    }
    // Pulse confirm on default option ("Rematch") so battle restarts with zero reload
    pulseMenuConfirm(&SokuLib::inputMgrs, press);
    return (self->*origResultProcess)();
}

using SetActionFn = void (__thiscall *)(void *, int);

void resetCharForMatch(SokuLib::CharacterManager &ch, float spawnX, SokuLib::Direction dir) {
    auto *base = reinterpret_cast<unsigned char *>(&ch);
    ch.score = 0;
    base[0x574] = 0; // isKOd
    base[0x575] = 0;
    base[0x576] = 0; // isMatchDefeated (blocks wakeup from Action 99 if left set!)
    base[0x577] = 1; // roundReady
    base[0x880] = 0; // roundEndLock
    ch.objectBase.position.x = spawnX;
    ch.objectBase.position.y = 0.0f;
    ch.objectBase.speed.x = 0.0f;
    ch.objectBase.speed.y = 0.0f;
    ch.objectBase.direction = dir;
    ch.objectBase.hp = 10000;
    ch.objectBase.hitstop = 0;
    ch.currentSpirit = 1000;
    ch.maxSpirit = 1000;
    ch.combo.nbHits = 0;
    ch.combo.damages = 0;
    ch.grazeTimer = 0;
    auto **vt = *reinterpret_cast<void ***>(&ch);
    if (vt && vt[2]) {
        reinterpret_cast<SetActionFn>(vt[2])(&ch, 0); // ACTION_IDLE
    }
}

void resetMatchClean(SokuLib::BattleManager *bm) {
    resetCharForMatch(bm->leftCharacterManager, 480.0f, SokuLib::RIGHT);
    resetCharForMatch(bm->rightCharacterManager, 800.0f, SokuLib::LEFT);
    bm->currentRound = 0;
    bm->frameCount = 0;
    if (gShm) gShm->rematchCount++;
    (bm->*(bm->vtable->onShowLogo))(1);
}

void doLockstepHandshake(bool waitForAi) {
    if (!gShm || gShm->lockstepEnabled == 0) return;
    const LONG seq = InterlockedIncrement(&gShm->obsSeq);
    if (gObsEvent) SetEvent(gObsEvent);
    const bool aiActive = waitForAi && (gShm->aiLockstepEnabled != 0);
    if (aiActive && gAiObsEvent) SetEvent(gAiObsEvent);

    int spins = 0;
    while (gShm->lockstepEnabled != 0 && gShm->actSeq < seq) {
        if (spins < 200) {
            YieldProcessor();
            ++spins;
        } else {
            if (gActEvent) WaitForSingleObject(gActEvent, 20);
            else Sleep(1);
        }
    }
    if (aiActive) {
        spins = 0;
        while (gShm->lockstepEnabled != 0 && gShm->aiLockstepEnabled != 0 && gShm->aiActSeq < seq) {
            if (spins < 200) {
                YieldProcessor();
                ++spins;
            } else {
                if (gAiActEvent) WaitForSingleObject(gAiActEvent, 20);
                else Sleep(1);
            }
        }
    }
}

int __fastcall onBattleProcess(SokuLib::Battle *self, void *) {
    maybeHideWindow();
    updateDiagnosticsHeader();

    auto *bm = *reinterpret_cast<SokuLib::BattleManager **>(SokuLib::ADDR_BATTLE_MANAGER);
    if (!bm || !gShm) {
        return (self->*origBattleProcess)();
    }

    // Passthrough mode: SokuDataBridge.dll (loaded before us) owns 1P PpoControl & 2P OpponentControl
    // and publishes all SokuDataBridge SHM channels inside origBattleProcess()!
    if (gShm->passthroughMode != 0) {
        auto *k1 = bm->leftCharacterManager.keyManager ? bm->leftCharacterManager.keyManager->keymapManager : nullptr;
        auto *k2 = bm->rightCharacterManager.keyManager ? bm->rightCharacterManager.keyManager->keymapManager : nullptr;
        const bool distinct2 = (k2 != nullptr && k2 != k1);

        // Handle post-match instant zero-reload reset cleanly AFTER Python has observed the terminal KO frame(s)
        if (bm->matchState >= 4 && !gWasActiveRound && gTerminalFramesLeft == 0 && (bm->matchState > 4 || bm->frameCount >= 12)) {
            if (k1) { k1->readInKeys = false; k1->inKeys = {}; k1->outKeys = {}; }
            if (distinct2) { k2->readInKeys = false; k2->inKeys = {}; k2->outKeys = {}; }
            gShm->lastMatchWinner = (bm->leftCharacterManager.score >= bm->rightCharacterManager.score) ? 1 : -1;
            resetMatchClean(bm);
            gLastObservedScoreL = 0;
            gLastObservedScoreR = 0;
        } else if (bm->matchState == 3 && !gWasActiveRound && bm->frameCount >= 300) {
            auto *lbase = reinterpret_cast<unsigned char *>(&bm->leftCharacterManager);
            auto *rbase = reinterpret_cast<unsigned char *>(&bm->rightCharacterManager);
            lbase[0x574] = 0; lbase[0x576] = 0; lbase[0x577] = 1; lbase[0x880] = 0;
            rbase[0x574] = 0; rbase[0x576] = 0; rbase[0x577] = 1; rbase[0x880] = 0;
            (bm->*(bm->vtable->onShowLogo))(1);
        }

        const int ret = (self->*origBattleProcess)();

        // Re-read battle state right AFTER SokuDataBridge::onBattleProcess advanced 1 frame & published SHM!
        bm = *reinterpret_cast<SokuLib::BattleManager **>(SokuLib::ADDR_BATTLE_MANAGER);
        if (!bm) return ret;

        gShm->matchState = bm->matchState;
        gShm->currentRound = static_cast<std::int32_t>(bm->currentRound);
        gShm->battleFrameCount = bm->frameCount;
        k1 = bm->leftCharacterManager.keyManager ? bm->leftCharacterManager.keyManager->keymapManager : nullptr;
        k2 = bm->rightCharacterManager.keyManager ? bm->rightCharacterManager.keyManager->keymapManager : nullptr;
        gShm->k1Ptr = static_cast<std::uint32_t>(reinterpret_cast<std::uintptr_t>(k1));
        gShm->k2Ptr = static_cast<std::uint32_t>(reinterpret_cast<std::uintptr_t>(k2));
        gShm->p2KeyDistinct = (k2 != nullptr && k2 != k1) ? 1u : 0u;
        captureFastPlayer(bm->leftCharacterManager, gShm->p1);
        captureFastPlayer(bm->rightCharacterManager, gShm->p2);

        const int scL = static_cast<unsigned char>(bm->leftCharacterManager.score);
        const int scR = static_cast<unsigned char>(bm->rightCharacterManager.score);
        const bool hpZero = (bm->leftCharacterManager.objectBase.hp <= 0 || bm->rightCharacterManager.objectBase.hp <= 0);
        const bool scoreInc = (scL > gLastObservedScoreL || scR > gLastObservedScoreR);
        const bool roundEndedNow = gWasActiveRound && (bm->matchState != 2 || hpZero || scoreInc);

        if (roundEndedNow) {
            gWasActiveRound = false;
            gTerminalFramesLeft = 2; // Also deliver the next 2 post-KO ticks so SokuDataBridge publishes hp==0 & updated score!
            if (scL > gLastObservedScoreL || bm->rightCharacterManager.objectBase.hp <= 0) gShm->lastRoundWinner = 1;
            else if (scR > gLastObservedScoreR || bm->leftCharacterManager.objectBase.hp <= 0) gShm->lastRoundWinner = -1;
            gLastObservedScoreL = scL;
            gLastObservedScoreR = scR;
            doLockstepHandshake(false);
        } else if (gTerminalFramesLeft > 0) {
            --gTerminalFramesLeft;
            doLockstepHandshake(false);
        } else if (bm->matchState == 2) {
            if (!gWasActiveRound) {
                gWasActiveRound = true;
                gLastObservedScoreL = scL;
                gLastObservedScoreR = scR;
            }
            gShm->totalBattleFrames++;
            const LONG rawInterval = gShm->stepInterval;
            const LONG interval = (rawInterval > 1) ? rawInterval : 1;
            if ((gBattleStepCounter % static_cast<std::uint64_t>(interval)) == 0) {
                doLockstepHandshake(true);
            }
            ++gBattleStepCounter;
        }
        return ret;
    }

    const int stepsPerTick = std::max(1, readEnvInt("SOKU_STEPS_PER_TICK", 1));
    int ret = static_cast<int>(SokuLib::sceneId);
    for (int s = 0; s < stepsPerTick; ++s) {
        const auto sceneBefore = SokuLib::sceneId;
        gShm->matchState = bm->matchState;
        gShm->currentRound = static_cast<std::int32_t>(bm->currentRound);
        gShm->battleFrameCount = bm->frameCount;

        auto *k1 = bm->leftCharacterManager.keyManager ? bm->leftCharacterManager.keyManager->keymapManager : nullptr;
        auto *k2 = bm->rightCharacterManager.keyManager ? bm->rightCharacterManager.keyManager->keymapManager : nullptr;

        // Ensure independent 2P virtual KeymapManager in VS PLAYER when P1/P2 share the single keyboard manager
        if (gVirtualP2Enabled &&
            SokuLib::mainMode == SokuLib::BATTLE_MODE_VSPLAYER &&
            bm->rightCharacterManager.keyManager &&
            k1 != nullptr &&
            (k2 == nullptr || k2 == k1)) {
            if (!gVirtualP2Init) {
                std::memcpy(&gVirtualP2Keymap, k1, sizeof(SokuLib::KeymapManager));
                gVirtualP2Keymap.input = {};
                gVirtualP2Keymap.inKeys = {};
                gVirtualP2Keymap.outKeys = {};
                gVirtualP2Keymap.readInKeys = true;
                gVirtualP2Init = true;
            }
            gOrigK2 = k2;
            bm->rightCharacterManager.keyManager->keymapManager = &gVirtualP2Keymap;
            k2 = &gVirtualP2Keymap;
        }
        const bool distinct2 = (k2 != nullptr && k2 != k1);

        gShm->k1Ptr = static_cast<std::uint32_t>(reinterpret_cast<std::uintptr_t>(k1));
        gShm->k2Ptr = static_cast<std::uint32_t>(reinterpret_cast<std::uintptr_t>(k2));
        gShm->p2KeyDistinct = distinct2 ? 1u : 0u;
        gShm->titlePos = static_cast<int>(*reinterpret_cast<unsigned char *>(reinterpret_cast<std::uintptr_t>(&bm->leftCharacterManager) + 0x577));
        gShm->titleState = static_cast<int>(*reinterpret_cast<unsigned char *>(reinterpret_cast<std::uintptr_t>(&bm->rightCharacterManager) + 0x577));
        captureFastPlayer(bm->leftCharacterManager, gShm->p1);
        captureFastPlayer(bm->rightCharacterManager, gShm->p2);

        if (bm->matchState == 2) {
            gWasInResult = false;
            gShm->totalBattleFrames++;

            const LONG lockstep = gShm->lockstepEnabled;
            const LONG rawInterval = gShm->stepInterval;
            const LONG interval = (rawInterval > 1) ? rawInterval : 1;
            if (lockstep != 0 && (gBattleStepCounter % static_cast<std::uint64_t>(interval)) == 0) {
                const LONG seq = InterlockedIncrement(&gShm->obsSeq);
                if (gObsEvent) SetEvent(gObsEvent);

                int spins = 0;
                while (gShm->lockstepEnabled != 0 && gShm->actSeq < seq) {
                    if (spins < 200) {
                        YieldProcessor();
                        ++spins;
                    } else {
                        if (gActEvent) WaitForSingleObject(gActEvent, 20);
                        else Sleep(1);
                    }
                }
            }
            ++gBattleStepCounter;

            if (gShm->lockstepEnabled != 0) {
                writeRawBattleInput(k1, gShm->p1Horiz, gShm->p1Vert, gShm->p1Buttons);
                if (distinct2) {
                    writeRawBattleInput(k2, gShm->p2Horiz, gShm->p2Vert, gShm->p2Buttons);
                }
            } else {
                const auto t = static_cast<std::uint32_t>(gBattleStepCounter);
                // Active sparring pattern: walk toward opponent and alternate A/B/C/D for full physics + projectile load
                const int dir1 = (bm->leftCharacterManager.objectBase.position.x < bm->rightCharacterManager.objectBase.position.x) ? 1 : -1;
                const int dir2 = -dir1;
                const std::uint32_t b1 = ((t % 11u) == 0u) ? 1u : (((t % 17u) == 0u) ? 2u : (((t % 23u) == 0u) ? 4u : 0u));
                const std::uint32_t b2 = ((t % 13u) == 0u) ? 1u : (((t % 19u) == 0u) ? 2u : (((t % 29u) == 0u) ? 4u : 0u));
                writeRawBattleInput(k1, (t & 16u) ? dir1 : -dir1, (t % 37u == 0u) ? -1 : 0, b1);
                if (distinct2) {
                    writeRawBattleInput(k2, (t & 16u) ? dir2 : -dir2, (t % 41u == 0u) ? -1 : 0, b2);
                }
            }
        } else if (bm->matchState == 3) {
            // Round-end transition: release readInKeys so native wakeup runs; safety reset if stalled >300 frames
            if (k1) { k1->readInKeys = false; k1->inKeys = {}; k1->outKeys = {}; }
            if (distinct2) { k2->readInKeys = false; k2->inKeys = {}; k2->outKeys = {}; }
            if (bm->frameCount >= 300) {
                auto *lbase = reinterpret_cast<unsigned char *>(&bm->leftCharacterManager);
                auto *rbase = reinterpret_cast<unsigned char *>(&bm->rightCharacterManager);
                lbase[0x574] = 0; lbase[0x576] = 0; lbase[0x577] = 1; lbase[0x880] = 0;
                rbase[0x574] = 0; rbase[0x576] = 0; rbase[0x577] = 1; rbase[0x880] = 0;
                (bm->*(bm->vtable->onShowLogo))(1);
                continue;
            }
        } else if (bm->matchState >= 4) {
            // Full 2-of-3 match KO! Perform clean zero-reload instant rematch back to Round 1!
            if (k1) { k1->readInKeys = false; k1->inKeys = {}; k1->outKeys = {}; }
            if (distinct2) { k2->readInKeys = false; k2->inKeys = {}; k2->outKeys = {}; }
            if (bm->matchState > 4 || bm->frameCount >= 8) {
                resetMatchClean(bm);
                continue;
            }
        } else {
            writeRawBattleInput(k1, 0, 0, 0);
            if (distinct2) writeRawBattleInput(k2, 0, 0, 0);
        }

        ret = (self->*origBattleProcess)();
        if (ret != static_cast<int>(sceneBefore) || SokuLib::sceneId != sceneBefore || SokuLib::newSceneId != sceneBefore) {
            if (gVirtualP2Init && bm->rightCharacterManager.keyManager && bm->rightCharacterManager.keyManager->keymapManager == &gVirtualP2Keymap) {
                bm->rightCharacterManager.keyManager->keymapManager = gOrigK2;
            }
            break;
        }
    }
    return ret;
}

    // readEnvInt moved above applyRuntimePatches

bool initSharedMemory() {
    const auto pidStr = std::to_wstring(GetCurrentProcessId());
    const auto shmName = L"Local\\SokuFastTrain.v1." + pidStr;
    const auto obsName = L"Local\\SokuFastTrain.Obs." + pidStr;
    const auto actName = L"Local\\SokuFastTrain.Act." + pidStr;

    gShmHandle = CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, 0, sizeof(FastSharedMemory), shmName.c_str());
    if (!gShmHandle) return false;
    gShm = static_cast<FastSharedMemory *>(MapViewOfFile(gShmHandle, FILE_MAP_ALL_ACCESS, 0, 0, sizeof(FastSharedMemory)));
    if (!gShm) return false;

    std::memset(gShm, 0, sizeof(FastSharedMemory));
    gShm->magic = kMagic;
    gShm->version = kVersion;
    gShm->pid = GetCurrentProcessId();
    gShm->patchFlags = gPatchFlags;
    gShm->lockstepEnabled = readEnvInt("SOKU_FAST_LOCKSTEP", 0);
    gShm->stepInterval = std::max(1, readEnvInt("SOKU_FAST_INTERVAL", 4));
    gShm->desiredMode = readEnvInt("SOKU_FAST_MODE", 0); // 0=VSPLAYER, 1=VSCOM
    gShm->desiredLeftChar = readEnvInt("SOKU_FAST_P1", 0);
    gShm->desiredRightChar = readEnvInt("SOKU_FAST_P2", 5);
    gShm->hideWindow = readEnvInt("SOKU_FAST_HIDE", 1);
    gShm->passthroughMode = readEnvInt("SOKU_FAST_PASSTHROUGH", 0);
    gShm->aiLockstepEnabled = readEnvInt("SOKU_FAST_AI_LOCKSTEP", 0);

    const auto aiObsName = L"Local\\SokuFastTrain.AiObs." + pidStr;
    const auto aiActName = L"Local\\SokuFastTrain.AiAct." + pidStr;
    gObsEvent = CreateEventW(nullptr, FALSE, FALSE, obsName.c_str());
    gActEvent = CreateEventW(nullptr, FALSE, FALSE, actName.c_str());
    gAiObsEvent = CreateEventW(nullptr, FALSE, FALSE, aiObsName.c_str());
    gAiActEvent = CreateEventW(nullptr, FALSE, FALSE, aiActName.c_str());
    return true;
}

bool installHooks() {
    if (gInstalled) return true;
    DWORD oldProt = 0;
    if (!VirtualProtect(reinterpret_cast<void *>(RDATA_SECTION_OFFSET), RDATA_SECTION_SIZE, PAGE_EXECUTE_WRITECOPY, &oldProt)) {
        return false;
    }
    origLogoProcess = SokuLib::TamperDword(&SokuLib::VTable_Logo.onProcess, onLogoProcess);
    origTitleProcess = SokuLib::TamperDword(&SokuLib::VTable_Title.onProcess, onTitleProcess);
    origSelectProcess = SokuLib::TamperDword(&SokuLib::VTable_Select.onProcess, onSelectProcess);
    origLoadingProcess = SokuLib::TamperDword(&SokuLib::VTable_Loading.onProcess, onLoadingProcess);
    origBattleProcess = SokuLib::TamperDword(&SokuLib::VTable_Battle.onProcess, onBattleProcess);
    origResultProcess = SokuLib::TamperDword(&SokuLib::VTable_Result.onProcess, onResultProcess);
    // Post-match Rematch menu vtable (0x00859528, onProcess at +8 = 0x00859530)
    {
        auto *slot = reinterpret_cast<DWORD *>(0x00859530);
        if (*slot == 0x004495C0u) {
            origBattleEndMenuProcess = reinterpret_cast<int (__thiscall *)(void *)>(*slot);
            *slot = reinterpret_cast<DWORD>(&onBattleEndMenuProcess);
        }
    }
    DWORD ignored = 0;
    VirtualProtect(reinterpret_cast<void *>(RDATA_SECTION_OFFSET), RDATA_SECTION_SIZE, oldProt, &ignored);
    FlushInstructionCache(GetCurrentProcess(), nullptr, 0);
    gInstalled = true;
    return true;
}

} // namespace

extern "C" __declspec(dllexport) bool CheckVersion(const BYTE hash[16]) {
    return hash != nullptr;
}

extern "C" __declspec(dllexport) bool Initialize(HMODULE, HMODULE) {
    applyRuntimePatches();
    if (!initSharedMemory()) return false;
    return installHooks();
}

extern "C" __declspec(dllexport) void AtExit() {
    if (gObsEvent) { CloseHandle(gObsEvent); gObsEvent = nullptr; }
    if (gActEvent) { CloseHandle(gActEvent); gActEvent = nullptr; }
    if (gAiObsEvent) { CloseHandle(gAiObsEvent); gAiObsEvent = nullptr; }
    if (gAiActEvent) { CloseHandle(gAiActEvent); gAiActEvent = nullptr; }
    if (gShm) { UnmapViewOfFile(gShm); gShm = nullptr; }
    if (gShmHandle) { CloseHandle(gShmHandle); gShmHandle = nullptr; }
}

BOOL APIENTRY DllMain(HMODULE module, DWORD reason, LPVOID) {
    if (reason == DLL_PROCESS_ATTACH) {
        DisableThreadLibraryCalls(module);
    }
    return TRUE;
}
