#pragma once
#include <Windows.h>
#include <array>
#include <cstdint>
#include <cstring>

namespace SokuPpo::NativeInput {
    struct Detour {
        std::uintptr_t entry = 0;
        std::array<std::uint8_t, 16> original{};
        std::size_t length = 0;
        void *trampoline = nullptr;
    };
    inline bool writeCode(void *address, const void *data, std::size_t size) {
        DWORD old = 0, ignored = 0;
        if (!VirtualProtect(address, size, PAGE_EXECUTE_READWRITE, &old)) return false;
        std::memcpy(address, data, size);
        FlushInstructionCache(GetCurrentProcess(), address, size);
        if (!VirtualProtect(address, size, old, &ignored))
            OutputDebugStringW(L"SokuDataBridge: native observer protection restore failed\n");
        return true;
    }
    template<std::size_t N, typename Function>
    bool install(Detour &hook, std::uintptr_t entry, void *replacement,
                 const std::array<std::uint8_t, N> &expected, Function &originalFunction) {
        static_assert(N >= 5 && N <= 16);
        // 仅使用逆向核对过的完整指令边界；遇到其他模组改写时拒绝覆盖。
        if (std::memcmp(reinterpret_cast<void *>(entry), expected.data(), N)) return false;
        auto *trampoline = static_cast<std::uint8_t *>(VirtualAlloc(nullptr, N+5, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE));
        if (!trampoline) return false;
        std::memcpy(trampoline, expected.data(), N);
        trampoline[N] = 0xE9;
        const auto back = static_cast<std::int32_t>(entry+N-(reinterpret_cast<std::uintptr_t>(trampoline)+N+5));
        std::memcpy(trampoline+N+1, &back, 4);
        std::array<std::uint8_t, N> branch{};
        branch.fill(0x90); branch[0] = 0xE9;
        const auto relative = static_cast<std::int32_t>(reinterpret_cast<std::uintptr_t>(replacement)-(entry+5));
        std::memcpy(branch.data()+1, &relative, 4);
        FlushInstructionCache(GetCurrentProcess(), trampoline, N+5);
        originalFunction = reinterpret_cast<Function>(trampoline);
        if (!writeCode(reinterpret_cast<void *>(entry), branch.data(), N)) {
            originalFunction = nullptr; VirtualFree(trampoline, 0, MEM_RELEASE); return false;
        }
        hook.entry = entry; hook.length = N; hook.trampoline = trampoline;
        std::memcpy(hook.original.data(), expected.data(), N);
        return true;
    }
    inline bool restore(Detour &hook) {
        if (!hook.entry || !hook.trampoline) return true;
        if (!writeCode(reinterpret_cast<void *>(hook.entry), hook.original.data(), hook.length)) return false;
        VirtualFree(hook.trampoline, 0, MEM_RELEASE); hook = {}; return true;
    }
}
