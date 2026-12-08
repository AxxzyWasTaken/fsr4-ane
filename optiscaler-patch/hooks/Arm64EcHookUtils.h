// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace arm64ec_hook
{

constexpr uint16_t kPeMachineAmd64 = 0x8664u;
constexpr uint16_t kPeMachineArm64 = 0xAA64u;
constexpr uint16_t kPeMachineArm64Ec = 0xA641u;
constexpr uint16_t kPeOptMagicPe32Plus = 0x020Bu;
constexpr uint32_t kPeDirEntryLoadConfig = 10u;
constexpr uint32_t kLoadConfigChpePtrOffset64 = 200u; // offsetof(IMAGE_LOAD_CONFIG_DIRECTORY64, CHPEMetadataPointer)

// ARM64EC IMAGE_CHPE_RANGE_ENTRY bottom 2 bits of StartOffset
constexpr uint32_t kCodeMapTypeArm64 = 0u;
constexpr uint32_t kCodeMapTypeArm64Ec = 1u;
constexpr uint32_t kCodeMapTypeAmd64 = 2u;

#ifdef _WIN32
static_assert(offsetof(IMAGE_LOAD_CONFIG_DIRECTORY64, CHPEMetadataPointer) == kLoadConfigChpePtrOffset64,
              "IMAGE_LOAD_CONFIG_DIRECTORY64::CHPEMetadataPointer offset mismatch");
#endif

namespace detail
{

inline uint16_t ReadLe16(const uint8_t* p)
{
    uint16_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline uint32_t ReadLe32(const uint8_t* p)
{
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline uint64_t ReadLe64(const uint8_t* p)
{
    uint64_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline int32_t ReadLeI32(const uint8_t* p)
{
    int32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

} // namespace detail

struct CodeRange
{
    uint32_t rvaStart = 0;
    uint32_t rvaEnd = 0; // exclusive
    uint32_t type = 0;
};

struct ModuleCodeMapInfo
{
    bool validPe = false;
    bool isArm64Module = false; // Machine == 0xAA64 or 0xA641
    uint16_t machine = 0;
    uint32_t sizeOfImage = 0;
    std::vector<CodeRange> amd64Ranges; // sorted by rvaStart
};

// Parse a PE32+ image (either an in-memory mapped module or a raw PE buffer) and extract
// its machine type and ARM64EC CHPE AMD64 CodeMap ranges.
// runtimeBaseAddr: base address where the image is mapped at runtime (0 for offline buffers).
// readableCheck: optional callback bool(const uint8_t* ptr, size_t size) to guard reads in live memory.
template <typename ReadableFn>
inline ModuleCodeMapInfo ParsePeImageCodeMapChecked(const uint8_t* imageBase, size_t maxBytes, uint64_t runtimeBaseAddr,
                                                    ReadableFn&& isReadable)
{
    ModuleCodeMapInfo info {};
    if (imageBase == nullptr)
        return info;

    const size_t headerCap = (maxBytes > 0) ? maxBytes : 4096u;
    if (headerCap < 64u || !isReadable(imageBase, 64u))
        return info;

    if (detail::ReadLe16(imageBase) != 0x5A4Du) // 'MZ'
        return info;

    const uint32_t eLfanew = detail::ReadLe32(imageBase + 0x3Cu);
    if (eLfanew < 64u || eLfanew > headerCap - 24u)
        return info;
    if (!isReadable(imageBase + eLfanew, 24u))
        return info;

    const uint8_t* nt = imageBase + eLfanew;
    if (detail::ReadLe32(nt) != 0x00004550u) // "PE\0\0"
        return info;

    const uint16_t machine = detail::ReadLe16(nt + 4u);
    const uint16_t sizeOfOptHeader = detail::ReadLe16(nt + 20u);

    info.validPe = true;
    info.machine = machine;

    if (machine != kPeMachineAmd64 && machine != kPeMachineArm64 && machine != kPeMachineArm64Ec)
    {
        info.isArm64Module = false;
        return info;
    }

    // Note: On ARM64EC Wine/Windows, ARM64X binaries (e.g. DXVK dxgi.dll, vkd3d-proton d3d12.dll)
    // have FileHeader.Machine rewritten from 0xAA64 to 0x8664 in memory via DVRT while retaining
    // their CHPE CodeMap with type 0 (ARM64) / type 1 (ARM64EC) ranges. Always inspect CHPE.
    info.isArm64Module = (machine == kPeMachineArm64 || machine == kPeMachineArm64Ec);

    // Need PE32+ optional header with Load Config data directory (index 10).
    if (sizeOfOptHeader < 112u)
        return info;
    if (static_cast<size_t>(eLfanew) + 24u + sizeOfOptHeader > headerCap)
        return info;
    if (!isReadable(nt + 24u, sizeOfOptHeader))
        return info;

    const uint8_t* opt = nt + 24u;
    if (detail::ReadLe16(opt) != kPeOptMagicPe32Plus)
        return info;

    const uint64_t optImageBase = detail::ReadLe64(opt + 24u);
    const uint32_t sizeOfImage = detail::ReadLe32(opt + 56u);
    const uint32_t numDataDirs = detail::ReadLe32(opt + 108u);
    info.sizeOfImage = sizeOfImage;

    const size_t effectiveLimit = (maxBytes > 0)
                                      ? ((sizeOfImage > 0) ? std::min<size_t>(maxBytes, sizeOfImage) : maxBytes)
                                      : static_cast<size_t>(sizeOfImage);
    if (effectiveLimit < 64u)
        return info;

    if (numDataDirs <= kPeDirEntryLoadConfig)
        return info;
    const size_t loadCfgDirOff = 112u + static_cast<size_t>(kPeDirEntryLoadConfig) * 8u;
    if (loadCfgDirOff + 8u > sizeOfOptHeader)
        return info;

    const uint32_t loadCfgRva = detail::ReadLe32(opt + loadCfgDirOff);
    const uint32_t loadCfgDirSize = detail::ReadLe32(opt + loadCfgDirOff + 4u);
    if (loadCfgRva == 0u || loadCfgRva > effectiveLimit - 4u)
        return info;
    if (!isReadable(imageBase + loadCfgRva, 4u))
        return info;

    const uint32_t cfgStructSize = detail::ReadLe32(imageBase + loadCfgRva);
    const uint32_t effectiveCfgSize = (loadCfgDirSize > 0u) ? std::min(loadCfgDirSize, cfgStructSize) : cfgStructSize;
    if (effectiveCfgSize < kLoadConfigChpePtrOffset64 + 8u)
        return info;
    if (loadCfgRva > effectiveLimit - (kLoadConfigChpePtrOffset64 + 8u))
        return info;
    if (!isReadable(imageBase + loadCfgRva + kLoadConfigChpePtrOffset64, 8u))
        return info;

    const uint64_t chpeVa = detail::ReadLe64(imageBase + loadCfgRva + kLoadConfigChpePtrOffset64);
    if (chpeVa == 0u)
        return info;

    // Resolve CHPEMetadataPointer VA to an RVA (supports both relocated runtime images and
    // unrelocated/preferred-ImageBase PE buffers).
    uint32_t chpeRva = 0u;
    bool chpeResolved = false;
    if (runtimeBaseAddr != 0u && chpeVa >= runtimeBaseAddr && (chpeVa - runtimeBaseAddr) < effectiveLimit)
    {
        chpeRva = static_cast<uint32_t>(chpeVa - runtimeBaseAddr);
        chpeResolved = true;
    }
    else if (chpeVa >= optImageBase && (chpeVa - optImageBase) < effectiveLimit)
    {
        chpeRva = static_cast<uint32_t>(chpeVa - optImageBase);
        chpeResolved = true;
    }

    if (!chpeResolved || chpeRva > effectiveLimit - 12u)
        return info;
    if (!isReadable(imageBase + chpeRva, 12u))
        return info;

    // IMAGE_ARM64EC_METADATA layout:
    //   +0: ULONG Version
    //   +4: ULONG CodeMap (RVA)
    //   +8: ULONG CodeMapCount
    const uint32_t codeMapRva = detail::ReadLe32(imageBase + chpeRva + 4u);
    const uint32_t codeMapCount = detail::ReadLe32(imageBase + chpeRva + 8u);
    if (codeMapRva == 0u || codeMapCount == 0u || codeMapCount > 131072u)
        return info;

    const uint64_t codeMapBytes = static_cast<uint64_t>(codeMapCount) * 8u;
    if (static_cast<uint64_t>(codeMapRva) + codeMapBytes > effectiveLimit)
        return info;
    if (!isReadable(imageBase + codeMapRva, static_cast<size_t>(codeMapBytes)))
        return info;

    for (uint32_t i = 0; i < codeMapCount; ++i)
    {
        const uint8_t* entry = imageBase + codeMapRva + static_cast<size_t>(i) * 8u;
        const uint32_t startOffsetAndType = detail::ReadLe32(entry);
        const uint32_t length = detail::ReadLe32(entry + 4u);
        const uint32_t type = startOffsetAndType & 0x3u;
        const uint32_t rvaStart = startOffsetAndType & ~0x3u;
        if (length == 0u)
            continue;
        if (type == kCodeMapTypeArm64 || type == kCodeMapTypeArm64Ec)
        {
            info.isArm64Module = true;
            continue;
        }
        if (type != kCodeMapTypeAmd64)
            continue;
        const uint32_t rvaEnd = (rvaStart <= UINT32_MAX - length) ? (rvaStart + length) : UINT32_MAX;
        info.amd64Ranges.push_back(CodeRange { rvaStart, rvaEnd, type });
    }

    std::sort(info.amd64Ranges.begin(), info.amd64Ranges.end(),
              [](const CodeRange& a, const CodeRange& b) { return a.rvaStart < b.rvaStart; });

    return info;
}

inline ModuleCodeMapInfo ParsePeImageCodeMap(const uint8_t* imageBase, size_t maxBytes, uint64_t runtimeBaseAddr = 0)
{
    return ParsePeImageCodeMapChecked(imageBase, maxBytes, runtimeBaseAddr,
                                      [](const uint8_t*, size_t) { return true; });
}

// Returns true if the given RVA within `info` contains native ARM64 / ARM64EC code
// (i.e. NOT safe for x86_64 inline Detours patching).
inline bool IsRvaArm64NativeCode(const ModuleCodeMapInfo& info, uint32_t rva)
{
    if (!info.isArm64Module)
        return false;

    // Binary search sorted AMD64 (type == 2) ranges.
    auto it = std::upper_bound(info.amd64Ranges.begin(), info.amd64Ranges.end(), rva,
                               [](uint32_t value, const CodeRange& r) { return value < r.rvaStart; });
    if (it != info.amd64Ranges.begin())
    {
        --it;
        if (rva >= it->rvaStart && rva < it->rvaEnd)
            return false; // x86_64 code / Fast-Forward Sequence inside ARM64EC module
    }

    return true;
}

namespace detail
{

inline char AsciiLower(char c)
{
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c + ('a' - 'A')) : c;
}

template <typename ReadableFn>
inline bool ReadCStringEqualsChecked(const uint8_t* ptr, const uint8_t* limitEnd, const char* expected,
                                     bool caseInsensitive, ReadableFn&& isReadable)
{
    if (ptr == nullptr || expected == nullptr || ptr >= limitEnd)
        return false;

    const size_t maxLen = std::min<size_t>(static_cast<size_t>(limitEnd - ptr), 260u);
    for (size_t i = 0; i < maxLen; ++i)
    {
        if (!isReadable(ptr + i, 1u))
            return false;
        const char a = static_cast<char>(ptr[i]);
        const char b = expected[i];
        const char ca = caseInsensitive ? AsciiLower(a) : a;
        const char cb = caseInsensitive ? AsciiLower(b) : b;
        if (ca != cb)
            return false;
        if (a == '\0')
            return true;
    }

    return false;
}

} // namespace detail

// Locate the RVA of a named IAT slot inside a pure x86_64 (PE32+) image.
// Explicitly refuses ARM64 / ARM64EC / ARM64X modules (returns 0) so ARM64EC auxiliary IAT metadata is never touched.
template <typename ReadableFn>
inline uint32_t FindPeImportSlotRvaChecked(const uint8_t* imageBase, size_t maxBytes, uint64_t runtimeBaseAddr,
                                           const char* targetDll, const char* targetFunc, ReadableFn&& isReadable)
{
    if (imageBase == nullptr || targetDll == nullptr || targetFunc == nullptr)
        return 0u;

    const auto info = ParsePeImageCodeMapChecked(imageBase, maxBytes, runtimeBaseAddr, isReadable);
    if (!info.validPe || info.isArm64Module || info.machine != kPeMachineAmd64)
        return 0u;

    const size_t effectiveLimit = (maxBytes > 0)
                                      ? ((info.sizeOfImage > 0) ? std::min<size_t>(maxBytes, info.sizeOfImage) : maxBytes)
                                      : static_cast<size_t>(info.sizeOfImage);
    if (effectiveLimit < 64u)
        return 0u;

    const uint32_t eLfanew = detail::ReadLe32(imageBase + 0x3Cu);
    if (eLfanew < 64u || eLfanew > effectiveLimit - 24u)
        return 0u;

    const uint8_t* nt = imageBase + eLfanew;
    const uint16_t sizeOfOptHeader = detail::ReadLe16(nt + 20u);
    if (sizeOfOptHeader < 128u || static_cast<size_t>(eLfanew) + 24u + sizeOfOptHeader > effectiveLimit)
        return 0u;

    const uint8_t* opt = nt + 24u;
    if (!isReadable(opt, 128u) || detail::ReadLe16(opt) != kPeOptMagicPe32Plus)
        return 0u;

    const uint32_t numDataDirs = detail::ReadLe32(opt + 108u);
    if (numDataDirs <= 1u)
        return 0u;

    // DataDirectory[1] = IMAGE_DIRECTORY_ENTRY_IMPORT (offset 112 + 8 = 120)
    const uint32_t importDirRva = detail::ReadLe32(opt + 120u);
    const uint32_t importDirSize = detail::ReadLe32(opt + 124u);
    if (importDirRva == 0u || importDirSize < 20u || importDirRva > effectiveLimit - 20u)
        return 0u;

    const uint8_t* imageEnd = imageBase + effectiveLimit;
    constexpr uint32_t kMaxDescriptors = 4096u;
    constexpr uint32_t kMaxThunks = 16384u;

    for (uint32_t d = 0; d < kMaxDescriptors; ++d)
    {
        const uint64_t descRva = static_cast<uint64_t>(importDirRva) + static_cast<uint64_t>(d) * 20u;
        if (descRva + 20u > effectiveLimit)
            break;

        const uint8_t* desc = imageBase + descRva;
        if (!isReadable(desc, 20u))
            break;

        const uint32_t origFirstThunk = detail::ReadLe32(desc + 0u);
        const uint32_t nameRva = detail::ReadLe32(desc + 12u);
        const uint32_t firstThunk = detail::ReadLe32(desc + 16u);
        if (origFirstThunk == 0u && nameRva == 0u && firstThunk == 0u)
            break;
        if (nameRva == 0u || nameRva >= effectiveLimit || firstThunk == 0u || origFirstThunk == 0u)
            continue;

        if (!detail::ReadCStringEqualsChecked(imageBase + nameRva, imageEnd, targetDll, true, isReadable))
            continue;

        for (uint32_t idx = 0; idx < kMaxThunks; ++idx)
        {
            const uint64_t intRva = static_cast<uint64_t>(origFirstThunk) + static_cast<uint64_t>(idx) * 8u;
            const uint64_t iatRva = static_cast<uint64_t>(firstThunk) + static_cast<uint64_t>(idx) * 8u;
            if (intRva + 8u > effectiveLimit || iatRva + 8u > effectiveLimit)
                break;
            if (!isReadable(imageBase + intRva, 8u) || !isReadable(imageBase + iatRva, 8u))
                break;

            const uint64_t thunkData = detail::ReadLe64(imageBase + intRva);
            if (thunkData == 0u)
                break;
            if ((thunkData & (1ULL << 63)) != 0u)
                continue; // import by ordinal

            const uint64_t byNameRva = thunkData & 0x7FFFFFFFULL;
            if (byNameRva + 3u > effectiveLimit)
                continue;

            if (detail::ReadCStringEqualsChecked(imageBase + byNameRva + 2u, imageEnd, targetFunc, false, isReadable))
                return static_cast<uint32_t>(iatRva);
        }
    }

    return 0u;
}

#ifdef _WIN32

namespace runtime
{

struct PatchedVTableEntry
{
    void** slotAddr = nullptr;
    void* original = nullptr;
    void* detour = nullptr;
};

struct State
{
    std::shared_mutex moduleCacheMutex;
    std::unordered_map<uintptr_t, std::shared_ptr<const ModuleCodeMapInfo>> moduleCache;

    std::mutex guardMutex;
    std::unordered_set<uintptr_t> loggedSkippedTargets;
    std::vector<std::pair<void*, void*>> skippedDetours;
    std::vector<PatchedVTableEntry> patchedVTables;
};

inline State& GetState()
{
    static State s {};
    return s;
}

inline bool IsReadableMemory(const void* ptr, size_t size)
{
    if (ptr == nullptr || size == 0u)
        return false;

    const uintptr_t start = reinterpret_cast<uintptr_t>(ptr);
    if (start > UINTPTR_MAX - size)
        return false;

    uintptr_t cur = start;
    const uintptr_t end = start + size;
    while (cur < end)
    {
        MEMORY_BASIC_INFORMATION mbi {};
        if (VirtualQuery(reinterpret_cast<LPCVOID>(cur), &mbi, sizeof(mbi)) == 0)
            return false;
        if (mbi.State != MEM_COMMIT)
            return false;
        const DWORD prot = mbi.Protect;
        if ((prot & (PAGE_NOACCESS | PAGE_GUARD)) != 0u)
            return false;
        const DWORD baseProt = prot & 0xFFu;
        if (baseProt != PAGE_READONLY && baseProt != PAGE_READWRITE && baseProt != PAGE_WRITECOPY &&
            baseProt != PAGE_EXECUTE_READ && baseProt != PAGE_EXECUTE_READWRITE && baseProt != PAGE_EXECUTE_WRITECOPY)
        {
            return false;
        }
        const uintptr_t regionEnd = reinterpret_cast<uintptr_t>(mbi.BaseAddress) + mbi.RegionSize;
        if (regionEnd <= cur)
            return false;
        cur = regionEnd;
    }

    return true;
}

inline const void* GetContainingImageBase(const void* addr)
{
    if (addr == nullptr)
        return nullptr;

    HMODULE hMod = nullptr;
    if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                           reinterpret_cast<LPCSTR>(addr), &hMod) &&
        hMod != nullptr)
    {
        return reinterpret_cast<const void*>(hMod);
    }

    MEMORY_BASIC_INFORMATION mbi {};
    if (VirtualQuery(addr, &mbi, sizeof(mbi)) != 0 && mbi.State == MEM_COMMIT && mbi.Type == MEM_IMAGE &&
        mbi.AllocationBase != nullptr)
    {
        return mbi.AllocationBase;
    }

    return nullptr;
}

inline std::shared_ptr<const ModuleCodeMapInfo> GetModuleCodeMapInfo(const void* moduleBase)
{
    if (moduleBase == nullptr)
        return nullptr;

    const uintptr_t key = reinterpret_cast<uintptr_t>(moduleBase);
    auto& st = GetState();

    {
        std::shared_lock<std::shared_mutex> lock(st.moduleCacheMutex);
        if (auto it = st.moduleCache.find(key); it != st.moduleCache.end())
            return it->second;
    }

    auto parsed = std::make_shared<ModuleCodeMapInfo>(ParsePeImageCodeMapChecked(
        reinterpret_cast<const uint8_t*>(moduleBase), 0u, static_cast<uint64_t>(key),
        [](const uint8_t* p, size_t n) { return IsReadableMemory(p, n); }));

    {
        std::unique_lock<std::shared_mutex> lock(st.moduleCacheMutex);
        auto [it, inserted] = st.moduleCache.emplace(key, parsed);
        return it->second;
    }
}

} // namespace runtime

// Returns true if `addr` lies inside a PE image with Machine == ARM64 (0xAA64) or ARM64EC (0xA641).
inline bool IsAddressInArm64Module(const void* addr)
{
    const void* base = runtime::GetContainingImageBase(addr);
    if (base == nullptr)
        return false;

    auto info = runtime::GetModuleCodeMapInfo(base);
    return info != nullptr && info->isArm64Module;
}

// Returns true if `addr` points to native ARM64 / ARM64EC instructions (unsafe for x86_64 Detours).
// Returns false for x86_64 (0x8664) modules, dynamic x86_64 code, and AMD64 (type == 2) CodeMap
// ranges (such as x86_64 Fast-Forward Sequences) inside ARM64EC modules.
inline bool IsArm64NativeCode(const void* addr)
{
    if (addr == nullptr)
        return false;

    using PFN_RtlIsEcCode = BOOLEAN(NTAPI*)(ULONG_PTR);
    static const PFN_RtlIsEcCode pRtlIsEcCode = []() -> PFN_RtlIsEcCode
    {
        HMODULE ntdll = GetModuleHandleA("ntdll.dll");
        if (ntdll == nullptr)
            return nullptr;
        return reinterpret_cast<PFN_RtlIsEcCode>(GetProcAddress(ntdll, "RtlIsEcCode"));
    }();
    if (pRtlIsEcCode != nullptr && pRtlIsEcCode(reinterpret_cast<ULONG_PTR>(addr)) != 0)
        return true;

    const void* base = runtime::GetContainingImageBase(addr);
    if (base == nullptr)
        return false;

    auto info = runtime::GetModuleCodeMapInfo(base);
    if (info == nullptr || !info->isArm64Module)
        return false;

    const uintptr_t baseAddr = reinterpret_cast<uintptr_t>(base);
    const uintptr_t targetAddr = reinterpret_cast<uintptr_t>(addr);
    if (targetAddr < baseAddr)
        return true;

    const uintptr_t offset = targetAddr - baseAddr;
    if (info->sizeOfImage != 0u && offset >= info->sizeOfImage)
        return true;

    return IsRvaArm64NativeCode(*info, static_cast<uint32_t>(offset));
}

// Checks both `addr` and any immediate unconditional x86_64 jump chain (E9 / EB / FF 25 / 48 FF 25)
// that x86_64 Detours' detour_skip_jmp would follow before writing a trampoline.
inline bool IsArm64DetourTargetUnsafe(const void* addr)
{
    const void* cur = addr;
    for (int hop = 0; hop < 4 && cur != nullptr; ++hop)
    {
        if (IsArm64NativeCode(cur))
            return true;

        const auto* p = reinterpret_cast<const uint8_t*>(cur);
        if (!runtime::IsReadableMemory(p, 8u))
            return false;

        if (p[0] == 0xE9u) // jmp rel32
        {
            const int32_t rel = detail::ReadLeI32(p + 1);
            cur = p + 5 + rel;
            continue;
        }
        if (p[0] == 0xEBu) // jmp rel8
        {
            const int8_t rel = static_cast<int8_t>(p[1]);
            cur = p + 2 + rel;
            continue;
        }
        if (p[0] == 0xFFu && p[1] == 0x25u) // jmp qword ptr [rip + rel32]
        {
            const int32_t rel = detail::ReadLeI32(p + 2);
            const auto* slot = reinterpret_cast<const uint8_t*>(p + 6 + rel);
            if (!runtime::IsReadableMemory(slot, sizeof(void*)))
                return false;
            void* next = nullptr;
            std::memcpy(&next, slot, sizeof(next));
            cur = next;
            continue;
        }
        if (p[0] == 0x48u && p[1] == 0xFFu && p[2] == 0x25u) // rex.w jmp qword ptr [rip + rel32]
        {
            const int32_t rel = detail::ReadLeI32(p + 3);
            const auto* slot = reinterpret_cast<const uint8_t*>(p + 7 + rel);
            if (!runtime::IsReadableMemory(slot, sizeof(void*)))
                return false;
            void* next = nullptr;
            std::memcpy(&next, slot, sizeof(next));
            cur = next;
            continue;
        }

        break;
    }

    return cur != nullptr && IsArm64NativeCode(cur);
}

// Safely patch a COM vtable slot in place so x86_64 callers invoke `pDetour` directly while
// `*ppOriginal` preserves the unmodified ARM64EC entry thunk.
inline bool PatchVTableSlot(void** pVTable, size_t slot, void** ppOriginal, void* pDetour)
{
    if (pVTable == nullptr || ppOriginal == nullptr || pDetour == nullptr)
        return false;

    void** slotAddr = &pVTable[slot];
    if (!runtime::IsReadableMemory(slotAddr, sizeof(void*)))
        return false;

    void* current = *slotAddr;
    if (current == nullptr)
        return false;

    if (current == pDetour)
        return *ppOriginal != nullptr;

    const bool savedHere = (*ppOriginal == nullptr);
    if (savedHere)
        *ppOriginal = current;

    if (current != *ppOriginal)
        return false;

    DWORD oldProt = 0;
    if (!VirtualProtect(slotAddr, sizeof(void*), PAGE_READWRITE, &oldProt))
    {
        if (savedHere)
            *ppOriginal = nullptr;
        return false;
    }

    void* prev = InterlockedCompareExchangePointer(slotAddr, pDetour, *ppOriginal);

    DWORD dummyProt = 0;
    VirtualProtect(slotAddr, sizeof(void*), oldProt, &dummyProt);

    if (prev == *ppOriginal)
    {
        auto& st = runtime::GetState();
        std::lock_guard<std::mutex> lock(st.guardMutex);
        st.patchedVTables.push_back(runtime::PatchedVTableEntry { slotAddr, *ppOriginal, pDetour });
        return true;
    }

    if (prev == pDetour)
        return true;

    if (savedHere)
        *ppOriginal = nullptr;
    return false;
}

inline bool UnpatchVTableSlotIfRegistered(void* original, void* detour)
{
    if (original == nullptr || detour == nullptr)
        return false;

    void** slotAddr = nullptr;
    {
        auto& st = runtime::GetState();
        std::lock_guard<std::mutex> lock(st.guardMutex);
        for (auto it = st.patchedVTables.begin(); it != st.patchedVTables.end(); ++it)
        {
            if (it->original == original && it->detour == detour)
            {
                slotAddr = it->slotAddr;
                st.patchedVTables.erase(it);
                break;
            }
        }
    }

    if (slotAddr == nullptr)
        return false;

    if (!runtime::IsReadableMemory(slotAddr, sizeof(void*)))
        return true;

    DWORD oldProt = 0;
    if (VirtualProtect(slotAddr, sizeof(void*), PAGE_READWRITE, &oldProt))
    {
        InterlockedCompareExchangePointer(slotAddr, original, detour);
        DWORD dummyProt = 0;
        VirtualProtect(slotAddr, sizeof(void*), oldProt, &dummyProt);
    }

    return true;
}

inline bool ShouldUseVTablePatch(void** pVTable, size_t slot)
{
    if (pVTable == nullptr)
        return false;
    if (!runtime::IsReadableMemory(&pVTable[slot], sizeof(void*)))
        return false;

    void* target = pVTable[slot];
    if (target == nullptr)
        return false;

    return IsArm64DetourTargetUnsafe(target) || IsAddressInArm64Module(pVTable);
}

// Safely patch a single IAT slot in a pure x86_64 module (never touches ARM64 / ARM64EC / ARM64X modules).
inline bool PatchIatEntry(HMODULE module, const char* dllName, const char* funcName, void* expectedOrig, void* detour)
{
    if (module == nullptr || dllName == nullptr || funcName == nullptr || detour == nullptr)
        return false;

    if (IsAddressInArm64Module(module))
        return false;

    const auto* base = reinterpret_cast<const uint8_t*>(module);
    const uint32_t slotRva = FindPeImportSlotRvaChecked(
        base, 0u, reinterpret_cast<uint64_t>(module), dllName, funcName,
        [](const uint8_t* p, size_t n) { return runtime::IsReadableMemory(p, n); });
    if (slotRva == 0u)
        return false;

    void** slotAddr = reinterpret_cast<void**>(reinterpret_cast<uint8_t*>(module) + slotRva);
    if (!runtime::IsReadableMemory(slotAddr, sizeof(void*)))
        return false;

    void* current = *slotAddr;
    if (current == detour)
        return true;

    if (expectedOrig != nullptr && current != expectedOrig)
        return false;

    DWORD oldProt = 0;
    if (!VirtualProtect(slotAddr, sizeof(void*), PAGE_READWRITE, &oldProt))
        return false;

    void* prev = InterlockedCompareExchangePointer(slotAddr, detour, current);

    DWORD dummyProt = 0;
    VirtualProtect(slotAddr, sizeof(void*), oldProt, &dummyProt);
    FlushInstructionCache(GetCurrentProcess(), slotAddr, sizeof(void*));

    return prev == current || prev == detour;
}

#ifdef _DETOURS_H_

inline LONG SafeDetourAttach(PVOID* ppPointer, PVOID pDetour)
{
    if (ppPointer != nullptr && *ppPointer != nullptr && IsArm64DetourTargetUnsafe(*ppPointer))
    {
        const uintptr_t targetAddr = reinterpret_cast<uintptr_t>(*ppPointer);
        bool firstLog = false;
        {
            auto& st = runtime::GetState();
            std::lock_guard<std::mutex> lock(st.guardMutex);
            st.skippedDetours.emplace_back(*ppPointer, pDetour);
            firstLog = st.loggedSkippedTargets.insert(targetAddr).second;
        }
        if (firstLog)
        {
#ifdef LOG_WARN
            LOG_WARN("ARM64EC guard: skipped unsafe x64 DetourAttach on ARM64 target {:X}", targetAddr);
#endif
        }
        return NO_ERROR;
    }

    return ::DetourAttach(ppPointer, pDetour);
}

inline LONG SafeDetourDetach(PVOID* ppPointer, PVOID pDetour)
{
    if (ppPointer != nullptr && *ppPointer != nullptr)
    {
        if (UnpatchVTableSlotIfRegistered(*ppPointer, pDetour))
            return NO_ERROR;

        {
            auto& st = runtime::GetState();
            std::lock_guard<std::mutex> lock(st.guardMutex);
            for (auto it = st.skippedDetours.begin(); it != st.skippedDetours.end(); ++it)
            {
                if (it->first == *ppPointer && it->second == pDetour)
                {
                    st.skippedDetours.erase(it);
                    return NO_ERROR;
                }
            }
        }

        if (IsArm64DetourTargetUnsafe(*ppPointer))
            return NO_ERROR;
    }

    return ::DetourDetach(ppPointer, pDetour);
}

// Hybrid COM vtable hook helper:
// - On ARM64EC targets / vtables: patches `pVTable[slot]` in place (safe on ARM64EC).
// - On x86_64 targets: preserves upstream Detours inline hooking behavior.
template <typename T, typename D>
inline bool HookVTableSlot(void** pVTable, size_t slot, T& original, D detour)
{
    if (pVTable == nullptr || !runtime::IsReadableMemory(&pVTable[slot], sizeof(void*)) || pVTable[slot] == nullptr)
        return false;

    void* detourPtr = reinterpret_cast<void*>(detour);
    if (ShouldUseVTablePatch(pVTable, slot))
    {
        void* origPtr = reinterpret_cast<void*>(original);
        const bool ok = PatchVTableSlot(pVTable, slot, &origPtr, detourPtr);
        if (ok)
            original = reinterpret_cast<T>(origPtr);
        return ok;
    }

    if (original == nullptr)
        original = reinterpret_cast<T>(pVTable[slot]);

    return SafeDetourAttach(reinterpret_cast<PVOID*>(&original), detourPtr) == NO_ERROR;
}

#endif // _DETOURS_H_
#endif // _WIN32

} // namespace arm64ec_hook
