// SPDX-License-Identifier: MIT
#include "pch.h"
#include "FSR4AneBackend.h"

#include <Config.h>
#include <State.h>
#include <Util.h>
#include <fsr4/FSR4Models.h>

#include <algorithm>
#include <bcrypt.h>
#include <cstring>
#include <d3dcompiler.h>
#include <fstream>
#include <string>
#include <vector>

using Microsoft::WRL::ComPtr;

namespace
{
std::mutex g_mutex;
fsr4_ane::FSR4AneStateMachine g_state;
std::unique_ptr<FSR4AneSentinel_Dx12> g_sentinel;
ID3D12Device* g_device = nullptr;
ID3D12CommandQueue* g_queue = nullptr;
HMODULE g_upscalerModule = nullptr;
uint64_t g_dllHashLo = 0;
uint64_t g_dllHashHi = 0;
bool g_loggedFirstScratchSentinel = false;
bool g_loggedUnsupportedLiteModel = false;
int g_lastLoggedPreset = -2;

// Cached minimal no-op compute shader bytecode + empty root signature for Borealis dummy ML PSOs.
ComPtr<ID3DBlob> g_noopCsBlob;
ID3D12Device* g_noopRootSigDevice = nullptr;
ComPtr<ID3D12RootSignature> g_noopRootSig;

// Tracked ScratchBuffer candidates captured during CreateContext / CreateUnorderedAccessView.
struct TrackedUavBuffer
{
    ID3D12Resource* resource = nullptr;
    uint64_t sizeBytes = 0;
    D3D12_GPU_VIRTUAL_ADDRESS gpuVa = 0;
};

std::vector<TrackedUavBuffer> g_committedUavBuffers;
ID3D12Resource* g_scratchBuffer = nullptr;
uint64_t g_scratchBufferSize = 0;
bool g_scratchBufferNamed = false;

// Well-known D3D debug object name GUIDs (defined locally to avoid dxguid.lib dependency).
inline constexpr GUID kWKPDID_D3DDebugObjectNameW = {
    0x4cca5fd8u, 0x921fu, 0x42c8u, { 0x85u, 0x66u, 0x70u, 0xcau, 0xf2u, 0xa9u, 0xb7u, 0x41u }
};
inline constexpr GUID kWKPDID_D3DDebugObjectNameA = {
    0x429b8c22u, 0x9188u, 0x4b0cu, { 0x87u, 0x42u, 0xacu, 0xb0u, 0xbfu, 0x85u, 0xc2u, 0x00u }
};

constexpr uint64_t kMinScratchBufferBytes = 8ull * 1024ull * 1024ull; // 2K ScratchBuffer is >= 16 MiB
constexpr UINT kMaxTrackedRootParams = 32u;
constexpr UINT kMaxTrackedRootConsts = 64u;

enum class SavedRootArgKind : uint8_t
{
    None = 0,
    Table,
    Constants,
    Cbv,
    Srv,
    Uav,
};

struct SavedRootArg
{
    SavedRootArgKind kind = SavedRootArgKind::None;
    D3D12_GPU_DESCRIPTOR_HANDLE table {};
    D3D12_GPU_VIRTUAL_ADDRESS va = 0;
    std::array<uint32_t, kMaxTrackedRootConsts> constants {};
    uint32_t maxConstEnd = 0;
};

// Thread-local dispatch capture context (valid only inside ScopedFfxDispatchGuard)
struct ActiveDispatchContext
{
    bool active = false;
    ID3D12GraphicsCommandList* cmdList = nullptr;
    ID3D12PipelineState* currentPso = nullptr;
    ID3D12RootSignature* currentRootSig = nullptr;
    UINT numDescriptorHeaps = 0;
    ID3D12DescriptorHeap* descriptorHeaps[2] {};
    std::array<SavedRootArg, kMaxTrackedRootParams> computeRootArgs {};
    fsr4_ane::FSR4AneDispatchDesc desc {};
    uint32_t featureHandleId = 0;
    std::array<ID3D12Resource*, 4> boundSrvs {};
    std::array<ID3D12Resource*, 4> boundUavs {};
    uint32_t srvMask = 0;
    uint32_t uavMask = 0;
    ID3D12Resource* frameScratchBuffer = nullptr;
    uint64_t frameScratchBufferSize = 0;
    bool frameScratchBufferNamed = false;
};

thread_local ActiveDispatchContext t_ctx {};
thread_local bool t_inContextCreate = false;
thread_local uint32_t t_ignoreQueueCaptureDepth = 0;

const char* ModelVariantName(fsr4_ane::AneModelVariant v)
{
    switch (v)
    {
    case fsr4_ane::AneModelVariant::FP8:
        return "FP8";
    case fsr4_ane::AneModelVariant::INT8:
        return "INT8";
    case fsr4_ane::AneModelVariant::INT8_RDNA2:
        return "INT8_RDNA2";
    case fsr4_ane::AneModelVariant::INT8_Lite:
        return "INT8_Lite";
    default:
        return "Unknown";
    }
}

fsr4_ane::AneModelVariant QueryActiveModelVariantLocked()
{
    if (g_upscalerModule == nullptr)
        return fsr4_ane::AneModelVariant::Unknown;
    const auto active = FSR4Models::ActiveModel(g_upscalerModule);
    if (!active.has_value())
        return fsr4_ane::AneModelVariant::Unknown;
    switch (*active)
    {
    case FSR4Model::FP8:
        return fsr4_ane::AneModelVariant::FP8;
    case FSR4Model::INT8:
        return fsr4_ane::AneModelVariant::INT8;
    case FSR4Model::INT8_2:
        return fsr4_ane::AneModelVariant::INT8_RDNA2;
    case FSR4Model::INT8Lite:
        return fsr4_ane::AneModelVariant::INT8_Lite;
    default:
        return fsr4_ane::AneModelVariant::Unknown;
    }
}

void SyncActiveModelLocked()
{
    const auto v = QueryActiveModelVariantLocked();
    if (v != fsr4_ane::AneModelVariant::Unknown && v != g_state.ActiveModel())
    {
        g_state.SetActiveModel(v);
        LOG_INFO("FSR4-ANE active FSR4 model detected: {}", ModelVariantName(v));
    }
    if (g_state.IsUnsupportedLiteModel() && !g_loggedUnsupportedLiteModel)
    {
        g_loggedUnsupportedLiteModel = true;
        LOG_WARN("FSR4-ANE refusing 2-scale INT8_Lite model (incompatible with 3-scale ANE/hybrid weights); passing "
                 "through to GPU");
    }
}

const char* ShaderKindName(fsr4_ane::Fsr4ShaderKind kind)
{
    switch (kind)
    {
    case fsr4_ane::Fsr4ShaderKind::Prepass:
        return "Prepass";
    case fsr4_ane::Fsr4ShaderKind::Pass0Post:
        return "Pass0Post";
    case fsr4_ane::Fsr4ShaderKind::MlPass:
        return "MlPass";
    case fsr4_ane::Fsr4ShaderKind::MlPassPost:
        return "MlPassPost";
    case fsr4_ane::Fsr4ShaderKind::Postpass:
        return "Postpass";
    case fsr4_ane::Fsr4ShaderKind::LegacyMlScale1:
        return "LegacyMlScale1";
    case fsr4_ane::Fsr4ShaderKind::LegacyMlScale2Up:
        return "LegacyMlScale2Up";
    default:
        return "Unknown";
    }
}

const char* ScratchFmtName(uint32_t fmt)
{
    switch (fmt)
    {
    case fsr4_ane::kScratchFmtFp8E4m3fn:
        return "FP8_E4M3FN";
    case fsr4_ane::kScratchFmtFp16:
        return "FP16";
    case fsr4_ane::kScratchFmtInt8:
        return "INT8";
    default:
        return "UNKNOWN";
    }
}

bool IsNamedScratchBuffer(ID3D12Resource* res)
{
    if (res == nullptr)
        return false;

    wchar_t wbuf[128] = {};
    UINT wsize = sizeof(wbuf) - sizeof(wchar_t);
    if (SUCCEEDED(res->GetPrivateData(kWKPDID_D3DDebugObjectNameW, &wsize, wbuf)) && wsize >= sizeof(wchar_t))
    {
        wbuf[std::min<size_t>(wsize / sizeof(wchar_t), 127)] = L'\0';
        if (std::wcsstr(wbuf, L"ScratchBuffer") != nullptr || std::wcsstr(wbuf, L"scratch") != nullptr)
            return true;
    }

    char abuf[128] = {};
    UINT asize = sizeof(abuf) - 1;
    if (SUCCEEDED(res->GetPrivateData(kWKPDID_D3DDebugObjectNameA, &asize, abuf)) && asize >= 1)
    {
        abuf[std::min<size_t>(asize, 127)] = '\0';
        if (std::strstr(abuf, "ScratchBuffer") != nullptr || std::strstr(abuf, "scratch") != nullptr)
            return true;
    }

    return false;
}

bool IsInternalFgQueue(ID3D12CommandQueue* queue)
{
    if (queue == nullptr)
        return true;

    if (queue->GetDesc().Type != D3D12_COMMAND_LIST_TYPE_DIRECT)
        return true;

    wchar_t wbuf[128] = {};
    UINT wsize = sizeof(wbuf) - sizeof(wchar_t);
    if (SUCCEEDED(queue->GetPrivateData(kWKPDID_D3DDebugObjectNameW, &wsize, wbuf)) && wsize >= sizeof(wchar_t))
    {
        wbuf[std::min<size_t>(wsize / sizeof(wchar_t), 127)] = L'\0';
        if (std::wcsstr(wbuf, L"AMD FSR PresentQueue") != nullptr ||
            std::wcsstr(wbuf, L"AMD FSR AsyncComputeQueue") != nullptr)
            return true;
    }

    return false;
}

bool EnsureNoopComputeShaderLocked(ID3D12Device* device)
{
    if (!g_noopCsBlob)
    {
        static constexpr const char kNoopHlsl[] = "[numthreads(1, 1, 1)] void main() {}\n";
        ComPtr<ID3DBlob> errBlob;
        HRESULT hr = D3DCompile(kNoopHlsl, sizeof(kNoopHlsl) - 1, "FSR4AneNoopCS.hlsl", nullptr, nullptr, "main",
                                "cs_5_0", D3DCOMPILE_OPTIMIZATION_LEVEL0, 0, &g_noopCsBlob, &errBlob);
        if (FAILED(hr) || !g_noopCsBlob)
        {
            LOG_ERROR("FSR4-ANE failed to compile minimal no-op CS: {:X}", static_cast<UINT>(hr));
            return false;
        }
    }

    if (device != nullptr && (g_noopRootSigDevice != device || !g_noopRootSig))
    {
        g_noopRootSig.Reset();
        g_noopRootSigDevice = device;

        CD3DX12_VERSIONED_ROOT_SIGNATURE_DESC emptyDesc {};
        emptyDesc.Init_1_1(0, nullptr, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE);
        ComPtr<ID3DBlob> sigBlob;
        ComPtr<ID3DBlob> errBlob;
        if (SUCCEEDED(D3D12SerializeVersionedRootSignature(&emptyDesc, &sigBlob, &errBlob)) && sigBlob)
        {
            device->CreateRootSignature(0, sigBlob->GetBufferPointer(), sigBlob->GetBufferSize(),
                                        IID_PPV_ARGS(&g_noopRootSig));
        }
    }

    return g_noopCsBlob != nullptr;
}

void RecordScratchCandidateLocked(ID3D12Resource* resource, uint64_t sizeBytes, bool named, const char* source)
{
    const bool better =
        (g_scratchBuffer == nullptr) || (named && !g_scratchBufferNamed) ||
        (named == g_scratchBufferNamed && sizeBytes > g_scratchBufferSize) ||
        (named && g_scratchBufferNamed && resource != g_scratchBuffer);
    if (better)
    {
        const bool changed = (g_scratchBuffer != resource || g_scratchBufferNamed != named);
        g_scratchBuffer = resource;
        g_scratchBufferSize = sizeBytes;
        g_scratchBufferNamed = named;
        if (changed)
        {
            LOG_INFO("FSR4-ANE captured ScratchBuffer: res={:X} size={} bytes named={} source={}",
                     reinterpret_cast<uintptr_t>(resource), sizeBytes, named, source);
        }
    }
}

ID3D12Resource* ResolveScratchBufferLocked()
{
    // 1. Live named ScratchBuffer bound this frame via CreateUnorderedAccessView
    if (t_ctx.frameScratchBuffer != nullptr && t_ctx.frameScratchBufferNamed)
        return t_ctx.frameScratchBuffer;

    // 2. Named ScratchBuffer already captured
    if (g_scratchBuffer != nullptr && g_scratchBufferNamed)
        return g_scratchBuffer;

    // 3. Lazily check WKPDID_D3DDebugObjectNameW on committed UAV buffers created during CreateContext
    //    (FFX calls SetName(L"FSR4UPSCALER_ScratchBuffer") immediately AFTER CreateCommittedResource!)
    ID3D12Resource* largestCommitted = nullptr;
    uint64_t largestCommittedSize = 0;
    for (const auto& entry : g_committedUavBuffers)
    {
        if (entry.resource == nullptr)
            continue;
        if (IsNamedScratchBuffer(entry.resource))
        {
            RecordScratchCandidateLocked(entry.resource, entry.sizeBytes, true, "CreateCommittedResource(SetName)");
            return entry.resource;
        }
        if (entry.sizeBytes > largestCommittedSize)
        {
            largestCommitted = entry.resource;
            largestCommittedSize = entry.sizeBytes;
        }
    }

    // 4. Fallback: live unnamed RAW UAV buffer >= 8 MiB from this frame
    if (t_ctx.frameScratchBuffer != nullptr)
        return t_ctx.frameScratchBuffer;

    // 5. Fallback: previously captured unnamed UAV buffer or largest committed UAV buffer
    if (g_scratchBuffer != nullptr)
        return g_scratchBuffer;

    if (largestCommitted != nullptr)
    {
        RecordScratchCandidateLocked(largestCommitted, largestCommittedSize, false, "CreateCommittedResource(largest)");
        return largestCommitted;
    }

    return nullptr;
}

void RestoreFfxComputeStateAfterSentinel(ID3D12GraphicsCommandList* cmdList, bool restorePso)
{
    if (cmdList == nullptr)
        return;

    if (t_ctx.numDescriptorHeaps > 0u && t_ctx.descriptorHeaps[0] != nullptr)
        cmdList->SetDescriptorHeaps(t_ctx.numDescriptorHeaps, t_ctx.descriptorHeaps);

    // Always restore FFX's ComputeRootSignature (and tracked root args) after the sentinel
    // overwrote it with the sentinel root signature, even when passThroughAfterSentinel is false,
    // so subsequent FFX passes (e.g. postpass) never observe a mismatched root signature.
    if (t_ctx.currentRootSig != nullptr)
    {
        cmdList->SetComputeRootSignature(t_ctx.currentRootSig);
        for (UINT idx = 0; idx < kMaxTrackedRootParams; idx++)
        {
            const auto& arg = t_ctx.computeRootArgs[idx];
            switch (arg.kind)
            {
            case SavedRootArgKind::Table:
                if (arg.table.ptr != 0)
                    cmdList->SetComputeRootDescriptorTable(idx, arg.table);
                break;
            case SavedRootArgKind::Constants:
                if (arg.maxConstEnd > 0)
                    cmdList->SetComputeRoot32BitConstants(idx, arg.maxConstEnd, arg.constants.data(), 0);
                break;
            case SavedRootArgKind::Cbv:
                if (arg.va != 0)
                    cmdList->SetComputeRootConstantBufferView(idx, arg.va);
                break;
            case SavedRootArgKind::Srv:
                if (arg.va != 0)
                    cmdList->SetComputeRootShaderResourceView(idx, arg.va);
                break;
            case SavedRootArgKind::Uav:
                if (arg.va != 0)
                    cmdList->SetComputeRootUnorderedAccessView(idx, arg.va);
                break;
            case SavedRootArgKind::None:
            default:
                break;
            }
        }
    }

    if (restorePso && t_ctx.currentPso != nullptr)
        cmdList->SetPipelineState(t_ctx.currentPso);
}

fsr4_ane::ResourceBindings SnapshotBindings()
{
    fsr4_ane::ResourceBindings b {};
    b.srvMask = t_ctx.srvMask;
    b.uavMask = t_ctx.uavMask;
    for (size_t i = 0; i < 4; i++)
    {
        b.srvs[i] = reinterpret_cast<uintptr_t>(t_ctx.boundSrvs[i]);
        b.uavs[i] = reinterpret_cast<uintptr_t>(t_ctx.boundUavs[i]);
    }
    return b;
}

std::array<ID3D12Resource*, 4> RestorePtrs(const std::array<uintptr_t, 4>& raw)
{
    std::array<ID3D12Resource*, 4> out {};
    for (size_t i = 0; i < 4; i++)
        out[i] = reinterpret_cast<ID3D12Resource*>(raw[i]);
    return out;
}
} // namespace

bool FSR4AneBackend::CheckLayerEnvPresent()
{
    wchar_t buf[32] = {};
    if (GetEnvironmentVariableW(L"AURORA_FSR4_ANE_READY", buf, 32) > 0 && wcscmp(buf, L"1") == 0)
        return true;
    if (GetEnvironmentVariableW(L"ENABLE_AURORA_FSR4_ANE", buf, 32) > 0 && wcscmp(buf, L"1") == 0)
        return true;
    return false;
}

bool FSR4AneBackend::IsLayerEnvPresent() { return CheckLayerEnvPresent(); }

bool FSR4AneBackend::ComputeModuleSha256Half(HMODULE module, uint64_t& outLo, uint64_t& outHi)
{
    outLo = 0;
    outHi = 0;
    if (module == nullptr)
        return false;

    auto path = Util::ModulePath(module);
    if (path.empty())
        return false;

    std::ifstream file(path, std::ios::binary);
    if (!file)
        return false;

    BCRYPT_ALG_HANDLE hAlg = nullptr;
    BCRYPT_HASH_HANDLE hHash = nullptr;
    if (BCryptOpenAlgorithmProvider(&hAlg, BCRYPT_SHA256_ALGORITHM, nullptr, 0) != 0)
        return false;

    bool ok = false;
    if (BCryptCreateHash(hAlg, &hHash, nullptr, 0, nullptr, 0, 0) == 0)
    {
        uint8_t chunk[65536];
        while (file)
        {
            file.read(reinterpret_cast<char*>(chunk), sizeof(chunk));
            auto got = static_cast<ULONG>(file.gcount());
            if (got > 0)
                BCryptHashData(hHash, chunk, got, 0);
        }
        uint8_t digest[32] = {};
        if (BCryptFinishHash(hHash, digest, sizeof(digest), 0) == 0)
        {
            // Match fsr4_extract.py big-endian hex prefix convention
            for (int i = 0; i < 8; i++)
                outLo = (outLo << 8) | digest[i];
            for (int i = 8; i < 16; i++)
                outHi = (outHi << 8) | digest[i];
            ok = true;
        }
        BCryptDestroyHash(hHash);
    }
    BCryptCloseAlgorithmProvider(hAlg, 0);
    return ok;
}

FSR4AneBackend::ScopedFfxContextCreateGuard::ScopedFfxContextCreateGuard(bool active)
{
    if (!active)
        return;

    std::scoped_lock lock(g_mutex);
    g_state.ResetPsoRegistry();
    g_committedUavBuffers.clear();
    g_scratchBuffer = nullptr;
    g_scratchBufferSize = 0;
    g_scratchBufferNamed = false;
    g_loggedFirstScratchSentinel = false;
    g_loggedUnsupportedLiteModel = false;
    g_lastLoggedPreset = -2;
    SyncActiveModelLocked();
    t_inContextCreate = true;
    _active = true;
}

FSR4AneBackend::ScopedFfxContextCreateGuard::~ScopedFfxContextCreateGuard()
{
    if (_active)
        t_inContextCreate = false;
}

bool FSR4AneBackend::Initialize(ID3D12Device* device, HMODULE upscalerModule, uint32_t outW, uint32_t outH)
{
    std::scoped_lock lock(g_mutex);

    auto mode = Config::Instance()->Fsr4AneMode.value_or_default();
    const bool envPresent = CheckLayerEnvPresent();
    g_state.Configure(mode, outW, outH, envPresent);

    if (mode == fsr4_ane::AneMode::Off)
        return false;

    if (device != g_device || g_sentinel == nullptr)
    {
        g_device = device;
        g_sentinel = std::make_unique<FSR4AneSentinel_Dx12>("FSR4AneSentinel", device);
    }

    if (!g_sentinel->CanDispatch())
    {
        LOG_ERROR("FSR4-ANE sentinel shader failed to initialize; falling back");
        g_state.OnProbeResult(fsr4_ane::kStatusWordNoLayer, fsr4_ane::kCapNone);
        return false;
    }

    g_upscalerModule = upscalerModule;
    SyncActiveModelLocked();
    ComputeModuleSha256Half(upscalerModule, g_dllHashLo, g_dllHashHi);
    const auto curPreset = State::Instance().currentFsr4Preset;
    LOG_INFO("FSR4-ANE initialized: mode={}, effective={}, envReady={}, out={}x{}, model={}, preset={}, "
             "dllHash={:016X}{:016X}",
             ModeName(mode), ModeName(g_state.EffectiveMode()), envPresent, outW, outH,
             ModelVariantName(g_state.ActiveModel()), curPreset.has_value() ? static_cast<int>(*curPreset) : -1,
             g_dllHashLo, g_dllHashHi);
    return envPresent;
}

void FSR4AneBackend::Shutdown()
{
    std::scoped_lock lock(g_mutex);
    g_sentinel.reset();
    g_state.SetActiveModel(fsr4_ane::AneModelVariant::Unknown);
    g_state.ResetPsoRegistry();
    g_committedUavBuffers.clear();
    g_scratchBuffer = nullptr;
    g_scratchBufferSize = 0;
    g_scratchBufferNamed = false;
    g_loggedFirstScratchSentinel = false;
    g_loggedUnsupportedLiteModel = false;
    g_lastLoggedPreset = -2;
    g_noopRootSig.Reset();
    g_noopRootSigDevice = nullptr;
    g_noopCsBlob.Reset();
    g_device = nullptr;
    g_queue = nullptr;
    g_upscalerModule = nullptr;
}

fsr4_ane::MlPassRole FSR4AneBackend::ClassifyShaderBytecode(const void* bytecode, size_t sizeBytes)
{
    return fsr4_ane::InspectShaderBytecode(bytecode, sizeBytes).role;
}

bool FSR4AneBackend::TryCreateDummyMlPso(ID3D12Device* device, const D3D12_COMPUTE_PIPELINE_STATE_DESC* pDesc,
                                         REFIID riid, void** ppPipelineState,
                                         PFN_CreateComputePipelineState origCreate, HRESULT& outResult)
{
    if (device == nullptr || pDesc == nullptr || pDesc->CS.pShaderBytecode == nullptr || pDesc->CS.BytecodeLength < 16 ||
        origCreate == nullptr || ppPipelineState == nullptr)
        return false;

    if (Config::Instance()->Fsr4AneMode.value_or_default() == fsr4_ane::AneMode::Off || !CheckLayerEnvPresent())
        return false;

    const auto info = fsr4_ane::InspectShaderBytecode(pDesc->CS.pShaderBytecode, pDesc->CS.BytecodeLength);
    if (info.role == fsr4_ane::MlPassRole::NonMl || info.isLiteModel)
        return false;

    D3D12_COMPUTE_PIPELINE_STATE_DESC noopDesc = *pDesc;
    ID3D12RootSignature* fallbackRootSig = nullptr;
    {
        std::scoped_lock lock(g_mutex);
        SyncActiveModelLocked();
        if (g_state.IsUnsupportedLiteModel())
            return false;
        if (!EnsureNoopComputeShaderLocked(device))
            return false;
        noopDesc.CS.pShaderBytecode = g_noopCsBlob->GetBufferPointer();
        noopDesc.CS.BytecodeLength = g_noopCsBlob->GetBufferSize();
        noopDesc.CachedPSO.pCachedBlob = nullptr;
        noopDesc.CachedPSO.CachedBlobSizeInBytes = 0;
        fallbackRootSig = g_noopRootSig.Get();
        if (noopDesc.pRootSignature == nullptr && fallbackRootSig != nullptr)
            noopDesc.pRootSignature = fallbackRootSig;
    }

    HRESULT hr = origCreate(device, &noopDesc, riid, ppPipelineState);
    if (FAILED(hr) && fallbackRootSig != nullptr && noopDesc.pRootSignature != fallbackRootSig)
    {
        noopDesc.pRootSignature = fallbackRootSig;
        hr = origCreate(device, &noopDesc, riid, ppPipelineState);
    }

    outResult = hr;
    if (SUCCEEDED(hr) && *ppPipelineState != nullptr)
    {
        auto* pso = static_cast<ID3D12PipelineState*>(*ppPipelineState);
        {
            std::scoped_lock lock(g_mutex);
            g_state.RegisterFsr4ShaderPso(reinterpret_cast<uintptr_t>(pso), info);
        }
        LOG_INFO("FSR4-ANE substituted dummy PSO for '{}' (kind={}, pass={}, post={}, role={}) -> pso={:X}",
                 info.matchedName[0] ? info.matchedName : "<legacy-ml>", ShaderKindName(info.kind), info.passIndex,
                 info.isPost, static_cast<uint32_t>(info.role), reinterpret_cast<uintptr_t>(pso));
    }
    else
    {
        LOG_ERROR("FSR4-ANE dummy PSO creation failed for '{}': hr={:X}",
                  info.matchedName[0] ? info.matchedName : "<legacy-ml>", static_cast<UINT>(hr));
    }
    return true;
}

void FSR4AneBackend::OnCreateComputePipelineState(ID3D12PipelineState* pso,
                                                  const D3D12_COMPUTE_PIPELINE_STATE_DESC* desc)
{
    if (pso == nullptr || desc == nullptr || desc->CS.pShaderBytecode == nullptr)
        return;

    const auto info = fsr4_ane::InspectShaderBytecode(desc->CS.pShaderBytecode, desc->CS.BytecodeLength);
    if (!info.isRealFsr4Model && info.role == fsr4_ane::MlPassRole::NonMl)
        return;

    {
        std::scoped_lock lock(g_mutex);
        SyncActiveModelLocked();
        g_state.RegisterFsr4ShaderPso(reinterpret_cast<uintptr_t>(pso), info);
        if (info.isLiteModel && !g_loggedUnsupportedLiteModel)
        {
            g_loggedUnsupportedLiteModel = true;
            LOG_WARN("FSR4-ANE detected 2-scale INT8_Lite shader '{}' (out_off={}); passing through to GPU",
                     info.matchedName, info.scratchOutOffset);
        }
    }

    if (info.isRealFsr4Model)
    {
        LOG_INFO("FSR4-ANE classified shader '{}': kind={}, role={}, stride={}, in_off={}, out_off={}, fmt={} ({}), "
                 "amdExt={}, lite={}, pso={:X}",
                 info.matchedName, ShaderKindName(info.kind), static_cast<uint32_t>(info.role), info.scratchRowStride,
                 info.scratchInOffset, info.scratchOutOffset, info.scratchElemFmt, ScratchFmtName(info.scratchElemFmt),
                 info.usesAmdExt, info.isLiteModel, reinterpret_cast<uintptr_t>(pso));
    }
}

void FSR4AneBackend::OnCreateCommittedResource(ID3D12Resource* resource, const D3D12_RESOURCE_DESC* desc)
{
    if (resource == nullptr || desc == nullptr)
        return;
    if (!t_inContextCreate && !t_ctx.active)
        return;
    if (desc->Dimension != D3D12_RESOURCE_DIMENSION_BUFFER || desc->Width < kMinScratchBufferBytes ||
        (desc->Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) == 0)
        return;

    const D3D12_GPU_VIRTUAL_ADDRESS va = resource->GetGPUVirtualAddress();
    const bool named = IsNamedScratchBuffer(resource);

    std::scoped_lock lock(g_mutex);
    g_committedUavBuffers.push_back(TrackedUavBuffer { resource, desc->Width, va });
    if (named)
        RecordScratchCandidateLocked(resource, desc->Width, true, "CreateCommittedResource");
}

void FSR4AneBackend::OnCreateUnorderedAccessView(ID3D12Resource* resource,
                                                 const D3D12_UNORDERED_ACCESS_VIEW_DESC* desc)
{
    if (resource == nullptr)
        return;
    if (!t_inContextCreate && !t_ctx.active)
        return;
    if (Config::Instance()->Fsr4AneMode.value_or_default() == fsr4_ane::AneMode::Off)
        return;

    if (desc != nullptr)
    {
        if (desc->ViewDimension != D3D12_UAV_DIMENSION_BUFFER)
            return;
        if ((desc->Buffer.Flags & D3D12_BUFFER_UAV_FLAG_RAW) == 0)
            return;
    }

    const D3D12_RESOURCE_DESC rdesc = resource->GetDesc();
    if (rdesc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER || rdesc.Width < kMinScratchBufferBytes ||
        (rdesc.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) == 0)
        return;

    const bool named = IsNamedScratchBuffer(resource);
    if (t_ctx.active)
    {
        const bool betterFrame = (t_ctx.frameScratchBuffer == nullptr) || (named && !t_ctx.frameScratchBufferNamed) ||
                                 (named == t_ctx.frameScratchBufferNamed && rdesc.Width > t_ctx.frameScratchBufferSize);
        if (betterFrame)
        {
            t_ctx.frameScratchBuffer = resource;
            t_ctx.frameScratchBufferSize = rdesc.Width;
            t_ctx.frameScratchBufferNamed = named;
        }
    }

    std::scoped_lock lock(g_mutex);
    RecordScratchCandidateLocked(resource, rdesc.Width, named,
                                 t_ctx.active ? "CreateUAV(Dispatch)" : "CreateUAV(CreateContext)");
}

void FSR4AneBackend::OnSetPipelineState(ID3D12GraphicsCommandList* cmdList, ID3D12PipelineState* pso)
{
    if (t_ctx.active && t_ctx.cmdList == cmdList)
        t_ctx.currentPso = pso;
}

void FSR4AneBackend::OnSetDescriptorHeaps(ID3D12GraphicsCommandList* cmdList, UINT numHeaps,
                                          ID3D12DescriptorHeap* const* heaps)
{
    if (!t_ctx.active || t_ctx.cmdList != cmdList || heaps == nullptr)
        return;

    t_ctx.numDescriptorHeaps = std::min<UINT>(numHeaps, 2u);
    for (UINT i = 0; i < 2u; i++)
        t_ctx.descriptorHeaps[i] = (i < t_ctx.numDescriptorHeaps) ? heaps[i] : nullptr;
}

void FSR4AneBackend::OnSetComputeRootSignature(ID3D12GraphicsCommandList* cmdList, ID3D12RootSignature* rootSig)
{
    if (!t_ctx.active || t_ctx.cmdList != cmdList)
        return;
    if (t_ctx.currentRootSig != rootSig)
    {
        t_ctx.currentRootSig = rootSig;
        t_ctx.computeRootArgs.fill(SavedRootArg {});
    }
}

void FSR4AneBackend::OnSetComputeRootDescriptorTable(ID3D12GraphicsCommandList* cmdList, UINT rootParamIdx,
                                                     D3D12_GPU_DESCRIPTOR_HANDLE baseDesc)
{
    if (!t_ctx.active || t_ctx.cmdList != cmdList || rootParamIdx >= kMaxTrackedRootParams)
        return;
    auto& arg = t_ctx.computeRootArgs[rootParamIdx];
    arg.kind = SavedRootArgKind::Table;
    arg.table = baseDesc;
}

void FSR4AneBackend::OnSetComputeRoot32BitConstants(ID3D12GraphicsCommandList* cmdList, UINT rootParamIdx,
                                                    UINT num32BitValues, const void* pSrcData, UINT destOffset)
{
    if (!t_ctx.active || t_ctx.cmdList != cmdList || rootParamIdx >= kMaxTrackedRootParams || pSrcData == nullptr ||
        num32BitValues == 0 || destOffset >= kMaxTrackedRootConsts)
        return;
    const UINT copyCount = std::min<UINT>(num32BitValues, kMaxTrackedRootConsts - destOffset);
    auto& arg = t_ctx.computeRootArgs[rootParamIdx];
    if (arg.kind != SavedRootArgKind::Constants)
    {
        arg.kind = SavedRootArgKind::Constants;
        arg.constants.fill(0);
        arg.maxConstEnd = 0;
    }
    std::memcpy(arg.constants.data() + destOffset, pSrcData, copyCount * sizeof(uint32_t));
    arg.maxConstEnd = std::max<UINT>(arg.maxConstEnd, destOffset + copyCount);
}

void FSR4AneBackend::OnSetComputeRoot32BitConstant(ID3D12GraphicsCommandList* cmdList, UINT rootParamIdx, UINT srcData,
                                                   UINT destOffset)
{
    OnSetComputeRoot32BitConstants(cmdList, rootParamIdx, 1u, &srcData, destOffset);
}

void FSR4AneBackend::OnSetComputeRootConstantBufferView(ID3D12GraphicsCommandList* cmdList, UINT rootParamIdx,
                                                        D3D12_GPU_VIRTUAL_ADDRESS bufferLocation)
{
    if (!t_ctx.active || t_ctx.cmdList != cmdList || rootParamIdx >= kMaxTrackedRootParams)
        return;
    auto& arg = t_ctx.computeRootArgs[rootParamIdx];
    arg.kind = SavedRootArgKind::Cbv;
    arg.va = bufferLocation;
}

void FSR4AneBackend::OnSetComputeRootShaderResourceView(ID3D12GraphicsCommandList* cmdList, UINT rootParamIdx,
                                                        D3D12_GPU_VIRTUAL_ADDRESS bufferLocation)
{
    if (!t_ctx.active || t_ctx.cmdList != cmdList || rootParamIdx >= kMaxTrackedRootParams)
        return;
    auto& arg = t_ctx.computeRootArgs[rootParamIdx];
    arg.kind = SavedRootArgKind::Srv;
    arg.va = bufferLocation;
}

void FSR4AneBackend::OnSetComputeRootUnorderedAccessView(ID3D12GraphicsCommandList* cmdList, UINT rootParamIdx,
                                                         D3D12_GPU_VIRTUAL_ADDRESS bufferLocation)
{
    if (!t_ctx.active || t_ctx.cmdList != cmdList)
        return;

    if (rootParamIdx < kMaxTrackedRootParams)
    {
        auto& arg = t_ctx.computeRootArgs[rootParamIdx];
        arg.kind = SavedRootArgKind::Uav;
        arg.va = bufferLocation;
    }

    if (bufferLocation == 0)
        return;

    std::scoped_lock lock(g_mutex);
    for (const auto& entry : g_committedUavBuffers)
    {
        if (entry.resource != nullptr && entry.gpuVa != 0 && bufferLocation >= entry.gpuVa &&
            bufferLocation < entry.gpuVa + entry.sizeBytes)
        {
            const bool named = IsNamedScratchBuffer(entry.resource);
            if (t_ctx.frameScratchBuffer == nullptr || (named && !t_ctx.frameScratchBufferNamed))
            {
                t_ctx.frameScratchBuffer = entry.resource;
                t_ctx.frameScratchBufferSize = entry.sizeBytes;
                t_ctx.frameScratchBufferNamed = named;
            }
            RecordScratchCandidateLocked(entry.resource, entry.sizeBytes, named, "SetComputeRootUAV");
            break;
        }
    }
}

void FSR4AneBackend::OnBindRootResource(ID3D12GraphicsCommandList* cmdList, bool isUav, uint32_t slot,
                                        ID3D12Resource* resource)
{
    if (!t_ctx.active || t_ctx.cmdList != cmdList || slot >= 4)
        return;

    if (isUav)
    {
        t_ctx.boundUavs[slot] = resource;
        if (resource != nullptr)
            t_ctx.uavMask |= (1u << slot);
    }
    else
    {
        t_ctx.boundSrvs[slot] = resource;
        if (resource != nullptr)
            t_ctx.srvMask |= (1u << slot);
    }
}

bool FSR4AneBackend::OnDispatch(ID3D12GraphicsCommandList* cmdList, UINT x, UINT y, UINT z)
{
    (void) x;
    (void) y;
    (void) z;

    if (!t_ctx.active || t_ctx.cmdList != cmdList)
        return false;

    std::scoped_lock lock(g_mutex);
    if (!g_state.IsActive() || g_sentinel == nullptr || !g_sentinel->CanDispatch())
        return false;

    const auto action = g_state.OnDispatch(reinterpret_cast<uintptr_t>(t_ctx.currentPso), SnapshotBindings());
    if (action == fsr4_ane::DispatchAction::PassThrough)
        return false;

    if (action == fsr4_ane::DispatchAction::Suppress)
        return true;

    const bool passThroughAfterSentinel = (action == fsr4_ane::DispatchAction::EmitSentinelThenPassThrough);

    // EmitSentinel / EmitSentinelThenPassThrough: substitute 1x canonical sentinel dispatch.
    // C1/C2/L3: Never Close/ExecuteCommandLists/Reset the game's command list and never set
    // kFlagDedicatedCmdBuf; VK_LAYER_AURORA_fsr4_ane performs transparent mid-cmdbuf splitting.
    const auto& frame = g_state.LastFrame();
    auto desc = t_ctx.desc;
    desc.model_hash_lo = static_cast<uint32_t>(g_dllHashLo & 0xFFFFFFFFull);
    desc.model_hash_hi = static_cast<uint32_t>(g_dllHashLo >> 32);
    desc.frame_index = fsr4_ane::NextMonotonicSeq();
    desc.flags &= ~fsr4_ane::kFlagDedicatedCmdBuf;

    std::array<ID3D12Resource*, 4> inResources {};
    std::array<ID3D12Resource*, 4> outResources {};
    FSR4AneSentinel_Dx12::BufferSlice bufSlice {};

    if (g_state.IsScratchPostStemMode())
    {
        ID3D12Resource* scratchBuf = ResolveScratchBufferLocked();
        if (scratchBuf == nullptr)
        {
            LOG_ERROR("FSR4-ANE ScratchBuffer not captured; marking unavailable");
            g_state.OnProbeResult(fsr4_ane::kStatusWordNoLayer, fsr4_ane::kCapNone);
            return false;
        }

        SyncActiveModelLocked();
        const auto& layout = g_state.ScratchLayout();
        const uint32_t outW = (desc.width >= 2u) ? (desc.width & ~1u) : 1920u;
        const uint32_t outH = (desc.height >= 2u) ? (desc.height & ~1u) : 1080u;
        const uint32_t padX = layout.valid ? layout.padX : 1u;
        const uint32_t padY = layout.valid ? layout.padY : 1u;
        const uint32_t elemFmt = layout.valid ? layout.elemFmt : fsr4_ane::kScratchFmtFp8E4m3fn;
        const uint32_t rowStride = (layout.rowStrideBytes != 0u)
                                       ? layout.rowStrideBytes
                                       : fsr4_ane::InferScratchRowStrideForResolution(outW, outH);
        const uint64_t inOff = layout.inOffsetBytes;
        const uint64_t outOff = layout.outOffsetBytes;

        const auto curPreset = State::Instance().currentFsr4Preset;
        const bool hasPreset = curPreset.has_value() && (*curPreset <= fsr4_ane::kPresetMax);
        const uint32_t presetVal = hasPreset ? *curPreset : 0u;
        const int loggedPreset = hasPreset ? static_cast<int>(presetVal) : -1;

        uint16_t wireMode = fsr4_ane::ToWireMode(g_state.RequestedMode());
        if (wireMode == fsr4_ane::kWireModeHybridScale1 && ((outW & 3u) != 0u || (outH & 3u) != 0u))
            wireMode = fsr4_ane::kWireModeHybridTile;

        desc.mode = wireMode;
        desc.flags |= fsr4_ane::kFlagInputIsBuffer | fsr4_ane::kFlagOutputIsBuffer | fsr4_ane::kFlagScratchPostStem;
        desc.width = outW;
        desc.height = outH;
        desc.in_channels = 16u;
        desc.out_channels = 16u;
        desc.in_set = 0u;
        desc.in_binding_base = 0u;
        desc.out_set = 0u;
        desc.out_binding_base = 1u;
        desc.reserved0 = rowStride;
        desc.reserved1 = fsr4_ane::PackScratchReserved1Preset(padX, padY, elemFmt, hasPreset, presetVal);

        const uint64_t bufWidth = scratchBuf->GetDesc().Width;
        const uint64_t tensorBytes =
            static_cast<uint64_t>(outH / 2u + 2u * padY) * static_cast<uint64_t>(rowStride);
        bufSlice.inOffset = inOff;
        bufSlice.inRange = (inOff < bufWidth) ? std::min<uint64_t>(bufWidth - inOff, tensorBytes) : 0ull;
        bufSlice.outOffset = outOff;
        bufSlice.outRange = (outOff < bufWidth) ? std::min<uint64_t>(bufWidth - outOff, tensorBytes) : 0ull;

        inResources[0] = scratchBuf;
        outResources[0] = scratchBuf;

        if (!g_loggedFirstScratchSentinel || g_lastLoggedPreset != loggedPreset)
        {
            g_loggedFirstScratchSentinel = true;
            g_lastLoggedPreset = loggedPreset;
            LOG_INFO("FSR4-ANE ScratchBuffer post-stem sentinel: {}x{} mode={} stride={} inOff={} inRange={} "
                     "outOff={} outRange={} fmt={} ({}) model={} preset={} bufSize={} safetyNet={}",
                     outW, outH, wireMode, rowStride, bufSlice.inOffset, bufSlice.inRange, bufSlice.outOffset,
                     bufSlice.outRange, elemFmt, ScratchFmtName(elemFmt), ModelVariantName(g_state.ActiveModel()),
                     loggedPreset, bufWidth, passThroughAfterSentinel);
        }
    }
    else
    {
        const auto effMode = g_state.EffectiveMode();
        desc.mode = fsr4_ane::ToWireMode(effMode);
        if (effMode == fsr4_ane::AneMode::Hybrid)
        {
            desc.flags |= fsr4_ane::kFlagInputIsBuffer | fsr4_ane::kFlagOutputIsBuffer;
            // Scale 2+3 grid (W/4 x H/4), 32 planar channels
            desc.width = (desc.width >= 4u) ? (desc.width / 4u) : desc.width;
            desc.height = (desc.height >= 4u) ? (desc.height / 4u) : desc.height;
            desc.in_channels = 32u;
            desc.out_channels = 32u;
            desc.in_set = 0u;
            desc.in_binding_base = 0u;
            desc.out_set = 0u;
            desc.out_binding_base = 1u;
        }
        else
        {
            // Pure ANE full U-Net: 7-ch input SRVs (t0..t1), 8-ch output UAVs (u0..u1)
            desc.flags &= ~(fsr4_ane::kFlagInputIsBuffer | fsr4_ane::kFlagOutputIsBuffer);
            desc.width &= ~1u;
            desc.height &= ~1u;
            desc.in_channels = 7u;
            desc.out_channels = 8u;
            desc.in_set = 0u;
            desc.in_binding_base = 0u;
            desc.out_set = 0u;
            desc.out_binding_base = 4u;
        }
        inResources = RestorePtrs(frame.capturedInputs.srvs);
        outResources = RestorePtrs(frame.capturedOutputs.uavs);
    }

    fsr4_ane::FinalizeSentinelHeader(desc);

    // Temporarily disarm guard so the sentinel's own Dispatch(1, 1, 1) and FFX state restore
    // pass directly to D3D12 without recursion.
    t_ctx.active = false;
    const bool ok = g_sentinel->Dispatch(cmdList, desc, inResources, outResources, bufSlice);
    RestoreFfxComputeStateAfterSentinel(cmdList, passThroughAfterSentinel);
    t_ctx.active = true;

    if (!ok)
    {
        LOG_ERROR("FSR4-ANE sentinel dispatch failed; marking unavailable");
        g_state.OnProbeResult(fsr4_ane::kStatusWordNoLayer, fsr4_ane::kCapNone);
        return false;
    }

    // If triggered on the postpass safety net, return false so postpass still executes on GPU!
    return !passThroughAfterSentinel;
}

FSR4AneBackend::ScopedIgnoreQueueCapture::ScopedIgnoreQueueCapture() { t_ignoreQueueCaptureDepth++; }

FSR4AneBackend::ScopedIgnoreQueueCapture::~ScopedIgnoreQueueCapture()
{
    if (t_ignoreQueueCaptureDepth > 0)
        t_ignoreQueueCaptureDepth--;
}

void FSR4AneBackend::SetCommandQueue(ID3D12CommandQueue* queue)
{
    if (queue == nullptr)
        return;
    if (t_ignoreQueueCaptureDepth > 0 || IsInternalFgQueue(queue))
    {
        LOG_DEBUG("FSR4-ANE ignoring non-game/FG command queue {:X}", reinterpret_cast<uintptr_t>(queue));
        return;
    }
    std::scoped_lock lock(g_mutex);
    g_queue = queue;
}

FSR4AneBackend::ScopedFfxDispatchGuard::ScopedFfxDispatchGuard(ID3D12GraphicsCommandList* cmdList,
                                                               const fsr4_ane::FSR4AneDispatchDesc& frameDesc,
                                                               uint32_t featureHandleId)
{
    std::scoped_lock lock(g_mutex);
    if (Config::Instance()->Fsr4AneMode.value_or_default() == fsr4_ane::AneMode::Off)
        return;

    if (g_state.NeedsProbe() && g_sentinel != nullptr && g_sentinel->CanDispatch())
    {
        // H1/H2/M3: Emit a single probe with a strictly monotonic sequence number and wait for
        // synchronized fence readback before suppressing ML passes.
        if (!g_sentinel->HasPendingReadback())
        {
            const uint32_t probeSeq = fsr4_ane::NextMonotonicSeq();
            g_sentinel->DispatchProbe(cmdList, frameDesc.width, frameDesc.height, probeSeq);
        }
        return;
    }

    if (!g_state.IsActive())
        return;

    const uint32_t expectedPasses = g_state.CountInterceptedPsoSlots();
    if (expectedPasses == 0)
        return;

    g_state.BeginFrame(expectedPasses);
    t_ctx = ActiveDispatchContext {};
    t_ctx.active = true;
    t_ctx.cmdList = cmdList;
    t_ctx.desc = frameDesc;
    t_ctx.featureHandleId = featureHandleId;
    _active = true;
}

FSR4AneBackend::ScopedFfxDispatchGuard::~ScopedFfxDispatchGuard()
{
    if (_active)
    {
        t_ctx.active = false;
        t_ctx.cmdList = nullptr;
    }
}

bool FSR4AneBackend::CheckHealthAndFallback(uint32_t featureHandleId)
{
    std::scoped_lock lock(g_mutex);
    if (Config::Instance()->Fsr4AneMode.value_or_default() == fsr4_ane::AneMode::Off)
        return false;

    if (g_sentinel != nullptr)
    {
        ID3D12CommandQueue* queue = (g_queue != nullptr) ? g_queue : State::Instance().currentCommandQueue;
        FSR4AneSentinel_Dx12::StatusReadback status {};
        if (g_sentinel->PollStatusReadback(queue, status))
        {
            if (g_state.NeedsProbe() && status.word != fsr4_ane::kStatusWordUnknown)
            {
                g_state.OnProbeResult(status.word, status.caps);
                LOG_INFO("FSR4-ANE probe status=0x{:08X} caps=0x{:08X} frame={} -> {}", status.word, status.caps,
                         status.frameIndex, StatusName(g_state.Status()));
            }
            else if (g_state.IsActive() && status.word != fsr4_ane::kStatusWordUnknown)
            {
                g_state.OnRuntimeStatusWord(status.word);
            }
        }
    }

    const auto st = g_state.Status();
    if (st != fsr4_ane::AneStatus::Unavailable && st != fsr4_ane::AneStatus::Quarantined)
        return false;

    if (!Config::Instance()->Fsr4AneFallbackToFsr31.value_or_default())
        return false;

    // Select FSR 3.1.x from OptiScaler's queried DX12 version list and trigger clean backend swap.
    const auto& names = State::Instance().ffxUpscalerVersionsDx12.names;
    std::vector<std::string> copyNames;
    copyNames.reserve(names.size());
    for (const char* nm : names)
        copyNames.emplace_back(nm != nullptr ? nm : "");

    if (auto fsr31Idx = fsr4_ane::FSR4AneStateMachine::SelectFsr31FallbackIndex(copyNames))
    {
        LOG_WARN("FSR4-ANE {} — switching cleanly to FSR 3.1 fallback (index={}, name={})", StatusName(st), *fsr31Idx,
                 copyNames[*fsr31Idx]);
        Config::Instance()->FfxUpscalerIndex.set_volatile_value(*fsr31Idx);
        State::Instance().changeBackend[featureHandleId] = true;
        g_state.MarkFallbackApplied();
        return true;
    }

    LOG_WARN("FSR4-ANE {} — no FSR 3.1 fallback version found in FFX list", StatusName(st));
    return false;
}

fsr4_ane::AneStatus FSR4AneBackend::Status()
{
    std::scoped_lock lock(g_mutex);
    return g_state.Status();
}

fsr4_ane::AneMode FSR4AneBackend::EffectiveMode()
{
    std::scoped_lock lock(g_mutex);
    return g_state.EffectiveMode();
}

const char* FSR4AneBackend::StatusName(fsr4_ane::AneStatus status)
{
    switch (status)
    {
    case fsr4_ane::AneStatus::Uninitialized:
        return "Off";
    case fsr4_ane::AneStatus::Probing:
        return "Probing";
    case fsr4_ane::AneStatus::Active:
        return "Active";
    case fsr4_ane::AneStatus::Unavailable:
        return "Unavailable";
    case fsr4_ane::AneStatus::Quarantined:
        return "Quarantined";
    case fsr4_ane::AneStatus::FallbackFsr31:
        return "Fallback (FSR 3.1)";
    default:
        return "Unknown";
    }
}

const char* FSR4AneBackend::ModeName(fsr4_ane::AneMode mode)
{
    switch (mode)
    {
    case fsr4_ane::AneMode::Off:
        return "Off";
    case fsr4_ane::AneMode::Auto:
        return "Auto";
    case fsr4_ane::AneMode::PureANE:
        return "Pure ANE";
    case fsr4_ane::AneMode::Hybrid:
        return "Hybrid";
    default:
        return "Unknown";
    }
}
