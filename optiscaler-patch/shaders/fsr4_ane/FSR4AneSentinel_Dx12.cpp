// SPDX-License-Identifier: MIT
#include "pch.h"
#include "FSR4AneSentinel_Dx12.h"
#include "FSR4AneSentinel_Common.h"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <limits>
#include <string>

using Microsoft::WRL::ComPtr;

// Exact vkd3d-proton COM IIDs and vtable layouts verified from vkd3d_device_vkd3d_ext.idl
// and libs/vkd3d/device_vkd3d_ext.c.
namespace fsr4_ane
{
inline constexpr GUID kIID_ID3D12DeviceExt = {
    0x11ea7a1au, 0x0f6au, 0x49bfu, { 0xb6u, 0x12u, 0x3eu, 0x30u, 0xf8u, 0xe2u, 0x01u, 0xddu }
};

inline constexpr GUID kIID_ID3D12DXVKInteropDevice = {
    0x39da4e09u, 0xbd1cu, 0x4198u, { 0x9fu, 0xaeu, 0x86u, 0xbbu, 0xe3u, 0xbeu, 0x41u, 0xfdu }
};

inline constexpr GUID kIID_ID3D12DXVKInteropDevice1 = {
    0x902d8115u, 0x59ebu, 0x4406u, { 0x95u, 0x18u, 0xfeu, 0x00u, 0xf9u, 0x91u, 0xeeu, 0x65u }
};

struct ID3D12DXVKInteropDevice : public IUnknown
{
    virtual HRESULT STDMETHODCALLTYPE GetDXGIAdapter(REFIID iid, void** object) = 0;
    virtual HRESULT STDMETHODCALLTYPE GetInstanceExtensions(UINT* extension_count, const char** extensions) = 0;
    virtual HRESULT STDMETHODCALLTYPE GetDeviceExtensions(UINT* extension_count, const char** extensions) = 0;
    virtual HRESULT STDMETHODCALLTYPE GetDeviceFeatures(const void** features) = 0;
    virtual HRESULT STDMETHODCALLTYPE GetVulkanHandles(void** vk_instance, void** vk_physical_device,
                                                       void** vk_device) = 0;
    virtual HRESULT STDMETHODCALLTYPE GetVulkanQueueInfo(ID3D12CommandQueue* queue, void** vk_queue,
                                                         UINT32* vk_queue_family) = 0;
    virtual void STDMETHODCALLTYPE GetVulkanImageLayout(ID3D12Resource* resource, D3D12_RESOURCE_STATES state,
                                                        UINT32* vk_layout) = 0;
    virtual HRESULT STDMETHODCALLTYPE GetVulkanResourceInfo(ID3D12Resource* resource, UINT64* vk_handle,
                                                            UINT64* buffer_offset) = 0;
    virtual HRESULT STDMETHODCALLTYPE LockCommandQueue(ID3D12CommandQueue* queue) = 0;
    virtual HRESULT STDMETHODCALLTYPE UnlockCommandQueue(ID3D12CommandQueue* queue) = 0;
};

struct ID3D12DXVKInteropDevice1 : public ID3D12DXVKInteropDevice
{
    virtual HRESULT STDMETHODCALLTYPE GetVulkanResourceInfo1(ID3D12Resource* resource, UINT64* vk_handle,
                                                             UINT64* buffer_offset, UINT32* format) = 0;
    virtual HRESULT STDMETHODCALLTYPE CreateInteropCommandQueue(const D3D12_COMMAND_QUEUE_DESC* pDesc,
                                                                UINT32 vk_queue_family_index,
                                                                ID3D12CommandQueue** ppQueue) = 0;
    virtual HRESULT STDMETHODCALLTYPE CreateInteropCommandAllocator(D3D12_COMMAND_LIST_TYPE type,
                                                                    UINT32 vk_queue_family_index,
                                                                    ID3D12CommandAllocator** ppAllocator) = 0;
    virtual HRESULT STDMETHODCALLTYPE BeginVkCommandBufferInterop(ID3D12CommandList* pCmdList,
                                                                  void** pCommandBuffer) = 0;
    virtual HRESULT STDMETHODCALLTYPE EndVkCommandBufferInterop(ID3D12CommandList* pCmdList) = 0;
};
} // namespace fsr4_ane

namespace
{
constexpr UINT kStatusBufferBytes = 16;
// 16 DWORDs (64B Fsr4AneSentinelHeader) + 24 DWORDs (96B Fsr4AneVkHandlesExt) = 40 DWORDs (160B)
constexpr UINT kSentinelRootConstantCount = sizeof(fsr4_ane::Fsr4AneSentinelPayload) / sizeof(uint32_t);
static_assert(kSentinelRootConstantCount == 40u, "Expected 40x 32-bit sentinel root constants");

// Emit a PIX/D3D12 UTF-8 debug marker so vkd3d-proton translates it to vkCmdBeginDebugUtilsLabelEXT.
void BeginAsciiMarker(ID3D12GraphicsCommandList* cmdList, const char* label)
{
    if (cmdList != nullptr && label != nullptr)
        cmdList->BeginEvent(1u, label, static_cast<UINT>(std::strlen(label) + 1));
}

void EndAsciiMarker(ID3D12GraphicsCommandList* cmdList)
{
    if (cmdList != nullptr)
        cmdList->EndEvent();
}

bool IsBufferResource(ID3D12Resource* res)
{
    if (res == nullptr)
        return false;
    return res->GetDesc().Dimension == D3D12_RESOURCE_DIMENSION_BUFFER;
}

// M4: Return the HMODULE owning a COM object's vtable pointer without altering refcounts.
HMODULE GetObjectVtableModule(const void* comObj)
{
    if (comObj == nullptr)
        return nullptr;
    const void* vtable = *reinterpret_cast<const void* const*>(comObj);
    if (vtable == nullptr)
        return nullptr;
    HMODULE mod = nullptr;
    if (!GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                            reinterpret_cast<LPCSTR>(vtable), &mod))
        return nullptr;
    return mod;
}

bool IsLikelyVkd3dModule(HMODULE mod)
{
    if (mod == nullptr)
        return false;
    char path[MAX_PATH] = {};
    const DWORD len = GetModuleFileNameA(mod, path, MAX_PATH);
    if (len == 0 || len >= MAX_PATH)
        return false;
    std::string lower(path, len);
    std::transform(lower.begin(), lower.end(), lower.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    const size_t slash = lower.find_last_of("\\/");
    const std::string base = (slash != std::string::npos) ? lower.substr(slash + 1) : lower;
    return base == "d3d12core.dll" || base == "d3d12.dll" || base.find("vkd3d") != std::string::npos;
}

// M2: Map DXGI typeless/typed formats to typed float VkFormat values matching Vulkan core enums.
uint32_t MapDxgiFormatToTypedFloatVkFormat(DXGI_FORMAT dxgiFmt, uint32_t vkd3dVkFmt)
{
    switch (dxgiFmt)
    {
    case DXGI_FORMAT_R16G16B16A16_TYPELESS:
    case DXGI_FORMAT_R16G16B16A16_FLOAT:
        return 97u; // VK_FORMAT_R16G16B16A16_SFLOAT
    case DXGI_FORMAT_R32G32B32A32_TYPELESS:
    case DXGI_FORMAT_R32G32B32A32_FLOAT:
        return 109u; // VK_FORMAT_R32G32B32A32_SFLOAT
    case DXGI_FORMAT_R32G32_TYPELESS:
    case DXGI_FORMAT_R32G32_FLOAT:
        return 103u; // VK_FORMAT_R32G32_SFLOAT
    case DXGI_FORMAT_R32_TYPELESS:
    case DXGI_FORMAT_R32_FLOAT:
        return 100u; // VK_FORMAT_R32_SFLOAT
    case DXGI_FORMAT_R16G16_TYPELESS:
    case DXGI_FORMAT_R16G16_FLOAT:
        return 83u; // VK_FORMAT_R16G16_SFLOAT
    case DXGI_FORMAT_R16_TYPELESS:
    case DXGI_FORMAT_R16_FLOAT:
        return 76u; // VK_FORMAT_R16_SFLOAT
    case DXGI_FORMAT_R11G11B10_FLOAT:
        return 122u; // VK_FORMAT_B10G11R11_UFLOAT_PACK32
    case DXGI_FORMAT_R10G10B10A2_TYPELESS:
    case DXGI_FORMAT_R10G10B10A2_UNORM:
        return 64u; // VK_FORMAT_A2B10G10R10_UNORM_PACK32
    case DXGI_FORMAT_R8G8B8A8_TYPELESS:
    case DXGI_FORMAT_R8G8B8A8_UNORM:
        return 37u; // VK_FORMAT_R8G8B8A8_UNORM
    case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB:
        return 43u; // VK_FORMAT_R8G8B8A8_SRGB
    default:
        return (vkd3dVkFmt <= 0xFFFFu) ? vkd3dVkFmt : 0u;
    }
}

template <typename T>
struct ScopedTransientCom
{
    T* ptr = nullptr;
    ~ScopedTransientCom()
    {
        if (ptr != nullptr)
            ptr->Release();
    }
    ScopedTransientCom() = default;
    ScopedTransientCom(const ScopedTransientCom&) = delete;
    ScopedTransientCom& operator=(const ScopedTransientCom&) = delete;
};

constexpr UINT32 kVkImageLayoutShaderReadOnlyOptimal = 5u;
} // namespace

bool FSR4AneSentinel_Dx12::SetupSentinelRootSignature(ID3D12Device* InDevice)
{
    // Descriptor table ranges: t0..t3 (4 SRVs) + u0..u3 (4 UAVs)
    CD3DX12_DESCRIPTOR_RANGE1 ranges[2] {};
    ranges[0].Init(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 4, 0, 0, D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE);
    ranges[1].Init(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 4, 0, 0, D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE);

    CD3DX12_ROOT_PARAMETER1 rootParams[5] {};
    // Param 0: 40x 32-bit Root Constants (b0) -> 64B Fsr4AneSentinelHeader + 96B Fsr4AneVkHandlesExt ('HNDL')
    rootParams[0].InitAsConstants(kSentinelRootConstantCount, 0, 0, D3D12_SHADER_VISIBILITY_ALL);
    // Param 1: Descriptor table for t0..t3 + u0..u3 (texture mode)
    rootParams[1].InitAsDescriptorTable(2, ranges, D3D12_SHADER_VISIBILITY_ALL);
    // Param 2: Root UAV u4 (StatusBuf) -> vkd3d-proton push descriptor / BDA
    rootParams[2].InitAsUnorderedAccessView(4, 0, D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
                                            D3D12_SHADER_VISIBILITY_ALL);
    // Param 3: Root SRV t4 (HybridInBuf) -> vkd3d-proton push descriptor
    rootParams[3].InitAsShaderResourceView(4, 0, D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
                                           D3D12_SHADER_VISIBILITY_ALL);
    // Param 4: Root UAV u5 (HybridOutBuf) -> vkd3d-proton push descriptor
    rootParams[4].InitAsUnorderedAccessView(5, 0, D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
                                            D3D12_SHADER_VISIBILITY_ALL);

    CD3DX12_VERSIONED_ROOT_SIGNATURE_DESC rootSigDesc {};
    rootSigDesc.Init_1_1(_countof(rootParams), rootParams, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE);

    ComPtr<ID3DBlob> sigBlob;
    ComPtr<ID3DBlob> errBlob;
    HRESULT hr = D3D12SerializeVersionedRootSignature(&rootSigDesc, &sigBlob, &errBlob);
    if (FAILED(hr))
    {
        LOG_ERROR("[{}] D3D12SerializeVersionedRootSignature failed: {:X}", _name, (UINT) hr);
        return false;
    }

    hr = InDevice->CreateRootSignature(0, sigBlob->GetBufferPointer(), sigBlob->GetBufferSize(),
                                       IID_PPV_ARGS(&_rootSignature));
    if (FAILED(hr) || _rootSignature == nullptr)
    {
        LOG_ERROR("[{}] CreateRootSignature failed: {:X}", _name, (UINT) hr);
        return false;
    }
    return true;
}

bool FSR4AneSentinel_Dx12::CreateInternalBuffers(ID3D12Device* InDevice)
{
    // 1. 16-byte GPU status buffer (DEFAULT heap, ALLOW_UNORDERED_ACCESS)
    {
        auto heapProps = CD3DX12_HEAP_PROPERTIES(D3D12_HEAP_TYPE_DEFAULT);
        auto bufDesc = CD3DX12_RESOURCE_DESC::Buffer(kStatusBufferBytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        HRESULT hr = InDevice->CreateCommittedResource(&heapProps, D3D12_HEAP_FLAG_NONE, &bufDesc,
                                                       D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr,
                                                       IID_PPV_ARGS(&_statusBuffer));
        if (FAILED(hr) || _statusBuffer == nullptr)
        {
            LOG_ERROR("[{}] Failed to create status UAV buffer: {:X}", _name, (UINT) hr);
            return false;
        }
        _statusBuffer->SetName(L"FSR4AneSentinel_StatusBuf");
        _statusState = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    }

    // 2. 16-byte CPU readback buffer for non-blocking health/probe inspection
    {
        auto heapProps = CD3DX12_HEAP_PROPERTIES(D3D12_HEAP_TYPE_READBACK);
        auto bufDesc = CD3DX12_RESOURCE_DESC::Buffer(kStatusBufferBytes);
        HRESULT hr = InDevice->CreateCommittedResource(&heapProps, D3D12_HEAP_FLAG_NONE, &bufDesc,
                                                       D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                                       IID_PPV_ARGS(&_statusReadback));
        if (FAILED(hr) || _statusReadback == nullptr)
        {
            LOG_ERROR("[{}] Failed to create status readback buffer: {:X}", _name, (UINT) hr);
            return false;
        }
        _statusReadback->SetName(L"FSR4AneSentinel_StatusReadback");
    }

    // 3. 16-byte dummy buffer for unused root SRV t4 / root UAV u5 bindings
    {
        auto heapProps = CD3DX12_HEAP_PROPERTIES(D3D12_HEAP_TYPE_DEFAULT);
        auto bufDesc = CD3DX12_RESOURCE_DESC::Buffer(kStatusBufferBytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        HRESULT hr = InDevice->CreateCommittedResource(&heapProps, D3D12_HEAP_FLAG_NONE, &bufDesc,
                                                       D3D12_RESOURCE_STATE_COMMON, nullptr,
                                                       IID_PPV_ARGS(&_dummyBuf));
        if (FAILED(hr) || _dummyBuf == nullptr)
        {
            LOG_ERROR("[{}] Failed to create dummy root buffer: {:X}", _name, (UINT) hr);
            return false;
        }
        _dummyBuf->SetName(L"FSR4AneSentinel_DummyBuf");
    }

    // 4. 1x1 RGBA16F dummy texture for unused t0..t3 / u0..u3 binding slots
    {
        auto heapProps = CD3DX12_HEAP_PROPERTIES(D3D12_HEAP_TYPE_DEFAULT);
        auto texDesc = CD3DX12_RESOURCE_DESC::Tex2D(DXGI_FORMAT_R16G16B16A16_FLOAT, 1, 1, 1, 1, 1, 0,
                                                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        HRESULT hr = InDevice->CreateCommittedResource(&heapProps, D3D12_HEAP_FLAG_NONE, &texDesc,
                                                       D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr,
                                                       IID_PPV_ARGS(&_dummyTex));
        if (FAILED(hr) || _dummyTex == nullptr)
        {
            LOG_ERROR("[{}] Failed to create 1x1 dummy texture: {:X}", _name, (UINT) hr);
            return false;
        }
        _dummyTex->SetName(L"FSR4AneSentinel_DummyTex");
        _dummyState = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    }

    // 5. Internal ID3D12Fence + event handle for synchronized status readback (H2)
    {
        HRESULT hr = InDevice->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&_readbackFence));
        if (FAILED(hr) || _readbackFence == nullptr)
        {
            LOG_ERROR("[{}] Failed to create status readback fence: {:X}", _name, (UINT) hr);
            return false;
        }
        _readbackFence->SetName(L"FSR4AneSentinel_ReadbackFence");
        _readbackEvent = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    }

    return true;
}

void FSR4AneSentinel_Dx12::ProbeVkd3dInteropModule(ID3D12Device* InDevice)
{
    _vkd3dModule = nullptr;
    _cachedInterop = nullptr;
    _cachedInterop1 = nullptr;
    _hasVkInterop = false;
    _hasVkInterop1 = false;
    _verifiedVtableCount = 0;

    if (InDevice == nullptr)
        return;

    // M4 & L2: Verify genuine vkd3d-proton device via ID3D12DeviceExt + ID3D12DXVKInteropDevice*,
    // check vtable module ownership, cache non-owning interface pointer (embedded inside vkd3d's
    // d3d12_device struct), and Release() immediately (zero persistent refcount pinning ID3D12Device).
    ScopedTransientCom<IUnknown> devExt {};
    if (FAILED(InDevice->QueryInterface(fsr4_ane::kIID_ID3D12DeviceExt, reinterpret_cast<void**>(&devExt.ptr))) ||
        devExt.ptr == nullptr)
    {
        LOG_INFO("[{}] ID3D12DeviceExt unavailable; HNDL direct handles disabled", _name);
        return;
    }
    HMODULE extMod = GetObjectVtableModule(devExt.ptr);
    if (!IsLikelyVkd3dModule(extMod))
    {
        LOG_WARN("[{}] ID3D12DeviceExt vtable not in d3d12/vkd3d module; disabling HNDL for wrapper safety", _name);
        return;
    }

    ScopedTransientCom<fsr4_ane::ID3D12DXVKInteropDevice1> interop1 {};
    if (SUCCEEDED(InDevice->QueryInterface(fsr4_ane::kIID_ID3D12DXVKInteropDevice1,
                                           reinterpret_cast<void**>(&interop1.ptr))) &&
        interop1.ptr != nullptr)
    {
        HMODULE interopMod = GetObjectVtableModule(interop1.ptr);
        if (interopMod == extMod)
        {
            _vkd3dModule = interopMod;
            _cachedInterop1 = interop1.ptr;
            _cachedInterop = interop1.ptr;
            _hasVkInterop1 = true;
            _hasVkInterop = true;
            LOG_INFO("[{}] Verified vkd3d-proton ID3D12DXVKInteropDevice1 (HNDL cached, zero persistent ref)", _name);
            return;
        }
    }

    ScopedTransientCom<fsr4_ane::ID3D12DXVKInteropDevice> interop0 {};
    if (SUCCEEDED(InDevice->QueryInterface(fsr4_ane::kIID_ID3D12DXVKInteropDevice,
                                           reinterpret_cast<void**>(&interop0.ptr))) &&
        interop0.ptr != nullptr)
    {
        HMODULE interopMod = GetObjectVtableModule(interop0.ptr);
        if (interopMod == extMod)
        {
            _vkd3dModule = interopMod;
            _cachedInterop = interop0.ptr;
            _hasVkInterop = true;
            LOG_INFO("[{}] Verified vkd3d-proton ID3D12DXVKInteropDevice (HNDL cached, zero persistent ref)", _name);
            return;
        }
    }

    LOG_INFO("[{}] ID3D12DXVKInteropDevice unavailable or mismatched module; HNDL disabled", _name);
}

bool FSR4AneSentinel_Dx12::IsVerifiedVkd3dResource(ID3D12Resource* res) const
{
    if (res == nullptr || _vkd3dModule == nullptr)
        return false;
    const void* vtable = *reinterpret_cast<const void* const*>(res);
    if (vtable == nullptr)
        return false;
    for (size_t i = 0; i < _verifiedVtableCount; ++i)
    {
        if (_verifiedVtables[i] == vtable)
            return true;
    }
    if (GetObjectVtableModule(res) != _vkd3dModule)
        return false;
    if (_verifiedVtableCount < _verifiedVtables.size())
        _verifiedVtables[_verifiedVtableCount++] = vtable;
    return true;
}

FSR4AneSentinel_Dx12::FSR4AneSentinel_Dx12(std::string InName, ID3D12Device* InDevice)
    : Shader_Dx12(std::move(InName), InDevice)
{
    if (InDevice == nullptr)
    {
        LOG_ERROR("InDevice is nullptr!");
        return;
    }

    if (!SetupSentinelRootSignature(InDevice))
    {
        LOG_ERROR("[{}] Failed to create sentinel root signature", _name);
        return;
    }

    if (!CreateComputePipeline(InDevice, &_pipelineState, nullptr, 0, fsr4AneSentinelShader.c_str()))
    {
        LOG_ERROR("[{}] Failed to create sentinel compute PSO", _name);
        return;
    }

    if (!CreateInternalBuffers(InDevice))
        return;

    // 4 SRVs (t0..t3) + 4 UAVs (u0..u3); b0 uses 40x32-bit root constants, u4/t4/u5 use root descriptors
    ScopedSkipHeapCapture skipHeapCapture {};
    bool heapsOk = true;
    for (size_t i = 0; i < FSR4_ANE_NUM_HEAPS; i++)
    {
        if (!_frameHeaps[i].Initialize(InDevice, 4, 4, 0, 0))
        {
            heapsOk = false;
            break;
        }
    }

    ProbeVkd3dInteropModule(InDevice);
    _init = heapsOk;
}

FSR4AneSentinel_Dx12::~FSR4AneSentinel_Dx12()
{
    _cachedInterop = nullptr;
    _cachedInterop1 = nullptr;
    _verifiedVtableCount = 0;

    if (State::Instance().isShuttingDown)
        return;

    if (_readbackEvent != nullptr)
    {
        CloseHandle(_readbackEvent);
        _readbackEvent = nullptr;
    }
    DeferredRelease::Release(_readbackFence);

    for (int i = 0; i < FSR4_ANE_NUM_HEAPS; i++)
        _frameHeaps[i].ReleaseHeaps();

    DeferredRelease::Release(_statusBuffer);
    DeferredRelease::Release(_statusReadback);
    DeferredRelease::Release(_dummyBuf);
    DeferredRelease::Release(_dummyTex);
}

bool FSR4AneSentinel_Dx12::Dispatch(ID3D12GraphicsCommandList* InCmdList,
                                    const fsr4_ane::Fsr4AneSentinelHeader& InDesc,
                                    const std::array<ID3D12Resource*, 4>& InInputs,
                                    const std::array<ID3D12Resource*, 4>& InOutputs,
                                    const BufferSlice& InBufferSlice)
{
    if (!CanDispatch() || InCmdList == nullptr)
        return false;

    _counter = (_counter + 1) % FSR4_ANE_NUM_HEAPS;
    FrameDescriptorHeap& heap = _frameHeaps[_counter];

    // Canonicalize and finalize 64-byte sentinel header with a strictly monotonic sequence number
    // so a stale readback buffer can never collide with an earlier probe or dispatch sequence.
    fsr4_ane::Fsr4AneSentinelHeader hdr = InDesc;
    if (hdr.frame_index == 0u || hdr.frame_index == _lastDispatchedSeq ||
        (_lastDispatchedSeq != 0u && hdr.frame_index < _lastDispatchedSeq &&
         (_lastDispatchedSeq - hdr.frame_index) < 0x80000000u))
    {
        hdr.frame_index = fsr4_ane::NextMonotonicSeq();
    }
    _lastDispatchedSeq = hdr.frame_index;
    fsr4_ane::FinalizeSentinelHeader(hdr);
    if (!fsr4_ane::ValidateSentinelHeader(hdr))
    {
        LOG_ERROR("[{}] Refusing to emit invalid Fsr4AneSentinelHeader", _name);
        return false;
    }

    const bool inIsBuf = (hdr.flags & fsr4_ane::kFlagInputIsBuffer) != 0u;
    const bool outIsBuf = (hdr.flags & fsr4_ane::kFlagOutputIsBuffer) != 0u;
    const bool isScratchPostStem = (hdr.flags & fsr4_ane::kFlagScratchPostStem) != 0u;

    // Populate t0..t3 texture SRVs (use dummy texture for unused or buffer-mode slots)
    for (UINT i = 0; i < 4; i++)
    {
        ID3D12Resource* res = (!inIsBuf && InInputs[i] != nullptr && !IsBufferResource(InInputs[i]))
                                  ? InInputs[i]
                                  : _dummyTex;
        CreateShaderResourceView(_device, res, heap.GetSrvCPU(i));
    }

    // Populate u0..u3 texture UAVs (use dummy texture for unused or buffer-mode slots)
    for (UINT i = 0; i < 4; i++)
    {
        ID3D12Resource* res = (!outIsBuf && InOutputs[i] != nullptr && !IsBufferResource(InOutputs[i]))
                                  ? InOutputs[i]
                                  : _dummyTex;
        CreateUnorderedAccessView(_device, res, heap.GetUavCPU(i), 0);
    }

    uint64_t resolvedInOff = 0ull;
    uint64_t resolvedInRange = 0ull;
    D3D12_GPU_VIRTUAL_ADDRESS hybridInVa = _dummyBuf->GetGPUVirtualAddress();
    if (inIsBuf && IsBufferResource(InInputs[0]))
    {
        const uint64_t bufW = InInputs[0]->GetDesc().Width;
        resolvedInOff = (InBufferSlice.inOffset < bufW) ? InBufferSlice.inOffset : 0ull;
        const uint64_t avail = bufW - resolvedInOff;
        resolvedInRange =
            (InBufferSlice.inRange != 0ull && InBufferSlice.inRange <= avail) ? InBufferSlice.inRange : avail;
        hybridInVa = InInputs[0]->GetGPUVirtualAddress() + resolvedInOff;
    }

    uint64_t resolvedOutOff = 0ull;
    uint64_t resolvedOutRange = 0ull;
    D3D12_GPU_VIRTUAL_ADDRESS hybridOutVa = _dummyBuf->GetGPUVirtualAddress();
    if (outIsBuf && IsBufferResource(InOutputs[0]))
    {
        const uint64_t bufW = InOutputs[0]->GetDesc().Width;
        resolvedOutOff = (InBufferSlice.outOffset < bufW) ? InBufferSlice.outOffset : 0ull;
        const uint64_t avail = bufW - resolvedOutOff;
        resolvedOutRange =
            (InBufferSlice.outRange != 0ull && InBufferSlice.outRange <= avail) ? InBufferSlice.outRange : avail;
        hybridOutVa = InOutputs[0]->GetGPUVirtualAddress() + resolvedOutOff;
    }

    // Ensure status buffer is writable and prior pre-pass UAV writes (including ScratchBuffer)
    // are visible before handoff to ANE/hybrid. In ScratchBuffer post-stem mode, a single
    // targeted UAV barrier on ScratchBuffer suffices (avoid redundant global UAV(nullptr) flush).
    SetBufferState(InCmdList, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, _statusBuffer, &_statusState);
    if (isScratchPostStem && IsBufferResource(InInputs[0]))
    {
        D3D12_RESOURCE_BARRIER preBarrier = CD3DX12_RESOURCE_BARRIER::UAV(InInputs[0]);
        InCmdList->ResourceBarrier(1, &preBarrier);
    }
    else
    {
        D3D12_RESOURCE_BARRIER preBarrier = CD3DX12_RESOURCE_BARRIER::UAV(nullptr);
        InCmdList->ResourceBarrier(1, &preBarrier);
    }

    const bool isProbe = (hdr.flags & fsr4_ane::kFlagProbeOnly) != 0u;
    BeginAsciiMarker(InCmdList, isProbe ? fsr4_ane::kProbeDebugMarker : fsr4_ane::kSentinelDebugMarker);

    ID3D12DescriptorHeap* heaps[] = { heap.GetHeapCSU() };
    InCmdList->SetDescriptorHeaps(_countof(heaps), heaps);
    InCmdList->SetComputeRootSignature(_rootSignature);
    InCmdList->SetPipelineState(_pipelineState);

    // Assemble 160-byte payload: 64-byte Fsr4AneSentinelHeader + 96-byte Fsr4AneVkHandlesExt ('HNDL')
    fsr4_ane::Fsr4AneSentinelPayload payload {};
    payload.header = hdr;

    // L2 & M4: Use cached non-owning vkd3d-proton interop interface + cached resource vtable check
    // (zero per-frame QueryInterface/Release or GetModuleHandleExA overhead).
    if (_hasVkInterop && _cachedInterop != nullptr && _vkd3dModule != nullptr)
    {
        fsr4_ane::ID3D12DXVKInteropDevice1* interop1Ptr = _hasVkInterop1 ? _cachedInterop1 : nullptr;
        fsr4_ane::ID3D12DXVKInteropDevice* interopBase = _cachedInterop;

        auto queryHandle = [&](ID3D12Resource* res, uint64_t& outHandle, uint64_t& outOffset,
                               uint32_t& outFormat) -> bool {
            outHandle = 0;
            outOffset = 0;
            outFormat = 0;
            if (!IsVerifiedVkd3dResource(res))
                return false;
            UINT64 h = 0;
            UINT64 off = 0;
            UINT32 fmt = 0;
            if (interop1Ptr != nullptr)
            {
                if (SUCCEEDED(interop1Ptr->GetVulkanResourceInfo1(res, &h, &off, &fmt)) && h != 0)
                {
                    outHandle = h;
                    outOffset = off;
                    outFormat = fmt;
                    return true;
                }
                return false;
            }
            if (interopBase != nullptr && SUCCEEDED(interopBase->GetVulkanResourceInfo(res, &h, &off)) && h != 0)
            {
                outHandle = h;
                outOffset = off;
                return true;
            }
            return false;
        };

        if (interopBase != nullptr)
        {
            auto& ext = payload.handles;
            uint64_t h = 0;
            uint64_t off = 0;
            uint32_t fmt = 0;

            if (queryHandle(_statusBuffer, h, off, fmt) &&
                off <= static_cast<uint64_t>((std::numeric_limits<uint32_t>::max)()))
            {
                ext.status_vk_buffer = h;
                ext.status_vk_offset = static_cast<uint32_t>(off);
            }

            if (inIsBuf)
            {
                if (IsBufferResource(InInputs[0]) && queryHandle(InInputs[0], h, off, fmt))
                {
                    ext.flags |= fsr4_ane::kExtFlagInIsBuffer;
                    ext.in_vk_images[0] = h;
                    ext.in_vk_images[1] = off + resolvedInOff;
                    ext.in_vk_images[2] = resolvedInRange;
                }
            }
            else
            {
                uint32_t inSlotFmt[2] = { 0u, 0u };
                bool anyInImg = false;
                bool allShaderReadOnly = true;

                for (UINT i = 0; i < 4; i++)
                {
                    if (InInputs[i] != nullptr && !IsBufferResource(InInputs[i]) &&
                        queryHandle(InInputs[i], h, off, fmt))
                    {
                        ext.in_vk_images[i] = h;
                        const D3D12_RESOURCE_DESC rdesc = InInputs[i]->GetDesc();
                        if (i < 2)
                            inSlotFmt[i] = MapDxgiFormatToTypedFloatVkFormat(rdesc.Format, fmt);

                        anyInImg = true;
                        UINT32 vkLayout = 0u;
                        interopBase->GetVulkanImageLayout(InInputs[i], D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                                                          &vkLayout);
                        if ((rdesc.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) != 0 ||
                            vkLayout != kVkImageLayoutShaderReadOnlyOptimal)
                        {
                            allShaderReadOnly = false;
                        }
                    }
                }
                if (anyInImg && allShaderReadOnly)
                    ext.flags |= fsr4_ane::kExtFlagInLayoutShaderRead;

                ext.flags |= fsr4_ane::kExtFlagPerSlotFormats;
                ext.in_vk_format = (inSlotFmt[0] & 0xFFFFu) | ((inSlotFmt[1] & 0xFFFFu) << 16);
            }

            if (outIsBuf)
            {
                if (IsBufferResource(InOutputs[0]) && queryHandle(InOutputs[0], h, off, fmt))
                {
                    ext.flags |= fsr4_ane::kExtFlagOutIsBuffer;
                    ext.out_vk_images[0] = h;
                    ext.out_vk_images[1] = off + resolvedOutOff;
                    ext.out_vk_images[2] = resolvedOutRange;
                }
            }
            else
            {
                uint32_t outSlotFmt[2] = { 0u, 0u };
                for (UINT i = 0; i < 4; i++)
                {
                    if (InOutputs[i] != nullptr && !IsBufferResource(InOutputs[i]) &&
                        queryHandle(InOutputs[i], h, off, fmt))
                    {
                        ext.out_vk_images[i] = h;
                        const D3D12_RESOURCE_DESC rdesc = InOutputs[i]->GetDesc();
                        if (i < 2)
                            outSlotFmt[i] = MapDxgiFormatToTypedFloatVkFormat(rdesc.Format, fmt);
                    }
                }
                ext.flags |= fsr4_ane::kExtFlagPerSlotFormats;
                ext.out_vk_format = (outSlotFmt[0] & 0xFFFFu) | ((outSlotFmt[1] & 0xFFFFu) << 16);
            }

            fsr4_ane::FinalizeHandlesExt(ext);
        }
    }

    // Emit canonical 160-byte payload (64B header + 96B HNDL ext) via 40x 32-bit DX12 Root Constants
    InCmdList->SetComputeRoot32BitConstants(0, kSentinelRootConstantCount, &payload, 0);
    InCmdList->SetComputeRootDescriptorTable(1, heap.GetTableGPUStart());
    InCmdList->SetComputeRootUnorderedAccessView(2, _statusBuffer->GetGPUVirtualAddress());
    InCmdList->SetComputeRootShaderResourceView(3, hybridInVa);
    InCmdList->SetComputeRootUnorderedAccessView(4, hybridOutVa);

    // Unique 1x1x1 sentinel dispatch intercepted by VK_LAYER_AURORA_fsr4_ane (mid-cmdbuf split point)
    InCmdList->Dispatch(1, 1, 1);

    EndAsciiMarker(InCmdList);

    // Ensure ANE/hybrid writes into ScratchBuffer are visible to postpass on the GPU.
    if (isScratchPostStem && IsBufferResource(InOutputs[0]))
    {
        D3D12_RESOURCE_BARRIER postScratchUav = CD3DX12_RESOURCE_BARRIER::UAV(InOutputs[0]);
        InCmdList->ResourceBarrier(1, &postScratchUav);
    }

    // H2: Throttle _statusBuffer -> _statusReadback copy to initial probe + first runtime frame
    // + every 60 frames (~1 Hz at 60 FPS) to avoid per-frame copy/barrier/fence overhead.
    const bool wantReadback = isProbe || ((_runtimeDispatchCount % 60ull) == 0ull);
    if (!isProbe)
        _runtimeDispatchCount++;

    if (wantReadback && !_hasPendingReadback)
    {
        D3D12_RESOURCE_BARRIER statusUav = CD3DX12_RESOURCE_BARRIER::UAV(_statusBuffer);
        InCmdList->ResourceBarrier(1, &statusUav);
        SetBufferState(InCmdList, D3D12_RESOURCE_STATE_COPY_SOURCE, _statusBuffer, &_statusState);
        InCmdList->CopyResource(_statusReadback, _statusBuffer);
        SetBufferState(InCmdList, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, _statusBuffer, &_statusState);
        _hasPendingReadback = true;
        _readbackSignaled = false;
        _pendingReadbackFrameIndex = hdr.frame_index;
    }

    return true;
}

bool FSR4AneSentinel_Dx12::DispatchProbe(ID3D12GraphicsCommandList* InCmdList, uint32_t outW, uint32_t outH,
                                         uint32_t frameIndex)
{
    uint32_t w = (outW >= 2u) ? (outW & ~1u) : 1920u;
    uint32_t h = (outH >= 2u) ? (outH & ~1u) : 1080u;

    fsr4_ane::Fsr4AneSentinelHeader desc {};
    desc.mode = fsr4_ane::kWireModeAuto;
    desc.flags = fsr4_ane::kFlagProbeOnly;
    desc.width = w;
    desc.height = h;
    desc.in_channels = 7u;
    desc.out_channels = 8u;
    desc.in_set = 0u;
    desc.in_binding_base = 0u;
    desc.out_set = 0u;
    desc.out_binding_base = 4u;
    desc.frame_index = (frameIndex != 0u) ? frameIndex : fsr4_ane::NextMonotonicSeq();
    fsr4_ane::FinalizeSentinelHeader(desc);

    const std::array<ID3D12Resource*, 4> empty {};
    return Dispatch(InCmdList, desc, empty, empty);
}

bool FSR4AneSentinel_Dx12::PollStatusReadback(ID3D12CommandQueue* queue, StatusReadback& outStatus)
{
    outStatus = StatusReadback {};
    if (!_hasPendingReadback || _statusReadback == nullptr || _readbackFence == nullptr)
        return false;

    // H2: Signal internal fence on the game queue after the previous frame's command list was submitted,
    // then never Map() until GetCompletedValue() confirms GPU completion!
    if (!_readbackSignaled)
    {
        if (queue == nullptr)
            return false;
        const uint64_t nextVal = ++_readbackFenceValue;
        if (FAILED(queue->Signal(_readbackFence, nextVal)))
            return false;
        _pendingReadbackFenceValue = nextVal;
        _readbackSignaled = true;
    }

    if (_readbackFence->GetCompletedValue() < _pendingReadbackFenceValue)
        return false;

    uint32_t words[4] = {};
    D3D12_RANGE readRange = { 0, sizeof(words) };
    void* mapped = nullptr;
    bool mappedOk = false;
    if (SUCCEEDED(_statusReadback->Map(0, &readRange, &mapped)) && mapped != nullptr)
    {
        std::memcpy(words, mapped, sizeof(words));
        D3D12_RANGE writeRange = { 0, 0 };
        _statusReadback->Unmap(0, &writeRange);
        mappedOk = true;
    }

    // Always consume/clear pending readback state once the fence has completed
    const uint32_t expectedFrame = _pendingReadbackFrameIndex;
    _hasPendingReadback = false;
    _readbackSignaled = false;
    _pendingReadbackFrameIndex = 0;

    if (!mappedOk || words[2] != expectedFrame)
    {
        LOG_DEBUG("[{}] Ignoring unsynchronized/stale status readback (got frame={}, expected={}, word=0x{:08X})",
                  _name, words[2], expectedFrame, words[0]);
        return false;
    }

    outStatus.word = words[0];
    outStatus.caps = words[1];
    outStatus.frameIndex = words[2];
    outStatus.checksum = words[3];
    return true;
}
