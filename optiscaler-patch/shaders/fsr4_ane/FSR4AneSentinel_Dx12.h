// SPDX-License-Identifier: MIT
#pragma once

#include <d3d12.h>
#include <d3dx/d3dx12.h>
#include <fsr4/FSR4AneAbi.h>
#include <shaders/Shader_Dx12.h>
#include <shaders/Shader_Dx12Utils.h>

#include <array>

#define FSR4_ANE_NUM_HEAPS 3

// DX12 sentinel compute dispatch bridging OptiScaler -> vkd3d-proton -> VK_LAYER_AURORA_fsr4_ane.
//
// Custom Root Signature layout (5 root parameters, 47 DWORDs total <= 64 DWORD limit):
//   Param 0 : 40x 32-bit Root Constants (register b0) -> 64-byte Fsr4AneSentinelHeader
//             + 96-byte Fsr4AneVkHandlesExt ('HNDL') = 160 bytes total
//   Param 1 : Descriptor Table: 4 SRVs (t0..t3) + 4 UAVs (u0..u3) for texture modes
//   Param 2 : Root UAV (u4) -> 16-byte StatusBuf for layer ACK / quarantine readback
//   Param 3 : Root SRV (t4) -> Hybrid planar input buffer (or dummy 16B buffer)
//   Param 4 : Root UAV (u5) -> Hybrid planar output buffer (or dummy 16B buffer)
namespace fsr4_ane
{
struct ID3D12DXVKInteropDevice;
struct ID3D12DXVKInteropDevice1;

struct SentinelBufferSlice
{
    uint64_t inOffset = 0;
    uint64_t inRange = 0;
    uint64_t outOffset = 0;
    uint64_t outRange = 0;
};
} // namespace fsr4_ane

class FSR4AneSentinel_Dx12 : public Shader_Dx12
{
  public:
    struct StatusReadback
    {
        uint32_t word = 0;
        uint32_t caps = 0;
        uint32_t frameIndex = 0;
        uint32_t checksum = 0;
    };

    using BufferSlice = fsr4_ane::SentinelBufferSlice;

  private:
    FrameDescriptorHeap _frameHeaps[FSR4_ANE_NUM_HEAPS];

    // M4 & L2: Verified vkd3d-proton module + cached non-owning interop interface pointers
    // (Release() called immediately at probe time — zero persistent COM refcount pinning ID3D12Device).
    HMODULE _vkd3dModule = nullptr;
    fsr4_ane::ID3D12DXVKInteropDevice* _cachedInterop = nullptr;
    fsr4_ane::ID3D12DXVKInteropDevice1* _cachedInterop1 = nullptr;
    bool _hasVkInterop = false;
    bool _hasVkInterop1 = false;
    mutable std::array<const void*, 8> _verifiedVtables {};
    mutable size_t _verifiedVtableCount = 0;

    // 16-byte GPU status buffer (root UAV u4) + throttled fence-synchronized readback copy (H2)
    ID3D12Resource* _statusBuffer = nullptr;
    ID3D12Resource* _statusReadback = nullptr;
    D3D12_RESOURCE_STATES _statusState = D3D12_RESOURCE_STATE_COMMON;
    ID3D12Fence* _readbackFence = nullptr;
    HANDLE _readbackEvent = nullptr;
    uint64_t _readbackFenceValue = 0;
    uint64_t _pendingReadbackFenceValue = 0;
    uint64_t _runtimeDispatchCount = 0;
    uint32_t _pendingReadbackFrameIndex = 0;
    uint32_t _lastDispatchedSeq = 0;
    bool _hasPendingReadback = false;
    bool _readbackSignaled = false;

    // 16-byte dummy buffer for unused root SRV t4 / root UAV u5 slots
    ID3D12Resource* _dummyBuf = nullptr;

    // 1x1 RGBA16F fallback texture bound to unused t0..t3 / u0..u3 slots so D3D12 validation stays clean
    ID3D12Resource* _dummyTex = nullptr;
    D3D12_RESOURCE_STATES _dummyState = D3D12_RESOURCE_STATE_COMMON;

    bool SetupSentinelRootSignature(ID3D12Device* InDevice);
    bool CreateInternalBuffers(ID3D12Device* InDevice);
    void ProbeVkd3dInteropModule(ID3D12Device* InDevice);
    bool IsVerifiedVkd3dResource(ID3D12Resource* res) const;

  public:
    FSR4AneSentinel_Dx12(std::string InName, ID3D12Device* InDevice);
    ~FSR4AneSentinel_Dx12();

    bool CanDispatch() const
    {
        return _init && _rootSignature != nullptr && _pipelineState != nullptr && _statusBuffer != nullptr &&
               _readbackFence != nullptr && _dummyTex != nullptr && _dummyBuf != nullptr;
    }

    bool HasPendingReadback() const { return _hasPendingReadback; }

    // Emit a single (1, 1, 1) sentinel dispatch with 40x32-bit root constants (offset 0)
    // followed by a status readback copy (transparently split into cmd_post by the Vulkan layer).
    bool Dispatch(ID3D12GraphicsCommandList* InCmdList, const fsr4_ane::Fsr4AneSentinelHeader& InDesc,
                  const std::array<ID3D12Resource*, 4>& InInputs, const std::array<ID3D12Resource*, 4>& InOutputs,
                  const BufferSlice& InBufferSlice = {});

    // Emit a lightweight probe dispatch (FSR4_ANE_FLAG_PROBE_ONLY) to verify layer handshake & caps.
    bool DispatchProbe(ID3D12GraphicsCommandList* InCmdList, uint32_t outW, uint32_t outH, uint32_t frameIndex);

    // H2: Fence-synchronized non-blocking readback poll; returns true only after GPU fence completion
    // and matching words[2] == expectedFrameIndex.
    bool PollStatusReadback(ID3D12CommandQueue* queue, StatusReadback& outStatus);
};
