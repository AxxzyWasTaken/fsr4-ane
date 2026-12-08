// SPDX-License-Identifier: MIT
#pragma once

#include <d3d12.h>
#include <fsr4/FSR4AneAbi.h>
#include <fsr4/FSR4AneStateMachine.h>
#include <shaders/fsr4_ane/FSR4AneSentinel_Dx12.h>

#include <array>
#include <cstdint>
#include <memory>
#include <mutex>

// Coordinates FSR 4 ML U-Net interception on DX12 and clean fallback to FSR 3.1 when
// VK_LAYER_AURORA_fsr4_ane / Apple Silicon ANE is unavailable or quarantined.
class FSR4AneBackend
{
  public:
    using PFN_CreateComputePipelineState = HRESULT(STDMETHODCALLTYPE*)(ID3D12Device*,
                                                                       const D3D12_COMPUTE_PIPELINE_STATE_DESC*,
                                                                       REFIID, void**);

    // RAII scope active strictly inside FFXFeatureDx12::InitFFX -> FfxApiProxy::D3D12_CreateContext.
    // Resets stale PSO/ScratchBuffer registrations from any prior context and scopes resource capture.
    class ScopedFfxContextCreateGuard
    {
      public:
        explicit ScopedFfxContextCreateGuard(bool active);
        ~ScopedFfxContextCreateGuard();

        ScopedFfxContextCreateGuard(const ScopedFfxContextCreateGuard&) = delete;
        ScopedFfxContextCreateGuard& operator=(const ScopedFfxContextCreateGuard&) = delete;

      private:
        bool _active = false;
    };

    // RAII scope active strictly inside FFXFeatureDx12::EvaluateInternal -> FfxApiProxy::D3D12_Dispatch.
    // Ensures ID3D12GraphicsCommandList::Dispatch interception never touches non-FFX game dispatches.
    class ScopedFfxDispatchGuard
    {
      public:
        ScopedFfxDispatchGuard(ID3D12GraphicsCommandList* cmdList, const fsr4_ane::FSR4AneDispatchDesc& frameDesc,
                               uint32_t featureHandleId);
        ~ScopedFfxDispatchGuard();

        ScopedFfxDispatchGuard(const ScopedFfxDispatchGuard&) = delete;
        ScopedFfxDispatchGuard& operator=(const ScopedFfxDispatchGuard&) = delete;

      private:
        bool _active = false;
    };

    // RAII scope active during internal FG swapchain creation so FG's private present/async
    // queues (e.g. "AMD FSR PresentQueue") never overwrite the game's render queue used for
    // FSR 4 ANE status readback fence signaling.
    class ScopedIgnoreQueueCapture
    {
      public:
        ScopedIgnoreQueueCapture();
        ~ScopedIgnoreQueueCapture();

        ScopedIgnoreQueueCapture(const ScopedIgnoreQueueCapture&) = delete;
        ScopedIgnoreQueueCapture& operator=(const ScopedIgnoreQueueCapture&) = delete;
    };

    // Initialize sentinel shader, compute local FSR 4 DLL hash, and probe layer availability.
    static bool Initialize(ID3D12Device* device, HMODULE upscalerModule, uint32_t outW, uint32_t outH);
    static void Shutdown();

    // True when ENABLE_AURORA_FSR4_ANE=1 or AURORA_FSR4_ANE_READY=1 is present in the process environment.
    static bool IsLayerEnvPresent();

    // Called from D3D12_Hooks::hkCreateComputePipelineState BEFORE forwarding to D3D12.
    // When ANE offload is active and the shader classifies as an intercepted FSR 4 ML pass
    // (pass1..pass12 / pass1_post..pass12_post), substitutes a minimal valid no-op compute PSO
    // so Borealis/vkd3d-proton never has to compile FP8 WMMA ML shaders, registers the PSO, and
    // returns true with the D3D12 HRESULT in outResult.
    static bool TryCreateDummyMlPso(ID3D12Device* device, const D3D12_COMPUTE_PIPELINE_STATE_DESC* pDesc, REFIID riid,
                                    void** ppPipelineState, PFN_CreateComputePipelineState origCreate,
                                    HRESULT& outResult);

    // Called from D3D12_Hooks::hkCreateComputePipelineState after PSO creation succeeds.
    static void OnCreateComputePipelineState(ID3D12PipelineState* pso, const D3D12_COMPUTE_PIPELINE_STATE_DESC* desc);

    // Called from D3D12_Hooks::hkCreateCommittedResource / hkCreateUnorderedAccessView to capture
    // AMD's FSR4UPSCALER_ScratchBuffer resource.
    static void OnCreateCommittedResource(ID3D12Resource* resource, const D3D12_RESOURCE_DESC* desc);
    static void OnCreateUnorderedAccessView(ID3D12Resource* resource, const D3D12_UNORDERED_ACCESS_VIEW_DESC* desc);

    // Called from D3D12_Hooks on ID3D12GraphicsCommandList state changes inside ScopedFfxDispatchGuard.
    static void OnSetPipelineState(ID3D12GraphicsCommandList* cmdList, ID3D12PipelineState* pso);
    static void OnSetDescriptorHeaps(ID3D12GraphicsCommandList* cmdList, UINT numHeaps,
                                     ID3D12DescriptorHeap* const* heaps);
    static void OnSetComputeRootSignature(ID3D12GraphicsCommandList* cmdList, ID3D12RootSignature* rootSig);
    static void OnSetComputeRootDescriptorTable(ID3D12GraphicsCommandList* cmdList, UINT rootParamIdx,
                                                D3D12_GPU_DESCRIPTOR_HANDLE baseDesc);
    static void OnSetComputeRoot32BitConstants(ID3D12GraphicsCommandList* cmdList, UINT rootParamIdx,
                                               UINT num32BitValues, const void* pSrcData, UINT destOffset);
    static void OnSetComputeRoot32BitConstant(ID3D12GraphicsCommandList* cmdList, UINT rootParamIdx, UINT srcData,
                                              UINT destOffset);
    static void OnSetComputeRootConstantBufferView(ID3D12GraphicsCommandList* cmdList, UINT rootParamIdx,
                                                   D3D12_GPU_VIRTUAL_ADDRESS bufferLocation);
    static void OnSetComputeRootShaderResourceView(ID3D12GraphicsCommandList* cmdList, UINT rootParamIdx,
                                                   D3D12_GPU_VIRTUAL_ADDRESS bufferLocation);
    static void OnSetComputeRootUnorderedAccessView(ID3D12GraphicsCommandList* cmdList, UINT rootParamIdx,
                                                    D3D12_GPU_VIRTUAL_ADDRESS bufferLocation);
    static void OnBindRootResource(ID3D12GraphicsCommandList* cmdList, bool isUav, uint32_t slot,
                                   ID3D12Resource* resource);

    // Called from D3D12_Hooks::hkDispatch (ID3D12GraphicsCommandList vtable index 14).
    // Returns true if intercepted (caller must NOT invoke original ID3D12GraphicsCommandList::Dispatch).
    static bool OnDispatch(ID3D12GraphicsCommandList* cmdList, UINT x, UINT y, UINT z);

    // Track the active ID3D12CommandQueue for synchronized status readback fence signaling.
    static void SetCommandQueue(ID3D12CommandQueue* queue);

    static fsr4_ane::AneStatus Status();
    static fsr4_ane::AneMode EffectiveMode();
    static const char* StatusName(fsr4_ane::AneStatus status);
    static const char* ModeName(fsr4_ane::AneMode mode);

    // Checks last frame's sentinel/probe readback status and switches OptiScaler cleanly to FSR 3.1
    // if ANE is unavailable or quarantined. Returns true if fallback was triggered.
    static bool CheckHealthAndFallback(uint32_t featureHandleId);

  private:
    static fsr4_ane::MlPassRole ClassifyShaderBytecode(const void* bytecode, size_t sizeBytes);
    static bool ComputeModuleSha256Half(HMODULE module, uint64_t& outLo, uint64_t& outHi);
    static bool CheckLayerEnvPresent();
};
