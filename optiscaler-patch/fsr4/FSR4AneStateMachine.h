// SPDX-License-Identifier: MIT
#pragma once

#include "FSR4AneAbi.h"
#include "FSR4AneDxilInspector.h"

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace fsr4_ane
{

// Action returned to the hooked ID3D12GraphicsCommandList::Dispatch handler.
enum class DispatchAction : uint8_t
{
    PassThrough                 = 0, // Forward unmodified to Borealis GPU (non-ML or legacy Hybrid Scale 1)
    Suppress                    = 1, // Skip GPU ML pass; resources latched if entry pass
    EmitSentinel                = 2, // Replace final intercepted ML pass with 1x FSR4AneSentinel dispatch
    EmitSentinelThenPassThrough = 3, // Safety net: emit 1x sentinel right before postpass, then run postpass on GPU
};

struct ResourceBindings
{
    static constexpr size_t kMaxSlots = 4;
    std::array<uintptr_t, kMaxSlots> srvs {};
    std::array<uintptr_t, kMaxSlots> uavs {};
    uint32_t srvMask = 0;
    uint32_t uavMask = 0;
};

struct FrameInterceptionResult
{
    uint32_t totalDispatches = 0;
    uint32_t passthroughDispatches = 0;
    uint32_t suppressedMlDispatches = 0;
    uint32_t sentinelDispatches = 0;
    ResourceBindings capturedInputs {};
    ResourceBindings capturedOutputs {};
};

// Portable, lock-external state machine coordinating FSR 4 ML pass interception,
// Pure ANE vs Hybrid mode selection, real AMD ScratchBuffer post-stem mode,
// health/quarantine handling, and FSR 3.1 fallback.
class FSR4AneStateMachine
{
  public:
    void Configure(AneMode requestedMode, uint32_t outWidth, uint32_t outHeight, bool layerEnvDetected)
    {
        _requestedMode = requestedMode;
        _outWidth = outWidth;
        _outHeight = outHeight;

        if (_status == AneStatus::Quarantined)
            return; // Session quarantine is sticky for safety

        if (_requestedMode == AneMode::Off)
        {
            _status = AneStatus::Uninitialized;
            return;
        }

        if (!layerEnvDetected)
        {
            _status = AneStatus::Unavailable;
            return;
        }

        if (_status == AneStatus::Uninitialized || _status == AneStatus::Unavailable)
            _status = AneStatus::Probing;
    }

    AneMode RequestedMode() const { return _requestedMode; }

    // Resolve Auto -> PureANE (<= 1080p) or Hybrid (> 1080p) for legacy mode & UI display.
    // Note: in ScratchBuffer post-stem mode, wire mode preserves AUTO so VK_LAYER_AURORA_fsr4_ane
    // selects Pure ANE / Hybrid Tile / Borealis GPU FP16 dynamically.
    AneMode EffectiveMode() const
    {
        if (_requestedMode == AneMode::Auto)
            return (_outHeight <= 1080u) ? AneMode::PureANE : AneMode::Hybrid;
        return _requestedMode;
    }

    bool IsScratchPostStemMode() const { return _scratchPostStemMode; }
    const ScratchTensorLayout& ScratchLayout() const { return _scratchLayout; }
    AneModelVariant ActiveModel() const { return _activeModel; }
    bool IsUnsupportedLiteModel() const { return _unsupportedLiteModel; }

    void SetActiveModel(AneModelVariant model)
    {
        _activeModel = model;
        if (model == AneModelVariant::INT8_Lite)
        {
            _unsupportedLiteModel = true;
            _hasAuthoritativeModelFmt = true;
            _scratchLayout.elemFmt = kScratchFmtInt8;
        }
        else if (model == AneModelVariant::FP8)
        {
            _hasAuthoritativeModelFmt = true;
            _scratchLayout.elemFmt = kScratchFmtFp8E4m3fn;
        }
        else if (model == AneModelVariant::INT8 || model == AneModelVariant::INT8_RDNA2)
        {
            _hasAuthoritativeModelFmt = true;
            _scratchLayout.elemFmt = kScratchFmtInt8;
        }
        else
        {
            _hasAuthoritativeModelFmt = false;
        }
    }

    AneStatus Status() const { return _status; }
    bool IsActive() const { return _status == AneStatus::Active; }
    bool NeedsProbe() const { return _status == AneStatus::Probing; }

    // H1: Require both LAYER_ACK/LAYER_OK AND kCapMidCmdBufSplit before suppressing AMD ML dispatches.
    void OnProbeResult(uint32_t statusWord, uint32_t capBits)
    {
        if (statusWord == kStatusWordQuarantined)
        {
            _status = AneStatus::Quarantined;
        }
        else if ((statusWord == kStatusWordLayerAck || statusWord == kStatusWordLayerOk) &&
                 (capBits & kCapMidCmdBufSplit) != 0u)
        {
            _status = AneStatus::Active;
            _consecutiveFailures = 0;
        }
        else
        {
            _status = AneStatus::Unavailable;
        }
    }

    void OnRuntimeStatusWord(uint32_t statusWord)
    {
        if (statusWord == kStatusWordQuarantined)
        {
            _status = AneStatus::Quarantined;
        }
        else if (statusWord == kStatusWordNoLayer)
        {
            if (++_consecutiveFailures >= 2)
                _status = AneStatus::Unavailable;
        }
        else if (statusWord == kStatusWordLayerOk || statusWord == kStatusWordLayerAck)
        {
            _consecutiveFailures = 0;
        }
    }

    void MarkFallbackApplied()
    {
        if (_status == AneStatus::Unavailable || _status == AneStatus::Quarantined)
            _status = AneStatus::FallbackFsr31;
    }

    void ResetPsoRegistry()
    {
        _psoRoles.clear();
        _mlPsoOrder.clear();
        _mlPsoRank.clear();
        _postpassPsos.clear();
        _scratchPostStemMode = false;
        _scratchLayout = ScratchTensorLayout {};
        _maxMlPassRank = 0;
        _unsupportedLiteModel = (_activeModel == AneModelVariant::INT8_Lite);
        if (_hasAuthoritativeModelFmt)
        {
            _scratchLayout.elemFmt =
                (_activeModel == AneModelVariant::FP8) ? kScratchFmtFp8E4m3fn : kScratchFmtInt8;
        }
    }

    void RegisterComputePso(uintptr_t psoKey, MlPassRole role)
    {
        _psoRoles[psoKey] = role;
        if (role != MlPassRole::NonMl)
            _mlPsoOrder.push_back({ psoKey, role });
    }

    // Register a real AMD FSR 4 shader PSO inspected via InspectShaderBytecode().
    void RegisterFsr4ShaderPso(uintptr_t psoKey, const ShaderInspection& info)
    {
        if (info.isRealFsr4Model)
            _scratchPostStemMode = true;
        if (info.isLiteModel)
            _unsupportedLiteModel = true;

        if (info.kind == Fsr4ShaderKind::Prepass || info.kind == Fsr4ShaderKind::Pass0Post ||
            info.kind == Fsr4ShaderKind::Postpass)
        {
            _psoRoles[psoKey] = MlPassRole::NonMl;
            if (info.kind == Fsr4ShaderKind::Postpass)
                _postpassPsos.insert(psoKey);

            if (info.scratchRowStride != 0u)
            {
                _scratchLayout.rowStrideBytes = info.scratchRowStride;
                _scratchLayout.padX = 1u;
                _scratchLayout.padY = 1u;
                _scratchLayout.valid = true;
            }
            if (info.kind == Fsr4ShaderKind::Prepass)
            {
                _scratchLayout.inOffsetBytes = info.scratchInOffset;
                if (!_hasAuthoritativeModelFmt && info.hasExplicitElemFmt)
                    _scratchLayout.elemFmt = info.scratchElemFmt;
            }
            else if (info.kind == Fsr4ShaderKind::Postpass)
            {
                _scratchLayout.outOffsetBytes = info.scratchOutOffset;
                if (!_hasAuthoritativeModelFmt && info.hasExplicitElemFmt)
                    _scratchLayout.elemFmt = info.scratchElemFmt;
            }
            return;
        }

        if (info.role != MlPassRole::NonMl)
        {
            RegisterComputePso(psoKey, info.role);
            if (info.kind == Fsr4ShaderKind::MlPass || info.kind == Fsr4ShaderKind::MlPassPost)
            {
                const uint32_t rank = info.passIndex * 2u + (info.isPost ? 1u : 0u);
                _mlPsoRank[psoKey] = rank;
                if (rank > _maxMlPassRank)
                    _maxMlPassRank = rank;
            }
        }
    }

    MlPassRole ClassifyPso(uintptr_t psoKey) const
    {
        auto it = _psoRoles.find(psoKey);
        return it != _psoRoles.end() ? it->second : MlPassRole::NonMl;
    }

    bool IsPostpassPso(uintptr_t psoKey) const { return _postpassPsos.find(psoKey) != _postpassPsos.end(); }

    // Determine the exact ordered sequence of PSOs that belong to the intercepted range
    // for the current frame and mode.
    void BeginFrame(uint32_t expectedMlPassesInRange)
    {
        _frame = FrameInterceptionResult {};
        _expectedInterceptCount = expectedMlPassesInRange;
        _interceptedSoFar = 0;
        _inInterceptSpan = false;
        _sentinelEmitted = false;
    }

    bool ShouldInterceptRole(MlPassRole role) const
    {
        if (!IsActive() || role == MlPassRole::NonMl || _unsupportedLiteModel)
            return false;
        if (_scratchPostStemMode)
            return _requestedMode != AneMode::Off;
        auto mode = EffectiveMode();
        if (mode == AneMode::PureANE)
            return role == MlPassRole::MlScale1 || role == MlPassRole::MlScale2Up;
        if (mode == AneMode::Hybrid)
            return role == MlPassRole::MlScale2Up;
        return false;
    }

    // Evaluate one ID3D12GraphicsCommandList::Dispatch inside ffxDispatch.
    DispatchAction OnDispatch(uintptr_t currentPso, const ResourceBindings& currentBindings)
    {
        _frame.totalDispatches++;

        // Postpass safety net: if ML passes were suppressed this frame and the terminal ML pass
        // was skipped or didn't match _expectedInterceptCount, emit the sentinel right before
        // postpass runs on the GPU, then let postpass pass through.
        if (_scratchPostStemMode && _inInterceptSpan && !_sentinelEmitted && IsPostpassPso(currentPso))
        {
            _frame.capturedOutputs = currentBindings;
            _frame.sentinelDispatches++;
            _frame.passthroughDispatches++;
            _sentinelEmitted = true;
            return DispatchAction::EmitSentinelThenPassThrough;
        }

        const MlPassRole role = ClassifyPso(currentPso);

        if (!ShouldInterceptRole(role) || _expectedInterceptCount == 0)
        {
            _frame.passthroughDispatches++;
            return DispatchAction::PassThrough;
        }

        // If sentinel was already emitted this frame, still suppress any trailing ML pass
        // (e.g., if a second variant or post-border pass runs after terminal pass).
        if (_sentinelEmitted)
        {
            _frame.suppressedMlDispatches++;
            return DispatchAction::Suppress;
        }

        if (!_inInterceptSpan)
        {
            _inInterceptSpan = true;
            _frame.capturedInputs = currentBindings;
        }

        _interceptedSoFar++;

        bool isTerminal = (_interceptedSoFar >= _expectedInterceptCount);
        if (_scratchPostStemMode && _maxMlPassRank > 0u)
        {
            auto it = _mlPsoRank.find(currentPso);
            if (it != _mlPsoRank.end() && it->second == _maxMlPassRank)
                isTerminal = true;
        }

        if (!isTerminal)
        {
            _frame.suppressedMlDispatches++;
            return DispatchAction::Suppress;
        }

        // Final intercepted ML pass: latch output UAVs and emit 1x sentinel dispatch.
        _frame.capturedOutputs = currentBindings;
        _frame.suppressedMlDispatches++;
        _frame.sentinelDispatches++;
        _sentinelEmitted = true;
        return DispatchAction::EmitSentinel;
    }

    const FrameInterceptionResult& LastFrame() const { return _frame; }

    // Count how many registered ML PSOs fall inside the current mode's intercept span.
    uint32_t CountInterceptedPsoSlots() const
    {
        uint32_t n = 0;
        for (const auto& entry : _mlPsoOrder)
        {
            if (ShouldInterceptRole(entry.second))
                n++;
        }
        return n;
    }

    // Select the newest FSR 3.1.x version index from OptiScaler's version list for clean fallback.
    static std::optional<int> SelectFsr31FallbackIndex(const std::vector<std::string>& versionNames)
    {
        for (size_t i = 0; i < versionNames.size(); i++)
        {
            const std::string_view name = versionNames[i];
            if (name.find("3.1.") != std::string_view::npos)
                return static_cast<int>(i);
        }
        // Secondary fallback: any FSR 3.x or 2.3.x
        for (size_t i = 0; i < versionNames.size(); i++)
        {
            const std::string_view name = versionNames[i];
            if (name.find("3.") != std::string_view::npos || name.find("2.3.") != std::string_view::npos)
                return static_cast<int>(i);
        }
        return std::nullopt;
    }

  private:
    AneMode _requestedMode = AneMode::Auto;
    AneStatus _status = AneStatus::Uninitialized;
    uint32_t _outWidth = 0;
    uint32_t _outHeight = 0;
    uint32_t _consecutiveFailures = 0;

    bool _scratchPostStemMode = false;
    bool _unsupportedLiteModel = false;
    bool _hasAuthoritativeModelFmt = false;
    AneModelVariant _activeModel = AneModelVariant::Unknown;
    ScratchTensorLayout _scratchLayout {};
    uint32_t _maxMlPassRank = 0;

    std::unordered_map<uintptr_t, MlPassRole> _psoRoles;
    std::unordered_map<uintptr_t, uint32_t> _mlPsoRank;
    std::unordered_set<uintptr_t> _postpassPsos;
    std::vector<std::pair<uintptr_t, MlPassRole>> _mlPsoOrder;

    FrameInterceptionResult _frame {};
    uint32_t _expectedInterceptCount = 0;
    uint32_t _interceptedSoFar = 0;
    bool _inInterceptSpan = false;
    bool _sentinelEmitted = false;
};

} // namespace fsr4_ane
