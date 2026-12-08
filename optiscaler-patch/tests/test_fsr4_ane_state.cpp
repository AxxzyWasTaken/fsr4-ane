// SPDX-License-Identifier: MIT
// Standalone C++20 unit tests for canonical FSR4AneAbi.h and FSR4AneStateMachine.h,
// including C1 bit-for-bit cross-ABI validation against fsr4_ane_protocol.h.

#include "../fsr4/FSR4AneAbi.h"
#include "../fsr4/FSR4AneStateMachine.h"
#include "../hooks/Arm64EcHookUtils.h"
#include "../../../fsr4-ane-layer/include/fsr4_ane_protocol.h"

#include <cassert>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace fsr4_ane;

static void TestUnifiedCanonicalAbiMatchC1()
{
    static_assert(sizeof(fsr4_ane::Fsr4AneSentinelHeader) == 64);
    static_assert(sizeof(::Fsr4AneSentinelHeader) == 64);
    static_assert(sizeof(fsr4_ane::Fsr4AneSentinelHeader) == sizeof(::Fsr4AneSentinelHeader));

    static_assert(kMagic == FSR4_ANE_MAGIC);
    static_assert(kMagicEx == FSR4_ANE_MAGIC_EX);
    static_assert(kProtocolVersion == FSR4_ANE_PROTOCOL_VERSION);

    // Verify exact mode enum parity: AUTO=0, PURE_ANE=1, HYBRID_SCALE1=2, HYBRID_TILE=3
    static_assert(static_cast<uint16_t>(kWireModeAuto) == static_cast<uint16_t>(FSR4_ANE_MODE_AUTO) &&
                  static_cast<uint16_t>(kWireModeAuto) == 0u);
    static_assert(static_cast<uint16_t>(kWireModePureAne) == static_cast<uint16_t>(FSR4_ANE_MODE_PURE_ANE) &&
                  static_cast<uint16_t>(kWireModePureAne) == 1u);
    static_assert(static_cast<uint16_t>(kWireModeHybridScale1) == static_cast<uint16_t>(FSR4_ANE_MODE_HYBRID_SCALE1) &&
                  static_cast<uint16_t>(kWireModeHybridScale1) == 2u);
    static_assert(static_cast<uint16_t>(kWireModeHybridTile) == static_cast<uint16_t>(FSR4_ANE_MODE_HYBRID_TILE) &&
                  static_cast<uint16_t>(kWireModeHybridTile) == 3u);
    static_assert(ToWireMode(AneMode::Auto) == static_cast<uint16_t>(FSR4_ANE_MODE_AUTO));
    static_assert(ToWireMode(AneMode::PureANE) == static_cast<uint16_t>(FSR4_ANE_MODE_PURE_ANE));
    static_assert(ToWireMode(AneMode::Hybrid) == static_cast<uint16_t>(FSR4_ANE_MODE_HYBRID_SCALE1));

    // Verify exact flag bit parity
    static_assert(static_cast<uint32_t>(kFlagInputIsBuffer) == FSR4_ANE_FLAG_INPUT_IS_BUFFER);
    static_assert(static_cast<uint32_t>(kFlagOutputIsBuffer) == FSR4_ANE_FLAG_OUTPUT_IS_BUFFER);
    static_assert(static_cast<uint32_t>(kFlagLayoutDcr) == FSR4_ANE_FLAG_LAYOUT_DCR);
    static_assert(static_cast<uint32_t>(kFlagBufferFp32) == FSR4_ANE_FLAG_BUFFER_FP32);
    static_assert(static_cast<uint32_t>(kFlagDedicatedCmdBuf) == FSR4_ANE_FLAG_DEDICATED_CMDBUF);
    static_assert(static_cast<uint32_t>(kFlagPassthroughHint) == FSR4_ANE_FLAG_PASSTHROUGH_HINT);
    static_assert(static_cast<uint32_t>(kFlagResetHistory) == FSR4_ANE_FLAG_RESET_HISTORY);
    static_assert(static_cast<uint32_t>(kFlagProbeOnly) == FSR4_ANE_FLAG_PROBE_ONLY);
    static_assert(static_cast<uint32_t>(kFlagScratchPostStem) == FSR4_ANE_FLAG_SCRATCH_POST_STEM);
    static_assert(static_cast<uint32_t>(kFlagKnownMask) == FSR4_ANE_FLAG_KNOWN_MASK);
    static_assert(static_cast<uint32_t>(kScratchFmtFp8E4m3fn) == FSR4_ANE_SCRATCH_FMT_FP8_E4M3FN);
    static_assert(static_cast<uint32_t>(kScratchFmtFp16) == FSR4_ANE_SCRATCH_FMT_FP16);
    static_assert(static_cast<uint32_t>(kScratchFmtInt8) == FSR4_ANE_SCRATCH_FMT_INT8);
    static_assert(static_cast<uint32_t>(kScratchFmtMax) == FSR4_ANE_SCRATCH_FMT_MAX);
    static_assert(static_cast<uint32_t>(kCapHybridGpu) == FSR4_ANE_CAP_HYBRID_GPU);
    static_assert(static_cast<uint32_t>(kCapHybridCmat) == FSR4_ANE_CAP_HYBRID_CMAT);

    // Construct header using OptiScaler C++ ABI and verify bit-exact acceptance by Vulkan layer C ABI
    fsr4_ane::Fsr4AneSentinelHeader optiHdr {};
    optiHdr.mode = ToWireMode(AneMode::PureANE);
    optiHdr.flags = kFlagDedicatedCmdBuf | kFlagResetHistory;
    optiHdr.width = 1920u;
    optiHdr.height = 1080u;
    optiHdr.in_channels = 7u;
    optiHdr.out_channels = 8u;
    optiHdr.model_hash_lo = 0x12345678u;
    optiHdr.model_hash_hi = 0xDEADBEEFu;
    optiHdr.in_set = 0u;
    optiHdr.in_binding_base = 0u;
    optiHdr.out_set = 0u;
    optiHdr.out_binding_base = 4u;
    optiHdr.frame_index = 42u;
    FinalizeSentinelHeader(optiHdr);
    assert(ValidateSentinelHeader(optiHdr));

    // Reinterpret the 16x 32-bit root constant words directly as the Vulkan layer C struct
    uint32_t rootConstants[16] {};
    std::memcpy(rootConstants, &optiHdr, sizeof(rootConstants));
    assert(rootConstants[0] == 0x46535234u); // 'FSR4'
    assert(rootConstants[1] == 0x414E4531u); // 'ANE1'
    assert((rootConstants[2] & 0xFFFFu) == 1u);
    assert((rootConstants[2] >> 16) == FSR4_ANE_MODE_PURE_ANE);

    ::Fsr4AneSentinelHeader layerHdr {};
    std::memcpy(&layerHdr, rootConstants, sizeof(layerHdr));
    Fsr4AneGeometry geom {};
    assert(fsr4_ane_validate_header(&layerHdr, &geom));
    assert(geom.grid_w == 960u);
    assert(geom.grid_h == 540u);
    assert(geom.ane_in_channels == 28u);
    assert(geom.ane_out_channels == 32u);
    assert(layerHdr.checksum == fsr4_ane_header_checksum(&layerHdr));

    // Also verify HYBRID_SCALE1 buffer header cross-validation
    fsr4_ane::Fsr4AneSentinelHeader hybHdr {};
    hybHdr.mode = ToWireMode(AneMode::Hybrid);
    hybHdr.flags = kFlagInputIsBuffer | kFlagOutputIsBuffer;
    hybHdr.width = 640u;
    hybHdr.height = 360u;
    hybHdr.in_channels = 32u;
    hybHdr.out_channels = 32u;
    hybHdr.out_binding_base = 1u;
    hybHdr.frame_index = 7u;
    FinalizeSentinelHeader(hybHdr);
    assert(ValidateSentinelHeader(hybHdr));

    std::memcpy(&layerHdr, &hybHdr, sizeof(layerHdr));
    assert(fsr4_ane_validate_header(&layerHdr, &geom));
    assert(geom.s2d_factor == 1u);
    assert(geom.grid_w == 640u && geom.grid_h == 360u);

    // Corrupted FNV-1a checksum must be rejected by both sides
    hybHdr.checksum ^= 0x80000000u;
    assert(!ValidateSentinelHeader(hybHdr));
    std::memcpy(&layerHdr, &hybHdr, sizeof(layerHdr));
    assert(!fsr4_ane_validate_header(&layerHdr, &geom));
}

static void TestHandlesExtCanonicalAbiMatch()
{
    static_assert(sizeof(fsr4_ane::Fsr4AneVkHandlesExt) == 96);
    static_assert(sizeof(::Fsr4AneVkHandlesExt) == 96);
    static_assert(sizeof(fsr4_ane::Fsr4AneVkHandlesExt) == sizeof(::Fsr4AneVkHandlesExt));
    static_assert(sizeof(fsr4_ane::Fsr4AneSentinelPayload) == 160);
    static_assert(kExtMagic == FSR4_ANE_EXT_MAGIC);
    static_assert(kExtVersion == FSR4_ANE_EXT_VERSION);
    static_assert(kExtFlagInIsBuffer == FSR4_ANE_EXT_FLAG_IN_IS_BUFFER);
    static_assert(kExtFlagOutIsBuffer == FSR4_ANE_EXT_FLAG_OUT_IS_BUFFER);
    static_assert(kExtFlagInLayoutShaderRead == FSR4_ANE_EXT_FLAG_IN_LAYOUT_SHADER_READ);
    static_assert(kExtFlagPerSlotFormats == FSR4_ANE_EXT_FLAG_PER_SLOT_FORMATS);
    static_assert(kExtFlagKnownMask == FSR4_ANE_EXT_FLAG_KNOWN_MASK);
    static_assert(kCapNone == FSR4_ANE_CAP_NONE);
    static_assert(kCapMidCmdBufSplit == FSR4_ANE_CAP_MID_CMDBUF_SPLIT);

    static_assert(offsetof(fsr4_ane::Fsr4AneVkHandlesExt, in_vk_images) ==
                  offsetof(::Fsr4AneVkHandlesExt, in_vk_images));
    static_assert(offsetof(fsr4_ane::Fsr4AneVkHandlesExt, out_vk_images) ==
                  offsetof(::Fsr4AneVkHandlesExt, out_vk_images));
    static_assert(offsetof(fsr4_ane::Fsr4AneVkHandlesExt, status_vk_buffer) ==
                  offsetof(::Fsr4AneVkHandlesExt, status_vk_buffer));
    static_assert(offsetof(fsr4_ane::Fsr4AneVkHandlesExt, in_vk_format) ==
                  offsetof(::Fsr4AneVkHandlesExt, in_vk_format));
    static_assert(offsetof(fsr4_ane::Fsr4AneVkHandlesExt, out_vk_format) ==
                  offsetof(::Fsr4AneVkHandlesExt, out_vk_format));
    static_assert(offsetof(fsr4_ane::Fsr4AneVkHandlesExt, status_vk_offset) ==
                  offsetof(::Fsr4AneVkHandlesExt, status_vk_offset));
    static_assert(offsetof(fsr4_ane::Fsr4AneVkHandlesExt, checksum) ==
                  offsetof(::Fsr4AneVkHandlesExt, checksum));

    fsr4_ane::Fsr4AneSentinelPayload payload {};
    payload.header.mode = ToWireMode(AneMode::PureANE);
    payload.header.flags = kFlagDedicatedCmdBuf;
    payload.header.width = 1920u;
    payload.header.height = 1080u;
    payload.header.in_channels = 7u;
    payload.header.out_channels = 8u;
    payload.header.frame_index = 9u;
    FinalizeSentinelHeader(payload.header);

    payload.handles.flags = kExtFlagPerSlotFormats;
    payload.handles.in_vk_images[0] = 0x1111222233334444ull;
    payload.handles.in_vk_images[1] = 0x5555666677778888ull;
    payload.handles.out_vk_images[0] = 0x9999AAAABBBBCCCCull;
    payload.handles.out_vk_images[1] = 0xDDDDEEEEFFFF0001ull;
    payload.handles.status_vk_buffer = 0xCAFEBABE12345678ull;
    payload.handles.in_vk_format = 97u | (100u << 16); // slot0=R16G16B16A16_SFLOAT, slot1=R32_SFLOAT
    payload.handles.out_vk_format = 97u | (97u << 16);
    payload.handles.status_vk_offset = 4096u;
    FinalizeHandlesExt(payload.handles);
    assert(ValidateHandlesExt(payload.handles));

    uint32_t rootConstants[40] {};
    std::memcpy(rootConstants, &payload, sizeof(rootConstants));
    assert(rootConstants[0] == FSR4_ANE_MAGIC);
    assert(rootConstants[16] == FSR4_ANE_EXT_MAGIC);

    ::Fsr4AneVkHandlesExt layerExt {};
    std::memcpy(&layerExt, &rootConstants[16], sizeof(layerExt));
    assert(fsr4_ane_validate_handles_ext(&layerExt));
    assert(layerExt.in_vk_images[0] == 0x1111222233334444ull);
    assert(layerExt.out_vk_images[1] == 0xDDDDEEEEFFFF0001ull);
    assert(layerExt.status_vk_buffer == 0xCAFEBABE12345678ull);
    assert(layerExt.status_vk_offset == 4096u);
    assert((layerExt.in_vk_format & 0xFFFFu) == 97u && (layerExt.in_vk_format >> 16) == 100u);
    assert((layerExt.out_vk_format & 0xFFFFu) == 97u && (layerExt.out_vk_format >> 16) == 97u);

    // Corrupted HNDL checksum must be rejected by both sides
    payload.handles.checksum ^= 0x1u;
    assert(!ValidateHandlesExt(payload.handles));
    std::memcpy(&layerExt, &payload.handles, sizeof(layerExt));
    assert(!fsr4_ane_validate_handles_ext(&layerExt));
}

static void TestAutoModeResolutionSelection()
{
    FSR4AneStateMachine sm;
    sm.Configure(AneMode::Auto, 1920, 1080, true);
    assert(sm.Status() == AneStatus::Probing);
    assert(sm.EffectiveMode() == AneMode::PureANE);

    sm.Configure(AneMode::Auto, 2560, 1440, true);
    assert(sm.EffectiveMode() == AneMode::Hybrid);

    sm.Configure(AneMode::PureANE, 2560, 1440, true);
    assert(sm.EffectiveMode() == AneMode::PureANE);

    sm.Configure(AneMode::Hybrid, 1920, 1080, true);
    assert(sm.EffectiveMode() == AneMode::Hybrid);
}

static void TestPureAneFullUnetInterception()
{
    FSR4AneStateMachine sm;
    sm.Configure(AneMode::PureANE, 1920, 1080, true);
    assert(sm.NeedsProbe());
    sm.OnProbeResult(kStatusWordLayerAck, kCapMidCmdBufSplit);
    assert(sm.IsActive());

    constexpr uintptr_t kPrePso = 0x1000;
    constexpr uintptr_t kPostPso = 0x2000;
    for (uintptr_t i = 0; i < 3; i++)
        sm.RegisterComputePso(0x3000 + i, MlPassRole::MlScale1);
    for (uintptr_t i = 0; i < 8; i++)
        sm.RegisterComputePso(0x4000 + i, MlPassRole::MlScale2Up);
    for (uintptr_t i = 0; i < 3; i++)
        sm.RegisterComputePso(0x5000 + i, MlPassRole::MlScale1);

    assert(sm.CountInterceptedPsoSlots() == 14u);
    sm.BeginFrame(sm.CountInterceptedPsoSlots());

    ResourceBindings bPre {};
    assert(sm.OnDispatch(kPrePso, bPre) == DispatchAction::PassThrough);
    assert(sm.OnDispatch(kPrePso, bPre) == DispatchAction::PassThrough);
    assert(sm.OnDispatch(kPrePso, bPre) == DispatchAction::PassThrough);

    ResourceBindings bPass0 {};
    bPass0.srvs[0] = 0xAAAA0001u;
    bPass0.srvs[1] = 0xAAAA0002u;
    bPass0.srvMask = 0x3u;
    assert(sm.OnDispatch(0x3000, bPass0) == DispatchAction::Suppress);

    ResourceBindings bMid {};
    assert(sm.OnDispatch(0x3001, bMid) == DispatchAction::Suppress);
    assert(sm.OnDispatch(0x3002, bMid) == DispatchAction::Suppress);
    for (uintptr_t i = 0; i < 8; i++)
        assert(sm.OnDispatch(0x4000 + i, bMid) == DispatchAction::Suppress);
    assert(sm.OnDispatch(0x5000, bMid) == DispatchAction::Suppress);
    assert(sm.OnDispatch(0x5001, bMid) == DispatchAction::Suppress);

    ResourceBindings bPass13 {};
    bPass13.uavs[0] = 0xBBBB0001u;
    bPass13.uavs[1] = 0xBBBB0002u;
    bPass13.uavMask = 0x3u;
    assert(sm.OnDispatch(0x5002, bPass13) == DispatchAction::EmitSentinel);

    assert(sm.OnDispatch(kPostPso, bPre) == DispatchAction::PassThrough);
    assert(sm.OnDispatch(kPostPso, bPre) == DispatchAction::PassThrough);

    const auto& f = sm.LastFrame();
    assert(f.totalDispatches == 19u);
    assert(f.passthroughDispatches == 5u);
    assert(f.suppressedMlDispatches == 14u);
    assert(f.sentinelDispatches == 1u);
    assert(f.capturedInputs.srvs[0] == 0xAAAA0001u);
    assert(f.capturedInputs.srvs[1] == 0xAAAA0002u);
    assert(f.capturedOutputs.uavs[0] == 0xBBBB0001u);
    assert(f.capturedOutputs.uavs[1] == 0xBBBB0002u);
}

static void TestHybridModeKeepsScale1OnGpu()
{
    FSR4AneStateMachine sm;
    sm.Configure(AneMode::Hybrid, 2560, 1440, true);
    sm.OnProbeResult(kStatusWordLayerAck, kCapMidCmdBufSplit);
    assert(sm.IsActive());

    for (uintptr_t i = 0; i < 3; i++)
        sm.RegisterComputePso(0x3000 + i, MlPassRole::MlScale1);
    for (uintptr_t i = 0; i < 6; i++)
        sm.RegisterComputePso(0x4000 + i, MlPassRole::MlScale2Up);
    for (uintptr_t i = 0; i < 3; i++)
        sm.RegisterComputePso(0x5000 + i, MlPassRole::MlScale1);

    assert(sm.CountInterceptedPsoSlots() == 6u);
    sm.BeginFrame(sm.CountInterceptedPsoSlots());

    ResourceBindings b {};
    for (uintptr_t i = 0; i < 3; i++)
        assert(sm.OnDispatch(0x3000 + i, b) == DispatchAction::PassThrough);

    ResourceBindings bS2In {};
    bS2In.srvs[0] = 0xCCCC0001u;
    bS2In.srvMask = 0x1u;
    assert(sm.OnDispatch(0x4000, bS2In) == DispatchAction::Suppress);
    for (uintptr_t i = 1; i < 5; i++)
        assert(sm.OnDispatch(0x4000 + i, b) == DispatchAction::Suppress);

    ResourceBindings bS2Out {};
    bS2Out.uavs[0] = 0xDDDD0001u;
    bS2Out.uavMask = 0x1u;
    assert(sm.OnDispatch(0x4005, bS2Out) == DispatchAction::EmitSentinel);

    for (uintptr_t i = 0; i < 3; i++)
        assert(sm.OnDispatch(0x5000 + i, b) == DispatchAction::PassThrough);

    const auto& f = sm.LastFrame();
    assert(f.passthroughDispatches == 6u);
    assert(f.suppressedMlDispatches == 6u);
    assert(f.sentinelDispatches == 1u);
    assert(f.capturedInputs.srvs[0] == 0xCCCC0001u);
    assert(f.capturedOutputs.uavs[0] == 0xDDDD0001u);
}

static void TestQuarantineAndFsr31Fallback()
{
    FSR4AneStateMachine sm;
    sm.Configure(AneMode::Auto, 1920, 1080, false);
    assert(sm.Status() == AneStatus::Unavailable);

    std::vector<std::string> versions = { "4.1.2*", "4.1.2", "3.1.6", "2.3.4" };
    auto idx = FSR4AneStateMachine::SelectFsr31FallbackIndex(versions);
    assert(idx.has_value() && *idx == 2);

    sm.MarkFallbackApplied();
    assert(sm.Status() == AneStatus::FallbackFsr31);

    FSR4AneStateMachine sm2;
    sm2.Configure(AneMode::PureANE, 1920, 1080, true);
    sm2.OnProbeResult(kStatusWordLayerAck, kCapMidCmdBufSplit);
    assert(sm2.IsActive());
    sm2.OnRuntimeStatusWord(kStatusWordQuarantined);
    assert(sm2.Status() == AneStatus::Quarantined);
    sm2.Configure(AneMode::PureANE, 1920, 1080, true);
    assert(sm2.Status() == AneStatus::Quarantined);
}

static void TestH1ProbeRequiresMidCmdBufSplitCap()
{
    FSR4AneStateMachine sm;
    sm.Configure(AneMode::PureANE, 1920, 1080, true);
    sm.RegisterComputePso(0x3000, MlPassRole::MlScale1);
    assert(sm.NeedsProbe());

    // While probing, AMD ML dispatches MUST pass through unsuppressed
    sm.BeginFrame(1u);
    ResourceBindings b {};
    assert(sm.OnDispatch(0x3000, b) == DispatchAction::PassThrough);

    // LAYER_ACK WITHOUT kCapMidCmdBufSplit must NOT activate suppression!
    sm.OnProbeResult(kStatusWordLayerAck, kCapNone);
    assert(sm.Status() == AneStatus::Unavailable);
    assert(!sm.IsActive());
    sm.BeginFrame(1u);
    assert(sm.OnDispatch(0x3000, b) == DispatchAction::PassThrough);

    // LAYER_ACK WITH kCapMidCmdBufSplit activates cleanly
    sm.Configure(AneMode::PureANE, 1920, 1080, true);
    assert(sm.NeedsProbe());
    sm.OnProbeResult(kStatusWordLayerAck, kCapMidCmdBufSplit);
    assert(sm.IsActive());
}

static void TestMonotonicProbeAndDispatchSequence()
{
    // Save and reset counter to initial value 1 to verify fresh-start + no-reuse behavior
    const uint32_t saved = g_monotonicSeq.exchange(1u, std::memory_order_relaxed);

    const uint32_t p1 = NextMonotonicSeq();
    const uint32_t p2 = NextMonotonicSeq();
    const uint32_t d1 = NextMonotonicSeq();
    const uint32_t d2 = NextMonotonicSeq();
    assert(p1 == 1u);
    assert(p2 == 2u && p2 > p1 && p2 != 1u);
    assert(d1 == 3u && d1 > p2 && d1 != 1u);
    assert(d2 == 4u && d2 > d1 && d2 != 1u);

    // Verify 32-bit wraparound skips 0 and never reuses 1
    g_monotonicSeq.store(0xFFFFFFFEu, std::memory_order_relaxed);
    const uint32_t w0 = NextMonotonicSeq();
    const uint32_t w1 = NextMonotonicSeq();
    const uint32_t w2 = NextMonotonicSeq();
    const uint32_t w3 = NextMonotonicSeq();
    assert(w0 == 0xFFFFFFFEu);
    assert(w1 == 0xFFFFFFFFu);
    assert(w2 == 2u && w2 != 0u && w2 != 1u);
    assert(w3 == 3u && w3 > w2);

    // Verify stamped sentinel headers carry distinct monotonic sequences across probes/dispatches
    fsr4_ane::Fsr4AneSentinelHeader probeHdr {};
    probeHdr.mode = kWireModeAuto;
    probeHdr.flags = kFlagProbeOnly;
    probeHdr.width = 1920u;
    probeHdr.height = 1080u;
    probeHdr.in_channels = 7u;
    probeHdr.out_channels = 8u;
    probeHdr.frame_index = NextMonotonicSeq();
    FinalizeSentinelHeader(probeHdr);
    assert(ValidateSentinelHeader(probeHdr));

    fsr4_ane::Fsr4AneSentinelHeader dispatchHdr = probeHdr;
    dispatchHdr.flags = kFlagNone;
    dispatchHdr.frame_index = NextMonotonicSeq();
    FinalizeSentinelHeader(dispatchHdr);
    assert(ValidateSentinelHeader(dispatchHdr));
    assert(dispatchHdr.frame_index > probeHdr.frame_index);
    assert(dispatchHdr.frame_index != 1u);

    g_monotonicSeq.store(saved, std::memory_order_relaxed);
}

static void TestScratchPostStemCrossAbiPayload()
{
    struct BucketCase
    {
        uint32_t outW;
        uint32_t outH;
        uint32_t stride;
        uint64_t outOff;
        uint32_t elemFmt;
    };
    const BucketCase cases[] = {
        { 1920u, 1080u, 15392u, 0ull, kScratchFmtFp8E4m3fn },
        { 1920u, 1080u, 15392u, 16684928ull, kScratchFmtInt8 },
        { 2560u, 1440u, 30752u, 0ull, kScratchFmtFp8E4m3fn },
        { 3840u, 2160u, 30752u, 66547328ull, kScratchFmtInt8 },
        { 7680u, 4320u, 61472u, 0ull, kScratchFmtFp8E4m3fn },
        { 7680u, 4320u, 61472u, 265804928ull, kScratchFmtInt8 },
    };

    for (const auto& c : cases)
    {
        fsr4_ane::Fsr4AneSentinelPayload payload {};
        payload.header.mode = kWireModeAuto;
        payload.header.flags = kFlagInputIsBuffer | kFlagOutputIsBuffer | kFlagScratchPostStem;
        payload.header.width = c.outW;
        payload.header.height = c.outH;
        payload.header.in_channels = 16u;
        payload.header.out_channels = 16u;
        payload.header.in_set = 0u;
        payload.header.in_binding_base = 0u;
        payload.header.out_set = 0u;
        payload.header.out_binding_base = 1u;
        payload.header.frame_index = NextMonotonicSeq();
        payload.header.reserved0 = c.stride;
        payload.header.reserved1 = PackScratchReserved1(1u, 1u, c.elemFmt);
        FinalizeSentinelHeader(payload.header);
        assert(ValidateSentinelHeader(payload.header));
        assert(payload.header.reserved0 == c.stride);
        assert(payload.header.reserved1 == fsr4_ane_pack_scratch_reserved1(1u, 1u, c.elemFmt));

        const uint64_t tensorBytes = static_cast<uint64_t>(c.outH / 2u + 2u) * c.stride;
        payload.handles.flags = kExtFlagInIsBuffer | kExtFlagOutIsBuffer;
        payload.handles.in_vk_images[0] = 0x1000000012345678ull;
        payload.handles.in_vk_images[1] = 0ull;
        payload.handles.in_vk_images[2] = tensorBytes;
        payload.handles.out_vk_images[0] = 0x1000000012345678ull;
        payload.handles.out_vk_images[1] = c.outOff;
        payload.handles.out_vk_images[2] = tensorBytes;
        payload.handles.status_vk_buffer = 0x20000000CAFEBABEull;
        payload.handles.status_vk_offset = 0u;
        FinalizeHandlesExt(payload.handles);
        assert(ValidateHandlesExt(payload.handles));

        ::Fsr4AneSentinelHeader layerHdr {};
        std::memcpy(&layerHdr, &payload.header, sizeof(layerHdr));
        Fsr4AneGeometry geom {};
        assert(fsr4_ane_validate_header(&layerHdr, &geom));
        assert(geom.s2d_factor == 1u);
        assert(geom.grid_w == c.outW / 2u && geom.grid_h == c.outH / 2u);
        assert(geom.ane_in_channels == 16u && geom.ane_out_channels == 16u);

        Fsr4AneScratchLayout layout {};
        assert(fsr4_ane_decode_scratch_layout(&layerHdr, &layout));
        assert(layout.s1_w == c.outW / 2u && layout.s1_h == c.outH / 2u);
        assert(layout.pad_x == 1u && layout.pad_y == 1u);
        assert(layout.elem_fmt == c.elemFmt);
        assert(layout.row_stride_bytes == c.stride);

        ::Fsr4AneVkHandlesExt layerExt {};
        std::memcpy(&layerExt, &payload.handles, sizeof(layerExt));
        assert(fsr4_ane_validate_handles_ext(&layerExt));
        assert(layerExt.in_vk_images[0] == 0x1000000012345678ull);
        assert(layerExt.in_vk_images[1] == 0ull);
        assert(layerExt.out_vk_images[1] == c.outOff);
    }

    // Negative checks: invalid in_channels or stride too small must be rejected by both sides
    fsr4_ane::Fsr4AneSentinelHeader bad {};
    bad.mode = kWireModeAuto;
    bad.flags = kFlagInputIsBuffer | kFlagOutputIsBuffer | kFlagScratchPostStem;
    bad.width = 3840u;
    bad.height = 2160u;
    bad.in_channels = 16u;
    bad.out_channels = 16u;
    bad.frame_index = 99u;
    bad.reserved0 = 15392u; // Too small for 4K (needs >= 30752)
    bad.reserved1 = PackScratchReserved1(1u, 1u, kScratchFmtFp8E4m3fn);
    FinalizeSentinelHeader(bad);
    assert(!ValidateSentinelHeader(bad));
    ::Fsr4AneSentinelHeader badLayer {};
    std::memcpy(&badLayer, &bad, sizeof(badLayer));
    assert(!fsr4_ane_validate_header(&badLayer, nullptr));
}

static void TestRealFsr4V07ClassificationAndPostStemInterception()
{
    auto makeFakeBlob = [](const char* name) {
        std::string s(64, '\0');
        s += name;
        s.push_back('\0');
        s.append(32, '\0');
        return s;
    };

    // Verify all 27 real AMD shader names classify accurately
    {
        auto bPre = makeFakeBlob("fsr4_model_v07_fp8_no_scale_prepass");
        auto iPre = InspectShaderBytecode(bPre.data(), bPre.size());
        assert(iPre.isRealFsr4Model && iPre.kind == Fsr4ShaderKind::Prepass && iPre.role == MlPassRole::NonMl);

        auto bP0 = makeFakeBlob("fsr4_model_v07_fp8_no_scale_pass0_post");
        auto iP0 = InspectShaderBytecode(bP0.data(), bP0.size());
        assert(iP0.isRealFsr4Model && iP0.kind == Fsr4ShaderKind::Pass0Post && iP0.role == MlPassRole::NonMl);

        auto bPost = makeFakeBlob("fsr4_model_v07_fp8_no_scale_postpass");
        auto iPost = InspectShaderBytecode(bPost.data(), bPost.size());
        assert(iPost.isRealFsr4Model && iPost.kind == Fsr4ShaderKind::Postpass && iPost.role == MlPassRole::NonMl);

        for (uint32_t p = 1; p <= 12; p++)
        {
            std::string nMain = "fsr4_model_v07_fp8_no_scale_pass" + std::to_string(p);
            std::string nPost = nMain + "_post";
            auto bm = makeFakeBlob(nMain.c_str());
            auto bp = makeFakeBlob(nPost.c_str());
            auto im = InspectShaderBytecode(bm.data(), bm.size());
            auto ip = InspectShaderBytecode(bp.data(), bp.size());
            assert(im.isRealFsr4Model && im.kind == Fsr4ShaderKind::MlPass && im.passIndex == p && !im.isPost);
            assert(ip.isRealFsr4Model && ip.kind == Fsr4ShaderKind::MlPassPost && ip.passIndex == p && ip.isPost);
            assert(im.role != MlPassRole::NonMl && ip.role != MlPassRole::NonMl);
        }
    }

    // Full 27-pass sequence at 4K in Auto mode (must intercept ALL 24 ML passes and emit 1x sentinel at pass12_post!)
    for (AneMode mode : { AneMode::Auto, AneMode::PureANE, AneMode::Hybrid })
    {
        FSR4AneStateMachine sm;
        sm.Configure(mode, 3840u, 2160u, true);
        sm.OnProbeResult(kStatusWordLayerAck, kCapMidCmdBufSplit);
        assert(sm.IsActive());

        const uintptr_t psoPre = 0xA000;
        const uintptr_t psoP0 = 0xA001;
        const uintptr_t psoPost = 0xA0FF;

        auto bPre = makeFakeBlob("fsr4_model_v07_fp8_no_scale_prepass");
        auto iPre = InspectShaderBytecode(bPre.data(), bPre.size());
        iPre.scratchRowStride = 30752u;
        iPre.scratchInOffset = 0ull;
        iPre.scratchElemFmt = kScratchFmtFp8E4m3fn;
        sm.RegisterFsr4ShaderPso(psoPre, iPre);

        auto bP0 = makeFakeBlob("fsr4_model_v07_fp8_no_scale_pass0_post");
        sm.RegisterFsr4ShaderPso(psoP0, InspectShaderBytecode(bP0.data(), bP0.size()));

        std::vector<uintptr_t> mlPsos;
        for (uint32_t p = 1; p <= 12; p++)
        {
            std::string nMain = "fsr4_model_v07_fp8_no_scale_pass" + std::to_string(p);
            std::string nPost = nMain + "_post";
            auto bm = makeFakeBlob(nMain.c_str());
            auto bp = makeFakeBlob(nPost.c_str());
            uintptr_t km = 0xB000 + p * 2;
            uintptr_t kp = 0xB000 + p * 2 + 1;
            sm.RegisterFsr4ShaderPso(km, InspectShaderBytecode(bm.data(), bm.size()));
            sm.RegisterFsr4ShaderPso(kp, InspectShaderBytecode(bp.data(), bp.size()));
            mlPsos.push_back(km);
            mlPsos.push_back(kp);
        }

        auto bPost = makeFakeBlob("fsr4_model_v07_fp8_no_scale_postpass");
        auto iPost = InspectShaderBytecode(bPost.data(), bPost.size());
        iPost.scratchRowStride = 30752u;
        iPost.scratchOutOffset = 66547328ull;
        iPost.scratchElemFmt = kScratchFmtInt8;
        sm.RegisterFsr4ShaderPso(psoPost, iPost);

        assert(sm.IsScratchPostStemMode());
        assert(sm.CountInterceptedPsoSlots() == 24u);
        assert(sm.ScratchLayout().valid);
        assert(sm.ScratchLayout().rowStrideBytes == 30752u);
        assert(sm.ScratchLayout().inOffsetBytes == 0ull);
        assert(sm.ScratchLayout().outOffsetBytes == 66547328ull);
        assert(sm.ScratchLayout().elemFmt == kScratchFmtInt8);

        sm.BeginFrame(sm.CountInterceptedPsoSlots());
        ResourceBindings b {};
        assert(sm.OnDispatch(psoPre, b) == DispatchAction::PassThrough);
        assert(sm.OnDispatch(psoP0, b) == DispatchAction::PassThrough);
        for (size_t i = 0; i + 1 < mlPsos.size(); i++)
            assert(sm.OnDispatch(mlPsos[i], b) == DispatchAction::Suppress);
        assert(sm.OnDispatch(mlPsos.back(), b) == DispatchAction::EmitSentinel);
        assert(sm.OnDispatch(psoPost, b) == DispatchAction::PassThrough);

        const auto& f = sm.LastFrame();
        assert(f.totalDispatches == 27u);
        assert(f.passthroughDispatches == 3u);
        assert(f.suppressedMlDispatches == 24u);
        assert(f.sentinelDispatches == 1u);
    }

    // Safety net: if pass12_post is skipped (e.g. shorter pass sequence), postpass triggers EmitSentinelThenPassThrough
    {
        FSR4AneStateMachine sm;
        sm.Configure(AneMode::Auto, 1920u, 1080u, true);
        sm.OnProbeResult(kStatusWordLayerAck, kCapMidCmdBufSplit);

        auto bPre = makeFakeBlob("fsr4_model_v07_fp8_no_scale_prepass");
        auto bP1 = makeFakeBlob("fsr4_model_v07_fp8_no_scale_pass1");
        auto bP12Post = makeFakeBlob("fsr4_model_v07_fp8_no_scale_pass12_post");
        auto bPost = makeFakeBlob("fsr4_model_v07_fp8_no_scale_postpass");
        sm.RegisterFsr4ShaderPso(0x1, InspectShaderBytecode(bPre.data(), bPre.size()));
        sm.RegisterFsr4ShaderPso(0x2, InspectShaderBytecode(bP1.data(), bP1.size()));
        sm.RegisterFsr4ShaderPso(0x3, InspectShaderBytecode(bP12Post.data(), bP12Post.size()));
        sm.RegisterFsr4ShaderPso(0x4, InspectShaderBytecode(bPost.data(), bPost.size()));

        sm.BeginFrame(sm.CountInterceptedPsoSlots());
        ResourceBindings b {};
        assert(sm.OnDispatch(0x1, b) == DispatchAction::PassThrough);
        assert(sm.OnDispatch(0x2, b) == DispatchAction::Suppress);
        // pass12_post skipped -> postpass triggers safety net!
        assert(sm.OnDispatch(0x4, b) == DispatchAction::EmitSentinelThenPassThrough);
        assert(sm.LastFrame().sentinelDispatches == 1u);
        assert(sm.LastFrame().passthroughDispatches == 2u);
    }
}

static void TestRealAmdDllDxbcInspectionIfPresent()
{
    const char* envPath = std::getenv("FSR4_TEST_DLL");
    if (!envPath || envPath[0] == '\0')
        return;
    const char* paths[] = { envPath };

    size_t totalChecked = 0;
    for (const char* path : paths)
    {
        FILE* f = std::fopen(path, "rb");
        if (!f)
            continue;
        std::fseek(f, 0, SEEK_END);
        const long sz = std::ftell(f);
        std::fseek(f, 0, SEEK_SET);
        std::vector<uint8_t> data(static_cast<size_t>(sz));
        const size_t nread = std::fread(data.data(), 1, data.size(), f);
        std::fclose(f);
        assert(nread == data.size());

        size_t preCnt = 0, p0Cnt = 0, mlCnt = 0, postCnt = 0;
        size_t postNonZeroOff = 0, preFp8 = 0, preInt8 = 0;
        for (size_t off = 0; off + 32 <= data.size(); off++)
        {
            if (data[off] != 'D' || data[off + 1] != 'X' || data[off + 2] != 'B' || data[off + 3] != 'C')
                continue;
            const uint32_t ts = detail::ReadLe32(data.data() + off + 24);
            const uint32_t pc = detail::ReadLe32(data.data() + off + 28);
            if (ts <= 32 || ts > 10000000u || pc == 0 || pc > 32 || off + ts > data.size())
                continue;
            const auto info = InspectShaderBytecode(data.data() + off, ts);
            if (!info.isRealFsr4Model)
                continue;
            totalChecked++;
            if (info.kind == Fsr4ShaderKind::Prepass)
            {
                preCnt++;
                assert(info.role == MlPassRole::NonMl);
                assert(info.scratchRowStride == 15392u || info.scratchRowStride == 30752u ||
                       info.scratchRowStride == 61472u);
                assert(info.scratchInOffset == 0ull);
                if (info.scratchElemFmt == kScratchFmtFp8E4m3fn)
                    preFp8++;
                else if (info.scratchElemFmt == kScratchFmtInt8)
                    preInt8++;
                else
                    assert(false);
            }
            else if (info.kind == Fsr4ShaderKind::Pass0Post)
            {
                p0Cnt++;
                assert(info.role == MlPassRole::NonMl);
                assert(info.scratchRowStride == 15392u || info.scratchRowStride == 30752u ||
                       info.scratchRowStride == 61472u);
            }
            else if (info.kind == Fsr4ShaderKind::Postpass)
            {
                postCnt++;
                assert(info.role == MlPassRole::NonMl);
                assert(info.scratchRowStride == 15392u || info.scratchRowStride == 30752u ||
                       info.scratchRowStride == 61472u);
                if (info.scratchOutOffset != 0ull)
                {
                    postNonZeroOff++;
                    assert((info.scratchRowStride == 15392u && info.scratchOutOffset == 16684928ull) ||
                           (info.scratchRowStride == 30752u && info.scratchOutOffset == 66547328ull) ||
                           (info.scratchRowStride == 61472u && info.scratchOutOffset == 265804928ull));
                }
            }
            else
            {
                mlCnt++;
                assert(info.kind == Fsr4ShaderKind::MlPass || info.kind == Fsr4ShaderKind::MlPassPost);
                assert(info.role != MlPassRole::NonMl);
                assert(info.passIndex >= 1u && info.passIndex <= 12u);
            }
        }
        assert(preCnt > 0 && p0Cnt > 0 && mlCnt > 0 && postCnt > 0);
        std::printf("  Verified real AMD DLL DXBC shaders: prepass=%zu (FP8=%zu INT8=%zu) pass0_post=%zu ml=%zu "
                    "postpass=%zu (nonZeroOutOff=%zu)\n",
                    preCnt, preFp8, preInt8, p0Cnt, mlCnt, postCnt, postNonZeroOff);
    }
    if (totalChecked > 0)
        std::printf("  Total real AMD DXBC FSR 4 shaders verified: %zu\n", totalChecked);
}

static void WriteLe16(std::vector<uint8_t>& buf, size_t off, uint16_t v)
{
    std::memcpy(buf.data() + off, &v, sizeof(v));
}

static void WriteLe32(std::vector<uint8_t>& buf, size_t off, uint32_t v)
{
    std::memcpy(buf.data() + off, &v, sizeof(v));
}

static void WriteLe64(std::vector<uint8_t>& buf, size_t off, uint64_t v)
{
    std::memcpy(buf.data() + off, &v, sizeof(v));
}

static std::vector<uint8_t> BuildSyntheticPe64(uint16_t machine, uint64_t optImageBase, uint64_t chpeVaBase,
                                               bool includeChpe,
                                               const std::vector<std::pair<uint32_t, uint32_t>>& codeMapEntries)
{
    constexpr uint32_t kImageSize = 0x6000u;
    constexpr uint32_t kELfanew = 0x80u;
    constexpr uint32_t kOptSize = 240u; // PE32+ with 16 data directories
    constexpr uint32_t kLoadCfgRva = 0x400u;
    constexpr uint32_t kLoadCfgSize = 0x140u; // 320 bytes (>= 208)
    constexpr uint32_t kChpeMetaRva = 0x600u;
    constexpr uint32_t kCodeMapRva = 0x700u;

    std::vector<uint8_t> img(kImageSize, 0u);
    WriteLe16(img, 0x00u, 0x5A4Du); // MZ
    WriteLe32(img, 0x3Cu, kELfanew);

    // PE signature + IMAGE_FILE_HEADER
    WriteLe32(img, kELfanew + 0u, 0x00004550u); // "PE\0\0"
    WriteLe16(img, kELfanew + 4u, machine);
    WriteLe16(img, kELfanew + 20u, static_cast<uint16_t>(kOptSize));

    // IMAGE_OPTIONAL_HEADER64
    const size_t opt = kELfanew + 24u;
    WriteLe16(img, opt + 0u, 0x020Bu); // PE32+
    WriteLe64(img, opt + 24u, optImageBase);
    WriteLe32(img, opt + 56u, kImageSize);
    WriteLe32(img, opt + 108u, 16u); // NumberOfRvaAndSizes

    if (includeChpe)
    {
        // Load Config directory entry (index 10)
        const size_t loadCfgDir = opt + 112u + 10u * 8u;
        WriteLe32(img, loadCfgDir + 0u, kLoadCfgRva);
        WriteLe32(img, loadCfgDir + 4u, kLoadCfgSize);

        // IMAGE_LOAD_CONFIG_DIRECTORY64
        WriteLe32(img, kLoadCfgRva + 0u, kLoadCfgSize);
        WriteLe64(img, kLoadCfgRva + arm64ec_hook::kLoadConfigChpePtrOffset64, chpeVaBase + kChpeMetaRva);

        // IMAGE_ARM64EC_METADATA
        WriteLe32(img, kChpeMetaRva + 0u, 1u); // Version
        WriteLe32(img, kChpeMetaRva + 4u, kCodeMapRva);
        WriteLe32(img, kChpeMetaRva + 8u, static_cast<uint32_t>(codeMapEntries.size()));

        for (size_t i = 0; i < codeMapEntries.size(); ++i)
        {
            WriteLe32(img, kCodeMapRva + i * 8u + 0u, codeMapEntries[i].first);
            WriteLe32(img, kCodeMapRva + i * 8u + 4u, codeMapEntries[i].second);
        }
    }

    return img;
}

static void TestArm64EcPeCodeMapParser()
{
    using namespace arm64ec_hook;

    // 1. x86_64 PE (Machine == 0x8664): never treated as ARM64 native code
    {
        const auto x64Pe = BuildSyntheticPe64(kPeMachineAmd64, 0x180000000ULL, 0x180000000ULL, false, {});
        const auto info = ParsePeImageCodeMap(x64Pe.data(), x64Pe.size(), 0x180000000ULL);
        assert(info.validPe);
        assert(info.machine == kPeMachineAmd64);
        assert(!info.isArm64Module);
        assert(!IsRvaArm64NativeCode(info, 0x1000u));
        assert(!IsRvaArm64NativeCode(info, 0x2000u));
    }

    // 2. ARM64EC PE (Machine == 0xAA64) with CHPE CodeMap (relocated runtimeBase != optImageBase)
    {
        // Unsorted CodeMap entries to verify sorting + binary search:
        //   0x4000..0x4020: AMD64 FFS (type 2)
        //   0x1000..0x1400: ARM64 native (type 0)
        //   0x2000..0x2100: AMD64 FFS (type 2)
        //   0x3000..0x3800: ARM64EC (type 1)
        const std::vector<std::pair<uint32_t, uint32_t>> entries = {
            { 0x4000u | kCodeMapTypeAmd64, 0x20u },
            { 0x1000u | kCodeMapTypeArm64, 0x400u },
            { 0x2000u | kCodeMapTypeAmd64, 0x100u },
            { 0x3000u | kCodeMapTypeArm64Ec, 0x800u },
        };

        constexpr uint64_t kOptBase = 0x180000000ULL;
        constexpr uint64_t kRelocBase = 0x7FF900000000ULL;
        const auto arm64EcReloc = BuildSyntheticPe64(kPeMachineArm64, kOptBase, kRelocBase, true, entries);
        const auto info = ParsePeImageCodeMap(arm64EcReloc.data(), arm64EcReloc.size(), kRelocBase);

        assert(info.validPe);
        assert(info.machine == kPeMachineArm64);
        assert(info.isArm64Module);
        assert(info.amd64Ranges.size() == 2u);

        // ARM64 (type 0) -> unsafe (true)
        assert(IsRvaArm64NativeCode(info, 0x1000u));
        assert(IsRvaArm64NativeCode(info, 0x1200u));
        assert(IsRvaArm64NativeCode(info, 0x13FFu));

        // AMD64 FFS (type 2) -> safe (false)
        assert(!IsRvaArm64NativeCode(info, 0x2000u));
        assert(!IsRvaArm64NativeCode(info, 0x2080u));
        assert(!IsRvaArm64NativeCode(info, 0x20FFu));
        assert(IsRvaArm64NativeCode(info, 0x2100u)); // exclusive end

        // Unmapped gap -> conservative unsafe (true)
        assert(IsRvaArm64NativeCode(info, 0x2500u));

        // ARM64EC (type 1) -> unsafe (true)
        assert(IsRvaArm64NativeCode(info, 0x3000u));
        assert(IsRvaArm64NativeCode(info, 0x37FFu));

        // Second AMD64 FFS range -> safe (false)
        assert(!IsRvaArm64NativeCode(info, 0x4000u));
        assert(!IsRvaArm64NativeCode(info, 0x401Fu));
        assert(IsRvaArm64NativeCode(info, 0x4020u));

        // Also test unrelocated preferred ImageBase fallback (runtimeBase == 0)
        const auto arm64EcUnreloc = BuildSyntheticPe64(kPeMachineArm64Ec, kOptBase, kOptBase, true, entries);
        const auto infoUnreloc = ParsePeImageCodeMap(arm64EcUnreloc.data(), arm64EcUnreloc.size(), 0u);
        assert(infoUnreloc.validPe);
        assert(infoUnreloc.machine == kPeMachineArm64Ec);
        assert(infoUnreloc.isArm64Module);
        assert(!IsRvaArm64NativeCode(infoUnreloc, 0x2000u));
        assert(IsRvaArm64NativeCode(infoUnreloc, 0x3000u));
    }

    // 3. ARM64 PE without CHPE metadata -> conservatively treats all RVAs as ARM64 native code
    {
        const auto arm64NoChpe = BuildSyntheticPe64(kPeMachineArm64, 0x180000000ULL, 0x180000000ULL, false, {});
        const auto info = ParsePeImageCodeMap(arm64NoChpe.data(), arm64NoChpe.size(), 0x180000000ULL);
        assert(info.validPe);
        assert(info.isArm64Module);
        assert(info.amd64Ranges.empty());
        assert(IsRvaArm64NativeCode(info, 0x1000u));
        assert(IsRvaArm64NativeCode(info, 0x2000u));
    }

    // 4. Truncated / invalid buffers must never crash
    {
        const std::vector<uint8_t> junk(32u, 0xCCu);
        const auto info = ParsePeImageCodeMap(junk.data(), junk.size());
        assert(!info.validPe);
        assert(!info.isArm64Module);
        assert(!IsRvaArm64NativeCode(info, 0x1000u));
    }

    // 5. Optional real OptiScaler.dll PE check if OPTISCALER_TEST_DLL is set
    {
        const char* dllPath = std::getenv("OPTISCALER_TEST_DLL");
        if (dllPath && dllPath[0] != '\0')
        if (std::FILE* fp = std::fopen(dllPath, "rb"))
        {
            std::vector<uint8_t> hdr(4096u, 0u);
            const size_t n = std::fread(hdr.data(), 1, hdr.size(), fp);
            std::fclose(fp);
            assert(n >= 512u);
            const auto info = ParsePeImageCodeMap(hdr.data(), n);
            assert(info.validPe);
            assert(info.machine == kPeMachineAmd64);
            assert(!info.isArm64Module);
            assert(!IsRvaArm64NativeCode(info, 0x1000u));
            std::printf("  Verified real OptiScaler.dll PE header: Machine=0x%04X (isArm64Module=%d)\n", info.machine,
                        info.isArm64Module ? 1 : 0);
        }
    }
}

static void TestOvernightIqFormatLiteRefusalAndPresetAbi()
{
    auto makeFakeBlob = [](const char* name) {
        std::string s(64, '\0');
        s += name;
        s.push_back('\0');
        s.append(32, '\0');
        return s;
    };

    // 1. Preset-aware reserved1 ABI byte-exact match with fsr4_ane_protocol.h (presets 0..5 + legacy + negatives)
    for (uint32_t p = 0u; p <= kPresetMax; ++p)
    {
        fsr4_ane::Fsr4AneSentinelHeader hdr {};
        hdr.mode = kWireModeAuto;
        hdr.flags = kFlagInputIsBuffer | kFlagOutputIsBuffer | kFlagScratchPostStem;
        hdr.width = 1920u;
        hdr.height = 1080u;
        hdr.in_channels = 16u;
        hdr.out_channels = 16u;
        hdr.frame_index = NextMonotonicSeq();
        hdr.reserved0 = 15392u;
        hdr.reserved1 = PackScratchReserved1Preset(1u, 1u, kScratchFmtFp8E4m3fn, true, p);
        FinalizeSentinelHeader(hdr);
        assert(ValidateSentinelHeader(hdr));
        assert(hdr.reserved1 == fsr4_ane_pack_scratch_reserved1_preset(1u, 1u, FSR4_ANE_SCRATCH_FMT_FP8_E4M3FN, true, p));

        uint32_t decodedPreset = 99u;
        assert(ExtractScratchPreset(hdr, decodedPreset) && decodedPreset == p);

        ::Fsr4AneSentinelHeader cHdr {};
        std::memcpy(&cHdr, &hdr, sizeof(cHdr));
        assert(fsr4_ane_validate_header(&cHdr, nullptr));
        uint32_t cPreset = 99u;
        assert(fsr4_ane_header_extract_preset(&cHdr, &cPreset) && cPreset == p);
    }

    // Invalid preset (>5) or reserved top bits must be rejected identically by both sides
    {
        fsr4_ane::Fsr4AneSentinelHeader bad {};
        bad.mode = kWireModeAuto;
        bad.flags = kFlagInputIsBuffer | kFlagOutputIsBuffer | kFlagScratchPostStem;
        bad.width = 1920u;
        bad.height = 1080u;
        bad.in_channels = 16u;
        bad.out_channels = 16u;
        bad.frame_index = NextMonotonicSeq();
        bad.reserved0 = 15392u;
        bad.reserved1 = ((kScratchPresetValidBit | 6u) << 24) | PackScratchReserved1(1u, 1u, kScratchFmtFp8E4m3fn);
        FinalizeSentinelHeader(bad);
        assert(!ValidateSentinelHeader(bad));
        ::Fsr4AneSentinelHeader cBad {};
        std::memcpy(&cBad, &bad, sizeof(cBad));
        assert(!fsr4_ane_validate_header(&cBad, nullptr));
    }

    // 2. Symbol-name format classification must NEVER fall back to INT8 for _fp8_ shaders
    {
        auto bFp8 = makeFakeBlob("fsr4_model_v07_fp8_no_scale_prepass");
        auto iFp8 = InspectShaderBytecode(bFp8.data(), bFp8.size());
        assert(iFp8.hasExplicitElemFmt && iFp8.scratchElemFmt == kScratchFmtFp8E4m3fn && !iFp8.isLiteModel);

        auto bInt8 = makeFakeBlob("fsr4_model_v07_int8_no_scale_prepass");
        auto iInt8 = InspectShaderBytecode(bInt8.data(), bInt8.size());
        assert(iInt8.hasExplicitElemFmt && iInt8.scratchElemFmt == kScratchFmtInt8 && !iInt8.isLiteModel);

        auto bFp16 = makeFakeBlob("fsr4_model_v07_fp16_no_scale_prepass");
        auto iFp16 = InspectShaderBytecode(bFp16.data(), bFp16.size());
        assert(iFp16.hasExplicitElemFmt && iFp16.scratchElemFmt == kScratchFmtFp16 && !iFp16.isLiteModel);

        auto bLite = makeFakeBlob("fsr4_model_v07_int8_lite_prepass");
        auto iLite = InspectShaderBytecode(bLite.data(), bLite.size());
        assert(iLite.isLiteModel);
    }

    // 3. Authoritative SetActiveModel(FP8) prevents heuristic clobbering to INT8
    {
        FSR4AneStateMachine sm;
        sm.Configure(AneMode::Auto, 1920u, 1080u, true);
        sm.OnProbeResult(kStatusWordLayerAck, kCapMidCmdBufSplit);
        sm.SetActiveModel(AneModelVariant::FP8);

        auto bPre = makeFakeBlob("fsr4_model_v07_fp8_no_scale_prepass");
        auto iPre = InspectShaderBytecode(bPre.data(), bPre.size());
        iPre.scratchRowStride = 15392u;
        iPre.scratchElemFmt = kScratchFmtInt8; // simulated noisy heuristic
        sm.RegisterFsr4ShaderPso(0x10, iPre);
        assert(sm.ScratchLayout().elemFmt == kScratchFmtFp8E4m3fn);
    }

    // 4. INT8_Lite refusal via SetActiveModel OR postpass isLiteModel -> zero interception (passthrough)
    for (int mode = 0; mode < 2; ++mode)
    {
        FSR4AneStateMachine sm;
        sm.Configure(AneMode::Auto, 1920u, 1080u, true);
        sm.OnProbeResult(kStatusWordLayerAck, kCapMidCmdBufSplit);
        if (mode == 0)
            sm.SetActiveModel(AneModelVariant::INT8_Lite);

        auto bPre = makeFakeBlob("fsr4_model_v07_fp8_no_scale_prepass");
        auto bP1 = makeFakeBlob("fsr4_model_v07_fp8_no_scale_pass1");
        auto bPost = makeFakeBlob("fsr4_model_v07_fp8_no_scale_postpass");
        auto iPost = InspectShaderBytecode(bPost.data(), bPost.size());
        if (mode == 1)
            iPost.isLiteModel = true;

        sm.RegisterFsr4ShaderPso(0x1, InspectShaderBytecode(bPre.data(), bPre.size()));
        sm.RegisterFsr4ShaderPso(0x2, InspectShaderBytecode(bP1.data(), bP1.size()));
        sm.RegisterFsr4ShaderPso(0x3, iPost);

        assert(sm.IsUnsupportedLiteModel());
        assert(sm.CountInterceptedPsoSlots() == 0u);
        assert(!sm.ShouldInterceptRole(MlPassRole::MlScale1));
        assert(!sm.ShouldInterceptRole(MlPassRole::MlScale2Up));

        sm.BeginFrame(sm.CountInterceptedPsoSlots());
        ResourceBindings b {};
        assert(sm.OnDispatch(0x1, b) == DispatchAction::PassThrough);
        assert(sm.OnDispatch(0x2, b) == DispatchAction::PassThrough);
        assert(sm.OnDispatch(0x3, b) == DispatchAction::PassThrough);
        assert(sm.LastFrame().sentinelDispatches == 0u);
        assert(sm.LastFrame().suppressedMlDispatches == 0u);
    }
}

static void TestArm64EcSafeIatLookup()
{
    using namespace arm64ec_hook;

    auto addImportTable = [](std::vector<uint8_t>& img, uint32_t eLfanew)
    {
        const uint32_t optOff = eLfanew + 24u;
        // DataDirectory[1] = Import Directory at opt + 120
        const uint32_t kImportDirRva = 0x2000u;
        const uint32_t kDllNameRva = 0x2100u;
        const uint32_t kIntRva = 0x2200u;
        const uint32_t kIatRva = 0x2300u;
        const uint32_t kByNameRva = 0x2400u;

        if (img.size() < 0x3000u)
            img.resize(0x3000u, 0u);
        WriteLe32(img, optOff + 56u, static_cast<uint32_t>(img.size())); // SizeOfImage
        WriteLe32(img, optOff + 120u, kImportDirRva);
        WriteLe32(img, optOff + 124u, 40u);

        // IMAGE_IMPORT_DESCRIPTOR[0]
        WriteLe32(img, kImportDirRva + 0u, kIntRva);
        WriteLe32(img, kImportDirRva + 12u, kDllNameRva);
        WriteLe32(img, kImportDirRva + 16u, kIatRva);

        // DLL name (mixed case to test case-insensitive match)
        const char* dllName = "GDI32.DLL";
        std::memcpy(img.data() + kDllNameRva, dllName, std::strlen(dllName) + 1u);

        // INT[0] = ordinal import (must be skipped), INT[1] = by-name D3DKMTQueryAdapterInfo, INT[2] = 0
        WriteLe64(img, kIntRva + 0u, (1ULL << 63) | 42ULL);
        WriteLe64(img, kIntRva + 8u, kByNameRva);
        WriteLe64(img, kIntRva + 16u, 0ULL);

        // IMAGE_IMPORT_BY_NAME: Hint(2) + Name
        WriteLe16(img, kByNameRva, 0u);
        const char* fnName = "D3DKMTQueryAdapterInfo";
        std::memcpy(img.data() + kByNameRva + 2u, fnName, std::strlen(fnName) + 1u);
    };

    const auto alwaysReadable = [](const uint8_t*, size_t) { return true; };

    // 1. Pure x86_64 module: locates IAT slot at 0x2308 (index 1 after skipped ordinal)
    {
        auto x64Pe = BuildSyntheticPe64(kPeMachineAmd64, 0x180000000ULL, 0x180000000ULL, false, {});
        addImportTable(x64Pe, 0x80u);
        const uint32_t slotRva = FindPeImportSlotRvaChecked(
            x64Pe.data(), x64Pe.size(), 0x180000000ULL, "gdi32.dll", "D3DKMTQueryAdapterInfo", alwaysReadable);
        assert(slotRva == 0x2308u);

        // Non-existent function returns 0
        assert(FindPeImportSlotRvaChecked(x64Pe.data(), x64Pe.size(), 0x180000000ULL, "gdi32.dll", "DoesNotExist",
                                          alwaysReadable) == 0u);
    }

    // 2. ARM64X module (Machine rewritten to 0x8664, CHPE has ARM64 range): MUST refuse (return 0)
    {
        auto arm64xPe =
            BuildSyntheticPe64(kPeMachineAmd64, 0x180000000ULL, 0x180000000ULL, true, { { 0x1000u | 0u, 0x400u } });
        addImportTable(arm64xPe, 0x80u);
        const uint32_t slotRva = FindPeImportSlotRvaChecked(
            arm64xPe.data(), arm64xPe.size(), 0x180000000ULL, "gdi32.dll", "D3DKMTQueryAdapterInfo", alwaysReadable);
        assert(slotRva == 0u);
    }

    // 3. ARM64EC module (Machine == 0xA641): MUST refuse (return 0)
    {
        auto arm64ecPe = BuildSyntheticPe64(kPeMachineArm64Ec, 0x180000000ULL, 0x180000000ULL, false, {});
        addImportTable(arm64ecPe, 0x80u);
        const uint32_t slotRva = FindPeImportSlotRvaChecked(
            arm64ecPe.data(), arm64ecPe.size(), 0x180000000ULL, "gdi32.dll", "D3DKMTQueryAdapterInfo", alwaysReadable);
        assert(slotRva == 0u);
    }
}

int main()
{
    TestUnifiedCanonicalAbiMatchC1();
    TestHandlesExtCanonicalAbiMatch();
    TestAutoModeResolutionSelection();
    TestPureAneFullUnetInterception();
    TestHybridModeKeepsScale1OnGpu();
    TestQuarantineAndFsr31Fallback();
    TestH1ProbeRequiresMidCmdBufSplitCap();
    TestMonotonicProbeAndDispatchSequence();
    TestScratchPostStemCrossAbiPayload();
    TestRealFsr4V07ClassificationAndPostStemInterception();
    TestRealAmdDllDxbcInspectionIfPresent();
    TestArm64EcPeCodeMapParser();
    TestOvernightIqFormatLiteRefusalAndPresetAbi();
    TestArm64EcSafeIatLookup();
    std::puts("ALL FSR4-ANE STATE MACHINE + C1/HNDL/H1/M3/SCRATCH_POST_STEM/DXIL/ARM64EC/IQ-PRESET/IAT TESTS PASSED (14/14)");
    return 0;
}
