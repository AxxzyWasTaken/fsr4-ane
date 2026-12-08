// SPDX-License-Identifier: MIT
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace fsr4_ane
{

// Shared canonical binary ABI between OptiScaler (x86_64 Windows PE / DX12 via vkd3d-proton),
// fsr4-ane-hybrid, and VK_LAYER_AURORA_fsr4_ane (native aarch64 Linux Vulkan layer on Borealis).
//
// Wire layout matches fsr4_ane_protocol.h (Fsr4AneSentinelHeader + optional Fsr4AneVkHandlesExt):
//   - Emitted via 40x 32-bit DX12 Root Constants (register b0, root param 0):
//       64-byte Fsr4AneSentinelHeader (16 DWORDs) + 96-byte Fsr4AneVkHandlesExt (24 DWORDs) = 160 bytes.
//   - Followed immediately by vkCmdDispatch(1, 1, 1) at the end of the command buffer.
inline constexpr uint32_t kMagic           = 0x46535234u; // 'FSR4'
inline constexpr uint32_t kMagicEx         = 0x414E4531u; // 'ANE1'
inline constexpr uint16_t kProtocolVersion = 1u;

// Optional 96-byte direct Vulkan handle extension block ('HNDL')
inline constexpr uint32_t kExtMagic                   = 0x484E444Cu; // 'HNDL'
inline constexpr uint16_t kExtVersion                 = 1u;
inline constexpr uint16_t kExtFlagInIsBuffer          = 1u << 0;
inline constexpr uint16_t kExtFlagOutIsBuffer         = 1u << 1;
inline constexpr uint16_t kExtFlagInLayoutShaderRead  = 1u << 2; // Direct input images are SHADER_READ_ONLY_OPTIMAL (default: GENERAL)
inline constexpr uint16_t kExtFlagPerSlotFormats      = 1u << 3; // in_vk_format/out_vk_format pack slot0 (lo16) | slot1 (hi16)
inline constexpr uint16_t kExtFlagKnownMask           = (1u << 4) - 1u;

inline constexpr uint32_t kRowAlignBytes   = 64u;
inline constexpr uint32_t kMaxDim          = 8192u;
inline constexpr uint32_t kMaxChannels     = 256u;

// Debug marker labels emitted around the sentinel dispatch for capture/trace readability.
inline constexpr const char* kSentinelDebugMarker = "AURORA_FSR4_ANE_DISPATCH";
inline constexpr const char* kProbeDebugMarker    = "AURORA_FSR4_ANE_PROBE";

// Environment variables negotiated across Wine/FEX into the Windows PE domain.
inline constexpr const char* kEnvEnableLayer = "ENABLE_AURORA_FSR4_ANE";
inline constexpr const char* kEnvLayerReady  = "AURORA_FSR4_ANE_READY";

// Canonical wire execution modes (identical to Fsr4AneMode in fsr4_ane_protocol.h).
enum WireMode : uint16_t
{
    kWireModeAuto         = 0u, // AUTO: layer chooses best path (Pure ANE or Hybrid)
    kWireModePureAne      = 1u, // PURE_ANE: full U-Net on ANE (2x2 S2D pack + D2S unpack)
    kWireModeHybridScale1 = 2u, // HYBRID_SCALE1: Scale 1 on GPU; Scale 2+3 planar buffer on ANE
    kWireModeHybridTile   = 3u, // HYBRID_TILE: tiled sub-region S2D/D2S offload on ANE
    kWireModeMax          = 3u,
};

// User-facing configuration mode exposed in OptiScaler.ini ([FSR] Fsr4AneMode) and ImGui menu.
enum class AneMode : uint32_t
{
    Off     = 0,
    Auto    = 1, // PureANE <= 1080p, Hybrid > 1080p; falls back to FSR 3.1 if ANE unavailable
    PureANE = 2, // Offload full FSR 4 U-Net (pass0..pass13) to ANE
    Hybrid  = 3, // Keep Scale 1 on Borealis GPU; offload Scale 2 + Bottleneck + Decoder 2 to ANE
    Count
};

// Map user-facing OptiScaler AneMode to the canonical wire Fsr4AneMode enum.
constexpr uint16_t ToWireMode(AneMode mode)
{
    switch (mode)
    {
    case AneMode::PureANE:
        return kWireModePureAne;
    case AneMode::Hybrid:
        return kWireModeHybridScale1;
    case AneMode::Auto:
    case AneMode::Off:
    default:
        return kWireModeAuto;
    }
}

// Runtime health and lifecycle state reported to OptiScaler menu and fallback watchdog.
enum class AneStatus : uint32_t
{
    Uninitialized = 0,
    Probing       = 1,
    Active        = 2,
    Unavailable   = 3, // No /dev/accel/accel0 or VK_LAYER_AURORA_fsr4_ane absent
    Quarantined   = 4, // ANE fence timeout / fatal error; surfaces quarantined for session
    FallbackFsr31 = 5, // Cleanly switched back to native Borealis FSR 3.1
};

// Status words written into StatusBuf (root UAV u4) by the sentinel shader or Vulkan layer.
enum StatusWord : uint32_t
{
    kStatusWordUnknown     = 0x00000000u,
    kStatusWordNoLayer     = 0xDEAD0001u, // Sentinel HLSL ran on GPU without layer interception
    kStatusWordLayerAck    = 0x414E454Fu, // "OENA" - layer acknowledged probe
    kStatusWordLayerOk     = 0x4F4B414Eu, // "NAKO" - layer executed frame cleanly
    kStatusWordQuarantined = 0xBAD0A11Eu,
};

// Capability bits written into StatusBuf[1] by VK_LAYER_AURORA_fsr4_ane on probe/frame ack.
enum CapabilityBits : uint32_t
{
    kCapNone           = 0u,
    kCapMidCmdBufSplit = 1u << 0, // Layer supports transparent cmd_pre -> ANE -> cmd_post split
    kCapHybridGpu      = 1u << 1, // Layer supports Borealis FP16 hybrid/GPU fallback
    kCapHybridCmat     = 1u << 2, // Borealis G17P cooperative-matrix 8x8 active
};

// Canonical wire header flags (identical to FSR4_ANE_FLAG_* in fsr4_ane_protocol.h).
enum SentinelFlags : uint32_t
{
    kFlagNone            = 0u,
    kFlagInputIsBuffer   = 1u << 0, // Inputs bound as storage buffer (e.g. root SRV t4)
    kFlagOutputIsBuffer  = 1u << 1, // Outputs bound as storage buffer (e.g. root UAV u5)
    kFlagLayoutDcr       = 1u << 2, // Phase-major S2D/D2S (default: CRD)
    kFlagBufferFp32      = 1u << 3, // Hybrid buffer uses FP32 instead of FP16
    kFlagDedicatedCmdBuf = 1u << 4, // CmdBuf contains only sentinel ML work
    kFlagPassthroughHint = 1u << 5, // Caller requests passthrough for this frame
    kFlagResetHistory    = 1u << 6, // Discontinuity / resolution reset hint
    kFlagProbeOnly       = 1u << 7, // Lightweight layer handshake (no ANE execution)
    kFlagScratchPostStem = 1u << 8, // Real-game ScratchBuffer post-stem (pass1..pass12, 16->16 @ H/2 x W/2)
    kFlagKnownMask       = (1u << 9) - 1u,
};

// ScratchBuffer element formats packed in reserved1[23:16] when kFlagScratchPostStem is set
// (identical to FSR4_ANE_SCRATCH_FMT_* in fsr4_ane_protocol.h).
enum ScratchElemFormat : uint32_t
{
    kScratchFmtFp8E4m3fn = 0u, // OCP FP8 E4M3FN (1 byte/elem, 16 bytes/pixel)
    kScratchFmtFp16      = 1u, // IEEE FP16 (2 bytes/elem, 32 bytes/pixel)
    kScratchFmtInt8      = 2u, // Signed INT8 (1 byte/elem, 16 bytes/pixel)
    kScratchFmtMax       = 2u,
};

// Optional FSR 4 quality preset tag in reserved1[31:24] when kFlagScratchPostStem is set
// (identical to FSR4_ANE_PRESET_MAX / FSR4_ANE_SCRATCH_PRESET_VALID_BIT in fsr4_ane_protocol.h):
//   0x00          : legacy / unspecified preset
//   0x80 | preset : explicit preset in 0..5 (bits [30:27] must be 0)
inline constexpr uint32_t kPresetMax              = 5u;
inline constexpr uint32_t kScratchPresetValidBit  = 0x80u;

constexpr uint32_t PackScratchReserved1(uint32_t padX, uint32_t padY, uint32_t elemFmt)
{
    return (padX & 0xFFu) | ((padY & 0xFFu) << 8) | ((elemFmt & 0xFFu) << 16);
}

constexpr uint32_t PackScratchReserved1Preset(uint32_t padX, uint32_t padY, uint32_t elemFmt,
                                              bool hasPreset, uint32_t preset)
{
    const uint32_t top = (hasPreset && preset <= kPresetMax) ? (kScratchPresetValidBit | (preset & 0x07u)) : 0u;
    return PackScratchReserved1(padX, padY, elemFmt) | (top << 24);
}

// Model variant enum aligned with OptiScaler FSR4Model / fsr4_extract.py.
enum class AneModelVariant : uint32_t
{
    Unknown    = 0,
    FP8        = 1,
    INT8       = 2,
    INT8_RDNA2 = 3,
    INT8_Lite  = 4,
};

// Exact 64-byte canonical sentinel header pushed via 16x 32-bit DX12 Root Constants
// (register b0, root param 0) -> vkd3d-proton vkCmdPushConstants(offset=0, size=64).
//
// Matches struct Fsr4AneSentinelHeader in fsr4_ane_protocol.h byte-for-byte.
struct Fsr4AneSentinelHeader
{
    uint32_t magic;            // 0x00: kMagic ('FSR4')
    uint32_t magic_ex;         // 0x04: kMagicEx ('ANE1')
    uint16_t version;          // 0x08: kProtocolVersion (1)
    uint16_t mode;             // 0x0A: WireMode (0=AUTO, 1=PURE_ANE, 2=HYBRID_SCALE1, 3=HYBRID_TILE)
    uint32_t flags;            // 0x0C: SentinelFlags bitmask

    uint32_t width;            // 0x10: Full output width W (PURE_ANE/TILE) or grid Wg (HYBRID_SCALE1)
    uint32_t height;           // 0x14: Full output height H (PURE_ANE/TILE) or grid Hg (HYBRID_SCALE1)

    uint16_t in_channels;      // 0x18: Logical input channels (7 for S2D -> 28 ANE ch; Cin for planar)
    uint16_t out_channels;     // 0x1A: Logical output channels (8 for D2S -> 32 ANE ch; Cout for planar)

    uint16_t tile_x;           // 0x1C: Tile X origin in full pixels (HYBRID_TILE, else 0)
    uint16_t tile_y;           // 0x1E: Tile Y origin in full pixels (HYBRID_TILE, else 0)
    uint16_t tile_w;           // 0x20: Tile width in full pixels (HYBRID_TILE, else 0)
    uint16_t tile_h;           // 0x22: Tile height in full pixels (HYBRID_TILE, else 0)

    uint32_t model_hash_lo;    // 0x24: Low 32 bits of model/DLL cache hash (0 = default)
    uint32_t model_hash_hi;    // 0x28: High 32 bits of model/DLL cache hash (0 = default)

    uint8_t  in_set;           // 0x2C: Descriptor set index for input bindings (default 0)
    uint8_t  in_binding_base;  // 0x2D: Starting binding for input(s) (default 0)
    uint8_t  out_set;          // 0x2E: Descriptor set index for output bindings (default 0)
    uint8_t  out_binding_base; // 0x2F: Starting binding for output(s) (default 2/4 for textures, 1 for buf)

    uint32_t frame_index;      // 0x30: Monotonic caller frame counter
    uint32_t reserved0;        // 0x34: Must be 0 (or scratch_row_stride_bytes when kFlagScratchPostStem)
    uint32_t reserved1;        // 0x38: Must be 0 (or pad_x | pad_y<<8 | elem_fmt<<16 when kFlagScratchPostStem)
    uint32_t checksum;         // 0x3C: FNV-1a 32-bit over bytes [0..59]
};

static_assert(sizeof(Fsr4AneSentinelHeader) == 64, "Fsr4AneSentinelHeader must be exactly 64 bytes");
static_assert(offsetof(Fsr4AneSentinelHeader, magic) == 0, "magic offset mismatch");
static_assert(offsetof(Fsr4AneSentinelHeader, magic_ex) == 4, "magic_ex offset mismatch");
static_assert(offsetof(Fsr4AneSentinelHeader, version) == 8, "version offset mismatch");
static_assert(offsetof(Fsr4AneSentinelHeader, mode) == 10, "mode offset mismatch");
static_assert(offsetof(Fsr4AneSentinelHeader, flags) == 12, "flags offset mismatch");
static_assert(offsetof(Fsr4AneSentinelHeader, width) == 16, "width offset mismatch");
static_assert(offsetof(Fsr4AneSentinelHeader, height) == 20, "height offset mismatch");
static_assert(offsetof(Fsr4AneSentinelHeader, in_channels) == 24, "in_channels offset mismatch");
static_assert(offsetof(Fsr4AneSentinelHeader, out_channels) == 26, "out_channels offset mismatch");
static_assert(offsetof(Fsr4AneSentinelHeader, tile_x) == 28, "tile_x offset mismatch");
static_assert(offsetof(Fsr4AneSentinelHeader, tile_w) == 32, "tile_w offset mismatch");
static_assert(offsetof(Fsr4AneSentinelHeader, model_hash_lo) == 36, "model_hash_lo offset mismatch");
static_assert(offsetof(Fsr4AneSentinelHeader, model_hash_hi) == 40, "model_hash_hi offset mismatch");
static_assert(offsetof(Fsr4AneSentinelHeader, in_set) == 44, "in_set offset mismatch");
static_assert(offsetof(Fsr4AneSentinelHeader, frame_index) == 48, "frame_index offset mismatch");
static_assert(offsetof(Fsr4AneSentinelHeader, checksum) == 60, "checksum offset mismatch");

// Backwards-compatible alias for OptiScaler callers
using FSR4AneDispatchDesc = Fsr4AneSentinelHeader;

// Optional 96-byte direct Vulkan handle extension block matching Fsr4AneVkHandlesExt
// in fsr4_ane_protocol.h byte-for-byte.
struct Fsr4AneVkHandlesExt
{
    uint32_t magic;            // 0x00: kExtMagic ('HNDL')
    uint16_t version;          // 0x04: kExtVersion (1)
    uint16_t flags;            // 0x06: kExtFlag* bitmask
    uint64_t in_vk_images[4];  // 0x08: Native VkImage handles (or [0]=VkBuffer,[1]=off,[2]=range)
    uint64_t out_vk_images[4]; // 0x28: Native VkImage handles (or [0]=VkBuffer,[1]=off,[2]=range)
    uint64_t status_vk_buffer; // 0x48: Native VkBuffer handle for StatusBuf (0 = unused)
    uint32_t in_vk_format;     // 0x50: Optional VkFormat for input images (0 = lookup from vkCreateImage)
    uint32_t out_vk_format;    // 0x54: Optional VkFormat for output images (0 = lookup from vkCreateImage)
    uint32_t status_vk_offset; // 0x58: Byte offset into status_vk_buffer
    uint32_t checksum;         // 0x5C: FNV-1a 32-bit over bytes [0..91]
};

static_assert(sizeof(Fsr4AneVkHandlesExt) == 96, "Fsr4AneVkHandlesExt must be exactly 96 bytes");
static_assert(offsetof(Fsr4AneVkHandlesExt, magic) == 0, "ext magic offset mismatch");
static_assert(offsetof(Fsr4AneVkHandlesExt, version) == 4, "ext version offset mismatch");
static_assert(offsetof(Fsr4AneVkHandlesExt, flags) == 6, "ext flags offset mismatch");
static_assert(offsetof(Fsr4AneVkHandlesExt, in_vk_images) == 8, "ext in_vk_images offset mismatch");
static_assert(offsetof(Fsr4AneVkHandlesExt, out_vk_images) == 40, "ext out_vk_images offset mismatch");
static_assert(offsetof(Fsr4AneVkHandlesExt, status_vk_buffer) == 72, "ext status_vk_buffer offset mismatch");
static_assert(offsetof(Fsr4AneVkHandlesExt, in_vk_format) == 80, "ext in_vk_format offset mismatch");
static_assert(offsetof(Fsr4AneVkHandlesExt, out_vk_format) == 84, "ext out_vk_format offset mismatch");
static_assert(offsetof(Fsr4AneVkHandlesExt, status_vk_offset) == 88, "ext status_vk_offset offset mismatch");
static_assert(offsetof(Fsr4AneVkHandlesExt, checksum) == 92, "ext checksum offset mismatch");

// Combined 160-byte (40-DWORD) root-constant payload pushed to b0
struct Fsr4AneSentinelPayload
{
    Fsr4AneSentinelHeader header;
    Fsr4AneVkHandlesExt handles;
};

static_assert(sizeof(Fsr4AneSentinelPayload) == 160, "Fsr4AneSentinelPayload must be 160 bytes");

inline uint32_t Fnv1a32(const void* data, size_t len)
{
    const auto* p = static_cast<const uint8_t*>(data);
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < len; ++i)
    {
        h ^= static_cast<uint32_t>(p[i]);
        h *= 16777619u;
    }
    return h;
}

inline uint32_t ComputeHeaderChecksum(const Fsr4AneSentinelHeader& hdr)
{
    return Fnv1a32(&hdr, offsetof(Fsr4AneSentinelHeader, checksum));
}

inline void FinalizeSentinelHeader(Fsr4AneSentinelHeader& hdr)
{
    hdr.magic = kMagic;
    hdr.magic_ex = kMagicEx;
    hdr.version = kProtocolVersion;
    if ((hdr.flags & kFlagScratchPostStem) == 0u)
    {
        hdr.reserved0 = 0u;
        hdr.reserved1 = 0u;
    }
    hdr.checksum = ComputeHeaderChecksum(hdr);
}

inline uint32_t ComputeHandlesExtChecksum(const Fsr4AneVkHandlesExt& ext)
{
    return Fnv1a32(&ext, offsetof(Fsr4AneVkHandlesExt, checksum));
}

inline void FinalizeHandlesExt(Fsr4AneVkHandlesExt& ext)
{
    ext.magic = kExtMagic;
    ext.version = kExtVersion;
    ext.checksum = ComputeHandlesExtChecksum(ext);
}

inline bool ValidateHandlesExt(const Fsr4AneVkHandlesExt& ext)
{
    if (ext.magic != kExtMagic)
        return false;
    if (ext.version != kExtVersion)
        return false;
    if ((ext.flags & ~kExtFlagKnownMask) != 0u)
        return false;
    if (ext.checksum != ComputeHandlesExtChecksum(ext))
        return false;
    return true;
}

inline bool ValidateSentinelHeader(const Fsr4AneSentinelHeader& hdr)
{
    if (hdr.magic != kMagic || hdr.magic_ex != kMagicEx)
        return false;
    if (hdr.version != kProtocolVersion)
        return false;
    if (hdr.mode > kWireModeMax)
        return false;
    if ((hdr.flags & ~kFlagKnownMask) != 0u)
        return false;

    const bool isScratchPostStem = (hdr.flags & kFlagScratchPostStem) != 0u;
    if (!isScratchPostStem && (hdr.reserved0 != 0u || hdr.reserved1 != 0u))
        return false;
    if (hdr.checksum != ComputeHeaderChecksum(hdr))
        return false;
    if (hdr.width == 0u || hdr.height == 0u || hdr.width > kMaxDim || hdr.height > kMaxDim)
        return false;
    if (hdr.in_channels == 0u || hdr.out_channels == 0u || hdr.in_channels > kMaxChannels ||
        hdr.out_channels > kMaxChannels)
        return false;

    if (isScratchPostStem)
    {
        if ((hdr.flags & (kFlagInputIsBuffer | kFlagOutputIsBuffer)) != (kFlagInputIsBuffer | kFlagOutputIsBuffer))
            return false;
        if (hdr.in_channels != 16u || hdr.out_channels != 16u)
            return false;
        if ((hdr.width & 1u) != 0u || (hdr.height & 1u) != 0u)
            return false;
        if (hdr.mode == kWireModeHybridScale1 && ((hdr.width & 3u) != 0u || (hdr.height & 3u) != 0u))
            return false;
        const uint32_t topByte = (hdr.reserved1 >> 24) & 0xFFu;
        if (topByte != 0u)
        {
            if ((topByte & kScratchPresetValidBit) == 0u || (topByte & 0x78u) != 0u)
                return false;
            if ((topByte & 0x07u) > kPresetMax)
                return false;
        }
        const uint32_t low24 = hdr.reserved1 & 0x00FFFFFFu;
        const uint32_t padX = (low24 != 0u) ? (hdr.reserved1 & 0xFFu) : 1u;
        const uint32_t elemFmt = (low24 != 0u) ? ((hdr.reserved1 >> 16) & 0xFFu) : kScratchFmtFp8E4m3fn;
        if (elemFmt > kScratchFmtMax)
            return false;
        const uint32_t pxBytes = (elemFmt == kScratchFmtFp16) ? 32u : 16u;
        const uint32_t minRowStride = (hdr.width / 2u + 2u * padX) * pxBytes;
        const uint32_t rowStride = (hdr.reserved0 != 0u) ? hdr.reserved0 : minRowStride;
        if (rowStride < minRowStride || (rowStride % pxBytes) != 0u)
            return false;
    }

    return true;
}

inline bool ExtractScratchPreset(const Fsr4AneSentinelHeader& hdr, uint32_t& outPreset)
{
    outPreset = 0u;
    if ((hdr.flags & kFlagScratchPostStem) == 0u)
        return false;
    const uint32_t top = (hdr.reserved1 >> 24) & 0xFFu;
    if ((top & 0xF8u) == kScratchPresetValidBit && (top & 0x07u) <= kPresetMax)
    {
        outPreset = top & 0x07u;
        return true;
    }
    return false;
}

// Strictly monotonically increasing process-wide sequence counter for probe and runtime
// status readback correlation. Never returns 0 and never reuses 1 on 32-bit wraparound.
inline std::atomic<uint32_t> g_monotonicSeq { 1u };

inline uint32_t NextMonotonicSeq() noexcept
{
    uint32_t cur = g_monotonicSeq.load(std::memory_order_relaxed);
    for (;;)
    {
        const uint32_t next = (cur == 0xFFFFFFFFu) ? 2u : (cur + 1u);
        if (g_monotonicSeq.compare_exchange_weak(cur, next, std::memory_order_relaxed))
            return cur;
    }
}

} // namespace fsr4_ane
