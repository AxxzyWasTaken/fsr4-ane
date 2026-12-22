/* SPDX-License-Identifier: MIT */
#ifndef AURORA_FSR4_ANE_PROTOCOL_H
#define AURORA_FSR4_ANE_PROTOCOL_H

/*
 * Shared bit-exact sentinel dispatch contract between callers (OptiScaler /
 * native Vulkan harnesses) and VK_LAYER_AURORA_fsr4_ane.
 *
 * See PROTOCOL.md for the full dispatch, descriptor binding, and submission
 * splitting specification.
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define FSR4_ANE_MAGIC                  0x46535234U /* 'FSR4' */
#define FSR4_ANE_MAGIC_EX               0x414E4531U /* 'ANE1' */
#define FSR4_ANE_PROTOCOL_VERSION       1U

/* Optional 96-byte direct Vulkan handle extension block ('HNDL') */
#define FSR4_ANE_EXT_MAGIC              0x484E444CU /* 'HNDL' */
#define FSR4_ANE_EXT_VERSION            1U
#define FSR4_ANE_EXT_FLAG_IN_IS_BUFFER          (1U << 0) /* in_vk_images[0]=VkBuffer, [1]=offset, [2]=range */
#define FSR4_ANE_EXT_FLAG_OUT_IS_BUFFER         (1U << 1) /* out_vk_images[0]=VkBuffer, [1]=offset, [2]=range */
#define FSR4_ANE_EXT_FLAG_IN_LAYOUT_SHADER_READ (1U << 2) /* Direct input images are SHADER_READ_ONLY_OPTIMAL (default: GENERAL) */
#define FSR4_ANE_EXT_FLAG_PER_SLOT_FORMATS      (1U << 3) /* in_vk_format/out_vk_format pack slot0 (lo16) | slot1 (hi16) */
#define FSR4_ANE_EXT_FLAG_KNOWN_MASK            ((1U << 4) - 1U)

/* Shared status buffer words (StatusBuf[0]) */
#define FSR4_ANE_STATUS_UNKNOWN         0x00000000U
#define FSR4_ANE_STATUS_NO_LAYER        0xDEAD0001U
#define FSR4_ANE_STATUS_LAYER_ACK       0x414E454FU /* "OENA" - probe ack */
#define FSR4_ANE_STATUS_LAYER_OK        0x4F4B414EU /* "NAKO" - frame executed on ANE */
#define FSR4_ANE_STATUS_QUARANTINED     0xBAD0A11EU

/* Capability bits written to StatusBuf[1] on PROBE_ONLY / LAYER_OK */
#define FSR4_ANE_CAP_NONE               0x00000000U
#define FSR4_ANE_CAP_MID_CMDBUF_SPLIT   (1U << 0) /* Transparent cmd_pre -> ANE -> cmd_post split */
#define FSR4_ANE_CAP_HYBRID_GPU         (1U << 1) /* Layer supports Borealis FP16 hybrid/GPU fallback */
#define FSR4_ANE_CAP_HYBRID_CMAT        (1U << 2) /* Borealis G17P cooperative-matrix 8x8 active */

/* ANE planar FP16 activation row alignment in bytes (H15/H16/H17) */
#define FSR4_ANE_ROW_ALIGN_BYTES        64U
/* Maximum supported dimension to guard against malformed sentinel payloads */
#define FSR4_ANE_MAX_DIM                8192U
#define FSR4_ANE_MAX_CHANNELS           256U

/* Execution modes */
typedef enum Fsr4AneMode {
    FSR4_ANE_MODE_AUTO          = 0, /* Layer chooses best path (Pure ANE or Hybrid) */
    FSR4_ANE_MODE_PURE_ANE      = 1, /* Full U-Net on ANE: 2x2 S2D pack + 2x2 D2S unpack */
    FSR4_ANE_MODE_HYBRID_SCALE1 = 2, /* Scale 1 on GPU; Scale 2+3 planar buffer on ANE */
    FSR4_ANE_MODE_HYBRID_TILE   = 3, /* Tiled sub-region S2D/D2S offload on ANE */
    FSR4_ANE_MODE_MAX           = 3
} Fsr4AneMode;

/* Sentinel header flags */
#define FSR4_ANE_FLAG_INPUT_IS_BUFFER       (1U << 0) /* Inputs bound as storage VkBuffer */
#define FSR4_ANE_FLAG_OUTPUT_IS_BUFFER      (1U << 1) /* Outputs bound as storage VkBuffer */
#define FSR4_ANE_FLAG_LAYOUT_DCR            (1U << 2) /* Phase-major S2D/D2S (default: CRD) */
#define FSR4_ANE_FLAG_BUFFER_FP32           (1U << 3) /* Hybrid buffer uses FP32 instead of FP16 */
#define FSR4_ANE_FLAG_DEDICATED_CMDBUF      (1U << 4) /* CmdBuf contains only sentinel ML work */
#define FSR4_ANE_FLAG_PASSTHROUGH_HINT      (1U << 5) /* Caller requests passthrough for this frame */
#define FSR4_ANE_FLAG_RESET_HISTORY         (1U << 6) /* Discontinuity / resolution reset hint */
#define FSR4_ANE_FLAG_PROBE_ONLY            (1U << 7) /* Lightweight layer availability handshake */
#define FSR4_ANE_FLAG_SCRATCH_POST_STEM     (1U << 8) /* Real-game ScratchBuffer post-stem (pass1..pass12, 16->16 @ H/2 x W/2) */
#define FSR4_ANE_FLAG_MLFI_STAGE            (1U << 9) /* AMD FSR 4.0.0 ML FG (mlfi_4k) stage offload on ANE */
#define FSR4_ANE_FLAG_KNOWN_MASK            ((1U << 10) - 1U)

/* MLFI stage indices carried in hdr.mode when FSR4_ANE_FLAG_MLFI_STAGE is set */
#define FSR4_ANE_MLFI_STAGE_B               0U /* Stage B 3-scale U-Net (pass154..189, 24->8->5ch softmax) */
#define FSR4_ANE_MLFI_STAGE_A1              1U /* Stage A1 8-block ResNet (pass26..49, 192ch tiled-16) */
#define FSR4_ANE_MLFI_STAGE_A2              2U /* Stage A2 8-block ResNet (pass63..78, 128ch tiled-16) */
#define FSR4_ANE_MLFI_STAGE_A3              3U /* Stage A3 8-block ResNet (pass92..107, 96ch tiled-16) */
#define FSR4_ANE_MLFI_STAGE_A4              4U /* Stage A4 8-block ResNet (pass121..144, 48ch tiled-16) */
#define FSR4_ANE_MLFI_STAGE_COUNT           5U

/* ScratchBuffer element formats packed in reserved1[23:16] when SCRATCH_POST_STEM is set */
#define FSR4_ANE_SCRATCH_FMT_FP8_E4M3FN     0U /* OCP FP8 E4M3FN (1 byte/elem, 16 bytes/pixel) */
#define FSR4_ANE_SCRATCH_FMT_FP16           1U /* IEEE FP16 (2 bytes/elem, 32 bytes/pixel) */
#define FSR4_ANE_SCRATCH_FMT_INT8           2U /* Signed INT8 (1 byte/elem, 16 bytes/pixel) */
#define FSR4_ANE_SCRATCH_FMT_MAX            2U

/* Optional FSR 4 quality preset (0..5) packed in reserved1[31:24] = 0x80 | preset */
#define FSR4_ANE_PRESET_MAX                 5U
#define FSR4_ANE_SCRATCH_PRESET_VALID_BIT   0x80U

/*
 * 64-byte sentinel payload pushed via vkCmdPushConstants(offset=0, size>=64)
 * immediately prior to the sentinel vkCmdDispatch(cmd, 1, 1, 1).
 *
 * All fields are little-endian. `checksum` is the FNV-1a 32-bit hash over the
 * first 60 bytes (bytes [0..59]) of this structure.
 */
typedef struct Fsr4AneSentinelHeader {
    uint32_t magic;             /* Must equal FSR4_ANE_MAGIC */
    uint32_t magic_ex;          /* Must equal FSR4_ANE_MAGIC_EX */
    uint16_t version;           /* Must equal FSR4_ANE_PROTOCOL_VERSION */
    uint16_t mode;              /* Fsr4AneMode */
    uint32_t flags;             /* FSR4_ANE_FLAG_* bitmask */

    uint32_t width;             /* Full output width W (PURE_ANE/TILE) or grid Wg (HYBRID_SCALE1) */
    uint32_t height;            /* Full output height H (PURE_ANE/TILE) or grid Hg (HYBRID_SCALE1) */

    uint16_t in_channels;       /* Logical input channels (7 for S2D -> 28 ANE ch; Cin for planar) */
    uint16_t out_channels;      /* Logical output channels (8 for D2S -> 32 ANE ch; Cout for planar) */

    uint16_t tile_x;            /* Tile X origin in full pixels (HYBRID_TILE, else 0) */
    uint16_t tile_y;            /* Tile Y origin in full pixels (HYBRID_TILE, else 0) */
    uint16_t tile_w;            /* Tile width in full pixels (HYBRID_TILE, else 0) */
    uint16_t tile_h;            /* Tile height in full pixels (HYBRID_TILE, else 0) */

    uint32_t model_hash_lo;     /* Low 32 bits of model/DLL cache hash (0 = default) */
    uint32_t model_hash_hi;     /* High 32 bits of model/DLL cache hash (0 = default) */

    uint8_t  in_set;            /* Descriptor set index for input bindings (default 0) */
    uint8_t  in_binding_base;   /* Starting binding for input(s) (default 0) */
    uint8_t  out_set;           /* Descriptor set index for output bindings (default 0) */
    uint8_t  out_binding_base;  /* Starting binding for output(s) (default 2 for images, 1 for buf) */

    uint32_t frame_index;       /* Monotonic caller frame counter */
    uint32_t reserved0;         /* Must be 0 (or scratch_row_stride_bytes when SCRATCH_POST_STEM) */
    uint32_t reserved1;         /* Must be 0 (or pad_x | pad_y<<8 | elem_fmt<<16 when SCRATCH_POST_STEM) */
    uint32_t checksum;          /* FNV-1a 32-bit over bytes [0..59] */
} Fsr4AneSentinelHeader;

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(Fsr4AneSentinelHeader) == 64, "Fsr4AneSentinelHeader must be 64 bytes");
#elif defined(__cplusplus)
static_assert(sizeof(Fsr4AneSentinelHeader) == 64, "Fsr4AneSentinelHeader must be 64 bytes");
#endif

/*
 * Optional 96-byte direct Vulkan handle extension block pushed alongside
 * Fsr4AneSentinelHeader (e.g. via DX12 root constants + vkd3d-proton
 * ID3D12DXVKInteropDevice::GetVulkanResourceInfo), allowing the Vulkan layer
 * to resolve VkImage/VkBuffer handles directly without depending on
 * vkd3d-proton bindless descriptor heaps.
 *
 * All fields are little-endian. `checksum` is the FNV-1a 32-bit hash over the
 * first 92 bytes (bytes [0..91]) of this structure.
 */
typedef struct Fsr4AneVkHandlesExt {
    uint32_t magic;             /* 0x00: Must equal FSR4_ANE_EXT_MAGIC ('HNDL') */
    uint16_t version;           /* 0x04: Must equal FSR4_ANE_EXT_VERSION (1) */
    uint16_t flags;             /* 0x06: FSR4_ANE_EXT_FLAG_* bitmask */
    uint64_t in_vk_images[4];   /* 0x08: Native VkImage handles (or [0]=VkBuffer,[1]=off,[2]=range) */
    uint64_t out_vk_images[4];  /* 0x28: Native VkImage handles (or [0]=VkBuffer,[1]=off,[2]=range) */
    uint64_t status_vk_buffer;  /* 0x48: Native VkBuffer handle for StatusBuf (0 = unused) */
    uint32_t in_vk_format;      /* 0x50: Optional VkFormat for input images (0 = lookup table) */
    uint32_t out_vk_format;     /* 0x54: Optional VkFormat for output images (0 = lookup table) */
    uint32_t status_vk_offset;  /* 0x58: Byte offset into status_vk_buffer */
    uint32_t checksum;          /* 0x5C: FNV-1a 32-bit over bytes [0..91] */
} Fsr4AneVkHandlesExt;

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(Fsr4AneVkHandlesExt) == 96, "Fsr4AneVkHandlesExt must be 96 bytes");
#elif defined(__cplusplus)
static_assert(sizeof(Fsr4AneVkHandlesExt) == 96, "Fsr4AneVkHandlesExt must be 96 bytes");
#endif

/* Derived ANE surface geometry for a validated sentinel dispatch */
typedef struct Fsr4AneGeometry {
    uint32_t grid_w;            /* ANE spatial width (W/2 for S2D, Wg for planar) */
    uint32_t grid_h;            /* ANE spatial height (H/2 for S2D, Hg for planar) */
    uint32_t ane_in_channels;   /* ANE input channels (4 * in_channels for S2D, else in_channels) */
    uint32_t ane_out_channels;  /* ANE output channels (4 * out_channels for S2D, else out_channels) */
    uint32_t row_stride_bytes;  /* alignUp(2 * grid_w, 64) */
    uint32_t row_stride_u32;    /* row_stride_bytes / 4 */
    uint64_t plane_stride_bytes;/* (uint64_t)grid_h * row_stride_bytes */
    uint64_t in_surface_bytes;  /* (uint64_t)ane_in_channels * plane_stride_bytes */
    uint64_t out_surface_bytes; /* (uint64_t)ane_out_channels * plane_stride_bytes */
    uint32_t s2d_factor;        /* 2 for S2D/D2S texture modes, 1 for planar buffer mode */
} Fsr4AneGeometry;

static inline uint32_t fsr4_ane_fnv1a_32(const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    uint32_t h = 2166136261U;
    for (size_t i = 0; i < len; ++i) {
        h ^= (uint32_t)p[i];
        h *= 16777619U;
    }
    return h;
}

static inline uint32_t fsr4_ane_header_checksum(const Fsr4AneSentinelHeader *hdr) {
    return fsr4_ane_fnv1a_32(hdr, offsetof(Fsr4AneSentinelHeader, checksum));
}

static inline void fsr4_ane_header_finalize(Fsr4AneSentinelHeader *hdr) {
    hdr->magic = FSR4_ANE_MAGIC;
    hdr->magic_ex = FSR4_ANE_MAGIC_EX;
    hdr->version = FSR4_ANE_PROTOCOL_VERSION;
    if ((hdr->flags & (FSR4_ANE_FLAG_SCRATCH_POST_STEM | FSR4_ANE_FLAG_MLFI_STAGE)) == 0U) {
        hdr->reserved0 = 0;
        hdr->reserved1 = 0;
    }
    hdr->checksum = fsr4_ane_header_checksum(hdr);
}

static inline uint32_t fsr4_ane_handles_ext_checksum(const Fsr4AneVkHandlesExt *ext) {
    return fsr4_ane_fnv1a_32(ext, offsetof(Fsr4AneVkHandlesExt, checksum));
}

static inline void fsr4_ane_handles_ext_finalize(Fsr4AneVkHandlesExt *ext) {
    ext->magic = FSR4_ANE_EXT_MAGIC;
    ext->version = FSR4_ANE_EXT_VERSION;
    ext->checksum = fsr4_ane_handles_ext_checksum(ext);
}

static inline bool fsr4_ane_validate_handles_ext(const Fsr4AneVkHandlesExt *ext) {
    if (!ext) {
        return false;
    }
    if (ext->magic != FSR4_ANE_EXT_MAGIC) {
        return false;
    }
    if (ext->version != FSR4_ANE_EXT_VERSION) {
        return false;
    }
    if ((ext->flags & ~FSR4_ANE_EXT_FLAG_KNOWN_MASK) != 0U) {
        return false;
    }
    if (ext->checksum != fsr4_ane_handles_ext_checksum(ext)) {
        return false;
    }
    return true;
}

static inline uint32_t fsr4_ane_align_up_u32(uint32_t v, uint32_t align) {
    return (v + (align - 1U)) & ~(align - 1U);
}

typedef struct Fsr4AneScratchLayout {
    uint32_t s1_w;               /* Scale-1 spatial width (width / 2) */
    uint32_t s1_h;               /* Scale-1 spatial height (height / 2) */
    uint32_t pad_x;              /* Horizontal border padding in pixels (default 1) */
    uint32_t pad_y;              /* Vertical border padding in pixels (default 1) */
    uint32_t elem_fmt;           /* FSR4_ANE_SCRATCH_FMT_* (0=FP8 E4M3FN, 1=FP16, 2=INT8) */
    uint32_t pixel_stride_bytes; /* Bytes per 16-ch pixel (16 for FP8/INT8, 32 for FP16) */
    uint32_t row_stride_bytes;   /* Row stride in bytes in ScratchBuffer */
    bool     has_preset;         /* True when reserved1[31:24] encodes a valid FSR 4 preset */
    uint32_t preset;             /* FSR 4 quality preset 0..5 (valid when has_preset == true) */
} Fsr4AneScratchLayout;

static inline uint32_t fsr4_ane_pack_scratch_reserved1(
    uint32_t pad_x,
    uint32_t pad_y,
    uint32_t elem_fmt)
{
    return (pad_x & 0xFFU) | ((pad_y & 0xFFU) << 8) | ((elem_fmt & 0xFFU) << 16);
}

static inline uint32_t fsr4_ane_pack_scratch_reserved1_preset(
    uint32_t pad_x,
    uint32_t pad_y,
    uint32_t elem_fmt,
    bool has_preset,
    uint32_t preset)
{
    uint32_t v = fsr4_ane_pack_scratch_reserved1(pad_x, pad_y, elem_fmt);
    if (has_preset && preset <= FSR4_ANE_PRESET_MAX) {
        v |= ((uint32_t)(FSR4_ANE_SCRATCH_PRESET_VALID_BIT | (preset & 0x07U)) << 24);
    }
    return v;
}

static inline bool fsr4_ane_header_extract_preset(
    const Fsr4AneSentinelHeader *hdr,
    uint32_t *out_preset)
{
    if (out_preset) {
        *out_preset = 0U;
    }
    if (!hdr || (hdr->flags & FSR4_ANE_FLAG_SCRATCH_POST_STEM) == 0U) {
        return false;
    }
    uint32_t pb = (hdr->reserved1 >> 24) & 0xFFU;
    if ((pb & FSR4_ANE_SCRATCH_PRESET_VALID_BIT) == 0U || (pb & 0x78U) != 0U) {
        return false;
    }
    uint32_t p = pb & 0x07U;
    if (p > FSR4_ANE_PRESET_MAX) {
        return false;
    }
    if (out_preset) {
        *out_preset = p;
    }
    return true;
}

static inline bool fsr4_ane_decode_scratch_layout(
    const Fsr4AneSentinelHeader *hdr,
    Fsr4AneScratchLayout *out_layout)
{
    if (!hdr || (hdr->flags & FSR4_ANE_FLAG_SCRATCH_POST_STEM) == 0U) {
        return false;
    }
    if (hdr->width == 0U || hdr->height == 0U ||
        hdr->width > FSR4_ANE_MAX_DIM || hdr->height > FSR4_ANE_MAX_DIM) {
        return false;
    }
    uint32_t preset_byte = (hdr->reserved1 >> 24) & 0xFFU;
    bool has_preset = false;
    uint32_t preset = 0U;
    if (preset_byte != 0U) {
        if ((preset_byte & FSR4_ANE_SCRATCH_PRESET_VALID_BIT) == 0U ||
            (preset_byte & 0x78U) != 0U) {
            return false;
        }
        preset = preset_byte & 0x07U;
        if (preset > FSR4_ANE_PRESET_MAX) {
            return false;
        }
        has_preset = true;
    }

    uint32_t pad_x = 1U;
    uint32_t pad_y = 1U;
    uint32_t elem_fmt = FSR4_ANE_SCRATCH_FMT_FP8_E4M3FN;
    if ((hdr->reserved1 & 0x00FFFFFFU) != 0U) {
        pad_x = hdr->reserved1 & 0xFFU;
        pad_y = (hdr->reserved1 >> 8) & 0xFFU;
        elem_fmt = (hdr->reserved1 >> 16) & 0xFFU;
    }
    if (elem_fmt > FSR4_ANE_SCRATCH_FMT_MAX) {
        return false;
    }

    uint32_t s1_w = (hdr->width + 1U) / 2U;
    uint32_t s1_h = (hdr->height + 1U) / 2U;
    uint32_t px_bytes = (elem_fmt == FSR4_ANE_SCRATCH_FMT_FP16) ? 32U : 16U;
    uint32_t min_row_stride = (s1_w + 2U * pad_x) * px_bytes;
    uint32_t row_stride = (hdr->reserved0 != 0U) ? hdr->reserved0 : min_row_stride;

    if (row_stride < min_row_stride || (row_stride % px_bytes) != 0U) {
        return false;
    }

    if (out_layout) {
        out_layout->s1_w = s1_w;
        out_layout->s1_h = s1_h;
        out_layout->pad_x = pad_x;
        out_layout->pad_y = pad_y;
        out_layout->elem_fmt = elem_fmt;
        out_layout->pixel_stride_bytes = px_bytes;
        out_layout->row_stride_bytes = row_stride;
        out_layout->has_preset = has_preset;
        out_layout->preset = preset;
    }
    return true;
}

/*
 * Derives ANE surface geometry from a sentinel header's dimensions, mode, and
 * flags. Returns true if the geometry is valid; false otherwise.
 */
static inline bool fsr4_ane_derive_geometry(
    const Fsr4AneSentinelHeader *hdr,
    Fsr4AneGeometry *out_geom)
{
    if (!hdr) {
        return false;
    }
    if ((hdr->flags & FSR4_ANE_FLAG_MLFI_STAGE) != 0U) {
        if (hdr->mode >= FSR4_ANE_MLFI_STAGE_COUNT) {
            return false;
        }
        if ((hdr->flags & ~FSR4_ANE_FLAG_KNOWN_MASK) != 0U) {
            return false;
        }
        if ((hdr->flags & (FSR4_ANE_FLAG_INPUT_IS_BUFFER | FSR4_ANE_FLAG_OUTPUT_IS_BUFFER)) !=
            (FSR4_ANE_FLAG_INPUT_IS_BUFFER | FSR4_ANE_FLAG_OUTPUT_IS_BUFFER)) {
            return false;
        }
        if (hdr->width == 0U || hdr->height == 0U ||
            hdr->width > FSR4_ANE_MAX_DIM || hdr->height > FSR4_ANE_MAX_DIM ||
            hdr->in_channels == 0U || hdr->out_channels == 0U ||
            hdr->in_channels > FSR4_ANE_MAX_CHANNELS || hdr->out_channels > FSR4_ANE_MAX_CHANNELS) {
            return false;
        }
        uint32_t gw = hdr->tile_w ? (uint32_t)hdr->tile_w : hdr->width;
        uint32_t gh = hdr->tile_h ? (uint32_t)hdr->tile_h : hdr->height;
        if (gw < hdr->width || gh < hdr->height || gw > FSR4_ANE_MAX_DIM || gh > FSR4_ANE_MAX_DIM ||
            (gw & 1U) != 0U) {
            return false;
        }
        uint32_t row_stride = fsr4_ane_align_up_u32(gw * 2U, FSR4_ANE_ROW_ALIGN_BYTES);
        uint64_t plane_stride = (uint64_t)gh * (uint64_t)row_stride;
        if (out_geom) {
            out_geom->grid_w = gw;
            out_geom->grid_h = gh;
            out_geom->ane_in_channels = hdr->in_channels;
            out_geom->ane_out_channels = hdr->out_channels;
            out_geom->row_stride_bytes = row_stride;
            out_geom->row_stride_u32 = row_stride / 4U;
            out_geom->plane_stride_bytes = plane_stride;
            out_geom->in_surface_bytes = (uint64_t)hdr->in_channels * plane_stride;
            out_geom->out_surface_bytes = (uint64_t)hdr->out_channels * plane_stride;
            out_geom->s2d_factor = 1U;
        }
        return true;
    }
    if (hdr->mode > FSR4_ANE_MODE_MAX) {
        return false;
    }
    if ((hdr->flags & ~FSR4_ANE_FLAG_KNOWN_MASK) != 0U) {
        return false;
    }
    if (hdr->width == 0U || hdr->height == 0U ||
        hdr->width > FSR4_ANE_MAX_DIM || hdr->height > FSR4_ANE_MAX_DIM) {
        return false;
    }
    if (hdr->in_channels == 0U || hdr->out_channels == 0U ||
        hdr->in_channels > FSR4_ANE_MAX_CHANNELS ||
        hdr->out_channels > FSR4_ANE_MAX_CHANNELS) {
        return false;
    }

    bool is_scratch_post_stem = (hdr->flags & FSR4_ANE_FLAG_SCRATCH_POST_STEM) != 0U;
    bool has_explicit_tile = false;
    uint32_t active_w = hdr->width;
    uint32_t active_h = hdr->height;

    if (hdr->mode == FSR4_ANE_MODE_HYBRID_TILE) {
        has_explicit_tile = (hdr->tile_x != 0U || hdr->tile_y != 0U ||
                             hdr->tile_w != 0U || hdr->tile_h != 0U);
        if (has_explicit_tile) {
            if (hdr->tile_w == 0U || hdr->tile_h == 0U) {
                return false;
            }
            if ((hdr->tile_x & 1U) != 0U || (hdr->tile_y & 1U) != 0U ||
                (!is_scratch_post_stem && ((hdr->tile_w & 1U) != 0U || (hdr->tile_h & 1U) != 0U))) {
                return false;
            }
            if ((uint32_t)hdr->tile_x + (uint32_t)hdr->tile_w > hdr->width ||
                (uint32_t)hdr->tile_y + (uint32_t)hdr->tile_h > hdr->height) {
                return false;
            }
            active_w = hdr->tile_w;
            active_h = hdr->tile_h;
        }
    } else {
        if (hdr->tile_x != 0U || hdr->tile_y != 0U ||
            hdr->tile_w != 0U || hdr->tile_h != 0U) {
            return false;
        }
    }

    uint32_t grid_w = 0U;
    uint32_t grid_h = 0U;
    uint32_t ane_in_c = 0U;
    uint32_t ane_out_c = 0U;
    uint32_t s2d_factor = 1U;

    if (is_scratch_post_stem) {
        if ((hdr->flags & FSR4_ANE_FLAG_INPUT_IS_BUFFER) == 0U ||
            (hdr->flags & FSR4_ANE_FLAG_OUTPUT_IS_BUFFER) == 0U) {
            return false;
        }
        if (hdr->in_channels != 16U || hdr->out_channels != 16U) {
            return false;
        }
        if (hdr->mode == FSR4_ANE_MODE_HYBRID_SCALE1 &&
            ((active_w & 3U) != 0U || (active_h & 3U) != 0U)) {
            return false;
        }
        if (!fsr4_ane_decode_scratch_layout(hdr, NULL)) {
            return false;
        }
        s2d_factor = 1U;
        grid_w = (active_w + 1U) / 2U;
        grid_h = (active_h + 1U) / 2U;
        ane_in_c = hdr->in_channels;
        ane_out_c = hdr->out_channels;
    } else {
        bool has_buf_flags =
            ((hdr->flags & FSR4_ANE_FLAG_INPUT_IS_BUFFER) != 0U) ||
            ((hdr->flags & FSR4_ANE_FLAG_OUTPUT_IS_BUFFER) != 0U);
        bool is_planar_hybrid = (hdr->mode == FSR4_ANE_MODE_HYBRID_SCALE1) &&
                                (has_buf_flags || hdr->in_channels > 8U || hdr->out_channels > 8U);

        s2d_factor = is_planar_hybrid ? 1U : 2U;
        if (s2d_factor == 2U) {
            /* 2x2 S2D / D2S requires even width and <= 8 RGBA16F texture channels.
             * Unpadded odd heights (e.g. 1728x1117) are supported in AUTO / HYBRID_TILE
             * (without an explicit tile) via padded planning with exact real-height clamping;
             * PURE_ANE, HYBRID_SCALE1, and explicit tiles still require even height. */
            bool allow_odd_h = !has_explicit_tile &&
                               (hdr->mode == FSR4_ANE_MODE_AUTO ||
                                hdr->mode == FSR4_ANE_MODE_HYBRID_TILE);
            if ((active_w & 1U) != 0U || (!allow_odd_h && (active_h & 1U) != 0U)) {
                return false;
            }
            if (hdr->mode == FSR4_ANE_MODE_HYBRID_SCALE1 &&
                ((active_w & 3U) != 0U || (active_h & 3U) != 0U)) {
                return false;
            }
            if ((hdr->flags & FSR4_ANE_FLAG_INPUT_IS_BUFFER) == 0U && hdr->in_channels > 8U) {
                return false;
            }
            if ((hdr->flags & FSR4_ANE_FLAG_OUTPUT_IS_BUFFER) == 0U && hdr->out_channels > 8U) {
                return false;
            }
        } else {
            /* Planar-buffer Hybrid Scale-2+3 operates on storage buffers */
            if ((hdr->flags & FSR4_ANE_FLAG_INPUT_IS_BUFFER) == 0U ||
                (hdr->flags & FSR4_ANE_FLAG_OUTPUT_IS_BUFFER) == 0U) {
                return false;
            }
        }

        grid_w = active_w / s2d_factor;
        grid_h = (active_h + (s2d_factor - 1U)) / s2d_factor;
        ane_in_c = (uint32_t)hdr->in_channels * (s2d_factor * s2d_factor);
        ane_out_c = (uint32_t)hdr->out_channels * (s2d_factor * s2d_factor);
    }

    if (grid_w == 0U || grid_h == 0U ||
        ane_in_c > FSR4_ANE_MAX_CHANNELS || ane_out_c > FSR4_ANE_MAX_CHANNELS) {
        return false;
    }

    uint32_t row_stride = fsr4_ane_align_up_u32(grid_w * 2U, FSR4_ANE_ROW_ALIGN_BYTES);
    uint64_t plane_stride = (uint64_t)grid_h * (uint64_t)row_stride;
    uint64_t in_bytes = (uint64_t)ane_in_c * plane_stride;
    uint64_t out_bytes = (uint64_t)ane_out_c * plane_stride;

    if (out_geom) {
        out_geom->grid_w = grid_w;
        out_geom->grid_h = grid_h;
        out_geom->ane_in_channels = ane_in_c;
        out_geom->ane_out_channels = ane_out_c;
        out_geom->row_stride_bytes = row_stride;
        out_geom->row_stride_u32 = row_stride / 4U;
        out_geom->plane_stride_bytes = plane_stride;
        out_geom->in_surface_bytes = in_bytes;
        out_geom->out_surface_bytes = out_bytes;
        out_geom->s2d_factor = s2d_factor;
    }
    return true;
}

/*
 * Validates a sentinel header and computes derived ANE surface geometry.
 * Returns true if the header is bit-exact valid; false otherwise.
 */
static inline bool fsr4_ane_validate_header(
    const Fsr4AneSentinelHeader *hdr,
    Fsr4AneGeometry *out_geom)
{
    if (!hdr) {
        return false;
    }
    if (hdr->magic != FSR4_ANE_MAGIC || hdr->magic_ex != FSR4_ANE_MAGIC_EX) {
        return false;
    }
    if (hdr->version != FSR4_ANE_PROTOCOL_VERSION) {
        return false;
    }
    bool is_mlfi_stage = (hdr->flags & FSR4_ANE_FLAG_MLFI_STAGE) != 0U;
    if (is_mlfi_stage ? (hdr->mode >= FSR4_ANE_MLFI_STAGE_COUNT) : (hdr->mode > FSR4_ANE_MODE_MAX)) {
        return false;
    }
    if ((hdr->flags & ~FSR4_ANE_FLAG_KNOWN_MASK) != 0U) {
        return false;
    }
    if ((hdr->flags & (FSR4_ANE_FLAG_SCRATCH_POST_STEM | FSR4_ANE_FLAG_MLFI_STAGE)) == 0U &&
        (hdr->reserved0 != 0U || hdr->reserved1 != 0U)) {
        return false;
    }
    if (hdr->checksum != fsr4_ane_header_checksum(hdr)) {
        return false;
    }
    return fsr4_ane_derive_geometry(hdr, out_geom);
}

#ifdef __cplusplus
}
#endif

#endif /* AURORA_FSR4_ANE_PROTOCOL_H */
