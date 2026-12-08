#ifndef FSR4_HYBRID_LAYOUT_H
#define FSR4_HYBRID_LAYOUT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Apple Silicon H15/H16/H17 ANE ABI v3 activation surface layout invariants:
 *   - Planar [N=1, C, H, W] IEEE-754 FP16 (2 bytes per element)
 *   - 64-byte-aligned row stride (32 FP16 elements per row alignment quantum)
 *   - 16 KiB-aligned dma-buf allocation span for zero-copy Borealis <-> ANE import
 */
#ifndef FSR4_ANE_ROW_ALIGN_BYTES
#define FSR4_ANE_ROW_ALIGN_BYTES   64U
#endif
#define FSR4_ANE_ROW_ALIGN_F16     32U
#define FSR4_ANE_DMABUF_ALIGN      16384U
#define FSR4_ANE_ELEM_BYTES        2U

/* FSR 4 U-Net channel geometry (calibrated to ConvNeXt/FasterNet topology) */
#define FSR4_IN_CHANNELS           7u
#define FSR4_S2D_IN_CHANNELS       28u  /* 7 * 4 after 2x2 Space-to-Depth */
#define FSR4_OUT_CHANNELS          8u
#define FSR4_PRE_D2S_OUT_CHANNELS  32u  /* 8 * 4 before 2x2 Depth-to-Space */

#define FSR4_SCALE1_CHANNELS       16u
#define FSR4_SCALE1_EXPAND         32u
#define FSR4_SCALE2_CHANNELS       32u
#define FSR4_SCALE2_EXPAND         64u
#define FSR4_SCALE3_CHANNELS       64u
#define FSR4_SCALE3_EXPAND         128u

typedef struct fsr4_surface_layout {
    uint32_t channels;
    uint32_t height;
    uint32_t width;
    uint32_t row_stride_f16;     /* align_up(width, 32) in float16 elements */
    uint32_t row_stride_bytes;   /* align_up(width * 2, 64) in bytes */
    uint64_t plane_stride_f16;   /* (uint64_t)height * row_stride_f16 */
    uint64_t plane_stride_bytes; /* (uint64_t)height * row_stride_bytes */
    uint64_t total_f16;          /* (uint64_t)channels * plane_stride_f16 */
    uint64_t total_bytes;        /* (uint64_t)channels * plane_stride_bytes */
    uint64_t dmabuf_bytes;       /* align_up(total_bytes, 16384) */
} fsr4_surface_layout_t;

static inline uint32_t fsr4_align_up_u32(uint32_t value, uint32_t align) {
    if (align <= 1u) {
        return value;
    }
    uint32_t rem = value % align;
    return rem == 0u ? value : (value + (align - rem));
}

static inline uint64_t fsr4_align_up_u64(uint64_t value, uint64_t align) {
    if (align <= 1u) {
        return value;
    }
    uint64_t rem = value % align;
    return rem == 0u ? value : (value + (align - rem));
}

static inline uint32_t fsr4_ane_row_stride_f16(uint32_t width) {
    return fsr4_align_up_u32(width, FSR4_ANE_ROW_ALIGN_F16);
}

static inline uint32_t fsr4_ane_row_stride_bytes(uint32_t width) {
    return fsr4_ane_row_stride_f16(width) * FSR4_ANE_ELEM_BYTES;
}

static inline uint32_t fsr4_ane_row_stride_u32(uint32_t width) {
    return fsr4_ane_row_stride_bytes(width) / 4u;
}

/* Compute complete planar FP16 ANE surface layout; returns false on zero dims or overflow. */
bool fsr4_surface_layout_compute(
    uint32_t channels,
    uint32_t height,
    uint32_t width,
    fsr4_surface_layout_t *out
);

/* Compute element index (in float16 units) for planar coordinate (c, y, x). */
uint64_t fsr4_surface_elem_offset_f16(
    const fsr4_surface_layout_t *layout,
    uint32_t c,
    uint32_t y,
    uint32_t x
);

/* Compute packed GPU VRAM skip buffer size for [H, W, C] f16vec4-interleaved layout. */
uint64_t fsr4_gpu_packed_skip_bytes(uint32_t channels, uint32_t height, uint32_t width);

#ifdef __cplusplus
}
#endif

#endif /* FSR4_HYBRID_LAYOUT_H */
