#ifndef FSR4_HYBRID_TILE_H
#define FSR4_HYBRID_TILE_H

#include <stdbool.h>
#include <stdint.h>

#include "fsr4_hybrid_layout.h"

#ifdef __cplusplus
extern "C" {
#endif

#define FSR4_TILE_ALIGN_PX         16u
#define FSR4_TILE_ANE_PAD_ALIGN_PX 8u
#define FSR4_TILE_DEFAULT_HALO_PX  32u
#define FSR4_TILE_MIN_HALO_PX      32u

typedef struct fsr4_tile_strip {
    /* Output rows owned by this device in full-resolution frame coordinates [out_y, out_y + out_h). */
    uint32_t out_y;
    uint32_t out_h;

    /* Input rows read by this device in full-resolution frame coordinates [in_y, in_y + in_h). */
    uint32_t in_y;
    uint32_t in_h;

    /* U-Net execution height padded up for 3-scale down/upsampling (GPU: 16 px, ANE: 8 px). */
    uint32_t padded_h;

    /* Halo rows discarded during stitching (in full-resolution output coordinates). */
    uint32_t halo_top_px;
    uint32_t halo_bottom_px;

    /* Per-scale 64B-row-aligned planar FP16 tensor layouts for this strip. */
    fsr4_surface_layout_t s2d_in;      /* [1, 28, padded_h/2, W/2] */
    fsr4_surface_layout_t scale1;      /* [1, 16, padded_h/2, W/2] */
    fsr4_surface_layout_t scale2;      /* [1, 32, padded_h/4, W/4] */
    fsr4_surface_layout_t scale3;      /* [1, 64, padded_h/8, W/8] */
    fsr4_surface_layout_t pre_d2s_out; /* [1, 32, padded_h/2, W/2] */
} fsr4_tile_strip_t;

typedef struct fsr4_tile_plan {
    uint32_t out_w;
    uint32_t out_h;
    uint32_t split_y;       /* Horizontal split row in [0, out_h], aligned to 16 px when interior */
    uint32_t halo_px;       /* Requested halo (default 32, multiple of 16) */
    float requested_gpu_fraction;
    float effective_gpu_fraction;

    bool gpu_active;
    bool ane_active;

    fsr4_tile_strip_t gpu;
    fsr4_tile_strip_t ane;
} fsr4_tile_plan_t;

/*
 * Plan horizontal screen-tile split for HYBRID_TILE mode.
 *
 * Parameters:
 *   out_w, out_h : full target output resolution (must be even and >= 32; 16-px aligned recommended)
 *   gpu_fraction : fraction of output rows assigned to Borealis GPU in [0.0f, 1.0f]
 *   halo_px      : receptive-field halo in full-res pixels (0 -> default 32; otherwise >= 32 and % 16 == 0)
 *
 * Guarantees:
 *   - GPU owns interior rows [0, split_y) and ANE owns [split_y, out_h).
 *   - Every output row [0, out_h) is covered exactly once with zero overlap.
 *   - Both strips receive full halo_px context across split_y (clamped only by frame borders [0, out_h)).
 *   - Strip U-Net execution heights are exact multiples of 16 px.
 *   - All surface layouts enforce 64-byte row alignment and 16 KiB dma-buf sizing.
 */
bool fsr4_tile_plan_compute(
    uint32_t out_w,
    uint32_t out_h,
    float gpu_fraction,
    uint32_t halo_px,
    fsr4_tile_plan_t *out
);

/* Validate all geometric, alignment, halo, and coverage invariants of a tile plan. */
bool fsr4_tile_plan_validate(const fsr4_tile_plan_t *plan);

#ifdef __cplusplus
}
#endif

#endif /* FSR4_HYBRID_TILE_H */
