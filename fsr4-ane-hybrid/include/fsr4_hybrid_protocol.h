/* SPDX-License-Identifier: MIT */
#ifndef FSR4_HYBRID_PROTOCOL_H
#define FSR4_HYBRID_PROTOCOL_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "fsr4_hybrid_policy.h"
#include "fsr4_hybrid_tile.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Wire-compatible Hybrid descriptor builder matching VK_LAYER_AURORA_fsr4_ane
 * (fsr4_ane_protocol.h v1) bit-for-bit.
 */
#ifndef FSR4_ANE_MAGIC
#define FSR4_ANE_MAGIC                  0x46535234U /* 'FSR4' */
#endif
#ifndef FSR4_ANE_MAGIC_EX
#define FSR4_ANE_MAGIC_EX               0x414E4531U /* 'ANE1' */
#endif
#ifndef FSR4_ANE_PROTOCOL_VERSION
#define FSR4_ANE_PROTOCOL_VERSION       1U
#endif

#ifndef FSR4_ANE_FLAG_INPUT_IS_BUFFER
#define FSR4_ANE_FLAG_INPUT_IS_BUFFER       (1U << 0)
#define FSR4_ANE_FLAG_OUTPUT_IS_BUFFER      (1U << 1)
#define FSR4_ANE_FLAG_LAYOUT_DCR            (1U << 2)
#define FSR4_ANE_FLAG_BUFFER_FP32           (1U << 3)
#define FSR4_ANE_FLAG_DEDICATED_CMDBUF      (1U << 4)
#define FSR4_ANE_FLAG_PASSTHROUGH_HINT      (1U << 5)
#define FSR4_ANE_FLAG_RESET_HISTORY         (1U << 6)
#define FSR4_ANE_FLAG_PROBE_ONLY            (1U << 7)
#endif

typedef struct fsr4_hybrid_ane_descriptor {
    uint32_t magic;
    uint32_t magic_ex;
    uint16_t version;
    uint16_t mode;              /* 0=AUTO, 1=PURE_ANE, 2=HYBRID_SCALE1, 3=HYBRID_TILE */
    uint32_t flags;

    uint32_t width;
    uint32_t height;

    uint16_t in_channels;
    uint16_t out_channels;

    uint16_t tile_x;
    uint16_t tile_y;
    uint16_t tile_w;
    uint16_t tile_h;

    uint32_t model_hash_lo;
    uint32_t model_hash_hi;

    uint8_t  in_set;
    uint8_t  in_binding_base;
    uint8_t  out_set;
    uint8_t  out_binding_base;

    uint32_t frame_index;
    uint32_t reserved0;
    uint32_t reserved1;
    uint32_t checksum;
} fsr4_hybrid_ane_descriptor_t;

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(fsr4_hybrid_ane_descriptor_t) == 64,
               "fsr4_hybrid_ane_descriptor_t must match 64-byte sentinel contract");
#elif defined(__cplusplus)
static_assert(sizeof(fsr4_hybrid_ane_descriptor_t) == 64,
              "fsr4_hybrid_ane_descriptor_t must match 64-byte sentinel contract");
#endif

/*
 * Populate a finalized 64-byte HYBRID_SCALE1 ANE planar-buffer descriptor for
 * Scale 2+3 offload ([1, 32, H/4, W/4] -> [1, 16, H/4, W/4] or [1, 16, H/2, W/2]).
 * Sets FSR4_ANE_FLAG_INPUT_IS_BUFFER | FSR4_ANE_FLAG_OUTPUT_IS_BUFFER and
 * computes the FNV-1a 32-bit checksum over bytes [0..59].
 */
bool fsr4_hybrid_build_scale1_descriptor(
    uint32_t out_w,
    uint32_t out_h,
    uint16_t ane_in_channels,
    uint16_t ane_out_channels,
    uint64_t model_hash,
    uint32_t frame_index,
    uint32_t extra_flags,
    fsr4_hybrid_ane_descriptor_t *out_desc
);

/*
 * Populate a finalized 64-byte HYBRID_TILE ANE descriptor for the ANE strip
 * of a validated fsr4_tile_plan_t.
 */
bool fsr4_hybrid_build_tile_descriptor(
    const fsr4_tile_plan_t *plan,
    uint16_t in_channels,
    uint16_t out_channels,
    uint64_t model_hash,
    uint32_t frame_index,
    uint32_t extra_flags,
    fsr4_hybrid_ane_descriptor_t *out_desc
);

#ifdef __cplusplus
}
#endif

#endif /* FSR4_HYBRID_PROTOCOL_H */
