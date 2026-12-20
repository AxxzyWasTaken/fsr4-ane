/* SPDX-License-Identifier: MIT
 *
 * Pure-C SPIR-V ML-bypass patcher for AMD FSR 4.1 3-scale INT8 postpass shaders (v2).
 *
 * Replaces the scalar software-emulated INT8 dec1_b1 + Head ConvT 2x2 (960 OpSDot
 * instructions) AND its 36 Exp2 + 32 FDiv head activation chains with a compact
 * 32-byte coalesced PhysicalStorageBuffer64 (BDA) load (2 uvec4 packed unorm8) from
 * the layer's native FP16 cmat-8x8 head buffer, sunk per-subpixel UnpackUnorm4x8
 * unpacks, and dead-constant pruning, leaving AMD's reconstruction, temporal blend,
 * color-space/PQ/sRGB, exposure, and RCAS stages 100% intact.
 */

#ifndef FSR4_VK_POSTPASS_SPIRV_H
#define FSR4_VK_POSTPASS_SPIRV_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define FSR4_POSTPASS_HEAD_META_MAGIC 0x48454144U /* 'HEAD' */
#define FSR4_PREPASS_META_MAGIC       0x50524550U /* 'PREP' */

/* 64-byte device-visible metadata block pointed to by meta_bda baked into patched SPIR-V.
 * Allows resolution changes without recompiling patched postpass pipelines. */
typedef struct Fsr4PostpassHeadMeta {
    uint64_t head_bda;    /* offset 0:  BDA of [s1_h, s1_stride, 2 uvec4] packed unorm8 head buffer */
    uint32_t s1_stride;   /* offset 8:  row stride in S1 pixels (aligned to 4; 32 bytes/pixel) */
    uint32_t s1_w_m1;     /* offset 12: clamp bound (s1_w > 0 ? s1_w - 1 : 0) */
    uint32_t s1_h_m1;     /* offset 16: clamp bound (s1_h > 0 ? s1_h - 1 : 0) */
    uint32_t magic;       /* offset 20: FSR4_POSTPASS_HEAD_META_MAGIC */
    uint32_t reserved[10];
} Fsr4PostpassHeadMeta;

_Static_assert(sizeof(Fsr4PostpassHeadMeta) == 64U, "Fsr4PostpassHeadMeta must be 64 bytes");

/* 64-byte device-visible metadata block for native 8x8 FP16 prepass stem bypass. */
typedef struct Fsr4PrepassMeta {
    uint64_t s1_bda;      /* offset 0:  BDA of [s1_h, s1_w, 2 uvec4] packed FP16 S1 buffer */
    uint32_t s1_w;        /* offset 8:  S1 width (divisible by 32) */
    uint32_t s1_h;        /* offset 12: S1 height */
    uint32_t magic;       /* offset 16: FSR4_PREPASS_META_MAGIC */
    uint32_t reserved[11];
} Fsr4PrepassMeta;

_Static_assert(sizeof(Fsr4PrepassMeta) == 64U, "Fsr4PrepassMeta must be 64 bytes");

typedef struct Fsr4PostpassPatchStats {
    uint32_t orig_sdot_count;
    uint32_t patched_sdot_count;
    uint32_t orig_word_count;
    uint32_t patched_word_count;
    uint32_t scratch_stride_u32;
    bool     is_fp8_cmat;
} Fsr4PostpassPatchStats;

/* Fast O(N) non-allocating detector: returns true iff the SPIR-V module looks like
 * an AMD FSR 4.1 3-scale INT8 or FP8 WMMA postpass shader eligible for cmat-8x8 BDA bypass. */
bool fsr4_postpass_spirv_is_candidate(const uint32_t *words, size_t word_count);

/* Fast O(N) non-allocating detector: returns true iff the SPIR-V module looks like
 * an AMD FSR 4.1 3-scale FP8 WMMA prepass shader eligible for native 8x8 FP16 stem bypass. */
bool fsr4_prepass_spirv_is_candidate(const uint32_t *words, size_t word_count);

/* Patches a 3-scale INT8 or FP8 WMMA postpass SPIR-V module to read pre-activated packed
 * unorm8 head activations (32 B/S1-px) via indirect metadata BDA `meta_bda` instead of
 * executing dec1_b1 + head ML + activation chains in the postpass shader.
 *
 * On success, allocates `*out_words` via malloc() (caller must free()) and sets
 * `*out_word_count`. On any structural mismatch, returns false without modifying outputs. */
bool fsr4_postpass_spirv_patch(
    const uint32_t *in_words,
    size_t in_word_count,
    uint64_t meta_bda,
    uint32_t **out_words,
    size_t *out_word_count,
    Fsr4PostpassPatchStats *out_stats);

/* Patches a 3-scale FP8 WMMA prepass SPIR-V module to replace its emulated 16x16 FP8
 * CoopMat stem conv + CoopMatSaturationFixup + software fp8e4m3 store with native 8x8
 * FP16 f16matmad8x8 writing packed FP16 directly to BDA `meta_bda->s1_bda`. */
bool fsr4_prepass_spirv_patch(
    const uint32_t *in_words,
    size_t in_word_count,
    uint64_t meta_bda,
    uint32_t **out_words,
    size_t *out_word_count,
    Fsr4PostpassPatchStats *out_stats);

#ifdef __cplusplus
}
#endif

#endif /* FSR4_VK_POSTPASS_SPIRV_H */
