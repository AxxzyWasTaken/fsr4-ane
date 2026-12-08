#ifndef FSR4_HYBRID_WEIGHTS_H
#define FSR4_HYBRID_WEIGHTS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Canonical 39-convolution FSR 4.1.x U-Net layer identifiers.
 *
 * Raw FP16 tensor layouts stored inside fsr4_hybrid_weights_t:
 *   - conv1x1   : [Cout, Cin] FP16, bias [Cout] FP16
 *   - dense3x3  : [Cout, Cin, 3, 3] FP16, bias [Cout] FP16
 *   - pconv3x3  : [16, 16, 3, 3] FP16, bias [16] FP16
 *   - gpconv3x3 : [32, 16, 3, 3] FP16 (2 groups of [16, 16, 3, 3]), bias [32] FP16
 *   - down2x2   : [Cout, Cin, 2, 2] FP16, bias [Cout] FP16
 *   - up2x2     : [Cout, Cin, 2, 2] FP16 (OIHW), bias [Cout, 4] FP16 (replicated per subpixel phase)
 */
typedef enum fsr4_hybrid_layer_id {
    FSR4_LAYER_STEM = 0,
    FSR4_LAYER_E1_B0_C3,
    FSR4_LAYER_E1_B0_EXP,
    FSR4_LAYER_E1_B0_CON,
    FSR4_LAYER_E1_B1_C3,
    FSR4_LAYER_E1_B1_EXP,
    FSR4_LAYER_E1_B1_CON,
    FSR4_LAYER_DOWN12,
    FSR4_LAYER_E2_B0_PC,
    FSR4_LAYER_E2_B0_EXP,
    FSR4_LAYER_E2_B0_CON,
    FSR4_LAYER_E2_B1_PC,
    FSR4_LAYER_E2_B1_EXP,
    FSR4_LAYER_E2_B1_CON,
    FSR4_LAYER_DOWN23,
    FSR4_LAYER_B3_B0_GP,
    FSR4_LAYER_B3_B0_EXP,
    FSR4_LAYER_B3_B0_CON,
    FSR4_LAYER_B3_B1_GP,
    FSR4_LAYER_B3_B1_EXP,
    FSR4_LAYER_B3_B1_CON,
    FSR4_LAYER_B3_B2_GP,
    FSR4_LAYER_B3_B2_EXP,
    FSR4_LAYER_B3_B2_CON,
    FSR4_LAYER_UP32,
    FSR4_LAYER_D2_B0_PC,
    FSR4_LAYER_D2_B0_EXP,
    FSR4_LAYER_D2_B0_CON,
    FSR4_LAYER_D2_B1_PC,
    FSR4_LAYER_D2_B1_EXP,
    FSR4_LAYER_D2_B1_CON,
    FSR4_LAYER_UP21,
    FSR4_LAYER_D1_B0_C3,
    FSR4_LAYER_D1_B0_EXP,
    FSR4_LAYER_D1_B0_CON,
    FSR4_LAYER_D1_B1_C3,
    FSR4_LAYER_D1_B1_EXP,
    FSR4_LAYER_D1_B1_CON,
    FSR4_LAYER_HEAD,
    FSR4_HYBRID_LAYER_COUNT = 39
} fsr4_hybrid_layer_id_t;

typedef enum fsr4_hybrid_gpu_slice_id {
    FSR4_GPU_SLICE_STEM = 0,
    FSR4_GPU_SLICE_E1_B0,
    FSR4_GPU_SLICE_E1_B1,
    FSR4_GPU_SLICE_DOWN12,
    FSR4_GPU_SLICE_E2_B0,
    FSR4_GPU_SLICE_E2_B1,
    FSR4_GPU_SLICE_DOWN23,
    FSR4_GPU_SLICE_B3_B0,
    FSR4_GPU_SLICE_B3_B1,
    FSR4_GPU_SLICE_B3_B2,
    FSR4_GPU_SLICE_UP32,
    FSR4_GPU_SLICE_D2_B0,
    FSR4_GPU_SLICE_D2_B1,
    FSR4_GPU_SLICE_UP21,
    FSR4_GPU_SLICE_D1_B0,
    FSR4_GPU_SLICE_D1_B1_HEAD,
    FSR4_GPU_SLICE_UP16_ANE,
    FSR4_HYBRID_GPU_SLICE_COUNT = 17
} fsr4_hybrid_gpu_slice_id_t;

typedef struct fsr4_hybrid_layer_slice {
    uint32_t w_off;
    uint32_t w_bytes;
    uint32_t w_elems;
    uint32_t b_off;
    uint32_t b_bytes;
    uint32_t b_elems;
} fsr4_hybrid_layer_slice_t;

typedef struct fsr4_hybrid_weights {
    uint8_t *blob;
    size_t blob_bytes;
    fsr4_hybrid_layer_slice_t layers[FSR4_HYBRID_LAYER_COUNT];
    bool from_real_weights;
} fsr4_hybrid_weights_t;

typedef struct fsr4_hybrid_gpu_slice {
    uint32_t off;
    uint32_t bytes;
} fsr4_hybrid_gpu_slice_t;

typedef struct fsr4_hybrid_gpu_weights {
    uint8_t *blob;
    size_t blob_bytes;
    fsr4_hybrid_gpu_slice_t slices[FSR4_HYBRID_GPU_SLICE_COUNT];
    bool is_cmat;
} fsr4_hybrid_gpu_weights_t;

/* Flat binary cache file magic ("FSR4W001") and version */
#define FSR4_WEIGHTS_CACHE_MAGIC   "FSR4W001"
#define FSR4_WEIGHTS_CACHE_VERSION 1u

/*
 * Load all 39 FSR 4.1.x conv weights + biases from either:
 *   - an extracted model directory containing graph/<layer>.bin (e.g. from fsr4_extract.py),
 *   - a graph/ directory directly containing stem_weights.bin etc., or
 *   - a flat .fsr4w binary cache file (or <dir>/weights.fsr4w).
 *
 * Automatically handles VANE 3x3-padded down12/down23 extraction, bottleneck
 * gpconv g0+g1 concatenation, and ConvTranspose2d IOHW->OIHW + bias replication.
 */
bool fsr4_hybrid_load_weights_dir(const char *model_dir, fsr4_hybrid_weights_t *out);

/* Populate deterministic synthetic FP16 weights for unit/benchmark self-tests. */
bool fsr4_hybrid_weights_init_synthetic(uint32_t ssbo_align, fsr4_hybrid_weights_t *out);

/* Write canonical 39-layer weights into a compact flat .fsr4w cache file. */
bool fsr4_hybrid_save_weights_cache(const fsr4_hybrid_weights_t *fw, const char *fsr4w_path);

/* Release memory owned by fsr4_hybrid_weights_t. */
void fsr4_hybrid_weights_free(fsr4_hybrid_weights_t *fw);

/*
 * Pack raw 39-layer FP16 weights into the 17 fused Borealis GPU SSBO weight slices.
 *   - use_cmat == true  : Apple G17P native f16matmad8x8 cooperative-matrix layout
 *   - use_cmat == false : Scalar 2x2 FP16 f16vec4 outer-product layout
 */
bool fsr4_hybrid_pack_gpu_weights(
    const fsr4_hybrid_weights_t *fw,
    uint32_t ssbo_align,
    bool use_cmat,
    fsr4_hybrid_gpu_weights_t *out
);

/* Release memory owned by fsr4_hybrid_gpu_weights_t. */
void fsr4_hybrid_gpu_weights_free(fsr4_hybrid_gpu_weights_t *gw);

/* Convenience accessors for raw FP16 layer pointers. */
static inline const uint16_t *fsr4_hybrid_layer_w(
    const fsr4_hybrid_weights_t *fw,
    fsr4_hybrid_layer_id_t lid)
{
    return (const uint16_t *)(fw->blob + fw->layers[lid].w_off);
}

static inline const uint16_t *fsr4_hybrid_layer_b(
    const fsr4_hybrid_weights_t *fw,
    fsr4_hybrid_layer_id_t lid)
{
    return (const uint16_t *)(fw->blob + fw->layers[lid].b_off);
}

#ifdef __cplusplus
}
#endif

#endif /* FSR4_HYBRID_WEIGHTS_H */
