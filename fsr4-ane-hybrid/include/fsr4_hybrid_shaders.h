#ifndef FSR4_HYBRID_SHADERS_H
#define FSR4_HYBRID_SHADERS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "fsr4_hybrid_tile.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum fsr4_hybrid_shader_id {
    FSR4_SHADER_SCALE1_STEM_ENC = 0,
    FSR4_SHADER_SCALE1_DEC_HEAD = 1,
    FSR4_SHADER_TILE_PACK_S2D = 2,
    FSR4_SHADER_GPU_UNET_CONV1X1 = 3,
    FSR4_SHADER_GPU_UNET_DW3X3 = 4,
    FSR4_SHADER_GPU_UNET_PCONV3X3 = 5,
    FSR4_SHADER_GPU_UNET_DOWN2X2 = 6,
    FSR4_SHADER_GPU_UNET_UP2X2_SKIP = 7,
    FSR4_SHADER_TILE_STITCH = 8,
    FSR4_SHADER_GPU_UNET_DENSE3X3 = 9,
    FSR4_SHADER_GPU_UNET_STEM_S2D = 10,
    FSR4_SHADER_GPU_UNET_S1_BLOCK = 11,
    FSR4_SHADER_GPU_UNET_S2_BLOCK = 12,
    FSR4_SHADER_GPU_UNET_S3_BLOCK = 13,
    FSR4_SHADER_GPU_UNET_DOWN2X2_PACKED = 14,
    FSR4_SHADER_GPU_UNET_DOWN2X2_ANE = 15,
    FSR4_SHADER_GPU_UNET_UP2X2_PACKED = 16,
    FSR4_SHADER_GPU_UNET_UP2X2_ANE = 17,
    FSR4_SHADER_GPU_UNET_HEAD_D2S = 18,
    FSR4_SHADER_GPU_UNET_S1_BLOCK_HEAD = 19,
    FSR4_SHADER_GPU_UNET_S1_BLOCK_CMAT = 20,
    FSR4_SHADER_GPU_UNET_S1_BLOCK_HEAD_CMAT = 21,
    FSR4_SHADER_GPU_UNET_S2_BLOCK_CMAT = 22,
    FSR4_SHADER_GPU_UNET_S3_BLOCK_CMAT = 23,
    FSR4_SHADER_GPU_UNET_DOWN2X2_PACKED_CMAT = 24,
    FSR4_SHADER_GPU_UNET_DOWN2X2_ANE_CMAT = 25,
    FSR4_SHADER_GPU_UNET_UP2X2_PACKED_CMAT = 26,
    FSR4_SHADER_GPU_UNET_UP2X2_ANE_CMAT = 27,
    FSR4_SHADER_GPU_UNET_S1_BLOCK_DOWN_CMAT = 28,
    FSR4_SHADER_GPU_UNET_S2_BLOCK_DOWN_CMAT = 29,
    FSR4_SHADER_GPU_UNET_S3_BLOCK_UP_CMAT = 30,
    FSR4_SHADER_GPU_UNET_S2_BLOCK_UP_CMAT = 31,
    FSR4_SHADER_GPU_UNET_S1_BLOCK_CMAT_BDA = 32,
    FSR4_SHADER_GPU_UNET_S1_BLOCK_DOWN_CMAT_BDA = 33,
    FSR4_SHADER_GPU_UNET_S2_BLOCK_CMAT_BDA = 34,
    FSR4_SHADER_GPU_UNET_S2_BLOCK_DOWN_CMAT_BDA = 35,
    FSR4_SHADER_GPU_UNET_S2_BLOCK_UP_CMAT_BDA = 36,
    FSR4_SHADER_GPU_UNET_S3_BLOCK_CMAT_BDA = 37,
    FSR4_SHADER_GPU_UNET_S3_BLOCK_UP_CMAT_BDA = 38,
    FSR4_SHADER_COUNT = 39
} fsr4_hybrid_shader_id_t;

typedef enum fsr4_activation_type {
    FSR4_ACT_NONE = 0,
    FSR4_ACT_RELU = 1,
    FSR4_ACT_GELU = 2,
    FSR4_ACT_SILU = 3,
    FSR4_ACT_LEAKY_RELU = 4
} fsr4_activation_type_t;

typedef enum fsr4_block_kind {
    FSR4_BLOCK_CONVNEXT_DW3X3 = 0,
    FSR4_BLOCK_FASTERNET_PCONV3X3 = 1,
    FSR4_BLOCK_DENSE3X3 = 2
} fsr4_block_kind_t;

typedef enum fsr4_scale1_ane_in_mode {
    FSR4_SCALE1_ANE_IN_QUARTER_RES = 0, /* ANE output [1, 16, H/4, W/4], GPU runs ConvTranspose2x2 */
    FSR4_SCALE1_ANE_IN_HALF_RES_P2 = 1  /* ANE output [1, 16, H/2, W/2] via HW P=2 interleave */
} fsr4_scale1_ane_in_mode_t;

typedef enum fsr4_up_skip_mode {
    FSR4_UP_ONLY = 0,
    FSR4_UP_SKIP_ADD = 1,
    FSR4_UP_SKIP_CONCAT = 2
} fsr4_up_skip_mode_t;

typedef enum fsr4_tile_stitch_mode {
    FSR4_STITCH_BOTH_D2S_32CH = 0,     /* Dual-strip GPU+ANE 32-ch planar -> 2x2 D2S */
    FSR4_STITCH_BOTH_DIRECT_8CH = 1,   /* Dual-strip GPU+ANE 8-ch full-res planar */
    FSR4_STITCH_ANE_ONLY_D2S_32CH = 2, /* Zero-copy direct-out: unpack ONLY ANE [split_y..out_h) 32-ch */
    FSR4_STITCH_ANE_ONLY_8CH = 3       /* Zero-copy direct-out: copy ONLY ANE [split_y..out_h) 8-ch */
} fsr4_tile_stitch_mode_t;

/* --------------------------------------------------------------------------
 * Push constant structures (exact std430 layout matching GLSL shaders, <= 64B)
 * -------------------------------------------------------------------------- */

typedef struct fsr4_pc_scale1_stem_enc {
    uint32_t out_w;              /* Full output width W */
    uint32_t out_h;              /* Full output height H */
    uint32_t s1_w;               /* Scale-1 width W/2 */
    uint32_t s1_h;               /* Scale-1 height H/2 */
    uint32_t s2_w;               /* Scale-2 width W/4 */
    uint32_t s2_h;               /* Scale-2 height H/4 */
    uint32_t s2_row_stride_f16;  /* 64B-aligned ANE row stride in f16 at Scale 2 */
    uint32_t num_blocks;         /* 1 or 2 Scale-1 encoder blocks */
    uint32_t block_kind;         /* fsr4_block_kind_t */
    uint32_t pconv_channels;     /* Active partial conv channels (4 or 8) for FasterNet */
    uint32_t stem_act;           /* fsr4_activation_type_t */
    uint32_t block_act;          /* fsr4_activation_type_t */
    uint32_t down_act;           /* fsr4_activation_type_t */
    uint32_t _pad[3];
} fsr4_pc_scale1_stem_enc_t;

typedef struct fsr4_pc_scale1_dec_head {
    uint32_t out_w;              /* Full output width W */
    uint32_t out_h;              /* Full output height H */
    uint32_t s1_w;               /* Scale-1 width W/2 */
    uint32_t s1_h;               /* Scale-1 height H/2 */
    uint32_t ane_w;              /* ANE output width (W/4 or W/2) */
    uint32_t ane_h;              /* ANE output height (H/4 or H/2) */
    uint32_t ane_row_stride_f16; /* 64B-aligned ANE row stride in f16 */
    uint32_t ane_in_mode;        /* fsr4_scale1_ane_in_mode_t */
    uint32_t skip_merge_mode;    /* 0 = concat 32->16 1x1 fuse, 1 = additive skip */
    uint32_t num_blocks;         /* 1 or 2 Scale-1 decoder blocks */
    uint32_t block_kind;         /* fsr4_block_kind_t */
    uint32_t pconv_channels;     /* 4 or 8 for FasterNet */
    uint32_t fuse_act;           /* fsr4_activation_type_t */
    uint32_t block_act;          /* fsr4_activation_type_t */
    uint32_t head_act;           /* fsr4_activation_type_t */
    uint32_t ane_channels;       /* 0 or 16 = 16ch; 32 = 32ch quarter-res Up2x2 (32 -> 16) */
} fsr4_pc_scale1_dec_head_t;

typedef struct fsr4_pc_tile_pack_s2d {
    uint32_t out_w;              /* Full output width W */
    uint32_t out_h;              /* Full output height H */
    uint32_t strip_in_y;         /* Full-res starting row of strip */
    uint32_t strip_padded_h;     /* Full-res padded strip height (multiple of 16) */
    uint32_t dst_w;              /* W/2 */
    uint32_t dst_h;              /* strip_padded_h/2 */
    uint32_t dst_row_stride_f16; /* 64B-aligned row stride in f16 */
    uint32_t _pad;
} fsr4_pc_tile_pack_s2d_t;

typedef struct fsr4_pc_conv1x1 {
    uint32_t width;
    uint32_t height;
    uint32_t cin;
    uint32_t cout;
    uint32_t src_row_stride_f16;
    uint32_t dst_row_stride_f16;
    uint32_t act_type;           /* fsr4_activation_type_t */
    uint32_t flags;              /* bit 0: add residual buffer */
} fsr4_pc_conv1x1_t;

typedef struct fsr4_pc_dw3x3 {
    uint32_t width;
    uint32_t height;
    uint32_t channels;
    uint32_t src_row_stride_f16;
    uint32_t dst_row_stride_f16;
    uint32_t act_type;           /* fsr4_activation_type_t */
    uint32_t flags;              /* bit 0: add residual (src + conv(src)) */
    uint32_t _pad;
} fsr4_pc_dw3x3_t;

typedef struct fsr4_pc_pconv3x3 {
    uint32_t width;
    uint32_t height;
    uint32_t total_channels;
    uint32_t pconv_channels;
    uint32_t src_row_stride_f16;
    uint32_t dst_row_stride_f16;
    uint32_t act_type;           /* fsr4_activation_type_t */
    uint32_t copy_passthrough;   /* 1 = copy [pconv_channels..total_channels), 0 = skip */
    uint32_t groups;             /* 0 or 1 = standard; 2 = grouped partial conv (e.g. 32/64 g=2) */
    uint32_t _pad[3];
} fsr4_pc_pconv3x3_t;

typedef struct fsr4_pc_dense3x3 {
    uint32_t width;
    uint32_t height;
    uint32_t cin;
    uint32_t cout;
    uint32_t src_row_stride_f16;
    uint32_t dst_row_stride_f16;
    uint32_t act_type;           /* fsr4_activation_type_t */
    uint32_t flags;              /* bit 0: add residual (src + conv(src)) */
} fsr4_pc_dense3x3_t;

typedef struct fsr4_pc_down2x2 {
    uint32_t in_w;
    uint32_t in_h;
    uint32_t out_w;              /* in_w / 2 */
    uint32_t out_h;              /* in_h / 2 */
    uint32_t cin;
    uint32_t cout;
    uint32_t src_row_stride_f16;
    uint32_t dst_row_stride_f16;
    uint32_t act_type;           /* fsr4_activation_type_t */
    uint32_t _pad[3];
} fsr4_pc_down2x2_t;

typedef struct fsr4_pc_up2x2_skip {
    uint32_t in_w;
    uint32_t in_h;
    uint32_t out_w;              /* in_w * 2 */
    uint32_t out_h;              /* in_h * 2 */
    uint32_t cin;
    uint32_t c_up;               /* Channels produced by ConvTranspose2x2 */
    uint32_t c_skip;             /* Skip tensor channels */
    uint32_t src_row_stride_f16;
    uint32_t skip_row_stride_f16;
    uint32_t dst_row_stride_f16;
    uint32_t skip_mode;          /* fsr4_up_skip_mode_t */
    uint32_t act_type;           /* fsr4_activation_type_t */
} fsr4_pc_up2x2_skip_t;

typedef struct fsr4_pc_tile_stitch {
    uint32_t out_w;
    uint32_t out_h;
    uint32_t split_y;            /* GPU writes [0, split_y), ANE writes [split_y, out_h) */
    uint32_t gpu_strip_h_half;   /* GPU pre-D2S buffer height (gpu.padded_h / 2) */
    uint32_t gpu_row_stride_f16; /* GPU pre-D2S row stride in f16 */
    uint32_t ane_strip_h_half;   /* ANE pre-D2S buffer height (ane.padded_h / 2) */
    uint32_t ane_row_stride_f16; /* ANE pre-D2S row stride in f16 */
    uint32_t ane_crop_top_px;    /* Full-res top halo rows skipped in ANE strip */
    uint32_t mode;               /* 0 = fused 2x2 D2S from 32-ch H/2, 1 = direct 8-ch full-res planar */
    uint32_t _pad[3];
} fsr4_pc_tile_stitch_t;

typedef struct fsr4_pc_stem_s2d {
    uint32_t out_w;
    uint32_t out_h;
    uint32_t strip_in_y;
    uint32_t dst_w;
    uint32_t dst_h;
    uint32_t act_type;
    uint32_t _pad[2];
} fsr4_pc_stem_s2d_t;

typedef struct fsr4_pc_fused_block {
    uint32_t width;
    uint32_t height;
    uint32_t act_type;
    uint32_t flags;              /* bit 0: add residual */
} fsr4_pc_fused_block_t;

typedef struct fsr4_pc_block_down {
    uint32_t in_w;
    uint32_t in_h;
    uint32_t out_w;
    uint32_t out_h;
    uint32_t act_type;
    uint32_t flags;              /* bit 0: add residual */
    uint32_t down_act_type;
    uint32_t _pad0;
} fsr4_pc_block_down_t;

typedef struct fsr4_pc_block_up {
    uint32_t in_w;
    uint32_t in_h;
    uint32_t out_w;
    uint32_t out_h;
    uint32_t act_type;
    uint32_t flags;              /* bit 0: add residual */
    uint32_t skip_mode;
    uint32_t up_act_type;
} fsr4_pc_block_up_t;

typedef struct fsr4_pc_fused_block_bda {
    uint64_t src_bda;
    uint64_t w_bda;
    uint64_t dst_bda;
    uint32_t width;
    uint32_t height;
    uint32_t act_type;
    uint32_t flags;              /* bit 0: add residual */
} fsr4_pc_fused_block_bda_t;

typedef struct fsr4_pc_block_down_bda {
    uint64_t src_bda;
    uint64_t w_bda;
    uint64_t w_down_bda;
    uint64_t dst_skip_bda;
    uint64_t dst_down_bda;
    uint32_t in_w;
    uint32_t in_h;
    uint32_t out_w;
    uint32_t out_h;
    uint32_t act_type;
    uint32_t flags;              /* bit 0: add residual */
    uint32_t down_act_type;
    uint32_t _pad0;
} fsr4_pc_block_down_bda_t;

typedef struct fsr4_pc_block_up_bda {
    uint64_t src_bda;
    uint64_t skip_bda;
    uint64_t w_bda;
    uint64_t w_up_bda;
    uint64_t dst_bda;
    uint32_t in_w;
    uint32_t in_h;
    uint32_t out_w;
    uint32_t out_h;
    uint32_t act_type;
    uint32_t flags;              /* bit 0: add residual */
    uint32_t skip_mode;
    uint32_t up_act_type;
} fsr4_pc_block_up_bda_t;

typedef struct fsr4_pc_down2x2_packed {
    uint32_t in_w;
    uint32_t in_h;
    uint32_t out_w;
    uint32_t out_h;
    uint32_t cin;
    uint32_t cout;
    uint32_t act_type;
    uint32_t _pad0;
} fsr4_pc_down2x2_packed_t;

typedef struct fsr4_pc_down2x2_ane {
    uint32_t in_w;
    uint32_t in_h;
    uint32_t out_w;
    uint32_t out_h;
    uint32_t cin;
    uint32_t cout;
    uint32_t dst_row_stride_f16;
    uint32_t act_type;
} fsr4_pc_down2x2_ane_t;

typedef struct fsr4_pc_up2x2_packed {
    uint32_t in_w;
    uint32_t in_h;
    uint32_t out_w;
    uint32_t out_h;
    uint32_t cin;
    uint32_t cout;
    uint32_t skip_mode;
    uint32_t act_type;
} fsr4_pc_up2x2_packed_t;

typedef struct fsr4_pc_up2x2_ane {
    uint32_t ane_w;
    uint32_t ane_h;
    uint32_t s1_w;
    uint32_t s1_h;
    uint32_t ane_channels;
    uint32_t ane_row_stride_f16;
    uint32_t ane_in_mode;
    uint32_t skip_mode;
    uint32_t act_type;
    uint32_t _pad[3];
} fsr4_pc_up2x2_ane_t;

typedef struct fsr4_pc_head_d2s {
    uint32_t out_w;
    uint32_t out_h;
    uint32_t s1_w;
    uint32_t s1_h;
    uint32_t planar_row_stride_f16;
    uint32_t out_mode;           /* 0 = direct D2S RGBA16F, 1 = 32-ch planar FP16 */
    uint32_t act_type;
    uint32_t _pad0;
} fsr4_pc_head_d2s_t;

typedef struct fsr4_pc_s1_block_head {
    uint32_t out_w;
    uint32_t out_h;
    uint32_t s1_w;
    uint32_t s1_h;
    uint32_t planar_row_stride_f16;
    uint32_t out_mode;           /* 0 = direct D2S RGBA16F, 1 = 32-ch planar FP16 */
    uint32_t act_type;           /* block activation (ReLU) */
    uint32_t flags;              /* bit 0: add residual, bits 8..15: head_act */
    uint32_t out_y_limit;        /* 0 = out_h; >0 = clamp out_mode==0 direct D2S stores to [0..min(out_h, out_y_limit)) */
    uint32_t _pad[3];
} fsr4_pc_s1_block_head_t;

typedef struct fsr4_dispatch_dims {
    uint32_t groups_x;
    uint32_t groups_y;
    uint32_t groups_z;
    uint32_t local_x;
    uint32_t local_y;
    uint32_t local_z;
} fsr4_dispatch_dims_t;

/* Retrieve embedded SPIR-V bytecode for a shader. */
bool fsr4_hybrid_get_shader_spv(
    fsr4_hybrid_shader_id_t id,
    const uint32_t **out_words,
    size_t *out_word_count
);

const char *fsr4_hybrid_shader_name(fsr4_hybrid_shader_id_t id);

/* Populate tile_stitch push constants directly from a validated tile plan. */
bool fsr4_tile_stitch_fill_pc(
    const fsr4_tile_plan_t *plan,
    uint32_t stitch_mode,
    fsr4_pc_tile_stitch_t *out_pc
);

/* Compute Vulkan vkCmdDispatch group counts for each shader. */
fsr4_dispatch_dims_t fsr4_dispatch_scale1(uint32_t s1_w, uint32_t s1_h);
fsr4_dispatch_dims_t fsr4_dispatch_tile_pack(uint32_t dst_w, uint32_t dst_h);
fsr4_dispatch_dims_t fsr4_dispatch_conv1x1(uint32_t width, uint32_t height, uint32_t cout);
fsr4_dispatch_dims_t fsr4_dispatch_dw3x3(uint32_t width, uint32_t height, uint32_t channels);
fsr4_dispatch_dims_t fsr4_dispatch_dense3x3(uint32_t width, uint32_t height, uint32_t cout);
fsr4_dispatch_dims_t fsr4_dispatch_pconv3x3(uint32_t width, uint32_t height, uint32_t total_channels);
fsr4_dispatch_dims_t fsr4_dispatch_down2x2(uint32_t out_w, uint32_t out_h, uint32_t cout);
fsr4_dispatch_dims_t fsr4_dispatch_up2x2_skip(uint32_t in_w, uint32_t in_h, uint32_t c_up, uint32_t c_skip, uint32_t skip_mode);
fsr4_dispatch_dims_t fsr4_dispatch_tile_stitch(uint32_t out_w, uint32_t out_h);
fsr4_dispatch_dims_t fsr4_dispatch_tile_stitch_ane(uint32_t out_w, uint32_t out_h, uint32_t split_y);
fsr4_dispatch_dims_t fsr4_dispatch_fused_16x16(uint32_t width, uint32_t height, uint32_t groups_z);
fsr4_dispatch_dims_t fsr4_dispatch_s2_block(uint32_t width, uint32_t height);
fsr4_dispatch_dims_t fsr4_dispatch_s3_block(uint32_t width, uint32_t height);
fsr4_dispatch_dims_t fsr4_dispatch_cmat_16x8(uint32_t width, uint32_t height);
fsr4_dispatch_dims_t fsr4_dispatch_cmat_16x16(uint32_t width, uint32_t height);
fsr4_dispatch_dims_t fsr4_dispatch_s3_block_cmat(uint32_t width, uint32_t height);
fsr4_dispatch_dims_t fsr4_dispatch_down2x2_packed(uint32_t out_w, uint32_t out_h, uint32_t cout);
fsr4_dispatch_dims_t fsr4_dispatch_up2x2_packed(uint32_t in_w, uint32_t in_h, uint32_t cout);
fsr4_dispatch_dims_t fsr4_dispatch_down2x2_packed_cmat(uint32_t out_w, uint32_t out_h, uint32_t cout);
fsr4_dispatch_dims_t fsr4_dispatch_up2x2_packed_cmat(uint32_t in_w, uint32_t in_h, uint32_t cout);
fsr4_dispatch_dims_t fsr4_dispatch_up2x2_ane_cmat(uint32_t grid_w, uint32_t grid_h, uint32_t ane_in_mode);

#ifdef __cplusplus
}
#endif

#endif /* FSR4_HYBRID_SHADERS_H */
