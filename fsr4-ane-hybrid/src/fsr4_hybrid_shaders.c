/* SPDX-License-Identifier: MIT */
#include "fsr4_hybrid_shaders.h"

#include <string.h>

#include "scale1_stem_enc_spv.h"
#include "scale1_dec_head_spv.h"
#include "tile_pack_s2d_spv.h"
#include "gpu_unet_conv1x1_spv.h"
#include "gpu_unet_dw3x3_spv.h"
#include "gpu_unet_pconv3x3_spv.h"
#include "gpu_unet_down2x2_spv.h"
#include "gpu_unet_up2x2_skip_spv.h"
#include "tile_stitch_spv.h"
#include "gpu_unet_dense3x3_spv.h"
#include "gpu_unet_stem_s2d_spv.h"
#include "gpu_unet_s1_block_spv.h"
#include "gpu_unet_s1_block_head_spv.h"
#include "gpu_unet_s2_block_spv.h"
#include "gpu_unet_s3_block_spv.h"
#include "gpu_unet_s1_block_cmat_spv.h"
#include "gpu_unet_s1_block_head_cmat_spv.h"
#include "gpu_unet_s1_block_down_cmat_spv.h"
#include "gpu_unet_s2_block_cmat_spv.h"
#include "gpu_unet_s2_block_down_cmat_spv.h"
#include "gpu_unet_s2_block_up_cmat_spv.h"
#include "gpu_unet_s3_block_cmat_spv.h"
#include "gpu_unet_s3_block_up_cmat_spv.h"
#include "gpu_unet_down2x2_packed_spv.h"
#include "gpu_unet_down2x2_packed_cmat_spv.h"
#include "gpu_unet_down2x2_ane_spv.h"
#include "gpu_unet_down2x2_ane_cmat_spv.h"
#include "gpu_unet_up2x2_packed_spv.h"
#include "gpu_unet_up2x2_packed_cmat_spv.h"
#include "gpu_unet_up2x2_ane_spv.h"
#include "gpu_unet_up2x2_ane_cmat_spv.h"
#include "gpu_unet_head_d2s_spv.h"
#include "gpu_unet_s1_block_cmat_bda_spv.h"
#include "gpu_unet_s1_block_down_cmat_bda_spv.h"
#include "gpu_unet_s2_block_cmat_bda_spv.h"
#include "gpu_unet_s2_block_down_cmat_bda_spv.h"
#include "gpu_unet_s2_block_up_cmat_bda_spv.h"
#include "gpu_unet_s3_block_cmat_bda_spv.h"
#include "gpu_unet_s3_block_up_cmat_bda_spv.h"

_Static_assert(sizeof(fsr4_pc_scale1_stem_enc_t) == 64u, "scale1_stem_enc PC must be 64B");
_Static_assert(sizeof(fsr4_pc_scale1_dec_head_t) == 64u, "scale1_dec_head PC must be 64B");
_Static_assert(sizeof(fsr4_pc_tile_pack_s2d_t)   == 32u, "tile_pack_s2d PC must be 32B");
_Static_assert(sizeof(fsr4_pc_conv1x1_t)         == 32u, "conv1x1 PC must be 32B");
_Static_assert(sizeof(fsr4_pc_dw3x3_t)           == 32u, "dw3x3 PC must be 32B");
_Static_assert(sizeof(fsr4_pc_dense3x3_t)        == 32u, "dense3x3 PC must be 32B");
_Static_assert(sizeof(fsr4_pc_pconv3x3_t)        == 48u, "pconv3x3 PC must be 48B");
_Static_assert(sizeof(fsr4_pc_down2x2_t)         == 48u, "down2x2 PC must be 48B");
_Static_assert(sizeof(fsr4_pc_up2x2_skip_t)      == 48u, "up2x2_skip PC must be 48B");
_Static_assert(sizeof(fsr4_pc_tile_stitch_t)     == 48u, "tile_stitch PC must be 48B");
_Static_assert(sizeof(fsr4_pc_stem_s2d_t)        == 32u, "stem_s2d PC must be 32B");
_Static_assert(sizeof(fsr4_pc_fused_block_t)     == 16u, "fused_block PC must be 16B");
_Static_assert(sizeof(fsr4_pc_block_down_t)      == 32u, "block_down PC must be 32B");
_Static_assert(sizeof(fsr4_pc_block_up_t)        == 32u, "block_up PC must be 32B");
_Static_assert(sizeof(fsr4_pc_down2x2_packed_t)  == 32u, "down2x2_packed PC must be 32B");
_Static_assert(sizeof(fsr4_pc_down2x2_ane_t)     == 32u, "down2x2_ane PC must be 32B");
_Static_assert(sizeof(fsr4_pc_up2x2_packed_t)    == 32u, "up2x2_packed PC must be 32B");
_Static_assert(sizeof(fsr4_pc_up2x2_ane_t)       == 48u, "up2x2_ane PC must be 48B");
_Static_assert(sizeof(fsr4_pc_head_d2s_t)        == 32u, "head_d2s PC must be 32B");
_Static_assert(sizeof(fsr4_pc_s1_block_head_t)   == 48u, "s1_block_head PC must be 48B");
_Static_assert(sizeof(fsr4_pc_fused_block_bda_t) == 40u, "fused_block_bda PC must be 40B");
_Static_assert(sizeof(fsr4_pc_block_down_bda_t)  == 72u, "block_down_bda PC must be 72B");
_Static_assert(sizeof(fsr4_pc_block_up_bda_t)    == 72u, "block_up_bda PC must be 72B");

typedef struct fsr4_shader_entry {
    const char *name;
    const uint32_t *words;
    size_t word_count;
} fsr4_shader_entry_t;

static const fsr4_shader_entry_t k_shaders[FSR4_SHADER_COUNT] = {
    [FSR4_SHADER_SCALE1_STEM_ENC] = {
        "scale1_stem_enc",
        fsr4_spv_scale1_stem_enc_words,
        sizeof(fsr4_spv_scale1_stem_enc_words) / sizeof(uint32_t),
    },
    [FSR4_SHADER_SCALE1_DEC_HEAD] = {
        "scale1_dec_head",
        fsr4_spv_scale1_dec_head_words,
        sizeof(fsr4_spv_scale1_dec_head_words) / sizeof(uint32_t),
    },
    [FSR4_SHADER_TILE_PACK_S2D] = {
        "tile_pack_s2d",
        fsr4_spv_tile_pack_s2d_words,
        sizeof(fsr4_spv_tile_pack_s2d_words) / sizeof(uint32_t),
    },
    [FSR4_SHADER_GPU_UNET_CONV1X1] = {
        "gpu_unet_conv1x1",
        fsr4_spv_gpu_unet_conv1x1_words,
        sizeof(fsr4_spv_gpu_unet_conv1x1_words) / sizeof(uint32_t),
    },
    [FSR4_SHADER_GPU_UNET_DW3X3] = {
        "gpu_unet_dw3x3",
        fsr4_spv_gpu_unet_dw3x3_words,
        sizeof(fsr4_spv_gpu_unet_dw3x3_words) / sizeof(uint32_t),
    },
    [FSR4_SHADER_GPU_UNET_PCONV3X3] = {
        "gpu_unet_pconv3x3",
        fsr4_spv_gpu_unet_pconv3x3_words,
        sizeof(fsr4_spv_gpu_unet_pconv3x3_words) / sizeof(uint32_t),
    },
    [FSR4_SHADER_GPU_UNET_DOWN2X2] = {
        "gpu_unet_down2x2",
        fsr4_spv_gpu_unet_down2x2_words,
        sizeof(fsr4_spv_gpu_unet_down2x2_words) / sizeof(uint32_t),
    },
    [FSR4_SHADER_GPU_UNET_UP2X2_SKIP] = {
        "gpu_unet_up2x2_skip",
        fsr4_spv_gpu_unet_up2x2_skip_words,
        sizeof(fsr4_spv_gpu_unet_up2x2_skip_words) / sizeof(uint32_t),
    },
    [FSR4_SHADER_TILE_STITCH] = {
        "tile_stitch",
        fsr4_spv_tile_stitch_words,
        sizeof(fsr4_spv_tile_stitch_words) / sizeof(uint32_t),
    },
    [FSR4_SHADER_GPU_UNET_DENSE3X3] = {
        "gpu_unet_dense3x3",
        fsr4_spv_gpu_unet_dense3x3_words,
        sizeof(fsr4_spv_gpu_unet_dense3x3_words) / sizeof(uint32_t),
    },
    [FSR4_SHADER_GPU_UNET_STEM_S2D] = {
        "gpu_unet_stem_s2d",
        fsr4_spv_gpu_unet_stem_s2d_words,
        sizeof(fsr4_spv_gpu_unet_stem_s2d_words) / sizeof(uint32_t),
    },
    [FSR4_SHADER_GPU_UNET_S1_BLOCK] = {
        "gpu_unet_s1_block",
        fsr4_spv_gpu_unet_s1_block_words,
        sizeof(fsr4_spv_gpu_unet_s1_block_words) / sizeof(uint32_t),
    },
    [FSR4_SHADER_GPU_UNET_S2_BLOCK] = {
        "gpu_unet_s2_block",
        fsr4_spv_gpu_unet_s2_block_words,
        sizeof(fsr4_spv_gpu_unet_s2_block_words) / sizeof(uint32_t),
    },
    [FSR4_SHADER_GPU_UNET_S3_BLOCK] = {
        "gpu_unet_s3_block",
        fsr4_spv_gpu_unet_s3_block_words,
        sizeof(fsr4_spv_gpu_unet_s3_block_words) / sizeof(uint32_t),
    },
    [FSR4_SHADER_GPU_UNET_DOWN2X2_PACKED] = {
        "gpu_unet_down2x2_packed",
        fsr4_spv_gpu_unet_down2x2_packed_words,
        sizeof(fsr4_spv_gpu_unet_down2x2_packed_words) / sizeof(uint32_t),
    },
    [FSR4_SHADER_GPU_UNET_DOWN2X2_ANE] = {
        "gpu_unet_down2x2_ane",
        fsr4_spv_gpu_unet_down2x2_ane_words,
        sizeof(fsr4_spv_gpu_unet_down2x2_ane_words) / sizeof(uint32_t),
    },
    [FSR4_SHADER_GPU_UNET_UP2X2_PACKED] = {
        "gpu_unet_up2x2_packed",
        fsr4_spv_gpu_unet_up2x2_packed_words,
        sizeof(fsr4_spv_gpu_unet_up2x2_packed_words) / sizeof(uint32_t),
    },
    [FSR4_SHADER_GPU_UNET_UP2X2_ANE] = {
        "gpu_unet_up2x2_ane",
        fsr4_spv_gpu_unet_up2x2_ane_words,
        sizeof(fsr4_spv_gpu_unet_up2x2_ane_words) / sizeof(uint32_t),
    },
    [FSR4_SHADER_GPU_UNET_HEAD_D2S] = {
        "gpu_unet_head_d2s",
        fsr4_spv_gpu_unet_head_d2s_words,
        sizeof(fsr4_spv_gpu_unet_head_d2s_words) / sizeof(uint32_t),
    },
    [FSR4_SHADER_GPU_UNET_S1_BLOCK_HEAD] = {
        "gpu_unet_s1_block_head",
        fsr4_spv_gpu_unet_s1_block_head_words,
        sizeof(fsr4_spv_gpu_unet_s1_block_head_words) / sizeof(uint32_t),
    },
    [FSR4_SHADER_GPU_UNET_S1_BLOCK_CMAT] = {
        "gpu_unet_s1_block_cmat",
        fsr4_spv_gpu_unet_s1_block_cmat_words,
        sizeof(fsr4_spv_gpu_unet_s1_block_cmat_words) / sizeof(uint32_t),
    },
    [FSR4_SHADER_GPU_UNET_S1_BLOCK_HEAD_CMAT] = {
        "gpu_unet_s1_block_head_cmat",
        fsr4_spv_gpu_unet_s1_block_head_cmat_words,
        sizeof(fsr4_spv_gpu_unet_s1_block_head_cmat_words) / sizeof(uint32_t),
    },
    [FSR4_SHADER_GPU_UNET_S2_BLOCK_CMAT] = {
        "gpu_unet_s2_block_cmat",
        fsr4_spv_gpu_unet_s2_block_cmat_words,
        sizeof(fsr4_spv_gpu_unet_s2_block_cmat_words) / sizeof(uint32_t),
    },
    [FSR4_SHADER_GPU_UNET_S3_BLOCK_CMAT] = {
        "gpu_unet_s3_block_cmat",
        fsr4_spv_gpu_unet_s3_block_cmat_words,
        sizeof(fsr4_spv_gpu_unet_s3_block_cmat_words) / sizeof(uint32_t),
    },
    [FSR4_SHADER_GPU_UNET_DOWN2X2_PACKED_CMAT] = {
        "gpu_unet_down2x2_packed_cmat",
        fsr4_spv_gpu_unet_down2x2_packed_cmat_words,
        sizeof(fsr4_spv_gpu_unet_down2x2_packed_cmat_words) / sizeof(uint32_t),
    },
    [FSR4_SHADER_GPU_UNET_DOWN2X2_ANE_CMAT] = {
        "gpu_unet_down2x2_ane_cmat",
        fsr4_spv_gpu_unet_down2x2_ane_cmat_words,
        sizeof(fsr4_spv_gpu_unet_down2x2_ane_cmat_words) / sizeof(uint32_t),
    },
    [FSR4_SHADER_GPU_UNET_UP2X2_PACKED_CMAT] = {
        "gpu_unet_up2x2_packed_cmat",
        fsr4_spv_gpu_unet_up2x2_packed_cmat_words,
        sizeof(fsr4_spv_gpu_unet_up2x2_packed_cmat_words) / sizeof(uint32_t),
    },
    [FSR4_SHADER_GPU_UNET_UP2X2_ANE_CMAT] = {
        "gpu_unet_up2x2_ane_cmat",
        fsr4_spv_gpu_unet_up2x2_ane_cmat_words,
        sizeof(fsr4_spv_gpu_unet_up2x2_ane_cmat_words) / sizeof(uint32_t),
    },
    [FSR4_SHADER_GPU_UNET_S1_BLOCK_DOWN_CMAT] = {
        "gpu_unet_s1_block_down_cmat",
        fsr4_spv_gpu_unet_s1_block_down_cmat_words,
        sizeof(fsr4_spv_gpu_unet_s1_block_down_cmat_words) / sizeof(uint32_t),
    },
    [FSR4_SHADER_GPU_UNET_S2_BLOCK_DOWN_CMAT] = {
        "gpu_unet_s2_block_down_cmat",
        fsr4_spv_gpu_unet_s2_block_down_cmat_words,
        sizeof(fsr4_spv_gpu_unet_s2_block_down_cmat_words) / sizeof(uint32_t),
    },
    [FSR4_SHADER_GPU_UNET_S3_BLOCK_UP_CMAT] = {
        "gpu_unet_s3_block_up_cmat",
        fsr4_spv_gpu_unet_s3_block_up_cmat_words,
        sizeof(fsr4_spv_gpu_unet_s3_block_up_cmat_words) / sizeof(uint32_t),
    },
    [FSR4_SHADER_GPU_UNET_S2_BLOCK_UP_CMAT] = {
        "gpu_unet_s2_block_up_cmat",
        fsr4_spv_gpu_unet_s2_block_up_cmat_words,
        sizeof(fsr4_spv_gpu_unet_s2_block_up_cmat_words) / sizeof(uint32_t),
    },
    [FSR4_SHADER_GPU_UNET_S1_BLOCK_CMAT_BDA] = {
        "gpu_unet_s1_block_cmat_bda",
        fsr4_spv_gpu_unet_s1_block_cmat_bda_words,
        sizeof(fsr4_spv_gpu_unet_s1_block_cmat_bda_words) / sizeof(uint32_t),
    },
    [FSR4_SHADER_GPU_UNET_S1_BLOCK_DOWN_CMAT_BDA] = {
        "gpu_unet_s1_block_down_cmat_bda",
        fsr4_spv_gpu_unet_s1_block_down_cmat_bda_words,
        sizeof(fsr4_spv_gpu_unet_s1_block_down_cmat_bda_words) / sizeof(uint32_t),
    },
    [FSR4_SHADER_GPU_UNET_S2_BLOCK_CMAT_BDA] = {
        "gpu_unet_s2_block_cmat_bda",
        fsr4_spv_gpu_unet_s2_block_cmat_bda_words,
        sizeof(fsr4_spv_gpu_unet_s2_block_cmat_bda_words) / sizeof(uint32_t),
    },
    [FSR4_SHADER_GPU_UNET_S2_BLOCK_DOWN_CMAT_BDA] = {
        "gpu_unet_s2_block_down_cmat_bda",
        fsr4_spv_gpu_unet_s2_block_down_cmat_bda_words,
        sizeof(fsr4_spv_gpu_unet_s2_block_down_cmat_bda_words) / sizeof(uint32_t),
    },
    [FSR4_SHADER_GPU_UNET_S2_BLOCK_UP_CMAT_BDA] = {
        "gpu_unet_s2_block_up_cmat_bda",
        fsr4_spv_gpu_unet_s2_block_up_cmat_bda_words,
        sizeof(fsr4_spv_gpu_unet_s2_block_up_cmat_bda_words) / sizeof(uint32_t),
    },
    [FSR4_SHADER_GPU_UNET_S3_BLOCK_CMAT_BDA] = {
        "gpu_unet_s3_block_cmat_bda",
        fsr4_spv_gpu_unet_s3_block_cmat_bda_words,
        sizeof(fsr4_spv_gpu_unet_s3_block_cmat_bda_words) / sizeof(uint32_t),
    },
    [FSR4_SHADER_GPU_UNET_S3_BLOCK_UP_CMAT_BDA] = {
        "gpu_unet_s3_block_up_cmat_bda",
        fsr4_spv_gpu_unet_s3_block_up_cmat_bda_words,
        sizeof(fsr4_spv_gpu_unet_s3_block_up_cmat_bda_words) / sizeof(uint32_t),
    },
};

static uint32_t fsr4_div_ceil_u32(uint32_t a, uint32_t b)
{
    return (a == 0u || b == 0u) ? 0u : ((a + b - 1u) / b);
}

bool fsr4_hybrid_get_shader_spv(
    fsr4_hybrid_shader_id_t id,
    const uint32_t **out_words,
    size_t *out_word_count)
{
    if ((uint32_t)id >= (uint32_t)FSR4_SHADER_COUNT || !out_words || !out_word_count) {
        return false;
    }
    *out_words = k_shaders[id].words;
    *out_word_count = k_shaders[id].word_count;
    return (*out_words != NULL && *out_word_count > 0u);
}

const char *fsr4_hybrid_shader_name(fsr4_hybrid_shader_id_t id)
{
    if ((uint32_t)id >= (uint32_t)FSR4_SHADER_COUNT) {
        return "unknown";
    }
    return k_shaders[id].name;
}

bool fsr4_tile_stitch_fill_pc(
    const fsr4_tile_plan_t *plan,
    uint32_t stitch_mode,
    fsr4_pc_tile_stitch_t *out_pc)
{
    if (!plan || !out_pc || stitch_mode > (uint32_t)FSR4_STITCH_ANE_ONLY_8CH || !fsr4_tile_plan_validate(plan)) {
        return false;
    }

    bool is_d2s = (stitch_mode == (uint32_t)FSR4_STITCH_BOTH_D2S_32CH ||
                   stitch_mode == (uint32_t)FSR4_STITCH_ANE_ONLY_D2S_32CH);

    memset(out_pc, 0, sizeof(*out_pc));
    out_pc->out_w = plan->out_w;
    out_pc->out_h = plan->out_h;
    out_pc->split_y = plan->split_y;
    out_pc->mode = stitch_mode;

    if (plan->gpu_active) {
        out_pc->gpu_strip_h_half = plan->gpu.padded_h / 2u;
        out_pc->gpu_row_stride_f16 = is_d2s
            ? plan->gpu.pre_d2s_out.row_stride_f16
            : fsr4_ane_row_stride_f16(plan->out_w);
    }

    if (plan->ane_active) {
        out_pc->ane_strip_h_half = plan->ane.padded_h / 2u;
        out_pc->ane_row_stride_f16 = is_d2s
            ? plan->ane.pre_d2s_out.row_stride_f16
            : fsr4_ane_row_stride_f16(plan->out_w);
        out_pc->ane_crop_top_px = plan->ane.halo_top_px;
    }

    return true;
}

fsr4_dispatch_dims_t fsr4_dispatch_scale1(uint32_t s1_w, uint32_t s1_h)
{
    fsr4_dispatch_dims_t d;
    d.local_x = 16u;
    d.local_y = 8u;
    d.local_z = 1u;
    d.groups_x = fsr4_div_ceil_u32(s1_w, d.local_x);
    d.groups_y = fsr4_div_ceil_u32(s1_h, d.local_y);
    d.groups_z = 1u;
    return d;
}

fsr4_dispatch_dims_t fsr4_dispatch_tile_pack(uint32_t dst_w, uint32_t dst_h)
{
    fsr4_dispatch_dims_t d;
    d.local_x = 16u;
    d.local_y = 8u;
    d.local_z = 1u;
    d.groups_x = fsr4_div_ceil_u32(dst_w, d.local_x);
    d.groups_y = fsr4_div_ceil_u32(dst_h, d.local_y);
    d.groups_z = 1u;
    return d;
}

fsr4_dispatch_dims_t fsr4_dispatch_conv1x1(uint32_t width, uint32_t height, uint32_t cout)
{
    fsr4_dispatch_dims_t d;
    d.local_x = 16u;
    d.local_y = 8u;
    d.local_z = 1u;
    d.groups_x = fsr4_div_ceil_u32(width, d.local_x);
    d.groups_y = fsr4_div_ceil_u32(height, d.local_y);
    d.groups_z = fsr4_div_ceil_u32(cout, 4u);
    return d;
}

fsr4_dispatch_dims_t fsr4_dispatch_dw3x3(uint32_t width, uint32_t height, uint32_t channels)
{
    fsr4_dispatch_dims_t d;
    d.local_x = 16u;
    d.local_y = 8u;
    d.local_z = 1u;
    d.groups_x = fsr4_div_ceil_u32(width, d.local_x);
    d.groups_y = fsr4_div_ceil_u32(height, d.local_y);
    d.groups_z = fsr4_div_ceil_u32(channels, 4u);
    return d;
}

fsr4_dispatch_dims_t fsr4_dispatch_dense3x3(uint32_t width, uint32_t height, uint32_t cout)
{
    fsr4_dispatch_dims_t d;
    d.local_x = 16u;
    d.local_y = 8u;
    d.local_z = 1u;
    d.groups_x = fsr4_div_ceil_u32(width, d.local_x);
    d.groups_y = fsr4_div_ceil_u32(height, d.local_y);
    d.groups_z = fsr4_div_ceil_u32(cout, 4u);
    return d;
}

fsr4_dispatch_dims_t fsr4_dispatch_pconv3x3(uint32_t width, uint32_t height, uint32_t total_channels)
{
    fsr4_dispatch_dims_t d;
    d.local_x = 16u;
    d.local_y = 8u;
    d.local_z = 1u;
    d.groups_x = fsr4_div_ceil_u32(width, d.local_x);
    d.groups_y = fsr4_div_ceil_u32(height, d.local_y);
    d.groups_z = fsr4_div_ceil_u32(total_channels, 4u);
    return d;
}

fsr4_dispatch_dims_t fsr4_dispatch_down2x2(uint32_t out_w, uint32_t out_h, uint32_t cout)
{
    fsr4_dispatch_dims_t d;
    d.local_x = 16u;
    d.local_y = 8u;
    d.local_z = 1u;
    d.groups_x = fsr4_div_ceil_u32(out_w, d.local_x);
    d.groups_y = fsr4_div_ceil_u32(out_h, d.local_y);
    d.groups_z = fsr4_div_ceil_u32(cout, 4u);
    return d;
}

fsr4_dispatch_dims_t fsr4_dispatch_up2x2_skip(
    uint32_t in_w,
    uint32_t in_h,
    uint32_t c_up,
    uint32_t c_skip,
    uint32_t skip_mode)
{
    uint32_t total_out = (skip_mode == FSR4_UP_SKIP_CONCAT) ? (c_up + c_skip) : c_up;
    fsr4_dispatch_dims_t d;
    d.local_x = 16u;
    d.local_y = 8u;
    d.local_z = 1u;
    d.groups_x = fsr4_div_ceil_u32(in_w, d.local_x);
    d.groups_y = fsr4_div_ceil_u32(in_h, d.local_y);
    d.groups_z = fsr4_div_ceil_u32(total_out, 4u);
    return d;
}

fsr4_dispatch_dims_t fsr4_dispatch_tile_stitch(uint32_t out_w, uint32_t out_h)
{
    fsr4_dispatch_dims_t d;
    d.local_x = 16u;
    d.local_y = 8u;
    d.local_z = 1u;
    d.groups_x = fsr4_div_ceil_u32(out_w, d.local_x);
    d.groups_y = fsr4_div_ceil_u32(out_h, d.local_y);
    d.groups_z = 1u;
    return d;
}

fsr4_dispatch_dims_t fsr4_dispatch_tile_stitch_ane(uint32_t out_w, uint32_t out_h, uint32_t split_y)
{
    uint32_t ane_h = (out_h > split_y) ? (out_h - split_y) : 0u;
    return fsr4_dispatch_tile_stitch(out_w, ane_h);
}

fsr4_dispatch_dims_t fsr4_dispatch_fused_16x16(uint32_t width, uint32_t height, uint32_t groups_z)
{
    fsr4_dispatch_dims_t d;
    d.local_x = 16u;
    d.local_y = 8u;
    d.local_z = 1u;
    d.groups_x = fsr4_div_ceil_u32(width, 16u);
    d.groups_y = fsr4_div_ceil_u32(height, 16u);
    d.groups_z = groups_z;
    return d;
}

fsr4_dispatch_dims_t fsr4_dispatch_s2_block(uint32_t width, uint32_t height)
{
    fsr4_dispatch_dims_t d;
    d.local_x = 8u;
    d.local_y = 4u;
    d.local_z = 2u;
    d.groups_x = fsr4_div_ceil_u32(width, 16u);
    d.groups_y = fsr4_div_ceil_u32(height, 8u);
    d.groups_z = 1u;
    return d;
}

fsr4_dispatch_dims_t fsr4_dispatch_s3_block(uint32_t width, uint32_t height)
{
    fsr4_dispatch_dims_t d;
    d.local_x = 8u;
    d.local_y = 4u;
    d.local_z = 4u;
    d.groups_x = fsr4_div_ceil_u32(width, 16u);
    d.groups_y = fsr4_div_ceil_u32(height, 8u);
    d.groups_z = 1u;
    return d;
}

fsr4_dispatch_dims_t fsr4_dispatch_cmat_16x8(uint32_t width, uint32_t height)
{
    fsr4_dispatch_dims_t d;
    d.local_x = 32u;
    d.local_y = 4u;
    d.local_z = 1u;
    d.groups_x = fsr4_div_ceil_u32(width, 16u);
    d.groups_y = fsr4_div_ceil_u32(height, 8u);
    d.groups_z = 1u;
    return d;
}

fsr4_dispatch_dims_t fsr4_dispatch_cmat_16x16(uint32_t width, uint32_t height)
{
    fsr4_dispatch_dims_t d;
    d.local_x = 32u;
    d.local_y = 8u;
    d.local_z = 1u;
    d.groups_x = fsr4_div_ceil_u32(width, 16u);
    d.groups_y = fsr4_div_ceil_u32(height, 16u);
    d.groups_z = 1u;
    return d;
}

fsr4_dispatch_dims_t fsr4_dispatch_s3_block_cmat(uint32_t width, uint32_t height)
{
    fsr4_dispatch_dims_t d;
    d.local_x = 32u;
    d.local_y = 8u;
    d.local_z = 1u;
    d.groups_x = fsr4_div_ceil_u32(width, 16u);
    d.groups_y = fsr4_div_ceil_u32(height, 8u);
    d.groups_z = 1u;
    return d;
}

fsr4_dispatch_dims_t fsr4_dispatch_down2x2_packed(uint32_t out_w, uint32_t out_h, uint32_t cout)
{
    return fsr4_dispatch_fused_16x16(out_w, out_h, fsr4_div_ceil_u32(cout, 32u));
}

fsr4_dispatch_dims_t fsr4_dispatch_up2x2_packed(uint32_t in_w, uint32_t in_h, uint32_t cout)
{
    return fsr4_dispatch_fused_16x16(in_w, in_h, fsr4_div_ceil_u32(cout, 16u));
}

fsr4_dispatch_dims_t fsr4_dispatch_down2x2_packed_cmat(uint32_t out_w, uint32_t out_h, uint32_t cout)
{
    fsr4_dispatch_dims_t d;
    d.local_x = 32u;
    d.local_y = 4u;
    d.local_z = 1u;
    d.groups_x = fsr4_div_ceil_u32(out_w, 16u);
    d.groups_y = fsr4_div_ceil_u32(out_h, 8u);
    d.groups_z = fsr4_div_ceil_u32(cout, 32u);
    return d;
}

fsr4_dispatch_dims_t fsr4_dispatch_up2x2_packed_cmat(uint32_t in_w, uint32_t in_h, uint32_t cout)
{
    fsr4_dispatch_dims_t d;
    d.local_x = 32u;
    d.local_y = 4u;
    d.local_z = 1u;
    d.groups_x = fsr4_div_ceil_u32(in_w, 8u);
    d.groups_y = fsr4_div_ceil_u32(in_h, 8u);
    d.groups_z = fsr4_div_ceil_u32(cout, 16u);
    return d;
}

fsr4_dispatch_dims_t fsr4_dispatch_up2x2_ane_cmat(uint32_t grid_w, uint32_t grid_h, uint32_t ane_in_mode)
{
    if (ane_in_mode == (uint32_t)FSR4_SCALE1_ANE_IN_HALF_RES_P2) {
        return fsr4_dispatch_cmat_16x8(grid_w, grid_h);
    }
    return fsr4_dispatch_up2x2_packed_cmat(grid_w, grid_h, 16u);
}
