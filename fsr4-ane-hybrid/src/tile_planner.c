/* SPDX-License-Identifier: MIT */
#include "fsr4_hybrid_tile.h"
#include "fsr4_hybrid_protocol.h"

#include <math.h>
#include <stddef.h>
#include <string.h>

#define FSR4_TILE_MIN_DIM_PX 32u
#define FSR4_TILE_MAX_DIM_PX 8192u

static uint32_t fsr4_fnv1a_32_local(const void *data, size_t len)
{
    const uint8_t *p = (const uint8_t *)data;
    uint32_t h = 2166136261U;
    for (size_t i = 0; i < len; ++i) {
        h ^= (uint32_t)p[i];
        h *= 16777619U;
    }
    return h;
}

static void fsr4_desc_finalize(fsr4_hybrid_ane_descriptor_t *desc)
{
    desc->magic = FSR4_ANE_MAGIC;
    desc->magic_ex = FSR4_ANE_MAGIC_EX;
    desc->version = FSR4_ANE_PROTOCOL_VERSION;
    desc->reserved0 = 0u;
    desc->reserved1 = 0u;
    desc->checksum = fsr4_fnv1a_32_local(desc, offsetof(fsr4_hybrid_ane_descriptor_t, checksum));
}

static bool fsr4_compute_strip_layouts(uint32_t out_w, fsr4_tile_strip_t *strip)
{
    uint32_t w1 = out_w / 2u;
    uint32_t w2 = fsr4_align_up_u32(out_w, 4u) / 4u;
    uint32_t w3 = fsr4_align_up_u32(out_w, 8u) / 8u;

    uint32_t h1 = strip->padded_h / 2u;
    uint32_t h2 = strip->padded_h / 4u;
    uint32_t h3 = strip->padded_h / 8u;

    if (!fsr4_surface_layout_compute(FSR4_S2D_IN_CHANNELS, h1, w1, &strip->s2d_in)) {
        return false;
    }
    if (!fsr4_surface_layout_compute(FSR4_SCALE1_CHANNELS, h1, w1, &strip->scale1)) {
        return false;
    }
    if (!fsr4_surface_layout_compute(FSR4_SCALE2_CHANNELS, h2, w2, &strip->scale2)) {
        return false;
    }
    if (!fsr4_surface_layout_compute(FSR4_SCALE3_CHANNELS, h3, w3, &strip->scale3)) {
        return false;
    }
    if (!fsr4_surface_layout_compute(FSR4_PRE_D2S_OUT_CHANNELS, h1, w1, &strip->pre_d2s_out)) {
        return false;
    }
    return true;
}

static bool fsr4_validate_strip_layouts(uint32_t out_w, const fsr4_tile_strip_t *strip)
{
    fsr4_tile_strip_t ref;
    memset(&ref, 0, sizeof(ref));
    ref.padded_h = strip->padded_h;
    if (!fsr4_compute_strip_layouts(out_w, &ref)) {
        return false;
    }

    if (memcmp(&ref.s2d_in, &strip->s2d_in, sizeof(ref.s2d_in)) != 0 ||
        memcmp(&ref.scale1, &strip->scale1, sizeof(ref.scale1)) != 0 ||
        memcmp(&ref.scale2, &strip->scale2, sizeof(ref.scale2)) != 0 ||
        memcmp(&ref.scale3, &strip->scale3, sizeof(ref.scale3)) != 0 ||
        memcmp(&ref.pre_d2s_out, &strip->pre_d2s_out, sizeof(ref.pre_d2s_out)) != 0) {
        return false;
    }

    if ((strip->s2d_in.row_stride_bytes % FSR4_ANE_ROW_ALIGN_BYTES) != 0u ||
        (strip->scale1.row_stride_bytes % FSR4_ANE_ROW_ALIGN_BYTES) != 0u ||
        (strip->scale2.row_stride_bytes % FSR4_ANE_ROW_ALIGN_BYTES) != 0u ||
        (strip->scale3.row_stride_bytes % FSR4_ANE_ROW_ALIGN_BYTES) != 0u ||
        (strip->pre_d2s_out.row_stride_bytes % FSR4_ANE_ROW_ALIGN_BYTES) != 0u) {
        return false;
    }

    if ((strip->s2d_in.dmabuf_bytes % FSR4_ANE_DMABUF_ALIGN) != 0u ||
        (strip->pre_d2s_out.dmabuf_bytes % FSR4_ANE_DMABUF_ALIGN) != 0u) {
        return false;
    }
    return true;
}

bool fsr4_tile_plan_compute(
    uint32_t out_w,
    uint32_t out_h,
    float gpu_fraction,
    uint32_t halo_px,
    fsr4_tile_plan_t *out)
{
    if (!out) {
        return false;
    }
    if (out_w < FSR4_TILE_MIN_DIM_PX || out_h < FSR4_TILE_MIN_DIM_PX ||
        out_w > FSR4_TILE_MAX_DIM_PX || out_h > FSR4_TILE_MAX_DIM_PX) {
        return false;
    }
    if ((out_w & 1u) != 0u || (out_h & 1u) != 0u) {
        return false;
    }
    if (isnan(gpu_fraction) || isinf(gpu_fraction) ||
        gpu_fraction < 0.0f || gpu_fraction > 1.0f) {
        return false;
    }

    uint32_t eff_halo = (halo_px == 0u) ? FSR4_TILE_DEFAULT_HALO_PX : halo_px;
    if (eff_halo < FSR4_TILE_MIN_HALO_PX || (eff_halo % FSR4_TILE_ALIGN_PX) != 0u) {
        return false;
    }

    memset(out, 0, sizeof(*out));
    out->out_w = out_w;
    out->out_h = out_h;
    out->halo_px = eff_halo;
    out->requested_gpu_fraction = gpu_fraction;

    uint32_t split_y = 0u;
    if (gpu_fraction <= 0.0f) {
        split_y = 0u;
    } else if (gpu_fraction >= 1.0f) {
        split_y = out_h;
    } else {
        double raw = (double)gpu_fraction * (double)out_h;
        uint32_t rounded = (uint32_t)llround(raw);
        /* Round to nearest 16-px alignment boundary for 3-scale phase parity */
        split_y = ((rounded + (FSR4_TILE_ALIGN_PX / 2u)) / FSR4_TILE_ALIGN_PX) * FSR4_TILE_ALIGN_PX;
        uint32_t max_interior = ((out_h - 1u) / FSR4_TILE_ALIGN_PX) * FSR4_TILE_ALIGN_PX;
        if (split_y < FSR4_TILE_ALIGN_PX) {
            split_y = FSR4_TILE_ALIGN_PX;
        }
        if (split_y > max_interior) {
            split_y = max_interior;
        }
    }

    out->split_y = split_y;
    out->effective_gpu_fraction = (float)((double)split_y / (double)out_h);
    out->gpu_active = (split_y > 0u);
    out->ane_active = (split_y < out_h);

    if (out->gpu_active) {
        fsr4_tile_strip_t *g = &out->gpu;
        g->out_y = 0u;
        g->out_h = split_y;
        g->in_y = 0u;
        g->halo_top_px = 0u;

        uint32_t in_end = out_h;
        if (out->ane_active) {
            uint32_t want_end = split_y + eff_halo;
            in_end = (want_end < out_h) ? want_end : out_h;
        }
        g->in_h = in_end - g->in_y;
        g->halo_bottom_px = in_end - split_y;
        g->padded_h = fsr4_align_up_u32(g->in_h, FSR4_TILE_ALIGN_PX);

        if (!fsr4_compute_strip_layouts(out_w, g)) {
            return false;
        }
    }

    if (out->ane_active) {
        fsr4_tile_strip_t *a = &out->ane;
        a->out_y = split_y;
        a->out_h = out_h - split_y;

        if (out->gpu_active) {
            a->in_y = (split_y > eff_halo) ? (split_y - eff_halo) : 0u;
        } else {
            a->in_y = 0u;
        }
        a->halo_top_px = a->out_y - a->in_y;
        a->in_h = out_h - a->in_y;
        a->halo_bottom_px = 0u;
        a->padded_h = fsr4_align_up_u32(a->in_h, FSR4_TILE_ANE_PAD_ALIGN_PX);

        if (!fsr4_compute_strip_layouts(out_w, a)) {
            return false;
        }
    }

    return fsr4_tile_plan_validate(out);
}

bool fsr4_tile_plan_validate(const fsr4_tile_plan_t *plan)
{
    if (!plan) {
        return false;
    }
    if (plan->out_w < FSR4_TILE_MIN_DIM_PX || plan->out_h < FSR4_TILE_MIN_DIM_PX ||
        plan->out_w > FSR4_TILE_MAX_DIM_PX || plan->out_h > FSR4_TILE_MAX_DIM_PX) {
        return false;
    }
    if ((plan->out_w & 1u) != 0u || (plan->out_h & 1u) != 0u) {
        return false;
    }
    if (plan->halo_px < FSR4_TILE_MIN_HALO_PX || (plan->halo_px % FSR4_TILE_ALIGN_PX) != 0u) {
        return false;
    }
    if (plan->split_y > plan->out_h) {
        return false;
    }
    if (!plan->gpu_active && !plan->ane_active) {
        return false;
    }
    if (plan->gpu_active != (plan->split_y > 0u) ||
        plan->ane_active != (plan->split_y < plan->out_h)) {
        return false;
    }

    /* Interior split must be 16-px aligned for 3-scale stride-2 parity. */
    if (plan->gpu_active && plan->ane_active) {
        if ((plan->split_y % FSR4_TILE_ALIGN_PX) != 0u) {
            return false;
        }
    }

    uint32_t covered = 0u;

    if (plan->gpu_active) {
        const fsr4_tile_strip_t *g = &plan->gpu;
        if (g->out_y != 0u || g->out_h != plan->split_y) {
            return false;
        }
        if (g->in_y != 0u || g->halo_top_px != 0u) {
            return false;
        }
        if (g->in_h < g->out_h || g->in_y + g->in_h > plan->out_h) {
            return false;
        }
        if (g->halo_bottom_px != (g->in_y + g->in_h) - (g->out_y + g->out_h)) {
            return false;
        }
        /* Receptive-field guarantee: full halo across split_y unless frame bottom reached. */
        if (plan->ane_active && g->halo_bottom_px < plan->halo_px &&
            (g->in_y + g->in_h) != plan->out_h) {
            return false;
        }
        if (g->padded_h < g->in_h || (g->padded_h % FSR4_TILE_ALIGN_PX) != 0u) {
            return false;
        }
        if (!fsr4_validate_strip_layouts(plan->out_w, g)) {
            return false;
        }
        covered += g->out_h;
    }

    if (plan->ane_active) {
        const fsr4_tile_strip_t *a = &plan->ane;
        if (a->out_y != plan->split_y || a->out_h != (plan->out_h - plan->split_y)) {
            return false;
        }
        if (a->in_y > a->out_y || (a->in_y % FSR4_TILE_ALIGN_PX) != 0u) {
            return false;
        }
        if (a->halo_top_px != (a->out_y - a->in_y) || a->halo_bottom_px != 0u) {
            return false;
        }
        if (a->in_y + a->in_h != plan->out_h) {
            return false;
        }
        /* Receptive-field guarantee: full halo across split_y unless frame top reached. */
        if (plan->gpu_active && a->halo_top_px < plan->halo_px && a->in_y != 0u) {
            return false;
        }
        if (a->padded_h < a->in_h || (a->padded_h % FSR4_TILE_ANE_PAD_ALIGN_PX) != 0u) {
            return false;
        }
        if (!fsr4_validate_strip_layouts(plan->out_w, a)) {
            return false;
        }
        covered += a->out_h;
    }

    /* Exact partition of [0, out_h) with zero gap and zero overlap. */
    return (covered == plan->out_h);
}

bool fsr4_hybrid_build_scale1_descriptor(
    uint32_t out_w,
    uint32_t out_h,
    uint16_t ane_in_channels,
    uint16_t ane_out_channels,
    uint64_t model_hash,
    uint32_t frame_index,
    uint32_t extra_flags,
    fsr4_hybrid_ane_descriptor_t *out_desc)
{
    if (!out_desc) {
        return false;
    }
    if (out_w < 16u || out_h < 16u ||
        out_w > FSR4_TILE_MAX_DIM_PX || out_h > FSR4_TILE_MAX_DIM_PX ||
        (out_w % 4u) != 0u || (out_h % 4u) != 0u) {
        return false;
    }

    uint16_t cin = (ane_in_channels == 0u) ? (uint16_t)FSR4_SCALE2_CHANNELS : ane_in_channels;
    uint16_t cout = (ane_out_channels == 0u) ? (uint16_t)FSR4_SCALE1_CHANNELS : ane_out_channels;
    if (cin > 256u || cout > 256u) {
        return false;
    }

    memset(out_desc, 0, sizeof(*out_desc));
    out_desc->mode = (uint16_t)FSR4_MODE_HYBRID_SCALE1;
    out_desc->flags = extra_flags | FSR4_ANE_FLAG_INPUT_IS_BUFFER | FSR4_ANE_FLAG_OUTPUT_IS_BUFFER;
    out_desc->width = out_w / 4u;
    out_desc->height = out_h / 4u;
    out_desc->in_channels = cin;
    out_desc->out_channels = cout;
    out_desc->tile_x = 0u;
    out_desc->tile_y = 0u;
    out_desc->tile_w = 0u;
    out_desc->tile_h = 0u;
    out_desc->model_hash_lo = (uint32_t)(model_hash & 0xFFFFFFFFULL);
    out_desc->model_hash_hi = (uint32_t)(model_hash >> 32);
    out_desc->in_set = 0u;
    out_desc->in_binding_base = 0u;
    out_desc->out_set = 0u;
    out_desc->out_binding_base = 1u;
    out_desc->frame_index = frame_index;
    fsr4_desc_finalize(out_desc);
    return true;
}

bool fsr4_hybrid_build_tile_descriptor(
    const fsr4_tile_plan_t *plan,
    uint16_t in_channels,
    uint16_t out_channels,
    uint64_t model_hash,
    uint32_t frame_index,
    uint32_t extra_flags,
    fsr4_hybrid_ane_descriptor_t *out_desc)
{
    if (!plan || !out_desc || !plan->ane_active || !fsr4_tile_plan_validate(plan)) {
        return false;
    }

    uint16_t cin = (in_channels == 0u) ? (uint16_t)FSR4_IN_CHANNELS : in_channels;
    uint16_t cout = (out_channels == 0u) ? (uint16_t)FSR4_OUT_CHANNELS : out_channels;
    if (cin > 8u || cout > 8u) {
        return false;
    }

    memset(out_desc, 0, sizeof(*out_desc));
    out_desc->mode = (uint16_t)FSR4_MODE_HYBRID_TILE;
    out_desc->flags = extra_flags;
    out_desc->width = plan->out_w;
    out_desc->height = plan->out_h;
    out_desc->in_channels = cin;
    out_desc->out_channels = cout;
    out_desc->tile_x = 0u;
    out_desc->tile_y = (uint16_t)plan->ane.in_y;
    out_desc->tile_w = (uint16_t)plan->out_w;
    out_desc->tile_h = (uint16_t)plan->ane.in_h;
    out_desc->model_hash_lo = (uint32_t)(model_hash & 0xFFFFFFFFULL);
    out_desc->model_hash_hi = (uint32_t)(model_hash >> 32);
    out_desc->in_set = 0u;
    out_desc->in_binding_base = 0u;
    out_desc->out_set = 0u;
    out_desc->out_binding_base = ((extra_flags & FSR4_ANE_FLAG_INPUT_IS_BUFFER) != 0u) ? 1u : 2u;
    out_desc->frame_index = frame_index;
    fsr4_desc_finalize(out_desc);
    return true;
}
