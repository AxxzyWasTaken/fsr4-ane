/* SPDX-License-Identifier: MIT */
#define _POSIX_C_SOURCE 200809L

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "fsr4_ane_protocol.h"
#include "fsr4_hybrid.h"

/* Compile-time contract verification against fsr4_ane_protocol.h */
_Static_assert((int)FSR4_MODE_AUTO == (int)FSR4_ANE_MODE_AUTO, "AUTO enum mismatch");
_Static_assert((int)FSR4_MODE_PURE_ANE == (int)FSR4_ANE_MODE_PURE_ANE, "PURE_ANE enum mismatch");
_Static_assert((int)FSR4_MODE_HYBRID_SCALE1 == (int)FSR4_ANE_MODE_HYBRID_SCALE1, "HYBRID_SCALE1 enum mismatch");
_Static_assert((int)FSR4_MODE_HYBRID_TILE == (int)FSR4_ANE_MODE_HYBRID_TILE, "HYBRID_TILE enum mismatch");
_Static_assert(sizeof(fsr4_hybrid_ane_descriptor_t) == sizeof(Fsr4AneSentinelHeader),
               "Descriptor size must match Fsr4AneSentinelHeader");
_Static_assert(FSR4_ANE_ROW_ALIGN_BYTES == 64U, "Row align must be 64B");

static int g_failures = 0;
static int g_checks = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        g_checks++;                                                              \
        if (!(cond)) {                                                           \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);      \
            g_failures++;                                                        \
        }                                                                        \
    } while (0)

static bool float_near(float a, float b, float eps)
{
    return fabsf(a - b) <= eps;
}

static void test_stride_and_layouts(void)
{
    const uint32_t widths[] = {
        1u, 15u, 16u, 31u, 32u, 33u, 64u, 240u, 270u, 320u,
        480u, 540u, 640u, 960u, 1280u, 1920u, 2560u, 3440u, 3840u
    };
    const size_t n = sizeof(widths) / sizeof(widths[0]);

    for (size_t i = 0; i < n; ++i) {
        uint32_t w = widths[i];
        uint32_t expected_bytes = fsr4_ane_align_up_u32(w * 2u, 64u);
        CHECK(fsr4_ane_row_stride_bytes(w) == expected_bytes);
        CHECK(fsr4_ane_row_stride_f16(w) == expected_bytes / 2u);
        CHECK(fsr4_ane_row_stride_u32(w) == expected_bytes / 4u);
        CHECK((fsr4_ane_row_stride_bytes(w) % 64u) == 0u);
        CHECK(fsr4_ane_row_stride_f16(w) >= w);

        fsr4_surface_layout_t layout;
        CHECK(fsr4_surface_layout_compute(32u, 135u, w, &layout));
        CHECK(layout.channels == 32u);
        CHECK(layout.height == 135u);
        CHECK(layout.width == w);
        CHECK(layout.row_stride_bytes == expected_bytes);
        CHECK(layout.plane_stride_bytes == (uint64_t)135u * expected_bytes);
        CHECK(layout.total_bytes == (uint64_t)32u * layout.plane_stride_bytes);
        CHECK((layout.dmabuf_bytes % FSR4_ANE_DMABUF_ALIGN) == 0u);
        CHECK(layout.dmabuf_bytes >= layout.total_bytes);
        CHECK(layout.dmabuf_bytes - layout.total_bytes < FSR4_ANE_DMABUF_ALIGN);
    }

    /* Known exact check: 1080p Scale 1 (960x540) and Scale 3 (240x135) */
    fsr4_surface_layout_t s1, s3;
    CHECK(fsr4_surface_layout_compute(28u, 540u, 960u, &s1));
    CHECK(s1.row_stride_bytes == 1920u);
    CHECK(s1.plane_stride_bytes == 1036800ULL);
    CHECK(fsr4_surface_elem_offset_f16(&s1, 3u, 10u, 7u) ==
          3ULL * s1.plane_stride_f16 + 10ULL * s1.row_stride_f16 + 7ULL);

    CHECK(fsr4_surface_layout_compute(64u, 135u, 240u, &s3));
    CHECK(s3.row_stride_bytes == 512u); /* alignUp(480, 64) = 512 */
    CHECK(s3.plane_stride_bytes == 69120ULL);

    /* Packed GPU VRAM skip buffer [H/2, W/2, C] f16vec4-interleaved */
    CHECK(fsr4_gpu_packed_skip_bytes(16u, 540u, 960u) == 540ULL * 960ULL * 16ULL * 2ULL);
    CHECK(fsr4_gpu_packed_skip_bytes(7u, 100u, 200u) == 100ULL * 200ULL * 8ULL * 2ULL);
    CHECK(fsr4_gpu_packed_skip_bytes(0u, 100u, 200u) == 0ULL);

    /* Reject invalid dimensions */
    fsr4_surface_layout_t bad;
    CHECK(!fsr4_surface_layout_compute(0u, 100u, 100u, &bad));
    CHECK(!fsr4_surface_layout_compute(16u, 0u, 100u, &bad));
    CHECK(!fsr4_surface_layout_compute(16u, 100u, 0u, &bad));
    CHECK(!fsr4_surface_layout_compute(16u, 100u, 100u, NULL));
}

static void verify_stitch_coverage(const fsr4_tile_plan_t *plan)
{
    uint8_t *seen = (uint8_t *)calloc(plan->out_h, 1u);
    CHECK(seen != NULL);
    if (!seen) {
        return;
    }

    for (uint32_t stitch_mode = 0u; stitch_mode <= 3u; ++stitch_mode) {
        fsr4_pc_tile_stitch_t pc;
        CHECK(fsr4_tile_stitch_fill_pc(plan, stitch_mode, &pc));
        CHECK(pc.out_w == plan->out_w);
        CHECK(pc.out_h == plan->out_h);
        CHECK(pc.split_y == plan->split_y);
        CHECK(pc.mode == stitch_mode);

        memset(seen, 0, plan->out_h);

        bool ane_only = (stitch_mode == (uint32_t)FSR4_STITCH_ANE_ONLY_D2S_32CH ||
                         stitch_mode == (uint32_t)FSR4_STITCH_ANE_ONLY_8CH);

        if (ane_only) {
            /* Direct-out mode: GPU writes [0..split_y) directly, tile_stitch dispatches ONLY [split_y..out_h) */
            fsr4_dispatch_dims_t d_ane = fsr4_dispatch_tile_stitch_ane(plan->out_w, plan->out_h, plan->split_y);
            uint32_t ane_rows = (plan->out_h > plan->split_y) ? (plan->out_h - plan->split_y) : 0u;
            CHECK(d_ane.groups_x == (plan->out_w + 15u) / 16u);
            CHECK(d_ane.groups_y == (ane_rows + 7u) / 8u);
            CHECK(d_ane.groups_z == 1u);

            for (uint32_t y = 0u; y < plan->split_y; ++y) {
                CHECK(plan->gpu_active);
                CHECK(y >= plan->gpu.out_y && y < plan->gpu.out_y + plan->gpu.out_h);
                CHECK(y < plan->gpu.in_h);
                seen[y]++;
            }
            for (uint32_t gy = 0u; gy < ane_rows; ++gy) {
                uint32_t y = pc.split_y + gy;
                uint32_t local_y = gy + pc.ane_crop_top_px;
                CHECK(plan->ane_active);
                CHECK(y < plan->out_h);
                CHECK(y >= plan->ane.out_y && y < plan->ane.out_y + plan->ane.out_h);
                CHECK(local_y == y - plan->ane.in_y);
                CHECK(local_y >= plan->ane.halo_top_px);
                CHECK(local_y < plan->ane.in_h);
                CHECK((local_y >> 1u) < pc.ane_strip_h_half);
                CHECK((local_y & 15u) == (y & 15u));
                seen[y]++;
            }
        } else {
            for (uint32_t y = 0u; y < plan->out_h; ++y) {
                bool use_gpu = (y < pc.split_y);
                uint32_t local_y = use_gpu ? y : ((y - pc.split_y) + pc.ane_crop_top_px);
                seen[y]++;

                if (use_gpu) {
                    CHECK(plan->gpu_active);
                    CHECK(y >= plan->gpu.out_y && y < plan->gpu.out_y + plan->gpu.out_h);
                    CHECK(local_y < plan->gpu.in_h);
                    CHECK((local_y >> 1u) < pc.gpu_strip_h_half);
                } else {
                    CHECK(plan->ane_active);
                    CHECK(y >= plan->ane.out_y && y < plan->ane.out_y + plan->ane.out_h);
                    CHECK(local_y == y - plan->ane.in_y);
                    CHECK(local_y >= plan->ane.halo_top_px);
                    CHECK(local_y < plan->ane.in_h);
                    CHECK((local_y >> 1u) < pc.ane_strip_h_half);
                    /* Exact 16-px phase parity guarantees 3-scale stride-2 bit identity */
                    CHECK((local_y & 15u) == (y & 15u));
                }
            }
        }

        /* Every pixel row [0..out_h) covered exactly once */
        for (uint32_t y = 0u; y < plan->out_h; ++y) {
            CHECK(seen[y] == 1u);
        }
    }

    /* Verify full receptive-field halo across the seam */
    if (plan->gpu_active && plan->ane_active) {
        CHECK((plan->split_y % 16u) == 0u);
        CHECK((plan->ane.in_y % 16u) == 0u);

        uint32_t gpu_below_seam = (plan->gpu.in_y + plan->gpu.in_h) - plan->split_y;
        uint32_t expected_gpu_halo = (plan->out_h - plan->split_y < plan->halo_px)
                                         ? (plan->out_h - plan->split_y)
                                         : plan->halo_px;
        CHECK(gpu_below_seam == expected_gpu_halo);
        CHECK(plan->gpu.halo_bottom_px == expected_gpu_halo);

        uint32_t ane_above_seam = plan->split_y - plan->ane.in_y;
        uint32_t expected_ane_halo = (plan->split_y < plan->halo_px)
                                         ? plan->split_y
                                         : plan->halo_px;
        CHECK(ane_above_seam == expected_ane_halo);
        CHECK(plan->ane.halo_top_px == expected_ane_halo);
    }

    free(seen);
}

static void test_tile_planner_and_stitching(void)
{
    const struct {
        uint32_t w;
        uint32_t h;
    } modes[] = {
        { 32u,   32u   },
        { 64u,   64u   },
        { 1280u, 720u  },
        { 1728u, 1117u }, /* MacBook Pro 16" notch Retina (odd height!) */
        { 1729u, 1117u }, /* odd width + odd height */
        { 1920u, 1080u }, /* non-16-multiple height */
        { 1921u, 1081u }, /* odd width + odd height */
        { 2560u, 1440u },
        { 3440u, 1440u },
        { 3840u, 2160u },
        { 5120u, 2880u },
    };

    const float fracs[] = { 0.0f, 0.01f, 0.25f, 0.50f, 0.55f, 0.70f, 0.78f, 0.82f, 0.99f, 1.0f };
    const uint32_t halos[] = { 0u, 32u, 48u, 64u };

    for (size_t mi = 0; mi < sizeof(modes) / sizeof(modes[0]); ++mi) {
        for (size_t fi = 0; fi < sizeof(fracs) / sizeof(fracs[0]); ++fi) {
            for (size_t hi = 0; hi < sizeof(halos) / sizeof(halos[0]); ++hi) {
                fsr4_tile_plan_t plan;
                CHECK(fsr4_tile_plan_compute(modes[mi].w, modes[mi].h, fracs[fi], halos[hi], &plan));
                CHECK(fsr4_tile_plan_validate(&plan));
                verify_stitch_coverage(&plan);

                if (plan.gpu_active) {
                    CHECK((plan.gpu.padded_h % 16u) == 0u);
                    CHECK(plan.gpu.padded_h >= plan.gpu.in_h);
                    CHECK((plan.gpu.s2d_in.row_stride_bytes % 64u) == 0u);
                    CHECK((plan.gpu.pre_d2s_out.row_stride_bytes % 64u) == 0u);
                }
                if (plan.ane_active) {
                    CHECK((plan.ane.padded_h % FSR4_TILE_ANE_PAD_ALIGN_PX) == 0u);
                    CHECK(plan.ane.padded_h >= plan.ane.in_h);
                    CHECK(plan.ane.padded_h - plan.ane.in_h < FSR4_TILE_ANE_PAD_ALIGN_PX);
                    CHECK((plan.ane.s2d_in.row_stride_bytes % 64u) == 0u);
                    CHECK((plan.ane.pre_d2s_out.row_stride_bytes % 64u) == 0u);
                }
            }
        }
    }

    /* Spot-check 1080p @ 0.80 GPU fraction, halo=32: 1080 % 8 == 0 -> ZERO dummy bottom rows */
    fsr4_tile_plan_t p1080;
    CHECK(fsr4_tile_plan_compute(1920u, 1080u, 0.80f, 32u, &p1080));
    CHECK(p1080.split_y == 864u);
    CHECK(p1080.gpu.out_y == 0u && p1080.gpu.out_h == 864u);
    CHECK(p1080.gpu.in_y == 0u && p1080.gpu.in_h == 896u && p1080.gpu.padded_h == 896u);
    CHECK(p1080.ane.out_y == 864u && p1080.ane.out_h == 216u);
    CHECK(p1080.ane.in_y == 832u && p1080.ane.in_h == 248u && p1080.ane.padded_h == 248u);
    CHECK(p1080.ane.halo_top_px == 32u);

    /* Spot-check 4K @ 0.70 GPU fraction, halo=32 */
    fsr4_tile_plan_t p4k;
    CHECK(fsr4_tile_plan_compute(3840u, 2160u, 0.70f, 32u, &p4k));
    CHECK(p4k.split_y == 1520u); /* 2160 * 0.70 = 1512 -> nearest 16 = 1520 */
    CHECK(p4k.gpu.out_y == 0u && p4k.gpu.out_h == 1520u);
    CHECK(p4k.gpu.in_y == 0u && p4k.gpu.in_h == 1552u && p4k.gpu.padded_h == 1552u);
    CHECK(p4k.gpu.halo_bottom_px == 32u);
    CHECK(p4k.ane.out_y == 1520u && p4k.ane.out_h == 640u);
    CHECK(p4k.ane.in_y == 1488u && p4k.ane.in_h == 672u && p4k.ane.padded_h == 672u);
    CHECK(p4k.ane.halo_top_px == 32u);

    /* Spot-check 1728x1117 (MacBook Pro 16" notch Retina, odd height!) */
    fsr4_tile_plan_t p_mbp80;
    CHECK(fsr4_tile_plan_compute(1728u, 1117u, 0.80f, 32u, &p_mbp80));
    CHECK(p_mbp80.split_y == 896u);
    CHECK(p_mbp80.gpu_active && p_mbp80.ane_active);
    CHECK(p_mbp80.gpu.out_y == 0u && p_mbp80.gpu.out_h == 896u);
    CHECK(p_mbp80.gpu.in_y == 0u && p_mbp80.gpu.in_h == 928u && p_mbp80.gpu.padded_h == 928u);
    CHECK(p_mbp80.ane.out_y == 896u && p_mbp80.ane.out_h == 221u);
    CHECK(p_mbp80.ane.in_y == 864u && p_mbp80.ane.in_h == 253u && p_mbp80.ane.padded_h == 256u);
    CHECK(p_mbp80.ane.halo_top_px == 32u);
    /* Exact ANE geometry match for cached fsr4_default_h16_post_stem_tile_864x128.hwx */
    CHECK(p_mbp80.ane.scale1.width == 864u && p_mbp80.ane.scale1.height == 128u);

    fsr4_tile_plan_t p_mbp70;
    CHECK(fsr4_tile_plan_compute(1728u, 1117u, 0.70f, 32u, &p_mbp70));
    CHECK(p_mbp70.split_y == 784u);
    CHECK(p_mbp70.ane.in_y == 752u && p_mbp70.ane.in_h == 365u && p_mbp70.ane.padded_h == 368u);
    /* Exact ANE geometry match for cached fsr4_default_h16_post_stem_tile_864x184.hwx */
    CHECK(p_mbp70.ane.scale1.width == 864u && p_mbp70.ane.scale1.height == 184u);

    fsr4_tile_plan_t p_mbp75;
    CHECK(fsr4_tile_plan_compute(1728u, 1117u, 0.75f, 32u, &p_mbp75));
    CHECK(p_mbp75.split_y == 832u);
    CHECK(p_mbp75.ane.in_y == 800u && p_mbp75.ane.in_h == 317u && p_mbp75.ane.padded_h == 320u);
    CHECK(p_mbp75.ane.scale1.width == 864u && p_mbp75.ane.scale1.height == 160u);

    /* Reject invalid inputs */
    fsr4_tile_plan_t bad;
    CHECK(!fsr4_tile_plan_compute(16u, 16u, 0.5f, 32u, &bad));     /* < 32 */
    CHECK(!fsr4_tile_plan_compute(31u, 1080u, 0.5f, 32u, &bad));   /* < 32 */
    CHECK(!fsr4_tile_plan_compute(1920u, 31u, 0.5f, 32u, &bad));   /* < 32 */
    CHECK(!fsr4_tile_plan_compute(3840u, 2160u, -0.1f, 32u, &bad));
    CHECK(!fsr4_tile_plan_compute(3840u, 2160u, 1.1f, 32u, &bad));
    CHECK(!fsr4_tile_plan_compute(3840u, 2160u, NAN, 32u, &bad));
    CHECK(!fsr4_tile_plan_compute(3840u, 2160u, 0.7f, 16u, &bad)); /* halo < 32 */
    CHECK(!fsr4_tile_plan_compute(3840u, 2160u, 0.7f, 40u, &bad)); /* halo % 16 != 0 */
    CHECK(!fsr4_tile_plan_compute(3840u, 2160u, 0.7f, 32u, NULL));
}

static void test_protocol_bit_exact_descriptors(void)
{
    /* 1. HYBRID_SCALE1 descriptors validated directly by fsr4_ane_validate_header() */
    const struct {
        uint32_t w;
        uint32_t h;
    } res[] = {
        { 1920u, 1080u },
        { 2560u, 1440u },
        { 3840u, 2160u },
    };

    for (size_t i = 0; i < sizeof(res) / sizeof(res[0]); ++i) {
        fsr4_hybrid_ane_descriptor_t desc;
        CHECK(fsr4_hybrid_build_scale1_descriptor(
            res[i].w, res[i].h, 32u, 16u, 0x1122334455667788ULL, 42u,
            FSR4_ANE_FLAG_DEDICATED_CMDBUF, &desc));

        Fsr4AneSentinelHeader wire;
        memcpy(&wire, &desc, sizeof(wire));

        Fsr4AneGeometry geom;
        CHECK(fsr4_ane_validate_header(&wire, &geom));
        CHECK(wire.mode == FSR4_ANE_MODE_HYBRID_SCALE1);
        CHECK(geom.grid_w == res[i].w / 4u);
        CHECK(geom.grid_h == res[i].h / 4u);
        CHECK(geom.ane_in_channels == 32u);
        CHECK(geom.ane_out_channels == 16u);
        CHECK(geom.s2d_factor == 1u);

        fsr4_surface_layout_t in_l, out_l;
        CHECK(fsr4_surface_layout_compute(32u, res[i].h / 4u, res[i].w / 4u, &in_l));
        CHECK(fsr4_surface_layout_compute(16u, res[i].h / 4u, res[i].w / 4u, &out_l));
        CHECK(geom.row_stride_bytes == in_l.row_stride_bytes);
        CHECK(geom.row_stride_u32 == fsr4_ane_row_stride_u32(res[i].w / 4u));
        CHECK(geom.plane_stride_bytes == in_l.plane_stride_bytes);
        CHECK(geom.in_surface_bytes == in_l.total_bytes);
        CHECK(geom.out_surface_bytes == out_l.total_bytes);
    }

    /* 2. HYBRID_TILE descriptors validated directly by fsr4_ane_validate_header() */
    for (size_t i = 0; i < sizeof(res) / sizeof(res[0]); ++i) {
        fsr4_tile_plan_t plan;
        CHECK(fsr4_tile_plan_compute(res[i].w, res[i].h, 0.70f, 32u, &plan));

        fsr4_hybrid_ane_descriptor_t desc;
        CHECK(fsr4_hybrid_build_tile_descriptor(
            &plan, 7u, 8u, 0xAABBCCDDEEFF0011ULL, 99u,
            FSR4_ANE_FLAG_DEDICATED_CMDBUF, &desc));

        Fsr4AneSentinelHeader wire;
        memcpy(&wire, &desc, sizeof(wire));

        Fsr4AneGeometry geom;
        CHECK(fsr4_ane_validate_header(&wire, &geom));
        CHECK(wire.mode == FSR4_ANE_MODE_HYBRID_TILE);
        CHECK(wire.tile_x == 0u);
        CHECK(wire.tile_y == plan.ane.in_y);
        CHECK(wire.tile_w == plan.out_w);
        CHECK(wire.tile_h == plan.ane.in_h);
        CHECK(geom.grid_w == plan.out_w / 2u);
        CHECK(geom.grid_h == plan.ane.in_h / 2u);
        CHECK(geom.ane_in_channels == 28u);
        CHECK(geom.ane_out_channels == 32u);
        CHECK(geom.row_stride_bytes == plan.ane.s2d_in.row_stride_bytes);
        CHECK(geom.row_stride_u32 == fsr4_ane_row_stride_u32(plan.out_w / 2u));
        CHECK(geom.s2d_factor == 2u);
    }
}

static void test_auto_policy_table(void)
{
    fsr4_hybrid_policy_decision_t d;

    /* <= 1080p -> PURE_ANE on all chips (M1..M4 Max) */
    d = fsr4_hybrid_select_mode(1280u, 720u, 40u, true, NULL);
    CHECK(d.mode == FSR4_MODE_PURE_ANE);

    d = fsr4_hybrid_select_mode(1920u, 1080u, 10u, true, NULL);
    CHECK(d.mode == FSR4_MODE_PURE_ANE);

    d = fsr4_hybrid_select_mode(1920u, 1080u, 40u, true, NULL);
    CHECK(d.mode == FSR4_MODE_PURE_ANE);

    /* Base M1-M4 (gpu_cores <= 12) -> PURE_ANE even at 1440p and 4K */
    d = fsr4_hybrid_select_mode(2560u, 1440u, 10u, true, NULL);
    CHECK(d.mode == FSR4_MODE_PURE_ANE);

    d = fsr4_hybrid_select_mode(3840u, 2160u, 12u, true, NULL);
    CHECK(d.mode == FSR4_MODE_PURE_ANE);

    /* 1440p on Pro/Max (gpu_cores >= 16) -> HYBRID_SCALE1 by default */
    d = fsr4_hybrid_select_mode(2560u, 1440u, 16u, true, NULL);
    CHECK(d.mode == FSR4_MODE_HYBRID_SCALE1);

    d = fsr4_hybrid_select_mode(2560u, 1440u, 20u, true, NULL);
    CHECK(d.mode == FSR4_MODE_HYBRID_SCALE1);

    d = fsr4_hybrid_select_mode(2560u, 1440u, 40u, true, NULL);
    CHECK(d.mode == FSR4_MODE_HYBRID_SCALE1);

    /* 1440p configurable to HYBRID_TILE (M4 Max calibrated default 0.80) */
    fsr4_hybrid_policy_config_t cfg;
    fsr4_hybrid_policy_default_config(&cfg);
    CHECK(float_near(cfg.gpu_fraction_1080p, 0.80f, 1e-5f));
    CHECK(float_near(cfg.gpu_fraction_1440p, 0.80f, 1e-5f));
    CHECK(float_near(cfg.gpu_fraction_4k, 0.80f, 1e-5f));

    cfg.prefer_tile_at_1440p = true;
    d = fsr4_hybrid_select_mode(2560u, 1440u, 20u, true, &cfg);
    CHECK(d.mode == FSR4_MODE_HYBRID_TILE);
    CHECK(float_near(d.gpu_fraction, 0.80f, 1e-5f));
    CHECK(d.halo_px == 32u);

    /* Explicit HYBRID_TILE at 1080p uses calibrated gpu_fraction_1080p = 0.80 */
    fsr4_hybrid_policy_default_config(&cfg);
    cfg.requested_mode = FSR4_MODE_HYBRID_TILE;
    d = fsr4_hybrid_select_mode(1920u, 1080u, 40u, true, &cfg);
    CHECK(d.mode == FSR4_MODE_HYBRID_TILE);
    CHECK(float_near(d.gpu_fraction, 0.80f, 1e-5f));

    /* 4K on Max/Ultra (gpu_cores >= 30) -> HYBRID_TILE, default gpu_fraction = 0.80 */
    d = fsr4_hybrid_select_mode(3840u, 2160u, 30u, true, NULL);
    CHECK(d.mode == FSR4_MODE_HYBRID_TILE);
    CHECK(float_near(d.gpu_fraction, 0.80f, 1e-5f));
    CHECK(d.halo_px == 32u);

    d = fsr4_hybrid_select_mode(3840u, 2160u, 40u, true, NULL);
    CHECK(d.mode == FSR4_MODE_HYBRID_TILE);
    CHECK(float_near(d.gpu_fraction, 0.80f, 1e-5f));

    /* Tunable gpu_fraction override */
    fsr4_hybrid_policy_default_config(&cfg);
    cfg.gpu_fraction_override = 0.75f;
    cfg.halo_px = 48u;
    d = fsr4_hybrid_select_mode(3840u, 2160u, 40u, true, &cfg);
    CHECK(d.mode == FSR4_MODE_HYBRID_TILE);
    CHECK(float_near(d.gpu_fraction, 0.75f, 1e-5f));
    CHECK(d.halo_px == 48u);

    /* 4K on Pro (16..29 cores) -> HYBRID_SCALE1 by default */
    d = fsr4_hybrid_select_mode(3840u, 2160u, 20u, true, NULL);
    CHECK(d.mode == FSR4_MODE_HYBRID_SCALE1);

    /* No ANE -> PURE_GPU */
    d = fsr4_hybrid_select_mode(1920u, 1080u, 40u, false, NULL);
    CHECK(d.mode == FSR4_MODE_PURE_GPU);

    /* Env var override parsing */
    setenv("FSR4_HYBRID_MODE", "tile", 1);
    setenv("FSR4_HYBRID_GPU_FRACTION", "0.65", 1);
    setenv("FSR4_HYBRID_1440P_TILE", "1", 1);
    fsr4_hybrid_policy_default_config(&cfg);
    fsr4_hybrid_policy_apply_env(&cfg);
    CHECK(cfg.requested_mode == FSR4_MODE_HYBRID_TILE);
    CHECK(float_near(cfg.gpu_fraction_override, 0.65f, 1e-5f));
    CHECK(cfg.prefer_tile_at_1440p == true);
    d = fsr4_hybrid_select_mode(1920u, 1080u, 40u, true, &cfg);
    CHECK(d.mode == FSR4_MODE_HYBRID_TILE);
    CHECK(float_near(d.gpu_fraction, 0.65f, 1e-5f));
    unsetenv("FSR4_HYBRID_MODE");
    unsetenv("FSR4_HYBRID_GPU_FRACTION");
    unsetenv("FSR4_HYBRID_1440P_TILE");

    CHECK(strcmp(fsr4_hybrid_mode_name(FSR4_MODE_PURE_ANE), "PURE_ANE") == 0);
    CHECK(strcmp(fsr4_hybrid_mode_name(FSR4_MODE_HYBRID_SCALE1), "HYBRID_SCALE1") == 0);
    CHECK(strcmp(fsr4_hybrid_mode_name(FSR4_MODE_HYBRID_TILE), "HYBRID_TILE") == 0);
}

static void test_embedded_shaders_and_dispatches(void)
{
    for (uint32_t i = 0u; i < (uint32_t)FSR4_SHADER_COUNT; ++i) {
        const uint32_t *words = NULL;
        size_t count = 0u;
        CHECK(fsr4_hybrid_get_shader_spv((fsr4_hybrid_shader_id_t)i, &words, &count));
        CHECK(words != NULL);
        CHECK(count > 16u);
        CHECK(words[0] == 0x07230203U); /* SPIR-V magic */
        CHECK(words[1] == 0x00010600U); /* SPIR-V 1.6 (Vulkan 1.3) */
        CHECK(strcmp(fsr4_hybrid_shader_name((fsr4_hybrid_shader_id_t)i), "unknown") != 0);
    }

    const uint32_t *bad_w = NULL;
    size_t bad_c = 0u;
    CHECK(!fsr4_hybrid_get_shader_spv(FSR4_SHADER_COUNT, &bad_w, &bad_c));

    fsr4_dispatch_dims_t d;
    d = fsr4_dispatch_scale1(960u, 540u);
    CHECK(d.groups_x == 60u && d.groups_y == 68u && d.groups_z == 1u);

    d = fsr4_dispatch_conv1x1(480u, 270u, 64u);
    CHECK(d.groups_x == 30u && d.groups_y == 34u && d.groups_z == 16u);

    d = fsr4_dispatch_dw3x3(640u, 360u, 32u);
    CHECK(d.groups_x == 40u && d.groups_y == 45u && d.groups_z == 8u);

    d = fsr4_dispatch_dense3x3(960u, 540u, 16u);
    CHECK(d.groups_x == 60u && d.groups_y == 68u && d.groups_z == 4u);

    d = fsr4_dispatch_pconv3x3(640u, 360u, 32u);
    CHECK(d.groups_x == 40u && d.groups_y == 45u && d.groups_z == 8u);

    d = fsr4_dispatch_down2x2(480u, 270u, 32u);
    CHECK(d.groups_x == 30u && d.groups_y == 34u && d.groups_z == 8u);

    d = fsr4_dispatch_up2x2_skip(320u, 180u, 32u, 32u, FSR4_UP_SKIP_CONCAT);
    CHECK(d.groups_x == 20u && d.groups_y == 23u && d.groups_z == 16u);

    d = fsr4_dispatch_up2x2_skip(320u, 180u, 32u, 32u, FSR4_UP_SKIP_ADD);
    CHECK(d.groups_x == 20u && d.groups_y == 23u && d.groups_z == 8u);

    d = fsr4_dispatch_tile_stitch(3840u, 2160u);
    CHECK(d.groups_x == 240u && d.groups_y == 270u && d.groups_z == 1u);

    /* ANE-only bottom strip dispatch at 4K with 0.80 split (split_y = 1728, ane_h = 432 -> 54 groups) */
    d = fsr4_dispatch_tile_stitch_ane(3840u, 2160u, 1728u);
    CHECK(d.groups_x == 240u && d.groups_y == 54u && d.groups_z == 1u);
    d = fsr4_dispatch_tile_stitch_ane(3840u, 2160u, 2160u);
    CHECK(d.groups_x == 240u && d.groups_y == 0u && d.groups_z == 1u);

    /* Check 48B S1 block head push constant struct layout */
    CHECK(sizeof(fsr4_pc_s1_block_head_t) == 48u);

    d = fsr4_dispatch_fused_16x16(960u, 540u, 1u);
    CHECK(d.groups_x == 60u && d.groups_y == 34u && d.groups_z == 1u);

    d = fsr4_dispatch_s2_block(480u, 270u);
    CHECK(d.groups_x == 30u && d.groups_y == 34u && d.groups_z == 1u);
    CHECK(d.local_x == 8u && d.local_y == 4u && d.local_z == 2u);

    d = fsr4_dispatch_s3_block(240u, 135u);
    CHECK(d.groups_x == 15u && d.groups_y == 17u && d.groups_z == 1u);
    CHECK(d.local_x == 8u && d.local_y == 4u && d.local_z == 4u);

    d = fsr4_dispatch_cmat_16x8(960u, 540u);
    CHECK(d.groups_x == 60u && d.groups_y == 68u && d.groups_z == 1u);
    CHECK(d.local_x == 32u && d.local_y == 4u && d.local_z == 1u);

    d = fsr4_dispatch_cmat_16x16(960u, 540u);
    CHECK(d.groups_x == 60u && d.groups_y == 34u && d.groups_z == 1u);
    CHECK(d.local_x == 32u && d.local_y == 8u && d.local_z == 1u);

    d = fsr4_dispatch_s3_block_cmat(240u, 135u);
    CHECK(d.groups_x == 30u && d.groups_y == 17u && d.groups_z == 1u);
    CHECK(d.local_x == 32u && d.local_y == 8u && d.local_z == 1u);

    d = fsr4_dispatch_down2x2_packed(480u, 270u, 32u);
    CHECK(d.groups_x == 30u && d.groups_y == 17u && d.groups_z == 1u);

    d = fsr4_dispatch_down2x2_packed(240u, 135u, 64u);
    CHECK(d.groups_x == 15u && d.groups_y == 9u && d.groups_z == 2u);

    d = fsr4_dispatch_up2x2_packed(480u, 270u, 16u);
    CHECK(d.groups_x == 30u && d.groups_y == 17u && d.groups_z == 1u);

    d = fsr4_dispatch_up2x2_packed(240u, 135u, 32u);
    CHECK(d.groups_x == 15u && d.groups_y == 9u && d.groups_z == 2u);

    d = fsr4_dispatch_down2x2_packed_cmat(480u, 270u, 32u);
    CHECK(d.groups_x == 30u && d.groups_y == 34u && d.groups_z == 1u);
    CHECK(d.local_x == 32u && d.local_y == 4u && d.local_z == 1u);

    d = fsr4_dispatch_down2x2_packed_cmat(240u, 135u, 64u);
    CHECK(d.groups_x == 15u && d.groups_y == 17u && d.groups_z == 2u);

    d = fsr4_dispatch_up2x2_packed_cmat(480u, 270u, 16u);
    CHECK(d.groups_x == 60u && d.groups_y == 34u && d.groups_z == 1u);
    CHECK(d.local_x == 32u && d.local_y == 4u && d.local_z == 1u);

    d = fsr4_dispatch_up2x2_packed_cmat(240u, 135u, 32u);
    CHECK(d.groups_x == 30u && d.groups_y == 17u && d.groups_z == 2u);

    d = fsr4_dispatch_up2x2_ane_cmat(480u, 270u, FSR4_SCALE1_ANE_IN_QUARTER_RES);
    CHECK(d.groups_x == 60u && d.groups_y == 34u && d.groups_z == 1u);

    d = fsr4_dispatch_up2x2_ane_cmat(960u, 540u, FSR4_SCALE1_ANE_IN_HALF_RES_P2);
    CHECK(d.groups_x == 60u && d.groups_y == 68u && d.groups_z == 1u);
}

static void test_weights_and_packing(void)
{
    fsr4_hybrid_weights_t syn;
    CHECK(fsr4_hybrid_weights_init_synthetic(256u, &syn));
    CHECK(syn.blob != NULL && syn.blob_bytes > 0u);
    CHECK(!syn.from_real_weights);

    /* Verify every one of the 39 layers has non-zero aligned extents */
    for (uint32_t i = 0u; i < (uint32_t)FSR4_HYBRID_LAYER_COUNT; ++i) {
        CHECK(syn.layers[i].w_elems > 0u);
        CHECK(syn.layers[i].w_bytes == syn.layers[i].w_elems * 2u);
        CHECK(syn.layers[i].b_elems > 0u);
        CHECK(syn.layers[i].b_bytes == syn.layers[i].b_elems * 2u);
        CHECK((syn.layers[i].w_off % 256u) == 0u);
        CHECK((syn.layers[i].b_off % 256u) == 0u);
    }

    /* Spot-check canonical shapes */
    CHECK(syn.layers[FSR4_LAYER_STEM].w_elems == 16u * 28u);
    CHECK(syn.layers[FSR4_LAYER_DOWN12].w_elems == 32u * 16u * 4u);
    CHECK(syn.layers[FSR4_LAYER_DOWN23].w_elems == 64u * 32u * 4u);
    CHECK(syn.layers[FSR4_LAYER_B3_B0_GP].w_elems == 32u * 16u * 9u);
    CHECK(syn.layers[FSR4_LAYER_UP32].w_elems == 32u * 64u * 4u);
    CHECK(syn.layers[FSR4_LAYER_UP32].b_elems == 32u * 4u);
    CHECK(syn.layers[FSR4_LAYER_UP21].w_elems == 16u * 32u * 4u);
    CHECK(syn.layers[FSR4_LAYER_UP21].b_elems == 16u * 4u);
    CHECK(syn.layers[FSR4_LAYER_HEAD].w_elems == 32u * 16u);

    /* Flat .fsr4w cache save + reload bit-exact roundtrip */
    const char *cache_path = "build/test_roundtrip.fsr4w";
    CHECK(fsr4_hybrid_save_weights_cache(&syn, cache_path));

    fsr4_hybrid_weights_t reloaded;
    CHECK(fsr4_hybrid_load_weights_dir(cache_path, &reloaded));
    CHECK(reloaded.from_real_weights);
    for (uint32_t i = 0u; i < (uint32_t)FSR4_HYBRID_LAYER_COUNT; ++i) {
        CHECK(reloaded.layers[i].w_bytes == syn.layers[i].w_bytes);
        CHECK(reloaded.layers[i].b_bytes == syn.layers[i].b_bytes);
        CHECK(memcmp(fsr4_hybrid_layer_w(&reloaded, (fsr4_hybrid_layer_id_t)i),
                     fsr4_hybrid_layer_w(&syn, (fsr4_hybrid_layer_id_t)i),
                     syn.layers[i].w_bytes) == 0);
        CHECK(memcmp(fsr4_hybrid_layer_b(&reloaded, (fsr4_hybrid_layer_id_t)i),
                     fsr4_hybrid_layer_b(&syn, (fsr4_hybrid_layer_id_t)i),
                     syn.layers[i].b_bytes) == 0);
    }
    remove(cache_path);

    /* Pack GPU slices for both scalar-2x2 and cmat-8x8 */
    fsr4_hybrid_gpu_weights_t gw_scalar, gw_cmat;
    CHECK(fsr4_hybrid_pack_gpu_weights(&reloaded, 256u, false, &gw_scalar));
    CHECK(!gw_scalar.is_cmat && gw_scalar.blob != NULL && gw_scalar.blob_bytes > 0u);
    CHECK(fsr4_hybrid_pack_gpu_weights(&reloaded, 256u, true, &gw_cmat));
    CHECK(gw_cmat.is_cmat && gw_cmat.blob != NULL && gw_cmat.blob_bytes > 0u);
    for (uint32_t s = 0u; s < (uint32_t)FSR4_HYBRID_GPU_SLICE_COUNT; ++s) {
        CHECK((gw_scalar.slices[s].off % 256u) == 0u);
        CHECK(gw_scalar.slices[s].bytes > 0u);
        CHECK((gw_cmat.slices[s].off % 256u) == 0u);
        CHECK(gw_cmat.slices[s].bytes > 0u);
    }
    /* Verify cmat down/up slice byte sizes match shader layouts */
    CHECK(gw_cmat.slices[FSR4_GPU_SLICE_DOWN12].bytes == 288u * 16u);
    CHECK(gw_cmat.slices[FSR4_GPU_SLICE_DOWN23].bytes == 1088u * 16u);
    CHECK(gw_cmat.slices[FSR4_GPU_SLICE_UP32].bytes == 1152u * 16u);
    CHECK(gw_cmat.slices[FSR4_GPU_SLICE_UP21].bytes == 320u * 16u);
    CHECK(gw_cmat.slices[FSR4_GPU_SLICE_UP16_ANE].bytes == 192u * 16u);
    CHECK(gw_scalar.slices[FSR4_GPU_SLICE_DOWN12].bytes == 260u * 16u);
    CHECK(gw_scalar.slices[FSR4_GPU_SLICE_DOWN23].bytes == 1032u * 16u);
    CHECK(gw_scalar.slices[FSR4_GPU_SLICE_UP32].bytes == 1040u * 16u);
    CHECK(gw_scalar.slices[FSR4_GPU_SLICE_UP21].bytes == 264u * 16u);
    CHECK(gw_scalar.slices[FSR4_GPU_SLICE_UP16_ANE].bytes == 136u * 16u);
    fsr4_hybrid_gpu_weights_free(&gw_scalar);
    fsr4_hybrid_gpu_weights_free(&gw_cmat);

    /* Optional real extracted weights directory check via env var */
    const char *real_dir = getenv("FSR4_TEST_REAL_WEIGHTS_DIR");
    if (real_dir && real_dir[0] != '\0') {
        fsr4_hybrid_weights_t real_w;
        CHECK(fsr4_hybrid_load_weights_dir(real_dir, &real_w));
        CHECK(real_w.from_real_weights);
        for (uint32_t i = 0u; i < (uint32_t)FSR4_HYBRID_LAYER_COUNT; ++i) {
            const uint16_t *w = fsr4_hybrid_layer_w(&real_w, (fsr4_hybrid_layer_id_t)i);
            const uint16_t *b = fsr4_hybrid_layer_b(&real_w, (fsr4_hybrid_layer_id_t)i);
            uint32_t nonzero = 0u;
            for (uint32_t k = 0u; k < real_w.layers[i].w_elems; ++k) {
                /* Must be finite FP16 (exponent != 31) */
                CHECK(((w[k] >> 10u) & 0x1Fu) != 0x1Fu);
                if ((w[k] & 0x7FFFu) != 0u) {
                    nonzero++;
                }
            }
            for (uint32_t k = 0u; k < real_w.layers[i].b_elems; ++k) {
                CHECK(((b[k] >> 10u) & 0x1Fu) != 0x1Fu);
            }
            CHECK(nonzero > 0u);
        }
        /* Verify up21/up32 bias replication matches across all 4 subpixel phases */
        const uint16_t *b_u32 = fsr4_hybrid_layer_b(&real_w, FSR4_LAYER_UP32);
        for (uint32_t c = 0u; c < 32u; ++c) {
            CHECK(b_u32[c * 4u + 0u] == b_u32[c * 4u + 1u]);
            CHECK(b_u32[c * 4u + 0u] == b_u32[c * 4u + 2u]);
            CHECK(b_u32[c * 4u + 0u] == b_u32[c * 4u + 3u]);
        }
        fsr4_hybrid_gpu_weights_t real_gw;
        CHECK(fsr4_hybrid_pack_gpu_weights(&real_w, 256u, true, &real_gw));
        fsr4_hybrid_gpu_weights_free(&real_gw);
        fsr4_hybrid_weights_free(&real_w);
    }

    fsr4_hybrid_weights_free(&reloaded);
    fsr4_hybrid_weights_free(&syn);
}

int main(void)
{
    test_stride_and_layouts();
    test_tile_planner_and_stitching();
    test_protocol_bit_exact_descriptors();
    test_auto_policy_table();
    test_embedded_shaders_and_dispatches();
    test_weights_and_packing();

    if (g_failures == 0) {
        printf("PASS: all %d checks succeeded (0 failures)\n", g_checks);
        return 0;
    }
    fprintf(stderr, "FAILED: %d of %d checks failed\n", g_failures, g_checks);
    return 1;
}
