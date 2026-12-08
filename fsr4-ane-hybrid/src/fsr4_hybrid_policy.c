/* SPDX-License-Identifier: MIT */
#include "fsr4_hybrid_policy.h"
#include "fsr4_hybrid_tile.h"

#include <ctype.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define FSR4_PIXELS_1080P (1920ULL * 1080ULL)
#define FSR4_PIXELS_1440P (2560ULL * 1440ULL)
#define FSR4_PIXELS_4K    (3840ULL * 2160ULL)

#define FSR4_BASE_GPU_CORES_MAX 12u
#define FSR4_PRO_GPU_CORES_MIN  16u
#define FSR4_MAX_GPU_CORES_MIN  30u

static bool fsr4_streq_nocase(const char *a, const char *b)
{
    if (!a || !b) {
        return false;
    }
    while (*a != '\0' && *b != '\0') {
        if (tolower((unsigned char)*a) != tolower((unsigned char)*b)) {
            return false;
        }
        ++a;
        ++b;
    }
    return (*a == '\0' && *b == '\0');
}

static uint32_t fsr4_sanitize_halo(uint32_t halo_px)
{
    if (halo_px == 0u || halo_px < FSR4_TILE_MIN_HALO_PX) {
        return FSR4_TILE_DEFAULT_HALO_PX;
    }
    return fsr4_align_up_u32(halo_px, FSR4_TILE_ALIGN_PX);
}

static float fsr4_sanitize_fraction(float v, float fallback)
{
    if (isnan(v) || isinf(v) || v <= 0.0f || v > 1.0f) {
        return fallback;
    }
    return v;
}

void fsr4_hybrid_policy_default_config(fsr4_hybrid_policy_config_t *cfg)
{
    if (!cfg) {
        return;
    }
    memset(cfg, 0, sizeof(*cfg));
    cfg->requested_mode = FSR4_MODE_AUTO;
    cfg->prefer_tile_at_1440p = false;
    cfg->gpu_fraction_4k = 0.80f;
    cfg->gpu_fraction_1440p = 0.80f;
    cfg->gpu_fraction_1080p = 0.80f;
    cfg->gpu_fraction_override = 0.0f;
    cfg->halo_px = FSR4_TILE_DEFAULT_HALO_PX;
}

void fsr4_hybrid_policy_apply_env(fsr4_hybrid_policy_config_t *cfg)
{
    if (!cfg) {
        return;
    }

    const char *mode_env = getenv("FSR4_HYBRID_MODE");
    if (mode_env && mode_env[0] != '\0') {
        if (fsr4_streq_nocase(mode_env, "auto")) {
            cfg->requested_mode = FSR4_MODE_AUTO;
        } else if (fsr4_streq_nocase(mode_env, "pure_ane") || fsr4_streq_nocase(mode_env, "ane")) {
            cfg->requested_mode = FSR4_MODE_PURE_ANE;
        } else if (fsr4_streq_nocase(mode_env, "scale1") || fsr4_streq_nocase(mode_env, "hybrid_scale1")) {
            cfg->requested_mode = FSR4_MODE_HYBRID_SCALE1;
        } else if (fsr4_streq_nocase(mode_env, "tile") || fsr4_streq_nocase(mode_env, "hybrid_tile")) {
            cfg->requested_mode = FSR4_MODE_HYBRID_TILE;
        } else if (fsr4_streq_nocase(mode_env, "pure_gpu") || fsr4_streq_nocase(mode_env, "gpu")) {
            cfg->requested_mode = FSR4_MODE_PURE_GPU;
        }
    }

    const char *frac_env = getenv("AURORA_FSR4_ANE_GPU_FRACTION");
    if (!frac_env || frac_env[0] == '\0') {
        frac_env = getenv("FSR4_HYBRID_GPU_FRACTION");
    }
    if (frac_env && frac_env[0] != '\0') {
        char *end = NULL;
        float parsed = strtof(frac_env, &end);
        if (end && end != frac_env && *end == '\0' &&
            !isnan(parsed) && !isinf(parsed) && parsed > 0.0f && parsed <= 1.0f) {
            cfg->gpu_fraction_override = parsed;
        }
    }

    const char *tile1440_env = getenv("AURORA_FSR4_ANE_1440P_TILE");
    if (!tile1440_env || tile1440_env[0] == '\0') {
        tile1440_env = getenv("FSR4_HYBRID_1440P_TILE");
    }
    if (tile1440_env && tile1440_env[0] != '\0') {
        if (strcmp(tile1440_env, "1") == 0 || fsr4_streq_nocase(tile1440_env, "true")) {
            cfg->prefer_tile_at_1440p = true;
        } else if (strcmp(tile1440_env, "0") == 0 || fsr4_streq_nocase(tile1440_env, "false")) {
            cfg->prefer_tile_at_1440p = false;
        }
    }
}

fsr4_hybrid_policy_decision_t fsr4_hybrid_select_mode(
    uint32_t out_w,
    uint32_t out_h,
    uint32_t gpu_cores,
    bool has_ane,
    const fsr4_hybrid_policy_config_t *cfg)
{
    fsr4_hybrid_policy_config_t local_cfg;
    if (cfg) {
        local_cfg = *cfg;
    } else {
        fsr4_hybrid_policy_default_config(&local_cfg);
    }

    uint32_t halo_px = fsr4_sanitize_halo(local_cfg.halo_px);
    float frac_4k = fsr4_sanitize_fraction(local_cfg.gpu_fraction_4k, 0.80f);
    float frac_1440 = fsr4_sanitize_fraction(local_cfg.gpu_fraction_1440p, 0.80f);
    float frac_1080 = fsr4_sanitize_fraction(local_cfg.gpu_fraction_1080p, 0.80f);
    bool has_frac_override = (!isnan(local_cfg.gpu_fraction_override) &&
                              !isinf(local_cfg.gpu_fraction_override) &&
                              local_cfg.gpu_fraction_override > 0.0f &&
                              local_cfg.gpu_fraction_override <= 1.0f);

    uint64_t pixels = (uint64_t)out_w * (uint64_t)out_h;
    float tier_frac = (pixels >= FSR4_PIXELS_4K)
                          ? frac_4k
                          : ((pixels > FSR4_PIXELS_1080P) ? frac_1440 : frac_1080);
    fsr4_hybrid_policy_decision_t dec;
    memset(&dec, 0, sizeof(dec));
    dec.halo_px = halo_px;

    if (!has_ane) {
        dec.mode = FSR4_MODE_PURE_GPU;
        dec.gpu_fraction = 1.0f;
        dec.reason = "ANE unavailable; running full U-Net on Borealis GPU";
        return dec;
    }

    if (local_cfg.requested_mode != FSR4_MODE_AUTO) {
        dec.mode = local_cfg.requested_mode;
        if (dec.mode == FSR4_MODE_HYBRID_TILE) {
            dec.gpu_fraction = has_frac_override ? local_cfg.gpu_fraction_override : tier_frac;
            dec.reason = "explicit override: HYBRID_TILE";
        } else if (dec.mode == FSR4_MODE_HYBRID_SCALE1) {
            dec.gpu_fraction = 0.0f;
            dec.reason = "explicit override: HYBRID_SCALE1";
        } else if (dec.mode == FSR4_MODE_PURE_ANE) {
            dec.gpu_fraction = 0.0f;
            dec.reason = "explicit override: PURE_ANE";
        } else {
            dec.mode = FSR4_MODE_PURE_GPU;
            dec.gpu_fraction = 1.0f;
            dec.reason = "explicit override: PURE_GPU";
        }
        return dec;
    }

    /* AUTO policy selection */
    if (pixels <= FSR4_PIXELS_1080P) {
        dec.mode = FSR4_MODE_PURE_ANE;
        dec.gpu_fraction = 0.0f;
        dec.reason = "AUTO: <=1080p fits single H16 ANE budget cleanly";
        return dec;
    }

    if (gpu_cores <= FSR4_BASE_GPU_CORES_MAX) {
        dec.mode = FSR4_MODE_PURE_ANE;
        dec.gpu_fraction = 0.0f;
        dec.reason = "AUTO: base Apple Silicon (<=12 GPU cores) offloads full U-Net to ANE";
        return dec;
    }

    if (pixels >= FSR4_PIXELS_4K && gpu_cores >= FSR4_MAX_GPU_CORES_MIN) {
        dec.mode = FSR4_MODE_HYBRID_TILE;
        dec.gpu_fraction = has_frac_override ? local_cfg.gpu_fraction_override : tier_frac;
        dec.reason = "AUTO: >=4K on Max/Ultra (>=30 GPU cores) splits screen concurrently across GPU+ANE";
        return dec;
    }

    if (gpu_cores >= FSR4_PRO_GPU_CORES_MIN) {
        if (local_cfg.prefer_tile_at_1440p) {
            dec.mode = FSR4_MODE_HYBRID_TILE;
            dec.gpu_fraction = has_frac_override ? local_cfg.gpu_fraction_override : tier_frac;
            dec.reason = "AUTO: Pro/Max (>=16 GPU cores) with 1440p tile preference";
        } else {
            dec.mode = FSR4_MODE_HYBRID_SCALE1;
            dec.gpu_fraction = 0.0f;
            dec.reason = "AUTO: >1080p on Pro/Max (>=16 GPU cores) runs Scale-1 on GPU and Scale-2+3 on ANE";
        }
        return dec;
    }

    dec.mode = FSR4_MODE_PURE_ANE;
    dec.gpu_fraction = 0.0f;
    dec.reason = "AUTO: <16 GPU cores defaults to PURE_ANE";
    return dec;
}

const char *fsr4_hybrid_mode_name(fsr4_hybrid_mode_t mode)
{
    switch (mode) {
    case FSR4_MODE_AUTO:
        return "AUTO";
    case FSR4_MODE_PURE_ANE:
        return "PURE_ANE";
    case FSR4_MODE_HYBRID_SCALE1:
        return "HYBRID_SCALE1";
    case FSR4_MODE_HYBRID_TILE:
        return "HYBRID_TILE";
    case FSR4_MODE_PURE_GPU:
        return "PURE_GPU";
    default:
        return "UNKNOWN";
    }
}
