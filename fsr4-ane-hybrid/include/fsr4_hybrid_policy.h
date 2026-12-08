#ifndef FSR4_HYBRID_POLICY_H
#define FSR4_HYBRID_POLICY_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum fsr4_hybrid_mode {
    FSR4_MODE_AUTO = 0,
    FSR4_MODE_PURE_ANE = 1,
    FSR4_MODE_HYBRID_SCALE1 = 2,
    FSR4_MODE_HYBRID_TILE = 3,
    FSR4_MODE_PURE_GPU = 4
} fsr4_hybrid_mode_t;

typedef struct fsr4_hybrid_policy_config {
    fsr4_hybrid_mode_t requested_mode; /* FSR4_MODE_AUTO or explicit override */
    bool prefer_tile_at_1440p;         /* Optional: use HYBRID_TILE instead of HYBRID_SCALE1 at 1440p */
    float gpu_fraction_4k;             /* Default 0.80f for 4K HYBRID_TILE (M4 Max measured ratio) */
    float gpu_fraction_1440p;          /* Default 0.80f for 1440p HYBRID_TILE (M4 Max measured ratio) */
    float gpu_fraction_override;       /* <= 0.0f means use tier default; (0,1] overrides */
    uint32_t halo_px;                  /* Default 32, must be >= 32 and multiple of 16 */
    float gpu_fraction_1080p;          /* Default 0.80f for <=1080p HYBRID_TILE (M4 Max measured ratio) */
} fsr4_hybrid_policy_config_t;

typedef struct fsr4_hybrid_policy_decision {
    fsr4_hybrid_mode_t mode;
    float gpu_fraction;     /* Valid when mode == FSR4_MODE_HYBRID_TILE */
    uint32_t halo_px;       /* Valid when mode == FSR4_MODE_HYBRID_TILE */
    const char *reason;     /* Static human-readable explanation string */
} fsr4_hybrid_policy_decision_t;

/* Populate config with recommended defaults. */
void fsr4_hybrid_policy_default_config(fsr4_hybrid_policy_config_t *cfg);

/*
 * Parse optional environment overrides:
 *   FSR4_HYBRID_MODE = auto | pure_ane | scale1 | tile | pure_gpu
 *   FSR4_HYBRID_GPU_FRACTION = float in (0.0, 1.0]
 *   FSR4_HYBRID_1440P_TILE = 0 | 1
 */
void fsr4_hybrid_policy_apply_env(fsr4_hybrid_policy_config_t *cfg);

/*
 * Select execution mode for (out_w, out_h, gpu_cores, has_ane).
 * If cfg is NULL, default policy configuration is used.
 */
fsr4_hybrid_policy_decision_t fsr4_hybrid_select_mode(
    uint32_t out_w,
    uint32_t out_h,
    uint32_t gpu_cores,
    bool has_ane,
    const fsr4_hybrid_policy_config_t *cfg
);

const char *fsr4_hybrid_mode_name(fsr4_hybrid_mode_t mode);

#ifdef __cplusplus
}
#endif

#endif /* FSR4_HYBRID_POLICY_H */
