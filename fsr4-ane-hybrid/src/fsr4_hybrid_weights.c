/* SPDX-License-Identifier: MIT */
#define _POSIX_C_SOURCE 200809L

#include "fsr4_hybrid_weights.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

/* ---- Internal helpers ---- */

typedef struct fsr4_layer_spec {
    const char *w_file;
    const char *b_file;
    const char *w_file_g1; /* Non-NULL for split 2-group bottleneck gpconv */
    const char *b_file_g1;
    uint32_t cin;
    uint32_t cout;
    uint32_t w_elems;
    uint32_t b_elems;
    uint32_t fan_in;
    bool is_res_con;
    bool is_down;
    bool is_up;
} fsr4_layer_spec_t;

static const fsr4_layer_spec_t k_layer_specs[FSR4_HYBRID_LAYER_COUNT] = {
    /* Stem 28->16 */
    [FSR4_LAYER_STEM] = {
        "stem_weights.bin", "stem_bias.bin", NULL, NULL,
        28u, 16u, 16u * 28u, 16u, 28u, false, false, false
    },
    /* Scale 1 Enc b0..b1: dense3x3(16->16), exp(16->32), con(32->16) */
    [FSR4_LAYER_E1_B0_C3] = {
        "enc1.b0_c3x3_weights.bin", "enc1.b0_c3x3_bias.bin", NULL, NULL,
        16u, 16u, 16u * 16u * 9u, 16u, 144u, false, false, false
    },
    [FSR4_LAYER_E1_B0_EXP] = {
        "enc1.b0_exp_weights.bin", "enc1.b0_exp_bias.bin", NULL, NULL,
        16u, 32u, 32u * 16u, 32u, 16u, false, false, false
    },
    [FSR4_LAYER_E1_B0_CON] = {
        "enc1.b0_con_weights.bin", "enc1.b0_con_bias.bin", NULL, NULL,
        32u, 16u, 16u * 32u, 16u, 32u, true, false, false
    },
    [FSR4_LAYER_E1_B1_C3] = {
        "enc1.b1_c3x3_weights.bin", "enc1.b1_c3x3_bias.bin", NULL, NULL,
        16u, 16u, 16u * 16u * 9u, 16u, 144u, false, false, false
    },
    [FSR4_LAYER_E1_B1_EXP] = {
        "enc1.b1_exp_weights.bin", "enc1.b1_exp_bias.bin", NULL, NULL,
        16u, 32u, 32u * 16u, 32u, 16u, false, false, false
    },
    [FSR4_LAYER_E1_B1_CON] = {
        "enc1.b1_con_weights.bin", "enc1.b1_con_bias.bin", NULL, NULL,
        32u, 16u, 16u * 32u, 16u, 32u, true, false, false
    },
    /* Down1->2: 16->32 k=2 s=2 (VANE graph stores 3x3 zero-padded [0:2,0:2]) */
    [FSR4_LAYER_DOWN12] = {
        "down12_weights.bin", "down12_bias.bin", NULL, NULL,
        16u, 32u, 32u * 16u * 4u, 32u, 64u, false, true, false
    },
    /* Scale 2 Enc b0..b1: pconv(16/32, g=1), exp(32->64), con(64->32) */
    [FSR4_LAYER_E2_B0_PC] = {
        "enc2.b0_pconv_weights.bin", "enc2.b0_pconv_bias.bin", NULL, NULL,
        16u, 16u, 16u * 16u * 9u, 16u, 144u, false, false, false
    },
    [FSR4_LAYER_E2_B0_EXP] = {
        "enc2.b0_exp_weights.bin", "enc2.b0_exp_bias.bin", NULL, NULL,
        32u, 64u, 64u * 32u, 64u, 32u, false, false, false
    },
    [FSR4_LAYER_E2_B0_CON] = {
        "enc2.b0_con_weights.bin", "enc2.b0_con_bias.bin", NULL, NULL,
        64u, 32u, 32u * 64u, 32u, 64u, true, false, false
    },
    [FSR4_LAYER_E2_B1_PC] = {
        "enc2.b1_pconv_weights.bin", "enc2.b1_pconv_bias.bin", NULL, NULL,
        16u, 16u, 16u * 16u * 9u, 16u, 144u, false, false, false
    },
    [FSR4_LAYER_E2_B1_EXP] = {
        "enc2.b1_exp_weights.bin", "enc2.b1_exp_bias.bin", NULL, NULL,
        32u, 64u, 64u * 32u, 64u, 32u, false, false, false
    },
    [FSR4_LAYER_E2_B1_CON] = {
        "enc2.b1_con_weights.bin", "enc2.b1_con_bias.bin", NULL, NULL,
        64u, 32u, 32u * 64u, 32u, 64u, true, false, false
    },
    /* Down2->3: 32->64 k=2 s=2 */
    [FSR4_LAYER_DOWN23] = {
        "down23_weights.bin", "down23_bias.bin", NULL, NULL,
        32u, 64u, 64u * 32u * 4u, 64u, 128u, false, true, false
    },
    /* Scale 3 Bottleneck b0..b2: gpconv(32/64, g=2), exp(64->128), con(128->64) */
    [FSR4_LAYER_B3_B0_GP] = {
        "bottleneck.b0_gpconv_g0_weights.bin", "bottleneck.b0_gpconv_g0_bias.bin",
        "bottleneck.b0_gpconv_g1_weights.bin", "bottleneck.b0_gpconv_g1_bias.bin",
        16u, 32u, 32u * 16u * 9u, 32u, 144u, false, false, false
    },
    [FSR4_LAYER_B3_B0_EXP] = {
        "bottleneck.b0_exp_weights.bin", "bottleneck.b0_exp_bias.bin", NULL, NULL,
        64u, 128u, 128u * 64u, 128u, 64u, false, false, false
    },
    [FSR4_LAYER_B3_B0_CON] = {
        "bottleneck.b0_con_weights.bin", "bottleneck.b0_con_bias.bin", NULL, NULL,
        128u, 64u, 64u * 128u, 64u, 128u, true, false, false
    },
    [FSR4_LAYER_B3_B1_GP] = {
        "bottleneck.b1_gpconv_g0_weights.bin", "bottleneck.b1_gpconv_g0_bias.bin",
        "bottleneck.b1_gpconv_g1_weights.bin", "bottleneck.b1_gpconv_g1_bias.bin",
        16u, 32u, 32u * 16u * 9u, 32u, 144u, false, false, false
    },
    [FSR4_LAYER_B3_B1_EXP] = {
        "bottleneck.b1_exp_weights.bin", "bottleneck.b1_exp_bias.bin", NULL, NULL,
        64u, 128u, 128u * 64u, 128u, 64u, false, false, false
    },
    [FSR4_LAYER_B3_B1_CON] = {
        "bottleneck.b1_con_weights.bin", "bottleneck.b1_con_bias.bin", NULL, NULL,
        128u, 64u, 64u * 128u, 64u, 128u, true, false, false
    },
    [FSR4_LAYER_B3_B2_GP] = {
        "bottleneck.b2_gpconv_g0_weights.bin", "bottleneck.b2_gpconv_g0_bias.bin",
        "bottleneck.b2_gpconv_g1_weights.bin", "bottleneck.b2_gpconv_g1_bias.bin",
        16u, 32u, 32u * 16u * 9u, 32u, 144u, false, false, false
    },
    [FSR4_LAYER_B3_B2_EXP] = {
        "bottleneck.b2_exp_weights.bin", "bottleneck.b2_exp_bias.bin", NULL, NULL,
        64u, 128u, 128u * 64u, 128u, 64u, false, false, false
    },
    [FSR4_LAYER_B3_B2_CON] = {
        "bottleneck.b2_con_weights.bin", "bottleneck.b2_con_bias.bin", NULL, NULL,
        128u, 64u, 64u * 128u, 64u, 128u, true, false, false
    },
    /* Up3->2: ConvT 2x2 (64->32), b=[32, 4] */
    [FSR4_LAYER_UP32] = {
        "up32_weights.bin", "up32_bias.bin", NULL, NULL,
        64u, 32u, 32u * 64u * 4u, 32u * 4u, 64u, false, false, true
    },
    /* Scale 2 Dec b0..b1 */
    [FSR4_LAYER_D2_B0_PC] = {
        "dec2.b0_pconv_weights.bin", "dec2.b0_pconv_bias.bin", NULL, NULL,
        16u, 16u, 16u * 16u * 9u, 16u, 144u, false, false, false
    },
    [FSR4_LAYER_D2_B0_EXP] = {
        "dec2.b0_exp_weights.bin", "dec2.b0_exp_bias.bin", NULL, NULL,
        32u, 64u, 64u * 32u, 64u, 32u, false, false, false
    },
    [FSR4_LAYER_D2_B0_CON] = {
        "dec2.b0_con_weights.bin", "dec2.b0_con_bias.bin", NULL, NULL,
        64u, 32u, 32u * 64u, 32u, 64u, true, false, false
    },
    [FSR4_LAYER_D2_B1_PC] = {
        "dec2.b1_pconv_weights.bin", "dec2.b1_pconv_bias.bin", NULL, NULL,
        16u, 16u, 16u * 16u * 9u, 16u, 144u, false, false, false
    },
    [FSR4_LAYER_D2_B1_EXP] = {
        "dec2.b1_exp_weights.bin", "dec2.b1_exp_bias.bin", NULL, NULL,
        32u, 64u, 64u * 32u, 64u, 32u, false, false, false
    },
    [FSR4_LAYER_D2_B1_CON] = {
        "dec2.b1_con_weights.bin", "dec2.b1_con_bias.bin", NULL, NULL,
        64u, 32u, 32u * 64u, 32u, 64u, true, false, false
    },
    /* Up2->1: ConvT 2x2 (32->16), b=[16, 4] */
    [FSR4_LAYER_UP21] = {
        "up21_weights.bin", "up21_bias.bin", NULL, NULL,
        32u, 16u, 16u * 32u * 4u, 16u * 4u, 32u, false, false, true
    },
    /* Scale 1 Dec b0..b1 */
    [FSR4_LAYER_D1_B0_C3] = {
        "dec1.b0_c3x3_weights.bin", "dec1.b0_c3x3_bias.bin", NULL, NULL,
        16u, 16u, 16u * 16u * 9u, 16u, 144u, false, false, false
    },
    [FSR4_LAYER_D1_B0_EXP] = {
        "dec1.b0_exp_weights.bin", "dec1.b0_exp_bias.bin", NULL, NULL,
        16u, 32u, 32u * 16u, 32u, 16u, false, false, false
    },
    [FSR4_LAYER_D1_B0_CON] = {
        "dec1.b0_con_weights.bin", "dec1.b0_con_bias.bin", NULL, NULL,
        32u, 16u, 16u * 32u, 16u, 32u, true, false, false
    },
    [FSR4_LAYER_D1_B1_C3] = {
        "dec1.b1_c3x3_weights.bin", "dec1.b1_c3x3_bias.bin", NULL, NULL,
        16u, 16u, 16u * 16u * 9u, 16u, 144u, false, false, false
    },
    [FSR4_LAYER_D1_B1_EXP] = {
        "dec1.b1_exp_weights.bin", "dec1.b1_exp_bias.bin", NULL, NULL,
        16u, 32u, 32u * 16u, 32u, 16u, false, false, false
    },
    [FSR4_LAYER_D1_B1_CON] = {
        "dec1.b1_con_weights.bin", "dec1.b1_con_bias.bin", NULL, NULL,
        32u, 16u, 16u * 32u, 16u, 32u, true, false, false
    },
    /* Head: pre-D2S 16->32 */
    [FSR4_LAYER_HEAD] = {
        "head_weights.bin", "head_bias.bin", NULL, NULL,
        16u, 32u, 32u * 16u, 32u, 16u, false, false, false
    },
};

typedef struct fsr4_weights_cache_hdr {
    uint8_t magic[8];
    uint32_t version;
    uint32_t layer_count;
    uint32_t total_f16_elems;
    uint32_t fnv1a_32;
    uint32_t reserved[2];
} fsr4_weights_cache_hdr_t;

_Static_assert(sizeof(fsr4_weights_cache_hdr_t) == 32u, "fsr4w header must be 32 bytes");

static uint32_t fsr4_w_fnv1a_32(const void *data, size_t len)
{
    const uint8_t *p = (const uint8_t *)data;
    uint32_t h = 2166136261U;
    for (size_t i = 0; i < len; ++i) {
        h ^= (uint32_t)p[i];
        h *= 16777619U;
    }
    return h;
}

static size_t fsr4_align_up_sz(size_t v, size_t align)
{
    if (align <= 1u) {
        return v;
    }
    size_t rem = v % align;
    return rem == 0u ? v : (v + (align - rem));
}

static uint64_t fsr4_w_rng_next(uint64_t *state)
{
    uint64_t x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return x * 2685821657736338717ULL;
}

static float fsr4_w_rng_uniform(uint64_t *state, float lo, float hi)
{
    uint32_t u = (uint32_t)(fsr4_w_rng_next(state) >> 40);
    float t = (float)u / (float)0x00FFFFFFu;
    return lo + t * (hi - lo);
}

static float fsr4_w_f16_to_f32(uint16_t h)
{
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1fu;
    uint32_t frac = h & 0x03ffu;
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (frac == 0u) {
            bits = sign;
        } else {
            int32_t e = 127 - 14;
            while ((frac & 0x0400u) == 0u) {
                frac <<= 1;
                e--;
            }
            frac &= 0x03ffu;
            bits = sign | ((uint32_t)e << 23) | (frac << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7f800000u | (frac << 13);
    } else {
        bits = sign | ((exp + (127u - 15u)) << 23) | (frac << 13);
    }
    float out = 0.0f;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

static uint16_t fsr4_w_f32_to_f16(float f)
{
    uint32_t bits = 0u;
    memcpy(&bits, &f, sizeof(bits));
    uint16_t sign = (uint16_t)((bits >> 16) & 0x8000u);
    int32_t exp   = (int32_t)((bits >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = bits & 0x007fffffu;
    if (exp <= 0) {
        if (exp < -10) {
            return sign;
        }
        mant |= 0x00800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t round_bit = 1u << (shift - 1u);
        uint32_t val = (mant + round_bit) >> shift;
        return (uint16_t)(sign | val);
    }
    if (exp >= 31) {
        return (uint16_t)(sign | 0x7bffu);
    }
    uint32_t round_mant = mant + 0x00001000u;
    if (round_mant & 0x00800000u) {
        round_mant = 0u;
        exp++;
        if (exp >= 31) {
            return (uint16_t)(sign | 0x7bffu);
        }
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (round_mant >> 13));
}

static bool fsr4_is_reg_file(const char *path)
{
    struct stat st;
    return (path != NULL && stat(path, &st) == 0 && S_ISREG(st.st_mode));
}

static bool fsr4_is_dir(const char *path)
{
    struct stat st;
    return (path != NULL && stat(path, &st) == 0 && S_ISDIR(st.st_mode));
}

static uint8_t *fsr4_read_entire_file(const char *path, size_t *out_size)
{
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        return NULL;
    }
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return NULL;
    }
    long sz_l = ftell(fp);
    if (sz_l <= 0) {
        fclose(fp);
        return NULL;
    }
    if (fseek(fp, 0, SEEK_SET) != 0) {
        fclose(fp);
        return NULL;
    }
    size_t sz = (size_t)sz_l;
    uint8_t *buf = (uint8_t *)malloc(sz);
    if (!buf) {
        fclose(fp);
        return NULL;
    }
    if (fread(buf, 1u, sz, fp) != sz) {
        free(buf);
        fclose(fp);
        return NULL;
    }
    fclose(fp);
    *out_size = sz;
    return buf;
}

static bool fsr4_alloc_canonical_blob(uint32_t ssbo_align, fsr4_hybrid_weights_t *out)
{
    memset(out, 0, sizeof(*out));
    uint32_t align = (ssbo_align > 256u) ? ssbo_align : 256u;

    size_t cursor = 0u;
    for (int i = 0; i < FSR4_HYBRID_LAYER_COUNT; ++i) {
        size_t w_off = fsr4_align_up_sz(cursor, align);
        size_t w_bytes = (size_t)k_layer_specs[i].w_elems * sizeof(uint16_t);
        cursor = w_off + w_bytes;

        size_t b_off = fsr4_align_up_sz(cursor, align);
        size_t b_bytes = (size_t)k_layer_specs[i].b_elems * sizeof(uint16_t);
        cursor = b_off + b_bytes;

        out->layers[i].w_off   = (uint32_t)w_off;
        out->layers[i].w_bytes = (uint32_t)w_bytes;
        out->layers[i].w_elems = k_layer_specs[i].w_elems;
        out->layers[i].b_off   = (uint32_t)b_off;
        out->layers[i].b_bytes = (uint32_t)b_bytes;
        out->layers[i].b_elems = k_layer_specs[i].b_elems;
    }
    out->blob_bytes = fsr4_align_up_sz(cursor, align);
    out->blob = (uint8_t *)calloc(1u, out->blob_bytes);
    if (!out->blob) {
        memset(out, 0, sizeof(*out));
        return false;
    }
    return true;
}

static uint32_t fsr4_canonical_total_f16(void)
{
    uint32_t total = 0u;
    for (int i = 0; i < FSR4_HYBRID_LAYER_COUNT; ++i) {
        total += k_layer_specs[i].w_elems + k_layer_specs[i].b_elems;
    }
    return total;
}

static bool fsr4_load_weights_cache_file(const char *path, fsr4_hybrid_weights_t *out)
{
    size_t fsz = 0u;
    uint8_t *raw = fsr4_read_entire_file(path, &fsz);
    if (!raw) {
        return false;
    }
    if (fsz < sizeof(fsr4_weights_cache_hdr_t)) {
        free(raw);
        return false;
    }

    fsr4_weights_cache_hdr_t hdr;
    memcpy(&hdr, raw, sizeof(hdr));
    uint32_t exp_elems = fsr4_canonical_total_f16();
    size_t exp_payload = (size_t)exp_elems * sizeof(uint16_t);
    if (memcmp(hdr.magic, FSR4_WEIGHTS_CACHE_MAGIC, 8u) != 0 ||
        hdr.version != FSR4_WEIGHTS_CACHE_VERSION ||
        hdr.layer_count != (uint32_t)FSR4_HYBRID_LAYER_COUNT ||
        hdr.total_f16_elems != exp_elems ||
        fsz != sizeof(hdr) + exp_payload) {
        free(raw);
        return false;
    }

    const uint8_t *payload = raw + sizeof(hdr);
    if (fsr4_w_fnv1a_32(payload, exp_payload) != hdr.fnv1a_32) {
        free(raw);
        return false;
    }

    if (!fsr4_alloc_canonical_blob(256u, out)) {
        free(raw);
        return false;
    }

    size_t pos = 0u;
    for (int i = 0; i < FSR4_HYBRID_LAYER_COUNT; ++i) {
        memcpy(out->blob + out->layers[i].w_off, payload + pos, out->layers[i].w_bytes);
        pos += out->layers[i].w_bytes;
        memcpy(out->blob + out->layers[i].b_off, payload + pos, out->layers[i].b_bytes);
        pos += out->layers[i].b_bytes;
    }
    out->from_real_weights = true;
    free(raw);
    return true;
}

bool fsr4_hybrid_save_weights_cache(const fsr4_hybrid_weights_t *fw, const char *fsr4w_path)
{
    if (!fw || !fw->blob || !fsr4w_path || fsr4w_path[0] == '\0') {
        return false;
    }
    uint32_t total_elems = fsr4_canonical_total_f16();
    size_t payload_bytes = (size_t)total_elems * sizeof(uint16_t);
    uint8_t *payload = (uint8_t *)malloc(payload_bytes);
    if (!payload) {
        return false;
    }

    size_t pos = 0u;
    for (int i = 0; i < FSR4_HYBRID_LAYER_COUNT; ++i) {
        memcpy(payload + pos, fw->blob + fw->layers[i].w_off, fw->layers[i].w_bytes);
        pos += fw->layers[i].w_bytes;
        memcpy(payload + pos, fw->blob + fw->layers[i].b_off, fw->layers[i].b_bytes);
        pos += fw->layers[i].b_bytes;
    }

    fsr4_weights_cache_hdr_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, FSR4_WEIGHTS_CACHE_MAGIC, 8u);
    hdr.version = FSR4_WEIGHTS_CACHE_VERSION;
    hdr.layer_count = (uint32_t)FSR4_HYBRID_LAYER_COUNT;
    hdr.total_f16_elems = total_elems;
    hdr.fnv1a_32 = fsr4_w_fnv1a_32(payload, payload_bytes);

    FILE *fp = fopen(fsr4w_path, "wb");
    if (!fp) {
        free(payload);
        return false;
    }
    bool ok = (fwrite(&hdr, 1u, sizeof(hdr), fp) == sizeof(hdr)) &&
              (fwrite(payload, 1u, payload_bytes, fp) == payload_bytes);
    if (fclose(fp) != 0) {
        ok = false;
    }
    free(payload);
    return ok;
}

static bool fsr4_load_single_layer_from_dir(
    const char *bin_dir,
    int lid,
    fsr4_hybrid_weights_t *out)
{
    const fsr4_layer_spec_t *sp = &k_layer_specs[lid];
    uint16_t *dst_w = (uint16_t *)(out->blob + out->layers[lid].w_off);
    uint16_t *dst_b = (uint16_t *)(out->blob + out->layers[lid].b_off);

    char path_w[1536];
    char path_b[1536];
    int nw = snprintf(path_w, sizeof(path_w), "%s/%s", bin_dir, sp->w_file);
    int nb = snprintf(path_b, sizeof(path_b), "%s/%s", bin_dir, sp->b_file);
    if (nw <= 0 || (size_t)nw >= sizeof(path_w) || nb <= 0 || (size_t)nb >= sizeof(path_b)) {
        return false;
    }

    /* Case 1: Split 2-group bottleneck gpconv (g0 + g1) */
    if (sp->w_file_g1 != NULL && sp->b_file_g1 != NULL) {
        char path_w1[1536];
        char path_b1[1536];
        int nw1 = snprintf(path_w1, sizeof(path_w1), "%s/%s", bin_dir, sp->w_file_g1);
        int nb1 = snprintf(path_b1, sizeof(path_b1), "%s/%s", bin_dir, sp->b_file_g1);
        if (nw1 <= 0 || (size_t)nw1 >= sizeof(path_w1) || nb1 <= 0 || (size_t)nb1 >= sizeof(path_b1)) {
            return false;
        }
        size_t sz_w0 = 0u, sz_w1 = 0u, sz_b0 = 0u, sz_b1 = 0u;
        uint8_t *w0 = fsr4_read_entire_file(path_w, &sz_w0);
        uint8_t *w1 = fsr4_read_entire_file(path_w1, &sz_w1);
        uint8_t *b0 = fsr4_read_entire_file(path_b, &sz_b0);
        uint8_t *b1 = fsr4_read_entire_file(path_b1, &sz_b1);
        size_t half_w = (size_t)(sp->w_elems / 2u) * sizeof(uint16_t);
        size_t half_b = (size_t)(sp->b_elems / 2u) * sizeof(uint16_t);
        bool ok = (w0 && w1 && b0 && b1 &&
                   sz_w0 == half_w && sz_w1 == half_w &&
                   sz_b0 == half_b && sz_b1 == half_b);
        if (ok) {
            memcpy(dst_w, w0, half_w);
            memcpy(dst_w + (sp->w_elems / 2u), w1, half_w);
            memcpy(dst_b, b0, half_b);
            memcpy(dst_b + (sp->b_elems / 2u), b1, half_b);
        }
        free(w0);
        free(w1);
        free(b0);
        free(b1);
        return ok;
    }

    size_t sz_w = 0u, sz_b = 0u;
    uint8_t *raw_w = fsr4_read_entire_file(path_w, &sz_w);
    uint8_t *raw_b = fsr4_read_entire_file(path_b, &sz_b);
    if (!raw_w || !raw_b) {
        free(raw_w);
        free(raw_b);
        return false;
    }

    bool ok = false;
    if (sp->is_down) {
        /* Down2x2: accept either VANE 3x3-padded [Cout, Cin, 3, 3] or native [Cout, Cin, 2, 2] */
        size_t bytes_2x2 = (size_t)sp->cout * sp->cin * 4u * sizeof(uint16_t);
        size_t bytes_3x3 = (size_t)sp->cout * sp->cin * 9u * sizeof(uint16_t);
        size_t bytes_b   = (size_t)sp->cout * sizeof(uint16_t);
        if (sz_b == bytes_b) {
            memcpy(dst_b, raw_b, bytes_b);
            if (sz_w == bytes_2x2) {
                memcpy(dst_w, raw_w, bytes_2x2);
                ok = true;
            } else if (sz_w == bytes_3x3) {
                const uint16_t *src = (const uint16_t *)raw_w;
                size_t pairs = (size_t)sp->cout * sp->cin;
                for (size_t p = 0; p < pairs; ++p) {
                    const uint16_t *k3 = src + p * 9u;
                    uint16_t *k2 = dst_w + p * 4u;
                    k2[0] = k3[0]; /* ky=0, kx=0 */
                    k2[1] = k3[1]; /* ky=0, kx=1 */
                    k2[2] = k3[3]; /* ky=1, kx=0 */
                    k2[3] = k3[4]; /* ky=1, kx=1 */
                }
                ok = true;
            }
        }
    } else if (sp->is_up) {
        /* ConvTranspose2x2: graph stores IOHW [Cin, Cout, 2, 2] and bias [Cout].
         * Transpose to OIHW [Cout, Cin, 4] and replicate bias [Cout] -> [Cout, 4]. */
        size_t bytes_w = (size_t)sp->cin * sp->cout * 4u * sizeof(uint16_t);
        size_t bytes_b1 = (size_t)sp->cout * sizeof(uint16_t);
        size_t bytes_b4 = (size_t)sp->cout * 4u * sizeof(uint16_t);
        if (sz_w == bytes_w && (sz_b == bytes_b1 || sz_b == bytes_b4)) {
            const uint16_t *src = (const uint16_t *)raw_w;
            for (uint32_t oc = 0u; oc < sp->cout; ++oc) {
                for (uint32_t ic = 0u; ic < sp->cin; ++ic) {
                    const uint16_t *in_k = src + ((size_t)ic * sp->cout + oc) * 4u;
                    uint16_t *out_k = dst_w + ((size_t)oc * sp->cin + ic) * 4u;
                    out_k[0] = in_k[0];
                    out_k[1] = in_k[1];
                    out_k[2] = in_k[2];
                    out_k[3] = in_k[3];
                }
            }
            if (sz_b == bytes_b1) {
                const uint16_t *sb = (const uint16_t *)raw_b;
                for (uint32_t oc = 0u; oc < sp->cout; ++oc) {
                    dst_b[oc * 4u + 0u] = sb[oc];
                    dst_b[oc * 4u + 1u] = sb[oc];
                    dst_b[oc * 4u + 2u] = sb[oc];
                    dst_b[oc * 4u + 3u] = sb[oc];
                }
            } else {
                memcpy(dst_b, raw_b, bytes_b4);
            }
            ok = true;
        }
    } else {
        size_t exp_w = (size_t)sp->w_elems * sizeof(uint16_t);
        size_t exp_b = (size_t)sp->b_elems * sizeof(uint16_t);
        if (sz_w == exp_w && sz_b == exp_b) {
            memcpy(dst_w, raw_w, exp_w);
            memcpy(dst_b, raw_b, exp_b);
            ok = true;
        }
    }

    free(raw_w);
    free(raw_b);
    return ok;
}

bool fsr4_hybrid_load_weights_dir(const char *model_dir, fsr4_hybrid_weights_t *out)
{
    if (!model_dir || model_dir[0] == '\0' || !out) {
        return false;
    }
    memset(out, 0, sizeof(*out));

    /* Direct .fsr4w flat cache file */
    if (fsr4_is_reg_file(model_dir)) {
        return fsr4_load_weights_cache_file(model_dir, out);
    }

    if (!fsr4_is_dir(model_dir)) {
        return false;
    }

    /* Check <model_dir>/graph/stem_weights.bin, then <model_dir>/stem_weights.bin, then weights.fsr4w */
    char bin_dir[1280];
    char probe[1536];
    snprintf(probe, sizeof(probe), "%s/graph/stem_weights.bin", model_dir);
    if (fsr4_is_reg_file(probe)) {
        snprintf(bin_dir, sizeof(bin_dir), "%s/graph", model_dir);
    } else {
        snprintf(probe, sizeof(probe), "%s/stem_weights.bin", model_dir);
        if (fsr4_is_reg_file(probe)) {
            snprintf(bin_dir, sizeof(bin_dir), "%s", model_dir);
        } else {
            snprintf(probe, sizeof(probe), "%s/weights.fsr4w", model_dir);
            if (fsr4_is_reg_file(probe)) {
                return fsr4_load_weights_cache_file(probe, out);
            }
            return false;
        }
    }

    if (!fsr4_alloc_canonical_blob(256u, out)) {
        return false;
    }

    for (int lid = 0; lid < FSR4_HYBRID_LAYER_COUNT; ++lid) {
        if (!fsr4_load_single_layer_from_dir(bin_dir, lid, out)) {
            fsr4_hybrid_weights_free(out);
            return false;
        }
    }

    out->from_real_weights = true;
    return true;
}

bool fsr4_hybrid_weights_init_synthetic(uint32_t ssbo_align, fsr4_hybrid_weights_t *out)
{
    if (!out) {
        return false;
    }
    if (!fsr4_alloc_canonical_blob(ssbo_align, out)) {
        return false;
    }

    uint64_t rng = 0x46535234414E4531ULL;
    for (int i = 0; i < FSR4_HYBRID_LAYER_COUNT; ++i) {
        float gain = k_layer_specs[i].is_res_con ? 0.28f : 0.45f;
        float scale = gain / sqrtf((float)k_layer_specs[i].fan_in);
        uint16_t *w = (uint16_t *)(out->blob + out->layers[i].w_off);
        uint16_t *b = (uint16_t *)(out->blob + out->layers[i].b_off);

        for (uint32_t e = 0u; e < k_layer_specs[i].w_elems; ++e) {
            w[e] = fsr4_w_f32_to_f16(fsr4_w_rng_uniform(&rng, -scale, scale));
        }
        for (uint32_t e = 0u; e < k_layer_specs[i].b_elems; ++e) {
            b[e] = fsr4_w_f32_to_f16(fsr4_w_rng_uniform(&rng, -0.04f, 0.04f));
        }
        if (k_layer_specs[i].is_up) {
            for (uint32_t c = 0u; c < k_layer_specs[i].b_elems / 4u; ++c) {
                uint16_t v = b[c * 4u];
                b[c * 4u + 1u] = v;
                b[c * 4u + 2u] = v;
                b[c * 4u + 3u] = v;
            }
        }
    }

    out->from_real_weights = false;
    return true;
}

void fsr4_hybrid_weights_free(fsr4_hybrid_weights_t *fw)
{
    if (!fw) {
        return;
    }
    free(fw->blob);
    memset(fw, 0, sizeof(*fw));
}

/* ---- Borealis GPU Weight Packers (Scalar 2x2 + Cooperative Matrix 8x8) ---- */

static void pack_4x4_cols(uint16_t *dst, const uint16_t *W, uint32_t cin_stride,
                          uint32_t oc0, uint32_t ic0)
{
    for (uint32_t col = 0u; col < 4u; ++col) {
        for (uint32_t row = 0u; row < 4u; ++row) {
            dst[col * 4u + row] = W[(size_t)(oc0 + row) * cin_stride + (ic0 + col)];
        }
    }
}

static void pack_4x4_k3(uint16_t *dst, const uint16_t *W, uint32_t cin,
                        uint32_t oc0, uint32_t ic0, uint32_t ki)
{
    for (uint32_t col = 0u; col < 4u; ++col) {
        for (uint32_t row = 0u; row < 4u; ++row) {
            dst[col * 4u + row] = W[((size_t)(oc0 + row) * cin + (ic0 + col)) * 9u + ki];
        }
    }
}

static void pack_bias_8x8(uint16_t *dst, const uint16_t *B, uint32_t oc0)
{
    for (uint32_t r = 0u; r < 8u; ++r) {
        memcpy(dst + r * 8u, B + oc0, 8u * sizeof(uint16_t));
    }
}

static void pack_8x8_cols(uint16_t *dst, const uint16_t *W, uint32_t cin_stride,
                          uint32_t oc0, uint32_t ic0)
{
    for (uint32_t k = 0u; k < 8u; ++k) {
        for (uint32_t n = 0u; n < 8u; ++n) {
            dst[k * 8u + n] = W[(size_t)(oc0 + n) * cin_stride + (ic0 + k)];
        }
    }
}

static void pack_8x8_k3(uint16_t *dst, const uint16_t *W, uint32_t cin,
                        uint32_t oc0, uint32_t ic0, uint32_t ki)
{
    for (uint32_t k = 0u; k < 8u; ++k) {
        for (uint32_t n = 0u; n < 8u; ++n) {
            dst[k * 8u + n] = W[((size_t)(oc0 + n) * cin + (ic0 + k)) * 9u + ki];
        }
    }
}

static void pack_8x8_k2(uint16_t *dst, const uint16_t *W, uint32_t cin_stride,
                        uint32_t oc0, uint32_t ic0, uint32_t ph)
{
    for (uint32_t k = 0u; k < 8u; ++k) {
        for (uint32_t n = 0u; n < 8u; ++n) {
            dst[k * 8u + n] = W[((size_t)(oc0 + n) * cin_stride + (ic0 + k)) * 4u + ph];
        }
    }
}

static void pack_up_bias_8x8(uint16_t *dst, const uint16_t *B, uint32_t oc0, uint32_t ph)
{
    uint16_t row[8];
    for (uint32_t c = 0u; c < 8u; ++c) {
        row[c] = B[(oc0 + c) * 4u + ph];
    }
    for (uint32_t r = 0u; r < 8u; ++r) {
        memcpy(dst + r * 8u, row, sizeof(row));
    }
}

static uint16_t *gw_alloc_slice(fsr4_hybrid_gpu_weights_t *gw, int sid, size_t *cursor,
                                uint32_t align, uint32_t num_uvec4)
{
    size_t off = fsr4_align_up_sz(*cursor, align);
    uint32_t bytes = num_uvec4 * 16u;
    gw->slices[sid].off   = (uint32_t)off;
    gw->slices[sid].bytes = bytes;
    *cursor = off + (size_t)bytes;
    return (uint16_t *)(gw->blob + off);
}

static void pack_s1_block_weights(uint16_t *dst, const fsr4_hybrid_weights_t *fw,
                                  fsr4_hybrid_layer_id_t lid_c3,
                                  fsr4_hybrid_layer_id_t lid_exp,
                                  fsr4_hybrid_layer_id_t lid_con)
{
    const uint16_t *wc3  = fsr4_hybrid_layer_w(fw, lid_c3);
    const uint16_t *bc3  = fsr4_hybrid_layer_b(fw, lid_c3);
    const uint16_t *wexp = fsr4_hybrid_layer_w(fw, lid_exp);
    const uint16_t *bexp = fsr4_hybrid_layer_b(fw, lid_exp);
    const uint16_t *wcon = fsr4_hybrid_layer_w(fw, lid_con);
    const uint16_t *bcon = fsr4_hybrid_layer_b(fw, lid_con);

    memcpy(dst + 0u,  bc3,  16u * sizeof(uint16_t));
    memcpy(dst + 16u, bexp, 32u * sizeof(uint16_t));
    memcpy(dst + 48u, bcon, 16u * sizeof(uint16_t));

    uint32_t ptr = 64u;
    for (uint32_t u = 0u; u < 2u; ++u) {
        for (uint32_t kx = 0u; kx < 3u; ++kx) {
            for (uint32_t ky = 0u; ky < 3u; ++ky) {
                uint32_t ki = ky * 3u + kx;
                for (uint32_t ig_sub = 0u; ig_sub < 2u; ++ig_sub) {
                    uint32_t ic0 = (u * 2u + ig_sub) * 4u;
                    for (uint32_t og = 0u; og < 4u; ++og) {
                        pack_4x4_k3(dst + ptr, wc3, 16u, og * 4u, ic0, ki);
                        ptr += 16u;
                    }
                }
            }
        }
    }
    for (uint32_t eg = 0u; eg < 8u; ++eg) {
        for (uint32_t ig = 0u; ig < 4u; ++ig) {
            pack_4x4_cols(dst + ptr, wexp, 16u, eg * 4u, ig * 4u);
            ptr += 16u;
        }
    }
    for (uint32_t eg = 0u; eg < 8u; ++eg) {
        for (uint32_t og = 0u; og < 4u; ++og) {
            pack_4x4_cols(dst + ptr, wcon, 32u, og * 4u, eg * 4u);
            ptr += 16u;
        }
    }
}

static void pack_head_weights(uint16_t *dst, const fsr4_hybrid_weights_t *fw)
{
    const uint16_t *w_head = fsr4_hybrid_layer_w(fw, FSR4_LAYER_HEAD);
    const uint16_t *b_head = fsr4_hybrid_layer_b(fw, FSR4_LAYER_HEAD);
    memcpy(dst, b_head, 32u * sizeof(uint16_t));
    uint32_t ptr = 32u;
    for (uint32_t ig = 0u; ig < 4u; ++ig) {
        for (uint32_t og = 0u; og < 4u; ++og) {
            pack_4x4_cols(dst + ptr, w_head, 16u, og * 4u, ig * 4u);
            ptr += 16u;
        }
    }
    for (uint32_t ig = 0u; ig < 4u; ++ig) {
        for (uint32_t og = 0u; og < 4u; ++og) {
            pack_4x4_cols(dst + ptr, w_head, 16u, 16u + og * 4u, ig * 4u);
            ptr += 16u;
        }
    }
}

static void pack_s1_block_head_weights(uint16_t *dst, const fsr4_hybrid_weights_t *fw,
                                       fsr4_hybrid_layer_id_t lid_c3,
                                       fsr4_hybrid_layer_id_t lid_exp,
                                       fsr4_hybrid_layer_id_t lid_con)
{
    pack_s1_block_weights(dst, fw, lid_c3, lid_exp, lid_con);
    pack_head_weights(dst + 424u * 8u, fw);
}

static void pack_s2_block_weights(uint16_t *dst, const fsr4_hybrid_weights_t *fw,
                                  fsr4_hybrid_layer_id_t lid_pc,
                                  fsr4_hybrid_layer_id_t lid_exp,
                                  fsr4_hybrid_layer_id_t lid_con)
{
    const uint16_t *wpc  = fsr4_hybrid_layer_w(fw, lid_pc);
    const uint16_t *bpc  = fsr4_hybrid_layer_b(fw, lid_pc);
    const uint16_t *wexp = fsr4_hybrid_layer_w(fw, lid_exp);
    const uint16_t *bexp = fsr4_hybrid_layer_b(fw, lid_exp);
    const uint16_t *wcon = fsr4_hybrid_layer_w(fw, lid_con);
    const uint16_t *bcon = fsr4_hybrid_layer_b(fw, lid_con);

    memcpy(dst + 0u,  bpc,  16u * sizeof(uint16_t));
    memcpy(dst + 16u, bexp, 64u * sizeof(uint16_t));
    memcpy(dst + 80u, bcon, 32u * sizeof(uint16_t));

    uint32_t ptr = 112u;
    for (uint32_t lz = 0u; lz < 2u; ++lz) {
        for (uint32_t u = 0u; u < 2u; ++u) {
            for (uint32_t kx = 0u; kx < 3u; ++kx) {
                for (uint32_t ky = 0u; ky < 3u; ++ky) {
                    uint32_t ki = ky * 3u + kx;
                    for (uint32_t ig_sub = 0u; ig_sub < 2u; ++ig_sub) {
                        uint32_t ic0 = (u * 2u + ig_sub) * 4u;
                        for (uint32_t og_sub = 0u; og_sub < 2u; ++og_sub) {
                            uint32_t oc0 = (lz * 2u + og_sub) * 4u;
                            pack_4x4_k3(dst + ptr, wpc, 16u, oc0, ic0, ki);
                            ptr += 16u;
                        }
                    }
                }
            }
        }
    }
    for (uint32_t eg_tile = 0u; eg_tile < 8u; ++eg_tile) {
        for (uint32_t lz = 0u; lz < 2u; ++lz) {
            uint32_t ec0 = (eg_tile * 2u + lz) * 4u;
            for (uint32_t ig = 0u; ig < 8u; ++ig) {
                pack_4x4_cols(dst + ptr, wexp, 32u, ec0, ig * 4u);
                ptr += 16u;
            }
        }
    }
    for (uint32_t eg_tile = 0u; eg_tile < 8u; ++eg_tile) {
        for (uint32_t lz = 0u; lz < 2u; ++lz) {
            for (uint32_t half_e = 0u; half_e < 2u; ++half_e) {
                uint32_t ec0 = (eg_tile * 2u + half_e) * 4u;
                for (uint32_t og = 0u; og < 4u; ++og) {
                    uint32_t oc0 = lz * 16u + og * 4u;
                    pack_4x4_cols(dst + ptr, wcon, 64u, oc0, ec0);
                    ptr += 16u;
                }
            }
        }
    }
}

static void pack_s3_block_weights(uint16_t *dst, const fsr4_hybrid_weights_t *fw,
                                  fsr4_hybrid_layer_id_t lid_gp,
                                  fsr4_hybrid_layer_id_t lid_exp,
                                  fsr4_hybrid_layer_id_t lid_con)
{
    const uint16_t *wgp  = fsr4_hybrid_layer_w(fw, lid_gp);
    const uint16_t *bgp  = fsr4_hybrid_layer_b(fw, lid_gp);
    const uint16_t *wexp = fsr4_hybrid_layer_w(fw, lid_exp);
    const uint16_t *bexp = fsr4_hybrid_layer_b(fw, lid_exp);
    const uint16_t *wcon = fsr4_hybrid_layer_w(fw, lid_con);
    const uint16_t *bcon = fsr4_hybrid_layer_b(fw, lid_con);

    memcpy(dst + 0u,   bgp,   32u * sizeof(uint16_t));
    memcpy(dst + 32u,  bexp, 128u * sizeof(uint16_t));
    memcpy(dst + 160u, bcon,  64u * sizeof(uint16_t));

    uint32_t ptr = 224u;
    for (uint32_t lz = 0u; lz < 4u; ++lz) {
        uint32_t grp = lz >> 1u;
        uint32_t oc_base = grp * 16u + (lz & 1u) * 8u;
        for (uint32_t sub = 0u; sub < 2u; ++sub) {
            for (uint32_t kx = 0u; kx < 3u; ++kx) {
                for (uint32_t ky = 0u; ky < 3u; ++ky) {
                    uint32_t ki = ky * 3u + kx;
                    for (uint32_t ig_sub = 0u; ig_sub < 2u; ++ig_sub) {
                        uint32_t ic_l0 = (sub * 2u + ig_sub) * 4u;
                        for (uint32_t og_sub = 0u; og_sub < 2u; ++og_sub) {
                            pack_4x4_k3(dst + ptr, wgp, 16u, oc_base + og_sub * 4u, ic_l0, ki);
                            ptr += 16u;
                        }
                    }
                }
            }
        }
    }
    for (uint32_t eg_tile = 0u; eg_tile < 4u; ++eg_tile) {
        for (uint32_t lz = 0u; lz < 4u; ++lz) {
            for (uint32_t ig = 0u; ig < 16u; ++ig) {
                for (uint32_t eg_sub = 0u; eg_sub < 2u; ++eg_sub) {
                    uint32_t ec0 = (eg_tile * 8u + lz * 2u + eg_sub) * 4u;
                    pack_4x4_cols(dst + ptr, wexp, 64u, ec0, ig * 4u);
                    ptr += 16u;
                }
            }
        }
    }
    for (uint32_t eg_tile = 0u; eg_tile < 4u; ++eg_tile) {
        for (uint32_t lz = 0u; lz < 4u; ++lz) {
            for (uint32_t ec_g = 0u; ec_g < 8u; ++ec_g) {
                uint32_t ec0 = (eg_tile * 8u + ec_g) * 4u;
                for (uint32_t og = 0u; og < 4u; ++og) {
                    uint32_t oc0 = lz * 16u + og * 4u;
                    pack_4x4_cols(dst + ptr, wcon, 128u, oc0, ec0);
                    ptr += 16u;
                }
            }
        }
    }
}

/* Pack 16->16 3x3 weights transformed to Winograd F(2x2, 3x3): U = G * g * G^T.
 * Layout: [ic8=0..1][p=0..3][q=0..3][oc8=0..1][k=0..7][n=0..7] (512 uvec4 = 4096 f16). */
static void pack_16x16_k3_winograd(uint16_t *dst, const uint16_t *W, uint32_t cin)
{
    for (uint32_t oc = 0u; oc < 16u; ++oc) {
        uint32_t oc8 = oc >> 3u;
        uint32_t n   = oc & 7u;
        for (uint32_t ic = 0u; ic < 16u; ++ic) {
            uint32_t ic8 = ic >> 3u;
            uint32_t k   = ic & 7u;
            const uint16_t *src = W + ((size_t)oc * cin + ic) * 9u;
            float g[3][3];
            for (uint32_t ky = 0u; ky < 3u; ++ky) {
                for (uint32_t kx = 0u; kx < 3u; ++kx) {
                    g[ky][kx] = fsr4_w_f16_to_f32(src[ky * 3u + kx]);
                }
            }
            float t[4][3];
            for (uint32_t c = 0u; c < 3u; ++c) {
                t[0][c] = g[0][c];
                t[1][c] = 0.5f * (g[0][c] + g[1][c] + g[2][c]);
                t[2][c] = 0.5f * (g[0][c] - g[1][c] + g[2][c]);
                t[3][c] = g[2][c];
            }
            for (uint32_t p = 0u; p < 4u; ++p) {
                float u[4];
                u[0] = t[p][0];
                u[1] = 0.5f * (t[p][0] + t[p][1] + t[p][2]);
                u[2] = 0.5f * (t[p][0] - t[p][1] + t[p][2]);
                u[3] = t[p][2];
                for (uint32_t q = 0u; q < 4u; ++q) {
                    uint32_t blk = ((ic8 * 4u + p) * 4u + q) * 2u + oc8;
                    dst[blk * 64u + k * 8u + n] = fsr4_w_f32_to_f16(u[q]);
                }
            }
        }
    }
}

static void pack_s1_block_cmat_weights(uint16_t *dst, const fsr4_hybrid_weights_t *fw,
                                       fsr4_hybrid_layer_id_t lid_c3,
                                       fsr4_hybrid_layer_id_t lid_exp,
                                       fsr4_hybrid_layer_id_t lid_con)
{
    const uint16_t *wc3  = fsr4_hybrid_layer_w(fw, lid_c3);
    const uint16_t *bc3  = fsr4_hybrid_layer_b(fw, lid_c3);
    const uint16_t *wexp = fsr4_hybrid_layer_w(fw, lid_exp);
    const uint16_t *bexp = fsr4_hybrid_layer_b(fw, lid_exp);
    const uint16_t *wcon = fsr4_hybrid_layer_w(fw, lid_con);
    const uint16_t *bcon = fsr4_hybrid_layer_b(fw, lid_con);

    uint32_t ptr = 0u;
    for (uint32_t oc8 = 0u; oc8 < 2u; ++oc8) { pack_bias_8x8(dst + ptr, bc3,  oc8 * 8u); ptr += 64u; }
    for (uint32_t eg8 = 0u; eg8 < 4u; ++eg8) { pack_bias_8x8(dst + ptr, bexp, eg8 * 8u); ptr += 64u; }
    for (uint32_t oc8 = 0u; oc8 < 2u; ++oc8) { pack_bias_8x8(dst + ptr, bcon, oc8 * 8u); ptr += 64u; }

    pack_16x16_k3_winograd(dst + ptr, wc3, 16u);
    ptr += 512u * 8u;

    for (uint32_t eg8 = 0u; eg8 < 4u; ++eg8) {
        for (uint32_t ic8 = 0u; ic8 < 2u; ++ic8) {
            pack_8x8_cols(dst + ptr, wexp, 16u, eg8 * 8u, ic8 * 8u);
            ptr += 64u;
        }
    }
    for (uint32_t eg8 = 0u; eg8 < 4u; ++eg8) {
        for (uint32_t oc8 = 0u; oc8 < 2u; ++oc8) {
            pack_8x8_cols(dst + ptr, wcon, 32u, oc8 * 8u, eg8 * 8u);
            ptr += 64u;
        }
    }
}

static void pack_s1_block_head_cmat_weights(uint16_t *dst, const fsr4_hybrid_weights_t *fw,
                                            fsr4_hybrid_layer_id_t lid_c3,
                                            fsr4_hybrid_layer_id_t lid_exp,
                                            fsr4_hybrid_layer_id_t lid_con)
{
    pack_s1_block_cmat_weights(dst, fw, lid_c3, lid_exp, lid_con);

    const uint16_t *w_head = fsr4_hybrid_layer_w(fw, FSR4_LAYER_HEAD);
    const uint16_t *b_head = fsr4_hybrid_layer_b(fw, FSR4_LAYER_HEAD);

    uint32_t ptr = 704u * 8u;
    for (uint32_t hc8 = 0u; hc8 < 4u; ++hc8) {
        pack_bias_8x8(dst + ptr, b_head, hc8 * 8u);
        ptr += 64u;
    }
    for (uint32_t pass = 0u; pass < 2u; ++pass) {
        for (uint32_t ic8 = 0u; ic8 < 2u; ++ic8) {
            for (uint32_t oc8 = 0u; oc8 < 2u; ++oc8) {
                pack_8x8_cols(dst + ptr, w_head, 16u, (pass * 2u + oc8) * 8u, ic8 * 8u);
                ptr += 64u;
            }
        }
    }
}

static void pack_s2_block_cmat_weights(uint16_t *dst, const fsr4_hybrid_weights_t *fw,
                                       fsr4_hybrid_layer_id_t lid_pc,
                                       fsr4_hybrid_layer_id_t lid_exp,
                                       fsr4_hybrid_layer_id_t lid_con)
{
    const uint16_t *wpc  = fsr4_hybrid_layer_w(fw, lid_pc);
    const uint16_t *bpc  = fsr4_hybrid_layer_b(fw, lid_pc);
    const uint16_t *wexp = fsr4_hybrid_layer_w(fw, lid_exp);
    const uint16_t *bexp = fsr4_hybrid_layer_b(fw, lid_exp);
    const uint16_t *wcon = fsr4_hybrid_layer_w(fw, lid_con);
    const uint16_t *bcon = fsr4_hybrid_layer_b(fw, lid_con);

    uint32_t ptr = 0u;
    for (uint32_t oc8 = 0u; oc8 < 2u; ++oc8) { pack_bias_8x8(dst + ptr, bpc,  oc8 * 8u); ptr += 64u; }
    for (uint32_t eg8 = 0u; eg8 < 8u; ++eg8) { pack_bias_8x8(dst + ptr, bexp, eg8 * 8u); ptr += 64u; }
    for (uint32_t oc8 = 0u; oc8 < 4u; ++oc8) { pack_bias_8x8(dst + ptr, bcon, oc8 * 8u); ptr += 64u; }

    pack_16x16_k3_winograd(dst + ptr, wpc, 16u);
    ptr += 512u * 8u;

    for (uint32_t eg8 = 0u; eg8 < 8u; ++eg8) {
        for (uint32_t ic8 = 0u; ic8 < 4u; ++ic8) {
            pack_8x8_cols(dst + ptr, wexp, 32u, eg8 * 8u, ic8 * 8u);
            ptr += 64u;
        }
    }
    for (uint32_t eg8 = 0u; eg8 < 8u; ++eg8) {
        for (uint32_t oc8 = 0u; oc8 < 4u; ++oc8) {
            pack_8x8_cols(dst + ptr, wcon, 64u, oc8 * 8u, eg8 * 8u);
            ptr += 64u;
        }
    }
}

static void pack_s3_block_cmat_weights(uint16_t *dst, const fsr4_hybrid_weights_t *fw,
                                       fsr4_hybrid_layer_id_t lid_gp,
                                       fsr4_hybrid_layer_id_t lid_exp,
                                       fsr4_hybrid_layer_id_t lid_con)
{
    const uint16_t *wgp  = fsr4_hybrid_layer_w(fw, lid_gp);
    const uint16_t *bgp  = fsr4_hybrid_layer_b(fw, lid_gp);
    const uint16_t *wexp = fsr4_hybrid_layer_w(fw, lid_exp);
    const uint16_t *bexp = fsr4_hybrid_layer_b(fw, lid_exp);
    const uint16_t *wcon = fsr4_hybrid_layer_w(fw, lid_con);
    const uint16_t *bcon = fsr4_hybrid_layer_b(fw, lid_con);

    uint32_t ptr = 0u;
    for (uint32_t oc8 = 0u; oc8 < 4u;  ++oc8) { pack_bias_8x8(dst + ptr, bgp,  oc8 * 8u); ptr += 64u; }
    for (uint32_t eg8 = 0u; eg8 < 16u; ++eg8) { pack_bias_8x8(dst + ptr, bexp, eg8 * 8u); ptr += 64u; }
    for (uint32_t oc8 = 0u; oc8 < 8u;  ++oc8) { pack_bias_8x8(dst + ptr, bcon, oc8 * 8u); ptr += 64u; }

    for (uint32_t grp = 0u; grp < 2u; ++grp) {
        for (uint32_t ky = 0u; ky < 3u; ++ky) {
            for (uint32_t kx = 0u; kx < 3u; ++kx) {
                uint32_t ki = ky * 3u + kx;
                for (uint32_t ic8 = 0u; ic8 < 2u; ++ic8) {
                    for (uint32_t oc8 = 0u; oc8 < 2u; ++oc8) {
                        pack_8x8_k3(dst + ptr, wgp, 16u, grp * 16u + oc8 * 8u, ic8 * 8u, ki);
                        ptr += 64u;
                    }
                }
            }
        }
    }
    for (uint32_t eg16 = 0u; eg16 < 8u; ++eg16) {
        for (uint32_t ic8 = 0u; ic8 < 8u; ++ic8) {
            for (uint32_t eg_sub = 0u; eg_sub < 2u; ++eg_sub) {
                pack_8x8_cols(dst + ptr, wexp, 64u, (eg16 * 2u + eg_sub) * 8u, ic8 * 8u);
                ptr += 64u;
            }
        }
    }
    for (uint32_t eg16 = 0u; eg16 < 8u; ++eg16) {
        for (uint32_t eg_sub = 0u; eg_sub < 2u; ++eg_sub) {
            uint32_t ec0 = (eg16 * 2u + eg_sub) * 8u;
            for (uint32_t oc8 = 0u; oc8 < 8u; ++oc8) {
                pack_8x8_cols(dst + ptr, wcon, 128u, oc8 * 8u, ec0);
                ptr += 64u;
            }
        }
    }
}

static void pack_down_cmat_weights(uint16_t *dst, const fsr4_hybrid_weights_t *fw,
                                   fsr4_hybrid_layer_id_t lid, uint32_t cin, uint32_t cout)
{
    const uint16_t *W = fsr4_hybrid_layer_w(fw, lid);
    const uint16_t *B = fsr4_hybrid_layer_b(fw, lid);

    uint32_t og_tiles = cout / 32u;
    uint32_t cin_u = cin / 8u;
    uint32_t ptr = 0u;

    for (uint32_t ot = 0u; ot < og_tiles; ++ot) {
        for (uint32_t oc8 = 0u; oc8 < 4u; ++oc8) {
            pack_bias_8x8(dst + ptr, B, ot * 32u + oc8 * 8u);
            ptr += 64u;
        }
    }
    for (uint32_t ot = 0u; ot < og_tiles; ++ot) {
        for (uint32_t dy = 0u; dy < 2u; ++dy) {
            for (uint32_t ic8 = 0u; ic8 < cin_u; ++ic8) {
                for (uint32_t dx = 0u; dx < 2u; ++dx) {
                    uint32_t ph = dy * 2u + dx;
                    for (uint32_t oc8 = 0u; oc8 < 4u; ++oc8) {
                        pack_8x8_k2(dst + ptr, W, cin, ot * 32u + oc8 * 8u, ic8 * 8u, ph);
                        ptr += 64u;
                    }
                }
            }
        }
    }
}

static void pack_up_cmat_weights(uint16_t *dst, const fsr4_hybrid_weights_t *fw,
                                 fsr4_hybrid_layer_id_t lid, uint32_t cin_packed,
                                 uint32_t cin_raw_stride, uint32_t cout)
{
    const uint16_t *W = fsr4_hybrid_layer_w(fw, lid);
    const uint16_t *B = fsr4_hybrid_layer_b(fw, lid);

    uint32_t og_tiles = cout / 16u;
    uint32_t cin_u = cin_packed / 8u;
    uint32_t ptr = 0u;

    for (uint32_t ot = 0u; ot < og_tiles; ++ot) {
        for (uint32_t ph = 0u; ph < 4u; ++ph) {
            for (uint32_t oc8 = 0u; oc8 < 2u; ++oc8) {
                pack_up_bias_8x8(dst + ptr, B, ot * 16u + oc8 * 8u, ph);
                ptr += 64u;
            }
        }
    }
    for (uint32_t ot = 0u; ot < og_tiles; ++ot) {
        for (uint32_t ic8 = 0u; ic8 < cin_u; ++ic8) {
            for (uint32_t ph = 0u; ph < 4u; ++ph) {
                for (uint32_t oc8 = 0u; oc8 < 2u; ++oc8) {
                    pack_8x8_k2(dst + ptr, W, cin_raw_stride, ot * 16u + oc8 * 8u, ic8 * 8u, ph);
                    ptr += 64u;
                }
            }
        }
    }
}

static void pack_down_weights(uint16_t *dst, const fsr4_hybrid_weights_t *fw,
                              fsr4_hybrid_layer_id_t lid, uint32_t cin, uint32_t cout)
{
    const uint16_t *W = fsr4_hybrid_layer_w(fw, lid);
    const uint16_t *B = fsr4_hybrid_layer_b(fw, lid);

    memcpy(dst, B, (size_t)cout * sizeof(uint16_t));
    uint32_t ptr = cout;
    uint32_t og_tiles = cout / 32u;
    for (uint32_t ot = 0u; ot < og_tiles; ++ot) {
        for (uint32_t ph = 0u; ph < 4u; ++ph) {
            for (uint32_t ig = 0u; ig < cin / 4u; ++ig) {
                for (uint32_t og = 0u; og < 8u; ++og) {
                    uint32_t oc0 = ot * 32u + og * 4u;
                    uint32_t ic0 = ig * 4u;
                    for (uint32_t col = 0u; col < 4u; ++col) {
                        for (uint32_t row = 0u; row < 4u; ++row) {
                            dst[ptr + col * 4u + row] = W[((size_t)(oc0 + row) * cin + (ic0 + col)) * 4u + ph];
                        }
                    }
                    ptr += 16u;
                }
            }
        }
    }
}

static void pack_up_weights(uint16_t *dst, const fsr4_hybrid_weights_t *fw,
                            fsr4_hybrid_layer_id_t lid, uint32_t cin, uint32_t cout)
{
    const uint16_t *W = fsr4_hybrid_layer_w(fw, lid);
    const uint16_t *B = fsr4_hybrid_layer_b(fw, lid);

    uint32_t og_tiles = cout / 16u;
    uint32_t ptr = 0u;
    for (uint32_t ot = 0u; ot < og_tiles; ++ot) {
        for (uint32_t ph = 0u; ph < 4u; ++ph) {
            for (uint32_t c = 0u; c < 16u; ++c) {
                dst[ptr++] = B[(ot * 16u + c) * 4u + ph];
            }
        }
    }
    for (uint32_t ot = 0u; ot < og_tiles; ++ot) {
        for (uint32_t ph = 0u; ph < 4u; ++ph) {
            for (uint32_t ig = 0u; ig < cin / 4u; ++ig) {
                for (uint32_t og = 0u; og < 4u; ++og) {
                    uint32_t oc0 = ot * 16u + og * 4u;
                    uint32_t ic0 = ig * 4u;
                    for (uint32_t col = 0u; col < 4u; ++col) {
                        for (uint32_t row = 0u; row < 4u; ++row) {
                            dst[ptr + col * 4u + row] = W[((size_t)(oc0 + row) * cin + (ic0 + col)) * 4u + ph];
                        }
                    }
                    ptr += 16u;
                }
            }
        }
    }
}

bool fsr4_hybrid_pack_gpu_weights(
    const fsr4_hybrid_weights_t *fw,
    uint32_t ssbo_align,
    bool use_cmat,
    fsr4_hybrid_gpu_weights_t *out)
{
    if (!fw || !fw->blob || !out) {
        return false;
    }
    memset(out, 0, sizeof(*out));
    uint32_t align = (ssbo_align > 256u) ? ssbo_align : 256u;
    size_t cap = (size_t)FSR4_HYBRID_GPU_SLICE_COUNT * (size_t)align + 1024u * 1024u;
    out->blob = (uint8_t *)calloc(1u, cap);
    if (!out->blob) {
        return false;
    }
    out->is_cmat = use_cmat;

    size_t cursor = 0u;

    /* Stem: 2 bias + 56 weight = 58 uvec4 */
    uint16_t *p = gw_alloc_slice(out, FSR4_GPU_SLICE_STEM, &cursor, align, 58u);
    const uint16_t *w_stem = fsr4_hybrid_layer_w(fw, FSR4_LAYER_STEM);
    const uint16_t *b_stem = fsr4_hybrid_layer_b(fw, FSR4_LAYER_STEM);
    memcpy(p, b_stem, 16u * sizeof(uint16_t));
    uint32_t ptr = 16u;
    for (uint32_t ig = 0u; ig < 7u; ++ig) {
        for (uint32_t og = 0u; og < 4u; ++og) {
            pack_4x4_cols(p + ptr, w_stem, 28u, og * 4u, ig * 4u);
            ptr += 16u;
        }
    }

    if (use_cmat) {
        pack_s1_block_cmat_weights(gw_alloc_slice(out, FSR4_GPU_SLICE_E1_B0, &cursor, align, 704u),
                                   fw, FSR4_LAYER_E1_B0_C3, FSR4_LAYER_E1_B0_EXP, FSR4_LAYER_E1_B0_CON);
        pack_s1_block_cmat_weights(gw_alloc_slice(out, FSR4_GPU_SLICE_E1_B1, &cursor, align, 704u),
                                   fw, FSR4_LAYER_E1_B1_C3, FSR4_LAYER_E1_B1_EXP, FSR4_LAYER_E1_B1_CON);
        pack_down_cmat_weights(gw_alloc_slice(out, FSR4_GPU_SLICE_DOWN12, &cursor, align, 288u),
                               fw, FSR4_LAYER_DOWN12, 16u, 32u);
    } else {
        pack_s1_block_weights(gw_alloc_slice(out, FSR4_GPU_SLICE_E1_B0, &cursor, align, 424u),
                              fw, FSR4_LAYER_E1_B0_C3, FSR4_LAYER_E1_B0_EXP, FSR4_LAYER_E1_B0_CON);
        pack_s1_block_weights(gw_alloc_slice(out, FSR4_GPU_SLICE_E1_B1, &cursor, align, 424u),
                              fw, FSR4_LAYER_E1_B1_C3, FSR4_LAYER_E1_B1_EXP, FSR4_LAYER_E1_B1_CON);
        pack_down_weights(gw_alloc_slice(out, FSR4_GPU_SLICE_DOWN12, &cursor, align, 260u),
                          fw, FSR4_LAYER_DOWN12, 16u, 32u);
    }

    if (use_cmat) {
        pack_s2_block_cmat_weights(gw_alloc_slice(out, FSR4_GPU_SLICE_E2_B0, &cursor, align, 1136u),
                                   fw, FSR4_LAYER_E2_B0_PC, FSR4_LAYER_E2_B0_EXP, FSR4_LAYER_E2_B0_CON);
        pack_s2_block_cmat_weights(gw_alloc_slice(out, FSR4_GPU_SLICE_E2_B1, &cursor, align, 1136u),
                                   fw, FSR4_LAYER_E2_B1_PC, FSR4_LAYER_E2_B1_EXP, FSR4_LAYER_E2_B1_CON);
        pack_down_cmat_weights(gw_alloc_slice(out, FSR4_GPU_SLICE_DOWN23, &cursor, align, 1088u),
                               fw, FSR4_LAYER_DOWN23, 32u, 64u);
    } else {
        pack_s2_block_weights(gw_alloc_slice(out, FSR4_GPU_SLICE_E2_B0, &cursor, align, 814u),
                              fw, FSR4_LAYER_E2_B0_PC, FSR4_LAYER_E2_B0_EXP, FSR4_LAYER_E2_B0_CON);
        pack_s2_block_weights(gw_alloc_slice(out, FSR4_GPU_SLICE_E2_B1, &cursor, align, 814u),
                              fw, FSR4_LAYER_E2_B1_PC, FSR4_LAYER_E2_B1_EXP, FSR4_LAYER_E2_B1_CON);
        pack_down_weights(gw_alloc_slice(out, FSR4_GPU_SLICE_DOWN23, &cursor, align, 1032u),
                          fw, FSR4_LAYER_DOWN23, 32u, 64u);
    }

    if (use_cmat) {
        pack_s3_block_cmat_weights(gw_alloc_slice(out, FSR4_GPU_SLICE_B3_B0, &cursor, align, 2848u),
                                   fw, FSR4_LAYER_B3_B0_GP, FSR4_LAYER_B3_B0_EXP, FSR4_LAYER_B3_B0_CON);
        pack_s3_block_cmat_weights(gw_alloc_slice(out, FSR4_GPU_SLICE_B3_B1, &cursor, align, 2848u),
                                   fw, FSR4_LAYER_B3_B1_GP, FSR4_LAYER_B3_B1_EXP, FSR4_LAYER_B3_B1_CON);
        pack_s3_block_cmat_weights(gw_alloc_slice(out, FSR4_GPU_SLICE_B3_B2, &cursor, align, 2848u),
                                   fw, FSR4_LAYER_B3_B2_GP, FSR4_LAYER_B3_B2_EXP, FSR4_LAYER_B3_B2_CON);
    } else {
        pack_s3_block_weights(gw_alloc_slice(out, FSR4_GPU_SLICE_B3_B0, &cursor, align, 2652u),
                              fw, FSR4_LAYER_B3_B0_GP, FSR4_LAYER_B3_B0_EXP, FSR4_LAYER_B3_B0_CON);
        pack_s3_block_weights(gw_alloc_slice(out, FSR4_GPU_SLICE_B3_B1, &cursor, align, 2652u),
                              fw, FSR4_LAYER_B3_B1_GP, FSR4_LAYER_B3_B1_EXP, FSR4_LAYER_B3_B1_CON);
        pack_s3_block_weights(gw_alloc_slice(out, FSR4_GPU_SLICE_B3_B2, &cursor, align, 2652u),
                              fw, FSR4_LAYER_B3_B2_GP, FSR4_LAYER_B3_B2_EXP, FSR4_LAYER_B3_B2_CON);
    }

    if (use_cmat) {
        pack_up_cmat_weights(gw_alloc_slice(out, FSR4_GPU_SLICE_UP32, &cursor, align, 1152u),
                             fw, FSR4_LAYER_UP32, 64u, 64u, 32u);
        pack_s2_block_cmat_weights(gw_alloc_slice(out, FSR4_GPU_SLICE_D2_B0, &cursor, align, 1136u),
                                   fw, FSR4_LAYER_D2_B0_PC, FSR4_LAYER_D2_B0_EXP, FSR4_LAYER_D2_B0_CON);
        pack_s2_block_cmat_weights(gw_alloc_slice(out, FSR4_GPU_SLICE_D2_B1, &cursor, align, 1136u),
                                   fw, FSR4_LAYER_D2_B1_PC, FSR4_LAYER_D2_B1_EXP, FSR4_LAYER_D2_B1_CON);
    } else {
        pack_up_weights(gw_alloc_slice(out, FSR4_GPU_SLICE_UP32, &cursor, align, 1040u),
                        fw, FSR4_LAYER_UP32, 64u, 32u);
        pack_s2_block_weights(gw_alloc_slice(out, FSR4_GPU_SLICE_D2_B0, &cursor, align, 814u),
                              fw, FSR4_LAYER_D2_B0_PC, FSR4_LAYER_D2_B0_EXP, FSR4_LAYER_D2_B0_CON);
        pack_s2_block_weights(gw_alloc_slice(out, FSR4_GPU_SLICE_D2_B1, &cursor, align, 814u),
                              fw, FSR4_LAYER_D2_B1_PC, FSR4_LAYER_D2_B1_EXP, FSR4_LAYER_D2_B1_CON);
    }

    if (use_cmat) {
        pack_up_cmat_weights(gw_alloc_slice(out, FSR4_GPU_SLICE_UP21, &cursor, align, 320u),
                             fw, FSR4_LAYER_UP21, 32u, 32u, 16u);
        pack_s1_block_cmat_weights(gw_alloc_slice(out, FSR4_GPU_SLICE_D1_B0, &cursor, align, 704u),
                                   fw, FSR4_LAYER_D1_B0_C3, FSR4_LAYER_D1_B0_EXP, FSR4_LAYER_D1_B0_CON);
        pack_s1_block_head_cmat_weights(gw_alloc_slice(out, FSR4_GPU_SLICE_D1_B1_HEAD, &cursor, align, 800u),
                                        fw, FSR4_LAYER_D1_B1_C3, FSR4_LAYER_D1_B1_EXP, FSR4_LAYER_D1_B1_CON);
        /* Optional 16->16 Up2x2 slice for quarter-res 16ch ANE hybrid-scale1 (64 + 128 = 192 uvec4) */
        pack_up_cmat_weights(gw_alloc_slice(out, FSR4_GPU_SLICE_UP16_ANE, &cursor, align, 192u),
                             fw, FSR4_LAYER_UP21, 16u, 32u, 16u);
    } else {
        pack_up_weights(gw_alloc_slice(out, FSR4_GPU_SLICE_UP21, &cursor, align, 264u),
                        fw, FSR4_LAYER_UP21, 32u, 16u);
        pack_s1_block_weights(gw_alloc_slice(out, FSR4_GPU_SLICE_D1_B0, &cursor, align, 424u),
                              fw, FSR4_LAYER_D1_B0_C3, FSR4_LAYER_D1_B0_EXP, FSR4_LAYER_D1_B0_CON);
        pack_s1_block_head_weights(gw_alloc_slice(out, FSR4_GPU_SLICE_D1_B1_HEAD, &cursor, align, 492u),
                                   fw, FSR4_LAYER_D1_B1_C3, FSR4_LAYER_D1_B1_EXP, FSR4_LAYER_D1_B1_CON);

        /* Optional 16->16 Up2x2 slice for quarter-res 16ch ANE hybrid-scale1 (8 + 128 = 136 uvec4) */
        p = gw_alloc_slice(out, FSR4_GPU_SLICE_UP16_ANE, &cursor, align, 136u);
        const uint16_t *w_up21 = fsr4_hybrid_layer_w(fw, FSR4_LAYER_UP21);
        const uint16_t *b_up21 = fsr4_hybrid_layer_b(fw, FSR4_LAYER_UP21);
        ptr = 0u;
        for (uint32_t ph = 0u; ph < 4u; ++ph) {
            for (uint32_t c = 0u; c < 16u; ++c) {
                p[ptr++] = b_up21[c * 4u + ph];
            }
        }
        for (uint32_t ph = 0u; ph < 4u; ++ph) {
            for (uint32_t ig = 0u; ig < 4u; ++ig) {
                for (uint32_t og = 0u; og < 4u; ++og) {
                    uint32_t oc0 = og * 4u, ic0 = ig * 4u;
                    for (uint32_t col = 0u; col < 4u; ++col) {
                        for (uint32_t row = 0u; row < 4u; ++row) {
                            p[ptr + col * 4u + row] = w_up21[((size_t)(oc0 + row) * 32u + (ic0 + col)) * 4u + ph];
                        }
                    }
                    ptr += 16u;
                }
            }
        }
    }

    out->blob_bytes = fsr4_align_up_sz(cursor, align);
    return true;
}

void fsr4_hybrid_gpu_weights_free(fsr4_hybrid_gpu_weights_t *gw)
{
    if (!gw) {
        return;
    }
    free(gw->blob);
    memset(gw, 0, sizeof(*gw));
}
