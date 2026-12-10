/* SPDX-License-Identifier: MIT */
#define _GNU_SOURCE

#include "fsr4_dll_extract.h"
#include "layer_internal.h"

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

/* -------------------------------------------------------------------------
 * Constants matching tools/fsr4_extract.py and tools/fsr4_pack_weights.py
 * ------------------------------------------------------------------------- */

#define FSR4W_MAGIC_STR             "FSR4W001"
#define FSR4W_VERSION               1U
#define FSR4W_LAYER_COUNT           39U
#define FSR4W_TOTAL_F16_ELEMS       125040U
#define FSR4W_PAYLOAD_BYTES         (FSR4W_TOTAL_F16_ELEMS * 2U)

#define REAL_FSR4_FULL_USED_SIZE    130976U
#define REAL_FSR4_FULL_ALLOC_SIZE   131072U
#define REAL_FSR4_PRESET_COUNT      6U

#define PE_MAX_SECTIONS             64U
#define PE_IMAGE_SCN_MEM_EXECUTE    0x20000000U
#define PE32_PLUS_MAGIC             0x020BU
#define MAX_DLL_FILE_BYTES          (256ULL * 1024ULL * 1024ULL)

#define MAX_CANDIDATE_PATHS         32U
#define MAX_CANDIDATE_DIRS          16U

typedef enum Fsr4ProviderKind {
    FSR4_PROV_NONE = 0,
    FSR4_PROV_INT8_RDNA2 = 2,
    FSR4_PROV_INT8 = 3,
    FSR4_PROV_FP8 = 4
} Fsr4ProviderKind;

typedef struct Fsr4WeightsCacheHdr {
    uint8_t  magic[8];
    uint32_t version;
    uint32_t layer_count;
    uint32_t total_f16_elems;
    uint32_t fnv1a_32;
    uint32_t reserved[2];
} Fsr4WeightsCacheHdr;

_Static_assert(sizeof(Fsr4WeightsCacheHdr) == 32U, "fsr4w header must be 32 bytes");

typedef struct Fsr4RealLayerSpec {
    uint32_t w_off;
    uint32_t kh;
    uint32_t kw;
    uint32_t cout;
    uint32_t cin_per_g;
    uint8_t  is_up;           /* up32 / up21: [Cout, Cin, 2, 2], bias x4 */
    uint8_t  is_head;         /* head: [Cout*4, Cin] = [Cout, 2, 2, Cin], bias x4 */
    uint8_t  fp8_wmma_tiled;  /* RDNA4 16x16 WMMA tile layout in FP8 blobs */
    uint32_t b_off;
    uint8_t  w_exp_p04;
    uint8_t  b_exp_p04;
    uint8_t  w_exp_p5;
    uint8_t  b_exp_p5;
} Fsr4RealLayerSpec;

/*
 * Exact 38 quantized layers following FP16 stem (layer 0), in canonical
 * FSR4W001 order matching REAL_FSR4_FULL_LAYERS in tools/fsr4_extract.py
 * and k_layer_specs[] in fsr4_hybrid_weights.c.
 */
static const Fsr4RealLayerSpec k_full_layers[38] = {
    /* pass1: Scale 1 Enc b0 */
    {   1152U, 3U, 3U,  16U,  16U, 0U, 0U, 1U,   3456U, 7U, 13U, 7U, 13U },
    {   3584U, 1U, 1U,  32U,  16U, 0U, 0U, 1U,   4096U, 7U, 13U, 7U, 13U },
    {   4224U, 1U, 1U,  16U,  32U, 0U, 0U, 1U,   4736U, 7U, 12U, 7U, 12U },
    /* pass2: Scale 1 Enc b1 */
    {   4864U, 3U, 3U,  16U,  16U, 0U, 0U, 1U,   7168U, 7U, 13U, 7U, 12U },
    {   7296U, 1U, 1U,  32U,  16U, 0U, 0U, 1U,   7808U, 7U, 12U, 7U, 11U },
    {   7936U, 1U, 1U,  16U,  32U, 0U, 0U, 1U,   8448U, 7U, 12U, 7U, 11U },
    /* pass3: Down 1->2 */
    {   8576U, 2U, 2U,  32U,  16U, 0U, 0U, 1U,  10624U, 8U, 13U, 8U, 13U },
    /* pass4: Scale 2 Enc b0 */
    {  10752U, 3U, 3U,  16U,  16U, 0U, 0U, 1U,  13056U, 7U, 13U, 7U, 13U },
    {  13184U, 1U, 1U,  64U,  32U, 0U, 0U, 1U,  15232U, 8U, 14U, 8U, 13U },
    {  15488U, 1U, 1U,  32U,  64U, 0U, 0U, 1U,  17536U, 8U, 14U, 8U, 14U },
    /* pass5: Scale 2 Enc b1 */
    {  17664U, 3U, 3U,  16U,  16U, 0U, 0U, 1U,  19968U, 7U, 13U, 7U, 13U },
    {  20096U, 1U, 1U,  64U,  32U, 0U, 0U, 1U,  22144U, 8U, 13U, 8U, 13U },
    {  22400U, 1U, 1U,  32U,  64U, 0U, 0U, 1U,  24448U, 8U, 13U, 8U, 13U },
    /* pass6: Down 2->3 */
    {  24576U, 2U, 2U,  64U,  32U, 0U, 0U, 1U,  32768U, 8U, 13U, 8U, 13U },
    /* pass7: Scale 3 Bottleneck b0 */
    {  33024U, 3U, 3U,  32U,  16U, 0U, 0U, 1U,  37632U, 7U, 12U, 7U, 12U },
    {  37760U, 1U, 1U, 128U,  64U, 0U, 0U, 1U,  45952U, 7U, 12U, 7U, 12U },
    {  46464U, 1U, 1U,  64U, 128U, 0U, 0U, 1U,  54656U, 7U, 12U, 7U, 12U },
    /* pass8: Scale 3 Bottleneck b1 */
    {  54912U, 3U, 3U,  32U,  16U, 0U, 0U, 1U,  59520U, 8U, 13U, 8U, 13U },
    {  59648U, 1U, 1U, 128U,  64U, 0U, 0U, 1U,  67840U, 7U, 11U, 7U, 11U },
    {  68352U, 1U, 1U,  64U, 128U, 0U, 0U, 1U,  76544U, 7U, 12U, 7U, 12U },
    /* pass9: Scale 3 Bottleneck b2 + Up 3->2 */
    {  76800U, 3U, 3U,  32U,  16U, 0U, 0U, 1U,  81408U, 8U, 12U, 8U, 12U },
    {  81536U, 1U, 1U, 128U,  64U, 0U, 0U, 1U,  89728U, 7U, 11U, 7U, 11U },
    {  90240U, 1U, 1U,  64U, 128U, 0U, 0U, 1U,  98432U, 7U, 11U, 7U, 11U },
    {  98688U, 2U, 2U,  32U,  64U, 1U, 0U, 0U, 106880U, 9U, 13U, 9U, 13U },
    /* pass10: Scale 2 Dec b0 */
    { 107008U, 3U, 3U,  16U,  16U, 0U, 0U, 1U, 109312U, 8U, 12U, 7U, 11U },
    { 109440U, 1U, 1U,  64U,  32U, 0U, 0U, 1U, 111488U, 7U, 11U, 8U, 12U },
    { 111744U, 1U, 1U,  32U,  64U, 0U, 0U, 1U, 113792U, 7U, 11U, 8U, 12U },
    /* pass11: Scale 2 Dec b1 + Up 2->1 */
    { 113920U, 3U, 3U,  16U,  16U, 0U, 0U, 1U, 116224U, 8U, 12U, 8U, 12U },
    { 116352U, 1U, 1U,  64U,  32U, 0U, 0U, 1U, 118400U, 8U, 12U, 8U, 12U },
    { 118656U, 1U, 1U,  32U,  64U, 0U, 0U, 1U, 120704U, 8U, 12U, 8U, 12U },
    { 120832U, 2U, 2U,  16U,  32U, 1U, 0U, 0U, 122880U, 9U, 12U, 9U, 13U },
    /* pass12: Scale 1 Dec b0 */
    { 123008U, 3U, 3U,  16U,  16U, 0U, 0U, 1U, 125312U, 7U, 12U, 7U, 12U },
    { 125440U, 1U, 1U,  32U,  16U, 0U, 0U, 1U, 125952U, 7U, 12U, 7U, 11U },
    { 126080U, 1U, 1U,  16U,  32U, 0U, 0U, 1U, 126592U, 7U, 11U, 7U, 11U },
    /* postpass: Scale 1 Dec b1 + Head (flat even in FP8) */
    { 126720U, 3U, 3U,  16U,  16U, 0U, 0U, 0U, 129024U, 7U, 11U, 7U, 11U },
    { 129152U, 1U, 1U,  32U,  16U, 0U, 0U, 0U, 129664U, 7U, 10U, 7U, 11U },
    { 129792U, 1U, 1U,  16U,  32U, 0U, 0U, 0U, 130304U, 7U, 10U, 7U, 10U },
    { 130432U, 2U, 2U,   8U,  16U, 0U, 1U, 0U, 130944U, 7U, 11U, 7U, 11U },
};

/* -------------------------------------------------------------------------
 * Unaligned little-endian readers, IEEE FP16/FP8 helpers, FNV-1a, SHA-256
 * ------------------------------------------------------------------------- */

static uint16_t read_u16_le(const uint8_t *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

static uint32_t read_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] |
           ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static int32_t read_i32_le(const uint8_t *p) {
    uint32_t u = read_u32_le(p);
    int32_t v = 0;
    memcpy(&v, &u, sizeof(v));
    return v;
}

static uint64_t read_u64_le(const uint8_t *p) {
    return (uint64_t)read_u32_le(p) | ((uint64_t)read_u32_le(p + 4) << 32);
}

static float read_f32_le(const uint8_t *p) {
    uint32_t u = read_u32_le(p);
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static bool f16_is_finite(uint16_t h) {
    return ((h >> 10) & 0x1FU) != 0x1FU;
}

static float f16_to_f32(uint16_t h) {
    float sign = (h & 0x8000U) ? -1.0f : 1.0f;
    uint32_t exp = (h >> 10) & 0x1FU;
    uint32_t mant = h & 0x03FFU;
    if (exp == 0x1FU) {
        return (mant == 0U) ? (sign * INFINITY) : NAN;
    }
    if (exp == 0U) {
        return sign * ldexpf((float)mant, -24);
    }
    return sign * ldexpf((float)(1024U + mant), (int)exp - 25);
}

/* IEEE 754 binary32 -> binary16 with round-to-nearest-even (matches NumPy <f2). */
static uint16_t f32_to_f16_rne(float f) {
    uint32_t bits = 0U;
    memcpy(&bits, &f, sizeof(bits));
    uint16_t sign = (uint16_t)((bits >> 16) & 0x8000U);
    int32_t exp = (int32_t)((bits >> 23) & 0xFFU) - 127;
    uint32_t mant = bits & 0x007FFFFFU;

    if (exp < -24) {
        return sign;
    }
    if (exp < -14) {
        uint32_t sig = mant | 0x00800000U;
        uint32_t shift = (uint32_t)(-14 - exp) + 13U;
        uint32_t half = 1U << (shift - 1U);
        uint32_t mask = (1U << shift) - 1U;
        uint32_t rem = sig & mask;
        uint32_t q = sig >> shift;
        if (rem > half || (rem == half && (q & 1U) != 0U)) {
            q++;
        }
        return (uint16_t)(sign | q);
    }

    int32_t h_exp = exp + 15;
    uint32_t rem = mant & 0x1FFFU;
    uint32_t q = mant >> 13;
    if (rem > 0x1000U || (rem == 0x1000U && (q & 1U) != 0U)) {
        q++;
        if (q == 0x0400U) {
            q = 0U;
            h_exp++;
        }
    }
    if (h_exp >= 31) {
        return (uint16_t)(sign | 0x7BFFU);
    }
    return (uint16_t)(sign | ((uint32_t)h_exp << 10) | q);
}

static bool fp8_e4m3fn_to_f32(uint8_t b, float *out) {
    uint32_t exp = (b >> 3) & 0x0FU;
    uint32_t mant = b & 0x07U;
    if (exp == 0x0FU && mant == 0x07U) {
        return false;
    }
    float sign = (b & 0x80U) ? -1.0f : 1.0f;
    if (exp == 0U) {
        *out = sign * ldexpf((float)mant, -9);
    } else {
        *out = sign * ldexpf((float)(8U + mant), (int)exp - 10);
    }
    return true;
}

static uint32_t fnv1a_32(const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    uint32_t h = 2166136261U;
    for (size_t i = 0; i < len; ++i) {
        h ^= (uint32_t)p[i];
        h *= 16777619U;
    }
    return h;
}

static uint32_t sha256_rotr(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32U - n));
}

static uint64_t compute_sha256_prefix64(const uint8_t *data, size_t len) {
    static const uint32_t k[64] = {
        0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U,
        0x3956c25bU, 0x59f111f1U, 0x923f82a4U, 0xab1c5ed5U,
        0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U,
        0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U,
        0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU,
        0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
        0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U,
        0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U,
        0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U,
        0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U,
        0xa2bfe8a1U, 0xa81a664bU, 0xc24b8b70U, 0xc76c51a3U,
        0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
        0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U,
        0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
        0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U,
        0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U
    };

    uint32_t h[8] = {
        0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
        0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U
    };

    uint64_t bit_len = (uint64_t)len * 8ULL;
    size_t full_blocks = len / 64U;
    size_t rem = len % 64U;

    uint8_t tail[128];
    memset(tail, 0, sizeof(tail));
    if (rem > 0U) {
        memcpy(tail, data + full_blocks * 64U, rem);
    }
    tail[rem] = 0x80U;
    size_t tail_blocks = (rem < 56U) ? 1U : 2U;
    size_t len_off = tail_blocks * 64U - 8U;
    for (int i = 0; i < 8; ++i) {
        tail[len_off + (size_t)i] = (uint8_t)(bit_len >> (56 - 8 * i));
    }

    size_t total_blocks = full_blocks + tail_blocks;
    for (size_t bi = 0; bi < total_blocks; ++bi) {
        const uint8_t *blk = (bi < full_blocks)
                                 ? (data + bi * 64U)
                                 : (tail + (bi - full_blocks) * 64U);
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = ((uint32_t)blk[i * 4 + 0] << 24) |
                   ((uint32_t)blk[i * 4 + 1] << 16) |
                   ((uint32_t)blk[i * 4 + 2] << 8) |
                   (uint32_t)blk[i * 4 + 3];
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = sha256_rotr(w[i - 15], 7U) ^ sha256_rotr(w[i - 15], 18U) ^ (w[i - 15] >> 3);
            uint32_t s1 = sha256_rotr(w[i - 2], 17U) ^ sha256_rotr(w[i - 2], 19U) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }

        uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = sha256_rotr(e, 6U) ^ sha256_rotr(e, 11U) ^ sha256_rotr(e, 25U);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = hh + S1 + ch + k[i] + w[i];
            uint32_t S0 = sha256_rotr(a, 2U) ^ sha256_rotr(a, 13U) ^ sha256_rotr(a, 22U);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;

            hh = g;
            g = f;
            f = e;
            e = d + t1;
            d = c;
            c = b;
            b = a;
            a = t1 + t2;
        }
        h[0] += a;
        h[1] += b;
        h[2] += c;
        h[3] += d;
        h[4] += e;
        h[5] += f;
        h[6] += g;
        h[7] += hh;
    }

    return ((uint64_t)h[0] << 32) | (uint64_t)h[1];
}

/* -------------------------------------------------------------------------
 * Minimal read-only PE32+ parser & FSR 4.1 InitializerBuffer discovery
 * ------------------------------------------------------------------------- */

typedef struct PeSection {
    uint32_t virtual_size;
    uint32_t virtual_addr;
    uint32_t raw_size;
    uint32_t raw_ptr;
    uint32_t characteristics;
} PeSection;

typedef struct PeView {
    const uint8_t *data;
    size_t         size;
    uint64_t       image_base;
    PeSection      sections[PE_MAX_SECTIONS];
    uint32_t       section_count;
} PeView;

typedef struct DiscoveredModel {
    Fsr4ProviderKind provider;
    size_t           preset_off[REAL_FSR4_PRESET_COUNT];
    uint32_t         preset_sz[REAL_FSR4_PRESET_COUNT];
} DiscoveredModel;

static bool pe_parse(const uint8_t *data, size_t size, PeView *out) {
    memset(out, 0, sizeof(*out));
    if (!data || size < 0x40U || data[0] != 'M' || data[1] != 'Z') {
        return false;
    }
    uint32_t pe_off = read_u32_le(data + 0x3CU);
    if (pe_off > size || size - pe_off < 24U) {
        return false;
    }
    if (memcmp(data + pe_off, "PE\0\0", 4U) != 0) {
        return false;
    }
    uint16_t num_sections = read_u16_le(data + pe_off + 6U);
    uint16_t opt_size = read_u16_le(data + pe_off + 20U);
    size_t opt_off = (size_t)pe_off + 24U;
    if (opt_size < 2U || opt_off > size || opt_size > size - opt_off) {
        return false;
    }

    uint16_t magic = read_u16_le(data + opt_off);
    if (magic == PE32_PLUS_MAGIC && opt_size >= 32U) {
        out->image_base = read_u64_le(data + opt_off + 24U);
    }

    size_t sec_off = opt_off + opt_size;
    uint32_t count = num_sections;
    if (count > PE_MAX_SECTIONS) {
        count = PE_MAX_SECTIONS;
    }
    out->data = data;
    out->size = size;
    for (uint32_t i = 0; i < count; ++i) {
        size_t e = sec_off + (size_t)i * 40U;
        if (e > size || size - e < 40U) {
            break;
        }
        PeSection *s = &out->sections[out->section_count++];
        s->virtual_size = read_u32_le(data + e + 8U);
        s->virtual_addr = read_u32_le(data + e + 12U);
        s->raw_size = read_u32_le(data + e + 16U);
        s->raw_ptr = read_u32_le(data + e + 20U);
        s->characteristics = read_u32_le(data + e + 36U);
    }
    return out->section_count > 0U;
}

static bool pe_rva_to_offset(const PeView *pe, uint32_t rva, size_t *out_off) {
    for (uint32_t i = 0; i < pe->section_count; ++i) {
        const PeSection *s = &pe->sections[i];
        uint32_t span = (s->virtual_size > s->raw_size) ? s->virtual_size : s->raw_size;
        if (rva >= s->virtual_addr && (rva - s->virtual_addr) < span) {
            size_t off = (size_t)s->raw_ptr + (size_t)(rva - s->virtual_addr);
            if (off <= pe->size) {
                *out_off = off;
                return true;
            }
        }
    }
    return false;
}

static bool pe_offset_to_rva(const PeView *pe, size_t file_off, uint32_t *out_rva) {
    for (uint32_t i = 0; i < pe->section_count; ++i) {
        const PeSection *s = &pe->sections[i];
        if (file_off >= (size_t)s->raw_ptr && (file_off - (size_t)s->raw_ptr) < (size_t)s->raw_size) {
            *out_rva = s->virtual_addr + (uint32_t)(file_off - (size_t)s->raw_ptr);
            return true;
        }
    }
    return false;
}

static const PeSection *pe_section_for_rva(const PeView *pe, uint32_t rva) {
    for (uint32_t i = 0; i < pe->section_count; ++i) {
        const PeSection *s = &pe->sections[i];
        uint32_t span = (s->virtual_size > s->raw_size) ? s->virtual_size : s->raw_size;
        if (rva >= s->virtual_addr && (rva - s->virtual_addr) < span) {
            return s;
        }
    }
    return NULL;
}

static bool is_known_full_blob_size(uint32_t sz) {
    return sz == REAL_FSR4_FULL_USED_SIZE || sz == REAL_FSR4_FULL_ALLOC_SIZE;
}

/* Verify whether [blob .. blob + sz) matches a real full 3-scale FSR 4.1 InitializerBuffer. */
static Fsr4ProviderKind validate_full_fsr4_blob_signature(const uint8_t *blob, size_t sz) {
    if (!blob || (sz != REAL_FSR4_FULL_USED_SIZE && sz != REAL_FSR4_FULL_ALLOC_SIZE)) {
        return FSR4_PROV_NONE;
    }

    /* Stem weights [0..1024): FP16 [KH=2, Cout=16, KW=2, Cin_pad=8], ch7 zero-padded. */
    float max_stem = 0.0f;
    float max_ch7 = 0.0f;
    for (size_t i = 0; i < 512U; ++i) {
        uint16_t h = read_u16_le(blob + i * 2U);
        if (!f16_is_finite(h)) {
            return FSR4_PROV_NONE;
        }
        float v = fabsf(f16_to_f32(h));
        if (v > max_stem) {
            max_stem = v;
        }
        if ((i & 7U) == 7U && v > max_ch7) {
            max_ch7 = v;
        }
    }
    if (!(max_stem > 1e-4f && max_stem < 32.0f) || max_ch7 > 1e-4f) {
        return FSR4_PROV_NONE;
    }

    /* Stem bias [1024..1088): 16x IEEE FP32. */
    float max_sb = 0.0f;
    for (size_t i = 0; i < 16U; ++i) {
        float b = read_f32_le(blob + 1024U + i * 4U);
        if (!isfinite(b)) {
            return FSR4_PROV_NONE;
        }
        float ab = fabsf(b);
        if (ab > max_sb) {
            max_sb = ab;
        }
    }
    if (!(max_sb < 64.0f)) {
        return FSR4_PROV_NONE;
    }

    /* Distinguish FP8 (FP32 bias) vs INT8 (INT32 bias) at enc1.b0.c3x3.bias [3456..3520). */
    bool all_f32_finite = true;
    float max_f32 = 0.0f;
    int64_t max_i32 = 0;
    for (size_t i = 0; i < 16U; ++i) {
        const uint8_t *p = blob + 3456U + i * 4U;
        float bf = read_f32_le(p);
        int32_t bi = read_i32_le(p);
        if (!isfinite(bf)) {
            all_f32_finite = false;
        } else {
            float ab = fabsf(bf);
            if (ab > max_f32) {
                max_f32 = ab;
            }
        }
        int64_t ai = (bi < 0) ? -(int64_t)bi : (int64_t)bi;
        if (ai > max_i32) {
            max_i32 = ai;
        }
    }

    if (all_f32_finite && max_f32 > 1e-5f && max_f32 < 64.0f && max_i32 > 1000000LL) {
        return FSR4_PROV_FP8;
    }
    if (max_i32 < 1000000LL) {
        return FSR4_PROV_INT8;
    }
    return FSR4_PROV_NONE;
}

static void scan_case_block(
    const PeView *pe,
    size_t start_off,
    size_t limit,
    bool *has_blob_off,
    size_t *blob_off,
    bool *has_blob_sz,
    uint32_t *blob_sz,
    bool *has_jmp,
    size_t *jmp_target)
{
    size_t end_off = (start_off + limit < pe->size) ? (start_off + limit) : pe->size;
    size_t p = start_off;

    while (p < end_off) {
        uint8_t b0 = pe->data[p];
        if (b0 == 0xC3U || b0 == 0xCCU) {
            break;
        }
        /* lea r64, [rip + rel32]: 48/4C 8D modrm(mod=0,rm=5) rel32 */
        if (p + 7U <= end_off && (b0 == 0x48U || b0 == 0x4CU) && pe->data[p + 1U] == 0x8DU) {
            uint8_t modrm = pe->data[p + 2U];
            if ((modrm & 0xC7U) == 0x05U) {
                int32_t rel32 = read_i32_le(pe->data + p + 3U);
                uint32_t cur_rva = 0U;
                if (pe_offset_to_rva(pe, p, &cur_rva)) {
                    uint32_t target_rva = (uint32_t)((int64_t)cur_rva + 7LL + (int64_t)rel32);
                    const PeSection *sec = pe_section_for_rva(pe, target_rva);
                    if (sec && (sec->characteristics & PE_IMAGE_SCN_MEM_EXECUTE) == 0U) {
                        size_t t_off = 0U;
                        if (pe_rva_to_offset(pe, target_rva, &t_off) && !(*has_blob_off)) {
                            *has_blob_off = true;
                            *blob_off = t_off;
                        }
                    }
                }
                p += 7U;
                continue;
            }
        }
        /* mov reg, imm32 */
        if (p + 5U <= end_off && b0 >= 0xB8U && b0 <= 0xBFU) {
            uint32_t imm = read_u32_le(pe->data + p + 1U);
            if (is_known_full_blob_size(imm)) {
                *has_blob_sz = true;
                *blob_sz = imm;
                p += 5U;
                continue;
            }
        }
        /* REX + mov reg, imm32 */
        if (p + 6U <= end_off && (b0 == 0x41U || b0 == 0x48U || b0 == 0x49U) &&
            pe->data[p + 1U] >= 0xB8U && pe->data[p + 1U] <= 0xBFU) {
            uint32_t imm = read_u32_le(pe->data + p + 2U);
            if (is_known_full_blob_size(imm)) {
                *has_blob_sz = true;
                *blob_sz = imm;
                p += 6U;
                continue;
            }
        }
        /* mov r/m, imm32 (optional REX + C7 modrm ... imm32) */
        if (p + 6U <= end_off &&
            (b0 == 0xC7U || (b0 >= 0x40U && b0 <= 0x4FU && pe->data[p + 1U] == 0xC7U))) {
            size_t op_pos = (b0 == 0xC7U) ? p : (p + 1U);
            if (op_pos + 2U < end_off) {
                uint8_t modrm = pe->data[op_pos + 1U];
                if ((modrm & 0x38U) == 0U) {
                    uint8_t mod = (modrm >> 6) & 3U;
                    uint8_t rm = modrm & 7U;
                    size_t imm_pos = op_pos + 2U;
                    if (mod != 3U && rm == 4U) {
                        imm_pos += 1U;
                    }
                    if (mod == 0U && rm == 5U) {
                        imm_pos += 4U;
                    } else if (mod == 1U) {
                        imm_pos += 1U;
                    } else if (mod == 2U) {
                        imm_pos += 4U;
                    }
                    if (imm_pos + 4U <= end_off) {
                        uint32_t imm = read_u32_le(pe->data + imm_pos);
                        if (is_known_full_blob_size(imm)) {
                            *has_blob_sz = true;
                            *blob_sz = imm;
                            p = imm_pos + 4U;
                            continue;
                        }
                    }
                }
            }
        }
        /* Tail-merge unconditional jmp */
        if (b0 == 0xEBU && p + 2U <= end_off && !(*has_jmp)) {
            int8_t rel8 = (int8_t)pe->data[p + 1U];
            int64_t tgt = (int64_t)p + 2LL + (int64_t)rel8;
            if (tgt >= 0 && (size_t)tgt < pe->size) {
                *has_jmp = true;
                *jmp_target = (size_t)tgt;
            }
            break;
        }
        if (b0 == 0xE9U && p + 5U <= end_off && !(*has_jmp)) {
            int32_t rel32 = read_i32_le(pe->data + p + 1U);
            int64_t tgt = (int64_t)p + 5LL + (int64_t)rel32;
            if (tgt >= 0 && (size_t)tgt < pe->size) {
                *has_jmp = true;
                *jmp_target = (size_t)tgt;
            }
            break;
        }
        p++;
    }
}

static bool extract_case_blob_ref(const PeView *pe, size_t case_off, size_t *out_off, uint32_t *out_sz) {
    bool has_off = false, has_sz = false, has_jmp = false;
    size_t blob_off = 0U, jmp_off = 0U;
    uint32_t blob_sz = 0U;

    scan_case_block(pe, case_off, 96U, &has_off, &blob_off, &has_sz, &blob_sz, &has_jmp, &jmp_off);
    if ((!has_off || !has_sz) && has_jmp) {
        bool dummy_jmp = false;
        size_t dummy_tgt = 0U;
        scan_case_block(pe, jmp_off, 64U, &has_off, &blob_off, &has_sz, &blob_sz, &dummy_jmp, &dummy_tgt);
    }

    if (!has_off || !has_sz) {
        return false;
    }
    if (blob_off > pe->size || (size_t)blob_sz > pe->size - blob_off) {
        return false;
    }
    if (validate_full_fsr4_blob_signature(pe->data + blob_off, blob_sz) == FSR4_PROV_NONE) {
        return false;
    }
    *out_off = blob_off;
    *out_sz = blob_sz;
    return true;
}

static bool parse_preset_switch_at(
    const PeView *pe,
    size_t start_off,
    size_t max_scan,
    size_t out_off[REAL_FSR4_PRESET_COUNT],
    uint32_t out_sz[REAL_FSR4_PRESET_COUNT])
{
    size_t end_off = (start_off + max_scan < pe->size) ? (start_off + max_scan) : pe->size;
    for (size_t p = start_off; p + 3U <= end_off; ++p) {
        /* cmp reg32, 5: 83 F8..FF 05 */
        if (pe->data[p] != 0x83U || pe->data[p + 1U] < 0xF8U || pe->data[p + 2U] != 0x05U) {
            continue;
        }
        size_t w_end = (p + 64U < pe->size) ? (p + 64U) : pe->size;
        for (size_t q = p + 3U; q + 7U <= w_end; ++q) {
            if (pe->data[q] != 0x8BU) {
                continue;
            }
            uint8_t modrm = pe->data[q + 1U];
            uint8_t sib = pe->data[q + 2U];
            if ((modrm & 0xC7U) != 0x84U || (sib >> 6) != 2U) {
                continue;
            }
            uint32_t jt_rva = read_u32_le(pe->data + q + 3U);
            size_t jw_start = q + 7U;
            size_t jw_end = (q + 28U < pe->size) ? (q + 28U) : pe->size;
            bool has_ind_jmp = false;
            for (size_t k = jw_start; k + 2U <= jw_end; ++k) {
                if (pe->data[k] == 0xFFU && pe->data[k + 1U] >= 0xE0U && pe->data[k + 1U] <= 0xE7U) {
                    has_ind_jmp = true;
                    break;
                }
            }
            if (!has_ind_jmp) {
                continue;
            }
            size_t jt_off = 0U;
            if (!pe_rva_to_offset(pe, jt_rva, &jt_off) || jt_off > pe->size || pe->size - jt_off < 24U) {
                continue;
            }
            bool ok = true;
            for (uint32_t pi = 0U; pi < REAL_FSR4_PRESET_COUNT; ++pi) {
                uint32_t c_rva = read_u32_le(pe->data + jt_off + (size_t)pi * 4U);
                size_t c_off = 0U;
                if (!pe_rva_to_offset(pe, c_rva, &c_off) ||
                    !extract_case_blob_ref(pe, c_off, &out_off[pi], &out_sz[pi])) {
                    ok = false;
                    break;
                }
            }
            if (ok) {
                return true;
            }
        }
    }
    return false;
}

static bool discover_best_full_model(const PeView *pe, DiscoveredModel *out_best) {
    memset(out_best, 0, sizeof(*out_best));

    /* 1. MSVC x64 RTTI vtable discovery (Fsr4UpscalerModel > Fsr4Int8UpscalerModel > Fsr4Int8navi2UpscalerModel) */
    static const struct {
        Fsr4ProviderKind prov;
        const char      *rtti_name;
    } k_rtti_models[3] = {
        { FSR4_PROV_FP8,        ".?AVFsr4UpscalerModel@@"          },
        { FSR4_PROV_INT8,       ".?AVFsr4Int8UpscalerModel@@"      },
        { FSR4_PROV_INT8_RDNA2, ".?AVFsr4Int8navi2UpscalerModel@@" },
    };

    if (pe->image_base != 0ULL) {
        for (size_t mi = 0; mi < 3U; ++mi) {
            if (k_rtti_models[mi].prov <= out_best->provider) {
                continue;
            }
            size_t needle_len = strlen(k_rtti_models[mi].rtti_name) + 1U;
            const uint8_t *name_ptr = (const uint8_t *)memmem(
                pe->data, pe->size, k_rtti_models[mi].rtti_name, needle_len);
            if (!name_ptr) {
                continue;
            }
            size_t name_off = (size_t)(name_ptr - pe->data);
            uint32_t name_rva = 0U;
            if (!pe_offset_to_rva(pe, name_off, &name_rva) || name_rva < 16U) {
                continue;
            }
            uint32_t td_rva = name_rva - 16U;
            uint8_t col_pat[16];
            uint32_t col_words[4] = { 1U, 0U, 0U, td_rva };
            for (int wi = 0; wi < 4; ++wi) {
                col_pat[wi * 4 + 0] = (uint8_t)(col_words[wi] & 0xFFU);
                col_pat[wi * 4 + 1] = (uint8_t)((col_words[wi] >> 8) & 0xFFU);
                col_pat[wi * 4 + 2] = (uint8_t)((col_words[wi] >> 16) & 0xFFU);
                col_pat[wi * 4 + 3] = (uint8_t)((col_words[wi] >> 24) & 0xFFU);
            }

            bool resolved = false;
            for (uint32_t si = 0; si < pe->section_count && !resolved; ++si) {
                const PeSection *sec = &pe->sections[si];
                if ((sec->characteristics & PE_IMAGE_SCN_MEM_EXECUTE) != 0U || sec->raw_size == 0U) {
                    continue;
                }
                if ((size_t)sec->raw_ptr >= pe->size) {
                    continue;
                }
                size_t sec_end = ((size_t)sec->raw_ptr + (size_t)sec->raw_size <= pe->size)
                                     ? ((size_t)sec->raw_ptr + (size_t)sec->raw_size)
                                     : pe->size;
                size_t pos = sec->raw_ptr;
                while (pos + 24U <= sec_end && !resolved) {
                    const uint8_t *hit = (const uint8_t *)memmem(
                        pe->data + pos, sec_end - pos, col_pat, sizeof(col_pat));
                    if (!hit) {
                        break;
                    }
                    size_t col_off = (size_t)(hit - pe->data);
                    pos = col_off + 4U;
                    if (col_off + 24U > sec_end) {
                        break;
                    }
                    uint32_t col_rva = 0U;
                    if (!pe_offset_to_rva(pe, col_off, &col_rva)) {
                        continue;
                    }
                    uint32_t self_rva = read_u32_le(pe->data + col_off + 20U);
                    if (self_rva != col_rva) {
                        continue;
                    }

                    uint64_t col_va = pe->image_base + (uint64_t)col_rva;
                    uint8_t col_va_bytes[8];
                    for (int bi = 0; bi < 8; ++bi) {
                        col_va_bytes[bi] = (uint8_t)((col_va >> (bi * 8)) & 0xFFU);
                    }
                    for (uint32_t vsi = 0; vsi < pe->section_count && !resolved; ++vsi) {
                        const PeSection *vsec = &pe->sections[vsi];
                        if ((vsec->characteristics & PE_IMAGE_SCN_MEM_EXECUTE) != 0U || vsec->raw_size == 0U) {
                            continue;
                        }
                        if ((size_t)vsec->raw_ptr >= pe->size) {
                            continue;
                        }
                        size_t ve = ((size_t)vsec->raw_ptr + (size_t)vsec->raw_size <= pe->size)
                                        ? ((size_t)vsec->raw_ptr + (size_t)vsec->raw_size)
                                        : pe->size;
                        size_t vp = vsec->raw_ptr;
                        while (vp + 24U <= ve && !resolved) {
                            const uint8_t *mhit = (const uint8_t *)memmem(
                                pe->data + vp, ve - vp, col_va_bytes, sizeof(col_va_bytes));
                            if (!mhit) {
                                break;
                            }
                            size_t meta_off = (size_t)(mhit - pe->data);
                            vp = meta_off + 8U;
                            if (meta_off + 24U > ve) {
                                break;
                            }
                            uint64_t v1_va = read_u64_le(pe->data + meta_off + 16U);
                            if (v1_va <= pe->image_base || (v1_va - pe->image_base) > 0xFFFFFFFFULL) {
                                continue;
                            }
                            size_t v1_off = 0U;
                            if (!pe_rva_to_offset(pe, (uint32_t)(v1_va - pe->image_base), &v1_off)) {
                                continue;
                            }
                            size_t po[REAL_FSR4_PRESET_COUNT];
                            uint32_t ps[REAL_FSR4_PRESET_COUNT];
                            if (parse_preset_switch_at(pe, v1_off, 256U, po, ps)) {
                                out_best->provider = k_rtti_models[mi].prov;
                                memcpy(out_best->preset_off, po, sizeof(po));
                                memcpy(out_best->preset_sz, ps, sizeof(ps));
                                resolved = true;
                            }
                        }
                    }
                }
            }
        }
    }

    if (out_best->provider == FSR4_PROV_FP8) {
        return true;
    }

    /* 2. Fallback `.text` 6-preset switch scanner (supports amdxcffx64.dll and stripped DLLs). */
    for (uint32_t si = 0; si < pe->section_count; ++si) {
        const PeSection *sec = &pe->sections[si];
        if ((sec->characteristics & PE_IMAGE_SCN_MEM_EXECUTE) == 0U || sec->raw_size == 0U) {
            continue;
        }
        if ((size_t)sec->raw_ptr >= pe->size) {
            continue;
        }
        size_t sec_end = ((size_t)sec->raw_ptr + (size_t)sec->raw_size <= pe->size)
                             ? ((size_t)sec->raw_ptr + (size_t)sec->raw_size)
                             : pe->size;
        size_t pos = sec->raw_ptr;
        while (pos + 3U <= sec_end) {
            const uint8_t *hit = (const uint8_t *)memchr(pe->data + pos, 0x83, sec_end - pos);
            if (!hit) {
                break;
            }
            size_t idx = (size_t)(hit - pe->data);
            pos = idx + 1U;
            if (idx + 3U > sec_end) {
                break;
            }
            if (pe->data[idx + 1U] >= 0xF8U && pe->data[idx + 2U] == 0x05U) {
                size_t po[REAL_FSR4_PRESET_COUNT];
                uint32_t ps[REAL_FSR4_PRESET_COUNT];
                if (!parse_preset_switch_at(pe, idx, 16U, po, ps)) {
                    continue;
                }
                Fsr4ProviderKind prov = validate_full_fsr4_blob_signature(pe->data + po[0], ps[0]);
                if (prov > out_best->provider) {
                    out_best->provider = prov;
                    memcpy(out_best->preset_off, po, sizeof(po));
                    memcpy(out_best->preset_sz, ps, sizeof(ps));
                    if (out_best->provider == FSR4_PROV_FP8) {
                        return true;
                    }
                }
            }
        }
    }

    return out_best->provider != FSR4_PROV_NONE;
}

/* -------------------------------------------------------------------------
 * InitializerBuffer -> canonical 39-layer .fsr4w payload conversion
 * ------------------------------------------------------------------------- */

static bool pack_initializer_blob_to_fsr4w(
    const uint8_t *blob,
    size_t blob_sz,
    Fsr4ProviderKind prov,
    uint32_t preset,
    uint16_t *out_f16)
{
    if (!blob || blob_sz < REAL_FSR4_FULL_USED_SIZE || !out_f16) {
        return false;
    }

    bool is_fp8 = (prov == FSR4_PROV_FP8);
    size_t cursor = 0U;

    /* Layer 0: stem (28 -> 16)
     * InitializerBuffer [0..1024): FP16 [KH=2, Cout=16, KW=2, Cin_pad=8]
     * Canonical .fsr4w: [Cout=16, Cin=7, KH=2, KW=2] flattened to [16, 28]. */
    for (uint32_t co = 0U; co < 16U; ++co) {
        for (uint32_t ci = 0U; ci < 7U; ++ci) {
            for (uint32_t ky = 0U; ky < 2U; ++ky) {
                for (uint32_t kx = 0U; kx < 2U; ++kx) {
                    size_t src_idx = (((size_t)ky * 16U + co) * 2U + kx) * 8U + ci;
                    uint16_t h = read_u16_le(blob + src_idx * 2U);
                    if (!f16_is_finite(h)) {
                        return false;
                    }
                    out_f16[cursor++] = h;
                }
            }
        }
    }
    /* Stem bias [1024..1088): 16x FP32 -> IEEE FP16 */
    for (uint32_t co = 0U; co < 16U; ++co) {
        float bf = read_f32_le(blob + 1024U + (size_t)co * 4U);
        if (!isfinite(bf) || fabsf(bf) > 65504.0f) {
            return false;
        }
        out_f16[cursor++] = f32_to_f16_rne(bf);
    }

    /* Layers 1..38: quantized U-Net convolutions and biases */
    for (size_t li = 0; li < 38U; ++li) {
        const Fsr4RealLayerSpec *sp = &k_full_layers[li];
        size_t n_w = (size_t)sp->kh * sp->kw * sp->cout * sp->cin_per_g;
        size_t n_b_bytes = (size_t)sp->cout * 4U;
        if ((size_t)sp->w_off > blob_sz || n_w > blob_sz - (size_t)sp->w_off ||
            (size_t)sp->b_off > blob_sz || n_b_bytes > blob_sz - (size_t)sp->b_off) {
            return false;
        }

        const uint8_t *w_raw = blob + sp->w_off;
        const uint8_t *b_raw = blob + sp->b_off;
        uint8_t w_exp = (preset == 5U) ? sp->w_exp_p5 : sp->w_exp_p04;
        uint8_t b_exp = (preset == 5U) ? sp->b_exp_p5 : sp->b_exp_p04;
        float w_scale = ldexpf(1.0f, -(int)w_exp);
        float b_scale = ldexpf(1.0f, -(int)b_exp);
        bool tiled = is_fp8 && (sp->fp8_wmma_tiled != 0U);
        uint32_t it = sp->cin_per_g / 16U;

        if (sp->is_head) {
            /* Head: [Cout=8, KH=2, KW=2, Cin=16] flattened to [32, 16] */
            for (uint32_t co = 0U; co < sp->cout; ++co) {
                for (uint32_t ky = 0U; ky < sp->kh; ++ky) {
                    for (uint32_t kx = 0U; kx < sp->kw; ++kx) {
                        for (uint32_t ci = 0U; ci < sp->cin_per_g; ++ci) {
                            size_t raw_idx = (((size_t)ky * sp->kw + kx) * sp->cout + co) * sp->cin_per_g + ci;
                            float fv = 0.0f;
                            if (is_fp8) {
                                if (!fp8_e4m3fn_to_f32(w_raw[raw_idx], &fv)) {
                                    return false;
                                }
                            } else {
                                fv = (float)(int8_t)w_raw[raw_idx] * w_scale;
                            }
                            if (!isfinite(fv) || fabsf(fv) > 65504.0f) {
                                return false;
                            }
                            out_f16[cursor++] = f32_to_f16_rne(fv);
                        }
                    }
                }
            }
        } else {
            /* All other layers (including down12, down23, up32, up21): [Cout, Cin_per_g, KH, KW] */
            for (uint32_t co = 0U; co < sp->cout; ++co) {
                uint32_t ot_i = co >> 4;
                uint32_t o_rem = co & 15U;
                for (uint32_t ci = 0U; ci < sp->cin_per_g; ++ci) {
                    uint32_t it_i = ci >> 4;
                    uint32_t i_rem = ci & 15U;
                    for (uint32_t ky = 0U; ky < sp->kh; ++ky) {
                        for (uint32_t kx = 0U; kx < sp->kw; ++kx) {
                            size_t raw_idx = 0U;
                            if (tiled) {
                                raw_idx = ((((((size_t)ot_i * it + it_i) * sp->kh + ky) * sp->kw + kx) * 16U +
                                            o_rem) * 16U) + i_rem;
                            } else {
                                raw_idx = (((size_t)ky * sp->kw + kx) * sp->cout + co) * sp->cin_per_g + ci;
                            }
                            float fv = 0.0f;
                            if (is_fp8) {
                                if (!fp8_e4m3fn_to_f32(w_raw[raw_idx], &fv)) {
                                    return false;
                                }
                            } else {
                                fv = (float)(int8_t)w_raw[raw_idx] * w_scale;
                            }
                            if (!isfinite(fv) || fabsf(fv) > 65504.0f) {
                                return false;
                            }
                            out_f16[cursor++] = f32_to_f16_rne(fv);
                        }
                    }
                }
            }
        }

        /* Bias: replicated x4 for up32, up21, and head; [Cout] otherwise */
        uint32_t b_rep = (sp->is_up || sp->is_head) ? 4U : 1U;
        for (uint32_t co = 0U; co < sp->cout; ++co) {
            float bv = 0.0f;
            if (is_fp8) {
                bv = read_f32_le(b_raw + (size_t)co * 4U);
            } else {
                bv = (float)read_i32_le(b_raw + (size_t)co * 4U) * b_scale;
            }
            if (!isfinite(bv) || fabsf(bv) > 65504.0f) {
                return false;
            }
            uint16_t bh = f32_to_f16_rne(bv);
            for (uint32_t r = 0U; r < b_rep; ++r) {
                out_f16[cursor++] = bh;
            }
        }
    }

    return cursor == FSR4W_TOTAL_F16_ELEMS;
}

/* -------------------------------------------------------------------------
 * Atomic directory/file write helpers
 * ------------------------------------------------------------------------- */

static int mkdir_p(const char *dir_path) {
    if (!dir_path || dir_path[0] == '\0') {
        return -EINVAL;
    }
    char tmp[512];
    int n = snprintf(tmp, sizeof(tmp), "%s", dir_path);
    if (n <= 0 || (size_t)n >= sizeof(tmp)) {
        return -ENAMETOOLONG;
    }
    for (char *p = tmp + 1; *p != '\0'; ++p) {
        if (*p == '/') {
            *p = '\0';
            if (mkdir(tmp, 0755) != 0 && errno != EEXIST) {
                return -errno;
            }
            *p = '/';
        }
    }
    if (mkdir(tmp, 0755) != 0 && errno != EEXIST) {
        return -errno;
    }
    return 0;
}

static int mkdir_parent_of_file(const char *file_path) {
    const char *slash = strrchr(file_path, '/');
    if (!slash || slash == file_path) {
        return 0;
    }
    size_t dir_len = (size_t)(slash - file_path);
    if (dir_len >= 512U) {
        return -ENAMETOOLONG;
    }
    char dir[512];
    memcpy(dir, file_path, dir_len);
    dir[dir_len] = '\0';
    return mkdir_p(dir);
}

static int write_fsr4w_atomic(const uint16_t *payload_f16, const char *dst_path) {
    int err = mkdir_parent_of_file(dst_path);
    if (err != 0) {
        return err;
    }

    Fsr4WeightsCacheHdr hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, FSR4W_MAGIC_STR, 8U);
    hdr.version = FSR4W_VERSION;
    hdr.layer_count = FSR4W_LAYER_COUNT;
    hdr.total_f16_elems = FSR4W_TOTAL_F16_ELEMS;
    hdr.fnv1a_32 = fnv1a_32(payload_f16, FSR4W_PAYLOAD_BYTES);

    static uint32_t s_tmp_seq = 0U;
    uint32_t seq = ++s_tmp_seq;
    char tmp_path[576];
    int n = snprintf(tmp_path, sizeof(tmp_path), "%s.tmp.%ld.%u",
                     dst_path, (long)getpid(), seq);
    if (n <= 0 || (size_t)n >= sizeof(tmp_path)) {
        return -ENAMETOOLONG;
    }

    FILE *fp = fopen(tmp_path, "wb");
    if (!fp) {
        return -errno;
    }
    bool ok = (fwrite(&hdr, 1U, sizeof(hdr), fp) == sizeof(hdr)) &&
              (fwrite(payload_f16, 1U, FSR4W_PAYLOAD_BYTES, fp) == FSR4W_PAYLOAD_BYTES) &&
              (fflush(fp) == 0);
    if (fclose(fp) != 0) {
        ok = false;
    }
    if (!ok) {
        int saved = errno ? errno : EIO;
        unlink(tmp_path);
        return -saved;
    }
    if (rename(tmp_path, dst_path) != 0) {
        int saved = errno ? errno : EIO;
        unlink(tmp_path);
        return -saved;
    }
    return 0;
}

/* -------------------------------------------------------------------------
 * Single-file extraction helper (mmap-backed, zero heap bloat)
 * ------------------------------------------------------------------------- */

static int extract_from_dll_view(
    const uint8_t *data,
    size_t size,
    uint32_t preset,
    const char *out_fsr4w_path,
    Fsr4ProviderKind *out_prov)
{
    if (preset >= REAL_FSR4_PRESET_COUNT) {
        return -EINVAL;
    }
    PeView pe;
    if (!pe_parse(data, size, &pe)) {
        return -ENOEXEC;
    }

    DiscoveredModel model;
    if (!discover_best_full_model(&pe, &model)) {
        return -ENOENT;
    }

    size_t off = model.preset_off[preset];
    uint32_t sz = model.preset_sz[preset];
    if (off > size || (size_t)sz > size - off) {
        return -EIO;
    }

    uint16_t *payload = (uint16_t *)malloc(FSR4W_PAYLOAD_BYTES);
    if (!payload) {
        return -ENOMEM;
    }

    bool packed = pack_initializer_blob_to_fsr4w(data + off, sz, model.provider, preset, payload);
    if (!packed) {
        free(payload);
        return -EINVAL;
    }

    int err = write_fsr4w_atomic(payload, out_fsr4w_path);
    free(payload);
    if (err == 0 && out_prov) {
        *out_prov = model.provider;
    }
    return err;
}

static bool mmap_readonly_file(const char *path, const uint8_t **out_data, size_t *out_size) {
    *out_data = NULL;
    *out_size = 0U;

    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return false;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) ||
        st.st_size < (off_t)REAL_FSR4_FULL_USED_SIZE ||
        (uint64_t)st.st_size > MAX_DLL_FILE_BYTES) {
        close(fd);
        return false;
    }
    size_t sz = (size_t)st.st_size;
    void *mapped = mmap(NULL, sz, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (mapped == MAP_FAILED) {
        return false;
    }
    *out_data = (const uint8_t *)mapped;
    *out_size = sz;
    return true;
}

int fsr4_dll_extract_file_to_fsr4w(
    const char *dll_path,
    uint32_t preset,
    const char *out_fsr4w_path)
{
    if (!dll_path || dll_path[0] == '\0' || !out_fsr4w_path || out_fsr4w_path[0] == '\0' ||
        preset >= REAL_FSR4_PRESET_COUNT) {
        return -EINVAL;
    }

    const uint8_t *data = NULL;
    size_t size = 0U;
    if (!mmap_readonly_file(dll_path, &data, &size)) {
        return -ENOENT;
    }

    int err = extract_from_dll_view(data, size, preset, out_fsr4w_path, NULL);
    munmap((void *)(uintptr_t)data, size);
    return err;
}

/* -------------------------------------------------------------------------
 * Runtime AMD FSR 4 DLL auto-discovery (/proc/self/maps, /proc/self/fd, dirs)
 * ------------------------------------------------------------------------- */

static bool contains_nocase(const char *haystack, const char *needle) {
    if (!haystack || !needle || needle[0] == '\0') {
        return false;
    }
    size_t nlen = strlen(needle);
    for (const char *p = haystack; *p != '\0'; ++p) {
        size_t i = 0U;
        while (i < nlen && p[i] != '\0' &&
               tolower((unsigned char)p[i]) == tolower((unsigned char)needle[i])) {
            ++i;
        }
        if (i == nlen) {
            return true;
        }
    }
    return false;
}

static bool has_suffix_nocase(const char *s, const char *suffix) {
    size_t slen = strlen(s);
    size_t suflen = strlen(suffix);
    if (slen < suflen) {
        return false;
    }
    return strcasecmp(s + slen - suflen, suffix) == 0;
}

static bool is_fsr4_dll_basename(const char *base) {
    if (!base || base[0] == '\0' || !has_suffix_nocase(base, ".dll")) {
        return false;
    }
    if (strcasecmp(base, "amdxcffx64.dll") == 0 ||
        strcasecmp(base, "amd_fidelityfx_upscaler_dx12.dll") == 0 ||
        strcasecmp(base, "amd_fidelityfx_dx12.dll") == 0 ||
        strcasecmp(base, "amd_fidelityfx_upscaler_vk.dll") == 0 ||
        strcasecmp(base, "amd_fidelityfx_vk.dll") == 0) {
        return true;
    }
    if (contains_nocase(base, "fsr4") || contains_nocase(base, "fidelityfx_upscaler")) {
        return true;
    }
    return false;
}

typedef struct CandidateList {
    char     paths[MAX_CANDIDATE_PATHS][512];
    uint32_t count;
    char     dirs[MAX_CANDIDATE_DIRS][512];
    uint32_t dir_count;
} CandidateList;

static bool path_is_readable_reg(const char *path) {
    struct stat st;
    return path && path[0] != '\0' && stat(path, &st) == 0 &&
           S_ISREG(st.st_mode) && access(path, R_OK) == 0;
}

static void cand_add_path(CandidateList *cl, const char *path) {
    if (!path || path[0] == '\0' || cl->count >= MAX_CANDIDATE_PATHS) {
        return;
    }
    if (!path_is_readable_reg(path)) {
        return;
    }
    for (uint32_t i = 0; i < cl->count; ++i) {
        if (strcmp(cl->paths[i], path) == 0) {
            return;
        }
    }
    int n = snprintf(cl->paths[cl->count], sizeof(cl->paths[0]), "%s", path);
    if (n > 0 && (size_t)n < sizeof(cl->paths[0])) {
        cl->count++;
    }
}

static void cand_add_dir_of_path(CandidateList *cl, const char *file_path) {
    if (!file_path || cl->dir_count >= MAX_CANDIDATE_DIRS) {
        return;
    }
    const char *slash = strrchr(file_path, '/');
    if (!slash || slash == file_path) {
        return;
    }
    size_t len = (size_t)(slash - file_path);
    if (len >= sizeof(cl->dirs[0])) {
        return;
    }
    char dir[512];
    memcpy(dir, file_path, len);
    dir[len] = '\0';
    for (uint32_t i = 0; i < cl->dir_count; ++i) {
        if (strcmp(cl->dirs[i], dir) == 0) {
            return;
        }
    }
    memcpy(cl->dirs[cl->dir_count++], dir, len + 1U);
}

static void cand_add_dir(CandidateList *cl, const char *dir) {
    if (!dir || dir[0] == '\0' || cl->dir_count >= MAX_CANDIDATE_DIRS) {
        return;
    }
    for (uint32_t i = 0; i < cl->dir_count; ++i) {
        if (strcmp(cl->dirs[i], dir) == 0) {
            return;
        }
    }
    int n = snprintf(cl->dirs[cl->dir_count], sizeof(cl->dirs[0]), "%s", dir);
    if (n > 0 && (size_t)n < sizeof(cl->dirs[0])) {
        cl->dir_count++;
    }
}

static void scan_proc_maps(CandidateList *cl) {
    FILE *fp = fopen("/proc/self/maps", "r");
    if (!fp) {
        return;
    }
    char line[1024];
    while (fgets(line, (int)sizeof(line), fp) != NULL) {
        /* Format: addr perms offset dev inode pathname */
        char *p = strchr(line, '/');
        if (!p) {
            continue;
        }
        size_t len = strlen(p);
        while (len > 0U && (p[len - 1U] == '\n' || p[len - 1U] == '\r')) {
            p[--len] = '\0';
        }
        const char *del_suffix = " (deleted)";
        size_t del_len = strlen(del_suffix);
        if (len > del_len && strcmp(p + len - del_len, del_suffix) == 0) {
            continue;
        }
        const char *base = strrchr(p, '/');
        base = base ? (base + 1) : p;
        if (is_fsr4_dll_basename(base)) {
            cand_add_path(cl, p);
        } else if (has_suffix_nocase(base, ".dll") || has_suffix_nocase(base, ".exe")) {
            cand_add_dir_of_path(cl, p);
        }
    }
    fclose(fp);
}

static void scan_proc_fds(CandidateList *cl) {
    DIR *d = opendir("/proc/self/fd");
    if (!d) {
        return;
    }
    struct dirent *ent;
    while ((ent = readdir(d)) != NULL) {
        if (ent->d_name[0] == '.') {
            continue;
        }
        char link_path[64];
        int n = snprintf(link_path, sizeof(link_path), "/proc/self/fd/%s", ent->d_name);
        if (n <= 0 || (size_t)n >= sizeof(link_path)) {
            continue;
        }
        char target[512];
        ssize_t rlen = readlink(link_path, target, sizeof(target) - 1U);
        if (rlen <= 0) {
            continue;
        }
        target[rlen] = '\0';
        const char *base = strrchr(target, '/');
        base = base ? (base + 1) : target;
        if (is_fsr4_dll_basename(base)) {
            cand_add_path(cl, target);
        }
    }
    closedir(d);
}

static void scan_candidate_dirs(CandidateList *cl) {
    for (uint32_t i = 0; i < cl->dir_count && cl->count < MAX_CANDIDATE_PATHS; ++i) {
        DIR *d = opendir(cl->dirs[i]);
        if (!d) {
            continue;
        }
        struct dirent *ent;
        while ((ent = readdir(d)) != NULL && cl->count < MAX_CANDIDATE_PATHS) {
            if (is_fsr4_dll_basename(ent->d_name)) {
                char full[512];
                int n = snprintf(full, sizeof(full), "%s/%s", cl->dirs[i], ent->d_name);
                if (n > 0 && (size_t)n < sizeof(full)) {
                    cand_add_path(cl, full);
                }
            }
        }
        closedir(d);
    }
}

static void collect_dll_candidates(CandidateList *cl) {
    memset(cl, 0, sizeof(*cl));

    const char *env_dll = getenv("AURORA_FSR4_DLL");
    if (env_dll && env_dll[0] != '\0') {
        cand_add_path(cl, env_dll);
    }

    scan_proc_maps(cl);
    scan_proc_fds(cl);

    char cwd[512];
    if (getcwd(cwd, sizeof(cwd)) != NULL) {
        cand_add_dir(cl, cwd);
    }
    char exe_path[512];
    ssize_t exe_len = readlink("/proc/self/exe", exe_path, sizeof(exe_path) - 1U);
    if (exe_len > 0) {
        exe_path[exe_len] = '\0';
        cand_add_dir_of_path(cl, exe_path);
    }

    scan_candidate_dirs(cl);
}

/* -------------------------------------------------------------------------
 * Mutex-guarded auto-extraction with once-per-preset negative cache
 * ------------------------------------------------------------------------- */

static pthread_mutex_t g_extract_lock = PTHREAD_MUTEX_INITIALIZER;
static char            g_neg_cache_dir[384];
static char            g_neg_dll_env[384];
static uint64_t        g_neg_model_hash = 0ULL;
static uint8_t         g_neg_preset_mask = 0U;

void fsr4_dll_extract_reset_cache(void) {
    pthread_mutex_lock(&g_extract_lock);
    g_neg_cache_dir[0] = '\0';
    g_neg_dll_env[0] = '\0';
    g_neg_model_hash = 0ULL;
    g_neg_preset_mask = 0U;
    pthread_mutex_unlock(&g_extract_lock);
}

static const char *provider_name(Fsr4ProviderKind prov) {
    switch (prov) {
    case FSR4_PROV_FP8:        return "fp8";
    case FSR4_PROV_INT8:       return "int8";
    case FSR4_PROV_INT8_RDNA2: return "int8_rdna2";
    default:                   return "unknown";
    }
}

int fsr4_dll_auto_extract_to_cache(
    const char *cache_dir,
    uint64_t model_hash,
    bool has_preset,
    uint32_t preset,
    char *out_path,
    size_t out_path_size)
{
    if (!cache_dir || cache_dir[0] == '\0' || !out_path || out_path_size == 0U) {
        return -EINVAL;
    }

    uint32_t target_preset = (has_preset && preset < REAL_FSR4_PRESET_COUNT) ? preset : 1U;
    uint8_t preset_bit = (uint8_t)(1U << (has_preset ? target_preset : 6U));

    const char *env_dll = getenv("AURORA_FSR4_DLL");
    const char *env_key = (env_dll && env_dll[0] != '\0') ? env_dll : "";

    pthread_mutex_lock(&g_extract_lock);

    if (strcmp(g_neg_cache_dir, cache_dir) != 0 ||
        strcmp(g_neg_dll_env, env_key) != 0 ||
        g_neg_model_hash != model_hash) {
        snprintf(g_neg_cache_dir, sizeof(g_neg_cache_dir), "%s", cache_dir);
        snprintf(g_neg_dll_env, sizeof(g_neg_dll_env), "%s", env_key);
        g_neg_model_hash = model_hash;
        g_neg_preset_mask = 0U;
    } else if ((g_neg_preset_mask & preset_bit) != 0U) {
        pthread_mutex_unlock(&g_extract_lock);
        return -ENOENT;
    }

    char dst_path[512];
    int n = 0;
    if (has_preset) {
        if (model_hash != 0ULL) {
            n = snprintf(dst_path, sizeof(dst_path), "%s/fsr4_%016llx_p%u.fsr4w",
                         cache_dir, (unsigned long long)model_hash, target_preset);
        } else {
            n = snprintf(dst_path, sizeof(dst_path), "%s/fsr4_default_p%u.fsr4w",
                         cache_dir, target_preset);
        }
    } else {
        if (model_hash != 0ULL) {
            n = snprintf(dst_path, sizeof(dst_path), "%s/fsr4_%016llx.fsr4w",
                         cache_dir, (unsigned long long)model_hash);
        } else {
            n = snprintf(dst_path, sizeof(dst_path), "%s/fsr4_default.fsr4w",
                         cache_dir);
        }
    }
    if (n <= 0 || (size_t)n >= sizeof(dst_path)) {
        pthread_mutex_unlock(&g_extract_lock);
        return -ENAMETOOLONG;
    }

    /* Another thread may have finished writing the cache file while we waited for the lock. */
    if (path_is_readable_reg(dst_path)) {
        int out_n = snprintf(out_path, out_path_size, "%s", dst_path);
        pthread_mutex_unlock(&g_extract_lock);
        return (out_n > 0 && (size_t)out_n < out_path_size) ? 0 : -ENAMETOOLONG;
    }

    CandidateList cl;
    collect_dll_candidates(&cl);

    /* If model_hash != 0 and multiple candidates exist, prefer an exact SHA-256 prefix match. */
    int matched_idx = -1;
    if (model_hash != 0ULL && cl.count > 1U) {
        for (uint32_t i = 0; i < cl.count; ++i) {
            const uint8_t *data = NULL;
            size_t size = 0U;
            if (!mmap_readonly_file(cl.paths[i], &data, &size)) {
                continue;
            }
            uint64_t h64 = compute_sha256_prefix64(data, size);
            munmap((void *)(uintptr_t)data, size);
            if (h64 == model_hash) {
                matched_idx = (int)i;
                break;
            }
        }
    }

    int last_err = -ENOENT;
    Fsr4ProviderKind extracted_prov = FSR4_PROV_NONE;
    const char *extracted_src = NULL;

    for (uint32_t pass = 0U; pass < 2U && !extracted_src; ++pass) {
        for (uint32_t i = 0; i < cl.count; ++i) {
            if (pass == 0U && matched_idx >= 0 && (int)i != matched_idx) {
                continue;
            }
            if (pass == 1U && (int)i == matched_idx) {
                continue;
            }
            const uint8_t *data = NULL;
            size_t size = 0U;
            if (!mmap_readonly_file(cl.paths[i], &data, &size)) {
                continue;
            }
            Fsr4ProviderKind prov = FSR4_PROV_NONE;
            int err = extract_from_dll_view(data, size, target_preset, dst_path, &prov);
            munmap((void *)(uintptr_t)data, size);
            if (err == 0) {
                extracted_prov = prov;
                extracted_src = cl.paths[i];
                last_err = 0;
                break;
            }
            last_err = err;
        }
    }

    if (last_err == 0 && extracted_src) {
        int out_n = snprintf(out_path, out_path_size, "%s", dst_path);
        pthread_mutex_unlock(&g_extract_lock);
        if (out_n <= 0 || (size_t)out_n >= out_path_size) {
            return -ENAMETOOLONG;
        }
        layer_log_info("Auto-extracted FSR 4 (%s, preset %u) weights from %s -> %s",
                       provider_name(extracted_prov), target_preset, extracted_src, dst_path);
        return 0;
    }

    g_neg_preset_mask |= preset_bit;
    pthread_mutex_unlock(&g_extract_lock);
    return (last_err != 0) ? last_err : -ENOENT;
}
