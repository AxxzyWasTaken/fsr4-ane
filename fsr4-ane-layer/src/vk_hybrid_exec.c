/* SPDX-License-Identifier: MIT */
#define _GNU_SOURCE

#include "layer_internal.h"
#include "fsr4_dll_extract.h"
#include "vk_postpass_spirv.h"

#include "fsr4_stem_s2d_sampled_spv.h"
#include "fsr4_tile_pack_sampled_spv.h"
#include "fsr4_scratch_unpack_spv.h"
#include "fsr4_scratch_pack_spv.h"
#include "gpu_unet_s1_block_scratch_in_cmat_spv.h"
#include "gpu_unet_s1_block_scratch_out_cmat_spv.h"
#include "gpu_unet_s1_block_head_bda_gpu_cmat_spv.h"
#include "gpu_unet_s1_block_head_bda_ane_cmat_spv.h"
#include "gpu_unet_s1_block_scratch_in_cmat_bda_spv.h"
#include "gpu_unet_s1_block_scratch_out_cmat_bda_spv.h"
#include "gpu_unet_s1_block_head_bda_gpu_cmat_bda_spv.h"
#include "gpu_unet_s1_block_head_bda_ane_cmat_bda_spv.h"
#include "fsr4_ane_head_pack_spv.h"

#include <ctype.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

_Static_assert(ANE_FRAME_SLOTS == HYBRID_FRAME_SLOTS,
               "ANE_FRAME_SLOTS and HYBRID_FRAME_SLOTS must match for cross-route slot tracking");

typedef struct Fsr4ScratchUnpackPC {
    uint32_t s1_w;
    uint32_t s1_h;
    uint32_t dst_w;
    uint32_t dst_h;
    uint32_t strip_y0;
    uint32_t pad_x;
    uint32_t pad_y;
    uint32_t src_row_stride_u32;
    uint32_t src_base_u32;
    uint32_t elem_fmt;
    uint32_t out_mode;
    uint32_t dst_row_stride_f16;
    uint32_t dst_plane_stride_f16;
    uint32_t strip_x0;
    uint32_t _pad1;
    uint32_t _pad2;
} Fsr4ScratchUnpackPC;

typedef struct Fsr4ScratchPackPC {
    uint32_t s1_w;
    uint32_t s1_h;
    uint32_t src_w;
    uint32_t src_h;
    uint32_t src_y_offset;
    uint32_t write_y_begin;
    uint32_t write_y_end;
    uint32_t by_start;
    uint32_t by_end;
    uint32_t bx_end;
    uint32_t pad_x;
    uint32_t pad_y;
    uint32_t dst_row_stride_u32;
    uint32_t dst_base_u32;
    uint32_t src_row_stride_f16;
    uint32_t src_plane_stride_f16;
    uint32_t elem_fmt;
    uint32_t src_mode;
    uint32_t bx_start;
    uint32_t write_x_begin;
    uint32_t write_x_end;
    uint32_t src_x_offset;
} Fsr4ScratchPackPC;

_Static_assert(sizeof(Fsr4ScratchUnpackPC) == 64U, "Fsr4ScratchUnpackPC must be 64 bytes");

typedef struct Fsr4S1BlockHeadBdaPC {
    uint32_t src_w;
    uint32_t src_h;
    uint32_t src_x_off;
    uint32_t src_y_off;
    uint32_t dst_x_off;
    uint32_t dst_y_off;
    uint32_t write_w;
    uint32_t write_h;
    uint32_t full_s1_w;
    uint32_t full_s1_h;
    uint32_t dst_s1_stride;
    uint32_t src_mode;
    uint32_t src_row_stride_f16;
    uint32_t src_plane_stride_f16;
    uint32_t act_type;
    uint32_t flags;
} Fsr4S1BlockHeadBdaPC;

_Static_assert(sizeof(Fsr4S1BlockHeadBdaPC) == 64U, "Fsr4S1BlockHeadBdaPC must be 64 bytes");
_Static_assert(sizeof(Fsr4ScratchPackPC) == 88U, "Fsr4ScratchPackPC must be 88 bytes");

typedef struct Fsr4S1ScratchInPC {
    uint32_t w1;
    uint32_t h1;
    uint32_t s1_w;
    uint32_t s1_h;
    uint32_t strip_y0;
    uint32_t pad_x;
    uint32_t pad_y;
    uint32_t src_row_stride_u32;
    uint32_t src_base_u32;
    uint32_t elem_fmt;
    uint32_t act_type;
    uint32_t flags;
} Fsr4S1ScratchInPC;

typedef struct Fsr4S1ScratchOutPC {
    uint32_t src_w;
    uint32_t src_h;
    uint32_t s1_w;
    uint32_t write_y_end;
    uint32_t by_start;
    uint32_t by_end;
    uint32_t bx_end;
    uint32_t pad_x;
    uint32_t pad_y;
    uint32_t dst_row_stride_u32;
    uint32_t dst_base_u32;
    uint32_t elem_fmt;
    uint32_t act_type;
    uint32_t flags;
    uint32_t _pad0;
    uint32_t _pad1;
} Fsr4S1ScratchOutPC;

_Static_assert(sizeof(Fsr4S1ScratchInPC) == 48U, "Fsr4S1ScratchInPC must be 48 bytes");
_Static_assert(sizeof(Fsr4S1ScratchOutPC) == 64U, "Fsr4S1ScratchOutPC must be 64 bytes");

typedef struct Fsr4S1BlockHeadBda2PC {
    uint64_t src_bda;
    uint64_t w_bda;
    uint64_t dst_bda;
    uint32_t src_w;
    uint32_t src_h;
    uint32_t src_x_off;
    uint32_t src_y_off;
    uint32_t dst_x_off;
    uint32_t dst_y_off;
    uint32_t write_w;
    uint32_t write_h;
    uint32_t full_s1_w;
    uint32_t full_s1_h;
    uint32_t dst_s1_stride;
    uint32_t src_mode;
    uint32_t src_row_stride_f16;
    uint32_t src_plane_stride_f16;
    uint32_t act_type;
    uint32_t flags;
} Fsr4S1BlockHeadBda2PC;

typedef struct Fsr4S1ScratchInBdaPC {
    uint64_t w_bda;
    uint64_t dst_bda;
    uint32_t w1;
    uint32_t h1;
    uint32_t s1_w;
    uint32_t s1_h;
    uint32_t strip_y0;
    uint32_t pad_x;
    uint32_t pad_y;
    uint32_t src_row_stride_u32;
    uint32_t src_base_u32;
    uint32_t elem_fmt;
    uint32_t act_type;
    uint32_t flags;
} Fsr4S1ScratchInBdaPC;

typedef struct Fsr4S1ScratchOutBdaPC {
    uint64_t src_bda;
    uint64_t w_bda;
    uint32_t src_w;
    uint32_t src_h;
    uint32_t s1_w;
    uint32_t write_y_end;
    uint32_t by_start;
    uint32_t by_end;
    uint32_t bx_end;
    uint32_t pad_x;
    uint32_t pad_y;
    uint32_t dst_row_stride_u32;
    uint32_t dst_base_u32;
    uint32_t elem_fmt;
    uint32_t act_type;
    uint32_t flags;
    uint32_t _pad0;
    uint32_t _pad1;
} Fsr4S1ScratchOutBdaPC;

typedef struct Fsr4AneHeadPackPC {
    uint64_t dst_bda;
    uint32_t src_x_off;
    uint32_t src_y_off;
    uint32_t dst_x_off;
    uint32_t dst_y_off;
    uint32_t write_w;
    uint32_t write_h;
    uint32_t dst_s1_stride;
    uint32_t src_row_stride_f16;
    uint32_t src_plane_stride_f16;
    uint32_t _pad0;
} Fsr4AneHeadPackPC;

_Static_assert(sizeof(Fsr4S1BlockHeadBda2PC) == 88U, "Fsr4S1BlockHeadBda2PC must be 88 bytes");
_Static_assert(sizeof(Fsr4S1ScratchInBdaPC) == 64U, "Fsr4S1ScratchInBdaPC must be 64 bytes");
_Static_assert(sizeof(Fsr4S1ScratchOutBdaPC) == 80U, "Fsr4S1ScratchOutBdaPC must be 80 bytes");
_Static_assert(sizeof(Fsr4AneHeadPackPC) == 48U, "Fsr4AneHeadPackPC must be 48 bytes");

/* -------------------------------------------------------------------------
 * Helpers: string matching, GPU core estimation, mode & weights resolution
 * ------------------------------------------------------------------------- */

static bool streq_nocase(const char *a, const char *b) {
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

static bool contains_nocase(const char *haystack, const char *needle) {
    if (!haystack || !needle || needle[0] == '\0') {
        return false;
    }
    size_t nlen = strlen(needle);
    for (const char *p = haystack; *p != '\0'; ++p) {
        size_t i = 0;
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

static bool path_exists_readable(const char *path) {
    struct stat st;
    if (!path || path[0] == '\0' || stat(path, &st) != 0) {
        return false;
    }
    return (S_ISREG(st.st_mode) || S_ISDIR(st.st_mode)) && access(path, R_OK) == 0;
}

const char *vk_hybrid_route_name(VkHybridExecRoute route) {
    switch (route) {
    case VK_HYBRID_ROUTE_NONE:          return "passthrough";
    case VK_HYBRID_ROUTE_PURE_ANE:      return "PURE_ANE";
    case VK_HYBRID_ROUTE_HYBRID_TILE:   return "HYBRID_TILE";
    case VK_HYBRID_ROUTE_HYBRID_SCALE1: return "HYBRID_SCALE1";
    case VK_HYBRID_ROUTE_GPU_FP16:      return "GPU_FP16";
    default:                            return "UNKNOWN";
    }
}

uint32_t vk_hybrid_estimate_gpu_cores(const char *device_name) {
    const char *env_cores = getenv("AURORA_FSR4_ANE_GPU_CORES");
    if (env_cores && env_cores[0] != '\0') {
        char *end = NULL;
        unsigned long v = strtoul(env_cores, &end, 10);
        if (end && end != env_cores && *end == '\0' && v >= 1UL && v <= 160UL) {
            return (uint32_t)v;
        }
    }

    if (!device_name || device_name[0] == '\0') {
        return 10U;
    }
    if (contains_nocase(device_name, "Ultra") ||
        contains_nocase(device_name, "G17D") ||
        contains_nocase(device_name, "G16D") ||
        contains_nocase(device_name, "G15D") ||
        contains_nocase(device_name, "G14D")) {
        return 60U;
    }
    if (contains_nocase(device_name, "Max") ||
        contains_nocase(device_name, "G17C") ||
        contains_nocase(device_name, "G17P") ||
        contains_nocase(device_name, "G16C") ||
        contains_nocase(device_name, "G15C") ||
        contains_nocase(device_name, "G14C")) {
        return 40U;
    }
    if (contains_nocase(device_name, "Pro") ||
        contains_nocase(device_name, "G17S") ||
        contains_nocase(device_name, "G16S") ||
        contains_nocase(device_name, "G15S") ||
        contains_nocase(device_name, "G14S")) {
        return 20U;
    }
    return 10U;
}

fsr4_hybrid_mode_t vk_hybrid_parse_mode_env(bool *out_has_override) {
    if (out_has_override) {
        *out_has_override = false;
    }
    const char *env = getenv("AURORA_FSR4_ANE_MODE");
    if (!env || env[0] == '\0') {
        return FSR4_MODE_AUTO;
    }
    if (streq_nocase(env, "auto")) {
        if (out_has_override) *out_has_override = true;
        return FSR4_MODE_AUTO;
    }
    if (streq_nocase(env, "pure") || streq_nocase(env, "pure_ane") || streq_nocase(env, "ane")) {
        if (out_has_override) *out_has_override = true;
        return FSR4_MODE_PURE_ANE;
    }
    if (streq_nocase(env, "scale1") || streq_nocase(env, "hybrid_scale1") ||
        streq_nocase(env, "hybrid_s1")) {
        if (out_has_override) *out_has_override = true;
        return FSR4_MODE_HYBRID_SCALE1;
    }
    if (streq_nocase(env, "tile") || streq_nocase(env, "hybrid_tile")) {
        if (out_has_override) *out_has_override = true;
        return FSR4_MODE_HYBRID_TILE;
    }
    if (streq_nocase(env, "gpu") || streq_nocase(env, "pure_gpu") ||
        streq_nocase(env, "gpu_fp16") || streq_nocase(env, "cmat")) {
        if (out_has_override) *out_has_override = true;
        return FSR4_MODE_PURE_GPU;
    }
    return FSR4_MODE_AUTO;
}

int vk_hybrid_resolve_weights_path_preset(
    const char *override_dir,
    uint64_t model_hash,
    bool has_preset,
    uint32_t preset,
    bool *out_used_fallback,
    char *out_path,
    size_t out_path_size)
{
    if (out_used_fallback) {
        *out_used_fallback = false;
    }
    if (!out_path || out_path_size == 0U) {
        return -EINVAL;
    }

    if (!override_dir) {
        const char *env_w = getenv("AURORA_FSR4_ANE_WEIGHTS");
        if (env_w && env_w[0] != '\0') {
            if (!path_exists_readable(env_w)) {
                return -ENOENT;
            }
            int n = snprintf(out_path, out_path_size, "%s", env_w);
            return (n > 0 && (size_t)n < out_path_size) ? 0 : -ENAMETOOLONG;
        }
    }

    char cache_dir[384];
    int err = ane_cache_get_dir(override_dir, cache_dir, sizeof(cache_dir));
    if (err != 0) {
        return err;
    }

    char candidates[6][512];
    int count = 0;

    if (has_preset && preset <= FSR4_ANE_PRESET_MAX) {
        if (model_hash != 0ULL) {
            snprintf(candidates[count++], sizeof(candidates[0]),
                     "%s/fsr4_%016llx_p%u.fsr4w",
                     cache_dir, (unsigned long long)model_hash, preset);
        }
        snprintf(candidates[count++], sizeof(candidates[0]),
                 "%s/fsr4_default_p%u.fsr4w", cache_dir, preset);
        for (int i = 0; i < count; ++i) {
            if (path_exists_readable(candidates[i])) {
                int n = snprintf(out_path, out_path_size, "%s", candidates[i]);
                return (n > 0 && (size_t)n < out_path_size) ? 0 : -ENAMETOOLONG;
            }
        }
        /* Try auto-extracting exact preset weights from a loaded AMD FSR 4 DLL into cache_dir. */
        if (fsr4_dll_auto_extract_to_cache(
                cache_dir, model_hash, true, preset, out_path, out_path_size) == 0) {
            return 0;
        }
        /* Preset 5 (Ultra Performance) has distinct trained weights; never silently mismatch. */
        const char *strict_env = getenv("AURORA_FSR4_ANE_STRICT_PRESET");
        if (preset == 5U || (strict_env && strict_env[0] == '1')) {
            return -ENOENT;
        }
        if (out_used_fallback) {
            *out_used_fallback = true;
        }
        count = 0;
    }

    if (model_hash != 0ULL) {
        snprintf(candidates[count++], sizeof(candidates[0]),
                 "%s/fsr4_%016llx.fsr4w",
                 cache_dir, (unsigned long long)model_hash);
    }
    snprintf(candidates[count++], sizeof(candidates[0]),
             "%s/fsr4_default.fsr4w", cache_dir);
    snprintf(candidates[count++], sizeof(candidates[0]),
             "%s/weights.fsr4w", cache_dir);

    for (int i = 0; i < count; ++i) {
        if (path_exists_readable(candidates[i])) {
            int n = snprintf(out_path, out_path_size, "%s", candidates[i]);
            return (n > 0 && (size_t)n < out_path_size) ? 0 : -ENAMETOOLONG;
        }
    }
    if (!has_preset &&
        fsr4_dll_auto_extract_to_cache(
            cache_dir, model_hash, false, 0U, out_path, out_path_size) == 0) {
        return 0;
    }
    return -ENOENT;
}

int vk_hybrid_resolve_weights_path(
    const char *override_dir,
    uint64_t model_hash,
    char *out_path,
    size_t out_path_size)
{
    return vk_hybrid_resolve_weights_path_preset(
        override_dir, model_hash, false, 0U, NULL, out_path, out_path_size);
}

uint32_t vk_hybrid_capability_bits(const DeviceData *dev) {
    uint32_t caps = FSR4_ANE_CAP_MID_CMDBUF_SPLIT;
    if (dev && dev->gpu_fp16_supported) {
        caps |= FSR4_ANE_CAP_HYBRID_GPU;
        if (dev->gpu_cmat_f16_8x8) {
            caps |= FSR4_ANE_CAP_HYBRID_CMAT;
        }
    }
    return caps;
}

/* -------------------------------------------------------------------------
 * Low-level Vulkan buffer, pipeline, descriptor, and barrier helpers
 * ------------------------------------------------------------------------- */

static uint32_t pick_mem_type(
    const DeviceData *dev,
    uint32_t type_bits,
    VkMemoryPropertyFlags preferred,
    VkMemoryPropertyFlags required)
{
    for (uint32_t i = 0; i < dev->mem_props.memoryTypeCount && i < 32U; ++i) {
        if ((type_bits & (1U << i)) != 0U &&
            (dev->mem_props.memoryTypes[i].propertyFlags & preferred) == preferred) {
            return i;
        }
    }
    for (uint32_t i = 0; i < dev->mem_props.memoryTypeCount && i < 32U; ++i) {
        if ((type_bits & (1U << i)) != 0U &&
            (dev->mem_props.memoryTypes[i].propertyFlags & required) == required) {
            return i;
        }
    }
    for (uint32_t i = 0; i < 32U; ++i) {
        if ((type_bits & (1U << i)) != 0U) {
            return i;
        }
    }
    return UINT32_MAX;
}

static bool hybrid_buf_create(
    DeviceData *dev,
    VkDeviceSize size,
    VkBufferUsageFlags usage,
    VkMemoryPropertyFlags preferred,
    VkMemoryPropertyFlags required,
    VkHybridBuffer *out)
{
    memset(out, 0, sizeof(*out));
    if (size < 64U) {
        size = 64U;
    }
    if (!dev->vt.CreateBuffer || !dev->vt.GetBufferMemoryRequirements ||
        !dev->vt.AllocateMemory || !dev->vt.BindBufferMemory) {
        return false;
    }

    VkBufferCreateInfo bci;
    memset(&bci, 0, sizeof(bci));
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = size;
    bci.usage = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    if (dev->vt.CreateBuffer(dev->device, &bci, NULL, &out->buffer) != VK_SUCCESS) {
        return false;
    }

    VkMemoryRequirements req;
    memset(&req, 0, sizeof(req));
    dev->vt.GetBufferMemoryRequirements(dev->device, out->buffer, &req);
    if (req.size < size) {
        req.size = size;
    }

    uint32_t mt = pick_mem_type(dev, req.memoryTypeBits, preferred, required);
    if (mt == UINT32_MAX) {
        dev->vt.DestroyBuffer(dev->device, out->buffer, NULL);
        memset(out, 0, sizeof(*out));
        return false;
    }

    VkMemoryAllocateInfo mai;
    memset(&mai, 0, sizeof(mai));
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = mt;

    if (dev->vt.AllocateMemory(dev->device, &mai, NULL, &out->memory) != VK_SUCCESS) {
        dev->vt.DestroyBuffer(dev->device, out->buffer, NULL);
        memset(out, 0, sizeof(*out));
        return false;
    }

    if (dev->vt.BindBufferMemory(dev->device, out->buffer, out->memory, 0) != VK_SUCCESS) {
        dev->vt.FreeMemory(dev->device, out->memory, NULL);
        dev->vt.DestroyBuffer(dev->device, out->buffer, NULL);
        memset(out, 0, sizeof(*out));
        return false;
    }

    out->size = size;
    out->valid = true;
    return true;
}

static bool hybrid_buf_create_bda(
    DeviceData *dev,
    VkDeviceSize size,
    VkBufferUsageFlags usage,
    VkMemoryPropertyFlags preferred,
    VkMemoryPropertyFlags required,
    VkHybridBuffer *out,
    uint64_t *out_bda)
{
    memset(out, 0, sizeof(*out));
    if (out_bda) {
        *out_bda = 0ULL;
    }
    if (size < 64U) {
        size = 64U;
    }
    if (!dev->bda_supported || !dev->vt.GetBufferDeviceAddress ||
        !dev->vt.CreateBuffer || !dev->vt.GetBufferMemoryRequirements ||
        !dev->vt.AllocateMemory || !dev->vt.BindBufferMemory) {
        return false;
    }

    VkBufferCreateInfo bci;
    memset(&bci, 0, sizeof(bci));
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = size;
    bci.usage = usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    if (dev->vt.CreateBuffer(dev->device, &bci, NULL, &out->buffer) != VK_SUCCESS) {
        return false;
    }

    VkMemoryRequirements req;
    memset(&req, 0, sizeof(req));
    dev->vt.GetBufferMemoryRequirements(dev->device, out->buffer, &req);
    if (req.size < size) {
        req.size = size;
    }

    uint32_t mt = pick_mem_type(dev, req.memoryTypeBits, preferred, required);
    if (mt == UINT32_MAX) {
        dev->vt.DestroyBuffer(dev->device, out->buffer, NULL);
        memset(out, 0, sizeof(*out));
        return false;
    }

    VkMemoryAllocateFlagsInfo mafi;
    memset(&mafi, 0, sizeof(mafi));
    mafi.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
    mafi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;

    VkMemoryAllocateInfo mai;
    memset(&mai, 0, sizeof(mai));
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.pNext = &mafi;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = mt;

    if (dev->vt.AllocateMemory(dev->device, &mai, NULL, &out->memory) != VK_SUCCESS) {
        dev->vt.DestroyBuffer(dev->device, out->buffer, NULL);
        memset(out, 0, sizeof(*out));
        return false;
    }

    if (dev->vt.BindBufferMemory(dev->device, out->buffer, out->memory, 0) != VK_SUCCESS) {
        dev->vt.FreeMemory(dev->device, out->memory, NULL);
        dev->vt.DestroyBuffer(dev->device, out->buffer, NULL);
        memset(out, 0, sizeof(*out));
        return false;
    }

    VkBufferDeviceAddressInfo bdai;
    memset(&bdai, 0, sizeof(bdai));
    bdai.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
    bdai.buffer = out->buffer;
    VkDeviceAddress bda = dev->vt.GetBufferDeviceAddress(dev->device, &bdai);
    if (bda == 0ULL) {
        dev->vt.FreeMemory(dev->device, out->memory, NULL);
        dev->vt.DestroyBuffer(dev->device, out->buffer, NULL);
        memset(out, 0, sizeof(*out));
        return false;
    }

    out->size = size;
    out->bda = (uint64_t)bda;
    out->valid = true;
    if (out_bda) {
        *out_bda = (uint64_t)bda;
    }
    return true;
}

static bool hybrid_buf_create_auto(
    DeviceData *dev,
    VkDeviceSize size,
    VkBufferUsageFlags usage,
    VkMemoryPropertyFlags preferred,
    VkMemoryPropertyFlags required,
    VkHybridBuffer *out)
{
    if (dev->bda_supported) {
        return hybrid_buf_create_bda(dev, size, usage, preferred, required, out, &out->bda);
    }
    return hybrid_buf_create(dev, size, usage, preferred, required, out);
}

static void hybrid_buf_destroy(DeviceData *dev, VkHybridBuffer *b) {
    if (!b || !b->valid) {
        return;
    }
    if (b->buffer != VK_NULL_HANDLE && dev->vt.DestroyBuffer) {
        dev->vt.DestroyBuffer(dev->device, b->buffer, NULL);
    }
    if (b->memory != VK_NULL_HANDLE && dev->vt.FreeMemory) {
        dev->vt.FreeMemory(dev->device, b->memory, NULL);
    }
    memset(b, 0, sizeof(*b));
}

static bool hybrid_pipe_create_words_spec(
    DeviceData *dev,
    const uint32_t *words,
    size_t word_count,
    const VkDescriptorType *types,
    uint32_t binding_cnt,
    uint32_t pc_size,
    const VkSpecializationInfo *spec_info,
    VkHybridPipe *out)
{
    memset(out, 0, sizeof(*out));
    if (!words || word_count == 0U || binding_cnt > 8U) {
        return false;
    }
    if (!dev->vt.CreateDescriptorSetLayout || !dev->vt.CreatePipelineLayout ||
        !dev->vt.CreateShaderModule || !dev->vt.CreateComputePipelines ||
        !dev->vt.DestroyShaderModule) {
        return false;
    }

    VkDescriptorSetLayoutBinding bindings[8];
    memset(bindings, 0, sizeof(bindings));
    for (uint32_t i = 0; i < binding_cnt; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorType = types[i];
        bindings[i].descriptorCount = 1U;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }

    if (binding_cnt > 0U) {
        VkDescriptorSetLayoutCreateInfo dsl_ci;
        memset(&dsl_ci, 0, sizeof(dsl_ci));
        dsl_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dsl_ci.bindingCount = binding_cnt;
        dsl_ci.pBindings = bindings;
        if (dev->vt.CreateDescriptorSetLayout(dev->device, &dsl_ci, NULL, &out->dsl) != VK_SUCCESS) {
            return false;
        }
    } else {
        out->dsl = VK_NULL_HANDLE;
    }

    VkPushConstantRange pcr;
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0U;
    pcr.size = pc_size;

    VkPipelineLayoutCreateInfo pl_ci;
    memset(&pl_ci, 0, sizeof(pl_ci));
    pl_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pl_ci.setLayoutCount = (binding_cnt > 0U) ? 1U : 0U;
    pl_ci.pSetLayouts = (binding_cnt > 0U) ? &out->dsl : NULL;
    pl_ci.pushConstantRangeCount = pc_size ? 1U : 0U;
    pl_ci.pPushConstantRanges = pc_size ? &pcr : NULL;
    if (dev->vt.CreatePipelineLayout(dev->device, &pl_ci, NULL, &out->pl) != VK_SUCCESS) {
        if (out->dsl != VK_NULL_HANDLE) {
            dev->vt.DestroyDescriptorSetLayout(dev->device, out->dsl, NULL);
        }
        memset(out, 0, sizeof(*out));
        return false;
    }

    VkShaderModuleCreateInfo sm_ci;
    memset(&sm_ci, 0, sizeof(sm_ci));
    sm_ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    sm_ci.codeSize = word_count * sizeof(uint32_t);
    sm_ci.pCode = words;

    VkShaderModule sm = VK_NULL_HANDLE;
    if (dev->vt.CreateShaderModule(dev->device, &sm_ci, NULL, &sm) != VK_SUCCESS) {
        dev->vt.DestroyPipelineLayout(dev->device, out->pl, NULL);
        if (out->dsl != VK_NULL_HANDLE) {
            dev->vt.DestroyDescriptorSetLayout(dev->device, out->dsl, NULL);
        }
        memset(out, 0, sizeof(*out));
        return false;
    }

    VkComputePipelineCreateInfo cp_ci;
    memset(&cp_ci, 0, sizeof(cp_ci));
    cp_ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
#ifdef VK_EXT_PIPELINE_ROBUSTNESS_EXTENSION_NAME
    VkPipelineRobustnessCreateInfoEXT pr_ci;
    if (dev->pipeline_robustness_supported) {
        memset(&pr_ci, 0, sizeof(pr_ci));
        pr_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_ROBUSTNESS_CREATE_INFO_EXT;
        pr_ci.storageBuffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT;
        pr_ci.uniformBuffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT;
        pr_ci.vertexInputs = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT;
        pr_ci.images = VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_DISABLED_EXT;
        cp_ci.pNext = &pr_ci;
    }
#endif
    cp_ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cp_ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cp_ci.stage.module = sm;
    cp_ci.stage.pName = "main";
    cp_ci.stage.pSpecializationInfo = spec_info;
    cp_ci.layout = out->pl;

    VkResult res = dev->vt.CreateComputePipelines(dev->device, VK_NULL_HANDLE, 1U, &cp_ci, NULL, &out->pipe);
    dev->vt.DestroyShaderModule(dev->device, sm, NULL);
    if (res != VK_SUCCESS) {
        dev->vt.DestroyPipelineLayout(dev->device, out->pl, NULL);
        if (out->dsl != VK_NULL_HANDLE) {
            dev->vt.DestroyDescriptorSetLayout(dev->device, out->dsl, NULL);
        }
        memset(out, 0, sizeof(*out));
        return false;
    }
    return true;
}

static bool hybrid_pipe_create_words(
    DeviceData *dev,
    const uint32_t *words,
    size_t word_count,
    const VkDescriptorType *types,
    uint32_t binding_cnt,
    uint32_t pc_size,
    VkHybridPipe *out)
{
    return hybrid_pipe_create_words_spec(dev, words, word_count, types, binding_cnt, pc_size, NULL, out);
}

static bool hybrid_pipe_create_id_spec(
    DeviceData *dev,
    fsr4_hybrid_shader_id_t sid,
    const VkDescriptorType *types,
    uint32_t binding_cnt,
    uint32_t pc_size,
    const VkSpecializationInfo *spec_info,
    VkHybridPipe *out)
{
    const uint32_t *words = NULL;
    size_t word_count = 0U;
    if (!fsr4_hybrid_get_shader_spv(sid, &words, &word_count)) {
        return false;
    }
    return hybrid_pipe_create_words_spec(dev, words, word_count, types, binding_cnt, pc_size, spec_info, out);
}

static bool hybrid_pipe_create_id(
    DeviceData *dev,
    fsr4_hybrid_shader_id_t sid,
    const VkDescriptorType *types,
    uint32_t binding_cnt,
    uint32_t pc_size,
    VkHybridPipe *out)
{
    return hybrid_pipe_create_id_spec(dev, sid, types, binding_cnt, pc_size, NULL, out);
}

static void hybrid_pipe_destroy(DeviceData *dev, VkHybridPipe *p) {
    if (!p) {
        return;
    }
    if (p->pipe != VK_NULL_HANDLE && dev->vt.DestroyPipeline) {
        dev->vt.DestroyPipeline(dev->device, p->pipe, NULL);
    }
    if (p->pl != VK_NULL_HANDLE && dev->vt.DestroyPipelineLayout) {
        dev->vt.DestroyPipelineLayout(dev->device, p->pl, NULL);
    }
    if (p->dsl != VK_NULL_HANDLE && dev->vt.DestroyDescriptorSetLayout) {
        dev->vt.DestroyDescriptorSetLayout(dev->device, p->dsl, NULL);
    }
    memset(p, 0, sizeof(*p));
}

static VkDescriptorSet hybrid_alloc_ds(DeviceData *dev, VkDescriptorPool pool, VkDescriptorSetLayout dsl) {
    VkDescriptorSet ds = VK_NULL_HANDLE;
    VkDescriptorSetAllocateInfo ai;
    memset(&ai, 0, sizeof(ai));
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = pool;
    ai.descriptorSetCount = 1U;
    ai.pSetLayouts = &dsl;
    if (dev->vt.AllocateDescriptorSets(dev->device, &ai, &ds) != VK_SUCCESS) {
        return VK_NULL_HANDLE;
    }
    return ds;
}

static void write_ds_ssbos(
    DeviceData *dev,
    VkDescriptorSet ds,
    const VkDescriptorBufferInfo *infos,
    uint32_t count)
{
    VkWriteDescriptorSet w[8];
    memset(w, 0, sizeof(w));
    for (uint32_t i = 0; i < count && i < 8U; ++i) {
        w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[i].dstSet = ds;
        w[i].dstBinding = i;
        w[i].descriptorCount = 1U;
        w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w[i].pBufferInfo = &infos[i];
    }
    dev->vt.UpdateDescriptorSets(dev->device, count, w, 0U, NULL);
}

static void emit_pre_compute_barrier(DeviceData *dev, VkCommandBuffer cmd, bool scratch_compute_only) {
    VkMemoryBarrier mb;
    memset(&mb, 0, sizeof(mb));
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    if (scratch_compute_only) {
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        dev->vt.CmdPipelineBarrier(
            cmd,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0, 1U, &mb, 0, NULL, 0, NULL);
    } else {
        mb.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        dev->vt.CmdPipelineBarrier(
            cmd,
            VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0, 1U, &mb, 0, NULL, 0, NULL);
    }
}

static void emit_compute_barrier(DeviceData *dev, VkCommandBuffer cmd) {
    VkMemoryBarrier mb;
    memset(&mb, 0, sizeof(mb));
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    dev->vt.CmdPipelineBarrier(
        cmd,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0, 1U, &mb, 0, NULL, 0, NULL);
}

static void emit_post_all_barrier(DeviceData *dev, VkCommandBuffer cmd, bool scratch_compute_only) {
    VkMemoryBarrier mb;
    memset(&mb, 0, sizeof(mb));
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    if (scratch_compute_only) {
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                           VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        dev->vt.CmdPipelineBarrier(
            cmd,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            0, 1U, &mb, 0, NULL, 0, NULL);
    } else {
        mb.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        dev->vt.CmdPipelineBarrier(
            cmd,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
            0, 1U, &mb, 0, NULL, 0, NULL);
    }
}

/*
 * Parse AURORA_FSR4_ANE_WSPLIT toggle:
 *   0 = disabled (force full-width single ANE tile, e.g. 1728xH)
 *   1 = default auto (enable dual-half 896xH W-split when matching .hwx exists)
 *   2 = explicit enable (1/on/true)
 */
static int parse_wsplit_env(void) {
    const char *env = getenv("AURORA_FSR4_ANE_WSPLIT");
    if (!env || env[0] == '\0') {
        return 1;
    }
    if (streq_nocase(env, "0") || streq_nocase(env, "off") ||
        streq_nocase(env, "false") || streq_nocase(env, "no")) {
        return 0;
    }
    if (streq_nocase(env, "1") || streq_nocase(env, "on") ||
        streq_nocase(env, "true") || streq_nocase(env, "yes")) {
        return 2;
    }
    return 1;
}

static void emit_foreign_acquire_buf_pair(
    DeviceData *dev, VkCommandBuffer cmd, VkBuffer buf0, VkBuffer buf1, uint32_t qf)
{
    VkBufferMemoryBarrier b[2];
    uint32_t cnt = 0U;
    memset(b, 0, sizeof(b));
    if (buf0 != VK_NULL_HANDLE) {
        b[cnt].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        b[cnt].dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        b[cnt].srcQueueFamilyIndex = VK_QUEUE_FAMILY_FOREIGN_EXT;
        b[cnt].dstQueueFamilyIndex = qf;
        b[cnt].buffer = buf0;
        b[cnt].size = VK_WHOLE_SIZE;
        cnt++;
    }
    if (buf1 != VK_NULL_HANDLE) {
        b[cnt].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        b[cnt].dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        b[cnt].srcQueueFamilyIndex = VK_QUEUE_FAMILY_FOREIGN_EXT;
        b[cnt].dstQueueFamilyIndex = qf;
        b[cnt].buffer = buf1;
        b[cnt].size = VK_WHOLE_SIZE;
        cnt++;
    }
    if (cnt > 0U) {
        dev->vt.CmdPipelineBarrier(
            cmd,
            VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0, 0, NULL, cnt, b, 0, NULL);
    }
}

static void emit_foreign_release_buf_pair(
    DeviceData *dev, VkCommandBuffer cmd, VkBuffer buf0, VkBuffer buf1, uint32_t qf)
{
    VkBufferMemoryBarrier b[2];
    uint32_t cnt = 0U;
    memset(b, 0, sizeof(b));
    if (buf0 != VK_NULL_HANDLE) {
        b[cnt].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        b[cnt].srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        b[cnt].srcQueueFamilyIndex = qf;
        b[cnt].dstQueueFamilyIndex = VK_QUEUE_FAMILY_FOREIGN_EXT;
        b[cnt].buffer = buf0;
        b[cnt].size = VK_WHOLE_SIZE;
        cnt++;
    }
    if (buf1 != VK_NULL_HANDLE) {
        b[cnt].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        b[cnt].srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        b[cnt].srcQueueFamilyIndex = qf;
        b[cnt].dstQueueFamilyIndex = VK_QUEUE_FAMILY_FOREIGN_EXT;
        b[cnt].buffer = buf1;
        b[cnt].size = VK_WHOLE_SIZE;
        cnt++;
    }
    if (cnt > 0U) {
        dev->vt.CmdPipelineBarrier(
            cmd,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
            0, 0, NULL, cnt, b, 0, NULL);
    }
}

static void emit_foreign_acquire_buf(
    DeviceData *dev, VkCommandBuffer cmd, VkBuffer buf, uint32_t qf)
{
    VkBufferMemoryBarrier b;
    memset(&b, 0, sizeof(b));
    b.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    b.srcAccessMask = 0U;
    b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_FOREIGN_EXT;
    b.dstQueueFamilyIndex = qf;
    b.buffer = buf;
    b.offset = 0U;
    b.size = VK_WHOLE_SIZE;
    dev->vt.CmdPipelineBarrier(
        cmd,
        VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0, 0, NULL, 1U, &b, 0, NULL);
}

static void emit_foreign_release_buf(
    DeviceData *dev, VkCommandBuffer cmd, VkBuffer buf, uint32_t qf)
{
    VkBufferMemoryBarrier b;
    memset(&b, 0, sizeof(b));
    b.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    b.srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    b.dstAccessMask = 0U;
    b.srcQueueFamilyIndex = qf;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_FOREIGN_EXT;
    b.buffer = buf;
    b.offset = 0U;
    b.size = VK_WHOLE_SIZE;
    dev->vt.CmdPipelineBarrier(
        cmd,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
        0, 0, NULL, 1U, &b, 0, NULL);
}

static void emit_status_ok(
    DeviceData *dev,
    VkCommandBuffer cmd,
    const Fsr4AneSentinelHeader *hdr,
    const Fsr4AneBoundResources *res)
{
    if (!res || res->status_buffer == VK_NULL_HANDLE) {
        return;
    }
    bool full_status = (res->status_range == 0U || res->status_range == VK_WHOLE_SIZE ||
                        res->status_range >= 16U);
    uint32_t words[4] = {
        FSR4_ANE_STATUS_LAYER_OK,
        vk_hybrid_capability_bits(dev),
        hdr->frame_index,
        hdr->checksum,
    };
    if (dev->vt.CmdUpdateBuffer && ((res->status_offset & 3U) == 0U)) {
        dev->vt.CmdUpdateBuffer(
            cmd, res->status_buffer, res->status_offset,
            full_status ? 16U : 4U, words);
    } else if (dev->vt.CmdFillBuffer) {
        if (full_status) {
            dev->vt.CmdFillBuffer(cmd, res->status_buffer, res->status_offset + 4U, 4U, words[1]);
            dev->vt.CmdFillBuffer(cmd, res->status_buffer, res->status_offset + 8U, 4U, words[2]);
            dev->vt.CmdFillBuffer(cmd, res->status_buffer, res->status_offset + 12U, 4U, words[3]);
        }
        dev->vt.CmdFillBuffer(cmd, res->status_buffer, res->status_offset, 4U, words[0]);
    }
}

/* -------------------------------------------------------------------------
 * Pipeline, Weight, Scratch, and Command-Pool Setup
 * ------------------------------------------------------------------------- */

static bool ensure_hybrid_pipelines_locked(DeviceData *dev) {
    VkHybridExecState *hs = &dev->hybrid;
    if (hs->pipelines_ready) {
        return true;
    }
    if (!dev->gpu_fp16_supported) {
        return false;
    }

    hs->use_cmat = dev->gpu_cmat_f16_8x8;
    const char *disable_bda = getenv("AURORA_FSR4_ANE_DISABLE_BDA");
    bool bda_disabled = (disable_bda && disable_bda[0] == '1');
    hs->use_cmat_bda = hs->use_cmat && dev->bda_supported && dev->shader_int64_supported && !bda_disabled;

    static const VkDescriptorType t_stem_sampled[4] = {
        VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
    };
    static const VkDescriptorType t_stem_storage[4] = {
        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
    };
    static const VkDescriptorType t_pack_sampled[3] = {
        VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
    };
    static const VkDescriptorType t_pack_storage[3] = {
        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
    };
    static const VkDescriptorType t_1ssbo[1] = {
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
    };
    static const VkDescriptorType t_3ssbo[3] = {
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
    };
    static const VkDescriptorType t_4ssbo[4] = {
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
    };
    static const VkDescriptorType t_5ssbo[5] = {
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
    };
    static const VkDescriptorType t_head[5] = {
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
    };
    static const VkDescriptorType t_stitch[4] = {
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
    };

    fsr4_hybrid_shader_id_t sh_s1 = hs->use_cmat_bda
                                        ? FSR4_SHADER_GPU_UNET_S1_BLOCK_CMAT_BDA
                                        : (hs->use_cmat ? FSR4_SHADER_GPU_UNET_S1_BLOCK_CMAT
                                                        : FSR4_SHADER_GPU_UNET_S1_BLOCK);
    fsr4_hybrid_shader_id_t sh_s1_head =
        hs->use_cmat ? FSR4_SHADER_GPU_UNET_S1_BLOCK_HEAD_CMAT : FSR4_SHADER_GPU_UNET_S1_BLOCK_HEAD;
    fsr4_hybrid_shader_id_t sh_s2 = hs->use_cmat_bda
                                        ? FSR4_SHADER_GPU_UNET_S2_BLOCK_CMAT_BDA
                                        : (hs->use_cmat ? FSR4_SHADER_GPU_UNET_S2_BLOCK_CMAT
                                                        : FSR4_SHADER_GPU_UNET_S2_BLOCK);
    fsr4_hybrid_shader_id_t sh_s3 = hs->use_cmat_bda
                                        ? FSR4_SHADER_GPU_UNET_S3_BLOCK_CMAT_BDA
                                        : (hs->use_cmat ? FSR4_SHADER_GPU_UNET_S3_BLOCK_CMAT
                                                        : FSR4_SHADER_GPU_UNET_S3_BLOCK);
    fsr4_hybrid_shader_id_t sh_down =
        hs->use_cmat ? FSR4_SHADER_GPU_UNET_DOWN2X2_PACKED_CMAT : FSR4_SHADER_GPU_UNET_DOWN2X2_PACKED;
    fsr4_hybrid_shader_id_t sh_up =
        hs->use_cmat ? FSR4_SHADER_GPU_UNET_UP2X2_PACKED_CMAT : FSR4_SHADER_GPU_UNET_UP2X2_PACKED;
    fsr4_hybrid_shader_id_t sh_down_ane =
        hs->use_cmat ? FSR4_SHADER_GPU_UNET_DOWN2X2_ANE_CMAT : FSR4_SHADER_GPU_UNET_DOWN2X2_ANE;
    fsr4_hybrid_shader_id_t sh_up_ane =
        hs->use_cmat ? FSR4_SHADER_GPU_UNET_UP2X2_ANE_CMAT : FSR4_SHADER_GPU_UNET_UP2X2_ANE;

    /* Specialize act_type, residual, down/up act, skip_mode, and elem_fmt for Wave-4 cmat shaders. */
    static const uint32_t kSpecBlockVals[2]   = { FSR4_ACT_RELU, 1U };
    static const uint32_t kSpecHeadImgVals[2] = { FSR4_ACT_RELU, FSR4_ACT_NONE };
    static const uint32_t kSpecDownVals[3]    = { FSR4_ACT_RELU, FSR4_ACT_NONE, 1U };
    static const uint32_t kSpecUpVals[4]      = { FSR4_ACT_RELU, FSR4_ACT_NONE, 1U, FSR4_UP_SKIP_ADD };
    static const uint32_t kSpecScratchVals[3][3] = {
        { FSR4_ACT_RELU, 0U, 1U },
        { FSR4_ACT_RELU, 1U, 1U },
        { FSR4_ACT_RELU, 2U, 1U },
    };
    static const uint32_t kCmatSpecNoneVal = FSR4_ACT_NONE;
    static const VkSpecializationMapEntry kSpecMap4[4] = {
        { 0U, 0U * sizeof(uint32_t), sizeof(uint32_t) },
        { 1U, 1U * sizeof(uint32_t), sizeof(uint32_t) },
        { 2U, 2U * sizeof(uint32_t), sizeof(uint32_t) },
        { 3U, 3U * sizeof(uint32_t), sizeof(uint32_t) },
    };
    const VkSpecializationInfo cmat_spec_block   = { 2U, kSpecMap4, sizeof(kSpecBlockVals), kSpecBlockVals };
    const VkSpecializationInfo cmat_spec_headimg = { 2U, kSpecMap4, sizeof(kSpecHeadImgVals), kSpecHeadImgVals };
    const VkSpecializationInfo cmat_spec_down    = { 3U, kSpecMap4, sizeof(kSpecDownVals), kSpecDownVals };
    const VkSpecializationInfo cmat_spec_up      = { 4U, kSpecMap4, sizeof(kSpecUpVals), kSpecUpVals };
    const VkSpecializationInfo cmat_spec_none    = { 1U, kSpecMap4, sizeof(uint32_t), &kCmatSpecNoneVal };
    const VkSpecializationInfo cmat_spec_scratch[3] = {
        { 3U, kSpecMap4, sizeof(kSpecScratchVals[0]), kSpecScratchVals[0] },
        { 3U, kSpecMap4, sizeof(kSpecScratchVals[1]), kSpecScratchVals[1] },
        { 3U, kSpecMap4, sizeof(kSpecScratchVals[2]), kSpecScratchVals[2] },
    };
    const VkSpecializationInfo *p_cmat_spec_blk  = hs->use_cmat ? &cmat_spec_block : NULL;
    const VkSpecializationInfo *p_cmat_spec_himg = hs->use_cmat ? &cmat_spec_headimg : NULL;
    const VkSpecializationInfo *p_cmat_spec_none = hs->use_cmat ? &cmat_spec_none : NULL;

    uint32_t blk_binds   = hs->use_cmat_bda ? 0U : 3U;
    uint32_t blk_pc_sz   = hs->use_cmat_bda ? (uint32_t)sizeof(fsr4_pc_fused_block_bda_t)
                                            : (uint32_t)sizeof(fsr4_pc_fused_block_t);
    uint32_t fused_binds = hs->use_cmat_bda ? 0U : 5U;
    uint32_t dn_pc_sz    = hs->use_cmat_bda ? (uint32_t)sizeof(fsr4_pc_block_down_bda_t)
                                            : (uint32_t)sizeof(fsr4_pc_block_down_t);
    uint32_t up_pc_sz    = hs->use_cmat_bda ? (uint32_t)sizeof(fsr4_pc_block_up_bda_t)
                                            : (uint32_t)sizeof(fsr4_pc_block_up_t);

    bool ok_pipes =
        hybrid_pipe_create_words(dev, fsr4_stem_s2d_sampled_spv_words,
                                 fsr4_stem_s2d_sampled_spv_size / sizeof(uint32_t),
                                 t_stem_sampled, 4U, sizeof(fsr4_pc_stem_s2d_t), &hs->p_stem_sampled) &&
        hybrid_pipe_create_id(dev, FSR4_SHADER_GPU_UNET_STEM_S2D,
                              t_stem_storage, 4U, sizeof(fsr4_pc_stem_s2d_t), &hs->p_stem_storage) &&
        hybrid_pipe_create_words(dev, fsr4_tile_pack_sampled_spv_words,
                                 fsr4_tile_pack_sampled_spv_size / sizeof(uint32_t),
                                 t_pack_sampled, 3U, sizeof(fsr4_pc_tile_pack_s2d_t), &hs->p_tile_pack_sampled) &&
        hybrid_pipe_create_id(dev, FSR4_SHADER_TILE_PACK_S2D,
                              t_pack_storage, 3U, sizeof(fsr4_pc_tile_pack_s2d_t), &hs->p_tile_pack_storage) &&
        hybrid_pipe_create_id_spec(dev, sh_s1, t_3ssbo, blk_binds, blk_pc_sz, p_cmat_spec_blk, &hs->p_s1) &&
        hybrid_pipe_create_id_spec(dev, sh_s1_head, t_head, 5U, sizeof(fsr4_pc_s1_block_head_t), p_cmat_spec_himg, &hs->p_s1_head) &&
        hybrid_pipe_create_id_spec(dev, sh_s2, t_3ssbo, blk_binds, blk_pc_sz, p_cmat_spec_blk, &hs->p_s2) &&
        hybrid_pipe_create_id_spec(dev, sh_s3, t_3ssbo, blk_binds, blk_pc_sz, p_cmat_spec_blk, &hs->p_s3) &&
        hybrid_pipe_create_id_spec(dev, sh_down,
                                   t_3ssbo, 3U, sizeof(fsr4_pc_down2x2_packed_t), p_cmat_spec_none, &hs->p_down) &&
        hybrid_pipe_create_id_spec(dev, sh_up,
                                   t_4ssbo, 4U, sizeof(fsr4_pc_up2x2_packed_t), p_cmat_spec_none, &hs->p_up) &&
        hybrid_pipe_create_id_spec(dev, sh_down_ane,
                                   t_3ssbo, 3U, sizeof(fsr4_pc_down2x2_ane_t), p_cmat_spec_none, &hs->p_down_ane) &&
        hybrid_pipe_create_id_spec(dev, sh_up_ane,
                                   t_4ssbo, 4U, sizeof(fsr4_pc_up2x2_ane_t), p_cmat_spec_none, &hs->p_up_ane) &&
        hybrid_pipe_create_id(dev, FSR4_SHADER_TILE_STITCH,
                              t_stitch, 4U, sizeof(fsr4_pc_tile_stitch_t), &hs->p_stitch) &&
        hybrid_pipe_create_words(dev, fsr4_scratch_unpack_spv_words,
                                 fsr4_scratch_unpack_spv_size / sizeof(uint32_t),
                                 t_3ssbo, 3U, sizeof(Fsr4ScratchUnpackPC), &hs->p_scratch_unpack) &&
        hybrid_pipe_create_words(dev, fsr4_scratch_pack_spv_words,
                                 fsr4_scratch_pack_spv_size / sizeof(uint32_t),
                                 t_3ssbo, 3U, sizeof(Fsr4ScratchPackPC), &hs->p_scratch_pack);
    if (ok_pipes) {
        static const uint32_t unpack_f16_planar_vals[2] = { 1U, 1U };
        static const VkSpecializationMapEntry unpack_f16_planar_map[2] = {
            { 0U, 0U, sizeof(uint32_t) },
            { 1U, sizeof(uint32_t), sizeof(uint32_t) },
        };
        const VkSpecializationInfo unpack_f16_planar_spec = {
            2U, unpack_f16_planar_map, sizeof(unpack_f16_planar_vals), unpack_f16_planar_vals
        };
        ok_pipes = hybrid_pipe_create_words_spec(
            dev, fsr4_scratch_unpack_spv_words,
            fsr4_scratch_unpack_spv_size / sizeof(uint32_t),
            t_3ssbo, 3U, sizeof(Fsr4ScratchUnpackPC), &unpack_f16_planar_spec,
            &hs->p_scratch_unpack_f16_planar);
    }

    if (ok_pipes && hs->use_cmat) {
        const uint32_t *sin_words = hs->use_cmat_bda
                                        ? gpu_unet_s1_block_scratch_in_cmat_bda_spv_words
                                        : gpu_unet_s1_block_scratch_in_cmat_spv_words;
        size_t sin_cnt = (hs->use_cmat_bda ? gpu_unet_s1_block_scratch_in_cmat_bda_spv_size
                                           : gpu_unet_s1_block_scratch_in_cmat_spv_size) / sizeof(uint32_t);
        const uint32_t *sout_words = hs->use_cmat_bda
                                         ? gpu_unet_s1_block_scratch_out_cmat_bda_spv_words
                                         : gpu_unet_s1_block_scratch_out_cmat_spv_words;
        size_t sout_cnt = (hs->use_cmat_bda ? gpu_unet_s1_block_scratch_out_cmat_bda_spv_size
                                            : gpu_unet_s1_block_scratch_out_cmat_spv_size) / sizeof(uint32_t);
        const uint32_t *hgpu_words = hs->use_cmat_bda
                                         ? gpu_unet_s1_block_head_bda_gpu_cmat_bda_spv_words
                                         : gpu_unet_s1_block_head_bda_gpu_cmat_spv_words;
        size_t hgpu_cnt = (hs->use_cmat_bda ? gpu_unet_s1_block_head_bda_gpu_cmat_bda_spv_size
                                            : gpu_unet_s1_block_head_bda_gpu_cmat_spv_size) / sizeof(uint32_t);
        const uint32_t *hane_words = hs->use_cmat_bda
                                         ? gpu_unet_s1_block_head_bda_ane_cmat_bda_spv_words
                                         : gpu_unet_s1_block_head_bda_ane_cmat_spv_words;
        size_t hane_cnt = (hs->use_cmat_bda ? gpu_unet_s1_block_head_bda_ane_cmat_bda_spv_size
                                            : gpu_unet_s1_block_head_bda_ane_cmat_spv_size) / sizeof(uint32_t);

        for (uint32_t ef = 0U; ef < 3U && ok_pipes; ++ef) {
            ok_pipes =
                hybrid_pipe_create_words_spec(
                    dev, sin_words, sin_cnt,
                    hs->use_cmat_bda ? t_1ssbo : t_3ssbo,
                    hs->use_cmat_bda ? 1U : 3U,
                    hs->use_cmat_bda ? (uint32_t)sizeof(Fsr4S1ScratchInBdaPC) : (uint32_t)sizeof(Fsr4S1ScratchInPC),
                    &cmat_spec_scratch[ef], &hs->p_s1_scratch_in_fmt[ef]) &&
                hybrid_pipe_create_words_spec(
                    dev, sout_words, sout_cnt,
                    hs->use_cmat_bda ? t_1ssbo : t_3ssbo,
                    hs->use_cmat_bda ? 1U : 3U,
                    hs->use_cmat_bda ? (uint32_t)sizeof(Fsr4S1ScratchOutBdaPC) : (uint32_t)sizeof(Fsr4S1ScratchOutPC),
                    &cmat_spec_scratch[ef], &hs->p_s1_scratch_out_fmt[ef]);
        }
        if (ok_pipes) {
            ok_pipes =
                hybrid_pipe_create_words_spec(
                    dev, hgpu_words, hgpu_cnt,
                    t_4ssbo, hs->use_cmat_bda ? 0U : 4U,
                    hs->use_cmat_bda ? (uint32_t)sizeof(Fsr4S1BlockHeadBda2PC) : (uint32_t)sizeof(Fsr4S1BlockHeadBdaPC),
                    &cmat_spec_block, &hs->p_s1_head_bda_gpu) &&
                hybrid_pipe_create_words_spec(
                    dev, hane_words, hane_cnt,
                    hs->use_cmat_bda ? t_1ssbo : t_4ssbo,
                    hs->use_cmat_bda ? 1U : 4U,
                    hs->use_cmat_bda ? (uint32_t)sizeof(Fsr4S1BlockHeadBda2PC) : (uint32_t)sizeof(Fsr4S1BlockHeadBdaPC),
                    &cmat_spec_block, &hs->p_s1_head_bda_ane) &&
                (!hs->use_cmat_bda ||
                 hybrid_pipe_create_words(
                    dev, fsr4_ane_head_pack_spv_words,
                    fsr4_ane_head_pack_spv_size / sizeof(uint32_t),
                    t_1ssbo, 1U, (uint32_t)sizeof(Fsr4AneHeadPackPC),
                    &hs->p_ane_head_pack)) &&
                hybrid_pipe_create_id_spec(
                    dev, hs->use_cmat_bda ? FSR4_SHADER_GPU_UNET_S1_BLOCK_DOWN_CMAT_BDA
                                          : FSR4_SHADER_GPU_UNET_S1_BLOCK_DOWN_CMAT,
                    t_5ssbo, fused_binds, dn_pc_sz, &cmat_spec_down, &hs->p_s1_down) &&
                hybrid_pipe_create_id_spec(
                    dev, hs->use_cmat_bda ? FSR4_SHADER_GPU_UNET_S2_BLOCK_DOWN_CMAT_BDA
                                          : FSR4_SHADER_GPU_UNET_S2_BLOCK_DOWN_CMAT,
                    t_5ssbo, fused_binds, dn_pc_sz, &cmat_spec_down, &hs->p_s2_down) &&
                hybrid_pipe_create_id_spec(
                    dev, hs->use_cmat_bda ? FSR4_SHADER_GPU_UNET_S3_BLOCK_UP_CMAT_BDA
                                          : FSR4_SHADER_GPU_UNET_S3_BLOCK_UP_CMAT,
                    t_5ssbo, fused_binds, up_pc_sz, &cmat_spec_up, &hs->p_s3_up) &&
                hybrid_pipe_create_id_spec(
                    dev, hs->use_cmat_bda ? FSR4_SHADER_GPU_UNET_S2_BLOCK_UP_CMAT_BDA
                                          : FSR4_SHADER_GPU_UNET_S2_BLOCK_UP_CMAT,
                    t_5ssbo, fused_binds, up_pc_sz, &cmat_spec_up, &hs->p_s2_up);
        }
    }

    if (!ok_pipes) {
        layer_log_err("Failed to build Borealis FP16 hybrid compute pipelines (cmat=%d bda=%d)",
                      (int)hs->use_cmat, (int)hs->use_cmat_bda);
        return false;
    }

    if (!hs->b_dummy.valid) {
        if (!hybrid_buf_create(dev, 256U, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                               VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0U, &hs->b_dummy)) {
            layer_log_err("Failed to allocate hybrid dummy SSBO");
            return false;
        }
    }

    VkDescriptorPoolSize dps[3];
    dps[0].type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    dps[0].descriptorCount = 8U * HYBRID_FRAME_SLOTS;
    dps[1].type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    dps[1].descriptorCount = 12U * HYBRID_FRAME_SLOTS;
    dps[2].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    dps[2].descriptorCount = 96U + 96U * HYBRID_FRAME_SLOTS;

    VkDescriptorPoolCreateInfo dp_ci;
    memset(&dp_ci, 0, sizeof(dp_ci));
    dp_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dp_ci.maxSets = 24U + 28U * HYBRID_FRAME_SLOTS;
    dp_ci.poolSizeCount = 3U;
    dp_ci.pPoolSizes = dps;

    if (dev->vt.CreateDescriptorPool(dev->device, &dp_ci, NULL, &hs->desc_pool) != VK_SUCCESS) {
        return false;
    }

    /* Allocate static descriptor sets (zero-binding BDA pipelines skip DS allocation) */
    hs->ds_down12 = hybrid_alloc_ds(dev, hs->desc_pool, hs->p_down.dsl);
    hs->ds_down23 = hybrid_alloc_ds(dev, hs->desc_pool, hs->p_down.dsl);
    hs->ds_up32   = hybrid_alloc_ds(dev, hs->desc_pool, hs->p_up.dsl);
    hs->ds_up21   = hybrid_alloc_ds(dev, hs->desc_pool, hs->p_up.dsl);
    if (!hs->use_cmat_bda) {
        hs->ds_e1_b0  = hybrid_alloc_ds(dev, hs->desc_pool, hs->p_s1.dsl);
        hs->ds_e1_b1  = hybrid_alloc_ds(dev, hs->desc_pool, hs->p_s1.dsl);
        hs->ds_e2_b0  = hybrid_alloc_ds(dev, hs->desc_pool, hs->p_s2.dsl);
        hs->ds_e2_b1  = hybrid_alloc_ds(dev, hs->desc_pool, hs->p_s2.dsl);
        hs->ds_b3_b0  = hybrid_alloc_ds(dev, hs->desc_pool, hs->p_s3.dsl);
        hs->ds_b3_b1  = hybrid_alloc_ds(dev, hs->desc_pool, hs->p_s3.dsl);
        hs->ds_b3_b2  = hybrid_alloc_ds(dev, hs->desc_pool, hs->p_s3.dsl);
        hs->ds_d2_b0  = hybrid_alloc_ds(dev, hs->desc_pool, hs->p_s2.dsl);
        hs->ds_d2_b1  = hybrid_alloc_ds(dev, hs->desc_pool, hs->p_s2.dsl);
        hs->ds_d1_b0  = hybrid_alloc_ds(dev, hs->desc_pool, hs->p_s1.dsl);
        if (hs->use_cmat) {
            hs->ds_e1_b1_down12 = hybrid_alloc_ds(dev, hs->desc_pool, hs->p_s1_down.dsl);
            hs->ds_e2_b1_down23 = hybrid_alloc_ds(dev, hs->desc_pool, hs->p_s2_down.dsl);
            hs->ds_b3_b2_up32   = hybrid_alloc_ds(dev, hs->desc_pool, hs->p_s3_up.dsl);
            hs->ds_d2_b1_up21   = hybrid_alloc_ds(dev, hs->desc_pool, hs->p_s2_up.dsl);
        }
    }

    if (!hs->ds_down12 || !hs->ds_down23 || !hs->ds_up32 || !hs->ds_up21 ||
        (!hs->use_cmat_bda &&
         (!hs->ds_e1_b0 || !hs->ds_e1_b1 || !hs->ds_e2_b0 || !hs->ds_e2_b1 ||
          !hs->ds_b3_b0 || !hs->ds_b3_b1 || !hs->ds_b3_b2 ||
          !hs->ds_d2_b0 || !hs->ds_d2_b1 || !hs->ds_d1_b0 ||
          (hs->use_cmat && (!hs->ds_e1_b1_down12 || !hs->ds_e2_b1_down23 ||
                            !hs->ds_b3_b2_up32   || !hs->ds_d2_b1_up21))))) {
        return false;
    }

    /* Allocate per-in-flight-frame descriptor sets and fences */
    for (uint32_t i = 0; i < HYBRID_FRAME_SLOTS; ++i) {
        VkHybridFrameSlot *sl = &hs->slots[i];
        sl->ds_stem_sampled         = hybrid_alloc_ds(dev, hs->desc_pool, hs->p_stem_sampled.dsl);
        sl->ds_stem_storage         = hybrid_alloc_ds(dev, hs->desc_pool, hs->p_stem_storage.dsl);
        sl->ds_tile_pack_sampled    = hybrid_alloc_ds(dev, hs->desc_pool, hs->p_tile_pack_sampled.dsl);
        sl->ds_tile_pack_storage    = hybrid_alloc_ds(dev, hs->desc_pool, hs->p_tile_pack_storage.dsl);
        sl->ds_s1_head              = hybrid_alloc_ds(dev, hs->desc_pool, hs->p_s1_head.dsl);
        sl->ds_tile_stitch          = hybrid_alloc_ds(dev, hs->desc_pool, hs->p_stitch.dsl);
        sl->ds_s1_enc_b1            = hs->use_cmat_bda ? VK_NULL_HANDLE
                                                       : hybrid_alloc_ds(dev, hs->desc_pool, hs->p_s1.dsl);
        sl->ds_s1_down_ane          = hybrid_alloc_ds(dev, hs->desc_pool, hs->p_down_ane.dsl);
        sl->ds_s1_up_ane            = hybrid_alloc_ds(dev, hs->desc_pool, hs->p_up_ane.dsl);
        sl->ds_scratch_unpack_gpu   = hybrid_alloc_ds(dev, hs->desc_pool, hs->p_scratch_unpack.dsl);
        sl->ds_scratch_unpack_ane   = hybrid_alloc_ds(dev, hs->desc_pool, hs->p_scratch_unpack.dsl);
        sl->ds_scratch_unpack_ane_r = hybrid_alloc_ds(dev, hs->desc_pool, hs->p_scratch_unpack.dsl);
        sl->ds_scratch_pack_gpu     = hybrid_alloc_ds(dev, hs->desc_pool, hs->p_scratch_pack.dsl);
        sl->ds_scratch_pack_ane     = hybrid_alloc_ds(dev, hs->desc_pool, hs->p_scratch_pack.dsl);
        sl->ds_scratch_pack_ane_r   = hybrid_alloc_ds(dev, hs->desc_pool, hs->p_scratch_pack.dsl);
        if (hs->use_cmat) {
            sl->ds_s1_scratch_in    = hybrid_alloc_ds(dev, hs->desc_pool, hs->p_s1_scratch_in_fmt[0].dsl);
            sl->ds_s1_scratch_out   = hybrid_alloc_ds(dev, hs->desc_pool, hs->p_s1_scratch_out_fmt[0].dsl);
            sl->ds_s1_head_bda_gpu  = hs->use_cmat_bda ? VK_NULL_HANDLE
                                                       : hybrid_alloc_ds(dev, hs->desc_pool, hs->p_s1_head_bda_gpu.dsl);
            sl->ds_s1_head_bda_ane  = hybrid_alloc_ds(dev, hs->desc_pool, hs->p_s1_head_bda_ane.dsl);
            sl->ds_s1_head_bda_ane_r = hybrid_alloc_ds(dev, hs->desc_pool, hs->p_s1_head_bda_ane.dsl);
        }

        if (!sl->ds_stem_sampled || !sl->ds_stem_storage ||
            !sl->ds_tile_pack_sampled || !sl->ds_tile_pack_storage ||
            !sl->ds_s1_head || !sl->ds_tile_stitch ||
            (!hs->use_cmat_bda && !sl->ds_s1_enc_b1) ||
            !sl->ds_s1_down_ane || !sl->ds_s1_up_ane ||
            !sl->ds_scratch_unpack_gpu || !sl->ds_scratch_unpack_ane || !sl->ds_scratch_unpack_ane_r ||
            !sl->ds_scratch_pack_gpu || !sl->ds_scratch_pack_ane || !sl->ds_scratch_pack_ane_r ||
            (hs->use_cmat && (!sl->ds_s1_scratch_in || !sl->ds_s1_scratch_out ||
                              (!hs->use_cmat_bda && !sl->ds_s1_head_bda_gpu) ||
                              !sl->ds_s1_head_bda_ane || !sl->ds_s1_head_bda_ane_r))) {
            return false;
        }

        VkFenceCreateInfo fci;
        memset(&fci, 0, sizeof(fci));
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        if (dev->vt.CreateFence(dev->device, &fci, NULL, &sl->recycle_fence) != VK_SUCCESS) {
            return false;
        }
    }

    if (hs->tl_slot_done == VK_NULL_HANDLE &&
        dev->vt.CreateSemaphore && dev->vt.WaitSemaphores &&
        (dev->timeline_semaphore_enabled || dev->opaque_timeline_supported)) {
        VkSemaphoreTypeCreateInfo tci;
        memset(&tci, 0, sizeof(tci));
        tci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
        tci.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        tci.initialValue = 0ULL;

        VkSemaphoreCreateInfo sci;
        memset(&sci, 0, sizeof(sci));
        sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        sci.pNext = &tci;
        (void)dev->vt.CreateSemaphore(dev->device, &sci, NULL, &hs->tl_slot_done);
    }

    hs->pipelines_ready = true;
    layer_log_info("Initialized Borealis FP16 hybrid pipelines (path=%s, robust_dis=%d)",
                   hs->use_cmat_bda ? "cmat-8x8-bda" : (hs->use_cmat ? "cmat-8x8" : "scalar-2x2"),
                   (int)dev->pipeline_robustness_supported);
    return true;
}

static bool ensure_hybrid_cmd_pool_locked(DeviceData *dev, uint32_t qf) {
    VkHybridExecState *hs = &dev->hybrid;
    if (hs->cmd_pool != VK_NULL_HANDLE && hs->cmd_pool_qf == qf) {
        return true;
    }
    if (hs->cmd_pool != VK_NULL_HANDLE) {
        dev->vt.DestroyCommandPool(dev->device, hs->cmd_pool, NULL);
        hs->cmd_pool = VK_NULL_HANDLE;
        for (uint32_t i = 0; i < HYBRID_FRAME_SLOTS; ++i) {
            hs->slots[i].cmd_gpu_unet = VK_NULL_HANDLE;
            hs->slots[i].cmd_tile_pack = VK_NULL_HANDLE;
            hs->slots[i].cmd_tile_unpack = VK_NULL_HANDLE;
            hs->slots[i].cmd_s1_enc = VK_NULL_HANDLE;
            hs->slots[i].cmd_s1_dec = VK_NULL_HANDLE;
            hs->slots[i].cmd_gpu_unet_cache.valid = false;
            hs->slots[i].cmd_tile_pack_cache.valid = false;
        }
    }

    VkCommandPoolCreateInfo cp_ci;
    memset(&cp_ci, 0, sizeof(cp_ci));
    cp_ci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cp_ci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cp_ci.queueFamilyIndex = qf;
    if (dev->vt.CreateCommandPool(dev->device, &cp_ci, NULL, &hs->cmd_pool) != VK_SUCCESS) {
        return false;
    }

    VkCommandBufferAllocateInfo cb_ai;
    memset(&cb_ai, 0, sizeof(cb_ai));
    cb_ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cb_ai.commandPool = hs->cmd_pool;
    cb_ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cb_ai.commandBufferCount = 5U * HYBRID_FRAME_SLOTS;

    VkCommandBuffer bufs[5U * HYBRID_FRAME_SLOTS];
    memset(bufs, 0, sizeof(bufs));
    if (dev->vt.AllocateCommandBuffers(dev->device, &cb_ai, bufs) != VK_SUCCESS) {
        dev->vt.DestroyCommandPool(dev->device, hs->cmd_pool, NULL);
        hs->cmd_pool = VK_NULL_HANDLE;
        return false;
    }
    for (uint32_t i = 0; i < HYBRID_FRAME_SLOTS; ++i) {
        hs->slots[i].cmd_gpu_unet    = bufs[5U * i + 0U];
        hs->slots[i].cmd_tile_pack   = bufs[5U * i + 1U];
        hs->slots[i].cmd_tile_unpack = bufs[5U * i + 2U];
        hs->slots[i].cmd_s1_enc      = bufs[5U * i + 3U];
        hs->slots[i].cmd_s1_dec      = bufs[5U * i + 4U];
    }
    hs->cmd_pool_qf = qf;
    return true;
}

static void update_static_descriptors_locked(DeviceData *dev) {
    VkHybridExecState *hs = &dev->hybrid;
    if (!hs->pipelines_ready || !hs->weights_loaded || !hs->scratch_ready) {
        return;
    }

    struct {
        VkDescriptorSet ds;
        int sid;
        VkBuffer src;
        VkBuffer dst;
    } s3_binds[12] = {
        { hs->ds_e1_b0,  FSR4_GPU_SLICE_E1_B0,  hs->b_s1_a.buffer,       hs->b_s1_b.buffer },
        { hs->ds_e1_b1,  FSR4_GPU_SLICE_E1_B1,  hs->b_s1_b.buffer,       hs->b_s1_skip_unet.buffer },
        { hs->ds_down12, FSR4_GPU_SLICE_DOWN12, hs->b_s1_skip_unet.buffer, hs->b_s2_a.buffer },
        { hs->ds_e2_b0,  FSR4_GPU_SLICE_E2_B0,  hs->b_s2_a.buffer,       hs->b_s2_b.buffer },
        { hs->ds_e2_b1,  FSR4_GPU_SLICE_E2_B1,  hs->b_s2_b.buffer,       hs->b_s2_skip.buffer },
        { hs->ds_down23, FSR4_GPU_SLICE_DOWN23, hs->b_s2_skip.buffer,    hs->b_s3_a.buffer },
        { hs->ds_b3_b0,  FSR4_GPU_SLICE_B3_B0,  hs->b_s3_a.buffer,       hs->b_s3_b.buffer },
        { hs->ds_b3_b1,  FSR4_GPU_SLICE_B3_B1,  hs->b_s3_b.buffer,       hs->b_s3_a.buffer },
        { hs->ds_b3_b2,  FSR4_GPU_SLICE_B3_B2,  hs->b_s3_a.buffer,       hs->b_s3_b.buffer },
        { hs->ds_d2_b0,  FSR4_GPU_SLICE_D2_B0,  hs->b_s2_a.buffer,       hs->b_s2_b.buffer },
        { hs->ds_d2_b1,  FSR4_GPU_SLICE_D2_B1,  hs->b_s2_b.buffer,       hs->b_s2_a.buffer },
        { hs->ds_d1_b0,  FSR4_GPU_SLICE_D1_B0,  hs->b_s1_a.buffer,       hs->b_s1_b.buffer },
    };

    for (size_t i = 0; i < 12U; ++i) {
        if (s3_binds[i].ds == VK_NULL_HANDLE) {
            continue;
        }
        int sid = s3_binds[i].sid;
        VkDescriptorBufferInfo bi[3] = {
            { s3_binds[i].src, 0U, VK_WHOLE_SIZE },
            { hs->b_weights.buffer, hs->slices[sid].off, hs->slices[sid].bytes },
            { s3_binds[i].dst, 0U, VK_WHOLE_SIZE },
        };
        write_ds_ssbos(dev, s3_binds[i].ds, bi, 3U);
    }

    VkDescriptorBufferInfo up32[4] = {
        { hs->b_s3_b.buffer, 0U, VK_WHOLE_SIZE },
        { hs->b_s2_skip.buffer, 0U, VK_WHOLE_SIZE },
        { hs->b_weights.buffer, hs->slices[FSR4_GPU_SLICE_UP32].off, hs->slices[FSR4_GPU_SLICE_UP32].bytes },
        { hs->b_s2_a.buffer, 0U, VK_WHOLE_SIZE },
    };
    write_ds_ssbos(dev, hs->ds_up32, up32, 4U);

    VkDescriptorBufferInfo up21[4] = {
        { hs->b_s2_a.buffer, 0U, VK_WHOLE_SIZE },
        { hs->b_s1_skip_unet.buffer, 0U, VK_WHOLE_SIZE },
        { hs->b_weights.buffer, hs->slices[FSR4_GPU_SLICE_UP21].off, hs->slices[FSR4_GPU_SLICE_UP21].bytes },
        { hs->b_s1_a.buffer, 0U, VK_WHOLE_SIZE },
    };
    write_ds_ssbos(dev, hs->ds_up21, up21, 4U);

    if (hs->use_cmat && !hs->use_cmat_bda) {
        VkDescriptorBufferInfo e1_down12[5] = {
            { hs->b_s1_b.buffer, 0U, VK_WHOLE_SIZE },
            { hs->b_weights.buffer, hs->slices[FSR4_GPU_SLICE_E1_B1].off, hs->slices[FSR4_GPU_SLICE_E1_B1].bytes },
            { hs->b_weights.buffer, hs->slices[FSR4_GPU_SLICE_DOWN12].off, hs->slices[FSR4_GPU_SLICE_DOWN12].bytes },
            { hs->b_s1_skip_unet.buffer, 0U, VK_WHOLE_SIZE },
            { hs->b_s2_a.buffer, 0U, VK_WHOLE_SIZE },
        };
        write_ds_ssbos(dev, hs->ds_e1_b1_down12, e1_down12, 5U);

        VkDescriptorBufferInfo e2_down23[5] = {
            { hs->b_s2_b.buffer, 0U, VK_WHOLE_SIZE },
            { hs->b_weights.buffer, hs->slices[FSR4_GPU_SLICE_E2_B1].off, hs->slices[FSR4_GPU_SLICE_E2_B1].bytes },
            { hs->b_weights.buffer, hs->slices[FSR4_GPU_SLICE_DOWN23].off, hs->slices[FSR4_GPU_SLICE_DOWN23].bytes },
            { hs->b_s2_skip.buffer, 0U, VK_WHOLE_SIZE },
            { hs->b_s3_a.buffer, 0U, VK_WHOLE_SIZE },
        };
        write_ds_ssbos(dev, hs->ds_e2_b1_down23, e2_down23, 5U);

        VkDescriptorBufferInfo b3_up32[5] = {
            { hs->b_s3_a.buffer, 0U, VK_WHOLE_SIZE },
            { hs->b_s2_skip.buffer, 0U, VK_WHOLE_SIZE },
            { hs->b_weights.buffer, hs->slices[FSR4_GPU_SLICE_B3_B2].off, hs->slices[FSR4_GPU_SLICE_B3_B2].bytes },
            { hs->b_weights.buffer, hs->slices[FSR4_GPU_SLICE_UP32].off, hs->slices[FSR4_GPU_SLICE_UP32].bytes },
            { hs->b_s2_a.buffer, 0U, VK_WHOLE_SIZE },
        };
        write_ds_ssbos(dev, hs->ds_b3_b2_up32, b3_up32, 5U);

        VkDescriptorBufferInfo d2_up21[5] = {
            { hs->b_s2_b.buffer, 0U, VK_WHOLE_SIZE },
            { hs->b_s1_skip_unet.buffer, 0U, VK_WHOLE_SIZE },
            { hs->b_weights.buffer, hs->slices[FSR4_GPU_SLICE_D2_B1].off, hs->slices[FSR4_GPU_SLICE_D2_B1].bytes },
            { hs->b_weights.buffer, hs->slices[FSR4_GPU_SLICE_UP21].off, hs->slices[FSR4_GPU_SLICE_UP21].bytes },
            { hs->b_s1_a.buffer, 0U, VK_WHOLE_SIZE },
        };
        write_ds_ssbos(dev, hs->ds_d2_b1_up21, d2_up21, 5U);
    }
}

static bool wait_hybrid_ane_slot_unlocked(DeviceData *dev, uint32_t slot_idx) {
    VkHybridExecState *hs = &dev->hybrid;
    if (slot_idx >= HYBRID_FRAME_SLOTS) {
        return false;
    }

    bool wait_ane = false;
    pthread_mutex_lock(&hs->lock);
    wait_ane = dev->hybrid_slot_ane_pending[slot_idx];
    pthread_mutex_unlock(&hs->lock);
    if (!wait_ane) {
        return true;
    }

    /*
     * ANE routes (HYBRID_TILE / HYBRID_SCALE1 / PURE_ANE scratch) reuse
     * dev->hybrid.slots[slot_idx] while signaling dev->ane.tl_slot_done /
     * recycle_fence. Wait directly on the ANE slot's Vulkan completion sync
     * (works even after ANE session_quarantined fallback to GPU_FP16).
     */
    VkFence ane_fence = VK_NULL_HANDLE;
    VkSemaphore ane_tl_sem = VK_NULL_HANDLE;
    uint64_t ane_tl_pt = 0ULL;

    pthread_mutex_lock(&dev->ane_lock);
    if (dev->ane.slots[slot_idx].recycle_fence_pending) {
        ane_fence = dev->ane.slots[slot_idx].recycle_fence;
    }
    if (dev->ane.slots[slot_idx].slot_done_point != 0ULL &&
        dev->ane.tl_slot_done != VK_NULL_HANDLE) {
        ane_tl_sem = dev->ane.tl_slot_done;
        ane_tl_pt = dev->ane.slots[slot_idx].slot_done_point;
    }
    pthread_mutex_unlock(&dev->ane_lock);

    if (ane_tl_sem != VK_NULL_HANDLE && ane_tl_pt != 0ULL && dev->vt.WaitSemaphores) {
        VkSemaphoreWaitInfo wi;
        memset(&wi, 0, sizeof(wi));
        wi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
        wi.semaphoreCount = 1U;
        wi.pSemaphores = &ane_tl_sem;
        wi.pValues = &ane_tl_pt;
        uint64_t timeout_ns = (uint64_t)dev->timeout_ms * 1000000ULL;
        if (dev->vt.WaitSemaphores(dev->device, &wi, timeout_ns) != VK_SUCCESS) {
            return false;
        }
        pthread_mutex_lock(&dev->ane_lock);
        if (dev->ane.slots[slot_idx].slot_done_point == ane_tl_pt) {
            dev->ane.slots[slot_idx].slot_done_point = 0ULL;
        }
        pthread_mutex_unlock(&dev->ane_lock);
    }

    if (ane_fence != VK_NULL_HANDLE && dev->vt.WaitForFences) {
        uint64_t timeout_ns = (uint64_t)dev->timeout_ms * 1000000ULL;
        if (dev->vt.WaitForFences(dev->device, 1U, &ane_fence, VK_TRUE, timeout_ns) != VK_SUCCESS) {
            return false;
        }
        if (dev->vt.ResetFences) {
            (void)dev->vt.ResetFences(dev->device, 1U, &ane_fence);
        }
        pthread_mutex_lock(&dev->ane_lock);
        dev->ane.slots[slot_idx].recycle_fence_pending = false;
        pthread_mutex_unlock(&dev->ane_lock);
    }

    pthread_mutex_lock(&hs->lock);
    dev->hybrid_slot_ane_pending[slot_idx] = false;
    pthread_mutex_unlock(&hs->lock);
    return true;
}

static void drain_all_gpu_slots_unlocked(DeviceData *dev) {
    VkHybridExecState *hs = &dev->hybrid;
    VkFence fences[HYBRID_FRAME_SLOTS];
    uint32_t fslots[HYBRID_FRAME_SLOTS];
    uint32_t fcnt = 0U;
    VkSemaphore tl_sem = VK_NULL_HANDLE;
    uint64_t tl_max = 0ULL;

    pthread_mutex_lock(&hs->lock);
    for (uint32_t i = 0; i < HYBRID_FRAME_SLOTS; ++i) {
        if (hs->slots[i].recycle_fence_pending && hs->slots[i].recycle_fence != VK_NULL_HANDLE) {
            fences[fcnt] = hs->slots[i].recycle_fence;
            fslots[fcnt] = i;
            fcnt++;
        }
        if (hs->slots[i].slot_done_point > tl_max) {
            tl_max = hs->slots[i].slot_done_point;
        }
    }
    if (tl_max != 0ULL) {
        tl_sem = hs->tl_slot_done;
    }
    pthread_mutex_unlock(&hs->lock);

    if (tl_sem != VK_NULL_HANDLE && tl_max != 0ULL && dev->vt.WaitSemaphores) {
        VkSemaphoreWaitInfo wi;
        memset(&wi, 0, sizeof(wi));
        wi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
        wi.semaphoreCount = 1U;
        wi.pSemaphores = &tl_sem;
        wi.pValues = &tl_max;
        uint64_t timeout_ns = (uint64_t)dev->timeout_ms * 1000000ULL;
        (void)dev->vt.WaitSemaphores(dev->device, &wi, timeout_ns);
    }
    if (fcnt > 0U && dev->vt.WaitForFences) {
        uint64_t timeout_ns = (uint64_t)dev->timeout_ms * 1000000ULL;
        if (dev->vt.WaitForFences(dev->device, fcnt, fences, VK_TRUE, timeout_ns) == VK_SUCCESS &&
            dev->vt.ResetFences) {
            (void)dev->vt.ResetFences(dev->device, fcnt, fences);
        }
    }

    pthread_mutex_lock(&hs->lock);
    for (uint32_t i = 0; i < fcnt; ++i) {
        hs->slots[fslots[i]].recycle_fence_pending = false;
    }
    if (tl_max != 0ULL) {
        for (uint32_t i = 0; i < HYBRID_FRAME_SLOTS; ++i) {
            if (hs->slots[i].slot_done_point <= tl_max) {
                hs->slots[i].slot_done_point = 0ULL;
            }
        }
    }
    pthread_mutex_unlock(&hs->lock);

    for (uint32_t i = 0; i < HYBRID_FRAME_SLOTS; ++i) {
        (void)wait_hybrid_ane_slot_unlocked(dev, i);
    }
}

/* Ensure weights for `(model_hash, preset)` are loaded & uploaded into b_weights */
static bool ensure_weights_loaded(
    DeviceData *dev,
    uint64_t model_hash,
    bool has_preset,
    uint32_t preset)
{
    VkHybridExecState *hs = &dev->hybrid;
    if (!dev->gpu_fp16_supported) {
        return false;
    }

    /* Fast path: check cached weights BEFORE any getenv()/stat()/access() syscalls */
    pthread_mutex_lock(&hs->lock);
    if (hs->pipelines_ready &&
        hs->weights_loaded &&
        hs->loaded_model_hash == model_hash &&
        hs->loaded_has_preset == has_preset &&
        (!has_preset || hs->loaded_preset == preset)) {
        pthread_mutex_unlock(&hs->lock);
        return true;
    }
    pthread_mutex_unlock(&hs->lock);

    char resolved_path[512];
    bool used_fallback = false;
    if (vk_hybrid_resolve_weights_path_preset(
            NULL, model_hash, has_preset, preset, &used_fallback,
            resolved_path, sizeof(resolved_path)) != 0) {
        if (has_preset && preset <= FSR4_ANE_PRESET_MAX) {
            pthread_mutex_lock(&hs->lock);
            uint32_t bit = 1U << preset;
            bool should_warn = (hs->preset_warn_mask & bit) == 0U;
            hs->preset_warn_mask |= bit;
            pthread_mutex_unlock(&hs->lock);
            if (should_warn) {
                layer_log_warn("No matching FSR 4 preset-%u weights (expected fsr4_%016llx_p%u.fsr4w); "
                               "refusing mismatched default weights",
                               preset, (unsigned long long)model_hash, preset);
            }
        }
        return false;
    }

    if (used_fallback && has_preset && preset <= FSR4_ANE_PRESET_MAX) {
        pthread_mutex_lock(&hs->lock);
        uint32_t bit = 1U << preset;
        bool should_warn = (hs->preset_warn_mask & bit) == 0U;
        hs->preset_warn_mask |= bit;
        pthread_mutex_unlock(&hs->lock);
        if (should_warn) {
            layer_log_warn("No exact preset-%u weights (fsr4_%016llx_p%u.fsr4w); using %s",
                           preset, (unsigned long long)model_hash, preset, resolved_path);
        }
    }

    pthread_mutex_lock(&hs->lock);
    if (!ensure_hybrid_pipelines_locked(dev)) {
        pthread_mutex_unlock(&hs->lock);
        return false;
    }
    if (hs->weights_loaded &&
        strcmp(hs->loaded_weights_path, resolved_path) == 0) {
        /* Same .fsr4w file on disk (e.g. preset 0..4 sharing default weights): update cache tag without re-uploading */
        hs->loaded_model_hash = model_hash;
        hs->loaded_has_preset = has_preset;
        hs->loaded_preset = preset;
        pthread_mutex_unlock(&hs->lock);
        return true;
    }
    bool use_cmat = hs->use_cmat;
    bool had_old = hs->weights_loaded;
    pthread_mutex_unlock(&hs->lock);

    /* Load and pack weights from disk OUTSIDE locks */
    fsr4_hybrid_weights_t fw;
    if (!fsr4_hybrid_load_weights_dir(resolved_path, &fw)) {
        layer_log_warn("Failed to load .fsr4w weights from %s", resolved_path);
        return false;
    }

    uint32_t ssbo_align = (uint32_t)dev->phys_props.limits.minStorageBufferOffsetAlignment;
    if (ssbo_align < 16U) {
        ssbo_align = 256U;
    }

    fsr4_hybrid_gpu_weights_t gw;
    if (!fsr4_hybrid_pack_gpu_weights(&fw, ssbo_align, use_cmat, &gw)) {
        fsr4_hybrid_weights_free(&fw);
        layer_log_err("Failed to pack GPU weights (%s)", use_cmat ? "cmat-8x8" : "scalar-2x2");
        return false;
    }
    fsr4_hybrid_weights_free(&fw);

    if (had_old) {
        drain_all_gpu_slots_unlocked(dev);
    }

    VkHybridBuffer new_wbuf;
    VkMemoryPropertyFlags pref = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                 VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    VkMemoryPropertyFlags req  = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                 VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    if (!hybrid_buf_create_auto(dev, gw.blob_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, pref, req, &new_wbuf)) {
        fsr4_hybrid_gpu_weights_free(&gw);
        layer_log_err("Failed to allocate GPU weight buffer (%zu B)", gw.blob_bytes);
        return false;
    }

    if (dev->vt.MapMemory && dev->vt.UnmapMemory) {
        void *mapped = NULL;
        if (dev->vt.MapMemory(dev->device, new_wbuf.memory, 0U, gw.blob_bytes, 0U, &mapped) != VK_SUCCESS ||
            !mapped) {
            hybrid_buf_destroy(dev, &new_wbuf);
            fsr4_hybrid_gpu_weights_free(&gw);
            layer_log_err("Failed to map GPU weight buffer");
            return false;
        }
        memcpy(mapped, gw.blob, gw.blob_bytes);
        dev->vt.UnmapMemory(dev->device, new_wbuf.memory);
    }

    VkHybridBuffer old_wbuf;
    memset(&old_wbuf, 0, sizeof(old_wbuf));

    pthread_mutex_lock(&hs->lock);
    old_wbuf = hs->b_weights;
    hs->b_weights = new_wbuf;
    memcpy(hs->slices, gw.slices, sizeof(hs->slices));
    hs->weights_loaded = true;
    hs->loaded_model_hash = model_hash;
    hs->loaded_has_preset = has_preset;
    hs->loaded_preset = preset;
    snprintf(hs->loaded_weights_path, sizeof(hs->loaded_weights_path), "%s", resolved_path);
    hs->state_generation++;
    hs->route_cache.valid = false;
    for (uint32_t i = 0; i < HYBRID_FRAME_SLOTS; ++i) {
        hs->slots[i].ds_s1_scratch_in_cache.valid = false;
        hs->slots[i].ds_s1_scratch_out_cache.valid = false;
        hs->slots[i].ds_s1_head_bda_gpu_cache.valid = false;
        hs->slots[i].ds_s1_head_bda_ane_cache.valid = false;
        hs->slots[i].ds_s1_head_bda_ane_r_cache.valid = false;
    }
    update_static_descriptors_locked(dev);
    pthread_mutex_unlock(&hs->lock);

    hybrid_buf_destroy(dev, &old_wbuf);
    fsr4_hybrid_gpu_weights_free(&gw);

    layer_log_info("Cached GPU-packed FSR 4 weights (%s, %zu B, path=%s)",
                   use_cmat ? "cmat-8x8" : "scalar-2x2",
                   (size_t)new_wbuf.size, resolved_path);
    return true;
}

static bool ensure_scratch_buffers(
    DeviceData *dev,
    uint32_t out_w,
    uint32_t max_strip_h,
    uint64_t *out_gen)
{
    VkHybridExecState *hs = &dev->hybrid;
    uint32_t exec_w = fsr4_align_up_u32(out_w, 8U);
    uint32_t exec_h = fsr4_align_up_u32(max_strip_h, 8U);
    uint32_t w1 = exec_w / 2U, h1 = exec_h / 2U;
    uint32_t w2 = w1 / 2U,     h2 = h1 / 2U;
    uint32_t w3 = w2 / 2U,     h3 = h2 / 2U;

    uint64_t req_s1 = fsr4_gpu_packed_skip_bytes(16U, h1, w1);
    uint64_t req_s2 = fsr4_gpu_packed_skip_bytes(32U, h2, w2);
    uint64_t req_s3 = fsr4_gpu_packed_skip_bytes(64U, h3, w3);

    pthread_mutex_lock(&hs->lock);
    if (hs->scratch_ready &&
        hs->cap_s1_bytes >= req_s1 &&
        hs->cap_s2_bytes >= req_s2 &&
        hs->cap_s3_bytes >= req_s3) {
        if (out_gen) {
            *out_gen = hs->state_generation;
        }
        pthread_mutex_unlock(&hs->lock);
        return true;
    }
    bool had_old = hs->scratch_ready;
    pthread_mutex_unlock(&hs->lock);

    if (had_old) {
        drain_all_gpu_slots_unlocked(dev);
        /* Also wait for any active ANE slots if sharing resolution */
        if (dev->vt.DeviceWaitIdle) {
            (void)dev->vt.DeviceWaitIdle(dev->device);
        }
    }

    VkBufferUsageFlags su = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    VkMemoryPropertyFlags dl = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;

    VkHybridBuffer nb_s1_a, nb_s1_b, nb_s1_skip_u, nb_s1_skip_bk[HYBRID_MAX_BANKS];
    VkHybridBuffer nb_s2_a, nb_s2_b, nb_s2_skip, nb_s3_a, nb_s3_b;
    memset(&nb_s1_a, 0, sizeof(nb_s1_a));
    memset(&nb_s1_b, 0, sizeof(nb_s1_b));
    memset(&nb_s1_skip_u, 0, sizeof(nb_s1_skip_u));
    memset(nb_s1_skip_bk, 0, sizeof(nb_s1_skip_bk));
    memset(&nb_s2_a, 0, sizeof(nb_s2_a));
    memset(&nb_s2_b, 0, sizeof(nb_s2_b));
    memset(&nb_s2_skip, 0, sizeof(nb_s2_skip));
    memset(&nb_s3_a, 0, sizeof(nb_s3_a));
    memset(&nb_s3_b, 0, sizeof(nb_s3_b));

    bool ok =
        hybrid_buf_create_auto(dev, req_s1, su, dl, 0U, &nb_s1_a) &&
        hybrid_buf_create_auto(dev, req_s1, su, dl, 0U, &nb_s1_b) &&
        hybrid_buf_create_auto(dev, req_s1, su, dl, 0U, &nb_s1_skip_u) &&
        hybrid_buf_create_auto(dev, req_s2, su, dl, 0U, &nb_s2_a) &&
        hybrid_buf_create_auto(dev, req_s2, su, dl, 0U, &nb_s2_b) &&
        hybrid_buf_create_auto(dev, req_s2, su, dl, 0U, &nb_s2_skip) &&
        hybrid_buf_create_auto(dev, req_s3, su, dl, 0U, &nb_s3_a) &&
        hybrid_buf_create_auto(dev, req_s3, su, dl, 0U, &nb_s3_b);
    for (uint32_t b = 0; ok && b < HYBRID_MAX_BANKS; ++b) {
        ok = hybrid_buf_create_auto(dev, req_s1, su, dl, 0U, &nb_s1_skip_bk[b]);
    }
    if (!ok) {
        hybrid_buf_destroy(dev, &nb_s1_a);
        hybrid_buf_destroy(dev, &nb_s1_b);
        hybrid_buf_destroy(dev, &nb_s1_skip_u);
        for (uint32_t b = 0; b < HYBRID_MAX_BANKS; ++b) {
            hybrid_buf_destroy(dev, &nb_s1_skip_bk[b]);
        }
        hybrid_buf_destroy(dev, &nb_s2_a);
        hybrid_buf_destroy(dev, &nb_s2_b);
        hybrid_buf_destroy(dev, &nb_s2_skip);
        hybrid_buf_destroy(dev, &nb_s3_a);
        hybrid_buf_destroy(dev, &nb_s3_b);
        return false;
    }

    VkHybridBuffer old[8 + HYBRID_MAX_BANKS];
    memset(old, 0, sizeof(old));

    pthread_mutex_lock(&hs->lock);
    old[0] = hs->b_s1_a;         hs->b_s1_a = nb_s1_a;
    old[1] = hs->b_s1_b;         hs->b_s1_b = nb_s1_b;
    old[2] = hs->b_s1_skip_unet; hs->b_s1_skip_unet = nb_s1_skip_u;
    old[3] = hs->b_s2_a;         hs->b_s2_a = nb_s2_a;
    old[4] = hs->b_s2_b;         hs->b_s2_b = nb_s2_b;
    old[5] = hs->b_s2_skip;      hs->b_s2_skip = nb_s2_skip;
    old[6] = hs->b_s3_a;         hs->b_s3_a = nb_s3_a;
    old[7] = hs->b_s3_b;         hs->b_s3_b = nb_s3_b;
    for (uint32_t b = 0; b < HYBRID_MAX_BANKS; ++b) {
        old[8U + b] = hs->b_s1_skip_bank[b];
        hs->b_s1_skip_bank[b] = nb_s1_skip_bk[b];
    }
    hs->cap_s1_bytes = req_s1;
    hs->cap_s2_bytes = req_s2;
    hs->cap_s3_bytes = req_s3;
    hs->scratch_ready = true;
    hs->state_generation++;
    hs->route_cache.valid = false;
    for (uint32_t i = 0; i < HYBRID_FRAME_SLOTS; ++i) {
        hs->slots[i].ds_scratch_unpack_gpu_cache.valid = false;
        hs->slots[i].ds_scratch_unpack_ane_cache.valid = false;
        hs->slots[i].ds_scratch_unpack_ane_r_cache.valid = false;
        hs->slots[i].ds_scratch_pack_gpu_cache.valid = false;
        hs->slots[i].ds_scratch_pack_ane_cache.valid = false;
        hs->slots[i].ds_scratch_pack_ane_r_cache.valid = false;
        hs->slots[i].ds_s1_scratch_in_cache.valid = false;
        hs->slots[i].ds_s1_scratch_out_cache.valid = false;
        hs->slots[i].ds_s1_head_bda_gpu_cache.valid = false;
        hs->slots[i].ds_s1_head_bda_ane_cache.valid = false;
        hs->slots[i].ds_s1_head_bda_ane_r_cache.valid = false;
    }
    update_static_descriptors_locked(dev);
    if (out_gen) {
        *out_gen = hs->state_generation;
    }
    pthread_mutex_unlock(&hs->lock);

    for (size_t i = 0; i < 8U + HYBRID_MAX_BANKS; ++i) {
        hybrid_buf_destroy(dev, &old[i]);
    }
    return true;
}

/* -------------------------------------------------------------------------
 * Lifecycle
 * ------------------------------------------------------------------------- */

void vk_hybrid_exec_init(DeviceData *dev) {
    memset(&dev->hybrid, 0, sizeof(dev->hybrid));
    pthread_mutex_init(&dev->hybrid.lock, NULL);
    pthread_cond_init(&dev->hybrid_submit_cv, NULL);
    dev->hybrid_active_submits = 0U;
    dev->hybrid_realloc_waiters = 0U;
    memset(dev->hybrid_slot_ane_pending, 0, sizeof(dev->hybrid_slot_ane_pending));
    memset(dev->hybrid_slot_head_meta_bda, 0, sizeof(dev->hybrid_slot_head_meta_bda));
    memset(dev->hybrid_slot_head_meta_w, 0, sizeof(dev->hybrid_slot_head_meta_w));
    memset(dev->hybrid_slot_head_meta_h, 0, sizeof(dev->hybrid_slot_head_meta_h));
    dev->hybrid.lock_init = true;
    dev->hybrid.cmd_pool_qf = UINT32_MAX;
    dev->hybrid.state_generation = 1ULL;
}

void vk_hybrid_submit_begin(DeviceData *dev) {
    if (!dev || !dev->hybrid.lock_init) {
        return;
    }
    VkHybridExecState *hs = &dev->hybrid;
    pthread_mutex_lock(&hs->lock);
    while (dev->hybrid_realloc_waiters > 0U) {
        pthread_cond_wait(&dev->hybrid_submit_cv, &hs->lock);
    }
    dev->hybrid_active_submits++;
    pthread_mutex_unlock(&hs->lock);
}

void vk_hybrid_submit_end(DeviceData *dev) {
    if (!dev || !dev->hybrid.lock_init) {
        return;
    }
    VkHybridExecState *hs = &dev->hybrid;
    pthread_mutex_lock(&hs->lock);
    if (dev->hybrid_active_submits > 0U) {
        dev->hybrid_active_submits--;
        if (dev->hybrid_active_submits == 0U && dev->hybrid_realloc_waiters > 0U) {
            pthread_cond_broadcast(&dev->hybrid_submit_cv);
        }
    }
    pthread_mutex_unlock(&hs->lock);
}

void vk_hybrid_mark_slot_ane_pending(DeviceData *dev, uint32_t slot_idx) {
    if (!dev || !dev->hybrid.lock_init || slot_idx >= HYBRID_FRAME_SLOTS) {
        return;
    }
    VkHybridExecState *hs = &dev->hybrid;
    pthread_mutex_lock(&hs->lock);
    dev->hybrid_slot_ane_pending[slot_idx] = true;
    pthread_mutex_unlock(&hs->lock);
}

void vk_hybrid_exec_destroy(DeviceData *dev) {
    VkHybridExecState *hs = &dev->hybrid;
    if (!hs->lock_init) {
        return;
    }

    /* Caller (layer_vkDestroyDevice via vk_ane_interop_destroy) has already called vkDeviceWaitIdle. */
    pthread_mutex_lock(&hs->lock);

    hybrid_buf_destroy(dev, &hs->b_weights);
    hybrid_buf_destroy(dev, &hs->b_s1_a);
    hybrid_buf_destroy(dev, &hs->b_s1_b);
    hybrid_buf_destroy(dev, &hs->b_s1_skip_unet);
    for (uint32_t b = 0; b < HYBRID_MAX_BANKS; ++b) {
        hybrid_buf_destroy(dev, &hs->b_s1_skip_bank[b]);
    }
    hybrid_buf_destroy(dev, &hs->b_s2_a);
    hybrid_buf_destroy(dev, &hs->b_s2_b);
    hybrid_buf_destroy(dev, &hs->b_s2_skip);
    hybrid_buf_destroy(dev, &hs->b_s3_a);
    hybrid_buf_destroy(dev, &hs->b_s3_b);
    hybrid_buf_destroy(dev, &hs->b_dummy);
    hybrid_buf_destroy(dev, &hs->b_head_meta);
    hybrid_buf_destroy(dev, &hs->b_postpass_head);
    hs->head_meta_bda = 0ULL;
    hs->postpass_head_bda = 0ULL;
    hs->cap_postpass_head_bytes = 0ULL;
    hs->head_meta_cached = false;
    hs->head_meta_cached_bda = 0ULL;
    hs->head_meta_cached_stride = 0U;
    hs->head_meta_cached_w_m1 = 0U;
    hs->head_meta_cached_h_m1 = 0U;

    hybrid_buf_destroy(dev, &hs->b_prepass_meta);
    hybrid_buf_destroy(dev, &hs->b_prepass_s1);
    hs->prepass_meta_bda = 0ULL;
    hs->prepass_s1_bda = 0ULL;
    hs->cap_prepass_s1_bytes = 0ULL;
    hs->prepass_bda_armed = false;
    hs->prepass_armed_s1_w = 0U;
    hs->prepass_armed_s1_h = 0U;
    hs->prepass_meta_cached = false;
    hs->prepass_meta_cached_bda = 0ULL;
    hs->prepass_meta_cached_w = 0U;
    hs->prepass_meta_cached_h = 0U;

    if (hs->cmd_pool != VK_NULL_HANDLE && dev->vt.DestroyCommandPool) {
        dev->vt.DestroyCommandPool(dev->device, hs->cmd_pool, NULL);
        hs->cmd_pool = VK_NULL_HANDLE;
    }

    for (uint32_t i = 0; i < HYBRID_FRAME_SLOTS; ++i) {
        if (hs->slots[i].recycle_fence != VK_NULL_HANDLE && dev->vt.DestroyFence) {
            dev->vt.DestroyFence(dev->device, hs->slots[i].recycle_fence, NULL);
            hs->slots[i].recycle_fence = VK_NULL_HANDLE;
        }
        hs->slots[i].cmd_gpu_unet = VK_NULL_HANDLE;
        hs->slots[i].cmd_tile_pack = VK_NULL_HANDLE;
        hs->slots[i].cmd_tile_unpack = VK_NULL_HANDLE;
        hs->slots[i].cmd_s1_enc = VK_NULL_HANDLE;
        hs->slots[i].cmd_s1_dec = VK_NULL_HANDLE;
        hs->slots[i].recycle_fence_pending = false;
        hs->slots[i].slot_done_point = 0ULL;
        hs->slots[i].ds_s1_head_bda_gpu_cache.valid = false;
        hs->slots[i].ds_s1_head_bda_ane_cache.valid = false;
        hs->slots[i].ds_s1_head_bda_ane_r_cache.valid = false;
    }

    if (hs->tl_slot_done != VK_NULL_HANDLE && dev->vt.DestroySemaphore) {
        dev->vt.DestroySemaphore(dev->device, hs->tl_slot_done, NULL);
        hs->tl_slot_done = VK_NULL_HANDLE;
    }
    hs->tl_slot_seq = 0ULL;

    if (hs->desc_pool != VK_NULL_HANDLE && dev->vt.DestroyDescriptorPool) {
        dev->vt.DestroyDescriptorPool(dev->device, hs->desc_pool, NULL);
        hs->desc_pool = VK_NULL_HANDLE;
    }

    hybrid_pipe_destroy(dev, &hs->p_stem_sampled);
    hybrid_pipe_destroy(dev, &hs->p_stem_storage);
    hybrid_pipe_destroy(dev, &hs->p_tile_pack_sampled);
    hybrid_pipe_destroy(dev, &hs->p_tile_pack_storage);
    hybrid_pipe_destroy(dev, &hs->p_s1);
    hybrid_pipe_destroy(dev, &hs->p_s1_head);
    hybrid_pipe_destroy(dev, &hs->p_s2);
    hybrid_pipe_destroy(dev, &hs->p_s3);
    hybrid_pipe_destroy(dev, &hs->p_down);
    hybrid_pipe_destroy(dev, &hs->p_up);
    hybrid_pipe_destroy(dev, &hs->p_s1_down);
    hybrid_pipe_destroy(dev, &hs->p_s2_down);
    hybrid_pipe_destroy(dev, &hs->p_s3_up);
    hybrid_pipe_destroy(dev, &hs->p_s2_up);
    hybrid_pipe_destroy(dev, &hs->p_down_ane);
    hybrid_pipe_destroy(dev, &hs->p_up_ane);
    hybrid_pipe_destroy(dev, &hs->p_stitch);
    hybrid_pipe_destroy(dev, &hs->p_scratch_unpack);
    hybrid_pipe_destroy(dev, &hs->p_scratch_unpack_f16_planar);
    hybrid_pipe_destroy(dev, &hs->p_scratch_pack);
    for (uint32_t ef = 0U; ef < 3U; ++ef) {
        hybrid_pipe_destroy(dev, &hs->p_s1_scratch_in_fmt[ef]);
        hybrid_pipe_destroy(dev, &hs->p_s1_scratch_out_fmt[ef]);
    }
    hybrid_pipe_destroy(dev, &hs->p_s1_head_bda_gpu);
    hybrid_pipe_destroy(dev, &hs->p_s1_head_bda_ane);
    hybrid_pipe_destroy(dev, &hs->p_ane_head_pack);

    hs->pipelines_ready = false;
    hs->weights_loaded = false;
    hs->scratch_ready = false;
    memset(dev->hybrid_slot_ane_pending, 0, sizeof(dev->hybrid_slot_ane_pending));
    memset(dev->hybrid_slot_head_meta_bda, 0, sizeof(dev->hybrid_slot_head_meta_bda));
    memset(dev->hybrid_slot_head_meta_w, 0, sizeof(dev->hybrid_slot_head_meta_w));
    memset(dev->hybrid_slot_head_meta_h, 0, sizeof(dev->hybrid_slot_head_meta_h));

    pthread_mutex_unlock(&hs->lock);
    pthread_cond_destroy(&dev->hybrid_submit_cv);
    pthread_mutex_destroy(&hs->lock);
    hs->lock_init = false;
}

uint64_t vk_hybrid_ensure_postpass_meta(DeviceData *dev) {
    if (!dev || !dev->cmat_postpass_enabled || !dev->bda_supported || !dev->hybrid.lock_init) {
        return 0ULL;
    }
    VkHybridExecState *hs = &dev->hybrid;
    pthread_mutex_lock(&hs->lock);
    if (!hs->b_head_meta.valid) {
        if (!hybrid_buf_create_bda(
                dev, sizeof(Fsr4PostpassHeadMeta),
                VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0U,
                &hs->b_head_meta, &hs->head_meta_bda)) {
            pthread_mutex_unlock(&hs->lock);
            return 0ULL;
        }
        hs->head_meta_cached = false;
    }
    uint64_t bda = hs->head_meta_bda;
    pthread_mutex_unlock(&hs->lock);
    return bda;
}

uint64_t vk_hybrid_ensure_prepass_meta(DeviceData *dev) {
    if (!dev || !dev->cmat_prepass_enabled || !dev->bda_supported || !dev->hybrid.lock_init) {
        return 0ULL;
    }
    VkHybridExecState *hs = &dev->hybrid;
    pthread_mutex_lock(&hs->lock);
    if (!hs->b_prepass_meta.valid) {
        if (!hybrid_buf_create_bda(
                dev, sizeof(Fsr4PrepassMeta),
                VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0U,
                &hs->b_prepass_meta, &hs->prepass_meta_bda)) {
            pthread_mutex_unlock(&hs->lock);
            return 0ULL;
        }
        hs->prepass_meta_cached = false;
    }
    uint64_t bda = hs->prepass_meta_bda;
    pthread_mutex_unlock(&hs->lock);
    return bda;
}

bool vk_hybrid_arm_prepass_s1(DeviceData *dev, uint32_t s1_w, uint32_t s1_h) {
    if (!dev || !dev->cmat_prepass_enabled || !dev->bda_supported || !dev->hybrid.lock_init ||
        s1_w == 0U || s1_h == 0U || (s1_w & 31U) != 0U || (s1_h & 3U) != 0U) {
        return false;
    }
    if (vk_hybrid_ensure_prepass_meta(dev) == 0ULL) {
        return false;
    }

    uint64_t need_bytes = (uint64_t)s1_w * (uint64_t)s1_h * 32ULL;
    VkHybridExecState *hs = &dev->hybrid;
    pthread_mutex_lock(&hs->lock);
    if (!hs->pipelines_ready || !hs->use_cmat_bda || !hs->b_prepass_meta.valid) {
        pthread_mutex_unlock(&hs->lock);
        return false;
    }
    if (hs->b_prepass_s1.valid && hs->cap_prepass_s1_bytes >= need_bytes) {
        hs->prepass_armed_s1_w = s1_w;
        hs->prepass_armed_s1_h = s1_h;
        hs->prepass_bda_armed = true;
        pthread_mutex_unlock(&hs->lock);
        return true;
    }
    pthread_mutex_unlock(&hs->lock);

    /*
     * Allocate the replacement buffer before swapping so we can atomically
     * publish it under hs->lock, quiesce any active sentinel submits that may
     * have recorded the old buffer, drain all GPU/ANE slots + DeviceWaitIdle
     * (covering untracked app-CB prepass writers), and only then destroy old_buf.
     */
    VkHybridBuffer new_buf;
    memset(&new_buf, 0, sizeof(new_buf));
    uint64_t new_bda = 0ULL;
    if (!hybrid_buf_create_bda(
            dev, need_bytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0U,
            &new_buf, &new_bda)) {
        pthread_mutex_lock(&hs->lock);
        hs->prepass_bda_armed = false;
        pthread_mutex_unlock(&hs->lock);
        layer_log_err("Failed to allocate prepass BDA S1 buffer (%llu bytes)",
                      (unsigned long long)need_bytes);
        return false;
    }

    VkHybridBuffer old_buf;
    memset(&old_buf, 0, sizeof(old_buf));
    bool used_new = false;

    pthread_mutex_lock(&hs->lock);
    if (hs->b_prepass_s1.valid && hs->cap_prepass_s1_bytes >= need_bytes) {
        hs->prepass_armed_s1_w = s1_w;
        hs->prepass_armed_s1_h = s1_h;
        hs->prepass_bda_armed = true;
    } else {
        old_buf = hs->b_prepass_s1;
        hs->b_prepass_s1 = new_buf;
        hs->prepass_s1_bda = new_bda;
        hs->cap_prepass_s1_bytes = need_bytes;
        hs->prepass_meta_cached = false;
        hs->state_generation++;
        for (uint32_t i = 0U; i < HYBRID_FRAME_SLOTS; ++i) {
            hs->slots[i].ds_scratch_unpack_gpu_cache.valid = false;
            hs->slots[i].ds_scratch_unpack_ane_cache.valid = false;
            hs->slots[i].ds_scratch_unpack_ane_r_cache.valid = false;
            hs->slots[i].cmd_gpu_unet_cache.valid = false;
            hs->slots[i].cmd_tile_pack_cache.valid = false;
        }
        hs->prepass_armed_s1_w = s1_w;
        hs->prepass_armed_s1_h = s1_h;
        hs->prepass_bda_armed = true;
        used_new = true;
        if (old_buf.valid) {
            dev->hybrid_realloc_waiters++;
            while (dev->hybrid_active_submits > 0U) {
                pthread_cond_wait(&dev->hybrid_submit_cv, &hs->lock);
            }
            dev->hybrid_realloc_waiters--;
            pthread_cond_broadcast(&dev->hybrid_submit_cv);
        }
    }
    pthread_mutex_unlock(&hs->lock);

    if (!used_new) {
        hybrid_buf_destroy(dev, &new_buf);
    } else if (old_buf.valid) {
        drain_all_gpu_slots_unlocked(dev);
        for (uint32_t i = 0U; i < ANE_FRAME_SLOTS; ++i) {
            (void)vk_ane_wait_slot_and_banks_unlocked(dev, i, UINT32_MAX, UINT32_MAX);
        }
        if (dev->vt.DeviceWaitIdle) {
            (void)dev->vt.DeviceWaitIdle(dev->device);
        }
        hybrid_buf_destroy(dev, &old_buf);
    }
    return true;
}

bool vk_hybrid_try_prepare_prepass_cmd(
    DeviceData *dev,
    VkCommandBuffer cmd,
    uint32_t group_count_x,
    uint32_t group_count_y,
    uint32_t *out_s1_w,
    uint32_t *out_s1_h)
{
    if (!dev || !dev->cmat_prepass_enabled || !dev->hybrid.lock_init ||
        group_count_x == 0U || group_count_y == 0U) {
        return false;
    }
    VkHybridExecState *hs = &dev->hybrid;
    uint32_t cand_w = group_count_x * 32U;
    uint32_t cand_h = group_count_y;

    pthread_mutex_lock(&hs->lock);
    if (!hs->prepass_bda_armed || !hs->use_cmat_bda ||
        !hs->b_prepass_meta.valid || !hs->b_prepass_s1.valid ||
        hs->prepass_armed_s1_w != cand_w || hs->prepass_armed_s1_h != cand_h) {
        pthread_mutex_unlock(&hs->lock);
        return false;
    }
    /*
     * Always emit the 64-byte b_prepass_meta update + transfer->compute barrier:
     * this runs at vkCmdDispatch recording time into an app CB that the app may
     * discard, reset, or submit out of order, so caching at record time would
     * poison b_prepass_meta and cause null-BDA GPU faults on subsequent frames.
     */
    if (!dev->vt.CmdUpdateBuffer) {
        pthread_mutex_unlock(&hs->lock);
        return false;
    }
    Fsr4PrepassMeta meta;
    memset(&meta, 0, sizeof(meta));
    meta.s1_bda = hs->prepass_s1_bda;
    meta.s1_w   = cand_w;
    meta.s1_h   = cand_h;
    meta.magic  = FSR4_PREPASS_META_MAGIC;
    dev->vt.CmdUpdateBuffer(cmd, hs->b_prepass_meta.buffer, 0U, sizeof(meta), &meta);
    if (dev->vt.CmdPipelineBarrier) {
        VkMemoryBarrier mb;
        memset(&mb, 0, sizeof(mb));
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        dev->vt.CmdPipelineBarrier(
            cmd,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0, 1U, &mb, 0, NULL, 0, NULL);
    }
    pthread_mutex_unlock(&hs->lock);
    if (out_s1_w) *out_s1_w = cand_w;
    if (out_s1_h) *out_s1_h = cand_h;
    return true;
}

bool vk_hybrid_ensure_postpass_head_ready(
    DeviceData *dev,
    const Fsr4AneSentinelHeader *hdr,
    uint32_t s1_w,
    uint32_t s1_h)
{
    if (!dev || !hdr || !dev->cmat_postpass_enabled || !dev->bda_supported ||
        !dev->hybrid.lock_init || s1_w == 0U || s1_h == 0U) {
        return false;
    }

    uint64_t hash64 = ((uint64_t)hdr->model_hash_hi << 32) | (uint64_t)hdr->model_hash_lo;
    uint32_t preset = 0U;
    bool has_preset = fsr4_ane_header_extract_preset(hdr, &preset);
    if (!ensure_weights_loaded(dev, hash64, has_preset, preset)) {
        return false;
    }
    if (vk_hybrid_ensure_postpass_meta(dev) == 0ULL) {
        return false;
    }

    uint32_t alloc_w = fsr4_align_up_u32(s1_w, 16U);
    uint32_t alloc_h = fsr4_align_up_u32(s1_h, 16U);
    uint64_t need_bytes = (uint64_t)alloc_w * (uint64_t)alloc_h * 32ULL;

    VkHybridExecState *hs = &dev->hybrid;
    pthread_mutex_lock(&hs->lock);
    if (!hs->pipelines_ready || !hs->use_cmat || !hs->weights_loaded ||
        hs->p_s1_head_bda_gpu.pipe == VK_NULL_HANDLE ||
        hs->p_s1_head_bda_ane.pipe == VK_NULL_HANDLE ||
        !hs->b_head_meta.valid) {
        pthread_mutex_unlock(&hs->lock);
        return false;
    }
    if (hs->b_postpass_head.valid && hs->cap_postpass_head_bytes >= need_bytes) {
        pthread_mutex_unlock(&hs->lock);
        return true;
    }
    pthread_mutex_unlock(&hs->lock);

    /*
     * Allocate replacement before swapping: atomically publish new_buf under
     * hs->lock, quiesce active sentinel submits that may hold pre-swap recordings
     * of old_buf, drain all GPU/ANE slots + DeviceWaitIdle (covering any untracked
     * postpass readers), and only then destroy old_buf.
     */
    VkHybridBuffer new_buf;
    memset(&new_buf, 0, sizeof(new_buf));
    uint64_t new_bda = 0ULL;
    if (!hybrid_buf_create_bda(
            dev, need_bytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0U,
            &new_buf, &new_bda)) {
        layer_log_err("Failed to allocate cmat-8x8 v2 postpass BDA head buffer (%llu bytes)",
                      (unsigned long long)need_bytes);
        return false;
    }

    VkHybridBuffer old_buf;
    memset(&old_buf, 0, sizeof(old_buf));
    bool used_new = false;
    bool ready = false;

    pthread_mutex_lock(&hs->lock);
    if (!hs->b_postpass_head.valid || hs->cap_postpass_head_bytes < need_bytes) {
        old_buf = hs->b_postpass_head;
        hs->b_postpass_head = new_buf;
        hs->postpass_head_bda = new_bda;
        hs->cap_postpass_head_bytes = need_bytes;
        hs->head_meta_cached = false;
        hs->state_generation++;
        for (uint32_t i = 0; i < HYBRID_FRAME_SLOTS; ++i) {
            hs->slots[i].ds_s1_head_bda_gpu_cache.valid = false;
            hs->slots[i].ds_s1_head_bda_ane_cache.valid = false;
            hs->slots[i].ds_s1_head_bda_ane_r_cache.valid = false;
            hs->slots[i].cmd_gpu_unet_cache.valid = false;
            dev->hybrid_slot_head_meta_bda[i] = 0ULL;
        }
        used_new = true;
        layer_log_info("Allocated cmat-8x8 v2 postpass BDA head buffer %ux%u (%llu KB, 32 B/px, bda=0x%llx)",
                       alloc_w, alloc_h, (unsigned long long)(need_bytes / 1024ULL),
                       (unsigned long long)hs->postpass_head_bda);
        if (old_buf.valid) {
            dev->hybrid_realloc_waiters++;
            while (dev->hybrid_active_submits > 0U) {
                pthread_cond_wait(&dev->hybrid_submit_cv, &hs->lock);
            }
            dev->hybrid_realloc_waiters--;
            pthread_cond_broadcast(&dev->hybrid_submit_cv);
        }
    }
    ready = hs->b_postpass_head.valid && hs->postpass_head_bda != 0ULL;
    pthread_mutex_unlock(&hs->lock);

    if (!used_new) {
        hybrid_buf_destroy(dev, &new_buf);
    } else if (old_buf.valid) {
        drain_all_gpu_slots_unlocked(dev);
        for (uint32_t i = 0U; i < ANE_FRAME_SLOTS; ++i) {
            (void)vk_ane_wait_slot_and_banks_unlocked(dev, i, UINT32_MAX, UINT32_MAX);
        }
        if (dev->vt.DeviceWaitIdle) {
            (void)dev->vt.DeviceWaitIdle(dev->device);
        }
        hybrid_buf_destroy(dev, &old_buf);
    }
    return ready;
}

bool vk_hybrid_can_run_gpu_only(DeviceData *dev, const Fsr4AneSentinelHeader *hdr) {
    if (!dev || !hdr || !dev->gpu_fp16_supported) {
        return false;
    }
    bool is_scratch = (hdr->flags & FSR4_ANE_FLAG_SCRATCH_POST_STEM) != 0U;
    if (is_scratch) {
        if ((hdr->flags & FSR4_ANE_FLAG_INPUT_IS_BUFFER) == 0U ||
            (hdr->flags & FSR4_ANE_FLAG_OUTPUT_IS_BUFFER) == 0U ||
            hdr->in_channels != 16U || hdr->out_channels != 16U) {
            return false;
        }
    } else {
        if ((hdr->flags & (FSR4_ANE_FLAG_INPUT_IS_BUFFER | FSR4_ANE_FLAG_OUTPUT_IS_BUFFER)) != 0U) {
            return false;
        }
        if (hdr->in_channels != 7U || hdr->out_channels != 8U) {
            return false;
        }
    }
    bool has_env = false;
    fsr4_hybrid_mode_t env_mode = vk_hybrid_parse_mode_env(&has_env);
    if (has_env && env_mode == FSR4_MODE_PURE_ANE) {
        return false;
    }
    if (!has_env && hdr->mode == FSR4_ANE_MODE_PURE_ANE) {
        return false;
    }
    uint64_t hash64 = ((uint64_t)hdr->model_hash_hi << 32) | (uint64_t)hdr->model_hash_lo;
    uint32_t preset = 0U;
    bool has_preset = fsr4_ane_header_extract_preset(hdr, &preset);
    char wpath[512];
    return vk_hybrid_resolve_weights_path_preset(
        NULL, hash64, has_preset, preset, NULL, wpath, sizeof(wpath)) == 0;
}

bool vk_hybrid_wait_gpu_slot_unlocked(DeviceData *dev, uint32_t slot_idx) {
    VkHybridExecState *hs = &dev->hybrid;
    if (slot_idx >= HYBRID_FRAME_SLOTS) {
        return false;
    }

    if (!wait_hybrid_ane_slot_unlocked(dev, slot_idx)) {
        return false;
    }

    VkFence fence = VK_NULL_HANDLE;
    VkSemaphore tl_sem = VK_NULL_HANDLE;
    uint64_t tl_pt = 0ULL;
    pthread_mutex_lock(&hs->lock);
    if (hs->slots[slot_idx].recycle_fence_pending) {
        fence = hs->slots[slot_idx].recycle_fence;
    }
    if (hs->slots[slot_idx].slot_done_point != 0ULL && hs->tl_slot_done != VK_NULL_HANDLE) {
        tl_sem = hs->tl_slot_done;
        tl_pt = hs->slots[slot_idx].slot_done_point;
    }
    pthread_mutex_unlock(&hs->lock);

    if (tl_sem != VK_NULL_HANDLE && tl_pt != 0ULL && dev->vt.WaitSemaphores) {
        VkSemaphoreWaitInfo wi;
        memset(&wi, 0, sizeof(wi));
        wi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
        wi.semaphoreCount = 1U;
        wi.pSemaphores = &tl_sem;
        wi.pValues = &tl_pt;
        uint64_t timeout_ns = (uint64_t)dev->timeout_ms * 1000000ULL;
        if (dev->vt.WaitSemaphores(dev->device, &wi, timeout_ns) != VK_SUCCESS) {
            return false;
        }
        pthread_mutex_lock(&hs->lock);
        if (hs->slots[slot_idx].slot_done_point == tl_pt) {
            hs->slots[slot_idx].slot_done_point = 0ULL;
        }
        pthread_mutex_unlock(&hs->lock);
    }

    if (fence != VK_NULL_HANDLE && dev->vt.WaitForFences) {
        uint64_t timeout_ns = (uint64_t)dev->timeout_ms * 1000000ULL;
        VkResult r = dev->vt.WaitForFences(dev->device, 1U, &fence, VK_TRUE, timeout_ns);
        if (r != VK_SUCCESS) {
            return false;
        }
        if (dev->vt.ResetFences) {
            (void)dev->vt.ResetFences(dev->device, 1U, &fence);
        }
        pthread_mutex_lock(&hs->lock);
        hs->slots[slot_idx].recycle_fence_pending = false;
        pthread_mutex_unlock(&hs->lock);
    }
    return true;
}

/* -------------------------------------------------------------------------
 * Policy-driven Route Selection & Program/Weight Preparation
 * ------------------------------------------------------------------------- */

static bool try_setup_hybrid_tile(
    DeviceData *dev,
    const Fsr4AneSentinelHeader *hdr,
    float gpu_fraction,
    uint32_t halo_px,
    VkHybridRoutePlan *out_plan)
{
    uint64_t hash64 = ((uint64_t)hdr->model_hash_hi << 32) | (uint64_t)hdr->model_hash_lo;
    uint32_t halo_candidates[2] = { halo_px, 64U };
    uint32_t n_halos = (halo_px == 64U) ? 1U : 2U;

    for (uint32_t hi = 0U; hi < n_halos; ++hi) {
        fsr4_tile_plan_t plan;
        if (!fsr4_tile_plan_compute(hdr->width, hdr->height, gpu_fraction, halo_candidates[hi], &plan) ||
            !plan.gpu_active || !plan.ane_active) {
            continue;
        }

        /* Build synthetic ANE header for the bottom 20% strip */
        Fsr4AneSentinelHeader ane_hdr = *hdr;
        ane_hdr.mode = FSR4_ANE_MODE_HYBRID_TILE;
        ane_hdr.tile_x = 0U;
        ane_hdr.tile_y = (uint16_t)plan.ane.in_y;
        ane_hdr.tile_w = (uint16_t)plan.out_w;
        ane_hdr.tile_h = (uint16_t)plan.ane.padded_h;
        fsr4_ane_header_finalize(&ane_hdr);

        Fsr4AneGeometry ane_geom;
        memset(&ane_geom, 0, sizeof(ane_geom));
        ane_geom.grid_w = (plan.out_w + 1U) / 2U;
        ane_geom.grid_h = plan.ane.padded_h / 2U;
        ane_geom.ane_in_channels = 28U;
        ane_geom.ane_out_channels = 32U;
        ane_geom.row_stride_bytes = plan.ane.s2d_in.row_stride_bytes;
        ane_geom.row_stride_u32 = ane_geom.row_stride_bytes / 4U;
        ane_geom.plane_stride_bytes = plan.ane.s2d_in.plane_stride_bytes;
        ane_geom.in_surface_bytes = plan.ane.s2d_in.total_bytes;
        ane_geom.out_surface_bytes = plan.ane.pre_d2s_out.total_bytes;
        ane_geom.s2d_factor = 2U;

        /* Verify a matching tile .hwx exists before uploading weights */
        char hwx_probe[512];
        if (ane_cache_resolve_hwx(NULL, dev->ane_info.chip_family, &ane_hdr, &ane_geom,
                                  hwx_probe, sizeof(hwx_probe)) != 0) {
            continue;
        }

        uint32_t preset = 0U;
        bool has_preset = fsr4_ane_header_extract_preset(hdr, &preset);
        if (!ensure_weights_loaded(dev, hash64, has_preset, preset)) {
            return false;
        }

        uint64_t hgen = 0ULL;
        if (!ensure_scratch_buffers(dev, hdr->width, plan.gpu.padded_h, &hgen)) {
            return false;
        }

        uint64_t agen = 0ULL;
        if (!vk_ane_ensure_program_banks(dev, &ane_hdr, &ane_geom, ANE_FRAME_SLOTS, &agen)) {
            return false;
        }

        out_plan->route = VK_HYBRID_ROUTE_HYBRID_TILE;
        out_plan->ane_program_gen = agen;
        out_plan->hybrid_state_gen = hgen;
        out_plan->ane_hdr = ane_hdr;
        out_plan->ane_geom = ane_geom;
        out_plan->tile_plan = plan;
        return true;
    }

    return false;
}

static bool try_setup_scratch_hybrid_tile(
    DeviceData *dev,
    const Fsr4AneSentinelHeader *hdr,
    float gpu_fraction,
    uint32_t halo_px,
    VkHybridRoutePlan *out_plan)
{
    uint64_t hash64 = ((uint64_t)hdr->model_hash_hi << 32) | (uint64_t)hdr->model_hash_lo;
    uint32_t preset = 0U;
    bool has_preset = fsr4_ane_header_extract_preset(hdr, &preset);

    uint32_t halo_candidates[2] = { halo_px, 64U };
    uint32_t n_halos = (halo_px == 64U) ? 1U : 2U;

    for (uint32_t hi = 0U; hi < n_halos; ++hi) {
        fsr4_tile_plan_t plan;
        if (!fsr4_tile_plan_compute(hdr->width, hdr->height, gpu_fraction, halo_candidates[hi], &plan) ||
            !plan.gpu_active || !plan.ane_active) {
            continue;
        }

        /*
         * Optional Dual Horizontal-Half (W-Split) ANE Dispatch (e.g. 2 x 896xH for s1_w=1728):
         *   - Cuts H16 ANE DRAM R+W by ~32-39% by keeping intermediate feature maps in L2.
         *   - Requires ABI v3.3 timeline multi-bank (bank_count = 4..6: 2 halves x 2..3 frames in flight).
         *   - Controlled by AURORA_FSR4_ANE_WSPLIT (default 1 = auto; 0 = single full-width tile).
         */
        int wsplit_env = parse_wsplit_env();
        const char *explicit_hwx = getenv("AURORA_FSR4_ANE_HWX");
        bool allow_wsplit =
            (wsplit_env > 0) &&
            dev->ane_info.timeline_multibank_supported &&
            dev->opaque_timeline_supported &&
            (((plan.out_w + 1U) / 2U) > 1280U) &&
            !(explicit_hwx && explicit_hwx[0] != '\0' && wsplit_env != 2);

        if (allow_wsplit) {
            uint32_t s1_w = (plan.out_w + 1U) / 2U;
            uint32_t grid_h = plan.ane.padded_h / 2U;
            uint32_t mid_x = s1_w / 2U;
            uint32_t right_w = s1_w - mid_x;
            uint32_t max_half = (mid_x >= right_w) ? mid_x : right_w;
            uint32_t half_w = fsr4_align_up_u32(max_half + 32U, 32U);
            if (half_w < s1_w && (s1_w - half_w) <= mid_x) {
                uint32_t right_in_x0 = s1_w - half_w;
                uint32_t right_src_x = mid_x - right_in_x0;

                fsr4_surface_layout_t ws_lay;
                fsr4_surface_layout_compute(16U, grid_h, half_w, &ws_lay);

                Fsr4AneSentinelHeader ws_hdr = *hdr;
                ws_hdr.mode = FSR4_ANE_MODE_HYBRID_TILE;
                ws_hdr.flags |= FSR4_ANE_FLAG_SCRATCH_POST_STEM |
                                FSR4_ANE_FLAG_INPUT_IS_BUFFER |
                                FSR4_ANE_FLAG_OUTPUT_IS_BUFFER;
                ws_hdr.in_channels = 16U;
                ws_hdr.out_channels = 16U;
                ws_hdr.tile_x = 0U;
                ws_hdr.tile_y = (uint16_t)plan.ane.in_y;
                ws_hdr.tile_w = (uint16_t)(half_w * 2U);
                ws_hdr.tile_h = (uint16_t)plan.ane.padded_h;
                fsr4_ane_header_finalize(&ws_hdr);

                Fsr4AneGeometry ws_geom;
                memset(&ws_geom, 0, sizeof(ws_geom));
                ws_geom.grid_w = half_w;
                ws_geom.grid_h = grid_h;
                ws_geom.ane_in_channels = 16U;
                ws_geom.ane_out_channels = 16U;
                ws_geom.row_stride_bytes = ws_lay.row_stride_bytes;
                ws_geom.row_stride_u32 = ws_geom.row_stride_bytes / 4U;
                ws_geom.plane_stride_bytes = ws_lay.plane_stride_bytes;
                ws_geom.in_surface_bytes = ws_lay.total_bytes;
                ws_geom.out_surface_bytes = ws_lay.total_bytes;
                ws_geom.s2d_factor = 1U;

                char ws_probe[512];
                if (ane_cache_resolve_hwx(NULL, dev->ane_info.chip_family, &ws_hdr, &ws_geom,
                                          ws_probe, sizeof(ws_probe)) == 0) {
                    uint64_t hgen = 0ULL;
                    uint64_t agen = 0ULL;
                    if (ensure_weights_loaded(dev, hash64, has_preset, preset) &&
                        ensure_scratch_buffers(dev, hdr->width, plan.gpu.padded_h, &hgen) &&
                        vk_ane_ensure_program_banks(dev, &ws_hdr, &ws_geom, ANE_MAX_BANKS, &agen)) {
                        bool ws_ready = false;
                        uint32_t ws_banks = 0U;
                        pthread_mutex_lock(&dev->ane_lock);
                        ws_banks = dev->ane.bank_count;
                        ws_ready = dev->ane.program_loaded &&
                                   dev->ane.use_timeline &&
                                   ws_banks >= 4U;
                        pthread_mutex_unlock(&dev->ane_lock);
                        if (ws_ready) {
                            out_plan->route = VK_HYBRID_ROUTE_HYBRID_TILE;
                            out_plan->ane_program_gen = agen;
                            out_plan->hybrid_state_gen = hgen;
                            out_plan->ane_hdr = ws_hdr;
                            out_plan->ane_geom = ws_geom;
                            out_plan->tile_plan = plan;
                            out_plan->wsplit = true;
                            out_plan->wsplit_mid_x = mid_x;
                            out_plan->wsplit_half_w = half_w;
                            out_plan->wsplit_right_in_x0 = right_in_x0;
                            out_plan->wsplit_right_src_x = right_src_x;
                            layer_log_info("Enabled W-Split ANE tile: 2 x %ux%u (s1_w=%u mid=%u right_x0=%u crop=%u banks=%u)",
                                           half_w, grid_h, s1_w, mid_x, right_in_x0, right_src_x, ws_banks);
                            return true;
                        }
                    }
                }
            }
        }

        /* Build synthetic post-stem ANE header for the bottom 20% strip (16 -> 16 @ H/2 x W/2) */
        Fsr4AneSentinelHeader ane_hdr = *hdr;
        ane_hdr.mode = FSR4_ANE_MODE_HYBRID_TILE;
        ane_hdr.flags |= FSR4_ANE_FLAG_SCRATCH_POST_STEM |
                         FSR4_ANE_FLAG_INPUT_IS_BUFFER |
                         FSR4_ANE_FLAG_OUTPUT_IS_BUFFER;
        ane_hdr.in_channels = 16U;
        ane_hdr.out_channels = 16U;
        ane_hdr.tile_x = 0U;
        ane_hdr.tile_y = (uint16_t)plan.ane.in_y;
        ane_hdr.tile_w = (uint16_t)plan.out_w;
        ane_hdr.tile_h = (uint16_t)plan.ane.padded_h;
        fsr4_ane_header_finalize(&ane_hdr);

        Fsr4AneGeometry ane_geom;
        memset(&ane_geom, 0, sizeof(ane_geom));
        ane_geom.grid_w = (plan.out_w + 1U) / 2U;
        ane_geom.grid_h = plan.ane.padded_h / 2U;
        ane_geom.ane_in_channels = 16U;
        ane_geom.ane_out_channels = 16U;
        ane_geom.row_stride_bytes = plan.ane.scale1.row_stride_bytes;
        ane_geom.row_stride_u32 = ane_geom.row_stride_bytes / 4U;
        ane_geom.plane_stride_bytes = plan.ane.scale1.plane_stride_bytes;
        ane_geom.in_surface_bytes = plan.ane.scale1.total_bytes;
        ane_geom.out_surface_bytes = plan.ane.scale1.total_bytes;
        ane_geom.s2d_factor = 1U;

        char hwx_probe[512];
        bool found_hwx = false;
        /* Prefer pre-activated 32-ch post_stem_head tile (dec1_b1 + Head on ANE) when
         * BDA postpass bypass is enabled so GPU avoids post-ANE dec1_b1+Head compute. */
        const char *disable_bda = getenv("AURORA_FSR4_ANE_DISABLE_BDA");
        bool bda_ok = dev->gpu_cmat_f16_8x8 && dev->bda_supported && dev->shader_int64_supported &&
                      !(disable_bda && disable_bda[0] == '1');
        if (dev->cmat_postpass_enabled && bda_ok) {
            ane_geom.ane_out_channels = 32U;
            ane_geom.out_surface_bytes = plan.ane.scale1.total_bytes * 2ULL;
            if (ane_cache_resolve_hwx(NULL, dev->ane_info.chip_family, &ane_hdr, &ane_geom,
                                      hwx_probe, sizeof(hwx_probe)) == 0) {
                ane_hdr.out_channels = 32U;
                fsr4_ane_header_finalize(&ane_hdr);
                found_hwx = true;
            } else {
                ane_geom.ane_out_channels = 16U;
                ane_geom.out_surface_bytes = plan.ane.scale1.total_bytes;
            }
        }
        if (!found_hwx &&
            ane_cache_resolve_hwx(NULL, dev->ane_info.chip_family, &ane_hdr, &ane_geom,
                                  hwx_probe, sizeof(hwx_probe)) != 0) {
            continue;
        }

        if (!ensure_weights_loaded(dev, hash64, has_preset, preset)) {
            return false;
        }

        uint64_t hgen = 0ULL;
        if (!ensure_scratch_buffers(dev, hdr->width, plan.gpu.padded_h, &hgen)) {
            return false;
        }

        uint64_t agen = 0ULL;
        if (!vk_ane_ensure_program_banks(dev, &ane_hdr, &ane_geom, ANE_FRAME_SLOTS, &agen)) {
            return false;
        }

        out_plan->route = VK_HYBRID_ROUTE_HYBRID_TILE;
        out_plan->ane_program_gen = agen;
        out_plan->hybrid_state_gen = hgen;
        out_plan->ane_hdr = ane_hdr;
        out_plan->ane_geom = ane_geom;
        out_plan->tile_plan = plan;
        return true;
    }

    return false;
}

static bool try_setup_scratch_pure_ane(
    DeviceData *dev,
    const Fsr4AneSentinelHeader *hdr,
    const Fsr4AneGeometry *geom,
    VkHybridRoutePlan *out_plan)
{
    if (!dev->gpu_fp16_supported) {
        return false;
    }

    Fsr4AneSentinelHeader ane_hdr = *hdr;
    ane_hdr.mode = FSR4_ANE_MODE_PURE_ANE;
    ane_hdr.flags |= FSR4_ANE_FLAG_SCRATCH_POST_STEM |
                     FSR4_ANE_FLAG_INPUT_IS_BUFFER |
                     FSR4_ANE_FLAG_OUTPUT_IS_BUFFER;
    ane_hdr.tile_x = 0U;
    ane_hdr.tile_y = 0U;
    ane_hdr.tile_w = 0U;
    ane_hdr.tile_h = 0U;
    fsr4_ane_header_finalize(&ane_hdr);

    Fsr4AneGeometry ane_geom = *geom;
    if (!fsr4_ane_derive_geometry(&ane_hdr, &ane_geom)) {
        return false;
    }

    char hwx_probe[512];
    if (ane_cache_resolve_hwx(NULL, dev->ane_info.chip_family, &ane_hdr, &ane_geom,
                              hwx_probe, sizeof(hwx_probe)) != 0) {
        return false;
    }

    pthread_mutex_lock(&dev->hybrid.lock);
    bool pipe_ok = ensure_hybrid_pipelines_locked(dev);
    uint64_t hgen = dev->hybrid.state_generation;
    pthread_mutex_unlock(&dev->hybrid.lock);
    if (!pipe_ok) {
        return false;
    }

    uint64_t agen = 0ULL;
    if (!vk_ane_ensure_program(dev, &ane_hdr, &ane_geom, &agen)) {
        return false;
    }

    out_plan->route = VK_HYBRID_ROUTE_PURE_ANE;
    out_plan->ane_program_gen = agen;
    out_plan->hybrid_state_gen = hgen;
    out_plan->ane_hdr = ane_hdr;
    out_plan->ane_geom = ane_geom;
    return true;
}

static bool try_setup_hybrid_scale1(
    DeviceData *dev,
    const Fsr4AneSentinelHeader *hdr,
    VkHybridRoutePlan *out_plan)
{
    if ((hdr->width % 4U) != 0U || (hdr->height % 4U) != 0U) {
        return false;
    }
    uint64_t hash64 = ((uint64_t)hdr->model_hash_hi << 32) | (uint64_t)hdr->model_hash_lo;
    uint32_t s2_w = hdr->width / 4U;
    uint32_t s2_h = hdr->height / 4U;

    Fsr4AneSentinelHeader ane_hdr = *hdr;
    ane_hdr.mode = FSR4_ANE_MODE_HYBRID_SCALE1;
    ane_hdr.flags = (hdr->flags & ~(FSR4_ANE_FLAG_INPUT_IS_BUFFER |
                                    FSR4_ANE_FLAG_OUTPUT_IS_BUFFER |
                                    FSR4_ANE_FLAG_SCRATCH_POST_STEM)) |
                    FSR4_ANE_FLAG_INPUT_IS_BUFFER | FSR4_ANE_FLAG_OUTPUT_IS_BUFFER;
    ane_hdr.width = s2_w;
    ane_hdr.height = s2_h;
    ane_hdr.in_channels = 32U;
    ane_hdr.out_channels = 16U; /* Minimum valid S2+3 output; 32ch quarter & 16ch half also fit */
    ane_hdr.tile_x = 0U;
    ane_hdr.tile_y = 0U;
    ane_hdr.tile_w = 0U;
    ane_hdr.tile_h = 0U;
    fsr4_ane_header_finalize(&ane_hdr);

    Fsr4AneGeometry ane_geom;
    if (!fsr4_ane_validate_header(&ane_hdr, &ane_geom)) {
        return false;
    }

    char hwx_probe[512];
    if (ane_cache_resolve_hwx(NULL, dev->ane_info.chip_family, &ane_hdr, &ane_geom,
                              hwx_probe, sizeof(hwx_probe)) != 0) {
        return false;
    }

    uint32_t preset = 0U;
    bool has_preset = fsr4_ane_header_extract_preset(hdr, &preset);
    if (!ensure_weights_loaded(dev, hash64, has_preset, preset)) {
        return false;
    }

    uint64_t hgen = 0ULL;
    if (!ensure_scratch_buffers(dev, hdr->width, hdr->height, &hgen)) {
        return false;
    }

    uint64_t agen = 0ULL;
    if (!vk_ane_ensure_program(dev, &ane_hdr, &ane_geom, &agen)) {
        return false;
    }

    out_plan->route = VK_HYBRID_ROUTE_HYBRID_SCALE1;
    out_plan->ane_program_gen = agen;
    out_plan->hybrid_state_gen = hgen;
    out_plan->ane_hdr = ane_hdr;
    out_plan->ane_geom = ane_geom;
    return true;
}

static bool try_setup_pure_ane(
    DeviceData *dev,
    const Fsr4AneSentinelHeader *hdr,
    const Fsr4AneGeometry *geom,
    VkHybridRoutePlan *out_plan)
{
    if ((hdr->width & 1U) != 0U || (hdr->height & 1U) != 0U) {
        return false;
    }
    Fsr4AneSentinelHeader ane_hdr = *hdr;
    if (ane_hdr.mode == FSR4_ANE_MODE_AUTO) {
        ane_hdr.mode = FSR4_ANE_MODE_PURE_ANE;
        fsr4_ane_header_finalize(&ane_hdr);
    }

    uint64_t agen = 0ULL;
    if (!vk_ane_ensure_program(dev, &ane_hdr, geom, &agen)) {
        return false;
    }

    out_plan->route = VK_HYBRID_ROUTE_PURE_ANE;
    out_plan->ane_program_gen = agen;
    out_plan->hybrid_state_gen = 0ULL;
    out_plan->ane_hdr = ane_hdr;
    out_plan->ane_geom = *geom;
    return true;
}

static bool try_setup_gpu_fp16(
    DeviceData *dev,
    const Fsr4AneSentinelHeader *hdr,
    VkHybridRoutePlan *out_plan)
{
    bool is_scratch = (hdr->flags & FSR4_ANE_FLAG_SCRATCH_POST_STEM) != 0U;
    if (!dev->gpu_fp16_supported) {
        return false;
    }
    if (is_scratch) {
        if (hdr->in_channels != 16U || hdr->out_channels != 16U) {
            return false;
        }
    } else if (hdr->in_channels != 7U || hdr->out_channels != 8U) {
        return false;
    }
    uint64_t hash64 = ((uint64_t)hdr->model_hash_hi << 32) | (uint64_t)hdr->model_hash_lo;
    uint32_t preset = 0U;
    bool has_preset = fsr4_ane_header_extract_preset(hdr, &preset);
    if (!ensure_weights_loaded(dev, hash64, has_preset, preset)) {
        return false;
    }
    uint64_t hgen = 0ULL;
    if (!ensure_scratch_buffers(dev, hdr->width, hdr->height, &hgen)) {
        return false;
    }
    out_plan->route = VK_HYBRID_ROUTE_GPU_FP16;
    out_plan->ane_program_gen = 0ULL;
    out_plan->hybrid_state_gen = hgen;
    out_plan->ane_hdr = *hdr;
    return true;
}

static float default_tile_gpu_fraction_for_cores(uint32_t gpu_cores) {
    /*
     * H16 ANE throughput is fixed across base/Pro/Max SKUs while Borealis GPU
     * throughput scales with core count. With Wave-4 BDA + S1/S2/S3 Winograd
     * cmat shaders + native 8x8 FP16 prepass + c16to32 ANE dec1_b1+Head offload,
     * 20c M4 Pro balances GPU || ANE best at gpu_fraction=0.77
     * (1440p 6.66 ms, 1080p 4.10 ms; 0.80 on >=30c Max/Ultra).
     */
    if (gpu_cores >= 30U) {
        return 0.80f;
    }
    if (gpu_cores >= 24U) {
        return 0.78f;
    }
    if (gpu_cores >= 16U) {
        return 0.77f;
    }
    return 0.35f;
}

static bool try_setup_scratch_hybrid_tile_with_fallback(
    DeviceData *dev,
    const Fsr4AneSentinelHeader *hdr,
    float tile_frac,
    bool has_override,
    uint32_t halo_px,
    VkHybridRoutePlan *out_plan)
{
    if (try_setup_scratch_hybrid_tile(dev, hdr, tile_frac, halo_px, out_plan)) {
        return true;
    }
    if (!has_override && dev->gpu_cores >= 16U && dev->gpu_cores < 24U) {
        static const float kProFallbacks[3] = { 0.75f, 0.72f, 0.80f };
        for (uint32_t i = 0U; i < 3U; ++i) {
            if (try_setup_scratch_hybrid_tile(dev, hdr, kProFallbacks[i], halo_px, out_plan)) {
                return true;
            }
        }
    }
    return false;
}

static bool vk_hybrid_prepare_route_uncached(
    DeviceData *dev,
    const Fsr4AneSentinelHeader *hdr,
    const Fsr4AneGeometry *geom,
    const Fsr4AneBoundResources *res,
    VkHybridRoutePlan *out_plan)
{
    bool quarantined = atomic_load_explicit(&dev->ane.session_quarantined, memory_order_acquire);
    bool has_ane = dev->interop_ready && !quarantined;
    bool can_parallel_ane = has_ane &&
                            dev->ane_info.timeline_multibank_supported &&
                            dev->opaque_timeline_supported;
    bool is_scratch_post_stem = (hdr->flags & FSR4_ANE_FLAG_SCRATCH_POST_STEM) != 0U;

    /* 0. Real-game ScratchBuffer post-stem (pass1..pass12, 16->16 @ H/2 x W/2) */
    if (is_scratch_post_stem) {
        if (!res->input_is_buffer || !res->output_is_buffer ||
            res->in_buffer == VK_NULL_HANDLE || res->out_buffer == VK_NULL_HANDLE ||
            (res->in_offset & 15U) != 0U || (res->out_offset & 15U) != 0U) {
            return false;
        }

        fsr4_hybrid_policy_config_t cfg;
        fsr4_hybrid_policy_default_config(&cfg);
        fsr4_hybrid_policy_apply_env(&cfg);

        bool has_env_mode = false;
        fsr4_hybrid_mode_t env_mode = vk_hybrid_parse_mode_env(&has_env_mode);
        if (has_env_mode) {
            cfg.requested_mode = env_mode;
        } else if (cfg.requested_mode == FSR4_MODE_AUTO) {
            switch (hdr->mode) {
            case FSR4_ANE_MODE_PURE_ANE:      cfg.requested_mode = FSR4_MODE_PURE_ANE; break;
            case FSR4_ANE_MODE_HYBRID_SCALE1: cfg.requested_mode = FSR4_MODE_HYBRID_SCALE1; break;
            case FSR4_ANE_MODE_HYBRID_TILE:   cfg.requested_mode = FSR4_MODE_HYBRID_TILE; break;
            case FSR4_ANE_MODE_AUTO:
            default:                          cfg.requested_mode = FSR4_MODE_AUTO; break;
            }
        }

        fsr4_hybrid_policy_decision_t dec = fsr4_hybrid_select_mode(
            hdr->width, hdr->height, dev->gpu_cores, has_ane, &cfg);

        float default_tile_frac = default_tile_gpu_fraction_for_cores(dev->gpu_cores);
        float tile_frac = (cfg.gpu_fraction_override > 0.0f && cfg.gpu_fraction_override < 1.0f)
                              ? cfg.gpu_fraction_override
                              : ((dec.gpu_fraction > 0.0f && dec.gpu_fraction < 1.0f &&
                                  dev->gpu_cores >= 30U)
                                     ? dec.gpu_fraction
                                     : default_tile_frac);
        uint32_t halo_px = dec.halo_px ? dec.halo_px : FSR4_TILE_DEFAULT_HALO_PX;
        bool can_gpu = dev->gpu_fp16_supported &&
                       hdr->in_channels == 16U &&
                       hdr->out_channels == 16U;

        if (cfg.requested_mode == FSR4_MODE_PURE_GPU) {
            if (can_gpu && try_setup_gpu_fp16(dev, hdr, out_plan)) {
                out_plan->reason = "explicit scratch post-stem GPU_FP16";
                return true;
            }
            return false;
        }

        if (cfg.requested_mode == FSR4_MODE_PURE_ANE) {
            if (has_ane && try_setup_scratch_pure_ane(dev, hdr, geom, out_plan)) {
                out_plan->reason = "explicit scratch post-stem PURE_ANE";
                return true;
            }
            return false;
        }

        if (cfg.requested_mode == FSR4_MODE_HYBRID_SCALE1) {
            if (has_ane && can_gpu && try_setup_hybrid_scale1(dev, hdr, out_plan)) {
                out_plan->reason = "explicit scratch post-stem HYBRID_SCALE1";
                return true;
            }
            if (!has_ane && can_gpu && try_setup_gpu_fp16(dev, hdr, out_plan)) {
                out_plan->reason = "scratch post-stem HYBRID_SCALE1 -> GPU_FP16 fallback (ANE unavailable)";
                return true;
            }
            return false;
        }

        if (cfg.requested_mode == FSR4_MODE_HYBRID_TILE) {
            bool has_frac_ovr = (cfg.gpu_fraction_override > 0.0f && cfg.gpu_fraction_override < 1.0f);
            if (can_parallel_ane && can_gpu &&
                try_setup_scratch_hybrid_tile_with_fallback(
                    dev, hdr, tile_frac, has_frac_ovr, halo_px, out_plan)) {
                out_plan->reason = "explicit scratch post-stem HYBRID_TILE (GPU || ANE)";
                return true;
            }
            if (has_ane && !can_parallel_ane) {
                layer_log_warn("HYBRID_TILE requires ANE ABI v3.3 timeline_multibank; falling back safely");
            }
            if (can_gpu && try_setup_gpu_fp16(dev, hdr, out_plan)) {
                out_plan->reason = "scratch post-stem HYBRID_TILE -> GPU_FP16 fallback";
                return true;
            }
            if (has_ane && try_setup_scratch_pure_ane(dev, hdr, geom, out_plan)) {
                out_plan->reason = "scratch post-stem HYBRID_TILE -> PURE_ANE fallback";
                return true;
            }
            return false;
        }

        /* AUTO for SCRATCH_POST_STEM:
         * - On ABI v3.3 timeline_multibank: select concurrent HYBRID_TILE (GPU || ANE)
         *   at >=1080p on 16-29c Pro GPUs (where c16to32 tile beats GPU_FP16 by ~0.5 ms
         *   even at 1080p) and >1080p on >=30c Max/Ultra GPUs.
         * - Otherwise prefer GPU_FP16 (cmat-8x8) on >=16c or cmat-capable GPUs when
         *   weights are present/auto-extracted, falling back to PURE_ANE.
         * - On <16c GPUs without cmat-8x8, prefer PURE_ANE then GPU_FP16.
         */
        uint64_t pixels = (uint64_t)hdr->width * (uint64_t)hdr->height;
        bool has_frac_ovr = (cfg.gpu_fraction_override > 0.0f && cfg.gpu_fraction_override < 1.0f);
        bool prefer_tile = can_parallel_ane && can_gpu &&
                           (dev->gpu_cores >= 16U) &&
                           ((dev->gpu_cores < 30U) ? (pixels >= (1920ULL * 1080ULL))
                                                   : (pixels > (1920ULL * 1080ULL)));
        if (prefer_tile &&
            try_setup_scratch_hybrid_tile_with_fallback(
                dev, hdr, tile_frac, has_frac_ovr, halo_px, out_plan)) {
            out_plan->reason = "AUTO scratch post-stem: concurrent HYBRID_TILE (ABI v3.3 GPU || ANE)";
            return true;
        }
        if (has_ane && dev->gpu_cores < 16U && !dev->gpu_cmat_f16_8x8 &&
            try_setup_scratch_pure_ane(dev, hdr, geom, out_plan)) {
            out_plan->reason = "AUTO scratch post-stem: base GPU (<16c, no cmat) -> PURE_ANE";
            return true;
        }
        if (can_gpu && (dev->gpu_cores >= 16U || dev->gpu_cmat_f16_8x8 || !has_ane)) {
            if (try_setup_gpu_fp16(dev, hdr, out_plan)) {
                out_plan->reason = has_ane
                                       ? "AUTO scratch post-stem: GPU_FP16 (fast path)"
                                       : "AUTO scratch post-stem: ANE unavailable -> GPU_FP16";
                return true;
            }
        }
        if (has_ane && try_setup_scratch_pure_ane(dev, hdr, geom, out_plan)) {
            out_plan->reason = "AUTO scratch post-stem: PURE_ANE";
            return true;
        }
        if (can_gpu && try_setup_gpu_fp16(dev, hdr, out_plan)) {
            out_plan->reason = "AUTO scratch post-stem: GPU_FP16 fallback";
            return true;
        }
        return false;
    }

    /* 1. Legacy planar-buffer or caller-specified explicit-tile dispatches -> Pure ANE bridge */
    bool caller_explicit_tile =
        (hdr->mode == FSR4_ANE_MODE_HYBRID_TILE) &&
        (hdr->tile_w > 0U || hdr->tile_h > 0U);
    if (res->input_is_buffer || res->output_is_buffer || caller_explicit_tile) {
        if (!has_ane) {
            return false;
        }
        if (try_setup_pure_ane(dev, hdr, geom, out_plan)) {
            out_plan->reason = "caller-managed planar/tile ANE bridge";
            return true;
        }
        return false;
    }

    /* 2. Policy selection via fsr4_hybrid_select_mode() + env/header override */
    fsr4_hybrid_policy_config_t cfg;
    fsr4_hybrid_policy_default_config(&cfg);
    fsr4_hybrid_policy_apply_env(&cfg);

    bool has_env_mode = false;
    fsr4_hybrid_mode_t env_mode = vk_hybrid_parse_mode_env(&has_env_mode);
    if (has_env_mode) {
        cfg.requested_mode = env_mode;
    } else if (cfg.requested_mode == FSR4_MODE_AUTO) {
        switch (hdr->mode) {
        case FSR4_ANE_MODE_PURE_ANE:      cfg.requested_mode = FSR4_MODE_PURE_ANE; break;
        case FSR4_ANE_MODE_HYBRID_SCALE1: cfg.requested_mode = FSR4_MODE_HYBRID_SCALE1; break;
        case FSR4_ANE_MODE_HYBRID_TILE:   cfg.requested_mode = FSR4_MODE_HYBRID_TILE; break;
        case FSR4_ANE_MODE_AUTO:
        default:                          cfg.requested_mode = FSR4_MODE_AUTO; break;
        }
    }

    fsr4_hybrid_policy_decision_t dec = fsr4_hybrid_select_mode(
        hdr->width, hdr->height, dev->gpu_cores, has_ane, &cfg);

    float default_tile_frac = default_tile_gpu_fraction_for_cores(dev->gpu_cores);
    float tile_frac = (cfg.gpu_fraction_override > 0.0f && cfg.gpu_fraction_override < 1.0f)
                          ? cfg.gpu_fraction_override
                          : ((dec.gpu_fraction > 0.0f && dec.gpu_fraction < 1.0f &&
                              dev->gpu_cores >= 30U)
                                 ? dec.gpu_fraction
                                 : default_tile_frac);
    uint32_t halo_px = dec.halo_px ? dec.halo_px : FSR4_TILE_DEFAULT_HALO_PX;

    bool can_gpu = dev->gpu_fp16_supported &&
                   hdr->in_channels == 7U &&
                   hdr->out_channels == 8U;

    /* Explicit mode overrides */
    if (cfg.requested_mode == FSR4_MODE_PURE_GPU) {
        if (can_gpu && try_setup_gpu_fp16(dev, hdr, out_plan)) {
            out_plan->reason = "explicit GPU_FP16";
            return true;
        }
        return false;
    }

    if (cfg.requested_mode == FSR4_MODE_PURE_ANE) {
        if (has_ane && try_setup_pure_ane(dev, hdr, geom, out_plan)) {
            out_plan->reason = "explicit PURE_ANE";
            return true;
        }
        return false;
    }

    if (cfg.requested_mode == FSR4_MODE_HYBRID_TILE) {
        if (can_parallel_ane && can_gpu && try_setup_hybrid_tile(dev, hdr, tile_frac, halo_px, out_plan)) {
            out_plan->reason = "explicit HYBRID_TILE";
            return true;
        }
        if (has_ane && !can_parallel_ane) {
            layer_log_warn("HYBRID_TILE requires ANE ABI v3.3 timeline_multibank; falling back safely");
        }
        if (can_gpu && try_setup_gpu_fp16(dev, hdr, out_plan)) {
            out_plan->reason = "HYBRID_TILE -> GPU_FP16 fallback";
            return true;
        }
        if (has_ane && try_setup_pure_ane(dev, hdr, geom, out_plan)) {
            out_plan->reason = "HYBRID_TILE -> PURE_ANE fallback";
            return true;
        }
        return false;
    }

    if (cfg.requested_mode == FSR4_MODE_HYBRID_SCALE1) {
        if (has_ane && can_gpu && try_setup_hybrid_scale1(dev, hdr, out_plan)) {
            out_plan->reason = "explicit HYBRID_SCALE1";
            return true;
        }
        if (!has_ane && can_gpu && try_setup_gpu_fp16(dev, hdr, out_plan)) {
            out_plan->reason = "HYBRID_SCALE1 -> GPU_FP16 fallback (ANE unavailable)";
            return true;
        }
        return false;
    }

    /* AUTO mode:
     * - When ANE is unavailable/quarantined -> GPU_FP16 fallback (if .fsr4w exists)
     * - On M4 Pro/Max (>=16 GPU cores) at >=1080p -> prefer HYBRID_TILE (80% GPU + 20% ANE)
     *   when .fsr4w + matching tile .hwx exist, then HYBRID_SCALE1, then PURE_ANE, then GPU_FP16.
     * - On base Apple Silicon (<=12 GPU cores) or <1080p -> prefer PURE_ANE, then GPU_FP16.
     */
    if (!has_ane) {
        if (can_gpu && try_setup_gpu_fp16(dev, hdr, out_plan)) {
            out_plan->reason = dec.reason ? dec.reason : "AUTO: ANE unavailable -> GPU_FP16";
            return true;
        }
        return false;
    }

    uint64_t pixels = (uint64_t)hdr->width * (uint64_t)hdr->height;
    bool prefer_tile = can_parallel_ane && can_gpu &&
                       (dev->gpu_cores >= 16U) &&
                       (pixels > (1920ULL * 1080ULL));

    if (prefer_tile) {
        if (try_setup_hybrid_tile(dev, hdr, tile_frac, halo_px, out_plan)) {
            out_plan->reason = "AUTO: Pro/Max >1080p concurrent HYBRID_TILE (ABI v3.3 GPU || ANE)";
            return true;
        }
        if (try_setup_gpu_fp16(dev, hdr, out_plan)) {
            out_plan->reason = "AUTO: Pro/Max >1080p fallback GPU_FP16";
            return true;
        }
        if (try_setup_hybrid_scale1(dev, hdr, out_plan)) {
            out_plan->reason = "AUTO: Pro/Max fallback HYBRID_SCALE1";
            return true;
        }
        if (try_setup_pure_ane(dev, hdr, geom, out_plan)) {
            out_plan->reason = "AUTO: fallback PURE_ANE";
            return true;
        }
        return false;
    }

    if (can_gpu && (dev->gpu_cmat_f16_8x8 || dev->gpu_cores >= 16U) &&
        try_setup_gpu_fp16(dev, hdr, out_plan)) {
        out_plan->reason = "AUTO: GPU_FP16 (fast path)";
        return true;
    }

    /* Follow fsr4_hybrid_select_mode() recommendation first, then cascade cleanly */
    if (dec.mode == FSR4_MODE_HYBRID_TILE && can_parallel_ane && can_gpu &&
        try_setup_hybrid_tile(dev, hdr, tile_frac, halo_px, out_plan)) {
        out_plan->reason = dec.reason;
        return true;
    }
    if (dec.mode == FSR4_MODE_HYBRID_SCALE1 && can_gpu &&
        try_setup_hybrid_scale1(dev, hdr, out_plan)) {
        out_plan->reason = dec.reason;
        return true;
    }
    if (try_setup_pure_ane(dev, hdr, geom, out_plan)) {
        out_plan->reason = dec.reason ? dec.reason : "AUTO: PURE_ANE";
        return true;
    }
    if (can_gpu && try_setup_gpu_fp16(dev, hdr, out_plan)) {
        out_plan->reason = "AUTO: no matching HWX -> GPU_FP16";
        return true;
    }
    return false;
}

bool vk_hybrid_prepare_route(
    DeviceData *dev,
    const Fsr4AneSentinelHeader *hdr,
    const Fsr4AneGeometry *geom,
    const Fsr4AneBoundResources *res,
    VkHybridRoutePlan *out_plan)
{
    if (!dev || !hdr || !geom || !res || !out_plan) {
        return false;
    }
    memset(out_plan, 0, sizeof(*out_plan));

    VkHybridExecState *hs = &dev->hybrid;
    uint64_t model_hash = ((uint64_t)hdr->model_hash_hi << 32) | (uint64_t)hdr->model_hash_lo;
    bool quarantined = atomic_load_explicit(&dev->ane.session_quarantined, memory_order_acquire);
    bool interop_ready = dev->interop_ready;
    bool can_parallel_ane = interop_ready && !quarantined &&
                            dev->ane_info.timeline_multibank_supported &&
                            dev->opaque_timeline_supported;

    /* Snapshot ANE loaded state briefly under ane_lock (respects lock hierarchy: never nest ane_lock + hs->lock) */
    uint64_t ane_gen = 0ULL;
    bool ane_loaded = false;
    uint16_t ane_lmode = 0U;
    uint32_t ane_lgw = 0U;
    uint32_t ane_lgh = 0U;
    uint32_t ane_banks = 0U;
    int wsplit_env = parse_wsplit_env();
    pthread_mutex_lock(&dev->ane_lock);
    ane_gen = dev->ane.program_generation;
    ane_loaded = dev->ane.program_loaded;
    ane_lmode = dev->ane.loaded_mode;
    ane_lgw = dev->ane.loaded_grid_w;
    ane_lgh = dev->ane.loaded_grid_h;
    ane_banks = dev->ane.bank_count;
    pthread_mutex_unlock(&dev->ane_lock);

    if (hs->lock_init) {
        pthread_mutex_lock(&hs->lock);
        const VkHybridRouteCache *rc = &hs->route_cache;
        if (rc->valid &&
            rc->width == hdr->width &&
            rc->height == hdr->height &&
            rc->mode == hdr->mode &&
            rc->flags == hdr->flags &&
            rc->in_channels == hdr->in_channels &&
            rc->out_channels == hdr->out_channels &&
            rc->tile_x == hdr->tile_x &&
            rc->tile_y == hdr->tile_y &&
            rc->tile_w == hdr->tile_w &&
            rc->tile_h == hdr->tile_h &&
            rc->model_hash == model_hash &&
            rc->reserved0 == hdr->reserved0 &&
            rc->reserved1 == hdr->reserved1 &&
            rc->input_is_buffer == res->input_is_buffer &&
            rc->output_is_buffer == res->output_is_buffer &&
            rc->quarantined == quarantined &&
            rc->interop_ready == interop_ready &&
            rc->can_parallel_ane == can_parallel_ane &&
            rc->gpu_cores == dev->gpu_cores &&
            rc->gpu_cmat_f16_8x8 == dev->gpu_cmat_f16_8x8 &&
            rc->ane_program_gen == ane_gen &&
            rc->ane_program_loaded == ane_loaded &&
            rc->ane_loaded_mode == ane_lmode &&
            rc->ane_loaded_grid_w == ane_lgw &&
            rc->ane_loaded_grid_h == ane_lgh &&
            rc->ane_bank_count == ane_banks &&
            rc->wsplit_env == wsplit_env &&
            rc->hybrid_state_gen == hs->state_generation) {
            *out_plan = rc->plan;
            pthread_mutex_unlock(&hs->lock);
            /* Refresh per-frame sequence/checksum in ane_hdr for StatusBuf[2..3] correlation */
            if (out_plan->ane_hdr.magic == FSR4_ANE_MAGIC) {
                out_plan->ane_hdr.frame_index = hdr->frame_index;
                out_plan->ane_hdr.checksum = fsr4_ane_header_checksum(&out_plan->ane_hdr);
            }
            return true;
        }
        pthread_mutex_unlock(&hs->lock);
    }

    if (!vk_hybrid_prepare_route_uncached(dev, hdr, geom, res, out_plan)) {
        return false;
    }

    if (hs->lock_init) {
        /* Re-snapshot ANE state in case prepare_route_uncached just loaded a program */
        pthread_mutex_lock(&dev->ane_lock);
        ane_gen = dev->ane.program_generation;
        ane_loaded = dev->ane.program_loaded;
        ane_lmode = dev->ane.loaded_mode;
        ane_lgw = dev->ane.loaded_grid_w;
        ane_lgh = dev->ane.loaded_grid_h;
        ane_banks = dev->ane.bank_count;
        pthread_mutex_unlock(&dev->ane_lock);

        pthread_mutex_lock(&hs->lock);
        VkHybridRouteCache *rc = &hs->route_cache;
        rc->valid = true;
        rc->width = hdr->width;
        rc->height = hdr->height;
        rc->mode = hdr->mode;
        rc->flags = hdr->flags;
        rc->in_channels = hdr->in_channels;
        rc->out_channels = hdr->out_channels;
        rc->tile_x = hdr->tile_x;
        rc->tile_y = hdr->tile_y;
        rc->tile_w = hdr->tile_w;
        rc->tile_h = hdr->tile_h;
        rc->model_hash = model_hash;
        rc->reserved0 = hdr->reserved0;
        rc->reserved1 = hdr->reserved1;
        rc->input_is_buffer = res->input_is_buffer;
        rc->output_is_buffer = res->output_is_buffer;
        rc->quarantined = quarantined;
        rc->interop_ready = interop_ready;
        rc->can_parallel_ane = can_parallel_ane;
        rc->gpu_cores = dev->gpu_cores;
        rc->gpu_cmat_f16_8x8 = dev->gpu_cmat_f16_8x8;
        rc->ane_program_gen = ane_gen;
        rc->ane_program_loaded = ane_loaded;
        rc->ane_loaded_mode = ane_lmode;
        rc->ane_loaded_grid_w = ane_lgw;
        rc->ane_loaded_grid_h = ane_lgh;
        rc->ane_bank_count = ane_banks;
        rc->wsplit_env = wsplit_env;
        rc->hybrid_state_gen = hs->state_generation;
        rc->plan = *out_plan;
        pthread_mutex_unlock(&hs->lock);
    }
    return true;
}

/* -------------------------------------------------------------------------
 * Per-dispatch Recording Helpers (called inside hs->lock with ready pool)
 * ------------------------------------------------------------------------- */

static void rec_s1_blk(
    DeviceData *dev, VkCommandBuffer cmd, const VkHybridExecState *hs,
    VkDescriptorSet ds, uint64_t src_bda, int w_sid, uint64_t dst_bda,
    uint32_t w1, uint32_t h1)
{
    fsr4_dispatch_dims_t d = hs->use_cmat
                                 ? fsr4_dispatch_cmat_16x16(w1, h1)
                                 : fsr4_dispatch_fused_16x16(w1, h1, 1U);
    dev->vt.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, hs->p_s1.pipe);
    if (hs->use_cmat_bda) {
        fsr4_pc_fused_block_bda_t pc = {
            src_bda, hs->b_weights.bda + hs->slices[w_sid].off, dst_bda,
            w1, h1, FSR4_ACT_RELU, 1U
        };
        dev->vt.CmdPushConstants(cmd, hs->p_s1.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0U, sizeof(pc), &pc);
    } else {
        fsr4_pc_fused_block_t pc = { w1, h1, FSR4_ACT_RELU, 1U };
        dev->vt.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, hs->p_s1.pl, 0U, 1U, &ds, 0U, NULL);
        dev->vt.CmdPushConstants(cmd, hs->p_s1.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0U, sizeof(pc), &pc);
    }
    dev->vt.CmdDispatch(cmd, d.groups_x, d.groups_y, d.groups_z);
    emit_compute_barrier(dev, cmd);
}

static void rec_s2_blk(
    DeviceData *dev, VkCommandBuffer cmd, const VkHybridExecState *hs,
    VkDescriptorSet ds, uint64_t src_bda, int w_sid, uint64_t dst_bda,
    uint32_t w2, uint32_t h2)
{
    fsr4_dispatch_dims_t d = hs->use_cmat
                                 ? fsr4_dispatch_cmat_16x16(w2, h2)
                                 : fsr4_dispatch_s2_block(w2, h2);
    dev->vt.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, hs->p_s2.pipe);
    if (hs->use_cmat_bda) {
        fsr4_pc_fused_block_bda_t pc = {
            src_bda, hs->b_weights.bda + hs->slices[w_sid].off, dst_bda,
            w2, h2, FSR4_ACT_RELU, 1U
        };
        dev->vt.CmdPushConstants(cmd, hs->p_s2.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0U, sizeof(pc), &pc);
    } else {
        fsr4_pc_fused_block_t pc = { w2, h2, FSR4_ACT_RELU, 1U };
        dev->vt.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, hs->p_s2.pl, 0U, 1U, &ds, 0U, NULL);
        dev->vt.CmdPushConstants(cmd, hs->p_s2.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0U, sizeof(pc), &pc);
    }
    dev->vt.CmdDispatch(cmd, d.groups_x, d.groups_y, d.groups_z);
    emit_compute_barrier(dev, cmd);
}

static void rec_s3_blk(
    DeviceData *dev, VkCommandBuffer cmd, const VkHybridExecState *hs,
    VkDescriptorSet ds, uint64_t src_bda, int w_sid, uint64_t dst_bda,
    uint32_t w3, uint32_t h3)
{
    fsr4_dispatch_dims_t d = hs->use_cmat
                                 ? fsr4_dispatch_s3_block_cmat(w3, h3)
                                 : fsr4_dispatch_s3_block(w3, h3);
    dev->vt.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, hs->p_s3.pipe);
    if (hs->use_cmat_bda) {
        fsr4_pc_fused_block_bda_t pc = {
            src_bda, hs->b_weights.bda + hs->slices[w_sid].off, dst_bda,
            w3, h3, FSR4_ACT_RELU, 1U
        };
        dev->vt.CmdPushConstants(cmd, hs->p_s3.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0U, sizeof(pc), &pc);
    } else {
        fsr4_pc_fused_block_t pc = { w3, h3, FSR4_ACT_RELU, 1U };
        dev->vt.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, hs->p_s3.pl, 0U, 1U, &ds, 0U, NULL);
        dev->vt.CmdPushConstants(cmd, hs->p_s3.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0U, sizeof(pc), &pc);
    }
    dev->vt.CmdDispatch(cmd, d.groups_x, d.groups_y, d.groups_z);
    emit_compute_barrier(dev, cmd);
}

static void rec_down_packed(
    DeviceData *dev, VkCommandBuffer cmd, const VkHybridExecState *hs,
    VkDescriptorSet ds, uint32_t iw, uint32_t ih, uint32_t ow, uint32_t oh,
    uint32_t cin, uint32_t cout)
{
    fsr4_pc_down2x2_packed_t pc = { iw, ih, ow, oh, cin, cout, FSR4_ACT_NONE, 0U };
    fsr4_dispatch_dims_t d = hs->use_cmat
                                 ? fsr4_dispatch_down2x2_packed_cmat(ow, oh, cout)
                                 : fsr4_dispatch_down2x2_packed(ow, oh, cout);
    dev->vt.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, hs->p_down.pipe);
    dev->vt.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, hs->p_down.pl, 0U, 1U, &ds, 0U, NULL);
    dev->vt.CmdPushConstants(cmd, hs->p_down.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0U, sizeof(pc), &pc);
    dev->vt.CmdDispatch(cmd, d.groups_x, d.groups_y, d.groups_z);
    emit_compute_barrier(dev, cmd);
}

static void rec_up_packed(
    DeviceData *dev, VkCommandBuffer cmd, const VkHybridExecState *hs,
    VkDescriptorSet ds, uint32_t iw, uint32_t ih, uint32_t ow, uint32_t oh,
    uint32_t cin, uint32_t cout)
{
    fsr4_pc_up2x2_packed_t pc = { iw, ih, ow, oh, cin, cout, FSR4_UP_SKIP_ADD, FSR4_ACT_NONE };
    fsr4_dispatch_dims_t d = hs->use_cmat
                                 ? fsr4_dispatch_up2x2_packed_cmat(iw, ih, cout)
                                 : fsr4_dispatch_up2x2_packed(iw, ih, cout);
    dev->vt.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, hs->p_up.pipe);
    dev->vt.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, hs->p_up.pl, 0U, 1U, &ds, 0U, NULL);
    dev->vt.CmdPushConstants(cmd, hs->p_up.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0U, sizeof(pc), &pc);
    dev->vt.CmdDispatch(cmd, d.groups_x, d.groups_y, d.groups_z);
    emit_compute_barrier(dev, cmd);
}

static void rec_s1_blk_down(
    DeviceData *dev, VkCommandBuffer cmd, const VkHybridExecState *hs,
    VkDescriptorSet ds, uint32_t w1, uint32_t h1, uint32_t w2, uint32_t h2)
{
    fsr4_dispatch_dims_t d = fsr4_dispatch_cmat_16x16(w1, h1);
    dev->vt.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, hs->p_s1_down.pipe);
    if (hs->use_cmat_bda) {
        fsr4_pc_block_down_bda_t pc = {
            hs->b_s1_b.bda,
            hs->b_weights.bda + hs->slices[FSR4_GPU_SLICE_E1_B1].off,
            hs->b_weights.bda + hs->slices[FSR4_GPU_SLICE_DOWN12].off,
            hs->b_s1_skip_unet.bda,
            hs->b_s2_a.bda,
            w1, h1, w2, h2, FSR4_ACT_RELU, 1U, FSR4_ACT_NONE, 0U
        };
        dev->vt.CmdPushConstants(cmd, hs->p_s1_down.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0U, sizeof(pc), &pc);
    } else {
        fsr4_pc_block_down_t pc = { w1, h1, w2, h2, FSR4_ACT_RELU, 1U, FSR4_ACT_NONE, 0U };
        dev->vt.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, hs->p_s1_down.pl, 0U, 1U, &ds, 0U, NULL);
        dev->vt.CmdPushConstants(cmd, hs->p_s1_down.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0U, sizeof(pc), &pc);
    }
    dev->vt.CmdDispatch(cmd, d.groups_x, d.groups_y, d.groups_z);
    emit_compute_barrier(dev, cmd);
}

static void rec_s2_blk_down(
    DeviceData *dev, VkCommandBuffer cmd, const VkHybridExecState *hs,
    VkDescriptorSet ds, uint32_t w2, uint32_t h2, uint32_t w3, uint32_t h3)
{
    fsr4_dispatch_dims_t d = fsr4_dispatch_cmat_16x16(w2, h2);
    dev->vt.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, hs->p_s2_down.pipe);
    if (hs->use_cmat_bda) {
        fsr4_pc_block_down_bda_t pc = {
            hs->b_s2_b.bda,
            hs->b_weights.bda + hs->slices[FSR4_GPU_SLICE_E2_B1].off,
            hs->b_weights.bda + hs->slices[FSR4_GPU_SLICE_DOWN23].off,
            hs->b_s2_skip.bda,
            hs->b_s3_a.bda,
            w2, h2, w3, h3, FSR4_ACT_RELU, 1U, FSR4_ACT_NONE, 0U
        };
        dev->vt.CmdPushConstants(cmd, hs->p_s2_down.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0U, sizeof(pc), &pc);
    } else {
        fsr4_pc_block_down_t pc = { w2, h2, w3, h3, FSR4_ACT_RELU, 1U, FSR4_ACT_NONE, 0U };
        dev->vt.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, hs->p_s2_down.pl, 0U, 1U, &ds, 0U, NULL);
        dev->vt.CmdPushConstants(cmd, hs->p_s2_down.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0U, sizeof(pc), &pc);
    }
    dev->vt.CmdDispatch(cmd, d.groups_x, d.groups_y, d.groups_z);
    emit_compute_barrier(dev, cmd);
}

static void rec_s3_blk_up(
    DeviceData *dev, VkCommandBuffer cmd, const VkHybridExecState *hs,
    VkDescriptorSet ds, uint32_t w3, uint32_t h3, uint32_t w2, uint32_t h2)
{
    fsr4_dispatch_dims_t d = fsr4_dispatch_s3_block_cmat(w3, h3);
    dev->vt.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, hs->p_s3_up.pipe);
    if (hs->use_cmat_bda) {
        fsr4_pc_block_up_bda_t pc = {
            hs->b_s3_a.bda,
            hs->b_s2_skip.bda,
            hs->b_weights.bda + hs->slices[FSR4_GPU_SLICE_B3_B2].off,
            hs->b_weights.bda + hs->slices[FSR4_GPU_SLICE_UP32].off,
            hs->b_s2_a.bda,
            w3, h3, w2, h2, FSR4_ACT_RELU, 1U, FSR4_UP_SKIP_ADD, FSR4_ACT_NONE
        };
        dev->vt.CmdPushConstants(cmd, hs->p_s3_up.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0U, sizeof(pc), &pc);
    } else {
        fsr4_pc_block_up_t pc = { w3, h3, w2, h2, FSR4_ACT_RELU, 1U, FSR4_UP_SKIP_ADD, FSR4_ACT_NONE };
        dev->vt.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, hs->p_s3_up.pl, 0U, 1U, &ds, 0U, NULL);
        dev->vt.CmdPushConstants(cmd, hs->p_s3_up.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0U, sizeof(pc), &pc);
    }
    dev->vt.CmdDispatch(cmd, d.groups_x, d.groups_y, d.groups_z);
    emit_compute_barrier(dev, cmd);
}

static void rec_s2_blk_up(
    DeviceData *dev, VkCommandBuffer cmd, const VkHybridExecState *hs,
    VkDescriptorSet ds, uint32_t w2, uint32_t h2, uint32_t w1, uint32_t h1)
{
    fsr4_dispatch_dims_t d = fsr4_dispatch_cmat_16x16(w2, h2);
    dev->vt.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, hs->p_s2_up.pipe);
    if (hs->use_cmat_bda) {
        fsr4_pc_block_up_bda_t pc = {
            hs->b_s2_b.bda,
            hs->b_s1_skip_unet.bda,
            hs->b_weights.bda + hs->slices[FSR4_GPU_SLICE_D2_B1].off,
            hs->b_weights.bda + hs->slices[FSR4_GPU_SLICE_UP21].off,
            hs->b_s1_a.bda,
            w2, h2, w1, h1, FSR4_ACT_RELU, 1U, FSR4_UP_SKIP_ADD, FSR4_ACT_NONE
        };
        dev->vt.CmdPushConstants(cmd, hs->p_s2_up.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0U, sizeof(pc), &pc);
    } else {
        fsr4_pc_block_up_t pc = { w2, h2, w1, h1, FSR4_ACT_RELU, 1U, FSR4_UP_SKIP_ADD, FSR4_ACT_NONE };
        dev->vt.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, hs->p_s2_up.pl, 0U, 1U, &ds, 0U, NULL);
        dev->vt.CmdPushConstants(cmd, hs->p_s2_up.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0U, sizeof(pc), &pc);
    }
    dev->vt.CmdDispatch(cmd, d.groups_x, d.groups_y, d.groups_z);
    emit_compute_barrier(dev, cmd);
}

static void update_stem_ds(
    DeviceData *dev,
    const VkHybridExecState *hs,
    VkHybridFrameSlot *sl,
    const Fsr4AneBoundResources *res,
    VkPipeline *out_pipe,
    VkPipelineLayout *out_pl,
    VkDescriptorSet *out_ds)
{
    bool use_storage = res->in_is_storage_image;
    VkDescriptorType img_type =
        use_storage ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    VkDescriptorSet ds = use_storage ? sl->ds_stem_storage : sl->ds_stem_sampled;

    VkImageLayout lay0 = (res->in_layouts[0] != VK_IMAGE_LAYOUT_UNDEFINED)
                             ? res->in_layouts[0]
                             : VK_IMAGE_LAYOUT_GENERAL;
    VkImageLayout lay1 = (res->in_views[1] != VK_NULL_HANDLE &&
                          res->in_layouts[1] != VK_IMAGE_LAYOUT_UNDEFINED)
                             ? res->in_layouts[1]
                             : lay0;
    if (use_storage) {
        lay0 = VK_IMAGE_LAYOUT_GENERAL;
        lay1 = VK_IMAGE_LAYOUT_GENERAL;
    }

    VkDescriptorImageInfo di0 = { VK_NULL_HANDLE, res->in_views[0], lay0 };
    VkDescriptorImageInfo di1 = {
        VK_NULL_HANDLE,
        (res->in_views[1] != VK_NULL_HANDLE) ? res->in_views[1] : res->in_views[0],
        lay1
    };
    VkDescriptorBufferInfo bi_w = {
        hs->b_weights.buffer,
        hs->slices[FSR4_GPU_SLICE_STEM].off,
        hs->slices[FSR4_GPU_SLICE_STEM].bytes
    };
    VkDescriptorBufferInfo bi_dst = { hs->b_s1_a.buffer, 0U, VK_WHOLE_SIZE };

    VkWriteDescriptorSet w[4];
    memset(w, 0, sizeof(w));
    w[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w[0].dstSet = ds; w[0].dstBinding = 0U; w[0].descriptorCount = 1U;
    w[0].descriptorType = img_type; w[0].pImageInfo = &di0;

    w[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w[1].dstSet = ds; w[1].dstBinding = 1U; w[1].descriptorCount = 1U;
    w[1].descriptorType = img_type; w[1].pImageInfo = &di1;

    w[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w[2].dstSet = ds; w[2].dstBinding = 2U; w[2].descriptorCount = 1U;
    w[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w[2].pBufferInfo = &bi_w;

    w[3].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w[3].dstSet = ds; w[3].dstBinding = 3U; w[3].descriptorCount = 1U;
    w[3].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w[3].pBufferInfo = &bi_dst;

    dev->vt.UpdateDescriptorSets(dev->device, 4U, w, 0U, NULL);

    *out_pipe = use_storage ? hs->p_stem_storage.pipe : hs->p_stem_sampled.pipe;
    *out_pl   = use_storage ? hs->p_stem_storage.pl   : hs->p_stem_sampled.pl;
    *out_ds   = ds;
}

static void update_head_ds(
    DeviceData *dev,
    const VkHybridExecState *hs,
    VkHybridFrameSlot *sl,
    const Fsr4AneBoundResources *res)
{
    VkImageLayout lay0 = (res->out_layouts[0] != VK_IMAGE_LAYOUT_UNDEFINED)
                             ? res->out_layouts[0]
                             : VK_IMAGE_LAYOUT_GENERAL;
    VkImageLayout lay1 = (res->out_views[1] != VK_NULL_HANDLE &&
                          res->out_layouts[1] != VK_IMAGE_LAYOUT_UNDEFINED)
                             ? res->out_layouts[1]
                             : lay0;

    VkDescriptorBufferInfo bi_src = { hs->b_s1_b.buffer, 0U, VK_WHOLE_SIZE };
    VkDescriptorBufferInfo bi_w = {
        hs->b_weights.buffer,
        hs->slices[FSR4_GPU_SLICE_D1_B1_HEAD].off,
        hs->slices[FSR4_GPU_SLICE_D1_B1_HEAD].bytes
    };
    VkDescriptorImageInfo di0 = { VK_NULL_HANDLE, res->out_views[0], lay0 };
    VkDescriptorImageInfo di1 = {
        VK_NULL_HANDLE,
        (res->out_views[1] != VK_NULL_HANDLE) ? res->out_views[1] : res->out_views[0],
        lay1
    };
    VkDescriptorBufferInfo bi_pln = { hs->b_dummy.buffer, 0U, VK_WHOLE_SIZE };

    VkWriteDescriptorSet w[5];
    memset(w, 0, sizeof(w));
    w[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w[0].dstSet = sl->ds_s1_head; w[0].dstBinding = 0U; w[0].descriptorCount = 1U;
    w[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w[0].pBufferInfo = &bi_src;

    w[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w[1].dstSet = sl->ds_s1_head; w[1].dstBinding = 1U; w[1].descriptorCount = 1U;
    w[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w[1].pBufferInfo = &bi_w;

    w[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w[2].dstSet = sl->ds_s1_head; w[2].dstBinding = 2U; w[2].descriptorCount = 1U;
    w[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE; w[2].pImageInfo = &di0;

    w[3].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w[3].dstSet = sl->ds_s1_head; w[3].dstBinding = 3U; w[3].descriptorCount = 1U;
    w[3].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE; w[3].pImageInfo = &di1;

    w[4].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w[4].dstSet = sl->ds_s1_head; w[4].dstBinding = 4U; w[4].descriptorCount = 1U;
    w[4].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w[4].pBufferInfo = &bi_pln;

    dev->vt.UpdateDescriptorSets(dev->device, 5U, w, 0U, NULL);
}

static bool begin_oneshot(DeviceData *dev, VkCommandBuffer cmd) {
    if (cmd == VK_NULL_HANDLE || !dev->vt.ResetCommandBuffer ||
        !dev->vt.BeginCommandBuffer || !dev->vt.EndCommandBuffer) {
        return false;
    }
    if (dev->vt.ResetCommandBuffer(cmd, 0U) != VK_SUCCESS) {
        return false;
    }
    VkCommandBufferBeginInfo bi;
    memset(&bi, 0, sizeof(bi));
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    return dev->vt.BeginCommandBuffer(cmd, &bi) == VK_SUCCESS;
}

static bool begin_reusable(DeviceData *dev, VkCommandBuffer cmd) {
    if (cmd == VK_NULL_HANDLE || !dev->vt.ResetCommandBuffer ||
        !dev->vt.BeginCommandBuffer || !dev->vt.EndCommandBuffer) {
        return false;
    }
    if (dev->vt.ResetCommandBuffer(cmd, 0U) != VK_SUCCESS) {
        return false;
    }
    VkCommandBufferBeginInfo bi;
    memset(&bi, 0, sizeof(bi));
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = 0U;
    return dev->vt.BeginCommandBuffer(cmd, &bi) == VK_SUCCESS;
}

static void resolve_hwx_f16_strides(
    const AneH16Program *prog,
    int surf_idx,
    uint32_t grid_w,
    uint32_t grid_h,
    uint32_t fallback_row_f16,
    uint32_t *out_row_f16,
    uint32_t *out_plane_f16)
{
    uint32_t row_f16 = fallback_row_f16;
    uint32_t plane_f16 = grid_h * row_f16;

    if (prog && surf_idx >= 0 && (uint32_t)surf_idx < prog->surface_count) {
        const AneSurfaceDesc *sd = &prog->surfaces[surf_idx];
        if (sd->layout.valid &&
            sd->layout.row_stride_bytes >= (uint64_t)grid_w * 2ULL &&
            (sd->layout.row_stride_bytes % 16ULL) == 0ULL &&
            sd->layout.plane_stride_bytes >= (uint64_t)grid_h * sd->layout.row_stride_bytes &&
            (sd->layout.plane_stride_bytes % 16ULL) == 0ULL) {
            row_f16 = (uint32_t)(sd->layout.row_stride_bytes / 2ULL);
            plane_f16 = (uint32_t)(sd->layout.plane_stride_bytes / 2ULL);
        }
    }
    *out_row_f16 = row_f16;
    if (out_plane_f16) {
        *out_plane_f16 = plane_f16;
    }
}

static void make_aligned_ssbo_binding(
    const DeviceData *dev,
    VkBuffer buf,
    VkDeviceSize byte_offset,
    VkDeviceSize byte_range,
    VkDescriptorBufferInfo *out_info,
    uint32_t *out_rel_u32)
{
    VkDeviceSize align = dev->phys_props.limits.minStorageBufferOffsetAlignment;
    if (align < 16U) {
        align = 16U;
    }
    VkDeviceSize desc_off = ((align & (align - 1U)) == 0U)
                                ? (byte_offset & ~(align - 1U))
                                : ((byte_offset / align) * align);
    VkDeviceSize rem = byte_offset - desc_off;
    VkDeviceSize desc_range = VK_WHOLE_SIZE;
    if (byte_range != 0U && byte_range != VK_WHOLE_SIZE) {
        desc_range = byte_range + rem;
    }
    out_info->buffer = buf;
    out_info->offset = desc_off;
    out_info->range = desc_range;
    *out_rel_u32 = (uint32_t)(rem / 4U);
}

static void compute_scratch_pack_bounds(
    const Fsr4AneScratchLayout *slay,
    VkDeviceSize out_byte_range,
    uint32_t write_y_begin,
    uint32_t write_y_end,
    bool zero_top,
    bool zero_bottom,
    uint32_t *out_by_start,
    uint32_t *out_by_end,
    uint32_t *out_bx_end)
{
    uint32_t row_stride_px = slay->row_stride_bytes / slay->pixel_stride_bytes;
    uint32_t right_pad = (slay->pad_x < 5U) ? 5U : slay->pad_x;
    uint32_t bx_end = slay->pad_x + slay->s1_w + right_pad;
    if (bx_end > row_stride_px) {
        bx_end = row_stride_px;
    }

    uint32_t by_start = zero_top ? 0U : (slay->pad_y + write_y_begin);
    uint32_t by_end = slay->pad_y + write_y_end;
    if (zero_bottom) {
        uint32_t base_rows = slay->pad_y + slay->s1_h + slay->pad_y;
        uint32_t extra_rows = 1U;
        if (out_byte_range != 0U && out_byte_range != VK_WHOLE_SIZE) {
            uint64_t avail_rows = (uint64_t)out_byte_range / (uint64_t)slay->row_stride_bytes;
            if (avail_rows < (uint64_t)(base_rows + extra_rows)) {
                extra_rows = 0U;
            }
        }
        by_end = base_rows + extra_rows;
    }

    *out_by_start = by_start;
    *out_by_end = by_end;
    *out_bx_end = bx_end;
}

static void write_ds_ssbo1_cached(
    DeviceData *dev,
    VkDescriptorSet ds,
    VkHybridScratchDsCache *cache,
    const VkDescriptorBufferInfo *bi)
{
    if (cache && cache->valid &&
        cache->buf[0] == bi->buffer && cache->off[0] == bi->offset && cache->range[0] == bi->range) {
        return;
    }
    write_ds_ssbos(dev, ds, bi, 1U);
    if (cache) {
        cache->valid = true;
        cache->buf[0] = bi->buffer;
        cache->off[0] = bi->offset;
        cache->range[0] = bi->range;
    }
}

static void write_ds_head1_cached(
    DeviceData *dev,
    VkDescriptorSet ds,
    VkHybridHeadBdaDsCache *cache,
    const VkDescriptorBufferInfo *bi)
{
    if (cache && cache->valid &&
        cache->buf[0] == bi->buffer && cache->off[0] == bi->offset && cache->range[0] == bi->range) {
        return;
    }
    write_ds_ssbos(dev, ds, bi, 1U);
    if (cache) {
        cache->valid = true;
        cache->buf[0] = bi->buffer;
        cache->off[0] = bi->offset;
        cache->range[0] = bi->range;
    }
}

static void write_ds_ssbos_cached(
    DeviceData *dev,
    VkDescriptorSet ds,
    VkHybridScratchDsCache *cache,
    const VkDescriptorBufferInfo bi[3])
{
    if (cache && cache->valid &&
        cache->buf[0] == bi[0].buffer && cache->off[0] == bi[0].offset && cache->range[0] == bi[0].range &&
        cache->buf[1] == bi[1].buffer && cache->off[1] == bi[1].offset && cache->range[1] == bi[1].range &&
        cache->buf[2] == bi[2].buffer && cache->off[2] == bi[2].offset && cache->range[2] == bi[2].range) {
        return;
    }
    write_ds_ssbos(dev, ds, bi, 3U);
    if (cache) {
        cache->valid = true;
        for (uint32_t i = 0; i < 3U; ++i) {
            cache->buf[i] = bi[i].buffer;
            cache->off[i] = bi[i].offset;
            cache->range[i] = bi[i].range;
        }
    }
}

static void write_ds_ssbos4_cached(
    DeviceData *dev,
    VkDescriptorSet ds,
    VkHybridHeadBdaDsCache *cache,
    const VkDescriptorBufferInfo bi[4])
{
    if (cache && cache->valid &&
        cache->buf[0] == bi[0].buffer && cache->off[0] == bi[0].offset && cache->range[0] == bi[0].range &&
        cache->buf[1] == bi[1].buffer && cache->off[1] == bi[1].offset && cache->range[1] == bi[1].range &&
        cache->buf[2] == bi[2].buffer && cache->off[2] == bi[2].offset && cache->range[2] == bi[2].range &&
        cache->buf[3] == bi[3].buffer && cache->off[3] == bi[3].offset && cache->range[3] == bi[3].range) {
        return;
    }
    write_ds_ssbos(dev, ds, bi, 4U);
    if (cache) {
        cache->valid = true;
        for (uint32_t i = 0; i < 4U; ++i) {
            cache->buf[i] = bi[i].buffer;
            cache->off[i] = bi[i].offset;
            cache->range[i] = bi[i].range;
        }
    }
}

static inline uint32_t postpass_head_s1_stride(uint32_t s1_w)
{
    /* Align to 4 S1 pixels = 128-byte cache-line row alignment at 32 B/px */
    return fsr4_align_up_u32(s1_w, 4U);
}

static bool rec_scratch_unpack_x(
    DeviceData *dev,
    VkCommandBuffer cmd,
    const VkHybridExecState *hs,
    VkDescriptorSet ds,
    VkHybridScratchDsCache *ds_cache,
    bool prepass_bda,
    const Fsr4AneSentinelHeader *hdr,
    const Fsr4AneBoundResources *res,
    uint32_t strip_x0,
    uint32_t strip_y0,
    uint32_t dst_w,
    uint32_t dst_h,
    uint32_t out_mode,
    VkBuffer dst_packed,
    VkBuffer dst_planar,
    uint32_t dst_row_stride_f16,
    uint32_t dst_plane_stride_f16)
{
    Fsr4AneScratchLayout slay;
    if (!fsr4_ane_decode_scratch_layout(hdr, &slay)) {
        return false;
    }

    bool use_prepass = prepass_bda && hs->b_prepass_s1.valid;
    VkDescriptorBufferInfo bi[3];
    uint32_t src_base_u32 = 0U;
    if (use_prepass) {
        bi[0].buffer = hs->b_prepass_s1.buffer;
        bi[0].offset = 0U;
        bi[0].range = VK_WHOLE_SIZE;
    } else {
        make_aligned_ssbo_binding(dev, res->in_buffer, res->in_offset, res->in_range, &bi[0], &src_base_u32);
    }
    bi[1].buffer = (dst_packed != VK_NULL_HANDLE) ? dst_packed : hs->b_dummy.buffer;
    bi[1].offset = 0U;
    bi[1].range = VK_WHOLE_SIZE;
    bi[2].buffer = (dst_planar != VK_NULL_HANDLE) ? dst_planar : hs->b_dummy.buffer;
    bi[2].offset = 0U;
    bi[2].range = VK_WHOLE_SIZE;
    write_ds_ssbos_cached(dev, ds, ds_cache, bi);

    Fsr4ScratchUnpackPC pc;
    memset(&pc, 0, sizeof(pc));
    pc.s1_w = slay.s1_w;
    pc.s1_h = slay.s1_h;
    pc.dst_w = dst_w;
    pc.dst_h = dst_h;
    pc.strip_y0 = strip_y0;
    pc.pad_x = use_prepass ? 0U : slay.pad_x;
    pc.pad_y = use_prepass ? 0U : slay.pad_y;
    pc.src_row_stride_u32 = use_prepass ? (slay.s1_w * 8U) : (slay.row_stride_bytes / 4U);
    pc.src_base_u32 = src_base_u32;
    pc.elem_fmt = use_prepass ? 1U : slay.elem_fmt;
    pc.out_mode = out_mode;
    pc.dst_row_stride_f16 = dst_row_stride_f16;
    pc.dst_plane_stride_f16 = dst_plane_stride_f16;
    pc.strip_x0 = strip_x0;

    const VkHybridPipe *upipe =
        (pc.elem_fmt == 1U && pc.out_mode == 1U && hs->p_scratch_unpack_f16_planar.pipe != VK_NULL_HANDLE)
            ? &hs->p_scratch_unpack_f16_planar
            : &hs->p_scratch_unpack;
    uint32_t gx = (dst_w + 15U) / 16U;
    uint32_t gy = (dst_h + 7U) / 8U;
    dev->vt.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, upipe->pipe);
    dev->vt.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, upipe->pl,
                                  0U, 1U, &ds, 0U, NULL);
    dev->vt.CmdPushConstants(cmd, upipe->pl, VK_SHADER_STAGE_COMPUTE_BIT,
                             0U, sizeof(pc), &pc);
    dev->vt.CmdDispatch(cmd, gx, gy, 1U);
    return true;
}

static bool rec_scratch_unpack(
    DeviceData *dev,
    VkCommandBuffer cmd,
    const VkHybridExecState *hs,
    VkDescriptorSet ds,
    VkHybridScratchDsCache *ds_cache,
    bool prepass_bda,
    const Fsr4AneSentinelHeader *hdr,
    const Fsr4AneBoundResources *res,
    uint32_t strip_y0,
    uint32_t dst_w,
    uint32_t dst_h,
    uint32_t out_mode,
    VkBuffer dst_packed,
    VkBuffer dst_planar,
    uint32_t dst_row_stride_f16,
    uint32_t dst_plane_stride_f16)
{
    return rec_scratch_unpack_x(
        dev, cmd, hs, ds, ds_cache, prepass_bda, hdr, res, 0U, strip_y0, dst_w, dst_h,
        out_mode, dst_packed, dst_planar, dst_row_stride_f16, dst_plane_stride_f16);
}

static bool rec_scratch_pack_x(
    DeviceData *dev,
    VkCommandBuffer cmd,
    const VkHybridExecState *hs,
    VkDescriptorSet ds,
    VkHybridScratchDsCache *ds_cache,
    const Fsr4AneSentinelHeader *hdr,
    const Fsr4AneBoundResources *res,
    uint32_t src_mode,
    VkBuffer src_packed,
    VkBuffer src_planar,
    uint32_t src_w,
    uint32_t src_h,
    uint32_t src_x_offset,
    uint32_t src_y_offset,
    uint32_t write_x_begin,
    uint32_t write_x_end,
    uint32_t bx_start,
    uint32_t bx_end_override,
    uint32_t write_y_begin,
    uint32_t write_y_end,
    bool zero_top,
    bool zero_bottom,
    uint32_t src_row_stride_f16,
    uint32_t src_plane_stride_f16)
{
    Fsr4AneScratchLayout slay;
    if (!fsr4_ane_decode_scratch_layout(hdr, &slay)) {
        return false;
    }

    uint32_t by_start = 0U, by_end = 0U, full_bx_end = 0U;
    compute_scratch_pack_bounds(
        &slay, res->out_range, write_y_begin, write_y_end, zero_top, zero_bottom,
        &by_start, &by_end, &full_bx_end);
    uint32_t bx_end = (bx_end_override != 0U && bx_end_override < full_bx_end)
                          ? bx_end_override
                          : full_bx_end;
    uint32_t wx_end = (write_x_end != 0U) ? write_x_end : slay.s1_w;
    if (bx_end <= bx_start || by_end <= by_start) {
        return false;
    }

    VkDescriptorBufferInfo bi[3];
    uint32_t dst_base_u32 = 0U;
    bi[0].buffer = (src_packed != VK_NULL_HANDLE) ? src_packed : hs->b_dummy.buffer;
    bi[0].offset = 0U;
    bi[0].range = VK_WHOLE_SIZE;
    bi[1].buffer = (src_planar != VK_NULL_HANDLE) ? src_planar : hs->b_dummy.buffer;
    bi[1].offset = 0U;
    bi[1].range = VK_WHOLE_SIZE;
    make_aligned_ssbo_binding(dev, res->out_buffer, res->out_offset, res->out_range, &bi[2], &dst_base_u32);
    write_ds_ssbos_cached(dev, ds, ds_cache, bi);

    Fsr4ScratchPackPC pc;
    memset(&pc, 0, sizeof(pc));
    pc.s1_w = slay.s1_w;
    pc.s1_h = slay.s1_h;
    pc.src_w = src_w;
    pc.src_h = src_h;
    pc.src_y_offset = src_y_offset;
    pc.write_y_begin = write_y_begin;
    pc.write_y_end = write_y_end;
    pc.by_start = by_start;
    pc.by_end = by_end;
    pc.bx_end = bx_end;
    pc.pad_x = slay.pad_x;
    pc.pad_y = slay.pad_y;
    pc.dst_row_stride_u32 = slay.row_stride_bytes / 4U;
    pc.dst_base_u32 = dst_base_u32;
    pc.src_row_stride_f16 = src_row_stride_f16;
    pc.src_plane_stride_f16 = src_plane_stride_f16;
    pc.elem_fmt = slay.elem_fmt;
    pc.src_mode = src_mode;
    pc.bx_start = bx_start;
    pc.write_x_begin = write_x_begin;
    pc.write_x_end = wx_end;
    pc.src_x_offset = src_x_offset;

    uint32_t gx = ((bx_end - bx_start) + 15U) / 16U;
    uint32_t gy = ((by_end - by_start) + 7U) / 8U;
    dev->vt.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, hs->p_scratch_pack.pipe);
    dev->vt.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, hs->p_scratch_pack.pl,
                                  0U, 1U, &ds, 0U, NULL);
    dev->vt.CmdPushConstants(cmd, hs->p_scratch_pack.pl, VK_SHADER_STAGE_COMPUTE_BIT,
                             0U, sizeof(pc), &pc);
    dev->vt.CmdDispatch(cmd, gx, gy, 1U);
    return true;
}

static bool rec_scratch_pack(
    DeviceData *dev,
    VkCommandBuffer cmd,
    const VkHybridExecState *hs,
    VkDescriptorSet ds,
    VkHybridScratchDsCache *ds_cache,
    const Fsr4AneSentinelHeader *hdr,
    const Fsr4AneBoundResources *res,
    uint32_t src_mode,
    VkBuffer src_packed,
    VkBuffer src_planar,
    uint32_t src_w,
    uint32_t src_h,
    uint32_t src_y_offset,
    uint32_t write_y_begin,
    uint32_t write_y_end,
    bool zero_top,
    bool zero_bottom,
    uint32_t src_row_stride_f16,
    uint32_t src_plane_stride_f16)
{
    return rec_scratch_pack_x(
        dev, cmd, hs, ds, ds_cache, hdr, res, src_mode, src_packed, src_planar,
        src_w, src_h, 0U, src_y_offset, 0U, 0U, 0U, 0U, write_y_begin, write_y_end,
        zero_top, zero_bottom, src_row_stride_f16, src_plane_stride_f16);
}

static bool rec_s1_scratch_in(
    DeviceData *dev,
    VkCommandBuffer cmd,
    const VkHybridExecState *hs,
    VkDescriptorSet ds,
    VkHybridScratchDsCache *ds_cache,
    const Fsr4AneSentinelHeader *hdr,
    const Fsr4AneBoundResources *res,
    uint32_t strip_y0,
    uint32_t w1,
    uint32_t h1)
{
    Fsr4AneScratchLayout slay;
    if (!fsr4_ane_decode_scratch_layout(hdr, &slay) || slay.elem_fmt > 2U) {
        return false;
    }

    const VkHybridPipe *pipe = &hs->p_s1_scratch_in_fmt[slay.elem_fmt];
    VkDescriptorBufferInfo bi[3];
    uint32_t src_base_u32 = 0U;
    make_aligned_ssbo_binding(dev, res->in_buffer, res->in_offset, res->in_range, &bi[0], &src_base_u32);

    fsr4_dispatch_dims_t d = fsr4_dispatch_cmat_16x16(w1, h1);
    dev->vt.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe->pipe);
    if (hs->use_cmat_bda) {
        write_ds_ssbo1_cached(dev, ds, ds_cache, &bi[0]);
        Fsr4S1ScratchInBdaPC pc;
        memset(&pc, 0, sizeof(pc));
        pc.w_bda              = hs->b_weights.bda + hs->slices[FSR4_GPU_SLICE_E1_B0].off;
        pc.dst_bda            = hs->b_s1_b.bda;
        pc.w1                 = w1;
        pc.h1                 = h1;
        pc.s1_w               = slay.s1_w;
        pc.s1_h               = slay.s1_h;
        pc.strip_y0           = strip_y0;
        pc.pad_x              = slay.pad_x;
        pc.pad_y              = slay.pad_y;
        pc.src_row_stride_u32 = slay.row_stride_bytes / 4U;
        pc.src_base_u32       = src_base_u32;
        pc.elem_fmt           = slay.elem_fmt;
        pc.act_type           = FSR4_ACT_RELU;
        pc.flags              = 1U;
        dev->vt.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe->pl,
                                      0U, 1U, &ds, 0U, NULL);
        dev->vt.CmdPushConstants(cmd, pipe->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0U, sizeof(pc), &pc);
    } else {
        bi[1].buffer = hs->b_weights.buffer;
        bi[1].offset = hs->slices[FSR4_GPU_SLICE_E1_B0].off;
        bi[1].range  = hs->slices[FSR4_GPU_SLICE_E1_B0].bytes;
        bi[2].buffer = hs->b_s1_b.buffer;
        bi[2].offset = 0U;
        bi[2].range  = VK_WHOLE_SIZE;
        write_ds_ssbos_cached(dev, ds, ds_cache, bi);

        Fsr4S1ScratchInPC pc;
        memset(&pc, 0, sizeof(pc));
        pc.w1                 = w1;
        pc.h1                 = h1;
        pc.s1_w               = slay.s1_w;
        pc.s1_h               = slay.s1_h;
        pc.strip_y0           = strip_y0;
        pc.pad_x              = slay.pad_x;
        pc.pad_y              = slay.pad_y;
        pc.src_row_stride_u32 = slay.row_stride_bytes / 4U;
        pc.src_base_u32       = src_base_u32;
        pc.elem_fmt           = slay.elem_fmt;
        pc.act_type           = FSR4_ACT_RELU;
        pc.flags              = 1U;
        dev->vt.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe->pl,
                                      0U, 1U, &ds, 0U, NULL);
        dev->vt.CmdPushConstants(cmd, pipe->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0U, sizeof(pc), &pc);
    }
    dev->vt.CmdDispatch(cmd, d.groups_x, d.groups_y, d.groups_z);
    emit_compute_barrier(dev, cmd);
    return true;
}

static bool rec_s1_scratch_out(
    DeviceData *dev,
    VkCommandBuffer cmd,
    const VkHybridExecState *hs,
    VkDescriptorSet ds,
    VkHybridScratchDsCache *ds_cache,
    const Fsr4AneSentinelHeader *hdr,
    const Fsr4AneBoundResources *res,
    uint32_t src_w,
    uint32_t src_h,
    uint32_t write_y_end,
    bool zero_bottom)
{
    Fsr4AneScratchLayout slay;
    if (!fsr4_ane_decode_scratch_layout(hdr, &slay) || slay.elem_fmt > 2U) {
        return false;
    }

    uint32_t by_start = 0U, by_end = 0U, bx_end = 0U;
    compute_scratch_pack_bounds(
        &slay, res->out_range, 0U, write_y_end, true, zero_bottom,
        &by_start, &by_end, &bx_end);
    if (slay.s1_w == 0U || write_y_end == 0U || bx_end == 0U || by_end <= by_start) {
        return false;
    }

    const VkHybridPipe *pipe = &hs->p_s1_scratch_out_fmt[slay.elem_fmt];
    VkDescriptorBufferInfo bi[3];
    uint32_t dst_base_u32 = 0U;
    make_aligned_ssbo_binding(dev, res->out_buffer, res->out_offset, res->out_range, &bi[2], &dst_base_u32);

    fsr4_dispatch_dims_t d = fsr4_dispatch_cmat_16x16(slay.s1_w, write_y_end);
    dev->vt.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe->pipe);
    if (hs->use_cmat_bda) {
        write_ds_ssbo1_cached(dev, ds, ds_cache, &bi[2]);
        Fsr4S1ScratchOutBdaPC pc;
        memset(&pc, 0, sizeof(pc));
        pc.src_bda            = hs->b_s1_a.bda;
        pc.w_bda              = hs->b_weights.bda + hs->slices[FSR4_GPU_SLICE_D1_B0].off;
        pc.src_w              = src_w;
        pc.src_h              = src_h;
        pc.s1_w               = slay.s1_w;
        pc.write_y_end        = write_y_end;
        pc.by_start           = by_start;
        pc.by_end             = by_end;
        pc.bx_end             = bx_end;
        pc.pad_x              = slay.pad_x;
        pc.pad_y              = slay.pad_y;
        pc.dst_row_stride_u32 = slay.row_stride_bytes / 4U;
        pc.dst_base_u32       = dst_base_u32;
        pc.elem_fmt           = slay.elem_fmt;
        pc.act_type           = FSR4_ACT_RELU;
        pc.flags              = 1U;
        dev->vt.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe->pl,
                                      0U, 1U, &ds, 0U, NULL);
        dev->vt.CmdPushConstants(cmd, pipe->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0U, sizeof(pc), &pc);
    } else {
        bi[0].buffer = hs->b_s1_a.buffer;
        bi[0].offset = 0U;
        bi[0].range  = VK_WHOLE_SIZE;
        bi[1].buffer = hs->b_weights.buffer;
        bi[1].offset = hs->slices[FSR4_GPU_SLICE_D1_B0].off;
        bi[1].range  = hs->slices[FSR4_GPU_SLICE_D1_B0].bytes;
        write_ds_ssbos_cached(dev, ds, ds_cache, bi);

        Fsr4S1ScratchOutPC pc;
        memset(&pc, 0, sizeof(pc));
        pc.src_w              = src_w;
        pc.src_h              = src_h;
        pc.s1_w               = slay.s1_w;
        pc.write_y_end        = write_y_end;
        pc.by_start           = by_start;
        pc.by_end             = by_end;
        pc.bx_end             = bx_end;
        pc.pad_x              = slay.pad_x;
        pc.pad_y              = slay.pad_y;
        pc.dst_row_stride_u32 = slay.row_stride_bytes / 4U;
        pc.dst_base_u32       = dst_base_u32;
        pc.elem_fmt           = slay.elem_fmt;
        pc.act_type           = FSR4_ACT_RELU;
        pc.flags              = 1U;
        dev->vt.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe->pl,
                                      0U, 1U, &ds, 0U, NULL);
        dev->vt.CmdPushConstants(cmd, pipe->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0U, sizeof(pc), &pc);
    }
    dev->vt.CmdDispatch(cmd, d.groups_x, d.groups_y, d.groups_z);
    return true;
}

/* -------------------------------------------------------------------------
 * 1. Full 16-dispatch GPU U-Net (GPU_FP16 full frame OR HYBRID_TILE 80% top)
 * ------------------------------------------------------------------------- */

static bool rec_s1_head_bda(
    DeviceData *dev,
    VkCommandBuffer cmd,
    const VkHybridExecState *hs,
    VkDescriptorSet ds,
    VkHybridHeadBdaDsCache *ds_cache,
    uint32_t src_mode,
    VkBuffer src_packed,
    uint64_t src_packed_bda,
    VkBuffer src_planar,
    uint32_t src_w,
    uint32_t src_h,
    uint32_t src_x_off,
    uint32_t src_y_off,
    uint32_t dst_x_off,
    uint32_t dst_y_off,
    uint32_t write_w,
    uint32_t write_h,
    uint32_t full_s1_w,
    uint32_t full_s1_h,
    uint32_t dst_s1_stride,
    uint32_t src_row_stride_f16,
    uint32_t src_plane_stride_f16)
{
    const VkHybridPipe *pipe = (src_mode == 0U) ? &hs->p_s1_head_bda_gpu : &hs->p_s1_head_bda_ane;
    if (pipe->pipe == VK_NULL_HANDLE || !hs->b_postpass_head.valid || !hs->weights_loaded ||
        write_w == 0U || write_h == 0U) {
        return false;
    }

    fsr4_dispatch_dims_t d = fsr4_dispatch_cmat_16x16(write_w, write_h);
    dev->vt.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe->pipe);
    if (hs->use_cmat_bda) {
        if (src_mode == 1U) {
            VkDescriptorBufferInfo bi0 = {
                (src_planar != VK_NULL_HANDLE) ? src_planar : hs->b_dummy.buffer, 0U, VK_WHOLE_SIZE
            };
            write_ds_head1_cached(dev, ds, ds_cache, &bi0);
            dev->vt.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe->pl, 0U, 1U, &ds, 0U, NULL);
        }
        Fsr4S1BlockHeadBda2PC pc;
        memset(&pc, 0, sizeof(pc));
        pc.src_bda = (src_mode == 0U) ? src_packed_bda : 0ULL;
        pc.w_bda   = hs->b_weights.bda + hs->slices[FSR4_GPU_SLICE_D1_B1_HEAD].off;
        pc.dst_bda = hs->postpass_head_bda;
        pc.src_w = src_w;
        pc.src_h = src_h;
        pc.src_x_off = src_x_off;
        pc.src_y_off = src_y_off;
        pc.dst_x_off = dst_x_off;
        pc.dst_y_off = dst_y_off;
        pc.write_w = write_w;
        pc.write_h = write_h;
        pc.full_s1_w = full_s1_w;
        pc.full_s1_h = full_s1_h;
        pc.dst_s1_stride = dst_s1_stride;
        pc.src_mode = src_mode;
        pc.src_row_stride_f16 = src_row_stride_f16;
        pc.src_plane_stride_f16 = src_plane_stride_f16;
        pc.act_type = FSR4_ACT_RELU;
        pc.flags = 1U;
        dev->vt.CmdPushConstants(cmd, pipe->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0U, sizeof(pc), &pc);
    } else {
        VkDescriptorBufferInfo bi[4] = {
            { (src_mode == 0U && src_packed != VK_NULL_HANDLE) ? src_packed : hs->b_dummy.buffer, 0U, VK_WHOLE_SIZE },
            { hs->b_weights.buffer, hs->slices[FSR4_GPU_SLICE_D1_B1_HEAD].off, hs->slices[FSR4_GPU_SLICE_D1_B1_HEAD].bytes },
            { hs->b_postpass_head.buffer, 0U, VK_WHOLE_SIZE },
            { (src_mode == 1U && src_planar != VK_NULL_HANDLE) ? src_planar : hs->b_dummy.buffer, 0U, VK_WHOLE_SIZE },
        };
        write_ds_ssbos4_cached(dev, ds, ds_cache, bi);

        Fsr4S1BlockHeadBdaPC pc;
        memset(&pc, 0, sizeof(pc));
        pc.src_w = src_w;
        pc.src_h = src_h;
        pc.src_x_off = src_x_off;
        pc.src_y_off = src_y_off;
        pc.dst_x_off = dst_x_off;
        pc.dst_y_off = dst_y_off;
        pc.write_w = write_w;
        pc.write_h = write_h;
        pc.full_s1_w = full_s1_w;
        pc.full_s1_h = full_s1_h;
        pc.dst_s1_stride = dst_s1_stride;
        pc.src_mode = src_mode;
        pc.src_row_stride_f16 = src_row_stride_f16;
        pc.src_plane_stride_f16 = src_plane_stride_f16;
        pc.act_type = FSR4_ACT_RELU;
        pc.flags = 1U; /* residual */
        dev->vt.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe->pl, 0U, 1U, &ds, 0U, NULL);
        dev->vt.CmdPushConstants(cmd, pipe->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0U, sizeof(pc), &pc);
    }
    dev->vt.CmdDispatch(cmd, d.groups_x, d.groups_y, d.groups_z);
    return true;
}

static bool rec_ane_head_pack(
    DeviceData *dev,
    VkCommandBuffer cmd,
    VkHybridExecState *hs,
    VkDescriptorSet ds,
    VkHybridHeadBdaDsCache *ds_cache,
    VkBuffer src_planar,
    uint32_t src_x_off,
    uint32_t src_y_off,
    uint32_t dst_x_off,
    uint32_t dst_y_off,
    uint32_t write_w,
    uint32_t write_h,
    uint32_t dst_s1_stride,
    uint32_t src_row_stride_f16,
    uint32_t src_plane_stride_f16)
{
    const VkHybridPipe *pipe = &hs->p_ane_head_pack;
    if (pipe->pipe == VK_NULL_HANDLE || !hs->b_postpass_head.valid ||
        src_planar == VK_NULL_HANDLE || write_w == 0U || write_h == 0U ||
        (src_x_off & 7U) != 0U) {
        return false;
    }

    VkDescriptorBufferInfo bi0 = { src_planar, 0U, VK_WHOLE_SIZE };
    write_ds_head1_cached(dev, ds, ds_cache, &bi0);

    Fsr4AneHeadPackPC pc;
    memset(&pc, 0, sizeof(pc));
    pc.dst_bda              = hs->postpass_head_bda;
    pc.src_x_off            = src_x_off;
    pc.src_y_off            = src_y_off;
    pc.dst_x_off            = dst_x_off;
    pc.dst_y_off            = dst_y_off;
    pc.write_w              = write_w;
    pc.write_h              = write_h;
    pc.dst_s1_stride        = dst_s1_stride;
    pc.src_row_stride_f16   = src_row_stride_f16;
    pc.src_plane_stride_f16 = src_plane_stride_f16;

    dev->vt.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe->pipe);
    dev->vt.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe->pl, 0U, 1U, &ds, 0U, NULL);
    dev->vt.CmdPushConstants(cmd, pipe->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0U, sizeof(pc), &pc);
    dev->vt.CmdDispatch(cmd, (write_w + 63U) / 64U, (write_h + 7U) / 8U, 1U);
    return true;
}

static void emit_postpass_head_meta_update(
    DeviceData *dev,
    VkCommandBuffer cmd,
    VkHybridExecState *hs,
    uint32_t slot_idx,
    uint32_t s1_w,
    uint32_t s1_h)
{
    if (!hs->b_head_meta.valid || !dev->vt.CmdUpdateBuffer || slot_idx >= HYBRID_FRAME_SLOTS) {
        return;
    }
    uint32_t stride = postpass_head_s1_stride(s1_w);
    uint32_t w_m1 = (s1_w > 0U) ? (s1_w - 1U) : 0U;
    uint32_t h_m1 = (s1_h > 0U) ? (s1_h - 1U) : 0U;
    if (hs->head_meta_cached &&
        hs->head_meta_cached_bda == hs->postpass_head_bda &&
        hs->head_meta_cached_stride == stride &&
        hs->head_meta_cached_w_m1 == w_m1 &&
        hs->head_meta_cached_h_m1 == h_m1) {
        dev->hybrid_slot_head_meta_bda[slot_idx] = 0ULL;
        return;
    }
    Fsr4PostpassHeadMeta meta;
    memset(&meta, 0, sizeof(meta));
    meta.head_bda = hs->postpass_head_bda;
    meta.s1_stride = stride;
    meta.s1_w_m1 = w_m1;
    meta.s1_h_m1 = h_m1;
    meta.magic = FSR4_POSTPASS_HEAD_META_MAGIC;
    dev->vt.CmdUpdateBuffer(cmd, hs->b_head_meta.buffer, 0U, sizeof(meta), &meta);
    /*
     * Defer committing hs->head_meta_cached until QueueSubmit/QueueSubmit2 for
     * this CB returns VK_SUCCESS (vk_hybrid_commit_head_meta_cache), so failed
     * Stage 1 / Stage 2 ANE / quarantined recovery never poisons the cache.
     */
    dev->hybrid_slot_head_meta_bda[slot_idx] = meta.head_bda;
    dev->hybrid_slot_head_meta_w[slot_idx] = s1_w;
    dev->hybrid_slot_head_meta_h[slot_idx] = s1_h;
}

void vk_hybrid_commit_head_meta_cache(DeviceData *dev, uint32_t slot_idx) {
    if (!dev || !dev->hybrid.lock_init || slot_idx >= HYBRID_FRAME_SLOTS) {
        return;
    }
    VkHybridExecState *hs = &dev->hybrid;
    pthread_mutex_lock(&hs->lock);
    uint64_t bda = dev->hybrid_slot_head_meta_bda[slot_idx];
    uint32_t s1_w = dev->hybrid_slot_head_meta_w[slot_idx];
    uint32_t s1_h = dev->hybrid_slot_head_meta_h[slot_idx];
    dev->hybrid_slot_head_meta_bda[slot_idx] = 0ULL;
    if (bda != 0ULL && hs->b_postpass_head.valid && hs->postpass_head_bda == bda) {
        hs->head_meta_cached = true;
        hs->head_meta_cached_bda = bda;
        hs->head_meta_cached_stride = postpass_head_s1_stride(s1_w);
        hs->head_meta_cached_w_m1 = (s1_w > 0U) ? (s1_w - 1U) : 0U;
        hs->head_meta_cached_h_m1 = (s1_h > 0U) ? (s1_h - 1U) : 0U;
    }
    pthread_mutex_unlock(&hs->lock);
}

bool vk_hybrid_record_gpu_unet_cmd(
    DeviceData *dev,
    uint32_t slot_idx,
    uint32_t qf,
    uint32_t strip_in_y,
    uint32_t strip_padded_h,
    uint32_t out_y_limit,
    bool write_status,
    bool skip_pre_barrier,
    bool prepass_bda,
    bool postpass_bda,
    const Fsr4AneSentinelHeader *hdr,
    const Fsr4AneBoundResources *res,
    VkCommandBuffer *out_cmd)
{
    VkHybridExecState *hs = &dev->hybrid;
    if (slot_idx >= HYBRID_FRAME_SLOTS || !hdr || !res || !out_cmd) {
        return false;
    }

    bool is_scratch = (hdr->flags & FSR4_ANE_FLAG_SCRATCH_POST_STEM) != 0U;

    pthread_mutex_lock(&hs->lock);
    if (!hs->pipelines_ready || !hs->weights_loaded || !hs->scratch_ready ||
        !ensure_hybrid_cmd_pool_locked(dev, qf)) {
        pthread_mutex_unlock(&hs->lock);
        return false;
    }

    VkHybridFrameSlot *sl = &hs->slots[slot_idx];
    VkCommandBuffer cmd = sl->cmd_gpu_unet;
    if (write_status) {
        dev->hybrid_slot_head_meta_bda[slot_idx] = 0ULL;
    }
    bool can_cache = is_scratch && !write_status && !dev->prof_enabled;
    if (can_cache && sl->cmd_gpu_unet_cache.valid) {
        const VkHybridGpuUnetCmdCache *cc = &sl->cmd_gpu_unet_cache;
        if (cc->state_generation == hs->state_generation &&
            cc->qf == qf &&
            cc->width == hdr->width &&
            cc->height == hdr->height &&
            cc->flags == hdr->flags &&
            cc->reserved0 == hdr->reserved0 &&
            cc->reserved1 == hdr->reserved1 &&
            cc->strip_in_y == strip_in_y &&
            cc->strip_padded_h == strip_padded_h &&
            cc->out_y_limit == out_y_limit &&
            cc->skip_pre_barrier == skip_pre_barrier &&
            cc->prepass_bda == prepass_bda &&
            cc->prepass_s1_bda == (prepass_bda ? hs->prepass_s1_bda : 0ULL) &&
            cc->postpass_bda == postpass_bda &&
            cc->postpass_head_bda == hs->postpass_head_bda &&
            cc->in_buffer == res->in_buffer &&
            cc->in_offset == res->in_offset &&
            cc->in_range == res->in_range &&
            cc->out_buffer == res->out_buffer &&
            cc->out_offset == res->out_offset &&
            cc->out_range == res->out_range) {
            pthread_mutex_unlock(&hs->lock);
            *out_cmd = cmd;
            return true;
        }
    }
    sl->cmd_gpu_unet_cache.valid = false;
    if (!(can_cache ? begin_reusable(dev, cmd) : begin_oneshot(dev, cmd))) {
        pthread_mutex_unlock(&hs->lock);
        return false;
    }
    if (dev->prof_enabled && dev->prof_qp != VK_NULL_HANDLE && dev->vt.CmdWriteTimestamp) {
        dev->vt.CmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                  dev->prof_qp, slot_idx * 6U + 2U);
    }

    uint32_t exec_w = fsr4_align_up_u32(hdr->width, 8U);
    uint32_t exec_h = fsr4_align_up_u32(strip_padded_h, 8U);
    uint32_t w1 = exec_w / 2U, h1 = exec_h / 2U;
    uint32_t w2 = w1 / 2U,     h2 = h1 / 2U;
    uint32_t w3 = w2 / 2U,     h3 = h2 / 2U;

    if (!(skip_pre_barrier && is_scratch)) {
        emit_pre_compute_barrier(dev, cmd, is_scratch);
    }

    /* 1..2. Entry + Scale 1 Encoder b0:
     *   - Scratch + prepass BDA: direct packed FP16 BDA read from b_prepass_s1 (0 FP8 decode!)
     *   - Scratch + cmat: fused scratch_unpack + e1_b0 (skips b_s1_a write/read + 1 barrier!)
     *   - Scratch + scalar: standalone fsr4_scratch_unpack -> e1_b0
     *   - Image mode: fused S2D + Stem -> e1_b0 */
    if (is_scratch && prepass_bda && strip_in_y == 0U && hs->use_cmat_bda && hs->b_prepass_s1.valid) {
        rec_s1_blk(dev, cmd, hs, hs->ds_e1_b0, hs->b_prepass_s1.bda, FSR4_GPU_SLICE_E1_B0, hs->b_s1_b.bda, w1, h1);
    } else if (is_scratch && hs->use_cmat) {
        if (!rec_s1_scratch_in(dev, cmd, hs, sl->ds_s1_scratch_in, &sl->ds_s1_scratch_in_cache,
                               hdr, res, strip_in_y / 2U, w1, h1)) {
            pthread_mutex_unlock(&hs->lock);
            return false;
        }
    } else if (is_scratch) {
        if (!rec_scratch_unpack(dev, cmd, hs, sl->ds_scratch_unpack_gpu, &sl->ds_scratch_unpack_gpu_cache,
                                prepass_bda, hdr, res, strip_in_y / 2U, w1, h1, 0U,
                                hs->b_s1_a.buffer, VK_NULL_HANDLE, 0U, 0U)) {
            pthread_mutex_unlock(&hs->lock);
            return false;
        }
        emit_compute_barrier(dev, cmd);
        rec_s1_blk(dev, cmd, hs, hs->ds_e1_b0, hs->b_s1_a.bda, FSR4_GPU_SLICE_E1_B0, hs->b_s1_b.bda, w1, h1);
    } else {
        VkPipeline stem_pipe = VK_NULL_HANDLE;
        VkPipelineLayout stem_pl = VK_NULL_HANDLE;
        VkDescriptorSet stem_ds = VK_NULL_HANDLE;
        update_stem_ds(dev, hs, sl, res, &stem_pipe, &stem_pl, &stem_ds);
        {
            fsr4_pc_stem_s2d_t pc = { hdr->width, hdr->height, strip_in_y, w1, h1, FSR4_ACT_NONE, { 0U, 0U } };
            fsr4_dispatch_dims_t d = fsr4_dispatch_fused_16x16(w1, h1, 1U);
            dev->vt.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, stem_pipe);
            dev->vt.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, stem_pl, 0U, 1U, &stem_ds, 0U, NULL);
            dev->vt.CmdPushConstants(cmd, stem_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0U, sizeof(pc), &pc);
            dev->vt.CmdDispatch(cmd, d.groups_x, d.groups_y, d.groups_z);
            emit_compute_barrier(dev, cmd);
        }
        rec_s1_blk(dev, cmd, hs, hs->ds_e1_b0, hs->b_s1_a.bda, FSR4_GPU_SLICE_E1_B0, hs->b_s1_b.bda, w1, h1);
    }

    /* 3..4. Scale 1 Encoder b1 + Down 1->2 */
    if (hs->use_cmat) {
        rec_s1_blk_down(dev, cmd, hs, hs->ds_e1_b1_down12, w1, h1, w2, h2);
    } else {
        rec_s1_blk(dev, cmd, hs, hs->ds_e1_b1, hs->b_s1_b.bda, FSR4_GPU_SLICE_E1_B1, hs->b_s1_skip_unet.bda, w1, h1);
        rec_down_packed(dev, cmd, hs, hs->ds_down12, w1, h1, w2, h2, 16U, 32U);
    }

    /* 5..7. Scale 2 Encoder b0, b1 + Down 2->3 */
    rec_s2_blk(dev, cmd, hs, hs->ds_e2_b0, hs->b_s2_a.bda, FSR4_GPU_SLICE_E2_B0, hs->b_s2_b.bda, w2, h2);
    if (hs->use_cmat) {
        rec_s2_blk_down(dev, cmd, hs, hs->ds_e2_b1_down23, w2, h2, w3, h3);
    } else {
        rec_s2_blk(dev, cmd, hs, hs->ds_e2_b1, hs->b_s2_b.bda, FSR4_GPU_SLICE_E2_B1, hs->b_s2_skip.bda, w2, h2);
        rec_down_packed(dev, cmd, hs, hs->ds_down23, w2, h2, w3, h3, 32U, 64U);
    }

    /* 8..11. Scale 3 Bottleneck b0, b1, b2 + Up 3->2 + Skip2 */
    rec_s3_blk(dev, cmd, hs, hs->ds_b3_b0, hs->b_s3_a.bda, FSR4_GPU_SLICE_B3_B0, hs->b_s3_b.bda, w3, h3);
    rec_s3_blk(dev, cmd, hs, hs->ds_b3_b1, hs->b_s3_b.bda, FSR4_GPU_SLICE_B3_B1, hs->b_s3_a.bda, w3, h3);
    if (hs->use_cmat) {
        rec_s3_blk_up(dev, cmd, hs, hs->ds_b3_b2_up32, w3, h3, w2, h2);
    } else {
        rec_s3_blk(dev, cmd, hs, hs->ds_b3_b2, hs->b_s3_a.bda, FSR4_GPU_SLICE_B3_B2, hs->b_s3_b.bda, w3, h3);
        rec_up_packed(dev, cmd, hs, hs->ds_up32, w3, h3, w2, h2, 64U, 32U);
    }

    /* 12..14. Scale 2 Decoder b0, b1 + Up 2->1 + Skip1 */
    rec_s2_blk(dev, cmd, hs, hs->ds_d2_b0, hs->b_s2_a.bda, FSR4_GPU_SLICE_D2_B0, hs->b_s2_b.bda, w2, h2);
    if (hs->use_cmat) {
        rec_s2_blk_up(dev, cmd, hs, hs->ds_d2_b1_up21, w2, h2, w1, h1);
    } else {
        rec_s2_blk(dev, cmd, hs, hs->ds_d2_b1, hs->b_s2_b.bda, FSR4_GPU_SLICE_D2_B1, hs->b_s2_a.bda, w2, h2);
        rec_up_packed(dev, cmd, hs, hs->ds_up21, w2, h2, w1, h1, 32U, 16U);
    }

    /* 15..16. Scale 1 Decoder b0 + Exit:
     *   - Scratch + cmat: fused d1_b0 + scratch_pack + border zeroing (skips b_s1_b + 1 barrier + dead halo rows!)
     *   - Scratch + scalar: d1_b0 -> standalone fsr4_scratch_pack
     *   - Image mode: d1_b0 -> Fused dec1_b1 + Head */
    if (is_scratch) {
        uint32_t s1_w = (hdr->width + 1U) / 2U;
        uint32_t s1_h = (hdr->height + 1U) / 2U;
        uint32_t write_y_end = s1_h;
        bool zero_bottom = true;
        if (out_y_limit > 0U && out_y_limit < hdr->height) {
            uint32_t lim_s1 = (out_y_limit + 1U) / 2U;
            if (lim_s1 < write_y_end) {
                write_y_end = lim_s1;
                zero_bottom = false;
            }
        }
        if (postpass_bda && hs->use_cmat) {
            /* cmat-8x8 v2 postpass bypass: d1_b0 -> b_s1_b -> fused dec1_b1 + Head -> b_postpass_head (32 B/px) */
            rec_s1_blk(dev, cmd, hs, hs->ds_d1_b0, hs->b_s1_a.bda, FSR4_GPU_SLICE_D1_B0, hs->b_s1_b.bda, w1, h1);
            if (!rec_s1_head_bda(dev, cmd, hs, sl->ds_s1_head_bda_gpu, &sl->ds_s1_head_bda_gpu_cache, 0U,
                                 hs->b_s1_b.buffer, hs->b_s1_b.bda, VK_NULL_HANDLE,
                                 w1, h1, 0U, 0U, 0U, 0U,
                                 s1_w, write_y_end, s1_w, s1_h, postpass_head_s1_stride(s1_w), 0U, 0U)) {
                pthread_mutex_unlock(&hs->lock);
                return false;
            }
            if (write_status) {
                emit_postpass_head_meta_update(dev, cmd, hs, slot_idx, s1_w, s1_h);
            }
        } else if (hs->use_cmat) {
            if (!rec_s1_scratch_out(dev, cmd, hs, sl->ds_s1_scratch_out, &sl->ds_s1_scratch_out_cache,
                                    hdr, res, w1, h1, write_y_end, zero_bottom)) {
                pthread_mutex_unlock(&hs->lock);
                return false;
            }
        } else {
            rec_s1_blk(dev, cmd, hs, hs->ds_d1_b0, hs->b_s1_a.bda, FSR4_GPU_SLICE_D1_B0, hs->b_s1_b.bda, w1, h1);
            if (!rec_scratch_pack(dev, cmd, hs, sl->ds_scratch_pack_gpu, &sl->ds_scratch_pack_gpu_cache,
                                  hdr, res, 0U, hs->b_s1_b.buffer, VK_NULL_HANDLE,
                                  w1, h1, 0U, 0U, write_y_end, true, zero_bottom, 0U, 0U)) {
                pthread_mutex_unlock(&hs->lock);
                return false;
            }
        }
    } else {
        rec_s1_blk(dev, cmd, hs, hs->ds_d1_b0, hs->b_s1_a.bda, FSR4_GPU_SLICE_D1_B0, hs->b_s1_b.bda, w1, h1);
        update_head_ds(dev, hs, sl, res);
        {
            fsr4_pc_s1_block_head_t pc = {
                hdr->width, hdr->height, w1, h1,
                0U, 0U,
                FSR4_ACT_RELU, 1U | (FSR4_ACT_NONE << 8U),
                out_y_limit, { 0U, 0U, 0U }
            };
            uint32_t disp_h1 = h1;
            if (out_y_limit > 0U && out_y_limit < hdr->height) {
                uint32_t lim_h1 = (out_y_limit + 1U) / 2U;
                if (lim_h1 < disp_h1) {
                    disp_h1 = lim_h1;
                }
            }
            fsr4_dispatch_dims_t d = hs->use_cmat
                                         ? fsr4_dispatch_cmat_16x8(w1, disp_h1)
                                         : fsr4_dispatch_fused_16x16(w1, disp_h1, 1U);
            dev->vt.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, hs->p_s1_head.pipe);
            dev->vt.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, hs->p_s1_head.pl,
                                          0U, 1U, &sl->ds_s1_head, 0U, NULL);
            dev->vt.CmdPushConstants(cmd, hs->p_s1_head.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0U, sizeof(pc), &pc);
            dev->vt.CmdDispatch(cmd, d.groups_x, d.groups_y, d.groups_z);
        }
    }

    if (write_status) {
        emit_status_ok(dev, cmd, hdr, res);
        emit_post_all_barrier(dev, cmd, is_scratch);
    } else if (postpass_bda && is_scratch) {
        /* Make top-strip BDA head writes explicitly visible before Stage 3 postpass */
        emit_compute_barrier(dev, cmd);
    }
    if (dev->prof_enabled && dev->prof_qp != VK_NULL_HANDLE && dev->vt.CmdWriteTimestamp) {
        dev->vt.CmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                  dev->prof_qp, slot_idx * 6U + 3U);
    }

    bool ok = (dev->vt.EndCommandBuffer(cmd) == VK_SUCCESS);
    if (!ok) {
        dev->hybrid_slot_head_meta_bda[slot_idx] = 0ULL;
    } else if (can_cache) {
        VkHybridGpuUnetCmdCache *cc = &sl->cmd_gpu_unet_cache;
        cc->valid = true;
        cc->state_generation = hs->state_generation;
        cc->qf = qf;
        cc->width = hdr->width;
        cc->height = hdr->height;
        cc->flags = hdr->flags;
        cc->reserved0 = hdr->reserved0;
        cc->reserved1 = hdr->reserved1;
        cc->strip_in_y = strip_in_y;
        cc->strip_padded_h = strip_padded_h;
        cc->out_y_limit = out_y_limit;
        cc->skip_pre_barrier = skip_pre_barrier;
        cc->prepass_bda = prepass_bda;
        cc->prepass_s1_bda = prepass_bda ? hs->prepass_s1_bda : 0ULL;
        cc->postpass_bda = postpass_bda;
        cc->postpass_head_bda = hs->postpass_head_bda;
        cc->in_buffer = res->in_buffer;
        cc->in_offset = res->in_offset;
        cc->in_range = res->in_range;
        cc->out_buffer = res->out_buffer;
        cc->out_offset = res->out_offset;
        cc->out_range = res->out_range;
    }
    pthread_mutex_unlock(&hs->lock);
    if (ok) {
        *out_cmd = cmd;
    }
    return ok;
}

/* -------------------------------------------------------------------------
 * 2. HYBRID_TILE Stage 1 (Pack bottom 20% ANE strip) & Stage 3 (Unpack/Stitch)
 * ------------------------------------------------------------------------- */

bool vk_hybrid_record_tile_pack_cmd(
    DeviceData *dev,
    uint32_t slot_idx,
    const VkAneBankState *bank,
    bool acquire_in_foreign,
    uint32_t qf,
    bool prepass_bda,
    const Fsr4AneSentinelHeader *hdr,
    const Fsr4AneGeometry *ane_geom,
    const fsr4_tile_plan_t *plan,
    const Fsr4AneBoundResources *res,
    VkCommandBuffer *out_cmd)
{
    VkHybridExecState *hs = &dev->hybrid;
    if (slot_idx >= HYBRID_FRAME_SLOTS || !bank || !hdr || !ane_geom || !plan || !res || !out_cmd) {
        return false;
    }

    pthread_mutex_lock(&hs->lock);
    if (!hs->pipelines_ready || !ensure_hybrid_cmd_pool_locked(dev, qf)) {
        pthread_mutex_unlock(&hs->lock);
        return false;
    }

    VkHybridFrameSlot *sl = &hs->slots[slot_idx];
    VkCommandBuffer cmd = sl->cmd_tile_pack;
    bool is_scratch = (hdr->flags & FSR4_ANE_FLAG_SCRATCH_POST_STEM) != 0U;
    bool can_cache = is_scratch && !dev->prof_enabled;
    if (can_cache && sl->cmd_tile_pack_cache.valid) {
        const VkHybridTilePackCmdCache *cc = &sl->cmd_tile_pack_cache;
        if (cc->state_generation == hs->state_generation &&
            cc->qf == qf &&
            cc->width == hdr->width &&
            cc->height == hdr->height &&
            cc->flags == hdr->flags &&
            cc->reserved0 == hdr->reserved0 &&
            cc->reserved1 == hdr->reserved1 &&
            cc->ane_in_y == plan->ane.in_y &&
            cc->ane_grid_w == ane_geom->grid_w &&
            cc->ane_grid_h == ane_geom->grid_h &&
            cc->acquire_in_foreign == acquire_in_foreign &&
            cc->prepass_bda == prepass_bda &&
            cc->prepass_s1_bda == (prepass_bda ? hs->prepass_s1_bda : 0ULL) &&
            cc->in_buffer == res->in_buffer &&
            cc->in_offset == res->in_offset &&
            cc->in_range == res->in_range &&
            cc->bank_in_buffer == bank->in_gpu.buffer) {
            pthread_mutex_unlock(&hs->lock);
            *out_cmd = cmd;
            return true;
        }
    }
    sl->cmd_tile_pack_cache.valid = false;
    if (!(can_cache ? begin_reusable(dev, cmd) : begin_oneshot(dev, cmd))) {
        pthread_mutex_unlock(&hs->lock);
        return false;
    }
    if (dev->prof_enabled && dev->prof_qp != VK_NULL_HANDLE &&
        dev->vt.CmdResetQueryPool && dev->vt.CmdWriteTimestamp) {
        dev->vt.CmdResetQueryPool(cmd, dev->prof_qp, slot_idx * 6U, 6U);
        dev->vt.CmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                  dev->prof_qp, slot_idx * 6U + 0U);
    }

    emit_pre_compute_barrier(dev, cmd, is_scratch);
    if (acquire_in_foreign) {
        emit_foreign_acquire_buf(dev, cmd, bank->in_gpu.buffer, qf);
    }

    if (is_scratch) {
        uint32_t row_f16 = plan->ane.scale1.row_stride_f16;
        uint32_t plane_f16 = 0U;
        resolve_hwx_f16_strides(&dev->ane.prog, dev->ane.prog.in_surface_index,
                                ane_geom->grid_w, ane_geom->grid_h,
                                plan->ane.scale1.row_stride_f16, &row_f16, &plane_f16);
        if (!rec_scratch_unpack(dev, cmd, hs, sl->ds_scratch_unpack_ane, &sl->ds_scratch_unpack_ane_cache,
                                prepass_bda, hdr, res, plan->ane.in_y / 2U, ane_geom->grid_w, ane_geom->grid_h, 1U,
                                VK_NULL_HANDLE, bank->in_gpu.buffer, row_f16, plane_f16)) {
            pthread_mutex_unlock(&hs->lock);
            return false;
        }
    } else {
        bool use_storage = res->in_is_storage_image;
        VkDescriptorType img_type =
            use_storage ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        VkDescriptorSet ds = use_storage ? sl->ds_tile_pack_storage : sl->ds_tile_pack_sampled;
        VkPipeline pipe = use_storage ? hs->p_tile_pack_storage.pipe : hs->p_tile_pack_sampled.pipe;
        VkPipelineLayout pl = use_storage ? hs->p_tile_pack_storage.pl : hs->p_tile_pack_sampled.pl;

        VkImageLayout lay0 = (res->in_layouts[0] != VK_IMAGE_LAYOUT_UNDEFINED)
                                 ? res->in_layouts[0]
                                 : VK_IMAGE_LAYOUT_GENERAL;
        VkImageLayout lay1 = (res->in_views[1] != VK_NULL_HANDLE &&
                              res->in_layouts[1] != VK_IMAGE_LAYOUT_UNDEFINED)
                                 ? res->in_layouts[1]
                                 : lay0;
        if (use_storage) {
            lay0 = VK_IMAGE_LAYOUT_GENERAL;
            lay1 = VK_IMAGE_LAYOUT_GENERAL;
        }

        VkDescriptorImageInfo di0 = { VK_NULL_HANDLE, res->in_views[0], lay0 };
        VkDescriptorImageInfo di1 = {
            VK_NULL_HANDLE,
            (res->in_views[1] != VK_NULL_HANDLE) ? res->in_views[1] : res->in_views[0],
            lay1
        };
        VkDescriptorBufferInfo bi_ane = { bank->in_gpu.buffer, 0U, VK_WHOLE_SIZE };

        VkWriteDescriptorSet w[3];
        memset(w, 0, sizeof(w));
        w[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[0].dstSet = ds; w[0].dstBinding = 0U; w[0].descriptorCount = 1U;
        w[0].descriptorType = img_type; w[0].pImageInfo = &di0;

        w[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[1].dstSet = ds; w[1].dstBinding = 1U; w[1].descriptorCount = 1U;
        w[1].descriptorType = img_type; w[1].pImageInfo = &di1;

        w[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[2].dstSet = ds; w[2].dstBinding = 2U; w[2].descriptorCount = 1U;
        w[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w[2].pBufferInfo = &bi_ane;
        dev->vt.UpdateDescriptorSets(dev->device, 3U, w, 0U, NULL);

        uint32_t row_f16 = plan->ane.s2d_in.row_stride_f16;
        uint32_t plane_f16 = 0U;
        resolve_hwx_f16_strides(&dev->ane.prog, dev->ane.prog.in_surface_index,
                                ane_geom->grid_w, ane_geom->grid_h,
                                plan->ane.s2d_in.row_stride_f16, &row_f16, &plane_f16);

        fsr4_pc_tile_pack_s2d_t pc = {
            plan->out_w,
            plan->out_h,
            plan->ane.in_y,
            plan->ane.padded_h,
            ane_geom->grid_w,
            ane_geom->grid_h,
            row_f16,
            use_storage ? 0U : plane_f16
        };
        fsr4_dispatch_dims_t d = fsr4_dispatch_tile_pack(ane_geom->grid_w, ane_geom->grid_h);

        dev->vt.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        dev->vt.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0U, 1U, &ds, 0U, NULL);
        dev->vt.CmdPushConstants(cmd, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0U, sizeof(pc), &pc);
        dev->vt.CmdDispatch(cmd, d.groups_x, d.groups_y, d.groups_z);
    }

    emit_foreign_release_buf(dev, cmd, bank->in_gpu.buffer, qf);
    if (dev->prof_enabled && dev->prof_qp != VK_NULL_HANDLE && dev->vt.CmdWriteTimestamp) {
        dev->vt.CmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                  dev->prof_qp, slot_idx * 6U + 1U);
    }

    bool ok = (dev->vt.EndCommandBuffer(cmd) == VK_SUCCESS);
    if (ok && can_cache) {
        VkHybridTilePackCmdCache *cc = &sl->cmd_tile_pack_cache;
        cc->valid = true;
        cc->state_generation = hs->state_generation;
        cc->qf = qf;
        cc->width = hdr->width;
        cc->height = hdr->height;
        cc->flags = hdr->flags;
        cc->reserved0 = hdr->reserved0;
        cc->reserved1 = hdr->reserved1;
        cc->ane_in_y = plan->ane.in_y;
        cc->ane_grid_w = ane_geom->grid_w;
        cc->ane_grid_h = ane_geom->grid_h;
        cc->acquire_in_foreign = acquire_in_foreign;
        cc->prepass_bda = prepass_bda;
        cc->prepass_s1_bda = prepass_bda ? hs->prepass_s1_bda : 0ULL;
        cc->in_buffer = res->in_buffer;
        cc->in_offset = res->in_offset;
        cc->in_range = res->in_range;
        cc->bank_in_buffer = bank->in_gpu.buffer;
    }
    pthread_mutex_unlock(&hs->lock);
    if (ok) {
        *out_cmd = cmd;
    }
    return ok;
}

bool vk_hybrid_record_tile_unpack_cmd(
    DeviceData *dev,
    uint32_t slot_idx,
    const VkAneBankState *bank,
    uint32_t qf,
    bool postpass_bda,
    const Fsr4AneSentinelHeader *hdr,
    const Fsr4AneGeometry *ane_geom,
    const fsr4_tile_plan_t *plan,
    const Fsr4AneBoundResources *res,
    VkCommandBuffer *out_cmd)
{
    VkHybridExecState *hs = &dev->hybrid;
    if (slot_idx >= HYBRID_FRAME_SLOTS || !bank || !hdr || !ane_geom || !plan || !res || !out_cmd) {
        return false;
    }

    pthread_mutex_lock(&hs->lock);
    if (!hs->pipelines_ready || !hs->scratch_ready || !ensure_hybrid_cmd_pool_locked(dev, qf)) {
        pthread_mutex_unlock(&hs->lock);
        return false;
    }

    VkHybridFrameSlot *sl = &hs->slots[slot_idx];
    VkCommandBuffer cmd = sl->cmd_tile_unpack;
    dev->hybrid_slot_head_meta_bda[slot_idx] = 0ULL;
    if (!begin_oneshot(dev, cmd)) {
        pthread_mutex_unlock(&hs->lock);
        return false;
    }
    if (dev->prof_enabled && dev->prof_qp != VK_NULL_HANDLE && dev->vt.CmdWriteTimestamp) {
        dev->vt.CmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                  dev->prof_qp, slot_idx * 6U + 4U);
    }

    emit_foreign_acquire_buf(dev, cmd, bank->out_gpu.buffer, qf);

    bool is_scratch = (hdr->flags & FSR4_ANE_FLAG_SCRATCH_POST_STEM) != 0U;
    if (is_scratch) {
        uint32_t out_row_f16 = plan->ane.scale1.row_stride_f16;
        uint32_t out_plane_f16 = 0U;
        resolve_hwx_f16_strides(&dev->ane.prog, dev->ane.prog.out_surface_index,
                                ane_geom->grid_w, ane_geom->grid_h,
                                plan->ane.scale1.row_stride_f16, &out_row_f16, &out_plane_f16);
        uint32_t s1_w = (hdr->width + 1U) / 2U;
        uint32_t split_s1 = plan->split_y / 2U;
        uint32_t s1_h = (plan->out_h + 1U) / 2U;
        uint32_t crop_top_s1 = plan->ane.halo_top_px / 2U;
        if (postpass_bda && hs->use_cmat) {
            if (hs->use_cmat_bda && ane_geom->ane_out_channels == 32U &&
                hs->p_ane_head_pack.pipe != VK_NULL_HANDLE) {
                uint32_t plane_f16 = out_plane_f16 ? out_plane_f16 : (ane_geom->grid_h * out_row_f16);
                if (!rec_ane_head_pack(dev, cmd, hs, sl->ds_s1_head_bda_ane, &sl->ds_s1_head_bda_ane_cache,
                                       bank->out_gpu.buffer,
                                       0U, crop_top_s1,
                                       0U, split_s1,
                                       s1_w, s1_h - split_s1,
                                       postpass_head_s1_stride(s1_w),
                                       out_row_f16, plane_f16)) {
                    pthread_mutex_unlock(&hs->lock);
                    return false;
                }
            } else if (!rec_s1_head_bda(dev, cmd, hs, sl->ds_s1_head_bda_ane, &sl->ds_s1_head_bda_ane_cache, 1U,
                                 VK_NULL_HANDLE, 0ULL, bank->out_gpu.buffer,
                                 ane_geom->grid_w, ane_geom->grid_h,
                                 0U, crop_top_s1,
                                 0U, split_s1,
                                 s1_w, s1_h - split_s1,
                                 s1_w, s1_h, postpass_head_s1_stride(s1_w),
                                 out_row_f16, out_plane_f16)) {
                pthread_mutex_unlock(&hs->lock);
                return false;
            }
            emit_postpass_head_meta_update(dev, cmd, hs, slot_idx, s1_w, s1_h);
        } else if (!rec_scratch_pack(dev, cmd, hs, sl->ds_scratch_pack_ane, &sl->ds_scratch_pack_ane_cache,
                                     hdr, res, 1U, VK_NULL_HANDLE, bank->out_gpu.buffer,
                                     ane_geom->grid_w, ane_geom->grid_h,
                                     crop_top_s1, split_s1, s1_h, false, true,
                                     out_row_f16, out_plane_f16)) {
            pthread_mutex_unlock(&hs->lock);
            return false;
        }
    } else {
        VkImageLayout lay0 = (res->out_layouts[0] != VK_IMAGE_LAYOUT_UNDEFINED)
                                 ? res->out_layouts[0]
                                 : VK_IMAGE_LAYOUT_GENERAL;
        VkImageLayout lay1 = (res->out_views[1] != VK_NULL_HANDLE &&
                              res->out_layouts[1] != VK_IMAGE_LAYOUT_UNDEFINED)
                                 ? res->out_layouts[1]
                                 : lay0;

        VkDescriptorBufferInfo bi_gpu = { hs->b_dummy.buffer, 0U, VK_WHOLE_SIZE };
        VkDescriptorBufferInfo bi_ane = { bank->out_gpu.buffer, 0U, VK_WHOLE_SIZE };
        VkDescriptorImageInfo di0 = { VK_NULL_HANDLE, res->out_views[0], lay0 };
        VkDescriptorImageInfo di1 = {
            VK_NULL_HANDLE,
            (res->out_views[1] != VK_NULL_HANDLE) ? res->out_views[1] : res->out_views[0],
            lay1
        };

        VkWriteDescriptorSet w[4];
        memset(w, 0, sizeof(w));
        w[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[0].dstSet = sl->ds_tile_stitch; w[0].dstBinding = 0U; w[0].descriptorCount = 1U;
        w[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w[0].pBufferInfo = &bi_gpu;

        w[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[1].dstSet = sl->ds_tile_stitch; w[1].dstBinding = 1U; w[1].descriptorCount = 1U;
        w[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w[1].pBufferInfo = &bi_ane;

        w[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[2].dstSet = sl->ds_tile_stitch; w[2].dstBinding = 2U; w[2].descriptorCount = 1U;
        w[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE; w[2].pImageInfo = &di0;

        w[3].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[3].dstSet = sl->ds_tile_stitch; w[3].dstBinding = 3U; w[3].descriptorCount = 1U;
        w[3].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE; w[3].pImageInfo = &di1;
        dev->vt.UpdateDescriptorSets(dev->device, 4U, w, 0U, NULL);

        fsr4_pc_tile_stitch_t spc;
        if (!fsr4_tile_stitch_fill_pc(plan, FSR4_STITCH_ANE_ONLY_D2S_32CH, &spc)) {
            pthread_mutex_unlock(&hs->lock);
            return false;
        }

        uint32_t out_row_f16 = spc.ane_row_stride_f16;
        resolve_hwx_f16_strides(&dev->ane.prog, dev->ane.prog.out_surface_index,
                                ane_geom->grid_w, ane_geom->grid_h,
                                spc.ane_row_stride_f16, &out_row_f16, NULL);
        spc.ane_row_stride_f16 = out_row_f16;

        fsr4_dispatch_dims_t sd = fsr4_dispatch_tile_stitch_ane(spc.out_w, spc.out_h, spc.split_y);
        dev->vt.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, hs->p_stitch.pipe);
        dev->vt.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, hs->p_stitch.pl,
                                      0U, 1U, &sl->ds_tile_stitch, 0U, NULL);
        dev->vt.CmdPushConstants(cmd, hs->p_stitch.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0U, sizeof(spc), &spc);
        dev->vt.CmdDispatch(cmd, sd.groups_x, sd.groups_y, sd.groups_z);
    }

    emit_foreign_release_buf(dev, cmd, bank->out_gpu.buffer, qf);
    emit_status_ok(dev, cmd, hdr, res);
    emit_post_all_barrier(dev, cmd, is_scratch);
    if (dev->prof_enabled && dev->prof_qp != VK_NULL_HANDLE && dev->vt.CmdWriteTimestamp) {
        dev->vt.CmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                  dev->prof_qp, slot_idx * 6U + 5U);
    }

    bool ok = (dev->vt.EndCommandBuffer(cmd) == VK_SUCCESS);
    if (!ok) {
        dev->hybrid_slot_head_meta_bda[slot_idx] = 0ULL;
    }
    pthread_mutex_unlock(&hs->lock);
    if (ok) {
        *out_cmd = cmd;
    }
    return ok;
}

bool vk_hybrid_record_tile_pack_wsplit_cmd(
    DeviceData *dev,
    uint32_t slot_idx,
    const VkAneBankState *bank_left,
    bool acquire_left_foreign,
    const VkAneBankState *bank_right,
    bool acquire_right_foreign,
    uint32_t qf,
    bool prepass_bda,
    const Fsr4AneSentinelHeader *hdr,
    const VkHybridRoutePlan *route,
    const Fsr4AneBoundResources *res,
    VkCommandBuffer *out_cmd)
{
    VkHybridExecState *hs = &dev->hybrid;
    if (slot_idx >= HYBRID_FRAME_SLOTS || !bank_left || !bank_right || !hdr ||
        !route || !route->wsplit || !res || !out_cmd) {
        return false;
    }

    pthread_mutex_lock(&hs->lock);
    if (!hs->pipelines_ready || !ensure_hybrid_cmd_pool_locked(dev, qf)) {
        pthread_mutex_unlock(&hs->lock);
        return false;
    }

    VkHybridFrameSlot *sl = &hs->slots[slot_idx];
    VkCommandBuffer cmd = sl->cmd_tile_pack;
    sl->cmd_tile_pack_cache.valid = false;
    if (!begin_oneshot(dev, cmd)) {
        pthread_mutex_unlock(&hs->lock);
        return false;
    }

    emit_pre_compute_barrier(dev, cmd, true);
    emit_foreign_acquire_buf_pair(
        dev, cmd,
        acquire_left_foreign ? bank_left->in_gpu.buffer : VK_NULL_HANDLE,
        acquire_right_foreign ? bank_right->in_gpu.buffer : VK_NULL_HANDLE,
        qf);

    const Fsr4AneGeometry *ane_geom = &route->ane_geom;
    const fsr4_tile_plan_t *plan = &route->tile_plan;
    uint32_t row_f16 = ane_geom->row_stride_bytes / 2U;
    uint32_t plane_f16 = 0U;
    resolve_hwx_f16_strides(&dev->ane.prog, dev->ane.prog.in_surface_index,
                            ane_geom->grid_w, ane_geom->grid_h,
                            row_f16, &row_f16, &plane_f16);

    uint32_t strip_y0 = plan->ane.in_y / 2U;
    /* Left half: x in [0, half_w) -> bank_left */
    bool ok = rec_scratch_unpack_x(
        dev, cmd, hs, sl->ds_scratch_unpack_ane, &sl->ds_scratch_unpack_ane_cache,
        prepass_bda, hdr, res, 0U, strip_y0, route->wsplit_half_w, ane_geom->grid_h, 1U,
        VK_NULL_HANDLE, bank_left->in_gpu.buffer, row_f16, plane_f16);
    /* Right half: x in [right_in_x0, right_in_x0 + half_w) -> bank_right */
    if (ok) {
        ok = rec_scratch_unpack_x(
            dev, cmd, hs, sl->ds_scratch_unpack_ane_r, &sl->ds_scratch_unpack_ane_r_cache,
            prepass_bda, hdr, res, route->wsplit_right_in_x0, strip_y0, route->wsplit_half_w, ane_geom->grid_h, 1U,
            VK_NULL_HANDLE, bank_right->in_gpu.buffer, row_f16, plane_f16);
    }
    if (!ok) {
        pthread_mutex_unlock(&hs->lock);
        return false;
    }

    emit_foreign_release_buf_pair(dev, cmd, bank_left->in_gpu.buffer, bank_right->in_gpu.buffer, qf);

    ok = (dev->vt.EndCommandBuffer(cmd) == VK_SUCCESS);
    pthread_mutex_unlock(&hs->lock);
    if (ok) {
        *out_cmd = cmd;
    }
    return ok;
}

bool vk_hybrid_record_tile_unpack_wsplit_cmd(
    DeviceData *dev,
    uint32_t slot_idx,
    const VkAneBankState *bank_left,
    const VkAneBankState *bank_right,
    uint32_t qf,
    bool postpass_bda,
    const Fsr4AneSentinelHeader *hdr,
    const VkHybridRoutePlan *route,
    const Fsr4AneBoundResources *res,
    VkCommandBuffer *out_cmd)
{
    VkHybridExecState *hs = &dev->hybrid;
    if (slot_idx >= HYBRID_FRAME_SLOTS || !bank_left || !bank_right || !hdr ||
        !route || !route->wsplit || !res || !out_cmd) {
        return false;
    }

    Fsr4AneScratchLayout slay;
    if (!fsr4_ane_decode_scratch_layout(hdr, &slay)) {
        return false;
    }

    pthread_mutex_lock(&hs->lock);
    if (!hs->pipelines_ready || !hs->scratch_ready || !ensure_hybrid_cmd_pool_locked(dev, qf)) {
        pthread_mutex_unlock(&hs->lock);
        return false;
    }

    VkHybridFrameSlot *sl = &hs->slots[slot_idx];
    VkCommandBuffer cmd = sl->cmd_tile_unpack;
    dev->hybrid_slot_head_meta_bda[slot_idx] = 0ULL;
    if (!begin_oneshot(dev, cmd)) {
        pthread_mutex_unlock(&hs->lock);
        return false;
    }

    emit_foreign_acquire_buf_pair(dev, cmd, bank_left->out_gpu.buffer, bank_right->out_gpu.buffer, qf);

    const Fsr4AneGeometry *ane_geom = &route->ane_geom;
    const fsr4_tile_plan_t *plan = &route->tile_plan;
    uint32_t out_row_f16 = ane_geom->row_stride_bytes / 2U;
    uint32_t out_plane_f16 = 0U;
    resolve_hwx_f16_strides(&dev->ane.prog, dev->ane.prog.out_surface_index,
                            ane_geom->grid_w, ane_geom->grid_h,
                            out_row_f16, &out_row_f16, &out_plane_f16);

    uint32_t split_s1 = plan->split_y / 2U;
    uint32_t s1_h = (plan->out_h + 1U) / 2U;
    uint32_t crop_top_s1 = plan->ane.halo_top_px / 2U;
    uint32_t mid_bx = slay.pad_x + route->wsplit_mid_x;

    /* Left + Right ANE bottom-strip unpack */
    bool ok = false;
    if (postpass_bda && hs->use_cmat) {
        uint32_t head_stride = postpass_head_s1_stride(slay.s1_w);
        ok = rec_s1_head_bda(
            dev, cmd, hs, sl->ds_s1_head_bda_ane, &sl->ds_s1_head_bda_ane_cache, 1U,
            VK_NULL_HANDLE, 0ULL, bank_left->out_gpu.buffer,
            route->wsplit_half_w, ane_geom->grid_h,
            0U, crop_top_s1,
            0U, split_s1,
            route->wsplit_mid_x, s1_h - split_s1,
            slay.s1_w, s1_h, head_stride,
            out_row_f16, out_plane_f16);
        if (ok) {
            ok = rec_s1_head_bda(
                dev, cmd, hs, sl->ds_s1_head_bda_ane_r, &sl->ds_s1_head_bda_ane_r_cache, 1U,
                VK_NULL_HANDLE, 0ULL, bank_right->out_gpu.buffer,
                route->wsplit_half_w, ane_geom->grid_h,
                route->wsplit_right_src_x, crop_top_s1,
                route->wsplit_mid_x, split_s1,
                slay.s1_w - route->wsplit_mid_x, s1_h - split_s1,
                slay.s1_w, s1_h, head_stride,
                out_row_f16, out_plane_f16);
        }
        if (ok) {
            emit_postpass_head_meta_update(dev, cmd, hs, slot_idx, slay.s1_w, s1_h);
        }
    } else {
        /* Left half: writes bx in [0, pad_x + mid_x), src_x [0, mid_x) -> dst_x [0, mid_x) + left/bottom borders */
        ok = rec_scratch_pack_x(
            dev, cmd, hs, sl->ds_scratch_pack_ane, &sl->ds_scratch_pack_ane_cache,
            hdr, res, 1U, VK_NULL_HANDLE, bank_left->out_gpu.buffer,
            route->wsplit_half_w, ane_geom->grid_h,
            0U, crop_top_s1,
            0U, route->wsplit_mid_x,
            0U, mid_bx,
            split_s1, s1_h, false, true,
            out_row_f16, out_plane_f16);
        /* Right half: writes bx in [pad_x + mid_x, full_bx_end), src_x [right_src_x, half_w) -> dst_x [mid_x, s1_w) + right/bottom borders */
        if (ok) {
            ok = rec_scratch_pack_x(
                dev, cmd, hs, sl->ds_scratch_pack_ane_r, &sl->ds_scratch_pack_ane_r_cache,
                hdr, res, 1U, VK_NULL_HANDLE, bank_right->out_gpu.buffer,
                route->wsplit_half_w, ane_geom->grid_h,
                route->wsplit_right_src_x, crop_top_s1,
                route->wsplit_mid_x, slay.s1_w,
                mid_bx, 0U,
                split_s1, s1_h, false, true,
                out_row_f16, out_plane_f16);
        }
    }
    if (!ok) {
        pthread_mutex_unlock(&hs->lock);
        return false;
    }

    emit_foreign_release_buf_pair(dev, cmd, bank_left->out_gpu.buffer, bank_right->out_gpu.buffer, qf);
    emit_status_ok(dev, cmd, hdr, res);
    emit_post_all_barrier(dev, cmd, true);

    ok = (dev->vt.EndCommandBuffer(cmd) == VK_SUCCESS);
    if (!ok) {
        dev->hybrid_slot_head_meta_bda[slot_idx] = 0ULL;
    }
    pthread_mutex_unlock(&hs->lock);
    if (ok) {
        *out_cmd = cmd;
    }
    return ok;
}

/* -------------------------------------------------------------------------
 * 3. HYBRID_SCALE1 Stage 1 (GPU S1 Enc -> ANE) & Stage 3 (ANE -> GPU S1 Dec)
 * ------------------------------------------------------------------------- */

bool vk_hybrid_record_scale1_enc_cmd(
    DeviceData *dev,
    uint32_t slot_idx,
    uint32_t bank_idx,
    const VkAneBankState *bank,
    bool acquire_in_foreign,
    uint32_t qf,
    bool prepass_bda,
    const Fsr4AneSentinelHeader *hdr,
    const Fsr4AneGeometry *ane_geom,
    const Fsr4AneBoundResources *res,
    VkCommandBuffer *out_cmd)
{
    VkHybridExecState *hs = &dev->hybrid;
    if (slot_idx >= HYBRID_FRAME_SLOTS || bank_idx >= HYBRID_MAX_BANKS ||
        !bank || !hdr || !ane_geom || !res || !out_cmd) {
        return false;
    }

    pthread_mutex_lock(&hs->lock);
    if (!hs->pipelines_ready || !hs->weights_loaded || !hs->scratch_ready ||
        !ensure_hybrid_cmd_pool_locked(dev, qf)) {
        pthread_mutex_unlock(&hs->lock);
        return false;
    }

    VkHybridFrameSlot *sl = &hs->slots[slot_idx];
    VkCommandBuffer cmd = sl->cmd_s1_enc;
    if (!begin_oneshot(dev, cmd)) {
        pthread_mutex_unlock(&hs->lock);
        return false;
    }

    uint32_t s1_w = (hdr->width + 1U) / 2U, s1_h = (hdr->height + 1U) / 2U;
    uint32_t s2_w = hdr->width / 4U, s2_h = hdr->height / 4U;

    bool is_scratch = (hdr->flags & FSR4_ANE_FLAG_SCRATCH_POST_STEM) != 0U;
    emit_pre_compute_barrier(dev, cmd, is_scratch);
    if (acquire_in_foreign) {
        emit_foreign_acquire_buf(dev, cmd, bank->in_gpu.buffer, qf);
    }

    /* Update per-slot descriptors for bank-specific skip buffer and ANE input dma-buf */
    if (!hs->use_cmat_bda) {
        VkDescriptorBufferInfo bi_e1[3] = {
            { hs->b_s1_b.buffer, 0U, VK_WHOLE_SIZE },
            { hs->b_weights.buffer, hs->slices[FSR4_GPU_SLICE_E1_B1].off, hs->slices[FSR4_GPU_SLICE_E1_B1].bytes },
            { hs->b_s1_skip_bank[bank_idx].buffer, 0U, VK_WHOLE_SIZE },
        };
        write_ds_ssbos(dev, sl->ds_s1_enc_b1, bi_e1, 3U);
    }

    VkDescriptorBufferInfo bi_dn[3] = {
        { hs->b_s1_skip_bank[bank_idx].buffer, 0U, VK_WHOLE_SIZE },
        { hs->b_weights.buffer, hs->slices[FSR4_GPU_SLICE_DOWN12].off, hs->slices[FSR4_GPU_SLICE_DOWN12].bytes },
        { bank->in_gpu.buffer, 0U, VK_WHOLE_SIZE },
    };
    write_ds_ssbos(dev, sl->ds_s1_down_ane, bi_dn, 3U);

    /* 1..2. Entry + S1 Enc b0 */
    if (is_scratch && prepass_bda && hs->use_cmat_bda && hs->b_prepass_s1.valid) {
        rec_s1_blk(dev, cmd, hs, hs->ds_e1_b0, hs->b_prepass_s1.bda, FSR4_GPU_SLICE_E1_B0, hs->b_s1_b.bda, s1_w, s1_h);
    } else if (is_scratch && hs->use_cmat) {
        if (!rec_s1_scratch_in(dev, cmd, hs, sl->ds_s1_scratch_in, &sl->ds_s1_scratch_in_cache,
                               hdr, res, 0U, s1_w, s1_h)) {
            pthread_mutex_unlock(&hs->lock);
            return false;
        }
    } else if (is_scratch) {
        if (!rec_scratch_unpack(dev, cmd, hs, sl->ds_scratch_unpack_gpu, &sl->ds_scratch_unpack_gpu_cache,
                                prepass_bda, hdr, res, 0U, s1_w, s1_h, 0U,
                                hs->b_s1_a.buffer, VK_NULL_HANDLE, 0U, 0U)) {
            pthread_mutex_unlock(&hs->lock);
            return false;
        }
        emit_compute_barrier(dev, cmd);
        rec_s1_blk(dev, cmd, hs, hs->ds_e1_b0, hs->b_s1_a.bda, FSR4_GPU_SLICE_E1_B0, hs->b_s1_b.bda, s1_w, s1_h);
    } else {
        VkPipeline stem_pipe = VK_NULL_HANDLE;
        VkPipelineLayout stem_pl = VK_NULL_HANDLE;
        VkDescriptorSet stem_ds = VK_NULL_HANDLE;
        update_stem_ds(dev, hs, sl, res, &stem_pipe, &stem_pl, &stem_ds);
        {
            fsr4_pc_stem_s2d_t pc = { hdr->width, hdr->height, 0U, s1_w, s1_h, FSR4_ACT_NONE, { 0U, 0U } };
            fsr4_dispatch_dims_t d = fsr4_dispatch_fused_16x16(s1_w, s1_h, 1U);
            dev->vt.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, stem_pipe);
            dev->vt.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, stem_pl, 0U, 1U, &stem_ds, 0U, NULL);
            dev->vt.CmdPushConstants(cmd, stem_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0U, sizeof(pc), &pc);
            dev->vt.CmdDispatch(cmd, d.groups_x, d.groups_y, d.groups_z);
            emit_compute_barrier(dev, cmd);
        }
        rec_s1_blk(dev, cmd, hs, hs->ds_e1_b0, hs->b_s1_a.bda, FSR4_GPU_SLICE_E1_B0, hs->b_s1_b.bda, s1_w, s1_h);
    }

    /* 3. S1 Enc b1 (writing bank-specific skip1) */
    rec_s1_blk(dev, cmd, hs, sl->ds_s1_enc_b1, hs->b_s1_b.bda, FSR4_GPU_SLICE_E1_B1, hs->b_s1_skip_bank[bank_idx].bda, s1_w, s1_h);

    /* 4. Down 1->2 writing directly to 64B-aligned planar ANE dma-buf */
    fsr4_surface_layout_t l_s2;
    fsr4_surface_layout_compute(32U, s2_h, s2_w, &l_s2);
    uint32_t in_row_f16 = l_s2.row_stride_f16;
    resolve_hwx_f16_strides(&dev->ane.prog, dev->ane.prog.in_surface_index,
                            s2_w, s2_h, l_s2.row_stride_f16, &in_row_f16, NULL);

    {
        fsr4_pc_down2x2_ane_t pc = { s1_w, s1_h, s2_w, s2_h, 16U, 32U, in_row_f16, FSR4_ACT_NONE };
        fsr4_dispatch_dims_t d = hs->use_cmat
                                     ? fsr4_dispatch_down2x2_packed_cmat(s2_w, s2_h, 32U)
                                     : fsr4_dispatch_down2x2_packed(s2_w, s2_h, 32U);
        dev->vt.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, hs->p_down_ane.pipe);
        dev->vt.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, hs->p_down_ane.pl,
                                      0U, 1U, &sl->ds_s1_down_ane, 0U, NULL);
        dev->vt.CmdPushConstants(cmd, hs->p_down_ane.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0U, sizeof(pc), &pc);
        dev->vt.CmdDispatch(cmd, d.groups_x, d.groups_y, d.groups_z);
    }

    emit_foreign_release_buf(dev, cmd, bank->in_gpu.buffer, qf);

    bool ok = (dev->vt.EndCommandBuffer(cmd) == VK_SUCCESS);
    pthread_mutex_unlock(&hs->lock);
    if (ok) {
        *out_cmd = cmd;
    }
    return ok;
}

bool vk_hybrid_record_scale1_dec_cmd(
    DeviceData *dev,
    uint32_t slot_idx,
    uint32_t bank_idx,
    const VkAneBankState *bank,
    uint32_t qf,
    bool postpass_bda,
    const Fsr4AneSentinelHeader *hdr,
    const Fsr4AneGeometry *ane_geom,
    const Fsr4AneBoundResources *res,
    VkCommandBuffer *out_cmd)
{
    VkHybridExecState *hs = &dev->hybrid;
    if (slot_idx >= HYBRID_FRAME_SLOTS || bank_idx >= HYBRID_MAX_BANKS ||
        !bank || !hdr || !ane_geom || !res || !out_cmd) {
        return false;
    }

    pthread_mutex_lock(&hs->lock);
    if (!hs->pipelines_ready || !hs->weights_loaded || !hs->scratch_ready ||
        !ensure_hybrid_cmd_pool_locked(dev, qf)) {
        pthread_mutex_unlock(&hs->lock);
        return false;
    }

    VkHybridFrameSlot *sl = &hs->slots[slot_idx];
    VkCommandBuffer cmd = sl->cmd_s1_dec;
    dev->hybrid_slot_head_meta_bda[slot_idx] = 0ULL;
    if (!begin_oneshot(dev, cmd)) {
        pthread_mutex_unlock(&hs->lock);
        return false;
    }

    uint32_t s1_w = (hdr->width + 1U) / 2U, s1_h = (hdr->height + 1U) / 2U;
    uint32_t s2_w = hdr->width / 4U, s2_h = hdr->height / 4U;

    /* Determine ANE Scale 2+3 output format (half-res P=2 16ch vs quarter-res 32ch vs quarter-res 16ch) */
    fsr4_surface_layout_t l_half16, l_qtr32, l_qtr16;
    fsr4_surface_layout_compute(16U, s1_h, s1_w, &l_half16);
    fsr4_surface_layout_compute(32U, s2_h, s2_w, &l_qtr32);
    fsr4_surface_layout_compute(16U, s2_h, s2_w, &l_qtr16);

    uint32_t ane_in_mode = FSR4_SCALE1_ANE_IN_QUARTER_RES;
    uint32_t ane_out_w = s2_w, ane_out_h = s2_h, ane_out_c = 32U;
    uint32_t ane_out_stride = l_qtr32.row_stride_f16;

    int out_idx = dev->ane.prog.out_surface_index;
    const AneSurfaceDesc *osd = (out_idx >= 0 && (uint32_t)out_idx < dev->ane.prog.surface_count)
                                    ? &dev->ane.prog.surfaces[out_idx]
                                    : NULL;
    if (osd && osd->layout.valid) {
        ane_out_w = osd->layout.width;
        ane_out_h = osd->layout.height;
        ane_out_c = osd->layout.channels;
        ane_out_stride = (uint32_t)(osd->layout.row_stride_bytes / 2ULL);
        ane_in_mode = (ane_out_w == s1_w && ane_out_h == s1_h)
                          ? FSR4_SCALE1_ANE_IN_HALF_RES_P2
                          : FSR4_SCALE1_ANE_IN_QUARTER_RES;
    } else if (dev->ane.prog.out_surface_size >= l_half16.total_bytes) {
        ane_in_mode = FSR4_SCALE1_ANE_IN_HALF_RES_P2;
        ane_out_w = s1_w; ane_out_h = s1_h; ane_out_c = 16U;
        ane_out_stride = l_half16.row_stride_f16;
    } else if (dev->ane.prog.out_surface_size >= l_qtr32.total_bytes) {
        ane_in_mode = FSR4_SCALE1_ANE_IN_QUARTER_RES;
        ane_out_w = s2_w; ane_out_h = s2_h; ane_out_c = 32U;
        ane_out_stride = l_qtr32.row_stride_f16;
    } else {
        ane_in_mode = FSR4_SCALE1_ANE_IN_QUARTER_RES;
        ane_out_w = s2_w; ane_out_h = s2_h; ane_out_c = 16U;
        ane_out_stride = l_qtr16.row_stride_f16;
    }

    int up_sid = (ane_out_c == 32U) ? FSR4_GPU_SLICE_UP21 : FSR4_GPU_SLICE_UP16_ANE;
    VkDescriptorBufferInfo bi_up[4] = {
        { bank->out_gpu.buffer, 0U, VK_WHOLE_SIZE },
        { hs->b_s1_skip_bank[bank_idx].buffer, 0U, VK_WHOLE_SIZE },
        { hs->b_weights.buffer, hs->slices[up_sid].off, hs->slices[up_sid].bytes },
        { hs->b_s1_a.buffer, 0U, VK_WHOLE_SIZE },
    };
    write_ds_ssbos(dev, sl->ds_s1_up_ane, bi_up, 4U);

    bool is_scratch = (hdr->flags & FSR4_ANE_FLAG_SCRATCH_POST_STEM) != 0U;
    emit_pre_compute_barrier(dev, cmd, is_scratch);
    emit_foreign_acquire_buf(dev, cmd, bank->out_gpu.buffer, qf);

    /* 1. Up 2->1 from ANE dma-buf + Add(Skip1) -> b_s1_a */
    {
        fsr4_pc_up2x2_ane_t pc = {
            ane_out_w, ane_out_h, s1_w, s1_h,
            ane_out_c, ane_out_stride,
            ane_in_mode, FSR4_UP_SKIP_ADD, FSR4_ACT_NONE, { 0U, 0U, 0U }
        };
        uint32_t up_gw = (ane_in_mode == FSR4_SCALE1_ANE_IN_HALF_RES_P2) ? s1_w : ane_out_w;
        uint32_t up_gh = (ane_in_mode == FSR4_SCALE1_ANE_IN_HALF_RES_P2) ? s1_h : ane_out_h;
        fsr4_dispatch_dims_t d = hs->use_cmat
                                     ? fsr4_dispatch_up2x2_ane_cmat(up_gw, up_gh, ane_in_mode)
                                     : fsr4_dispatch_fused_16x16(up_gw, up_gh, 1U);

        dev->vt.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, hs->p_up_ane.pipe);
        dev->vt.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, hs->p_up_ane.pl,
                                      0U, 1U, &sl->ds_s1_up_ane, 0U, NULL);
        dev->vt.CmdPushConstants(cmd, hs->p_up_ane.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0U, sizeof(pc), &pc);
        dev->vt.CmdDispatch(cmd, d.groups_x, d.groups_y, d.groups_z);
        emit_compute_barrier(dev, cmd);
    }

    /* 2..3. Scale 1 Decoder b0 + Exit */
    if (is_scratch && postpass_bda && hs->use_cmat) {
        rec_s1_blk(dev, cmd, hs, hs->ds_d1_b0, hs->b_s1_a.bda, FSR4_GPU_SLICE_D1_B0, hs->b_s1_b.bda, s1_w, s1_h);
        if (!rec_s1_head_bda(dev, cmd, hs, sl->ds_s1_head_bda_gpu, &sl->ds_s1_head_bda_gpu_cache, 0U,
                             hs->b_s1_b.buffer, hs->b_s1_b.bda, VK_NULL_HANDLE,
                             s1_w, s1_h, 0U, 0U, 0U, 0U,
                             s1_w, s1_h, s1_w, s1_h, postpass_head_s1_stride(s1_w), 0U, 0U)) {
            pthread_mutex_unlock(&hs->lock);
            return false;
        }
        emit_postpass_head_meta_update(dev, cmd, hs, slot_idx, s1_w, s1_h);
    } else if (is_scratch && hs->use_cmat) {
        if (!rec_s1_scratch_out(dev, cmd, hs, sl->ds_s1_scratch_out, &sl->ds_s1_scratch_out_cache,
                                hdr, res, s1_w, s1_h, s1_h, true)) {
            pthread_mutex_unlock(&hs->lock);
            return false;
        }
    } else if (is_scratch) {
        rec_s1_blk(dev, cmd, hs, hs->ds_d1_b0, hs->b_s1_a.bda, FSR4_GPU_SLICE_D1_B0, hs->b_s1_b.bda, s1_w, s1_h);
        if (!rec_scratch_pack(dev, cmd, hs, sl->ds_scratch_pack_gpu, &sl->ds_scratch_pack_gpu_cache,
                              hdr, res, 0U, hs->b_s1_b.buffer, VK_NULL_HANDLE,
                              s1_w, s1_h, 0U, 0U, s1_h, true, true, 0U, 0U)) {
            pthread_mutex_unlock(&hs->lock);
            return false;
        }
    } else {
        rec_s1_blk(dev, cmd, hs, hs->ds_d1_b0, hs->b_s1_a.bda, FSR4_GPU_SLICE_D1_B0, hs->b_s1_b.bda, s1_w, s1_h);
        update_head_ds(dev, hs, sl, res);
        {
            fsr4_pc_s1_block_head_t pc = {
                hdr->width, hdr->height, s1_w, s1_h,
                0U, 0U,
                FSR4_ACT_RELU, 1U | (FSR4_ACT_NONE << 8U),
                0U, { 0U, 0U, 0U }
            };
            fsr4_dispatch_dims_t d = hs->use_cmat
                                         ? fsr4_dispatch_cmat_16x8(s1_w, s1_h)
                                         : fsr4_dispatch_fused_16x16(s1_w, s1_h, 1U);
            dev->vt.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, hs->p_s1_head.pipe);
            dev->vt.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, hs->p_s1_head.pl,
                                          0U, 1U, &sl->ds_s1_head, 0U, NULL);
            dev->vt.CmdPushConstants(cmd, hs->p_s1_head.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0U, sizeof(pc), &pc);
            dev->vt.CmdDispatch(cmd, d.groups_x, d.groups_y, d.groups_z);
        }
    }

    emit_foreign_release_buf(dev, cmd, bank->out_gpu.buffer, qf);
    emit_status_ok(dev, cmd, hdr, res);
    emit_post_all_barrier(dev, cmd, is_scratch);
    if (dev->prof_enabled && dev->prof_qp != VK_NULL_HANDLE && dev->vt.CmdWriteTimestamp) {
        dev->vt.CmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                  dev->prof_qp, slot_idx * 6U + 5U);
    }

    bool ok = (dev->vt.EndCommandBuffer(cmd) == VK_SUCCESS);
    if (!ok) {
        dev->hybrid_slot_head_meta_bda[slot_idx] = 0ULL;
    }
    pthread_mutex_unlock(&hs->lock);
    if (ok) {
        *out_cmd = cmd;
    }
    return ok;
}

/* -------------------------------------------------------------------------
 * 4. PURE_ANE Post-Stem Stage 1 (Scratch -> ANE) & Stage 3 (ANE -> Scratch)
 * ------------------------------------------------------------------------- */

bool vk_hybrid_record_scratch_pure_pack_cmd(
    DeviceData *dev,
    uint32_t slot_idx,
    const VkAneBankState *bank,
    bool acquire_in_foreign,
    uint32_t qf,
    bool prepass_bda,
    const Fsr4AneSentinelHeader *hdr,
    const Fsr4AneGeometry *ane_geom,
    const Fsr4AneBoundResources *res,
    VkCommandBuffer *out_cmd)
{
    VkHybridExecState *hs = &dev->hybrid;
    if (slot_idx >= HYBRID_FRAME_SLOTS || !bank || !hdr || !ane_geom || !res || !out_cmd) {
        return false;
    }

    pthread_mutex_lock(&hs->lock);
    if (!hs->pipelines_ready || !ensure_hybrid_cmd_pool_locked(dev, qf)) {
        pthread_mutex_unlock(&hs->lock);
        return false;
    }

    VkHybridFrameSlot *sl = &hs->slots[slot_idx];
    VkCommandBuffer cmd = sl->cmd_tile_pack;
    sl->cmd_tile_pack_cache.valid = false;
    if (!begin_oneshot(dev, cmd)) {
        pthread_mutex_unlock(&hs->lock);
        return false;
    }

    emit_pre_compute_barrier(dev, cmd, true);
    if (acquire_in_foreign) {
        emit_foreign_acquire_buf(dev, cmd, bank->in_gpu.buffer, qf);
    }

    uint32_t row_f16 = ane_geom->row_stride_bytes / 2U;
    uint32_t plane_f16 = 0U;
    resolve_hwx_f16_strides(&dev->ane.prog, dev->ane.prog.in_surface_index,
                            ane_geom->grid_w, ane_geom->grid_h,
                            row_f16, &row_f16, &plane_f16);

    if (!rec_scratch_unpack(dev, cmd, hs, sl->ds_scratch_unpack_ane, &sl->ds_scratch_unpack_ane_cache,
                            prepass_bda, hdr, res, 0U, ane_geom->grid_w, ane_geom->grid_h, 1U,
                            VK_NULL_HANDLE, bank->in_gpu.buffer, row_f16, plane_f16)) {
        pthread_mutex_unlock(&hs->lock);
        return false;
    }

    emit_foreign_release_buf(dev, cmd, bank->in_gpu.buffer, qf);

    bool ok = (dev->vt.EndCommandBuffer(cmd) == VK_SUCCESS);
    pthread_mutex_unlock(&hs->lock);
    if (ok) {
        *out_cmd = cmd;
    }
    return ok;
}

bool vk_hybrid_record_scratch_pure_unpack_cmd(
    DeviceData *dev,
    uint32_t slot_idx,
    const VkAneBankState *bank,
    uint32_t qf,
    bool postpass_bda,
    const Fsr4AneSentinelHeader *hdr,
    const Fsr4AneGeometry *ane_geom,
    const Fsr4AneBoundResources *res,
    VkCommandBuffer *out_cmd)
{
    VkHybridExecState *hs = &dev->hybrid;
    if (slot_idx >= HYBRID_FRAME_SLOTS || !bank || !hdr || !ane_geom || !res || !out_cmd) {
        return false;
    }

    pthread_mutex_lock(&hs->lock);
    if (!hs->pipelines_ready || !ensure_hybrid_cmd_pool_locked(dev, qf)) {
        pthread_mutex_unlock(&hs->lock);
        return false;
    }

    VkHybridFrameSlot *sl = &hs->slots[slot_idx];
    VkCommandBuffer cmd = sl->cmd_tile_unpack;
    dev->hybrid_slot_head_meta_bda[slot_idx] = 0ULL;
    if (!begin_oneshot(dev, cmd)) {
        pthread_mutex_unlock(&hs->lock);
        return false;
    }
    if (dev->prof_enabled && dev->prof_qp != VK_NULL_HANDLE && dev->vt.CmdWriteTimestamp) {
        dev->vt.CmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                  dev->prof_qp, slot_idx * 6U + 4U);
    }

    emit_foreign_acquire_buf(dev, cmd, bank->out_gpu.buffer, qf);

    uint32_t out_row_f16 = ane_geom->row_stride_bytes / 2U;
    uint32_t out_plane_f16 = 0U;
    resolve_hwx_f16_strides(&dev->ane.prog, dev->ane.prog.out_surface_index,
                            ane_geom->grid_w, ane_geom->grid_h,
                            out_row_f16, &out_row_f16, &out_plane_f16);

    uint32_t s1_w = (hdr->width + 1U) / 2U;
    uint32_t s1_h = (hdr->height + 1U) / 2U;
    if (postpass_bda && hs->use_cmat) {
        if (!rec_s1_head_bda(dev, cmd, hs, sl->ds_s1_head_bda_ane, &sl->ds_s1_head_bda_ane_cache, 1U,
                             VK_NULL_HANDLE, 0ULL, bank->out_gpu.buffer,
                             ane_geom->grid_w, ane_geom->grid_h,
                             0U, 0U, 0U, 0U,
                             s1_w, s1_h, s1_w, s1_h, postpass_head_s1_stride(s1_w),
                             out_row_f16, out_plane_f16)) {
            pthread_mutex_unlock(&hs->lock);
            return false;
        }
        emit_postpass_head_meta_update(dev, cmd, hs, slot_idx, s1_w, s1_h);
    } else if (!rec_scratch_pack(dev, cmd, hs, sl->ds_scratch_pack_ane, &sl->ds_scratch_pack_ane_cache,
                                 hdr, res, 1U, VK_NULL_HANDLE, bank->out_gpu.buffer,
                                 ane_geom->grid_w, ane_geom->grid_h,
                                 0U, 0U, s1_h, true, true,
                                 out_row_f16, out_plane_f16)) {
        pthread_mutex_unlock(&hs->lock);
        return false;
    }

    emit_foreign_release_buf(dev, cmd, bank->out_gpu.buffer, qf);
    emit_status_ok(dev, cmd, hdr, res);
    emit_post_all_barrier(dev, cmd, true);

    bool ok = (dev->vt.EndCommandBuffer(cmd) == VK_SUCCESS);
    if (!ok) {
        dev->hybrid_slot_head_meta_bda[slot_idx] = 0ULL;
    }
    pthread_mutex_unlock(&hs->lock);
    if (ok) {
        *out_cmd = cmd;
    }
    return ok;
}
