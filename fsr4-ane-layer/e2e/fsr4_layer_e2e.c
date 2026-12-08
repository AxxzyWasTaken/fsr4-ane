/* SPDX-License-Identifier: MIT */
/*
 * fsr4-layer-e2e: End-to-End Vulkan 1.3 integration, interception, submit-path,
 * resize, numerical readback, and latency benchmark harness for
 * VK_LAYER_AURORA_fsr4_ane on live Apple Silicon (Borealis + H16 ANE).
 *
 * Dynamically loads libvulkan.so.1 via dlopen() so only libc.so.6 is required.
 */

#define _POSIX_C_SOURCE 200809L

#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

#include "fsr4_ane_protocol.h"
#include "e2e_pre_marker_spv.h"
#include "e2e_post_marker_spv.h"
#include "e2e_sentinel_noop_spv.h"
#include "e2e_scratch_post_marker_spv.h"

#include <dlfcn.h>
#include <errno.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define E2E_FALLTHROUGH_SENTINEL 0xDEAD0001U
#define E2E_PROBE_LAYER_ACK      0x414E454FU /* "OENA" */
#define E2E_PROBE_QUARANTINED    0xBAD0A11EU
#define E2E_PRE_MARKER_BASE      0xC2CAFE00U
#define E2E_PRE_MARKER_MAGIC3    0x50524531U /* "PRE1" */
#define E2E_POST_MARKER_BASE     0xD3BEEF00U
#define E2E_POST_MARKER_MAGIC3   0x504F5354U /* "POST" */

/* -------------------------------------------------------------------------
 * Minimal FP16 & math helpers (no libm dependency -> libc.so.6 only)
 * ------------------------------------------------------------------------- */

static uint16_t f32_to_f16(float f) {
    uint32_t u = 0;
    memcpy(&u, &f, sizeof(u));
    uint32_t sign = (u >> 16) & 0x8000U;
    uint32_t exp  = (u >> 23) & 0xFFU;
    uint32_t frac = u & 0x7FFFFFU;

    if (exp == 0xFFU) {
        if (frac == 0U) {
            return (uint16_t)(sign | 0x7C00U); /* Inf */
        }
        return (uint16_t)(sign | 0x7E00U | (frac >> 13)); /* NaN */
    }
    int32_t new_exp = (int32_t)exp - 127 + 15;
    if (new_exp >= 31) {
        return (uint16_t)(sign | 0x7C00U); /* Overflow -> Inf */
    }
    if (new_exp <= 0) {
        if (new_exp < -10) {
            return (uint16_t)sign; /* Underflow -> 0 */
        }
        uint32_t mant = (frac | 0x800000U) >> (1 - new_exp);
        /* Round to nearest even */
        uint32_t half_bit = (mant >> 12) & 1U;
        uint32_t round_up = ((mant & 0x1FFFU) > 0x1000U) ||
                            (((mant & 0x1FFFU) == 0x1000U) && ((mant >> 13) & 1U));
        uint32_t res = (mant >> 13) + (round_up ? 1U : 0U);
        (void)half_bit;
        return (uint16_t)(sign | res);
    }
    /* Round to nearest even */
    uint32_t rem = frac & 0x1FFFU;
    uint32_t mant = frac >> 13;
    if (rem > 0x1000U || (rem == 0x1000U && (mant & 1U))) {
        mant++;
        if (mant == 0x400U) {
            mant = 0U;
            new_exp++;
            if (new_exp >= 31) {
                return (uint16_t)(sign | 0x7C00U);
            }
        }
    }
    return (uint16_t)(sign | ((uint32_t)new_exp << 10) | mant);
}

static float f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000U)) << 16;
    uint32_t exp  = (h >> 10) & 0x1FU;
    uint32_t frac = h & 0x3FFU;
    uint32_t out = 0;

    if (exp == 0U) {
        if (frac == 0U) {
            out = sign;
        } else {
            /* Subnormal */
            exp = 127U - 14U;
            while ((frac & 0x400U) == 0U) {
                frac <<= 1;
                exp--;
            }
            frac &= 0x3FFU;
            out = sign | (exp << 23) | (frac << 13);
        }
    } else if (exp == 31U) {
        out = sign | 0x7F800000U | (frac << 13);
    } else {
        out = sign | ((exp + 127U - 15U) << 23) | (frac << 13);
    }

    float f = 0.0f;
    memcpy(&f, &out, sizeof(f));
    return f;
}

static bool f16_is_nan(uint16_t h) {
    return ((h & 0x7C00U) == 0x7C00U) && ((h & 0x03FFU) != 0U);
}

static bool f16_is_inf(uint16_t h) {
    return ((h & 0x7C00U) == 0x7C00U) && ((h & 0x03FFU) == 0U);
}

static float fp8_e4m3fn_to_f32(uint8_t b) {
    uint32_t sign = ((uint32_t)(b & 0x80U)) << 24U;
    uint32_t exp  = ((uint32_t)b >> 3U) & 0x0FU;
    uint32_t mant = (uint32_t)b & 0x07U;
    if (exp == 0U) {
        if (mant == 0U) {
            float z = 0.0f;
            memcpy(&z, &sign, sizeof(z));
            return z;
        }
        float mag = (float)mant * (1.0f / 512.0f);
        return ((b & 0x80U) != 0U) ? -mag : mag;
    }
    if (exp == 0x0FU && mant == 0x07U) {
        return 0.0f;
    }
    uint32_t f32_bits = sign | ((exp + 120U) << 23U) | (mant << 20U);
    float f = 0.0f;
    memcpy(&f, &f32_bits, sizeof(f));
    return f;
}

static uint8_t f32_to_fp8_e4m3fn(float x) {
    uint32_t u = 0U;
    memcpy(&u, &x, sizeof(u));
    uint32_t mag = u & 0x7FFFFFFFU;
    if (mag > 0x7F800000U) {
        return 0U;
    }
    uint32_t sign = (u >> 24U) & 0x80U;
    if (mag >= 0x43E00000U) {
        return (uint8_t)(sign | 0x7EU);
    }
    if (mag < 0x3C800000U) {
        if (mag <= 0x3A800000U) {
            return (uint8_t)sign;
        }
        uint32_t f32_exp = mag >> 23U;
        uint32_t f32_sig = (mag & 0x7FFFFFU) | 0x800000U;
        uint32_t shift = 141U - f32_exp;
        uint32_t q = f32_sig >> shift;
        uint32_t half_bit = 1U << (shift - 1U);
        uint32_t rem = f32_sig & ((1U << shift) - 1U);
        if (rem > half_bit || (rem == half_bit && (q & 1U) != 0U)) {
            q += 1U;
        }
        return (uint8_t)(sign | q);
    }
    uint32_t fp8_exp = (mag >> 23U) - 120U;
    uint32_t f32_frac = mag & 0x7FFFFFU;
    uint32_t mant = f32_frac >> 20U;
    uint32_t rem = f32_frac & 0xFFFFFU;
    uint32_t code = (fp8_exp << 3U) | mant;
    if (rem > 0x80000U || (rem == 0x80000U && (code & 1U) != 0U)) {
        code += 1U;
    }
    if (code > 0x7EU) {
        code = 0x7EU;
    }
    return (uint8_t)(sign | code);
}

static double simple_sqrt(double x) {
    if (x <= 0.0) {
        return 0.0;
    }
    double g = (x >= 1.0) ? x : 1.0;
    for (int i = 0; i < 40; ++i) {
        g = 0.5 * (g + x / g);
    }
    return g;
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da < db) ? -1 : (da > db ? 1 : 0);
}

/*
 * Exact deterministic FP16 input generator matching verify_real_fsr4_reference.py.
 * Every generated value is an exact integer multiple of 2^-10 in [-0.5, +1.0),
 * so FP32->FP16 conversion is bit-exact with zero rounding discrepancy.
 */
static void generate_deterministic_input(uint32_t w, uint32_t h, uint16_t *out_nchw_7) {
    for (uint32_t c = 0; c < 7U; ++c) {
        size_t c_base = (size_t)c * (size_t)h * (size_t)w;
        for (uint32_t y = 0; y < h; ++y) {
            size_t row_base = c_base + (size_t)y * (size_t)w;
            uint32_t y_hash = y * 668265263U;
            uint32_t yc_ramp = (y & 63U) + c * 7U;
            for (uint32_t x = 0; x < w; ++x) {
                uint32_t hv = (x * 374761393U) ^ y_hash ^ (c * 2246822519U) ^ 0x9E3779B9U;
                hv = (hv ^ (hv >> 13)) * 1274126177U;
                hv = hv ^ (hv >> 16);
                int32_t k = ((int32_t)(hv & 1023U) - 512) +
                            4 * (int32_t)(((x & 63U) + yc_ramp) & 127U);
                float val = (float)k * (1.0f / 1024.0f);
                out_nchw_7[row_base + x] = f32_to_f16(val);
            }
        }
    }
}

/* -------------------------------------------------------------------------
 * CLI Options
 * ------------------------------------------------------------------------- */

typedef struct E2eOptions {
    uint32_t width;
    uint32_t height;
    uint32_t resize_width;
    uint32_t resize_height;
    uint64_t model_hash;
    uint16_t mode;
    bool     layout_dcr;
    bool     verify_intercept;
    bool     test_both_submits;
    bool     test_mid_split;
    bool     test_resize;
    bool     bench;
    bool     scratch_mode;
    bool     use_submit2;
    bool     verbose;
    uint32_t warmup;
    uint32_t iters;
    const char *hwx_cache_dir;
    const char *hwx_explicit;
    const char *weights_path;
    const char *mode_env;
    const char *layer_path;
    const char *input_bin_path;
    const char *dump_in_path;
    const char *dump_out_path;
} E2eOptions;

static void print_usage(const char *prog) {
    printf(
        "Usage: %s [options]\n"
        "\n"
        "ARM64 live-silicon End-to-End Vulkan 1.3 test harness for VK_LAYER_AURORA_fsr4_ane.\n"
        "\n"
        "Tests (default: --verify-intercept if no test flag is given):\n"
        "  --verify-intercept       Verify C2 pre-sentinel pass, live layer interception\n"
        "                           (status SSBO != 0xDEAD0001), and finite non-zero output\n"
        "  --test-both-submits      Verify both vkQueueSubmit and vkQueueSubmit2 + bit-exact match\n"
        "  --test-mid-split         Verify transparent mid-cmdbuf split (pre -> sentinel -> post in 1 cmdbuf)\n"
        "  --test-resize            Switch WxH -> resize_WxH -> WxH to verify clean HWX reload\n"
        "  --bench                  Measure steady-state end-to-end latency (min/p50/mean/p95/p99)\n"
        "  --scratch-mode           Exercise real-game FSR4_ANE_FLAG_SCRATCH_POST_STEM (ScratchBuffer FP8)\n"
        "  --all                    Run all test suites above\n"
        "\n"
        "Geometry & Layer Configuration:\n"
        "  --width <W>              Full output width (default: 1920, even)\n"
        "  --height <H>             Full output height (default: 1080, even)\n"
        "  --resize-width <W2>      Second width for --test-resize (default: 2560)\n"
        "  --resize-height <H2>     Second height for --test-resize (default: 1440)\n"
        "  --hwx-cache-dir <dir>    Set AURORA_FSR4_ANE_CACHE_DIR (clears AURORA_FSR4_ANE_HWX\n"
        "                           unless --hwx is also provided)\n"
        "  --hwx <path>             Set AURORA_FSR4_ANE_HWX explicit single-file override\n"
        "  --weights <path.fsr4w>   Set AURORA_FSR4_ANE_WEIGHTS (.fsr4w cache or graph/ dir)\n"
        "  --layer-path <dir>       Set VK_ADD_IMPLICIT_LAYER_PATH=<dir> & ENABLE_AURORA_FSR4_ANE=1\n"
        "  --model-hash <hex64>     64-bit model hash in sentinel header (default: 0 -> default)\n"
        "  --mode <auto|pure|scale1|tile|gpu>  Execution mode (default: pure)\n"
        "  --dcr                    Use DCR S2D/D2S channel layout (default: CRD)\n"
        "  --use-submit2            Use vkQueueSubmit2 for --verify-intercept and --bench\n"
        "\n"
        "I/O & Benchmark Controls:\n"
        "  --input-bin <path>       Load raw little-endian FP16 [7, H, W] input tensor\n"
        "  --dump-in <path>         Dump raw little-endian FP16 [7, H, W] input tensor\n"
        "  --dump-out <path>        Dump raw little-endian FP16 [8, H, W] output tensor\n"
        "  --warmup <N>             Benchmark warmup iterations (default: 10)\n"
        "  --iters <N>              Benchmark timed iterations (default: 60)\n"
        "  --verbose                Enable verbose output (sets AURORA_FSR4_ANE_DEBUG=1 if unset)\n"
        "  -h, --help               Show this help and exit\n"
        "\n"
        "HWX Cache Lookup Convention (ane_h16_runtime.c, grid = W/2 x H/2 for PURE/AUTO):\n"
        "  1. $AURORA_FSR4_ANE_HWX (if set)\n"
        "  2. <cache_dir>/fsr4_<hash16>_<soc>_<mode>_<grid_w>x<grid_h>_c<in>to<out>.hwx\n"
        "  3. <cache_dir>/fsr4_<hash16>_<soc>_<grid_w>x<grid_h>.hwx\n"
        "  4. <cache_dir>/fsr4_default_<soc>_<mode>_<grid_w>x<grid_h>.hwx\n"
        "  5. <cache_dir>/fsr4_default_<soc>_<grid_w>x<grid_h>.hwx\n"
        "  Example (1080p pure H16): fsr4_default_h16_pure_960x540.hwx\n"
        "  Example (1440p pure H16): fsr4_default_h16_pure_1280x720.hwx\n",
        prog);
}

static bool parse_u32(const char *s, uint32_t *out) {
    if (!s || !s[0]) {
        return false;
    }
    char *end = NULL;
    errno = 0;
    unsigned long v = strtoul(s, &end, 10);
    if (errno != 0 || !end || *end != '\0' || v > UINT32_MAX) {
        return false;
    }
    *out = (uint32_t)v;
    return true;
}

static bool parse_hex64(const char *s, uint64_t *out) {
    if (!s || !s[0]) {
        return false;
    }
    char *end = NULL;
    errno = 0;
    unsigned long long v = strtoull(s, &end, 16);
    if (errno != 0 || !end || *end != '\0') {
        return false;
    }
    *out = (uint64_t)v;
    return true;
}

/* -------------------------------------------------------------------------
 * Dynamic Vulkan Dispatch Table
 * ------------------------------------------------------------------------- */

typedef struct VkCtx {
    void *libvulkan;
    PFN_vkGetInstanceProcAddr gipa;

    PFN_vkEnumerateInstanceLayerProperties EnumerateInstanceLayerProperties;
    PFN_vkEnumerateInstanceVersion         EnumerateInstanceVersion;
    PFN_vkCreateInstance                   CreateInstance;

    PFN_vkDestroyInstance                          DestroyInstance;
    PFN_vkEnumeratePhysicalDevices                 EnumeratePhysicalDevices;
    PFN_vkGetPhysicalDeviceProperties              GetPhysicalDeviceProperties;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties   GetPhysicalDeviceQueueFamilyProperties;
    PFN_vkGetPhysicalDeviceMemoryProperties        GetPhysicalDeviceMemoryProperties;
    PFN_vkGetPhysicalDeviceFeatures2               GetPhysicalDeviceFeatures2;
    PFN_vkCreateDevice                             CreateDevice;
    PFN_vkGetDeviceProcAddr                        gdpa;

    PFN_vkDestroyDevice                    DestroyDevice;
    PFN_vkGetDeviceQueue                   GetDeviceQueue;
    PFN_vkDeviceWaitIdle                   DeviceWaitIdle;
    PFN_vkQueueWaitIdle                    QueueWaitIdle;
    PFN_vkQueueSubmit                      QueueSubmit;
    PFN_vkQueueSubmit2                     QueueSubmit2;
    PFN_vkCreateCommandPool                CreateCommandPool;
    PFN_vkDestroyCommandPool               DestroyCommandPool;
    PFN_vkAllocateCommandBuffers           AllocateCommandBuffers;
    PFN_vkFreeCommandBuffers               FreeCommandBuffers;
    PFN_vkResetCommandBuffer               ResetCommandBuffer;
    PFN_vkBeginCommandBuffer               BeginCommandBuffer;
    PFN_vkEndCommandBuffer                 EndCommandBuffer;
    PFN_vkCreateBuffer                     CreateBuffer;
    PFN_vkDestroyBuffer                    DestroyBuffer;
    PFN_vkGetBufferMemoryRequirements      GetBufferMemoryRequirements;
    PFN_vkBindBufferMemory                 BindBufferMemory;
    PFN_vkCreateImage                      CreateImage;
    PFN_vkDestroyImage                     DestroyImage;
    PFN_vkGetImageMemoryRequirements       GetImageMemoryRequirements;
    PFN_vkBindImageMemory                  BindImageMemory;
    PFN_vkCreateImageView                  CreateImageView;
    PFN_vkDestroyImageView                 DestroyImageView;
    PFN_vkAllocateMemory                   AllocateMemory;
    PFN_vkFreeMemory                       FreeMemory;
    PFN_vkMapMemory                        MapMemory;
    PFN_vkUnmapMemory                      UnmapMemory;
    PFN_vkFlushMappedMemoryRanges          FlushMappedMemoryRanges;
    PFN_vkInvalidateMappedMemoryRanges     InvalidateMappedMemoryRanges;
    PFN_vkCreateShaderModule               CreateShaderModule;
    PFN_vkDestroyShaderModule              DestroyShaderModule;
    PFN_vkCreateDescriptorSetLayout        CreateDescriptorSetLayout;
    PFN_vkDestroyDescriptorSetLayout       DestroyDescriptorSetLayout;
    PFN_vkCreatePipelineLayout             CreatePipelineLayout;
    PFN_vkDestroyPipelineLayout            DestroyPipelineLayout;
    PFN_vkCreateComputePipelines           CreateComputePipelines;
    PFN_vkDestroyPipeline                  DestroyPipeline;
    PFN_vkCreateDescriptorPool             CreateDescriptorPool;
    PFN_vkDestroyDescriptorPool            DestroyDescriptorPool;
    PFN_vkAllocateDescriptorSets           AllocateDescriptorSets;
    PFN_vkUpdateDescriptorSets             UpdateDescriptorSets;
    PFN_vkCreateFence                      CreateFence;
    PFN_vkDestroyFence                     DestroyFence;
    PFN_vkWaitForFences                    WaitForFences;
    PFN_vkResetFences                      ResetFences;
    PFN_vkCmdBindPipeline                  CmdBindPipeline;
    PFN_vkCmdBindDescriptorSets            CmdBindDescriptorSets;
    PFN_vkCmdPushConstants                 CmdPushConstants;
    PFN_vkCmdDispatch                      CmdDispatch;
    PFN_vkCmdPipelineBarrier               CmdPipelineBarrier;
    PFN_vkCmdCopyBuffer                    CmdCopyBuffer;
    PFN_vkCmdCopyBufferToImage             CmdCopyBufferToImage;
    PFN_vkCmdCopyImageToBuffer             CmdCopyImageToBuffer;
    PFN_vkCmdClearColorImage               CmdClearColorImage;
    PFN_vkCmdFillBuffer                    CmdFillBuffer;

    VkInstance                        instance;
    VkPhysicalDevice                  phys_dev;
    VkPhysicalDeviceProperties        phys_props;
    VkPhysicalDeviceMemoryProperties  mem_props;
    uint32_t                          queue_family;
    bool                              has_sync2;
    bool                              layer_listed;

    VkDevice                          device;
    VkQueue                           queue;
    VkCommandPool                     cmd_pool;
    VkCommandBuffer                   cmd_upload;
    VkCommandBuffer                   cmd_frame;
    VkCommandBuffer                   cmd_post;
    VkFence                           fence;

    /* Pre-marker pass pipeline + resources */
    VkDescriptorSetLayout             pre_dsl;
    VkPipelineLayout                  pre_pl;
    VkPipeline                        pre_pipe;
    VkDescriptorSet                   pre_ds;

    /* Post-marker pass pipeline + resources (mid-cmdbuf split test) */
    VkDescriptorSetLayout             post_dsl;
    VkPipelineLayout                  post_pl;
    VkPipeline                        post_pipe;
    VkDescriptorSet                   post_ds;

    /* Scratch post-marker pass pipeline + resources (--scratch-mode mid-split test) */
    VkDescriptorSetLayout             post_scratch_dsl;
    VkPipelineLayout                  post_scratch_pl;
    VkPipeline                        post_scratch_pipe;
    VkDescriptorSet                   post_scratch_ds;

    /* Dummy sentinel pass pipeline + resources */
    VkDescriptorSetLayout             sent_dsl;
    VkPipelineLayout                  sent_pl;
    VkPipeline                        sent_pipe;
    VkDescriptorSet                   sent_ds;

    VkDescriptorPool                  desc_pool;

    /* Host-visible marker + post_marker + status buffers */
    VkBuffer                          marker_buf;
    VkDeviceMemory                    marker_mem;
    bool                              marker_coherent;
    VkBuffer                          post_marker_buf;
    VkDeviceMemory                    post_marker_mem;
    bool                              post_marker_coherent;
    VkBuffer                          status_buf;
    VkDeviceMemory                    status_mem;
    bool                              status_coherent;
} VkCtx;

typedef struct FrameResources {
    uint32_t       width;
    uint32_t       height;
    VkDeviceSize   rgba_bytes;

    VkImage        in_img[2];
    VkDeviceMemory in_mem[2];
    VkImageView    in_view[2];

    VkImage        out_img[2];
    VkDeviceMemory out_mem[2];
    VkImageView    out_view[2];

    VkBuffer       in_stage[2];
    VkDeviceMemory in_stage_mem[2];
    bool           in_stage_coherent[2];

    VkBuffer       out_stage[2];
    VkDeviceMemory out_stage_mem[2];
    bool           out_stage_coherent[2];
} FrameResources;

/* -------------------------------------------------------------------------
 * Memory / Buffer / Image Helpers
 * ------------------------------------------------------------------------- */

static uint32_t find_memory_type(
    const VkCtx *vk,
    uint32_t type_bits,
    VkMemoryPropertyFlags required,
    VkMemoryPropertyFlags preferred,
    bool *out_coherent)
{
    uint32_t fallback = UINT32_MAX;
    for (uint32_t i = 0; i < vk->mem_props.memoryTypeCount; ++i) {
        if ((type_bits & (1U << i)) == 0U) {
            continue;
        }
        VkMemoryPropertyFlags f = vk->mem_props.memoryTypes[i].propertyFlags;
        if ((f & (required | preferred)) == (required | preferred)) {
            if (out_coherent) {
                *out_coherent = (f & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0U;
            }
            return i;
        }
        if (fallback == UINT32_MAX && (f & required) == required) {
            fallback = i;
        }
    }
    if (fallback != UINT32_MAX && out_coherent) {
        VkMemoryPropertyFlags f = vk->mem_props.memoryTypes[fallback].propertyFlags;
        *out_coherent = (f & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0U;
    }
    return fallback;
}

static bool create_buffer(
    VkCtx *vk,
    VkDeviceSize size,
    VkBufferUsageFlags usage,
    VkMemoryPropertyFlags req_flags,
    VkMemoryPropertyFlags pref_flags,
    VkBuffer *out_buf,
    VkDeviceMemory *out_mem,
    bool *out_coherent)
{
    VkBufferCreateInfo bci;
    memset(&bci, 0, sizeof(bci));
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = size;
    bci.usage = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    if (vk->CreateBuffer(vk->device, &bci, NULL, out_buf) != VK_SUCCESS) {
        return false;
    }

    VkMemoryRequirements mr;
    vk->GetBufferMemoryRequirements(vk->device, *out_buf, &mr);
    uint32_t mt = find_memory_type(vk, mr.memoryTypeBits, req_flags, pref_flags, out_coherent);
    if (mt == UINT32_MAX) {
        vk->DestroyBuffer(vk->device, *out_buf, NULL);
        *out_buf = VK_NULL_HANDLE;
        return false;
    }

    VkMemoryAllocateInfo mai;
    memset(&mai, 0, sizeof(mai));
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = mr.size;
    mai.memoryTypeIndex = mt;

    if (vk->AllocateMemory(vk->device, &mai, NULL, out_mem) != VK_SUCCESS) {
        vk->DestroyBuffer(vk->device, *out_buf, NULL);
        *out_buf = VK_NULL_HANDLE;
        return false;
    }

    if (vk->BindBufferMemory(vk->device, *out_buf, *out_mem, 0) != VK_SUCCESS) {
        vk->FreeMemory(vk->device, *out_mem, NULL);
        vk->DestroyBuffer(vk->device, *out_buf, NULL);
        *out_mem = VK_NULL_HANDLE;
        *out_buf = VK_NULL_HANDLE;
        return false;
    }
    return true;
}

static bool create_rgba16f_image(
    VkCtx *vk,
    uint32_t width,
    uint32_t height,
    VkImageUsageFlags usage,
    VkImage *out_img,
    VkDeviceMemory *out_mem,
    VkImageView *out_view)
{
    VkImageCreateInfo ici;
    memset(&ici, 0, sizeof(ici));
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = VK_FORMAT_R16G16B16A16_SFLOAT;
    ici.extent.width = width;
    ici.extent.height = height;
    ici.extent.depth = 1U;
    ici.mipLevels = 1U;
    ici.arrayLayers = 1U;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = usage;
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    if (vk->CreateImage(vk->device, &ici, NULL, out_img) != VK_SUCCESS) {
        return false;
    }

    VkMemoryRequirements mr;
    vk->GetImageMemoryRequirements(vk->device, *out_img, &mr);
    uint32_t mt = find_memory_type(
        vk, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, NULL);
    if (mt == UINT32_MAX) {
        mt = find_memory_type(vk, mr.memoryTypeBits, 0, 0, NULL);
    }
    if (mt == UINT32_MAX) {
        vk->DestroyImage(vk->device, *out_img, NULL);
        *out_img = VK_NULL_HANDLE;
        return false;
    }

    VkMemoryAllocateInfo mai;
    memset(&mai, 0, sizeof(mai));
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = mr.size;
    mai.memoryTypeIndex = mt;

    if (vk->AllocateMemory(vk->device, &mai, NULL, out_mem) != VK_SUCCESS) {
        vk->DestroyImage(vk->device, *out_img, NULL);
        *out_img = VK_NULL_HANDLE;
        return false;
    }

    if (vk->BindImageMemory(vk->device, *out_img, *out_mem, 0) != VK_SUCCESS) {
        vk->FreeMemory(vk->device, *out_mem, NULL);
        vk->DestroyImage(vk->device, *out_img, NULL);
        *out_mem = VK_NULL_HANDLE;
        *out_img = VK_NULL_HANDLE;
        return false;
    }

    VkImageViewCreateInfo ivci;
    memset(&ivci, 0, sizeof(ivci));
    ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    ivci.image = *out_img;
    ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    ivci.format = VK_FORMAT_R16G16B16A16_SFLOAT;
    ivci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    ivci.subresourceRange.baseMipLevel = 0U;
    ivci.subresourceRange.levelCount = 1U;
    ivci.subresourceRange.baseArrayLayer = 0U;
    ivci.subresourceRange.layerCount = 1U;

    if (vk->CreateImageView(vk->device, &ivci, NULL, out_view) != VK_SUCCESS) {
        vk->FreeMemory(vk->device, *out_mem, NULL);
        vk->DestroyImage(vk->device, *out_img, NULL);
        *out_mem = VK_NULL_HANDLE;
        *out_img = VK_NULL_HANDLE;
        return false;
    }
    return true;
}

static bool write_host_memory(
    VkCtx *vk, VkDeviceMemory mem, bool coherent, const void *src, VkDeviceSize size)
{
    void *ptr = NULL;
    if (vk->MapMemory(vk->device, mem, 0, size, 0, &ptr) != VK_SUCCESS) {
        return false;
    }
    memcpy(ptr, src, (size_t)size);
    if (!coherent) {
        VkMappedMemoryRange mr;
        memset(&mr, 0, sizeof(mr));
        mr.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
        mr.memory = mem;
        mr.offset = 0;
        mr.size = VK_WHOLE_SIZE;
        vk->FlushMappedMemoryRanges(vk->device, 1U, &mr);
    }
    vk->UnmapMemory(vk->device, mem);
    return true;
}

static bool read_host_memory(
    VkCtx *vk, VkDeviceMemory mem, bool coherent, void *dst, VkDeviceSize size)
{
    void *ptr = NULL;
    if (vk->MapMemory(vk->device, mem, 0, size, 0, &ptr) != VK_SUCCESS) {
        return false;
    }
    if (!coherent) {
        VkMappedMemoryRange mr;
        memset(&mr, 0, sizeof(mr));
        mr.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
        mr.memory = mem;
        mr.offset = 0;
        mr.size = VK_WHOLE_SIZE;
        vk->InvalidateMappedMemoryRanges(vk->device, 1U, &mr);
    }
    memcpy(dst, ptr, (size_t)size);
    vk->UnmapMemory(vk->device, mem);
    return true;
}

static void cmd_image_barrier(
    VkCtx *vk,
    VkCommandBuffer cmd,
    VkImage img,
    VkImageLayout old_lay,
    VkImageLayout new_lay,
    VkAccessFlags src_acc,
    VkAccessFlags dst_acc,
    VkPipelineStageFlags src_stage,
    VkPipelineStageFlags dst_stage)
{
    VkImageMemoryBarrier b;
    memset(&b, 0, sizeof(b));
    b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    b.srcAccessMask = src_acc;
    b.dstAccessMask = dst_acc;
    b.oldLayout = old_lay;
    b.newLayout = new_lay;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = img;
    b.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    b.subresourceRange.baseMipLevel = 0U;
    b.subresourceRange.levelCount = 1U;
    b.subresourceRange.baseArrayLayer = 0U;
    b.subresourceRange.layerCount = 1U;

    vk->CmdPipelineBarrier(cmd, src_stage, dst_stage, 0, 0, NULL, 0, NULL, 1U, &b);
}

static void cmd_memory_barrier(
    VkCtx *vk,
    VkCommandBuffer cmd,
    VkAccessFlags src_acc,
    VkAccessFlags dst_acc,
    VkPipelineStageFlags src_stage,
    VkPipelineStageFlags dst_stage)
{
    VkMemoryBarrier mb;
    memset(&mb, 0, sizeof(mb));
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = src_acc;
    mb.dstAccessMask = dst_acc;
    vk->CmdPipelineBarrier(cmd, src_stage, dst_stage, 0, 1U, &mb, 0, NULL, 0, NULL);
}

/* -------------------------------------------------------------------------
 * Vulkan Initialization & Pipeline Setup
 * ------------------------------------------------------------------------- */

#define LOAD_INST(vk, name) do { \
    (vk)->name = (PFN_vk##name)(vk)->gipa((vk)->instance, "vk" #name); \
    if (!(vk)->name) { fprintf(stderr, "[e2e] missing instance fn vk" #name "\n"); return false; } \
} while (0)

#define LOAD_DEV(vk, name) do { \
    (vk)->name = (PFN_vk##name)(vk)->gdpa((vk)->device, "vk" #name); \
    if (!(vk)->name) { fprintf(stderr, "[e2e] missing device fn vk" #name "\n"); return false; } \
} while (0)

static bool create_compute_pipeline(
    VkCtx *vk,
    const uint32_t *spv,
    size_t spv_bytes,
    VkPipelineLayout pl,
    VkPipeline *out_pipe)
{
    VkShaderModuleCreateInfo smci;
    memset(&smci, 0, sizeof(smci));
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = spv_bytes;
    smci.pCode = spv;

    VkShaderModule sm = VK_NULL_HANDLE;
    if (vk->CreateShaderModule(vk->device, &smci, NULL, &sm) != VK_SUCCESS) {
        return false;
    }

    VkComputePipelineCreateInfo cpci;
    memset(&cpci, 0, sizeof(cpci));
    cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = sm;
    cpci.stage.pName = "main";
    cpci.layout = pl;

    VkResult res = vk->CreateComputePipelines(
        vk->device, VK_NULL_HANDLE, 1U, &cpci, NULL, out_pipe);
    vk->DestroyShaderModule(vk->device, sm, NULL);
    return res == VK_SUCCESS;
}

static bool vk_ctx_init(VkCtx *vk, const E2eOptions *opts) {
    memset(vk, 0, sizeof(*vk));

    vk->libvulkan = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!vk->libvulkan) {
        fprintf(stderr, "[e2e] dlopen(libvulkan.so.1) failed: %s\n", dlerror());
        return false;
    }

    void *sym = dlsym(vk->libvulkan, "vkGetInstanceProcAddr");
    if (!sym) {
        fprintf(stderr, "[e2e] dlsym(vkGetInstanceProcAddr) failed: %s\n", dlerror());
        return false;
    }
    memcpy(&vk->gipa, &sym, sizeof(vk->gipa));

    vk->EnumerateInstanceLayerProperties =
        (PFN_vkEnumerateInstanceLayerProperties)vk->gipa(VK_NULL_HANDLE, "vkEnumerateInstanceLayerProperties");
    vk->EnumerateInstanceVersion =
        (PFN_vkEnumerateInstanceVersion)vk->gipa(VK_NULL_HANDLE, "vkEnumerateInstanceVersion");
    vk->CreateInstance =
        (PFN_vkCreateInstance)vk->gipa(VK_NULL_HANDLE, "vkCreateInstance");
    if (!vk->CreateInstance) {
        fprintf(stderr, "[e2e] missing vkCreateInstance\n");
        return false;
    }

    /* Check whether VK_LAYER_AURORA_fsr4_ane is discovered by the Vulkan loader */
    if (vk->EnumerateInstanceLayerProperties) {
        uint32_t layer_count = 0U;
        if (vk->EnumerateInstanceLayerProperties(&layer_count, NULL) == VK_SUCCESS && layer_count > 0U) {
            VkLayerProperties *props = (VkLayerProperties *)calloc(layer_count, sizeof(*props));
            if (props &&
                vk->EnumerateInstanceLayerProperties(&layer_count, props) == VK_SUCCESS) {
                for (uint32_t i = 0; i < layer_count; ++i) {
                    if (strcmp(props[i].layerName, "VK_LAYER_AURORA_fsr4_ane") == 0) {
                        vk->layer_listed = true;
                    }
                    if (opts->verbose) {
                        printf("[e2e] discovered layer: %s (impl=%u)\n",
                               props[i].layerName, props[i].implementationVersion);
                    }
                }
            }
            free(props);
        }
    }

    uint32_t loader_api = VK_API_VERSION_1_0;
    if (vk->EnumerateInstanceVersion) {
        vk->EnumerateInstanceVersion(&loader_api);
    }
    uint32_t req_api = (loader_api >= VK_API_VERSION_1_3) ? VK_API_VERSION_1_3 : loader_api;

    VkApplicationInfo app;
    memset(&app, 0, sizeof(app));
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "fsr4-layer-e2e";
    app.applicationVersion = 1U;
    app.pEngineName = "aurora-e2e";
    app.engineVersion = 1U;
    app.apiVersion = req_api;

    VkInstanceCreateInfo ici;
    memset(&ici, 0, sizeof(ici));
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;

    VkResult res = vk->CreateInstance(&ici, NULL, &vk->instance);
    if (res != VK_SUCCESS) {
        fprintf(stderr, "[e2e] vkCreateInstance failed: %d\n", (int)res);
        return false;
    }

    LOAD_INST(vk, DestroyInstance);
    LOAD_INST(vk, EnumeratePhysicalDevices);
    LOAD_INST(vk, GetPhysicalDeviceProperties);
    LOAD_INST(vk, GetPhysicalDeviceQueueFamilyProperties);
    LOAD_INST(vk, GetPhysicalDeviceMemoryProperties);
    LOAD_INST(vk, CreateDevice);
    vk->GetPhysicalDeviceFeatures2 =
        (PFN_vkGetPhysicalDeviceFeatures2)vk->gipa(vk->instance, "vkGetPhysicalDeviceFeatures2");
    vk->gdpa = (PFN_vkGetDeviceProcAddr)vk->gipa(vk->instance, "vkGetDeviceProcAddr");
    if (!vk->gdpa) {
        fprintf(stderr, "[e2e] missing vkGetDeviceProcAddr\n");
        return false;
    }

    uint32_t dev_count = 0U;
    res = vk->EnumeratePhysicalDevices(vk->instance, &dev_count, NULL);
    if (res != VK_SUCCESS || dev_count == 0U) {
        fprintf(stderr, "[e2e] No Vulkan physical devices found (res=%d)\n", (int)res);
        return false;
    }
    VkPhysicalDevice *pdevs = (VkPhysicalDevice *)calloc(dev_count, sizeof(*pdevs));
    if (!pdevs) {
        return false;
    }
    vk->EnumeratePhysicalDevices(vk->instance, &dev_count, pdevs);

    /* Prefer integrated/discrete hardware GPU over software llvmpipe */
    vk->phys_dev = pdevs[0];
    vk->GetPhysicalDeviceProperties(vk->phys_dev, &vk->phys_props);
    for (uint32_t i = 0; i < dev_count; ++i) {
        VkPhysicalDeviceProperties pp;
        vk->GetPhysicalDeviceProperties(pdevs[i], &pp);
        if (pp.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ||
            pp.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
            vk->phys_dev = pdevs[i];
            vk->phys_props = pp;
            break;
        }
    }
    free(pdevs);

    vk->GetPhysicalDeviceMemoryProperties(vk->phys_dev, &vk->mem_props);

    uint32_t qf_count = 0U;
    vk->GetPhysicalDeviceQueueFamilyProperties(vk->phys_dev, &qf_count, NULL);
    VkQueueFamilyProperties *qfps = (VkQueueFamilyProperties *)calloc(qf_count, sizeof(*qfps));
    if (!qfps || qf_count == 0U) {
        free(qfps);
        fprintf(stderr, "[e2e] No queue families available\n");
        return false;
    }
    vk->GetPhysicalDeviceQueueFamilyProperties(vk->phys_dev, &qf_count, qfps);

    vk->queue_family = UINT32_MAX;
    for (uint32_t i = 0; i < qf_count; ++i) {
        VkQueueFlags want = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT;
        if ((qfps[i].queueFlags & want) == want) {
            vk->queue_family = i;
            break;
        }
    }
    if (vk->queue_family == UINT32_MAX) {
        for (uint32_t i = 0; i < qf_count; ++i) {
            if ((qfps[i].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0U) {
                vk->queue_family = i;
                break;
            }
        }
    }
    free(qfps);
    if (vk->queue_family == UINT32_MAX) {
        fprintf(stderr, "[e2e] No compute-capable queue family found\n");
        return false;
    }

    /* Probe Vulkan 1.2 timelineSemaphore + 1.3 synchronization2 features */
    VkPhysicalDeviceVulkan13Features f13;
    memset(&f13, 0, sizeof(f13));
    f13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;

    VkPhysicalDeviceVulkan12Features f12;
    memset(&f12, 0, sizeof(f12));
    f12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    f12.pNext = &f13;

    VkPhysicalDeviceFeatures2 f2;
    memset(&f2, 0, sizeof(f2));
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.pNext = &f12;

    VkPhysicalDeviceVulkan13Features enable_f13;
    memset(&enable_f13, 0, sizeof(enable_f13));
    enable_f13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;

    VkPhysicalDeviceVulkan12Features enable_f12;
    memset(&enable_f12, 0, sizeof(enable_f12));
    enable_f12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;

    void *dev_pnext = NULL;
    if (vk->GetPhysicalDeviceFeatures2 && vk->phys_props.apiVersion >= VK_API_VERSION_1_2) {
        if (vk->phys_props.apiVersion < VK_API_VERSION_1_3) {
            f12.pNext = NULL;
        }
        vk->GetPhysicalDeviceFeatures2(vk->phys_dev, &f2);
        if (f12.timelineSemaphore) {
            enable_f12.timelineSemaphore = VK_TRUE;
            enable_f12.pNext = dev_pnext;
            dev_pnext = &enable_f12;
        }
        if (vk->phys_props.apiVersion >= VK_API_VERSION_1_3 && f13.synchronization2) {
            enable_f13.synchronization2 = VK_TRUE;
            enable_f13.pNext = dev_pnext;
            dev_pnext = &enable_f13;
            vk->has_sync2 = true;
        }
    }

    float q_prio = 1.0f;
    VkDeviceQueueCreateInfo dqci;
    memset(&dqci, 0, sizeof(dqci));
    dqci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    dqci.queueFamilyIndex = vk->queue_family;
    dqci.queueCount = 1U;
    dqci.pQueuePriorities = &q_prio;

    VkDeviceCreateInfo dci;
    memset(&dci, 0, sizeof(dci));
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.pNext = dev_pnext;
    dci.queueCreateInfoCount = 1U;
    dci.pQueueCreateInfos = &dqci;

    res = vk->CreateDevice(vk->phys_dev, &dci, NULL, &vk->device);
    if (res != VK_SUCCESS) {
        fprintf(stderr, "[e2e] vkCreateDevice failed: %d\n", (int)res);
        return false;
    }

    LOAD_DEV(vk, DestroyDevice);
    LOAD_DEV(vk, GetDeviceQueue);
    LOAD_DEV(vk, DeviceWaitIdle);
    LOAD_DEV(vk, QueueWaitIdle);
    LOAD_DEV(vk, QueueSubmit);
    vk->QueueSubmit2 = (PFN_vkQueueSubmit2)vk->gdpa(vk->device, "vkQueueSubmit2");
    if (!vk->QueueSubmit2) {
        vk->QueueSubmit2 = (PFN_vkQueueSubmit2)vk->gdpa(vk->device, "vkQueueSubmit2KHR");
    }
    LOAD_DEV(vk, CreateCommandPool);
    LOAD_DEV(vk, DestroyCommandPool);
    LOAD_DEV(vk, AllocateCommandBuffers);
    LOAD_DEV(vk, FreeCommandBuffers);
    LOAD_DEV(vk, ResetCommandBuffer);
    LOAD_DEV(vk, BeginCommandBuffer);
    LOAD_DEV(vk, EndCommandBuffer);
    LOAD_DEV(vk, CreateBuffer);
    LOAD_DEV(vk, DestroyBuffer);
    LOAD_DEV(vk, GetBufferMemoryRequirements);
    LOAD_DEV(vk, BindBufferMemory);
    LOAD_DEV(vk, CreateImage);
    LOAD_DEV(vk, DestroyImage);
    LOAD_DEV(vk, GetImageMemoryRequirements);
    LOAD_DEV(vk, BindImageMemory);
    LOAD_DEV(vk, CreateImageView);
    LOAD_DEV(vk, DestroyImageView);
    LOAD_DEV(vk, AllocateMemory);
    LOAD_DEV(vk, FreeMemory);
    LOAD_DEV(vk, MapMemory);
    LOAD_DEV(vk, UnmapMemory);
    LOAD_DEV(vk, FlushMappedMemoryRanges);
    LOAD_DEV(vk, InvalidateMappedMemoryRanges);
    LOAD_DEV(vk, CreateShaderModule);
    LOAD_DEV(vk, DestroyShaderModule);
    LOAD_DEV(vk, CreateDescriptorSetLayout);
    LOAD_DEV(vk, DestroyDescriptorSetLayout);
    LOAD_DEV(vk, CreatePipelineLayout);
    LOAD_DEV(vk, DestroyPipelineLayout);
    LOAD_DEV(vk, CreateComputePipelines);
    LOAD_DEV(vk, DestroyPipeline);
    LOAD_DEV(vk, CreateDescriptorPool);
    LOAD_DEV(vk, DestroyDescriptorPool);
    LOAD_DEV(vk, AllocateDescriptorSets);
    LOAD_DEV(vk, UpdateDescriptorSets);
    LOAD_DEV(vk, CreateFence);
    LOAD_DEV(vk, DestroyFence);
    LOAD_DEV(vk, WaitForFences);
    LOAD_DEV(vk, ResetFences);
    LOAD_DEV(vk, CmdBindPipeline);
    LOAD_DEV(vk, CmdBindDescriptorSets);
    LOAD_DEV(vk, CmdPushConstants);
    LOAD_DEV(vk, CmdDispatch);
    LOAD_DEV(vk, CmdPipelineBarrier);
    LOAD_DEV(vk, CmdCopyBuffer);
    LOAD_DEV(vk, CmdCopyBufferToImage);
    LOAD_DEV(vk, CmdCopyImageToBuffer);
    LOAD_DEV(vk, CmdClearColorImage);
    LOAD_DEV(vk, CmdFillBuffer);

    vk->GetDeviceQueue(vk->device, vk->queue_family, 0U, &vk->queue);

    /* Command pool & command buffers */
    VkCommandPoolCreateInfo cpci;
    memset(&cpci, 0, sizeof(cpci));
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = vk->queue_family;
    if (vk->CreateCommandPool(vk->device, &cpci, NULL, &vk->cmd_pool) != VK_SUCCESS) {
        fprintf(stderr, "[e2e] vkCreateCommandPool failed\n");
        return false;
    }

    VkCommandBuffer cbs[3] = {VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkCommandBufferAllocateInfo cbai;
    memset(&cbai, 0, sizeof(cbai));
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = vk->cmd_pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 3U;
    if (vk->AllocateCommandBuffers(vk->device, &cbai, cbs) != VK_SUCCESS) {
        fprintf(stderr, "[e2e] vkAllocateCommandBuffers failed\n");
        return false;
    }
    vk->cmd_upload = cbs[0];
    vk->cmd_frame = cbs[1];
    vk->cmd_post = cbs[2];

    VkFenceCreateInfo fci;
    memset(&fci, 0, sizeof(fci));
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (vk->CreateFence(vk->device, &fci, NULL, &vk->fence) != VK_SUCCESS) {
        fprintf(stderr, "[e2e] vkCreateFence failed\n");
        return false;
    }

    /* Host-visible marker, post-marker & status SSBOs */
    if (!create_buffer(
            vk, 64U,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            &vk->marker_buf, &vk->marker_mem, &vk->marker_coherent) ||
        !create_buffer(
            vk, 64U,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            &vk->post_marker_buf, &vk->post_marker_mem, &vk->post_marker_coherent) ||
        !create_buffer(
            vk, 64U,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            &vk->status_buf, &vk->status_mem, &vk->status_coherent)) {
        fprintf(stderr, "[e2e] Failed to allocate marker/status buffers\n");
        return false;
    }

    /* Pre-marker descriptor set layout & pipeline */
    VkDescriptorSetLayoutBinding pre_bind;
    memset(&pre_bind, 0, sizeof(pre_bind));
    pre_bind.binding = 0U;
    pre_bind.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    pre_bind.descriptorCount = 1U;
    pre_bind.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

    VkDescriptorSetLayoutCreateInfo dslci;
    memset(&dslci, 0, sizeof(dslci));
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = 1U;
    dslci.pBindings = &pre_bind;
    if (vk->CreateDescriptorSetLayout(vk->device, &dslci, NULL, &vk->pre_dsl) != VK_SUCCESS) {
        return false;
    }

    VkPushConstantRange pre_pcr;
    pre_pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pre_pcr.offset = 0U;
    pre_pcr.size = 8U;

    VkPipelineLayoutCreateInfo plci;
    memset(&plci, 0, sizeof(plci));
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1U;
    plci.pSetLayouts = &vk->pre_dsl;
    plci.pushConstantRangeCount = 1U;
    plci.pPushConstantRanges = &pre_pcr;
    if (vk->CreatePipelineLayout(vk->device, &plci, NULL, &vk->pre_pl) != VK_SUCCESS) {
        return false;
    }
    if (!create_compute_pipeline(
            vk, e2e_pre_marker_spv_words, e2e_pre_marker_spv_size, vk->pre_pl, &vk->pre_pipe)) {
        fprintf(stderr, "[e2e] Failed to create pre-marker compute pipeline\n");
        return false;
    }

    /* Post-marker descriptor set layout & pipeline (mid-cmdbuf split test: binding 0=outTex0, 1=postMarkerBuf) */
    VkDescriptorSetLayoutBinding post_binds[2];
    memset(post_binds, 0, sizeof(post_binds));
    post_binds[0].binding = 0U;
    post_binds[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    post_binds[0].descriptorCount = 1U;
    post_binds[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    post_binds[1].binding = 1U;
    post_binds[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    post_binds[1].descriptorCount = 1U;
    post_binds[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

    dslci.bindingCount = 2U;
    dslci.pBindings = post_binds;
    if (vk->CreateDescriptorSetLayout(vk->device, &dslci, NULL, &vk->post_dsl) != VK_SUCCESS) {
        return false;
    }
    plci.pSetLayouts = &vk->post_dsl;
    plci.pPushConstantRanges = &pre_pcr;
    if (vk->CreatePipelineLayout(vk->device, &plci, NULL, &vk->post_pl) != VK_SUCCESS) {
        return false;
    }
    if (!create_compute_pipeline(
            vk, e2e_post_marker_spv_words, e2e_post_marker_spv_size, vk->post_pl, &vk->post_pipe)) {
        fprintf(stderr, "[e2e] Failed to create post-marker compute pipeline\n");
        return false;
    }

    /* Scratch post-marker pipeline (binding 0=ScratchBuf SSBO, 1=postMarkerBuf SSBO, 32B PC) */
    VkDescriptorSetLayoutBinding psc_binds[2];
    memset(psc_binds, 0, sizeof(psc_binds));
    psc_binds[0].binding = 0U;
    psc_binds[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    psc_binds[0].descriptorCount = 1U;
    psc_binds[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    psc_binds[1].binding = 1U;
    psc_binds[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    psc_binds[1].descriptorCount = 1U;
    psc_binds[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

    dslci.bindingCount = 2U;
    dslci.pBindings = psc_binds;
    if (vk->CreateDescriptorSetLayout(vk->device, &dslci, NULL, &vk->post_scratch_dsl) != VK_SUCCESS) {
        return false;
    }
    VkPushConstantRange psc_pcr;
    psc_pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    psc_pcr.offset = 0U;
    psc_pcr.size = 32U;
    plci.pSetLayouts = &vk->post_scratch_dsl;
    plci.pPushConstantRanges = &psc_pcr;
    if (vk->CreatePipelineLayout(vk->device, &plci, NULL, &vk->post_scratch_pl) != VK_SUCCESS) {
        return false;
    }
    if (!create_compute_pipeline(
            vk, e2e_scratch_post_marker_spv_words, e2e_scratch_post_marker_spv_size,
            vk->post_scratch_pl, &vk->post_scratch_pipe)) {
        fprintf(stderr, "[e2e] Failed to create scratch post-marker compute pipeline\n");
        return false;
    }

    /* Sentinel descriptor set layout & pipeline (bindings 0,1=in0/1, 2,3=out0/1, 6=status) */
    VkDescriptorSetLayoutBinding sent_binds[5];
    memset(sent_binds, 0, sizeof(sent_binds));
    sent_binds[0].binding = 0U;
    sent_binds[0].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    sent_binds[0].descriptorCount = 1U;
    sent_binds[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

    sent_binds[1].binding = 1U;
    sent_binds[1].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    sent_binds[1].descriptorCount = 1U;
    sent_binds[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

    sent_binds[2].binding = 2U;
    sent_binds[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    sent_binds[2].descriptorCount = 1U;
    sent_binds[2].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

    sent_binds[3].binding = 3U;
    sent_binds[3].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    sent_binds[3].descriptorCount = 1U;
    sent_binds[3].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

    sent_binds[4].binding = 6U; /* out_binding_base (2) + 4 */
    sent_binds[4].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    sent_binds[4].descriptorCount = 1U;
    sent_binds[4].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

    dslci.bindingCount = 5U;
    dslci.pBindings = sent_binds;
    if (vk->CreateDescriptorSetLayout(vk->device, &dslci, NULL, &vk->sent_dsl) != VK_SUCCESS) {
        return false;
    }

    VkPushConstantRange sent_pcr;
    sent_pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    sent_pcr.offset = 0U;
    sent_pcr.size = (vk->phys_props.limits.maxPushConstantsSize >=
                     (uint32_t)(sizeof(Fsr4AneSentinelHeader) + sizeof(Fsr4AneVkHandlesExt)))
                        ? (uint32_t)(sizeof(Fsr4AneSentinelHeader) + sizeof(Fsr4AneVkHandlesExt))
                        : (uint32_t)sizeof(Fsr4AneSentinelHeader);

    plci.pSetLayouts = &vk->sent_dsl;
    plci.pPushConstantRanges = &sent_pcr;
    if (vk->CreatePipelineLayout(vk->device, &plci, NULL, &vk->sent_pl) != VK_SUCCESS) {
        return false;
    }
    if (!create_compute_pipeline(
            vk, e2e_sentinel_noop_spv_words, e2e_sentinel_noop_spv_size, vk->sent_pl, &vk->sent_pipe)) {
        fprintf(stderr, "[e2e] Failed to create sentinel noop compute pipeline\n");
        return false;
    }

    /* Descriptor pool & sets */
    VkDescriptorPoolSize pool_sizes[3] = {
        { VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  2U },
        { VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  3U },
        { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 5U },
    };
    VkDescriptorPoolCreateInfo dpci;
    memset(&dpci, 0, sizeof(dpci));
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = 4U;
    dpci.poolSizeCount = 3U;
    dpci.pPoolSizes = pool_sizes;
    if (vk->CreateDescriptorPool(vk->device, &dpci, NULL, &vk->desc_pool) != VK_SUCCESS) {
        return false;
    }

    VkDescriptorSetLayout dsls[4] = { vk->pre_dsl, vk->sent_dsl, vk->post_dsl, vk->post_scratch_dsl };
    VkDescriptorSet dsets[4] = { VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE };
    VkDescriptorSetAllocateInfo dsai;
    memset(&dsai, 0, sizeof(dsai));
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = vk->desc_pool;
    dsai.descriptorSetCount = 4U;
    dsai.pSetLayouts = dsls;
    if (vk->AllocateDescriptorSets(vk->device, &dsai, dsets) != VK_SUCCESS) {
        return false;
    }
    vk->pre_ds = dsets[0];
    vk->sent_ds = dsets[1];
    vk->post_ds = dsets[2];
    vk->post_scratch_ds = dsets[3];

    /* Bind marker_buf to pre_ds[0] and post_marker_buf to post_ds[1] */
    VkDescriptorBufferInfo marker_bi = { .buffer = vk->marker_buf, .offset = 0U, .range = 16U };
    VkDescriptorBufferInfo post_marker_bi = { .buffer = vk->post_marker_buf, .offset = 0U, .range = 16U };
    VkWriteDescriptorSet w_init[2];
    memset(w_init, 0, sizeof(w_init));
    w_init[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w_init[0].dstSet = vk->pre_ds;
    w_init[0].dstBinding = 0U;
    w_init[0].descriptorCount = 1U;
    w_init[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    w_init[0].pBufferInfo = &marker_bi;

    w_init[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w_init[1].dstSet = vk->post_ds;
    w_init[1].dstBinding = 1U;
    w_init[1].descriptorCount = 1U;
    w_init[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    w_init[1].pBufferInfo = &post_marker_bi;
    vk->UpdateDescriptorSets(vk->device, 2U, w_init, 0U, NULL);

    return true;
}

static void vk_ctx_destroy(VkCtx *vk) {
    if (vk->device) {
        vk->DeviceWaitIdle(vk->device);
        if (vk->desc_pool) vk->DestroyDescriptorPool(vk->device, vk->desc_pool, NULL);
        if (vk->sent_pipe) vk->DestroyPipeline(vk->device, vk->sent_pipe, NULL);
        if (vk->sent_pl) vk->DestroyPipelineLayout(vk->device, vk->sent_pl, NULL);
        if (vk->sent_dsl) vk->DestroyDescriptorSetLayout(vk->device, vk->sent_dsl, NULL);
        if (vk->post_scratch_pipe) vk->DestroyPipeline(vk->device, vk->post_scratch_pipe, NULL);
        if (vk->post_scratch_pl) vk->DestroyPipelineLayout(vk->device, vk->post_scratch_pl, NULL);
        if (vk->post_scratch_dsl) vk->DestroyDescriptorSetLayout(vk->device, vk->post_scratch_dsl, NULL);
        if (vk->post_pipe) vk->DestroyPipeline(vk->device, vk->post_pipe, NULL);
        if (vk->post_pl) vk->DestroyPipelineLayout(vk->device, vk->post_pl, NULL);
        if (vk->post_dsl) vk->DestroyDescriptorSetLayout(vk->device, vk->post_dsl, NULL);
        if (vk->pre_pipe) vk->DestroyPipeline(vk->device, vk->pre_pipe, NULL);
        if (vk->pre_pl) vk->DestroyPipelineLayout(vk->device, vk->pre_pl, NULL);
        if (vk->pre_dsl) vk->DestroyDescriptorSetLayout(vk->device, vk->pre_dsl, NULL);
        if (vk->status_buf) vk->DestroyBuffer(vk->device, vk->status_buf, NULL);
        if (vk->status_mem) vk->FreeMemory(vk->device, vk->status_mem, NULL);
        if (vk->post_marker_buf) vk->DestroyBuffer(vk->device, vk->post_marker_buf, NULL);
        if (vk->post_marker_mem) vk->FreeMemory(vk->device, vk->post_marker_mem, NULL);
        if (vk->marker_buf) vk->DestroyBuffer(vk->device, vk->marker_buf, NULL);
        if (vk->marker_mem) vk->FreeMemory(vk->device, vk->marker_mem, NULL);
        if (vk->fence) vk->DestroyFence(vk->device, vk->fence, NULL);
        if (vk->cmd_pool) vk->DestroyCommandPool(vk->device, vk->cmd_pool, NULL);
        vk->DestroyDevice(vk->device, NULL);
    }
    if (vk->instance) {
        vk->DestroyInstance(vk->instance, NULL);
    }
    if (vk->libvulkan) {
        dlclose(vk->libvulkan);
    }
    memset(vk, 0, sizeof(*vk));
}

/* -------------------------------------------------------------------------
 * Per-Resolution Frame Resource Lifecycle
 * ------------------------------------------------------------------------- */

static void frame_resources_destroy(VkCtx *vk, FrameResources *fr) {
    if (!fr) {
        return;
    }
    for (int i = 0; i < 2; ++i) {
        if (fr->in_view[i]) vk->DestroyImageView(vk->device, fr->in_view[i], NULL);
        if (fr->in_img[i]) vk->DestroyImage(vk->device, fr->in_img[i], NULL);
        if (fr->in_mem[i]) vk->FreeMemory(vk->device, fr->in_mem[i], NULL);
        if (fr->out_view[i]) vk->DestroyImageView(vk->device, fr->out_view[i], NULL);
        if (fr->out_img[i]) vk->DestroyImage(vk->device, fr->out_img[i], NULL);
        if (fr->out_mem[i]) vk->FreeMemory(vk->device, fr->out_mem[i], NULL);
        if (fr->in_stage[i]) vk->DestroyBuffer(vk->device, fr->in_stage[i], NULL);
        if (fr->in_stage_mem[i]) vk->FreeMemory(vk->device, fr->in_stage_mem[i], NULL);
        if (fr->out_stage[i]) vk->DestroyBuffer(vk->device, fr->out_stage[i], NULL);
        if (fr->out_stage_mem[i]) vk->FreeMemory(vk->device, fr->out_stage_mem[i], NULL);
    }
    memset(fr, 0, sizeof(*fr));
}

static bool frame_resources_create(
    VkCtx *vk,
    uint32_t width,
    uint32_t height,
    const uint16_t *input_nchw_7,
    FrameResources *fr)
{
    memset(fr, 0, sizeof(*fr));
    fr->width = width;
    fr->height = height;
    fr->rgba_bytes = (VkDeviceSize)width * (VkDeviceSize)height * 8ULL;

    for (int i = 0; i < 2; ++i) {
        if (!create_rgba16f_image(
                vk, width, height,
                VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                &fr->in_img[i], &fr->in_mem[i], &fr->in_view[i])) {
            fprintf(stderr, "[e2e] Failed to create in%d image (%ux%u)\n", i, width, height);
            goto fail;
        }
        if (!create_rgba16f_image(
                vk, width, height,
                VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                &fr->out_img[i], &fr->out_mem[i], &fr->out_view[i])) {
            fprintf(stderr, "[e2e] Failed to create out%d image (%ux%u)\n", i, width, height);
            goto fail;
        }
        if (!create_buffer(
                vk, fr->rgba_bytes,
                VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                &fr->in_stage[i], &fr->in_stage_mem[i], &fr->in_stage_coherent[i])) {
            fprintf(stderr, "[e2e] Failed to create in_stage%d\n", i);
            goto fail;
        }
        if (!create_buffer(
                vk, fr->rgba_bytes,
                VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                &fr->out_stage[i], &fr->out_stage_mem[i], &fr->out_stage_coherent[i])) {
            fprintf(stderr, "[e2e] Failed to create out_stage%d\n", i);
            goto fail;
        }
    }

    /* Pack [7, H, W] FP16 into RGBA16F in0 (ch 0..3) and in1 (ch 4..6, 0) */
    size_t pixels = (size_t)width * (size_t)height;
    uint16_t *rgba0 = (uint16_t *)malloc(pixels * 4U * sizeof(uint16_t));
    uint16_t *rgba1 = (uint16_t *)malloc(pixels * 4U * sizeof(uint16_t));
    if (!rgba0 || !rgba1) {
        free(rgba0);
        free(rgba1);
        goto fail;
    }
    for (size_t p = 0; p < pixels; ++p) {
        rgba0[p * 4U + 0U] = input_nchw_7[0U * pixels + p];
        rgba0[p * 4U + 1U] = input_nchw_7[1U * pixels + p];
        rgba0[p * 4U + 2U] = input_nchw_7[2U * pixels + p];
        rgba0[p * 4U + 3U] = input_nchw_7[3U * pixels + p];
        rgba1[p * 4U + 0U] = input_nchw_7[4U * pixels + p];
        rgba1[p * 4U + 1U] = input_nchw_7[5U * pixels + p];
        rgba1[p * 4U + 2U] = input_nchw_7[6U * pixels + p];
        rgba1[p * 4U + 3U] = 0U;
    }
    bool ok0 = write_host_memory(vk, fr->in_stage_mem[0], fr->in_stage_coherent[0], rgba0, fr->rgba_bytes);
    bool ok1 = write_host_memory(vk, fr->in_stage_mem[1], fr->in_stage_coherent[1], rgba1, fr->rgba_bytes);
    free(rgba0);
    free(rgba1);
    if (!ok0 || !ok1) {
        goto fail;
    }

    /* Upload in0/in1 and clear out0/out1, transitioning to SHADER_READ_ONLY_OPTIMAL / GENERAL */
    vk->ResetCommandBuffer(vk->cmd_upload, 0);
    VkCommandBufferBeginInfo bi;
    memset(&bi, 0, sizeof(bi));
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vk->BeginCommandBuffer(vk->cmd_upload, &bi) != VK_SUCCESS) {
        goto fail;
    }

    VkBufferImageCopy region;
    memset(&region, 0, sizeof(region));
    region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    region.imageSubresource.layerCount = 1U;
    region.imageExtent.width = width;
    region.imageExtent.height = height;
    region.imageExtent.depth = 1U;

    VkClearColorValue zero_col;
    memset(&zero_col, 0, sizeof(zero_col));
    VkImageSubresourceRange range;
    memset(&range, 0, sizeof(range));
    range.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    range.levelCount = 1U;
    range.layerCount = 1U;

    for (int i = 0; i < 2; ++i) {
        cmd_image_barrier(
            vk, vk->cmd_upload, fr->in_img[i],
            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            0, VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
        vk->CmdCopyBufferToImage(
            vk->cmd_upload, fr->in_stage[i], fr->in_img[i],
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1U, &region);
        cmd_image_barrier(
            vk, vk->cmd_upload, fr->in_img[i],
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

        cmd_image_barrier(
            vk, vk->cmd_upload, fr->out_img[i],
            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            0, VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
        vk->CmdClearColorImage(
            vk->cmd_upload, fr->out_img[i],
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero_col, 1U, &range);
        cmd_image_barrier(
            vk, vk->cmd_upload, fr->out_img[i],
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
            VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    }

    if (vk->EndCommandBuffer(vk->cmd_upload) != VK_SUCCESS) {
        goto fail;
    }

    vk->ResetFences(vk->device, 1U, &vk->fence);
    VkSubmitInfo si;
    memset(&si, 0, sizeof(si));
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1U;
    si.pCommandBuffers = &vk->cmd_upload;
    if (vk->QueueSubmit(vk->queue, 1U, &si, vk->fence) != VK_SUCCESS ||
        vk->WaitForFences(vk->device, 1U, &vk->fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
        goto fail;
    }

    /* Update sentinel descriptor set with current resolution views + status SSBO */
    VkDescriptorImageInfo in_di[2] = {
        { VK_NULL_HANDLE, fr->in_view[0], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
        { VK_NULL_HANDLE, fr->in_view[1], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
    };
    VkDescriptorImageInfo out_di[2] = {
        { VK_NULL_HANDLE, fr->out_view[0], VK_IMAGE_LAYOUT_GENERAL },
        { VK_NULL_HANDLE, fr->out_view[1], VK_IMAGE_LAYOUT_GENERAL },
    };
    VkDescriptorBufferInfo stat_bi = { .buffer = vk->status_buf, .offset = 0U, .range = 16U };

    VkWriteDescriptorSet writes[5];
    memset(writes, 0, sizeof(writes));
    for (int i = 0; i < 2; ++i) {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = vk->sent_ds;
        writes[i].dstBinding = (uint32_t)i;
        writes[i].descriptorCount = 1U;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        writes[i].pImageInfo = &in_di[i];
    }
    for (int i = 0; i < 2; ++i) {
        writes[2 + i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[2 + i].dstSet = vk->sent_ds;
        writes[2 + i].dstBinding = (uint32_t)(2 + i);
        writes[2 + i].descriptorCount = 1U;
        writes[2 + i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        writes[2 + i].pImageInfo = &out_di[i];
    }
    writes[4].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[4].dstSet = vk->sent_ds;
    writes[4].dstBinding = 6U;
    writes[4].descriptorCount = 1U;
    writes[4].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[4].pBufferInfo = &stat_bi;

    VkWriteDescriptorSet w_post_img;
    memset(&w_post_img, 0, sizeof(w_post_img));
    w_post_img.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w_post_img.dstSet = vk->post_ds;
    w_post_img.dstBinding = 0U;
    w_post_img.descriptorCount = 1U;
    w_post_img.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    w_post_img.pImageInfo = &out_di[0];

    vk->UpdateDescriptorSets(vk->device, 5U, writes, 0U, NULL);
    vk->UpdateDescriptorSets(vk->device, 1U, &w_post_img, 0U, NULL);
    return true;

fail:
    frame_resources_destroy(vk, fr);
    return false;
}

/* -------------------------------------------------------------------------
 * Frame Recording, Submission & Verification
 * ------------------------------------------------------------------------- */

static bool clear_output_images(VkCtx *vk, const FrameResources *fr) {
    vk->ResetCommandBuffer(vk->cmd_upload, 0);
    VkCommandBufferBeginInfo bi;
    memset(&bi, 0, sizeof(bi));
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vk->BeginCommandBuffer(vk->cmd_upload, &bi) != VK_SUCCESS) {
        return false;
    }

    VkClearColorValue zero_col;
    memset(&zero_col, 0, sizeof(zero_col));
    VkImageSubresourceRange range;
    memset(&range, 0, sizeof(range));
    range.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    range.levelCount = 1U;
    range.layerCount = 1U;

    for (int i = 0; i < 2; ++i) {
        cmd_image_barrier(
            vk, vk->cmd_upload, fr->out_img[i],
            VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_MEMORY_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
        vk->CmdClearColorImage(
            vk->cmd_upload, fr->out_img[i],
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero_col, 1U, &range);
        cmd_image_barrier(
            vk, vk->cmd_upload, fr->out_img[i],
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
            VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    }

    if (vk->EndCommandBuffer(vk->cmd_upload) != VK_SUCCESS) {
        return false;
    }
    vk->ResetFences(vk->device, 1U, &vk->fence);
    VkSubmitInfo si;
    memset(&si, 0, sizeof(si));
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1U;
    si.pCommandBuffers = &vk->cmd_upload;
    return vk->QueueSubmit(vk->queue, 1U, &si, vk->fence) == VK_SUCCESS &&
           vk->WaitForFences(vk->device, 1U, &vk->fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS;
}

static Fsr4AneSentinelHeader make_sentinel_header(
    const E2eOptions *opts, uint32_t width, uint32_t height, uint32_t frame_idx, uint32_t extra_flags)
{
    Fsr4AneSentinelHeader hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.mode = opts->mode;
    hdr.flags = (opts->layout_dcr ? FSR4_ANE_FLAG_LAYOUT_DCR : 0U) | extra_flags;
    hdr.width = width;
    hdr.height = height;
    hdr.in_channels = 7U;
    hdr.out_channels = 8U;
    hdr.model_hash_lo = (uint32_t)(opts->model_hash & 0xFFFFFFFFULL);
    hdr.model_hash_hi = (uint32_t)(opts->model_hash >> 32);
    hdr.in_set = 0U;
    hdr.in_binding_base = 0U;
    hdr.out_set = 0U;
    hdr.out_binding_base = 2U;
    hdr.frame_index = frame_idx;
    fsr4_ane_header_finalize(&hdr);
    return hdr;
}

static bool submit_cmdbufs(
    VkCtx *vk, const VkCommandBuffer *cbs, uint32_t count, bool use_submit2)
{
    vk->ResetFences(vk->device, 1U, &vk->fence);
    VkResult res = VK_ERROR_UNKNOWN;
    if (use_submit2) {
        if (!vk->QueueSubmit2 || !vk->has_sync2) {
            fprintf(stderr, "[e2e] vkQueueSubmit2 / synchronization2 not available on this device\n");
            return false;
        }
        VkCommandBufferSubmitInfo cbsi[4];
        memset(cbsi, 0, sizeof(cbsi));
        for (uint32_t i = 0; i < count && i < 4U; ++i) {
            cbsi[i].sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
            cbsi[i].commandBuffer = cbs[i];
        }
        VkSubmitInfo2 si2;
        memset(&si2, 0, sizeof(si2));
        si2.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
        si2.commandBufferInfoCount = count;
        si2.pCommandBufferInfos = cbsi;
        res = vk->QueueSubmit2(vk->queue, 1U, &si2, vk->fence);
    } else {
        VkSubmitInfo si;
        memset(&si, 0, sizeof(si));
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = count;
        si.pCommandBuffers = cbs;
        res = vk->QueueSubmit(vk->queue, 1U, &si, vk->fence);
    }
    if (res != VK_SUCCESS) {
        fprintf(stderr, "[e2e] QueueSubmit%s failed: %d\n", use_submit2 ? "2" : "", (int)res);
        return false;
    }
    res = vk->WaitForFences(vk->device, 1U, &vk->fence, VK_TRUE, UINT64_MAX);
    if (res != VK_SUCCESS) {
        fprintf(stderr, "[e2e] vkWaitForFences failed: %d\n", (int)res);
        return false;
    }
    return true;
}

static uint32_t run_probe_handshake(
    VkCtx *vk, const E2eOptions *opts, const FrameResources *fr, uint32_t *out_caps)
{
    if (out_caps) {
        *out_caps = 0U;
    }
    uint32_t zeros[4] = {0U, 0U, 0U, 0U};
    write_host_memory(vk, vk->status_mem, vk->status_coherent, zeros, sizeof(zeros));

    vk->ResetCommandBuffer(vk->cmd_frame, 0);
    VkCommandBufferBeginInfo bi;
    memset(&bi, 0, sizeof(bi));
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vk->BeginCommandBuffer(vk->cmd_frame, &bi) != VK_SUCCESS) {
        return 0U;
    }

    Fsr4AneSentinelHeader hdr =
        make_sentinel_header(opts, fr->width, fr->height, 1U, FSR4_ANE_FLAG_PROBE_ONLY);
    vk->CmdBindPipeline(vk->cmd_frame, VK_PIPELINE_BIND_POINT_COMPUTE, vk->sent_pipe);
    vk->CmdBindDescriptorSets(
        vk->cmd_frame, VK_PIPELINE_BIND_POINT_COMPUTE, vk->sent_pl, 0U, 1U, &vk->sent_ds, 0U, NULL);
    vk->CmdPushConstants(
        vk->cmd_frame, vk->sent_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0U, sizeof(hdr), &hdr);
    vk->CmdDispatch(vk->cmd_frame, 1U, 1U, 1U);
    cmd_memory_barrier(
        vk, vk->cmd_frame,
        VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_ACCESS_HOST_READ_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_HOST_BIT);

    if (vk->EndCommandBuffer(vk->cmd_frame) != VK_SUCCESS) {
        return 0U;
    }
    if (!submit_cmdbufs(vk, &vk->cmd_frame, 1U, false)) {
        return 0U;
    }

    uint32_t status_words[4] = {0};
    read_host_memory(vk, vk->status_mem, vk->status_coherent, status_words, sizeof(status_words));
    if (out_caps) {
        *out_caps = status_words[1];
    }
    return status_words[0];
}

typedef struct FrameRunResult {
    bool     pre_marker_ok;
    bool     intercepted;
    uint32_t marker_words[4];
    uint32_t status_words[4];
    size_t   nan_count;
    size_t   inf_count;
    size_t   nonzero_count;
    size_t   total_elems;
    double   min_val;
    double   max_val;
    double   mean_val;
    double   l2_norm;
    double   elapsed_ms;
} FrameRunResult;

static bool record_frame_and_post(
    VkCtx *vk,
    const E2eOptions *opts,
    const FrameResources *fr,
    uint32_t frame_idx,
    bool include_post_readback)
{
    /* cmd_frame: pre-sentinel clear + compute marker + barrier + sentinel dispatch */
    vk->ResetCommandBuffer(vk->cmd_frame, 0);
    VkCommandBufferBeginInfo bi;
    memset(&bi, 0, sizeof(bi));
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vk->BeginCommandBuffer(vk->cmd_frame, &bi) != VK_SUCCESS) {
        return false;
    }

    vk->CmdFillBuffer(vk->cmd_frame, vk->marker_buf, 0U, 16U, 0U);
    cmd_memory_barrier(
        vk, vk->cmd_frame,
        VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_WRITE_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

    uint32_t pre_pc[2] = { E2E_PRE_MARKER_BASE | (frame_idx & 0xFFU), frame_idx + 1U };
    vk->CmdBindPipeline(vk->cmd_frame, VK_PIPELINE_BIND_POINT_COMPUTE, vk->pre_pipe);
    vk->CmdBindDescriptorSets(
        vk->cmd_frame, VK_PIPELINE_BIND_POINT_COMPUTE, vk->pre_pl, 0U, 1U, &vk->pre_ds, 0U, NULL);
    vk->CmdPushConstants(
        vk->cmd_frame, vk->pre_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0U, sizeof(pre_pc), pre_pc);
    vk->CmdDispatch(vk->cmd_frame, 1U, 1U, 1U);

    cmd_memory_barrier(
        vk, vk->cmd_frame,
        VK_ACCESS_SHADER_WRITE_BIT,
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

    Fsr4AneSentinelHeader hdr = make_sentinel_header(opts, fr->width, fr->height, frame_idx, 0U);
    vk->CmdBindPipeline(vk->cmd_frame, VK_PIPELINE_BIND_POINT_COMPUTE, vk->sent_pipe);
    vk->CmdBindDescriptorSets(
        vk->cmd_frame, VK_PIPELINE_BIND_POINT_COMPUTE, vk->sent_pl, 0U, 1U, &vk->sent_ds, 0U, NULL);
    vk->CmdPushConstants(
        vk->cmd_frame, vk->sent_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0U, sizeof(hdr), &hdr);
    vk->CmdDispatch(vk->cmd_frame, 1U, 1U, 1U);

    if (vk->EndCommandBuffer(vk->cmd_frame) != VK_SUCCESS) {
        return false;
    }

    if (!include_post_readback) {
        return true;
    }

    /* cmd_post: post-sentinel readback of out0/out1 -> staging buffers + host visibility */
    vk->ResetCommandBuffer(vk->cmd_post, 0);
    if (vk->BeginCommandBuffer(vk->cmd_post, &bi) != VK_SUCCESS) {
        return false;
    }

    VkBufferImageCopy region;
    memset(&region, 0, sizeof(region));
    region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    region.imageSubresource.layerCount = 1U;
    region.imageExtent.width = fr->width;
    region.imageExtent.height = fr->height;
    region.imageExtent.depth = 1U;

    for (int i = 0; i < 2; ++i) {
        cmd_image_barrier(
            vk, vk->cmd_post, fr->out_img[i],
            VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
        vk->CmdCopyImageToBuffer(
            vk->cmd_post, fr->out_img[i], VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            fr->out_stage[i], 1U, &region);
        cmd_image_barrier(
            vk, vk->cmd_post, fr->out_img[i],
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
            VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    }

    cmd_memory_barrier(
        vk, vk->cmd_post,
        VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        VK_ACCESS_HOST_READ_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_HOST_BIT);

    return vk->EndCommandBuffer(vk->cmd_post) == VK_SUCCESS;
}

static bool execute_verified_frame(
    VkCtx *vk,
    const E2eOptions *opts,
    const FrameResources *fr,
    uint32_t frame_idx,
    bool use_submit2,
    uint16_t *out_nchw_8,
    FrameRunResult *res_out)
{
    memset(res_out, 0, sizeof(*res_out));

    /* Reset marker, status SSBO, and output images so stale data cannot mask failures */
    uint32_t zeros[4] = {0U, 0U, 0U, 0U};
    if (!write_host_memory(vk, vk->marker_mem, vk->marker_coherent, zeros, sizeof(zeros)) ||
        !write_host_memory(vk, vk->status_mem, vk->status_coherent, zeros, sizeof(zeros)) ||
        !clear_output_images(vk, fr)) {
        return false;
    }

    if (!record_frame_and_post(vk, opts, fr, frame_idx, true)) {
        return false;
    }

    VkCommandBuffer cbs[2] = { vk->cmd_frame, vk->cmd_post };
    double t0 = now_ms();
    bool sub_ok = submit_cmdbufs(vk, cbs, 2U, use_submit2);
    double t1 = now_ms();
    res_out->elapsed_ms = t1 - t0;
    if (!sub_ok) {
        return false;
    }

    read_host_memory(vk, vk->marker_mem, vk->marker_coherent, res_out->marker_words, sizeof(res_out->marker_words));
    read_host_memory(vk, vk->status_mem, vk->status_coherent, res_out->status_words, sizeof(res_out->status_words));

    uint32_t expected_tag = E2E_PRE_MARKER_BASE | (frame_idx & 0xFFU);
    uint32_t expected_seq = frame_idx + 1U;
    res_out->pre_marker_ok =
        (res_out->marker_words[0] == expected_tag) &&
        (res_out->marker_words[1] == expected_seq) &&
        (res_out->marker_words[2] == (expected_tag ^ expected_seq)) &&
        (res_out->marker_words[3] == E2E_PRE_MARKER_MAGIC3);
    res_out->intercepted = (res_out->status_words[0] != E2E_FALLTHROUGH_SENTINEL);

    /* Unpack RGBA16F out0/out1 staging buffers into [8, H, W] FP16 and compute stats */
    size_t pixels = (size_t)fr->width * (size_t)fr->height;
    uint16_t *rgba0 = (uint16_t *)malloc((size_t)fr->rgba_bytes);
    uint16_t *rgba1 = (uint16_t *)malloc((size_t)fr->rgba_bytes);
    if (!rgba0 || !rgba1) {
        free(rgba0);
        free(rgba1);
        return false;
    }
    read_host_memory(vk, fr->out_stage_mem[0], fr->out_stage_coherent[0], rgba0, fr->rgba_bytes);
    read_host_memory(vk, fr->out_stage_mem[1], fr->out_stage_coherent[1], rgba1, fr->rgba_bytes);

    res_out->total_elems = 8U * pixels;
    double min_v = 1e30;
    double max_v = -1e30;
    double sum_v = 0.0;
    double sum_sq = 0.0;

    for (size_t p = 0; p < pixels; ++p) {
        uint16_t vals[8] = {
            rgba0[p * 4U + 0U], rgba0[p * 4U + 1U], rgba0[p * 4U + 2U], rgba0[p * 4U + 3U],
            rgba1[p * 4U + 0U], rgba1[p * 4U + 1U], rgba1[p * 4U + 2U], rgba1[p * 4U + 3U],
        };
        for (size_t c = 0; c < 8U; ++c) {
            uint16_t h = vals[c];
            if (out_nchw_8) {
                out_nchw_8[c * pixels + p] = h;
            }
            if (f16_is_nan(h)) {
                res_out->nan_count++;
            } else if (f16_is_inf(h)) {
                res_out->inf_count++;
            } else {
                float fv = f16_to_f32(h);
                if ((h & 0x7FFFU) != 0U) {
                    res_out->nonzero_count++;
                }
                if ((double)fv < min_v) min_v = (double)fv;
                if ((double)fv > max_v) max_v = (double)fv;
                sum_v += (double)fv;
                sum_sq += (double)fv * (double)fv;
            }
        }
    }

    free(rgba0);
    free(rgba1);

    size_t finite_count = res_out->total_elems - res_out->nan_count - res_out->inf_count;
    res_out->min_val = (finite_count > 0U) ? min_v : 0.0;
    res_out->max_val = (finite_count > 0U) ? max_v : 0.0;
    res_out->mean_val = (finite_count > 0U) ? (sum_v / (double)finite_count) : 0.0;
    res_out->l2_norm = simple_sqrt(sum_sq);
    return true;
}

static bool frame_result_passed(const FrameRunResult *r) {
    return r->pre_marker_ok &&
           r->intercepted &&
           r->nan_count == 0U &&
           r->inf_count == 0U &&
           r->nonzero_count > 0U;
}

static void print_frame_result(const char *label, uint32_t w, uint32_t h, const FrameRunResult *r) {
    printf("[%s] %ux%u (%.2f ms): pre_marker=%s (0x%08X/%u) intercept=%s (status=0x%08X) "
           "finite=%s (nan=%zu inf=%zu) nonzero=%zu/%zu min=%.5f max=%.5f mean=%.5f l2=%.4f -> %s\n",
           label, w, h, r->elapsed_ms,
           r->pre_marker_ok ? "OK" : "FAIL", r->marker_words[0], r->marker_words[1],
           r->intercepted ? "OK" : "FALLTHROUGH", r->status_words[0],
           (r->nan_count == 0U && r->inf_count == 0U) ? "OK" : "FAIL",
           r->nan_count, r->inf_count,
           r->nonzero_count, r->total_elems,
           r->min_val, r->max_val, r->mean_val, r->l2_norm,
           frame_result_passed(r) ? "PASS" : "FAIL");
}

static bool write_bin_file(const char *path, const void *data, size_t bytes) {
    FILE *f = fopen(path, "wb");
    if (!f) {
        fprintf(stderr, "[e2e] Failed to open %s for writing: %s\n", path, strerror(errno));
        return false;
    }
    size_t n = fwrite(data, 1U, bytes, f);
    int close_rc = fclose(f);
    if (n != bytes || close_rc != 0) {
        fprintf(stderr, "[e2e] Short write to %s (%zu/%zu bytes)\n", path, n, bytes);
        return false;
    }
    return true;
}

static bool load_input_tensor(
    const char *path, uint32_t width, uint32_t height, uint16_t *out_nchw_7)
{
    size_t want_bytes = 7U * (size_t)width * (size_t)height * sizeof(uint16_t);
    if (!path) {
        generate_deterministic_input(width, height, out_nchw_7);
        return true;
    }
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "[e2e] Failed to open --input-bin %s: %s\n", path, strerror(errno));
        return false;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return false;
    }
    long fsz = ftell(f);
    rewind(f);
    size_t alt_8ch_bytes = 8U * (size_t)width * (size_t)height * sizeof(uint16_t);
    if (fsz < 0 || ((size_t)fsz != want_bytes && (size_t)fsz != alt_8ch_bytes)) {
        fprintf(stderr, "[e2e] --input-bin %s size %ld != expected %zu (7ch FP16 %ux%u)\n",
                path, fsz, want_bytes, width, height);
        fclose(f);
        return false;
    }
    size_t n = fread(out_nchw_7, 1U, want_bytes, f);
    fclose(f);
    if (n != want_bytes) {
        fprintf(stderr, "[e2e] Short read from %s (%zu/%zu bytes)\n", path, n, want_bytes);
        return false;
    }
    return true;
}

/* -------------------------------------------------------------------------
 * Test Suites
 * ------------------------------------------------------------------------- */

static bool run_verify_intercept(
    VkCtx *vk, const E2eOptions *opts, const FrameResources *fr, uint32_t *frame_counter)
{
    size_t out_elems = 8U * (size_t)fr->width * (size_t)fr->height;
    uint16_t *out_buf = (uint16_t *)malloc(out_elems * sizeof(uint16_t));
    if (!out_buf) {
        return false;
    }

    FrameRunResult r;
    bool ok = execute_verified_frame(
        vk, opts, fr, (*frame_counter)++, opts->use_submit2, out_buf, &r);
    if (!ok) {
        fprintf(stderr, "[verify-intercept] Execution error\n");
        free(out_buf);
        return false;
    }
    print_frame_result("verify-intercept", fr->width, fr->height, &r);

    if (opts->dump_out_path) {
        if (write_bin_file(opts->dump_out_path, out_buf, out_elems * sizeof(uint16_t))) {
            printf("[verify-intercept] Dumped [8, %u, %u] FP16 output (%zu bytes) -> %s\n",
                   fr->height, fr->width, out_elems * sizeof(uint16_t), opts->dump_out_path);
        } else {
            ok = false;
        }
    }

    free(out_buf);
    return ok && frame_result_passed(&r);
}

static bool run_test_both_submits(
    VkCtx *vk, const E2eOptions *opts, const FrameResources *fr, uint32_t *frame_counter)
{
    size_t out_elems = 8U * (size_t)fr->width * (size_t)fr->height;
    uint16_t *out_v1 = (uint16_t *)malloc(out_elems * sizeof(uint16_t));
    uint16_t *out_v2 = (uint16_t *)malloc(out_elems * sizeof(uint16_t));
    if (!out_v1 || !out_v2) {
        free(out_v1);
        free(out_v2);
        return false;
    }

    FrameRunResult r1, r2;
    bool ok1 = execute_verified_frame(vk, opts, fr, (*frame_counter)++, false, out_v1, &r1);
    if (ok1) {
        print_frame_result("submit-v1", fr->width, fr->height, &r1);
    }

    bool ok2 = execute_verified_frame(vk, opts, fr, (*frame_counter)++, true, out_v2, &r2);
    if (ok2) {
        print_frame_result("submit-v2", fr->width, fr->height, &r2);
    }

    bool match_ok = false;
    if (ok1 && ok2) {
        size_t diff_bits = 0U;
        double max_abs_diff = 0.0;
        for (size_t i = 0; i < out_elems; ++i) {
            if (out_v1[i] != out_v2[i]) {
                diff_bits++;
                double d = (double)f16_to_f32(out_v1[i]) - (double)f16_to_f32(out_v2[i]);
                if (d < 0.0) d = -d;
                if (d > max_abs_diff) max_abs_diff = d;
            }
        }
        match_ok = (diff_bits == 0U);
        printf("[test-both-submits] v1 vs v2 comparison: mismatched_f16=%zu/%zu max_abs_diff=%.6g -> %s\n",
               diff_bits, out_elems, max_abs_diff, match_ok ? "PASS" : "FAIL");
    }

    free(out_v1);
    free(out_v2);
    return ok1 && ok2 && frame_result_passed(&r1) && frame_result_passed(&r2) && match_ok;
}

static bool run_test_mid_split(
    VkCtx *vk, const E2eOptions *opts, const FrameResources *fr, uint32_t *frame_counter)
{
    bool all_ok = true;
    int passes = vk->has_sync2 ? 2 : 1;

    for (int p = 0; p < passes; ++p) {
        bool use_submit2 = (p == 1);
        uint32_t frame_idx = (*frame_counter)++;
        uint32_t zeros[4] = {0U, 0U, 0U, 0U};

        if (!write_host_memory(vk, vk->marker_mem, vk->marker_coherent, zeros, sizeof(zeros)) ||
            !write_host_memory(vk, vk->post_marker_mem, vk->post_marker_coherent, zeros, sizeof(zeros)) ||
            !write_host_memory(vk, vk->status_mem, vk->status_coherent, zeros, sizeof(zeros)) ||
            !clear_output_images(vk, fr)) {
            return false;
        }

        /* Record pre-marker -> sentinel -> post-marker ALL IN ONE primary VkCommandBuffer */
        vk->ResetCommandBuffer(vk->cmd_frame, 0);
        VkCommandBufferBeginInfo bi;
        memset(&bi, 0, sizeof(bi));
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if (vk->BeginCommandBuffer(vk->cmd_frame, &bi) != VK_SUCCESS) {
            return false;
        }

        uint32_t pre_tag = E2E_PRE_MARKER_BASE | (frame_idx & 0xFFU);
        uint32_t pre_seq = frame_idx + 1U;
        uint32_t pre_pc[2] = { pre_tag, pre_seq };
        vk->CmdBindPipeline(vk->cmd_frame, VK_PIPELINE_BIND_POINT_COMPUTE, vk->pre_pipe);
        vk->CmdBindDescriptorSets(
            vk->cmd_frame, VK_PIPELINE_BIND_POINT_COMPUTE, vk->pre_pl, 0U, 1U, &vk->pre_ds, 0U, NULL);
        vk->CmdPushConstants(
            vk->cmd_frame, vk->pre_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0U, sizeof(pre_pc), pre_pc);
        vk->CmdDispatch(vk->cmd_frame, 1U, 1U, 1U);

        cmd_memory_barrier(
            vk, vk->cmd_frame,
            VK_ACCESS_SHADER_WRITE_BIT,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

        Fsr4AneSentinelHeader hdr = make_sentinel_header(opts, fr->width, fr->height, frame_idx, 0U);
        vk->CmdBindPipeline(vk->cmd_frame, VK_PIPELINE_BIND_POINT_COMPUTE, vk->sent_pipe);
        vk->CmdBindDescriptorSets(
            vk->cmd_frame, VK_PIPELINE_BIND_POINT_COMPUTE, vk->sent_pl, 0U, 1U, &vk->sent_ds, 0U, NULL);
        vk->CmdPushConstants(
            vk->cmd_frame, vk->sent_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0U, sizeof(hdr), &hdr);
        vk->CmdDispatch(vk->cmd_frame, 1U, 1U, 1U);

        /* Post-marker dispatch recorded AFTER sentinel in the SAME primary cmdbuf! */
        uint32_t post_tag = E2E_POST_MARKER_BASE | (frame_idx & 0xFFU);
        uint32_t post_pc[2] = { post_tag, pre_seq };
        vk->CmdBindPipeline(vk->cmd_frame, VK_PIPELINE_BIND_POINT_COMPUTE, vk->post_pipe);
        vk->CmdBindDescriptorSets(
            vk->cmd_frame, VK_PIPELINE_BIND_POINT_COMPUTE, vk->post_pl, 0U, 1U, &vk->post_ds, 0U, NULL);
        vk->CmdPushConstants(
            vk->cmd_frame, vk->post_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0U, sizeof(post_pc), post_pc);
        vk->CmdDispatch(vk->cmd_frame, 1U, 1U, 1U);

        cmd_memory_barrier(
            vk, vk->cmd_frame,
            VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_ACCESS_HOST_READ_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_HOST_BIT);

        if (vk->EndCommandBuffer(vk->cmd_frame) != VK_SUCCESS) {
            return false;
        }

        double t0 = now_ms();
        bool sub_ok = submit_cmdbufs(vk, &vk->cmd_frame, 1U, use_submit2);
        double t1 = now_ms();
        if (!sub_ok) {
            return false;
        }

        uint32_t marker_words[4] = {0};
        uint32_t post_words[4] = {0};
        uint32_t status_words[4] = {0};
        read_host_memory(vk, vk->marker_mem, vk->marker_coherent, marker_words, sizeof(marker_words));
        read_host_memory(vk, vk->post_marker_mem, vk->post_marker_coherent, post_words, sizeof(post_words));
        read_host_memory(vk, vk->status_mem, vk->status_coherent, status_words, sizeof(status_words));

        bool pre_ok = (marker_words[0] == pre_tag &&
                       marker_words[1] == pre_seq &&
                       marker_words[2] == (pre_tag ^ pre_seq) &&
                       marker_words[3] == E2E_PRE_MARKER_MAGIC3);
        bool ane_ok = (status_words[0] == FSR4_ANE_STATUS_LAYER_OK &&
                       (status_words[1] & FSR4_ANE_CAP_MID_CMDBUF_SPLIT) != 0U &&
                       status_words[2] == frame_idx);
        bool post_ok = (post_words[0] == post_tag &&
                        post_words[1] > 0U &&
                        post_words[3] == E2E_POST_MARKER_MAGIC3);
        bool pass_ok = pre_ok && ane_ok && post_ok;
        if (!pass_ok) {
            all_ok = false;
        }

        printf("[mid-split-%s] %ux%u (%.2f ms): pre=%s (0x%08X) ane=%s (status=0x%08X caps=0x%X frame=%u) "
               "post=%s (tag=0x%08X nonzero_px=%u hash=0x%08X magic=0x%08X) -> %s\n",
               use_submit2 ? "v2" : "v1", fr->width, fr->height, t1 - t0,
               pre_ok ? "OK" : "FAIL", marker_words[0],
               ane_ok ? "OK" : "FAIL", status_words[0], status_words[1], status_words[2],
               post_ok ? "OK" : "FAIL", post_words[0], post_words[1], post_words[2], post_words[3],
               pass_ok ? "PASS" : "FAIL");
    }

    return all_ok;
}

static bool run_test_resize(
    VkCtx *vk, const E2eOptions *opts, FrameResources *fr_a, uint32_t *frame_counter)
{
    uint32_t wa = fr_a->width;
    uint32_t ha = fr_a->height;
    uint32_t wb = opts->resize_width;
    uint32_t hb = opts->resize_height;

    if (wa == wb && ha == hb) {
        fprintf(stderr, "[test-resize] resize resolution %ux%u equals base %ux%u; choose distinct --resize-width/--resize-height\n",
                wb, hb, wa, ha);
        return false;
    }

    size_t elems_a = 8U * (size_t)wa * (size_t)ha;
    uint16_t *out_a1 = (uint16_t *)malloc(elems_a * sizeof(uint16_t));
    uint16_t *out_a2 = (uint16_t *)malloc(elems_a * sizeof(uint16_t));
    uint16_t *in_b = (uint16_t *)malloc(7U * (size_t)wb * (size_t)hb * sizeof(uint16_t));
    uint16_t *in_a = (uint16_t *)malloc(7U * (size_t)wa * (size_t)ha * sizeof(uint16_t));
    if (!out_a1 || !out_a2 || !in_b || !in_a) {
        free(out_a1); free(out_a2); free(in_b); free(in_a);
        return false;
    }

    /* Step 1: Run at resolution A */
    FrameRunResult ra1;
    bool ok = execute_verified_frame(vk, opts, fr_a, (*frame_counter)++, opts->use_submit2, out_a1, &ra1);
    if (ok) {
        print_frame_result("resize-1-base", wa, ha, &ra1);
        ok = frame_result_passed(&ra1);
    }

    /* Step 2: Tear down A, create B, run at resolution B */
    vk->DeviceWaitIdle(vk->device);
    frame_resources_destroy(vk, fr_a);

    FrameResources fr_b;
    memset(&fr_b, 0, sizeof(fr_b));
    if (ok) {
        generate_deterministic_input(wb, hb, in_b);
        ok = frame_resources_create(vk, wb, hb, in_b, &fr_b);
        if (ok) {
            FrameRunResult rb;
            ok = execute_verified_frame(vk, opts, &fr_b, (*frame_counter)++, opts->use_submit2, NULL, &rb);
            if (ok) {
                print_frame_result("resize-2-alt", wb, hb, &rb);
                ok = frame_result_passed(&rb);
            }
        }
    }

    /* Step 3: Tear down B, recreate A, run again and verify bit-exact match with Step 1 */
    vk->DeviceWaitIdle(vk->device);
    frame_resources_destroy(vk, &fr_b);

    if (!load_input_tensor(opts->input_bin_path, wa, ha, in_a) ||
        !frame_resources_create(vk, wa, ha, in_a, fr_a)) {
        fprintf(stderr, "[test-resize] Failed to restore base resources %ux%u\n", wa, ha);
        ok = false;
    } else if (ok) {
        FrameRunResult ra2;
        ok = execute_verified_frame(vk, opts, fr_a, (*frame_counter)++, opts->use_submit2, out_a2, &ra2);
        if (ok) {
            print_frame_result("resize-3-back", wa, ha, &ra2);
            size_t diff_bits = 0U;
            for (size_t i = 0; i < elems_a; ++i) {
                if (out_a1[i] != out_a2[i]) {
                    diff_bits++;
                }
            }
            bool match = (diff_bits == 0U);
            printf("[test-resize] base-before vs base-after reload: mismatched_f16=%zu/%zu -> %s\n",
                   diff_bits, elems_a, match ? "PASS" : "FAIL");
            ok = frame_result_passed(&ra2) && match;
        }
    }

    free(out_a1);
    free(out_a2);
    free(in_b);
    free(in_a);
    return ok;
}

static bool run_bench(
    VkCtx *vk, const E2eOptions *opts, const FrameResources *fr, uint32_t *frame_counter)
{
    uint32_t warmup = opts->warmup;
    uint32_t iters = opts->iters;
    if (iters == 0U) {
        iters = 1U;
    }

    double *samples = (double *)malloc(iters * sizeof(double));
    if (!samples) {
        return false;
    }

    uint32_t zeros[4] = {0U, 0U, 0U, 0U};
    write_host_memory(vk, vk->status_mem, vk->status_coherent, zeros, sizeof(zeros));

    /* Warmup iterations (pre-marker + sentinel -> pack + ANE + unpack, no CPU staging copy) */
    for (uint32_t i = 0; i < warmup; ++i) {
        if (!record_frame_and_post(vk, opts, fr, (*frame_counter)++, false) ||
            !submit_cmdbufs(vk, &vk->cmd_frame, 1U, opts->use_submit2)) {
            free(samples);
            return false;
        }
    }

    /* Timed steady-state iterations */
    uint32_t last_frame = 0U;
    for (uint32_t i = 0; i < iters; ++i) {
        last_frame = (*frame_counter)++;
        if (!record_frame_and_post(vk, opts, fr, last_frame, false)) {
            free(samples);
            return false;
        }
        double t0 = now_ms();
        bool ok = submit_cmdbufs(vk, &vk->cmd_frame, 1U, opts->use_submit2);
        double t1 = now_ms();
        if (!ok) {
            free(samples);
            return false;
        }
        samples[i] = t1 - t0;
    }

    /* Post-bench verification that every iteration intercepted cleanly & pre-marker ran */
    uint32_t status_words[4] = {0};
    uint32_t marker_words[4] = {0};
    read_host_memory(vk, vk->status_mem, vk->status_coherent, status_words, sizeof(status_words));
    read_host_memory(vk, vk->marker_mem, vk->marker_coherent, marker_words, sizeof(marker_words));
    bool intercepted = (status_words[0] != E2E_FALLTHROUGH_SENTINEL);
    bool pre_ok = (marker_words[0] == (E2E_PRE_MARKER_BASE | (last_frame & 0xFFU)));

    double sum = 0.0;
    for (uint32_t i = 0; i < iters; ++i) {
        sum += samples[i];
    }
    qsort(samples, iters, sizeof(double), cmp_double);

    double min_ms  = samples[0];
    double p50_ms  = samples[(size_t)(0.50 * (double)(iters - 1U))];
    double mean_ms = sum / (double)iters;
    double p95_ms  = samples[(size_t)(0.95 * (double)(iters - 1U))];
    double p99_ms  = samples[(size_t)(0.99 * (double)(iters - 1U))];
    double max_ms  = samples[iters - 1U];

    printf("[bench] %ux%u (%s, warmup=%u, iters=%u): "
           "min=%.3f ms  p50=%.3f ms  mean=%.3f ms  p95=%.3f ms  p99=%.3f ms  max=%.3f ms  "
           "(%.1f fps)  intercept=%s  pre_marker=%s -> %s\n",
           fr->width, fr->height,
           opts->use_submit2 ? "vkQueueSubmit2" : "vkQueueSubmit",
           warmup, iters,
           min_ms, p50_ms, mean_ms, p95_ms, p99_ms, max_ms,
           (mean_ms > 0.0) ? (1000.0 / mean_ms) : 0.0,
           intercepted ? "OK" : "FALLTHROUGH",
           pre_ok ? "OK" : "FAIL",
           (intercepted && pre_ok) ? "PASS" : "FAIL");

    free(samples);
    return intercepted && pre_ok;
}

/* -------------------------------------------------------------------------
 * Real-Game ScratchBuffer Post-Stem Suite (--scratch-mode)
 * ------------------------------------------------------------------------- */

typedef struct ScratchResources {
    uint32_t       out_w;
    uint32_t       out_h;
    uint32_t       s1_w;
    uint32_t       s1_h;
    uint32_t       pad_x;
    uint32_t       pad_y;
    uint32_t       row_stride_bytes;
    VkDeviceSize   in_offset;
    VkDeviceSize   out_offset;
    VkDeviceSize   slice_bytes;
    VkDeviceSize   total_bytes;

    VkBuffer       scratch_buf;
    VkDeviceMemory scratch_mem;
    bool           scratch_coherent;

    VkBuffer       stage_buf;
    VkDeviceMemory stage_mem;
    bool           stage_coherent;
} ScratchResources;

static void scratch_resources_destroy(VkCtx *vk, ScratchResources *sr) {
    if (!sr) {
        return;
    }
    if (sr->stage_buf) vk->DestroyBuffer(vk->device, sr->stage_buf, NULL);
    if (sr->stage_mem) vk->FreeMemory(vk->device, sr->stage_mem, NULL);
    if (sr->scratch_buf) vk->DestroyBuffer(vk->device, sr->scratch_buf, NULL);
    if (sr->scratch_mem) vk->FreeMemory(vk->device, sr->scratch_mem, NULL);
    memset(sr, 0, sizeof(*sr));
}

static bool scratch_resources_create(
    VkCtx *vk, uint32_t out_w, uint32_t out_h, ScratchResources *sr)
{
    memset(sr, 0, sizeof(*sr));
    sr->out_w = out_w;
    sr->out_h = out_h;
    sr->s1_w = out_w / 2U;
    sr->s1_h = out_h / 2U;
    sr->pad_x = 1U;
    sr->pad_y = 1U;
    sr->row_stride_bytes = (sr->s1_w <= 1920U) ? 30752U : 61472U;
    sr->in_offset = 0ULL;

    VkDeviceSize min_slice = (VkDeviceSize)(sr->s1_h + 2U * sr->pad_y + 1U) * (VkDeviceSize)sr->row_stride_bytes;
    sr->slice_bytes = (min_slice > 33273664ULL) ? min_slice : 33273664ULL;
    sr->out_offset = (sr->slice_bytes <= 66547328ULL) ? 66547328ULL : sr->slice_bytes;
    sr->total_bytes = sr->out_offset + sr->slice_bytes;

    if (!create_buffer(
            vk, sr->total_bytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0U,
            &sr->scratch_buf, &sr->scratch_mem, &sr->scratch_coherent)) {
        fprintf(stderr, "[scratch-e2e] Failed to allocate %.1f MiB ScratchBuffer\n",
                (double)sr->total_bytes / (1024.0 * 1024.0));
        goto fail;
    }

    if (!create_buffer(
            vk, sr->slice_bytes,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            &sr->stage_buf, &sr->stage_mem, &sr->stage_coherent)) {
        fprintf(stderr, "[scratch-e2e] Failed to allocate staging buffer\n");
        goto fail;
    }

    /* Fill deterministic FP8 E4M3FN post-stem activations [s1_h, s1_w, 16] with 1-px zero borders */
    uint8_t *host_in = (uint8_t *)calloc(1U, (size_t)sr->slice_bytes);
    if (!host_in) {
        goto fail;
    }
    for (uint32_t y = 0U; y < sr->s1_h; ++y) {
        size_t row_off = (size_t)(y + sr->pad_y) * (size_t)sr->row_stride_bytes;
        uint32_t y_hash = y * 668265263U;
        for (uint32_t x = 0U; x < sr->s1_w; ++x) {
            size_t px_off = row_off + (size_t)(x + sr->pad_x) * 16U;
            for (uint32_t c = 0U; c < 16U; ++c) {
                uint32_t hv = (x * 374761393U) ^ y_hash ^ (c * 2246822519U) ^ 0x9E3779B9U;
                hv = (hv ^ (hv >> 13)) * 1274126177U;
                hv = hv ^ (hv >> 16);
                int32_t k = ((int32_t)(hv & 1023U) - 512) +
                            4 * (int32_t)(((x & 31U) + (y & 31U) + c * 3U) & 63U);
                float val = (float)k * (1.0f / 1024.0f);
                host_in[px_off + c] = f32_to_fp8_e4m3fn(val);
            }
        }
    }

    bool wr_ok = write_host_memory(vk, sr->stage_mem, sr->stage_coherent, host_in, sr->slice_bytes);
    free(host_in);
    if (!wr_ok) {
        goto fail;
    }

    /* Upload input slice to scratch_buf + in_offset */
    vk->ResetCommandBuffer(vk->cmd_upload, 0U);
    VkCommandBufferBeginInfo bi;
    memset(&bi, 0, sizeof(bi));
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vk->BeginCommandBuffer(vk->cmd_upload, &bi) != VK_SUCCESS) {
        goto fail;
    }
    VkBufferCopy cp = { .srcOffset = 0U, .dstOffset = sr->in_offset, .size = sr->slice_bytes };
    vk->CmdCopyBuffer(vk->cmd_upload, sr->stage_buf, sr->scratch_buf, 1U, &cp);
    cmd_memory_barrier(
        vk, vk->cmd_upload,
        VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    if (vk->EndCommandBuffer(vk->cmd_upload) != VK_SUCCESS ||
        !submit_cmdbufs(vk, &vk->cmd_upload, 1U, false)) {
        goto fail;
    }

    /* Bind ScratchBuffer + post_marker_buf to post_scratch_ds */
    VkDescriptorBufferInfo sb_bi = { .buffer = sr->scratch_buf, .offset = 0U, .range = VK_WHOLE_SIZE };
    VkDescriptorBufferInfo pm_bi = { .buffer = vk->post_marker_buf, .offset = 0U, .range = 16U };
    VkWriteDescriptorSet w[2];
    memset(w, 0, sizeof(w));
    w[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w[0].dstSet = vk->post_scratch_ds;
    w[0].dstBinding = 0U;
    w[0].descriptorCount = 1U;
    w[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    w[0].pBufferInfo = &sb_bi;
    w[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w[1].dstSet = vk->post_scratch_ds;
    w[1].dstBinding = 1U;
    w[1].descriptorCount = 1U;
    w[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    w[1].pBufferInfo = &pm_bi;
    vk->UpdateDescriptorSets(vk->device, 2U, w, 0U, NULL);
    return true;

fail:
    scratch_resources_destroy(vk, sr);
    return false;
}

static bool poison_scratch_output(VkCtx *vk, const ScratchResources *sr) {
    vk->ResetCommandBuffer(vk->cmd_upload, 0U);
    VkCommandBufferBeginInfo bi;
    memset(&bi, 0, sizeof(bi));
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vk->BeginCommandBuffer(vk->cmd_upload, &bi) != VK_SUCCESS) {
        return false;
    }
    vk->CmdFillBuffer(vk->cmd_upload, sr->scratch_buf, sr->out_offset, sr->slice_bytes, 0x5A5A5A5AU);
    cmd_memory_barrier(
        vk, vk->cmd_upload,
        VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    if (vk->EndCommandBuffer(vk->cmd_upload) != VK_SUCCESS) {
        return false;
    }
    return submit_cmdbufs(vk, &vk->cmd_upload, 1U, false);
}

static void build_scratch_sentinel_payload(
    const VkCtx *vk,
    const E2eOptions *opts,
    const ScratchResources *sr,
    uint32_t frame_idx,
    uint32_t extra_flags,
    uint8_t out_payload[sizeof(Fsr4AneSentinelHeader) + sizeof(Fsr4AneVkHandlesExt)])
{
    Fsr4AneSentinelHeader hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.mode = opts->mode;
    hdr.flags = FSR4_ANE_FLAG_SCRATCH_POST_STEM |
                FSR4_ANE_FLAG_INPUT_IS_BUFFER |
                FSR4_ANE_FLAG_OUTPUT_IS_BUFFER |
                extra_flags;
    hdr.width = sr->out_w;
    hdr.height = sr->out_h;
    hdr.in_channels = 16U;
    hdr.out_channels = 16U;
    hdr.model_hash_lo = (uint32_t)(opts->model_hash & 0xFFFFFFFFULL);
    hdr.model_hash_hi = (uint32_t)(opts->model_hash >> 32);
    hdr.frame_index = frame_idx;
    hdr.reserved0 = sr->row_stride_bytes;
    hdr.reserved1 = fsr4_ane_pack_scratch_reserved1(sr->pad_x, sr->pad_y, FSR4_ANE_SCRATCH_FMT_FP8_E4M3FN);
    fsr4_ane_header_finalize(&hdr);

    Fsr4AneVkHandlesExt ext;
    memset(&ext, 0, sizeof(ext));
    ext.flags = FSR4_ANE_EXT_FLAG_IN_IS_BUFFER | FSR4_ANE_EXT_FLAG_OUT_IS_BUFFER;
    ext.in_vk_images[0] = (uint64_t)(uintptr_t)sr->scratch_buf;
    ext.in_vk_images[1] = (uint64_t)sr->in_offset;
    ext.in_vk_images[2] = (uint64_t)sr->slice_bytes;
    ext.out_vk_images[0] = (uint64_t)(uintptr_t)sr->scratch_buf;
    ext.out_vk_images[1] = (uint64_t)sr->out_offset;
    ext.out_vk_images[2] = (uint64_t)sr->slice_bytes;
    ext.status_vk_buffer = (uint64_t)(uintptr_t)vk->status_buf;
    ext.status_vk_offset = 0U;
    fsr4_ane_handles_ext_finalize(&ext);

    memcpy(out_payload, &hdr, sizeof(hdr));
    memcpy(out_payload + sizeof(hdr), &ext, sizeof(ext));
}

static bool record_scratch_frame(
    VkCtx *vk,
    const E2eOptions *opts,
    const ScratchResources *sr,
    uint32_t frame_idx,
    bool include_inline_post,
    bool include_readback_cmd)
{
    vk->ResetCommandBuffer(vk->cmd_frame, 0U);
    VkCommandBufferBeginInfo bi;
    memset(&bi, 0, sizeof(bi));
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vk->BeginCommandBuffer(vk->cmd_frame, &bi) != VK_SUCCESS) {
        return false;
    }

    uint32_t pre_tag = E2E_PRE_MARKER_BASE | (frame_idx & 0xFFU);
    uint32_t pre_seq = frame_idx + 1U;
    uint32_t pre_pc[2] = { pre_tag, pre_seq };
    vk->CmdBindPipeline(vk->cmd_frame, VK_PIPELINE_BIND_POINT_COMPUTE, vk->pre_pipe);
    vk->CmdBindDescriptorSets(
        vk->cmd_frame, VK_PIPELINE_BIND_POINT_COMPUTE, vk->pre_pl, 0U, 1U, &vk->pre_ds, 0U, NULL);
    vk->CmdPushConstants(
        vk->cmd_frame, vk->pre_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0U, sizeof(pre_pc), pre_pc);
    vk->CmdDispatch(vk->cmd_frame, 1U, 1U, 1U);

    cmd_memory_barrier(
        vk, vk->cmd_frame,
        VK_ACCESS_SHADER_WRITE_BIT,
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

    uint8_t payload[sizeof(Fsr4AneSentinelHeader) + sizeof(Fsr4AneVkHandlesExt)];
    build_scratch_sentinel_payload(vk, opts, sr, frame_idx, 0U, payload);
    vk->CmdBindPipeline(vk->cmd_frame, VK_PIPELINE_BIND_POINT_COMPUTE, vk->sent_pipe);
    vk->CmdBindDescriptorSets(
        vk->cmd_frame, VK_PIPELINE_BIND_POINT_COMPUTE, vk->sent_pl, 0U, 1U, &vk->sent_ds, 0U, NULL);
    vk->CmdPushConstants(
        vk->cmd_frame, vk->sent_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0U, (uint32_t)sizeof(payload), payload);
    vk->CmdDispatch(vk->cmd_frame, 1U, 1U, 1U);

    if (include_inline_post) {
        uint32_t post_tag = E2E_POST_MARKER_BASE | (frame_idx & 0xFFU);
        uint32_t psc_pc[8] = {
            post_tag,
            pre_seq,
            (uint32_t)(sr->out_offset / 4U),
            sr->row_stride_bytes / 4U,
            sr->s1_w,
            sr->s1_h,
            sr->pad_x,
            sr->pad_y
        };
        vk->CmdBindPipeline(vk->cmd_frame, VK_PIPELINE_BIND_POINT_COMPUTE, vk->post_scratch_pipe);
        vk->CmdBindDescriptorSets(
            vk->cmd_frame, VK_PIPELINE_BIND_POINT_COMPUTE, vk->post_scratch_pl,
            0U, 1U, &vk->post_scratch_ds, 0U, NULL);
        vk->CmdPushConstants(
            vk->cmd_frame, vk->post_scratch_pl, VK_SHADER_STAGE_COMPUTE_BIT,
            0U, sizeof(psc_pc), psc_pc);
        vk->CmdDispatch(vk->cmd_frame, 1U, 1U, 1U);

        cmd_memory_barrier(
            vk, vk->cmd_frame,
            VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_ACCESS_HOST_READ_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_HOST_BIT);
    }

    if (vk->EndCommandBuffer(vk->cmd_frame) != VK_SUCCESS) {
        return false;
    }

    if (!include_readback_cmd) {
        return true;
    }

    vk->ResetCommandBuffer(vk->cmd_post, 0U);
    if (vk->BeginCommandBuffer(vk->cmd_post, &bi) != VK_SUCCESS) {
        return false;
    }
    cmd_memory_barrier(
        vk, vk->cmd_post,
        VK_ACCESS_SHADER_WRITE_BIT,
        VK_ACCESS_TRANSFER_READ_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT);
    VkBufferCopy cp = { .srcOffset = sr->out_offset, .dstOffset = 0U, .size = sr->slice_bytes };
    vk->CmdCopyBuffer(vk->cmd_post, sr->scratch_buf, sr->stage_buf, 1U, &cp);
    cmd_memory_barrier(
        vk, vk->cmd_post,
        VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        VK_ACCESS_HOST_READ_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_HOST_BIT);
    return vk->EndCommandBuffer(vk->cmd_post) == VK_SUCCESS;
}

static bool run_scratch_verify_one(
    VkCtx *vk,
    const E2eOptions *opts,
    const ScratchResources *sr,
    const char *label,
    uint32_t frame_idx,
    bool use_submit2,
    uint8_t *out_copy_or_null)
{
    uint32_t zeros[4] = {0U, 0U, 0U, 0U};
    if (!write_host_memory(vk, vk->marker_mem, vk->marker_coherent, zeros, sizeof(zeros)) ||
        !write_host_memory(vk, vk->status_mem, vk->status_coherent, zeros, sizeof(zeros)) ||
        !poison_scratch_output(vk, sr) ||
        !record_scratch_frame(vk, opts, sr, frame_idx, false, true)) {
        return false;
    }

    VkCommandBuffer cbs[2] = { vk->cmd_frame, vk->cmd_post };
    double t0 = now_ms();
    bool sub_ok = submit_cmdbufs(vk, cbs, 2U, use_submit2);
    double t1 = now_ms();
    if (!sub_ok) {
        return false;
    }

    uint32_t marker_words[4] = {0};
    uint32_t status_words[4] = {0};
    read_host_memory(vk, vk->marker_mem, vk->marker_coherent, marker_words, sizeof(marker_words));
    read_host_memory(vk, vk->status_mem, vk->status_coherent, status_words, sizeof(status_words));

    uint32_t exp_tag = E2E_PRE_MARKER_BASE | (frame_idx & 0xFFU);
    uint32_t exp_seq = frame_idx + 1U;
    bool pre_ok = (marker_words[0] == exp_tag &&
                   marker_words[1] == exp_seq &&
                   marker_words[2] == (exp_tag ^ exp_seq) &&
                   marker_words[3] == E2E_PRE_MARKER_MAGIC3);
    bool intercepted = (status_words[0] == FSR4_ANE_STATUS_LAYER_OK);

    uint8_t *host_out = (uint8_t *)malloc((size_t)sr->slice_bytes);
    if (!host_out) {
        return false;
    }
    read_host_memory(vk, sr->stage_mem, sr->stage_coherent, host_out, sr->slice_bytes);

    if (out_copy_or_null) {
        memcpy(out_copy_or_null, host_out, (size_t)sr->slice_bytes);
    }

    /* Analyze interior [s1_h, s1_w, 16] OCP FP8 E4M3FN output */
    size_t total_elems = (size_t)sr->s1_w * (size_t)sr->s1_h * 16U;
    size_t nan_count = 0U;
    size_t nonzero_count = 0U;
    double min_v = 1e30, max_v = -1e30, sum_v = 0.0, sum_sq = 0.0;

    for (uint32_t y = 0U; y < sr->s1_h; ++y) {
        size_t row_off = (size_t)(y + sr->pad_y) * (size_t)sr->row_stride_bytes;
        for (uint32_t x = 0U; x < sr->s1_w; ++x) {
            size_t px_off = row_off + (size_t)(x + sr->pad_x) * 16U;
            for (uint32_t c = 0U; c < 16U; ++c) {
                uint8_t b = host_out[px_off + c];
                if (b == 0x7FU || b == 0xFFU) {
                    nan_count++;
                    continue;
                }
                if ((b & 0x7FU) != 0U) {
                    nonzero_count++;
                }
                double fv = (double)fp8_e4m3fn_to_f32(b);
                if (fv < min_v) min_v = fv;
                if (fv > max_v) max_v = fv;
                sum_v += fv;
                sum_sq += fv * fv;
            }
        }
    }

    /* Verify exact zeroed 1-px borders (was poisoned to 0x5A before dispatch!) */
    size_t border_bad = 0U;
    size_t border_checked = 0U;
    uint32_t bw = sr->s1_w + 2U * sr->pad_x;
    uint32_t bh = sr->s1_h + 2U * sr->pad_y;
    for (uint32_t by = 0U; by < bh; ++by) {
        size_t row_off = (size_t)by * (size_t)sr->row_stride_bytes;
        if (by < sr->pad_y || by >= sr->pad_y + sr->s1_h) {
            for (uint32_t bx = 0U; bx < bw; ++bx) {
                for (uint32_t c = 0U; c < 16U; ++c) {
                    border_checked++;
                    if (host_out[row_off + (size_t)bx * 16U + c] != 0U) {
                        border_bad++;
                    }
                }
            }
        } else {
            /* Left and right 1-px borders */
            for (uint32_t bx = 0U; bx < sr->pad_x; ++bx) {
                for (uint32_t c = 0U; c < 16U; ++c) {
                    border_checked++;
                    if (host_out[row_off + (size_t)bx * 16U + c] != 0U) {
                        border_bad++;
                    }
                }
            }
            for (uint32_t bx = sr->pad_x + sr->s1_w; bx < bw; ++bx) {
                for (uint32_t c = 0U; c < 16U; ++c) {
                    border_checked++;
                    if (host_out[row_off + (size_t)bx * 16U + c] != 0U) {
                        border_bad++;
                    }
                }
            }
        }
    }

    free(host_out);

    size_t finite_cnt = total_elems - nan_count;
    double mean_v = finite_cnt ? (sum_v / (double)finite_cnt) : 0.0;
    double l2 = simple_sqrt(sum_sq);
    bool pass = pre_ok && intercepted && nan_count == 0U && nonzero_count > 0U && border_bad == 0U;

    printf("[%s] %ux%u (s1=%ux%u stride=%u out_off=%" PRIu64 ", %.2f ms): "
           "pre=%s intercept=%s (status=0x%08X caps=0x%X) "
           "fp8_nan=%zu nonzero=%zu/%zu min=%.4f max=%.4f mean=%.4f l2=%.3f "
           "borders_zero=%s (bad=%zu/%zu) -> %s\n",
           label, sr->out_w, sr->out_h, sr->s1_w, sr->s1_h, sr->row_stride_bytes,
           (uint64_t)sr->out_offset, t1 - t0,
           pre_ok ? "OK" : "FAIL",
           intercepted ? "OK" : "FAIL", status_words[0], status_words[1],
           nan_count, nonzero_count, total_elems,
           finite_cnt ? min_v : 0.0, finite_cnt ? max_v : 0.0, mean_v, l2,
           (border_bad == 0U) ? "OK" : "FAIL", border_bad, border_checked,
           pass ? "PASS" : "FAIL");
    return pass;
}

static bool run_scratch_mid_split(
    VkCtx *vk, const E2eOptions *opts, const ScratchResources *sr, uint32_t *frame_counter)
{
    bool all_ok = true;
    int passes = vk->has_sync2 ? 2 : 1;

    for (int p = 0; p < passes; ++p) {
        bool use_submit2 = (p == 1);
        uint32_t frame_idx = (*frame_counter)++;
        uint32_t zeros[4] = {0U, 0U, 0U, 0U};

        if (!write_host_memory(vk, vk->marker_mem, vk->marker_coherent, zeros, sizeof(zeros)) ||
            !write_host_memory(vk, vk->post_marker_mem, vk->post_marker_coherent, zeros, sizeof(zeros)) ||
            !write_host_memory(vk, vk->status_mem, vk->status_coherent, zeros, sizeof(zeros)) ||
            !poison_scratch_output(vk, sr) ||
            !record_scratch_frame(vk, opts, sr, frame_idx, true, false)) {
            return false;
        }

        double t0 = now_ms();
        bool sub_ok = submit_cmdbufs(vk, &vk->cmd_frame, 1U, use_submit2);
        double t1 = now_ms();
        if (!sub_ok) {
            return false;
        }

        uint32_t marker_words[4] = {0};
        uint32_t post_words[4] = {0};
        uint32_t status_words[4] = {0};
        read_host_memory(vk, vk->marker_mem, vk->marker_coherent, marker_words, sizeof(marker_words));
        read_host_memory(vk, vk->post_marker_mem, vk->post_marker_coherent, post_words, sizeof(post_words));
        read_host_memory(vk, vk->status_mem, vk->status_coherent, status_words, sizeof(status_words));

        uint32_t pre_tag = E2E_PRE_MARKER_BASE | (frame_idx & 0xFFU);
        uint32_t pre_seq = frame_idx + 1U;
        uint32_t post_tag = E2E_POST_MARKER_BASE | (frame_idx & 0xFFU);

        bool pre_ok = (marker_words[0] == pre_tag &&
                       marker_words[1] == pre_seq &&
                       marker_words[2] == (pre_tag ^ pre_seq) &&
                       marker_words[3] == E2E_PRE_MARKER_MAGIC3);
        bool ane_ok = (status_words[0] == FSR4_ANE_STATUS_LAYER_OK &&
                       (status_words[1] & FSR4_ANE_CAP_MID_CMDBUF_SPLIT) != 0U &&
                       status_words[2] == frame_idx);
        bool post_ok = (post_words[0] == post_tag &&
                        post_words[1] > 0U &&
                        post_words[3] == E2E_POST_MARKER_MAGIC3);
        bool pass_ok = pre_ok && ane_ok && post_ok;
        if (!pass_ok) {
            all_ok = false;
        }

        printf("[mid-split-%s] (scratch) %ux%u (%.2f ms): pre=%s (0x%08X) "
               "ane=%s (status=0x%08X caps=0x%X frame=%u) "
               "post=%s (tag=0x%08X nonzero_px=%u hash=0x%08X magic=0x%08X) -> %s\n",
               use_submit2 ? "v2" : "v1", sr->out_w, sr->out_h, t1 - t0,
               pre_ok ? "OK" : "FAIL", marker_words[0],
               ane_ok ? "OK" : "FAIL", status_words[0], status_words[1], status_words[2],
               post_ok ? "OK" : "FAIL", post_words[0], post_words[1], post_words[2], post_words[3],
               pass_ok ? "PASS" : "FAIL");
    }
    return all_ok;
}

static bool run_scratch_mode_suite(VkCtx *vk, const E2eOptions *opts) {
    if (vk->phys_props.limits.maxPushConstantsSize <
        (uint32_t)(sizeof(Fsr4AneSentinelHeader) + sizeof(Fsr4AneVkHandlesExt))) {
        fprintf(stderr, "[scratch-e2e] Device maxPushConstantsSize=%u < 160 required for HNDL\n",
                vk->phys_props.limits.maxPushConstantsSize);
        return false;
    }

    ScratchResources sr;
    if (!scratch_resources_create(vk, opts->width, opts->height, &sr)) {
        return false;
    }

    /* Probe handshake with SCRATCH_POST_STEM + HNDL */
    {
        uint32_t zeros[4] = {0U, 0U, 0U, 0U};
        write_host_memory(vk, vk->status_mem, vk->status_coherent, zeros, sizeof(zeros));
        vk->ResetCommandBuffer(vk->cmd_frame, 0U);
        VkCommandBufferBeginInfo bi;
        memset(&bi, 0, sizeof(bi));
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vk->BeginCommandBuffer(vk->cmd_frame, &bi);
        uint8_t payload[sizeof(Fsr4AneSentinelHeader) + sizeof(Fsr4AneVkHandlesExt)];
        build_scratch_sentinel_payload(vk, opts, &sr, 1U, FSR4_ANE_FLAG_PROBE_ONLY, payload);
        vk->CmdBindPipeline(vk->cmd_frame, VK_PIPELINE_BIND_POINT_COMPUTE, vk->sent_pipe);
        vk->CmdBindDescriptorSets(
            vk->cmd_frame, VK_PIPELINE_BIND_POINT_COMPUTE, vk->sent_pl, 0U, 1U, &vk->sent_ds, 0U, NULL);
        vk->CmdPushConstants(
            vk->cmd_frame, vk->sent_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0U, (uint32_t)sizeof(payload), payload);
        vk->CmdDispatch(vk->cmd_frame, 1U, 1U, 1U);
        cmd_memory_barrier(
            vk, vk->cmd_frame,
            VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_ACCESS_HOST_READ_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_HOST_BIT);
        vk->EndCommandBuffer(vk->cmd_frame);
        submit_cmdbufs(vk, &vk->cmd_frame, 1U, false);

        uint32_t sw[4] = {0};
        read_host_memory(vk, vk->status_mem, vk->status_coherent, sw, sizeof(sw));
        printf("[scratch-e2e] probe handshake: status=0x%08X caps=0x%08X (%s)\n",
               sw[0], sw[1],
               (sw[0] == E2E_PROBE_LAYER_ACK) ? "LAYER_ACK" :
               (sw[0] == E2E_PROBE_QUARANTINED) ? "QUARANTINED" : "FALLTHROUGH");
    }

    uint32_t frame_counter = 1U;
    bool all_ok = true;

    if (opts->verify_intercept) {
        if (!run_scratch_verify_one(vk, opts, &sr, "scratch-verify",
                                    frame_counter++, opts->use_submit2, NULL)) {
            all_ok = false;
        }
    }

    if (opts->test_both_submits && vk->has_sync2) {
        uint8_t *out1 = (uint8_t *)malloc((size_t)sr.slice_bytes);
        uint8_t *out2 = (uint8_t *)malloc((size_t)sr.slice_bytes);
        if (!out1 || !out2) {
            free(out1); free(out2);
            all_ok = false;
        } else {
            bool ok1 = run_scratch_verify_one(vk, opts, &sr, "scratch-v1", frame_counter++, false, out1);
            bool ok2 = run_scratch_verify_one(vk, opts, &sr, "scratch-v2", frame_counter++, true, out2);
            size_t diff_bytes = 0U;
            if (ok1 && ok2) {
                for (size_t i = 0U; i < (size_t)sr.slice_bytes; ++i) {
                    if (out1[i] != out2[i]) {
                        diff_bytes++;
                    }
                }
            }
            bool match = ok1 && ok2 && (diff_bytes == 0U);
            printf("[scratch-both-submits] v1 vs v2 FP8 bytes: mismatched=%zu/%zu -> %s\n",
                   diff_bytes, (size_t)sr.slice_bytes, match ? "PASS" : "FAIL");
            if (!match) {
                all_ok = false;
            }
            free(out1);
            free(out2);
        }
    }

    if (opts->test_mid_split) {
        if (!run_scratch_mid_split(vk, opts, &sr, &frame_counter)) {
            all_ok = false;
        }
    }

    if (opts->bench) {
        uint32_t warmup = opts->warmup;
        uint32_t iters = opts->iters ? opts->iters : 1U;
        double *samples = (double *)malloc(iters * sizeof(double));
        if (!samples) {
            all_ok = false;
        } else {
            bool ok = true;
            for (uint32_t i = 0U; i < warmup && ok; ++i) {
                ok = record_scratch_frame(vk, opts, &sr, frame_counter++, false, false) &&
                     submit_cmdbufs(vk, &vk->cmd_frame, 1U, opts->use_submit2);
            }
            for (uint32_t i = 0U; i < iters && ok; ++i) {
                ok = record_scratch_frame(vk, opts, &sr, frame_counter++, false, false);
                if (!ok) break;
                double t0 = now_ms();
                ok = submit_cmdbufs(vk, &vk->cmd_frame, 1U, opts->use_submit2);
                double t1 = now_ms();
                samples[i] = t1 - t0;
            }
            uint32_t sw[4] = {0};
            read_host_memory(vk, vk->status_mem, vk->status_coherent, sw, sizeof(sw));
            bool intercepted = (sw[0] == FSR4_ANE_STATUS_LAYER_OK);
            if (ok && intercepted) {
                double sum = 0.0;
                for (uint32_t i = 0U; i < iters; ++i) sum += samples[i];
                qsort(samples, iters, sizeof(double), cmp_double);
                double mean_ms = sum / (double)iters;
                printf("[scratch-bench] %ux%u (%s, warmup=%u, iters=%u): "
                       "min=%.3f ms  p50=%.3f ms  mean=%.3f ms  p95=%.3f ms  p99=%.3f ms  (%.1f fps) -> PASS\n",
                       sr.out_w, sr.out_h, opts->use_submit2 ? "vkQueueSubmit2" : "vkQueueSubmit",
                       warmup, iters,
                       samples[0],
                       samples[(size_t)(0.50 * (double)(iters - 1U))],
                       mean_ms,
                       samples[(size_t)(0.95 * (double)(iters - 1U))],
                       samples[(size_t)(0.99 * (double)(iters - 1U))],
                       (mean_ms > 0.0) ? (1000.0 / mean_ms) : 0.0);
            } else {
                printf("[scratch-bench] FAILED (ok=%d status=0x%08X)\n", (int)ok, sw[0]);
                all_ok = false;
            }
            free(samples);
        }
    }

    vk->DeviceWaitIdle(vk->device);
    scratch_resources_destroy(vk, &sr);
    return all_ok;
}

/* -------------------------------------------------------------------------
 * Entry Point
 * ------------------------------------------------------------------------- */

int main(int argc, char **argv) {
    E2eOptions opts;
    memset(&opts, 0, sizeof(opts));
    opts.width = 1920U;
    opts.height = 1080U;
    opts.resize_width = 2560U;
    opts.resize_height = 1440U;
    opts.mode = FSR4_ANE_MODE_PURE_ANE;
    opts.warmup = 10U;
    opts.iters = 60U;
    bool mode_explicit = false;

    for (int i = 1; i < argc; ++i) {
        const char *arg = argv[i];
        if (strcmp(arg, "-h") == 0 || strcmp(arg, "--help") == 0) {
            print_usage(argv[0]);
            return 0;
        } else if (strcmp(arg, "--verify-intercept") == 0) {
            opts.verify_intercept = true;
        } else if (strcmp(arg, "--test-both-submits") == 0) {
            opts.test_both_submits = true;
        } else if (strcmp(arg, "--test-mid-split") == 0) {
            opts.test_mid_split = true;
        } else if (strcmp(arg, "--test-resize") == 0) {
            opts.test_resize = true;
        } else if (strcmp(arg, "--bench") == 0) {
            opts.bench = true;
        } else if (strcmp(arg, "--scratch-mode") == 0) {
            opts.scratch_mode = true;
        } else if (strcmp(arg, "--all") == 0) {
            opts.verify_intercept = true;
            opts.test_both_submits = true;
            opts.test_mid_split = true;
            opts.test_resize = true;
            opts.bench = true;
        } else if (strcmp(arg, "--dcr") == 0) {
            opts.layout_dcr = true;
        } else if (strcmp(arg, "--use-submit2") == 0) {
            opts.use_submit2 = true;
        } else if (strcmp(arg, "--verbose") == 0) {
            opts.verbose = true;
        } else if (strcmp(arg, "--width") == 0 && i + 1 < argc) {
            if (!parse_u32(argv[++i], &opts.width)) {
                fprintf(stderr, "Invalid --width\n");
                return 2;
            }
        } else if (strcmp(arg, "--height") == 0 && i + 1 < argc) {
            if (!parse_u32(argv[++i], &opts.height)) {
                fprintf(stderr, "Invalid --height\n");
                return 2;
            }
        } else if (strcmp(arg, "--resize-width") == 0 && i + 1 < argc) {
            if (!parse_u32(argv[++i], &opts.resize_width)) {
                fprintf(stderr, "Invalid --resize-width\n");
                return 2;
            }
        } else if (strcmp(arg, "--resize-height") == 0 && i + 1 < argc) {
            if (!parse_u32(argv[++i], &opts.resize_height)) {
                fprintf(stderr, "Invalid --resize-height\n");
                return 2;
            }
        } else if (strcmp(arg, "--warmup") == 0 && i + 1 < argc) {
            if (!parse_u32(argv[++i], &opts.warmup)) {
                fprintf(stderr, "Invalid --warmup\n");
                return 2;
            }
        } else if (strcmp(arg, "--iters") == 0 && i + 1 < argc) {
            if (!parse_u32(argv[++i], &opts.iters)) {
                fprintf(stderr, "Invalid --iters\n");
                return 2;
            }
        } else if (strcmp(arg, "--model-hash") == 0 && i + 1 < argc) {
            if (!parse_hex64(argv[++i], &opts.model_hash)) {
                fprintf(stderr, "Invalid --model-hash (expect hex64)\n");
                return 2;
            }
        } else if (strcmp(arg, "--mode") == 0 && i + 1 < argc) {
            const char *m = argv[++i];
            mode_explicit = true;
            if (strcmp(m, "pure") == 0) {
                opts.mode = FSR4_ANE_MODE_PURE_ANE;
                opts.mode_env = "pure";
            } else if (strcmp(m, "auto") == 0) {
                opts.mode = FSR4_ANE_MODE_AUTO;
                opts.mode_env = "auto";
            } else if (strcmp(m, "scale1") == 0 || strcmp(m, "hybrid_scale1") == 0 ||
                       strcmp(m, "hybrid_s1") == 0) {
                opts.mode = FSR4_ANE_MODE_HYBRID_SCALE1;
                opts.mode_env = "scale1";
            } else if (strcmp(m, "tile") == 0 || strcmp(m, "hybrid_tile") == 0) {
                opts.mode = FSR4_ANE_MODE_HYBRID_TILE;
                opts.mode_env = "tile";
            } else if (strcmp(m, "gpu") == 0 || strcmp(m, "gpu_fp16") == 0 ||
                       strcmp(m, "pure_gpu") == 0) {
                opts.mode = FSR4_ANE_MODE_AUTO;
                opts.mode_env = "gpu";
            } else {
                fprintf(stderr, "Invalid --mode '%s' (expected auto|pure|scale1|tile|gpu)\n", m);
                return 2;
            }
        } else if (strcmp(arg, "--weights") == 0 && i + 1 < argc) {
            opts.weights_path = argv[++i];
        } else if (strcmp(arg, "--hwx-cache-dir") == 0 && i + 1 < argc) {
            opts.hwx_cache_dir = argv[++i];
        } else if (strcmp(arg, "--hwx") == 0 && i + 1 < argc) {
            opts.hwx_explicit = argv[++i];
        } else if (strcmp(arg, "--layer-path") == 0 && i + 1 < argc) {
            opts.layer_path = argv[++i];
        } else if (strcmp(arg, "--input-bin") == 0 && i + 1 < argc) {
            opts.input_bin_path = argv[++i];
        } else if (strcmp(arg, "--dump-in") == 0 && i + 1 < argc) {
            opts.dump_in_path = argv[++i];
        } else if (strcmp(arg, "--dump-out") == 0 && i + 1 < argc) {
            opts.dump_out_path = argv[++i];
        } else {
            fprintf(stderr, "Unknown or incomplete option: %s\n", arg);
            print_usage(argv[0]);
            return 2;
        }
    }

    if (!opts.verify_intercept && !opts.test_both_submits && !opts.test_mid_split &&
        !opts.test_resize && !opts.bench) {
        opts.verify_intercept = true;
        if (opts.scratch_mode) {
            opts.test_mid_split = true;
        }
    }
    if (opts.scratch_mode && !mode_explicit) {
        opts.mode = FSR4_ANE_MODE_AUTO;
    }

    if (opts.width == 0U || opts.height == 0U || (opts.width & 1U) != 0U || (opts.height & 1U) != 0U) {
        fprintf(stderr, "[e2e] Width and height must be positive even integers (got %ux%u)\n",
                opts.width, opts.height);
        return 2;
    }

    /* Apply environment configuration BEFORE vkCreateInstance so the layer picks it up */
    if (opts.layer_path) {
        setenv("VK_ADD_IMPLICIT_LAYER_PATH", opts.layer_path, 1);
        setenv("ENABLE_AURORA_FSR4_ANE", "1", 1);
    }
    if (opts.hwx_cache_dir) {
        setenv("AURORA_FSR4_ANE_CACHE_DIR", opts.hwx_cache_dir, 1);
        if (!opts.hwx_explicit) {
            unsetenv("AURORA_FSR4_ANE_HWX");
        }
    }
    if (opts.hwx_explicit) {
        setenv("AURORA_FSR4_ANE_HWX", opts.hwx_explicit, 1);
    }
    if (opts.weights_path) {
        setenv("AURORA_FSR4_ANE_WEIGHTS", opts.weights_path, 1);
    }
    if (opts.mode_env) {
        setenv("AURORA_FSR4_ANE_MODE", opts.mode_env, 1);
    }
    if (opts.verbose && !getenv("AURORA_FSR4_ANE_DEBUG")) {
        setenv("AURORA_FSR4_ANE_DEBUG", "1", 1);
    }

    printf("[e2e] env: ENABLE_AURORA_FSR4_ANE=%s VK_ADD_IMPLICIT_LAYER_PATH=%s "
           "AURORA_FSR4_ANE_MODE=%s AURORA_FSR4_ANE_WEIGHTS=%s "
           "AURORA_FSR4_ANE_CACHE_DIR=%s AURORA_FSR4_ANE_HWX=%s\n",
           getenv("ENABLE_AURORA_FSR4_ANE") ? getenv("ENABLE_AURORA_FSR4_ANE") : "<unset>",
           getenv("VK_ADD_IMPLICIT_LAYER_PATH") ? getenv("VK_ADD_IMPLICIT_LAYER_PATH") : "<unset>",
           getenv("AURORA_FSR4_ANE_MODE") ? getenv("AURORA_FSR4_ANE_MODE") : "<unset>",
           getenv("AURORA_FSR4_ANE_WEIGHTS") ? getenv("AURORA_FSR4_ANE_WEIGHTS") : "<default>",
           getenv("AURORA_FSR4_ANE_CACHE_DIR") ? getenv("AURORA_FSR4_ANE_CACHE_DIR") : "<default>",
           getenv("AURORA_FSR4_ANE_HWX") ? getenv("AURORA_FSR4_ANE_HWX") : "<unset>");

    VkCtx vk;
    if (!vk_ctx_init(&vk, &opts)) {
        vk_ctx_destroy(&vk);
        return 1;
    }

    printf("[e2e] GPU: %s (Vulkan %u.%u.%u, qf=%u, sync2=%d, layer_discovered=%s)\n",
           vk.phys_props.deviceName,
           VK_API_VERSION_MAJOR(vk.phys_props.apiVersion),
           VK_API_VERSION_MINOR(vk.phys_props.apiVersion),
           VK_API_VERSION_PATCH(vk.phys_props.apiVersion),
           vk.queue_family,
           (int)vk.has_sync2,
           vk.layer_listed ? "YES" : "NO");

    if (opts.scratch_mode) {
        /* Bind tiny 16x16 dummy FrameResources for fallback noop shader safety */
        uint16_t *dummy_in = (uint16_t *)calloc(7U * 16U * 16U, sizeof(uint16_t));
        FrameResources fr_dummy;
        bool dummy_ok = dummy_in && frame_resources_create(&vk, 16U, 16U, dummy_in, &fr_dummy);
        free(dummy_in);
        if (!dummy_ok) {
            vk_ctx_destroy(&vk);
            return 1;
        }
        bool scratch_ok = run_scratch_mode_suite(&vk, &opts);
        vk.DeviceWaitIdle(vk.device);
        frame_resources_destroy(&vk, &fr_dummy);
        vk_ctx_destroy(&vk);
        printf("[e2e] OVERALL: %s\n", scratch_ok ? "PASS" : "FAIL");
        return scratch_ok ? 0 : 1;
    }

    size_t in_elems = 7U * (size_t)opts.width * (size_t)opts.height;
    uint16_t *in_nchw = (uint16_t *)malloc(in_elems * sizeof(uint16_t));
    if (!in_nchw) {
        vk_ctx_destroy(&vk);
        return 1;
    }
    if (!load_input_tensor(opts.input_bin_path, opts.width, opts.height, in_nchw)) {
        free(in_nchw);
        vk_ctx_destroy(&vk);
        return 1;
    }
    if (opts.dump_in_path) {
        if (!write_bin_file(opts.dump_in_path, in_nchw, in_elems * sizeof(uint16_t))) {
            free(in_nchw);
            vk_ctx_destroy(&vk);
            return 1;
        }
        printf("[e2e] Dumped [7, %u, %u] FP16 input -> %s\n",
               opts.height, opts.width, opts.dump_in_path);
    }

    FrameResources fr;
    if (!frame_resources_create(&vk, opts.width, opts.height, in_nchw, &fr)) {
        free(in_nchw);
        vk_ctx_destroy(&vk);
        return 1;
    }
    free(in_nchw);

    /* Lightweight PROBE_ONLY handshake diagnostic */
    uint32_t probe_caps = 0U;
    uint32_t probe_word = run_probe_handshake(&vk, &opts, &fr, &probe_caps);
    const char *probe_desc =
        (probe_word == E2E_PROBE_LAYER_ACK) ? "LAYER_ACK (interop_ready=1)" :
        (probe_word == E2E_PROBE_QUARANTINED) ? "QUARANTINED" :
        (probe_word == E2E_FALLTHROUGH_SENTINEL) ? "FALLTHROUGH (layer inactive or no ANE)" :
        "UNEXPECTED";
    printf("[e2e] probe handshake: status=0x%08X caps=0x%08X (mid_split=%d) (%s)\n",
           probe_word, probe_caps,
           (int)((probe_caps & FSR4_ANE_CAP_MID_CMDBUF_SPLIT) != 0U),
           probe_desc);

    uint32_t frame_counter = 1U;
    bool all_ok = true;

    if (opts.verify_intercept) {
        if (!run_verify_intercept(&vk, &opts, &fr, &frame_counter)) {
            all_ok = false;
        }
    }
    if (opts.test_both_submits) {
        if (!run_test_both_submits(&vk, &opts, &fr, &frame_counter)) {
            all_ok = false;
        }
    }
    if (opts.test_mid_split) {
        if (!run_test_mid_split(&vk, &opts, &fr, &frame_counter)) {
            all_ok = false;
        }
    }
    if (opts.test_resize) {
        if (!run_test_resize(&vk, &opts, &fr, &frame_counter)) {
            all_ok = false;
        }
    }
    if (opts.bench) {
        if (!run_bench(&vk, &opts, &fr, &frame_counter)) {
            all_ok = false;
        }
    }

    vk.DeviceWaitIdle(vk.device);
    frame_resources_destroy(&vk, &fr);
    vk_ctx_destroy(&vk);

    printf("[e2e] OVERALL: %s\n", all_ok ? "PASS" : "FAIL");
    return all_ok ? 0 : 1;
}
