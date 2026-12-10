/* SPDX-License-Identifier: MIT */
/*
 * fsr4-hybrid-bench: Live-silicon ARM64 Borealis GPU FP16 + H16 ANE parallel
 * hybrid benchmark harness for the real 39-convolution FSR 4.1.0 / 4.1.2 U-Net.
 *
 * Modes:
 *   --mode gpu-only      : Full 39-conv real FSR 4.1 U-Net on Borealis FP16
 *                          compute shaders, with optional CPU FP32 --verify
 *                          and Vulkan GPU timestamp + wall-clock statistics.
 *   --mode hybrid-scale1 : Scale 1 (stem+enc / dec+head) on Borealis GPU +
 *                          Scale 2+3 on live H16 ANE via zero-copy dma-buf
 *                          and SYNC_FD fencing, with per-stage timing.
 *   --mode hybrid-tile   : Concurrent top-strip Borealis GPU U-Net + bottom-strip
 *                          H16 ANE U-Net (32px halo) + seam-free tile_stitch,
 *                          with per-stage and concurrent wall-clock timing.
 *
 * Dynamically loads libvulkan.so.1 via dlopen() so only libc/libdl/libm are
 * required at link time.
 */

#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <poll.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include <drm/drm.h>
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

#include "fsr4_hybrid.h"

/* ---- Linux drivers/accel/ane ABI v3 minor 2 UAPI ---- */

#define DRM_ANE_ABI_V3                   3u
#define DRM_ANE_CHIP_H16                 16u
#define DRM_ANE_CHIP_H17                 17u

#define DRM_ANE_GET_CAPS                 0x00u
#define DRM_ANE_H16_LOAD                 0x07u
#define DRM_ANE_H16_EXEC                 0x08u
#define DRM_ANE_H16_EXPORT_DMABUF        0x09u
#define DRM_ANE_H16_EXEC_SYNC            0x0au

#define DRM_ANE_H16_SECTION_GENERIC          1u
#define DRM_ANE_H16_SECTION_OPERATION        2u
#define DRM_ANE_H16_SECTION_PROCEDURE        3u
#define DRM_ANE_H16_SECTION_TEXT_PROPERTIES  4u
#define DRM_ANE_H16_SECTIONS                 4u
#define DRM_ANE_H16_SURFACES                 4u

#define DRM_ANE_H16_EXEC_IN_PLACE        (1u << 0)
#define DRM_ANE_H16_EXEC_SYNC_OUT_FENCE  (1u << 1)

struct drm_ane_get_caps {
    uint32_t flags;
    uint32_t size;
    uint32_t abi_version;
    uint32_t chip_family;
    uint32_t section_size;
    uint32_t bind_size;
    uint32_t exec_io_size;
    uint32_t pad;
};

struct drm_ane_h16_section {
    uint32_t kind;
    uint32_t size;
    uint64_t data_ptr;
};

struct drm_ane_h16_load {
    uint64_t hwx_ptr;
    uint64_t hwx_size;
    uint64_t sections_ptr;
    uint32_t section_count;
    uint32_t flags;
    uint32_t surface_count;
    uint32_t pad;
    uint64_t surface_size[DRM_ANE_H16_SURFACES];
    uint32_t surface_direction[DRM_ANE_H16_SURFACES];
};

struct drm_ane_h16_export_dmabuf {
    uint32_t index;
    uint32_t flags;
    int32_t  fd;
    uint32_t pad;
};

struct drm_ane_h16_exec_sync {
    uint64_t buffers_ptr;
    uint32_t count;
    uint32_t flags;
    int32_t  in_fence_fd;
    int32_t  out_fence_fd;
};

#define DRM_IOCTL_ANE_GET_CAPS \
    DRM_IOWR(DRM_COMMAND_BASE + DRM_ANE_GET_CAPS, struct drm_ane_get_caps)
#define DRM_IOCTL_ANE_H16_LOAD \
    DRM_IOWR(DRM_COMMAND_BASE + DRM_ANE_H16_LOAD, struct drm_ane_h16_load)
#define DRM_IOCTL_ANE_H16_EXPORT_DMABUF \
    DRM_IOWR(DRM_COMMAND_BASE + DRM_ANE_H16_EXPORT_DMABUF, struct drm_ane_h16_export_dmabuf)
#define DRM_IOCTL_ANE_H16_EXEC_SYNC \
    DRM_IOWR(DRM_COMMAND_BASE + DRM_ANE_H16_EXEC_SYNC, struct drm_ane_h16_exec_sync)

_Static_assert(sizeof(struct drm_ane_get_caps) == 32, "drm_ane_get_caps size");
_Static_assert(sizeof(struct drm_ane_h16_section) == 16, "drm_ane_h16_section size");
_Static_assert(sizeof(struct drm_ane_h16_load) == 88, "drm_ane_h16_load size");
_Static_assert(sizeof(struct drm_ane_h16_export_dmabuf) == 16, "drm_ane_h16_export_dmabuf size");
_Static_assert(sizeof(struct drm_ane_h16_exec_sync) == 24, "drm_ane_h16_exec_sync size");

/* ---- Common Timing, Stats, PRNG, and IEEE-754 FP16 Helpers ---- */

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da < db) ? -1 : (da > db) ? 1 : 0;
}

struct bench_stats {
    double min_ms;
    double p50_ms;
    double mean_ms;
    double p95_ms;
    double p99_ms;
    double max_ms;
};

static struct bench_stats compute_stats(const double *ms, int n) {
    struct bench_stats s;
    memset(&s, 0, sizeof(s));
    if (n <= 0) return s;
    double *sorted = (double *)malloc((size_t)n * sizeof(double));
    if (!sorted) return s;
    memcpy(sorted, ms, (size_t)n * sizeof(double));
    qsort(sorted, (size_t)n, sizeof(double), cmp_double);
    double sum = 0.0;
    for (int i = 0; i < n; i++) sum += sorted[i];
    s.min_ms  = sorted[0];
    s.p50_ms  = sorted[(int)((n - 1) * 0.50)];
    s.mean_ms = sum / (double)n;
    s.p95_ms  = sorted[(int)((n - 1) * 0.95)];
    s.p99_ms  = sorted[(int)((n - 1) * 0.99)];
    s.max_ms  = sorted[n - 1];
    free(sorted);
    return s;
}

static void print_stats(const char *label, const double *ms, int n) {
    struct bench_stats s = compute_stats(ms, n);
    double fps = (s.p50_ms > 0.0) ? (1000.0 / s.p50_ms) : 0.0;
    printf("[%-20s] iters=%d  min=%.3f ms  p50=%.3f ms  mean=%.3f ms  p95=%.3f ms  p99=%.3f ms  (%.1f FPS)\n",
           label, n, s.min_ms, s.p50_ms, s.mean_ms, s.p95_ms, s.p99_ms, fps);
}

static float f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1fu;
    uint32_t frac = h & 0x03ffu;
    uint32_t bits;
    if (exp == 0u) {
        if (frac == 0u) {
            bits = sign;
        } else {
            int e = -14;
            while ((frac & 0x0400u) == 0u) {
                frac <<= 1;
                e--;
            }
            frac &= 0x03ffu;
            bits = sign | ((uint32_t)(e + 127) << 23) | (frac << 13);
        }
    } else if (exp == 0x1fu) {
        bits = sign | 0x7f800000u | (frac << 13);
    } else {
        bits = sign | ((exp + (127u - 15u)) << 23) | (frac << 13);
    }
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static uint16_t f32_to_f16(float f) {
    uint32_t u = 0u;
    memcpy(&u, &f, sizeof(u));
    uint32_t sign = (u >> 16) & 0x8000u;
    uint32_t exp  = (u >> 23) & 0xffu;
    uint32_t frac = u & 0x7fffffu;

    if (exp == 0xffu) {
        if (frac == 0u) return (uint16_t)(sign | 0x7c00u);
        return (uint16_t)(sign | 0x7e00u | (frac >> 13));
    }
    int32_t new_exp = (int32_t)exp - 127 + 15;
    if (new_exp >= 31) {
        return (uint16_t)(sign | 0x7bffu);
    }
    if (new_exp <= 0) {
        if (new_exp < -10) return (uint16_t)sign;
        uint32_t mant = (frac | 0x800000u) >> (uint32_t)(1 - new_exp);
        uint32_t round_up = ((mant & 0x1fffu) > 0x1000u) ||
                            (((mant & 0x1fffu) == 0x1000u) && ((mant >> 13) & 1u));
        return (uint16_t)(sign | ((mant >> 13) + (round_up ? 1u : 0u)));
    }
    uint32_t rem  = frac & 0x1fffu;
    uint32_t mant = frac >> 13;
    if (rem > 0x1000u || (rem == 0x1000u && (mant & 1u))) {
        mant++;
        if (mant == 0x400u) {
            mant = 0u;
            new_exp++;
            if (new_exp >= 31) return (uint16_t)(sign | 0x7bffu);
        }
    }
    return (uint16_t)(sign | ((uint32_t)new_exp << 10) | mant);
}

/* ---- File & ANE Program Loader ---- */

static uint8_t *read_file_all(const char *path, size_t *out_size) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return NULL;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
        close(fd);
        return NULL;
    }
    size_t sz = (size_t)st.st_size;
    uint8_t *buf = (uint8_t *)malloc(sz);
    if (!buf) {
        close(fd);
        return NULL;
    }
    size_t off = 0;
    while (off < sz) {
        ssize_t n = read(fd, buf + off, sz - off);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            free(buf);
            close(fd);
            return NULL;
        }
        off += (size_t)n;
    }
    close(fd);
    *out_size = sz;
    return buf;
}

static int file_exists(const char *path) {
    struct stat st;
    return stat(path, &st) == 0 && S_ISREG(st.st_mode);
}

static int dir_exists(const char *path) {
    struct stat st;
    return stat(path, &st) == 0 && S_ISDIR(st.st_mode);
}

static void split_hwx_path(const char *input_path, char *hwx_out, size_t hwx_cap,
                           char *sec_dir_out, size_t sec_cap) {
    if (dir_exists(input_path)) {
        snprintf(hwx_out, hwx_cap, "%s/program.hwx", input_path);
        if (!file_exists(hwx_out))
            snprintf(hwx_out, hwx_cap, "%s/model.hwx", input_path);
        snprintf(sec_dir_out, sec_cap, "%s", input_path);
        return;
    }
    snprintf(hwx_out, hwx_cap, "%s", input_path);

    char stem[1024];
    snprintf(stem, sizeof(stem), "%s", input_path);
    size_t len = strlen(stem);
    if (len > 4 && strcmp(stem + len - 4, ".hwx") == 0)
        stem[len - 4] = '\0';

    char cand[1024];
    int n = snprintf(cand, sizeof(cand), "%.*s.sections", (int)(sizeof(cand) - 10), stem);
    if (n > 0 && (size_t)n < sizeof(cand) && dir_exists(cand)) {
        snprintf(sec_dir_out, sec_cap, "%.*s", (int)(sec_cap - 1), cand);
        return;
    }
    n = snprintf(cand, sizeof(cand), "%.*s.sections", (int)(sizeof(cand) - 10), input_path);
    if (n > 0 && (size_t)n < sizeof(cand) && dir_exists(cand)) {
        snprintf(sec_dir_out, sec_cap, "%.*s", (int)(sec_cap - 1), cand);
        return;
    }
    char parent[1024];
    snprintf(parent, sizeof(parent), "%.*s", (int)(sizeof(parent) - 1), input_path);
    char *slash = strrchr(parent, '/');
    if (slash) {
        *slash = '\0';
        snprintf(sec_dir_out, sec_cap, "%.*s", (int)(sec_cap - 1), parent);
    } else {
        snprintf(sec_dir_out, sec_cap, ".");
    }
}

struct ane_prog {
    int fd;
    uint32_t chip_family;
    uint32_t surface_count;
    uint64_t surface_size[DRM_ANE_H16_SURFACES];
    uint32_t surface_dir[DRM_ANE_H16_SURFACES];
    int in_idx;
    int out_idx;
};

static int ane_open_device(const char *dev_override, uint32_t *chip_out) {
    if (dev_override && dev_override[0]) {
        int fd = open(dev_override, O_RDWR | O_CLOEXEC);
        if (fd < 0) {
            fprintf(stderr, "error: open %s: %s\n", dev_override, strerror(errno));
            return -1;
        }
        struct drm_ane_get_caps caps;
        memset(&caps, 0, sizeof(caps));
        if (ioctl(fd, DRM_IOCTL_ANE_GET_CAPS, &caps) != 0 || caps.abi_version != DRM_ANE_ABI_V3) {
            fprintf(stderr, "error: %s is not a Linux accel/ane ABI v3 device\n", dev_override);
            close(fd);
            return -1;
        }
        *chip_out = caps.chip_family;
        return fd;
    }
    for (int i = 0; i < 8; i++) {
        char path[64];
        snprintf(path, sizeof(path), "/dev/accel/accel%d", i);
        int fd = open(path, O_RDWR | O_CLOEXEC);
        if (fd < 0) continue;
        struct drm_ane_get_caps caps;
        memset(&caps, 0, sizeof(caps));
        if (ioctl(fd, DRM_IOCTL_ANE_GET_CAPS, &caps) == 0 &&
            caps.abi_version == DRM_ANE_ABI_V3 &&
            (caps.chip_family == DRM_ANE_CHIP_H16 || caps.chip_family == DRM_ANE_CHIP_H17)) {
            *chip_out = caps.chip_family;
            return fd;
        }
        close(fd);
    }
    fprintf(stderr, "error: no Linux accel/ane ABI v3 H16/H17 device found\n");
    return -1;
}

static int ane_load(struct ane_prog *p, const char *dev_override, const char *model_arg) {
    memset(p, 0, sizeof(*p));
    p->fd = -1;
    p->in_idx = -1;
    p->out_idx = -1;

    char hwx_path[1024], sec_dir[1024];
    split_hwx_path(model_arg, hwx_path, sizeof(hwx_path), sec_dir, sizeof(sec_dir));

    size_t hwx_sz = 0;
    uint8_t *hwx = read_file_all(hwx_path, &hwx_sz);
    if (!hwx) {
        fprintf(stderr, "error: cannot read HWX '%s': %s\n", hwx_path, strerror(errno));
        return -1;
    }

    static const char *sec_names[4] = {
        "generic.bin", "operation.bin", "procedure.bin", "text-properties.bin"
    };
    static const uint32_t sec_kinds[4] = {
        DRM_ANE_H16_SECTION_GENERIC, DRM_ANE_H16_SECTION_OPERATION,
        DRM_ANE_H16_SECTION_PROCEDURE, DRM_ANE_H16_SECTION_TEXT_PROPERTIES
    };

    uint8_t *sec_bufs[4] = { NULL, NULL, NULL, NULL };
    struct drm_ane_h16_section secs[4];
    memset(secs, 0, sizeof(secs));

    for (int i = 0; i < 4; i++) {
        char spath[1280];
        snprintf(spath, sizeof(spath), "%s/%s", sec_dir, sec_names[i]);
        size_t ssz = 0;
        sec_bufs[i] = read_file_all(spath, &ssz);
        if (!sec_bufs[i]) {
            fprintf(stderr, "error: cannot read section '%s': %s\n", spath, strerror(errno));
            goto fail;
        }
        secs[i].kind = sec_kinds[i];
        secs[i].size = (uint32_t)ssz;
        secs[i].data_ptr = (uint64_t)(uintptr_t)sec_bufs[i];
    }

    p->fd = ane_open_device(dev_override, &p->chip_family);
    if (p->fd < 0) goto fail;

    struct drm_ane_h16_load ld;
    memset(&ld, 0, sizeof(ld));
    ld.hwx_ptr = (uint64_t)(uintptr_t)hwx;
    ld.hwx_size = (uint64_t)hwx_sz;
    ld.sections_ptr = (uint64_t)(uintptr_t)secs;
    ld.section_count = DRM_ANE_H16_SECTIONS;

    if (ioctl(p->fd, DRM_IOCTL_ANE_H16_LOAD, &ld) != 0) {
        fprintf(stderr, "error: DRM_IOCTL_ANE_H16_LOAD failed for '%s': %s\n", hwx_path, strerror(errno));
        close(p->fd);
        p->fd = -1;
        goto fail;
    }

    p->surface_count = ld.surface_count;
    for (uint32_t i = 0; i < ld.surface_count && i < DRM_ANE_H16_SURFACES; i++) {
        p->surface_size[i] = ld.surface_size[i];
        p->surface_dir[i] = ld.surface_direction[i];
        if (ld.surface_direction[i] == 1u && p->in_idx < 0) p->in_idx = (int)i;
        if (ld.surface_direction[i] == 2u && p->out_idx < 0) p->out_idx = (int)i;
    }

    free(hwx);
    for (int i = 0; i < 4; i++) free(sec_bufs[i]);
    if (p->in_idx < 0 || p->out_idx < 0) {
        fprintf(stderr, "error: ANE program missing input/output surface\n");
        close(p->fd);
        p->fd = -1;
        return -1;
    }
    printf("ANE loaded: %s (H%u, surfaces=%u, in=%llu B, out=%llu B)\n",
           hwx_path, p->chip_family, p->surface_count,
           (unsigned long long)p->surface_size[p->in_idx],
           (unsigned long long)p->surface_size[p->out_idx]);
    return 0;

fail:
    free(hwx);
    for (int i = 0; i < 4; i++) free(sec_bufs[i]);
    return -1;
}

static void ane_close(struct ane_prog *p) {
    if (p->fd >= 0) {
        close(p->fd);
        p->fd = -1;
    }
}

/* ---- Dynamic Vulkan 1.3 Compute Context (dlopen libvulkan.so.1) ---- */

struct vk_buf {
    VkBuffer buf;
    VkDeviceMemory mem;
    VkDeviceSize size;
    void *mapped;
};

struct vk_img {
    VkImage img;
    VkDeviceMemory mem;
    VkImageView view;
    uint32_t width;
    uint32_t height;
};

struct vk_pipe {
    VkDescriptorSetLayout dsl;
    VkPipelineLayout pl;
    VkPipeline pipe;
};

struct vk_ctx {
    void *lib;
    VkInstance inst;
    VkPhysicalDevice pdev;
    VkDevice dev;
    VkQueue queue;
    uint32_t qf_idx;
    VkCommandPool cmd_pool;
    VkDescriptorPool desc_pool;
    VkQueryPool query_pool;
    VkPhysicalDeviceProperties props;
    VkPhysicalDeviceMemoryProperties mprops;
    bool has_timestamps;
    double ts_period_ms;
    bool has_ext_sync;
    bool has_cmat_f16_8x8;

    /* Function pointers */
    PFN_vkGetInstanceProcAddr vkGetInstanceProcAddr;
    PFN_vkCreateInstance vkCreateInstance;
    PFN_vkDestroyInstance vkDestroyInstance;
    PFN_vkEnumeratePhysicalDevices vkEnumeratePhysicalDevices;
    PFN_vkGetPhysicalDeviceProperties vkGetPhysicalDeviceProperties;
    PFN_vkGetPhysicalDeviceProperties2 vkGetPhysicalDeviceProperties2;
    PFN_vkGetPhysicalDeviceFeatures2 vkGetPhysicalDeviceFeatures2;
    PFN_vkEnumerateDeviceExtensionProperties vkEnumerateDeviceExtensionProperties;
    PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties vkGetPhysicalDeviceQueueFamilyProperties;
    PFN_vkGetPhysicalDeviceMemoryProperties vkGetPhysicalDeviceMemoryProperties;
    PFN_vkCreateDevice vkCreateDevice;
    PFN_vkGetDeviceProcAddr vkGetDeviceProcAddr;

    PFN_vkDestroyDevice vkDestroyDevice;
    PFN_vkGetDeviceQueue vkGetDeviceQueue;
    PFN_vkCreateBuffer vkCreateBuffer;
    PFN_vkDestroyBuffer vkDestroyBuffer;
    PFN_vkGetBufferMemoryRequirements vkGetBufferMemoryRequirements;
    PFN_vkCreateImage vkCreateImage;
    PFN_vkDestroyImage vkDestroyImage;
    PFN_vkGetImageMemoryRequirements vkGetImageMemoryRequirements;
    PFN_vkBindImageMemory vkBindImageMemory;
    PFN_vkCreateImageView vkCreateImageView;
    PFN_vkDestroyImageView vkDestroyImageView;
    PFN_vkAllocateMemory vkAllocateMemory;
    PFN_vkFreeMemory vkFreeMemory;
    PFN_vkMapMemory vkMapMemory;
    PFN_vkUnmapMemory vkUnmapMemory;
    PFN_vkBindBufferMemory vkBindBufferMemory;
    PFN_vkCreateShaderModule vkCreateShaderModule;
    PFN_vkDestroyShaderModule vkDestroyShaderModule;
    PFN_vkCreateDescriptorSetLayout vkCreateDescriptorSetLayout;
    PFN_vkDestroyDescriptorSetLayout vkDestroyDescriptorSetLayout;
    PFN_vkCreatePipelineLayout vkCreatePipelineLayout;
    PFN_vkDestroyPipelineLayout vkDestroyPipelineLayout;
    PFN_vkCreateComputePipelines vkCreateComputePipelines;
    PFN_vkDestroyPipeline vkDestroyPipeline;
    PFN_vkCreateDescriptorPool vkCreateDescriptorPool;
    PFN_vkDestroyDescriptorPool vkDestroyDescriptorPool;
    PFN_vkAllocateDescriptorSets vkAllocateDescriptorSets;
    PFN_vkUpdateDescriptorSets vkUpdateDescriptorSets;
    PFN_vkCreateCommandPool vkCreateCommandPool;
    PFN_vkDestroyCommandPool vkDestroyCommandPool;
    PFN_vkAllocateCommandBuffers vkAllocateCommandBuffers;
    PFN_vkFreeCommandBuffers vkFreeCommandBuffers;
    PFN_vkBeginCommandBuffer vkBeginCommandBuffer;
    PFN_vkEndCommandBuffer vkEndCommandBuffer;
    PFN_vkResetCommandBuffer vkResetCommandBuffer;
    PFN_vkCmdBindPipeline vkCmdBindPipeline;
    PFN_vkCmdBindDescriptorSets vkCmdBindDescriptorSets;
    PFN_vkCmdPushConstants vkCmdPushConstants;
    PFN_vkCmdDispatch vkCmdDispatch;
    PFN_vkCmdPipelineBarrier vkCmdPipelineBarrier;
    PFN_vkCmdCopyBuffer vkCmdCopyBuffer;
    PFN_vkCmdCopyBufferToImage vkCmdCopyBufferToImage;
    PFN_vkCmdCopyImageToBuffer vkCmdCopyImageToBuffer;
    PFN_vkCreateQueryPool vkCreateQueryPool;
    PFN_vkDestroyQueryPool vkDestroyQueryPool;
    PFN_vkCmdResetQueryPool vkCmdResetQueryPool;
    PFN_vkCmdWriteTimestamp vkCmdWriteTimestamp;
    PFN_vkGetQueryPoolResults vkGetQueryPoolResults;
    PFN_vkQueueSubmit vkQueueSubmit;
    PFN_vkQueueWaitIdle vkQueueWaitIdle;
    PFN_vkCreateFence vkCreateFence;
    PFN_vkDestroyFence vkDestroyFence;
    PFN_vkWaitForFences vkWaitForFences;
    PFN_vkResetFences vkResetFences;
    PFN_vkCreateSemaphore vkCreateSemaphore;
    PFN_vkDestroySemaphore vkDestroySemaphore;
    PFN_vkGetMemoryFdPropertiesKHR vkGetMemoryFdPropertiesKHR;
    PFN_vkGetSemaphoreFdKHR vkGetSemaphoreFdKHR;
    PFN_vkImportSemaphoreFdKHR vkImportSemaphoreFdKHR;
};

static int vk_find_mem_type(const struct vk_ctx *v, uint32_t bits, VkMemoryPropertyFlags req) {
    for (uint32_t i = 0; i < v->mprops.memoryTypeCount; i++) {
        if ((bits & (1u << i)) && ((v->mprops.memoryTypes[i].propertyFlags & req) == req))
            return (int)i;
    }
    return -1;
}

static void vk_ctx_destroy(struct vk_ctx *v) {
    if (v->dev) {
        if (v->queue && v->vkQueueWaitIdle) v->vkQueueWaitIdle(v->queue);
        if (v->query_pool) v->vkDestroyQueryPool(v->dev, v->query_pool, NULL);
        if (v->desc_pool) v->vkDestroyDescriptorPool(v->dev, v->desc_pool, NULL);
        if (v->cmd_pool) v->vkDestroyCommandPool(v->dev, v->cmd_pool, NULL);
        v->vkDestroyDevice(v->dev, NULL);
    }
    if (v->inst && v->vkDestroyInstance) v->vkDestroyInstance(v->inst, NULL);
    if (v->lib) dlclose(v->lib);
    memset(v, 0, sizeof(*v));
}

static int vk_ctx_init(struct vk_ctx *v, bool need_ext_dmabuf, bool allow_cmat) {
    memset(v, 0, sizeof(*v));
    v->lib = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!v->lib) {
        fprintf(stderr, "error: dlopen(libvulkan.so.1) failed: %s\n", dlerror());
        return -1;
    }
    v->vkGetInstanceProcAddr = (PFN_vkGetInstanceProcAddr)dlsym(v->lib, "vkGetInstanceProcAddr");
    if (!v->vkGetInstanceProcAddr) {
        fprintf(stderr, "error: vkGetInstanceProcAddr missing\n");
        vk_ctx_destroy(v);
        return -1;
    }

#define VK_LOAD_G(fn) do { v->fn = (PFN_##fn)v->vkGetInstanceProcAddr(VK_NULL_HANDLE, #fn); } while (0)
#define VK_LOAD_I(fn) do { v->fn = (PFN_##fn)v->vkGetInstanceProcAddr(v->inst, #fn); } while (0)
#define VK_LOAD_D(fn) do { v->fn = (PFN_##fn)v->vkGetDeviceProcAddr(v->dev, #fn); } while (0)

    VK_LOAD_G(vkCreateInstance);
    if (!v->vkCreateInstance) { vk_ctx_destroy(v); return -1; }

    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "fsr4-hybrid-bench",
        .apiVersion = VK_API_VERSION_1_3,
    };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
    };
    if (v->vkCreateInstance(&ici, NULL, &v->inst) != VK_SUCCESS) {
        fprintf(stderr, "error: vkCreateInstance (Vulkan 1.3) failed\n");
        vk_ctx_destroy(v);
        return -1;
    }

    VK_LOAD_I(vkDestroyInstance);
    VK_LOAD_I(vkEnumeratePhysicalDevices);
    VK_LOAD_I(vkGetPhysicalDeviceProperties);
    VK_LOAD_I(vkGetPhysicalDeviceProperties2);
    VK_LOAD_I(vkGetPhysicalDeviceFeatures2);
    VK_LOAD_I(vkEnumerateDeviceExtensionProperties);
    VK_LOAD_I(vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR);
    VK_LOAD_I(vkGetPhysicalDeviceQueueFamilyProperties);
    VK_LOAD_I(vkGetPhysicalDeviceMemoryProperties);
    VK_LOAD_I(vkCreateDevice);
    VK_LOAD_I(vkGetDeviceProcAddr);

    uint32_t pdev_cnt = 0;
    v->vkEnumeratePhysicalDevices(v->inst, &pdev_cnt, NULL);
    if (pdev_cnt == 0) {
        fprintf(stderr, "error: no Vulkan physical devices found\n");
        vk_ctx_destroy(v);
        return -1;
    }
    VkPhysicalDevice phys[8];
    if (pdev_cnt > 8) pdev_cnt = 8;
    v->vkEnumeratePhysicalDevices(v->inst, &pdev_cnt, phys);
    v->pdev = phys[0];
    for (uint32_t i = 0; i < pdev_cnt; i++) {
        VkPhysicalDeviceProperties p;
        v->vkGetPhysicalDeviceProperties(phys[i], &p);
        if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ||
            p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
            v->pdev = phys[i];
            break;
        }
    }

    v->vkGetPhysicalDeviceProperties(v->pdev, &v->props);
    v->vkGetPhysicalDeviceMemoryProperties(v->pdev, &v->mprops);

    bool dev_has_cmat_ext = false;
    if (allow_cmat && v->vkEnumerateDeviceExtensionProperties) {
        uint32_t ext_cnt = 0;
        v->vkEnumerateDeviceExtensionProperties(v->pdev, NULL, &ext_cnt, NULL);
        if (ext_cnt > 0) {
            VkExtensionProperties *exts = (VkExtensionProperties *)calloc(ext_cnt, sizeof(*exts));
            if (exts) {
                v->vkEnumerateDeviceExtensionProperties(v->pdev, NULL, &ext_cnt, exts);
                for (uint32_t i = 0; i < ext_cnt; i++) {
                    if (strcmp(exts[i].extensionName, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME) == 0) {
                        dev_has_cmat_ext = true;
                        break;
                    }
                }
                free(exts);
            }
        }
    }

    VkPhysicalDeviceCooperativeMatrixFeaturesKHR feat_cmat_q = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR,
    };
    VkPhysicalDeviceVulkan12Features feat12_q = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
        .pNext = dev_has_cmat_ext ? (void *)&feat_cmat_q : NULL,
    };
    VkPhysicalDeviceVulkan11Features feat11_q = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
        .pNext = &feat12_q,
    };
    VkPhysicalDeviceFeatures2 feat2_q = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
        .pNext = &feat11_q,
    };
    v->vkGetPhysicalDeviceFeatures2(v->pdev, &feat2_q);
    if (!feat11_q.storageBuffer16BitAccess || !feat12_q.shaderFloat16) {
        fprintf(stderr, "error: GPU missing required FP16 features (16bitStorage=%u shaderFloat16=%u)\n",
                feat11_q.storageBuffer16BitAccess, feat12_q.shaderFloat16);
        vk_ctx_destroy(v);
        return -1;
    }

    bool use_cmat = false;
    if (allow_cmat && dev_has_cmat_ext && feat_cmat_q.cooperativeMatrix &&
        feat12_q.vulkanMemoryModel && v->vkGetPhysicalDeviceProperties2 &&
        v->vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR) {
        VkPhysicalDeviceSubgroupProperties sg_props = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
        };
        VkPhysicalDeviceProperties2 props2 = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
            .pNext = &sg_props,
        };
        v->vkGetPhysicalDeviceProperties2(v->pdev, &props2);
        if (sg_props.subgroupSize == 32u) {
            uint32_t cm_cnt = 0;
            v->vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(v->pdev, &cm_cnt, NULL);
            if (cm_cnt > 0) {
                VkCooperativeMatrixPropertiesKHR *cm =
                    (VkCooperativeMatrixPropertiesKHR *)calloc(cm_cnt, sizeof(*cm));
                if (cm) {
                    for (uint32_t i = 0; i < cm_cnt; i++) {
                        cm[i].sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
                    }
                    v->vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(v->pdev, &cm_cnt, cm);
                    for (uint32_t i = 0; i < cm_cnt; i++) {
                        if (cm[i].MSize == 8u && cm[i].NSize == 8u && cm[i].KSize == 8u &&
                            cm[i].AType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                            cm[i].BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                            cm[i].CType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                            cm[i].ResultType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                            cm[i].scope == VK_SCOPE_SUBGROUP_KHR &&
                            cm[i].saturatingAccumulation == VK_FALSE) {
                            use_cmat = true;
                            break;
                        }
                    }
                    free(cm);
                }
            }
        }
    }
#ifdef FSR4_BENCH_FORCE_CMAT_EMU
    if (allow_cmat) {
        v->has_cmat_f16_8x8 = true;
    }
#else
    v->has_cmat_f16_8x8 = use_cmat;
#endif

    printf("Vulkan device: %s (API %u.%u.%u, tsPeriod=%.2f ns, path=%s)\n",
           v->props.deviceName,
           VK_VERSION_MAJOR(v->props.apiVersion),
           VK_VERSION_MINOR(v->props.apiVersion),
           VK_VERSION_PATCH(v->props.apiVersion),
           (double)v->props.limits.timestampPeriod,
           v->has_cmat_f16_8x8 ? "cmat-8x8-fp16" : "scalar-2x2-fp16");

    uint32_t qf_cnt = 0;
    v->vkGetPhysicalDeviceQueueFamilyProperties(v->pdev, &qf_cnt, NULL);
    VkQueueFamilyProperties qfs[16];
    if (qf_cnt > 16) qf_cnt = 16;
    v->vkGetPhysicalDeviceQueueFamilyProperties(v->pdev, &qf_cnt, qfs);
    v->qf_idx = 0;
    for (uint32_t i = 0; i < qf_cnt; i++) {
        if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            v->qf_idx = i;
            break;
        }
    }
    v->has_timestamps = (v->props.limits.timestampComputeAndGraphics != 0 &&
                         qfs[v->qf_idx].timestampValidBits > 0 &&
                         v->props.limits.timestampPeriod > 0.0f);
    v->ts_period_ms = (double)v->props.limits.timestampPeriod / 1e6;

    const char *exts_en[8];
    uint32_t ext_en_cnt = 0;
    if (need_ext_dmabuf) {
        exts_en[ext_en_cnt++] = "VK_KHR_external_memory_fd";
        exts_en[ext_en_cnt++] = "VK_EXT_external_memory_dma_buf";
        exts_en[ext_en_cnt++] = "VK_KHR_external_semaphore_fd";
        exts_en[ext_en_cnt++] = "VK_EXT_queue_family_foreign";
    }
    if (use_cmat) {
        exts_en[ext_en_cnt++] = VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME;
    }

    VkPhysicalDeviceCooperativeMatrixFeaturesKHR feat_cmat_en = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR,
        .cooperativeMatrix = VK_TRUE,
    };
    VkPhysicalDeviceVulkan12Features feat12_en = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
        .pNext = use_cmat ? (void *)&feat_cmat_en : NULL,
        .shaderFloat16 = VK_TRUE,
        .vulkanMemoryModel = use_cmat ? VK_TRUE : VK_FALSE,
        .vulkanMemoryModelDeviceScope = (use_cmat && feat12_q.vulkanMemoryModelDeviceScope) ? VK_TRUE : VK_FALSE,
    };
    VkPhysicalDeviceVulkan11Features feat11_en = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
        .pNext = &feat12_en,
        .storageBuffer16BitAccess = VK_TRUE,
    };

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = v->qf_idx,
        .queueCount = 1,
        .pQueuePriorities = &prio,
    };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext = &feat11_en,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
        .enabledExtensionCount = ext_en_cnt,
        .ppEnabledExtensionNames = ext_en_cnt ? exts_en : NULL,
    };
    if (v->vkCreateDevice(v->pdev, &dci, NULL, &v->dev) != VK_SUCCESS) {
        fprintf(stderr, "error: vkCreateDevice failed (need_ext_dmabuf=%d, use_cmat=%d)\n",
                need_ext_dmabuf ? 1 : 0, use_cmat ? 1 : 0);
        vk_ctx_destroy(v);
        return -1;
    }
    v->has_ext_sync = need_ext_dmabuf;

    VK_LOAD_D(vkDestroyDevice);
    VK_LOAD_D(vkGetDeviceQueue);
    VK_LOAD_D(vkCreateBuffer);
    VK_LOAD_D(vkDestroyBuffer);
    VK_LOAD_D(vkGetBufferMemoryRequirements);
    VK_LOAD_D(vkCreateImage);
    VK_LOAD_D(vkDestroyImage);
    VK_LOAD_D(vkGetImageMemoryRequirements);
    VK_LOAD_D(vkBindImageMemory);
    VK_LOAD_D(vkCreateImageView);
    VK_LOAD_D(vkDestroyImageView);
    VK_LOAD_D(vkAllocateMemory);
    VK_LOAD_D(vkFreeMemory);
    VK_LOAD_D(vkMapMemory);
    VK_LOAD_D(vkUnmapMemory);
    VK_LOAD_D(vkBindBufferMemory);
    VK_LOAD_D(vkCreateShaderModule);
    VK_LOAD_D(vkDestroyShaderModule);
    VK_LOAD_D(vkCreateDescriptorSetLayout);
    VK_LOAD_D(vkDestroyDescriptorSetLayout);
    VK_LOAD_D(vkCreatePipelineLayout);
    VK_LOAD_D(vkDestroyPipelineLayout);
    VK_LOAD_D(vkCreateComputePipelines);
    VK_LOAD_D(vkDestroyPipeline);
    VK_LOAD_D(vkCreateDescriptorPool);
    VK_LOAD_D(vkDestroyDescriptorPool);
    VK_LOAD_D(vkAllocateDescriptorSets);
    VK_LOAD_D(vkUpdateDescriptorSets);
    VK_LOAD_D(vkCreateCommandPool);
    VK_LOAD_D(vkDestroyCommandPool);
    VK_LOAD_D(vkAllocateCommandBuffers);
    VK_LOAD_D(vkFreeCommandBuffers);
    VK_LOAD_D(vkBeginCommandBuffer);
    VK_LOAD_D(vkEndCommandBuffer);
    VK_LOAD_D(vkResetCommandBuffer);
    VK_LOAD_D(vkCmdBindPipeline);
    VK_LOAD_D(vkCmdBindDescriptorSets);
    VK_LOAD_D(vkCmdPushConstants);
    VK_LOAD_D(vkCmdDispatch);
    VK_LOAD_D(vkCmdPipelineBarrier);
    VK_LOAD_D(vkCmdCopyBuffer);
    VK_LOAD_D(vkCmdCopyBufferToImage);
    VK_LOAD_D(vkCmdCopyImageToBuffer);
    VK_LOAD_D(vkCreateQueryPool);
    VK_LOAD_D(vkDestroyQueryPool);
    VK_LOAD_D(vkCmdResetQueryPool);
    VK_LOAD_D(vkCmdWriteTimestamp);
    VK_LOAD_D(vkGetQueryPoolResults);
    VK_LOAD_D(vkQueueSubmit);
    VK_LOAD_D(vkQueueWaitIdle);
    VK_LOAD_D(vkCreateFence);
    VK_LOAD_D(vkDestroyFence);
    VK_LOAD_D(vkWaitForFences);
    VK_LOAD_D(vkResetFences);
    VK_LOAD_D(vkCreateSemaphore);
    VK_LOAD_D(vkDestroySemaphore);
    if (need_ext_dmabuf) {
        VK_LOAD_D(vkGetMemoryFdPropertiesKHR);
        VK_LOAD_D(vkGetSemaphoreFdKHR);
        VK_LOAD_D(vkImportSemaphoreFdKHR);
    }

    v->vkGetDeviceQueue(v->dev, v->qf_idx, 0, &v->queue);

    VkCommandPoolCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = v->qf_idx,
    };
    if (v->vkCreateCommandPool(v->dev, &cpci, NULL, &v->cmd_pool) != VK_SUCCESS) {
        vk_ctx_destroy(v);
        return -1;
    }

    VkDescriptorPoolSize dps[2] = {
        { .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 512u },
        { .type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  .descriptorCount = 64u },
    };
    VkDescriptorPoolCreateInfo dpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 128u,
        .poolSizeCount = 2u,
        .pPoolSizes = dps,
    };
    if (v->vkCreateDescriptorPool(v->dev, &dpci, NULL, &v->desc_pool) != VK_SUCCESS) {
        vk_ctx_destroy(v);
        return -1;
    }

    if (v->has_timestamps) {
        VkQueryPoolCreateInfo qpci = {
            .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
            .queryType = VK_QUERY_TYPE_TIMESTAMP,
            .queryCount = 32u,
        };
        if (v->vkCreateQueryPool(v->dev, &qpci, NULL, &v->query_pool) != VK_SUCCESS) {
            v->has_timestamps = false;
        }
    }
    return 0;
}

static int vk_buf_create(struct vk_ctx *v, VkDeviceSize size, VkBufferUsageFlags usage,
                         VkMemoryPropertyFlags mem_flags, struct vk_buf *out) {
    memset(out, 0, sizeof(*out));
    if (size < 16u) size = 16u;
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = size,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    if (v->vkCreateBuffer(v->dev, &bci, NULL, &out->buf) != VK_SUCCESS) return -1;
    VkMemoryRequirements req;
    v->vkGetBufferMemoryRequirements(v->dev, out->buf, &req);
    int mt = vk_find_mem_type(v, req.memoryTypeBits, mem_flags);
    if (mt < 0) {
        v->vkDestroyBuffer(v->dev, out->buf, NULL);
        out->buf = VK_NULL_HANDLE;
        return -1;
    }
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size,
        .memoryTypeIndex = (uint32_t)mt,
    };
    if (v->vkAllocateMemory(v->dev, &mai, NULL, &out->mem) != VK_SUCCESS) {
        v->vkDestroyBuffer(v->dev, out->buf, NULL);
        out->buf = VK_NULL_HANDLE;
        return -1;
    }
    if (v->vkBindBufferMemory(v->dev, out->buf, out->mem, 0) != VK_SUCCESS) {
        v->vkFreeMemory(v->dev, out->mem, NULL);
        v->vkDestroyBuffer(v->dev, out->buf, NULL);
        memset(out, 0, sizeof(*out));
        return -1;
    }
    out->size = size;
    if (mem_flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) {
        v->vkMapMemory(v->dev, out->mem, 0, size, 0, &out->mapped);
    }
    return 0;
}

static int vk_buf_import_dmabuf(struct vk_ctx *v, int *fd_inout, VkDeviceSize size,
                                VkBufferUsageFlags usage, struct vk_buf *out) {
    memset(out, 0, sizeof(*out));
    VkExternalMemoryBufferCreateInfo embci = {
        .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
        .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
    };
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .pNext = &embci,
        .size = size,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    if (v->vkCreateBuffer(v->dev, &bci, NULL, &out->buf) != VK_SUCCESS) return -1;
    VkMemoryRequirements req;
    v->vkGetBufferMemoryRequirements(v->dev, out->buf, &req);
    VkMemoryFdPropertiesKHR fdp = { .sType = VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR };
    if (v->vkGetMemoryFdPropertiesKHR(v->dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
                                      *fd_inout, &fdp) != VK_SUCCESS) {
        v->vkDestroyBuffer(v->dev, out->buf, NULL);
        out->buf = VK_NULL_HANDLE;
        return -1;
    }
    uint32_t mask = req.memoryTypeBits & fdp.memoryTypeBits;
    int mt = -1;
    for (uint32_t i = 0; i < v->mprops.memoryTypeCount; i++) {
        if (mask & (1u << i)) { mt = (int)i; break; }
    }
    if (mt < 0) {
        v->vkDestroyBuffer(v->dev, out->buf, NULL);
        out->buf = VK_NULL_HANDLE;
        return -1;
    }
    VkMemoryDedicatedAllocateInfo ded = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
        .buffer = out->buf,
    };
    VkImportMemoryFdInfoKHR imp = {
        .sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR,
        .pNext = &ded,
        .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
        .fd = *fd_inout,
    };
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .pNext = &imp,
        .allocationSize = (req.size > size) ? req.size : size,
        .memoryTypeIndex = (uint32_t)mt,
    };
    if (v->vkAllocateMemory(v->dev, &mai, NULL, &out->mem) != VK_SUCCESS) {
        v->vkDestroyBuffer(v->dev, out->buf, NULL);
        out->buf = VK_NULL_HANDLE;
        return -1;
    }
    *fd_inout = -1; /* fd ownership transferred to Vulkan */
    if (v->vkBindBufferMemory(v->dev, out->buf, out->mem, 0) != VK_SUCCESS) {
        v->vkFreeMemory(v->dev, out->mem, NULL);
        v->vkDestroyBuffer(v->dev, out->buf, NULL);
        memset(out, 0, sizeof(*out));
        return -1;
    }
    out->size = size;
    return 0;
}

static void vk_buf_destroy(struct vk_ctx *v, struct vk_buf *b) {
    if (b->mapped && b->mem) v->vkUnmapMemory(v->dev, b->mem);
    if (b->buf) v->vkDestroyBuffer(v->dev, b->buf, NULL);
    if (b->mem) v->vkFreeMemory(v->dev, b->mem, NULL);
    memset(b, 0, sizeof(*b));
}

static int vk_img_create(struct vk_ctx *v, uint32_t width, uint32_t height, struct vk_img *out) {
    memset(out, 0, sizeof(*out));
    VkImageCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = VK_FORMAT_R16G16B16A16_SFLOAT,
        .extent = { width, height, 1u },
        .mipLevels = 1u,
        .arrayLayers = 1u,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    if (v->vkCreateImage(v->dev, &ici, NULL, &out->img) != VK_SUCCESS) return -1;
    VkMemoryRequirements req;
    v->vkGetImageMemoryRequirements(v->dev, out->img, &req);
    int mt = vk_find_mem_type(v, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mt < 0) mt = vk_find_mem_type(v, req.memoryTypeBits, 0);
    if (mt < 0) { v->vkDestroyImage(v->dev, out->img, NULL); out->img = VK_NULL_HANDLE; return -1; }
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size,
        .memoryTypeIndex = (uint32_t)mt,
    };
    if (v->vkAllocateMemory(v->dev, &mai, NULL, &out->mem) != VK_SUCCESS) {
        v->vkDestroyImage(v->dev, out->img, NULL);
        out->img = VK_NULL_HANDLE;
        return -1;
    }
    v->vkBindImageMemory(v->dev, out->img, out->mem, 0);
    VkImageViewCreateInfo ivci = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = out->img,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = VK_FORMAT_R16G16B16A16_SFLOAT,
        .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u },
    };
    if (v->vkCreateImageView(v->dev, &ivci, NULL, &out->view) != VK_SUCCESS) {
        v->vkFreeMemory(v->dev, out->mem, NULL);
        v->vkDestroyImage(v->dev, out->img, NULL);
        memset(out, 0, sizeof(*out));
        return -1;
    }
    out->width = width;
    out->height = height;
    return 0;
}

static void vk_img_destroy(struct vk_ctx *v, struct vk_img *im) {
    if (im->view) v->vkDestroyImageView(v->dev, im->view, NULL);
    if (im->img) v->vkDestroyImage(v->dev, im->img, NULL);
    if (im->mem) v->vkFreeMemory(v->dev, im->mem, NULL);
    memset(im, 0, sizeof(*im));
}

static int vk_pipe_create(struct vk_ctx *v, fsr4_hybrid_shader_id_t sid,
                          const VkDescriptorType *types, uint32_t binding_cnt,
                          uint32_t pc_size, struct vk_pipe *out) {
    memset(out, 0, sizeof(*out));
    const uint32_t *words = NULL;
    size_t word_cnt = 0;
    if (!fsr4_hybrid_get_shader_spv(sid, &words, &word_cnt)) return -1;

    VkDescriptorSetLayoutBinding bindings[8];
    for (uint32_t i = 0; i < binding_cnt; i++) {
        memset(&bindings[i], 0, sizeof(bindings[i]));
        bindings[i].binding = i;
        bindings[i].descriptorType = types[i];
        bindings[i].descriptorCount = 1u;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dslci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = binding_cnt,
        .pBindings = bindings,
    };
    if (v->vkCreateDescriptorSetLayout(v->dev, &dslci, NULL, &out->dsl) != VK_SUCCESS) return -1;

    VkPushConstantRange pcr = {
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        .offset = 0u,
        .size = pc_size,
    };
    VkPipelineLayoutCreateInfo plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1u,
        .pSetLayouts = &out->dsl,
        .pushConstantRangeCount = pc_size ? 1u : 0u,
        .pPushConstantRanges = pc_size ? &pcr : NULL,
    };
    if (v->vkCreatePipelineLayout(v->dev, &plci, NULL, &out->pl) != VK_SUCCESS) {
        v->vkDestroyDescriptorSetLayout(v->dev, out->dsl, NULL);
        memset(out, 0, sizeof(*out));
        return -1;
    }

    VkShaderModuleCreateInfo smci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = word_cnt * sizeof(uint32_t),
        .pCode = words,
    };
    VkShaderModule sm = VK_NULL_HANDLE;
    if (v->vkCreateShaderModule(v->dev, &smci, NULL, &sm) != VK_SUCCESS) {
        v->vkDestroyPipelineLayout(v->dev, out->pl, NULL);
        v->vkDestroyDescriptorSetLayout(v->dev, out->dsl, NULL);
        memset(out, 0, sizeof(*out));
        return -1;
    }

    VkComputePipelineCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = sm,
            .pName = "main",
        },
        .layout = out->pl,
    };
    VkResult res = v->vkCreateComputePipelines(v->dev, VK_NULL_HANDLE, 1u, &cpci, NULL, &out->pipe);
    v->vkDestroyShaderModule(v->dev, sm, NULL);
    if (res != VK_SUCCESS) {
        v->vkDestroyPipelineLayout(v->dev, out->pl, NULL);
        v->vkDestroyDescriptorSetLayout(v->dev, out->dsl, NULL);
        memset(out, 0, sizeof(*out));
        return -1;
    }
    return 0;
}

static void vk_pipe_destroy(struct vk_ctx *v, struct vk_pipe *p) {
    if (p->pipe) v->vkDestroyPipeline(v->dev, p->pipe, NULL);
    if (p->pl) v->vkDestroyPipelineLayout(v->dev, p->pl, NULL);
    if (p->dsl) v->vkDestroyDescriptorSetLayout(v->dev, p->dsl, NULL);
    memset(p, 0, sizeof(*p));
}

static int vk_run_oneshot(struct vk_ctx *v, VkCommandBuffer cmd) {
    v->vkEndCommandBuffer(cmd);
    VkFence fence = VK_NULL_HANDLE;
    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    v->vkCreateFence(v->dev, &fci, NULL, &fence);
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1u,
        .pCommandBuffers = &cmd,
    };
    int rc = 0;
    if (v->vkQueueSubmit(v->queue, 1u, &si, fence) != VK_SUCCESS ||
        v->vkWaitForFences(v->dev, 1u, &fence, VK_TRUE, 10000000000ULL) != VK_SUCCESS) {
        rc = -1;
    }
    v->vkDestroyFence(v->dev, fence, NULL);
    v->vkFreeCommandBuffers(v->dev, v->cmd_pool, 1u, &cmd);
    return rc;
}

static VkCommandBuffer vk_begin_oneshot(struct vk_ctx *v) {
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = v->cmd_pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1u,
    };
    v->vkAllocateCommandBuffers(v->dev, &cbai, &cmd);
    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    v->vkBeginCommandBuffer(cmd, &bi);
    return cmd;
}

static void vk_cmd_compute_barrier(struct vk_ctx *v, VkCommandBuffer cmd) {
    VkMemoryBarrier mb = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
    };
    v->vkCmdPipelineBarrier(cmd,
                            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                            0, 1u, &mb, 0, NULL, 0, NULL);
}

static int vk_upload_buffer(struct vk_ctx *v, const void *src_data, size_t bytes, struct vk_buf *dst) {
    struct vk_buf stg;
    if (vk_buf_create(v, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                      &stg) != 0)
        return -1;
    memcpy(stg.mapped, src_data, bytes);
    VkCommandBuffer cmd = vk_begin_oneshot(v);
    VkBufferCopy cpy = { .srcOffset = 0, .dstOffset = 0, .size = bytes };
    v->vkCmdCopyBuffer(cmd, stg.buf, dst->buf, 1u, &cpy);
    int rc = vk_run_oneshot(v, cmd);
    vk_buf_destroy(v, &stg);
    return rc;
}

static int vk_init_images_with_input(struct vk_ctx *v, uint32_t width, uint32_t height,
                                     const uint16_t *tex0_rgba, const uint16_t *tex1_rgba,
                                     struct vk_img *in0, struct vk_img *in1,
                                     struct vk_img *out0, struct vk_img *out1) {
    size_t img_bytes = (size_t)width * (size_t)height * 4u * sizeof(uint16_t);
    struct vk_buf stg0, stg1;
    if (vk_buf_create(v, img_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                      &stg0) != 0)
        return -1;
    if (vk_buf_create(v, img_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                      &stg1) != 0) {
        vk_buf_destroy(v, &stg0);
        return -1;
    }
    memcpy(stg0.mapped, tex0_rgba, img_bytes);
    memcpy(stg1.mapped, tex1_rgba, img_bytes);

    VkCommandBuffer cmd = vk_begin_oneshot(v);
    VkImage imgs[4] = { in0->img, in1->img, out0->img, out1->img };
    VkImageMemoryBarrier b_init[4];
    for (int i = 0; i < 4; i++) {
        memset(&b_init[i], 0, sizeof(b_init[i]));
        b_init[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b_init[i].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        b_init[i].newLayout = (i < 2) ? VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL : VK_IMAGE_LAYOUT_GENERAL;
        b_init[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b_init[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b_init[i].image = imgs[i];
        b_init[i].subresourceRange = (VkImageSubresourceRange){ VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u };
        b_init[i].dstAccessMask = (i < 2) ? VK_ACCESS_TRANSFER_WRITE_BIT : VK_ACCESS_SHADER_WRITE_BIT;
    }
    v->vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                            VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                            0, 0, NULL, 0, NULL, 4u, b_init);

    VkBufferImageCopy bic = {
        .bufferOffset = 0,
        .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u },
        .imageExtent = { width, height, 1u },
    };
    v->vkCmdCopyBufferToImage(cmd, stg0.buf, in0->img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1u, &bic);
    v->vkCmdCopyBufferToImage(cmd, stg1.buf, in1->img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1u, &bic);

    VkImageMemoryBarrier b_gen[2];
    for (int i = 0; i < 2; i++) {
        memset(&b_gen[i], 0, sizeof(b_gen[i]));
        b_gen[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b_gen[i].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b_gen[i].newLayout = VK_IMAGE_LAYOUT_GENERAL;
        b_gen[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b_gen[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b_gen[i].image = imgs[i];
        b_gen[i].subresourceRange = (VkImageSubresourceRange){ VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u };
        b_gen[i].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        b_gen[i].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    }
    v->vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                            0, 0, NULL, 0, NULL, 2u, b_gen);

    int rc = vk_run_oneshot(v, cmd);
    vk_buf_destroy(v, &stg0);
    vk_buf_destroy(v, &stg1);
    return rc;
}

static int vk_readback_images(struct vk_ctx *v, struct vk_img *out0, struct vk_img *out1,
                              uint16_t *dst0_rgba, uint16_t *dst1_rgba) {
    size_t img_bytes = (size_t)out0->width * (size_t)out0->height * 4u * sizeof(uint16_t);
    struct vk_buf stg0, stg1;
    if (vk_buf_create(v, img_bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                      &stg0) != 0)
        return -1;
    if (vk_buf_create(v, img_bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                      &stg1) != 0) {
        vk_buf_destroy(v, &stg0);
        return -1;
    }

    VkCommandBuffer cmd = vk_begin_oneshot(v);
    VkImage imgs[2] = { out0->img, out1->img };
    VkImageMemoryBarrier b_src[2];
    for (int i = 0; i < 2; i++) {
        memset(&b_src[i], 0, sizeof(b_src[i]));
        b_src[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b_src[i].oldLayout = VK_IMAGE_LAYOUT_GENERAL;
        b_src[i].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        b_src[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b_src[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b_src[i].image = imgs[i];
        b_src[i].subresourceRange = (VkImageSubresourceRange){ VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u };
        b_src[i].srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        b_src[i].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    }
    v->vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                            VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 2u, b_src);

    VkBufferImageCopy bic = {
        .bufferOffset = 0,
        .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u },
        .imageExtent = { out0->width, out0->height, 1u },
    };
    v->vkCmdCopyImageToBuffer(cmd, out0->img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, stg0.buf, 1u, &bic);
    v->vkCmdCopyImageToBuffer(cmd, out1->img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, stg1.buf, 1u, &bic);

    for (int i = 0; i < 2; i++) {
        b_src[i].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        b_src[i].newLayout = VK_IMAGE_LAYOUT_GENERAL;
        b_src[i].srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        b_src[i].dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    }
    v->vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, NULL, 0, NULL, 2u, b_src);

    int rc = vk_run_oneshot(v, cmd);
    if (rc == 0) {
        memcpy(dst0_rgba, stg0.mapped, img_bytes);
        memcpy(dst1_rgba, stg1.mapped, img_bytes);
    }
    vk_buf_destroy(v, &stg0);
    vk_buf_destroy(v, &stg1);
    return rc;
}

static int write_dump_out_nchw_f16(const char *path, uint32_t w, uint32_t h,
                                   const uint16_t *out0_rgba, const uint16_t *out1_rgba) {
    size_t plane = (size_t)w * (size_t)h;
    size_t total_elems = plane * 8u;
    uint16_t *nchw = (uint16_t *)malloc(total_elems * sizeof(uint16_t));
    if (!nchw) return -1;

    for (uint32_t y = 0u; y < h; y++) {
        for (uint32_t x = 0u; x < w; x++) {
            size_t px = (size_t)y * w + x;
            size_t pidx = px * 4u;
            nchw[0u * plane + px] = out0_rgba[pidx + 0u];
            nchw[1u * plane + px] = out0_rgba[pidx + 1u];
            nchw[2u * plane + px] = out0_rgba[pidx + 2u];
            nchw[3u * plane + px] = out0_rgba[pidx + 3u];
            nchw[4u * plane + px] = out1_rgba[pidx + 0u];
            nchw[5u * plane + px] = out1_rgba[pidx + 1u];
            nchw[6u * plane + px] = out1_rgba[pidx + 2u];
            nchw[7u * plane + px] = out1_rgba[pidx + 3u];
        }
    }

    FILE *fp = fopen(path, "wb");
    if (!fp) {
        fprintf(stderr, "error: cannot open --dump-out '%s': %s\n", path, strerror(errno));
        free(nchw);
        return -1;
    }
    size_t bytes = total_elems * sizeof(uint16_t);
    bool ok = (fwrite(nchw, 1u, bytes, fp) == bytes);
    if (fclose(fp) != 0) ok = false;
    free(nchw);
    if (!ok) {
        fprintf(stderr, "error: failed writing --dump-out '%s'\n", path);
        return -1;
    }
    printf("[dump-out] wrote [8, %u, %u] FP16 (%zu bytes) -> %s\n", h, w, bytes, path);
    return 0;
}

static int vk_dump_images_to_file(struct vk_ctx *v, struct vk_img *out0, struct vk_img *out1,
                                  const char *path) {
    size_t n_pix = (size_t)out0->width * (size_t)out0->height;
    uint16_t *o0 = (uint16_t *)malloc(n_pix * 4u * sizeof(uint16_t));
    uint16_t *o1 = (uint16_t *)malloc(n_pix * 4u * sizeof(uint16_t));
    if (!o0 || !o1) {
        free(o0); free(o1);
        return -1;
    }
    int rc = vk_readback_images(v, out0, out1, o0, o1);
    if (rc == 0) {
        rc = write_dump_out_nchw_f16(path, out0->width, out0->height, o0, o1);
    }
    free(o0); free(o1);
    return rc;
}

/* ---- Real 39-Conv FSR 4.1 U-Net Weights (via libfsr4_hybrid) & CPU FP32 Reference ---- */

static int bench_load_weights(const char *weights_dir, uint32_t ssbo_align,
                              fsr4_hybrid_weights_t *fw) {
    if (weights_dir && weights_dir[0] != '\0') {
        if (!fsr4_hybrid_load_weights_dir(weights_dir, fw)) {
            fprintf(stderr, "error: failed to load FSR 4 weights from '%s'\n", weights_dir);
            return -1;
        }
        printf("Weights: loaded real 39-conv FSR 4.1 weights from %s (%zu B)\n",
               weights_dir, fw->blob_bytes);
        return 0;
    }
    if (!fsr4_hybrid_weights_init_synthetic(ssbo_align, fw)) {
        fprintf(stderr, "error: failed to allocate synthetic FSR 4 weights\n");
        return -1;
    }
    return 0;
}

/*
 * Exact deterministic FP16 input generator matching fsr4_layer_e2e.c and
 * verify_real_fsr4_reference.py bit-for-bit.
 * Every value is an exact integer multiple of 2^-10 in [-0.5, +1.0), so
 * FP32 -> FP16 conversion is bit-exact with zero rounding discrepancy.
 */
static void fill_deterministic_input(uint32_t w, uint32_t h, uint16_t *tex0, uint16_t *tex1) {
    for (uint32_t y = 0u; y < h; y++) {
        uint32_t y_hash = y * 668265263u;
        for (uint32_t x = 0u; x < w; x++) {
            size_t idx = ((size_t)y * (size_t)w + (size_t)x) * 4u;
            uint16_t ch[8];
            for (uint32_t c = 0u; c < 7u; c++) {
                uint32_t hv = (x * 374761393u) ^ y_hash ^ (c * 2246822519u) ^ 0x9E3779B9u;
                hv = (hv ^ (hv >> 13)) * 1274126177u;
                hv = hv ^ (hv >> 16);
                uint32_t ramp = ((x & 63u) + (y & 63u) + c * 7u) & 127u;
                int32_t k = ((int32_t)(hv & 1023u) - 512) + 4 * (int32_t)ramp;
                ch[c] = f32_to_f16((float)k * (1.0f / 1024.0f));
            }
            ch[7] = 0u;
            tex0[idx + 0u] = ch[0];
            tex0[idx + 1u] = ch[1];
            tex0[idx + 2u] = ch[2];
            tex0[idx + 3u] = ch[3];
            tex1[idx + 0u] = ch[4];
            tex1[idx + 1u] = ch[5];
            tex1[idx + 2u] = ch[6];
            tex1[idx + 3u] = ch[7];
        }
    }
}

/* ---- Exact CPU FP32 Reference of the 39-Conv Real FSR 4.1 U-Net ---- */

static inline size_t cpu_idx(uint32_t c, uint32_t y, uint32_t x, uint32_t h, uint32_t w) {
    return ((size_t)c * h + y) * w + x;
}

static void cpu_conv1x1(const float *src, const uint16_t *wf, const uint16_t *bf,
                        const float *res, float *dst, uint32_t h, uint32_t w,
                        uint32_t cin, uint32_t cout, bool relu, bool add_res) {
    for (uint32_t oc = 0; oc < cout; oc++) {
        float b = f16_to_f32(bf[oc]);
        const uint16_t *wrow = wf + (size_t)oc * cin;
        for (uint32_t y = 0; y < h; y++) {
            for (uint32_t x = 0; x < w; x++) {
                float sum = b;
                for (uint32_t ic = 0; ic < cin; ic++) {
                    sum += src[cpu_idx(ic, y, x, h, w)] * f16_to_f32(wrow[ic]);
                }
                if (relu && sum < 0.0f) sum = 0.0f;
                if (add_res && res) sum += res[cpu_idx(oc, y, x, h, w)];
                dst[cpu_idx(oc, y, x, h, w)] = sum;
            }
        }
    }
}

static void cpu_dense3x3(const float *src, const uint16_t *wf, const uint16_t *bf,
                         float *dst, uint32_t h, uint32_t w, uint32_t cin, uint32_t cout) {
    for (uint32_t oc = 0; oc < cout; oc++) {
        float b = f16_to_f32(bf[oc]);
        for (uint32_t y = 0; y < h; y++) {
            for (uint32_t x = 0; x < w; x++) {
                float sum = b;
                for (uint32_t ic = 0; ic < cin; ic++) {
                    const uint16_t *wk = wf + ((size_t)oc * cin + ic) * 9u;
                    for (int ky = -1; ky <= 1; ky++) {
                        int sy = (int)y + ky;
                        if (sy < 0 || sy >= (int)h) continue;
                        for (int kx = -1; kx <= 1; kx++) {
                            int sx = (int)x + kx;
                            if (sx < 0 || sx >= (int)w) continue;
                            uint32_t ki = (uint32_t)((ky + 1) * 3 + (kx + 1));
                            sum += src[cpu_idx(ic, (uint32_t)sy, (uint32_t)sx, h, w)] * f16_to_f32(wk[ki]);
                        }
                    }
                }
                dst[cpu_idx(oc, y, x, h, w)] = sum;
            }
        }
    }
}

static void cpu_pconv3x3(const float *src, const uint16_t *wf, const uint16_t *bf,
                         float *dst, uint32_t h, uint32_t w, uint32_t total_c,
                         uint32_t pconv_c, uint32_t groups) {
    uint32_t c_per_g = pconv_c / groups;
    for (uint32_t oc = 0; oc < pconv_c; oc++) {
        uint32_t grp = oc / c_per_g;
        uint32_t ic_start = grp * c_per_g;
        float b = f16_to_f32(bf[oc]);
        for (uint32_t y = 0; y < h; y++) {
            for (uint32_t x = 0; x < w; x++) {
                float sum = b;
                for (uint32_t ic_l = 0; ic_l < c_per_g; ic_l++) {
                    uint32_t ic = ic_start + ic_l;
                    const uint16_t *wk = wf + ((size_t)oc * c_per_g + ic_l) * 9u;
                    for (int ky = -1; ky <= 1; ky++) {
                        int sy = (int)y + ky;
                        if (sy < 0 || sy >= (int)h) continue;
                        for (int kx = -1; kx <= 1; kx++) {
                            int sx = (int)x + kx;
                            if (sx < 0 || sx >= (int)w) continue;
                            uint32_t ki = (uint32_t)((ky + 1) * 3 + (kx + 1));
                            sum += src[cpu_idx(ic, (uint32_t)sy, (uint32_t)sx, h, w)] * f16_to_f32(wk[ki]);
                        }
                    }
                }
                dst[cpu_idx(oc, y, x, h, w)] = sum;
            }
        }
    }
    for (uint32_t c = pconv_c; c < total_c; c++) {
        memcpy(dst + cpu_idx(c, 0, 0, h, w), src + cpu_idx(c, 0, 0, h, w),
               (size_t)h * w * sizeof(float));
    }
}

static void cpu_down2x2(const float *src, const uint16_t *wf, const uint16_t *bf,
                        float *dst, uint32_t in_h, uint32_t in_w, uint32_t cin, uint32_t cout) {
    uint32_t out_h = in_h / 2u, out_w = in_w / 2u;
    for (uint32_t oc = 0; oc < cout; oc++) {
        float b = f16_to_f32(bf[oc]);
        for (uint32_t oy = 0; oy < out_h; oy++) {
            for (uint32_t ox = 0; ox < out_w; ox++) {
                float sum = b;
                for (uint32_t ic = 0; ic < cin; ic++) {
                    const uint16_t *wk = wf + ((size_t)oc * cin + ic) * 4u;
                    for (uint32_t dy = 0; dy < 2u; dy++) {
                        uint32_t iy = (oy * 2u + dy < in_h) ? (oy * 2u + dy) : (in_h - 1u);
                        for (uint32_t dx = 0; dx < 2u; dx++) {
                            uint32_t ix = (ox * 2u + dx < in_w) ? (ox * 2u + dx) : (in_w - 1u);
                            sum += src[cpu_idx(ic, iy, ix, in_h, in_w)] * f16_to_f32(wk[dy * 2u + dx]);
                        }
                    }
                }
                dst[cpu_idx(oc, oy, ox, out_h, out_w)] = sum;
            }
        }
    }
}

static void cpu_up2x2_add(const float *src, const float *skip, const uint16_t *wf, const uint16_t *bf4,
                          float *dst, uint32_t in_h, uint32_t in_w, uint32_t cin, uint32_t cout) {
    uint32_t out_h = in_h * 2u, out_w = in_w * 2u;
    for (uint32_t oc = 0; oc < cout; oc++) {
        for (uint32_t iy = 0; iy < in_h; iy++) {
            for (uint32_t ix = 0; ix < in_w; ix++) {
                for (uint32_t dy = 0; dy < 2u; dy++) {
                    for (uint32_t dx = 0; dx < 2u; dx++) {
                        uint32_t ph = dy * 2u + dx;
                        float sum = f16_to_f32(bf4[oc * 4u + ph]);
                        for (uint32_t ic = 0; ic < cin; ic++) {
                            float xv = src[cpu_idx(ic, iy, ix, in_h, in_w)];
                            sum += xv * f16_to_f32(wf[((size_t)oc * cin + ic) * 4u + ph]);
                        }
                        uint32_t oy = iy * 2u + dy, ox = ix * 2u + dx;
                        sum += skip[cpu_idx(oc, oy, ox, out_h, out_w)];
                        dst[cpu_idx(oc, oy, ox, out_h, out_w)] = sum;
                    }
                }
            }
        }
    }
}

static void cpu_run_fsr4_s23_only(uint32_t w2, uint32_t h2,
                                  const float *s2_in, const fsr4_hybrid_weights_t *fw,
                                  float *s2_out) {
    uint32_t w3 = w2 / 2u, h3 = h2 / 2u;
    float *s2_a   = (float *)calloc((size_t)32u * h2 * w2, sizeof(float));
    float *s2_b   = (float *)calloc((size_t)32u * h2 * w2, sizeof(float));
    float *s2_sk  = (float *)calloc((size_t)32u * h2 * w2, sizeof(float));
    float *s2_exp = (float *)calloc((size_t)64u * h2 * w2, sizeof(float));
    float *s3_a   = (float *)calloc((size_t)64u * h3 * w3, sizeof(float));
    float *s3_b   = (float *)calloc((size_t)64u * h3 * w3, sizeof(float));
    float *s3_exp = (float *)calloc((size_t)128u * h3 * w3, sizeof(float));
    memcpy(s2_a, s2_in, (size_t)32u * h2 * w2 * sizeof(float));

#define W(id) fsr4_hybrid_layer_w(fw, id)
#define B(id) fsr4_hybrid_layer_b(fw, id)

    cpu_pconv3x3(s2_a, W(FSR4_LAYER_E2_B0_PC), B(FSR4_LAYER_E2_B0_PC), s2_b, h2, w2, 32u, 16u, 1u);
    cpu_conv1x1(s2_b, W(FSR4_LAYER_E2_B0_EXP), B(FSR4_LAYER_E2_B0_EXP), NULL, s2_exp, h2, w2, 32u, 64u, true, false);
    cpu_conv1x1(s2_exp, W(FSR4_LAYER_E2_B0_CON), B(FSR4_LAYER_E2_B0_CON), s2_a, s2_b, h2, w2, 64u, 32u, false, true);

    cpu_pconv3x3(s2_b, W(FSR4_LAYER_E2_B1_PC), B(FSR4_LAYER_E2_B1_PC), s2_a, h2, w2, 32u, 16u, 1u);
    cpu_conv1x1(s2_a, W(FSR4_LAYER_E2_B1_EXP), B(FSR4_LAYER_E2_B1_EXP), NULL, s2_exp, h2, w2, 32u, 64u, true, false);
    cpu_conv1x1(s2_exp, W(FSR4_LAYER_E2_B1_CON), B(FSR4_LAYER_E2_B1_CON), s2_b, s2_sk, h2, w2, 64u, 32u, false, true);

    cpu_down2x2(s2_sk, W(FSR4_LAYER_DOWN23), B(FSR4_LAYER_DOWN23), s3_a, h2, w2, 32u, 64u);
    cpu_pconv3x3(s3_a, W(FSR4_LAYER_B3_B0_GP), B(FSR4_LAYER_B3_B0_GP), s3_b, h3, w3, 64u, 32u, 2u);
    cpu_conv1x1(s3_b, W(FSR4_LAYER_B3_B0_EXP), B(FSR4_LAYER_B3_B0_EXP), NULL, s3_exp, h3, w3, 64u, 128u, true, false);
    cpu_conv1x1(s3_exp, W(FSR4_LAYER_B3_B0_CON), B(FSR4_LAYER_B3_B0_CON), s3_a, s3_b, h3, w3, 128u, 64u, false, true);

    cpu_pconv3x3(s3_b, W(FSR4_LAYER_B3_B1_GP), B(FSR4_LAYER_B3_B1_GP), s3_a, h3, w3, 64u, 32u, 2u);
    cpu_conv1x1(s3_a, W(FSR4_LAYER_B3_B1_EXP), B(FSR4_LAYER_B3_B1_EXP), NULL, s3_exp, h3, w3, 64u, 128u, true, false);
    cpu_conv1x1(s3_exp, W(FSR4_LAYER_B3_B1_CON), B(FSR4_LAYER_B3_B1_CON), s3_b, s3_a, h3, w3, 128u, 64u, false, true);

    cpu_pconv3x3(s3_a, W(FSR4_LAYER_B3_B2_GP), B(FSR4_LAYER_B3_B2_GP), s3_b, h3, w3, 64u, 32u, 2u);
    cpu_conv1x1(s3_b, W(FSR4_LAYER_B3_B2_EXP), B(FSR4_LAYER_B3_B2_EXP), NULL, s3_exp, h3, w3, 64u, 128u, true, false);
    cpu_conv1x1(s3_exp, W(FSR4_LAYER_B3_B2_CON), B(FSR4_LAYER_B3_B2_CON), s3_a, s3_b, h3, w3, 128u, 64u, false, true);

    cpu_up2x2_add(s3_b, s2_sk, W(FSR4_LAYER_UP32), B(FSR4_LAYER_UP32), s2_a, h3, w3, 64u, 32u);
    cpu_pconv3x3(s2_a, W(FSR4_LAYER_D2_B0_PC), B(FSR4_LAYER_D2_B0_PC), s2_b, h2, w2, 32u, 16u, 1u);
    cpu_conv1x1(s2_b, W(FSR4_LAYER_D2_B0_EXP), B(FSR4_LAYER_D2_B0_EXP), NULL, s2_exp, h2, w2, 32u, 64u, true, false);
    cpu_conv1x1(s2_exp, W(FSR4_LAYER_D2_B0_CON), B(FSR4_LAYER_D2_B0_CON), s2_a, s2_b, h2, w2, 64u, 32u, false, true);

    cpu_pconv3x3(s2_b, W(FSR4_LAYER_D2_B1_PC), B(FSR4_LAYER_D2_B1_PC), s2_a, h2, w2, 32u, 16u, 1u);
    cpu_conv1x1(s2_a, W(FSR4_LAYER_D2_B1_EXP), B(FSR4_LAYER_D2_B1_EXP), NULL, s2_exp, h2, w2, 32u, 64u, true, false);
    cpu_conv1x1(s2_exp, W(FSR4_LAYER_D2_B1_CON), B(FSR4_LAYER_D2_B1_CON), s2_b, s2_out, h2, w2, 64u, 32u, false, true);

#undef W
#undef B

    free(s2_a); free(s2_b); free(s2_sk); free(s2_exp);
    free(s3_a); free(s3_b); free(s3_exp);
}

static void cpu_run_fsr4_unet(uint32_t w, uint32_t h, const uint16_t *tex0, const uint16_t *tex1,
                              const fsr4_hybrid_weights_t *fw, float *out8_planar) {
    uint32_t w1 = w / 2u, h1 = h / 2u;
    uint32_t w2 = w1 / 2u, h2 = h1 / 2u;

    float *s2d    = (float *)calloc((size_t)28u * h1 * w1, sizeof(float));
    float *s1_a   = (float *)calloc((size_t)16u * h1 * w1, sizeof(float));
    float *s1_b   = (float *)calloc((size_t)16u * h1 * w1, sizeof(float));
    float *s1_sk  = (float *)calloc((size_t)16u * h1 * w1, sizeof(float));
    float *s1_exp = (float *)calloc((size_t)32u * h1 * w1, sizeof(float));
    float *s2_in  = (float *)calloc((size_t)32u * h2 * w2, sizeof(float));
    float *s2_out = (float *)calloc((size_t)32u * h2 * w2, sizeof(float));

    /* S2D pack (matches tile_pack_s2d.comp CRD order) */
    for (uint32_t gy = 0; gy < h1; gy++) {
        for (uint32_t gx = 0; gx < w1; gx++) {
            for (uint32_t dy = 0; dy < 2u; dy++) {
                uint32_t py = gy * 2u + dy;
                for (uint32_t dx = 0; dx < 2u; dx++) {
                    uint32_t px = gx * 2u + dx;
                    uint32_t ph = dy * 2u + dx;
                    size_t pidx = ((size_t)py * w + px) * 4u;
                    for (uint32_t c = 0; c < 4u; c++)
                        s2d[cpu_idx(c * 4u + ph, gy, gx, h1, w1)] = f16_to_f32(tex0[pidx + c]);
                    for (uint32_t c = 0; c < 3u; c++)
                        s2d[cpu_idx((4u + c) * 4u + ph, gy, gx, h1, w1)] = f16_to_f32(tex1[pidx + c]);
                }
            }
        }
    }

#define W(id) fsr4_hybrid_layer_w(fw, id)
#define B(id) fsr4_hybrid_layer_b(fw, id)

    /* Stem */
    cpu_conv1x1(s2d, W(FSR4_LAYER_STEM), B(FSR4_LAYER_STEM), NULL, s1_a, h1, w1, 28u, 16u, false, false);
    /* Scale 1 Enc b0, b1 */
    cpu_dense3x3(s1_a, W(FSR4_LAYER_E1_B0_C3), B(FSR4_LAYER_E1_B0_C3), s1_b, h1, w1, 16u, 16u);
    cpu_conv1x1(s1_b, W(FSR4_LAYER_E1_B0_EXP), B(FSR4_LAYER_E1_B0_EXP), NULL, s1_exp, h1, w1, 16u, 32u, true, false);
    cpu_conv1x1(s1_exp, W(FSR4_LAYER_E1_B0_CON), B(FSR4_LAYER_E1_B0_CON), s1_a, s1_b, h1, w1, 32u, 16u, false, true);

    cpu_dense3x3(s1_b, W(FSR4_LAYER_E1_B1_C3), B(FSR4_LAYER_E1_B1_C3), s1_a, h1, w1, 16u, 16u);
    cpu_conv1x1(s1_a, W(FSR4_LAYER_E1_B1_EXP), B(FSR4_LAYER_E1_B1_EXP), NULL, s1_exp, h1, w1, 16u, 32u, true, false);
    cpu_conv1x1(s1_exp, W(FSR4_LAYER_E1_B1_CON), B(FSR4_LAYER_E1_B1_CON), s1_b, s1_sk, h1, w1, 32u, 16u, false, true);

    /* Down 1->2 + Scale 2+3 */
    cpu_down2x2(s1_sk, W(FSR4_LAYER_DOWN12), B(FSR4_LAYER_DOWN12), s2_in, h1, w1, 16u, 32u);
    cpu_run_fsr4_s23_only(w2, h2, s2_in, fw, s2_out);

    /* Up 2->1 + Skip 1 */
    cpu_up2x2_add(s2_out, s1_sk, W(FSR4_LAYER_UP21), B(FSR4_LAYER_UP21), s1_a, h2, w2, 32u, 16u);
    /* Scale 1 Dec b0, b1 */
    cpu_dense3x3(s1_a, W(FSR4_LAYER_D1_B0_C3), B(FSR4_LAYER_D1_B0_C3), s1_b, h1, w1, 16u, 16u);
    cpu_conv1x1(s1_b, W(FSR4_LAYER_D1_B0_EXP), B(FSR4_LAYER_D1_B0_EXP), NULL, s1_exp, h1, w1, 16u, 32u, true, false);
    cpu_conv1x1(s1_exp, W(FSR4_LAYER_D1_B0_CON), B(FSR4_LAYER_D1_B0_CON), s1_a, s1_b, h1, w1, 32u, 16u, false, true);

    cpu_dense3x3(s1_b, W(FSR4_LAYER_D1_B1_C3), B(FSR4_LAYER_D1_B1_C3), s1_a, h1, w1, 16u, 16u);
    cpu_conv1x1(s1_a, W(FSR4_LAYER_D1_B1_EXP), B(FSR4_LAYER_D1_B1_EXP), NULL, s1_exp, h1, w1, 16u, 32u, true, false);
    cpu_conv1x1(s1_exp, W(FSR4_LAYER_D1_B1_CON), B(FSR4_LAYER_D1_B1_CON), s1_b, s1_a, h1, w1, 32u, 16u, false, true);

    /* Head 16 -> 32 pre-D2S */
    cpu_conv1x1(s1_a, W(FSR4_LAYER_HEAD), B(FSR4_LAYER_HEAD), NULL, s1_exp, h1, w1, 16u, 32u, false, false);

#undef W
#undef B

    /* 2x2 D2S unpack to [8, H, W] */
    for (uint32_t y = 0; y < h; y++) {
        uint32_t gy = y >> 1u;
        for (uint32_t x = 0; x < w; x++) {
            uint32_t gx = x >> 1u;
            uint32_t ph = ((y & 1u) << 1u) | (x & 1u);
            for (uint32_t c = 0; c < 8u; c++) {
                out8_planar[cpu_idx(c, y, x, h, w)] = s1_exp[cpu_idx(c * 4u + ph, gy, gx, h1, w1)];
            }
        }
    }

    free(s2d); free(s1_a); free(s1_b); free(s1_sk); free(s1_exp);
    free(s2_in); free(s2_out);
}

/* ---- Fused 16-Dispatch Real FSR 4.1 U-Net (weights packed by libfsr4_hybrid) ---- */

#define G_STEM          FSR4_GPU_SLICE_STEM
#define G_E1_B0         FSR4_GPU_SLICE_E1_B0
#define G_E1_B1         FSR4_GPU_SLICE_E1_B1
#define G_DOWN12        FSR4_GPU_SLICE_DOWN12
#define G_E2_B0         FSR4_GPU_SLICE_E2_B0
#define G_E2_B1         FSR4_GPU_SLICE_E2_B1
#define G_DOWN23        FSR4_GPU_SLICE_DOWN23
#define G_B3_B0         FSR4_GPU_SLICE_B3_B0
#define G_B3_B1         FSR4_GPU_SLICE_B3_B1
#define G_B3_B2         FSR4_GPU_SLICE_B3_B2
#define G_UP32          FSR4_GPU_SLICE_UP32
#define G_D2_B0         FSR4_GPU_SLICE_D2_B0
#define G_D2_B1         FSR4_GPU_SLICE_D2_B1
#define G_UP21          FSR4_GPU_SLICE_UP21
#define G_D1_B0         FSR4_GPU_SLICE_D1_B0
#define G_D1_B1_HEAD    FSR4_GPU_SLICE_D1_B1_HEAD
#define G_UP16_ANE      FSR4_GPU_SLICE_UP16_ANE
#define FSR4_GPU_SLICE_COUNT FSR4_HYBRID_GPU_SLICE_COUNT

#define FSR4_PROFILE_STAGES 11

static const char *const k_profile_stage_names[FSR4_PROFILE_STAGES] = {
    "stem", "s1_enc", "down12", "s2_enc", "down23",
    "s3_bot", "up32", "s2_dec", "up21", "s1_dec0", "s1_dec1+hd"
};

static void print_profile_table(const char *title, const char *const *names,
                                double *const *stage_ms, int num_stages, int iters) {
    double sum_p50 = 0.0;
    double *p50s  = (double *)calloc((size_t)num_stages, sizeof(double));
    double *means = (double *)calloc((size_t)num_stages, sizeof(double));
    double *mins  = (double *)calloc((size_t)num_stages, sizeof(double));
    for (int s = 0; s < num_stages; s++) {
        struct bench_stats st = compute_stats(stage_ms[s], iters);
        p50s[s]  = st.p50_ms;
        means[s] = st.mean_ms;
        mins[s]  = st.min_ms;
        sum_p50 += st.p50_ms;
    }
    printf("\n--- Per-Stage Vulkan Timestamp Breakdown (%s, iters=%d) ---\n", title, iters);
    printf("  %-12s  %9s  %9s  %9s  %7s\n", "stage", "p50 (us)", "mean (us)", "min (us)", "share");
    for (int s = 0; s < num_stages; s++) {
        double pct = (sum_p50 > 0.0) ? (100.0 * p50s[s] / sum_p50) : 0.0;
        printf("  %-12s  %9.1f  %9.1f  %9.1f  %6.1f%%\n",
               names[s], p50s[s] * 1000.0, means[s] * 1000.0, mins[s] * 1000.0, pct);
    }
    printf("  %-12s  %9.1f  (%.3f ms)\n", "SUM(p50)", sum_p50 * 1000.0, sum_p50);
    free(p50s); free(means); free(mins);
}

struct gpu_unet {
    uint32_t out_w, out_h;
    uint32_t strip_in_y, strip_padded_h;
    uint32_t w1, h1, w2, h2, w3, h3;
    uint32_t head_out_mode; /* 0 = direct D2S outTex0/1, 1 = planar b_s1_exp */
    uint32_t out_y_limit;   /* 0 = out_h; >0 = clamp direct D2S outTex0/1 writes to [0..out_y_limit) */
    fsr4_surface_layout_t l_s1_exp_planar;

    struct vk_pipe p_pack, p_stem, p_s1, p_s1_head, p_s2, p_s3, p_down, p_up, p_stitch;
    struct vk_buf b_weights;
    struct vk_buf b_s1_a, b_s1_b, b_s1_skip, b_s1_exp_planar;
    struct vk_buf b_s2_a, b_s2_b, b_s2_skip;
    struct vk_buf b_s3_a, b_s3_b;

    VkDescriptorSet ds_slice[FSR4_GPU_SLICE_COUNT];
    VkDescriptorSet ds_stitch;
};

static void gpu_unet_destroy(struct vk_ctx *v, struct gpu_unet *g) {
    vk_buf_destroy(v, &g->b_weights);
    vk_buf_destroy(v, &g->b_s1_a);
    vk_buf_destroy(v, &g->b_s1_b);
    vk_buf_destroy(v, &g->b_s1_skip);
    vk_buf_destroy(v, &g->b_s1_exp_planar);
    vk_buf_destroy(v, &g->b_s2_a);
    vk_buf_destroy(v, &g->b_s2_b);
    vk_buf_destroy(v, &g->b_s2_skip);
    vk_buf_destroy(v, &g->b_s3_a);
    vk_buf_destroy(v, &g->b_s3_b);
    vk_pipe_destroy(v, &g->p_pack);
    vk_pipe_destroy(v, &g->p_stem);
    vk_pipe_destroy(v, &g->p_s1);
    vk_pipe_destroy(v, &g->p_s1_head);
    vk_pipe_destroy(v, &g->p_s2);
    vk_pipe_destroy(v, &g->p_s3);
    vk_pipe_destroy(v, &g->p_down);
    vk_pipe_destroy(v, &g->p_up);
    vk_pipe_destroy(v, &g->p_stitch);
    memset(g, 0, sizeof(*g));
}

static VkDescriptorSet alloc_ds(struct vk_ctx *v, VkDescriptorSetLayout dsl) {
    VkDescriptorSet ds = VK_NULL_HANDLE;
    VkDescriptorSetAllocateInfo dsai = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = v->desc_pool,
        .descriptorSetCount = 1u,
        .pSetLayouts = &dsl,
    };
    if (v->vkAllocateDescriptorSets(v->dev, &dsai, &ds) != VK_SUCCESS) return VK_NULL_HANDLE;
    return ds;
}

static void write_ds_bufs(struct vk_ctx *v, VkDescriptorSet ds,
                          const VkDescriptorBufferInfo *infos, uint32_t count) {
    VkWriteDescriptorSet w[8];
    for (uint32_t i = 0; i < count; i++) {
        memset(&w[i], 0, sizeof(w[i]));
        w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[i].dstSet = ds;
        w[i].dstBinding = i;
        w[i].descriptorCount = 1u;
        w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w[i].pBufferInfo = &infos[i];
    }
    v->vkUpdateDescriptorSets(v->dev, count, w, 0, NULL);
}

static void bind_3buf(struct vk_ctx *v, struct gpu_unet *g, const fsr4_hybrid_gpu_weights_t *gw,
                      VkDescriptorSetLayout dsl, int sid, VkBuffer src, VkBuffer dst) {
    g->ds_slice[sid] = alloc_ds(v, dsl);
    VkDescriptorBufferInfo bi[3] = {
        { src, 0, VK_WHOLE_SIZE },
        { g->b_weights.buf, gw->slices[sid].off, gw->slices[sid].bytes },
        { dst, 0, VK_WHOLE_SIZE },
    };
    write_ds_bufs(v, g->ds_slice[sid], bi, 3u);
}

static void bind_up_packed(struct vk_ctx *v, struct gpu_unet *g, const fsr4_hybrid_gpu_weights_t *gw,
                           int sid, VkBuffer src, VkBuffer skip, VkBuffer dst) {
    g->ds_slice[sid] = alloc_ds(v, g->p_up.dsl);
    VkDescriptorBufferInfo bi[4] = {
        { src, 0, VK_WHOLE_SIZE },
        { skip, 0, VK_WHOLE_SIZE },
        { g->b_weights.buf, gw->slices[sid].off, gw->slices[sid].bytes },
        { dst, 0, VK_WHOLE_SIZE },
    };
    write_ds_bufs(v, g->ds_slice[sid], bi, 4u);
}

static int gpu_unet_init(struct vk_ctx *v, struct gpu_unet *g, const fsr4_hybrid_weights_t *fw,
                         uint32_t out_w, uint32_t out_h, uint32_t strip_in_y, uint32_t strip_padded_h,
                         uint32_t out_y_limit,
                         struct vk_img *in0, struct vk_img *in1,
                         struct vk_img *out0, struct vk_img *out1,
                         VkBuffer ane_stitch_buf, bool force_planar) {
    memset(g, 0, sizeof(*g));
    g->out_w = out_w;
    g->out_h = out_h;
    g->strip_in_y = strip_in_y;
    g->strip_padded_h = strip_padded_h;
    g->head_out_mode = force_planar ? 1u : 0u;
    g->out_y_limit = out_y_limit;
    uint32_t exec_w = fsr4_align_up_u32(out_w, 8u);
    uint32_t exec_h = fsr4_align_up_u32(strip_padded_h, 8u);
    g->w1 = exec_w / 2u; g->h1 = exec_h / 2u;
    g->w2 = g->w1 / 2u;  g->h2 = g->h1 / 2u;
    g->w3 = g->w2 / 2u;  g->h3 = g->h2 / 2u;

    fsr4_surface_layout_compute(32u, g->h1, g->w1, &g->l_s1_exp_planar);

    uint64_t s1_bytes = fsr4_gpu_packed_skip_bytes(16u, g->h1, g->w1);
    uint64_t s2_bytes = fsr4_gpu_packed_skip_bytes(32u, g->h2, g->w2);
    uint64_t s3_bytes = fsr4_gpu_packed_skip_bytes(64u, g->h3, g->w3);
    uint64_t s1_planar_bytes = (g->head_out_mode == 1u) ? g->l_s1_exp_planar.total_bytes : 256u;

    fsr4_hybrid_gpu_weights_t gw;
    if (!fsr4_hybrid_pack_gpu_weights(fw, (uint32_t)v->props.limits.minStorageBufferOffsetAlignment,
                                      v->has_cmat_f16_8x8, &gw)) {
        fprintf(stderr, "error: failed to pack GPU weights\n");
        return -1;
    }

    static const VkDescriptorType t_pack[3] = {
        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
    };
    static const VkDescriptorType t_stem[4] = {
        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
    };
    static const VkDescriptorType t_3ssbo[3] = {
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
    };
    static const VkDescriptorType t_4ssbo[4] = {
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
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

    fsr4_hybrid_shader_id_t sh_s1      = v->has_cmat_f16_8x8 ? FSR4_SHADER_GPU_UNET_S1_BLOCK_CMAT      : FSR4_SHADER_GPU_UNET_S1_BLOCK;
    fsr4_hybrid_shader_id_t sh_s1_head = v->has_cmat_f16_8x8 ? FSR4_SHADER_GPU_UNET_S1_BLOCK_HEAD_CMAT : FSR4_SHADER_GPU_UNET_S1_BLOCK_HEAD;
    fsr4_hybrid_shader_id_t sh_s2      = v->has_cmat_f16_8x8 ? FSR4_SHADER_GPU_UNET_S2_BLOCK_CMAT      : FSR4_SHADER_GPU_UNET_S2_BLOCK;
    fsr4_hybrid_shader_id_t sh_s3      = v->has_cmat_f16_8x8 ? FSR4_SHADER_GPU_UNET_S3_BLOCK_CMAT      : FSR4_SHADER_GPU_UNET_S3_BLOCK;
    fsr4_hybrid_shader_id_t sh_down    = v->has_cmat_f16_8x8 ? FSR4_SHADER_GPU_UNET_DOWN2X2_PACKED_CMAT : FSR4_SHADER_GPU_UNET_DOWN2X2_PACKED;
    fsr4_hybrid_shader_id_t sh_up      = v->has_cmat_f16_8x8 ? FSR4_SHADER_GPU_UNET_UP2X2_PACKED_CMAT   : FSR4_SHADER_GPU_UNET_UP2X2_PACKED;

    if (vk_pipe_create(v, FSR4_SHADER_TILE_PACK_S2D, t_pack, 3u, sizeof(fsr4_pc_tile_pack_s2d_t), &g->p_pack) != 0 ||
        vk_pipe_create(v, FSR4_SHADER_GPU_UNET_STEM_S2D, t_stem, 4u, sizeof(fsr4_pc_stem_s2d_t), &g->p_stem) != 0 ||
        vk_pipe_create(v, sh_s1, t_3ssbo, 3u, sizeof(fsr4_pc_fused_block_t), &g->p_s1) != 0 ||
        vk_pipe_create(v, sh_s1_head, t_head, 5u, sizeof(fsr4_pc_s1_block_head_t), &g->p_s1_head) != 0 ||
        vk_pipe_create(v, sh_s2, t_3ssbo, 3u, sizeof(fsr4_pc_fused_block_t), &g->p_s2) != 0 ||
        vk_pipe_create(v, sh_s3, t_3ssbo, 3u, sizeof(fsr4_pc_fused_block_t), &g->p_s3) != 0 ||
        vk_pipe_create(v, sh_down, t_3ssbo, 3u, sizeof(fsr4_pc_down2x2_packed_t), &g->p_down) != 0 ||
        vk_pipe_create(v, sh_up, t_4ssbo, 4u, sizeof(fsr4_pc_up2x2_packed_t), &g->p_up) != 0 ||
        vk_pipe_create(v, FSR4_SHADER_TILE_STITCH, t_stitch, 4u, sizeof(fsr4_pc_tile_stitch_t), &g->p_stitch) != 0) {
        fprintf(stderr, "error: failed to create fused FSR 4.1 U-Net Vulkan compute pipelines\n");
        fsr4_hybrid_gpu_weights_free(&gw);
        gpu_unet_destroy(v, g);
        return -1;
    }

    VkBufferUsageFlags su = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VkMemoryPropertyFlags dl = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    if (vk_buf_create(v, gw.blob_bytes, su, dl, &g->b_weights) != 0 ||
        vk_upload_buffer(v, gw.blob, gw.blob_bytes, &g->b_weights) != 0 ||
        vk_buf_create(v, s1_bytes, su, dl, &g->b_s1_a) != 0 ||
        vk_buf_create(v, s1_bytes, su, dl, &g->b_s1_b) != 0 ||
        vk_buf_create(v, s1_bytes, su, dl, &g->b_s1_skip) != 0 ||
        vk_buf_create(v, s1_planar_bytes, su, dl, &g->b_s1_exp_planar) != 0 ||
        vk_buf_create(v, s2_bytes, su, dl, &g->b_s2_a) != 0 ||
        vk_buf_create(v, s2_bytes, su, dl, &g->b_s2_b) != 0 ||
        vk_buf_create(v, s2_bytes, su, dl, &g->b_s2_skip) != 0 ||
        vk_buf_create(v, s3_bytes, su, dl, &g->b_s3_a) != 0 ||
        vk_buf_create(v, s3_bytes, su, dl, &g->b_s3_b) != 0) {
        fprintf(stderr, "error: failed to allocate packed GPU U-Net buffers\n");
        fsr4_hybrid_gpu_weights_free(&gw);
        gpu_unet_destroy(v, g);
        return -1;
    }

    /* 1. Fused S2D + Stem */
    g->ds_slice[G_STEM] = alloc_ds(v, g->p_stem.dsl);
    VkDescriptorImageInfo di_in0  = { VK_NULL_HANDLE, in0->view, VK_IMAGE_LAYOUT_GENERAL };
    VkDescriptorImageInfo di_in1  = { VK_NULL_HANDLE, in1->view, VK_IMAGE_LAYOUT_GENERAL };
    VkDescriptorBufferInfo bi_ws  = { g->b_weights.buf, gw.slices[G_STEM].off, gw.slices[G_STEM].bytes };
    VkDescriptorBufferInfo bi_s1a = { g->b_s1_a.buf, 0, VK_WHOLE_SIZE };
    VkWriteDescriptorSet wst[4] = {
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = g->ds_slice[G_STEM], .dstBinding = 0,
          .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &di_in0 },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = g->ds_slice[G_STEM], .dstBinding = 1,
          .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &di_in1 },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = g->ds_slice[G_STEM], .dstBinding = 2,
          .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi_ws },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = g->ds_slice[G_STEM], .dstBinding = 3,
          .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi_s1a },
    };
    v->vkUpdateDescriptorSets(v->dev, 4u, wst, 0, NULL);

    /* 2..15. Fused Encoder / Bottleneck / Decoder blocks & Down/Up */
    bind_3buf(v, g, &gw, g->p_s1.dsl, G_E1_B0, g->b_s1_a.buf, g->b_s1_b.buf);
    bind_3buf(v, g, &gw, g->p_s1.dsl, G_E1_B1, g->b_s1_b.buf, g->b_s1_skip.buf);
    bind_3buf(v, g, &gw, g->p_down.dsl, G_DOWN12, g->b_s1_skip.buf, g->b_s2_a.buf);

    bind_3buf(v, g, &gw, g->p_s2.dsl, G_E2_B0, g->b_s2_a.buf, g->b_s2_b.buf);
    bind_3buf(v, g, &gw, g->p_s2.dsl, G_E2_B1, g->b_s2_b.buf, g->b_s2_skip.buf);
    bind_3buf(v, g, &gw, g->p_down.dsl, G_DOWN23, g->b_s2_skip.buf, g->b_s3_a.buf);

    bind_3buf(v, g, &gw, g->p_s3.dsl, G_B3_B0, g->b_s3_a.buf, g->b_s3_b.buf);
    bind_3buf(v, g, &gw, g->p_s3.dsl, G_B3_B1, g->b_s3_b.buf, g->b_s3_a.buf);
    bind_3buf(v, g, &gw, g->p_s3.dsl, G_B3_B2, g->b_s3_a.buf, g->b_s3_b.buf);

    bind_up_packed(v, g, &gw, G_UP32, g->b_s3_b.buf, g->b_s2_skip.buf, g->b_s2_a.buf);
    bind_3buf(v, g, &gw, g->p_s2.dsl, G_D2_B0, g->b_s2_a.buf, g->b_s2_b.buf);
    bind_3buf(v, g, &gw, g->p_s2.dsl, G_D2_B1, g->b_s2_b.buf, g->b_s2_a.buf);

    bind_up_packed(v, g, &gw, G_UP21, g->b_s2_a.buf, g->b_s1_skip.buf, g->b_s1_a.buf);
    bind_3buf(v, g, &gw, g->p_s1.dsl, G_D1_B0, g->b_s1_a.buf, g->b_s1_b.buf);

    /* 16. Fused s1_dec.b1 + Head (16->32) + 2x2 D2S */
    g->ds_slice[G_D1_B1_HEAD] = alloc_ds(v, g->p_s1_head.dsl);
    VkDescriptorBufferInfo bi_s1b = { g->b_s1_b.buf, 0, VK_WHOLE_SIZE };
    VkDescriptorBufferInfo bi_wh  = { g->b_weights.buf, gw.slices[G_D1_B1_HEAD].off, gw.slices[G_D1_B1_HEAD].bytes };
    VkDescriptorImageInfo di_out0 = { VK_NULL_HANDLE, out0->view, VK_IMAGE_LAYOUT_GENERAL };
    VkDescriptorImageInfo di_out1 = { VK_NULL_HANDLE, out1->view, VK_IMAGE_LAYOUT_GENERAL };
    VkDescriptorBufferInfo bi_pln = { g->b_s1_exp_planar.buf, 0, VK_WHOLE_SIZE };
    VkWriteDescriptorSet whd[5] = {
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = g->ds_slice[G_D1_B1_HEAD], .dstBinding = 0,
          .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi_s1b },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = g->ds_slice[G_D1_B1_HEAD], .dstBinding = 1,
          .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi_wh },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = g->ds_slice[G_D1_B1_HEAD], .dstBinding = 2,
          .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &di_out0 },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = g->ds_slice[G_D1_B1_HEAD], .dstBinding = 3,
          .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &di_out1 },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = g->ds_slice[G_D1_B1_HEAD], .dstBinding = 4,
          .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi_pln },
    };
    v->vkUpdateDescriptorSets(v->dev, 5u, whd, 0, NULL);

    /* Stitch descriptor set (used in hybrid-tile mode) */
    g->ds_stitch = alloc_ds(v, g->p_stitch.dsl);
    VkDescriptorBufferInfo bi_gpu = { g->b_s1_exp_planar.buf, 0, VK_WHOLE_SIZE };
    VkDescriptorBufferInfo bi_ane = { ane_stitch_buf ? ane_stitch_buf : g->b_s1_exp_planar.buf, 0, VK_WHOLE_SIZE };
    VkWriteDescriptorSet ws[4] = {
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = g->ds_stitch, .dstBinding = 0,
          .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi_gpu },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = g->ds_stitch, .dstBinding = 1,
          .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi_ane },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = g->ds_stitch, .dstBinding = 2,
          .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &di_out0 },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = g->ds_stitch, .dstBinding = 3,
          .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &di_out1 },
    };
    v->vkUpdateDescriptorSets(v->dev, 4u, ws, 0, NULL);
    fsr4_hybrid_gpu_weights_free(&gw);
    return 0;
}

static void rec_s1_blk(struct vk_ctx *v, VkCommandBuffer cmd, struct gpu_unet *g, int sid) {
    fsr4_pc_fused_block_t pc = { g->w1, g->h1, FSR4_ACT_RELU, 1u };
    fsr4_dispatch_dims_t d = v->has_cmat_f16_8x8
        ? fsr4_dispatch_cmat_16x16(g->w1, g->h1)
        : fsr4_dispatch_fused_16x16(g->w1, g->h1, 1u);
    v->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g->p_s1.pipe);
    v->vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g->p_s1.pl, 0, 1, &g->ds_slice[sid], 0, NULL);
    v->vkCmdPushConstants(cmd, g->p_s1.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    v->vkCmdDispatch(cmd, d.groups_x, d.groups_y, d.groups_z);
    vk_cmd_compute_barrier(v, cmd);
}

static void rec_s2_blk(struct vk_ctx *v, VkCommandBuffer cmd, struct gpu_unet *g, int sid) {
    fsr4_pc_fused_block_t pc = { g->w2, g->h2, FSR4_ACT_RELU, 1u };
    fsr4_dispatch_dims_t d = v->has_cmat_f16_8x8
        ? fsr4_dispatch_cmat_16x16(g->w2, g->h2)
        : fsr4_dispatch_s2_block(g->w2, g->h2);
    v->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g->p_s2.pipe);
    v->vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g->p_s2.pl, 0, 1, &g->ds_slice[sid], 0, NULL);
    v->vkCmdPushConstants(cmd, g->p_s2.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    v->vkCmdDispatch(cmd, d.groups_x, d.groups_y, d.groups_z);
    vk_cmd_compute_barrier(v, cmd);
}

static void rec_s3_blk(struct vk_ctx *v, VkCommandBuffer cmd, struct gpu_unet *g, int sid) {
    fsr4_pc_fused_block_t pc = { g->w3, g->h3, FSR4_ACT_RELU, 1u };
    fsr4_dispatch_dims_t d = v->has_cmat_f16_8x8
        ? fsr4_dispatch_s3_block_cmat(g->w3, g->h3)
        : fsr4_dispatch_s3_block(g->w3, g->h3);
    v->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g->p_s3.pipe);
    v->vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g->p_s3.pl, 0, 1, &g->ds_slice[sid], 0, NULL);
    v->vkCmdPushConstants(cmd, g->p_s3.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    v->vkCmdDispatch(cmd, d.groups_x, d.groups_y, d.groups_z);
    vk_cmd_compute_barrier(v, cmd);
}

static void rec_down_packed(struct vk_ctx *v, VkCommandBuffer cmd, struct gpu_unet *g, int sid,
                            uint32_t iw, uint32_t ih, uint32_t ow, uint32_t oh,
                            uint32_t cin, uint32_t cout) {
    fsr4_pc_down2x2_packed_t pc = { iw, ih, ow, oh, cin, cout, FSR4_ACT_NONE, 0u };
    fsr4_dispatch_dims_t d = v->has_cmat_f16_8x8
        ? fsr4_dispatch_down2x2_packed_cmat(ow, oh, cout)
        : fsr4_dispatch_down2x2_packed(ow, oh, cout);
    v->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g->p_down.pipe);
    v->vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g->p_down.pl, 0, 1, &g->ds_slice[sid], 0, NULL);
    v->vkCmdPushConstants(cmd, g->p_down.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    v->vkCmdDispatch(cmd, d.groups_x, d.groups_y, d.groups_z);
    vk_cmd_compute_barrier(v, cmd);
}

static void rec_up_packed(struct vk_ctx *v, VkCommandBuffer cmd, struct gpu_unet *g, int sid,
                          uint32_t iw, uint32_t ih, uint32_t ow, uint32_t oh,
                          uint32_t cin, uint32_t cout) {
    fsr4_pc_up2x2_packed_t pc = { iw, ih, ow, oh, cin, cout, FSR4_UP_SKIP_ADD, FSR4_ACT_NONE };
    fsr4_dispatch_dims_t d = v->has_cmat_f16_8x8
        ? fsr4_dispatch_up2x2_packed_cmat(iw, ih, cout)
        : fsr4_dispatch_up2x2_packed(iw, ih, cout);
    v->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g->p_up.pipe);
    v->vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g->p_up.pl, 0, 1, &g->ds_slice[sid], 0, NULL);
    v->vkCmdPushConstants(cmd, g->p_up.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    v->vkCmdDispatch(cmd, d.groups_x, d.groups_y, d.groups_z);
    vk_cmd_compute_barrier(v, cmd);
}

static inline void rec_prof_ts(struct vk_ctx *v, VkCommandBuffer cmd, bool do_profile, uint32_t qidx) {
    if (do_profile && v->has_timestamps) {
        v->vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, v->query_pool, qidx);
    }
}

static void gpu_unet_record_body(struct vk_ctx *v, VkCommandBuffer cmd, struct gpu_unet *g,
                                 bool do_profile, uint32_t qbase) {
    if (do_profile && v->has_timestamps) {
        v->vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, v->query_pool, qbase + 0u);
    }

    /* 1. Fused S2D + Stem (28->16) */
    {
        fsr4_pc_stem_s2d_t pc = {
            g->out_w, g->out_h, g->strip_in_y, g->w1, g->h1, FSR4_ACT_NONE, { 0u, 0u }
        };
        fsr4_dispatch_dims_t d = fsr4_dispatch_fused_16x16(g->w1, g->h1, 1u);
        v->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g->p_stem.pipe);
        v->vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g->p_stem.pl, 0, 1, &g->ds_slice[G_STEM], 0, NULL);
        v->vkCmdPushConstants(cmd, g->p_stem.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        v->vkCmdDispatch(cmd, d.groups_x, d.groups_y, d.groups_z);
        vk_cmd_compute_barrier(v, cmd);
    }
    rec_prof_ts(v, cmd, do_profile, qbase + 1u);

    /* 2..3. Fused Scale 1 Enc b0, b1 (dense3x3 16->16 + exp ReLU + con + res) */
    rec_s1_blk(v, cmd, g, G_E1_B0);
    rec_s1_blk(v, cmd, g, G_E1_B1);
    rec_prof_ts(v, cmd, do_profile, qbase + 2u);

    /* 4. Down 1->2 (16->32) */
    rec_down_packed(v, cmd, g, G_DOWN12, g->w1, g->h1, g->w2, g->h2, 16u, 32u);
    rec_prof_ts(v, cmd, do_profile, qbase + 3u);

    /* 5..6. Fused Scale 2 Enc b0, b1 (pconv 16/32 + exp ReLU + con + res) */
    rec_s2_blk(v, cmd, g, G_E2_B0);
    rec_s2_blk(v, cmd, g, G_E2_B1);
    rec_prof_ts(v, cmd, do_profile, qbase + 4u);

    /* 7. Down 2->3 (32->64) */
    rec_down_packed(v, cmd, g, G_DOWN23, g->w2, g->h2, g->w3, g->h3, 32u, 64u);
    rec_prof_ts(v, cmd, do_profile, qbase + 5u);

    /* 8..10. Fused Scale 3 Bottleneck b0, b1, b2 (gpconv 32/64 g=2 + exp ReLU + con + res) */
    rec_s3_blk(v, cmd, g, G_B3_B0);
    rec_s3_blk(v, cmd, g, G_B3_B1);
    rec_s3_blk(v, cmd, g, G_B3_B2);
    rec_prof_ts(v, cmd, do_profile, qbase + 6u);

    /* 11. Up 3->2 + Add(Skip 2) */
    rec_up_packed(v, cmd, g, G_UP32, g->w3, g->h3, g->w2, g->h2, 64u, 32u);
    rec_prof_ts(v, cmd, do_profile, qbase + 7u);

    /* 12..13. Fused Scale 2 Dec b0, b1 */
    rec_s2_blk(v, cmd, g, G_D2_B0);
    rec_s2_blk(v, cmd, g, G_D2_B1);
    rec_prof_ts(v, cmd, do_profile, qbase + 8u);

    /* 14. Up 2->1 + Add(Skip 1) */
    rec_up_packed(v, cmd, g, G_UP21, g->w2, g->h2, g->w1, g->h1, 32u, 16u);
    rec_prof_ts(v, cmd, do_profile, qbase + 9u);

    /* 15. Fused Scale 1 Dec b0 */
    rec_s1_blk(v, cmd, g, G_D1_B0);
    rec_prof_ts(v, cmd, do_profile, qbase + 10u);

    /* 16. Fused Scale 1 Dec b1 + Head (16->32) + direct D2S (with optional out_y_limit clamp) */
    {
        fsr4_pc_s1_block_head_t pc = {
            g->out_w, g->out_h, g->w1, g->h1,
            g->l_s1_exp_planar.row_stride_f16, g->head_out_mode,
            FSR4_ACT_RELU, 1u | (FSR4_ACT_NONE << 8u),
            g->out_y_limit, { 0u, 0u, 0u }
        };
        uint32_t disp_h1 = g->h1;
        if (g->head_out_mode == 0u && g->out_y_limit > 0u && g->out_y_limit < g->out_h) {
            uint32_t lim_h1 = (g->out_y_limit + 1u) / 2u;
            if (lim_h1 < disp_h1) disp_h1 = lim_h1;
        }
        fsr4_dispatch_dims_t d = v->has_cmat_f16_8x8
            ? fsr4_dispatch_cmat_16x8(g->w1, disp_h1)
            : fsr4_dispatch_fused_16x16(g->w1, disp_h1, 1u);
        v->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g->p_s1_head.pipe);
        v->vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g->p_s1_head.pl, 0, 1, &g->ds_slice[G_D1_B1_HEAD], 0, NULL);
        v->vkCmdPushConstants(cmd, g->p_s1_head.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        v->vkCmdDispatch(cmd, d.groups_x, d.groups_y, d.groups_z);
        if (g->head_out_mode == 1u || do_profile) {
            vk_cmd_compute_barrier(v, cmd);
        }
    }
    rec_prof_ts(v, cmd, do_profile, qbase + 11u);
}

static void gpu_unet_record_stitch(struct vk_ctx *v, VkCommandBuffer cmd, struct gpu_unet *g,
                                   const fsr4_pc_tile_stitch_t *spc) {
    bool ane_only = (spc->mode == FSR4_STITCH_ANE_ONLY_D2S_32CH ||
                     spc->mode == FSR4_STITCH_ANE_ONLY_8CH);
    fsr4_dispatch_dims_t sd = ane_only
        ? fsr4_dispatch_tile_stitch_ane(spc->out_w, spc->out_h, spc->split_y)
        : fsr4_dispatch_tile_stitch(spc->out_w, spc->out_h);
    v->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g->p_stitch.pipe);
    v->vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g->p_stitch.pl, 0, 1, &g->ds_stitch, 0, NULL);
    v->vkCmdPushConstants(cmd, g->p_stitch.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(*spc), spc);
    v->vkCmdDispatch(cmd, sd.groups_x, sd.groups_y, sd.groups_z);
}

/* ---- Mode 1: GPU-Only Real 39-Conv FSR 4.1 U-Net + Optional CPU Verification ---- */

/* Verify hybrid-scale1 GPU Enc (cmds[0]) + CPU S23 + GPU Dec (cmds[1]) end-to-end. */
static int run_scale1_verify_grid(struct vk_ctx *v, const fsr4_hybrid_weights_t *fw,
                                  uint32_t vw, uint32_t vh,
                                  const uint16_t *in0_h, const uint16_t *in1_h,
                                  const float *cpu_ref) {
    uint32_t s1_w = vw / 2u, s1_h = vh / 2u;
    uint32_t s2_w = vw / 4u, s2_h = vh / 4u;

    fsr4_surface_layout_t l_s2;
    fsr4_surface_layout_compute(32u, s2_h, s2_w, &l_s2);

    fsr4_hybrid_gpu_weights_t gw;
    if (!fsr4_hybrid_pack_gpu_weights(fw, (uint32_t)v->props.limits.minStorageBufferOffsetAlignment,
                                      v->has_cmat_f16_8x8, &gw)) {
        return -1;
    }

    struct vk_img in0, in1, out0, out1;
    struct vk_buf b_ane_in, b_ane_out, b_s1_a, b_s1_b, b_skip, b_dummy_pln, b_weights;
    struct vk_pipe p_stem, p_s1, p_s1_head, p_down_ane, p_up_ane;
    memset(&in0, 0, sizeof(in0)); memset(&in1, 0, sizeof(in1));
    memset(&out0, 0, sizeof(out0)); memset(&out1, 0, sizeof(out1));
    memset(&b_ane_in, 0, sizeof(b_ane_in)); memset(&b_ane_out, 0, sizeof(b_ane_out));
    memset(&b_s1_a, 0, sizeof(b_s1_a)); memset(&b_s1_b, 0, sizeof(b_s1_b));
    memset(&b_skip, 0, sizeof(b_skip)); memset(&b_dummy_pln, 0, sizeof(b_dummy_pln));
    memset(&b_weights, 0, sizeof(b_weights));
    memset(&p_stem, 0, sizeof(p_stem)); memset(&p_s1, 0, sizeof(p_s1));
    memset(&p_s1_head, 0, sizeof(p_s1_head));
    memset(&p_down_ane, 0, sizeof(p_down_ane)); memset(&p_up_ane, 0, sizeof(p_up_ane));

    static const VkDescriptorType t_stem[4] = {
        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
    };
    static const VkDescriptorType t_3ssbo[3] = {
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
    };
    static const VkDescriptorType t_4ssbo[4] = {
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
    };
    static const VkDescriptorType t_head[5] = {
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
    };

    fsr4_hybrid_shader_id_t sh_s1       = v->has_cmat_f16_8x8 ? FSR4_SHADER_GPU_UNET_S1_BLOCK_CMAT       : FSR4_SHADER_GPU_UNET_S1_BLOCK;
    fsr4_hybrid_shader_id_t sh_s1_head  = v->has_cmat_f16_8x8 ? FSR4_SHADER_GPU_UNET_S1_BLOCK_HEAD_CMAT  : FSR4_SHADER_GPU_UNET_S1_BLOCK_HEAD;
    fsr4_hybrid_shader_id_t sh_down_ane = v->has_cmat_f16_8x8 ? FSR4_SHADER_GPU_UNET_DOWN2X2_ANE_CMAT    : FSR4_SHADER_GPU_UNET_DOWN2X2_ANE;
    fsr4_hybrid_shader_id_t sh_up_ane   = v->has_cmat_f16_8x8 ? FSR4_SHADER_GPU_UNET_UP2X2_ANE_CMAT      : FSR4_SHADER_GPU_UNET_UP2X2_ANE;

    VkBufferUsageFlags su = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VkMemoryPropertyFlags dl = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    VkMemoryPropertyFlags hv = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    uint64_t s1_bytes = fsr4_gpu_packed_skip_bytes(16u, s1_h, s1_w);

    int rc = -1;
    if (vk_img_create(v, vw, vh, &in0) != 0 || vk_img_create(v, vw, vh, &in1) != 0 ||
        vk_img_create(v, vw, vh, &out0) != 0 || vk_img_create(v, vw, vh, &out1) != 0 ||
        vk_init_images_with_input(v, vw, vh, in0_h, in1_h, &in0, &in1, &out0, &out1) != 0 ||
        vk_buf_create(v, gw.blob_bytes, su, dl, &b_weights) != 0 ||
        vk_upload_buffer(v, gw.blob, gw.blob_bytes, &b_weights) != 0 ||
        vk_buf_create(v, l_s2.total_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, hv, &b_ane_in) != 0 ||
        vk_buf_create(v, l_s2.total_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, hv, &b_ane_out) != 0 ||
        vk_buf_create(v, s1_bytes, su, dl, &b_s1_a) != 0 ||
        vk_buf_create(v, s1_bytes, su, dl, &b_s1_b) != 0 ||
        vk_buf_create(v, s1_bytes, su, dl, &b_skip) != 0 ||
        vk_buf_create(v, 256u, su, dl, &b_dummy_pln) != 0 ||
        vk_pipe_create(v, FSR4_SHADER_GPU_UNET_STEM_S2D, t_stem, 4u, sizeof(fsr4_pc_stem_s2d_t), &p_stem) != 0 ||
        vk_pipe_create(v, sh_s1, t_3ssbo, 3u, sizeof(fsr4_pc_fused_block_t), &p_s1) != 0 ||
        vk_pipe_create(v, sh_s1_head, t_head, 5u, sizeof(fsr4_pc_s1_block_head_t), &p_s1_head) != 0 ||
        vk_pipe_create(v, sh_down_ane, t_3ssbo, 3u, sizeof(fsr4_pc_down2x2_ane_t), &p_down_ane) != 0 ||
        vk_pipe_create(v, sh_up_ane, t_4ssbo, 4u, sizeof(fsr4_pc_up2x2_ane_t), &p_up_ane) != 0) {
        fprintf(stderr, "error: hybrid-scale1 verify setup failed\n");
        goto done;
    }

    VkDescriptorSet ds_stem    = alloc_ds(v, p_stem.dsl);
    VkDescriptorSet ds_e0      = alloc_ds(v, p_s1.dsl);
    VkDescriptorSet ds_e1      = alloc_ds(v, p_s1.dsl);
    VkDescriptorSet ds_dn      = alloc_ds(v, p_down_ane.dsl);
    VkDescriptorSet ds_up      = alloc_ds(v, p_up_ane.dsl);
    VkDescriptorSet ds_d0      = alloc_ds(v, p_s1.dsl);
    VkDescriptorSet ds_d1_head = alloc_ds(v, p_s1_head.dsl);
    if (!ds_stem || !ds_e0 || !ds_e1 || !ds_dn || !ds_up || !ds_d0 || !ds_d1_head) {
        fprintf(stderr, "error: hybrid-scale1 verify alloc_ds failed\n");
        goto done;
    }

    VkDescriptorImageInfo di_in0  = { VK_NULL_HANDLE, in0.view, VK_IMAGE_LAYOUT_GENERAL };
    VkDescriptorImageInfo di_in1  = { VK_NULL_HANDLE, in1.view, VK_IMAGE_LAYOUT_GENERAL };
    VkDescriptorImageInfo di_out0 = { VK_NULL_HANDLE, out0.view, VK_IMAGE_LAYOUT_GENERAL };
    VkDescriptorImageInfo di_out1 = { VK_NULL_HANDLE, out1.view, VK_IMAGE_LAYOUT_GENERAL };

    VkDescriptorBufferInfo bi_ws  = { b_weights.buf, gw.slices[G_STEM].off, gw.slices[G_STEM].bytes };
    VkDescriptorBufferInfo bi_s1a = { b_s1_a.buf, 0, VK_WHOLE_SIZE };
    VkWriteDescriptorSet wst[4] = {
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ds_stem, .dstBinding = 0,
          .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &di_in0 },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ds_stem, .dstBinding = 1,
          .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &di_in1 },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ds_stem, .dstBinding = 2,
          .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi_ws },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ds_stem, .dstBinding = 3,
          .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi_s1a },
    };
    v->vkUpdateDescriptorSets(v->dev, 4u, wst, 0, NULL);

    VkDescriptorBufferInfo bi_e0[3] = {
        { b_s1_a.buf, 0, VK_WHOLE_SIZE },
        { b_weights.buf, gw.slices[G_E1_B0].off, gw.slices[G_E1_B0].bytes },
        { b_s1_b.buf, 0, VK_WHOLE_SIZE },
    };
    write_ds_bufs(v, ds_e0, bi_e0, 3u);

    VkDescriptorBufferInfo bi_e1[3] = {
        { b_s1_b.buf, 0, VK_WHOLE_SIZE },
        { b_weights.buf, gw.slices[G_E1_B1].off, gw.slices[G_E1_B1].bytes },
        { b_skip.buf, 0, VK_WHOLE_SIZE },
    };
    write_ds_bufs(v, ds_e1, bi_e1, 3u);

    VkDescriptorBufferInfo bi_dn[3] = {
        { b_skip.buf, 0, VK_WHOLE_SIZE },
        { b_weights.buf, gw.slices[G_DOWN12].off, gw.slices[G_DOWN12].bytes },
        { b_ane_in.buf, 0, VK_WHOLE_SIZE },
    };
    write_ds_bufs(v, ds_dn, bi_dn, 3u);

    VkDescriptorBufferInfo bi_up[4] = {
        { b_ane_out.buf, 0, VK_WHOLE_SIZE },
        { b_skip.buf, 0, VK_WHOLE_SIZE },
        { b_weights.buf, gw.slices[G_UP21].off, gw.slices[G_UP21].bytes },
        { b_s1_a.buf, 0, VK_WHOLE_SIZE },
    };
    write_ds_bufs(v, ds_up, bi_up, 4u);

    VkDescriptorBufferInfo bi_d0[3] = {
        { b_s1_a.buf, 0, VK_WHOLE_SIZE },
        { b_weights.buf, gw.slices[G_D1_B0].off, gw.slices[G_D1_B0].bytes },
        { b_s1_b.buf, 0, VK_WHOLE_SIZE },
    };
    write_ds_bufs(v, ds_d0, bi_d0, 3u);

    VkDescriptorBufferInfo bi_s1b = { b_s1_b.buf, 0, VK_WHOLE_SIZE };
    VkDescriptorBufferInfo bi_wh  = { b_weights.buf, gw.slices[G_D1_B1_HEAD].off, gw.slices[G_D1_B1_HEAD].bytes };
    VkDescriptorBufferInfo bi_pln = { b_dummy_pln.buf, 0, VK_WHOLE_SIZE };
    VkWriteDescriptorSet whd[5] = {
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ds_d1_head, .dstBinding = 0,
          .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi_s1b },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ds_d1_head, .dstBinding = 1,
          .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi_wh },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ds_d1_head, .dstBinding = 2,
          .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &di_out0 },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ds_d1_head, .dstBinding = 3,
          .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &di_out1 },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ds_d1_head, .dstBinding = 4,
          .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi_pln },
    };
    v->vkUpdateDescriptorSets(v->dev, 5u, whd, 0, NULL);

    fsr4_pc_stem_s2d_t pc_stem = { vw, vh, 0u, s1_w, s1_h, FSR4_ACT_NONE, { 0u, 0u } };
    fsr4_pc_fused_block_t pc_s1 = { s1_w, s1_h, FSR4_ACT_RELU, 1u };
    fsr4_pc_down2x2_ane_t pc_dn = { s1_w, s1_h, s2_w, s2_h, 16u, 32u, l_s2.row_stride_f16, FSR4_ACT_NONE };
    fsr4_pc_up2x2_ane_t pc_up = {
        s2_w, s2_h, s1_w, s1_h, 32u, l_s2.row_stride_f16,
        FSR4_SCALE1_ANE_IN_QUARTER_RES, FSR4_UP_SKIP_ADD, FSR4_ACT_NONE, { 0u, 0u, 0u }
    };
    fsr4_pc_s1_block_head_t pc_s1_head = {
        vw, vh, s1_w, s1_h, 0u, 0u, FSR4_ACT_RELU, 1u | (FSR4_ACT_NONE << 8u), 0u, { 0u, 0u, 0u }
    };

    fsr4_dispatch_dims_t d_stem = fsr4_dispatch_fused_16x16(s1_w, s1_h, 1u);
    fsr4_dispatch_dims_t d_s1   = v->has_cmat_f16_8x8
        ? fsr4_dispatch_cmat_16x16(s1_w, s1_h)
        : fsr4_dispatch_fused_16x16(s1_w, s1_h, 1u);
    fsr4_dispatch_dims_t d_s1_head = v->has_cmat_f16_8x8
        ? fsr4_dispatch_cmat_16x8(s1_w, s1_h)
        : fsr4_dispatch_fused_16x16(s1_w, s1_h, 1u);
    fsr4_dispatch_dims_t d_dn   = v->has_cmat_f16_8x8
        ? fsr4_dispatch_down2x2_packed_cmat(s2_w, s2_h, 32u)
        : fsr4_dispatch_down2x2_packed(s2_w, s2_h, 32u);
    fsr4_dispatch_dims_t d_up   = v->has_cmat_f16_8x8
        ? fsr4_dispatch_up2x2_ane_cmat(s2_w, s2_h, FSR4_SCALE1_ANE_IN_QUARTER_RES)
        : fsr4_dispatch_fused_16x16(s2_w, s2_h, 1u);

    /* Enc CB */
    VkCommandBuffer cmd0 = vk_begin_oneshot(v);
    v->vkCmdBindPipeline(cmd0, VK_PIPELINE_BIND_POINT_COMPUTE, p_stem.pipe);
    v->vkCmdBindDescriptorSets(cmd0, VK_PIPELINE_BIND_POINT_COMPUTE, p_stem.pl, 0, 1, &ds_stem, 0, NULL);
    v->vkCmdPushConstants(cmd0, p_stem.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_stem), &pc_stem);
    v->vkCmdDispatch(cmd0, d_stem.groups_x, d_stem.groups_y, d_stem.groups_z);
    vk_cmd_compute_barrier(v, cmd0);

    v->vkCmdBindPipeline(cmd0, VK_PIPELINE_BIND_POINT_COMPUTE, p_s1.pipe);
    v->vkCmdBindDescriptorSets(cmd0, VK_PIPELINE_BIND_POINT_COMPUTE, p_s1.pl, 0, 1, &ds_e0, 0, NULL);
    v->vkCmdPushConstants(cmd0, p_s1.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_s1), &pc_s1);
    v->vkCmdDispatch(cmd0, d_s1.groups_x, d_s1.groups_y, d_s1.groups_z);
    vk_cmd_compute_barrier(v, cmd0);

    v->vkCmdBindPipeline(cmd0, VK_PIPELINE_BIND_POINT_COMPUTE, p_s1.pipe);
    v->vkCmdBindDescriptorSets(cmd0, VK_PIPELINE_BIND_POINT_COMPUTE, p_s1.pl, 0, 1, &ds_e1, 0, NULL);
    v->vkCmdPushConstants(cmd0, p_s1.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_s1), &pc_s1);
    v->vkCmdDispatch(cmd0, d_s1.groups_x, d_s1.groups_y, d_s1.groups_z);
    vk_cmd_compute_barrier(v, cmd0);

    v->vkCmdBindPipeline(cmd0, VK_PIPELINE_BIND_POINT_COMPUTE, p_down_ane.pipe);
    v->vkCmdBindDescriptorSets(cmd0, VK_PIPELINE_BIND_POINT_COMPUTE, p_down_ane.pl, 0, 1, &ds_dn, 0, NULL);
    v->vkCmdPushConstants(cmd0, p_down_ane.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_dn), &pc_dn);
    v->vkCmdDispatch(cmd0, d_dn.groups_x, d_dn.groups_y, d_dn.groups_z);
    if (vk_run_oneshot(v, cmd0) != 0) {
        fprintf(stderr, "error: hybrid-scale1 verify enc submit failed\n");
        goto done;
    }

    /* Run Scale 2+3 on CPU (simulating ANE quarter-res 32ch) */
    float *s2_in  = (float *)calloc((size_t)32u * s2_h * s2_w, sizeof(float));
    float *s2_out = (float *)calloc((size_t)32u * s2_h * s2_w, sizeof(float));
    const uint16_t *ane_in_p = (const uint16_t *)b_ane_in.mapped;
    uint16_t *ane_out_p      = (uint16_t *)b_ane_out.mapped;
    for (uint32_t c = 0u; c < 32u; c++) {
        for (uint32_t y = 0u; y < s2_h; y++) {
            for (uint32_t x = 0u; x < s2_w; x++) {
                s2_in[cpu_idx(c, y, x, s2_h, s2_w)] =
                    f16_to_f32(ane_in_p[fsr4_surface_elem_offset_f16(&l_s2, c, y, x)]);
            }
        }
    }
    cpu_run_fsr4_s23_only(s2_w, s2_h, s2_in, fw, s2_out);
    for (uint32_t c = 0u; c < 32u; c++) {
        for (uint32_t y = 0u; y < s2_h; y++) {
            for (uint32_t x = 0u; x < s2_w; x++) {
                ane_out_p[fsr4_surface_elem_offset_f16(&l_s2, c, y, x)] =
                    f32_to_f16(s2_out[cpu_idx(c, y, x, s2_h, s2_w)]);
            }
        }
    }
    free(s2_in); free(s2_out);

    /* Dec CB */
    VkCommandBuffer cmd1 = vk_begin_oneshot(v);
    v->vkCmdBindPipeline(cmd1, VK_PIPELINE_BIND_POINT_COMPUTE, p_up_ane.pipe);
    v->vkCmdBindDescriptorSets(cmd1, VK_PIPELINE_BIND_POINT_COMPUTE, p_up_ane.pl, 0, 1, &ds_up, 0, NULL);
    v->vkCmdPushConstants(cmd1, p_up_ane.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_up), &pc_up);
    v->vkCmdDispatch(cmd1, d_up.groups_x, d_up.groups_y, d_up.groups_z);
    vk_cmd_compute_barrier(v, cmd1);

    v->vkCmdBindPipeline(cmd1, VK_PIPELINE_BIND_POINT_COMPUTE, p_s1.pipe);
    v->vkCmdBindDescriptorSets(cmd1, VK_PIPELINE_BIND_POINT_COMPUTE, p_s1.pl, 0, 1, &ds_d0, 0, NULL);
    v->vkCmdPushConstants(cmd1, p_s1.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_s1), &pc_s1);
    v->vkCmdDispatch(cmd1, d_s1.groups_x, d_s1.groups_y, d_s1.groups_z);
    vk_cmd_compute_barrier(v, cmd1);

    v->vkCmdBindPipeline(cmd1, VK_PIPELINE_BIND_POINT_COMPUTE, p_s1_head.pipe);
    v->vkCmdBindDescriptorSets(cmd1, VK_PIPELINE_BIND_POINT_COMPUTE, p_s1_head.pl, 0, 1, &ds_d1_head, 0, NULL);
    v->vkCmdPushConstants(cmd1, p_s1_head.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_s1_head), &pc_s1_head);
    v->vkCmdDispatch(cmd1, d_s1_head.groups_x, d_s1_head.groups_y, d_s1_head.groups_z);
    if (vk_run_oneshot(v, cmd1) != 0) {
        fprintf(stderr, "error: hybrid-scale1 verify dec submit failed\n");
        goto done;
    }

    size_t n_pix = (size_t)vw * vh;
    uint16_t *o0 = (uint16_t *)calloc(n_pix * 4u, sizeof(uint16_t));
    uint16_t *o1 = (uint16_t *)calloc(n_pix * 4u, sizeof(uint16_t));
    if (!o0 || !o1 || vk_readback_images(v, &out0, &out1, o0, o1) != 0) {
        free(o0); free(o1);
        fprintf(stderr, "error: hybrid-scale1 verify readback failed\n");
        goto done;
    }

    double max_abs = 0.0, sum_sq = 0.0, dot = 0.0, ng = 0.0, nr = 0.0;
    size_t non_fin = 0u;
    size_t total = (size_t)vw * vh * 8u;
    for (uint32_t y = 0u; y < vh; y++) {
        for (uint32_t x = 0u; x < vw; x++) {
            size_t pidx = ((size_t)y * vw + x) * 4u;
            for (uint32_t c = 0u; c < 8u; c++) {
                double gv = (double)f16_to_f32((c < 4u) ? o0[pidx + c] : o1[pidx + (c - 4u)]);
                double rv = (double)cpu_ref[cpu_idx(c, y, x, vh, vw)];
                if (!isfinite(gv) || !isfinite(rv)) { non_fin++; continue; }
                double d = fabs(gv - rv);
                if (d > max_abs) max_abs = d;
                sum_sq += d * d;
                dot += gv * rv; ng += gv * gv; nr += rv * rv;
            }
        }
    }
    free(o0); free(o1);
    double rmse = sqrt(sum_sq / (double)total);
    double ref_rms = sqrt(nr / (double)total);
    double rel_rmse = (ref_rms > 1e-6) ? (rmse / ref_rms) : rmse;
    double cos_sim = (ng > 0.0 && nr > 0.0) ? (dot / (sqrt(ng) * sqrt(nr))) : 0.0;
    bool err_ok = fw->from_real_weights ? (rel_rmse < 0.015 && cos_sim > 0.9999) : (max_abs < 0.08 && cos_sim > 0.9995);
    bool pass = (non_fin == 0u && err_ok);
    printf("[VERIFY-SCALE1 %ux%u] non_finite=%zu  max_abs_err=%.6f  rmse=%.6f  rel_rmse=%.5f  cos_sim=%.6f -> %s\n",
           vw, vh, non_fin, max_abs, rmse, rel_rmse, cos_sim, pass ? "PASS" : "FAIL");
    rc = pass ? 0 : 1;

done:
    fsr4_hybrid_gpu_weights_free(&gw);
    vk_pipe_destroy(v, &p_stem); vk_pipe_destroy(v, &p_s1);
    vk_pipe_destroy(v, &p_s1_head); vk_pipe_destroy(v, &p_down_ane);
    vk_pipe_destroy(v, &p_up_ane);
    vk_buf_destroy(v, &b_ane_in); vk_buf_destroy(v, &b_ane_out);
    vk_buf_destroy(v, &b_s1_a); vk_buf_destroy(v, &b_s1_b);
    vk_buf_destroy(v, &b_skip); vk_buf_destroy(v, &b_dummy_pln);
    vk_buf_destroy(v, &b_weights);
    vk_img_destroy(v, &in0); vk_img_destroy(v, &in1);
    vk_img_destroy(v, &out0); vk_img_destroy(v, &out1);
    return rc;
}

static int run_gpu_verify_grid(struct vk_ctx *v, const fsr4_hybrid_weights_t *fw,
                               uint32_t vw, uint32_t vh) {
    printf("Running CPU FP32 vs Borealis FP16 verification on %ux%u (39-conv real FSR 4.1 U-Net, %s)...\n",
           vw, vh, v->has_cmat_f16_8x8 ? "cmat-f16matmad8x8" : "scalar-2x2");

    size_t n_pix = (size_t)vw * vh;
    uint16_t *in0_h     = (uint16_t *)calloc(n_pix * 4u, sizeof(uint16_t));
    uint16_t *in1_h     = (uint16_t *)calloc(n_pix * 4u, sizeof(uint16_t));
    uint16_t *out0_h    = (uint16_t *)calloc(n_pix * 4u, sizeof(uint16_t));
    uint16_t *out1_h    = (uint16_t *)calloc(n_pix * 4u, sizeof(uint16_t));
    uint16_t *stitch0_h = (uint16_t *)calloc(n_pix * 4u, sizeof(uint16_t));
    uint16_t *stitch1_h = (uint16_t *)calloc(n_pix * 4u, sizeof(uint16_t));
    float *cpu_ref      = (float *)calloc(n_pix * 8u, sizeof(float));
    if (!in0_h || !in1_h || !out0_h || !out1_h || !stitch0_h || !stitch1_h || !cpu_ref) {
        free(in0_h); free(in1_h); free(out0_h); free(out1_h);
        free(stitch0_h); free(stitch1_h); free(cpu_ref);
        return -1;
    }

    fill_deterministic_input(vw, vh, in0_h, in1_h);
    cpu_run_fsr4_unet(vw, vh, in0_h, in1_h, fw, cpu_ref);

    struct vk_img in0, in1, out0, out1;
    struct gpu_unet unet, unet_pln, unet_direct;
    memset(&in0, 0, sizeof(in0)); memset(&in1, 0, sizeof(in1));
    memset(&out0, 0, sizeof(out0)); memset(&out1, 0, sizeof(out1));
    memset(&unet, 0, sizeof(unet)); memset(&unet_pln, 0, sizeof(unet_pln));
    memset(&unet_direct, 0, sizeof(unet_direct));

    int rc = -1;
    if (vk_img_create(v, vw, vh, &in0) != 0 || vk_img_create(v, vw, vh, &in1) != 0 ||
        vk_img_create(v, vw, vh, &out0) != 0 || vk_img_create(v, vw, vh, &out1) != 0 ||
        vk_init_images_with_input(v, vw, vh, in0_h, in1_h, &in0, &in1, &out0, &out1) != 0 ||
        gpu_unet_init(v, &unet, fw, vw, vh, 0u, vh, 0u, &in0, &in1, &out0, &out1, VK_NULL_HANDLE, false) != 0) {
        fprintf(stderr, "error: verify GPU setup failed\n");
        goto done;
    }

    VkCommandBuffer cmd = vk_begin_oneshot(v);
    gpu_unet_record_body(v, cmd, &unet, false, 0u);
    if (vk_run_oneshot(v, cmd) != 0 || vk_readback_images(v, &out0, &out1, out0_h, out1_h) != 0) {
        fprintf(stderr, "error: verify GPU execution/readback failed\n");
        goto done;
    }

    /*
     * Verify zero-copy direct-out HYBRID_TILE path (0 bit diffs vs full GPU):
     *   1. Produce simulated ANE planar bottom tensor in unet_pln.b_s1_exp_planar (out_mode=1)
     *   2. Run unet_direct with out_mode=0, out_y_limit=split_y writing [0..split_y) DIRECTLY into outTex0/1
     *   3. Run tile_stitch in FSR4_STITCH_ANE_ONLY_D2S_32CH (mode=2) unpacking ONLY [split_y..vh) into outTex0/1
     */
    uint32_t split_y = (vh / 2u) & ~15u;
    if (split_y == 0u) split_y = (vh / 2u) & ~1u;

    if (gpu_unet_init(v, &unet_pln, fw, vw, vh, 0u, vh, 0u, &in0, &in1, &out0, &out1, VK_NULL_HANDLE, true) != 0 ||
        gpu_unet_init(v, &unet_direct, fw, vw, vh, 0u, vh, split_y, &in0, &in1, &out0, &out1, unet_pln.b_s1_exp_planar.buf, false) != 0) {
        fprintf(stderr, "error: verify direct-out tile GPU setup failed\n");
        goto done;
    }

    /* Pre-fill out0/out1 with a poison pattern (0x5555) via transfer to prove every pixel is written cleanly */
    {
        size_t img_bytes = n_pix * 4u * sizeof(uint16_t);
        struct vk_buf stg_p;
        if (vk_buf_create(v, img_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                          &stg_p) != 0) {
            goto done;
        }
        memset(stg_p.mapped, 0x55, img_bytes);
        VkCommandBuffer cmd_p = vk_begin_oneshot(v);
        VkImage imgs[2] = { out0.img, out1.img };
        VkImageMemoryBarrier b[2];
        for (int i = 0; i < 2; i++) {
            memset(&b[i], 0, sizeof(b[i]));
            b[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            b[i].oldLayout = VK_IMAGE_LAYOUT_GENERAL;
            b[i].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            b[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b[i].image = imgs[i];
            b[i].subresourceRange = (VkImageSubresourceRange){ VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u };
            b[i].srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            b[i].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        }
        v->vkCmdPipelineBarrier(cmd_p, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                0, 0, NULL, 0, NULL, 2u, b);
        VkBufferImageCopy bic = {
            .bufferOffset = 0,
            .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u },
            .imageExtent = { vw, vh, 1u },
        };
        v->vkCmdCopyBufferToImage(cmd_p, stg_p.buf, out0.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1u, &bic);
        v->vkCmdCopyBufferToImage(cmd_p, stg_p.buf, out1.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1u, &bic);
        for (int i = 0; i < 2; i++) {
            b[i].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            b[i].newLayout = VK_IMAGE_LAYOUT_GENERAL;
            b[i].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            b[i].dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        }
        v->vkCmdPipelineBarrier(cmd_p, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                0, 0, NULL, 0, NULL, 2u, b);
        int prc = vk_run_oneshot(v, cmd_p);
        vk_buf_destroy(v, &stg_p);
        if (prc != 0) goto done;
    }

    fsr4_pc_tile_stitch_t spc = {
        .out_w = vw,
        .out_h = vh,
        .split_y = split_y,
        .gpu_strip_h_half = unet_direct.h1,
        .gpu_row_stride_f16 = unet_direct.l_s1_exp_planar.row_stride_f16,
        .ane_strip_h_half = unet_pln.h1,
        .ane_row_stride_f16 = unet_pln.l_s1_exp_planar.row_stride_f16,
        .ane_crop_top_px = split_y,
        .mode = FSR4_STITCH_ANE_ONLY_D2S_32CH,
        ._pad = { 0u, 0u, 0u },
    };
    /* Step A: run planar producer + direct-out GPU top [0..split_y) and check bottom [split_y..vh) untouched */
    VkCommandBuffer cmd_top = vk_begin_oneshot(v);
    gpu_unet_record_body(v, cmd_top, &unet_pln, false, 0u);
    gpu_unet_record_body(v, cmd_top, &unet_direct, false, 0u);
    if (vk_run_oneshot(v, cmd_top) != 0 || vk_readback_images(v, &out0, &out1, stitch0_h, stitch1_h) != 0) {
        fprintf(stderr, "error: verify direct-out top strip execution/readback failed\n");
        goto done;
    }
    size_t clamp_leaks = 0u;
    for (uint32_t y = split_y; y < vh; y++) {
        for (uint32_t x = 0u; x < vw; x++) {
            size_t pidx = ((size_t)y * vw + x) * 4u;
            for (uint32_t c = 0u; c < 4u; c++) {
                if (stitch0_h[pidx + c] != 0x5555u) clamp_leaks++;
                if (stitch1_h[pidx + c] != 0x5555u) clamp_leaks++;
            }
        }
    }

    /* Step B: run ANE-only bottom unpack [split_y..vh) directly into out0/out1 */
    VkCommandBuffer cmd_ane = vk_begin_oneshot(v);
    gpu_unet_record_stitch(v, cmd_ane, &unet_direct, &spc);
    if (vk_run_oneshot(v, cmd_ane) != 0 || vk_readback_images(v, &out0, &out1, stitch0_h, stitch1_h) != 0) {
        fprintf(stderr, "error: verify ANE-only stitch execution/readback failed\n");
        goto done;
    }

    size_t bit_diffs = 0;
    for (size_t i = 0; i < n_pix * 4u; i++) {
        if (stitch0_h[i] != out0_h[i]) bit_diffs++;
        if (stitch1_h[i] != out1_h[i]) bit_diffs++;
    }

    double max_abs_err = 0.0;
    double sum_sq_err = 0.0;
    double dot_gr = 0.0, norm_g = 0.0, norm_r = 0.0;
    size_t non_finite = 0;
    size_t total = n_pix * 8u;

    for (uint32_t y = 0; y < vh; y++) {
        for (uint32_t x = 0; x < vw; x++) {
            size_t pidx = ((size_t)y * vw + x) * 4u;
            for (uint32_t c = 0; c < 8u; c++) {
                uint16_t gh = (c < 4u) ? out0_h[pidx + c] : out1_h[pidx + (c - 4u)];
                double gv = (double)f16_to_f32(gh);
                double rv = (double)cpu_ref[cpu_idx(c, y, x, vh, vw)];
                if (!isfinite(gv) || !isfinite(rv)) {
                    non_finite++;
                    continue;
                }
                double diff = fabs(gv - rv);
                if (diff > max_abs_err) max_abs_err = diff;
                sum_sq_err += diff * diff;
                dot_gr += gv * rv;
                norm_g += gv * gv;
                norm_r += rv * rv;
            }
        }
    }

    double rmse = sqrt(sum_sq_err / (double)total);
    double gpu_l2 = sqrt(norm_g);
    double ref_l2 = sqrt(norm_r);
    double ref_rms = sqrt(norm_r / (double)total);
    double rel_rmse = (ref_rms > 1e-6) ? (rmse / ref_rms) : rmse;
    double cos_sim = (gpu_l2 > 0.0 && ref_l2 > 0.0) ? (dot_gr / (gpu_l2 * ref_l2)) : 0.0;

    int s1_rc = run_scale1_verify_grid(v, fw, vw, vh, in0_h, in1_h, cpu_ref);

    bool err_ok = fw->from_real_weights ? (rel_rmse < 0.015 && cos_sim > 0.9999) : (max_abs_err < 0.05 && cos_sim > 0.9995);
    bool pass = (non_finite == 0 && clamp_leaks == 0 && bit_diffs == 0 &&
                 err_ok && gpu_l2 > 1e-3 && s1_rc == 0);
    printf("[VERIFY %ux%u] elements=%zu  non_finite=%zu  max_abs_err=%.6f  rmse=%.6f  rel_rmse=%.5f  cos_sim=%.6f  gpu_l2=%.3f  ref_l2=%.3f  direct_tile_clamp_leaks=%zu  direct_tile_bit_diffs=%zu -> %s\n",
           vw, vh, total, non_finite, max_abs_err, rmse, rel_rmse, cos_sim, gpu_l2, ref_l2,
           clamp_leaks, bit_diffs, pass ? "PASS" : "FAIL");
    rc = pass ? 0 : 1;

done:
    gpu_unet_destroy(v, &unet_direct);
    gpu_unet_destroy(v, &unet_pln);
    gpu_unet_destroy(v, &unet);
    vk_img_destroy(v, &in0); vk_img_destroy(v, &in1);
    vk_img_destroy(v, &out0); vk_img_destroy(v, &out1);
    free(in0_h); free(in1_h); free(out0_h); free(out1_h);
    free(stitch0_h); free(stitch1_h); free(cpu_ref);
    return rc;
}

static int run_mode_gpu_only(uint32_t width, uint32_t height, int warmup, int iters,
                             bool do_verify, bool do_profile, bool allow_cmat,
                             const char *weights_dir, const char *dump_out_path) {
    struct vk_ctx v;
    if (vk_ctx_init(&v, false, allow_cmat) != 0) return 1;

    fsr4_hybrid_weights_t fw;
    if (bench_load_weights(weights_dir, (uint32_t)v.props.limits.minStorageBufferOffsetAlignment, &fw) != 0) {
        vk_ctx_destroy(&v);
        return 1;
    }

    if (do_verify) {
        uint32_t vw = (width <= 128u && height <= 128u) ? width : 64u;
        uint32_t vh = (width <= 128u && height <= 128u) ? height : 64u;
        vw = fsr4_align_up_u32(vw, 8u);
        vh = fsr4_align_up_u32(vh, 8u);
        int vrc = run_gpu_verify_grid(&v, &fw, vw, vh);
        if (vrc != 0) {
            fsr4_hybrid_weights_free(&fw);
            vk_ctx_destroy(&v);
            return 1;
        }
        /* Reset descriptor pool before creating full-res benchmark sets */
        v.vkDestroyDescriptorPool(v.dev, v.desc_pool, NULL);
        VkDescriptorPoolSize dps[2] = {
            { .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 512u },
            { .type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  .descriptorCount = 64u },
        };
        VkDescriptorPoolCreateInfo dpci = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            .maxSets = 128u, .poolSizeCount = 2u, .pPoolSizes = dps,
        };
        v.vkCreateDescriptorPool(v.dev, &dpci, NULL, &v.desc_pool);
    }

    printf("Mode: gpu-only  res=%ux%u  topology=FSR4.1(39-conv fused 16-dispatch %s)  warmup=%d  iters=%d%s\n",
           width, height, v.has_cmat_f16_8x8 ? "cmat-f16matmad8x8" : "scalar-2x2",
           warmup, iters, do_profile ? "  profile=on" : "");

    size_t n_pix = (size_t)width * height;
    uint16_t *in0_h = (uint16_t *)calloc(n_pix * 4u, sizeof(uint16_t));
    uint16_t *in1_h = (uint16_t *)calloc(n_pix * 4u, sizeof(uint16_t));
    if (!in0_h || !in1_h) {
        free(in0_h); free(in1_h);
        fsr4_hybrid_weights_free(&fw); vk_ctx_destroy(&v);
        return 1;
    }
    fill_deterministic_input(width, height, in0_h, in1_h);

    struct vk_img in0, in1, out0, out1;
    struct gpu_unet unet;
    memset(&in0, 0, sizeof(in0)); memset(&in1, 0, sizeof(in1));
    memset(&out0, 0, sizeof(out0)); memset(&out1, 0, sizeof(out1));
    memset(&unet, 0, sizeof(unet));

    uint32_t exec_h = fsr4_align_up_u32(height, 8u);
    int rc = 1;
    if (vk_img_create(&v, width, height, &in0) != 0 || vk_img_create(&v, width, height, &in1) != 0 ||
        vk_img_create(&v, width, height, &out0) != 0 || vk_img_create(&v, width, height, &out1) != 0 ||
        vk_init_images_with_input(&v, width, height, in0_h, in1_h, &in0, &in1, &out0, &out1) != 0 ||
        gpu_unet_init(&v, &unet, &fw, width, height, 0u, exec_h, 0u, &in0, &in1, &out0, &out1, VK_NULL_HANDLE, false) != 0) {
        fprintf(stderr, "error: gpu-only initialization failed\n");
        goto cleanup;
    }

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = v.cmd_pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1u,
    };
    v.vkAllocateCommandBuffers(v.dev, &cbai, &cmd);
    VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    v.vkBeginCommandBuffer(cmd, &bi);
    uint32_t qcount = do_profile ? (FSR4_PROFILE_STAGES + 1u) : 2u;
    if (v.has_timestamps) {
        v.vkCmdResetQueryPool(cmd, v.query_pool, 0u, qcount);
        if (!do_profile) {
            v.vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, v.query_pool, 0u);
        }
    }
    gpu_unet_record_body(&v, cmd, &unet, do_profile, 0u);
    if (v.has_timestamps && !do_profile) {
        v.vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, v.query_pool, 1u);
    }
    v.vkEndCommandBuffer(cmd);

    VkFence fence = VK_NULL_HANDLE;
    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    v.vkCreateFence(v.dev, &fci, NULL, &fence);

    double *wall_ms = (double *)calloc((size_t)iters, sizeof(double));
    double *gpu_ms  = (double *)calloc((size_t)iters, sizeof(double));
    double *stage_ms[FSR4_PROFILE_STAGES];
    for (int s = 0; s < FSR4_PROFILE_STAGES; s++) {
        stage_ms[s] = do_profile ? (double *)calloc((size_t)iters, sizeof(double)) : NULL;
    }
    int total_runs = warmup + iters;

    for (int i = 0; i < total_runs; i++) {
        v.vkResetFences(v.dev, 1u, &fence);
        uint64_t t0 = now_ns();
        VkSubmitInfo si = {
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1u, .pCommandBuffers = &cmd,
        };
        if (v.vkQueueSubmit(v.queue, 1u, &si, fence) != VK_SUCCESS ||
            v.vkWaitForFences(v.dev, 1u, &fence, VK_TRUE, 10000000000ULL) != VK_SUCCESS) {
            fprintf(stderr, "error: gpu-only submit/wait failed at iter %d\n", i);
            goto loop_done;
        }
        uint64_t t1 = now_ns();
        if (i >= warmup) {
            int k = i - warmup;
            wall_ms[k] = (double)(t1 - t0) / 1e6;
            if (v.has_timestamps) {
                uint64_t ts[FSR4_PROFILE_STAGES + 1];
                memset(ts, 0, sizeof(ts));
                if (v.vkGetQueryPoolResults(v.dev, v.query_pool, 0u, qcount,
                                            (size_t)qcount * sizeof(uint64_t), ts,
                                            sizeof(uint64_t),
                                            VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) {
                    if (do_profile) {
                        uint64_t t_end = ts[FSR4_PROFILE_STAGES];
                        gpu_ms[k] = (t_end >= ts[0]) ? ((double)(t_end - ts[0]) * v.ts_period_ms) : 0.0;
                        for (int s = 0; s < FSR4_PROFILE_STAGES; s++) {
                            stage_ms[s][k] = (ts[s + 1] >= ts[s])
                                ? ((double)(ts[s + 1] - ts[s]) * v.ts_period_ms)
                                : 0.0;
                        }
                    } else {
                        gpu_ms[k] = (ts[1] >= ts[0]) ? ((double)(ts[1] - ts[0]) * v.ts_period_ms) : 0.0;
                    }
                }
            }
        }
        if (i == total_runs - 1) rc = 0;
    }

    if (rc == 0) {
        if (v.has_timestamps) print_stats("gpu-only (vk_ts)", gpu_ms, iters);
        print_stats("gpu-only (wall)", wall_ms, iters);
        if (do_profile && v.has_timestamps) {
            print_profile_table("gpu-only", k_profile_stage_names, stage_ms, FSR4_PROFILE_STAGES, iters);
        }
        if (dump_out_path && dump_out_path[0] != '\0') {
            if (vk_dump_images_to_file(&v, &out0, &out1, dump_out_path) != 0) {
                rc = 1;
            }
        }
    }

loop_done:
    for (int s = 0; s < FSR4_PROFILE_STAGES; s++) free(stage_ms[s]);
    free(wall_ms);
    free(gpu_ms);
    v.vkDestroyFence(v.dev, fence, NULL);
    v.vkFreeCommandBuffers(v.dev, v.cmd_pool, 1u, &cmd);
cleanup:
    free(in0_h); free(in1_h);
    gpu_unet_destroy(&v, &unet);
    vk_img_destroy(&v, &in0); vk_img_destroy(&v, &in1);
    vk_img_destroy(&v, &out0); vk_img_destroy(&v, &out1);
    fsr4_hybrid_weights_free(&fw);
    vk_ctx_destroy(&v);
    return rc;
}

/* ---- Mode 2: Hybrid Scale-1 (GPU Scale 1 + Live H16 ANE Scale 2+3 via dma-buf + SYNC_FD) ---- */

static int run_mode_hybrid_scale1(uint32_t width, uint32_t height, int warmup, int iters,
                                  const char *hwx_path, const char *dev_path,
                                  bool do_profile, bool allow_cmat,
                                  const char *weights_dir, const char *dump_out_path) {
    if ((width % 4u) != 0u || (height % 4u) != 0u) {
        fprintf(stderr, "error: hybrid-scale1 requires width and height divisible by 4 (got %ux%u)\n",
                width, height);
        return 1;
    }

    struct ane_prog ane;
    if (ane_load(&ane, dev_path, hwx_path) != 0) return 1;

    struct vk_ctx v;
    if (vk_ctx_init(&v, true, allow_cmat) != 0) {
        ane_close(&ane);
        return 1;
    }

    uint32_t s1_w = width / 2u, s1_h = height / 2u;
    uint32_t s2_w = width / 4u, s2_h = height / 4u;

    fsr4_surface_layout_t l_s2_in, l_out_half16, l_out_qtr32, l_out_qtr16;
    fsr4_surface_layout_compute(32u, s2_h, s2_w, &l_s2_in);
    fsr4_surface_layout_compute(16u, s1_h, s1_w, &l_out_half16);
    fsr4_surface_layout_compute(32u, s2_h, s2_w, &l_out_qtr32);
    fsr4_surface_layout_compute(16u, s2_h, s2_w, &l_out_qtr16);

    uint64_t ane_in_sz  = ane.surface_size[ane.in_idx];
    uint64_t ane_out_sz = ane.surface_size[ane.out_idx];
    if (ane_in_sz < l_s2_in.total_bytes) {
        fprintf(stderr, "error: ANE input surface %llu B < required Scale-2 [1,32,%u,%u] (%llu B)\n",
                (unsigned long long)ane_in_sz, s2_h, s2_w, (unsigned long long)l_s2_in.total_bytes);
        vk_ctx_destroy(&v); ane_close(&ane);
        return 1;
    }

    uint32_t ane_in_mode = FSR4_SCALE1_ANE_IN_HALF_RES_P2;
    uint32_t ane_out_w = s1_w, ane_out_h = s1_h, ane_out_c = 16u;
    uint32_t ane_out_stride = l_out_half16.row_stride_f16;
    if (ane_out_sz >= l_out_half16.total_bytes) {
        ane_in_mode = FSR4_SCALE1_ANE_IN_HALF_RES_P2;
        ane_out_w = s1_w; ane_out_h = s1_h; ane_out_c = 16u;
        ane_out_stride = l_out_half16.row_stride_f16;
    } else if (ane_out_sz >= l_out_qtr32.total_bytes) {
        ane_in_mode = FSR4_SCALE1_ANE_IN_QUARTER_RES;
        ane_out_w = s2_w; ane_out_h = s2_h; ane_out_c = 32u;
        ane_out_stride = l_out_qtr32.row_stride_f16;
    } else if (ane_out_sz >= l_out_qtr16.total_bytes) {
        ane_in_mode = FSR4_SCALE1_ANE_IN_QUARTER_RES;
        ane_out_w = s2_w; ane_out_h = s2_h; ane_out_c = 16u;
        ane_out_stride = l_out_qtr16.row_stride_f16;
    } else {
        fprintf(stderr, "error: ANE output surface %llu B smaller than quarter-res 16ch (%llu B)\n",
                (unsigned long long)ane_out_sz, (unsigned long long)l_out_qtr16.total_bytes);
        vk_ctx_destroy(&v); ane_close(&ane);
        return 1;
    }

    printf("Mode: hybrid-scale1  res=%ux%u  ane_out=[1,%u,%u,%u] (%s, fused %s S1)  warmup=%d  iters=%d%s\n",
           width, height, ane_out_c, ane_out_h, ane_out_w,
           ane_in_mode == FSR4_SCALE1_ANE_IN_HALF_RES_P2 ? "half-res P=2" : "quarter-res",
           v.has_cmat_f16_8x8 ? "cmat-f16matmad8x8" : "scalar-2x2",
           warmup, iters, do_profile ? "  profile=on" : "");

    /* Export ANE input & output dma-bufs and import into Vulkan */
    struct drm_ane_h16_export_dmabuf exp_in = {
        .index = (uint32_t)ane.in_idx, .flags = DRM_CLOEXEC | DRM_RDWR, .fd = -1, .pad = 0
    };
    struct drm_ane_h16_export_dmabuf exp_out = {
        .index = (uint32_t)ane.out_idx, .flags = DRM_CLOEXEC, .fd = -1, .pad = 0
    };
    if (ioctl(ane.fd, DRM_IOCTL_ANE_H16_EXPORT_DMABUF, &exp_in) != 0 ||
        ioctl(ane.fd, DRM_IOCTL_ANE_H16_EXPORT_DMABUF, &exp_out) != 0) {
        fprintf(stderr, "error: DRM_IOCTL_ANE_H16_EXPORT_DMABUF failed: %s\n", strerror(errno));
        if (exp_in.fd >= 0) close(exp_in.fd);
        if (exp_out.fd >= 0) close(exp_out.fd);
        vk_ctx_destroy(&v); ane_close(&ane);
        return 1;
    }

    struct vk_buf b_ane_in, b_ane_out, b_s1_a, b_s1_b, b_skip, b_dummy_pln, b_weights;
    struct vk_img in0, in1, out0, out1;
    struct vk_pipe p_stem, p_s1, p_s1_head, p_down_ane, p_up_ane;
    memset(&b_ane_in, 0, sizeof(b_ane_in)); memset(&b_ane_out, 0, sizeof(b_ane_out));
    memset(&b_s1_a, 0, sizeof(b_s1_a)); memset(&b_s1_b, 0, sizeof(b_s1_b));
    memset(&b_skip, 0, sizeof(b_skip)); memset(&b_dummy_pln, 0, sizeof(b_dummy_pln));
    memset(&b_weights, 0, sizeof(b_weights));
    memset(&in0, 0, sizeof(in0)); memset(&in1, 0, sizeof(in1));
    memset(&out0, 0, sizeof(out0)); memset(&out1, 0, sizeof(out1));
    memset(&p_stem, 0, sizeof(p_stem)); memset(&p_s1, 0, sizeof(p_s1));
    memset(&p_s1_head, 0, sizeof(p_s1_head));
    memset(&p_down_ane, 0, sizeof(p_down_ane)); memset(&p_up_ane, 0, sizeof(p_up_ane));

    fsr4_hybrid_weights_t fw;
    fsr4_hybrid_gpu_weights_t gw;
    memset(&fw, 0, sizeof(fw));
    memset(&gw, 0, sizeof(gw));
    uint32_t ssbo_align = (uint32_t)v.props.limits.minStorageBufferOffsetAlignment;

    int rc = 1;
    if (bench_load_weights(weights_dir, ssbo_align, &fw) != 0 ||
        !fsr4_hybrid_pack_gpu_weights(&fw, ssbo_align, v.has_cmat_f16_8x8, &gw)) {
        fprintf(stderr, "error: hybrid-scale1 weight load/pack failed\n");
        goto cleanup;
    }
    if (vk_buf_import_dmabuf(&v, &exp_in.fd, ane_in_sz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &b_ane_in) != 0 ||
        vk_buf_import_dmabuf(&v, &exp_out.fd, ane_out_sz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &b_ane_out) != 0) {
        fprintf(stderr, "error: failed to import ANE dma-buf into Vulkan\n");
        goto cleanup;
    }

    size_t n_pix = (size_t)width * height;
    uint16_t *in0_h = (uint16_t *)calloc(n_pix * 4u, sizeof(uint16_t));
    uint16_t *in1_h = (uint16_t *)calloc(n_pix * 4u, sizeof(uint16_t));
    fill_deterministic_input(width, height, in0_h, in1_h);

    VkBufferUsageFlags su = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VkMemoryPropertyFlags dl = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    uint64_t s1_bytes = fsr4_gpu_packed_skip_bytes(16u, s1_h, s1_w);

    static const VkDescriptorType t_stem[4] = {
        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
    };
    static const VkDescriptorType t_3ssbo[3] = {
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
    };
    static const VkDescriptorType t_4ssbo[4] = {
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
    };
    static const VkDescriptorType t_head[5] = {
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
    };

    fsr4_hybrid_shader_id_t sh_s1       = v.has_cmat_f16_8x8 ? FSR4_SHADER_GPU_UNET_S1_BLOCK_CMAT      : FSR4_SHADER_GPU_UNET_S1_BLOCK;
    fsr4_hybrid_shader_id_t sh_s1_head  = v.has_cmat_f16_8x8 ? FSR4_SHADER_GPU_UNET_S1_BLOCK_HEAD_CMAT : FSR4_SHADER_GPU_UNET_S1_BLOCK_HEAD;
    fsr4_hybrid_shader_id_t sh_down_ane = v.has_cmat_f16_8x8 ? FSR4_SHADER_GPU_UNET_DOWN2X2_ANE_CMAT   : FSR4_SHADER_GPU_UNET_DOWN2X2_ANE;
    fsr4_hybrid_shader_id_t sh_up_ane   = v.has_cmat_f16_8x8 ? FSR4_SHADER_GPU_UNET_UP2X2_ANE_CMAT     : FSR4_SHADER_GPU_UNET_UP2X2_ANE;

    if (vk_img_create(&v, width, height, &in0) != 0 || vk_img_create(&v, width, height, &in1) != 0 ||
        vk_img_create(&v, width, height, &out0) != 0 || vk_img_create(&v, width, height, &out1) != 0 ||
        vk_init_images_with_input(&v, width, height, in0_h, in1_h, &in0, &in1, &out0, &out1) != 0 ||
        vk_buf_create(&v, gw.blob_bytes, su, dl, &b_weights) != 0 ||
        vk_upload_buffer(&v, gw.blob, gw.blob_bytes, &b_weights) != 0 ||
        vk_buf_create(&v, s1_bytes, su, dl, &b_s1_a) != 0 ||
        vk_buf_create(&v, s1_bytes, su, dl, &b_s1_b) != 0 ||
        vk_buf_create(&v, s1_bytes, su, dl, &b_skip) != 0 ||
        vk_buf_create(&v, 256u, su, dl, &b_dummy_pln) != 0 ||
        vk_pipe_create(&v, FSR4_SHADER_GPU_UNET_STEM_S2D, t_stem, 4u, sizeof(fsr4_pc_stem_s2d_t), &p_stem) != 0 ||
        vk_pipe_create(&v, sh_s1, t_3ssbo, 3u, sizeof(fsr4_pc_fused_block_t), &p_s1) != 0 ||
        vk_pipe_create(&v, sh_s1_head, t_head, 5u, sizeof(fsr4_pc_s1_block_head_t), &p_s1_head) != 0 ||
        vk_pipe_create(&v, sh_down_ane, t_3ssbo, 3u, sizeof(fsr4_pc_down2x2_ane_t), &p_down_ane) != 0 ||
        vk_pipe_create(&v, sh_up_ane, t_4ssbo, 4u, sizeof(fsr4_pc_up2x2_ane_t), &p_up_ane) != 0) {
        free(in0_h); free(in1_h);
        fprintf(stderr, "error: hybrid-scale1 GPU resource setup failed\n");
        goto cleanup;
    }
    free(in0_h); free(in1_h);

    VkDescriptorSet ds_stem    = alloc_ds(&v, p_stem.dsl);
    VkDescriptorSet ds_e0      = alloc_ds(&v, p_s1.dsl);
    VkDescriptorSet ds_e1      = alloc_ds(&v, p_s1.dsl);
    VkDescriptorSet ds_dn      = alloc_ds(&v, p_down_ane.dsl);
    VkDescriptorSet ds_up      = alloc_ds(&v, p_up_ane.dsl);
    VkDescriptorSet ds_d0      = alloc_ds(&v, p_s1.dsl);
    VkDescriptorSet ds_d1_head = alloc_ds(&v, p_s1_head.dsl);
    if (!ds_stem || !ds_e0 || !ds_e1 || !ds_dn || !ds_up || !ds_d0 || !ds_d1_head) {
        fprintf(stderr, "error: hybrid-scale1 descriptor set allocation failed\n");
        goto cleanup;
    }

    VkDescriptorImageInfo di_in0  = { VK_NULL_HANDLE, in0.view, VK_IMAGE_LAYOUT_GENERAL };
    VkDescriptorImageInfo di_in1  = { VK_NULL_HANDLE, in1.view, VK_IMAGE_LAYOUT_GENERAL };
    VkDescriptorImageInfo di_out0 = { VK_NULL_HANDLE, out0.view, VK_IMAGE_LAYOUT_GENERAL };
    VkDescriptorImageInfo di_out1 = { VK_NULL_HANDLE, out1.view, VK_IMAGE_LAYOUT_GENERAL };

    VkDescriptorBufferInfo bi_ws  = { b_weights.buf, gw.slices[G_STEM].off, gw.slices[G_STEM].bytes };
    VkDescriptorBufferInfo bi_s1a = { b_s1_a.buf, 0, VK_WHOLE_SIZE };
    VkWriteDescriptorSet wst[4] = {
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ds_stem, .dstBinding = 0,
          .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &di_in0 },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ds_stem, .dstBinding = 1,
          .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &di_in1 },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ds_stem, .dstBinding = 2,
          .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi_ws },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ds_stem, .dstBinding = 3,
          .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi_s1a },
    };
    v.vkUpdateDescriptorSets(v.dev, 4u, wst, 0, NULL);

    VkDescriptorBufferInfo bi_e0[3] = {
        { b_s1_a.buf, 0, VK_WHOLE_SIZE },
        { b_weights.buf, gw.slices[G_E1_B0].off, gw.slices[G_E1_B0].bytes },
        { b_s1_b.buf, 0, VK_WHOLE_SIZE },
    };
    write_ds_bufs(&v, ds_e0, bi_e0, 3u);

    VkDescriptorBufferInfo bi_e1[3] = {
        { b_s1_b.buf, 0, VK_WHOLE_SIZE },
        { b_weights.buf, gw.slices[G_E1_B1].off, gw.slices[G_E1_B1].bytes },
        { b_skip.buf, 0, VK_WHOLE_SIZE },
    };
    write_ds_bufs(&v, ds_e1, bi_e1, 3u);

    VkDescriptorBufferInfo bi_dn[3] = {
        { b_skip.buf, 0, VK_WHOLE_SIZE },
        { b_weights.buf, gw.slices[G_DOWN12].off, gw.slices[G_DOWN12].bytes },
        { b_ane_in.buf, 0, VK_WHOLE_SIZE },
    };
    write_ds_bufs(&v, ds_dn, bi_dn, 3u);

    int up_sid = (ane_out_c == 32u) ? G_UP21 : G_UP16_ANE;
    VkDescriptorBufferInfo bi_up[4] = {
        { b_ane_out.buf, 0, VK_WHOLE_SIZE },
        { b_skip.buf, 0, VK_WHOLE_SIZE },
        { b_weights.buf, gw.slices[up_sid].off, gw.slices[up_sid].bytes },
        { b_s1_a.buf, 0, VK_WHOLE_SIZE },
    };
    write_ds_bufs(&v, ds_up, bi_up, 4u);

    VkDescriptorBufferInfo bi_d0[3] = {
        { b_s1_a.buf, 0, VK_WHOLE_SIZE },
        { b_weights.buf, gw.slices[G_D1_B0].off, gw.slices[G_D1_B0].bytes },
        { b_s1_b.buf, 0, VK_WHOLE_SIZE },
    };
    write_ds_bufs(&v, ds_d0, bi_d0, 3u);

    VkDescriptorBufferInfo bi_s1b = { b_s1_b.buf, 0, VK_WHOLE_SIZE };
    VkDescriptorBufferInfo bi_wh  = { b_weights.buf, gw.slices[G_D1_B1_HEAD].off, gw.slices[G_D1_B1_HEAD].bytes };
    VkDescriptorBufferInfo bi_pln = { b_dummy_pln.buf, 0, VK_WHOLE_SIZE };
    VkWriteDescriptorSet whd[5] = {
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ds_d1_head, .dstBinding = 0,
          .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi_s1b },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ds_d1_head, .dstBinding = 1,
          .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi_wh },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ds_d1_head, .dstBinding = 2,
          .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &di_out0 },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ds_d1_head, .dstBinding = 3,
          .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &di_out1 },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ds_d1_head, .dstBinding = 4,
          .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi_pln },
    };
    v.vkUpdateDescriptorSets(v.dev, 5u, whd, 0, NULL);

    VkExportSemaphoreCreateInfo esci = {
        .sType = VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO,
        .handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT,
    };
    VkSemaphoreCreateInfo sci = { .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, .pNext = &esci };
    VkSemaphore sem_g2a = VK_NULL_HANDLE, sem_a2g = VK_NULL_HANDLE;
    VkCommandBuffer cmds[2] = { VK_NULL_HANDLE, VK_NULL_HANDLE };
    VkFence done_fence = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = v.cmd_pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 2u,
    };
    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    if (v.vkCreateSemaphore(v.dev, &sci, NULL, &sem_g2a) != VK_SUCCESS ||
        v.vkCreateSemaphore(v.dev, &sci, NULL, &sem_a2g) != VK_SUCCESS ||
        v.vkAllocateCommandBuffers(v.dev, &cbai, cmds) != VK_SUCCESS ||
        v.vkCreateFence(v.dev, &fci, NULL, &done_fence) != VK_SUCCESS) {
        fprintf(stderr, "error: hybrid-scale1 sync/cmdbuf setup failed\n");
        if (done_fence) v.vkDestroyFence(v.dev, done_fence, NULL);
        if (cmds[0] || cmds[1]) v.vkFreeCommandBuffers(v.dev, v.cmd_pool, 2u, cmds);
        if (sem_g2a) v.vkDestroySemaphore(v.dev, sem_g2a, NULL);
        if (sem_a2g) v.vkDestroySemaphore(v.dev, sem_a2g, NULL);
        goto cleanup;
    }

    fsr4_pc_stem_s2d_t pc_stem = { width, height, 0u, s1_w, s1_h, FSR4_ACT_NONE, { 0u, 0u } };
    fsr4_pc_fused_block_t pc_s1 = { s1_w, s1_h, FSR4_ACT_RELU, 1u };
    fsr4_pc_down2x2_ane_t pc_dn = { s1_w, s1_h, s2_w, s2_h, 16u, 32u, l_s2_in.row_stride_f16, FSR4_ACT_NONE };
    fsr4_pc_up2x2_ane_t pc_up = {
        ane_out_w, ane_out_h, s1_w, s1_h, ane_out_c, ane_out_stride,
        ane_in_mode, FSR4_UP_SKIP_ADD, FSR4_ACT_NONE, { 0u, 0u, 0u }
    };
    fsr4_pc_s1_block_head_t pc_s1_head = {
        width, height, s1_w, s1_h, 0u, 0u, FSR4_ACT_RELU, 1u | (FSR4_ACT_NONE << 8u), 0u, { 0u, 0u, 0u }
    };

    fsr4_dispatch_dims_t d_stem = fsr4_dispatch_fused_16x16(s1_w, s1_h, 1u);
    fsr4_dispatch_dims_t d_s1   = v.has_cmat_f16_8x8
        ? fsr4_dispatch_cmat_16x16(s1_w, s1_h)
        : fsr4_dispatch_fused_16x16(s1_w, s1_h, 1u);
    fsr4_dispatch_dims_t d_s1_head = v.has_cmat_f16_8x8
        ? fsr4_dispatch_cmat_16x8(s1_w, s1_h)
        : fsr4_dispatch_fused_16x16(s1_w, s1_h, 1u);
    fsr4_dispatch_dims_t d_dn   = v.has_cmat_f16_8x8
        ? fsr4_dispatch_down2x2_packed_cmat(s2_w, s2_h, 32u)
        : fsr4_dispatch_down2x2_packed(s2_w, s2_h, 32u);
    uint32_t up_gw = (ane_in_mode == FSR4_SCALE1_ANE_IN_HALF_RES_P2) ? s1_w : ane_out_w;
    uint32_t up_gh = (ane_in_mode == FSR4_SCALE1_ANE_IN_HALF_RES_P2) ? s1_h : ane_out_h;
    fsr4_dispatch_dims_t d_up = v.has_cmat_f16_8x8
        ? fsr4_dispatch_up2x2_ane_cmat(up_gw, up_gh, ane_in_mode)
        : fsr4_dispatch_fused_16x16(up_gw, up_gh, 1u);

    double *enc_ms = (double *)calloc((size_t)iters, sizeof(double));
    double *ane_ms = (double *)calloc((size_t)iters, sizeof(double));
    double *dec_ms = (double *)calloc((size_t)iters, sizeof(double));
    double *tot_ms = (double *)calloc((size_t)iters, sizeof(double));
    double *hs1_stage[7];
    for (int s = 0; s < 7; s++) {
        hs1_stage[s] = do_profile ? (double *)calloc((size_t)iters, sizeof(double)) : NULL;
    }

    uint32_t q_enc_cnt = do_profile ? 4u : 2u;
    uint32_t q_dec_off = do_profile ? 4u : 2u;
    uint32_t q_dec_cnt = do_profile ? 4u : 2u;
    uint32_t q_tot_cnt = q_enc_cnt + q_dec_cnt;

    bool in_foreign = false;
    int total_runs = warmup + iters;
    for (int iter = 0; iter < total_runs; iter++) {
        uint64_t t0 = now_ns();
        VkCommandBufferBeginInfo bi = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        };

        /* CmdBuf 0: Fused Stem -> 2x Fused S1 Enc (Skip1) -> Down1->2 to planar ANE dma-buf */
        VkResult vr = v.vkResetCommandBuffer(cmds[0], 0);
        if (vr != VK_SUCCESS) {
            fprintf(stderr, "error: hybrid-scale1 vkResetCommandBuffer enc failed (VkResult=%d, iter=%d)\n", vr, iter);
            break;
        }
        vr = v.vkBeginCommandBuffer(cmds[0], &bi);
        if (vr != VK_SUCCESS) {
            fprintf(stderr, "error: hybrid-scale1 vkBeginCommandBuffer enc failed (VkResult=%d, iter=%d)\n", vr, iter);
            break;
        }
        if (v.has_timestamps) {
            v.vkCmdResetQueryPool(cmds[0], v.query_pool, 0u, q_enc_cnt);
            v.vkCmdWriteTimestamp(cmds[0], VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, v.query_pool, 0u);
        }
        if (in_foreign) {
            VkBufferMemoryBarrier acq = {
                .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                .dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_FOREIGN_EXT,
                .dstQueueFamilyIndex = v.qf_idx,
                .buffer = b_ane_in.buf, .offset = 0, .size = VK_WHOLE_SIZE,
            };
            v.vkCmdPipelineBarrier(cmds[0], VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, NULL, 1u, &acq, 0, NULL);
        }
        v.vkCmdBindPipeline(cmds[0], VK_PIPELINE_BIND_POINT_COMPUTE, p_stem.pipe);
        v.vkCmdBindDescriptorSets(cmds[0], VK_PIPELINE_BIND_POINT_COMPUTE, p_stem.pl, 0, 1, &ds_stem, 0, NULL);
        v.vkCmdPushConstants(cmds[0], p_stem.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_stem), &pc_stem);
        v.vkCmdDispatch(cmds[0], d_stem.groups_x, d_stem.groups_y, d_stem.groups_z);
        vk_cmd_compute_barrier(&v, cmds[0]);
        rec_prof_ts(&v, cmds[0], do_profile, 1u);

        v.vkCmdBindPipeline(cmds[0], VK_PIPELINE_BIND_POINT_COMPUTE, p_s1.pipe);
        v.vkCmdBindDescriptorSets(cmds[0], VK_PIPELINE_BIND_POINT_COMPUTE, p_s1.pl, 0, 1, &ds_e0, 0, NULL);
        v.vkCmdPushConstants(cmds[0], p_s1.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_s1), &pc_s1);
        v.vkCmdDispatch(cmds[0], d_s1.groups_x, d_s1.groups_y, d_s1.groups_z);
        vk_cmd_compute_barrier(&v, cmds[0]);

        v.vkCmdBindPipeline(cmds[0], VK_PIPELINE_BIND_POINT_COMPUTE, p_s1.pipe);
        v.vkCmdBindDescriptorSets(cmds[0], VK_PIPELINE_BIND_POINT_COMPUTE, p_s1.pl, 0, 1, &ds_e1, 0, NULL);
        v.vkCmdPushConstants(cmds[0], p_s1.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_s1), &pc_s1);
        v.vkCmdDispatch(cmds[0], d_s1.groups_x, d_s1.groups_y, d_s1.groups_z);
        vk_cmd_compute_barrier(&v, cmds[0]);
        rec_prof_ts(&v, cmds[0], do_profile, 2u);

        v.vkCmdBindPipeline(cmds[0], VK_PIPELINE_BIND_POINT_COMPUTE, p_down_ane.pipe);
        v.vkCmdBindDescriptorSets(cmds[0], VK_PIPELINE_BIND_POINT_COMPUTE, p_down_ane.pl, 0, 1, &ds_dn, 0, NULL);
        v.vkCmdPushConstants(cmds[0], p_down_ane.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_dn), &pc_dn);
        v.vkCmdDispatch(cmds[0], d_dn.groups_x, d_dn.groups_y, d_dn.groups_z);

        VkBufferMemoryBarrier rel_in = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
            .srcQueueFamilyIndex = v.qf_idx,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_FOREIGN_EXT,
            .buffer = b_ane_in.buf, .offset = 0, .size = VK_WHOLE_SIZE,
        };
        v.vkCmdPipelineBarrier(cmds[0], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                               VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, NULL, 1u, &rel_in, 0, NULL);
        if (v.has_timestamps) {
            v.vkCmdWriteTimestamp(cmds[0], VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, v.query_pool, q_enc_cnt - 1u);
        }
        vr = v.vkEndCommandBuffer(cmds[0]);
        if (vr != VK_SUCCESS) {
            fprintf(stderr, "error: hybrid-scale1 vkEndCommandBuffer enc failed (VkResult=%d, iter=%d)\n", vr, iter);
            break;
        }

        VkSubmitInfo sub_enc = {
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1u, .pCommandBuffers = &cmds[0],
            .signalSemaphoreCount = 1u, .pSignalSemaphores = &sem_g2a,
        };
        vr = v.vkQueueSubmit(v.queue, 1u, &sub_enc, VK_NULL_HANDLE);
        if (vr != VK_SUCCESS) {
            fprintf(stderr, "error: hybrid-scale1 vkQueueSubmit enc failed (VkResult=%d, iter=%d)\n", vr, iter);
            break;
        }
        in_foreign = true;

        VkSemaphoreGetFdInfoKHR sgfi = {
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR,
            .semaphore = sem_g2a,
            .handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT,
        };
        int in_fence_fd = -1;
        vr = v.vkGetSemaphoreFdKHR(v.dev, &sgfi, &in_fence_fd);
        if (vr != VK_SUCCESS) {
            fprintf(stderr, "error: vkGetSemaphoreFdKHR failed (VkResult=%d, iter=%d)\n", vr, iter);
            break;
        }

        struct drm_ane_h16_exec_sync es;
        memset(&es, 0, sizeof(es));
        es.count = ane.surface_count;
        es.flags = DRM_ANE_H16_EXEC_IN_PLACE | DRM_ANE_H16_EXEC_SYNC_OUT_FENCE;
        es.in_fence_fd = in_fence_fd;
        es.out_fence_fd = -1;
        int io_rc = ioctl(ane.fd, DRM_IOCTL_ANE_H16_EXEC_SYNC, &es);
        if (in_fence_fd >= 0) close(in_fence_fd);
        if (io_rc != 0 || es.out_fence_fd < 0) {
            fprintf(stderr, "error: H16_EXEC_SYNC failed: %s (iter=%d)\n", strerror(errno), iter);
            break;
        }

        VkImportSemaphoreFdInfoKHR isfi = {
            .sType = VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR,
            .semaphore = sem_a2g,
            .flags = VK_SEMAPHORE_IMPORT_TEMPORARY_BIT,
            .handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT,
            .fd = es.out_fence_fd,
        };
        vr = v.vkImportSemaphoreFdKHR(v.dev, &isfi);
        if (vr != VK_SUCCESS) {
            close(es.out_fence_fd);
            fprintf(stderr, "error: vkImportSemaphoreFdKHR failed (VkResult=%d, iter=%d)\n", vr, iter);
            break;
        }

        /* CmdBuf 1: acquire ane_out -> Up2->1+Skip1 -> S1 Dec b0 -> Fused S1 Dec b1 + Head + D2S */
        vr = v.vkResetCommandBuffer(cmds[1], 0);
        if (vr == VK_SUCCESS) vr = v.vkBeginCommandBuffer(cmds[1], &bi);
        if (vr != VK_SUCCESS) {
            fprintf(stderr, "error: hybrid-scale1 begin dec CB failed (VkResult=%d, iter=%d)\n", vr, iter);
            break;
        }
        if (v.has_timestamps) {
            v.vkCmdResetQueryPool(cmds[1], v.query_pool, q_dec_off, q_dec_cnt);
            v.vkCmdWriteTimestamp(cmds[1], VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, v.query_pool, q_dec_off);
        }
        VkBufferMemoryBarrier acq_out = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
            .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_FOREIGN_EXT,
            .dstQueueFamilyIndex = v.qf_idx,
            .buffer = b_ane_out.buf, .offset = 0, .size = VK_WHOLE_SIZE,
        };
        v.vkCmdPipelineBarrier(cmds[1], VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                               VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, NULL, 1u, &acq_out, 0, NULL);

        v.vkCmdBindPipeline(cmds[1], VK_PIPELINE_BIND_POINT_COMPUTE, p_up_ane.pipe);
        v.vkCmdBindDescriptorSets(cmds[1], VK_PIPELINE_BIND_POINT_COMPUTE, p_up_ane.pl, 0, 1, &ds_up, 0, NULL);
        v.vkCmdPushConstants(cmds[1], p_up_ane.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_up), &pc_up);
        v.vkCmdDispatch(cmds[1], d_up.groups_x, d_up.groups_y, d_up.groups_z);
        vk_cmd_compute_barrier(&v, cmds[1]);
        rec_prof_ts(&v, cmds[1], do_profile, q_dec_off + 1u);

        v.vkCmdBindPipeline(cmds[1], VK_PIPELINE_BIND_POINT_COMPUTE, p_s1.pipe);
        v.vkCmdBindDescriptorSets(cmds[1], VK_PIPELINE_BIND_POINT_COMPUTE, p_s1.pl, 0, 1, &ds_d0, 0, NULL);
        v.vkCmdPushConstants(cmds[1], p_s1.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_s1), &pc_s1);
        v.vkCmdDispatch(cmds[1], d_s1.groups_x, d_s1.groups_y, d_s1.groups_z);
        vk_cmd_compute_barrier(&v, cmds[1]);
        rec_prof_ts(&v, cmds[1], do_profile, q_dec_off + 2u);

        v.vkCmdBindPipeline(cmds[1], VK_PIPELINE_BIND_POINT_COMPUTE, p_s1_head.pipe);
        v.vkCmdBindDescriptorSets(cmds[1], VK_PIPELINE_BIND_POINT_COMPUTE, p_s1_head.pl, 0, 1, &ds_d1_head, 0, NULL);
        v.vkCmdPushConstants(cmds[1], p_s1_head.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_s1_head), &pc_s1_head);
        v.vkCmdDispatch(cmds[1], d_s1_head.groups_x, d_s1_head.groups_y, d_s1_head.groups_z);

        VkBufferMemoryBarrier rel_out = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_SHADER_READ_BIT,
            .srcQueueFamilyIndex = v.qf_idx,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_FOREIGN_EXT,
            .buffer = b_ane_out.buf, .offset = 0, .size = VK_WHOLE_SIZE,
        };
        v.vkCmdPipelineBarrier(cmds[1], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                               VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, NULL, 1u, &rel_out, 0, NULL);
        if (v.has_timestamps) {
            v.vkCmdWriteTimestamp(cmds[1], VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, v.query_pool, q_dec_off + q_dec_cnt - 1u);
        }
        vr = v.vkEndCommandBuffer(cmds[1]);
        if (vr != VK_SUCCESS) {
            fprintf(stderr, "error: hybrid-scale1 vkEndCommandBuffer dec failed (VkResult=%d, iter=%d)\n", vr, iter);
            break;
        }

        VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        VkSubmitInfo sub_dec = {
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .waitSemaphoreCount = 1u, .pWaitSemaphores = &sem_a2g, .pWaitDstStageMask = &wait_stage,
            .commandBufferCount = 1u, .pCommandBuffers = &cmds[1],
        };
        v.vkResetFences(v.dev, 1u, &done_fence);
        vr = v.vkQueueSubmit(v.queue, 1u, &sub_dec, done_fence);
        if (vr != VK_SUCCESS) {
            fprintf(stderr, "error: hybrid-scale1 vkQueueSubmit dec failed (VkResult=%d, iter=%d)\n", vr, iter);
            break;
        }
        vr = v.vkWaitForFences(v.dev, 1u, &done_fence, VK_TRUE, 10000000000ULL);
        if (vr != VK_SUCCESS) {
            fprintf(stderr, "error: hybrid-scale1 vkWaitForFences dec failed (VkResult=%d, iter=%d)\n", vr, iter);
            break;
        }
        uint64_t t1 = now_ns();

        if (iter >= warmup) {
            int k = iter - warmup;
            tot_ms[k] = (double)(t1 - t0) / 1e6;
            if (v.has_timestamps) {
                uint64_t ts[8];
                memset(ts, 0, sizeof(ts));
                if (v.vkGetQueryPoolResults(v.dev, v.query_pool, 0u, q_tot_cnt,
                                            (size_t)q_tot_cnt * sizeof(uint64_t), ts,
                                            sizeof(uint64_t),
                                            VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) {
                    uint64_t ts_enc_end = ts[q_enc_cnt - 1u];
                    uint64_t ts_dec_beg = ts[q_dec_off];
                    uint64_t ts_dec_end = ts[q_dec_off + q_dec_cnt - 1u];
                    enc_ms[k] = (ts_enc_end >= ts[0]) ? ((double)(ts_enc_end - ts[0]) * v.ts_period_ms) : 0.0;
                    dec_ms[k] = (ts_dec_end >= ts_dec_beg) ? ((double)(ts_dec_end - ts_dec_beg) * v.ts_period_ms) : 0.0;
                    ane_ms[k] = (ts_dec_beg >= ts_enc_end) ? ((double)(ts_dec_beg - ts_enc_end) * v.ts_period_ms)
                                                           : fmax(0.0, tot_ms[k] - enc_ms[k] - dec_ms[k]);
                    if (do_profile) {
                        hs1_stage[0][k] = (ts[1] >= ts[0]) ? ((double)(ts[1] - ts[0]) * v.ts_period_ms) : 0.0;
                        hs1_stage[1][k] = (ts[2] >= ts[1]) ? ((double)(ts[2] - ts[1]) * v.ts_period_ms) : 0.0;
                        hs1_stage[2][k] = (ts[3] >= ts[2]) ? ((double)(ts[3] - ts[2]) * v.ts_period_ms) : 0.0;
                        hs1_stage[3][k] = ane_ms[k];
                        hs1_stage[4][k] = (ts[5] >= ts[4]) ? ((double)(ts[5] - ts[4]) * v.ts_period_ms) : 0.0;
                        hs1_stage[5][k] = (ts[6] >= ts[5]) ? ((double)(ts[6] - ts[5]) * v.ts_period_ms) : 0.0;
                        hs1_stage[6][k] = (ts[7] >= ts[6]) ? ((double)(ts[7] - ts[6]) * v.ts_period_ms) : 0.0;
                    }
                }
            }
        }
        if (iter == total_runs - 1) rc = 0;
    }

    if (rc == 0) {
        if (v.has_timestamps) {
            print_stats("gpu_enc_ms", enc_ms, iters);
            print_stats("ane_s23_ms", ane_ms, iters);
            print_stats("gpu_dec_ms", dec_ms, iters);
        }
        print_stats("total_ms (wall)", tot_ms, iters);
        if (do_profile && v.has_timestamps) {
            static const char *const hs1_names[7] = {
                "stem", "s1_enc", "down12_ane", "ane_s23", "up21_ane", "s1_dec0", "s1_dec1+hd"
            };
            print_profile_table("hybrid-scale1", hs1_names, hs1_stage, 7, iters);
        }
        if (dump_out_path && dump_out_path[0] != '\0') {
            if (vk_dump_images_to_file(&v, &out0, &out1, dump_out_path) != 0) {
                rc = 1;
            }
        }
    }

    for (int s = 0; s < 7; s++) free(hs1_stage[s]);
    free(enc_ms); free(ane_ms); free(dec_ms); free(tot_ms);
    v.vkQueueWaitIdle(v.queue);
    v.vkDestroyFence(v.dev, done_fence, NULL);
    v.vkFreeCommandBuffers(v.dev, v.cmd_pool, 2u, cmds);
    v.vkDestroySemaphore(v.dev, sem_g2a, NULL);
    v.vkDestroySemaphore(v.dev, sem_a2g, NULL);

cleanup:
    if (exp_in.fd >= 0) close(exp_in.fd);
    if (exp_out.fd >= 0) close(exp_out.fd);
    fsr4_hybrid_gpu_weights_free(&gw);
    fsr4_hybrid_weights_free(&fw);
    vk_pipe_destroy(&v, &p_stem); vk_pipe_destroy(&v, &p_s1);
    vk_pipe_destroy(&v, &p_s1_head);
    vk_pipe_destroy(&v, &p_down_ane); vk_pipe_destroy(&v, &p_up_ane);
    vk_buf_destroy(&v, &b_ane_in); vk_buf_destroy(&v, &b_ane_out);
    vk_buf_destroy(&v, &b_s1_a); vk_buf_destroy(&v, &b_s1_b);
    vk_buf_destroy(&v, &b_skip); vk_buf_destroy(&v, &b_dummy_pln);
    vk_buf_destroy(&v, &b_weights);
    vk_img_destroy(&v, &in0); vk_img_destroy(&v, &in1);
    vk_img_destroy(&v, &out0); vk_img_destroy(&v, &out1);
    vk_ctx_destroy(&v);
    ane_close(&ane);
    return rc;
}

/* ---- Mode 3: Hybrid-Tile (Concurrent GPU Top Strip + H16 ANE Bottom Strip + Stitch) ---- */

static int run_mode_hybrid_tile(uint32_t width, uint32_t height, float gpu_frac, uint32_t halo_px,
                                int warmup, int iters, const char *hwx_path, const char *dev_path,
                                bool do_profile, bool allow_cmat,
                                const char *weights_dir, const char *dump_out_path) {
    fsr4_tile_plan_t plan;
    if (!fsr4_tile_plan_compute(width, height, gpu_frac, halo_px, &plan)) {
        fprintf(stderr, "error: invalid tile plan (w=%u h=%u gpu_frac=%.3f halo=%u)\n",
                width, height, (double)gpu_frac, halo_px);
        return 1;
    }
    if (!plan.gpu_active || !plan.ane_active) {
        fprintf(stderr, "error: hybrid-tile requires interior split (0 < gpu_frac < 1; got split_y=%u/%u)\n",
                plan.split_y, height);
        return 1;
    }

    struct ane_prog ane;
    if (ane_load(&ane, dev_path, hwx_path) != 0) return 1;

    uint64_t ane_in_sz  = ane.surface_size[ane.in_idx];
    uint64_t ane_out_sz = ane.surface_size[ane.out_idx];
    if (ane_in_sz < plan.ane.s2d_in.total_bytes || ane_out_sz < plan.ane.pre_d2s_out.total_bytes) {
        fprintf(stderr, "error: ANE tile HWX surfaces (in=%llu out=%llu) < planned ANE strip [1,28,%u,%u]=%llu / [1,32,%u,%u]=%llu\n",
                (unsigned long long)ane_in_sz, (unsigned long long)ane_out_sz,
                plan.ane.s2d_in.height, plan.ane.s2d_in.width, (unsigned long long)plan.ane.s2d_in.total_bytes,
                plan.ane.pre_d2s_out.height, plan.ane.pre_d2s_out.width, (unsigned long long)plan.ane.pre_d2s_out.total_bytes);
        ane_close(&ane);
        return 1;
    }

    struct vk_ctx v;
    if (vk_ctx_init(&v, true, allow_cmat) != 0) {
        ane_close(&ane);
        return 1;
    }

    printf("Mode: hybrid-tile  res=%ux%u  split_y=%u (gpu_frac=%.3f, halo=%u, %s, direct-out zero-copy)\n"
           "  GPU top strip : out=[0..%u) in=[0..%u) padded_h=%u (direct D2S -> outTex0/1)\n"
           "  ANE bot strip : out=[%u..%u) in=[%u..%u) padded_h=%u crop_top=%u (ANE-only unpack)\n",
           width, height, plan.split_y, (double)plan.effective_gpu_fraction, plan.halo_px,
           v.has_cmat_f16_8x8 ? "cmat-f16matmad8x8" : "scalar-2x2",
           plan.gpu.out_h, plan.gpu.in_h, plan.gpu.padded_h,
           plan.ane.out_y, plan.ane.out_y + plan.ane.out_h,
           plan.ane.in_y, plan.ane.in_y + plan.ane.in_h, plan.ane.padded_h, plan.ane.halo_top_px);

    struct drm_ane_h16_export_dmabuf exp_in = {
        .index = (uint32_t)ane.in_idx, .flags = DRM_CLOEXEC | DRM_RDWR, .fd = -1, .pad = 0
    };
    struct drm_ane_h16_export_dmabuf exp_out = {
        .index = (uint32_t)ane.out_idx, .flags = DRM_CLOEXEC, .fd = -1, .pad = 0
    };
    if (ioctl(ane.fd, DRM_IOCTL_ANE_H16_EXPORT_DMABUF, &exp_in) != 0 ||
        ioctl(ane.fd, DRM_IOCTL_ANE_H16_EXPORT_DMABUF, &exp_out) != 0) {
        fprintf(stderr, "error: DRM_IOCTL_ANE_H16_EXPORT_DMABUF failed: %s\n", strerror(errno));
        if (exp_in.fd >= 0) close(exp_in.fd);
        if (exp_out.fd >= 0) close(exp_out.fd);
        vk_ctx_destroy(&v); ane_close(&ane);
        return 1;
    }

    struct vk_buf b_ane_in, b_ane_out;
    struct vk_img in0, in1, out0, out1;
    struct gpu_unet unet;
    fsr4_hybrid_weights_t fw;
    memset(&b_ane_in, 0, sizeof(b_ane_in)); memset(&b_ane_out, 0, sizeof(b_ane_out));
    memset(&in0, 0, sizeof(in0)); memset(&in1, 0, sizeof(in1));
    memset(&out0, 0, sizeof(out0)); memset(&out1, 0, sizeof(out1));
    memset(&unet, 0, sizeof(unet));
    memset(&fw, 0, sizeof(fw));

    int rc = 1;
    if (bench_load_weights(weights_dir, (uint32_t)v.props.limits.minStorageBufferOffsetAlignment, &fw) != 0) {
        goto cleanup;
    }
    if (vk_buf_import_dmabuf(&v, &exp_in.fd, ane_in_sz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &b_ane_in) != 0 ||
        vk_buf_import_dmabuf(&v, &exp_out.fd, ane_out_sz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &b_ane_out) != 0) {
        fprintf(stderr, "error: failed to import ANE dma-bufs\n");
        goto cleanup;
    }

    size_t n_pix = (size_t)width * height;
    uint16_t *in0_h = (uint16_t *)calloc(n_pix * 4u, sizeof(uint16_t));
    uint16_t *in1_h = (uint16_t *)calloc(n_pix * 4u, sizeof(uint16_t));
    fill_deterministic_input(width, height, in0_h, in1_h);

    /* Zero-copy direct-out: GPU writes [0..split_y) directly to outTex0/1 (no b_gpu_out buffer!) */
    if (vk_img_create(&v, width, height, &in0) != 0 || vk_img_create(&v, width, height, &in1) != 0 ||
        vk_img_create(&v, width, height, &out0) != 0 || vk_img_create(&v, width, height, &out1) != 0 ||
        vk_init_images_with_input(&v, width, height, in0_h, in1_h, &in0, &in1, &out0, &out1) != 0 ||
        gpu_unet_init(&v, &unet, &fw, width, height, plan.gpu.in_y, plan.gpu.padded_h, plan.split_y,
                      &in0, &in1, &out0, &out1, b_ane_out.buf, false) != 0) {
        free(in0_h); free(in1_h);
        fprintf(stderr, "error: hybrid-tile GPU U-Net init failed\n");
        goto cleanup;
    }
    free(in0_h); free(in1_h);

    /* Separate descriptor set for packing ANE bottom strip directly into b_ane_in */
    VkDescriptorSet ds_pack_ane = alloc_ds(&v, unet.p_pack.dsl);
    VkDescriptorImageInfo di_in0 = { VK_NULL_HANDLE, in0.view, VK_IMAGE_LAYOUT_GENERAL };
    VkDescriptorImageInfo di_in1 = { VK_NULL_HANDLE, in1.view, VK_IMAGE_LAYOUT_GENERAL };
    VkDescriptorBufferInfo bi_ain = { b_ane_in.buf, 0, VK_WHOLE_SIZE };
    VkWriteDescriptorSet wpa[3] = {
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ds_pack_ane, .dstBinding = 0,
          .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &di_in0 },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ds_pack_ane, .dstBinding = 1,
          .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &di_in1 },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ds_pack_ane, .dstBinding = 2,
          .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi_ain },
    };
    v.vkUpdateDescriptorSets(v.dev, 3u, wpa, 0, NULL);

    VkExportSemaphoreCreateInfo esci = {
        .sType = VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO,
        .handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT,
    };
    VkSemaphoreCreateInfo sci = { .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, .pNext = &esci };
    VkSemaphore sem_g2a = VK_NULL_HANDLE, sem_a2g = VK_NULL_HANDLE;
    v.vkCreateSemaphore(v.dev, &sci, NULL, &sem_g2a);
    v.vkCreateSemaphore(v.dev, &sci, NULL, &sem_a2g);

    VkCommandBuffer cmds[3];
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = v.cmd_pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 3u,
    };
    v.vkAllocateCommandBuffers(v.dev, &cbai, cmds);

    /* Pre-record CmdBuf 1 (GPU top strip U-Net) once since it has no external ownership flip */
    VkCommandBufferBeginInfo bi_reuse = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    v.vkBeginCommandBuffer(cmds[1], &bi_reuse);
    if (v.has_timestamps) {
        v.vkCmdResetQueryPool(cmds[1], v.query_pool, 2u, 2u);
        if (do_profile) {
            v.vkCmdResetQueryPool(cmds[1], v.query_pool, 6u, FSR4_PROFILE_STAGES + 1u);
        }
        v.vkCmdWriteTimestamp(cmds[1], VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, v.query_pool, 2u);
    }
    gpu_unet_record_body(&v, cmds[1], &unet, do_profile, 6u);
    if (v.has_timestamps) {
        v.vkCmdWriteTimestamp(cmds[1], VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, v.query_pool, 3u);
    }
    v.vkEndCommandBuffer(cmds[1]);

    fsr4_pc_tile_stitch_t spc;
    fsr4_tile_stitch_fill_pc(&plan, FSR4_STITCH_ANE_ONLY_D2S_32CH, &spc);

    /* Pre-record CmdBuf 2 (ANE-only unpack for [split_y..out_h); GPU already wrote [0..split_y) directly) */
    v.vkBeginCommandBuffer(cmds[2], &bi_reuse);
    if (v.has_timestamps) {
        v.vkCmdResetQueryPool(cmds[2], v.query_pool, 4u, 2u);
        v.vkCmdWriteTimestamp(cmds[2], VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, v.query_pool, 4u);
    }
    VkBufferMemoryBarrier acq_out = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_FOREIGN_EXT,
        .dstQueueFamilyIndex = v.qf_idx,
        .buffer = b_ane_out.buf, .offset = 0, .size = VK_WHOLE_SIZE,
    };
    VkMemoryBarrier mb_gpu = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
    };
    v.vkCmdPipelineBarrier(cmds[2], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           0, 1u, &mb_gpu, 1u, &acq_out, 0, NULL);
    gpu_unet_record_stitch(&v, cmds[2], &unet, &spc);
    VkBufferMemoryBarrier rel_out = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_READ_BIT,
        .srcQueueFamilyIndex = v.qf_idx,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_FOREIGN_EXT,
        .buffer = b_ane_out.buf, .offset = 0, .size = VK_WHOLE_SIZE,
    };
    v.vkCmdPipelineBarrier(cmds[2], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, NULL, 1u, &rel_out, 0, NULL);
    if (v.has_timestamps) {
        v.vkCmdWriteTimestamp(cmds[2], VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, v.query_pool, 5u);
    }
    v.vkEndCommandBuffer(cmds[2]);

    VkFence done_fence = VK_NULL_HANDLE;
    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    v.vkCreateFence(v.dev, &fci, NULL, &done_fence);

    fsr4_pc_tile_pack_s2d_t pc_pack_ane = {
        width, height, plan.ane.in_y, plan.ane.padded_h,
        plan.ane.s2d_in.width, plan.ane.s2d_in.height, plan.ane.s2d_in.row_stride_f16, 0u
    };
    fsr4_dispatch_dims_t d_pack_ane = fsr4_dispatch_tile_pack(plan.ane.s2d_in.width, plan.ane.s2d_in.height);

    double *pack_ms   = (double *)calloc((size_t)iters, sizeof(double));
    double *gtile_ms  = (double *)calloc((size_t)iters, sizeof(double));
    double *atile_ms  = (double *)calloc((size_t)iters, sizeof(double));
    double *stitch_ms = (double *)calloc((size_t)iters, sizeof(double));
    double *wall_ms   = (double *)calloc((size_t)iters, sizeof(double));
    double *tile_stage[FSR4_PROFILE_STAGES];
    for (int s = 0; s < FSR4_PROFILE_STAGES; s++) {
        tile_stage[s] = do_profile ? (double *)calloc((size_t)iters, sizeof(double)) : NULL;
    }

    bool in_foreign = false;
    int total_runs = warmup + iters;
    for (int iter = 0; iter < total_runs; iter++) {
        uint64_t t0 = now_ns();
        VkCommandBufferBeginInfo bi_one = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        };

        /* 1. Pack ANE bottom strip -> release to FOREIGN -> signal SYNC_FD */
        v.vkResetCommandBuffer(cmds[0], 0);
        v.vkBeginCommandBuffer(cmds[0], &bi_one);
        if (v.has_timestamps) {
            v.vkCmdResetQueryPool(cmds[0], v.query_pool, 0u, 2u);
            v.vkCmdWriteTimestamp(cmds[0], VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, v.query_pool, 0u);
        }
        if (in_foreign) {
            VkBufferMemoryBarrier acq = {
                .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                .dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_FOREIGN_EXT,
                .dstQueueFamilyIndex = v.qf_idx,
                .buffer = b_ane_in.buf, .offset = 0, .size = VK_WHOLE_SIZE,
            };
            v.vkCmdPipelineBarrier(cmds[0], VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, NULL, 1u, &acq, 0, NULL);
        }
        v.vkCmdBindPipeline(cmds[0], VK_PIPELINE_BIND_POINT_COMPUTE, unet.p_pack.pipe);
        v.vkCmdBindDescriptorSets(cmds[0], VK_PIPELINE_BIND_POINT_COMPUTE, unet.p_pack.pl, 0, 1, &ds_pack_ane, 0, NULL);
        v.vkCmdPushConstants(cmds[0], unet.p_pack.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_pack_ane), &pc_pack_ane);
        v.vkCmdDispatch(cmds[0], d_pack_ane.groups_x, d_pack_ane.groups_y, d_pack_ane.groups_z);
        VkBufferMemoryBarrier rel_in = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
            .srcQueueFamilyIndex = v.qf_idx,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_FOREIGN_EXT,
            .buffer = b_ane_in.buf, .offset = 0, .size = VK_WHOLE_SIZE,
        };
        v.vkCmdPipelineBarrier(cmds[0], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                               VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, NULL, 1u, &rel_in, 0, NULL);
        if (v.has_timestamps) {
            v.vkCmdWriteTimestamp(cmds[0], VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, v.query_pool, 1u);
        }
        v.vkEndCommandBuffer(cmds[0]);

        VkSubmitInfo sub_pack = {
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1u, .pCommandBuffers = &cmds[0],
            .signalSemaphoreCount = 1u, .pSignalSemaphores = &sem_g2a,
        };
        if (v.vkQueueSubmit(v.queue, 1u, &sub_pack, VK_NULL_HANDLE) != VK_SUCCESS) {
            fprintf(stderr, "error: hybrid-tile pack submit failed\n");
            break;
        }
        in_foreign = true;

        VkSemaphoreGetFdInfoKHR sgfi = {
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR,
            .semaphore = sem_g2a,
            .handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT,
        };
        int in_fence_fd = -1;
        if (v.vkGetSemaphoreFdKHR(v.dev, &sgfi, &in_fence_fd) != VK_SUCCESS) {
            fprintf(stderr, "error: vkGetSemaphoreFdKHR failed\n");
            break;
        }

        /* 2. Kick H16 ANE bottom strip asynchronously (returns out_fence_fd immediately) */
        struct drm_ane_h16_exec_sync es;
        memset(&es, 0, sizeof(es));
        es.count = ane.surface_count;
        es.flags = DRM_ANE_H16_EXEC_IN_PLACE | DRM_ANE_H16_EXEC_SYNC_OUT_FENCE;
        es.in_fence_fd = in_fence_fd;
        es.out_fence_fd = -1;
        int io_rc = ioctl(ane.fd, DRM_IOCTL_ANE_H16_EXEC_SYNC, &es);
        if (in_fence_fd >= 0) close(in_fence_fd);
        if (io_rc != 0 || es.out_fence_fd < 0) {
            fprintf(stderr, "error: hybrid-tile H16_EXEC_SYNC failed: %s\n", strerror(errno));
            break;
        }

        int ane_poll_fd = dup(es.out_fence_fd);
        VkImportSemaphoreFdInfoKHR isfi = {
            .sType = VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR,
            .semaphore = sem_a2g,
            .flags = VK_SEMAPHORE_IMPORT_TEMPORARY_BIT,
            .handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT,
            .fd = es.out_fence_fd,
        };
        if (v.vkImportSemaphoreFdKHR(v.dev, &isfi) != VK_SUCCESS) {
            close(es.out_fence_fd);
            if (ane_poll_fd >= 0) close(ane_poll_fd);
            fprintf(stderr, "error: vkImportSemaphoreFdKHR failed\n");
            break;
        }

        /* 3. Immediately submit GPU top strip U-Net (executes CONCURRENTLY with H16 ANE!) */
        VkSubmitInfo sub_gpu = {
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1u, .pCommandBuffers = &cmds[1],
        };
        if (v.vkQueueSubmit(v.queue, 1u, &sub_gpu, VK_NULL_HANDLE) != VK_SUCCESS) {
            if (ane_poll_fd >= 0) close(ane_poll_fd);
            fprintf(stderr, "error: hybrid-tile GPU strip submit failed\n");
            break;
        }
        /* 4. Submit tile_stitch waiting on sem_a2g (runs right after BOTH GPU & ANE finish) */
        VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        VkSubmitInfo sub_stitch = {
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .waitSemaphoreCount = 1u, .pWaitSemaphores = &sem_a2g, .pWaitDstStageMask = &wait_stage,
            .commandBufferCount = 1u, .pCommandBuffers = &cmds[2],
        };
        v.vkResetFences(v.dev, 1u, &done_fence);
        if (v.vkQueueSubmit(v.queue, 1u, &sub_stitch, done_fence) != VK_SUCCESS) {
            if (ane_poll_fd >= 0) close(ane_poll_fd);
            fprintf(stderr, "error: hybrid-tile stitch submit failed\n");
            break;
        }

        /* Observe exact ANE completion timestamp while GPU + stitch run in parallel */
        uint64_t t_ane_done = 0;
        if (ane_poll_fd >= 0) {
            struct pollfd pfd = { .fd = ane_poll_fd, .events = POLLIN, .revents = 0 };
            if (poll(&pfd, 1, 5000) > 0) t_ane_done = now_ns();
            close(ane_poll_fd);
        }

        if (v.vkWaitForFences(v.dev, 1u, &done_fence, VK_TRUE, 10000000000ULL) != VK_SUCCESS) {
            fprintf(stderr, "error: hybrid-tile wait failed\n");
            break;
        }
        uint64_t t1 = now_ns();

        if (iter >= warmup) {
            int k = iter - warmup;
            wall_ms[k] = (double)(t1 - t0) / 1e6;
            double p_ms = 0.0;
            if (v.has_timestamps) {
                uint32_t qn = do_profile ? (6u + FSR4_PROFILE_STAGES + 1u) : 6u;
                uint64_t ts[6 + FSR4_PROFILE_STAGES + 1];
                memset(ts, 0, sizeof(ts));
                if (v.vkGetQueryPoolResults(v.dev, v.query_pool, 0u, qn, (size_t)qn * sizeof(uint64_t), ts,
                                            sizeof(uint64_t),
                                            VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) {
                    p_ms         = (ts[1] >= ts[0]) ? ((double)(ts[1] - ts[0]) * v.ts_period_ms) : 0.0;
                    pack_ms[k]   = p_ms;
                    gtile_ms[k]  = (ts[3] >= ts[2]) ? ((double)(ts[3] - ts[2]) * v.ts_period_ms) : 0.0;
                    stitch_ms[k] = (ts[5] >= ts[4]) ? ((double)(ts[5] - ts[4]) * v.ts_period_ms) : 0.0;
                    if (do_profile) {
                        for (int s = 0; s < FSR4_PROFILE_STAGES; s++) {
                            tile_stage[s][k] = (ts[6 + s + 1] >= ts[6 + s])
                                ? ((double)(ts[6 + s + 1] - ts[6 + s]) * v.ts_period_ms)
                                : 0.0;
                        }
                    }
                }
            }
            if (t_ane_done >= t0) {
                double a_ms = ((double)(t_ane_done - t0) / 1e6) - p_ms;
                atile_ms[k] = (a_ms > 0.0) ? a_ms : 0.0;
            }
        }
        if (iter == total_runs - 1) rc = 0;
    }

    if (rc == 0) {
        if (v.has_timestamps) {
            print_stats("pack_ane_ms", pack_ms, iters);
            print_stats("gpu_tile_ms", gtile_ms, iters);
        }
        print_stats("ane_tile_ms", atile_ms, iters);
        if (v.has_timestamps) {
            print_stats("stitch_ms", stitch_ms, iters);
        }
        print_stats("concurrent_wall_ms", wall_ms, iters);
        if (do_profile && v.has_timestamps) {
            print_profile_table("hybrid-tile GPU strip", k_profile_stage_names, tile_stage, FSR4_PROFILE_STAGES, iters);
        }
        if (dump_out_path && dump_out_path[0] != '\0') {
            if (vk_dump_images_to_file(&v, &out0, &out1, dump_out_path) != 0) {
                rc = 1;
            }
        }
    }

    for (int s = 0; s < FSR4_PROFILE_STAGES; s++) free(tile_stage[s]);
    free(pack_ms); free(gtile_ms); free(atile_ms); free(stitch_ms); free(wall_ms);
    v.vkQueueWaitIdle(v.queue);
    v.vkDestroyFence(v.dev, done_fence, NULL);
    v.vkFreeCommandBuffers(v.dev, v.cmd_pool, 3u, cmds);
    v.vkDestroySemaphore(v.dev, sem_g2a, NULL);
    v.vkDestroySemaphore(v.dev, sem_a2g, NULL);

cleanup:
    if (exp_in.fd >= 0) close(exp_in.fd);
    if (exp_out.fd >= 0) close(exp_out.fd);
    gpu_unet_destroy(&v, &unet);
    fsr4_hybrid_weights_free(&fw);
    vk_buf_destroy(&v, &b_ane_in); vk_buf_destroy(&v, &b_ane_out);
    vk_img_destroy(&v, &in0); vk_img_destroy(&v, &in1);
    vk_img_destroy(&v, &out0); vk_img_destroy(&v, &out1);
    vk_ctx_destroy(&v);
    ane_close(&ane);
    return rc;
}

/* ---- CLI Entrypoint ---- */

static void usage(const char *prog) {
    fprintf(stderr,
        "Usage: %s --mode <gpu-only|hybrid-scale1|hybrid-tile> [options]\n"
        "\n"
        "Modes:\n"
        "  --mode gpu-only      Full 39-conv real FSR 4.1 U-Net on Borealis FP16 GPU\n"
        "  --mode hybrid-scale1 Scale 1 on GPU + Scale 2+3 on live H16 ANE (dma-buf + SYNC_FD)\n"
        "  --mode hybrid-tile   Concurrent GPU top strip (direct-out) + H16 ANE bottom strip + ANE-only unpack\n"
        "\n"
        "Options:\n"
        "  --width <W>          Output width in pixels (default: 1920, even >= 32)\n"
        "  --height <H>         Output height in pixels (default: 1080, even >= 32)\n"
        "  --warmup <N>         Warmup iterations (default: 10)\n"
        "  --iters <N>          Measured iterations (default: 60)\n"
        "  --verify             (gpu-only) Verify GPU, direct-out tile, and scale1 paths vs CPU FP32\n"
        "  --profile            Print per-stage Vulkan timestamp breakdown in microseconds\n"
        "  --no-cmat            Disable VK_KHR_cooperative_matrix (force scalar 2x2 FP16 path)\n"
        "  --weights-dir <dir>  Load real extracted FSR 4.1 weights (extracted dir, graph/ dir, or .fsr4w)\n"
        "  --dump-out <path>    Write final [8, H, W] FP16 output tensor for verify_real_fsr4_reference.py\n"
        "  --hwx <path>         (hybrid-*) Path to H16 ANE .hwx program (s23 or ane_tile)\n"
        "  --gpu-frac <F>       (hybrid-tile) Top-strip fraction for GPU (default: 0.80)\n"
        "  --halo <px>          (hybrid-tile) Seam halo in pixels, multiple of 16 >= 32 (default: 32)\n"
        "  --device <path>      Optional /dev/accel/accelN override\n"
        "  -h, --help           Show this help message\n",
        prog);
}

int main(int argc, char **argv) {
    const char *mode = NULL;
    const char *hwx_path = NULL;
    const char *dev_path = NULL;
    const char *weights_dir = NULL;
    const char *dump_out_path = NULL;
    uint32_t width = 1920u;
    uint32_t height = 1080u;
    int warmup = 10;
    int iters = 60;
    float gpu_frac = -1.0f;
    uint32_t halo_px = 32u;
    bool do_verify = false;
    bool do_profile = false;
    bool allow_cmat = true;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) mode = argv[++i];
        else if (strcmp(argv[i], "--width") == 0 && i + 1 < argc) width = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--height") == 0 && i + 1 < argc) height = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) warmup = atoi(argv[++i]);
        else if (strcmp(argv[i], "--iters") == 0 && i + 1 < argc) iters = atoi(argv[++i]);
        else if (strcmp(argv[i], "--hwx") == 0 && i + 1 < argc) hwx_path = argv[++i];
        else if (strcmp(argv[i], "--gpu-frac") == 0 && i + 1 < argc) gpu_frac = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--halo") == 0 && i + 1 < argc) halo_px = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--device") == 0 && i + 1 < argc) dev_path = argv[++i];
        else if (strcmp(argv[i], "--weights-dir") == 0 && i + 1 < argc) weights_dir = argv[++i];
        else if (strcmp(argv[i], "--dump-out") == 0 && i + 1 < argc) dump_out_path = argv[++i];
        else if (strcmp(argv[i], "--verify") == 0) do_verify = true;
        else if (strcmp(argv[i], "--profile") == 0) do_profile = true;
        else if (strcmp(argv[i], "--no-cmat") == 0) allow_cmat = false;
        else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) { usage(argv[0]); return 0; }
        else { fprintf(stderr, "error: unknown argument '%s'\n", argv[i]); usage(argv[0]); return 2; }
    }

    if (!mode) {
        fprintf(stderr, "error: --mode is required\n");
        usage(argv[0]);
        return 2;
    }
    if (width < 32u || height < 32u || (width & 1u) != 0u || (height & 1u) != 0u) {
        fprintf(stderr, "error: --width and --height must be even and >= 32 (got %ux%u)\n", width, height);
        return 2;
    }
    if (warmup < 0) warmup = 0;
    if (iters < 1) iters = 1;

    if (strcmp(mode, "gpu-only") == 0) {
        return run_mode_gpu_only(width, height, warmup, iters, do_verify, do_profile, allow_cmat,
                                 weights_dir, dump_out_path);
    }
    if (strcmp(mode, "hybrid-scale1") == 0) {
        if (!hwx_path) {
            fprintf(stderr, "error: --mode hybrid-scale1 requires --hwx <s23.hwx>\n");
            return 2;
        }
        return run_mode_hybrid_scale1(width, height, warmup, iters, hwx_path, dev_path,
                                      do_profile, allow_cmat, weights_dir, dump_out_path);
    }
    if (strcmp(mode, "hybrid-tile") == 0) {
        if (!hwx_path) {
            fprintf(stderr, "error: --mode hybrid-tile requires --hwx <ane_tile.hwx>\n");
            return 2;
        }
        if (gpu_frac <= 0.0f) {
            fsr4_hybrid_policy_config_t pcfg;
            fsr4_hybrid_policy_default_config(&pcfg);
            uint64_t pixels = (uint64_t)width * (uint64_t)height;
            gpu_frac = (pixels >= 3840ULL * 2160ULL)
                ? pcfg.gpu_fraction_4k
                : ((pixels > 1920ULL * 1080ULL) ? pcfg.gpu_fraction_1440p : pcfg.gpu_fraction_1080p);
        }
        return run_mode_hybrid_tile(width, height, gpu_frac, halo_px, warmup, iters, hwx_path, dev_path,
                                    do_profile, allow_cmat, weights_dir, dump_out_path);
    }

    fprintf(stderr, "error: unknown mode '%s'\n", mode);
    usage(argv[0]);
    return 2;
}
