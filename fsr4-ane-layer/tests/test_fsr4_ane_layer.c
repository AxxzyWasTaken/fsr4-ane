/* SPDX-License-Identifier: MIT */
#define _GNU_SOURCE

#include "ane_h16_runtime.h"
#include "fsr4_ane_protocol.h"
#include "fsr4_dll_extract.h"
#include "layer_internal.h"
#include "vk_postpass_spirv.h"

#include "fsr4_pack_s2d_spv.h"
#include "fsr4_unpack_d2s_spv.h"
#include "fsr4_planar_copy_spv.h"
#include "fsr4_scratch_unpack_spv.h"
#include "fsr4_scratch_pack_spv.h"
#include "gpu_unet_s1_block_scratch_in_cmat_spv.h"
#include "gpu_unet_s1_block_scratch_in_cmat_bda_spv.h"
#include "gpu_unet_s1_block_scratch_out_cmat_spv.h"
#include "gpu_unet_s1_block_scratch_out_cmat_bda_spv.h"
#include "gpu_unet_s1_block_head_bda_gpu_cmat_spv.h"
#include "gpu_unet_s1_block_head_bda_gpu_cmat_bda_spv.h"
#include "gpu_unet_s1_block_head_bda_ane_cmat_spv.h"
#include "gpu_unet_s1_block_head_bda_ane_cmat_bda_spv.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int g_passed = 0;
static int g_failed = 0;

#define CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        g_failed++; \
        return; \
    } \
} while (0)

#define RUN_TEST(fn) do { \
    int _before = g_failed; \
    fn(); \
    if (g_failed == _before) { \
        g_passed++; \
        printf("PASS %s\n", #fn); \
    } \
} while (0)

static void wr32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xffU);
    p[1] = (uint8_t)((v >> 8) & 0xffU);
    p[2] = (uint8_t)((v >> 16) & 0xffU);
    p[3] = (uint8_t)((v >> 24) & 0xffU);
}

static void wr64(uint8_t *p, uint64_t v) {
    wr32(p, (uint32_t)(v & 0xffffffffU));
    wr32(p + 4, (uint32_t)(v >> 32));
}

static uint32_t rd32(const uint8_t *p) {
    return ((uint32_t)p[0]) |
           ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static uint64_t rd64(const uint8_t *p) {
    return ((uint64_t)rd32(p)) | ((uint64_t)rd32(p + 4) << 32);
}

/* -------------------------------------------------------------------------
 * 1. Protocol validation, checksum, and stride/plane geometry math
 * ------------------------------------------------------------------------- */

static void test_sentinel_pure_ane_1080p_1440p(void) {
    Fsr4AneSentinelHeader hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.mode = FSR4_ANE_MODE_PURE_ANE;
    hdr.flags = FSR4_ANE_FLAG_DEDICATED_CMDBUF;
    hdr.width = 1920U;
    hdr.height = 1080U;
    hdr.in_channels = 7U;
    hdr.out_channels = 8U;
    hdr.out_binding_base = 2U;
    fsr4_ane_header_finalize(&hdr);

    Fsr4AneGeometry geom;
    CHECK(fsr4_ane_validate_header(&hdr, &geom));
    CHECK(geom.s2d_factor == 2U);
    CHECK(geom.grid_w == 960U);
    CHECK(geom.grid_h == 540U);
    CHECK(geom.ane_in_channels == 28U);
    CHECK(geom.ane_out_channels == 32U);
    /* 960 * 2 = 1920 bytes, already multiple of 64 */
    CHECK(geom.row_stride_bytes == 1920U);
    CHECK(geom.row_stride_u32 == 480U);
    CHECK(geom.plane_stride_bytes == (uint64_t)540U * 1920U);
    CHECK(geom.in_surface_bytes == (uint64_t)28U * 540U * 1920U);
    CHECK(geom.out_surface_bytes == (uint64_t)32U * 540U * 1920U);

    /* 1440p check: 2560x1440 -> 1280x720 */
    hdr.width = 2560U;
    hdr.height = 1440U;
    fsr4_ane_header_finalize(&hdr);
    CHECK(fsr4_ane_validate_header(&hdr, &geom));
    CHECK(geom.grid_w == 1280U);
    CHECK(geom.grid_h == 720U);
    CHECK(geom.row_stride_bytes == 2560U);
    CHECK(geom.in_surface_bytes == (uint64_t)28U * 720U * 2560U);
    CHECK(geom.out_surface_bytes == (uint64_t)32U * 720U * 2560U);

    /* Non-64B-aligned grid_w check: 482x270 -> grid 241x135 -> 241*2=482 -> alignUp(482,64)=512 */
    hdr.width = 482U;
    hdr.height = 270U;
    fsr4_ane_header_finalize(&hdr);
    CHECK(fsr4_ane_validate_header(&hdr, &geom));
    CHECK(geom.grid_w == 241U);
    CHECK(geom.grid_h == 135U);
    CHECK(geom.row_stride_bytes == 512U);
    CHECK(geom.row_stride_u32 == 128U);
    CHECK(geom.plane_stride_bytes == (uint64_t)135U * 512U);
}

static void test_sentinel_hybrid_modes_and_rejections(void) {
    /* Hybrid Scale-2+3 planar buffer mode */
    Fsr4AneSentinelHeader hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.mode = FSR4_ANE_MODE_HYBRID_SCALE1;
    hdr.flags = FSR4_ANE_FLAG_INPUT_IS_BUFFER | FSR4_ANE_FLAG_OUTPUT_IS_BUFFER;
    hdr.width = 480U;
    hdr.height = 270U;
    hdr.in_channels = 32U;
    hdr.out_channels = 32U;
    hdr.out_binding_base = 1U;
    fsr4_ane_header_finalize(&hdr);

    Fsr4AneGeometry geom;
    CHECK(fsr4_ane_validate_header(&hdr, &geom));
    CHECK(geom.s2d_factor == 1U);
    CHECK(geom.grid_w == 480U);
    CHECK(geom.grid_h == 270U);
    CHECK(geom.ane_in_channels == 32U);
    CHECK(geom.ane_out_channels == 32U);
    CHECK(geom.row_stride_bytes == 960U);
    CHECK(geom.in_surface_bytes == (uint64_t)32U * 270U * 960U);

    /* Missing buffer flags in HYBRID_SCALE1 must be rejected */
    hdr.flags = 0U;
    fsr4_ane_header_finalize(&hdr);
    CHECK(!fsr4_ane_validate_header(&hdr, &geom));

    /* Hybrid tile mode */
    memset(&hdr, 0, sizeof(hdr));
    hdr.mode = FSR4_ANE_MODE_HYBRID_TILE;
    hdr.width = 1920U;
    hdr.height = 1080U;
    hdr.in_channels = 7U;
    hdr.out_channels = 8U;
    hdr.tile_x = 512U;
    hdr.tile_y = 256U;
    hdr.tile_w = 512U;
    hdr.tile_h = 512U;
    fsr4_ane_header_finalize(&hdr);
    CHECK(fsr4_ane_validate_header(&hdr, &geom));
    CHECK(geom.grid_w == 256U);
    CHECK(geom.grid_h == 256U);
    CHECK(geom.row_stride_bytes == 512U);

    /* Tile out of bounds must fail */
    hdr.tile_x = 1600U;
    fsr4_ane_header_finalize(&hdr);
    CHECK(!fsr4_ane_validate_header(&hdr, &geom));

    /* Corrupted checksum must fail */
    hdr.tile_x = 512U;
    fsr4_ane_header_finalize(&hdr);
    hdr.checksum ^= 1U;
    CHECK(!fsr4_ane_validate_header(&hdr, &geom));

    /* Odd full-frame width in S2D mode must fail */
    memset(&hdr, 0, sizeof(hdr));
    hdr.mode = FSR4_ANE_MODE_PURE_ANE;
    hdr.width = 1921U;
    hdr.height = 1080U;
    hdr.in_channels = 7U;
    hdr.out_channels = 8U;
    fsr4_ane_header_finalize(&hdr);
    CHECK(!fsr4_ane_validate_header(&hdr, &geom));

    /* Non-zero reserved field must fail */
    hdr.width = 1920U;
    fsr4_ane_header_finalize(&hdr);
    hdr.reserved0 = 1U;
    hdr.checksum = fsr4_ane_header_checksum(&hdr);
    CHECK(!fsr4_ane_validate_header(&hdr, &geom));

    /* Unknown flags must fail */
    hdr.reserved0 = 0U;
    hdr.reserved1 = 0U;
    hdr.flags = 1U << 20;
    fsr4_ane_header_finalize(&hdr);
    CHECK(!fsr4_ane_validate_header(&hdr, &geom));
}

/* -------------------------------------------------------------------------
 * 2. Synthetic HWX parser & ABI v3 LOAD section builder verification
 * ------------------------------------------------------------------------- */

static void write_segment_cmd(
    uint8_t *buf, size_t off,
    const char *segname, uint64_t vmsize, uint32_t initprot,
    const char *sectname, uint64_t saddr, uint64_t ssize, uint32_t sfileoff)
{
    wr32(buf + off + 0x00, 0x19U); /* LC_SEGMENT_64 */
    wr32(buf + off + 0x04, 72U + 80U);
    memcpy(buf + off + 0x08, segname, strlen(segname));
    wr64(buf + off + 0x20, vmsize);
    wr32(buf + off + 0x3c, initprot);
    wr32(buf + off + 0x40, 1U);

    size_t so = off + 72U;
    memcpy(buf + so + 0x00, sectname, strlen(sectname));
    wr64(buf + so + 0x20, saddr);
    wr64(buf + so + 0x28, ssize);
    wr32(buf + so + 0x30, sfileoff);
}

static void test_hwx_section_builder(void) {
    /*
     * Build a minimal valid H16 HWX in memory:
     *   - __TEXT,__text with 16-byte prologue + 1 task referencing BAR slots 0 (in), 1 (out), 2 (kern)
     *   - __KERN_0,__kern_0 at 0x30000
     *   - __FVMLIB input surface at 0x10000 (64 KiB)
     *   - __FVMLIB output surface at 0x20000 (128 KiB)
     *   - LC_DESCRIPTOR (subtype 4) mapping BAR slots 0, 1, 2 to those VM bases
     */
    uint8_t hwx[4096];
    memset(hwx, 0, sizeof(hwx));

    const size_t seg_size = 72U + 80U; /* 152 */
    const size_t desc_size = 0x50U;    /* holds slots 0..3 */
    const size_t sizeofcmds = 4U * seg_size + desc_size;
    const uint32_t text_off = 1024U;
    const uint32_t task_words = 15U;   /* 9 hdr + 3*(1 reg hdr + 1 reg val) = 15 words = 60B */
    const uint32_t text_size = 16U + 4U * task_words;

    wr32(hwx + 0x00, 0xbeeffaceU);
    wr32(hwx + 0x04, 0x80U);
    wr32(hwx + 0x08, 7U); /* H16 */
    wr32(hwx + 0x0c, 2U);
    wr32(hwx + 0x10, 5U); /* 4 segments + 1 descriptor */
    wr32(hwx + 0x14, (uint32_t)sizeofcmds);
    wr32(hwx + 0x18, 0x200000U);
    wr32(hwx + 0x1c, 0U);

    size_t cur = 32U;
    write_segment_cmd(hwx, cur, "__TEXT", 0x4000ULL, 1U, "__text", 0x40000ULL, text_size, text_off);
    cur += seg_size;
    write_segment_cmd(hwx, cur, "__KERN_0", 0x4000ULL, 1U, "__kern_0", 0x30000ULL, 0x1000ULL, 2048U);
    cur += seg_size;
    write_segment_cmd(hwx, cur, "__FVMLIB", 0x10000ULL, DRM_ANE_H16_SURFACE_DIR_INPUT, "in0", 0x10000ULL, 0x10000ULL, 0U);
    cur += seg_size;
    write_segment_cmd(hwx, cur, "__FVMLIB", 0x20000ULL, DRM_ANE_H16_SURFACE_DIR_OUTPUT, "out0", 0x20000ULL, 0x20000ULL, 0U);
    cur += seg_size;

    /* Program descriptor: cmd=4, cmdsize=0x50, subtype=4, slot 0 @0x10, slot 1 @0x20, slot 2 @0x30 */
    wr32(hwx + cur + 0x00, 4U);
    wr32(hwx + cur + 0x04, (uint32_t)desc_size);
    wr32(hwx + cur + 0x08, 4U);
    wr64(hwx + cur + 0x10, 0x10000ULL);
    wr64(hwx + cur + 0x20, 0x20000ULL);
    wr64(hwx + cur + 0x30, 0x30000ULL);

    /* Task stream at text_off + 16 */
    uint8_t *t = hwx + text_off + 16U;
    wr32(t + 0, task_words << 16);
    wr32(t + 32, 0U); /* w8 & 3 != 3 -> 9 header words */
    /* Record 0: bit 29 set, slot 0, count-1 = 0 -> 1 word payload */
    wr32(t + 36, (1U << 29) | (0U << 23));
    wr32(t + 40, 0U);
    /* Record 1: bit 29 set, slot 1, count-1 = 0 */
    wr32(t + 44, (1U << 29) | (1U << 23));
    wr32(t + 48, 0U);
    /* Record 2: bit 29 set, slot 2, count-1 = 0 */
    wr32(t + 52, (1U << 29) | (2U << 23));
    wr32(t + 56, 0U);

    AneHwxSections sec;
    CHECK(ane_hwx_build_sections(hwx, sizeof(hwx), &sec) == 0);
    CHECK(sec.chip_family == DRM_ANE_CHIP_H16);
    CHECK(sec.task_count == 1U);
    CHECK(sec.surface_count == 2U);
    CHECK(sec.generic_size == 0x208U + 2U * 0x30U);
    CHECK(sec.operation_size == 0x410U);
    CHECK(sec.procedure_size == 0x38U);
    CHECK(sec.text_properties_size == 0x28U);

    /* Verify OPERATION bindings: slot 0 -> in(5), slot 1 -> out(4), slot 2 -> kernel(1007) */
    CHECK(rd32(sec.operation + 0x0c) == 3U);
    CHECK(rd32(sec.operation + 0x10) == 0U && rd32(sec.operation + 0x14) == 5U);
    CHECK(rd32(sec.operation + 0x18) == 1U && rd32(sec.operation + 0x1c) == 4U);
    CHECK(rd32(sec.operation + 0x20) == 2U && rd32(sec.operation + 0x24) == DRM_ANE_H16_RESOURCE_KERNEL);
    CHECK(rd32(sec.text_properties + 0x0c) == 1U);
    CHECK(rd64(sec.text_properties + 0x20) == text_size);

    ane_hwx_sections_free(&sec);

    /* Truncated HWX must fail cleanly */
    CHECK(ane_hwx_build_sections(hwx, 16U, &sec) != 0);
}

/* -------------------------------------------------------------------------
 * 3. .hwx cache lookup priority order
 * ------------------------------------------------------------------------- */

static void touch_file(const char *path) {
    int fd = open(path, O_CREAT | O_WRONLY | O_TRUNC, 0600);
    if (fd >= 0) {
        ssize_t nw = write(fd, "hwx", 3);
        (void)nw;
        close(fd);
    }
}

static void test_hwx_cache_lookup(void) {
    const char *tmpdir = getenv("TMPDIR");
    if (!tmpdir || !tmpdir[0]) {
        tmpdir = "/tmp";
    }
    char tmpl[512];
    snprintf(tmpl, sizeof(tmpl), "%s/fsr4_ane_cache_test_XXXXXX", tmpdir);
    char *dir = mkdtemp(tmpl);
    CHECK(dir != NULL);

    Fsr4AneSentinelHeader hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.mode = FSR4_ANE_MODE_PURE_ANE;
    hdr.width = 1920U;
    hdr.height = 1080U;
    hdr.in_channels = 7U;
    hdr.out_channels = 8U;
    hdr.model_hash_hi = 0xdeadbeefU;
    hdr.model_hash_lo = 0x12345678U;
    fsr4_ane_header_finalize(&hdr);

    Fsr4AneGeometry geom;
    CHECK(fsr4_ane_validate_header(&hdr, &geom));

    char resolved[512];
    /* Empty dir -> ENOENT */
    CHECK(ane_cache_resolve_hwx(dir, DRM_ANE_CHIP_H16, &hdr, &geom, resolved, sizeof(resolved)) == -ENOENT);

    /* Priority 4: fsr4_default_h16_960x540.hwx */
    char p4[512], p3[512], p2[512], p1[512];
    snprintf(p4, sizeof(p4), "%s/fsr4_default_h16_960x540.hwx", dir);
    touch_file(p4);
    CHECK(ane_cache_resolve_hwx(dir, DRM_ANE_CHIP_H16, &hdr, &geom, resolved, sizeof(resolved)) == 0);
    CHECK(strcmp(resolved, p4) == 0);

    /* Priority 3: fsr4_default_h16_pure_960x540.hwx overrides p4 */
    snprintf(p3, sizeof(p3), "%s/fsr4_default_h16_pure_960x540.hwx", dir);
    touch_file(p3);
    CHECK(ane_cache_resolve_hwx(dir, DRM_ANE_CHIP_H16, &hdr, &geom, resolved, sizeof(resolved)) == 0);
    CHECK(strcmp(resolved, p3) == 0);

    /* Priority 2: fsr4_<hash>_h16_960x540.hwx overrides p3 */
    snprintf(p2, sizeof(p2), "%s/fsr4_deadbeef12345678_h16_960x540.hwx", dir);
    touch_file(p2);
    CHECK(ane_cache_resolve_hwx(dir, DRM_ANE_CHIP_H16, &hdr, &geom, resolved, sizeof(resolved)) == 0);
    CHECK(strcmp(resolved, p2) == 0);

    /* Priority 1: exact hash + mode + channels overrides p2 */
    snprintf(p1, sizeof(p1), "%s/fsr4_deadbeef12345678_h16_pure_960x540_c28to32.hwx", dir);
    touch_file(p1);
    CHECK(ane_cache_resolve_hwx(dir, DRM_ANE_CHIP_H16, &hdr, &geom, resolved, sizeof(resolved)) == 0);
    CHECK(strcmp(resolved, p1) == 0);

    unlink(p1);
    unlink(p2);
    unlink(p3);
    unlink(p4);
    rmdir(dir);
}

/* -------------------------------------------------------------------------
 * 4. Quarantine state machine (timeout, recoverable errors, sticky quarantine)
 * ------------------------------------------------------------------------- */

typedef struct MockFenceCtx {
    int  next_wait_rc;
    bool next_signaled;
    int  closed_count;
} MockFenceCtx;

static int mock_wait(int fd, int timeout_ms, void *user) {
    (void)fd;
    (void)timeout_ms;
    MockFenceCtx *ctx = (MockFenceCtx *)user;
    return ctx->next_wait_rc;
}

static bool mock_is_signaled(int fd, void *user) {
    (void)fd;
    MockFenceCtx *ctx = (MockFenceCtx *)user;
    return ctx->next_signaled;
}

static void mock_close(int fd, void *user) {
    (void)fd;
    MockFenceCtx *ctx = (MockFenceCtx *)user;
    ctx->closed_count++;
}

static void test_quarantine_state_machine(void) {
    MockFenceCtx ctx = { .next_wait_rc = 0, .next_signaled = true, .closed_count = 0 };
    AneFenceOps ops = {
        .wait_and_check = mock_wait,
        .is_signaled = mock_is_signaled,
        .close_fd = mock_close,
        .user = &ctx,
    };

    AneQuarantineTracker tr;
    ane_tracker_init(&tr, 2U, 2000, &ops);
    CHECK(!ane_tracker_is_quarantined(&tr));
    CHECK(ane_tracker_state(&tr) == ANE_HEALTH_OK);

    /* Push 3 healthy fences with max_in_flight=2 -> drains 1 cleanly */
    CHECK(ane_tracker_push_fence(&tr, 100) == 0);
    CHECK(ane_tracker_push_fence(&tr, 101) == 0);
    CHECK(ctx.closed_count == 0);
    CHECK(ane_tracker_push_fence(&tr, 102) == 0);
    CHECK(ctx.closed_count == 1);
    CHECK(!ane_tracker_is_quarantined(&tr));

    /* M2 strict quarantine: single -EIO immediately and permanently quarantines */
    AneQuarantineTracker tr_eio;
    ane_tracker_init(&tr_eio, 2U, 2000, &ops);
    CHECK(ane_tracker_push_fence(&tr_eio, 200) == 0);
    ctx.next_wait_rc = -EIO;
    ctx.next_signaled = true;
    CHECK(ane_tracker_drain_oldest(&tr_eio) == -EIO);
    CHECK(ane_tracker_is_quarantined(&tr_eio));
    CHECK(ane_tracker_state(&tr_eio) == ANE_HEALTH_QUARANTINED);

    /* Healthy completion on original tracker stays OK */
    ctx.next_wait_rc = 0;
    ctx.next_signaled = true;
    CHECK(ane_tracker_drain_oldest(&tr) == 0);
    CHECK(ane_tracker_drain_oldest(&tr) == 0);
    CHECK(ane_tracker_state(&tr) == ANE_HEALTH_OK);

    /* Unsignaled timeout (-ETIMEDOUT) immediately and permanently quarantines */
    CHECK(ane_tracker_push_fence(&tr, 103) == 0);
    ctx.next_wait_rc = -ETIMEDOUT;
    ctx.next_signaled = false;
    CHECK(ane_tracker_drain_all(&tr) == -ETIMEDOUT);
    CHECK(ane_tracker_is_quarantined(&tr));
    CHECK(ane_tracker_state(&tr) == ANE_HEALTH_QUARANTINED);

    /* Subsequent pushes while quarantined are rejected and closed immediately (zero leak) */
    int closed_before = ctx.closed_count;
    CHECK(ane_tracker_push_fence(&tr, 104) == -ECANCELED);
    CHECK(ctx.closed_count == closed_before + 1);
    CHECK(ane_tracker_is_quarantined(&tr));
}

/* -------------------------------------------------------------------------
 * 5. Embedded SPIR-V & Vulkan loader negotiation entry-point checks
 * ------------------------------------------------------------------------- */

static void test_spirv_and_loader_negotiation(void) {
    /* Verify all 3 embedded SPIR-V modules have valid Khronos magic 0x07230203 */
    CHECK(fsr4_pack_s2d_spv_size >= 20U && (fsr4_pack_s2d_spv_size % 4U) == 0U);
    CHECK(fsr4_pack_s2d_spv_words[0] == 0x07230203U);
    CHECK(fsr4_unpack_d2s_spv_size >= 20U && (fsr4_unpack_d2s_spv_size % 4U) == 0U);
    CHECK(fsr4_unpack_d2s_spv_words[0] == 0x07230203U);
    CHECK(fsr4_planar_copy_spv_size >= 20U && (fsr4_planar_copy_spv_size % 4U) == 0U);
    CHECK(fsr4_planar_copy_spv_words[0] == 0x07230203U);

    /* Verify Vulkan loader layer interface negotiation v2 */
    VkNegotiateLayerInterface nli;
    memset(&nli, 0, sizeof(nli));
    nli.sType = LAYER_NEGOTIATE_INTERFACE_STRUCT;
    nli.loaderLayerInterfaceVersion = 2U;
    CHECK(vkNegotiateLoaderLayerInterfaceVersion(&nli) == VK_SUCCESS);
    CHECK(nli.loaderLayerInterfaceVersion == 2U);
    CHECK(nli.pfnGetInstanceProcAddr == vkGetInstanceProcAddr);
    CHECK(nli.pfnGetDeviceProcAddr == vkGetDeviceProcAddr);
    CHECK(nli.pfnGetPhysicalDeviceProcAddr != NULL);

    /* Verify layer property enumeration */
    uint32_t count = 0;
    CHECK(vkEnumerateInstanceLayerProperties(&count, NULL) == VK_SUCCESS);
    CHECK(count == 1U);
    VkLayerProperties props;
    CHECK(vkEnumerateInstanceLayerProperties(&count, &props) == VK_SUCCESS);
    CHECK(strcmp(props.layerName, LAYER_NAME) == 0);
    CHECK(props.specVersion == VK_MAKE_API_VERSION(0, 1, 4, 0));

    /* Verify key intercepted proc addresses resolve non-NULL */
    CHECK(vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkCreateInstance") != NULL);
    CHECK(vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkCreateDevice") != NULL);
    CHECK(vkGetDeviceProcAddr(VK_NULL_HANDLE, "vkCmdPushConstants") != NULL);
    CHECK(vkGetDeviceProcAddr(VK_NULL_HANDLE, "vkCmdDispatch") != NULL);
    CHECK(vkGetDeviceProcAddr(VK_NULL_HANDLE, "vkQueueSubmit") != NULL);
    CHECK(vkGetDeviceProcAddr(VK_NULL_HANDLE, "vkQueueSubmit2") != NULL);
    CHECK(vkGetDeviceProcAddr(VK_NULL_HANDLE, "vkQueueSubmit2KHR") != NULL);
    CHECK(vkGetDeviceProcAddr(VK_NULL_HANDLE, "vkUpdateDescriptorSets") != NULL);
    CHECK(vkGetDeviceProcAddr(VK_NULL_HANDLE, "vkCmdBindDescriptorSets") != NULL);
    CHECK(vkGetDeviceProcAddr(VK_NULL_HANDLE, "vkCmdPushDescriptorSetKHR") != NULL);
}

/* -------------------------------------------------------------------------
 * 6. Mock Vulkan instance/device extension auto-enable & sentinel passthrough
 * ------------------------------------------------------------------------- */

typedef struct MockDispatchObj {
    void *loader_magic;
} MockDispatchObj;

static MockDispatchObj g_mock_inst_obj;
static MockDispatchObj g_mock_pd_obj;
static MockDispatchObj g_mock_dev_obj;
static MockDispatchObj g_mock_queue_obj;
static MockDispatchObj g_mock_cmd_obj;

static uint32_t g_mock_enabled_ext_count = 0;
static char g_mock_enabled_exts[8][VK_MAX_EXTENSION_NAME_SIZE];
static uint32_t g_mock_dispatch_calls = 0;
static uint32_t g_mock_submit_calls = 0;

static VKAPI_ATTR VkResult VKAPI_CALL mock_CreateInstance(
    const VkInstanceCreateInfo *ci, const VkAllocationCallbacks *alloc, VkInstance *inst)
{
    (void)ci; (void)alloc;
    g_mock_inst_obj.loader_magic = &g_mock_inst_obj;
    *inst = (VkInstance)&g_mock_inst_obj;
    return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL mock_DestroyInstance(
    VkInstance inst, const VkAllocationCallbacks *alloc)
{
    (void)inst; (void)alloc;
}

static VKAPI_ATTR VkResult VKAPI_CALL mock_EnumeratePhysicalDevices(
    VkInstance inst, uint32_t *count, VkPhysicalDevice *pds)
{
    (void)inst;
    if (!pds) { *count = 1U; return VK_SUCCESS; }
    g_mock_pd_obj.loader_magic = &g_mock_inst_obj;
    pds[0] = (VkPhysicalDevice)&g_mock_pd_obj;
    *count = 1U;
    return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL mock_EnumerateDeviceExtensionProperties(
    VkPhysicalDevice pd, const char *layer, uint32_t *count, VkExtensionProperties *props)
{
    (void)pd; (void)layer;
    static const char *const exts[4] = {
        VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME,
        VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME,
        VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME,
        VK_EXT_QUEUE_FAMILY_FOREIGN_EXTENSION_NAME,
    };
    if (!props) { *count = 4U; return VK_SUCCESS; }
    uint32_t n = (*count < 4U) ? *count : 4U;
    for (uint32_t i = 0; i < n; ++i) {
        memset(&props[i], 0, sizeof(props[i]));
        snprintf(props[i].extensionName, sizeof(props[i].extensionName), "%s", exts[i]);
        props[i].specVersion = 1U;
    }
    *count = n;
    return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL mock_GetPhysicalDeviceMemoryProperties(
    VkPhysicalDevice pd, VkPhysicalDeviceMemoryProperties *props)
{
    (void)pd;
    memset(props, 0, sizeof(*props));
    props->memoryTypeCount = 1U;
    props->memoryTypes[0].propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
}

static VKAPI_ATTR VkResult VKAPI_CALL mock_CreateDevice(
    VkPhysicalDevice pd, const VkDeviceCreateInfo *ci,
    const VkAllocationCallbacks *alloc, VkDevice *dev)
{
    (void)pd; (void)alloc;
    g_mock_enabled_ext_count = ci->enabledExtensionCount;
    for (uint32_t i = 0; i < ci->enabledExtensionCount && i < 8U; ++i) {
        snprintf(g_mock_enabled_exts[i], sizeof(g_mock_enabled_exts[i]),
                 "%s", ci->ppEnabledExtensionNames[i]);
    }
    g_mock_dev_obj.loader_magic = &g_mock_dev_obj;
    *dev = (VkDevice)&g_mock_dev_obj;
    return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL mock_DestroyDevice(
    VkDevice dev, const VkAllocationCallbacks *alloc)
{
    (void)dev; (void)alloc;
}

static VKAPI_ATTR void VKAPI_CALL mock_GetDeviceQueue(
    VkDevice dev, uint32_t qf, uint32_t qi, VkQueue *q)
{
    (void)dev; (void)qf; (void)qi;
    g_mock_queue_obj.loader_magic = &g_mock_dev_obj;
    *q = (VkQueue)&g_mock_queue_obj;
}

static VKAPI_ATTR VkResult VKAPI_CALL mock_CreateCommandPool(
    VkDevice dev, const VkCommandPoolCreateInfo *ci,
    const VkAllocationCallbacks *alloc, VkCommandPool *pool)
{
    (void)dev; (void)ci; (void)alloc;
    *pool = (VkCommandPool)(uintptr_t)0x1111ULL;
    return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL mock_DestroyCommandPool(
    VkDevice dev, VkCommandPool pool, const VkAllocationCallbacks *alloc)
{
    (void)dev; (void)pool; (void)alloc;
}

static VKAPI_ATTR VkResult VKAPI_CALL mock_AllocateCommandBuffers(
    VkDevice dev, const VkCommandBufferAllocateInfo *ai, VkCommandBuffer *cbs)
{
    (void)dev; (void)ai;
    g_mock_cmd_obj.loader_magic = &g_mock_dev_obj;
    cbs[0] = (VkCommandBuffer)&g_mock_cmd_obj;
    return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL mock_FreeCommandBuffers(
    VkDevice dev, VkCommandPool pool, uint32_t cnt, const VkCommandBuffer *cbs)
{
    (void)dev; (void)pool; (void)cnt; (void)cbs;
}

static VKAPI_ATTR VkResult VKAPI_CALL mock_BeginCommandBuffer(
    VkCommandBuffer cmd, const VkCommandBufferBeginInfo *bi)
{
    (void)cmd; (void)bi; return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL mock_CmdPushConstants(
    VkCommandBuffer cmd, VkPipelineLayout pl, VkShaderStageFlags sf,
    uint32_t off, uint32_t sz, const void *vals)
{
    (void)cmd; (void)pl; (void)sf; (void)off; (void)sz; (void)vals;
}

static VKAPI_ATTR void VKAPI_CALL mock_CmdDispatch(
    VkCommandBuffer cmd, uint32_t x, uint32_t y, uint32_t z)
{
    (void)cmd; (void)x; (void)y; (void)z;
    g_mock_dispatch_calls++;
}

static VKAPI_ATTR VkResult VKAPI_CALL mock_QueueSubmit(
    VkQueue q, uint32_t cnt, const VkSubmitInfo *si, VkFence f)
{
    (void)q; (void)cnt; (void)si; (void)f;
    g_mock_submit_calls++;
    return VK_SUCCESS;
}

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL mock_gipa(VkInstance inst, const char *name) {
    (void)inst;
    if (strcmp(name, "vkCreateInstance") == 0) return (PFN_vkVoidFunction)mock_CreateInstance;
    if (strcmp(name, "vkDestroyInstance") == 0) return (PFN_vkVoidFunction)mock_DestroyInstance;
    if (strcmp(name, "vkEnumeratePhysicalDevices") == 0) return (PFN_vkVoidFunction)mock_EnumeratePhysicalDevices;
    if (strcmp(name, "vkEnumerateDeviceExtensionProperties") == 0) return (PFN_vkVoidFunction)mock_EnumerateDeviceExtensionProperties;
    if (strcmp(name, "vkGetPhysicalDeviceMemoryProperties") == 0) return (PFN_vkVoidFunction)mock_GetPhysicalDeviceMemoryProperties;
    if (strcmp(name, "vkCreateDevice") == 0) return (PFN_vkVoidFunction)mock_CreateDevice;
    return NULL;
}

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL mock_gdpa(VkDevice dev, const char *name) {
    (void)dev;
    if (strcmp(name, "vkDestroyDevice") == 0) return (PFN_vkVoidFunction)mock_DestroyDevice;
    if (strcmp(name, "vkGetDeviceQueue") == 0) return (PFN_vkVoidFunction)mock_GetDeviceQueue;
    if (strcmp(name, "vkCreateCommandPool") == 0) return (PFN_vkVoidFunction)mock_CreateCommandPool;
    if (strcmp(name, "vkDestroyCommandPool") == 0) return (PFN_vkVoidFunction)mock_DestroyCommandPool;
    if (strcmp(name, "vkAllocateCommandBuffers") == 0) return (PFN_vkVoidFunction)mock_AllocateCommandBuffers;
    if (strcmp(name, "vkFreeCommandBuffers") == 0) return (PFN_vkVoidFunction)mock_FreeCommandBuffers;
    if (strcmp(name, "vkBeginCommandBuffer") == 0) return (PFN_vkVoidFunction)mock_BeginCommandBuffer;
    if (strcmp(name, "vkCmdPushConstants") == 0) return (PFN_vkVoidFunction)mock_CmdPushConstants;
    if (strcmp(name, "vkCmdDispatch") == 0) return (PFN_vkVoidFunction)mock_CmdDispatch;
    if (strcmp(name, "vkQueueSubmit") == 0) return (PFN_vkVoidFunction)mock_QueueSubmit;
    return NULL;
}

static void test_mock_device_ext_autoenable_and_passthrough(void) {
    g_mock_enabled_ext_count = 0;
    g_mock_dispatch_calls = 0;
    g_mock_submit_calls = 0;

    VkLayerInstanceLink inst_link;
    memset(&inst_link, 0, sizeof(inst_link));
    inst_link.pfnNextGetInstanceProcAddr = mock_gipa;

    VkLayerInstanceCreateInfo layer_ici;
    memset(&layer_ici, 0, sizeof(layer_ici));
    layer_ici.sType = VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO;
    layer_ici.function = VK_LAYER_LINK_INFO;
    layer_ici.u.pLayerInfo = &inst_link;

    VkInstanceCreateInfo ici;
    memset(&ici, 0, sizeof(ici));
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pNext = &layer_ici;

    PFN_vkCreateInstance pfn_ci = (PFN_vkCreateInstance)vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkCreateInstance");
    PFN_vkDestroyInstance pfn_di = (PFN_vkDestroyInstance)vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkDestroyInstance");
    PFN_vkEnumeratePhysicalDevices pfn_epd = (PFN_vkEnumeratePhysicalDevices)vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkEnumeratePhysicalDevices");
    PFN_vkCreateDevice pfn_cd = (PFN_vkCreateDevice)vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkCreateDevice");

    VkInstance inst = VK_NULL_HANDLE;
    CHECK(pfn_ci(&ici, NULL, &inst) == VK_SUCCESS);

    uint32_t pd_cnt = 1U;
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    CHECK(pfn_epd(inst, &pd_cnt, &pd) == VK_SUCCESS);
    CHECK(pd_cnt == 1U);

    VkLayerDeviceLink dev_link;
    memset(&dev_link, 0, sizeof(dev_link));
    dev_link.pfnNextGetInstanceProcAddr = mock_gipa;
    dev_link.pfnNextGetDeviceProcAddr = mock_gdpa;

    VkLayerDeviceCreateInfo layer_dci;
    memset(&layer_dci, 0, sizeof(layer_dci));
    layer_dci.sType = VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO;
    layer_dci.function = VK_LAYER_LINK_INFO;
    layer_dci.u.pLayerInfo = &dev_link;

    const char *app_exts[1] = { "VK_KHR_swapchain" };
    VkDeviceCreateInfo dci;
    memset(&dci, 0, sizeof(dci));
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.pNext = &layer_dci;
    dci.enabledExtensionCount = 1U;
    dci.ppEnabledExtensionNames = app_exts;

    VkDevice dev = VK_NULL_HANDLE;
    CHECK(pfn_cd(pd, &dci, NULL, &dev) == VK_SUCCESS);

    /* Layer must have preserved VK_KHR_swapchain AND auto-enabled all 4 required ANE interop extensions */
    CHECK(g_mock_enabled_ext_count == 5U);
    bool found_swapchain = false, found_mem_fd = false, found_dmabuf = false,
         found_sem_fd = false, found_foreign = false;
    for (uint32_t i = 0; i < g_mock_enabled_ext_count; ++i) {
        if (strcmp(g_mock_enabled_exts[i], "VK_KHR_swapchain") == 0) found_swapchain = true;
        if (strcmp(g_mock_enabled_exts[i], VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME) == 0) found_mem_fd = true;
        if (strcmp(g_mock_enabled_exts[i], VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME) == 0) found_dmabuf = true;
        if (strcmp(g_mock_enabled_exts[i], VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME) == 0) found_sem_fd = true;
        if (strcmp(g_mock_enabled_exts[i], VK_EXT_QUEUE_FAMILY_FOREIGN_EXTENSION_NAME) == 0) found_foreign = true;
    }
    CHECK(found_swapchain && found_mem_fd && found_dmabuf && found_sem_fd && found_foreign);

    /* Allocate command buffer, push valid sentinel header, dispatch -> passthrough cleanly on host (no /dev/accel/accel0) */
    PFN_vkGetDeviceQueue pfn_gdq = (PFN_vkGetDeviceQueue)vkGetDeviceProcAddr(dev, "vkGetDeviceQueue");
    PFN_vkCreateCommandPool pfn_ccp = (PFN_vkCreateCommandPool)vkGetDeviceProcAddr(dev, "vkCreateCommandPool");
    PFN_vkDestroyCommandPool pfn_dcp = (PFN_vkDestroyCommandPool)vkGetDeviceProcAddr(dev, "vkDestroyCommandPool");
    PFN_vkAllocateCommandBuffers pfn_acb = (PFN_vkAllocateCommandBuffers)vkGetDeviceProcAddr(dev, "vkAllocateCommandBuffers");
    PFN_vkBeginCommandBuffer pfn_bcb = (PFN_vkBeginCommandBuffer)vkGetDeviceProcAddr(dev, "vkBeginCommandBuffer");
    PFN_vkCmdPushConstants pfn_pc = (PFN_vkCmdPushConstants)vkGetDeviceProcAddr(dev, "vkCmdPushConstants");
    PFN_vkCmdDispatch pfn_disp = (PFN_vkCmdDispatch)vkGetDeviceProcAddr(dev, "vkCmdDispatch");
    PFN_vkQueueSubmit pfn_sub = (PFN_vkQueueSubmit)vkGetDeviceProcAddr(dev, "vkQueueSubmit");
    PFN_vkDestroyDevice pfn_dd = (PFN_vkDestroyDevice)vkGetDeviceProcAddr(dev, "vkDestroyDevice");

    VkQueue q = VK_NULL_HANDLE;
    pfn_gdq(dev, 0U, 0U, &q);

    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandPoolCreateInfo cpci;
    memset(&cpci, 0, sizeof(cpci));
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    CHECK(pfn_ccp(dev, &cpci, NULL, &pool) == VK_SUCCESS);

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo cbai;
    memset(&cbai, 0, sizeof(cbai));
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = pool;
    cbai.commandBufferCount = 1U;
    CHECK(pfn_acb(dev, &cbai, &cmd) == VK_SUCCESS);

    VkCommandBufferBeginInfo bi;
    memset(&bi, 0, sizeof(bi));
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    CHECK(pfn_bcb(cmd, &bi) == VK_SUCCESS);

    Fsr4AneSentinelHeader hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.mode = FSR4_ANE_MODE_PURE_ANE;
    hdr.flags = FSR4_ANE_FLAG_DEDICATED_CMDBUF;
    hdr.width = 1920U;
    hdr.height = 1080U;
    hdr.in_channels = 7U;
    hdr.out_channels = 8U;
    fsr4_ane_header_finalize(&hdr);

    pfn_pc(cmd, VK_NULL_HANDLE, VK_SHADER_STAGE_COMPUTE_BIT, 0U, sizeof(hdr), &hdr);
    pfn_disp(cmd, 1U, 1U, 1U);
    CHECK(g_mock_dispatch_calls == 1U); /* Passthrough forwarded cleanly */

    VkSubmitInfo si;
    memset(&si, 0, sizeof(si));
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1U;
    si.pCommandBuffers = &cmd;
    CHECK(pfn_sub(q, 1U, &si, VK_NULL_HANDLE) == VK_SUCCESS);
    CHECK(g_mock_submit_calls == 1U);

    pfn_dcp(dev, pool, NULL);
    pfn_dd(dev, NULL);
    pfn_di(inst, NULL);
}

/* -------------------------------------------------------------------------
 * 7. M5: HWX tensor descriptor stride parsing (non-default row & plane strides)
 * ------------------------------------------------------------------------- */

static void write_tensor_desc(
    uint8_t *buf, size_t off, uint32_t direction,
    uint32_t channels, uint32_t height, uint32_t width,
    uint64_t row_stride, uint64_t plane_stride, const char *short_name)
{
    uint32_t cmdsize = 0xd60U;
    wr32(buf + off + 0x00, 4U);       /* HWX_LC_DESCRIPTOR */
    wr32(buf + off + 0x04, cmdsize);
    wr32(buf + off + 0x08, 3U);       /* subtype 3 = tensor descriptor */
    wr32(buf + off + 0x0c, 0x34aU);
    wr32(buf + off + 0x10, 3U);
    wr32(buf + off + 0x14, direction);
    wr32(buf + off + 0x18, 0xd38U);
    wr32(buf + off + 0x20, 0xd3dU);
    wr32(buf + off + 0x24, 5U);       /* fp16 format */
    wr32(buf + off + 0x28, 1U);       /* N = 1 */
    wr32(buf + off + 0x2c, channels);
    wr32(buf + off + 0x30, height);
    wr32(buf + off + 0x34, width);
    wr32(buf + off + 0x38, 1U);
    uint64_t batch_stride = (uint64_t)channels * plane_stride;
    wr64(buf + off + 0x50, batch_stride);
    wr64(buf + off + 0x58, plane_stride);
    wr64(buf + off + 0x60, row_stride);
    wr32(buf + off + 0x68, 2U);       /* fp16 element size = 2 bytes */
    wr32(buf + off + 0x78, 1U);
    wr32(buf + off + 0x7c, 0xd44U);   /* shortoff */
    memcpy(buf + off + 0xd38U, "main", 5);
    memcpy(buf + off + 0xd3dU, "tensor", 7);
    memcpy(buf + off + 0xd44U, short_name, strlen(short_name) + 1);
}

static void write_buf_ref(uint8_t *buf, size_t off, uint64_t vm, const char *name) {
    wr32(buf + off + 0x00, 0x40U);    /* HWX_LC_BUF_REF */
    wr32(buf + off + 0x04, 32U);
    wr64(buf + off + 0x08, 0x18ULL);
    wr64(buf + off + 0x10, vm);
    memcpy(buf + off + 0x18, name, strlen(name));
}

static void test_hwx_tensor_descriptor_strides_m5(void) {
    const size_t total = 16384U;
    uint8_t *hwx = (uint8_t *)calloc(1, total);
    CHECK(hwx != NULL);

    const size_t seg_size = 72U + 80U;
    const size_t desc_size = 0x50U;
    const size_t tdesc_size = 0xd60U;
    const size_t ref_size = 32U;
    const size_t sizeofcmds = 3U * seg_size + desc_size + 2U * tdesc_size + 2U * ref_size;
    const uint32_t text_off = 12288U;
    const uint32_t task_words = 13U;
    const uint32_t text_size = 16U + 4U * task_words;

    wr32(hwx + 0x00, 0xbeeffaceU);
    wr32(hwx + 0x04, 0x80U);
    wr32(hwx + 0x08, 7U); /* H16 */
    wr32(hwx + 0x0c, 2U);
    wr32(hwx + 0x10, 8U); /* 3 segs + 1 prog desc + 2 tensor descs + 2 buf refs */
    wr32(hwx + 0x14, (uint32_t)sizeofcmds);
    wr32(hwx + 0x18, 0x200000U);

    size_t cur = 32U;
    write_segment_cmd(hwx, cur, "__TEXT", 0x4000ULL, 1U, "__text", 0x40000ULL, text_size, text_off);
    cur += seg_size;
    write_segment_cmd(hwx, cur, "__FVMLIB", 0x8000000ULL, DRM_ANE_H16_SURFACE_DIR_INPUT, "in0", 0x10000ULL, 0x8000000ULL, 0U);
    cur += seg_size;
    write_segment_cmd(hwx, cur, "__FVMLIB", 0x8000000ULL, DRM_ANE_H16_SURFACE_DIR_OUTPUT, "out0", 0x20000ULL, 0x8000000ULL, 0U);
    cur += seg_size;

    /* Non-default padded strides: row=2048 (instead of 1920), plane=540*2048+4096 */
    write_tensor_desc(hwx, cur, DRM_ANE_H16_SURFACE_DIR_INPUT, 28U, 540U, 960U,
                      2048ULL, 540ULL * 2048ULL + 4096ULL, "in0");
    cur += tdesc_size;
    write_tensor_desc(hwx, cur, DRM_ANE_H16_SURFACE_DIR_OUTPUT, 32U, 540U, 960U,
                      2112ULL, 540ULL * 2112ULL + 8192ULL, "out0");
    cur += tdesc_size;

    write_buf_ref(hwx, cur, 0x10000ULL, "in0");
    cur += ref_size;
    write_buf_ref(hwx, cur, 0x20000ULL, "out0");
    cur += ref_size;

    wr32(hwx + cur + 0x00, 4U);
    wr32(hwx + cur + 0x04, (uint32_t)desc_size);
    wr32(hwx + cur + 0x08, 4U);
    wr64(hwx + cur + 0x10, 0x10000ULL);
    wr64(hwx + cur + 0x20, 0x20000ULL);

    uint8_t *t = hwx + text_off + 16U;
    wr32(t + 0, task_words << 16);
    wr32(t + 32, 0U);
    wr32(t + 36, (1U << 29) | (0U << 23));
    wr32(t + 40, 0U);
    wr32(t + 44, (1U << 29) | (1U << 23));
    wr32(t + 48, 0U);

    AneHwxSections sec;
    CHECK(ane_hwx_build_sections(hwx, total, &sec) == 0);
    CHECK(sec.surface_count == 2U);
    CHECK(sec.surface_layouts[0].valid);
    CHECK(sec.surface_layouts[0].row_stride_bytes == 2048ULL);
    CHECK(sec.surface_layouts[0].plane_stride_bytes == 540ULL * 2048ULL + 4096ULL);
    CHECK(sec.surface_layouts[1].valid);
    CHECK(sec.surface_layouts[1].row_stride_bytes == 2112ULL);
    CHECK(sec.surface_layouts[1].plane_stride_bytes == 540ULL * 2112ULL + 8192ULL);

    ane_hwx_sections_free(&sec);
    free(hwx);
}

/* -------------------------------------------------------------------------
 * 8. Full rich mock Vulkan harness for C2, M6, H2, H3/M1, M2, M3/v3.3, M4, M5
 * ------------------------------------------------------------------------- */

typedef struct RichMockState {
    MockDispatchObj inst_obj;
    MockDispatchObj pd_obj;
    MockDispatchObj dev_obj;
    MockDispatchObj queue_obj;
    MockDispatchObj cmd_objs[32];
    uint32_t        next_cmd_idx;

    /* Recorded calls */
    uint32_t        device_wait_idle_calls;
    uint32_t        destroy_buffer_calls;
    uint32_t        free_memory_calls;
    uint32_t        get_sem_fd_calls;
    uint32_t        import_sem_fd_calls;
    uint32_t        dispatch_calls;
    uint32_t        submit_v1_calls;
    uint32_t        submit_v2_calls;
    uint32_t        empty_submit_v1_calls;
    uint32_t        empty_submit_v2_calls;
    uint32_t        last_v1_cmd_counts[8];
    VkCommandBuffer last_v1_cmds[8][4];
    uint32_t        last_v1_wait_sem_counts[8];
    VkSemaphore     last_v1_wait_sems[8];
    uint32_t        last_v1_sig_sem_counts[8];
    VkSemaphore     last_v1_sig_sems[8];
    VkFence         last_v1_fences[8];
    const void     *last_v1_pnext[8];
    uint64_t        last_v1_tl_wait_val[8];
    uint64_t        last_v1_tl_sig_val[8];

    uint32_t        last_v2_cmd_counts[8];
    VkCommandBuffer last_v2_cmds[8][4];
    uint64_t        last_v2_tl_wait_val[8];
    uint64_t        last_v2_tl_sig_val[8];
    const void     *last_v2_pnext[8];
    VkFence         last_v2_fences[8];

    /* Descriptor / barrier / push-constant verification (H2 / M4 / M5) */
    VkDescriptorType last_pack_img0_type;
    VkImageLayout    last_pack_img0_layout;
    VkImageView      last_pack_img0_view;
    VkImageView      last_unpack_img0_view;
    VkDescriptorSet  pack_sets_used[8];
    uint32_t         pack_set_use_count;
    bool             saw_all_commands_post_unpack_barrier;
    uint32_t         last_pack_row_stride_u32;
    uint32_t         last_pack_plane_stride_u32;
    uint32_t         last_unpack_row_stride_u32;
    uint32_t         last_unpack_plane_stride_u32;

    /* Image / ImageView / FillBuffer / PushConstants2 / PushDataEXT tracking */
    uint32_t         create_image_view_calls;
    uint32_t         destroy_image_view_calls;
    VkFormat         last_created_view_format;
    VkFormat         created_view_formats[16];
    uint32_t         destroy_image_calls;
    uint32_t         push_constants2_calls;
    uint32_t         push_data_ext_calls;
    uint32_t         fill_buffer_calls;
    VkBuffer         last_fill_buffer;
    VkDeviceSize     last_fill_offset;
    uint32_t         last_fill_value;
    uint32_t         last_fill_words[4];
    uint32_t         update_buffer_calls;
    VkBuffer         last_update_buffer;
    VkDeviceSize     last_update_offset;
    VkDeviceSize     last_update_size;
    uint32_t         last_update_words[4];
    uint32_t         wait_semaphores_calls;
    VkSemaphore      last_wait_sem;
    uint64_t         last_wait_sem_val;
    uint32_t         pre_barrier_calls;
    VkCommandBuffer  pre_barrier_cmds[16];
    uint32_t         timeline_wait_syncobjs[8];
    uint32_t         timeline_sig_syncobjs[8];
    uint32_t         scratch_unpack_ane_count;
    uint32_t         scratch_unpack_ane_pcs[8][16];
    uint32_t         scratch_pack_ane_count;
    uint32_t         scratch_pack_ane_pcs[8][22];

    /* Mid-cmdbuf split & state-replay tracking */
    uint32_t         end_cmd_buf_calls;
    VkCommandBuffer  end_cmd_bufs[16];
    uint32_t         dispatch_record_count;
    VkCommandBuffer  dispatch_cmds[16];
    uint32_t         dispatch_gx[16];
    uint32_t         bind_pipe_on_cmd_count;
    VkCommandBuffer  bind_pipe_cmds[16];
    VkPipeline       bind_pipe_handles[16];
    uint32_t         bind_ds_on_cmd_count;
    VkCommandBuffer  bind_ds_cmds[16];
    uint32_t         bind_desc_buf_calls;
    VkCommandBuffer  last_bind_desc_buf_cmd;
    uint32_t         set_desc_buf_off_calls;
    VkCommandBuffer  last_set_desc_buf_off_cmd;
    uint32_t         set_viewport_calls;
    VkCommandBuffer  last_set_viewport_cmd;
    uint32_t         set_scissor_calls;
    VkCommandBuffer  last_set_scissor_cmd;
    uint32_t         bind_vb_calls;
    VkCommandBuffer  last_bind_vb_cmd;
    uint32_t         bind_ib_calls;
    VkCommandBuffer  last_bind_ib_cmd;
    uint32_t         begin_label_calls;
    VkCommandBuffer  begin_label_cmds[16];
    uint32_t         end_label_calls;
    VkCommandBuffer  end_label_cmds[16];

    /* High-1 / High-2 / Medium-1 / Medium-2 observations */
    uint32_t                  begin_cmd_buf_calls;
    VkCommandBuffer           begin_cmd_bufs[16];
    VkCommandBufferUsageFlags begin_cmd_flags[16];

    uint32_t         set_cull_mode_calls;
    VkCommandBuffer  last_set_cull_mode_cmd;
    VkCullModeFlags  last_cull_mode;
    uint32_t         set_front_face_calls;
    VkCommandBuffer  last_set_front_face_cmd;
    VkFrontFace      last_front_face;
    uint32_t         set_depth_test_calls;
    VkCommandBuffer  last_set_depth_test_cmd;
    VkBool32         last_depth_test_enable;
    uint32_t         set_depth_compare_calls;
    VkCommandBuffer  last_set_depth_compare_cmd;
    VkCompareOp      last_depth_compare_op;
    uint32_t         set_stencil_cmp_mask_calls;
    VkCommandBuffer  last_stencil_cmp_mask_cmd;
    uint32_t         last_stencil_cmp_mask_front;
    uint32_t         last_stencil_cmp_mask_back;
    uint32_t         set_stencil_op_calls;
    VkCommandBuffer  last_stencil_op_cmd;
    VkStencilOp      last_stencil_pass_op;
    uint32_t         set_polygon_mode_calls;
    VkCommandBuffer  last_polygon_mode_cmd;
    VkPolygonMode    last_polygon_mode;
    uint32_t         set_color_write_mask_calls;
    VkCommandBuffer  last_color_write_mask_cmd;
    VkColorComponentFlags last_color_write_mask;
    uint32_t         bind_xfb_calls;
    VkCommandBuffer  last_bind_xfb_cmd;
    VkBuffer         last_bind_xfb_buf;
    uint32_t         draw_indirect_byte_count_calls;
    VkCommandBuffer  last_draw_indirect_byte_count_cmd;
    uint32_t         trace_rays_calls;
    VkCommandBuffer  last_trace_rays_cmd;
    uint32_t         push_desc_template_calls;
    VkCommandBuffer  last_push_desc_template_cmd;

    uint32_t           pc_replay_count;
    VkCommandBuffer    pc_replay_cmds[32];
    VkPipelineLayout   pc_replay_layouts[32];
    VkShaderStageFlags pc_replay_stages[32];
    uint32_t           pc_replay_offsets[32];
    uint32_t           pc_replay_sizes[32];
    uint32_t           pc_replay_word0[32];

    uint32_t           push_data_rec_count;
    VkCommandBuffer    push_data_rec_cmds[16];
    uint32_t           push_data_rec_offsets[16];
    uint32_t           push_data_rec_sizes[16];
    uint32_t           push_data_rec_word0[16];

    uint32_t            pds_rec_count;
    VkCommandBuffer     pds_rec_cmds[32];
    VkPipelineBindPoint pds_rec_bps[32];
    VkPipelineLayout    pds_rec_layouts[32];
    uint32_t            pds_rec_sets[32];
    uint32_t            pds_rec_wcounts[32];
    VkImageView         pds_rec_img_views[32];
    VkBuffer            pds_rec_bufs[32];
    VkBufferView        pds_rec_texel_views[32];

    /* Failure injection */
    bool            fail_begin_internal_cmd;
    bool            fail_get_sem_fd;
    int             exec_sync_rc;
    int             exec_timeline_rc;
    int             timeline_wait_rc;
    bool            wedged;

    /* ANE hook observations */
    uint32_t        timeline_exec_calls;
    uint32_t        timeline_banks[16];
    uint64_t        timeline_wait_pts[16];
    uint64_t        timeline_sig_pts[16];
    uint32_t        sync_exec_calls;

    /* cmat-8x8 postpass BDA observations */
    uint32_t        create_compute_pipe_calls;
    uint32_t        destroy_pipe_calls;
    VkPipeline      last_destroyed_pipe;
    VkPipeline      cur_bound_compute_pipe;
    uint32_t        head_bda_gpu_count;
    uint32_t        head_bda_gpu_pcs[4][16];
    uint32_t        head_bda_ane_count;
    uint32_t        head_bda_ane_pcs[8][16];
    VkPipelineLayout watch_s1_scratch_out_pl;
    uint32_t        s1_scratch_out_count;
    uint32_t        postpass_dispatch_count;
    VkPipeline      postpass_dispatch_pipes[8];
    uint32_t        head_meta_update_count;
    Fsr4PostpassHeadMeta last_head_meta;

    /* Image-mode tile pack / stitch observations */
    uint32_t        tile_pack_pc_count;
    uint32_t        last_tile_pack_out_w;
    uint32_t        last_tile_pack_out_h;
    uint32_t        tile_stitch_pc_count;
    uint32_t        last_tile_stitch_out_w;
    uint32_t        last_tile_stitch_out_h;
    uint32_t        last_tile_stitch_split_y;
} RichMockState;

static RichMockState g_rm;

static VKAPI_ATTR VkResult VKAPI_CALL rm_CreateInstance(
    const VkInstanceCreateInfo *ci, const VkAllocationCallbacks *a, VkInstance *inst)
{
    (void)ci; (void)a;
    g_rm.inst_obj.loader_magic = &g_rm.inst_obj;
    *inst = (VkInstance)&g_rm.inst_obj;
    return VK_SUCCESS;
}
static VKAPI_ATTR void VKAPI_CALL rm_DestroyInstance(VkInstance i, const VkAllocationCallbacks *a) { (void)i; (void)a; }
static VKAPI_ATTR VkResult VKAPI_CALL rm_EnumPhys(VkInstance i, uint32_t *c, VkPhysicalDevice *p) {
    (void)i;
    if (!p) { *c = 1U; return VK_SUCCESS; }
    g_rm.pd_obj.loader_magic = &g_rm.inst_obj;
    p[0] = (VkPhysicalDevice)&g_rm.pd_obj;
    *c = 1U;
    return VK_SUCCESS;
}
static VKAPI_ATTR VkResult VKAPI_CALL rm_CreateDevice(
    VkPhysicalDevice pd, const VkDeviceCreateInfo *ci, const VkAllocationCallbacks *a, VkDevice *d)
{
    (void)pd; (void)ci; (void)a;
    g_rm.dev_obj.loader_magic = &g_rm.dev_obj;
    *d = (VkDevice)&g_rm.dev_obj;
    return VK_SUCCESS;
}
static VKAPI_ATTR void VKAPI_CALL rm_DestroyDevice(VkDevice d, const VkAllocationCallbacks *a) { (void)d; (void)a; }
static VKAPI_ATTR VkResult VKAPI_CALL rm_DeviceWaitIdle(VkDevice d) { (void)d; g_rm.device_wait_idle_calls++; return VK_SUCCESS; }
static VKAPI_ATTR void VKAPI_CALL rm_GetDeviceQueue(VkDevice d, uint32_t qf, uint32_t qi, VkQueue *q) {
    (void)d; (void)qf; (void)qi;
    g_rm.queue_obj.loader_magic = &g_rm.dev_obj;
    *q = (VkQueue)&g_rm.queue_obj;
}
static VKAPI_ATTR VkResult VKAPI_CALL rm_CreateCommandPool(
    VkDevice d, const VkCommandPoolCreateInfo *ci, const VkAllocationCallbacks *a, VkCommandPool *p)
{
    (void)d; (void)ci; (void)a;
    static uintptr_t next_pool = 0x2000;
    *p = (VkCommandPool)(++next_pool);
    return VK_SUCCESS;
}
static VKAPI_ATTR void VKAPI_CALL rm_DestroyCommandPool(VkDevice d, VkCommandPool p, const VkAllocationCallbacks *a) { (void)d; (void)p; (void)a; }
static VKAPI_ATTR VkResult VKAPI_CALL rm_AllocateCommandBuffers(
    VkDevice d, const VkCommandBufferAllocateInfo *ai, VkCommandBuffer *cbs)
{
    (void)d;
    for (uint32_t i = 0; i < ai->commandBufferCount; ++i) {
        uint32_t idx = g_rm.next_cmd_idx++ % 32U;
        g_rm.cmd_objs[idx].loader_magic = &g_rm.dev_obj;
        cbs[i] = (VkCommandBuffer)&g_rm.cmd_objs[idx];
    }
    return VK_SUCCESS;
}
static VKAPI_ATTR void VKAPI_CALL rm_FreeCommandBuffers(VkDevice d, VkCommandPool p, uint32_t c, const VkCommandBuffer *cbs) { (void)d; (void)p; (void)c; (void)cbs; }
static VKAPI_ATTR VkResult VKAPI_CALL rm_ResetCommandBuffer(VkCommandBuffer c, VkCommandBufferResetFlags f) { (void)c; (void)f; return VK_SUCCESS; }
static VKAPI_ATTR VkResult VKAPI_CALL rm_BeginCommandBuffer(VkCommandBuffer c, const VkCommandBufferBeginInfo *bi) {
    if (g_rm.begin_cmd_buf_calls < 16U) {
        g_rm.begin_cmd_bufs[g_rm.begin_cmd_buf_calls] = c;
        g_rm.begin_cmd_flags[g_rm.begin_cmd_buf_calls] = bi ? bi->flags : 0U;
    }
    g_rm.begin_cmd_buf_calls++;
    if (g_rm.fail_begin_internal_cmd && bi && (bi->flags & VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT) != 0U) {
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }
    return VK_SUCCESS;
}
static VKAPI_ATTR VkResult VKAPI_CALL rm_EndCommandBuffer(VkCommandBuffer c) {
    if (g_rm.end_cmd_buf_calls < 16U) {
        g_rm.end_cmd_bufs[g_rm.end_cmd_buf_calls] = c;
    }
    g_rm.end_cmd_buf_calls++;
    return VK_SUCCESS;
}
static VKAPI_ATTR VkResult VKAPI_CALL rm_CreateBuffer(
    VkDevice d, const VkBufferCreateInfo *ci, const VkAllocationCallbacks *a, VkBuffer *b)
{
    (void)d; (void)ci; (void)a;
    static uint64_t next_buf = 0x70000ULL;
    *b = (VkBuffer)(uintptr_t)(++next_buf);
    return VK_SUCCESS;
}
static VKAPI_ATTR void VKAPI_CALL rm_GetBufferMemoryRequirements(
    VkDevice d, VkBuffer b, VkMemoryRequirements *req)
{
    (void)d; (void)b;
    memset(req, 0, sizeof(*req));
    req->size = 4096U;
    req->alignment = 256U;
    req->memoryTypeBits = 0x3U;
}
static VKAPI_ATTR VkResult VKAPI_CALL rm_AllocateMemory(
    VkDevice d, const VkMemoryAllocateInfo *ai, const VkAllocationCallbacks *a, VkDeviceMemory *m)
{
    (void)d; (void)a;
    void *mem = calloc(1U, (ai && ai->allocationSize > 0U) ? (size_t)ai->allocationSize : 64U);
    if (!mem) {
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }
    *m = (VkDeviceMemory)(uintptr_t)mem;
    return VK_SUCCESS;
}
static VKAPI_ATTR VkResult VKAPI_CALL rm_MapMemory(
    VkDevice d, VkDeviceMemory m, VkDeviceSize off, VkDeviceSize sz, VkMemoryMapFlags f, void **pp)
{
    (void)d; (void)sz; (void)f;
    *pp = (uint8_t *)(uintptr_t)m + off;
    return VK_SUCCESS;
}
static VKAPI_ATTR void VKAPI_CALL rm_UnmapMemory(VkDevice d, VkDeviceMemory m) { (void)d; (void)m; }
static VKAPI_ATTR VkResult VKAPI_CALL rm_BindBufferMemory(
    VkDevice d, VkBuffer b, VkDeviceMemory m, VkDeviceSize off)
{
    (void)d; (void)b; (void)m; (void)off;
    return VK_SUCCESS;
}
static VKAPI_ATTR VkResult VKAPI_CALL rm_CreateShaderModule(
    VkDevice d, const VkShaderModuleCreateInfo *ci, const VkAllocationCallbacks *a, VkShaderModule *sm)
{
    (void)d; (void)ci; (void)a;
    static uint64_t next_sm = 0x71000ULL;
    *sm = (VkShaderModule)(uintptr_t)(++next_sm);
    return VK_SUCCESS;
}
static VKAPI_ATTR void VKAPI_CALL rm_DestroyShaderModule(
    VkDevice d, VkShaderModule sm, const VkAllocationCallbacks *a) { (void)d; (void)sm; (void)a; }
static VKAPI_ATTR VkResult VKAPI_CALL rm_CreateDescriptorSetLayout(
    VkDevice d, const VkDescriptorSetLayoutCreateInfo *ci, const VkAllocationCallbacks *a, VkDescriptorSetLayout *dsl)
{
    (void)d; (void)ci; (void)a;
    static uint64_t next_dsl = 0x72000ULL;
    *dsl = (VkDescriptorSetLayout)(uintptr_t)(++next_dsl);
    return VK_SUCCESS;
}
static VKAPI_ATTR void VKAPI_CALL rm_DestroyDescriptorSetLayout(
    VkDevice d, VkDescriptorSetLayout dsl, const VkAllocationCallbacks *a) { (void)d; (void)dsl; (void)a; }
static VKAPI_ATTR VkResult VKAPI_CALL rm_CreatePipelineLayout(
    VkDevice d, const VkPipelineLayoutCreateInfo *ci, const VkAllocationCallbacks *a, VkPipelineLayout *pl)
{
    (void)d; (void)ci; (void)a;
    static uint64_t next_pl = 0x73000ULL;
    *pl = (VkPipelineLayout)(uintptr_t)(++next_pl);
    return VK_SUCCESS;
}
static VKAPI_ATTR void VKAPI_CALL rm_DestroyPipelineLayout(
    VkDevice d, VkPipelineLayout pl, const VkAllocationCallbacks *a) { (void)d; (void)pl; (void)a; }
static VKAPI_ATTR VkDeviceAddress VKAPI_CALL rm_GetBufferDeviceAddress(
    VkDevice d, const VkBufferDeviceAddressInfo *info)
{
    (void)d;
    if (!info || info->buffer == VK_NULL_HANDLE) {
        return 0ULL;
    }
    return 0x0000A00000000000ULL | (((uint64_t)(uintptr_t)info->buffer) << 8U);
}
static VKAPI_ATTR VkResult VKAPI_CALL rm_CreateComputePipelines(
    VkDevice d, VkPipelineCache pc, uint32_t cnt, const VkComputePipelineCreateInfo *cis,
    const VkAllocationCallbacks *a, VkPipeline *pipes)
{
    (void)d; (void)pc; (void)cis; (void)a;
    static uint64_t next_p = 0x74000ULL;
    g_rm.create_compute_pipe_calls += cnt;
    for (uint32_t i = 0; i < cnt; ++i) {
        pipes[i] = (VkPipeline)(uintptr_t)(++next_p);
    }
    return VK_SUCCESS;
}
static VKAPI_ATTR void VKAPI_CALL rm_DestroyPipeline(
    VkDevice d, VkPipeline p, const VkAllocationCallbacks *a)
{
    (void)d; (void)a;
    g_rm.destroy_pipe_calls++;
    g_rm.last_destroyed_pipe = p;
}
static VKAPI_ATTR VkResult VKAPI_CALL rm_CreateDescriptorPool(
    VkDevice d, const VkDescriptorPoolCreateInfo *ci, const VkAllocationCallbacks *a, VkDescriptorPool *dp)
{
    (void)d; (void)ci; (void)a;
    static uint64_t next_dp = 0x75000ULL;
    *dp = (VkDescriptorPool)(uintptr_t)(++next_dp);
    return VK_SUCCESS;
}
static VKAPI_ATTR void VKAPI_CALL rm_DestroyDescriptorPool(
    VkDevice d, VkDescriptorPool dp, const VkAllocationCallbacks *a) { (void)d; (void)dp; (void)a; }
static VKAPI_ATTR VkResult VKAPI_CALL rm_AllocateDescriptorSets(
    VkDevice d, const VkDescriptorSetAllocateInfo *ai, VkDescriptorSet *sets)
{
    (void)d;
    static uint64_t next_ds = 0x76000ULL;
    for (uint32_t i = 0; i < ai->descriptorSetCount; ++i) {
        sets[i] = (VkDescriptorSet)(uintptr_t)(++next_ds);
    }
    return VK_SUCCESS;
}
static VKAPI_ATTR void VKAPI_CALL rm_DestroyBuffer(VkDevice d, VkBuffer b, const VkAllocationCallbacks *a) { (void)d; (void)b; (void)a; g_rm.destroy_buffer_calls++; }
static VKAPI_ATTR void VKAPI_CALL rm_FreeMemory(VkDevice d, VkDeviceMemory m, const VkAllocationCallbacks *a) {
    (void)d; (void)a;
    g_rm.free_memory_calls++;
    uintptr_t p = (uintptr_t)m;
    /* Only free heap pointers allocated by rm_AllocateMemory (synthetic test handles are <= 0xFFFF) */
    if (p > 0xFFFFU) {
        free((void *)p);
    }
}
static VKAPI_ATTR VkResult VKAPI_CALL rm_CreateImage(VkDevice d, const VkImageCreateInfo *ci, const VkAllocationCallbacks *a, VkImage *img) {
    (void)d; (void)ci; (void)a;
    static uintptr_t ni = 0x70000;
    *img = (VkImage)(++ni);
    return VK_SUCCESS;
}
static VKAPI_ATTR void VKAPI_CALL rm_DestroyImage(VkDevice d, VkImage img, const VkAllocationCallbacks *a) {
    (void)d; (void)img; (void)a;
    g_rm.destroy_image_calls++;
}
static VKAPI_ATTR VkResult VKAPI_CALL rm_CreateImageView(VkDevice d, const VkImageViewCreateInfo *ci, const VkAllocationCallbacks *a, VkImageView *iv) {
    (void)d; (void)a;
    static uintptr_t niv = 0x80000;
    if (g_rm.create_image_view_calls < 16U && ci) {
        g_rm.created_view_formats[g_rm.create_image_view_calls] = ci->format;
    }
    g_rm.create_image_view_calls++;
    if (ci) {
        g_rm.last_created_view_format = ci->format;
    }
    *iv = (VkImageView)(++niv);
    return VK_SUCCESS;
}
static VKAPI_ATTR void VKAPI_CALL rm_DestroyImageView(VkDevice d, VkImageView iv, const VkAllocationCallbacks *a) {
    (void)d; (void)iv; (void)a;
    g_rm.destroy_image_view_calls++;
}
static VKAPI_ATTR VkResult VKAPI_CALL rm_CreateSemaphore(VkDevice d, const VkSemaphoreCreateInfo *ci, const VkAllocationCallbacks *a, VkSemaphore *s) {
    (void)d; (void)ci; (void)a;
    static uintptr_t ns = 0x5000;
    *s = (VkSemaphore)(++ns);
    return VK_SUCCESS;
}
static VKAPI_ATTR void VKAPI_CALL rm_DestroySemaphore(VkDevice d, VkSemaphore s, const VkAllocationCallbacks *a) { (void)d; (void)s; (void)a; }
static VKAPI_ATTR VkResult VKAPI_CALL rm_CreateFence(VkDevice d, const VkFenceCreateInfo *ci, const VkAllocationCallbacks *a, VkFence *f) {
    (void)d; (void)ci; (void)a;
    static uintptr_t nf = 0x6000;
    *f = (VkFence)(++nf);
    return VK_SUCCESS;
}
static VKAPI_ATTR void VKAPI_CALL rm_DestroyFence(VkDevice d, VkFence f, const VkAllocationCallbacks *a) { (void)d; (void)f; (void)a; }
static VKAPI_ATTR VkResult VKAPI_CALL rm_WaitForFences(VkDevice d, uint32_t c, const VkFence *f, VkBool32 all, uint64_t t) { (void)d; (void)c; (void)f; (void)all; (void)t; return VK_SUCCESS; }
static VKAPI_ATTR VkResult VKAPI_CALL rm_ResetFences(VkDevice d, uint32_t c, const VkFence *f) { (void)d; (void)c; (void)f; return VK_SUCCESS; }
static VKAPI_ATTR void VKAPI_CALL rm_UpdateDescriptorSets(VkDevice d, uint32_t wc, const VkWriteDescriptorSet *w, uint32_t cc, const VkCopyDescriptorSet *c) {
    (void)d; (void)cc; (void)c;
    for (uint32_t i = 0; i < wc; ++i) {
        if (w[i].dstBinding == 0U && w[i].descriptorType == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE && w[i].pImageInfo) {
            g_rm.last_pack_img0_type = w[i].descriptorType;
            g_rm.last_pack_img0_layout = w[i].pImageInfo[0].imageLayout;
            g_rm.last_pack_img0_view = w[i].pImageInfo[0].imageView;
            if (g_rm.pack_set_use_count < 8U) {
                g_rm.pack_sets_used[g_rm.pack_set_use_count++] = w[i].dstSet;
            }
        }
        if (w[i].dstBinding == 1U && w[i].descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE && w[i].pImageInfo) {
            g_rm.last_unpack_img0_view = w[i].pImageInfo[0].imageView;
        }
    }
}
static VKAPI_ATTR void VKAPI_CALL rm_CmdBindPipeline(VkCommandBuffer c, VkPipelineBindPoint bp, VkPipeline p) {
    if (bp == VK_PIPELINE_BIND_POINT_COMPUTE) {
        g_rm.cur_bound_compute_pipe = p;
    }
    if (g_rm.bind_pipe_on_cmd_count < 16U) {
        g_rm.bind_pipe_cmds[g_rm.bind_pipe_on_cmd_count] = c;
        g_rm.bind_pipe_handles[g_rm.bind_pipe_on_cmd_count] = p;
    }
    g_rm.bind_pipe_on_cmd_count++;
}
static VKAPI_ATTR void VKAPI_CALL rm_CmdBindDescriptorSets(VkCommandBuffer c, VkPipelineBindPoint bp, VkPipelineLayout pl, uint32_t fs, uint32_t cnt, const VkDescriptorSet *ds, uint32_t doc, const uint32_t *doff) {
    (void)bp; (void)pl; (void)fs; (void)cnt; (void)ds; (void)doc; (void)doff;
    if (g_rm.bind_ds_on_cmd_count < 16U) {
        g_rm.bind_ds_cmds[g_rm.bind_ds_on_cmd_count] = c;
    }
    g_rm.bind_ds_on_cmd_count++;
}
static VKAPI_ATTR void VKAPI_CALL rm_CmdBindDescriptorBuffersEXT(VkCommandBuffer c, uint32_t cnt, const VkDescriptorBufferBindingInfoEXT *infos) {
    (void)cnt; (void)infos;
    g_rm.bind_desc_buf_calls++;
    g_rm.last_bind_desc_buf_cmd = c;
}
static VKAPI_ATTR void VKAPI_CALL rm_CmdSetDescriptorBufferOffsetsEXT(VkCommandBuffer c, VkPipelineBindPoint bp, VkPipelineLayout pl, uint32_t fs, uint32_t cnt, const uint32_t *bi, const VkDeviceSize *off) {
    (void)bp; (void)pl; (void)fs; (void)cnt; (void)bi; (void)off;
    g_rm.set_desc_buf_off_calls++;
    g_rm.last_set_desc_buf_off_cmd = c;
}
static VKAPI_ATTR void VKAPI_CALL rm_CmdSetViewport(VkCommandBuffer c, uint32_t fv, uint32_t vc, const VkViewport *vp) {
    (void)fv; (void)vc; (void)vp;
    g_rm.set_viewport_calls++;
    g_rm.last_set_viewport_cmd = c;
}
static VKAPI_ATTR void VKAPI_CALL rm_CmdSetScissor(VkCommandBuffer c, uint32_t fs, uint32_t sc, const VkRect2D *sr) {
    (void)fs; (void)sc; (void)sr;
    g_rm.set_scissor_calls++;
    g_rm.last_set_scissor_cmd = c;
}
static VKAPI_ATTR void VKAPI_CALL rm_CmdBindVertexBuffers(VkCommandBuffer c, uint32_t fb, uint32_t bc, const VkBuffer *b, const VkDeviceSize *o) {
    (void)fb; (void)bc; (void)b; (void)o;
    g_rm.bind_vb_calls++;
    g_rm.last_bind_vb_cmd = c;
}
static VKAPI_ATTR void VKAPI_CALL rm_CmdBindIndexBuffer(VkCommandBuffer c, VkBuffer b, VkDeviceSize o, VkIndexType t) {
    (void)b; (void)o; (void)t;
    g_rm.bind_ib_calls++;
    g_rm.last_bind_ib_cmd = c;
}
static VKAPI_ATTR void VKAPI_CALL rm_CmdBeginDebugUtilsLabelEXT(VkCommandBuffer c, const VkDebugUtilsLabelEXT *lbl) {
    (void)lbl;
    if (g_rm.begin_label_calls < 16U) {
        g_rm.begin_label_cmds[g_rm.begin_label_calls] = c;
    }
    g_rm.begin_label_calls++;
}
static VKAPI_ATTR void VKAPI_CALL rm_CmdEndDebugUtilsLabelEXT(VkCommandBuffer c) {
    if (g_rm.end_label_calls < 16U) {
        g_rm.end_label_cmds[g_rm.end_label_calls] = c;
    }
    g_rm.end_label_calls++;
}
static VKAPI_ATTR void VKAPI_CALL rm_CmdBeginQuery(VkCommandBuffer c, VkQueryPool qp, uint32_t q, VkQueryControlFlags f) { (void)c; (void)qp; (void)q; (void)f; }
static VKAPI_ATTR void VKAPI_CALL rm_CmdEndQuery(VkCommandBuffer c, VkQueryPool qp, uint32_t q) { (void)c; (void)qp; (void)q; }
static VKAPI_ATTR void VKAPI_CALL rm_CmdBeginQueryIndexedEXT(VkCommandBuffer c, VkQueryPool qp, uint32_t q, VkQueryControlFlags f, uint32_t idx) { (void)c; (void)qp; (void)q; (void)f; (void)idx; }
static VKAPI_ATTR void VKAPI_CALL rm_CmdEndQueryIndexedEXT(VkCommandBuffer c, VkQueryPool qp, uint32_t q, uint32_t idx) { (void)c; (void)qp; (void)q; (void)idx; }
static VKAPI_ATTR void VKAPI_CALL rm_CmdBeginConditionalRenderingEXT(VkCommandBuffer c, const VkConditionalRenderingBeginInfoEXT *info) { (void)c; (void)info; }
static VKAPI_ATTR void VKAPI_CALL rm_CmdEndConditionalRenderingEXT(VkCommandBuffer c) { (void)c; }
static VKAPI_ATTR void VKAPI_CALL rm_CmdSetCullMode(VkCommandBuffer c, VkCullModeFlags m) {
    g_rm.set_cull_mode_calls++;
    g_rm.last_set_cull_mode_cmd = c;
    g_rm.last_cull_mode = m;
}
static VKAPI_ATTR void VKAPI_CALL rm_CmdSetFrontFace(VkCommandBuffer c, VkFrontFace ff) {
    g_rm.set_front_face_calls++;
    g_rm.last_set_front_face_cmd = c;
    g_rm.last_front_face = ff;
}
static VKAPI_ATTR void VKAPI_CALL rm_CmdSetDepthTestEnable(VkCommandBuffer c, VkBool32 en) {
    g_rm.set_depth_test_calls++;
    g_rm.last_set_depth_test_cmd = c;
    g_rm.last_depth_test_enable = en;
}
static VKAPI_ATTR void VKAPI_CALL rm_CmdSetDepthCompareOp(VkCommandBuffer c, VkCompareOp op) {
    g_rm.set_depth_compare_calls++;
    g_rm.last_set_depth_compare_cmd = c;
    g_rm.last_depth_compare_op = op;
}
static VKAPI_ATTR void VKAPI_CALL rm_CmdSetStencilCompareMask(VkCommandBuffer c, VkStencilFaceFlags fm, uint32_t mask) {
    g_rm.set_stencil_cmp_mask_calls++;
    g_rm.last_stencil_cmp_mask_cmd = c;
    if ((fm & VK_STENCIL_FACE_FRONT_BIT) != 0U) g_rm.last_stencil_cmp_mask_front = mask;
    if ((fm & VK_STENCIL_FACE_BACK_BIT) != 0U) g_rm.last_stencil_cmp_mask_back = mask;
}
static VKAPI_ATTR void VKAPI_CALL rm_CmdSetStencilOp(
    VkCommandBuffer c, VkStencilFaceFlags fm, VkStencilOp f, VkStencilOp p, VkStencilOp df, VkCompareOp co)
{
    (void)fm; (void)f; (void)df; (void)co;
    g_rm.set_stencil_op_calls++;
    g_rm.last_stencil_op_cmd = c;
    g_rm.last_stencil_pass_op = p;
}
static VKAPI_ATTR void VKAPI_CALL rm_CmdSetPolygonModeEXT(VkCommandBuffer c, VkPolygonMode pm) {
    g_rm.set_polygon_mode_calls++;
    g_rm.last_polygon_mode_cmd = c;
    g_rm.last_polygon_mode = pm;
}
static VKAPI_ATTR void VKAPI_CALL rm_CmdSetColorWriteMaskEXT(
    VkCommandBuffer c, uint32_t fa, uint32_t cnt, const VkColorComponentFlags *masks)
{
    (void)fa;
    g_rm.set_color_write_mask_calls++;
    g_rm.last_color_write_mask_cmd = c;
    if (cnt > 0U && masks) g_rm.last_color_write_mask = masks[0];
}
static VKAPI_ATTR void VKAPI_CALL rm_CmdBindTransformFeedbackBuffersEXT(
    VkCommandBuffer c, uint32_t fb, uint32_t cnt, const VkBuffer *bufs, const VkDeviceSize *offs, const VkDeviceSize *szs)
{
    (void)fb; (void)offs; (void)szs;
    g_rm.bind_xfb_calls++;
    g_rm.last_bind_xfb_cmd = c;
    if (cnt > 0U && bufs) g_rm.last_bind_xfb_buf = bufs[0];
}
static VKAPI_ATTR void VKAPI_CALL rm_CmdBeginTransformFeedbackEXT(
    VkCommandBuffer c, uint32_t fcb, uint32_t cnt, const VkBuffer *cbufs, const VkDeviceSize *coffs)
{ (void)c; (void)fcb; (void)cnt; (void)cbufs; (void)coffs; }
static VKAPI_ATTR void VKAPI_CALL rm_CmdEndTransformFeedbackEXT(
    VkCommandBuffer c, uint32_t fcb, uint32_t cnt, const VkBuffer *cbufs, const VkDeviceSize *coffs)
{ (void)c; (void)fcb; (void)cnt; (void)cbufs; (void)coffs; }
static VKAPI_ATTR void VKAPI_CALL rm_CmdDrawIndirectByteCountEXT(
    VkCommandBuffer c, uint32_t ic, uint32_t fi, VkBuffer cb, VkDeviceSize cbo, uint32_t co, uint32_t vs)
{
    (void)ic; (void)fi; (void)cb; (void)cbo; (void)co; (void)vs;
    g_rm.draw_indirect_byte_count_calls++;
    g_rm.last_draw_indirect_byte_count_cmd = c;
}
static VKAPI_ATTR void VKAPI_CALL rm_CmdTraceRaysKHR(
    VkCommandBuffer c,
    const VkStridedDeviceAddressRegionKHR *r, const VkStridedDeviceAddressRegionKHR *m,
    const VkStridedDeviceAddressRegionKHR *h, const VkStridedDeviceAddressRegionKHR *ca,
    uint32_t w, uint32_t ht, uint32_t d)
{
    (void)r; (void)m; (void)h; (void)ca; (void)w; (void)ht; (void)d;
    g_rm.trace_rays_calls++;
    g_rm.last_trace_rays_cmd = c;
}
static VKAPI_ATTR void VKAPI_CALL rm_CmdPushDescriptorSetWithTemplateKHR(
    VkCommandBuffer c, VkDescriptorUpdateTemplate t, VkPipelineLayout pl, uint32_t s, const void *d)
{
    (void)t; (void)pl; (void)s; (void)d;
    g_rm.push_desc_template_calls++;
    g_rm.last_push_desc_template_cmd = c;
}
static VKAPI_ATTR void VKAPI_CALL rm_CmdPushDescriptorSetKHR(VkCommandBuffer c, VkPipelineBindPoint bp, VkPipelineLayout pl, uint32_t s, uint32_t wc, const VkWriteDescriptorSet *w) {
    if (g_rm.pds_rec_count < 32U) {
        uint32_t idx = g_rm.pds_rec_count;
        g_rm.pds_rec_cmds[idx] = c;
        g_rm.pds_rec_bps[idx] = bp;
        g_rm.pds_rec_layouts[idx] = pl;
        g_rm.pds_rec_sets[idx] = s;
        g_rm.pds_rec_wcounts[idx] = wc;
        for (uint32_t i = 0; i < wc && w; ++i) {
            if (w[i].pImageInfo && g_rm.pds_rec_img_views[idx] == VK_NULL_HANDLE) {
                g_rm.pds_rec_img_views[idx] = w[i].pImageInfo[0].imageView;
            }
            if (w[i].pBufferInfo && g_rm.pds_rec_bufs[idx] == VK_NULL_HANDLE) {
                g_rm.pds_rec_bufs[idx] = w[i].pBufferInfo[0].buffer;
            }
            if (w[i].pTexelBufferView && g_rm.pds_rec_texel_views[idx] == VK_NULL_HANDLE) {
                g_rm.pds_rec_texel_views[idx] = w[i].pTexelBufferView[0];
            }
        }
    }
    g_rm.pds_rec_count++;
}
static VKAPI_ATTR void VKAPI_CALL rm_CmdPushConstants(VkCommandBuffer c, VkPipelineLayout pl, VkShaderStageFlags sf, uint32_t off, uint32_t sz, const void *vals) {
    if (g_rm.pc_replay_count < 32U) {
        uint32_t idx = g_rm.pc_replay_count;
        g_rm.pc_replay_cmds[idx] = c;
        g_rm.pc_replay_layouts[idx] = pl;
        g_rm.pc_replay_stages[idx] = sf;
        g_rm.pc_replay_offsets[idx] = off;
        g_rm.pc_replay_sizes[idx] = sz;
        if (vals && sz >= 4U) {
            memcpy(&g_rm.pc_replay_word0[idx], vals, 4U);
        }
    }
    g_rm.pc_replay_count++;
    if (off == 0U && sz == 32U && vals) {
        const uint32_t *u = (const uint32_t *)vals;
        if (pl == (VkPipelineLayout)(uintptr_t)0x9001ULL) {
            g_rm.last_pack_row_stride_u32 = u[3];
            g_rm.last_pack_plane_stride_u32 = u[7];
        } else if (pl == (VkPipelineLayout)(uintptr_t)0x9002ULL) {
            g_rm.last_unpack_row_stride_u32 = u[3];
            g_rm.last_unpack_plane_stride_u32 = u[7];
        } else if (u[0] >= 16U && u[1] >= 16U && u[4] > 0U && u[5] > 0U && u[6] > 0U) {
            /* fsr4_pc_tile_pack_s2d_t: u[0]=out_w, u[1]=out_h */
            g_rm.last_tile_pack_out_w = u[0];
            g_rm.last_tile_pack_out_h = u[1];
            g_rm.tile_pack_pc_count++;
        }
    }
    if (off == 0U && sz == 48U && vals) {
        const uint32_t *u = (const uint32_t *)vals;
        if (u[0] >= 16U && u[1] >= 16U && u[2] > 0U && u[2] <= u[1] && u[8] <= 3U) {
            /* fsr4_pc_tile_stitch_t: u[0]=out_w, u[1]=out_h, u[2]=split_y */
            g_rm.last_tile_stitch_out_w = u[0];
            g_rm.last_tile_stitch_out_h = u[1];
            g_rm.last_tile_stitch_split_y = u[2];
            g_rm.tile_stitch_pc_count++;
        }
    }
    if (off == 0U && sz == 64U && vals) {
        const uint32_t *u = (const uint32_t *)vals;
        if (u[14] == FSR4_ACT_RELU && u[15] == 1U && u[10] == u[8] && u[8] > 0U && u[9] > 0U) {
            /* Fsr4S1BlockHeadBdaPC (SSBO): u[11] = src_mode (0=GPU, 1=ANE), u[8]=full_s1_w, u[10]=dst_s1_stride */
            if (u[11] == 0U) {
                if (g_rm.head_bda_gpu_count < 4U) {
                    memcpy(g_rm.head_bda_gpu_pcs[g_rm.head_bda_gpu_count], u, 64U);
                }
                g_rm.head_bda_gpu_count++;
            } else if (u[11] == 1U) {
                if (g_rm.head_bda_ane_count < 8U) {
                    memcpy(g_rm.head_bda_ane_pcs[g_rm.head_bda_ane_count], u, 64U);
                }
                g_rm.head_bda_ane_count++;
            }
        } else if (u[10] == 1U) { /* Fsr4ScratchUnpackPC out_mode == 1 (ANE planar) */
            if (g_rm.scratch_unpack_ane_count < 8U) {
                memcpy(g_rm.scratch_unpack_ane_pcs[g_rm.scratch_unpack_ane_count], u, 64U);
            }
            g_rm.scratch_unpack_ane_count++;
        }
    }
    if (g_rm.watch_s1_scratch_out_pl != VK_NULL_HANDLE && pl == g_rm.watch_s1_scratch_out_pl) {
        g_rm.s1_scratch_out_count++;
    }
    if (off == 0U && sz == 88U && vals) {
        const uint32_t *u = (const uint32_t *)vals;
        const uint32_t *h = u + 6;
        if (h[14] == FSR4_ACT_RELU && h[15] == 1U && h[10] == h[8] && h[8] > 0U && h[9] > 0U &&
            (h[11] == 0U || h[11] == 1U)) {
            /* Fsr4S1BlockHeadBda2PC (Wave-4 BDA): u[0..5] = 3x BDA, u[6..21] = spatial/config */
            if (h[11] == 0U) {
                if (g_rm.head_bda_gpu_count < 4U) {
                    memcpy(g_rm.head_bda_gpu_pcs[g_rm.head_bda_gpu_count], h, 64U);
                }
                g_rm.head_bda_gpu_count++;
            } else {
                if (g_rm.head_bda_ane_count < 8U) {
                    memcpy(g_rm.head_bda_ane_pcs[g_rm.head_bda_ane_count], h, 64U);
                }
                g_rm.head_bda_ane_count++;
            }
        } else if (u[17] == 1U) { /* Fsr4ScratchPackPC src_mode == 1 (ANE planar) */
            if (g_rm.scratch_pack_ane_count < 8U) {
                memcpy(g_rm.scratch_pack_ane_pcs[g_rm.scratch_pack_ane_count], u, 88U);
            }
            g_rm.scratch_pack_ane_count++;
        }
    }
}
static VKAPI_ATTR void VKAPI_CALL rm_CmdPushConstants2(VkCommandBuffer c, const VkPushConstantsInfo *info) {
    (void)c; (void)info;
    g_rm.push_constants2_calls++;
}
static VKAPI_ATTR void VKAPI_CALL rm_CmdPushDataEXT(VkCommandBuffer c, const VkPushDataInfoEXT *info) {
    if (g_rm.push_data_rec_count < 16U && info) {
        uint32_t idx = g_rm.push_data_rec_count;
        g_rm.push_data_rec_cmds[idx] = c;
        g_rm.push_data_rec_offsets[idx] = info->offset;
        g_rm.push_data_rec_sizes[idx] = (uint32_t)info->data.size;
        if (info->data.address && info->data.size >= 4U) {
            memcpy(&g_rm.push_data_rec_word0[idx], info->data.address, 4U);
        }
    }
    g_rm.push_data_rec_count++;
    g_rm.push_data_ext_calls++;
}
static VKAPI_ATTR void VKAPI_CALL rm_CmdDispatch(VkCommandBuffer c, uint32_t x, uint32_t y, uint32_t z) {
    (void)y; (void)z;
    if (g_rm.dispatch_record_count < 16U) {
        g_rm.dispatch_cmds[g_rm.dispatch_record_count] = c;
        g_rm.dispatch_gx[g_rm.dispatch_record_count] = x;
    }
    if (x > 1U && y > 1U && z == 1U && g_rm.postpass_dispatch_count < 8U) {
        g_rm.postpass_dispatch_pipes[g_rm.postpass_dispatch_count] = g_rm.cur_bound_compute_pipe;
        g_rm.postpass_dispatch_count++;
    }
    g_rm.dispatch_record_count++;
    g_rm.dispatch_calls++;
}
static VKAPI_ATTR void VKAPI_CALL rm_CmdPipelineBarrier(
    VkCommandBuffer c, VkPipelineStageFlags s, VkPipelineStageFlags d, VkDependencyFlags f,
    uint32_t mc, const VkMemoryBarrier *mb, uint32_t bc, const VkBufferMemoryBarrier *bb,
    uint32_t ic, const VkImageMemoryBarrier *ib)
{
    (void)f; (void)mb; (void)bc; (void)bb; (void)ic; (void)ib;
    if (mc == 1U && d == VK_PIPELINE_STAGE_ALL_COMMANDS_BIT) {
        g_rm.saw_all_commands_post_unpack_barrier = true;
    }
    if (mc == 1U && d == VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT &&
        (s & VK_PIPELINE_STAGE_TRANSFER_BIT) != 0U) {
        if (g_rm.pre_barrier_calls < 16U) {
            g_rm.pre_barrier_cmds[g_rm.pre_barrier_calls] = c;
        }
        g_rm.pre_barrier_calls++;
    }
}
static VKAPI_ATTR void VKAPI_CALL rm_CmdPipelineBarrier2(VkCommandBuffer c, const VkDependencyInfo *di) { (void)c; (void)di; }
static VKAPI_ATTR void VKAPI_CALL rm_CmdFillBuffer(VkCommandBuffer c, VkBuffer b, VkDeviceSize o, VkDeviceSize s, uint32_t v) {
    (void)c; (void)s;
    g_rm.fill_buffer_calls++;
    g_rm.last_fill_buffer = b;
    g_rm.last_fill_offset = o;
    g_rm.last_fill_value = v;
    if ((o % 16U) < 16U) {
        g_rm.last_fill_words[(o % 16U) / 4U] = v;
    }
}
static VKAPI_ATTR void VKAPI_CALL rm_CmdUpdateBuffer(VkCommandBuffer c, VkBuffer b, VkDeviceSize o, VkDeviceSize s, const void *pData) {
    (void)c;
    g_rm.update_buffer_calls++;
    g_rm.last_update_buffer = b;
    g_rm.last_update_offset = o;
    g_rm.last_update_size = s;
    memset(g_rm.last_update_words, 0, sizeof(g_rm.last_update_words));
    if (pData && s > 0U) {
        size_t copy_n = (s < sizeof(g_rm.last_update_words)) ? (size_t)s : sizeof(g_rm.last_update_words);
        memcpy(g_rm.last_update_words, pData, copy_n);
        if (s == sizeof(Fsr4PostpassHeadMeta)) {
            Fsr4PostpassHeadMeta m;
            memcpy(&m, pData, sizeof(m));
            if (m.magic == FSR4_POSTPASS_HEAD_META_MAGIC) {
                g_rm.head_meta_update_count++;
                g_rm.last_head_meta = m;
            }
        }
    }
}
static VKAPI_ATTR VkResult VKAPI_CALL rm_WaitSemaphores(VkDevice d, const VkSemaphoreWaitInfo *pWaitInfo, uint64_t timeout) {
    (void)d; (void)timeout;
    g_rm.wait_semaphores_calls++;
    if (pWaitInfo && pWaitInfo->semaphoreCount > 0U && pWaitInfo->pSemaphores && pWaitInfo->pValues) {
        g_rm.last_wait_sem = pWaitInfo->pSemaphores[0];
        g_rm.last_wait_sem_val = pWaitInfo->pValues[0];
    }
    return VK_SUCCESS;
}
static VKAPI_ATTR void VKAPI_CALL rm_CmdSetEvent(VkCommandBuffer c, VkEvent e, VkPipelineStageFlags s) { (void)c; (void)e; (void)s; }
static VKAPI_ATTR void VKAPI_CALL rm_CmdExecuteCommands(VkCommandBuffer c, uint32_t cnt, const VkCommandBuffer *sc) { (void)c; (void)cnt; (void)sc; }
static VKAPI_ATTR VkResult VKAPI_CALL rm_GetSemaphoreFdKHR(VkDevice d, const VkSemaphoreGetFdInfoKHR *info, int *pFd) {
    (void)d; (void)info;
    g_rm.get_sem_fd_calls++;
    if (g_rm.fail_get_sem_fd) {
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }
    int fd = dup(0);
    *pFd = fd;
    return (fd >= 0) ? VK_SUCCESS : VK_ERROR_OUT_OF_HOST_MEMORY;
}
static VKAPI_ATTR VkResult VKAPI_CALL rm_ImportSemaphoreFdKHR(VkDevice d, const VkImportSemaphoreFdInfoKHR *info) {
    (void)d;
    g_rm.import_sem_fd_calls++;
    if (info && info->fd >= 0) {
        close(info->fd);
    }
    return VK_SUCCESS;
}
static VKAPI_ATTR VkResult VKAPI_CALL rm_QueueSubmit(VkQueue q, uint32_t cnt, const VkSubmitInfo *si, VkFence f) {
    (void)q;
    for (uint32_t i = 0; i < cnt; ++i) {
        uint32_t idx = g_rm.submit_v1_calls++;
        if (idx < 8U) {
            g_rm.last_v1_cmd_counts[idx] = si[i].commandBufferCount;
            for (uint32_t c = 0; c < si[i].commandBufferCount && c < 4U; ++c) {
                g_rm.last_v1_cmds[idx][c] = si[i].pCommandBuffers[c];
            }
            g_rm.last_v1_wait_sem_counts[idx] = si[i].waitSemaphoreCount;
            g_rm.last_v1_wait_sems[idx] = si[i].waitSemaphoreCount ? si[i].pWaitSemaphores[0] : VK_NULL_HANDLE;
            g_rm.last_v1_sig_sem_counts[idx] = si[i].signalSemaphoreCount;
            g_rm.last_v1_sig_sems[idx] = si[i].signalSemaphoreCount ? si[i].pSignalSemaphores[0] : VK_NULL_HANDLE;
            g_rm.last_v1_fences[idx] = (i + 1U == cnt) ? f : VK_NULL_HANDLE;
            g_rm.last_v1_pnext[idx] = si[i].pNext;
            const VkBaseInStructure *pn = (const VkBaseInStructure *)si[i].pNext;
            while (pn) {
                if (pn->sType == VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO) {
                    const VkTimelineSemaphoreSubmitInfo *tl = (const VkTimelineSemaphoreSubmitInfo *)pn;
                    g_rm.last_v1_tl_wait_val[idx] = (tl->waitSemaphoreValueCount && tl->pWaitSemaphoreValues) ? tl->pWaitSemaphoreValues[0] : 0ULL;
                    g_rm.last_v1_tl_sig_val[idx] = (tl->signalSemaphoreValueCount && tl->pSignalSemaphoreValues) ? tl->pSignalSemaphoreValues[0] : 0ULL;
                    break;
                }
                pn = pn->pNext;
            }
        }
    }
    if (cnt == 0U && f != VK_NULL_HANDLE) {
        /* Recycle fence submit */
        g_rm.empty_submit_v1_calls++;
    }
    return VK_SUCCESS;
}
static VKAPI_ATTR VkResult VKAPI_CALL rm_QueueSubmit2(VkQueue q, uint32_t cnt, const VkSubmitInfo2 *si, VkFence f) {
    (void)q;
    for (uint32_t i = 0; i < cnt; ++i) {
        uint32_t idx = g_rm.submit_v2_calls++;
        if (idx < 8U) {
            g_rm.last_v2_cmd_counts[idx] = si[i].commandBufferInfoCount;
            for (uint32_t c = 0; c < si[i].commandBufferInfoCount && c < 4U; ++c) {
                g_rm.last_v2_cmds[idx][c] = si[i].pCommandBufferInfos[c].commandBuffer;
            }
            g_rm.last_v2_tl_wait_val[idx] = si[i].waitSemaphoreInfoCount ? si[i].pWaitSemaphoreInfos[0].value : 0ULL;
            g_rm.last_v2_tl_sig_val[idx] = si[i].signalSemaphoreInfoCount ? si[i].pSignalSemaphoreInfos[0].value : 0ULL;
            g_rm.last_v2_pnext[idx] = si[i].pNext;
            g_rm.last_v2_fences[idx] = (i + 1U == cnt) ? f : VK_NULL_HANDLE;
        }
    }
    if (cnt == 0U && f != VK_NULL_HANDLE) {
        g_rm.empty_submit_v2_calls++;
    }
    return VK_SUCCESS;
}

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL rm_gipa(VkInstance i, const char *n) {
    (void)i;
    if (strcmp(n, "vkCreateInstance") == 0) return (PFN_vkVoidFunction)rm_CreateInstance;
    if (strcmp(n, "vkDestroyInstance") == 0) return (PFN_vkVoidFunction)rm_DestroyInstance;
    if (strcmp(n, "vkEnumeratePhysicalDevices") == 0) return (PFN_vkVoidFunction)rm_EnumPhys;
    if (strcmp(n, "vkEnumerateDeviceExtensionProperties") == 0) return (PFN_vkVoidFunction)mock_EnumerateDeviceExtensionProperties;
    if (strcmp(n, "vkGetPhysicalDeviceMemoryProperties") == 0) return (PFN_vkVoidFunction)mock_GetPhysicalDeviceMemoryProperties;
    if (strcmp(n, "vkCreateDevice") == 0) return (PFN_vkVoidFunction)rm_CreateDevice;
    return NULL;
}

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL rm_gdpa(VkDevice d, const char *n) {
    (void)d;
    if (strcmp(n, "vkDestroyDevice") == 0) return (PFN_vkVoidFunction)rm_DestroyDevice;
    if (strcmp(n, "vkDeviceWaitIdle") == 0) return (PFN_vkVoidFunction)rm_DeviceWaitIdle;
    if (strcmp(n, "vkGetDeviceQueue") == 0) return (PFN_vkVoidFunction)rm_GetDeviceQueue;
    if (strcmp(n, "vkCreateCommandPool") == 0) return (PFN_vkVoidFunction)rm_CreateCommandPool;
    if (strcmp(n, "vkDestroyCommandPool") == 0) return (PFN_vkVoidFunction)rm_DestroyCommandPool;
    if (strcmp(n, "vkAllocateCommandBuffers") == 0) return (PFN_vkVoidFunction)rm_AllocateCommandBuffers;
    if (strcmp(n, "vkFreeCommandBuffers") == 0) return (PFN_vkVoidFunction)rm_FreeCommandBuffers;
    if (strcmp(n, "vkResetCommandBuffer") == 0) return (PFN_vkVoidFunction)rm_ResetCommandBuffer;
    if (strcmp(n, "vkBeginCommandBuffer") == 0) return (PFN_vkVoidFunction)rm_BeginCommandBuffer;
    if (strcmp(n, "vkEndCommandBuffer") == 0) return (PFN_vkVoidFunction)rm_EndCommandBuffer;
    if (strcmp(n, "vkCreateBuffer") == 0) return (PFN_vkVoidFunction)rm_CreateBuffer;
    if (strcmp(n, "vkDestroyBuffer") == 0) return (PFN_vkVoidFunction)rm_DestroyBuffer;
    if (strcmp(n, "vkGetBufferMemoryRequirements") == 0) return (PFN_vkVoidFunction)rm_GetBufferMemoryRequirements;
    if (strcmp(n, "vkAllocateMemory") == 0) return (PFN_vkVoidFunction)rm_AllocateMemory;
    if (strcmp(n, "vkFreeMemory") == 0) return (PFN_vkVoidFunction)rm_FreeMemory;
    if (strcmp(n, "vkMapMemory") == 0) return (PFN_vkVoidFunction)rm_MapMemory;
    if (strcmp(n, "vkUnmapMemory") == 0) return (PFN_vkVoidFunction)rm_UnmapMemory;
    if (strcmp(n, "vkBindBufferMemory") == 0) return (PFN_vkVoidFunction)rm_BindBufferMemory;
    if (strcmp(n, "vkCreateShaderModule") == 0) return (PFN_vkVoidFunction)rm_CreateShaderModule;
    if (strcmp(n, "vkDestroyShaderModule") == 0) return (PFN_vkVoidFunction)rm_DestroyShaderModule;
    if (strcmp(n, "vkGetBufferDeviceAddress") == 0) return (PFN_vkVoidFunction)rm_GetBufferDeviceAddress;
    if (strcmp(n, "vkGetBufferDeviceAddressKHR") == 0) return (PFN_vkVoidFunction)rm_GetBufferDeviceAddress;
    if (strcmp(n, "vkCreateDescriptorSetLayout") == 0) return (PFN_vkVoidFunction)rm_CreateDescriptorSetLayout;
    if (strcmp(n, "vkDestroyDescriptorSetLayout") == 0) return (PFN_vkVoidFunction)rm_DestroyDescriptorSetLayout;
    if (strcmp(n, "vkCreatePipelineLayout") == 0) return (PFN_vkVoidFunction)rm_CreatePipelineLayout;
    if (strcmp(n, "vkDestroyPipelineLayout") == 0) return (PFN_vkVoidFunction)rm_DestroyPipelineLayout;
    if (strcmp(n, "vkCreateComputePipelines") == 0) return (PFN_vkVoidFunction)rm_CreateComputePipelines;
    if (strcmp(n, "vkDestroyPipeline") == 0) return (PFN_vkVoidFunction)rm_DestroyPipeline;
    if (strcmp(n, "vkCreateDescriptorPool") == 0) return (PFN_vkVoidFunction)rm_CreateDescriptorPool;
    if (strcmp(n, "vkDestroyDescriptorPool") == 0) return (PFN_vkVoidFunction)rm_DestroyDescriptorPool;
    if (strcmp(n, "vkAllocateDescriptorSets") == 0) return (PFN_vkVoidFunction)rm_AllocateDescriptorSets;
    if (strcmp(n, "vkCreateImage") == 0) return (PFN_vkVoidFunction)rm_CreateImage;
    if (strcmp(n, "vkDestroyImage") == 0) return (PFN_vkVoidFunction)rm_DestroyImage;
    if (strcmp(n, "vkCreateImageView") == 0) return (PFN_vkVoidFunction)rm_CreateImageView;
    if (strcmp(n, "vkDestroyImageView") == 0) return (PFN_vkVoidFunction)rm_DestroyImageView;
    if (strcmp(n, "vkCreateSemaphore") == 0) return (PFN_vkVoidFunction)rm_CreateSemaphore;
    if (strcmp(n, "vkDestroySemaphore") == 0) return (PFN_vkVoidFunction)rm_DestroySemaphore;
    if (strcmp(n, "vkWaitSemaphores") == 0) return (PFN_vkVoidFunction)rm_WaitSemaphores;
    if (strcmp(n, "vkCreateFence") == 0) return (PFN_vkVoidFunction)rm_CreateFence;
    if (strcmp(n, "vkDestroyFence") == 0) return (PFN_vkVoidFunction)rm_DestroyFence;
    if (strcmp(n, "vkWaitForFences") == 0) return (PFN_vkVoidFunction)rm_WaitForFences;
    if (strcmp(n, "vkResetFences") == 0) return (PFN_vkVoidFunction)rm_ResetFences;
    if (strcmp(n, "vkUpdateDescriptorSets") == 0) return (PFN_vkVoidFunction)rm_UpdateDescriptorSets;
    if (strcmp(n, "vkCmdBindPipeline") == 0) return (PFN_vkVoidFunction)rm_CmdBindPipeline;
    if (strcmp(n, "vkCmdBindDescriptorSets") == 0) return (PFN_vkVoidFunction)rm_CmdBindDescriptorSets;
    if (strcmp(n, "vkCmdBindDescriptorBuffersEXT") == 0) return (PFN_vkVoidFunction)rm_CmdBindDescriptorBuffersEXT;
    if (strcmp(n, "vkCmdSetDescriptorBufferOffsetsEXT") == 0) return (PFN_vkVoidFunction)rm_CmdSetDescriptorBufferOffsetsEXT;
    if (strcmp(n, "vkCmdSetViewport") == 0) return (PFN_vkVoidFunction)rm_CmdSetViewport;
    if (strcmp(n, "vkCmdSetScissor") == 0) return (PFN_vkVoidFunction)rm_CmdSetScissor;
    if (strcmp(n, "vkCmdBindVertexBuffers") == 0) return (PFN_vkVoidFunction)rm_CmdBindVertexBuffers;
    if (strcmp(n, "vkCmdBindIndexBuffer") == 0) return (PFN_vkVoidFunction)rm_CmdBindIndexBuffer;
    if (strcmp(n, "vkCmdBeginDebugUtilsLabelEXT") == 0) return (PFN_vkVoidFunction)rm_CmdBeginDebugUtilsLabelEXT;
    if (strcmp(n, "vkCmdEndDebugUtilsLabelEXT") == 0) return (PFN_vkVoidFunction)rm_CmdEndDebugUtilsLabelEXT;
    if (strcmp(n, "vkCmdBeginQuery") == 0) return (PFN_vkVoidFunction)rm_CmdBeginQuery;
    if (strcmp(n, "vkCmdEndQuery") == 0) return (PFN_vkVoidFunction)rm_CmdEndQuery;
    if (strcmp(n, "vkCmdBeginQueryIndexedEXT") == 0) return (PFN_vkVoidFunction)rm_CmdBeginQueryIndexedEXT;
    if (strcmp(n, "vkCmdEndQueryIndexedEXT") == 0) return (PFN_vkVoidFunction)rm_CmdEndQueryIndexedEXT;
    if (strcmp(n, "vkCmdBeginConditionalRenderingEXT") == 0) return (PFN_vkVoidFunction)rm_CmdBeginConditionalRenderingEXT;
    if (strcmp(n, "vkCmdEndConditionalRenderingEXT") == 0) return (PFN_vkVoidFunction)rm_CmdEndConditionalRenderingEXT;
    if (strcmp(n, "vkCmdSetCullMode") == 0) return (PFN_vkVoidFunction)rm_CmdSetCullMode;
    if (strcmp(n, "vkCmdSetFrontFace") == 0) return (PFN_vkVoidFunction)rm_CmdSetFrontFace;
    if (strcmp(n, "vkCmdSetDepthTestEnable") == 0) return (PFN_vkVoidFunction)rm_CmdSetDepthTestEnable;
    if (strcmp(n, "vkCmdSetDepthCompareOp") == 0) return (PFN_vkVoidFunction)rm_CmdSetDepthCompareOp;
    if (strcmp(n, "vkCmdSetStencilCompareMask") == 0) return (PFN_vkVoidFunction)rm_CmdSetStencilCompareMask;
    if (strcmp(n, "vkCmdSetStencilOp") == 0) return (PFN_vkVoidFunction)rm_CmdSetStencilOp;
    if (strcmp(n, "vkCmdSetPolygonModeEXT") == 0) return (PFN_vkVoidFunction)rm_CmdSetPolygonModeEXT;
    if (strcmp(n, "vkCmdSetColorWriteMaskEXT") == 0) return (PFN_vkVoidFunction)rm_CmdSetColorWriteMaskEXT;
    if (strcmp(n, "vkCmdBindTransformFeedbackBuffersEXT") == 0) return (PFN_vkVoidFunction)rm_CmdBindTransformFeedbackBuffersEXT;
    if (strcmp(n, "vkCmdBeginTransformFeedbackEXT") == 0) return (PFN_vkVoidFunction)rm_CmdBeginTransformFeedbackEXT;
    if (strcmp(n, "vkCmdEndTransformFeedbackEXT") == 0) return (PFN_vkVoidFunction)rm_CmdEndTransformFeedbackEXT;
    if (strcmp(n, "vkCmdDrawIndirectByteCountEXT") == 0) return (PFN_vkVoidFunction)rm_CmdDrawIndirectByteCountEXT;
    if (strcmp(n, "vkCmdTraceRaysKHR") == 0) return (PFN_vkVoidFunction)rm_CmdTraceRaysKHR;
    if (strcmp(n, "vkCmdPushDescriptorSetWithTemplateKHR") == 0) return (PFN_vkVoidFunction)rm_CmdPushDescriptorSetWithTemplateKHR;
    if (strcmp(n, "vkCmdPushDescriptorSetKHR") == 0) return (PFN_vkVoidFunction)rm_CmdPushDescriptorSetKHR;
    if (strcmp(n, "vkCmdPushConstants") == 0) return (PFN_vkVoidFunction)rm_CmdPushConstants;
    if (strcmp(n, "vkCmdPushConstants2") == 0) return (PFN_vkVoidFunction)rm_CmdPushConstants2;
    if (strcmp(n, "vkCmdPushConstants2KHR") == 0) return (PFN_vkVoidFunction)rm_CmdPushConstants2;
    if (strcmp(n, "vkCmdPushDataEXT") == 0) return (PFN_vkVoidFunction)rm_CmdPushDataEXT;
    if (strcmp(n, "vkCmdDispatch") == 0) return (PFN_vkVoidFunction)rm_CmdDispatch;
    if (strcmp(n, "vkCmdPipelineBarrier") == 0) return (PFN_vkVoidFunction)rm_CmdPipelineBarrier;
    if (strcmp(n, "vkCmdPipelineBarrier2") == 0) return (PFN_vkVoidFunction)rm_CmdPipelineBarrier2;
    if (strcmp(n, "vkCmdFillBuffer") == 0) return (PFN_vkVoidFunction)rm_CmdFillBuffer;
    if (strcmp(n, "vkCmdUpdateBuffer") == 0) return (PFN_vkVoidFunction)rm_CmdUpdateBuffer;
    if (strcmp(n, "vkCmdSetEvent") == 0) return (PFN_vkVoidFunction)rm_CmdSetEvent;
    if (strcmp(n, "vkCmdExecuteCommands") == 0) return (PFN_vkVoidFunction)rm_CmdExecuteCommands;
    if (strcmp(n, "vkGetSemaphoreFdKHR") == 0) return (PFN_vkVoidFunction)rm_GetSemaphoreFdKHR;
    if (strcmp(n, "vkImportSemaphoreFdKHR") == 0) return (PFN_vkVoidFunction)rm_ImportSemaphoreFdKHR;
    if (strcmp(n, "vkQueueSubmit") == 0) return (PFN_vkVoidFunction)rm_QueueSubmit;
    if (strcmp(n, "vkQueueSubmit2") == 0) return (PFN_vkVoidFunction)rm_QueueSubmit2;
    return NULL;
}

static int hook_exec_sync(void *u, uint32_t bank_idx, int in_fd, int *out_fd) {
    (void)u; (void)bank_idx; (void)in_fd;
    g_rm.sync_exec_calls++;
    if (g_rm.exec_sync_rc != 0) {
        return g_rm.exec_sync_rc;
    }
    *out_fd = dup(0);
    return (*out_fd >= 0) ? 0 : -EMFILE;
}
static int hook_exec_timeline(void *u, uint32_t bank_idx, uint32_t ws, uint64_t wp, uint32_t ss, uint64_t sp) {
    (void)u;
    uint32_t i = g_rm.timeline_exec_calls++;
    if (i < 16U) {
        g_rm.timeline_banks[i] = bank_idx;
        if (i < 8U) {
            g_rm.timeline_wait_syncobjs[i] = ws;
            g_rm.timeline_sig_syncobjs[i] = ss;
        }
        g_rm.timeline_wait_pts[i] = wp;
        g_rm.timeline_sig_pts[i] = sp;
    }
    return g_rm.exec_timeline_rc;
}
static int hook_timeline_wait(void *u, uint32_t so, uint64_t pt, int tmo) {
    (void)u; (void)so; (void)pt; (void)tmo;
    return g_rm.timeline_wait_rc;
}
static bool hook_check_wedged(void *u) { (void)u; return g_rm.wedged; }

static const AneRuntimeHooks g_rm_hooks = {
    .exec_sync_bank = hook_exec_sync,
    .exec_timeline = hook_exec_timeline,
    .timeline_wait_and_check = hook_timeline_wait,
    .check_wedged = hook_check_wedged,
    .user = NULL,
};

static DeviceData *setup_rich_mock_device(
    bool use_timeline, uint32_t banks,
    VkInstance *out_inst, VkDevice *out_dev, VkQueue *out_q, VkCommandPool *out_pool)
{
    memset(&g_rm, 0, sizeof(g_rm));

    VkLayerInstanceLink il = { .pfnNextGetInstanceProcAddr = rm_gipa };
    VkLayerInstanceCreateInfo lici = {
        .sType = VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO,
        .function = VK_LAYER_LINK_INFO,
        .u.pLayerInfo = &il,
    };
    VkInstanceCreateInfo ici = { .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pNext = &lici };
    PFN_vkCreateInstance pfn_ci = (PFN_vkCreateInstance)vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkCreateInstance");
    PFN_vkEnumeratePhysicalDevices pfn_epd = (PFN_vkEnumeratePhysicalDevices)vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkEnumeratePhysicalDevices");
    PFN_vkCreateDevice pfn_cd = (PFN_vkCreateDevice)vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkCreateDevice");

    pfn_ci(&ici, NULL, out_inst);
    uint32_t pdc = 1U;
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    pfn_epd(*out_inst, &pdc, &pd);

    VkLayerDeviceLink dl = { .pfnNextGetInstanceProcAddr = rm_gipa, .pfnNextGetDeviceProcAddr = rm_gdpa };
    VkLayerDeviceCreateInfo ldci = {
        .sType = VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO,
        .function = VK_LAYER_LINK_INFO,
        .u.pLayerInfo = &dl,
    };
    VkDeviceCreateInfo dci = { .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &ldci };
    pfn_cd(pd, &dci, NULL, out_dev);

    PFN_vkGetDeviceQueue pfn_gdq = (PFN_vkGetDeviceQueue)vkGetDeviceProcAddr(*out_dev, "vkGetDeviceQueue");
    PFN_vkCreateCommandPool pfn_ccp = (PFN_vkCreateCommandPool)vkGetDeviceProcAddr(*out_dev, "vkCreateCommandPool");
    pfn_gdq(*out_dev, 0U, 0U, out_q);
    VkCommandPoolCreateInfo cpci = { .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
    pfn_ccp(*out_dev, &cpci, NULL, out_pool);

    /* Prime internal layer state as an active pre-loaded ANE program for deterministic host testing */
    DeviceData *dd = layer_find_device(vk_dispatch_key(*out_dev));
    dd->interop_ready = true;
    dd->sync_fd_supported = true;
    dd->opaque_timeline_supported = use_timeline;
    dd->ane.pipelines_ready = true;
    dd->ane.pl_pack = (VkPipelineLayout)(uintptr_t)0x9001ULL;
    dd->ane.pl_unpack = (VkPipelineLayout)(uintptr_t)0x9002ULL;
    dd->ane.pipe_pack = (VkPipeline)(uintptr_t)0x9101ULL;
    dd->ane.pipe_unpack = (VkPipeline)(uintptr_t)0x9102ULL;
    for (uint32_t i = 0; i < ANE_FRAME_SLOTS; ++i) {
        dd->ane.slots[i].ds_pack = (VkDescriptorSet)(uintptr_t)(0xA000ULL + i);
        dd->ane.slots[i].ds_unpack = (VkDescriptorSet)(uintptr_t)(0xA100ULL + i);
        dd->ane.slots[i].sem_gpu_to_ane = (VkSemaphore)(uintptr_t)(0xB000ULL + i);
        dd->ane.slots[i].sem_ane_to_gpu = (VkSemaphore)(uintptr_t)(0xB100ULL + i);
        dd->ane.slots[i].recycle_fence = (VkFence)(uintptr_t)(0xC000ULL + i);
    }
    dd->ane.program_loaded = true;
    dd->ane.program_generation = 7ULL;
    dd->ane.loaded_mode = FSR4_ANE_MODE_PURE_ANE;
    dd->ane.loaded_grid_w = 960U;
    dd->ane.loaded_grid_h = 540U;
    dd->ane.loaded_ane_in_c = 28U;
    dd->ane.loaded_ane_out_c = 32U;
    dd->ane.bank_count = banks;
    dd->ane.kernel_max_banks = banks;
    for (uint32_t b = 0; b < banks; ++b) {
        dd->ane.banks[b].in_gpu.buffer = (VkBuffer)(uintptr_t)(0xD000ULL + b);
        dd->ane.banks[b].in_gpu.memory = (VkDeviceMemory)(uintptr_t)(0xE000ULL + b);
        dd->ane.banks[b].in_gpu.valid = true;
        dd->ane.banks[b].out_gpu.buffer = (VkBuffer)(uintptr_t)(0xD100ULL + b);
        dd->ane.banks[b].out_gpu.memory = (VkDeviceMemory)(uintptr_t)(0xE100ULL + b);
        dd->ane.banks[b].out_gpu.valid = true;
    }
    dd->ane.prog.bank_count = banks;
    dd->ane.prog.surface_count = 2U;
    dd->ane.prog.in_surface_index = 0;
    dd->ane.prog.out_surface_index = 1;
    dd->ane.prog.surfaces[0].layout.valid = true;
    dd->ane.prog.surfaces[0].layout.row_stride_bytes = 2048ULL;
    dd->ane.prog.surfaces[0].layout.plane_stride_bytes = 540ULL * 2048ULL + 4096ULL;
    dd->ane.prog.surfaces[1].layout.valid = true;
    dd->ane.prog.surfaces[1].layout.row_stride_bytes = 2112ULL;
    dd->ane.prog.surfaces[1].layout.plane_stride_bytes = 540ULL * 2112ULL + 8192ULL;
    ane_tracker_init(&dd->ane.prog.tracker, 2U, 2000, NULL);
    dd->ane.prog.hooks = &g_rm_hooks;

    if (use_timeline) {
        dd->ane.use_timeline = true;
        dd->ane.tl_gpu_to_ane = (VkSemaphore)(uintptr_t)0xF001ULL;
        dd->ane.tl_ane_to_gpu = (VkSemaphore)(uintptr_t)0xF002ULL;
        dd->ane.ane_wait_syncobj = 11U;
        dd->ane.ane_signal_syncobj = 12U;
    }
    return dd;
}

static void record_valid_sentinel(VkDevice dev, VkCommandBuffer cmd, uint32_t frame_idx) {
    PFN_vkCmdPushDescriptorSetKHR pfn_pds =
        (PFN_vkCmdPushDescriptorSetKHR)vkGetDeviceProcAddr(dev, "vkCmdPushDescriptorSetKHR");
    PFN_vkCmdPushConstants pfn_pc =
        (PFN_vkCmdPushConstants)vkGetDeviceProcAddr(dev, "vkCmdPushConstants");
    PFN_vkCmdDispatch pfn_disp =
        (PFN_vkCmdDispatch)vkGetDeviceProcAddr(dev, "vkCmdDispatch");

    VkDescriptorImageInfo in0 = { .imageView = (VkImageView)(uintptr_t)0x101ULL, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
    VkDescriptorImageInfo in1 = { .imageView = (VkImageView)(uintptr_t)0x102ULL, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
    VkDescriptorImageInfo out0 = { .imageView = (VkImageView)(uintptr_t)0x201ULL, .imageLayout = VK_IMAGE_LAYOUT_GENERAL };
    VkDescriptorImageInfo out1 = { .imageView = (VkImageView)(uintptr_t)0x202ULL, .imageLayout = VK_IMAGE_LAYOUT_GENERAL };
    VkWriteDescriptorSet ws[4];
    memset(ws, 0, sizeof(ws));
    ws[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; ws[0].dstBinding = 0U; ws[0].descriptorCount = 1U; ws[0].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE; ws[0].pImageInfo = &in0;
    ws[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; ws[1].dstBinding = 1U; ws[1].descriptorCount = 1U; ws[1].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE; ws[1].pImageInfo = &in1;
    ws[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; ws[2].dstBinding = 2U; ws[2].descriptorCount = 1U; ws[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE; ws[2].pImageInfo = &out0;
    ws[3].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; ws[3].dstBinding = 3U; ws[3].descriptorCount = 1U; ws[3].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE; ws[3].pImageInfo = &out1;
    pfn_pds(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, VK_NULL_HANDLE, 0U, 4U, ws);

    Fsr4AneSentinelHeader hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.mode = FSR4_ANE_MODE_PURE_ANE;
    hdr.width = 1920U;
    hdr.height = 1080U;
    hdr.in_channels = 7U;
    hdr.out_channels = 8U;
    hdr.out_binding_base = 2U;
    hdr.frame_index = frame_idx;
    fsr4_ane_header_finalize(&hdr);

    pfn_pc(cmd, VK_NULL_HANDLE, VK_SHADER_STAGE_COMPUTE_BIT, 0U, sizeof(hdr), &hdr);
    pfn_disp(cmd, 1U, 1U, 1U);
}

static void test_c2_after_sentinel_has_prior_and_secondary_m6(void) {
    VkInstance inst = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue q = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    DeviceData *dd = setup_rich_mock_device(false, 1U, &inst, &dev, &q, &pool);

    PFN_vkAllocateCommandBuffers pfn_acb = (PFN_vkAllocateCommandBuffers)vkGetDeviceProcAddr(dev, "vkAllocateCommandBuffers");
    PFN_vkBeginCommandBuffer pfn_bcb = (PFN_vkBeginCommandBuffer)vkGetDeviceProcAddr(dev, "vkBeginCommandBuffer");
    PFN_vkEndCommandBuffer pfn_ecb = (PFN_vkEndCommandBuffer)vkGetDeviceProcAddr(dev, "vkEndCommandBuffer");
    PFN_vkCmdPipelineBarrier pfn_bar = (PFN_vkCmdPipelineBarrier)vkGetDeviceProcAddr(dev, "vkCmdPipelineBarrier");
    PFN_vkCmdBeginQuery pfn_bq = (PFN_vkCmdBeginQuery)vkGetDeviceProcAddr(dev, "vkCmdBeginQuery");
    PFN_vkCmdEndQuery pfn_eq = (PFN_vkCmdEndQuery)vkGetDeviceProcAddr(dev, "vkCmdEndQuery");
    PFN_vkCmdFillBuffer pfn_fill = (PFN_vkCmdFillBuffer)vkGetDeviceProcAddr(dev, "vkCmdFillBuffer");
    PFN_vkCmdSetEvent pfn_ev = (PFN_vkCmdSetEvent)vkGetDeviceProcAddr(dev, "vkCmdSetEvent");
    PFN_vkQueueSubmit pfn_sub = (PFN_vkQueueSubmit)vkGetDeviceProcAddr(dev, "vkQueueSubmit");
    PFN_vkDestroyDevice pfn_dd = (PFN_vkDestroyDevice)vkGetDeviceProcAddr(dev, "vkDestroyDevice");
    PFN_vkDestroyInstance pfn_di = (PFN_vkDestroyInstance)vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkDestroyInstance");

    /* 1. M6: Secondary command buffer must pass through immediately */
    VkCommandBuffer sec_cmd = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = pool,
        .level = VK_COMMAND_BUFFER_LEVEL_SECONDARY,
        .commandBufferCount = 1U,
    };
    CHECK(pfn_acb(dev, &cbai, &sec_cmd) == VK_SUCCESS);
    VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    CHECK(pfn_bcb(sec_cmd, &bi) == VK_SUCCESS);
    record_valid_sentinel(dev, sec_cmd, 1U);
    CHECK(g_rm.dispatch_calls == 1U); /* Forwarded untouched! */
    TrackedCommandBuffer *sec_tb = layer_find_cmd_buf(sec_cmd);
    CHECK(sec_tb && !sec_tb->reset.has_sentinel);

    /* 2. Open query blocks mid-cmdbuf split -> after_sentinel forces clean unsplit passthrough */
    VkCommandBuffer pri_cmd = VK_NULL_HANDLE;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    CHECK(pfn_acb(dev, &cbai, &pri_cmd) == VK_SUCCESS);
    CHECK(pfn_bcb(pri_cmd, &bi) == VK_SUCCESS);
    pfn_bar(pri_cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0, 0, NULL, 0, NULL, 0, NULL);
    pfn_bq(pri_cmd, (VkQueryPool)(uintptr_t)0x900ULL, 0U, 0U);
    TrackedCommandBuffer *pri_tb = layer_find_cmd_buf(pri_cmd);
    CHECK(pri_tb && pri_tb->reset.has_prior_cmds && pri_tb->reset.active_query_depth == 1U);
    record_valid_sentinel(dev, pri_cmd, 2U);
    CHECK(pri_tb->reset.has_sentinel && !pri_tb->reset.split_active && !pri_tb->reset.after_sentinel);
    /* M4: in_foreign must remain false at record time! */
    CHECK(!dd->ane.banks[0].in_foreign);

    /* Commands after non-splittable sentinel -> must set after_sentinel and pass through on submit */
    pfn_fill(pri_cmd, (VkBuffer)(uintptr_t)0x333ULL, 0, 16, 0);
    pfn_ev(pri_cmd, (VkEvent)(uintptr_t)0x444ULL, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
    pfn_eq(pri_cmd, (VkQueryPool)(uintptr_t)0x900ULL, 0U);
    CHECK(pfn_ecb(pri_cmd) == VK_SUCCESS);
    CHECK(pri_tb->reset.after_sentinel && pri_tb->reset.active_query_depth == 0U);

    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1U,
        .pCommandBuffers = &pri_cmd,
    };
    CHECK(pfn_sub(q, 1U, &si, (VkFence)(uintptr_t)0x777ULL) == VK_SUCCESS);
    CHECK(g_rm.submit_v1_calls == 1U);        /* Unsplit passthrough! */
    CHECK(g_rm.sync_exec_calls == 0U);        /* Zero ANE executions */
    CHECK(g_rm.last_v1_cmds[0][0] == pri_cmd);

    pfn_dd(dev, NULL);
    pfn_di(inst, NULL);
}

static void test_h2_gen_mismatch_slots_m4_m5_and_preserve_cmdbuf(void) {
    VkInstance inst = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue q = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    DeviceData *dd = setup_rich_mock_device(false, 1U, &inst, &dev, &q, &pool);

    PFN_vkAllocateCommandBuffers pfn_acb = (PFN_vkAllocateCommandBuffers)vkGetDeviceProcAddr(dev, "vkAllocateCommandBuffers");
    PFN_vkBeginCommandBuffer pfn_bcb = (PFN_vkBeginCommandBuffer)vkGetDeviceProcAddr(dev, "vkBeginCommandBuffer");
    PFN_vkQueueSubmit pfn_sub = (PFN_vkQueueSubmit)vkGetDeviceProcAddr(dev, "vkQueueSubmit");
    PFN_vkDestroyDevice pfn_dd = (PFN_vkDestroyDevice)vkGetDeviceProcAddr(dev, "vkDestroyDevice");
    PFN_vkDestroyInstance pfn_di = (PFN_vkDestroyInstance)vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkDestroyInstance");

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1U,
    };
    CHECK(pfn_acb(dev, &cbai, &cmd) == VK_SUCCESS);
    VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };

    /* Submit 2 frames -> verify C2 game cmdbuf preserved + H2 distinct frame slots + M4/M5 */
    for (uint32_t f = 0; f < 2U; ++f) {
        CHECK(pfn_bcb(cmd, &bi) == VK_SUCCESS);
        record_valid_sentinel(dev, cmd, f);
        VkSubmitInfo si = {
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1U,
            .pCommandBuffers = &cmd,
        };
        CHECK(pfn_sub(q, 1U, &si, (VkFence)(uintptr_t)(0x800ULL + f)) == VK_SUCCESS);
    }

    /* Stage 1 submits [game_cmd, cmd_pack] -> commandBufferCount == 2, cmds[0] == game_cmd! */
    CHECK(g_rm.last_v1_cmd_counts[0] == 2U);
    CHECK(g_rm.last_v1_cmds[0][0] == cmd);
    CHECK(g_rm.last_v1_cmds[0][1] == dd->ane.slots[0].cmd_pack);
    /* M4: SAMPLED_IMAGE + SHADER_READ_ONLY_OPTIMAL + ALL_COMMANDS post-unpack barrier + submit-time in_foreign */
    CHECK(g_rm.last_pack_img0_type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE);
    CHECK(g_rm.last_pack_img0_layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    CHECK(g_rm.saw_all_commands_post_unpack_barrier);
    CHECK(dd->ane.banks[0].in_foreign == true);
    /* H2: Per-frame-slot distinct descriptor sets rotated */
    CHECK(g_rm.pack_set_use_count == 2U);
    CHECK(g_rm.pack_sets_used[0] != g_rm.pack_sets_used[1]);
    /* M5: Exact HWX strides propagated to pack and unpack push constants */
    CHECK(g_rm.last_pack_row_stride_u32 == 2048U / 4U);
    CHECK(g_rm.last_pack_plane_stride_u32 == (540U * 2048U + 4096U) / 4U);
    CHECK(g_rm.last_unpack_row_stride_u32 == 2112U / 4U);
    CHECK(g_rm.last_unpack_plane_stride_u32 == (540U * 2112U + 8192U) / 4U);

    /* H2: program_generation mismatch at submit time passes through safely */
    CHECK(pfn_bcb(cmd, &bi) == VK_SUCCESS);
    record_valid_sentinel(dev, cmd, 99U);
    dd->ane.program_generation++;
    uint32_t execs_before = g_rm.sync_exec_calls;
    uint32_t subs_before = g_rm.submit_v1_calls;
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1U,
        .pCommandBuffers = &cmd,
    };
    CHECK(pfn_sub(q, 1U, &si, (VkFence)(uintptr_t)0x999ULL) == VK_SUCCESS);
    CHECK(g_rm.sync_exec_calls == execs_before);       /* Skipped ANE! */
    CHECK(g_rm.submit_v1_calls == subs_before + 1U);   /* Single passthrough submit */
    CHECK(g_rm.last_v1_cmds[subs_before][0] == cmd);
    CHECK(g_rm.last_v1_fences[subs_before] == (VkFence)(uintptr_t)0x999ULL);

    pfn_dd(dev, NULL);
    pfn_di(inst, NULL);
}

static void test_h3_m1_failure_recovery_and_m2_quarantine_cleanup(void) {
    VkInstance inst = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue q = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    DeviceData *dd = setup_rich_mock_device(false, 1U, &inst, &dev, &q, &pool);

    PFN_vkAllocateCommandBuffers pfn_acb = (PFN_vkAllocateCommandBuffers)vkGetDeviceProcAddr(dev, "vkAllocateCommandBuffers");
    PFN_vkBeginCommandBuffer pfn_bcb = (PFN_vkBeginCommandBuffer)vkGetDeviceProcAddr(dev, "vkBeginCommandBuffer");
    PFN_vkQueueSubmit pfn_sub = (PFN_vkQueueSubmit)vkGetDeviceProcAddr(dev, "vkQueueSubmit");
    PFN_vkDestroyDevice pfn_dd = (PFN_vkDestroyDevice)vkGetDeviceProcAddr(dev, "vkDestroyDevice");
    PFN_vkDestroyInstance pfn_di = (PFN_vkDestroyInstance)vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkDestroyInstance");

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1U,
    };
    CHECK(pfn_acb(dev, &cbai, &cmd) == VK_SUCCESS);
    VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };

    VkProtectedSubmitInfo prot = { .sType = VK_STRUCTURE_TYPE_PROTECTED_SUBMIT_INFO, .protectedSubmit = VK_FALSE };
    VkSemaphore caller_sig = (VkSemaphore)(uintptr_t)0x5555ULL;
    VkFence caller_fence = (VkFence)(uintptr_t)0x6666ULL;

    /* 1. Pre-Stage-1 failure -> never VK_ERROR_DEVICE_LOST; falls through cleanly with pNext + fence */
    CHECK(pfn_bcb(cmd, &bi) == VK_SUCCESS);
    record_valid_sentinel(dev, cmd, 1U);
    g_rm.fail_begin_internal_cmd = true;
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .pNext = &prot,
        .commandBufferCount = 1U,
        .pCommandBuffers = &cmd,
        .signalSemaphoreCount = 1U,
        .pSignalSemaphores = &caller_sig,
    };
    CHECK(pfn_sub(q, 1U, &si, caller_fence) == VK_SUCCESS);
    CHECK(g_rm.submit_v1_calls == 1U);
    CHECK(g_rm.last_v1_fences[0] == caller_fence);
    CHECK(g_rm.last_v1_pnext[0] == &prot);
    g_rm.fail_begin_internal_cmd = false;

    /* 2. Post-Stage-1 GetSemaphoreFdKHR failure -> drains sem_gpu_to_ane + foreign acquire + signals caller */
    g_rm.submit_v1_calls = 0U;
    CHECK(pfn_bcb(cmd, &bi) == VK_SUCCESS);
    record_valid_sentinel(dev, cmd, 2U);
    g_rm.fail_get_sem_fd = true;
    CHECK(pfn_sub(q, 1U, &si, caller_fence) == VK_SUCCESS);
    CHECK(g_rm.submit_v1_calls == 2U); /* Stage 1 + recovery s_err (NOT Stage 3!) */
    CHECK(g_rm.last_v1_wait_sem_counts[1] == 1U);
    CHECK(g_rm.last_v1_wait_sems[1] == dd->ane.slots[1].sem_gpu_to_ane); /* Drained unconsumed sem! */
    CHECK(g_rm.last_v1_cmds[1][0] == dd->ane.slots[1].cmd_drain);        /* Foreign acquire! */
    CHECK(g_rm.last_v1_sig_sems[1] == caller_sig);
    CHECK(g_rm.last_v1_fences[1] == caller_fence);
    CHECK(g_rm.last_v1_pnext[1] == &prot);
    g_rm.fail_get_sem_fd = false;

    /* 3. Post-Stage-1 ANE -EIO -> immediate quarantine, no Stage 3, and clean destroy on vkDestroyDevice */
    g_rm.submit_v1_calls = 0U;
    CHECK(pfn_bcb(cmd, &bi) == VK_SUCCESS);
    record_valid_sentinel(dev, cmd, 3U);
    g_rm.exec_sync_rc = -EIO;
    CHECK(pfn_sub(q, 1U, &si, caller_fence) == VK_SUCCESS);
    CHECK(atomic_load(&dd->ane.session_quarantined) == true);
    CHECK(g_rm.submit_v1_calls == 2U); /* Stage 1 + recovery s_err */
    CHECK(g_rm.last_v1_cmds[1][0] != dd->ane.slots[2].cmd_unpack); /* Never queued Stage 3! */
    CHECK(g_rm.last_v1_fences[1] == caller_fence);

    /* M2 inverted cleanup fix: quarantined buffers MUST be destroyed after vkDeviceWaitIdle */
    g_rm.destroy_buffer_calls = 0U;
    g_rm.free_memory_calls = 0U;
    g_rm.device_wait_idle_calls = 0U;
    pfn_dd(dev, NULL);
    CHECK(g_rm.device_wait_idle_calls == 1U);
    CHECK(g_rm.destroy_buffer_calls == 2U); /* Both quarantined_in_gpu and quarantined_out_gpu! */
    CHECK(g_rm.free_memory_calls == 2U);
    pfn_di(inst, NULL);
}

static void test_m3_abi_v33_timeline_multibank(void) {
    VkInstance inst = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue q = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    DeviceData *dd = setup_rich_mock_device(true, 2U, &inst, &dev, &q, &pool);

    PFN_vkAllocateCommandBuffers pfn_acb = (PFN_vkAllocateCommandBuffers)vkGetDeviceProcAddr(dev, "vkAllocateCommandBuffers");
    PFN_vkBeginCommandBuffer pfn_bcb = (PFN_vkBeginCommandBuffer)vkGetDeviceProcAddr(dev, "vkBeginCommandBuffer");
    PFN_vkQueueSubmit pfn_sub1 = (PFN_vkQueueSubmit)vkGetDeviceProcAddr(dev, "vkQueueSubmit");
    PFN_vkQueueSubmit2 pfn_sub2 = (PFN_vkQueueSubmit2)vkGetDeviceProcAddr(dev, "vkQueueSubmit2");
    PFN_vkDestroyDevice pfn_dd = (PFN_vkDestroyDevice)vkGetDeviceProcAddr(dev, "vkDestroyDevice");
    PFN_vkDestroyInstance pfn_di = (PFN_vkDestroyInstance)vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkDestroyInstance");

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1U,
    };
    CHECK(pfn_acb(dev, &cbai, &cmd) == VK_SUCCESS);
    VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };

    /* Frame 1 & 2 via vkQueueSubmit (v1) + Frame 3 via vkQueueSubmit2 (v2) */
    VkProtectedSubmitInfo prot = { .sType = VK_STRUCTURE_TYPE_PROTECTED_SUBMIT_INFO };
    for (uint32_t f = 0; f < 2U; ++f) {
        CHECK(pfn_bcb(cmd, &bi) == VK_SUCCESS);
        record_valid_sentinel(dev, cmd, f);
        VkSubmitInfo si = {
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .pNext = &prot,
            .commandBufferCount = 1U,
            .pCommandBuffers = &cmd,
        };
        CHECK(pfn_sub1(q, 1U, &si, (VkFence)(uintptr_t)(0x700ULL + f)) == VK_SUCCESS);
    }

    CHECK(pfn_bcb(cmd, &bi) == VK_SUCCESS);
    record_valid_sentinel(dev, cmd, 2U);
    VkCommandBufferSubmitInfo cbsi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
        .commandBuffer = cmd,
    };
    VkSubmitInfo2 si2 = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
        .pNext = &prot,
        .commandBufferInfoCount = 1U,
        .pCommandBufferInfos = &cbsi,
    };
    CHECK(pfn_sub2(q, 1U, &si2, (VkFence)(uintptr_t)0x702ULL) == VK_SUCCESS);

    /* Zero per-frame SYNC_FD churn on ABI v3.3 timeline path! */
    CHECK(g_rm.get_sem_fd_calls == 0U);
    CHECK(g_rm.import_sem_fd_calls == 0U);
    CHECK(g_rm.timeline_exec_calls == 3U);
    CHECK(g_rm.timeline_banks[0] == 0U);
    CHECK(g_rm.timeline_banks[1] == 1U);
    CHECK(g_rm.timeline_banks[2] == 0U);
    CHECK(g_rm.timeline_wait_pts[0] == 1ULL && g_rm.timeline_sig_pts[0] == 1ULL);
    CHECK(g_rm.timeline_wait_pts[1] == 2ULL && g_rm.timeline_sig_pts[1] == 2ULL);
    CHECK(g_rm.timeline_wait_pts[2] == 3ULL && g_rm.timeline_sig_pts[2] == 3ULL);
    /* Verify v1 timeline points and v2 pNext + timeline points */
    CHECK(g_rm.last_v1_tl_sig_val[0] == 1ULL);
    CHECK(g_rm.last_v1_tl_wait_val[1] == 1ULL);
    CHECK(g_rm.last_v2_pnext[0] == &prot);
    CHECK(g_rm.last_v2_tl_sig_val[0] == 3ULL);
    CHECK(g_rm.last_v2_tl_wait_val[1] == 3ULL);
    CHECK(g_rm.last_v2_fences[1] == (VkFence)(uintptr_t)0x702ULL);

    /* Frame 4: timeline -EIO -> immediate quarantine, no Stage 3, signals caller fence */
    CHECK(pfn_bcb(cmd, &bi) == VK_SUCCESS);
    record_valid_sentinel(dev, cmd, 3U);
    g_rm.exec_timeline_rc = -EIO;
    uint32_t v2_before = g_rm.submit_v2_calls;
    CHECK(pfn_sub2(q, 1U, &si2, (VkFence)(uintptr_t)0x703ULL) == VK_SUCCESS);
    CHECK(atomic_load(&dd->ane.session_quarantined) == true);
    CHECK(g_rm.submit_v2_calls == v2_before + 2U);
    CHECK(g_rm.last_v2_fences[v2_before + 1U] == (VkFence)(uintptr_t)0x703ULL);

    pfn_dd(dev, NULL);
    pfn_di(inst, NULL);
}

static void test_push_offset24_and_push_constants2(void) {
    VkInstance inst = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue q = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    (void)setup_rich_mock_device(false, 1U, &inst, &dev, &q, &pool);

    PFN_vkAllocateCommandBuffers pfn_acb = (PFN_vkAllocateCommandBuffers)vkGetDeviceProcAddr(dev, "vkAllocateCommandBuffers");
    PFN_vkBeginCommandBuffer pfn_bcb = (PFN_vkBeginCommandBuffer)vkGetDeviceProcAddr(dev, "vkBeginCommandBuffer");
    PFN_vkCmdPushDescriptorSetKHR pfn_pds = (PFN_vkCmdPushDescriptorSetKHR)vkGetDeviceProcAddr(dev, "vkCmdPushDescriptorSetKHR");
    PFN_vkCmdPushConstants pfn_pc = (PFN_vkCmdPushConstants)vkGetDeviceProcAddr(dev, "vkCmdPushConstants");
    PFN_vkCmdPushConstants2 pfn_pc2 = (PFN_vkCmdPushConstants2)vkGetDeviceProcAddr(dev, "vkCmdPushConstants2");
    PFN_vkCmdPushConstants2KHR pfn_pc2khr = (PFN_vkCmdPushConstants2KHR)vkGetDeviceProcAddr(dev, "vkCmdPushConstants2KHR");
    PFN_vkCmdDispatch pfn_disp = (PFN_vkCmdDispatch)vkGetDeviceProcAddr(dev, "vkCmdDispatch");
    PFN_vkQueueSubmit pfn_sub = (PFN_vkQueueSubmit)vkGetDeviceProcAddr(dev, "vkQueueSubmit");
    PFN_vkDestroyDevice pfn_dd = (PFN_vkDestroyDevice)vkGetDeviceProcAddr(dev, "vkDestroyDevice");
    PFN_vkDestroyInstance pfn_di = (PFN_vkDestroyInstance)vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkDestroyInstance");

    CHECK(pfn_pc2 != NULL);
    CHECK(pfn_pc2khr != NULL);

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1U,
    };
    CHECK(pfn_acb(dev, &cbai, &cmd) == VK_SUCCESS);
    VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };

    VkDescriptorImageInfo in0 = { .imageView = (VkImageView)(uintptr_t)0x101ULL, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
    VkDescriptorImageInfo in1 = { .imageView = (VkImageView)(uintptr_t)0x102ULL, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
    VkDescriptorImageInfo out0 = { .imageView = (VkImageView)(uintptr_t)0x201ULL, .imageLayout = VK_IMAGE_LAYOUT_GENERAL };
    VkDescriptorImageInfo out1 = { .imageView = (VkImageView)(uintptr_t)0x202ULL, .imageLayout = VK_IMAGE_LAYOUT_GENERAL };
    VkWriteDescriptorSet ws[4];
    memset(ws, 0, sizeof(ws));
    ws[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; ws[0].dstBinding = 0U; ws[0].descriptorCount = 1U; ws[0].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE; ws[0].pImageInfo = &in0;
    ws[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; ws[1].dstBinding = 1U; ws[1].descriptorCount = 1U; ws[1].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE; ws[1].pImageInfo = &in1;
    ws[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; ws[2].dstBinding = 2U; ws[2].descriptorCount = 1U; ws[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE; ws[2].pImageInfo = &out0;
    ws[3].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; ws[3].dstBinding = 3U; ws[3].descriptorCount = 1U; ws[3].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE; ws[3].pImageInfo = &out1;

    Fsr4AneSentinelHeader hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.mode = FSR4_ANE_MODE_PURE_ANE;
    hdr.width = 1920U;
    hdr.height = 1080U;
    hdr.in_channels = 7U;
    hdr.out_channels = 8U;
    hdr.out_binding_base = 2U;
    hdr.frame_index = 10U;
    fsr4_ane_header_finalize(&hdr);

    /* 1. vkd3d-proton layout: 3 root descriptor VAs (24 bytes) at offset 0, sentinel at offset 24 */
    uint64_t root_vas[3] = { 0x10000000ULL, 0x20000000ULL, 0x30000000ULL };
    CHECK(pfn_bcb(cmd, &bi) == VK_SUCCESS);
    pfn_pds(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, VK_NULL_HANDLE, 0U, 4U, ws);
    pfn_pc(cmd, VK_NULL_HANDLE, VK_SHADER_STAGE_COMPUTE_BIT, 0U, sizeof(root_vas), root_vas);
    pfn_pc(cmd, VK_NULL_HANDLE, VK_SHADER_STAGE_COMPUTE_BIT, 24U, sizeof(hdr), &hdr);
    pfn_disp(cmd, 1U, 1U, 1U);

    TrackedCommandBuffer *cb = layer_find_cmd_buf(cmd);
    CHECK(cb && cb->reset.has_sentinel && !cb->reset.after_sentinel);

    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1U,
        .pCommandBuffers = &cmd,
    };
    CHECK(pfn_sub(q, 1U, &si, (VkFence)(uintptr_t)0x901ULL) == VK_SUCCESS);
    CHECK(g_rm.sync_exec_calls == 1U);
    CHECK(g_rm.submit_v1_calls == 2U); /* Split submit! */

    /* 2. vkCmdPushConstants2KHR at offset 32 -> must also detect & split */
    hdr.frame_index = 11U;
    fsr4_ane_header_finalize(&hdr);
    CHECK(pfn_bcb(cmd, &bi) == VK_SUCCESS);
    pfn_pds(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, VK_NULL_HANDLE, 0U, 4U, ws);
    VkPushConstantsInfo pci = {
        .sType = VK_STRUCTURE_TYPE_PUSH_CONSTANTS_INFO,
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        .offset = 32U,
        .size = sizeof(hdr),
        .pValues = &hdr,
    };
    pfn_pc2khr(cmd, &pci);
    pfn_disp(cmd, 1U, 1U, 1U);
    CHECK(g_rm.push_constants2_calls == 1U);
    CHECK(cb->reset.has_sentinel && !cb->reset.after_sentinel);
    CHECK(pfn_sub(q, 1U, &si, (VkFence)(uintptr_t)0x902ULL) == VK_SUCCESS);
    CHECK(g_rm.sync_exec_calls == 2U);

    pfn_dd(dev, NULL);
    pfn_di(inst, NULL);
}

static void test_push_data_ext_and_hndl_direct_handles(void) {
    VkInstance inst = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue q = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    (void)setup_rich_mock_device(false, 1U, &inst, &dev, &q, &pool);

    PFN_vkCreateImage pfn_ci = (PFN_vkCreateImage)vkGetDeviceProcAddr(dev, "vkCreateImage");
    PFN_vkDestroyImage pfn_di_img = (PFN_vkDestroyImage)vkGetDeviceProcAddr(dev, "vkDestroyImage");
    PFN_vkAllocateCommandBuffers pfn_acb = (PFN_vkAllocateCommandBuffers)vkGetDeviceProcAddr(dev, "vkAllocateCommandBuffers");
    PFN_vkBeginCommandBuffer pfn_bcb = (PFN_vkBeginCommandBuffer)vkGetDeviceProcAddr(dev, "vkBeginCommandBuffer");
    PFN_vkCmdPushDataEXT pfn_push_data = (PFN_vkCmdPushDataEXT)vkGetDeviceProcAddr(dev, "vkCmdPushDataEXT");
    PFN_vkCmdDispatch pfn_disp = (PFN_vkCmdDispatch)vkGetDeviceProcAddr(dev, "vkCmdDispatch");
    PFN_vkQueueSubmit pfn_sub = (PFN_vkQueueSubmit)vkGetDeviceProcAddr(dev, "vkQueueSubmit");
    PFN_vkDestroyDevice pfn_dd = (PFN_vkDestroyDevice)vkGetDeviceProcAddr(dev, "vkDestroyDevice");
    PFN_vkDestroyInstance pfn_di = (PFN_vkDestroyInstance)vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkDestroyInstance");

    CHECK(pfn_ci != NULL && pfn_di_img != NULL && pfn_push_data != NULL);

    /* Create 2 input + 2 output VkImages tracked by the layer */
    VkImageCreateInfo ici;
    memset(&ici, 0, sizeof(ici));
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = VK_FORMAT_R16G16B16A16_SFLOAT;
    ici.extent.width = 1920U;
    ici.extent.height = 1080U;
    ici.extent.depth = 1U;
    ici.mipLevels = 1U;
    ici.arrayLayers = 1U;
    ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT;

    VkImage in_img0 = VK_NULL_HANDLE, in_img1 = VK_NULL_HANDLE;
    VkImage out_img0 = VK_NULL_HANDLE, out_img1 = VK_NULL_HANDLE;
    CHECK(pfn_ci(dev, &ici, NULL, &in_img0) == VK_SUCCESS);
    CHECK(pfn_ci(dev, &ici, NULL, &in_img1) == VK_SUCCESS);
    CHECK(pfn_ci(dev, &ici, NULL, &out_img0) == VK_SUCCESS);
    CHECK(pfn_ci(dev, &ici, NULL, &out_img1) == VK_SUCCESS);

    VkBuffer status_buf = (VkBuffer)(uintptr_t)0x555500ULL;
    uint32_t status_off = 4096U; /* Non-zero vkd3d-proton pool sub-allocation offset */

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1U,
    };
    CHECK(pfn_acb(dev, &cbai, &cmd) == VK_SUCCESS);
    VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };

    /* Pack 64B header + 96B HNDL ext at offset 24 via vkCmdPushDataEXT with ZERO descriptor sets bound! */
    uint8_t combined[sizeof(Fsr4AneSentinelHeader) + sizeof(Fsr4AneVkHandlesExt)];
    Fsr4AneSentinelHeader hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.mode = FSR4_ANE_MODE_PURE_ANE;
    hdr.flags = FSR4_ANE_FLAG_PROBE_ONLY;
    hdr.width = 1920U;
    hdr.height = 1080U;
    hdr.in_channels = 7U;
    hdr.out_channels = 8U;
    hdr.frame_index = 1U;
    fsr4_ane_header_finalize(&hdr);

    Fsr4AneVkHandlesExt ext;
    memset(&ext, 0, sizeof(ext));
    ext.in_vk_images[0] = (uint64_t)(uintptr_t)in_img0;
    ext.in_vk_images[1] = (uint64_t)(uintptr_t)in_img1;
    ext.out_vk_images[0] = (uint64_t)(uintptr_t)out_img0;
    ext.out_vk_images[1] = (uint64_t)(uintptr_t)out_img1;
    ext.status_vk_buffer = (uint64_t)(uintptr_t)status_buf;
    ext.status_vk_offset = status_off;
    ext.in_vk_format = 0U; /* Must resolve from vkCreateImage table! */
    ext.out_vk_format = (uint32_t)VK_FORMAT_R16G16B16A16_SFLOAT;
    fsr4_ane_handles_ext_finalize(&ext);

    /* 1. Probe with direct status_vk_buffer + offset via vkCmdPushDataEXT */
    memcpy(combined, &hdr, sizeof(hdr));
    memcpy(combined + sizeof(hdr), &ext, sizeof(ext));
    VkPushDataInfoEXT pdi;
    memset(&pdi, 0, sizeof(pdi));
    pdi.offset = 24U;
    pdi.data.address = combined;
    pdi.data.size = sizeof(combined);

    CHECK(pfn_bcb(cmd, &bi) == VK_SUCCESS);
    pfn_push_data(cmd, &pdi);
    pfn_disp(cmd, 1U, 1U, 1U);
    CHECK(g_rm.push_data_ext_calls == 1U);
    CHECK(g_rm.fill_buffer_calls == 4U); /* Status words [0..3]: caps, frame_index, checksum, LAYER_ACK */
    CHECK(g_rm.last_fill_buffer == status_buf);
    CHECK(g_rm.last_fill_offset == (VkDeviceSize)status_off);
    CHECK(g_rm.last_fill_value == FSR4_ANE_STATUS_LAYER_ACK);
    CHECK((g_rm.last_fill_words[1] & FSR4_ANE_CAP_MID_CMDBUF_SPLIT) != 0U);
    CHECK(g_rm.last_fill_words[2] == 1U);

    /* 2. Two real frames using direct VkImage handles via vkCmdPushDataEXT -> view cache hit on frame 2! */
    hdr.flags = 0U;
    for (uint32_t f = 0; f < 2U; ++f) {
        hdr.frame_index = 2U + f;
        fsr4_ane_header_finalize(&hdr);
        memcpy(combined, &hdr, sizeof(hdr));
        memcpy(combined + sizeof(hdr), &ext, sizeof(ext));

        CHECK(pfn_bcb(cmd, &bi) == VK_SUCCESS);
        pfn_push_data(cmd, &pdi);
        pfn_disp(cmd, 1U, 1U, 1U);

        VkSubmitInfo si = {
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1U,
            .pCommandBuffers = &cmd,
        };
        CHECK(pfn_sub(q, 1U, &si, (VkFence)(uintptr_t)(0x910ULL + f)) == VK_SUCCESS);
    }
    CHECK(g_rm.sync_exec_calls == 2U);
    /* 4 images -> exactly 4 cached VkImageViews created across 2 frames (0 churn on frame 2!) */
    CHECK(g_rm.create_image_view_calls == 4U);
    CHECK(g_rm.last_pack_img0_view != VK_NULL_HANDLE);
    CHECK(g_rm.last_pack_img0_layout == VK_IMAGE_LAYOUT_GENERAL); /* M1: UAV-capable direct handle layout */
    CHECK(g_rm.last_unpack_img0_view != VK_NULL_HANDLE);
    /* cmd_unpack wrote LAYER_OK + caps + frame_index to status_vk_buffer via single 16B CmdUpdateBuffer */
    CHECK(g_rm.last_update_buffer == status_buf);
    CHECK(g_rm.last_update_offset == (VkDeviceSize)status_off);
    CHECK(g_rm.last_update_size == 16U);
    CHECK(g_rm.last_update_words[0] == FSR4_ANE_STATUS_LAYER_OK);
    CHECK((g_rm.last_update_words[1] & FSR4_ANE_CAP_MID_CMDBUF_SPLIT) != 0U);
    CHECK(g_rm.last_update_words[2] == 3U);

    /* 3. vkDestroyImage cleans up its cached VkImageView immediately; vkDestroyDevice cleans the rest */
    pfn_di_img(dev, in_img0, NULL);
    CHECK(g_rm.destroy_image_view_calls == 1U);
    CHECK(g_rm.destroy_image_calls == 1U);

    pfn_dd(dev, NULL);
    CHECK(g_rm.destroy_image_view_calls == 4U); /* All 4 cached views destroyed cleanly */
    pfn_di(inst, NULL);
}

static void test_after_sentinel_non_swallow_and_status_overwrite(void) {
    VkInstance inst = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue q = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    (void)setup_rich_mock_device(false, 1U, &inst, &dev, &q, &pool);

    PFN_vkAllocateCommandBuffers pfn_acb = (PFN_vkAllocateCommandBuffers)vkGetDeviceProcAddr(dev, "vkAllocateCommandBuffers");
    PFN_vkBeginCommandBuffer pfn_bcb = (PFN_vkBeginCommandBuffer)vkGetDeviceProcAddr(dev, "vkBeginCommandBuffer");
    PFN_vkEndCommandBuffer pfn_ecb = (PFN_vkEndCommandBuffer)vkGetDeviceProcAddr(dev, "vkEndCommandBuffer");
    PFN_vkCmdPushDescriptorSetKHR pfn_pds = (PFN_vkCmdPushDescriptorSetKHR)vkGetDeviceProcAddr(dev, "vkCmdPushDescriptorSetKHR");
    PFN_vkCmdPushConstants pfn_pc = (PFN_vkCmdPushConstants)vkGetDeviceProcAddr(dev, "vkCmdPushConstants");
    PFN_vkCmdDispatch pfn_disp = (PFN_vkCmdDispatch)vkGetDeviceProcAddr(dev, "vkCmdDispatch");
    PFN_vkCmdBeginQuery pfn_bq = (PFN_vkCmdBeginQuery)vkGetDeviceProcAddr(dev, "vkCmdBeginQuery");
    PFN_vkCmdEndQuery pfn_eq = (PFN_vkCmdEndQuery)vkGetDeviceProcAddr(dev, "vkCmdEndQuery");
    PFN_vkCmdPipelineBarrier pfn_bar = (PFN_vkCmdPipelineBarrier)vkGetDeviceProcAddr(dev, "vkCmdPipelineBarrier");
    PFN_vkQueueSubmit pfn_sub = (PFN_vkQueueSubmit)vkGetDeviceProcAddr(dev, "vkQueueSubmit");
    PFN_vkDestroyDevice pfn_dd = (PFN_vkDestroyDevice)vkGetDeviceProcAddr(dev, "vkDestroyDevice");
    PFN_vkDestroyInstance pfn_di = (PFN_vkDestroyInstance)vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkDestroyInstance");

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1U,
    };
    CHECK(pfn_acb(dev, &cbai, &cmd) == VK_SUCCESS);
    VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };

    VkBuffer status_buf = (VkBuffer)(uintptr_t)0x666600ULL;
    VkDescriptorImageInfo in0 = { .imageView = (VkImageView)(uintptr_t)0x101ULL, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
    VkDescriptorImageInfo in1 = { .imageView = (VkImageView)(uintptr_t)0x102ULL, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
    VkDescriptorImageInfo out0 = { .imageView = (VkImageView)(uintptr_t)0x201ULL, .imageLayout = VK_IMAGE_LAYOUT_GENERAL };
    VkDescriptorImageInfo out1 = { .imageView = (VkImageView)(uintptr_t)0x202ULL, .imageLayout = VK_IMAGE_LAYOUT_GENERAL };
    VkDescriptorBufferInfo stat_bi = { .buffer = status_buf, .offset = 64U, .range = 16U };
    VkWriteDescriptorSet ws[5];
    memset(ws, 0, sizeof(ws));
    ws[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; ws[0].dstBinding = 0U; ws[0].descriptorCount = 1U; ws[0].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE; ws[0].pImageInfo = &in0;
    ws[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; ws[1].dstBinding = 1U; ws[1].descriptorCount = 1U; ws[1].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE; ws[1].pImageInfo = &in1;
    ws[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; ws[2].dstBinding = 2U; ws[2].descriptorCount = 1U; ws[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE; ws[2].pImageInfo = &out0;
    ws[3].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; ws[3].dstBinding = 3U; ws[3].descriptorCount = 1U; ws[3].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE; ws[3].pImageInfo = &out1;
    /* M3: Explicit protocol status binding at out_binding_base (2) + 4 = 6 */
    ws[4].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; ws[4].dstBinding = 6U; ws[4].descriptorCount = 1U; ws[4].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; ws[4].pBufferInfo = &stat_bi;

    Fsr4AneSentinelHeader hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.mode = FSR4_ANE_MODE_PURE_ANE;
    hdr.width = 1920U;
    hdr.height = 1080U;
    hdr.in_channels = 7U;
    hdr.out_channels = 8U;
    hdr.out_binding_base = 2U;
    hdr.frame_index = 1U;
    fsr4_ane_header_finalize(&hdr);

    /* Case A: open query blocks split + trailing barrier -> sentinel (1,1,1) MUST NOT be swallowed! */
    CHECK(pfn_bcb(cmd, &bi) == VK_SUCCESS);
    pfn_bq(cmd, (VkQueryPool)(uintptr_t)0x901ULL, 0U, 0U);
    pfn_pds(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, VK_NULL_HANDLE, 0U, 5U, ws);
    pfn_pc(cmd, VK_NULL_HANDLE, VK_SHADER_STAGE_COMPUTE_BIT, 0U, sizeof(hdr), &hdr);
    pfn_disp(cmd, 1U, 1U, 1U);
    CHECK(g_rm.dispatch_calls == 1U); /* Downstream (1,1,1) sentinel recorded! */
    pfn_bar(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0, 0, NULL, 0, NULL, 0, NULL);
    pfn_eq(cmd, (VkQueryPool)(uintptr_t)0x901ULL, 0U);
    CHECK(pfn_ecb(cmd) == VK_SUCCESS);

    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1U,
        .pCommandBuffers = &cmd,
    };
    CHECK(pfn_sub(q, 1U, &si, (VkFence)(uintptr_t)0x920ULL) == VK_SUCCESS);
    CHECK(g_rm.sync_exec_calls == 0U);
    CHECK(g_rm.fill_buffer_calls == 0U); /* cmd_unpack did NOT run -> sentinel shader's 0xDEAD0001 persists! */
    CHECK(g_rm.update_buffer_calls == 0U);

    /* Case B: clean submit -> cmd_unpack runs and overwrites status with single 16B CmdUpdateBuffer */
    hdr.frame_index = 2U;
    fsr4_ane_header_finalize(&hdr);
    CHECK(pfn_bcb(cmd, &bi) == VK_SUCCESS);
    pfn_pds(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, VK_NULL_HANDLE, 0U, 5U, ws);
    pfn_pc(cmd, VK_NULL_HANDLE, VK_SHADER_STAGE_COMPUTE_BIT, 0U, sizeof(hdr), &hdr);
    pfn_disp(cmd, 1U, 1U, 1U);
    CHECK(pfn_ecb(cmd) == VK_SUCCESS);
    CHECK(pfn_sub(q, 1U, &si, (VkFence)(uintptr_t)0x921ULL) == VK_SUCCESS);
    CHECK(g_rm.sync_exec_calls == 1U);
    CHECK(g_rm.fill_buffer_calls == 0U);
    CHECK(g_rm.update_buffer_calls == 1U);
    CHECK(g_rm.last_update_buffer == status_buf);
    CHECK(g_rm.last_update_offset == 64U);
    CHECK(g_rm.last_update_size == 16U);
    CHECK(g_rm.last_update_words[0] == FSR4_ANE_STATUS_LAYER_OK);
    CHECK((g_rm.last_update_words[1] & FSR4_ANE_CAP_MID_CMDBUF_SPLIT) != 0U);
    CHECK(g_rm.last_update_words[2] == 2U);

    pfn_dd(dev, NULL);
    pfn_di(inst, NULL);
}

static void test_mid_cmdbuf_split_state_replay_and_post_dispatch(void) {
    VkInstance inst = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue q = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    DeviceData *dd = setup_rich_mock_device(true, 2U, &inst, &dev, &q, &pool);

    PFN_vkAllocateCommandBuffers pfn_acb = (PFN_vkAllocateCommandBuffers)vkGetDeviceProcAddr(dev, "vkAllocateCommandBuffers");
    PFN_vkBeginCommandBuffer pfn_bcb = (PFN_vkBeginCommandBuffer)vkGetDeviceProcAddr(dev, "vkBeginCommandBuffer");
    PFN_vkEndCommandBuffer pfn_ecb = (PFN_vkEndCommandBuffer)vkGetDeviceProcAddr(dev, "vkEndCommandBuffer");
    PFN_vkCmdBindPipeline pfn_bp = (PFN_vkCmdBindPipeline)vkGetDeviceProcAddr(dev, "vkCmdBindPipeline");
    PFN_vkCmdBindDescriptorSets pfn_bds = (PFN_vkCmdBindDescriptorSets)vkGetDeviceProcAddr(dev, "vkCmdBindDescriptorSets");
    PFN_vkCmdBindDescriptorBuffersEXT pfn_bdb = (PFN_vkCmdBindDescriptorBuffersEXT)vkGetDeviceProcAddr(dev, "vkCmdBindDescriptorBuffersEXT");
    PFN_vkCmdSetDescriptorBufferOffsetsEXT pfn_sdbo = (PFN_vkCmdSetDescriptorBufferOffsetsEXT)vkGetDeviceProcAddr(dev, "vkCmdSetDescriptorBufferOffsetsEXT");
    PFN_vkCmdSetViewport pfn_vp = (PFN_vkCmdSetViewport)vkGetDeviceProcAddr(dev, "vkCmdSetViewport");
    PFN_vkCmdSetScissor pfn_sc = (PFN_vkCmdSetScissor)vkGetDeviceProcAddr(dev, "vkCmdSetScissor");
    PFN_vkCmdBindVertexBuffers pfn_vb = (PFN_vkCmdBindVertexBuffers)vkGetDeviceProcAddr(dev, "vkCmdBindVertexBuffers");
    PFN_vkCmdBindIndexBuffer pfn_ib = (PFN_vkCmdBindIndexBuffer)vkGetDeviceProcAddr(dev, "vkCmdBindIndexBuffer");
    PFN_vkCmdBeginDebugUtilsLabelEXT pfn_blbl = (PFN_vkCmdBeginDebugUtilsLabelEXT)vkGetDeviceProcAddr(dev, "vkCmdBeginDebugUtilsLabelEXT");
    PFN_vkCmdEndDebugUtilsLabelEXT pfn_elbl = (PFN_vkCmdEndDebugUtilsLabelEXT)vkGetDeviceProcAddr(dev, "vkCmdEndDebugUtilsLabelEXT");
    PFN_vkCmdDispatch pfn_disp = (PFN_vkCmdDispatch)vkGetDeviceProcAddr(dev, "vkCmdDispatch");
    PFN_vkQueueSubmit pfn_sub1 = (PFN_vkQueueSubmit)vkGetDeviceProcAddr(dev, "vkQueueSubmit");
    PFN_vkQueueSubmit2 pfn_sub2 = (PFN_vkQueueSubmit2)vkGetDeviceProcAddr(dev, "vkQueueSubmit2");
    PFN_vkDestroyDevice pfn_dd = (PFN_vkDestroyDevice)vkGetDeviceProcAddr(dev, "vkDestroyDevice");
    PFN_vkDestroyInstance pfn_di = (PFN_vkDestroyInstance)vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkDestroyInstance");

    CHECK(pfn_ecb && pfn_bp && pfn_bdb && pfn_sdbo && pfn_vp && pfn_sc && pfn_vb && pfn_ib && pfn_blbl && pfn_elbl);

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1U,
    };
    CHECK(pfn_acb(dev, &cbai, &cmd) == VK_SUCCESS);
    VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };

    /* 1. Record pre-marker + full bind/dynamic/label state -> sentinel -> post-marker in ONE cmdbuf */
    CHECK(pfn_bcb(cmd, &bi) == VK_SUCCESS);
    VkPipeline gfx_pipe = (VkPipeline)(uintptr_t)0x4001ULL;
    VkPipeline cmp_pipe = (VkPipeline)(uintptr_t)0x4002ULL;
    VkPipelineLayout pl = (VkPipelineLayout)(uintptr_t)0x4100ULL;
    VkDescriptorSet ds = (VkDescriptorSet)(uintptr_t)0x4200ULL;
    pfn_bp(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, gfx_pipe);
    pfn_bp(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cmp_pipe);
    pfn_bds(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0U, 1U, &ds, 0U, NULL);

    VkDescriptorBufferBindingInfoEXT dbbi = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_BUFFER_BINDING_INFO_EXT,
        .address = 0x100000ULL,
        .usage = VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT,
    };
    uint32_t db_idx = 0U;
    VkDeviceSize db_off = 128U;
    pfn_bdb(cmd, 1U, &dbbi);
    pfn_sdbo(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0U, 1U, &db_idx, &db_off);

    VkViewport vp = { .width = 1920.0f, .height = 1080.0f, .maxDepth = 1.0f };
    VkRect2D sc = { .extent = { 1920U, 1080U } };
    VkBuffer vbuf = (VkBuffer)(uintptr_t)0x4300ULL;
    VkDeviceSize voff = 0U;
    pfn_vp(cmd, 0U, 1U, &vp);
    pfn_sc(cmd, 0U, 1U, &sc);
    pfn_vb(cmd, 0U, 1U, &vbuf, &voff);
    pfn_ib(cmd, (VkBuffer)(uintptr_t)0x4301ULL, 0U, VK_INDEX_TYPE_UINT32);

    /* Pre-marker dispatch (8x1x1) on cmd_pre */
    pfn_disp(cmd, 8U, 1U, 1U);

    /* Open debug label around sentinel */
    VkDebugUtilsLabelEXT lbl = {
        .sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_LABEL_EXT,
        .pLabelName = "AURORA_FSR4_ANE_DISPATCH",
    };
    pfn_blbl(cmd, &lbl);

    /* Sentinel triggers transparent mid-cmdbuf split! */
    record_valid_sentinel(dev, cmd, 10U);
    TrackedCommandBuffer *cb = layer_find_cmd_buf(cmd);
    CHECK(cb && cb->reset.has_sentinel && cb->reset.split_active && !cb->reset.after_sentinel);
    CHECK(cb->split_cmd_post != VK_NULL_HANDLE && cb->split_cmd_post != cmd);
    CHECK(cb->active_downstream_cmd == cb->split_cmd_post);
    VkCommandBuffer cmd_post = cb->split_cmd_post;

    /* Verify label closed on cmd_pre and re-opened on cmd_post, plus state replayed on cmd_post */
    CHECK(g_rm.end_label_calls == 1U && g_rm.end_label_cmds[0] == cmd);
    CHECK(g_rm.begin_label_calls == 2U && g_rm.begin_label_cmds[1] == cmd_post);
    CHECK(g_rm.bind_desc_buf_calls == 2U && g_rm.last_bind_desc_buf_cmd == cmd_post);
    CHECK(g_rm.set_desc_buf_off_calls == 2U && g_rm.last_set_desc_buf_off_cmd == cmd_post);
    CHECK(g_rm.set_viewport_calls == 2U && g_rm.last_set_viewport_cmd == cmd_post);
    CHECK(g_rm.set_scissor_calls == 2U && g_rm.last_set_scissor_cmd == cmd_post);
    CHECK(g_rm.bind_vb_calls == 2U && g_rm.last_bind_vb_cmd == cmd_post);
    CHECK(g_rm.bind_ib_calls == 2U && g_rm.last_bind_ib_cmd == cmd_post);

    /* Close label + record post-marker compute dispatch (16x1x1) in SAME cmdbuf -> goes to cmd_post! */
    pfn_elbl(cmd);
    CHECK(g_rm.end_label_calls == 2U && g_rm.end_label_cmds[1] == cmd_post);
    pfn_disp(cmd, 16U, 1U, 1U);
    CHECK(cb->reset.split_post_has_cmds && !cb->reset.after_sentinel);
    /* Dispatch 0: pre-marker (8) on cmd_pre; Dispatch 1: sentinel (1) on cmd_pre; Dispatch 2: post-marker (16) on cmd_post! */
    CHECK(g_rm.dispatch_record_count == 3U);
    CHECK(g_rm.dispatch_cmds[0] == cmd && g_rm.dispatch_gx[0] == 8U);
    CHECK(g_rm.dispatch_cmds[1] == cmd && g_rm.dispatch_gx[1] == 1U);
    CHECK(g_rm.dispatch_cmds[2] == cmd_post && g_rm.dispatch_gx[2] == 16U);

    /* vkEndCommandBuffer must end BOTH cmd_pre and cmd_post */
    g_rm.end_cmd_buf_calls = 0U;
    CHECK(pfn_ecb(cmd) == VK_SUCCESS);
    CHECK(g_rm.end_cmd_buf_calls == 2U);
    CHECK(g_rm.end_cmd_bufs[0] == cmd && g_rm.end_cmd_bufs[1] == cmd_post);

    /* Submit via vkQueueSubmit: Stage 1=[cmd_pre, cmd_pack], Stage 2=ANE, Stage 3=[cmd_unpack, cmd_post] */
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1U,
        .pCommandBuffers = &cmd,
    };
    CHECK(pfn_sub1(q, 1U, &si, (VkFence)(uintptr_t)0x950ULL) == VK_SUCCESS);
    CHECK(g_rm.timeline_exec_calls == 1U);
    CHECK(g_rm.submit_v1_calls == 2U);
    CHECK(g_rm.last_v1_cmd_counts[0] == 2U);
    CHECK(g_rm.last_v1_cmds[0][0] == cmd && g_rm.last_v1_cmds[0][1] == dd->ane.slots[0].cmd_pack);
    CHECK(g_rm.last_v1_cmd_counts[1] == 2U);
    CHECK(g_rm.last_v1_cmds[1][0] == dd->ane.slots[0].cmd_unpack && g_rm.last_v1_cmds[1][1] == cmd_post);

    /* 2. Submit via vkQueueSubmit2 -> Stage 3=[cmd_unpack, cmd_post] */
    CHECK(pfn_bcb(cmd, &bi) == VK_SUCCESS);
    record_valid_sentinel(dev, cmd, 11U);
    pfn_disp(cmd, 32U, 1U, 1U);
    CHECK(pfn_ecb(cmd) == VK_SUCCESS);
    VkCommandBufferSubmitInfo cbsi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
        .commandBuffer = cmd,
    };
    VkSubmitInfo2 si2 = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
        .commandBufferInfoCount = 1U,
        .pCommandBufferInfos = &cbsi,
    };
    CHECK(pfn_sub2(q, 1U, &si2, (VkFence)(uintptr_t)0x951ULL) == VK_SUCCESS);
    CHECK(g_rm.timeline_exec_calls == 2U);
    CHECK(g_rm.submit_v2_calls == 2U);
    CHECK(g_rm.last_v2_cmd_counts[0] == 2U && g_rm.last_v2_cmds[0][0] == cmd);
    CHECK(g_rm.last_v2_cmd_counts[1] == 2U &&
          g_rm.last_v2_cmds[1][0] == dd->ane.slots[1].cmd_unpack &&
          g_rm.last_v2_cmds[1][1] == cmd_post);

    /* 3. Pre-Stage-1 fallback (program_generation mismatch) MUST still splice [cmd_pre, cmd_post]! */
    g_rm.submit_v1_calls = 0U;
    CHECK(pfn_bcb(cmd, &bi) == VK_SUCCESS);
    record_valid_sentinel(dev, cmd, 12U);
    pfn_disp(cmd, 4U, 1U, 1U);
    CHECK(pfn_ecb(cmd) == VK_SUCCESS);
    dd->ane.program_generation++;
    CHECK(pfn_sub1(q, 1U, &si, (VkFence)(uintptr_t)0x952ULL) == VK_SUCCESS);
    CHECK(g_rm.submit_v1_calls == 1U);
    CHECK(g_rm.last_v1_cmd_counts[0] == 2U);
    CHECK(g_rm.last_v1_cmds[0][0] == cmd && g_rm.last_v1_cmds[0][1] == cmd_post);

    /* 4. Post-Stage-1 ANE error recovery (-EIO) MUST still execute cmd_post! */
    g_rm.submit_v1_calls = 0U;
    g_rm.exec_timeline_rc = -EIO;
    CHECK(pfn_bcb(cmd, &bi) == VK_SUCCESS);
    record_valid_sentinel(dev, cmd, 13U);
    pfn_disp(cmd, 4U, 1U, 1U);
    CHECK(pfn_ecb(cmd) == VK_SUCCESS);
    CHECK(pfn_sub1(q, 1U, &si, (VkFence)(uintptr_t)0x953ULL) == VK_SUCCESS);
    CHECK(atomic_load(&dd->ane.session_quarantined) == true);
    CHECK(g_rm.submit_v1_calls == 2U);
    CHECK(g_rm.last_v1_cmd_counts[1] == 1U && g_rm.last_v1_cmds[1][0] == cmd_post);

    pfn_dd(dev, NULL);
    pfn_di(inst, NULL);
}

static void test_m1_m2_m3_l1_audit_guarantees(void) {
    VkInstance inst = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue q = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    (void)setup_rich_mock_device(false, 1U, &inst, &dev, &q, &pool);

    PFN_vkCreateImage pfn_ci = (PFN_vkCreateImage)vkGetDeviceProcAddr(dev, "vkCreateImage");
    PFN_vkAllocateCommandBuffers pfn_acb = (PFN_vkAllocateCommandBuffers)vkGetDeviceProcAddr(dev, "vkAllocateCommandBuffers");
    PFN_vkBeginCommandBuffer pfn_bcb = (PFN_vkBeginCommandBuffer)vkGetDeviceProcAddr(dev, "vkBeginCommandBuffer");
    PFN_vkEndCommandBuffer pfn_ecb = (PFN_vkEndCommandBuffer)vkGetDeviceProcAddr(dev, "vkEndCommandBuffer");
    PFN_vkCmdPushDescriptorSetKHR pfn_pds = (PFN_vkCmdPushDescriptorSetKHR)vkGetDeviceProcAddr(dev, "vkCmdPushDescriptorSetKHR");
    PFN_vkCmdPushConstants pfn_pc = (PFN_vkCmdPushConstants)vkGetDeviceProcAddr(dev, "vkCmdPushConstants");
    PFN_vkCmdDispatch pfn_disp = (PFN_vkCmdDispatch)vkGetDeviceProcAddr(dev, "vkCmdDispatch");
    PFN_vkQueueSubmit pfn_sub = (PFN_vkQueueSubmit)vkGetDeviceProcAddr(dev, "vkQueueSubmit");
    PFN_vkDestroyDevice pfn_dd = (PFN_vkDestroyDevice)vkGetDeviceProcAddr(dev, "vkDestroyDevice");
    PFN_vkDestroyInstance pfn_di = (PFN_vkDestroyInstance)vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkDestroyInstance");

    VkImageCreateInfo ici;
    memset(&ici, 0, sizeof(ici));
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = VK_FORMAT_R16G16B16A16_UINT; /* Raw backing format simulating typeless resource */
    ici.extent.width = 1920U;
    ici.extent.height = 1080U;
    ici.extent.depth = 1U;
    ici.mipLevels = 1U;
    ici.arrayLayers = 1U;
    ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT;

    VkImage in0 = VK_NULL_HANDLE, in1 = VK_NULL_HANDLE;
    VkImage out0 = VK_NULL_HANDLE, out1 = VK_NULL_HANDLE;
    CHECK(pfn_ci(dev, &ici, NULL, &in0) == VK_SUCCESS);
    ici.format = VK_FORMAT_R32_UINT;
    CHECK(pfn_ci(dev, &ici, NULL, &in1) == VK_SUCCESS);
    ici.format = VK_FORMAT_R16G16B16A16_SFLOAT;
    CHECK(pfn_ci(dev, &ici, NULL, &out0) == VK_SUCCESS);
    CHECK(pfn_ci(dev, &ici, NULL, &out1) == VK_SUCCESS);

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1U,
    };
    CHECK(pfn_acb(dev, &cbai, &cmd) == VK_SUCCESS);
    VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };

    /* 1. M1 + M2 + L1: Per-slot typed float formats (slot0=RGBA16F, slot1=R32F) + GENERAL layout + magic wipe */
    Fsr4AneSentinelHeader hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.mode = FSR4_ANE_MODE_PURE_ANE;
    hdr.width = 1920U;
    hdr.height = 1080U;
    hdr.in_channels = 7U;
    hdr.out_channels = 8U;
    hdr.frame_index = 1U;
    fsr4_ane_header_finalize(&hdr);

    Fsr4AneVkHandlesExt ext;
    memset(&ext, 0, sizeof(ext));
    ext.flags = FSR4_ANE_EXT_FLAG_PER_SLOT_FORMATS;
    ext.in_vk_images[0] = (uint64_t)(uintptr_t)in0;
    ext.in_vk_images[1] = (uint64_t)(uintptr_t)in1;
    ext.out_vk_images[0] = (uint64_t)(uintptr_t)out0;
    ext.out_vk_images[1] = (uint64_t)(uintptr_t)out1;
    ext.in_vk_format = ((uint32_t)VK_FORMAT_R16G16B16A16_SFLOAT) |
                       (((uint32_t)VK_FORMAT_R32_SFLOAT) << 16);
    ext.out_vk_format = ((uint32_t)VK_FORMAT_R16G16B16A16_SFLOAT) |
                        (((uint32_t)VK_FORMAT_R16G16B16A16_SFLOAT) << 16);
    fsr4_ane_handles_ext_finalize(&ext);

    uint8_t combined[sizeof(hdr) + sizeof(ext)];
    memcpy(combined, &hdr, sizeof(hdr));
    memcpy(combined + sizeof(hdr), &ext, sizeof(ext));

    CHECK(pfn_bcb(cmd, &bi) == VK_SUCCESS);
    pfn_pc(cmd, VK_NULL_HANDLE, VK_SHADER_STAGE_COMPUTE_BIT, 0U, sizeof(combined), combined);
    pfn_disp(cmd, 1U, 1U, 1U);
    CHECK(pfn_ecb(cmd) == VK_SUCCESS);

    /* L1: Both header magic [0..7] AND HNDL magic [64..67] must be wiped to 0 */
    TrackedCommandBuffer *cb = layer_find_cmd_buf(cmd);
    uint32_t m0 = 1U, m1 = 1U, em = 1U;
    memcpy(&m0, cb->push_const_shadow + 0U, 4U);
    memcpy(&m1, cb->push_const_shadow + 4U, 4U);
    memcpy(&em, cb->push_const_shadow + 64U, 4U);
    CHECK(m0 == 0U && m1 == 0U && em == 0U);

    /* M2: Distinct per-slot formats created! */
    CHECK(g_rm.create_image_view_calls == 4U);
    CHECK(g_rm.created_view_formats[0] == VK_FORMAT_R16G16B16A16_SFLOAT);
    CHECK(g_rm.created_view_formats[1] == VK_FORMAT_R32_SFLOAT);
    CHECK(g_rm.created_view_formats[2] == VK_FORMAT_R16G16B16A16_SFLOAT);
    CHECK(g_rm.created_view_formats[3] == VK_FORMAT_R16G16B16A16_SFLOAT);

    VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1U, .pCommandBuffers = &cmd };
    CHECK(pfn_sub(q, 1U, &si, (VkFence)(uintptr_t)0x960ULL) == VK_SUCCESS);
    CHECK(g_rm.last_pack_img0_layout == VK_IMAGE_LAYOUT_GENERAL);

    /* 2. L1: Non-adjacent 'HNDL' (gap of 16 bytes after header) MUST NOT be matched! */
    CHECK(pfn_bcb(cmd, &bi) == VK_SUCCESS);
    pfn_pc(cmd, VK_NULL_HANDLE, VK_SHADER_STAGE_COMPUTE_BIT, 0U, sizeof(hdr), &hdr);
    pfn_pc(cmd, VK_NULL_HANDLE, VK_SHADER_STAGE_COMPUTE_BIT, 80U, sizeof(ext), &ext);
    pfn_disp(cmd, 1U, 1U, 1U);
    CHECK(pfn_ecb(cmd) == VK_SUCCESS);
    /* No descriptor sets bound + non-adjacent HNDL ignored -> missing resources -> passthrough */
    CHECK(!cb->reset.has_sentinel);

    /* 3. M3: Random 16-byte pushed storage buffer at binding 4 (out_binding_base=2 -> expects 6) is NEVER filled! */
    g_rm.fill_buffer_calls = 0U;
    VkBuffer unrelated_buf = (VkBuffer)(uintptr_t)0xBAD16B00ULL;
    VkDescriptorBufferInfo bad_bi = { .buffer = unrelated_buf, .offset = 0U, .range = 16U };
    VkWriteDescriptorSet bad_w;
    memset(&bad_w, 0, sizeof(bad_w));
    bad_w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    bad_w.dstBinding = 4U; /* NOT out_binding_base (2) + 4 == 6! */
    bad_w.descriptorCount = 1U;
    bad_w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bad_w.pBufferInfo = &bad_bi;

    hdr.flags = FSR4_ANE_FLAG_PROBE_ONLY;
    hdr.out_binding_base = 2U;
    fsr4_ane_header_finalize(&hdr);
    CHECK(pfn_bcb(cmd, &bi) == VK_SUCCESS);
    pfn_pds(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, VK_NULL_HANDLE, 0U, 1U, &bad_w);
    pfn_pc(cmd, VK_NULL_HANDLE, VK_SHADER_STAGE_COMPUTE_BIT, 0U, sizeof(hdr), &hdr);
    pfn_disp(cmd, 1U, 1U, 1U);
    CHECK(pfn_ecb(cmd) == VK_SUCCESS);
    CHECK(g_rm.fill_buffer_calls == 0U); /* M3: Never clobbered unrelated 16B storage buffer! */

    pfn_dd(dev, NULL);
    pfn_di(inst, NULL);
}

static void test_high1_ext_dynamic_state_xfb_rt_forwarding_and_replay(void) {
    VkInstance inst = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue q = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    (void)setup_rich_mock_device(true, 2U, &inst, &dev, &q, &pool);

    PFN_vkAllocateCommandBuffers pfn_acb = (PFN_vkAllocateCommandBuffers)vkGetDeviceProcAddr(dev, "vkAllocateCommandBuffers");
    PFN_vkBeginCommandBuffer pfn_bcb = (PFN_vkBeginCommandBuffer)vkGetDeviceProcAddr(dev, "vkBeginCommandBuffer");
    PFN_vkEndCommandBuffer pfn_ecb = (PFN_vkEndCommandBuffer)vkGetDeviceProcAddr(dev, "vkEndCommandBuffer");
    PFN_vkCmdSetCullMode pfn_cull = (PFN_vkCmdSetCullMode)vkGetDeviceProcAddr(dev, "vkCmdSetCullMode");
    PFN_vkCmdSetCullModeEXT pfn_cull_ext = (PFN_vkCmdSetCullModeEXT)vkGetDeviceProcAddr(dev, "vkCmdSetCullModeEXT");
    PFN_vkCmdSetFrontFace pfn_ff = (PFN_vkCmdSetFrontFace)vkGetDeviceProcAddr(dev, "vkCmdSetFrontFace");
    PFN_vkCmdSetDepthTestEnable pfn_dte = (PFN_vkCmdSetDepthTestEnable)vkGetDeviceProcAddr(dev, "vkCmdSetDepthTestEnable");
    PFN_vkCmdSetDepthCompareOp pfn_dco = (PFN_vkCmdSetDepthCompareOp)vkGetDeviceProcAddr(dev, "vkCmdSetDepthCompareOp");
    PFN_vkCmdSetStencilCompareMask pfn_scm = (PFN_vkCmdSetStencilCompareMask)vkGetDeviceProcAddr(dev, "vkCmdSetStencilCompareMask");
    PFN_vkCmdSetStencilOp pfn_sop = (PFN_vkCmdSetStencilOp)vkGetDeviceProcAddr(dev, "vkCmdSetStencilOp");
    PFN_vkCmdSetPolygonModeEXT pfn_pm = (PFN_vkCmdSetPolygonModeEXT)vkGetDeviceProcAddr(dev, "vkCmdSetPolygonModeEXT");
    PFN_vkCmdSetColorWriteMaskEXT pfn_cwm = (PFN_vkCmdSetColorWriteMaskEXT)vkGetDeviceProcAddr(dev, "vkCmdSetColorWriteMaskEXT");
    PFN_vkCmdBindTransformFeedbackBuffersEXT pfn_xfb_bind = (PFN_vkCmdBindTransformFeedbackBuffersEXT)vkGetDeviceProcAddr(dev, "vkCmdBindTransformFeedbackBuffersEXT");
    PFN_vkCmdDrawIndirectByteCountEXT pfn_xfb_draw = (PFN_vkCmdDrawIndirectByteCountEXT)vkGetDeviceProcAddr(dev, "vkCmdDrawIndirectByteCountEXT");
    PFN_vkCmdTraceRaysKHR pfn_trace = (PFN_vkCmdTraceRaysKHR)vkGetDeviceProcAddr(dev, "vkCmdTraceRaysKHR");
    PFN_vkCmdPushDescriptorSetWithTemplateKHR pfn_pdt = (PFN_vkCmdPushDescriptorSetWithTemplateKHR)vkGetDeviceProcAddr(dev, "vkCmdPushDescriptorSetWithTemplateKHR");
    /* Optional extensions NOT exposed by the underlying mock driver MUST return NULL cleanly */
    PFN_vkCmdExecuteGeneratedCommandsEXT pfn_dgc = (PFN_vkCmdExecuteGeneratedCommandsEXT)vkGetDeviceProcAddr(dev, "vkCmdExecuteGeneratedCommandsEXT");
    PFN_vkCmdTraceRaysIndirect2KHR pfn_trace2 = (PFN_vkCmdTraceRaysIndirect2KHR)vkGetDeviceProcAddr(dev, "vkCmdTraceRaysIndirect2KHR");
    PFN_vkDestroyDevice pfn_dd = (PFN_vkDestroyDevice)vkGetDeviceProcAddr(dev, "vkDestroyDevice");
    PFN_vkDestroyInstance pfn_di = (PFN_vkDestroyInstance)vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkDestroyInstance");

    CHECK(pfn_cull != NULL && pfn_cull_ext != NULL && pfn_ff != NULL && pfn_dte != NULL && pfn_dco != NULL);
    CHECK(pfn_scm != NULL && pfn_sop != NULL && pfn_pm != NULL && pfn_cwm != NULL);
    CHECK(pfn_xfb_bind != NULL && pfn_xfb_draw != NULL && pfn_trace != NULL && pfn_pdt != NULL);
    CHECK(pfn_dgc == NULL && pfn_trace2 == NULL);

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1U,
    };
    CHECK(pfn_acb(dev, &cbai, &cmd) == VK_SUCCESS);
    VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    CHECK(pfn_bcb(cmd, &bi) == VK_SUCCESS);

    VkColorComponentFlags cwm = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT;
    VkBuffer xfb_buf = (VkBuffer)(uintptr_t)0x771100ULL;
    VkDeviceSize xfb_off = 256U;
    VkDeviceSize xfb_sz = 4096U;

    /* Set dynamic state + stencil compare mask + XFB binding BEFORE sentinel */
    pfn_cull_ext(cmd, VK_CULL_MODE_BACK_BIT);
    pfn_ff(cmd, VK_FRONT_FACE_CLOCKWISE);
    pfn_dte(cmd, VK_TRUE);
    pfn_dco(cmd, VK_COMPARE_OP_GREATER_OR_EQUAL);
    pfn_scm(cmd, VK_STENCIL_FACE_FRONT_BIT, 0xAAU);
    pfn_scm(cmd, VK_STENCIL_FACE_BACK_BIT, 0x55U);
    pfn_sop(cmd, VK_STENCIL_FACE_FRONT_BIT, VK_STENCIL_OP_KEEP, VK_STENCIL_OP_REPLACE, VK_STENCIL_OP_ZERO, VK_COMPARE_OP_EQUAL);
    pfn_pm(cmd, VK_POLYGON_MODE_LINE);
    pfn_cwm(cmd, 0U, 1U, &cwm);
    pfn_xfb_bind(cmd, 0U, 1U, &xfb_buf, &xfb_off, &xfb_sz);

    /* Trigger sentinel split -> ALL dynamic state + stencil compare mask + XFB MUST replay onto cmd_post */
    record_valid_sentinel(dev, cmd, 20U);
    TrackedCommandBuffer *cb = layer_find_cmd_buf(cmd);
    CHECK(cb && cb->reset.split_active && cb->split_cmd_post != VK_NULL_HANDLE);
    VkCommandBuffer cmd_post = cb->split_cmd_post;

    CHECK(g_rm.set_cull_mode_calls == 2U && g_rm.last_set_cull_mode_cmd == cmd_post && g_rm.last_cull_mode == VK_CULL_MODE_BACK_BIT);
    CHECK(g_rm.set_front_face_calls == 2U && g_rm.last_set_front_face_cmd == cmd_post && g_rm.last_front_face == VK_FRONT_FACE_CLOCKWISE);
    CHECK(g_rm.set_depth_test_calls == 2U && g_rm.last_set_depth_test_cmd == cmd_post && g_rm.last_depth_test_enable == VK_TRUE);
    CHECK(g_rm.set_depth_compare_calls == 2U && g_rm.last_set_depth_compare_cmd == cmd_post && g_rm.last_depth_compare_op == VK_COMPARE_OP_GREATER_OR_EQUAL);
    CHECK(g_rm.set_stencil_cmp_mask_calls == 4U && g_rm.last_stencil_cmp_mask_cmd == cmd_post &&
          g_rm.last_stencil_cmp_mask_front == 0xAAU && g_rm.last_stencil_cmp_mask_back == 0x55U);
    CHECK(g_rm.set_stencil_op_calls == 2U && g_rm.last_stencil_op_cmd == cmd_post && g_rm.last_stencil_pass_op == VK_STENCIL_OP_REPLACE);
    CHECK(g_rm.set_polygon_mode_calls == 2U && g_rm.last_polygon_mode_cmd == cmd_post && g_rm.last_polygon_mode == VK_POLYGON_MODE_LINE);
    CHECK(g_rm.set_color_write_mask_calls == 2U && g_rm.last_color_write_mask_cmd == cmd_post && g_rm.last_color_write_mask == cwm);
    CHECK(g_rm.bind_xfb_calls == 2U && g_rm.last_bind_xfb_cmd == cmd_post && g_rm.last_bind_xfb_buf == xfb_buf);

    /* Post-sentinel calls to XFB draw, RT trace rays & push descriptor template MUST forward to cmd_post */
    VkStridedDeviceAddressRegionKHR sbt = { .deviceAddress = 0x1000ULL, .stride = 32U, .size = 32U };
    pfn_xfb_draw(cmd, 1U, 0U, xfb_buf, 0U, 0U, 16U);
    pfn_trace(cmd, &sbt, &sbt, &sbt, &sbt, 64U, 64U, 1U);
    pfn_pdt(cmd, (VkDescriptorUpdateTemplate)(uintptr_t)0x3333ULL, (VkPipelineLayout)(uintptr_t)0x4444ULL, 0U, NULL);
    CHECK(g_rm.draw_indirect_byte_count_calls == 1U && g_rm.last_draw_indirect_byte_count_cmd == cmd_post);
    CHECK(g_rm.trace_rays_calls == 1U && g_rm.last_trace_rays_cmd == cmd_post);
    CHECK(g_rm.push_desc_template_calls == 1U && g_rm.last_push_desc_template_cmd == cmd_post);
    CHECK(cb->reset.split_post_has_cmds && !cb->reset.after_sentinel);

    CHECK(pfn_ecb(cmd) == VK_SUCCESS);
    pfn_dd(dev, NULL);
    pfn_di(inst, NULL);
}

static void test_high2_push_constants_and_push_descriptors_replay(void) {
    VkInstance inst = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue q = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    (void)setup_rich_mock_device(true, 2U, &inst, &dev, &q, &pool);

    PFN_vkAllocateCommandBuffers pfn_acb = (PFN_vkAllocateCommandBuffers)vkGetDeviceProcAddr(dev, "vkAllocateCommandBuffers");
    PFN_vkBeginCommandBuffer pfn_bcb = (PFN_vkBeginCommandBuffer)vkGetDeviceProcAddr(dev, "vkBeginCommandBuffer");
    PFN_vkEndCommandBuffer pfn_ecb = (PFN_vkEndCommandBuffer)vkGetDeviceProcAddr(dev, "vkEndCommandBuffer");
    PFN_vkCmdPushConstants pfn_pc = (PFN_vkCmdPushConstants)vkGetDeviceProcAddr(dev, "vkCmdPushConstants");
    PFN_vkCmdPushDataEXT pfn_pd = (PFN_vkCmdPushDataEXT)vkGetDeviceProcAddr(dev, "vkCmdPushDataEXT");
    PFN_vkCmdPushDescriptorSetKHR pfn_pds = (PFN_vkCmdPushDescriptorSetKHR)vkGetDeviceProcAddr(dev, "vkCmdPushDescriptorSetKHR");
    PFN_vkDestroyDevice pfn_dd = (PFN_vkDestroyDevice)vkGetDeviceProcAddr(dev, "vkDestroyDevice");
    PFN_vkDestroyInstance pfn_di = (PFN_vkDestroyInstance)vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkDestroyInstance");

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1U,
    };
    CHECK(pfn_acb(dev, &cbai, &cmd) == VK_SUCCESS);
    VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    CHECK(pfn_bcb(cmd, &bi) == VK_SUCCESS);

    VkPipelineLayout gfx_pl = (VkPipelineLayout)(uintptr_t)0xA100ULL;
    VkPipelineLayout cmp_pl = (VkPipelineLayout)(uintptr_t)0xA200ULL;

    /* 1. Shadow graphics + compute push constants and vkCmdPushDataEXT */
    uint32_t gfx_pc[4] = { 0xCAFE0001U, 2U, 3U, 4U };
    uint32_t cmp_pc[4] = { 0xBEEF0002U, 6U, 7U, 8U };
    uint32_t pd_vals[4] = { 0xD00D0003U, 10U, 11U, 12U };
    pfn_pc(cmd, gfx_pl, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0U, sizeof(gfx_pc), gfx_pc);
    pfn_pc(cmd, cmp_pl, VK_SHADER_STAGE_COMPUTE_BIT, 64U, sizeof(cmp_pc), cmp_pc);
    VkPushDataInfoEXT pdi;
    memset(&pdi, 0, sizeof(pdi));
    pdi.offset = 128U;
    pdi.data.address = pd_vals;
    pdi.data.size = sizeof(pd_vals);
    pfn_pd(cmd, &pdi);

    /* 2. Shadow graphics push descriptors (image + buffer + texel view) and compute push descriptors (set 1) */
    VkDescriptorImageInfo gfx_img = { .imageView = (VkImageView)(uintptr_t)0x5101ULL, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
    VkDescriptorBufferInfo gfx_buf = { .buffer = (VkBuffer)(uintptr_t)0x5102ULL, .offset = 0U, .range = 256U };
    VkBufferView gfx_tview = (VkBufferView)(uintptr_t)0x5103ULL;
    VkWriteDescriptorSet gfx_ws[3];
    memset(gfx_ws, 0, sizeof(gfx_ws));
    gfx_ws[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    gfx_ws[0].dstBinding = 0U; gfx_ws[0].descriptorCount = 1U;
    gfx_ws[0].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE; gfx_ws[0].pImageInfo = &gfx_img;
    gfx_ws[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    gfx_ws[1].dstBinding = 1U; gfx_ws[1].descriptorCount = 1U;
    gfx_ws[1].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER; gfx_ws[1].pBufferInfo = &gfx_buf;
    gfx_ws[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    gfx_ws[2].dstBinding = 2U; gfx_ws[2].descriptorCount = 1U;
    gfx_ws[2].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER; gfx_ws[2].pTexelBufferView = &gfx_tview;
    pfn_pds(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, gfx_pl, 0U, 3U, gfx_ws);

    /* Clobber caller stack structs to verify deep-copy */
    gfx_img.imageView = VK_NULL_HANDLE;
    gfx_buf.buffer = VK_NULL_HANDLE;
    gfx_tview = VK_NULL_HANDLE;

    VkDescriptorBufferInfo cmp_buf = { .buffer = (VkBuffer)(uintptr_t)0x5201ULL, .offset = 16U, .range = 64U };
    VkWriteDescriptorSet cmp_w;
    memset(&cmp_w, 0, sizeof(cmp_w));
    cmp_w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    cmp_w.dstBinding = 0U; cmp_w.descriptorCount = 1U;
    cmp_w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; cmp_w.pBufferInfo = &cmp_buf;
    pfn_pds(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cmp_pl, 1U, 1U, &cmp_w);
    cmp_buf.buffer = VK_NULL_HANDLE;

    /* Trigger sentinel split -> check replayed push constants, push data, and push descriptors on cmd_post */
    record_valid_sentinel(dev, cmd, 30U);
    TrackedCommandBuffer *cb = layer_find_cmd_buf(cmd);
    CHECK(cb && cb->reset.split_active && cb->split_cmd_post != VK_NULL_HANDLE);
    VkCommandBuffer cmd_post = cb->split_cmd_post;

    bool saw_gfx_pc = false;
    bool saw_cmp_pc = false;
    for (uint32_t i = 0; i < g_rm.pc_replay_count; ++i) {
        if (g_rm.pc_replay_cmds[i] != cmd_post) continue;
        if (g_rm.pc_replay_layouts[i] == gfx_pl &&
            g_rm.pc_replay_stages[i] == (VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT) &&
            g_rm.pc_replay_offsets[i] == 0U && g_rm.pc_replay_sizes[i] == 16U &&
            g_rm.pc_replay_word0[i] == 0xCAFE0001U) {
            saw_gfx_pc = true;
        }
        if (g_rm.pc_replay_layouts[i] == cmp_pl &&
            g_rm.pc_replay_stages[i] == VK_SHADER_STAGE_COMPUTE_BIT &&
            g_rm.pc_replay_offsets[i] == 64U && g_rm.pc_replay_sizes[i] == 16U &&
            g_rm.pc_replay_word0[i] == 0xBEEF0002U) {
            saw_cmp_pc = true;
        }
    }
    CHECK(saw_gfx_pc && saw_cmp_pc);

    bool saw_pd = false;
    for (uint32_t i = 0; i < g_rm.push_data_rec_count; ++i) {
        if (g_rm.push_data_rec_cmds[i] == cmd_post &&
            g_rm.push_data_rec_offsets[i] == 128U &&
            g_rm.push_data_rec_sizes[i] == 16U &&
            g_rm.push_data_rec_word0[i] == 0xD00D0003U) {
            saw_pd = true;
        }
    }
    CHECK(saw_pd);

    bool saw_gfx_pds = false;
    bool saw_cmp_pds = false;
    for (uint32_t i = 0; i < g_rm.pds_rec_count; ++i) {
        if (g_rm.pds_rec_cmds[i] != cmd_post) continue;
        if (g_rm.pds_rec_bps[i] == VK_PIPELINE_BIND_POINT_GRAPHICS &&
            g_rm.pds_rec_layouts[i] == gfx_pl && g_rm.pds_rec_sets[i] == 0U &&
            g_rm.pds_rec_wcounts[i] == 3U &&
            g_rm.pds_rec_img_views[i] == (VkImageView)(uintptr_t)0x5101ULL &&
            g_rm.pds_rec_bufs[i] == (VkBuffer)(uintptr_t)0x5102ULL &&
            g_rm.pds_rec_texel_views[i] == (VkBufferView)(uintptr_t)0x5103ULL) {
            saw_gfx_pds = true;
        }
        if (g_rm.pds_rec_bps[i] == VK_PIPELINE_BIND_POINT_COMPUTE &&
            g_rm.pds_rec_layouts[i] == cmp_pl && g_rm.pds_rec_sets[i] == 1U &&
            g_rm.pds_rec_wcounts[i] == 1U &&
            g_rm.pds_rec_bufs[i] == (VkBuffer)(uintptr_t)0x5201ULL) {
            saw_cmp_pds = true;
        }
    }
    CHECK(saw_gfx_pds && saw_cmp_pds);

    CHECK(pfn_ecb(cmd) == VK_SUCCESS);
    pfn_dd(dev, NULL);
    pfn_di(inst, NULL);
}

static void test_medium1_begin_flags_preservation(void) {
    VkInstance inst = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue q = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    (void)setup_rich_mock_device(true, 2U, &inst, &dev, &q, &pool);

    PFN_vkAllocateCommandBuffers pfn_acb = (PFN_vkAllocateCommandBuffers)vkGetDeviceProcAddr(dev, "vkAllocateCommandBuffers");
    PFN_vkBeginCommandBuffer pfn_bcb = (PFN_vkBeginCommandBuffer)vkGetDeviceProcAddr(dev, "vkBeginCommandBuffer");
    PFN_vkEndCommandBuffer pfn_ecb = (PFN_vkEndCommandBuffer)vkGetDeviceProcAddr(dev, "vkEndCommandBuffer");
    PFN_vkDestroyDevice pfn_dd = (PFN_vkDestroyDevice)vkGetDeviceProcAddr(dev, "vkDestroyDevice");
    PFN_vkDestroyInstance pfn_di = (PFN_vkDestroyInstance)vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkDestroyInstance");

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1U,
    };
    CHECK(pfn_acb(dev, &cbai, &cmd) == VK_SUCCESS);

    const VkCommandBufferUsageFlags cases[3] = {
        0U,
        VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT,
        VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    for (uint32_t i = 0; i < 3U; ++i) {
        g_rm.begin_cmd_buf_calls = 0U;
        VkCommandBufferBeginInfo bi = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .flags = cases[i],
        };
        CHECK(pfn_bcb(cmd, &bi) == VK_SUCCESS);
        record_valid_sentinel(dev, cmd, 40U + i);
        TrackedCommandBuffer *cb = layer_find_cmd_buf(cmd);
        CHECK(cb && cb->reset.split_active && cb->split_cmd_post != VK_NULL_HANDLE);
        CHECK(g_rm.begin_cmd_buf_calls == 2U);
        CHECK(g_rm.begin_cmd_bufs[0] == cmd && g_rm.begin_cmd_flags[0] == cases[i]);
        CHECK(g_rm.begin_cmd_bufs[1] == cb->split_cmd_post && g_rm.begin_cmd_flags[1] == cases[i]);
        CHECK(pfn_ecb(cmd) == VK_SUCCESS);
    }

    pfn_dd(dev, NULL);
    pfn_di(inst, NULL);
}

static void test_medium2_cond_render_xfb_indexed_query_split_guard(void) {
    VkInstance inst = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue q = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    (void)setup_rich_mock_device(true, 2U, &inst, &dev, &q, &pool);

    PFN_vkAllocateCommandBuffers pfn_acb = (PFN_vkAllocateCommandBuffers)vkGetDeviceProcAddr(dev, "vkAllocateCommandBuffers");
    PFN_vkBeginCommandBuffer pfn_bcb = (PFN_vkBeginCommandBuffer)vkGetDeviceProcAddr(dev, "vkBeginCommandBuffer");
    PFN_vkEndCommandBuffer pfn_ecb = (PFN_vkEndCommandBuffer)vkGetDeviceProcAddr(dev, "vkEndCommandBuffer");
    PFN_vkCmdBeginConditionalRenderingEXT pfn_bcr = (PFN_vkCmdBeginConditionalRenderingEXT)vkGetDeviceProcAddr(dev, "vkCmdBeginConditionalRenderingEXT");
    PFN_vkCmdEndConditionalRenderingEXT pfn_ecr = (PFN_vkCmdEndConditionalRenderingEXT)vkGetDeviceProcAddr(dev, "vkCmdEndConditionalRenderingEXT");
    PFN_vkCmdBeginTransformFeedbackEXT pfn_bxfb = (PFN_vkCmdBeginTransformFeedbackEXT)vkGetDeviceProcAddr(dev, "vkCmdBeginTransformFeedbackEXT");
    PFN_vkCmdEndTransformFeedbackEXT pfn_exfb = (PFN_vkCmdEndTransformFeedbackEXT)vkGetDeviceProcAddr(dev, "vkCmdEndTransformFeedbackEXT");
    PFN_vkCmdBeginQueryIndexedEXT pfn_bqi = (PFN_vkCmdBeginQueryIndexedEXT)vkGetDeviceProcAddr(dev, "vkCmdBeginQueryIndexedEXT");
    PFN_vkCmdEndQueryIndexedEXT pfn_eqi = (PFN_vkCmdEndQueryIndexedEXT)vkGetDeviceProcAddr(dev, "vkCmdEndQueryIndexedEXT");
    PFN_vkDestroyDevice pfn_dd = (PFN_vkDestroyDevice)vkGetDeviceProcAddr(dev, "vkDestroyDevice");
    PFN_vkDestroyInstance pfn_di = (PFN_vkDestroyInstance)vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkDestroyInstance");

    CHECK(pfn_bcr && pfn_ecr && pfn_bxfb && pfn_exfb && pfn_bqi && pfn_eqi);

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1U,
    };
    CHECK(pfn_acb(dev, &cbai, &cmd) == VK_SUCCESS);
    VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    TrackedCommandBuffer *cb = layer_find_cmd_buf(cmd);
    CHECK(cb != NULL);

    /* Case 1: Active conditional rendering MUST block mid-cmdbuf split */
    VkConditionalRenderingBeginInfoEXT crbi = {
        .sType = VK_STRUCTURE_TYPE_CONDITIONAL_RENDERING_BEGIN_INFO_EXT,
        .buffer = (VkBuffer)(uintptr_t)0x6100ULL,
    };
    CHECK(pfn_bcb(cmd, &bi) == VK_SUCCESS);
    pfn_bcr(cmd, &crbi);
    CHECK(cb->reset.active_cond_render_depth == 1U);
    record_valid_sentinel(dev, cmd, 50U);
    CHECK(cb->reset.has_sentinel && !cb->reset.split_active);
    pfn_ecr(cmd);
    CHECK(cb->reset.active_cond_render_depth == 0U && cb->reset.after_sentinel);
    CHECK(pfn_ecb(cmd) == VK_SUCCESS);

    /* Case 2: Active transform feedback MUST block mid-cmdbuf split */
    CHECK(pfn_bcb(cmd, &bi) == VK_SUCCESS);
    pfn_bxfb(cmd, 0U, 0U, NULL, NULL);
    CHECK(cb->reset.active_xfb_depth == 1U);
    record_valid_sentinel(dev, cmd, 51U);
    CHECK(cb->reset.has_sentinel && !cb->reset.split_active);
    pfn_exfb(cmd, 0U, 0U, NULL, NULL);
    CHECK(cb->reset.active_xfb_depth == 0U && cb->reset.after_sentinel);
    CHECK(pfn_ecb(cmd) == VK_SUCCESS);

    /* Case 3: Active indexed query MUST block mid-cmdbuf split */
    CHECK(pfn_bcb(cmd, &bi) == VK_SUCCESS);
    pfn_bqi(cmd, (VkQueryPool)(uintptr_t)0x6200ULL, 0U, 0U, 0U);
    CHECK(cb->reset.active_query_depth == 1U);
    record_valid_sentinel(dev, cmd, 52U);
    CHECK(cb->reset.has_sentinel && !cb->reset.split_active);
    pfn_eqi(cmd, (VkQueryPool)(uintptr_t)0x6200ULL, 0U, 0U);
    CHECK(cb->reset.active_query_depth == 0U && cb->reset.after_sentinel);
    CHECK(pfn_ecb(cmd) == VK_SUCCESS);

    pfn_dd(dev, NULL);
    pfn_di(inst, NULL);
}

/* -------------------------------------------------------------------------
 * Hybrid GPU + ANE Integration Unit Tests
 * ------------------------------------------------------------------------- */

static void test_hybrid_weights_discovery_and_policy_helpers(void) {
    unsetenv("AURORA_FSR4_ANE_GPU_CORES");
    CHECK(vk_hybrid_estimate_gpu_cores("Apple M4 Max (G17C)") == 40U);
    CHECK(vk_hybrid_estimate_gpu_cores("Apple G17P") == 40U);
    CHECK(vk_hybrid_estimate_gpu_cores("Apple M4 Pro") == 20U);
    CHECK(vk_hybrid_estimate_gpu_cores("Apple M5 Pro (G17S)") == 20U);
    CHECK(vk_hybrid_estimate_gpu_cores("Apple G17S") == 20U);
    CHECK(vk_hybrid_estimate_gpu_cores("Apple M4 Ultra") == 60U);
    CHECK(vk_hybrid_estimate_gpu_cores("Apple M4") == 10U);
    setenv("AURORA_FSR4_ANE_GPU_CORES", "32", 1);
    CHECK(vk_hybrid_estimate_gpu_cores("Apple M4") == 32U);
    unsetenv("AURORA_FSR4_ANE_GPU_CORES");

    bool has_ov = false;
    unsetenv("AURORA_FSR4_ANE_MODE");
    CHECK(vk_hybrid_parse_mode_env(&has_ov) == FSR4_MODE_AUTO && !has_ov);
    setenv("AURORA_FSR4_ANE_MODE", "tile", 1);
    CHECK(vk_hybrid_parse_mode_env(&has_ov) == FSR4_MODE_HYBRID_TILE && has_ov);
    setenv("AURORA_FSR4_ANE_MODE", "scale1", 1);
    CHECK(vk_hybrid_parse_mode_env(&has_ov) == FSR4_MODE_HYBRID_SCALE1 && has_ov);
    setenv("AURORA_FSR4_ANE_MODE", "pure", 1);
    CHECK(vk_hybrid_parse_mode_env(&has_ov) == FSR4_MODE_PURE_ANE && has_ov);
    setenv("AURORA_FSR4_ANE_MODE", "gpu", 1);
    CHECK(vk_hybrid_parse_mode_env(&has_ov) == FSR4_MODE_PURE_GPU && has_ov);
    setenv("AURORA_FSR4_ANE_MODE", "auto", 1);
    CHECK(vk_hybrid_parse_mode_env(&has_ov) == FSR4_MODE_AUTO && has_ov);
    unsetenv("AURORA_FSR4_ANE_MODE");

    /* .fsr4w discovery order: AURORA_FSR4_ANE_WEIGHTS -> hash -> fsr4_default -> weights */
    char dir_tmpl[] = "/tmp/fsr4-hyb-wtest-XXXXXX";
    char *dir = mkdtemp(dir_tmpl);
    CHECK(dir != NULL);

    fsr4_hybrid_weights_t syn;
    CHECK(fsr4_hybrid_weights_init_synthetic(256U, &syn));

    char out[512];
    unsetenv("AURORA_FSR4_ANE_WEIGHTS");
    CHECK(vk_hybrid_resolve_weights_path(dir, 0x1122334455667788ULL, out, sizeof(out)) == -ENOENT);

    char p_weights[512], p_default[512], p_hashed[512], p_env[512];
    snprintf(p_weights, sizeof(p_weights), "%s/weights.fsr4w", dir);
    snprintf(p_default, sizeof(p_default), "%s/fsr4_default.fsr4w", dir);
    snprintf(p_hashed,  sizeof(p_hashed),  "%s/fsr4_1122334455667788.fsr4w", dir);
    snprintf(p_env,     sizeof(p_env),     "%s/explicit.fsr4w", dir);

    CHECK(fsr4_hybrid_save_weights_cache(&syn, p_weights));
    CHECK(vk_hybrid_resolve_weights_path(dir, 0x1122334455667788ULL, out, sizeof(out)) == 0);
    CHECK(strcmp(out, p_weights) == 0);

    CHECK(fsr4_hybrid_save_weights_cache(&syn, p_default));
    CHECK(vk_hybrid_resolve_weights_path(dir, 0x1122334455667788ULL, out, sizeof(out)) == 0);
    CHECK(strcmp(out, p_default) == 0);

    CHECK(fsr4_hybrid_save_weights_cache(&syn, p_hashed));
    CHECK(vk_hybrid_resolve_weights_path(dir, 0x1122334455667788ULL, out, sizeof(out)) == 0);
    CHECK(strcmp(out, p_hashed) == 0);

    CHECK(fsr4_hybrid_save_weights_cache(&syn, p_env));
    setenv("AURORA_FSR4_ANE_WEIGHTS", p_env, 1);
    CHECK(vk_hybrid_resolve_weights_path(NULL, 0x1122334455667788ULL, out, sizeof(out)) == 0);
    CHECK(strcmp(out, p_env) == 0);
    unsetenv("AURORA_FSR4_ANE_WEIGHTS");

    fsr4_hybrid_weights_free(&syn);
    unlink(p_weights);
    unlink(p_default);
    unlink(p_hashed);
    unlink(p_env);
    rmdir(dir);
}

static bool g_hyb_mock_advertise_cmat = true;
static bool g_hyb_mock_saw_f16_feat = false;
static bool g_hyb_mock_saw_16bit_feat = false;
static bool g_hyb_mock_saw_vmm_feat = false;
static bool g_hyb_mock_saw_cmat_feat = false;
static bool g_hyb_mock_saw_tl_feat = false;
static uint32_t g_hyb_mock_ext_count = 0;
static char g_hyb_mock_exts[16][VK_MAX_EXTENSION_NAME_SIZE];

static VKAPI_ATTR VkResult VKAPI_CALL hyb_EnumDevExts(
    VkPhysicalDevice pd, const char *layer, uint32_t *cnt, VkExtensionProperties *props)
{
    (void)pd; (void)layer;
    static const char *const kAll[] = {
        VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME,
        VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME,
        VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME,
        VK_EXT_QUEUE_FAMILY_FOREIGN_EXTENSION_NAME,
        VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME,
        VK_KHR_16BIT_STORAGE_EXTENSION_NAME,
        VK_KHR_VULKAN_MEMORY_MODEL_EXTENSION_NAME,
        VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME,
    };
    uint32_t n = g_hyb_mock_advertise_cmat ? 8U : 7U;
    if (!props) {
        *cnt = n;
        return VK_SUCCESS;
    }
    uint32_t w = (*cnt < n) ? *cnt : n;
    for (uint32_t i = 0; i < w; ++i) {
        memset(&props[i], 0, sizeof(props[i]));
        snprintf(props[i].extensionName, sizeof(props[i].extensionName), "%s", kAll[i]);
    }
    *cnt = w;
    return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL hyb_GetPhysProps(
    VkPhysicalDevice pd, VkPhysicalDeviceProperties *props)
{
    (void)pd;
    memset(props, 0, sizeof(*props));
    props->apiVersion = VK_API_VERSION_1_3;
    snprintf(props->deviceName, sizeof(props->deviceName), "Apple M4 Max (G17P)");
}

static VKAPI_ATTR void VKAPI_CALL hyb_GetPhysFeatures2(
    VkPhysicalDevice pd, VkPhysicalDeviceFeatures2 *f2)
{
    (void)pd;
    for (VkBaseOutStructure *cur = (VkBaseOutStructure *)f2->pNext; cur; cur = cur->pNext) {
        if (cur->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES) {
            ((VkPhysicalDeviceShaderFloat16Int8Features *)cur)->shaderFloat16 = VK_TRUE;
        } else if (cur->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES) {
            ((VkPhysicalDevice16BitStorageFeatures *)cur)->storageBuffer16BitAccess = VK_TRUE;
        } else if (cur->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES) {
            VkPhysicalDeviceVulkanMemoryModelFeatures *v = (VkPhysicalDeviceVulkanMemoryModelFeatures *)cur;
            v->vulkanMemoryModel = VK_TRUE;
            v->vulkanMemoryModelDeviceScope = VK_TRUE;
        } else if (cur->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR) {
            ((VkPhysicalDeviceCooperativeMatrixFeaturesKHR *)cur)->cooperativeMatrix =
                g_hyb_mock_advertise_cmat ? VK_TRUE : VK_FALSE;
        } else if (cur->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES) {
            ((VkPhysicalDeviceTimelineSemaphoreFeatures *)cur)->timelineSemaphore = VK_TRUE;
        }
    }
}

static VKAPI_ATTR VkResult VKAPI_CALL hyb_GetCmatProps(
    VkPhysicalDevice pd, uint32_t *cnt, VkCooperativeMatrixPropertiesKHR *props)
{
    (void)pd;
    if (!g_hyb_mock_advertise_cmat) {
        *cnt = 0U;
        return VK_SUCCESS;
    }
    if (!props) {
        *cnt = 1U;
        return VK_SUCCESS;
    }
    if (*cnt >= 1U) {
        props[0].MSize = 8U;
        props[0].NSize = 8U;
        props[0].KSize = 8U;
        props[0].AType = VK_COMPONENT_TYPE_FLOAT16_KHR;
        props[0].BType = VK_COMPONENT_TYPE_FLOAT16_KHR;
        props[0].CType = VK_COMPONENT_TYPE_FLOAT16_KHR;
        props[0].ResultType = VK_COMPONENT_TYPE_FLOAT16_KHR;
        props[0].scope = VK_SCOPE_SUBGROUP_KHR;
        *cnt = 1U;
    }
    return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL hyb_CreateDevice(
    VkPhysicalDevice pd, const VkDeviceCreateInfo *ci, const VkAllocationCallbacks *a, VkDevice *d)
{
    g_hyb_mock_ext_count = ci->enabledExtensionCount;
    for (uint32_t i = 0; i < ci->enabledExtensionCount && i < 16U; ++i) {
        snprintf(g_hyb_mock_exts[i], sizeof(g_hyb_mock_exts[i]), "%s", ci->ppEnabledExtensionNames[i]);
    }
    g_hyb_mock_saw_f16_feat = false;
    g_hyb_mock_saw_16bit_feat = false;
    g_hyb_mock_saw_vmm_feat = false;
    g_hyb_mock_saw_cmat_feat = false;
    g_hyb_mock_saw_tl_feat = false;
    for (const VkBaseInStructure *cur = (const VkBaseInStructure *)ci->pNext; cur; cur = cur->pNext) {
        if (cur->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES) {
            const VkPhysicalDeviceVulkan12Features *v12 = (const VkPhysicalDeviceVulkan12Features *)cur;
            if (v12->shaderFloat16) g_hyb_mock_saw_f16_feat = true;
            if (v12->vulkanMemoryModel && v12->vulkanMemoryModelDeviceScope) g_hyb_mock_saw_vmm_feat = true;
            if (v12->timelineSemaphore) g_hyb_mock_saw_tl_feat = true;
        } else if (cur->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES) {
            if (((const VkPhysicalDeviceTimelineSemaphoreFeatures *)cur)->timelineSemaphore) {
                g_hyb_mock_saw_tl_feat = true;
            }
        } else if (cur->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES) {
            if (((const VkPhysicalDeviceShaderFloat16Int8Features *)cur)->shaderFloat16) {
                g_hyb_mock_saw_f16_feat = true;
            }
        } else if (cur->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES) {
            if (((const VkPhysicalDevice16BitStorageFeatures *)cur)->storageBuffer16BitAccess) {
                g_hyb_mock_saw_16bit_feat = true;
            }
        } else if (cur->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES) {
            const VkPhysicalDeviceVulkanMemoryModelFeatures *v = (const VkPhysicalDeviceVulkanMemoryModelFeatures *)cur;
            if (v->vulkanMemoryModel && v->vulkanMemoryModelDeviceScope) g_hyb_mock_saw_vmm_feat = true;
        } else if (cur->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR) {
            if (((const VkPhysicalDeviceCooperativeMatrixFeaturesKHR *)cur)->cooperativeMatrix) {
                g_hyb_mock_saw_cmat_feat = true;
            }
        }
    }
    return rm_CreateDevice(pd, ci, a, d);
}

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL hyb_gipa(VkInstance i, const char *n) {
    if (strcmp(n, "vkEnumerateDeviceExtensionProperties") == 0) return (PFN_vkVoidFunction)hyb_EnumDevExts;
    if (strcmp(n, "vkGetPhysicalDeviceProperties") == 0) return (PFN_vkVoidFunction)hyb_GetPhysProps;
    if (strcmp(n, "vkGetPhysicalDeviceFeatures2") == 0) return (PFN_vkVoidFunction)hyb_GetPhysFeatures2;
    if (strcmp(n, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR") == 0) return (PFN_vkVoidFunction)hyb_GetCmatProps;
    if (strcmp(n, "vkCreateDevice") == 0) return (PFN_vkVoidFunction)hyb_CreateDevice;
    return rm_gipa(i, n);
}

static void test_hybrid_cmat_and_fp16_autoenable_fallback(void) {
    unsetenv("AURORA_FSR4_ANE_DISABLE_CMAT");
    unsetenv("AURORA_FSR4_ANE_GPU_CORES");

    for (int pass = 0; pass < 2; ++pass) {
        g_hyb_mock_advertise_cmat = (pass == 0);
        memset(&g_rm, 0, sizeof(g_rm));

        VkLayerInstanceLink il = { .pfnNextGetInstanceProcAddr = hyb_gipa };
        VkLayerInstanceCreateInfo lici = {
            .sType = VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO,
            .function = VK_LAYER_LINK_INFO,
            .u.pLayerInfo = &il,
        };
        VkInstanceCreateInfo ici = { .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pNext = &lici };
        PFN_vkCreateInstance pfn_ci = (PFN_vkCreateInstance)vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkCreateInstance");
        PFN_vkEnumeratePhysicalDevices pfn_epd = (PFN_vkEnumeratePhysicalDevices)vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkEnumeratePhysicalDevices");
        PFN_vkCreateDevice pfn_cd = (PFN_vkCreateDevice)vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkCreateDevice");

        VkInstance inst = VK_NULL_HANDLE;
        CHECK(pfn_ci(&ici, NULL, &inst) == VK_SUCCESS);
        uint32_t pdc = 1U;
        VkPhysicalDevice pd = VK_NULL_HANDLE;
        CHECK(pfn_epd(inst, &pdc, &pd) == VK_SUCCESS);

        /* Caller passes Vulkan12Features with timelineSemaphore=TRUE, shaderFloat16=FALSE (like fsr4_layer_e2e) */
        VkPhysicalDeviceVulkan12Features caller_v12;
        memset(&caller_v12, 0, sizeof(caller_v12));
        caller_v12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        caller_v12.timelineSemaphore = VK_TRUE;

        VkLayerDeviceLink dl = { .pfnNextGetInstanceProcAddr = hyb_gipa, .pfnNextGetDeviceProcAddr = rm_gdpa };
        VkLayerDeviceCreateInfo ldci = {
            .sType = VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO,
            .pNext = &caller_v12,
            .function = VK_LAYER_LINK_INFO,
            .u.pLayerInfo = &dl,
        };
        VkDeviceCreateInfo dci = { .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &ldci };
        VkDevice dev = VK_NULL_HANDLE;
        CHECK(pfn_cd(pd, &dci, NULL, &dev) == VK_SUCCESS);

        /* Caller's Vulkan12Features struct MUST be restored untouched after vkCreateDevice */
        CHECK(caller_v12.shaderFloat16 == VK_FALSE);
        CHECK(caller_v12.vulkanMemoryModel == VK_FALSE);
        CHECK(caller_v12.timelineSemaphore == VK_TRUE);

        DeviceData *dd = layer_find_device(vk_dispatch_key(dev));
        CHECK(dd != NULL);
        CHECK(dd->gpu_cores == 40U);
        CHECK(g_hyb_mock_saw_f16_feat && g_hyb_mock_saw_16bit_feat && g_hyb_mock_saw_vmm_feat);
        CHECK(dd->gpu_fp16_supported == true);

        if (pass == 0) {
            CHECK(g_hyb_mock_ext_count == 8U);
            CHECK(g_hyb_mock_saw_cmat_feat == true);
            CHECK(dd->gpu_cmat_f16_8x8 == true);
            CHECK(vk_hybrid_capability_bits(dd) ==
                  (FSR4_ANE_CAP_MID_CMDBUF_SPLIT | FSR4_ANE_CAP_HYBRID_GPU | FSR4_ANE_CAP_HYBRID_CMAT));
        } else {
            CHECK(g_hyb_mock_ext_count == 7U);
            CHECK(g_hyb_mock_saw_cmat_feat == false);
            CHECK(dd->gpu_cmat_f16_8x8 == false);
            CHECK(vk_hybrid_capability_bits(dd) ==
                  (FSR4_ANE_CAP_MID_CMDBUF_SPLIT | FSR4_ANE_CAP_HYBRID_GPU));
        }

        PFN_vkDestroyDevice pfn_dd = (PFN_vkDestroyDevice)vkGetDeviceProcAddr(dev, "vkDestroyDevice");
        PFN_vkDestroyInstance pfn_di = (PFN_vkDestroyInstance)vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkDestroyInstance");
        pfn_dd(dev, NULL);
        pfn_di(inst, NULL);
    }
}

static void record_sentinel_with_mode(
    VkDevice dev, VkCommandBuffer cmd, uint16_t mode, uint32_t width, uint32_t height,
    uint32_t frame_idx, VkBuffer status_buf)
{
    PFN_vkCmdPushDescriptorSetKHR pfn_pds = (PFN_vkCmdPushDescriptorSetKHR)vkGetDeviceProcAddr(dev, "vkCmdPushDescriptorSetKHR");
    PFN_vkCmdPushConstants pfn_pc = (PFN_vkCmdPushConstants)vkGetDeviceProcAddr(dev, "vkCmdPushConstants");
    PFN_vkCmdDispatch pfn_disp = (PFN_vkCmdDispatch)vkGetDeviceProcAddr(dev, "vkCmdDispatch");

    VkDescriptorImageInfo ii[4] = {
        { VK_NULL_HANDLE, (VkImageView)(uintptr_t)0x3101ULL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
        { VK_NULL_HANDLE, (VkImageView)(uintptr_t)0x3102ULL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
        { VK_NULL_HANDLE, (VkImageView)(uintptr_t)0x3201ULL, VK_IMAGE_LAYOUT_GENERAL },
        { VK_NULL_HANDLE, (VkImageView)(uintptr_t)0x3202ULL, VK_IMAGE_LAYOUT_GENERAL },
    };
    VkDescriptorBufferInfo sbi = { status_buf, 0U, 16U };
    VkWriteDescriptorSet ws[5];
    memset(ws, 0, sizeof(ws));
    for (uint32_t i = 0; i < 4U; ++i) {
        ws[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        ws[i].dstBinding = i;
        ws[i].descriptorCount = 1U;
        ws[i].descriptorType = (i < 2U) ? VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        ws[i].pImageInfo = &ii[i];
    }
    ws[4].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    ws[4].dstBinding = 6U; /* out_binding_base(2) + 4 */
    ws[4].descriptorCount = 1U;
    ws[4].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    ws[4].pBufferInfo = &sbi;

    pfn_pds(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, (VkPipelineLayout)(uintptr_t)0x4000ULL, 0U, 5U, ws);

    Fsr4AneSentinelHeader hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.mode = mode;
    hdr.width = width;
    hdr.height = height;
    hdr.in_channels = 7U;
    hdr.out_channels = 8U;
    hdr.out_binding_base = 2U;
    hdr.frame_index = frame_idx;
    fsr4_ane_header_finalize(&hdr);
    pfn_pc(cmd, (VkPipelineLayout)(uintptr_t)0x4000ULL, VK_SHADER_STAGE_COMPUTE_BIT, 0U, sizeof(hdr), &hdr);
    pfn_disp(cmd, 1U, 1U, 1U);
}

static void create_dummy_file(const char *path) {
    FILE *f = fopen(path, "wb");
    if (f) {
        uint8_t z[16] = { 0 };
        fwrite(z, 1, sizeof(z), f);
        fclose(f);
    }
}

static void test_hybrid_tile_and_scale1_submit_paths(void) {
    char dir_tmpl[] = "/tmp/fsr4-hyb-sub-XXXXXX";
    char *dir = mkdtemp(dir_tmpl);
    CHECK(dir != NULL);

    /* Save synthetic .fsr4w weights + matching dummy HWX files for tile (1920x248 -> 960x124) and scale1 (480x270) */
    fsr4_hybrid_weights_t syn;
    CHECK(fsr4_hybrid_weights_init_synthetic(256U, &syn));
    char wpath[512], tile_hwx[512], s1_hwx[512];
    snprintf(wpath,    sizeof(wpath),    "%s/fsr4_default.fsr4w", dir);
    snprintf(tile_hwx, sizeof(tile_hwx), "%s/fsr4_default_h16_hybrid_tile_960x124.hwx", dir);
    snprintf(s1_hwx,   sizeof(s1_hwx),   "%s/fsr4_default_h16_scale1_1080p.hwx", dir);
    CHECK(fsr4_hybrid_save_weights_cache(&syn, wpath));
    fsr4_hybrid_weights_free(&syn);
    create_dummy_file(tile_hwx);
    create_dummy_file(s1_hwx);

    setenv("AURORA_FSR4_ANE_CACHE_DIR", dir, 1);
    unsetenv("AURORA_FSR4_ANE_WEIGHTS");
    unsetenv("AURORA_FSR4_ANE_HWX");
    unsetenv("AURORA_FSR4_ANE_MODE");

    VkInstance inst = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue q = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    DeviceData *dd = setup_rich_mock_device(true, 2U, &inst, &dev, &q, &pool);
    dd->ane_info.chip_family = DRM_ANE_CHIP_H16;
    dd->gpu_cores = 40U;
    dd->gpu_fp16_supported = true;
    dd->gpu_cmat_f16_8x8 = true;

    PFN_vkAllocateCommandBuffers pfn_acb = (PFN_vkAllocateCommandBuffers)vkGetDeviceProcAddr(dev, "vkAllocateCommandBuffers");
    PFN_vkBeginCommandBuffer pfn_bcb = (PFN_vkBeginCommandBuffer)vkGetDeviceProcAddr(dev, "vkBeginCommandBuffer");
    PFN_vkEndCommandBuffer pfn_ecb = (PFN_vkEndCommandBuffer)vkGetDeviceProcAddr(dev, "vkEndCommandBuffer");
    PFN_vkCmdDispatch pfn_disp = (PFN_vkCmdDispatch)vkGetDeviceProcAddr(dev, "vkCmdDispatch");
    PFN_vkQueueSubmit pfn_sub1 = (PFN_vkQueueSubmit)vkGetDeviceProcAddr(dev, "vkQueueSubmit");
    PFN_vkQueueSubmit2 pfn_sub2 = (PFN_vkQueueSubmit2)vkGetDeviceProcAddr(dev, "vkQueueSubmit2");
    PFN_vkDestroyDevice pfn_dd = (PFN_vkDestroyDevice)vkGetDeviceProcAddr(dev, "vkDestroyDevice");
    PFN_vkDestroyInstance pfn_di = (PFN_vkDestroyInstance)vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkDestroyInstance");

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1U,
    };
    CHECK(pfn_acb(dev, &cbai, &cmd) == VK_SUCCESS);
    VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    VkBuffer status_buf = (VkBuffer)(uintptr_t)0x8800ULL;
    VkFence caller_fence = (VkFence)(uintptr_t)0x9900ULL;
    VkSemaphore caller_sig = (VkSemaphore)(uintptr_t)0x9910ULL;

    /* 1. HYBRID_TILE at 1080p: prime loaded ANE program for 960x124 tile strip (248px padded_h) */
    dd->ane_info.timeline_multibank_supported = true;
    dd->opaque_timeline_supported = true;
    dd->ane.loaded_mode = FSR4_ANE_MODE_HYBRID_TILE;
    dd->ane.loaded_grid_w = 960U;
    dd->ane.loaded_grid_h = 124U;
    dd->ane.loaded_ane_in_c = 28U;
    dd->ane.loaded_ane_out_c = 32U;

    setenv("AURORA_FSR4_ANE_MODE", "tile", 1);
    CHECK(pfn_bcb(cmd, &bi) == VK_SUCCESS);
    record_sentinel_with_mode(dev, cmd, FSR4_ANE_MODE_AUTO, 1920U, 1080U, 10U, status_buf);
    pfn_disp(cmd, 4U, 4U, 1U); /* Post-sentinel work on cmd_post */
    CHECK(pfn_ecb(cmd) == VK_SUCCESS);

    TrackedCommandBuffer *cb = layer_find_cmd_buf(cmd);
    CHECK(cb && cb->reset.has_sentinel && cb->reset.split_active && cb->reset.split_post_has_cmds);
    CHECK(cb->sentinel_route.route == VK_HYBRID_ROUTE_HYBRID_TILE);
    CHECK(cb->sentinel_route.tile_plan.split_y == 864U);
    CHECK(cb->sentinel_route.tile_plan.ane.in_h == 248U);
    CHECK(cb->sentinel_route.tile_plan.ane.padded_h == 248U);
    CHECK(dd->hybrid.weights_loaded && dd->hybrid.pipelines_ready && dd->hybrid.use_cmat);
    for (uint32_t ef = 0U; ef < 3U; ++ef) {
        CHECK(dd->hybrid.p_s1_scratch_in_fmt[ef].pipe != VK_NULL_HANDLE);
        CHECK(dd->hybrid.p_s1_scratch_out_fmt[ef].pipe != VK_NULL_HANDLE);
    }

    /* Submit via vkQueueSubmit: Stage 1a (pack) -> ANE -> Stage 2b (GPU 80%) -> Stage 3 (unpack + post) -> recycle */
    g_rm.submit_v1_calls = 0U;
    g_rm.timeline_exec_calls = 0U;
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1U,
        .pCommandBuffers = &cmd,
        .signalSemaphoreCount = 1U,
        .pSignalSemaphores = &caller_sig,
    };
    CHECK(pfn_sub1(q, 1U, &si, caller_fence) == VK_SUCCESS);
    CHECK(g_rm.timeline_exec_calls == 1U);
    CHECK(g_rm.submit_v1_calls == 3U); /* Stage 1a (pack), Stage 2b (GPU 80%), Stage 3 (unpack + post) */
    CHECK(g_rm.last_v1_cmds[0][0] == cmd && g_rm.last_v1_cmds[0][1] == dd->hybrid.slots[0].cmd_tile_pack);
    CHECK(g_rm.last_v1_cmds[1][0] == dd->hybrid.slots[0].cmd_gpu_unet);
    CHECK(g_rm.last_v1_cmds[2][0] == dd->hybrid.slots[0].cmd_tile_unpack);
    CHECK(g_rm.last_v1_cmds[2][1] == cb->split_cmd_post);
    CHECK(g_rm.last_v1_fences[2] == caller_fence);
    CHECK(dd->ane.slots[0].recycle_fence_pending == true);

    /* Also test HYBRID_TILE via vkQueueSubmit2 */
    g_rm.submit_v2_calls = 0U;
    g_rm.timeline_exec_calls = 0U;
    VkCommandBufferSubmitInfo cbsi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
        .commandBuffer = cmd,
    };
    VkSemaphoreSubmitInfo ssi = {
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
        .semaphore = caller_sig,
    };
    VkSubmitInfo2 si2 = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
        .commandBufferInfoCount = 1U,
        .pCommandBufferInfos = &cbsi,
        .signalSemaphoreInfoCount = 1U,
        .pSignalSemaphoreInfos = &ssi,
    };
    CHECK(pfn_sub2(q, 1U, &si2, caller_fence) == VK_SUCCESS);
    CHECK(g_rm.timeline_exec_calls == 1U);
    CHECK(g_rm.submit_v2_calls == 3U);
    CHECK(dd->ane.slots[1].recycle_fence_pending == true);

    /* 2. HYBRID_SCALE1 at 1080p: prime loaded ANE program for 480x270 S2+3 */
    dd->ane.loaded_mode = FSR4_ANE_MODE_HYBRID_SCALE1;
    dd->ane.loaded_grid_w = 480U;
    dd->ane.loaded_grid_h = 270U;
    dd->ane.loaded_ane_in_c = 32U;
    dd->ane.loaded_ane_out_c = 16U;

    setenv("AURORA_FSR4_ANE_MODE", "scale1", 1);
    CHECK(pfn_bcb(cmd, &bi) == VK_SUCCESS);
    record_sentinel_with_mode(dev, cmd, FSR4_ANE_MODE_AUTO, 1920U, 1080U, 11U, status_buf);
    pfn_disp(cmd, 2U, 2U, 1U);
    CHECK(pfn_ecb(cmd) == VK_SUCCESS);

    CHECK(cb->reset.has_sentinel && cb->sentinel_route.route == VK_HYBRID_ROUTE_HYBRID_SCALE1);
    g_rm.submit_v1_calls = 0U;
    g_rm.timeline_exec_calls = 0U;
    CHECK(pfn_sub1(q, 1U, &si, caller_fence) == VK_SUCCESS);
    CHECK(g_rm.timeline_exec_calls == 1U);
    CHECK(g_rm.submit_v1_calls == 2U); /* Stage 1 (s1_enc) -> ANE -> Stage 3 (s1_dec + post) */
    CHECK(g_rm.last_v1_cmds[0][1] == dd->hybrid.slots[2].cmd_s1_enc);
    CHECK(g_rm.last_v1_cmds[1][0] == dd->hybrid.slots[2].cmd_s1_dec);
    CHECK(g_rm.last_v1_cmds[1][1] == cb->split_cmd_post);
    CHECK(g_rm.last_v1_fences[1] == caller_fence);
    CHECK(dd->ane.slots[2].recycle_fence_pending == true);

    unsetenv("AURORA_FSR4_ANE_MODE");
    unsetenv("AURORA_FSR4_ANE_CACHE_DIR");
    pfn_dd(dev, NULL);
    pfn_di(inst, NULL);

    unlink(wpath);
    unlink(tile_hwx);
    unlink(s1_hwx);
    rmdir(dir);
}

static void test_hybrid_gpu_fp16_fallback_and_quarantine(void) {
    char dir_tmpl[] = "/tmp/fsr4-hyb-gpu-XXXXXX";
    char *dir = mkdtemp(dir_tmpl);
    CHECK(dir != NULL);

    fsr4_hybrid_weights_t syn;
    CHECK(fsr4_hybrid_weights_init_synthetic(256U, &syn));
    char wpath[512];
    snprintf(wpath, sizeof(wpath), "%s/fsr4_default.fsr4w", dir);
    CHECK(fsr4_hybrid_save_weights_cache(&syn, wpath));
    fsr4_hybrid_weights_free(&syn);

    setenv("AURORA_FSR4_ANE_CACHE_DIR", dir, 1);
    unsetenv("AURORA_FSR4_ANE_WEIGHTS");
    unsetenv("AURORA_FSR4_ANE_MODE");

    VkInstance inst = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue q = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    DeviceData *dd = setup_rich_mock_device(true, 2U, &inst, &dev, &q, &pool);
    dd->gpu_cores = 40U;
    dd->gpu_fp16_supported = true;
    dd->gpu_cmat_f16_8x8 = false; /* Exercise scalar-2x2 fallback path too */

    PFN_vkAllocateCommandBuffers pfn_acb = (PFN_vkAllocateCommandBuffers)vkGetDeviceProcAddr(dev, "vkAllocateCommandBuffers");
    PFN_vkBeginCommandBuffer pfn_bcb = (PFN_vkBeginCommandBuffer)vkGetDeviceProcAddr(dev, "vkBeginCommandBuffer");
    PFN_vkEndCommandBuffer pfn_ecb = (PFN_vkEndCommandBuffer)vkGetDeviceProcAddr(dev, "vkEndCommandBuffer");
    PFN_vkCmdDispatch pfn_disp = (PFN_vkCmdDispatch)vkGetDeviceProcAddr(dev, "vkCmdDispatch");
    PFN_vkQueueSubmit pfn_sub1 = (PFN_vkQueueSubmit)vkGetDeviceProcAddr(dev, "vkQueueSubmit");
    PFN_vkDestroyDevice pfn_dd = (PFN_vkDestroyDevice)vkGetDeviceProcAddr(dev, "vkDestroyDevice");
    PFN_vkDestroyInstance pfn_di = (PFN_vkDestroyInstance)vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkDestroyInstance");

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1U,
    };
    CHECK(pfn_acb(dev, &cbai, &cmd) == VK_SUCCESS);
    VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    VkBuffer status_buf = (VkBuffer)(uintptr_t)0x8820ULL;
    VkFence caller_fence = (VkFence)(uintptr_t)0x9920ULL;

    /* 1. Quarantine ANE -> AUTO cleanly falls back to GPU_FP16 when .fsr4w is present! */
    atomic_store(&dd->ane.session_quarantined, true);
    CHECK(pfn_bcb(cmd, &bi) == VK_SUCCESS);
    record_sentinel_with_mode(dev, cmd, FSR4_ANE_MODE_AUTO, 1920U, 1080U, 20U, status_buf);
    pfn_disp(cmd, 3U, 3U, 1U);
    CHECK(pfn_ecb(cmd) == VK_SUCCESS);

    TrackedCommandBuffer *cb = layer_find_cmd_buf(cmd);
    CHECK(cb && cb->reset.has_sentinel && cb->sentinel_route.route == VK_HYBRID_ROUTE_GPU_FP16);
    CHECK(dd->hybrid.pipelines_ready && !dd->hybrid.use_cmat);
    for (uint32_t ef = 0U; ef < 3U; ++ef) {
        CHECK(dd->hybrid.p_s1_scratch_in_fmt[ef].pipe == VK_NULL_HANDLE);
        CHECK(dd->hybrid.p_s1_scratch_out_fmt[ef].pipe == VK_NULL_HANDLE);
    }

    g_rm.submit_v1_calls = 0U;
    g_rm.timeline_exec_calls = 0U;
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1U,
        .pCommandBuffers = &cmd,
    };
    CHECK(pfn_sub1(q, 1U, &si, caller_fence) == VK_SUCCESS);
    CHECK(g_rm.timeline_exec_calls == 0U); /* Zero ANE calls! */
    CHECK(g_rm.submit_v1_calls == 1U);     /* Single spliced GPU submit! */
    CHECK(g_rm.last_v1_cmds[0][0] == cmd);
    CHECK(g_rm.last_v1_cmds[0][1] == dd->hybrid.slots[0].cmd_gpu_unet);
    CHECK(g_rm.last_v1_cmds[0][2] == cb->split_cmd_post);
    CHECK(g_rm.last_v1_fences[0] == caller_fence);
    CHECK(g_rm.empty_submit_v1_calls == 0U);
    CHECK(dd->hybrid.slots[0].slot_done_point == 1ULL || dd->hybrid.slots[0].recycle_fence_pending == true);

    /* 2. Remove .fsr4w -> quarantined ANE cleanly writes FSR4_ANE_STATUS_QUARANTINED instead of crashing */
    unlink(wpath);
    g_rm.fill_buffer_calls = 0U;
    g_rm.last_fill_words[0] = 0U;
    CHECK(pfn_bcb(cmd, &bi) == VK_SUCCESS);
    record_sentinel_with_mode(dev, cmd, FSR4_ANE_MODE_AUTO, 1920U, 1080U, 21U, status_buf);
    CHECK(pfn_ecb(cmd) == VK_SUCCESS);
    CHECK(!cb->reset.has_sentinel);
    CHECK(g_rm.fill_buffer_calls == 4U);
    CHECK(g_rm.last_fill_buffer == status_buf);
    CHECK(g_rm.last_fill_words[0] == FSR4_ANE_STATUS_QUARANTINED);

    unsetenv("AURORA_FSR4_ANE_CACHE_DIR");
    pfn_dd(dev, NULL);
    pfn_di(inst, NULL);
    rmdir(dir);
}

/* Exact C twin of shaders/fsr4_scratch_unpack.comp::fp8_e4m3fn_to_f32 */
static float test_fp8_e4m3fn_to_f32(uint32_t b) {
    uint32_t sign = (b & 0x80U) << 24U;
    uint32_t exp  = (b >> 3U) & 0x0FU;
    uint32_t mant = b & 0x07U;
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
    float out = 0.0f;
    memcpy(&out, &f32_bits, sizeof(out));
    return out;
}

/* Exact C twin of shaders/fsr4_scratch_pack.comp::f32_to_fp8_e4m3fn */
static uint32_t test_f32_to_fp8_e4m3fn(float x) {
    uint32_t u = 0U;
    memcpy(&u, &x, sizeof(u));
    uint32_t mag = u & 0x7FFFFFFFU;
    if (mag > 0x7F800000U) {
        return 0U;
    }
    uint32_t sign = (u >> 24U) & 0x80U;
    if (mag >= 0x43E00000U) {
        return sign | 0x7EU;
    }
    if (mag < 0x3C800000U) {
        if (mag <= 0x3A800000U) {
            return sign;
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
        return sign | q;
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
    return sign | code;
}

static float test_f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000U)) << 16U;
    uint32_t exp  = (h >> 10U) & 0x1FU;
    uint32_t frac = h & 0x3FFU;
    uint32_t out = 0U;
    if (exp == 0U) {
        if (frac == 0U) {
            out = sign;
        } else {
            exp = 127U - 14U;
            while ((frac & 0x400U) == 0U) {
                frac <<= 1;
                exp--;
            }
            frac &= 0x3FFU;
            out = sign | (exp << 23U) | (frac << 13U);
        }
    } else if (exp == 31U) {
        out = sign | 0x7F800000U | (frac << 13U);
    } else {
        out = sign | ((exp + 127U - 15U) << 23U) | (frac << 13U);
    }
    float f = 0.0f;
    memcpy(&f, &out, sizeof(f));
    return f;
}

static void test_fp8_e4m3fn_bit_exact_roundtrip(void) {
    /* 1. Verify embedded SPIR-V blobs for scratch unpack/pack have valid SPIR-V magic */
    CHECK(fsr4_scratch_unpack_spv_size >= 20U && (fsr4_scratch_unpack_spv_size % 4U) == 0U);
    CHECK(fsr4_scratch_unpack_spv_words[0] == 0x07230203U);
    CHECK(fsr4_scratch_pack_spv_size >= 20U && (fsr4_scratch_pack_spv_size % 4U) == 0U);
    CHECK(fsr4_scratch_pack_spv_words[0] == 0x07230203U);
    CHECK(gpu_unet_s1_block_scratch_in_cmat_spv_size >= 20U && (gpu_unet_s1_block_scratch_in_cmat_spv_size % 4U) == 0U);
    CHECK(gpu_unet_s1_block_scratch_in_cmat_spv_words[0] == 0x07230203U);
    CHECK(gpu_unet_s1_block_scratch_in_cmat_spv_words[1] == 0x00010600U);
    CHECK(gpu_unet_s1_block_scratch_in_cmat_bda_spv_size >= 20U && (gpu_unet_s1_block_scratch_in_cmat_bda_spv_size % 4U) == 0U);
    CHECK(gpu_unet_s1_block_scratch_in_cmat_bda_spv_words[0] == 0x07230203U);
    CHECK(gpu_unet_s1_block_scratch_in_cmat_bda_spv_words[1] == 0x00010600U);
    CHECK(gpu_unet_s1_block_scratch_out_cmat_spv_size >= 20U && (gpu_unet_s1_block_scratch_out_cmat_spv_size % 4U) == 0U);
    CHECK(gpu_unet_s1_block_scratch_out_cmat_spv_words[0] == 0x07230203U);
    CHECK(gpu_unet_s1_block_scratch_out_cmat_spv_words[1] == 0x00010600U);
    CHECK(gpu_unet_s1_block_scratch_out_cmat_bda_spv_size >= 20U && (gpu_unet_s1_block_scratch_out_cmat_bda_spv_size % 4U) == 0U);
    CHECK(gpu_unet_s1_block_scratch_out_cmat_bda_spv_words[0] == 0x07230203U);
    CHECK(gpu_unet_s1_block_scratch_out_cmat_bda_spv_words[1] == 0x00010600U);
    CHECK(gpu_unet_s1_block_head_bda_gpu_cmat_spv_size >= 20U &&
          (gpu_unet_s1_block_head_bda_gpu_cmat_spv_size % 4U) == 0U);
    CHECK(gpu_unet_s1_block_head_bda_gpu_cmat_spv_words[0] == 0x07230203U);
    CHECK(gpu_unet_s1_block_head_bda_gpu_cmat_spv_words[1] == 0x00010600U);
    CHECK(gpu_unet_s1_block_head_bda_gpu_cmat_bda_spv_size >= 20U &&
          (gpu_unet_s1_block_head_bda_gpu_cmat_bda_spv_size % 4U) == 0U);
    CHECK(gpu_unet_s1_block_head_bda_gpu_cmat_bda_spv_words[0] == 0x07230203U);
    CHECK(gpu_unet_s1_block_head_bda_gpu_cmat_bda_spv_words[1] == 0x00010600U);
    CHECK(gpu_unet_s1_block_head_bda_ane_cmat_spv_size >= 20U &&
          (gpu_unet_s1_block_head_bda_ane_cmat_spv_size % 4U) == 0U);
    CHECK(gpu_unet_s1_block_head_bda_ane_cmat_spv_words[0] == 0x07230203U);
    CHECK(gpu_unet_s1_block_head_bda_ane_cmat_spv_words[1] == 0x00010600U);
    CHECK(gpu_unet_s1_block_head_bda_ane_cmat_bda_spv_size >= 20U &&
          (gpu_unet_s1_block_head_bda_ane_cmat_bda_spv_size % 4U) == 0U);
    CHECK(gpu_unet_s1_block_head_bda_ane_cmat_bda_spv_words[0] == 0x07230203U);
    CHECK(gpu_unet_s1_block_head_bda_ane_cmat_bda_spv_words[1] == 0x00010600U);

    /* 2. Build independent double-precision reference table for all 256 byte values */
    double ref_val[256];
    for (uint32_t b = 0U; b < 256U; ++b) {
        uint32_t exp  = (b >> 3U) & 0x0FU;
        uint32_t mant = b & 0x07U;
        double sgn = (b & 0x80U) ? -1.0 : 1.0;
        if (exp == 0x0FU && mant == 0x07U) {
            ref_val[b] = NAN;
        } else if (exp == 0U) {
            ref_val[b] = sgn * ldexp((double)mant / 8.0, -6);
        } else {
            ref_val[b] = sgn * ldexp(1.0 + (double)mant / 8.0, (int)exp - 7);
        }
    }

    /* 3. Verify all 256 byte values: decode exactness + bit-exact round-trip */
    for (uint32_t b = 0U; b < 256U; ++b) {
        float dec = test_fp8_e4m3fn_to_f32(b);
        uint32_t dec_bits = 0U;
        memcpy(&dec_bits, &dec, sizeof(dec_bits));
        if (b == 0x7FU || b == 0xFFU) {
            /* Zero-safe NaN decode */
            CHECK(dec_bits == 0x00000000U);
            CHECK(test_f32_to_fp8_e4m3fn(dec) == 0x00U);
        } else {
            CHECK(isfinite(dec));
            CHECK((double)dec == ref_val[b]);
            if (b == 0x00U) {
                CHECK(dec_bits == 0x00000000U);
            } else if (b == 0x80U) {
                CHECK(dec_bits == 0x80000000U);
            }
            uint32_t enc = test_f32_to_fp8_e4m3fn(dec);
            CHECK(enc == b);
        }
    }

    /* 4. Clamping, infinity, and NaN safety (never emit 0x7F or 0xFF) */
    CHECK(test_f32_to_fp8_e4m3fn(NAN) == 0x00U);
    CHECK(test_f32_to_fp8_e4m3fn(-NAN) == 0x00U);
    CHECK(test_f32_to_fp8_e4m3fn(INFINITY) == 0x7EU);
    CHECK(test_f32_to_fp8_e4m3fn(-INFINITY) == 0xFEU);
    CHECK(test_f32_to_fp8_e4m3fn(500.0f) == 0x7EU);
    CHECK(test_f32_to_fp8_e4m3fn(-500.0f) == 0xFEU);
    CHECK(test_f32_to_fp8_e4m3fn(448.0f) == 0x7EU);
    CHECK(test_f32_to_fp8_e4m3fn(-448.0f) == 0xFEU);
    CHECK(test_f32_to_fp8_e4m3fn(447.99f) == 0x7EU);
    CHECK(test_f32_to_fp8_e4m3fn(-447.99f) == 0xFEU);

    /* 5. Exact ties-to-even (RNE) at subnormal & normal boundaries */
    CHECK(test_f32_to_fp8_e4m3fn(ldexpf(0.5f, -9)) == 0x00U);   /* 0.5*2^-9 -> 0 (even) */
    CHECK(test_f32_to_fp8_e4m3fn(-ldexpf(0.5f, -9)) == 0x80U);  /* -0.5*2^-9 -> -0 (even) */
    CHECK(test_f32_to_fp8_e4m3fn(ldexpf(1.5f, -9)) == 0x02U);   /* 1.5*2^-9 -> 2 (even) */
    CHECK(test_f32_to_fp8_e4m3fn(ldexpf(2.5f, -9)) == 0x02U);   /* 2.5*2^-9 -> 2 (even) */
    CHECK(test_f32_to_fp8_e4m3fn(ldexpf(6.5f, -9)) == 0x06U);   /* 6.5*2^-9 -> 6 (even) */
    CHECK(test_f32_to_fp8_e4m3fn(ldexpf(7.5f, -9)) == 0x08U);   /* 7.5*2^-9 -> 8 (normal carry!) */
    CHECK(test_f32_to_fp8_e4m3fn(-ldexpf(7.5f, -9)) == 0x88U);
    CHECK(test_f32_to_fp8_e4m3fn(1.0625f) == 0x38U);            /* tie 1.0 vs 1.125 -> 1.0 (even) */
    CHECK(test_f32_to_fp8_e4m3fn(1.1875f) == 0x3AU);            /* tie 1.125 vs 1.25 -> 1.25 (even) */
    CHECK(test_f32_to_fp8_e4m3fn(1.9375f) == 0x40U);            /* tie 1.875 vs 2.0 -> 2.0 (exp carry!) */

    /* 6. Exhaustive check across all 65,536 IEEE FP16 bit patterns */
    for (uint32_t h = 0U; h < 65536U; ++h) {
        float fv = test_f16_to_f32((uint16_t)h);
        uint32_t enc = test_f32_to_fp8_e4m3fn(fv);
        CHECK(enc != 0x7FU && enc != 0xFFU);
        if (isnan(fv)) {
            CHECK(enc == 0x00U);
            continue;
        }
        uint32_t sgn_bit = (h & 0x8000U) ? 0x80U : 0x00U;
        CHECK((enc & 0x80U) == sgn_bit);
        double mag = fabs((double)fv);
        if (mag >= 448.0) {
            CHECK((enc & 0x7FU) == 0x7EU);
        } else {
            /* Verify enc is the exact nearest-even finite positive code */
            uint32_t best = 0U;
            double best_err = fabs(mag - ref_val[0]);
            for (uint32_t c = 1U; c <= 0x7EU; ++c) {
                double err = fabs(mag - ref_val[c]);
                if (err < best_err || (err == best_err && (c & 1U) == 0U)) {
                    best_err = err;
                    best = c;
                }
            }
            CHECK((enc & 0x7FU) == best);
        }
    }
}

static void test_scratch_post_stem_header_and_geometry(void) {
    /* 1. Valid 1080p in 4K ScratchBuffer bucket (row_stride = 30752) */
    Fsr4AneSentinelHeader hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.mode = FSR4_ANE_MODE_AUTO;
    hdr.flags = FSR4_ANE_FLAG_SCRATCH_POST_STEM |
                FSR4_ANE_FLAG_INPUT_IS_BUFFER |
                FSR4_ANE_FLAG_OUTPUT_IS_BUFFER;
    hdr.width = 1920U;
    hdr.height = 1080U;
    hdr.in_channels = 16U;
    hdr.out_channels = 16U;
    hdr.reserved0 = 30752U;
    hdr.reserved1 = fsr4_ane_pack_scratch_reserved1(1U, 1U, FSR4_ANE_SCRATCH_FMT_FP8_E4M3FN);
    fsr4_ane_header_finalize(&hdr);
    /* Finalize MUST preserve reserved0/reserved1 when SCRATCH_POST_STEM is set */
    CHECK(hdr.reserved0 == 30752U);
    CHECK(hdr.reserved1 == 0x00000101U);

    Fsr4AneGeometry geom;
    CHECK(fsr4_ane_validate_header(&hdr, &geom));
    CHECK(geom.grid_w == 960U && geom.grid_h == 540U);
    CHECK(geom.ane_in_channels == 16U && geom.ane_out_channels == 16U);
    CHECK(geom.s2d_factor == 1U);
    CHECK(geom.row_stride_bytes == 1920U);

    Fsr4AneScratchLayout slay;
    CHECK(fsr4_ane_decode_scratch_layout(&hdr, &slay));
    CHECK(slay.s1_w == 960U && slay.s1_h == 540U);
    CHECK(slay.pad_x == 1U && slay.pad_y == 1U && slay.elem_fmt == FSR4_ANE_SCRATCH_FMT_FP8_E4M3FN);
    CHECK(slay.pixel_stride_bytes == 16U && slay.row_stride_bytes == 30752U);

    /* 2. Default reserved0 == 0 & reserved1 == 0 -> pad_x=1, pad_y=1, elem_fmt=0, tight stride */
    hdr.width = 3840U;
    hdr.height = 2160U;
    hdr.reserved0 = 0U;
    hdr.reserved1 = 0U;
    fsr4_ane_header_finalize(&hdr);
    CHECK(fsr4_ane_validate_header(&hdr, &geom));
    CHECK(geom.grid_w == 1920U && geom.grid_h == 1080U);
    CHECK(fsr4_ane_decode_scratch_layout(&hdr, &slay));
    CHECK(slay.pad_x == 1U && slay.pad_y == 1U && slay.elem_fmt == 0U);
    CHECK(slay.row_stride_bytes == (1920U + 2U) * 16U); /* 30752 */

    /* 3. FP16 scratch format (32 bytes/pixel) and 8K bucket stride */
    hdr.width = 2560U;
    hdr.height = 1440U;
    hdr.reserved0 = 61472U;
    hdr.reserved1 = fsr4_ane_pack_scratch_reserved1(1U, 1U, FSR4_ANE_SCRATCH_FMT_FP16);
    fsr4_ane_header_finalize(&hdr);
    CHECK(fsr4_ane_validate_header(&hdr, &geom));
    CHECK(fsr4_ane_decode_scratch_layout(&hdr, &slay));
    CHECK(slay.pixel_stride_bytes == 32U && slay.row_stride_bytes == 61472U);

    /* 4. Rejections */
    /* 4a. Legacy non-scratch header MUST reject non-zero reserved0/reserved1 */
    Fsr4AneSentinelHeader leg;
    memset(&leg, 0, sizeof(leg));
    leg.mode = FSR4_ANE_MODE_PURE_ANE;
    leg.width = 1920U;
    leg.height = 1080U;
    leg.in_channels = 7U;
    leg.out_channels = 8U;
    fsr4_ane_header_finalize(&leg);
    CHECK(fsr4_ane_validate_header(&leg, NULL));
    leg.reserved0 = 30752U;
    leg.checksum = fsr4_ane_header_checksum(&leg);
    CHECK(!fsr4_ane_validate_header(&leg, NULL));
    leg.reserved0 = 0U;
    leg.reserved1 = 0x0101U;
    leg.checksum = fsr4_ane_header_checksum(&leg);
    CHECK(!fsr4_ane_validate_header(&leg, NULL));

    /* 4b. Scratch header missing buffer flags or wrong channels or invalid elem_fmt/stride */
    Fsr4AneSentinelHeader bad = hdr;
    bad.flags &= ~FSR4_ANE_FLAG_OUTPUT_IS_BUFFER;
    fsr4_ane_header_finalize(&bad);
    CHECK(!fsr4_ane_validate_header(&bad, NULL));

    bad = hdr;
    bad.in_channels = 7U;
    fsr4_ane_header_finalize(&bad);
    CHECK(!fsr4_ane_validate_header(&bad, NULL));

    bad = hdr;
    bad.reserved1 = fsr4_ane_pack_scratch_reserved1(1U, 1U, 3U); /* invalid fmt */
    fsr4_ane_header_finalize(&bad);
    CHECK(!fsr4_ane_validate_header(&bad, NULL));

    bad = hdr;
    bad.reserved1 = 0x01000101U; /* non-zero upper byte */
    fsr4_ane_header_finalize(&bad);
    CHECK(!fsr4_ane_validate_header(&bad, NULL));

    bad = hdr;
    bad.reserved0 = 1024U; /* too small */
    fsr4_ane_header_finalize(&bad);
    CHECK(!fsr4_ane_validate_header(&bad, NULL));

    /* 5. Post-stem HWX cache lookup MUST NOT collide with legacy 28->32 tile/pure HWX */
    char dir_tmpl[] = "/tmp/fsr4-pstem-cache-XXXXXX";
    char *dir = mkdtemp(dir_tmpl);
    CHECK(dir != NULL);
    char leg_tile[512], leg_pure[512], ps_tile[512], resolved[512];
    snprintf(leg_tile, sizeof(leg_tile), "%s/fsr4_default_h16_tile_1080p.hwx", dir);
    snprintf(leg_pure, sizeof(leg_pure), "%s/fsr4_default_h16_pure_960x124.hwx", dir);
    snprintf(ps_tile,  sizeof(ps_tile),  "%s/fsr4_default_h16_post_stem_tile_1080p.hwx", dir);
    create_dummy_file(leg_tile);
    create_dummy_file(leg_pure);

    Fsr4AneSentinelHeader thdr;
    memset(&thdr, 0, sizeof(thdr));
    thdr.mode = FSR4_ANE_MODE_HYBRID_TILE;
    thdr.flags = FSR4_ANE_FLAG_SCRATCH_POST_STEM |
                 FSR4_ANE_FLAG_INPUT_IS_BUFFER |
                 FSR4_ANE_FLAG_OUTPUT_IS_BUFFER;
    thdr.width = 1920U;
    thdr.height = 1080U;
    thdr.in_channels = 16U;
    thdr.out_channels = 16U;
    thdr.tile_y = 832U;
    thdr.tile_w = 1920U;
    thdr.tile_h = 248U;
    fsr4_ane_header_finalize(&thdr);
    Fsr4AneGeometry tgeom;
    CHECK(fsr4_ane_validate_header(&thdr, &tgeom));
    CHECK(tgeom.grid_w == 960U && tgeom.grid_h == 124U);
    CHECK(ane_cache_resolve_hwx(dir, DRM_ANE_CHIP_H16, &thdr, &tgeom, resolved, sizeof(resolved)) == -ENOENT);

    create_dummy_file(ps_tile);
    CHECK(ane_cache_resolve_hwx(dir, DRM_ANE_CHIP_H16, &thdr, &tgeom, resolved, sizeof(resolved)) == 0);
    CHECK(strcmp(resolved, ps_tile) == 0);

    unlink(leg_tile);
    unlink(leg_pure);
    unlink(ps_tile);
    rmdir(dir);
}

static void record_scratch_sentinel_hndl(
    VkDevice dev,
    VkCommandBuffer cmd,
    uint16_t mode,
    uint32_t extra_flags,
    uint32_t width,
    uint32_t height,
    uint32_t row_stride_bytes,
    uint32_t reserved1,
    uint32_t frame_idx,
    VkBuffer scratch_buf,
    uint64_t in_off,
    uint64_t in_range,
    uint64_t out_off,
    uint64_t out_range,
    VkBuffer status_buf)
{
    PFN_vkCmdPushConstants pfn_pc = (PFN_vkCmdPushConstants)vkGetDeviceProcAddr(dev, "vkCmdPushConstants");
    PFN_vkCmdDispatch pfn_disp = (PFN_vkCmdDispatch)vkGetDeviceProcAddr(dev, "vkCmdDispatch");

    uint8_t payload[sizeof(Fsr4AneSentinelHeader) + sizeof(Fsr4AneVkHandlesExt)];
    Fsr4AneSentinelHeader hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.mode = mode;
    hdr.flags = FSR4_ANE_FLAG_SCRATCH_POST_STEM |
                FSR4_ANE_FLAG_INPUT_IS_BUFFER |
                FSR4_ANE_FLAG_OUTPUT_IS_BUFFER |
                extra_flags;
    hdr.width = width;
    hdr.height = height;
    hdr.in_channels = 16U;
    hdr.out_channels = 16U;
    hdr.frame_index = frame_idx;
    hdr.reserved0 = row_stride_bytes;
    hdr.reserved1 = reserved1;
    fsr4_ane_header_finalize(&hdr);

    Fsr4AneVkHandlesExt ext;
    memset(&ext, 0, sizeof(ext));
    ext.flags = FSR4_ANE_EXT_FLAG_IN_IS_BUFFER | FSR4_ANE_EXT_FLAG_OUT_IS_BUFFER;
    ext.in_vk_images[0] = (uint64_t)(uintptr_t)scratch_buf;
    ext.in_vk_images[1] = in_off;
    ext.in_vk_images[2] = in_range;
    ext.out_vk_images[0] = (uint64_t)(uintptr_t)scratch_buf;
    ext.out_vk_images[1] = out_off;
    ext.out_vk_images[2] = out_range;
    ext.status_vk_buffer = (uint64_t)(uintptr_t)status_buf;
    ext.status_vk_offset = 0U;
    fsr4_ane_handles_ext_finalize(&ext);

    memcpy(payload, &hdr, sizeof(hdr));
    memcpy(payload + sizeof(hdr), &ext, sizeof(ext));
    pfn_pc(cmd, (VkPipelineLayout)(uintptr_t)0x4000ULL, VK_SHADER_STAGE_COMPUTE_BIT,
           0U, (uint32_t)sizeof(payload), payload);
    pfn_disp(cmd, 1U, 1U, 1U);
}

static void test_scratch_post_stem_routes_and_submits(void) {
    char dir_tmpl[] = "/tmp/fsr4-scratch-sub-XXXXXX";
    char *dir = mkdtemp(dir_tmpl);
    CHECK(dir != NULL);

    fsr4_hybrid_weights_t syn;
    CHECK(fsr4_hybrid_weights_init_synthetic(256U, &syn));
    char wpath[512], s1_hwx[512], ps_tile_hwx[512], ps_pure_hwx[512];
    snprintf(wpath,       sizeof(wpath),       "%s/fsr4_default.fsr4w", dir);
    snprintf(s1_hwx,      sizeof(s1_hwx),      "%s/fsr4_default_h16_scale1_1080p.hwx", dir);
    snprintf(ps_tile_hwx, sizeof(ps_tile_hwx), "%s/fsr4_default_h16_post_stem_tile_1080p.hwx", dir);
    snprintf(ps_pure_hwx, sizeof(ps_pure_hwx), "%s/fsr4_default_h16_post_stem_1080p.hwx", dir);
    CHECK(fsr4_hybrid_save_weights_cache(&syn, wpath));
    fsr4_hybrid_weights_free(&syn);
    create_dummy_file(s1_hwx);

    setenv("AURORA_FSR4_ANE_CACHE_DIR", dir, 1);
    unsetenv("AURORA_FSR4_ANE_WEIGHTS");
    unsetenv("AURORA_FSR4_ANE_HWX");
    unsetenv("AURORA_FSR4_ANE_MODE");

    VkInstance inst = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue q = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    DeviceData *dd = setup_rich_mock_device(true, 2U, &inst, &dev, &q, &pool);
    dd->ane_info.chip_family = DRM_ANE_CHIP_H16;
    dd->gpu_cores = 40U;
    dd->gpu_fp16_supported = true;
    dd->gpu_cmat_f16_8x8 = true;
    dd->phys_props.limits.minStorageBufferOffsetAlignment = 256U; /* Exercises 66547328 % 256 == 128 */

    PFN_vkAllocateCommandBuffers pfn_acb = (PFN_vkAllocateCommandBuffers)vkGetDeviceProcAddr(dev, "vkAllocateCommandBuffers");
    PFN_vkBeginCommandBuffer pfn_bcb = (PFN_vkBeginCommandBuffer)vkGetDeviceProcAddr(dev, "vkBeginCommandBuffer");
    PFN_vkEndCommandBuffer pfn_ecb = (PFN_vkEndCommandBuffer)vkGetDeviceProcAddr(dev, "vkEndCommandBuffer");
    PFN_vkCmdDispatch pfn_disp = (PFN_vkCmdDispatch)vkGetDeviceProcAddr(dev, "vkCmdDispatch");
    PFN_vkQueueSubmit pfn_sub1 = (PFN_vkQueueSubmit)vkGetDeviceProcAddr(dev, "vkQueueSubmit");
    PFN_vkQueueSubmit2 pfn_sub2 = (PFN_vkQueueSubmit2)vkGetDeviceProcAddr(dev, "vkQueueSubmit2");
    PFN_vkDestroyDevice pfn_dd = (PFN_vkDestroyDevice)vkGetDeviceProcAddr(dev, "vkDestroyDevice");
    PFN_vkDestroyInstance pfn_di = (PFN_vkDestroyInstance)vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkDestroyInstance");

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1U,
    };
    CHECK(pfn_acb(dev, &cbai, &cmd) == VK_SUCCESS);
    VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    VkBuffer scratch_buf = (VkBuffer)(uintptr_t)0x7700ULL;
    VkBuffer status_buf = (VkBuffer)(uintptr_t)0x8830ULL;
    VkFence caller_fence = (VkFence)(uintptr_t)0x9930ULL;
    VkSemaphore caller_sig = (VkSemaphore)(uintptr_t)0x9940ULL;

    const uint32_t stride_4k = 30752U;
    const uint32_t res1_fp8 = fsr4_ane_pack_scratch_reserved1(1U, 1U, FSR4_ANE_SCRATCH_FMT_FP8_E4M3FN);
    const uint64_t in_off = 0ULL;
    const uint64_t out_off = 66547328ULL;
    const uint64_t slice_bytes = 33273664ULL;

    /* 1. AUTO without post_stem_tile .hwx (even though scale1 .hwx exists!) -> GPU_FP16 cmat-8x8! */
    CHECK(pfn_bcb(cmd, &bi) == VK_SUCCESS);
    record_scratch_sentinel_hndl(dev, cmd, FSR4_ANE_MODE_AUTO, 0U, 1920U, 1080U,
                                 stride_4k, res1_fp8, 1U,
                                 scratch_buf, in_off, slice_bytes, out_off, slice_bytes, status_buf);
    pfn_disp(cmd, 4U, 4U, 1U); /* Post-sentinel postpass on cmd_post */
    CHECK(pfn_ecb(cmd) == VK_SUCCESS);

    TrackedCommandBuffer *cb = layer_find_cmd_buf(cmd);
    CHECK(cb && cb->reset.has_sentinel && cb->reset.split_active && cb->reset.split_post_has_cmds);
    CHECK(cb->sentinel_route.route == VK_HYBRID_ROUTE_GPU_FP16);
    CHECK(cb->sentinel_res.in_buffer == scratch_buf && cb->sentinel_res.in_offset == in_off);
    CHECK(cb->sentinel_res.out_buffer == scratch_buf && cb->sentinel_res.out_offset == out_off);

    g_rm.submit_v1_calls = 0U;
    g_rm.timeline_exec_calls = 0U;
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1U,
        .pCommandBuffers = &cmd,
        .signalSemaphoreCount = 1U,
        .pSignalSemaphores = &caller_sig,
    };
    CHECK(pfn_sub1(q, 1U, &si, caller_fence) == VK_SUCCESS);
    CHECK(g_rm.timeline_exec_calls == 0U);
    CHECK(g_rm.submit_v1_calls == 1U);
    CHECK(g_rm.last_v1_cmds[0][0] == cmd);
    CHECK(g_rm.last_v1_cmds[0][1] == dd->hybrid.slots[0].cmd_gpu_unet);
    CHECK(g_rm.last_v1_cmds[0][2] == cb->split_cmd_post);

    /* Also verify vkQueueSubmit2 on GPU_FP16 scratch path */
    g_rm.submit_v2_calls = 0U;
    VkCommandBufferSubmitInfo cbsi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
        .commandBuffer = cmd,
    };
    VkSemaphoreSubmitInfo ssi = {
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
        .semaphore = caller_sig,
    };
    VkSubmitInfo2 si2 = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
        .commandBufferInfoCount = 1U,
        .pCommandBufferInfos = &cbsi,
        .signalSemaphoreInfoCount = 1U,
        .pSignalSemaphoreInfos = &ssi,
    };
    CHECK(pfn_sub2(q, 1U, &si2, caller_fence) == VK_SUCCESS);
    CHECK(g_rm.submit_v2_calls == 1U);

    /* 2. Arbitrary non-standard resolution (1600x900) in AUTO -> GPU_FP16 seamlessly! */
    CHECK(pfn_bcb(cmd, &bi) == VK_SUCCESS);
    record_scratch_sentinel_hndl(dev, cmd, FSR4_ANE_MODE_AUTO, 0U, 1600U, 900U,
                                 stride_4k, res1_fp8, 2U,
                                 scratch_buf, in_off, slice_bytes, out_off, slice_bytes, status_buf);
    CHECK(pfn_ecb(cmd) == VK_SUCCESS);
    CHECK(cb->reset.has_sentinel && cb->sentinel_route.route == VK_HYBRID_ROUTE_GPU_FP16);

    /* 3. Explicit HYBRID_SCALE1 -> GPU S1 enc -> ANE S2+3 -> GPU S1 dec -> ScratchBuffer */
    dd->ane.loaded_mode = FSR4_ANE_MODE_HYBRID_SCALE1;
    dd->ane.loaded_grid_w = 480U;
    dd->ane.loaded_grid_h = 270U;
    dd->ane.loaded_ane_in_c = 32U;
    dd->ane.loaded_ane_out_c = 16U;

    setenv("AURORA_FSR4_ANE_MODE", "scale1", 1);
    CHECK(pfn_bcb(cmd, &bi) == VK_SUCCESS);
    record_scratch_sentinel_hndl(dev, cmd, FSR4_ANE_MODE_AUTO, 0U, 1920U, 1080U,
                                 stride_4k, res1_fp8, 3U,
                                 scratch_buf, in_off, slice_bytes, out_off, slice_bytes, status_buf);
    pfn_disp(cmd, 2U, 2U, 1U);
    CHECK(pfn_ecb(cmd) == VK_SUCCESS);
    CHECK(cb->reset.has_sentinel && cb->sentinel_route.route == VK_HYBRID_ROUTE_HYBRID_SCALE1);

    g_rm.submit_v1_calls = 0U;
    g_rm.timeline_exec_calls = 0U;
    CHECK(pfn_sub1(q, 1U, &si, caller_fence) == VK_SUCCESS);
    CHECK(g_rm.timeline_exec_calls == 1U);
    CHECK(g_rm.submit_v1_calls == 2U);
    CHECK(g_rm.last_v1_cmds[0][1] == dd->hybrid.slots[0].cmd_s1_enc);
    CHECK(g_rm.last_v1_cmds[1][0] == dd->hybrid.slots[0].cmd_s1_dec);
    CHECK(g_rm.last_v1_cmds[1][1] == cb->split_cmd_post);

    /* 4. Explicit HYBRID_TILE WITH ABI v3.3 + post_stem_tile .hwx -> concurrent HYBRID_TILE (80% GPU || 20% ANE)! */
    create_dummy_file(ps_tile_hwx);
    dd->ane_info.timeline_multibank_supported = true;
    dd->opaque_timeline_supported = true;
    dd->ane.loaded_mode = FSR4_ANE_MODE_HYBRID_TILE;
    dd->ane.loaded_grid_w = 960U;
    dd->ane.loaded_grid_h = 124U;
    dd->ane.loaded_ane_in_c = 16U;
    dd->ane.loaded_ane_out_c = 16U;

    /* At 1080p, AUTO prefers fast GPU_FP16; explicit HYBRID_TILE uses the 1080p tile .hwx */
    setenv("AURORA_FSR4_ANE_MODE", "tile", 1);
    CHECK(pfn_bcb(cmd, &bi) == VK_SUCCESS);
    record_scratch_sentinel_hndl(dev, cmd, FSR4_ANE_MODE_AUTO, 0U, 1920U, 1080U,
                                 stride_4k, res1_fp8, 4U,
                                 scratch_buf, in_off, slice_bytes, out_off, slice_bytes, status_buf);
    pfn_disp(cmd, 2U, 2U, 1U);
    CHECK(pfn_ecb(cmd) == VK_SUCCESS);
    CHECK(cb->reset.has_sentinel && cb->sentinel_route.route == VK_HYBRID_ROUTE_HYBRID_TILE);
    CHECK(cb->sentinel_route.ane_geom.ane_in_channels == 16U);
    CHECK(cb->sentinel_route.ane_geom.ane_out_channels == 16U);
    unsetenv("AURORA_FSR4_ANE_MODE");

    g_rm.submit_v2_calls = 0U;
    g_rm.timeline_exec_calls = 0U;
    CHECK(pfn_sub2(q, 1U, &si2, caller_fence) == VK_SUCCESS);
    CHECK(g_rm.timeline_exec_calls == 1U);
    CHECK(g_rm.submit_v2_calls == 3U); /* Stage 1 (pack ANE) -> Stage 2b (GPU 80%) -> Stage 3 (unpack ANE + post) */

    /* 5. Explicit PURE_ANE post-stem with post_stem .hwx */
    create_dummy_file(ps_pure_hwx);
    dd->ane.loaded_mode = FSR4_ANE_MODE_PURE_ANE;
    dd->ane.loaded_grid_w = 960U;
    dd->ane.loaded_grid_h = 540U;
    dd->ane.loaded_ane_in_c = 16U;
    dd->ane.loaded_ane_out_c = 16U;

    setenv("AURORA_FSR4_ANE_MODE", "pure", 1);
    CHECK(pfn_bcb(cmd, &bi) == VK_SUCCESS);
    record_scratch_sentinel_hndl(dev, cmd, FSR4_ANE_MODE_AUTO, 0U, 1920U, 1080U,
                                 stride_4k, res1_fp8, 5U,
                                 scratch_buf, in_off, slice_bytes, out_off, slice_bytes, status_buf);
    CHECK(pfn_ecb(cmd) == VK_SUCCESS);
    CHECK(cb->reset.has_sentinel && cb->sentinel_route.route == VK_HYBRID_ROUTE_PURE_ANE);

    g_rm.submit_v1_calls = 0U;
    g_rm.timeline_exec_calls = 0U;
    CHECK(pfn_sub1(q, 1U, &si, caller_fence) == VK_SUCCESS);
    CHECK(g_rm.timeline_exec_calls == 1U);
    CHECK(g_rm.submit_v1_calls == 2U);

    /* 6. PROBE_ONLY with SCRATCH_POST_STEM when ANE quarantined -> still ACKs via GPU_FP16 */
    unsetenv("AURORA_FSR4_ANE_MODE");
    atomic_store(&dd->ane.session_quarantined, true);
    g_rm.fill_buffer_calls = 0U;
    g_rm.last_fill_words[0] = 0U;
    CHECK(pfn_bcb(cmd, &bi) == VK_SUCCESS);
    record_scratch_sentinel_hndl(dev, cmd, FSR4_ANE_MODE_AUTO, FSR4_ANE_FLAG_PROBE_ONLY, 1920U, 1080U,
                                 stride_4k, res1_fp8, 6U,
                                 scratch_buf, in_off, slice_bytes, out_off, slice_bytes, status_buf);
    CHECK(pfn_ecb(cmd) == VK_SUCCESS);
    CHECK(g_rm.fill_buffer_calls == 4U);
    CHECK(g_rm.last_fill_words[0] == FSR4_ANE_STATUS_LAYER_ACK);

    unsetenv("AURORA_FSR4_ANE_MODE");
    unsetenv("AURORA_FSR4_ANE_CACHE_DIR");
    pfn_dd(dev, NULL);
    pfn_di(inst, NULL);

    unlink(wpath);
    unlink(s1_hwx);
    unlink(ps_tile_hwx);
    unlink(ps_pure_hwx);
    rmdir(dir);
}

/* -------------------------------------------------------------------------
 * 29. Overnight IQ/Speed: preset-aware reserved1 + .fsr4w / .hwx cache policy
 * ------------------------------------------------------------------------- */
static void test_overnight_preset_aware_protocol_and_cache(void) {
    char dir_tmpl[] = "/tmp/fsr4_preset_XXXXXX";
    char *dir = mkdtemp(dir_tmpl);
    CHECK(dir != NULL);

    /* Preset reserved1 roundtrip & validation */
    for (uint32_t p = 0U; p <= FSR4_ANE_PRESET_MAX; ++p) {
        Fsr4AneSentinelHeader hdr;
        memset(&hdr, 0, sizeof(hdr));
        hdr.mode = FSR4_ANE_MODE_AUTO;
        hdr.flags = FSR4_ANE_FLAG_SCRATCH_POST_STEM |
                    FSR4_ANE_FLAG_INPUT_IS_BUFFER |
                    FSR4_ANE_FLAG_OUTPUT_IS_BUFFER;
        hdr.width = 1920U;
        hdr.height = 1080U;
        hdr.in_channels = 16U;
        hdr.out_channels = 16U;
        hdr.reserved0 = 967U * 16U;
        hdr.reserved1 = fsr4_ane_pack_scratch_reserved1_preset(1U, 1U, FSR4_ANE_SCRATCH_FMT_FP8_E4M3FN, true, p);
        fsr4_ane_header_finalize(&hdr);

        Fsr4AneScratchLayout slay;
        CHECK(fsr4_ane_decode_scratch_layout(&hdr, &slay));
        CHECK(slay.has_preset && slay.preset == p);
        uint32_t extracted = 99U;
        CHECK(fsr4_ane_header_extract_preset(&hdr, &extracted) && extracted == p);
    }

    /* Invalid preset (>5) or invalid reserved top bits must be rejected */
    {
        Fsr4AneSentinelHeader bad;
        memset(&bad, 0, sizeof(bad));
        bad.flags = FSR4_ANE_FLAG_SCRATCH_POST_STEM | FSR4_ANE_FLAG_INPUT_IS_BUFFER | FSR4_ANE_FLAG_OUTPUT_IS_BUFFER;
        bad.width = 1920U;
        bad.height = 1080U;
        bad.in_channels = 16U;
        bad.out_channels = 16U;
        bad.reserved0 = 967U * 16U;
        bad.reserved1 = ((uint32_t)(FSR4_ANE_SCRATCH_PRESET_VALID_BIT | 6U) << 24) | 0x00000101U;
        Fsr4AneScratchLayout slay;
        CHECK(!fsr4_ane_decode_scratch_layout(&bad, &slay));
        bad.reserved1 = 0x40000101U;
        CHECK(!fsr4_ane_decode_scratch_layout(&bad, &slay));
    }

    /* Cache lookup: p0..p4 prefer _p<preset> and fall back to default; p5 refuses fallback */
    char def_w[512], p2_w[512], p5_w[512], out[512];
    snprintf(def_w, sizeof(def_w), "%s/fsr4_default.fsr4w", dir);
    snprintf(p2_w, sizeof(p2_w), "%s/fsr4_default_p2.fsr4w", dir);
    snprintf(p5_w, sizeof(p5_w), "%s/fsr4_default_p5.fsr4w", dir);
    create_dummy_file(def_w);

    unsetenv("AURORA_FSR4_ANE_STRICT_PRESET");
    bool used_fb = false;
    CHECK(vk_hybrid_resolve_weights_path_preset(dir, 0ULL, true, 1U, &used_fb, out, sizeof(out)) == 0);
    CHECK(strcmp(out, def_w) == 0 && used_fb);
    CHECK(vk_hybrid_resolve_weights_path_preset(dir, 0ULL, true, 5U, &used_fb, out, sizeof(out)) == -ENOENT);

    create_dummy_file(p2_w);
    create_dummy_file(p5_w);
    used_fb = true;
    CHECK(vk_hybrid_resolve_weights_path_preset(dir, 0ULL, true, 2U, &used_fb, out, sizeof(out)) == 0);
    CHECK(strcmp(out, p2_w) == 0 && !used_fb);
    used_fb = true;
    CHECK(vk_hybrid_resolve_weights_path_preset(dir, 0ULL, true, 5U, &used_fb, out, sizeof(out)) == 0);
    CHECK(strcmp(out, p5_w) == 0 && !used_fb);

    /* STRICT_PRESET=1 refuses fallback for p1 when p1 file missing */
    setenv("AURORA_FSR4_ANE_STRICT_PRESET", "1", 1);
    CHECK(vk_hybrid_resolve_weights_path_preset(dir, 0ULL, true, 1U, &used_fb, out, sizeof(out)) == -ENOENT);
    CHECK(vk_hybrid_resolve_weights_path_preset(dir, 0ULL, true, 2U, &used_fb, out, sizeof(out)) == 0);
    unsetenv("AURORA_FSR4_ANE_STRICT_PRESET");

    /* HWX preset cache lookup: p5 refuses fallback, p1 falls back to standard */
    char def_hwx[512], p5_hwx[512];
    snprintf(def_hwx, sizeof(def_hwx), "%s/fsr4_default_h16_post_stem_1080p.hwx", dir);
    snprintf(p5_hwx, sizeof(p5_hwx), "%s/fsr4_default_p5_h16_post_stem_1080p.hwx", dir);
    create_dummy_file(def_hwx);

    Fsr4AneSentinelHeader hwx_hdr;
    Fsr4AneGeometry hwx_geom;
    memset(&hwx_hdr, 0, sizeof(hwx_hdr));
    hwx_hdr.mode = FSR4_ANE_MODE_PURE_ANE;
    hwx_hdr.flags = FSR4_ANE_FLAG_SCRATCH_POST_STEM | FSR4_ANE_FLAG_INPUT_IS_BUFFER | FSR4_ANE_FLAG_OUTPUT_IS_BUFFER;
    hwx_hdr.width = 1920U;
    hwx_hdr.height = 1080U;
    hwx_hdr.in_channels = 16U;
    hwx_hdr.out_channels = 16U;
    hwx_hdr.reserved0 = 967U * 16U;
    hwx_hdr.reserved1 = fsr4_ane_pack_scratch_reserved1_preset(1U, 1U, FSR4_ANE_SCRATCH_FMT_FP8_E4M3FN, true, 1U);
    fsr4_ane_header_finalize(&hwx_hdr);
    CHECK(fsr4_ane_validate_header(&hwx_hdr, &hwx_geom));
    CHECK(ane_cache_resolve_hwx(dir, DRM_ANE_CHIP_H16, &hwx_hdr, &hwx_geom, out, sizeof(out)) == 0);
    CHECK(strcmp(out, def_hwx) == 0);

    hwx_hdr.reserved1 = fsr4_ane_pack_scratch_reserved1_preset(1U, 1U, FSR4_ANE_SCRATCH_FMT_FP8_E4M3FN, true, 5U);
    fsr4_ane_header_finalize(&hwx_hdr);
    CHECK(ane_cache_resolve_hwx(dir, DRM_ANE_CHIP_H16, &hwx_hdr, &hwx_geom, out, sizeof(out)) == -ENOENT);
    create_dummy_file(p5_hwx);
    CHECK(ane_cache_resolve_hwx(dir, DRM_ANE_CHIP_H16, &hwx_hdr, &hwx_geom, out, sizeof(out)) == 0);
    CHECK(strcmp(out, p5_hwx) == 0);

    /* AURORA_FSR4_ANE_GPU_FRACTION env override */
    setenv("AURORA_FSR4_ANE_GPU_FRACTION", "0.68", 1);
    fsr4_hybrid_policy_config_t pcfg;
    fsr4_hybrid_policy_default_config(&pcfg);
    fsr4_hybrid_policy_apply_env(&pcfg);
    CHECK(pcfg.gpu_fraction_override > 0.679f && pcfg.gpu_fraction_override < 0.681f);
    fsr4_hybrid_policy_decision_t pdec = fsr4_hybrid_select_mode(3840U, 2160U, 40U, true, &pcfg);
    CHECK(pdec.mode == FSR4_MODE_HYBRID_TILE);
    CHECK(pdec.gpu_fraction > 0.679f && pdec.gpu_fraction < 0.681f);
    unsetenv("AURORA_FSR4_ANE_GPU_FRACTION");

    unlink(def_w);
    unlink(p2_w);
    unlink(p5_w);
    unlink(def_hwx);
    unlink(p5_hwx);
    rmdir(dir);
}

/* -------------------------------------------------------------------------
 * 30. Overnight perf: timelineSemaphore auto-enable, route memoization,
 *     and zero extra empty QueueSubmit when caller_fence == VK_NULL_HANDLE
 * ------------------------------------------------------------------------- */
static void test_overnight_perf_route_cache_timeline_and_fence(void) {
    char dir_tmpl[] = "/tmp/fsr4_perf_XXXXXX";
    char *dir = mkdtemp(dir_tmpl);
    CHECK(dir != NULL);

    char wpath[512], ps_pure_hwx[512];
    snprintf(wpath, sizeof(wpath), "%s/fsr4_default.fsr4w", dir);
    snprintf(ps_pure_hwx, sizeof(ps_pure_hwx), "%s/fsr4_default_h16_post_stem_1080p.hwx", dir);
    {
        fsr4_hybrid_weights_t syn;
        CHECK(fsr4_hybrid_weights_init_synthetic(256U, &syn));
        CHECK(fsr4_hybrid_save_weights_cache(&syn, wpath));
        fsr4_hybrid_weights_free(&syn);
    }
    create_dummy_file(ps_pure_hwx);

    setenv("AURORA_FSR4_ANE_CACHE_DIR", dir, 1);
    setenv("AURORA_FSR4_ANE_MODE", "pure", 1);
    unsetenv("AURORA_FSR4_ANE_DISABLE_CMAT");

    /* 1. Verify layer_vkCreateDevice auto-enables timelineSemaphore even when caller omits it */
    {
        g_hyb_mock_advertise_cmat = true;
        memset(&g_rm, 0, sizeof(g_rm));
        VkLayerInstanceLink il = { .pfnNextGetInstanceProcAddr = hyb_gipa };
        VkLayerInstanceCreateInfo lici = {
            .sType = VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO,
            .function = VK_LAYER_LINK_INFO,
            .u.pLayerInfo = &il,
        };
        VkInstanceCreateInfo ici = { .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pNext = &lici };
        PFN_vkCreateInstance pfn_ci = (PFN_vkCreateInstance)vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkCreateInstance");
        PFN_vkEnumeratePhysicalDevices pfn_epd = (PFN_vkEnumeratePhysicalDevices)vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkEnumeratePhysicalDevices");
        PFN_vkCreateDevice pfn_cd = (PFN_vkCreateDevice)vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkCreateDevice");
        PFN_vkDestroyInstance pfn_di = (PFN_vkDestroyInstance)vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkDestroyInstance");

        VkInstance inst_tl = VK_NULL_HANDLE;
        CHECK(pfn_ci(&ici, NULL, &inst_tl) == VK_SUCCESS);
        uint32_t pd_cnt = 1U;
        VkPhysicalDevice pd = VK_NULL_HANDLE;
        CHECK(pfn_epd(inst_tl, &pd_cnt, &pd) == VK_SUCCESS);

        VkLayerDeviceLink dl = {
            .pfnNextGetInstanceProcAddr = hyb_gipa,
            .pfnNextGetDeviceProcAddr = rm_gdpa,
        };
        VkLayerDeviceCreateInfo ldci = {
            .sType = VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO,
            .function = VK_LAYER_LINK_INFO,
            .u.pLayerInfo = &dl,
        };
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci = {
            .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            .queueFamilyIndex = 0U,
            .queueCount = 1U,
            .pQueuePriorities = &prio,
        };
        VkDeviceCreateInfo dci = {
            .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
            .pNext = &ldci,
            .queueCreateInfoCount = 1U,
            .pQueueCreateInfos = &qci,
        };
        VkDevice dev_tl = VK_NULL_HANDLE;
        CHECK(pfn_cd(pd, &dci, NULL, &dev_tl) == VK_SUCCESS);
        CHECK(g_hyb_mock_saw_tl_feat);
        PFN_vkDestroyDevice pfn_dd_tl = (PFN_vkDestroyDevice)vkGetDeviceProcAddr(dev_tl, "vkDestroyDevice");
        pfn_dd_tl(dev_tl, NULL);
        pfn_di(inst_tl, NULL);
    }

    /* 2. Route cache + caller_fence==VK_NULL_HANDLE recycle_fence attachment */
    VkInstance inst = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue q = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    DeviceData *dd = setup_rich_mock_device(true, 2U, &inst, &dev, &q, &pool);
    dd->ane_info.chip_family = DRM_ANE_CHIP_H16;
    dd->gpu_cores = 40U;
    dd->gpu_fp16_supported = true;
    dd->gpu_cmat_f16_8x8 = true;
    dd->ane.loaded_mode = FSR4_ANE_MODE_PURE_ANE;
    dd->ane.loaded_grid_w = 960U;
    dd->ane.loaded_grid_h = 540U;
    dd->ane.loaded_ane_in_c = 16U;
    dd->ane.loaded_ane_out_c = 16U;
    dd->ane.loaded_has_preset = true;
    dd->ane.loaded_preset = 1U;

    PFN_vkAllocateCommandBuffers pfn_acb = (PFN_vkAllocateCommandBuffers)vkGetDeviceProcAddr(dev, "vkAllocateCommandBuffers");
    PFN_vkBeginCommandBuffer pfn_bcb = (PFN_vkBeginCommandBuffer)vkGetDeviceProcAddr(dev, "vkBeginCommandBuffer");
    PFN_vkEndCommandBuffer pfn_ecb = (PFN_vkEndCommandBuffer)vkGetDeviceProcAddr(dev, "vkEndCommandBuffer");
    PFN_vkQueueSubmit pfn_sub1 = (PFN_vkQueueSubmit)vkGetDeviceProcAddr(dev, "vkQueueSubmit");
    PFN_vkQueueSubmit2 pfn_sub2 = (PFN_vkQueueSubmit2)vkGetDeviceProcAddr(dev, "vkQueueSubmit2");
    PFN_vkDestroyDevice pfn_dd = (PFN_vkDestroyDevice)vkGetDeviceProcAddr(dev, "vkDestroyDevice");
    PFN_vkDestroyInstance pfn_di = (PFN_vkDestroyInstance)vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkDestroyInstance");

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1U,
    };
    CHECK(pfn_acb(dev, &cbai, &cmd) == VK_SUCCESS);

    VkBuffer scratch_buf = (VkBuffer)(uintptr_t)0x9001ULL;
    VkBuffer status_buf  = (VkBuffer)(uintptr_t)0x9002ULL;
    const uint32_t stride_4k = 967U * 16U;
    const uint32_t res1_p1 = fsr4_ane_pack_scratch_reserved1_preset(1U, 1U, FSR4_ANE_SCRATCH_FMT_FP8_E4M3FN, true, 1U);
    const uint64_t slice_bytes = (uint64_t)stride_4k * 543ULL;

    VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };

    /* Frame 1: route cache miss -> populates cache; submit with caller_fence == VK_NULL_HANDLE */
    CHECK(!dd->hybrid.route_cache.valid);
    CHECK(pfn_bcb(cmd, &bi) == VK_SUCCESS);
    record_scratch_sentinel_hndl(dev, cmd, FSR4_ANE_MODE_AUTO, 0U, 1920U, 1080U,
                                 stride_4k, res1_p1, 1U,
                                 scratch_buf, 0ULL, slice_bytes, 66547328ULL, slice_bytes, status_buf);
    CHECK(pfn_ecb(cmd) == VK_SUCCESS);
    CHECK(dd->hybrid.route_cache.valid);
    CHECK(dd->hybrid.route_cache.plan.route == VK_HYBRID_ROUTE_PURE_ANE);

    g_rm.submit_v1_calls = 0U;
    g_rm.empty_submit_v1_calls = 0U;
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1U,
        .pCommandBuffers = &cmd,
    };
    CHECK(pfn_sub1(q, 1U, &si, VK_NULL_HANDLE) == VK_SUCCESS);
    CHECK(g_rm.submit_v1_calls == 2U);
    CHECK(g_rm.empty_submit_v1_calls == 0U); /* recycle_fence attached directly to s3! */
    CHECK(g_rm.last_v1_fences[1] == dd->ane.slots[0].recycle_fence);
    CHECK(dd->ane.slots[0].recycle_fence_pending);

    /* Frame 2: route cache HIT (even if env changes, key matches cached route & refreshes frame_index) */
    TrackedCommandBuffer *cb = layer_find_cmd_buf(cmd);
    CHECK(pfn_bcb(cmd, &bi) == VK_SUCCESS);
    record_scratch_sentinel_hndl(dev, cmd, FSR4_ANE_MODE_AUTO, 0U, 1920U, 1080U,
                                 stride_4k, res1_p1, 2U,
                                 scratch_buf, 0ULL, slice_bytes, 66547328ULL, slice_bytes, status_buf);
    CHECK(pfn_ecb(cmd) == VK_SUCCESS);
    CHECK(cb->sentinel_route.ane_hdr.frame_index == 2U);
    CHECK(fsr4_ane_validate_header(&cb->sentinel_route.ane_hdr, NULL));

    /* Submit2 with caller_fence == VK_NULL_HANDLE also avoids extra empty QueueSubmit2 */
    g_rm.submit_v2_calls = 0U;
    g_rm.empty_submit_v2_calls = 0U;
    VkCommandBufferSubmitInfo cbsi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
        .commandBuffer = cmd,
    };
    VkSubmitInfo2 si2 = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
        .commandBufferInfoCount = 1U,
        .pCommandBufferInfos = &cbsi,
    };
    CHECK(pfn_sub2(q, 1U, &si2, VK_NULL_HANDLE) == VK_SUCCESS);
    CHECK(g_rm.submit_v2_calls == 2U);
    CHECK(g_rm.empty_submit_v2_calls == 0U);
    CHECK(g_rm.last_v2_fences[1] == dd->ane.slots[1].recycle_fence);

    /* Frame 3: switching to preset 5 (missing _p5 file) invalidates route cache & refuses! */
    const uint32_t res1_p5 = fsr4_ane_pack_scratch_reserved1_preset(1U, 1U, FSR4_ANE_SCRATCH_FMT_FP8_E4M3FN, true, 5U);
    CHECK(pfn_bcb(cmd, &bi) == VK_SUCCESS);
    record_scratch_sentinel_hndl(dev, cmd, FSR4_ANE_MODE_AUTO, 0U, 1920U, 1080U,
                                 stride_4k, res1_p5, 3U,
                                 scratch_buf, 0ULL, slice_bytes, 66547328ULL, slice_bytes, status_buf);
    CHECK(pfn_ecb(cmd) == VK_SUCCESS);
    CHECK(!cb->reset.has_sentinel); /* Passthrough instead of corrupting output with mismatched p0..4 weights! */

    unsetenv("AURORA_FSR4_ANE_MODE");
    unsetenv("AURORA_FSR4_ANE_CACHE_DIR");
    pfn_dd(dev, NULL);
    pfn_di(inst, NULL);
    unlink(wpath);
    unlink(ps_pure_hwx);
    rmdir(dir);
}

static void test_p3_micro_cleanups(void) {
    char dir[] = "/tmp/fsr4_p3_XXXXXX";
    CHECK(mkdtemp(dir) != NULL);

    char wpath[512];
    snprintf(wpath, sizeof(wpath), "%s/fsr4_default.fsr4w", dir);
    {
        fsr4_hybrid_weights_t syn;
        CHECK(fsr4_hybrid_weights_init_synthetic(256U, &syn));
        CHECK(fsr4_hybrid_save_weights_cache(&syn, wpath));
        fsr4_hybrid_weights_free(&syn);
    }

    /* Post-stem HYBRID_TILE 1920x1080 -> 80% GPU + 20% ANE (960x124) */
    fsr4_tile_plan_t tp;
    CHECK(fsr4_tile_plan_compute(1920U, 1080U, 0.80f, FSR4_TILE_DEFAULT_HALO_PX, &tp));
    char ps_tile_hwx[512];
    snprintf(ps_tile_hwx, sizeof(ps_tile_hwx), "%s/fsr4_default_h16_post_stem_tile_%ux%u.hwx",
             dir, tp.out_w / 2U, tp.ane.padded_h / 2U);
    FILE *fp = fopen(ps_tile_hwx, "wb");
    CHECK(fp != NULL);
    fputc(0, fp);
    fclose(fp);

    setenv("AURORA_FSR4_ANE_CACHE_DIR", dir, 1);
    setenv("AURORA_FSR4_ANE_MODE", "tile", 1);

    VkInstance inst = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue q = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    DeviceData *dd = setup_rich_mock_device(true, 2U, &inst, &dev, &q, &pool);
    dd->ane_info.chip_family = DRM_ANE_CHIP_H16;
    dd->gpu_fp16_supported = true;
    dd->gpu_cmat_f16_8x8 = true;
    dd->gpu_cores = 40U;
    dd->timeline_semaphore_enabled = true;
    dd->ane.tl_slot_done = (VkSemaphore)(uintptr_t)0xD001ULL;
    dd->ane.loaded_mode = FSR4_ANE_MODE_HYBRID_TILE;
    dd->ane.loaded_grid_w = tp.out_w / 2U;
    dd->ane.loaded_grid_h = tp.ane.padded_h / 2U;
    dd->ane.loaded_ane_in_c = 16U;
    dd->ane.loaded_ane_out_c = 16U;
    dd->ane.loaded_model_hash = 0ULL;

    PFN_vkAllocateCommandBuffers pfn_acb = (PFN_vkAllocateCommandBuffers)vkGetDeviceProcAddr(dev, "vkAllocateCommandBuffers");
    PFN_vkBeginCommandBuffer pfn_bcb = (PFN_vkBeginCommandBuffer)vkGetDeviceProcAddr(dev, "vkBeginCommandBuffer");
    PFN_vkEndCommandBuffer pfn_ecb = (PFN_vkEndCommandBuffer)vkGetDeviceProcAddr(dev, "vkEndCommandBuffer");
    PFN_vkQueueSubmit2 pfn_sub2 = (PFN_vkQueueSubmit2)vkGetDeviceProcAddr(dev, "vkQueueSubmit2");
    PFN_vkDestroyDevice pfn_dd = (PFN_vkDestroyDevice)vkGetDeviceProcAddr(dev, "vkDestroyDevice");
    PFN_vkDestroyInstance pfn_di = (PFN_vkDestroyInstance)vkGetInstanceProcAddr(inst, "vkDestroyInstance");

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1U,
    };
    CHECK(pfn_acb(dev, &cbai, &cmd) == VK_SUCCESS);

    VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    VkBuffer scratch_buf = (VkBuffer)(uintptr_t)0xB001ULL;
    VkBuffer status_buf = (VkBuffer)(uintptr_t)0xB002ULL;
    const uint32_t stride_4k = 30752U;
    const uint32_t res1_fp8 = fsr4_ane_pack_scratch_reserved1(1U, 1U, FSR4_ANE_SCRATCH_FMT_FP8_E4M3FN);
    const VkDeviceSize slice_bytes = (VkDeviceSize)stride_4k * 543ULL;

    dd->ane_info.timeline_multibank_supported = true;
    dd->opaque_timeline_supported = true;
    setenv("AURORA_FSR4_ANE_MODE", "tile", 1);
    CHECK(pfn_bcb(cmd, &bi) == VK_SUCCESS);
    record_scratch_sentinel_hndl(dev, cmd, FSR4_ANE_MODE_AUTO, 0U, 1920U, 1080U,
                                 stride_4k, res1_fp8, 42U,
                                 scratch_buf, 0ULL, slice_bytes, 66547328ULL, slice_bytes, status_buf);
    CHECK(pfn_ecb(cmd) == VK_SUCCESS);
    TrackedCommandBuffer *cb = layer_find_cmd_buf(cmd);
    CHECK(cb && cb->reset.has_sentinel && cb->sentinel_route.route == VK_HYBRID_ROUTE_HYBRID_TILE);
    unsetenv("AURORA_FSR4_ANE_MODE");

    /* Submit 4 frames with NON-NULL caller_fence so slot 0 wraps around and recycles via tl_slot_done */
    VkCommandBufferSubmitInfo cbsi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
        .commandBuffer = cmd,
    };
    VkSubmitInfo2 si2 = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
        .commandBufferInfoCount = 1U,
        .pCommandBufferInfos = &cbsi,
    };
    VkFence caller_fence = (VkFence)(uintptr_t)0xF042ULL;

    g_rm.submit_v2_calls = 0U;
    g_rm.empty_submit_v2_calls = 0U;
    g_rm.fill_buffer_calls = 0U;
    g_rm.update_buffer_calls = 0U;
    g_rm.pre_barrier_calls = 0U;
    g_rm.wait_semaphores_calls = 0U;

    CHECK(pfn_sub2(q, 1U, &si2, caller_fence) == VK_SUCCESS);

    /* P3.1: single 16B CmdUpdateBuffer instead of 4x CmdFillBuffer */
    CHECK(g_rm.fill_buffer_calls == 0U);
    CHECK(g_rm.update_buffer_calls == 1U);
    CHECK(g_rm.last_update_buffer == status_buf);
    CHECK(g_rm.last_update_size == 16U);
    CHECK(g_rm.last_update_words[0] == FSR4_ANE_STATUS_LAYER_OK);
    CHECK(g_rm.last_update_words[2] == 42U);

    /* Stage 1 (cmd_tile_pack) AND Stage 2b (cmd_gpu_unet) must BOTH emit pre-compute
     * barriers so Stage 2b stays strictly ordered after Stage 1 (pass0_post) and prior
     * frames' Stage 3 (postpass) even on drivers with sibling compute queues. */
    bool saw_pack_pre = false;
    bool saw_gpu_pre = false;
    for (uint32_t i = 0; i < g_rm.pre_barrier_calls && i < 16U; ++i) {
        if (g_rm.pre_barrier_cmds[i] == dd->hybrid.slots[0].cmd_tile_pack) {
            saw_pack_pre = true;
        }
        if (g_rm.pre_barrier_cmds[i] == dd->hybrid.slots[0].cmd_gpu_unet) {
            saw_gpu_pre = true;
        }
    }
    CHECK(saw_pack_pre);
    CHECK(saw_gpu_pre);

    /* P3.3: exactly 3 QueueSubmit2 calls (s1, s_gpu, s3), ZERO empty 4th submit! */
    CHECK(g_rm.submit_v2_calls == 3U);
    CHECK(g_rm.empty_submit_v2_calls == 0U);
    CHECK(g_rm.last_v2_fences[2] == caller_fence);
    CHECK(g_rm.last_v2_tl_sig_val[2] == 1ULL);
    CHECK(dd->ane.slots[0].slot_done_point == 1ULL);
    CHECK(!dd->ane.slots[0].recycle_fence_pending);

    /* Run 3 more frames so slot 0 wraps around and triggers vkWaitSemaphores(tl_slot_done, 1) */
    for (uint32_t f = 0; f < ANE_FRAME_SLOTS; ++f) {
        CHECK(pfn_sub2(q, 1U, &si2, caller_fence) == VK_SUCCESS);
    }
    CHECK(g_rm.empty_submit_v2_calls == 0U);
    CHECK(g_rm.wait_semaphores_calls >= 1U);
    CHECK(g_rm.last_wait_sem == dd->ane.tl_slot_done);
    CHECK(g_rm.last_wait_sem_val == 1ULL);

    /* Verify standalone GPU_FP16 STILL emits pre-compute barrier */
    setenv("AURORA_FSR4_ANE_MODE", "gpu", 1);
    CHECK(pfn_bcb(cmd, &bi) == VK_SUCCESS);
    record_scratch_sentinel_hndl(dev, cmd, FSR4_ANE_MODE_AUTO, 0U, 1920U, 1080U,
                                 stride_4k, res1_fp8, 43U,
                                 scratch_buf, 0ULL, slice_bytes, 66547328ULL, slice_bytes, status_buf);
    CHECK(pfn_ecb(cmd) == VK_SUCCESS);
    g_rm.pre_barrier_calls = 0U;
    g_rm.empty_submit_v2_calls = 0U;
    CHECK(pfn_sub2(q, 1U, &si2, caller_fence) == VK_SUCCESS);
    CHECK(g_rm.pre_barrier_calls >= 1U);
    CHECK(g_rm.empty_submit_v2_calls == 0U);

    unsetenv("AURORA_FSR4_ANE_MODE");
    unsetenv("AURORA_FSR4_ANE_CACHE_DIR");
    pfn_dd(dev, NULL);
    pfn_di(inst, NULL);
    unlink(wpath);
    unlink(ps_tile_hwx);
    rmdir(dir);
}

static void test_wsplit_dual_half_4bank_dispatch(void) {
    char dir[] = "/tmp/fsr4_wsplit_XXXXXX";
    CHECK(mkdtemp(dir) != NULL);

    char wpath[512];
    snprintf(wpath, sizeof(wpath), "%s/fsr4_default.fsr4w", dir);
    {
        fsr4_hybrid_weights_t syn;
        CHECK(fsr4_hybrid_weights_init_synthetic(256U, &syn));
        CHECK(fsr4_hybrid_save_weights_cache(&syn, wpath));
        fsr4_hybrid_weights_free(&syn);
    }

    /* 3456x1944 @ gpu_fraction=0.84 -> s1_w=1728, ANE strip H=172 -> W-split 2 x 896x172 */
    fsr4_tile_plan_t tp;
    CHECK(fsr4_tile_plan_compute(3456U, 1944U, 0.84f, FSR4_TILE_DEFAULT_HALO_PX, &tp));
    uint32_t grid_h = tp.ane.padded_h / 2U;
    CHECK(grid_h == 172U);

    char ws_hwx[512], full_hwx[512];
    snprintf(ws_hwx, sizeof(ws_hwx), "%s/fsr4_default_h16_post_stem_tile_896x%u.hwx", dir, grid_h);
    snprintf(full_hwx, sizeof(full_hwx), "%s/fsr4_default_h16_post_stem_tile_1728x%u.hwx", dir, grid_h);
    create_dummy_file(ws_hwx);
    create_dummy_file(full_hwx);

    setenv("AURORA_FSR4_ANE_CACHE_DIR", dir, 1);
    setenv("AURORA_FSR4_ANE_MODE", "tile", 1);
    setenv("AURORA_FSR4_ANE_GPU_FRACTION", "0.84", 1);
    unsetenv("AURORA_FSR4_ANE_WSPLIT");
    unsetenv("AURORA_FSR4_ANE_HWX");

    VkInstance inst = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue q = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    DeviceData *dd = setup_rich_mock_device(true, 4U, &inst, &dev, &q, &pool);
    dd->ane_info.chip_family = DRM_ANE_CHIP_H16;
    dd->ane_info.timeline_multibank_supported = true;
    dd->gpu_fp16_supported = true;
    dd->gpu_cmat_f16_8x8 = true;
    dd->gpu_cores = 40U;
    dd->timeline_semaphore_enabled = true;
    dd->ane.tl_slot_done = (VkSemaphore)(uintptr_t)0xD009ULL;
    dd->ane.loaded_mode = FSR4_ANE_MODE_HYBRID_TILE;
    dd->ane.loaded_grid_w = 896U;
    dd->ane.loaded_grid_h = grid_h;
    dd->ane.loaded_ane_in_c = 16U;
    dd->ane.loaded_ane_out_c = 16U;
    dd->ane.loaded_model_hash = 0ULL;
    dd->ane.prog.surfaces[0].layout.row_stride_bytes = 896ULL * 2ULL;
    dd->ane.prog.surfaces[0].layout.plane_stride_bytes = (uint64_t)grid_h * 896ULL * 2ULL;
    dd->ane.prog.surfaces[1].layout.row_stride_bytes = 896ULL * 2ULL;
    dd->ane.prog.surfaces[1].layout.plane_stride_bytes = (uint64_t)grid_h * 896ULL * 2ULL;

    PFN_vkAllocateCommandBuffers pfn_acb = (PFN_vkAllocateCommandBuffers)vkGetDeviceProcAddr(dev, "vkAllocateCommandBuffers");
    PFN_vkBeginCommandBuffer pfn_bcb = (PFN_vkBeginCommandBuffer)vkGetDeviceProcAddr(dev, "vkBeginCommandBuffer");
    PFN_vkEndCommandBuffer pfn_ecb = (PFN_vkEndCommandBuffer)vkGetDeviceProcAddr(dev, "vkEndCommandBuffer");
    PFN_vkQueueSubmit2 pfn_sub2 = (PFN_vkQueueSubmit2)vkGetDeviceProcAddr(dev, "vkQueueSubmit2");
    PFN_vkDestroyDevice pfn_dd = (PFN_vkDestroyDevice)vkGetDeviceProcAddr(dev, "vkDestroyDevice");
    PFN_vkDestroyInstance pfn_di = (PFN_vkDestroyInstance)vkGetInstanceProcAddr(inst, "vkDestroyInstance");

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1U,
    };
    CHECK(pfn_acb(dev, &cbai, &cmd) == VK_SUCCESS);

    VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    VkBuffer scratch_buf = (VkBuffer)(uintptr_t)0xB701ULL;
    VkBuffer status_buf = (VkBuffer)(uintptr_t)0xB702ULL;
    const uint32_t stride_3456 = 27744U; /* (1 + 1728 + 5) * 16 = 27744 bytes */
    const uint32_t res1_fp8 = fsr4_ane_pack_scratch_reserved1(1U, 1U, FSR4_ANE_SCRATCH_FMT_FP8_E4M3FN);
    const VkDeviceSize slice_bytes = (VkDeviceSize)stride_3456 * 975ULL;

    /* 1. Default auto W-split on 3456x1944 selects 2 x 896x172 */
    CHECK(pfn_bcb(cmd, &bi) == VK_SUCCESS);
    record_scratch_sentinel_hndl(dev, cmd, FSR4_ANE_MODE_AUTO, 0U, 3456U, 1944U,
                                 stride_3456, res1_fp8, 100U,
                                 scratch_buf, 0ULL, slice_bytes, 66547328ULL, slice_bytes, status_buf);
    CHECK(pfn_ecb(cmd) == VK_SUCCESS);

    TrackedCommandBuffer *cb = layer_find_cmd_buf(cmd);
    CHECK(cb && cb->reset.has_sentinel);
    CHECK(cb->sentinel_route.route == VK_HYBRID_ROUTE_HYBRID_TILE);
    CHECK(cb->sentinel_route.wsplit == true);
    CHECK(cb->sentinel_route.ane_geom.grid_w == 896U);
    CHECK(cb->sentinel_route.ane_geom.grid_h == 172U);
    CHECK(cb->sentinel_route.wsplit_mid_x == 864U);
    CHECK(cb->sentinel_route.wsplit_half_w == 896U);
    CHECK(cb->sentinel_route.wsplit_right_in_x0 == 832U);
    CHECK(cb->sentinel_route.wsplit_right_src_x == 32U);

    /* 2. Submit 3 frames: verify bank pairs (0,1) -> (2,3) -> (0,1), timeline chaining, and exact pack/unpack PCs */
    VkCommandBufferSubmitInfo cbsi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
        .commandBuffer = cmd,
    };
    VkSubmitInfo2 si2 = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
        .commandBufferInfoCount = 1U,
        .pCommandBufferInfos = &cbsi,
    };
    VkFence caller_fence = (VkFence)(uintptr_t)0xF700ULL;

    g_rm.timeline_exec_calls = 0U;
    g_rm.submit_v2_calls = 0U;
    g_rm.empty_submit_v2_calls = 0U;
    g_rm.scratch_unpack_ane_count = 0U;
    g_rm.scratch_pack_ane_count = 0U;

    CHECK(pfn_sub2(q, 1U, &si2, caller_fence) == VK_SUCCESS);
    CHECK(g_rm.submit_v2_calls == 3U);
    CHECK(g_rm.empty_submit_v2_calls == 0U);
    CHECK(g_rm.timeline_exec_calls == 2U);
    /* Left half: bank 0 waits tl_gpu_to_ane@1, signals tl_ane_to_gpu@1 */
    CHECK(g_rm.timeline_banks[0] == 0U);
    CHECK(g_rm.timeline_wait_syncobjs[0] == dd->ane.ane_wait_syncobj);
    CHECK(g_rm.timeline_sig_syncobjs[0] == dd->ane.ane_signal_syncobj);
    CHECK(g_rm.timeline_wait_pts[0] == 1ULL);
    CHECK(g_rm.timeline_sig_pts[0] == 1ULL);
    /* Right half: bank 1 waits tl_ane_to_gpu@1 (strict chain!), signals tl_ane_to_gpu@2 */
    CHECK(g_rm.timeline_banks[1] == 1U);
    CHECK(g_rm.timeline_wait_syncobjs[1] == dd->ane.ane_signal_syncobj);
    CHECK(g_rm.timeline_sig_syncobjs[1] == dd->ane.ane_signal_syncobj);
    CHECK(g_rm.timeline_wait_pts[1] == 1ULL);
    CHECK(g_rm.timeline_sig_pts[1] == 2ULL);
    /* Stage 1 signaled 1, Stage 3 waited on 2 */
    CHECK(g_rm.last_v2_tl_sig_val[0] == 1ULL);
    CHECK(g_rm.last_v2_tl_wait_val[2] == 2ULL);

    /* Verify exact ScratchUnpackPC (Left & Right) and ScratchPackPC (Left & Right) */
    CHECK(g_rm.scratch_unpack_ane_count == 2U);
    CHECK(g_rm.scratch_unpack_ane_pcs[0][2] == 896U);  /* left dst_w */
    CHECK(g_rm.scratch_unpack_ane_pcs[0][3] == 172U);  /* left dst_h */
    CHECK(g_rm.scratch_unpack_ane_pcs[0][13] == 0U);   /* left strip_x0 */
    CHECK(g_rm.scratch_unpack_ane_pcs[1][2] == 896U);  /* right dst_w */
    CHECK(g_rm.scratch_unpack_ane_pcs[1][3] == 172U);  /* right dst_h */
    CHECK(g_rm.scratch_unpack_ane_pcs[1][13] == 832U); /* right strip_x0 = 1728 - 896 */

    CHECK(g_rm.scratch_pack_ane_count == 2U);
    /* Left pack: bx_start=0, bx_end=865 (pad_x=1 + 864), write_x=[0,864), src_x_offset=0 */
    CHECK(g_rm.scratch_pack_ane_pcs[0][2] == 896U);    /* src_w */
    CHECK(g_rm.scratch_pack_ane_pcs[0][9] == 865U);    /* bx_end */
    CHECK(g_rm.scratch_pack_ane_pcs[0][18] == 0U);     /* bx_start */
    CHECK(g_rm.scratch_pack_ane_pcs[0][19] == 0U);     /* write_x_begin */
    CHECK(g_rm.scratch_pack_ane_pcs[0][20] == 864U);   /* write_x_end */
    CHECK(g_rm.scratch_pack_ane_pcs[0][21] == 0U);     /* src_x_offset */
    /* Right pack: bx_start=865, bx_end=1734 (1+1728+5), write_x=[864,1728), src_x_offset=32 */
    CHECK(g_rm.scratch_pack_ane_pcs[1][2] == 896U);    /* src_w */
    CHECK(g_rm.scratch_pack_ane_pcs[1][9] == 1734U);   /* bx_end */
    CHECK(g_rm.scratch_pack_ane_pcs[1][18] == 865U);   /* bx_start */
    CHECK(g_rm.scratch_pack_ane_pcs[1][19] == 864U);   /* write_x_begin */
    CHECK(g_rm.scratch_pack_ane_pcs[1][20] == 1728U);  /* write_x_end */
    CHECK(g_rm.scratch_pack_ane_pcs[1][21] == 32U);    /* src_x_offset */

    /* Distinct Left/Right descriptor sets in slot 0 */
    CHECK(dd->hybrid.slots[0].ds_scratch_unpack_ane != dd->hybrid.slots[0].ds_scratch_unpack_ane_r);
    CHECK(dd->hybrid.slots[0].ds_scratch_pack_ane != dd->hybrid.slots[0].ds_scratch_pack_ane_r);

    /* Frame 2 -> banks (2, 3) @ pts (3->3, 3->4); Frame 3 -> wraps to banks (0, 1) @ pts (5->5, 5->6) */
    CHECK(pfn_sub2(q, 1U, &si2, caller_fence) == VK_SUCCESS);
    CHECK(pfn_sub2(q, 1U, &si2, caller_fence) == VK_SUCCESS);
    CHECK(g_rm.timeline_exec_calls == 6U);
    CHECK(g_rm.timeline_banks[2] == 2U && g_rm.timeline_banks[3] == 3U);
    CHECK(g_rm.timeline_wait_pts[2] == 3ULL && g_rm.timeline_sig_pts[3] == 4ULL);
    CHECK(g_rm.timeline_banks[4] == 0U && g_rm.timeline_banks[5] == 1U);
    CHECK(g_rm.timeline_wait_pts[4] == 5ULL && g_rm.timeline_sig_pts[5] == 6ULL);

    /* 3. AURORA_FSR4_ANE_WSPLIT=0 cleanly disables W-split and falls back to single 1728x172 */
    setenv("AURORA_FSR4_ANE_WSPLIT", "0", 1);
    dd->ane.loaded_grid_w = 1728U;
    dd->ane.bank_count = 2U;
    dd->ane.kernel_max_banks = 2U;
    dd->ane.next_bank = 0U;
    CHECK(pfn_bcb(cmd, &bi) == VK_SUCCESS);
    record_scratch_sentinel_hndl(dev, cmd, FSR4_ANE_MODE_AUTO, 0U, 3456U, 1944U,
                                 stride_3456, res1_fp8, 101U,
                                 scratch_buf, 0ULL, slice_bytes, 66547328ULL, slice_bytes, status_buf);
    CHECK(pfn_ecb(cmd) == VK_SUCCESS);
    CHECK(cb->reset.has_sentinel);
    CHECK(cb->sentinel_route.route == VK_HYBRID_ROUTE_HYBRID_TILE);
    CHECK(cb->sentinel_route.wsplit == false);
    CHECK(cb->sentinel_route.ane_geom.grid_w == 1728U);
    CHECK(cb->sentinel_route.ane_geom.grid_h == 172U);

    g_rm.timeline_exec_calls = 0U;
    CHECK(pfn_sub2(q, 1U, &si2, caller_fence) == VK_SUCCESS);
    CHECK(g_rm.timeline_exec_calls == 1U);

    unsetenv("AURORA_FSR4_ANE_WSPLIT");
    unsetenv("AURORA_FSR4_ANE_GPU_FRACTION");
    unsetenv("AURORA_FSR4_ANE_MODE");
    unsetenv("AURORA_FSR4_ANE_CACHE_DIR");
    pfn_dd(dev, NULL);
    pfn_di(inst, NULL);
    unlink(wpath);
    unlink(ws_hwx);
    unlink(full_hwx);
    rmdir(dir);
}

static void test_wsplit_dual_half_6bank_dispatch(void) {
    CHECK(ANE_MAX_BANKS == 6U);
    CHECK(DRM_ANE_H16_MAX_BANKS == 6U);
    CHECK(DRM_ANE_H16_MIN_MULTIBANK_MAX == 4U);

    char dir[] = "/tmp/fsr4_wsplit6_XXXXXX";
    CHECK(mkdtemp(dir) != NULL);

    char wpath[256];
    snprintf(wpath, sizeof(wpath), "%s/fsr4_default.fsr4w", dir);
    {
        fsr4_hybrid_weights_t syn;
        CHECK(fsr4_hybrid_weights_init_synthetic(256U, &syn));
        CHECK(fsr4_hybrid_save_weights_cache(&syn, wpath));
        fsr4_hybrid_weights_free(&syn);
    }

    fsr4_tile_plan_t tp;
    CHECK(fsr4_tile_plan_compute(3456U, 1944U, 0.84F, 32U, &tp));
    uint32_t grid_h = tp.ane.padded_h / 2U;

    char ws_hwx[256];
    snprintf(ws_hwx, sizeof(ws_hwx), "%s/fsr4_default_h16_post_stem_tile_896x%u.hwx", dir, grid_h);
    {
        FILE *f = fopen(ws_hwx, "wb");
        CHECK(f != NULL);
        uint8_t dummy[16] = { 0 };
        CHECK(fwrite(dummy, 1, sizeof(dummy), f) == sizeof(dummy));
        fclose(f);
    }

    /* Also place a cached <1080p 864x128 tile .hwx to prove prefer_tile stays >= 1920*1080! */
    char sub1080_hwx[256];
    snprintf(sub1080_hwx, sizeof(sub1080_hwx), "%s/fsr4_default_h16_post_stem_tile_864x128.hwx", dir);
    {
        FILE *f = fopen(sub1080_hwx, "wb");
        CHECK(f != NULL);
        uint8_t dummy[16] = { 0 };
        CHECK(fwrite(dummy, 1, sizeof(dummy), f) == sizeof(dummy));
        fclose(f);
    }

    setenv("AURORA_FSR4_ANE_CACHE_DIR", dir, 1);
    unsetenv("AURORA_FSR4_ANE_MODE");
    setenv("AURORA_FSR4_ANE_GPU_FRACTION", "0.84", 1);
    unsetenv("AURORA_FSR4_ANE_WSPLIT");

    VkInstance inst = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue q = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    DeviceData *dd = setup_rich_mock_device(true, 6U, &inst, &dev, &q, &pool);
    dd->ane_info.chip_family = DRM_ANE_CHIP_H16;
    dd->ane_info.timeline_multibank_supported = true;
    dd->gpu_fp16_supported = true;
    dd->gpu_cmat_f16_8x8 = true;
    dd->gpu_cores = 40U;
    dd->timeline_semaphore_enabled = true;
    dd->ane.tl_slot_done = (VkSemaphore)(uintptr_t)0xD009ULL;
    dd->ane.loaded_mode = FSR4_ANE_MODE_HYBRID_TILE;
    dd->ane.loaded_grid_w = 896U;
    dd->ane.loaded_grid_h = grid_h;
    dd->ane.loaded_ane_in_c = 16U;
    dd->ane.loaded_ane_out_c = 16U;
    dd->ane.loaded_model_hash = 0ULL;

    PFN_vkAllocateCommandBuffers pfn_acb = (PFN_vkAllocateCommandBuffers)vkGetDeviceProcAddr(dev, "vkAllocateCommandBuffers");
    PFN_vkBeginCommandBuffer pfn_bcb = (PFN_vkBeginCommandBuffer)vkGetDeviceProcAddr(dev, "vkBeginCommandBuffer");
    PFN_vkEndCommandBuffer pfn_ecb = (PFN_vkEndCommandBuffer)vkGetDeviceProcAddr(dev, "vkEndCommandBuffer");
    PFN_vkQueueSubmit2 pfn_sub2 = (PFN_vkQueueSubmit2)vkGetDeviceProcAddr(dev, "vkQueueSubmit2");
    PFN_vkDestroyDevice pfn_dd = (PFN_vkDestroyDevice)vkGetDeviceProcAddr(dev, "vkDestroyDevice");
    PFN_vkDestroyInstance pfn_di = (PFN_vkDestroyInstance)vkGetInstanceProcAddr(inst, "vkDestroyInstance");

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1U,
    };
    CHECK(pfn_acb(dev, &cbai, &cmd) == VK_SUCCESS);

    VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    VkBuffer scratch_buf = (VkBuffer)(uintptr_t)0xB801ULL;
    VkBuffer status_buf = (VkBuffer)(uintptr_t)0xB802ULL;
    const uint32_t stride_3456 = 27744U;
    const uint32_t res1_fp8 = fsr4_ane_pack_scratch_reserved1(1U, 1U, FSR4_ANE_SCRATCH_FMT_FP8_E4M3FN);
    const VkDeviceSize slice_bytes = (VkDeviceSize)stride_3456 * 975ULL;

    /* 1. 4 frames on 6-bank W-split rotate through (0,1)->(2,3)->(4,5)->(0,1) */
    CHECK(pfn_bcb(cmd, &bi) == VK_SUCCESS);
    record_scratch_sentinel_hndl(dev, cmd, FSR4_ANE_MODE_AUTO, 0U, 3456U, 1944U,
                                 stride_3456, res1_fp8, 200U,
                                 scratch_buf, 0ULL, slice_bytes, 66547328ULL, slice_bytes, status_buf);
    CHECK(pfn_ecb(cmd) == VK_SUCCESS);
    TrackedCommandBuffer *cb = layer_find_cmd_buf(cmd);
    CHECK(cb && cb->reset.has_sentinel);
    CHECK(cb->sentinel_route.route == VK_HYBRID_ROUTE_HYBRID_TILE);
    CHECK(cb->sentinel_route.wsplit == true);

    VkCommandBufferSubmitInfo cbsi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
        .commandBuffer = cmd,
    };
    VkSubmitInfo2 si2 = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
        .commandBufferInfoCount = 1U,
        .pCommandBufferInfos = &cbsi,
    };
    VkFence caller_fence = (VkFence)(uintptr_t)0xF800ULL;
    g_rm.timeline_exec_calls = 0U;
    for (uint32_t f = 0U; f < 4U; ++f) {
        CHECK(pfn_sub2(q, 1U, &si2, caller_fence) == VK_SUCCESS);
    }
    CHECK(g_rm.timeline_exec_calls == 8U);
    CHECK(g_rm.timeline_banks[0] == 0U && g_rm.timeline_banks[1] == 1U);
    CHECK(g_rm.timeline_banks[2] == 2U && g_rm.timeline_banks[3] == 3U);
    CHECK(g_rm.timeline_banks[4] == 4U && g_rm.timeline_banks[5] == 5U);
    CHECK(g_rm.timeline_banks[6] == 0U && g_rm.timeline_banks[7] == 1U);

    /* 2. <720p (1024x640 = 655,360 < 1280*720) and unmatched tile fraction (1728x1116 @ 0.84 -> 864x104) stay on GPU_FP16 in AUTO */
    const uint32_t stride_1024 = 8224U;
    const VkDeviceSize slice_1024 = (VkDeviceSize)stride_1024 * 324ULL;
    CHECK(pfn_bcb(cmd, &bi) == VK_SUCCESS);
    record_scratch_sentinel_hndl(dev, cmd, FSR4_ANE_MODE_AUTO, 0U, 1024U, 640U,
                                 stride_1024, res1_fp8, 201U,
                                 scratch_buf, 0ULL, slice_1024, 33554432ULL, slice_1024, status_buf);
    CHECK(pfn_ecb(cmd) == VK_SUCCESS);
    CHECK(cb->reset.has_sentinel);
    CHECK(cb->sentinel_route.route == VK_HYBRID_ROUTE_GPU_FP16);

    const uint32_t stride_1728 = 15392U;
    const VkDeviceSize slice_1728 = (VkDeviceSize)stride_1728 * 560ULL;
    CHECK(pfn_bcb(cmd, &bi) == VK_SUCCESS);
    record_scratch_sentinel_hndl(dev, cmd, FSR4_ANE_MODE_AUTO, 0U, 1728U, 1116U,
                                 stride_1728, res1_fp8, 202U,
                                 scratch_buf, 0ULL, slice_1728, 33554432ULL, slice_1728, status_buf);
    CHECK(pfn_ecb(cmd) == VK_SUCCESS);
    CHECK(cb->reset.has_sentinel);
    CHECK(cb->sentinel_route.route == VK_HYBRID_ROUTE_GPU_FP16);

    unsetenv("AURORA_FSR4_ANE_GPU_FRACTION");
    unsetenv("AURORA_FSR4_ANE_CACHE_DIR");
    pfn_dd(dev, NULL);
    pfn_di(inst, NULL);
    unlink(wpath);
    unlink(ws_hwx);
    unlink(sub1080_hwx);
    rmdir(dir);
}

/* Exact IEEE-754 binary16 round-to-nearest-even helpers for cmat-8x8 FP16 numerical accuracy proof */
static uint16_t f32_to_f16_rne(float x) {
    uint32_t bits = 0U;
    memcpy(&bits, &x, sizeof(bits));
    uint32_t sign = (bits >> 16U) & 0x8000U;
    int32_t exp = (int32_t)((bits >> 23U) & 0xFFU) - 127;
    uint32_t mant = bits & 0x7FFFFFU;
    if (exp == 128) {
        return (uint16_t)(sign | 0x7C00U | (mant ? 1U : 0U));
    }
    if (exp > 15) {
        return (uint16_t)(sign | 0x7BFFU);
    }
    if (exp < -14) {
        if (exp < -24) {
            return (uint16_t)sign;
        }
        uint32_t full = mant | 0x800000U;
        uint32_t sh = (uint32_t)(-14 - exp + 13);
        uint32_t rem = full & ((1U << sh) - 1U);
        uint32_t half = 1U << (sh - 1U);
        uint32_t out = full >> sh;
        if (rem > half || (rem == half && (out & 1U) != 0U)) {
            out++;
        }
        return (uint16_t)(sign | out);
    }
    uint32_t out_exp = (uint32_t)(exp + 15);
    uint32_t out_mant = mant >> 13U;
    uint32_t rem = mant & 0x1FFFU;
    if (rem > 0x1000U || (rem == 0x1000U && (out_mant & 1U) != 0U)) {
        out_mant++;
        if (out_mant == 0x400U) {
            out_mant = 0U;
            out_exp++;
            if (out_exp >= 31U) {
                return (uint16_t)(sign | 0x7BFFU);
            }
        }
    }
    return (uint16_t)(sign | (out_exp << 10U) | out_mant);
}

static float f16_to_f32_exact(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000U)) << 16U;
    uint32_t exp = (h >> 10U) & 0x1FU;
    uint32_t mant = h & 0x3FFU;
    uint32_t bits = 0U;
    if (exp == 0U) {
        if (mant == 0U) {
            bits = sign;
        } else {
            int32_t e = -14;
            while ((mant & 0x400U) == 0U) {
                mant <<= 1U;
                e--;
            }
            mant &= 0x3FFU;
            bits = sign | ((uint32_t)(e + 127) << 23U) | (mant << 13U);
        }
    } else if (exp == 31U) {
        bits = sign | 0x7F800000U | (mant << 13U);
    } else {
        bits = sign | ((exp + 112U) << 23U) | (mant << 13U);
    }
    float f = 0.0F;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static float qf16(float x) {
    return f16_to_f32_exact(f32_to_f16_rne(x));
}

static float det_weight(uint32_t *state, float scale) {
    *state = (*state) * 1664525U + 1013904223U;
    int32_t s = (int32_t)(((*state) >> 16U) & 0xFFFFU) - 32768;
    return ((float)s / 32768.0F) * scale;
}

typedef struct PostpassRefWeights {
    float w_c3[16][16][9];
    float b_c3[16];
    float w_exp[32][16];
    float b_exp[32];
    float w_con[16][32];
    float b_con[16];
    float w_head[32][16]; /* oc = ch*4 + sp (sp = dy*2 + dx) */
    float b_head[32];
} PostpassRefWeights;

static uint32_t pack_v2_rho_f16(float c0_f) {
    float c = qf16(c0_f);
    if (c < qf16(-4.0F)) c = qf16(-4.0F);
    if (c > qf16(4.0F))  c = qf16(4.0F);
    float e = qf16(exp2f(qf16(c * qf16(-2.88539008F))));
    float q = qf16(qf16(254.0F) / qf16(qf16(1.0F) + e));
    int iv = (int)qf16(q + qf16(0.5F));
    if (iv < 0) iv = 0;
    if (iv > 254) iv = 254;
    return (uint32_t)iv;
}

static uint32_t pack_v2_sig_f16(float c_f) {
    float c = qf16(c_f);
    if (c < qf16(-7.0F)) c = qf16(-7.0F);
    if (c > qf16(7.0F))  c = qf16(7.0F);
    float e = qf16(exp2f(qf16(c * qf16(-1.44269504F))));
    float q = qf16(qf16(255.0F) / qf16(qf16(1.0F) + e));
    int iv = (int)qf16(q + qf16(0.5F));
    if (iv < 0) iv = 0;
    if (iv > 255) iv = 255;
    return (uint32_t)iv;
}

/* Simulates gpu_unet_s1_block_head_bda_cmat.comp (v2) on a region (dst_x_off..+write_w, dst_y_off..+write_h):
 *   - If dst_head_u32 != NULL: writes exact 32 B/S1-px (2 uvec4 = 8 uint32) pre-activated packed unorm8:
 *       u0 = [sp0_recon, sp0_rec, sp1_recon, sp1_rec], u1 = [sp2_recon, sp2_rec, sp3_recon, sp3_rec].
 *   - If dst_ref_acts != NULL: writes exact FP32 post-activation [full_s1_h*2, full_s1_w*2, 8] reference. */
static void run_cmat_head_bda_region(
    const float *src_feat, /* [src_h, src_w, 16] */
    uint32_t src_w, uint32_t src_h,
    uint32_t src_x_off, uint32_t src_y_off,
    uint32_t dst_x_off, uint32_t dst_y_off,
    uint32_t write_w, uint32_t write_h,
    uint32_t full_s1_w, uint32_t full_s1_h,
    const PostpassRefWeights *w,
    bool fp16_cmat,
    uint32_t *dst_head_u32, /* [full_s1_h, full_s1_w, 8 uint32] (32 B/px), optional */
    float *dst_ref_acts     /* [full_s1_h*2, full_s1_w*2, 8], optional */)
{
    const float log2e = 1.44269504F;
    const uint32_t out_w = full_s1_w * 2U;
    for (uint32_t ly = 0U; ly < write_h; ++ly) {
        uint32_t dy = dst_y_off + ly;
        for (uint32_t lx = 0U; lx < write_w; ++lx) {
            uint32_t dx = dst_x_off + lx;
            if (dx >= full_s1_w || dy >= full_s1_h) {
                continue;
            }
            /* Phase 1: Dense 3x3 (16->16) with exact frame-border zero padding */
            float mid[16];
            float res_in[16];
            for (uint32_t oc = 0U; oc < 16U; ++oc) {
                mid[oc] = fp16_cmat ? qf16(w->b_c3[oc]) : w->b_c3[oc];
                res_in[oc] = 0.0F;
            }
            for (int ky = 0; ky < 3; ++ky) {
                for (int kx = 0; kx < 3; ++kx) {
                    int gx = (int)dx + kx - 1;
                    int gy = (int)dy + ky - 1;
                    int sx = (int)src_x_off + (int)lx + kx - 1;
                    int sy = (int)src_y_off + (int)ly + ky - 1;
                    bool ok = (gx >= 0 && gy >= 0 && gx < (int)full_s1_w && gy < (int)full_s1_h &&
                               sx >= 0 && sy >= 0 && sx < (int)src_w && sy < (int)src_h);
                    uint32_t ki = (uint32_t)(ky * 3 + kx);
                    for (uint32_t ic = 0U; ic < 16U; ++ic) {
                        float v = ok ? src_feat[((size_t)sy * src_w + (size_t)sx) * 16U + ic] : 0.0F;
                        if (fp16_cmat) v = qf16(v);
                        if (kx == 1 && ky == 1) {
                            res_in[ic] = v;
                        }
                        for (uint32_t oc = 0U; oc < 16U; ++oc) {
                            float wt = fp16_cmat ? qf16(w->w_c3[oc][ic][ki]) : w->w_c3[oc][ic][ki];
                            mid[oc] += v * wt;
                        }
                    }
                    if (fp16_cmat) {
                        for (uint32_t oc = 0U; oc < 16U; ++oc) {
                            mid[oc] = qf16(mid[oc]);
                        }
                    }
                }
            }
            /* Phase 2: pw_expand(16->32) + ReLU + pw_contract(32->16) + residual */
            float exp_v[32];
            for (uint32_t ec = 0U; ec < 32U; ++ec) {
                float acc = fp16_cmat ? qf16(w->b_exp[ec]) : w->b_exp[ec];
                for (uint32_t ic = 0U; ic < 16U; ++ic) {
                    float wt = fp16_cmat ? qf16(w->w_exp[ec][ic]) : w->w_exp[ec][ic];
                    acc += mid[ic] * wt;
                }
                if (fp16_cmat) acc = qf16(acc);
                exp_v[ec] = (acc > 0.0F) ? acc : 0.0F;
            }
            float blk_out[16];
            for (uint32_t oc = 0U; oc < 16U; ++oc) {
                float acc = fp16_cmat ? qf16(qf16(w->b_con[oc]) + res_in[oc])
                                      : (w->b_con[oc] + res_in[oc]);
                for (uint32_t ec = 0U; ec < 32U; ++ec) {
                    float wt = fp16_cmat ? qf16(w->w_con[oc][ec]) : w->w_con[oc][ec];
                    acc += exp_v[ec] * wt;
                }
                blk_out[oc] = fp16_cmat ? qf16(acc) : acc;
            }
            /* Phase 3: Head 1x1 (16->32 logits) + exact v2 pre-activated packed unorm8 */
            float logits[32];
            for (uint32_t hc = 0U; hc < 32U; ++hc) {
                float acc = fp16_cmat ? qf16(w->b_head[hc]) : w->b_head[hc];
                for (uint32_t ic = 0U; ic < 16U; ++ic) {
                    float wt = fp16_cmat ? qf16(w->w_head[hc][ic]) : w->w_head[hc][ic];
                    acc += blk_out[ic] * wt;
                }
                logits[hc] = fp16_cmat ? qf16(acc) : acc;
            }
            if (dst_head_u32) {
                uint32_t *dst = &dst_head_u32[((size_t)dy * full_s1_w + (size_t)dx) * 8U];
                for (uint32_t sp = 0U; sp < 4U; ++sp) {
                    uint32_t q0 = pack_v2_rho_f16(logits[0U * 4U + sp]);
                    uint32_t q1 = pack_v2_sig_f16(logits[1U * 4U + sp]);
                    uint32_t q2 = pack_v2_sig_f16(logits[2U * 4U + sp]);
                    uint32_t q3 = pack_v2_sig_f16(logits[3U * 4U + sp]);
                    uint32_t q4 = pack_v2_sig_f16(logits[4U * 4U + sp]);
                    uint32_t q5 = pack_v2_sig_f16(logits[5U * 4U + sp]);
                    uint32_t q6 = pack_v2_sig_f16(logits[6U * 4U + sp]);
                    uint32_t q7 = pack_v2_sig_f16(logits[7U * 4U + sp]);
                    dst[sp * 2U + 0U] = q0 | (q1 << 8U) | (q2 << 16U) | (q3 << 24U);
                    dst[sp * 2U + 1U] = q4 | (q5 << 8U) | (q6 << 16U) | (q7 << 24U);
                }
            }
            if (dst_ref_acts) {
                for (uint32_t sp = 0U; sp < 4U; ++sp) {
                    uint32_t ox = dx * 2U + (sp & 1U);
                    uint32_t oy = dy * 2U + (sp >> 1U);
                    float *a = &dst_ref_acts[((size_t)oy * out_w + ox) * 8U];
                    float l0 = logits[0U * 4U + sp];
                    float ep = exp2f(l0 * log2e);
                    float en = exp2f(-l0 * log2e);
                    a[0] = (ep - en) / (ep + en);
                    a[1] = 2.0F / (1.0F + exp2f(-logits[1U * 4U + sp] * log2e));
                    a[2] = 2.0F / (1.0F + exp2f(-logits[2U * 4U + sp] * log2e));
                    a[3] = 1.0F / (1.0F + exp2f(-logits[3U * 4U + sp] * log2e));
                    for (uint32_t r = 0U; r < 4U; ++r) {
                        a[4U + r] = 1.0F / (1.0F + exp2f(-logits[(4U + r) * 4U + sp] * log2e));
                    }
                }
            }
        }
    }
}

/* Exact AMD FSR 4.1 postpass reconstruction from post-activation [rho, sx, sy, alpha, rec0..3] */
static void run_postpass_recon(
    const float *acts_8ch,   /* [out_h, out_w, 8]: rho, 2*sig(sx), 2*sig(sy), sig(alpha), sig(rec0..3) */
    const float *in_rgb,     /* [out_h, out_w, 3] */
    const float *hist_rgb,   /* [out_h, out_w, 3] */
    uint32_t out_w, uint32_t out_h,
    float *out_rgb,          /* [out_h, out_w, 3] */
    float *out_rec           /* [out_h, out_w, 4] */)
{
    for (uint32_t y = 0U; y < out_h; ++y) {
        for (uint32_t x = 0U; x < out_w; ++x) {
            const float *a = &acts_8ch[((size_t)y * out_w + x) * 8U];
            float rho = a[0];
            float sx = a[1];
            float sy = a[2];
            float alpha = a[3];
            for (uint32_t r = 0U; r < 4U; ++r) {
                out_rec[((size_t)y * out_w + x) * 4U + r] = a[4U + r];
            }
            /* AMD FSR 4.1 anisotropic 3x3 Gaussian kernel: exp2(-3.26549339 * Q) */
            float acc[3] = { 0.0F, 0.0F, 0.0F };
            float wsum = 0.0F;
            for (int dy = -1; dy <= 1; ++dy) {
                int ny = (int)y + dy;
                if (ny < 0) ny = 0;
                if (ny >= (int)out_h) ny = (int)out_h - 1;
                for (int dx = -1; dx <= 1; ++dx) {
                    int nx = (int)x + dx;
                    if (nx < 0) nx = 0;
                    if (nx >= (int)out_w) nx = (int)out_w - 1;
                    float fx = (float)dx * 0.5F;
                    float fy = (float)dy * 0.5F;
                    float q = (fx * fx) * (sx * sx) + 2.0F * rho * sx * sy * fx * fy + (fy * fy) * (sy * sy);
                    float w = exp2f(-3.26549339F * q);
                    const float *c = &in_rgb[((size_t)ny * out_w + (size_t)nx) * 3U];
                    acc[0] += w * c[0];
                    acc[1] += w * c[1];
                    acc[2] += w * c[2];
                    wsum += w;
                }
            }
            const float *h = &hist_rgb[((size_t)y * out_w + x) * 3U];
            float *o = &out_rgb[((size_t)y * out_w + x) * 3U];
            for (uint32_t k = 0U; k < 3U; ++k) {
                float cur = acc[k] / wsum;
                o[k] = (1.0F - alpha) * cur + alpha * h[k];
            }
        }
    }
}

static void test_postpass_cmat_numerical_accuracy(void) {
    /* 1. Verify exact rho(0.0) == 0.0 preservation in 0..254 unorm8 encoding */
    {
        uint32_t q_zero = pack_v2_rho_f16(0.0F);
        CHECK(q_zero == 127U);
        float rho_zero = ((float)q_zero / 255.0F) * (255.0F / 127.0F) - 1.0F;
        CHECK(rho_zero == 0.0F);
        uint32_t q_lo = pack_v2_rho_f16(-10.0F);
        uint32_t q_hi = pack_v2_rho_f16(10.0F);
        CHECK(q_lo == 0U && q_hi == 254U);
    }

    /* 2. Test full-frame FP16 cmat-8x8 v2 dec1_b1 + Head -> 32B packed unorm8 BDA -> patched postpass
     *    vs exact FP32 reference, AND verify 0.000000 seam error across HYBRID_TILE + W-split! */
    const uint32_t s1_w = 48U;
    const uint32_t s1_h = 32U;
    const uint32_t out_w = s1_w * 2U;
    const uint32_t out_h = s1_h * 2U;

    PostpassRefWeights *w = (PostpassRefWeights *)calloc(1, sizeof(*w));
    float *src_feat = (float *)calloc((size_t)s1_w * s1_h * 16U, sizeof(float));
    float *in_rgb = (float *)calloc((size_t)out_w * out_h * 3U, sizeof(float));
    float *hist_rgb = (float *)calloc((size_t)out_w * out_h * 3U, sizeof(float));
    uint32_t *head_cmat_full = (uint32_t *)calloc((size_t)s1_w * s1_h * 8U, sizeof(uint32_t));
    uint32_t *head_cmat_tiled = (uint32_t *)calloc((size_t)s1_w * s1_h * 8U, sizeof(uint32_t));
    float *acts_ref = (float *)calloc((size_t)out_w * out_h * 8U, sizeof(float));
    float *acts_cmat = (float *)calloc((size_t)out_w * out_h * 8U, sizeof(float));
    float *rgb_ref = (float *)calloc((size_t)out_w * out_h * 3U, sizeof(float));
    float *rgb_cmat = (float *)calloc((size_t)out_w * out_h * 3U, sizeof(float));
    float *rec_ref = (float *)calloc((size_t)out_w * out_h * 4U, sizeof(float));
    float *rec_cmat = (float *)calloc((size_t)out_w * out_h * 4U, sizeof(float));
    CHECK(w && src_feat && in_rgb && hist_rgb && head_cmat_full && head_cmat_tiled &&
          acts_ref && acts_cmat && rgb_ref && rgb_cmat && rec_ref && rec_cmat);

    uint32_t rng = 0x51A7F541U;
    for (uint32_t oc = 0U; oc < 16U; ++oc) {
        w->b_c3[oc] = det_weight(&rng, 0.25F);
        w->b_con[oc] = det_weight(&rng, 0.20F);
        for (uint32_t ic = 0U; ic < 16U; ++ic) {
            for (uint32_t k = 0U; k < 9U; ++k) {
                w->w_c3[oc][ic][k] = det_weight(&rng, 0.14F);
            }
        }
        for (uint32_t ec = 0U; ec < 32U; ++ec) {
            w->w_con[oc][ec] = det_weight(&rng, 0.18F);
        }
    }
    for (uint32_t ec = 0U; ec < 32U; ++ec) {
        w->b_exp[ec] = det_weight(&rng, 0.20F);
        w->b_head[ec] = det_weight(&rng, 0.35F);
        for (uint32_t ic = 0U; ic < 16U; ++ic) {
            w->w_exp[ec][ic] = det_weight(&rng, 0.22F);
            w->w_head[ec][ic] = det_weight(&rng, 0.25F);
        }
    }
    for (size_t i = 0; i < (size_t)s1_w * s1_h * 16U; ++i) {
        src_feat[i] = det_weight(&rng, 1.5F);
    }
    for (size_t i = 0; i < (size_t)out_w * out_h * 3U; ++i) {
        in_rgb[i] = 0.5F + det_weight(&rng, 0.45F);
        hist_rgb[i] = 0.5F + det_weight(&rng, 0.45F);
    }

    /* Full-frame FP32 exact reference vs FP16 cmat-8x8 v2 (32 B/px) */
    run_cmat_head_bda_region(src_feat, s1_w, s1_h, 0U, 0U, 0U, 0U, s1_w, s1_h,
                             s1_w, s1_h, w, false, NULL, acts_ref);
    run_cmat_head_bda_region(src_feat, s1_w, s1_h, 0U, 0U, 0U, 0U, s1_w, s1_h,
                             s1_w, s1_h, w, true, head_cmat_full, NULL);

    /* HYBRID_TILE + W-Split simulation with poison padding rows */
    const uint32_t split_s1 = 24U;
    const uint32_t mid_x = 24U;
    const uint32_t half_w = 28U;
    const uint32_t ane_h = 16U;
    float *ane_left = (float *)calloc((size_t)half_w * ane_h * 16U, sizeof(float));
    float *ane_right = (float *)calloc((size_t)half_w * ane_h * 16U, sizeof(float));
    CHECK(ane_left && ane_right);
    for (uint32_t ry = 0U; ry < ane_h; ++ry) {
        uint32_t gy = 20U + ry;
        for (uint32_t rx = 0U; rx < half_w; ++rx) {
            for (uint32_t c = 0U; c < 16U; ++c) {
                ane_left[((size_t)ry * half_w + rx) * 16U + c] =
                    (gy < s1_h) ? src_feat[((size_t)gy * s1_w + rx) * 16U + c] : 999.0F;
                uint32_t gx_r = 20U + rx;
                ane_right[((size_t)ry * half_w + rx) * 16U + c] =
                    (gy < s1_h && gx_r < s1_w) ? src_feat[((size_t)gy * s1_w + gx_r) * 16U + c] : 999.0F;
            }
        }
    }
    run_cmat_head_bda_region(src_feat, s1_w, 28U, 0U, 0U, 0U, 0U, s1_w, split_s1,
                             s1_w, s1_h, w, true, head_cmat_tiled, NULL);
    run_cmat_head_bda_region(ane_left, half_w, ane_h, 0U, 4U, 0U, split_s1, mid_x, s1_h - split_s1,
                             s1_w, s1_h, w, true, head_cmat_tiled, NULL);
    run_cmat_head_bda_region(ane_right, half_w, ane_h, 4U, 4U, mid_x, split_s1, s1_w - mid_x, s1_h - split_s1,
                             s1_w, s1_h, w, true, head_cmat_tiled, NULL);

    /* Assert BIT-EXACT 0.000000 seam/border match between tiled W-split and full-frame cmat-8x8 v2! */
    CHECK(memcmp(head_cmat_full, head_cmat_tiled, (size_t)s1_w * s1_h * 8U * sizeof(uint32_t)) == 0);

    /* Unpack 32 B/px (2 uvec4) layout using the EXACT UnpackUnorm4x8 mapping from vk_postpass_spirv.c v2 */
    const float rho_scale = 255.0F / 127.0F;
    double act_mse = 0.0;
    float act_max_err = 0.0F;
    for (uint32_t sy = 0U; sy < s1_h; ++sy) {
        for (uint32_t sx = 0U; sx < s1_w; ++sx) {
            const uint32_t *pc = &head_cmat_tiled[((size_t)sy * s1_w + sx) * 8U];
            for (uint32_t sp = 0U; sp < 4U; ++sp) {
                uint32_t w_recon = pc[sp * 2U + 0U];
                uint32_t w_rec   = pc[sp * 2U + 1U];
                uint32_t ox = sx * 2U + (sp & 1U);
                uint32_t oy = sy * 2U + (sp >> 1U);
                float *ac = &acts_cmat[((size_t)oy * out_w + ox) * 8U];
                const float *ar = &acts_ref[((size_t)oy * out_w + ox) * 8U];
                ac[0] = ((float)((w_recon >> 0U)  & 0xFFU) / 255.0F) * rho_scale - 1.0F;
                ac[1] = ((float)((w_recon >> 8U)  & 0xFFU) / 255.0F) * 2.0F;
                ac[2] = ((float)((w_recon >> 16U) & 0xFFU) / 255.0F) * 2.0F;
                ac[3] = ((float)((w_recon >> 24U) & 0xFFU) / 255.0F);
                ac[4] = ((float)((w_rec   >> 0U)  & 0xFFU) / 255.0F);
                ac[5] = ((float)((w_rec   >> 8U)  & 0xFFU) / 255.0F);
                ac[6] = ((float)((w_rec   >> 16U) & 0xFFU) / 255.0F);
                ac[7] = ((float)((w_rec   >> 24U) & 0xFFU) / 255.0F);
                for (uint32_t ch = 0U; ch < 8U; ++ch) {
                    float e = fabsf(ar[ch] - ac[ch]);
                    if (e > act_max_err) act_max_err = e;
                    act_mse += (double)e * (double)e;
                }
            }
        }
    }
    act_mse /= (double)((size_t)out_w * out_h * 8U);
    double act_psnr = (act_mse > 0.0) ? (10.0 * log10(1.0 / act_mse)) : 99.0;

    run_postpass_recon(acts_ref, in_rgb, hist_rgb, out_w, out_h, rgb_ref, rec_ref);
    run_postpass_recon(acts_cmat, in_rgb, hist_rgb, out_w, out_h, rgb_cmat, rec_cmat);

    double rgb_mse = 0.0;
    float rgb_max_err = 0.0F;
    for (size_t i = 0; i < (size_t)out_w * out_h * 3U; ++i) {
        float e = fabsf(rgb_ref[i] - rgb_cmat[i]);
        if (e > rgb_max_err) rgb_max_err = e;
        rgb_mse += (double)e * (double)e;
    }
    rgb_mse /= (double)((size_t)out_w * out_h * 3U);
    double rgb_psnr = (rgb_mse > 0.0) ? (10.0 * log10(1.0 / rgb_mse)) : 99.0;

    double rec_mse = 0.0;
    float rec_max_err = 0.0F;
    for (size_t i = 0; i < (size_t)out_w * out_h * 4U; ++i) {
        float e = fabsf(rec_ref[i] - rec_cmat[i]);
        if (e > rec_max_err) rec_max_err = e;
        rec_mse += (double)e * (double)e;
    }
    rec_mse /= (double)((size_t)out_w * out_h * 4U);
    double rec_psnr = (rec_mse > 0.0) ? (10.0 * log10(1.0 / rec_mse)) : 99.0;

    printf("  [cmat-postpass v2 32B/px accuracy] acts PSNR=%.2f dB max_err=%.6f | recon RGB PSNR=%.2f dB max_err=%.6f | rec PSNR=%.2f dB max_err=%.6f | W-split seam=0.000000\n",
           act_psnr, act_max_err, rgb_psnr, rgb_max_err, rec_psnr, rec_max_err);

    CHECK(act_psnr >= 50.0 && act_max_err < 1.0e-2F);
    CHECK(rgb_psnr >= 65.0 && rgb_max_err < 1.0e-2F);
    CHECK(rec_psnr >= 55.0 && rec_max_err < 1.0e-2F);

    free(ane_right);
    free(ane_left);
    free(rec_cmat);
    free(rec_ref);
    free(rgb_cmat);
    free(rgb_ref);
    free(acts_cmat);
    free(acts_ref);
    free(head_cmat_tiled);
    free(head_cmat_full);
    free(hist_rgb);
    free(in_rgb);
    free(src_feat);
    free(w);
}

/* Helper to build a synthetic, valid 3-scale INT8 postpass SPIR-V module matching
 * AMD FSR 4.1's exact 32-channel Exp2/FAdd/FSub/FDiv head activation chains. */
static uint32_t *build_synthetic_postpass_spv(
    uint32_t n_sdot,
    uint32_t local_x,
    bool add_lite_offset,
    bool corrupt_head_pat,
    size_t *out_words)
{
    uint32_t *buf = (uint32_t *)calloc(24576U, sizeof(uint32_t));
    if (!buf) {
        return NULL;
    }
    size_t p = 5U;
    #define PUSH_OP(op, ...) do { \
        const uint32_t _args[] = { __VA_ARGS__ }; \
        uint32_t _n = (uint32_t)(sizeof(_args) / sizeof(_args[0])); \
        buf[p++] = ((_n + 1U) << 16U) | (uint32_t)(op); \
        for (uint32_t _i = 0U; _i < _n; ++_i) buf[p++] = _args[_i]; \
    } while (0)

    /* Fixed IDs 1..99 */
    const uint32_t id_glsl = 1U;
    const uint32_t id_main = 2U;
    const uint32_t id_void = 3U;
    const uint32_t id_fn = 4U;
    const uint32_t id_f32 = 5U;
    const uint32_t id_u32 = 6U;
    const uint32_t id_i32 = 7U;
    const uint32_t id_v2u32 = 8U;
    const uint32_t id_v4f32 = 9U;
    const uint32_t id_bool = 10U;
    const uint32_t id_c_u32_1 = 11U;
    const uint32_t id_c_u32_stride = 12U;
    const uint32_t id_c_f32_pos = 13U;
    const uint32_t id_c_f32_neg = 14U;
    const uint32_t id_c_u32_lite = 15U;
    const uint32_t id_c_true = 16U;
    const uint32_t id_c_i32_0 = 17U;
    const uint32_t id_img_var = 18U;
    const uint32_t id_lbl_entry = 19U;
    const uint32_t id_lbl_body = 20U;
    const uint32_t id_s1_x = 21U;
    const uint32_t id_s1_y = 22U;
    const uint32_t id_px = 23U;
    const uint32_t id_py = 24U;
    const uint32_t id_coord = 25U;
    const uint32_t id_lbl_arm = 26U;
    const uint32_t id_lbl_merge = 27U;
    const uint32_t id_c_f32_1 = 28U;
    const uint32_t id_c_f32_2 = 29U;
    const uint32_t id_c_dead_wt = 30U;

    /* Capabilities */
    PUSH_OP(17U, 1U);     /* Shader */
    PUSH_OP(17U, 5347U);  /* PhysicalStorageBufferAddresses */
    PUSH_OP(17U, 6019U);  /* DotProduct */
    PUSH_OP(17U, 6018U);  /* DotProductInput4x8BitPacked */

    /* Extension: "SPV_KHR_integer_dot_product" (28 bytes = 7 words) */
    {
        const char ext[] = "SPV_KHR_integer_dot_product";
        uint32_t wlen = (uint32_t)((sizeof(ext) + 3U) / 4U);
        buf[p++] = ((wlen + 1U) << 16U) | 10U;
        memcpy(&buf[p], ext, sizeof(ext));
        p += wlen;
    }
    /* ExtInstImport: "GLSL.std.450" */
    {
        const char ext[] = "GLSL.std.450";
        uint32_t wlen = (uint32_t)((sizeof(ext) + 3U) / 4U);
        buf[p++] = ((wlen + 2U) << 16U) | 11U;
        buf[p++] = id_glsl;
        memcpy(&buf[p], ext, sizeof(ext));
        p += wlen;
    }
    /* OpMemoryModel PhysicalStorageBuffer64 Vulkan */
    PUSH_OP(14U, 5348U, 3U);
    /* OpEntryPoint GLCompute %main "main" */
    PUSH_OP(15U, 5U, id_main, 0x6E69616DU, 0U);
    /* OpExecutionMode %main LocalSize local_x 1 1 */
    PUSH_OP(16U, id_main, 17U, local_x, 1U, 1U);

    /* Types & constants */
    PUSH_OP(19U, id_void);
    PUSH_OP(33U, id_fn, id_void);
    PUSH_OP(22U, id_f32, 32U);
    PUSH_OP(21U, id_u32, 32U, 0U);
    PUSH_OP(21U, id_i32, 32U, 1U);
    PUSH_OP(23U, id_v2u32, id_u32, 2U);
    PUSH_OP(23U, id_v4f32, id_f32, 4U);
    PUSH_OP(20U, id_bool);

    PUSH_OP(43U, id_u32, id_c_u32_1, 1U);
    PUSH_OP(43U, id_u32, id_c_u32_stride, 30752U);
    uint32_t pos_bits = 0U, neg_bits = 0U;
    float fpos = 0.000704440929F, fneg = -0.000704440929F;
    memcpy(&pos_bits, &fpos, 4U);
    memcpy(&neg_bits, &fneg, 4U);
    PUSH_OP(43U, id_f32, id_c_f32_pos, pos_bits);
    PUSH_OP(43U, id_f32, id_c_f32_neg, neg_bits);
    PUSH_OP(43U, id_f32, id_c_f32_1, 0x3F800000U); /* 1.0F */
    PUSH_OP(43U, id_f32, id_c_f32_2, 0x40000000U); /* 2.0F */
    PUSH_OP(43U, id_u32, id_c_dead_wt, 0x13579BDFU); /* dead weight constant pruned by v2 */
    if (add_lite_offset) {
        PUSH_OP(43U, id_u32, id_c_u32_lite, 66547328U);
    }
    PUSH_OP(41U, id_bool, id_c_true);
    PUSH_OP(43U, id_i32, id_c_i32_0, 0U);

    /* Function body */
    PUSH_OP(54U, id_void, id_main, 0U, id_fn);
    PUSH_OP(248U, id_lbl_entry);
    PUSH_OP(249U, id_lbl_body);
    PUSH_OP(248U, id_lbl_body);

    /* s1_x, s1_y in body block before OpSDot */
    PUSH_OP(128U, id_u32, id_s1_x, id_c_u32_1, id_c_u32_1);
    PUSH_OP(128U, id_u32, id_s1_y, id_c_u32_1, id_c_u32_1);

    /* Empty-diamond branch around dead OpSDot chain */
    PUSH_OP(247U, id_lbl_merge, 0U);
    PUSH_OP(250U, id_c_true, id_lbl_arm, id_lbl_merge);
    PUSH_OP(248U, id_lbl_arm);
    uint32_t next_id = 100U;
    uint32_t last_sdot = id_c_i32_0;
    for (uint32_t s = 0U; s < n_sdot; ++s) {
        uint32_t sid = next_id++;
        PUSH_OP(4450U, id_i32, sid, id_c_dead_wt, id_c_u32_1, 0U);
        last_sdot = sid;
    }
    PUSH_OP(249U, id_lbl_merge);
    PUSH_OP(248U, id_lbl_merge);

    /* 32 head OpConvertSToF + exact AMD Exp2/FAdd/FSub/FDiv activation chains + OpImageWrite */
    uint32_t hc[32];
    for (uint32_t i = 0U; i < 32U; ++i) {
        hc[i] = next_id++;
        PUSH_OP(111U, id_f32, hc[i], last_sdot);
    }
    PUSH_OP(196U, id_u32, id_px, id_s1_x, id_c_u32_1);
    PUSH_OP(196U, id_u32, id_py, id_s1_y, id_c_u32_1);
    PUSH_OP(80U, id_v2u32, id_coord, id_px, id_py);

    for (uint32_t sp = 0U; sp < 4U; ++sp) {
        uint32_t out_vals[4];
        for (uint32_t c = 0U; c < 8U; ++c) {
            uint32_t h = hc[sp * 8U + c];
            uint32_t act_id = 0U;
            if ((c == 4U && !corrupt_head_pat) || (c == 3U && corrupt_head_pat)) {
                /* tanh: FMul(+/-) -> Exp2(ep, en) -> FSub(ep, en) / FAdd(ep, en) */
                uint32_t mp = next_id++;
                uint32_t ep = next_id++;
                uint32_t mn = next_id++;
                uint32_t en = next_id++;
                uint32_t sub = next_id++;
                uint32_t add = next_id++;
                act_id = next_id++;
                PUSH_OP(133U, id_f32, mp, h, id_c_f32_pos);
                PUSH_OP(12U, id_f32, ep, id_glsl, 29U, mp);
                PUSH_OP(133U, id_f32, mn, h, id_c_f32_neg);
                PUSH_OP(12U, id_f32, en, id_glsl, 29U, mn);
                PUSH_OP(131U, id_f32, sub, ep, en);
                PUSH_OP(129U, id_f32, add, en, ep);
                PUSH_OP(136U, id_f32, act_id, sub, add);
            } else {
                /* sigmoid (num=1.0 for 0..3,7; num=2.0 for 5..6) */
                uint32_t mn = next_id++;
                uint32_t ex = next_id++;
                uint32_t ad = next_id++;
                act_id = next_id++;
                uint32_t num = (c == 5U || c == 6U) ? id_c_f32_2 : id_c_f32_1;
                PUSH_OP(133U, id_f32, mn, h, id_c_f32_neg);
                PUSH_OP(12U, id_f32, ex, id_glsl, 29U, mn);
                PUSH_OP(129U, id_f32, ad, ex, id_c_f32_1);
                PUSH_OP(136U, id_f32, act_id, num, ad);
            }
            if (c < 4U) {
                out_vals[c] = act_id;
            } else {
                uint32_t mix = next_id++;
                PUSH_OP(129U, id_f32, mix, out_vals[c - 4U], act_id);
                out_vals[c - 4U] = mix;
            }
        }
        uint32_t texel = next_id++;
        PUSH_OP(80U, id_v4f32, texel, out_vals[0], out_vals[1], out_vals[2], out_vals[3]);
        PUSH_OP(99U, id_img_var, id_coord, texel);
    }
    buf[p++] = (1U << 16U) | 253U;
    buf[p++] = (1U << 16U) | 56U;
    #undef PUSH_OP

    buf[0] = 0x07230203U;
    buf[1] = 0x00010500U;
    buf[2] = 0U;
    buf[3] = next_id;
    buf[4] = 0U;
    *out_words = p;
    return buf;
}

static void test_postpass_spirv_patcher_and_guards(void) {
    /* 1. Valid synthetic 3-scale INT8 postpass SPIR-V patches cleanly to 0 OpSDot, 0 Exp2, 0 FDiv, 8 UnpackUnorm4x8 */
    size_t n_in = 0U;
    uint32_t *in_spv = build_synthetic_postpass_spv(960U, 256U, false, false, &n_in);
    CHECK(in_spv != NULL);
    CHECK(fsr4_postpass_spirv_is_candidate(in_spv, n_in));

    const uint64_t test_bda = 0x0000ABCD12340040ULL;
    uint32_t *out_spv = NULL;
    size_t n_out = 0U;
    Fsr4PostpassPatchStats st;
    memset(&st, 0, sizeof(st));
    CHECK(fsr4_postpass_spirv_patch(in_spv, n_in, test_bda, &out_spv, &n_out, &st));
    CHECK(out_spv != NULL && n_out > 5U && n_out < n_in);
    CHECK(st.orig_sdot_count == 960U);
    CHECK(st.patched_sdot_count == 0U);
    CHECK(st.scratch_stride_u32 == 30752U);

    /* Verify patched binary contents: 0 OpSDot, 0 Exp2, 0 FDiv, 8 UnpackUnorm4x8, Int64 added,
     * DotProduct stripped, meta_bda baked, decode constants (255/127, -1, 2, shift=5) present, dead constant pruned */
    uint32_t sdot_cnt = 0U;
    uint32_t exp2_cnt = 0U;
    uint32_t fdiv_cnt = 0U;
    uint32_t unpack_unorm_cnt = 0U;
    bool has_int64 = false;
    bool has_dot_cap = false;
    bool has_meta_bda = false;
    bool has_rho_scale = false;
    bool has_neg_one = false;
    bool has_two = false;
    bool has_shift_5 = false;
    bool has_dead_wt = false;
    size_t pos = 5U;
    while (pos < n_out) {
        uint16_t op = (uint16_t)(out_spv[pos] & 0xFFFFU);
        uint32_t len = out_spv[pos] >> 16U;
        CHECK(len >= 1U && pos + len <= n_out);
        if (op == 4450U) sdot_cnt++;
        if (op == 136U) fdiv_cnt++;
        if (op == 12U && len >= 5U) {
            if (out_spv[pos + 4U] == 29U) exp2_cnt++;
            if (out_spv[pos + 4U] == 64U) unpack_unorm_cnt++;
        }
        if (op == 17U && len == 2U) {
            if (out_spv[pos + 1U] == 11U) has_int64 = true;
            if (out_spv[pos + 1U] >= 6016U && out_spv[pos + 1U] <= 6019U) has_dot_cap = true;
        }
        if (op == 43U && len == 5U) {
            uint64_t v = (uint64_t)out_spv[pos + 3U] | ((uint64_t)out_spv[pos + 4U] << 32U);
            if (v == test_bda) has_meta_bda = true;
        }
        if (op == 43U && len == 4U) {
            if (out_spv[pos + 3U] == 0x40008102U) has_rho_scale = true;
            if (out_spv[pos + 3U] == 0xBF800000U) has_neg_one = true;
            if (out_spv[pos + 3U] == 0x40000000U) has_two = true;
            if (out_spv[pos + 3U] == 5U) has_shift_5 = true;
            if (out_spv[pos + 3U] == 0x13579BDFU) has_dead_wt = true;
        }
        pos += len;
    }
    CHECK(sdot_cnt == 0U);
    CHECK(exp2_cnt == 0U);
    CHECK(fdiv_cnt == 0U);
    CHECK(unpack_unorm_cnt == 8U);
    CHECK(has_int64);
    CHECK(!has_dot_cap);
    CHECK(has_meta_bda);
    CHECK(has_rho_scale && has_neg_one && has_two && has_shift_5);
    CHECK(!has_dead_wt);
    free(out_spv);
    free(in_spv);

    /* 2. Negative guards: INT8_Lite (1536 OpSDot), Lite alt offset, FP8 (0 OpSDot), wrong LocalSize, corrupted head pattern */
    size_t n_neg = 0U;
    uint32_t *spv_lite = build_synthetic_postpass_spv(1536U, 256U, false, false, &n_neg);
    CHECK(!fsr4_postpass_spirv_is_candidate(spv_lite, n_neg));
    free(spv_lite);

    uint32_t *spv_alt = build_synthetic_postpass_spv(960U, 256U, true, false, &n_neg);
    CHECK(!fsr4_postpass_spirv_is_candidate(spv_alt, n_neg));
    free(spv_alt);

    uint32_t *spv_fp8 = build_synthetic_postpass_spv(0U, 256U, false, false, &n_neg);
    CHECK(!fsr4_postpass_spirv_is_candidate(spv_fp8, n_neg));
    free(spv_fp8);

    uint32_t *spv_ls = build_synthetic_postpass_spv(960U, 64U, false, false, &n_neg);
    CHECK(!fsr4_postpass_spirv_is_candidate(spv_ls, n_neg));
    free(spv_ls);

    uint32_t *spv_bad = build_synthetic_postpass_spv(960U, 256U, false, true, &n_neg);
    CHECK(fsr4_postpass_spirv_is_candidate(spv_bad, n_neg));
    uint32_t *bad_out = NULL;
    size_t bad_n = 0U;
    CHECK(!fsr4_postpass_spirv_patch(spv_bad, n_neg, test_bda, &bad_out, &bad_n, NULL));
    CHECK(bad_out == NULL);
    free(spv_bad);

    /* 3. Synthetic 3-scale FP8 WMMA postpass (LocalSize 32, 27 OpCooperativeMatrixMulAddKHR,
     *    1 OpCooperativeMatrixStoreKHR into Workgroup array, 8 slot loads -> tanh/2*sig/sig),
     *    testing both vkd3d 2.x/3.0 separate-entry and vkd3d 3.2+ merged entry_ml_blk layouts. */
    for (int vkd3d_layout = 0; vkd3d_layout < 2; ++vkd3d_layout) {
        uint32_t buf[2048];
        size_t p = 5U;
        const uint32_t id_glsl = 1U, id_main = 2U, id_void = 3U, id_fn = 4U;
        const uint32_t id_f32 = 5U, id_u32 = 6U, id_v2u32 = 7U, id_v4f32 = 8U, id_bool = 9U;
        const uint32_t id_fp8 = 10U, id_cm_acc = 11U, id_cm_a = 12U, id_cm_b = 13U;
        const uint32_t id_arr256 = 14U, id_ptr_wg_arr = 15U, id_sh_var = 16U, id_ptr_wg_u32 = 17U;
        const uint32_t id_ptr_fn_acc = 18U, id_fn_var = 19U, id_helper_fn_ty = 20U, id_helper_fn = 21U;
        const uint32_t id_c0 = 22U, id_c1 = 23U, id_c2 = 24U, id_c3 = 25U, id_c4 = 26U;
        const uint32_t id_c5 = 27U, id_c6 = 28U, id_c7 = 29U, id_c16 = 30U, id_c256 = 31U, id_cstride = 32U;
        const uint32_t id_cf1 = 33U, id_cf2 = 34U, id_cfp = 35U, id_cfn = 36U;
        const uint32_t id_cnull_acc = 37U, id_cnull_a = 38U, id_cnull_b = 39U;
        const uint32_t id_lbl_entry = 40U, id_lbl_ml = 41U, id_lbl_mid = 42U;
        const uint32_t id_lbl_pre = 43U, id_lbl_out = 44U, id_lbl_in = 45U;
        const uint32_t id_lbl_bias = 46U, id_lbl_head = 47U, id_lbl_in_cont = 48U;
        const uint32_t id_lbl_in_merge = 49U, id_lbl_out_cont = 50U, id_lbl_out_merge = 51U;
        const uint32_t id_lbl_helper = 52U;
        const uint32_t id_wgx = 53U, id_wgy = 54U, id_lane = 55U;
        const uint32_t id_ox_base = 56U, id_oy_base = 57U;
        const uint32_t id_ophi = 58U, id_iphi = 59U, id_onxt = 60U, id_inxt = 61U;
        const uint32_t id_ox_sh = 62U, id_ox_add = 63U, id_ox = 64U, id_oy = 65U;
        const uint32_t id_img_ty = 66U, id_img_val = 67U, id_coord = 68U;
        const uint32_t id_c_true = 69U;
        const uint32_t id_ptr_in_u32 = 70U, id_v_wgx = 71U, id_v_wgy = 72U, id_v_lane = 73U;

#define PUSH_FP8(op, ...) do { \
            const uint32_t _ops[] = { __VA_ARGS__ }; \
            uint32_t _n = (uint32_t)(sizeof(_ops) / sizeof(_ops[0])); \
            buf[p++] = ((_n + 1U) << 16U) | (uint32_t)(op); \
            for (uint32_t _k = 0U; _k < _n; ++_k) buf[p++] = _ops[_k]; \
        } while (0)

        PUSH_FP8(17U, 1U);     /* Shader */
        PUSH_FP8(17U, 4212U);  /* Float8EXT */
        PUSH_FP8(17U, 4213U);  /* Float8CooperativeMatrixEXT */
        PUSH_FP8(17U, 5345U);  /* VulkanMemoryModel */
        PUSH_FP8(17U, 5347U);  /* PhysicalStorageBufferAddresses */
        PUSH_FP8(17U, 6022U);  /* CooperativeMatrixKHR */

        const char *exts[3] = {
            "SPV_EXT_float8",
            "SPV_KHR_cooperative_matrix",
            "SPV_KHR_physical_storage_buffer",
        };
        for (uint32_t ei = 0U; ei < 3U; ++ei) {
            size_t sl = strlen(exts[ei]) + 1U;
            uint32_t wl = (uint32_t)((sl + 3U) / 4U);
            buf[p++] = ((wl + 1U) << 16U) | 10U;
            memset(&buf[p], 0, (size_t)wl * 4U);
            memcpy(&buf[p], exts[ei], sl);
            p += wl;
        }
        {
            const char g[] = "GLSL.std.450";
            uint32_t wl = (uint32_t)((sizeof(g) + 3U) / 4U);
            buf[p++] = ((wl + 2U) << 16U) | 11U;
            buf[p++] = id_glsl;
            memcpy(&buf[p], g, sizeof(g));
            p += wl;
        }
        PUSH_FP8(14U, 5348U, 3U); /* PhysicalStorageBuffer64 Vulkan */
        PUSH_FP8(15U, 5U, id_main, 0x6E69616DU, 0U, id_sh_var, id_v_wgx, id_v_wgy, id_v_lane);
        PUSH_FP8(16U, id_main, 17U, 32U, 1U, 1U); /* LocalSize 32 1 1 */
        PUSH_FP8(5U, id_helper_fn, 0x706C6568U, 0U); /* OpName %helper "help" */

        PUSH_FP8(19U, id_void);
        PUSH_FP8(33U, id_fn, id_void);
        PUSH_FP8(22U, id_f32, 32U);
        PUSH_FP8(21U, id_u32, 32U, 0U);
        PUSH_FP8(23U, id_v2u32, id_u32, 2U);
        PUSH_FP8(23U, id_v4f32, id_f32, 4U);
        PUSH_FP8(20U, id_bool);
        PUSH_FP8(22U, id_fp8, 8U, 4214U);
        PUSH_FP8(43U, id_u32, id_c0, 0U);
        PUSH_FP8(43U, id_u32, id_c1, 1U);
        PUSH_FP8(43U, id_u32, id_c2, 2U);
        PUSH_FP8(43U, id_u32, id_c3, 3U);
        PUSH_FP8(43U, id_u32, id_c4, 4U);
        PUSH_FP8(43U, id_u32, id_c5, 5U);
        PUSH_FP8(43U, id_u32, id_c6, 6U);
        PUSH_FP8(43U, id_u32, id_c7, 7U);
        PUSH_FP8(43U, id_u32, id_c16, 16U);
        PUSH_FP8(43U, id_u32, id_c256, 256U);
        PUSH_FP8(43U, id_u32, id_cstride, 15392U);
        PUSH_FP8(43U, id_f32, id_cf1, 0x3F800000U);
        PUSH_FP8(43U, id_f32, id_cf2, 0x40000000U);
        PUSH_FP8(43U, id_f32, id_cfp, 0x3FB8AA3BU); /* +log2(e) */
        PUSH_FP8(43U, id_f32, id_cfn, 0xBFB8AA3BU); /* -log2(e) */
        PUSH_FP8(41U, id_bool, id_c_true);
        PUSH_FP8(4456U, id_cm_acc, id_f32, id_c3, id_c16, id_c16, id_c2);
        PUSH_FP8(4456U, id_cm_a, id_fp8, id_c3, id_c16, id_c16, id_c0);
        PUSH_FP8(4456U, id_cm_b, id_fp8, id_c3, id_c16, id_c16, id_c1);
        PUSH_FP8(46U, id_cm_acc, id_cnull_acc);
        PUSH_FP8(46U, id_cm_a, id_cnull_a);
        PUSH_FP8(46U, id_cm_b, id_cnull_b);
        PUSH_FP8(28U, id_arr256, id_u32, id_c256);
        PUSH_FP8(32U, id_ptr_wg_arr, 4U, id_arr256);
        PUSH_FP8(59U, id_ptr_wg_arr, id_sh_var, 4U);
        PUSH_FP8(32U, id_ptr_wg_u32, 4U, id_u32);
        PUSH_FP8(32U, id_ptr_fn_acc, 7U, id_cm_acc);
        PUSH_FP8(33U, id_helper_fn_ty, id_cm_acc);
        PUSH_FP8(25U, id_img_ty, id_f32, 1U, 0U, 0U, 0U, 2U, 0U);
        PUSH_FP8(46U, id_img_ty, id_img_val);
        PUSH_FP8(32U, id_ptr_in_u32, 1U, id_u32);
        PUSH_FP8(59U, id_ptr_in_u32, id_v_wgx, 1U);
        PUSH_FP8(59U, id_ptr_in_u32, id_v_wgy, 1U);
        PUSH_FP8(59U, id_ptr_in_u32, id_v_lane, 1U);

        /* main() */
        PUSH_FP8(54U, id_void, id_main, 0U, id_fn);
        PUSH_FP8(248U, id_lbl_entry);
        PUSH_FP8(59U, id_ptr_fn_acc, id_fn_var, 7U);
        if (vkd3d_layout == 0) {
            PUSH_FP8(61U, id_u32, id_wgx, id_v_wgx);
            PUSH_FP8(61U, id_u32, id_wgy, id_v_wgy);
        }
        PUSH_FP8(249U, id_lbl_ml);

        uint32_t next_id = 100U;
        PUSH_FP8(248U, id_lbl_ml);
        if (vkd3d_layout == 1) {
            PUSH_FP8(61U, id_u32, id_wgx, id_v_wgx);
            PUSH_FP8(61U, id_u32, id_wgy, id_v_wgy);
        }
        PUSH_FP8(196U, id_u32, id_ox_base, id_wgx, id_c6);
        uint32_t last_cm = id_cnull_acc;
        for (uint32_t m = 0U; m < 26U; ++m) {
            uint32_t cid = next_id++;
            PUSH_FP8(4459U, id_cm_acc, cid, id_cnull_a, id_cnull_b, last_cm);
            last_cm = cid;
        }
        PUSH_FP8(249U, id_lbl_mid);

        PUSH_FP8(248U, id_lbl_mid);
        PUSH_FP8(196U, id_u32, id_oy_base, id_wgy, id_c1);
        PUSH_FP8(249U, id_lbl_pre);

        PUSH_FP8(248U, id_lbl_pre);
        PUSH_FP8(62U, id_fn_var, last_cm);
        {
            uint32_t call_id = next_id++;
            PUSH_FP8(57U, id_cm_acc, call_id, id_helper_fn);
            PUSH_FP8(62U, id_fn_var, call_id);
        }
        PUSH_FP8(249U, id_lbl_out);

        PUSH_FP8(248U, id_lbl_out);
        PUSH_FP8(245U, id_u32, id_ophi, id_c0, id_lbl_pre, id_onxt, id_lbl_out_cont);
        PUSH_FP8(246U, id_lbl_out_merge, id_lbl_out_cont, 0U);
        PUSH_FP8(249U, id_lbl_in);

        PUSH_FP8(248U, id_lbl_in);
        PUSH_FP8(245U, id_u32, id_iphi, id_c0, id_lbl_out, id_inxt, id_lbl_in_cont);
        uint32_t head_cm = next_id++;
        PUSH_FP8(4459U, id_cm_acc, head_cm, id_cnull_a, id_cnull_b, id_cnull_acc);
        PUSH_FP8(246U, id_lbl_in_merge, id_lbl_in_cont, 0U);
        PUSH_FP8(249U, id_lbl_bias);

        PUSH_FP8(248U, id_lbl_bias);
        PUSH_FP8(249U, id_lbl_head);

        PUSH_FP8(248U, id_lbl_head);
        uint32_t ac_st = next_id++;
        PUSH_FP8(65U, id_ptr_wg_u32, ac_st, id_sh_var, id_c0);
        PUSH_FP8(4458U, ac_st, head_cm, id_c1, id_c16);

        uint32_t slot_ld[8];
        const uint32_t c_slots[8] = { id_c0, id_c1, id_c2, id_c3, id_c4, id_c5, id_c6, id_c7 };
        for (uint32_t s = 0U; s < 8U; ++s) {
            uint32_t l_id = next_id++;
            uint32_t sh_id = next_id++;
            PUSH_FP8(61U, id_u32, l_id, id_v_lane);
            PUSH_FP8(196U, id_u32, sh_id, l_id, id_c3);
            uint32_t idx_id = sh_id;
            if (s > 0U) {
                idx_id = next_id++;
                PUSH_FP8(197U, id_u32, idx_id, sh_id, c_slots[s]);
            }
            uint32_t ac_id = next_id++;
            slot_ld[s] = next_id++;
            PUSH_FP8(65U, id_ptr_wg_u32, ac_id, id_sh_var, idx_id);
            PUSH_FP8(61U, id_u32, slot_ld[s], ac_id);
        }

        PUSH_FP8(61U, id_u32, id_lane, id_v_lane);
        PUSH_FP8(128U, id_u32, id_oy, id_iphi, id_oy_base);
        PUSH_FP8(196U, id_u32, id_ox_sh, id_ophi, id_c5);
        PUSH_FP8(128U, id_u32, id_ox_add, id_ox_sh, id_ox_base);
        PUSH_FP8(128U, id_u32, id_ox, id_ox_add, id_lane);

        uint32_t fdiv[8];
        for (uint32_t s = 0U; s < 8U; ++s) {
            uint32_t bc = next_id++;
            PUSH_FP8(124U, id_f32, bc, slot_ld[s]);
            if (s == 0U) {
                uint32_t mp = next_id++, ep = next_id++, mn = next_id++, en = next_id++;
                uint32_t sb = next_id++, ad = next_id++;
                fdiv[s] = next_id++;
                PUSH_FP8(133U, id_f32, mp, bc, id_cfp);
                PUSH_FP8(12U, id_f32, ep, id_glsl, 29U, mp);
                PUSH_FP8(133U, id_f32, mn, bc, id_cfn);
                PUSH_FP8(12U, id_f32, en, id_glsl, 29U, mn);
                PUSH_FP8(131U, id_f32, sb, ep, en);
                PUSH_FP8(129U, id_f32, ad, en, ep);
                PUSH_FP8(136U, id_f32, fdiv[s], sb, ad);
            } else {
                uint32_t mn = next_id++, ex = next_id++, ad = next_id++;
                uint32_t num = (s == 1U || s == 2U) ? id_cf2 : id_cf1;
                fdiv[s] = next_id++;
                PUSH_FP8(133U, id_f32, mn, bc, id_cfn);
                PUSH_FP8(12U, id_f32, ex, id_glsl, 29U, mn);
                PUSH_FP8(129U, id_f32, ad, ex, id_cf1);
                PUSH_FP8(136U, id_f32, fdiv[s], num, ad);
            }
        }
        PUSH_FP8(80U, id_v2u32, id_coord, id_ox, id_oy);
        uint32_t v_rec = next_id++, v_recon = next_id++;
        PUSH_FP8(80U, id_v4f32, v_rec, fdiv[4], fdiv[5], fdiv[6], fdiv[7]);
        PUSH_FP8(80U, id_v4f32, v_recon, fdiv[0], fdiv[1], fdiv[2], fdiv[3]);
        PUSH_FP8(99U, id_img_val, id_coord, v_rec);
        PUSH_FP8(99U, id_img_val, id_coord, v_recon);
        PUSH_FP8(99U, id_img_val, id_coord, v_recon);
        PUSH_FP8(128U, id_u32, id_inxt, id_iphi, id_c1);
        PUSH_FP8(250U, id_c_true, id_lbl_in_merge, id_lbl_in_cont);

        PUSH_FP8(248U, id_lbl_in_cont);
        PUSH_FP8(249U, id_lbl_in);
        PUSH_FP8(248U, id_lbl_in_merge);
        PUSH_FP8(128U, id_u32, id_onxt, id_ophi, id_c1);
        PUSH_FP8(250U, id_c_true, id_lbl_out_merge, id_lbl_out_cont);
        PUSH_FP8(248U, id_lbl_out_cont);
        PUSH_FP8(249U, id_lbl_out);
        PUSH_FP8(248U, id_lbl_out_merge);
        buf[p++] = (1U << 16U) | 253U; /* OpReturn */
        buf[p++] = (1U << 16U) | 56U;  /* OpFunctionEnd */

        /* Dead helper function (must be stripped completely) */
        PUSH_FP8(54U, id_cm_acc, id_helper_fn, 0U, id_helper_fn_ty);
        PUSH_FP8(248U, id_lbl_helper);
        PUSH_FP8(254U, id_cnull_acc);
        buf[p++] = (1U << 16U) | 56U;  /* OpFunctionEnd */
#undef PUSH_FP8

        buf[0] = 0x07230203U;
        buf[1] = 0x00010600U;
        buf[2] = 0U;
        buf[3] = next_id;
        buf[4] = 0U;

        CHECK(fsr4_postpass_spirv_is_candidate(buf, p));
        uint32_t *fp8_out = NULL;
        size_t fp8_out_n = 0U;
        Fsr4PostpassPatchStats fp8_st;
        memset(&fp8_st, 0, sizeof(fp8_st));
        CHECK(fsr4_postpass_spirv_patch(buf, p, test_bda, &fp8_out, &fp8_out_n, &fp8_st));
        CHECK(fp8_out != NULL && fp8_out_n > 5U && fp8_out_n < p);
        CHECK(fp8_st.is_fp8_cmat);
        CHECK(fp8_st.orig_sdot_count == 27U);
        CHECK(fp8_st.patched_sdot_count == 0U);
        CHECK(fp8_st.scratch_stride_u32 == 15392U);

        uint32_t cmat_ops = 0U, f8_caps = 0U, unpacks = 0U, funcs = 0U;
        bool has_i64 = false, has_bda = false, has_sh_in_ep = false;
        bool has_wgx_def = false, has_wgy_def = false;
        size_t q = 5U;
        while (q < fp8_out_n) {
            uint16_t op = (uint16_t)(fp8_out[q] & 0xFFFFU);
            uint32_t len = fp8_out[q] >> 16U;
            CHECK(len >= 1U && q + len <= fp8_out_n);
            if (op >= 4456U && op <= 4460U) cmat_ops++;
            if (op == 61U && len >= 4U) {
                if (fp8_out[q + 2U] == id_wgx) has_wgx_def = true;
                if (fp8_out[q + 2U] == id_wgy) has_wgy_def = true;
            }
            if (op == 17U && len == 2U) {
                if (fp8_out[q + 1U] == 11U) has_i64 = true;
                if (fp8_out[q + 1U] == 4212U || fp8_out[q + 1U] == 4213U || fp8_out[q + 1U] == 6022U) f8_caps++;
            }
            if (op == 12U && len >= 5U && fp8_out[q + 4U] == 64U) unpacks++;
            if (op == 54U) funcs++;
            if (op == 43U && len == 5U) {
                uint64_t v = (uint64_t)fp8_out[q + 3U] | ((uint64_t)fp8_out[q + 4U] << 32U);
                if (v == test_bda) has_bda = true;
            }
            if (op == 15U) {
                for (uint32_t k = 4U; k < len; ++k) {
                    if (fp8_out[q + k] == id_sh_var) has_sh_in_ep = true;
                }
            }
            q += len;
        }
        CHECK(cmat_ops == 0U);
        CHECK(f8_caps == 0U);
        CHECK(unpacks == 2U);
        CHECK(funcs == 1U);
        CHECK(has_i64 && has_bda && !has_sh_in_ep && has_wgx_def && has_wgy_def);
        free(fp8_out);
    }
}

static void test_postpass_cmat_layer_e2e_routes(void) {
    char dir[] = "/tmp/fsr4_cmat_pp_XXXXXX";
    CHECK(mkdtemp(dir) != NULL);

    char wpath[256];
    snprintf(wpath, sizeof(wpath), "%s/fsr4_default.fsr4w", dir);
    {
        fsr4_hybrid_weights_t syn;
        CHECK(fsr4_hybrid_weights_init_synthetic(256U, &syn));
        CHECK(fsr4_hybrid_save_weights_cache(&syn, wpath));
        fsr4_hybrid_weights_free(&syn);
    }

    fsr4_tile_plan_t tp;
    CHECK(fsr4_tile_plan_compute(3456U, 1944U, 0.84F, 32U, &tp));
    uint32_t grid_h = tp.ane.padded_h / 2U;

    char ws_hwx[256];
    snprintf(ws_hwx, sizeof(ws_hwx), "%s/fsr4_default_h16_post_stem_tile_896x%u.hwx", dir, grid_h);
    {
        FILE *f = fopen(ws_hwx, "wb");
        CHECK(f != NULL);
        uint8_t dummy[16] = { 0 };
        CHECK(fwrite(dummy, 1, sizeof(dummy), f) == sizeof(dummy));
        fclose(f);
    }

    setenv("AURORA_FSR4_ANE_CACHE_DIR", dir, 1);
    unsetenv("AURORA_FSR4_ANE_MODE");
    setenv("AURORA_FSR4_ANE_GPU_FRACTION", "0.84", 1);
    unsetenv("AURORA_FSR4_ANE_WSPLIT");
    unsetenv("AURORA_FSR4_CMAT_POSTPASS");

    VkInstance inst = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue q = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    DeviceData *dd = setup_rich_mock_device(true, 6U, &inst, &dev, &q, &pool);
    dd->ane_info.chip_family = DRM_ANE_CHIP_H16;
    dd->ane_info.timeline_multibank_supported = true;
    dd->gpu_fp16_supported = true;
    dd->gpu_cmat_f16_8x8 = true;
    dd->bda_supported = true;
    dd->shader_int64_supported = true;
    dd->cmat_postpass_enabled = true;
    dd->gpu_cores = 40U;
    dd->timeline_semaphore_enabled = true;
    dd->ane.tl_slot_done = (VkSemaphore)(uintptr_t)0xD009ULL;
    dd->ane.loaded_mode = FSR4_ANE_MODE_HYBRID_TILE;
    dd->ane.loaded_grid_w = 896U;
    dd->ane.loaded_grid_h = grid_h;
    dd->ane.loaded_ane_in_c = 16U;
    dd->ane.loaded_ane_out_c = 16U;
    dd->ane.loaded_model_hash = 0ULL;

    PFN_vkCreateShaderModule pfn_csm = (PFN_vkCreateShaderModule)vkGetDeviceProcAddr(dev, "vkCreateShaderModule");
    PFN_vkDestroyShaderModule pfn_dsm = (PFN_vkDestroyShaderModule)vkGetDeviceProcAddr(dev, "vkDestroyShaderModule");
    PFN_vkCreateComputePipelines pfn_ccp = (PFN_vkCreateComputePipelines)vkGetDeviceProcAddr(dev, "vkCreateComputePipelines");
    PFN_vkDestroyPipeline pfn_dp = (PFN_vkDestroyPipeline)vkGetDeviceProcAddr(dev, "vkDestroyPipeline");
    PFN_vkAllocateCommandBuffers pfn_acb = (PFN_vkAllocateCommandBuffers)vkGetDeviceProcAddr(dev, "vkAllocateCommandBuffers");
    PFN_vkBeginCommandBuffer pfn_bcb = (PFN_vkBeginCommandBuffer)vkGetDeviceProcAddr(dev, "vkBeginCommandBuffer");
    PFN_vkEndCommandBuffer pfn_ecb = (PFN_vkEndCommandBuffer)vkGetDeviceProcAddr(dev, "vkEndCommandBuffer");
    PFN_vkCmdBindPipeline pfn_bp = (PFN_vkCmdBindPipeline)vkGetDeviceProcAddr(dev, "vkCmdBindPipeline");
    PFN_vkCmdDispatch pfn_disp = (PFN_vkCmdDispatch)vkGetDeviceProcAddr(dev, "vkCmdDispatch");
    PFN_vkQueueSubmit2 pfn_sub2 = (PFN_vkQueueSubmit2)vkGetDeviceProcAddr(dev, "vkQueueSubmit2");
    PFN_vkDestroyDevice pfn_dd = (PFN_vkDestroyDevice)vkGetDeviceProcAddr(dev, "vkDestroyDevice");
    PFN_vkDestroyInstance pfn_di = (PFN_vkDestroyInstance)vkGetInstanceProcAddr(inst, "vkDestroyInstance");

    /* 1. Warm Fossilize cache lookup (module==NULL + module identifier + FAIL_ON_COMPILE_REQUIRED)
     *    MUST return VK_PIPELINE_COMPILE_REQUIRED so vkd3d-proton supplies SPIR-V! */
    uint8_t dummy_id[16] = { 1, 2, 3, 4 };
    VkPipelineShaderStageModuleIdentifierCreateInfoEXT mod_id = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_MODULE_IDENTIFIER_CREATE_INFO_EXT,
        .identifierSize = sizeof(dummy_id),
        .pIdentifier = dummy_id,
    };
    VkPipelineCreateFlags2CreateInfo flags2 = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO,
        .flags = VK_PIPELINE_CREATE_2_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT,
    };
    VkComputePipelineCreateInfo warm_ci;
    memset(&warm_ci, 0, sizeof(warm_ci));
    warm_ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    warm_ci.pNext = &flags2;
    warm_ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    warm_ci.stage.pNext = &mod_id;
    warm_ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    warm_ci.stage.module = VK_NULL_HANDLE;
    warm_ci.stage.pName = "main";
    VkPipeline warm_pipe = (VkPipeline)(uintptr_t)0x1234ULL;
    CHECK(pfn_ccp(dev, VK_NULL_HANDLE, 1U, &warm_ci, NULL, &warm_pipe) == VK_PIPELINE_COMPILE_REQUIRED);
    CHECK(warm_pipe == VK_NULL_HANDLE);

    /* 2. Supply candidate 3-scale INT8 postpass SPIR-V -> companion fast_pipe created & tracked */
    size_t spv_n = 0U;
    uint32_t *spv = build_synthetic_postpass_spv(960U, 256U, false, false, &spv_n);
    CHECK(spv != NULL);
    VkShaderModuleCreateInfo smci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = spv_n * sizeof(uint32_t),
        .pCode = spv,
    };
    VkShaderModule sm = VK_NULL_HANDLE;
    CHECK(pfn_csm(dev, &smci, NULL, &sm) == VK_SUCCESS);
    CHECK(sm != VK_NULL_HANDLE);

    VkComputePipelineCreateInfo pp_ci;
    memset(&pp_ci, 0, sizeof(pp_ci));
    pp_ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pp_ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    pp_ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    pp_ci.stage.module = sm;
    pp_ci.stage.pName = "main";
    VkPipeline orig_pp_pipe = VK_NULL_HANDLE;
    g_rm.create_compute_pipe_calls = 0U;
    CHECK(pfn_ccp(dev, VK_NULL_HANDLE, 1U, &pp_ci, NULL, &orig_pp_pipe) == VK_SUCCESS);
    CHECK(orig_pp_pipe != VK_NULL_HANDLE);
    CHECK(g_rm.create_compute_pipe_calls == 2U); /* original + companion fast_pipe */
    pfn_dsm(dev, sm, NULL);
    free(spv);

    pthread_rwlock_rdlock(&dd->handle_lock);
    TrackedCompanionKind ckind = TRACKED_COMPANION_NONE;
    VkPipeline fast_pp_pipe = layer_find_postpass_fast_pipeline_locked(dd, orig_pp_pipe, &ckind);
    pthread_rwlock_unlock(&dd->handle_lock);
    CHECK(fast_pp_pipe != VK_NULL_HANDLE && fast_pp_pipe != orig_pp_pipe &&
          ckind == TRACKED_COMPANION_POSTPASS_INT8);
    CHECK(dd->hybrid.b_head_meta.valid && dd->hybrid.head_meta_bda != 0ULL);

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1U,
    };
    CHECK(pfn_acb(dev, &cbai, &cmd) == VK_SUCCESS);

    VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    VkBuffer scratch_buf = (VkBuffer)(uintptr_t)0xB901ULL;
    VkBuffer status_buf = (VkBuffer)(uintptr_t)0xB902ULL;
    const uint32_t res1_i8 = fsr4_ane_pack_scratch_reserved1(1U, 1U, FSR4_ANE_SCRATCH_FMT_INT8);
    VkCommandBufferSubmitInfo cbsi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
        .commandBuffer = cmd,
    };
    VkSubmitInfo2 si2 = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
        .commandBufferInfoCount = 1U,
        .pCommandBufferInfos = &cbsi,
    };
    VkFence caller_fence = (VkFence)(uintptr_t)0xF910ULL;

    /* 3. GPU_FP16 @ 1728x1116 (<1080p): swaps postpass to fast_pipe, runs p_s1_head_bda_gpu, skips s1_scratch_out! */
    const uint32_t stride_1728 = 15392U;
    const VkDeviceSize slice_1728 = (VkDeviceSize)stride_1728 * 560ULL;
    g_rm.postpass_dispatch_count = 0U;
    g_rm.head_bda_gpu_count = 0U;
    g_rm.head_bda_ane_count = 0U;
    g_rm.s1_scratch_out_count = 0U;
    g_rm.head_meta_update_count = 0U;
    CHECK(pfn_bcb(cmd, &bi) == VK_SUCCESS);
    record_scratch_sentinel_hndl(dev, cmd, FSR4_ANE_MODE_AUTO, 0U, 1728U, 1116U,
                                 stride_1728, res1_i8, 400U,
                                 scratch_buf, 0ULL, slice_1728, 33554432ULL, slice_1728, status_buf);
    pfn_bp(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, orig_pp_pipe);
    pfn_disp(cmd, (864U + 15U) / 16U, (558U + 15U) / 16U, 1U);
    CHECK(pfn_ecb(cmd) == VK_SUCCESS);

    TrackedCommandBuffer *cb = layer_find_cmd_buf(cmd);
    CHECK(cb && cb->reset.has_sentinel);
    CHECK(cb->sentinel_route.route == VK_HYBRID_ROUTE_GPU_FP16);
    CHECK(cb->reset.postpass_intercepted == true);
    CHECK(dd->hybrid.use_cmat_bda == true);
    g_rm.watch_s1_scratch_out_pl = dd->hybrid.p_s1_scratch_out_fmt[2].pl;
    CHECK(g_rm.watch_s1_scratch_out_pl != VK_NULL_HANDLE);
    CHECK(g_rm.postpass_dispatch_count == 1U);
    CHECK(g_rm.postpass_dispatch_pipes[0] == fast_pp_pipe);
    CHECK(g_rm.cur_bound_compute_pipe == orig_pp_pipe); /* cleanly restored */

    CHECK(pfn_sub2(q, 1U, &si2, caller_fence) == VK_SUCCESS);
    CHECK(g_rm.head_bda_gpu_count == 1U);
    CHECK(g_rm.head_bda_ane_count == 0U);
    CHECK(g_rm.s1_scratch_out_count == 0U);
    CHECK(g_rm.head_bda_gpu_pcs[0][6] == 864U);  /* write_w */
    CHECK(g_rm.head_bda_gpu_pcs[0][7] == 558U);  /* write_h */
    CHECK(g_rm.head_bda_gpu_pcs[0][8] == 864U);  /* full_s1_w */
    CHECK(g_rm.head_bda_gpu_pcs[0][9] == 558U);  /* full_s1_h */
    CHECK(g_rm.head_meta_update_count == 1U);
    CHECK(dd->hybrid.cap_postpass_head_bytes == 864ULL * 560ULL * 32ULL); /* 32 B/S1-px (v2: halved!) */
    CHECK(g_rm.last_head_meta.head_bda == dd->hybrid.postpass_head_bda);
    CHECK(g_rm.last_head_meta.s1_stride == 864U);
    CHECK(g_rm.last_head_meta.s1_w_m1 == 863U);
    CHECK(g_rm.last_head_meta.s1_h_m1 == 557U);

    /* 4. HYBRID_TILE W-Split @ 3456x1944: GPU top runs p_s1_head_bda_gpu, ANE bottom runs 2x p_s1_head_bda_ane, skips scratch_pack! */
    const uint32_t stride_3456 = 27744U;
    const VkDeviceSize slice_3456 = (VkDeviceSize)stride_3456 * 975ULL;
    g_rm.postpass_dispatch_count = 0U;
    g_rm.head_bda_gpu_count = 0U;
    g_rm.head_bda_ane_count = 0U;
    g_rm.s1_scratch_out_count = 0U;
    g_rm.scratch_pack_ane_count = 0U;
    g_rm.head_meta_update_count = 0U;
    CHECK(pfn_bcb(cmd, &bi) == VK_SUCCESS);
    record_scratch_sentinel_hndl(dev, cmd, FSR4_ANE_MODE_AUTO, 0U, 3456U, 1944U,
                                 stride_3456, res1_i8, 401U,
                                 scratch_buf, 0ULL, slice_3456, 66547328ULL, slice_3456, status_buf);
    pfn_bp(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, orig_pp_pipe);
    pfn_disp(cmd, (1728U + 15U) / 16U, (972U + 15U) / 16U, 1U);
    CHECK(pfn_ecb(cmd) == VK_SUCCESS);
    CHECK(cb->sentinel_route.route == VK_HYBRID_ROUTE_HYBRID_TILE);
    CHECK(cb->sentinel_route.wsplit == true);
    CHECK(cb->reset.postpass_intercepted == true);
    CHECK(g_rm.postpass_dispatch_count == 1U);
    CHECK(g_rm.postpass_dispatch_pipes[0] == fast_pp_pipe);

    CHECK(pfn_sub2(q, 1U, &si2, caller_fence) == VK_SUCCESS);
    CHECK(g_rm.head_bda_gpu_count == 1U);
    CHECK(g_rm.head_bda_ane_count == 2U);
    CHECK(g_rm.s1_scratch_out_count == 0U);
    CHECK(g_rm.scratch_pack_ane_count == 0U);
    /* Top GPU strip: dst_y_off=0, write_w=1728, write_h=split_s1 */
    uint32_t split_s1 = tp.split_y / 2U;
    uint32_t crop_top_s1 = tp.ane.halo_top_px / 2U;
    CHECK(g_rm.head_bda_gpu_pcs[0][5] == 0U);
    CHECK(g_rm.head_bda_gpu_pcs[0][6] == 1728U);
    CHECK(g_rm.head_bda_gpu_pcs[0][7] == split_s1);
    /* Bottom-left ANE strip: src_x_off=0, src_y_off=crop_top_s1, dst_x_off=0, dst_y_off=split_s1, write_w=864 */
    CHECK(g_rm.head_bda_ane_pcs[0][2] == 0U);
    CHECK(g_rm.head_bda_ane_pcs[0][3] == crop_top_s1);
    CHECK(g_rm.head_bda_ane_pcs[0][4] == 0U);
    CHECK(g_rm.head_bda_ane_pcs[0][5] == split_s1);
    CHECK(g_rm.head_bda_ane_pcs[0][6] == 864U);
    CHECK(g_rm.head_bda_ane_pcs[0][7] == 972U - split_s1);
    /* Bottom-right ANE strip: src_x_off=32, src_y_off=crop_top_s1, dst_x_off=864, dst_y_off=split_s1, write_w=864 */
    CHECK(g_rm.head_bda_ane_pcs[1][2] == 32U);
    CHECK(g_rm.head_bda_ane_pcs[1][3] == crop_top_s1);
    CHECK(g_rm.head_bda_ane_pcs[1][4] == 864U);
    CHECK(g_rm.head_bda_ane_pcs[1][5] == split_s1);
    CHECK(g_rm.head_bda_ane_pcs[1][6] == 864U);
    CHECK(g_rm.head_bda_ane_pcs[1][7] == 972U - split_s1);
    CHECK(g_rm.head_meta_update_count == 1U);
    CHECK(dd->hybrid.cap_postpass_head_bytes == 1728ULL * 976ULL * 32ULL); /* 32 B/S1-px (v2: halved!) */
    CHECK(g_rm.last_head_meta.s1_stride == 1728U);
    CHECK(g_rm.last_head_meta.s1_w_m1 == 1727U);
    CHECK(g_rm.last_head_meta.s1_h_m1 == 971U);

    /* 4b. Steady-state repeat frame at 3456x1944: cached head_meta skips redundant vkCmdUpdateBuffer! */
    g_rm.postpass_dispatch_count = 0U;
    g_rm.head_bda_gpu_count = 0U;
    g_rm.head_bda_ane_count = 0U;
    g_rm.head_meta_update_count = 0U;
    CHECK(pfn_bcb(cmd, &bi) == VK_SUCCESS);
    record_scratch_sentinel_hndl(dev, cmd, FSR4_ANE_MODE_AUTO, 0U, 3456U, 1944U,
                                 stride_3456, res1_i8, 401U,
                                 scratch_buf, 0ULL, slice_3456, 66547328ULL, slice_3456, status_buf);
    pfn_bp(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, orig_pp_pipe);
    pfn_disp(cmd, (1728U + 15U) / 16U, (972U + 15U) / 16U, 1U);
    CHECK(pfn_ecb(cmd) == VK_SUCCESS);
    CHECK(pfn_sub2(q, 1U, &si2, caller_fence) == VK_SUCCESS);
    CHECK(g_rm.head_bda_gpu_count == 1U);
    CHECK(g_rm.head_bda_ane_count == 2U);
    CHECK(g_rm.head_meta_update_count == 0U);

    /* 5. Disabling cmat_postpass_enabled cleanly keeps orig_pp_pipe and runs s1_scratch_out */
    dd->cmat_postpass_enabled = false;
    g_rm.postpass_dispatch_count = 0U;
    g_rm.head_bda_gpu_count = 0U;
    g_rm.s1_scratch_out_count = 0U;
    CHECK(pfn_bcb(cmd, &bi) == VK_SUCCESS);
    record_scratch_sentinel_hndl(dev, cmd, FSR4_ANE_MODE_AUTO, 0U, 1728U, 1116U,
                                 stride_1728, res1_i8, 402U,
                                 scratch_buf, 0ULL, slice_1728, 33554432ULL, slice_1728, status_buf);
    pfn_bp(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, orig_pp_pipe);
    pfn_disp(cmd, (864U + 15U) / 16U, (558U + 15U) / 16U, 1U);
    CHECK(pfn_ecb(cmd) == VK_SUCCESS);
    CHECK(cb->reset.postpass_intercepted == false);
    CHECK(g_rm.postpass_dispatch_count == 1U);
    CHECK(g_rm.postpass_dispatch_pipes[0] == orig_pp_pipe);
    CHECK(pfn_sub2(q, 1U, &si2, caller_fence) == VK_SUCCESS);
    CHECK(g_rm.head_bda_gpu_count == 0U);
    CHECK(g_rm.s1_scratch_out_count == 1U);

    /* 6. Destroying orig_pp_pipe also destroys companion fast_pipe */
    g_rm.destroy_pipe_calls = 0U;
    pfn_dp(dev, orig_pp_pipe, NULL);
    CHECK(g_rm.destroy_pipe_calls == 2U);
    pthread_rwlock_rdlock(&dd->handle_lock);
    CHECK(layer_find_postpass_fast_pipeline_locked(dd, orig_pp_pipe, NULL) == VK_NULL_HANDLE);
    pthread_rwlock_unlock(&dd->handle_lock);

    unsetenv("AURORA_FSR4_ANE_GPU_FRACTION");
    unsetenv("AURORA_FSR4_ANE_CACHE_DIR");
    pfn_dd(dev, NULL);
    pfn_di(inst, NULL);
    unlink(wpath);
    unlink(ws_hwx);
    rmdir(dir);
}

static void test_odd_dim_1728x1117_ane_tile(void) {
    /* 1. SCRATCH_POST_STEM header & geometry accept odd 1728x1117 (MacBook Pro 16" notch Retina) */
    Fsr4AneSentinelHeader shdr;
    memset(&shdr, 0, sizeof(shdr));
    shdr.mode = FSR4_ANE_MODE_AUTO;
    shdr.flags = FSR4_ANE_FLAG_SCRATCH_POST_STEM |
                 FSR4_ANE_FLAG_INPUT_IS_BUFFER |
                 FSR4_ANE_FLAG_OUTPUT_IS_BUFFER;
    shdr.width = 1728U;
    shdr.height = 1117U;
    shdr.in_channels = 16U;
    shdr.out_channels = 16U;
    shdr.reserved0 = 15392U;
    shdr.reserved1 = fsr4_ane_pack_scratch_reserved1(1U, 1U, FSR4_ANE_SCRATCH_FMT_FP8_E4M3FN);
    fsr4_ane_header_finalize(&shdr);

    Fsr4AneScratchLayout slay;
    Fsr4AneGeometry sgeom;
    CHECK(fsr4_ane_decode_scratch_layout(&shdr, &slay));
    CHECK(slay.s1_w == 864U && slay.s1_h == 559U);
    CHECK(fsr4_ane_validate_header(&shdr, &sgeom));
    CHECK(sgeom.grid_w == 864U && sgeom.grid_h == 559U);

    /* 2. Set up mock cache dir with .fsr4w + cached 864x128 & 864x184 post-stem + image tile .hwx */
    char dir[] = "/tmp/fsr4_odd1117_XXXXXX";
    CHECK(mkdtemp(dir) != NULL);

    char wpath[256], ps_864x128[256], ps_864x184[256], img_864x128[256];
    snprintf(wpath, sizeof(wpath), "%s/fsr4_default.fsr4w", dir);
    snprintf(ps_864x128, sizeof(ps_864x128), "%s/fsr4_default_h16_post_stem_tile_864x128.hwx", dir);
    snprintf(ps_864x184, sizeof(ps_864x184), "%s/fsr4_default_h16_post_stem_tile_864x184.hwx", dir);
    snprintf(img_864x128, sizeof(img_864x128), "%s/fsr4_default_h16_tile_864x128.hwx", dir);
    {
        fsr4_hybrid_weights_t syn;
        CHECK(fsr4_hybrid_weights_init_synthetic(256U, &syn));
        CHECK(fsr4_hybrid_save_weights_cache(&syn, wpath));
        fsr4_hybrid_weights_free(&syn);
    }
    create_dummy_file(ps_864x128);
    create_dummy_file(ps_864x184);
    create_dummy_file(img_864x128);

    setenv("AURORA_FSR4_ANE_CACHE_DIR", dir, 1);
    unsetenv("AURORA_FSR4_ANE_MODE");
    setenv("AURORA_FSR4_ANE_GPU_FRACTION", "0.80", 1);
    unsetenv("AURORA_FSR4_ANE_WSPLIT");
    unsetenv("AURORA_FSR4_CMAT_POSTPASS");

    VkInstance inst = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue q = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    DeviceData *dd = setup_rich_mock_device(true, 6U, &inst, &dev, &q, &pool);
    dd->ane_info.chip_family = DRM_ANE_CHIP_H16;
    dd->ane_info.timeline_multibank_supported = true;
    dd->gpu_fp16_supported = true;
    dd->gpu_cmat_f16_8x8 = true;
    dd->bda_supported = true;
    dd->shader_int64_supported = true;
    dd->cmat_postpass_enabled = true;
    dd->gpu_cores = 32U;
    dd->timeline_semaphore_enabled = true;
    dd->ane.tl_slot_done = (VkSemaphore)(uintptr_t)0xD00BULL;
    dd->ane.loaded_mode = FSR4_ANE_MODE_HYBRID_TILE;
    dd->ane.loaded_grid_w = 864U;
    dd->ane.loaded_grid_h = 128U;
    dd->ane.loaded_ane_in_c = 16U;
    dd->ane.loaded_ane_out_c = 16U;
    dd->ane.loaded_model_hash = 0ULL;

    PFN_vkCreateShaderModule pfn_csm = (PFN_vkCreateShaderModule)vkGetDeviceProcAddr(dev, "vkCreateShaderModule");
    PFN_vkDestroyShaderModule pfn_dsm = (PFN_vkDestroyShaderModule)vkGetDeviceProcAddr(dev, "vkDestroyShaderModule");
    PFN_vkCreateComputePipelines pfn_ccp = (PFN_vkCreateComputePipelines)vkGetDeviceProcAddr(dev, "vkCreateComputePipelines");
    PFN_vkDestroyPipeline pfn_dp = (PFN_vkDestroyPipeline)vkGetDeviceProcAddr(dev, "vkDestroyPipeline");
    PFN_vkAllocateCommandBuffers pfn_acb = (PFN_vkAllocateCommandBuffers)vkGetDeviceProcAddr(dev, "vkAllocateCommandBuffers");
    PFN_vkBeginCommandBuffer pfn_bcb = (PFN_vkBeginCommandBuffer)vkGetDeviceProcAddr(dev, "vkBeginCommandBuffer");
    PFN_vkEndCommandBuffer pfn_ecb = (PFN_vkEndCommandBuffer)vkGetDeviceProcAddr(dev, "vkEndCommandBuffer");
    PFN_vkCmdBindPipeline pfn_bp = (PFN_vkCmdBindPipeline)vkGetDeviceProcAddr(dev, "vkCmdBindPipeline");
    PFN_vkCmdDispatch pfn_disp = (PFN_vkCmdDispatch)vkGetDeviceProcAddr(dev, "vkCmdDispatch");
    PFN_vkQueueSubmit2 pfn_sub2 = (PFN_vkQueueSubmit2)vkGetDeviceProcAddr(dev, "vkQueueSubmit2");
    PFN_vkDestroyDevice pfn_dd = (PFN_vkDestroyDevice)vkGetDeviceProcAddr(dev, "vkDestroyDevice");
    PFN_vkDestroyInstance pfn_di = (PFN_vkDestroyInstance)vkGetInstanceProcAddr(inst, "vkDestroyInstance");

    size_t spv_n = 0U;
    uint32_t *spv = build_synthetic_postpass_spv(960U, 256U, false, false, &spv_n);
    CHECK(spv != NULL);
    VkShaderModuleCreateInfo smci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = spv_n * sizeof(uint32_t),
        .pCode = spv,
    };
    VkShaderModule sm = VK_NULL_HANDLE;
    CHECK(pfn_csm(dev, &smci, NULL, &sm) == VK_SUCCESS);
    VkComputePipelineCreateInfo pp_ci;
    memset(&pp_ci, 0, sizeof(pp_ci));
    pp_ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pp_ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    pp_ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    pp_ci.stage.module = sm;
    pp_ci.stage.pName = "main";
    VkPipeline orig_pp_pipe = VK_NULL_HANDLE;
    CHECK(pfn_ccp(dev, VK_NULL_HANDLE, 1U, &pp_ci, NULL, &orig_pp_pipe) == VK_SUCCESS);
    pfn_dsm(dev, sm, NULL);
    free(spv);

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1U,
    };
    CHECK(pfn_acb(dev, &cbai, &cmd) == VK_SUCCESS);

    VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    VkBuffer scratch_buf = (VkBuffer)(uintptr_t)0xBA01ULL;
    VkBuffer status_buf = (VkBuffer)(uintptr_t)0xBA02ULL;
    const uint32_t stride_1728 = 15392U;
    const VkDeviceSize slice_1728 = (VkDeviceSize)stride_1728 * 562ULL;
    const uint32_t res1_i8 = fsr4_ane_pack_scratch_reserved1(1U, 1U, FSR4_ANE_SCRATCH_FMT_INT8);
    VkCommandBufferSubmitInfo cbsi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
        .commandBuffer = cmd,
    };
    VkSubmitInfo2 si2 = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
        .commandBufferInfoCount = 1U,
        .pCommandBufferInfos = &cbsi,
    };
    VkFence caller_fence = (VkFence)(uintptr_t)0xFA10ULL;

    /* 3. 1728x1117 @ 0.80 explicit HYBRID_TILE + postpass BDA: unlocks ANE HYBRID_TILE 864x128 with exact s1_h=559 bounds */
    dd->ane_info.timeline_multibank_supported = true;
    dd->opaque_timeline_supported = true;
    setenv("AURORA_FSR4_ANE_MODE", "tile", 1);
    g_rm.timeline_exec_calls = 0U;
    g_rm.head_bda_gpu_count = 0U;
    g_rm.head_bda_ane_count = 0U;
    g_rm.s1_scratch_out_count = 0U;
    g_rm.scratch_pack_ane_count = 0U;
    g_rm.head_meta_update_count = 0U;
    CHECK(pfn_bcb(cmd, &bi) == VK_SUCCESS);
    record_scratch_sentinel_hndl(dev, cmd, FSR4_ANE_MODE_AUTO, 0U, 1728U, 1117U,
                                 stride_1728, res1_i8, 500U,
                                 scratch_buf, 0ULL, slice_1728, 33554432ULL, slice_1728, status_buf);
    pfn_bp(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, orig_pp_pipe);
    pfn_disp(cmd, (864U + 15U) / 16U, (559U + 15U) / 16U, 1U);
    CHECK(pfn_ecb(cmd) == VK_SUCCESS);

    TrackedCommandBuffer *cb = layer_find_cmd_buf(cmd);
    CHECK(cb && cb->reset.has_sentinel);
    CHECK(cb->sentinel_route.route == VK_HYBRID_ROUTE_HYBRID_TILE);
    CHECK(cb->sentinel_route.wsplit == false);
    CHECK(cb->sentinel_route.tile_plan.out_w == 1728U);
    CHECK(cb->sentinel_route.tile_plan.out_h == 1117U);
    CHECK(cb->sentinel_route.tile_plan.split_y == 896U);
    CHECK(cb->sentinel_route.tile_plan.halo_px == 32U);
    CHECK(cb->sentinel_route.tile_plan.ane.in_y == 864U);
    CHECK(cb->sentinel_route.tile_plan.ane.in_h == 253U);
    CHECK(cb->sentinel_route.tile_plan.ane.padded_h == 256U);
    CHECK(cb->sentinel_route.ane_geom.grid_w == 864U);
    CHECK(cb->sentinel_route.ane_geom.grid_h == 128U);
    CHECK(cb->reset.postpass_intercepted == true);
    CHECK(dd->hybrid.use_cmat_bda == true);
    g_rm.watch_s1_scratch_out_pl = dd->hybrid.p_s1_scratch_out_fmt[2].pl;

    CHECK(pfn_sub2(q, 1U, &si2, caller_fence) == VK_SUCCESS);
    CHECK(g_rm.timeline_exec_calls == 1U);
    CHECK(g_rm.head_bda_gpu_count == 1U);
    CHECK(g_rm.head_bda_ane_count == 1U);
    CHECK(g_rm.s1_scratch_out_count == 0U);
    CHECK(g_rm.scratch_pack_ane_count == 0U);
    /* GPU top strip: dst_y_off=0, write_h=448, full_s1_h=559 */
    CHECK(g_rm.head_bda_gpu_pcs[0][5] == 0U);
    CHECK(g_rm.head_bda_gpu_pcs[0][6] == 864U);
    CHECK(g_rm.head_bda_gpu_pcs[0][7] == 448U);
    CHECK(g_rm.head_bda_gpu_pcs[0][8] == 864U);
    CHECK(g_rm.head_bda_gpu_pcs[0][9] == 559U);
    /* ANE bottom strip: src_h=128, src_y_off=16, dst_y_off=448, write_h=111 (448+111=559, y<=1116, 0 OOB) */
    CHECK(g_rm.head_bda_ane_pcs[0][0] == 864U);
    CHECK(g_rm.head_bda_ane_pcs[0][1] == 128U);
    CHECK(g_rm.head_bda_ane_pcs[0][2] == 0U);
    CHECK(g_rm.head_bda_ane_pcs[0][3] == 16U);
    CHECK(g_rm.head_bda_ane_pcs[0][4] == 0U);
    CHECK(g_rm.head_bda_ane_pcs[0][5] == 448U);
    CHECK(g_rm.head_bda_ane_pcs[0][6] == 864U);
    CHECK(g_rm.head_bda_ane_pcs[0][7] == 111U);
    CHECK(g_rm.head_bda_ane_pcs[0][8] == 864U);
    CHECK(g_rm.head_bda_ane_pcs[0][9] == 559U);
    CHECK(g_rm.last_head_meta.s1_stride == 864U);
    CHECK(g_rm.last_head_meta.s1_w_m1 == 863U);
    CHECK(g_rm.last_head_meta.s1_h_m1 == 558U);

    /* 4. 1728x1117 @ 0.80 with postpass_bda=false: scratch_out GPU + scratch_pack ANE exact [448..559) */
    dd->cmat_postpass_enabled = false;
    g_rm.timeline_exec_calls = 0U;
    g_rm.head_bda_gpu_count = 0U;
    g_rm.head_bda_ane_count = 0U;
    g_rm.s1_scratch_out_count = 0U;
    g_rm.scratch_pack_ane_count = 0U;
    CHECK(pfn_bcb(cmd, &bi) == VK_SUCCESS);
    record_scratch_sentinel_hndl(dev, cmd, FSR4_ANE_MODE_AUTO, 0U, 1728U, 1117U,
                                 stride_1728, res1_i8, 501U,
                                 scratch_buf, 0ULL, slice_1728, 33554432ULL, slice_1728, status_buf);
    pfn_bp(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, orig_pp_pipe);
    pfn_disp(cmd, (864U + 15U) / 16U, (559U + 15U) / 16U, 1U);
    CHECK(pfn_ecb(cmd) == VK_SUCCESS);
    CHECK(cb->sentinel_route.route == VK_HYBRID_ROUTE_HYBRID_TILE);
    CHECK(cb->reset.postpass_intercepted == false);
    CHECK(pfn_sub2(q, 1U, &si2, caller_fence) == VK_SUCCESS);
    CHECK(g_rm.timeline_exec_calls == 1U);
    CHECK(g_rm.head_bda_gpu_count == 0U && g_rm.head_bda_ane_count == 0U);
    CHECK(g_rm.s1_scratch_out_count == 1U);
    CHECK(g_rm.scratch_pack_ane_count == 1U);
    CHECK(g_rm.scratch_pack_ane_pcs[0][0] == 864U); /* s1_w */
    CHECK(g_rm.scratch_pack_ane_pcs[0][1] == 559U); /* s1_h */
    CHECK(g_rm.scratch_pack_ane_pcs[0][4] == 16U);  /* src_y_offset */
    CHECK(g_rm.scratch_pack_ane_pcs[0][5] == 448U); /* write_y_begin */
    CHECK(g_rm.scratch_pack_ane_pcs[0][6] == 559U); /* write_y_end */
    dd->cmat_postpass_enabled = true;

    /* 5. 1728x1117 @ 0.70 AUTO: exact 864x184.hwx hit! */
    setenv("AURORA_FSR4_ANE_GPU_FRACTION", "0.70", 1);
    dd->ane.loaded_grid_h = 184U;
    CHECK(pfn_bcb(cmd, &bi) == VK_SUCCESS);
    record_scratch_sentinel_hndl(dev, cmd, FSR4_ANE_MODE_AUTO, 0U, 1728U, 1117U,
                                 stride_1728, res1_i8, 502U,
                                 scratch_buf, 0ULL, slice_1728, 33554432ULL, slice_1728, status_buf);
    CHECK(pfn_ecb(cmd) == VK_SUCCESS);
    CHECK(cb->sentinel_route.route == VK_HYBRID_ROUTE_HYBRID_TILE);
    CHECK(cb->sentinel_route.tile_plan.split_y == 784U);
    CHECK(cb->sentinel_route.tile_plan.ane.in_y == 752U);
    CHECK(cb->sentinel_route.tile_plan.ane.in_h == 365U);
    CHECK(cb->sentinel_route.tile_plan.ane.padded_h == 368U);
    CHECK(cb->sentinel_route.ane_geom.grid_w == 864U);
    CHECK(cb->sentinel_route.ane_geom.grid_h == 184U);

    /* 6. 1728x1116 (OptiScaler even-masked) @ 0.80 AUTO: exact 864x128.hwx hit! */
    setenv("AURORA_FSR4_ANE_GPU_FRACTION", "0.80", 1);
    dd->ane.loaded_grid_h = 128U;
    CHECK(pfn_bcb(cmd, &bi) == VK_SUCCESS);
    record_scratch_sentinel_hndl(dev, cmd, FSR4_ANE_MODE_AUTO, 0U, 1728U, 1116U,
                                 stride_1728, res1_i8, 503U,
                                 scratch_buf, 0ULL, slice_1728, 33554432ULL, slice_1728, status_buf);
    CHECK(pfn_ecb(cmd) == VK_SUCCESS);
    CHECK(cb->sentinel_route.route == VK_HYBRID_ROUTE_HYBRID_TILE);
    CHECK(cb->sentinel_route.tile_plan.split_y == 896U);
    CHECK(cb->sentinel_route.tile_plan.ane.in_y == 864U);
    CHECK(cb->sentinel_route.tile_plan.ane.in_h == 252U);
    CHECK(cb->sentinel_route.tile_plan.ane.padded_h == 256U);
    CHECK(cb->sentinel_route.ane_geom.grid_w == 864U);
    CHECK(cb->sentinel_route.ane_geom.grid_h == 128U);

    /* 7. 1728x972 @ 0.80 AUTO: halo=64 fallback unlocks cached 864x128.hwx */
    CHECK(pfn_bcb(cmd, &bi) == VK_SUCCESS);
    record_scratch_sentinel_hndl(dev, cmd, FSR4_ANE_MODE_AUTO, 0U, 1728U, 972U,
                                 stride_1728, res1_i8, 504U,
                                 scratch_buf, 0ULL, slice_1728, 33554432ULL, slice_1728, status_buf);
    CHECK(pfn_ecb(cmd) == VK_SUCCESS);
    CHECK(cb->sentinel_route.route == VK_HYBRID_ROUTE_HYBRID_TILE);
    CHECK(cb->sentinel_route.tile_plan.split_y == 784U);
    CHECK(cb->sentinel_route.tile_plan.halo_px == 64U);
    CHECK(cb->sentinel_route.tile_plan.ane.in_y == 720U);
    CHECK(cb->sentinel_route.tile_plan.ane.padded_h == 256U);
    CHECK(cb->sentinel_route.ane_geom.grid_w == 864U);
    CHECK(cb->sentinel_route.ane_geom.grid_h == 128U);

    /* 8. Image-mode 1728x1117 @ 0.80 AUTO: exact 864x128 + out_h=1117 clamping */
    dd->ane.loaded_ane_in_c = 28U;
    dd->ane.loaded_ane_out_c = 32U;
    CHECK(pfn_bcb(cmd, &bi) == VK_SUCCESS);
    record_sentinel_with_mode(dev, cmd, FSR4_ANE_MODE_AUTO, 1728U, 1117U, 505U, status_buf);
    CHECK(pfn_ecb(cmd) == VK_SUCCESS);
    CHECK(cb->sentinel_route.route == VK_HYBRID_ROUTE_HYBRID_TILE);
    CHECK(cb->sentinel_route.tile_plan.out_w == 1728U);
    CHECK(cb->sentinel_route.tile_plan.out_h == 1117U);
    CHECK(cb->sentinel_route.ane_geom.grid_w == 864U);
    CHECK(cb->sentinel_route.ane_geom.grid_h == 128U);
    g_rm.tile_pack_pc_count = 0U;
    g_rm.tile_stitch_pc_count = 0U;
    CHECK(pfn_sub2(q, 1U, &si2, caller_fence) == VK_SUCCESS);
    CHECK(g_rm.tile_pack_pc_count == 1U);
    CHECK(g_rm.last_tile_pack_out_w == 1728U && g_rm.last_tile_pack_out_h == 1117U);
    CHECK(g_rm.tile_stitch_pc_count == 1U);
    CHECK(g_rm.last_tile_stitch_out_w == 1728U && g_rm.last_tile_stitch_out_h == 1117U);
    CHECK(g_rm.last_tile_stitch_split_y == 896U);

    /* 9. Odd-height numerical seam & canary zero-OOB verification (s1_w=32, s1_h=35, split_s1=16) */
    {
        const uint32_t s1_w = 32U, s1_h = 35U, split_s1 = 16U, guard_h = 40U;
        const uint32_t ane_halo = 4U, ane_h = 24U; /* covers [12..35) + 1 zero pad row at y=23 */
        PostpassRefWeights w;
        uint32_t rng = 0x1117BEEFU;
        for (uint32_t oc = 0U; oc < 16U; ++oc) {
            w.b_c3[oc] = det_weight(&rng, 0.08F);
            w.b_con[oc] = det_weight(&rng, 0.06F);
            for (uint32_t ic = 0U; ic < 16U; ++ic) {
                for (uint32_t k = 0U; k < 9U; ++k) {
                    w.w_c3[oc][ic][k] = det_weight(&rng, 0.14F);
                }
            }
            for (uint32_t ec = 0U; ec < 32U; ++ec) {
                w.w_con[oc][ec] = det_weight(&rng, 0.14F);
            }
        }
        for (uint32_t ec = 0U; ec < 32U; ++ec) {
            w.b_exp[ec] = det_weight(&rng, 0.08F);
            w.b_head[ec] = det_weight(&rng, 0.10F);
            for (uint32_t ic = 0U; ic < 16U; ++ic) {
                w.w_exp[ec][ic] = det_weight(&rng, 0.16F);
                w.w_head[ec][ic] = det_weight(&rng, 0.25F);
            }
        }
        float *src_full = (float *)calloc((size_t)s1_w * s1_h * 16U, sizeof(float));
        float *src_ane = (float *)calloc((size_t)s1_w * ane_h * 16U, sizeof(float));
        uint32_t *out_full = (uint32_t *)malloc((size_t)s1_w * guard_h * 8U * sizeof(uint32_t));
        uint32_t *out_hyb  = (uint32_t *)malloc((size_t)s1_w * guard_h * 8U * sizeof(uint32_t));
        CHECK(src_full && src_ane && out_full && out_hyb);
        for (size_t i = 0U; i < (size_t)s1_w * s1_h * 16U; ++i) {
            src_full[i] = det_weight(&rng, 1.5F);
        }
        /* Copy rows [split_s1 - ane_halo .. s1_h) into src_ane; poison padded row y=23 with non-zero junk
         * to prove frame-border clamp (gy < full_s1_h) never leaks padded row into s1_y=34! */
        for (uint32_t ay = 0U; ay < ane_h; ++ay) {
            uint32_t fy = (split_s1 - ane_halo) + ay;
            for (uint32_t x = 0U; x < s1_w; ++x) {
                for (uint32_t c = 0U; c < 16U; ++c) {
                    src_ane[((size_t)ay * s1_w + x) * 16U + c] =
                        (fy < s1_h) ? src_full[((size_t)fy * s1_w + x) * 16U + c] : 77.0F;
                }
            }
        }
        memset(out_full, 0xA5, (size_t)s1_w * guard_h * 8U * sizeof(uint32_t));
        memset(out_hyb,  0xA5, (size_t)s1_w * guard_h * 8U * sizeof(uint32_t));
        run_cmat_head_bda_region(src_full, s1_w, s1_h, 0U, 0U, 0U, 0U, s1_w, s1_h,
                                 s1_w, s1_h, &w, true, out_full, NULL);
        run_cmat_head_bda_region(src_full, s1_w, split_s1 + ane_halo, 0U, 0U, 0U, 0U, s1_w, split_s1,
                                 s1_w, s1_h, &w, true, out_hyb, NULL);
        run_cmat_head_bda_region(src_ane, s1_w, ane_h, 0U, ane_halo, 0U, split_s1, s1_w, s1_h - split_s1,
                                 s1_w, s1_h, &w, true, out_hyb, NULL);
        /* Bit-identical across entire odd frame including seam row 15/16 AND final odd row 34 */
        CHECK(memcmp(out_full, out_hyb, (size_t)s1_w * s1_h * 8U * sizeof(uint32_t)) == 0);
        /* Canary rows [35..39] strictly untouched (0 OOB writes!) */
        for (size_t i = (size_t)s1_w * s1_h * 8U; i < (size_t)s1_w * guard_h * 8U; ++i) {
            CHECK(out_hyb[i] == 0xA5A5A5A5U);
        }
        free(src_full);
        free(src_ane);
        free(out_full);
        free(out_hyb);
    }

    pfn_dp(dev, orig_pp_pipe, NULL);
    unsetenv("AURORA_FSR4_ANE_MODE");
    unsetenv("AURORA_FSR4_ANE_GPU_FRACTION");
    unsetenv("AURORA_FSR4_ANE_CACHE_DIR");
    pfn_dd(dev, NULL);
    pfn_di(inst, NULL);
    unlink(wpath);
    unlink(ps_864x128);
    unlink(ps_864x184);
    unlink(img_864x128);
    rmdir(dir);
}

static void write_u16_le_test(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFU);
    p[1] = (uint8_t)((v >> 8) & 0xFFU);
}

static void write_u32_le_test(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFU);
    p[1] = (uint8_t)((v >> 8) & 0xFFU);
    p[2] = (uint8_t)((v >> 16) & 0xFFU);
    p[3] = (uint8_t)((v >> 24) & 0xFFU);
}

static void write_u64_le_test(uint8_t *p, uint64_t v) {
    write_u32_le_test(p, (uint32_t)(v & 0xFFFFFFFFULL));
    write_u32_le_test(p + 4, (uint32_t)(v >> 32));
}

static void write_f32_le_test(uint8_t *p, float v) {
    uint32_t u = 0U;
    memcpy(&u, &v, sizeof(u));
    write_u32_le_test(p, u);
}

/* Build a minimal valid PE32+ DLL image containing a 6-preset switch in .text
 * and a valid 131072-byte FP8 InitializerBuffer in .rdata. */
static bool create_synthetic_fsr4_dll(const char *path) {
    const uint32_t hdr_size   = 0x0400U;
    const uint32_t text_off   = 0x0400U;
    const uint32_t text_rva   = 0x1000U;
    const uint32_t text_size  = 0x0200U;
    const uint32_t rdata_off  = 0x0600U;
    const uint32_t rdata_rva  = 0x2000U;
    const uint32_t blob_size  = 131072U;
    const uint32_t rdata_size = 0x0100U + blob_size;
    const size_t total_size   = (size_t)rdata_off + (size_t)rdata_size;

    uint8_t *buf = (uint8_t *)calloc(1U, total_size);
    if (!buf) {
        return false;
    }

    /* DOS header -> PE header at 0x80 */
    buf[0] = 'M';
    buf[1] = 'Z';
    write_u32_le_test(buf + 0x3C, 0x80U);

    uint8_t *pe = buf + 0x80U;
    pe[0] = 'P'; pe[1] = 'E'; pe[2] = 0; pe[3] = 0;
    write_u16_le_test(pe + 4, 0x8664U); /* AMD64 */
    write_u16_le_test(pe + 6, 2U);      /* 2 sections */
    write_u16_le_test(pe + 20, 0xF0U);  /* Optional header size */

    uint8_t *opt = pe + 24U;
    write_u16_le_test(opt + 0, 0x020BU);                 /* PE32+ */
    write_u64_le_test(opt + 24, 0x180000000ULL);         /* ImageBase */
    write_u32_le_test(opt + 56, 0x30000U);               /* SizeOfImage */
    write_u32_le_test(opt + 60, hdr_size);

    /* Section 0: .text (executable) */
    uint8_t *s0 = opt + 0xF0U;
    memcpy(s0, ".text", 5U);
    write_u32_le_test(s0 + 8, text_size);
    write_u32_le_test(s0 + 12, text_rva);
    write_u32_le_test(s0 + 16, text_size);
    write_u32_le_test(s0 + 20, text_off);
    write_u32_le_test(s0 + 36, 0x60000020U);

    /* Section 1: .rdata (read-only data) */
    uint8_t *s1 = s0 + 40U;
    memcpy(s1, ".rdata", 6U);
    write_u32_le_test(s1 + 8, rdata_size);
    write_u32_le_test(s1 + 12, rdata_rva);
    write_u32_le_test(s1 + 16, rdata_size);
    write_u32_le_test(s1 + 20, rdata_off);
    write_u32_le_test(s1 + 36, 0x40000040U);

    /* .text: 6-preset switch at text_off + 0:
     *   0x00: 83 F8 05              cmp eax, 5
     *   0x03: 8B 84 82 <jt_rva>     mov eax, [rdx + rax*4 + jt_rva]
     *   0x0A: 48 01 D0              add rax, rdx
     *   0x0D: FF E0                 jmp rax
     *   case i at text_off + 0x20 + i*0x10:
     *     48 8D 05 <rel32_to_blob>  lea rax, [rip + rel32]
     *     BA 00 00 02 00            mov edx, 131072
     *     C3                        ret
     */
    uint8_t *code = buf + text_off;
    const uint32_t jt_rva = rdata_rva;
    const uint32_t blob_rva = rdata_rva + 0x0100U;
    code[0] = 0x83U; code[1] = 0xF8U; code[2] = 0x05U;
    code[3] = 0x8BU; code[4] = 0x84U; code[5] = 0x82U;
    write_u32_le_test(code + 6, jt_rva);
    code[10] = 0x48U; code[11] = 0x01U; code[12] = 0xD0U;
    code[13] = 0xFFU; code[14] = 0xE0U;

    for (uint32_t i = 0U; i < 6U; ++i) {
        uint32_t case_off_in_sec = 0x20U + i * 0x10U;
        uint32_t case_rva = text_rva + case_off_in_sec;
        write_u32_le_test(buf + rdata_off + i * 4U, case_rva);
        uint8_t *c = code + case_off_in_sec;
        int32_t rel = (int32_t)((int64_t)blob_rva - (int64_t)(case_rva + 7U));
        c[0] = 0x48U; c[1] = 0x8DU; c[2] = 0x05U;
        write_u32_le_test(c + 3, (uint32_t)rel);
        c[7] = 0xBAU;
        write_u32_le_test(c + 8, blob_size);
        c[12] = 0xC3U;
    }

    /* .rdata blob at rdata_off + 0x0100: valid FP8 InitializerBuffer signature */
    uint8_t *blob = buf + rdata_off + 0x0100U;
    /* Stem FP16 weights [0..1024): finite non-zero values (0x3800 = 0.5f) */
    for (uint32_t i = 0U; i < 512U; ++i) {
        write_u16_le_test(blob + i * 2U, (i % 8U < 7U) ? 0x3800U : 0x0000U);
    }
    /* Stem FP32 bias [1024..1088): 0.25f -> FP16 0x3400 */
    for (uint32_t i = 0U; i < 16U; ++i) {
        write_f32_le_test(blob + 1024U + i * 4U, 0.25f);
    }
    /* Enc1 b0 c3x3 FP32 bias [3456..3520): finite non-zero FP32 (0.125f = 0x3E000000 > 1e6 as int32) */
    for (uint32_t i = 0U; i < 16U; ++i) {
        write_f32_le_test(blob + 3456U + i * 4U, 0.125f);
    }
    /* Fill a few FP8 weight bytes (0x38 = 1.0 in E4M3FN) */
    blob[1152U] = 0x38U;

    FILE *fp = fopen(path, "wb");
    bool ok = fp && (fwrite(buf, 1U, total_size, fp) == total_size);
    if (fp) {
        fclose(fp);
    }
    free(buf);
    return ok;
}

static void test_abi_v32_gate_and_auto_route_order(void) {
    const char *tmp_base = getenv("TMPDIR");
    if (!tmp_base || tmp_base[0] == '\0') tmp_base = "/tmp";
    char dir[256];
    snprintf(dir, sizeof(dir), "%s/fsr4_v32gate_XXXXXX", tmp_base);
    CHECK(mkdtemp(dir) != NULL);

    char wpath[384], ps_1080_tile[384], ps_3456_tile[384], ps_3456_pro[384], ps_1080_pure[384];
    snprintf(wpath, sizeof(wpath), "%s/fsr4_default.fsr4w", dir);
    snprintf(ps_1080_tile, sizeof(ps_1080_tile), "%s/fsr4_default_h16_post_stem_tile_960x124.hwx", dir);
    snprintf(ps_3456_tile, sizeof(ps_3456_tile), "%s/fsr4_default_h16_post_stem_tile_1728x240.hwx", dir);
    snprintf(ps_3456_pro, sizeof(ps_3456_pro), "%s/fsr4_default_h16_post_stem_tile_1728x272.hwx", dir);
    snprintf(ps_1080_pure, sizeof(ps_1080_pure), "%s/fsr4_default_h16_post_stem_960x540.hwx", dir);
    {
        fsr4_hybrid_weights_t syn;
        CHECK(fsr4_hybrid_weights_init_synthetic(256U, &syn));
        CHECK(fsr4_hybrid_save_weights_cache(&syn, wpath));
        fsr4_hybrid_weights_free(&syn);
    }
    create_dummy_file(ps_1080_tile);
    create_dummy_file(ps_3456_tile);
    create_dummy_file(ps_3456_pro);
    create_dummy_file(ps_1080_pure);

    setenv("AURORA_FSR4_ANE_CACHE_DIR", dir, 1);
    unsetenv("AURORA_FSR4_ANE_MODE");
    unsetenv("AURORA_FSR4_ANE_GPU_FRACTION");
    unsetenv("AURORA_FSR4_ANE_WSPLIT");

    VkInstance inst = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue q = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    DeviceData *dd = setup_rich_mock_device(true, 6U, &inst, &dev, &q, &pool);
    CHECK(dd != NULL);
    dd->ane_info.chip_family = DRM_ANE_CHIP_H16;
    dd->gpu_fp16_supported = true;
    dd->gpu_cmat_f16_8x8 = true;
    dd->bda_supported = true;
    dd->shader_int64_supported = true;
    dd->interop_ready = true;
    dd->ane.program_loaded = true;
    dd->ane.loaded_mode = FSR4_ANE_MODE_HYBRID_TILE;
    dd->ane.loaded_grid_w = 1728U;
    dd->ane.loaded_grid_h = 240U;
    dd->ane.loaded_ane_in_c = 16U;
    dd->ane.loaded_ane_out_c = 16U;
    dd->ane.loaded_model_hash = 0ULL;

    PFN_vkAllocateCommandBuffers pfn_acb = (PFN_vkAllocateCommandBuffers)vkGetDeviceProcAddr(dev, "vkAllocateCommandBuffers");
    PFN_vkBeginCommandBuffer pfn_bcb = (PFN_vkBeginCommandBuffer)vkGetDeviceProcAddr(dev, "vkBeginCommandBuffer");
    PFN_vkEndCommandBuffer pfn_ecb = (PFN_vkEndCommandBuffer)vkGetDeviceProcAddr(dev, "vkEndCommandBuffer");
    PFN_vkDestroyDevice pfn_dd = (PFN_vkDestroyDevice)vkGetDeviceProcAddr(dev, "vkDestroyDevice");
    PFN_vkDestroyInstance pfn_di = (PFN_vkDestroyInstance)vkGetInstanceProcAddr(inst, "vkDestroyInstance");

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1U,
    };
    CHECK(pfn_acb(dev, &cbai, &cmd) == VK_SUCCESS);
    VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    VkBuffer scratch_buf = (VkBuffer)(uintptr_t)0xC001ULL;
    VkBuffer status_buf = (VkBuffer)(uintptr_t)0xC002ULL;
    const uint32_t stride_4k = 30752U;
    const uint32_t res1_fp8 = fsr4_ane_pack_scratch_reserved1(1U, 1U, FSR4_ANE_SCRATCH_FMT_FP8_E4M3FN);
    const VkDeviceSize slice_bytes = (VkDeviceSize)stride_4k * 1120ULL;

    /* 1. ABI v3.2 (timeline_multibank_supported=false) at 3456x2234 AUTO -> MUST NOT pick HYBRID_TILE (picks GPU_FP16) */
    dd->gpu_cores = 32U;
    dd->ane_info.timeline_multibank_supported = false;
    dd->opaque_timeline_supported = false;
    CHECK(pfn_bcb(cmd, &bi) == VK_SUCCESS);
    record_scratch_sentinel_hndl(dev, cmd, FSR4_ANE_MODE_AUTO, 0U, 3456U, 2234U,
                                 stride_4k, res1_fp8, 1U,
                                 scratch_buf, 0ULL, slice_bytes, 66547328ULL, slice_bytes, status_buf);
    CHECK(pfn_ecb(cmd) == VK_SUCCESS);
    TrackedCommandBuffer *cb = layer_find_cmd_buf(cmd);
    CHECK(cb && cb->reset.has_sentinel && cb->sentinel_route.route == VK_HYBRID_ROUTE_GPU_FP16);

    /* 2. ABI v3.2 explicit HYBRID_TILE -> safely falls back to GPU_FP16 instead of hanging */
    setenv("AURORA_FSR4_ANE_MODE", "tile", 1);
    CHECK(pfn_bcb(cmd, &bi) == VK_SUCCESS);
    record_scratch_sentinel_hndl(dev, cmd, FSR4_ANE_MODE_AUTO, 0U, 3456U, 2234U,
                                 stride_4k, res1_fp8, 2U,
                                 scratch_buf, 0ULL, slice_bytes, 66547328ULL, slice_bytes, status_buf);
    CHECK(pfn_ecb(cmd) == VK_SUCCESS);
    CHECK(cb->reset.has_sentinel && cb->sentinel_route.route == VK_HYBRID_ROUTE_GPU_FP16);
    unsetenv("AURORA_FSR4_ANE_MODE");

    /* 3. ABI v3.3 at 1920x1080 AUTO with cmat-8x8 -> picks faster GPU_FP16 (not HYBRID_TILE, not PURE_ANE) */
    dd->ane_info.timeline_multibank_supported = true;
    dd->opaque_timeline_supported = true;
    CHECK(pfn_bcb(cmd, &bi) == VK_SUCCESS);
    record_scratch_sentinel_hndl(dev, cmd, FSR4_ANE_MODE_AUTO, 0U, 1920U, 1080U,
                                 stride_4k, res1_fp8, 3U,
                                 scratch_buf, 0ULL, slice_bytes, 66547328ULL, slice_bytes, status_buf);
    CHECK(pfn_ecb(cmd) == VK_SUCCESS);
    CHECK(cb->reset.has_sentinel && cb->sentinel_route.route == VK_HYBRID_ROUTE_GPU_FP16);

    /* 4. ABI v3.3 at 3456x2234 AUTO on 32c Max -> picks HYBRID_TILE @ 0.80 */
    CHECK(pfn_bcb(cmd, &bi) == VK_SUCCESS);
    record_scratch_sentinel_hndl(dev, cmd, FSR4_ANE_MODE_AUTO, 0U, 3456U, 2234U,
                                 stride_4k, res1_fp8, 4U,
                                 scratch_buf, 0ULL, slice_bytes, 66547328ULL, slice_bytes, status_buf);
    CHECK(pfn_ecb(cmd) == VK_SUCCESS);
    CHECK(cb->reset.has_sentinel && cb->sentinel_route.route == VK_HYBRID_ROUTE_HYBRID_TILE);
    CHECK(cb->sentinel_route.tile_plan.split_y == 1792U);

    /* 5. ABI v3.3 at 3456x2234 AUTO on 16c Pro -> core-scales HYBRID_TILE to 0.77 */
    dd->gpu_cores = 16U;
    dd->ane.loaded_grid_h = 272U;
    CHECK(pfn_bcb(cmd, &bi) == VK_SUCCESS);
    record_scratch_sentinel_hndl(dev, cmd, FSR4_ANE_MODE_AUTO, 0U, 3456U, 2234U,
                                 stride_4k, res1_fp8, 5U,
                                 scratch_buf, 0ULL, slice_bytes, 66547328ULL, slice_bytes, status_buf);
    CHECK(pfn_ecb(cmd) == VK_SUCCESS);
    CHECK(cb->reset.has_sentinel && cb->sentinel_route.route == VK_HYBRID_ROUTE_HYBRID_TILE);
    CHECK(cb->sentinel_route.tile_plan.split_y == 1728U);

    unsetenv("AURORA_FSR4_ANE_CACHE_DIR");
    pfn_dd(dev, NULL);
    pfn_di(inst, NULL);
    unlink(wpath);
    unlink(ps_1080_tile);
    unlink(ps_3456_tile);
    unlink(ps_3456_pro);
    unlink(ps_1080_pure);
    rmdir(dir);
}

static void test_dll_auto_extract_fsr4w(void) {
    const char *tmp_base = getenv("TMPDIR");
    if (!tmp_base || tmp_base[0] == '\0') tmp_base = "/tmp";
    char dir[256];
    snprintf(dir, sizeof(dir), "%s/fsr4_dllextract_XXXXXX", tmp_base);
    CHECK(mkdtemp(dir) != NULL);

    char dll_path[384], resolved[512];
    snprintf(dll_path, sizeof(dll_path), "%s/amdxcffx64.dll", dir);
    CHECK(create_synthetic_fsr4_dll(dll_path));

    fsr4_dll_extract_reset_cache();
    setenv("AURORA_FSR4_DLL", dll_path, 1);
    unsetenv("AURORA_FSR4_ANE_WEIGHTS");

    /* Resolve into an EMPTY cache dir -> must auto-extract fsr4_default_p1.fsr4w! */
    bool used_fb = false;
    int err = vk_hybrid_resolve_weights_path_preset(
        dir, 0ULL, true, 1U, &used_fb, resolved, sizeof(resolved));
    CHECK(err == 0);
    CHECK(used_fb == false);
    CHECK(strstr(resolved, "fsr4_default_p1.fsr4w") != NULL);

    /* Validate extracted .fsr4w loads cleanly with exact 39 layers & FNV-1a checksum */
    fsr4_hybrid_weights_t w;
    CHECK(fsr4_hybrid_load_weights_dir(resolved, &w));
    CHECK(w.blob != NULL && w.blob_bytes >= 125040U * 2U && w.from_real_weights);
    uint16_t stem_w0 = 0U, stem_b0 = 0U;
    memcpy(&stem_w0, w.blob + w.layers[0].w_off, sizeof(stem_w0));
    memcpy(&stem_b0, w.blob + w.layers[0].b_off, sizeof(stem_b0));
    CHECK(stem_w0 == 0x3800U); /* 0.5f FP16 stem weight round-trip */
    CHECK(stem_b0 == 0x3400U); /* 0.25f FP16 stem bias round-trip */
    fsr4_hybrid_weights_free(&w);

    /* Negative-cache check when AURORA_FSR4_DLL points at nonexistent file */
    fsr4_dll_extract_reset_cache();
    setenv("AURORA_FSR4_DLL", "/nonexistent/amdxcffx64.dll", 1);
    unlink(resolved);
    err = vk_hybrid_resolve_weights_path_preset(
        dir, 0ULL, true, 5U, &used_fb, resolved, sizeof(resolved));
    CHECK(err == -ENOENT);

    unsetenv("AURORA_FSR4_DLL");
    fsr4_dll_extract_reset_cache();
    unlink(dll_path);
    rmdir(dir);
}

static VKAPI_ATTR VkResult VKAPI_CALL mt_noop_ResetCommandPool(
    VkDevice d, VkCommandPool p, VkCommandPoolResetFlags f)
{
    (void)d; (void)p; (void)f;
    return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL mt_noop_BeginCommandBuffer(
    VkCommandBuffer c, const VkCommandBufferBeginInfo *bi)
{
    (void)c; (void)bi;
    return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL mt_noop_EndCommandBuffer(VkCommandBuffer c)
{
    (void)c;
    return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL mt_noop_CmdBindPipeline(
    VkCommandBuffer c, VkPipelineBindPoint bp, VkPipeline p)
{
    (void)c; (void)bp; (void)p;
}

static VKAPI_ATTR void VKAPI_CALL mt_noop_CmdBindDescriptorSets(
    VkCommandBuffer c, VkPipelineBindPoint bp, VkPipelineLayout pl,
    uint32_t fs, uint32_t cnt, const VkDescriptorSet *ds,
    uint32_t dcnt, const uint32_t *doff)
{
    (void)c; (void)bp; (void)pl; (void)fs; (void)cnt; (void)ds; (void)dcnt; (void)doff;
}

static VKAPI_ATTR void VKAPI_CALL mt_noop_CmdPushConstants(
    VkCommandBuffer c, VkPipelineLayout pl, VkShaderStageFlags sf,
    uint32_t off, uint32_t sz, const void *vals)
{
    (void)c; (void)pl; (void)sf; (void)off; (void)sz; (void)vals;
}

typedef struct MtPoolWorkerArg {
    VkDevice dev;
    VkCommandPool pool;
    VkCommandBuffer cmds[4];
    PFN_vkResetCommandPool pfn_rcp;
    PFN_vkBeginCommandBuffer pfn_bcb;
    PFN_vkCmdBindPipeline pfn_bp;
    PFN_vkCmdBindDescriptorSets pfn_bds;
    PFN_vkCmdPushConstants pfn_pc;
    PFN_vkEndCommandBuffer pfn_ecb;
    uint32_t iters;
    bool ok;
} MtPoolWorkerArg;

static void *mt_pool_worker(void *raw) {
    MtPoolWorkerArg *a = (MtPoolWorkerArg *)raw;
    a->ok = true;
    VkCommandBufferBeginInfo bi;
    memset(&bi, 0, sizeof(bi));
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    VkDescriptorSet ds = (VkDescriptorSet)(uintptr_t)0x9001ULL;
    uint32_t pc_val[4] = { 1U, 2U, 3U, 4U };

    for (uint32_t it = 0U; it < a->iters; ++it) {
        if (a->pfn_rcp(a->dev, a->pool, 0U) != VK_SUCCESS) {
            a->ok = false;
            break;
        }
        for (uint32_t ci = 0U; ci < 4U; ++ci) {
            VkCommandBuffer cmd = a->cmds[ci];
            if (a->pfn_bcb(cmd, &bi) != VK_SUCCESS) {
                a->ok = false;
                break;
            }
            a->pfn_bp(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, (VkPipeline)(uintptr_t)(0x7000ULL + ci));
            a->pfn_bds(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, (VkPipelineLayout)(uintptr_t)0x8000ULL,
                       0U, 1U, &ds, 0U, NULL);
            pc_val[0] = it;
            a->pfn_pc(cmd, (VkPipelineLayout)(uintptr_t)0x8000ULL, VK_SHADER_STAGE_COMPUTE_BIT,
                      0U, sizeof(pc_val), pc_val);
            a->pfn_pc(cmd, (VkPipelineLayout)(uintptr_t)0x8000ULL, VK_SHADER_STAGE_COMPUTE_BIT,
                      0U, sizeof(pc_val), pc_val);
            TrackedCommandBuffer *tcb = layer_find_cmd_buf(cmd);
            if (!tcb || tcb->cmd != cmd ||
                tcb->reset.bound_pipelines[1] != (VkPipeline)(uintptr_t)(0x7000ULL + ci) ||
                (tcb->reset.bound_sets_mask & 1U) == 0U ||
                tcb->reset.push_const_entry_count != 1U) {
                a->ok = false;
                break;
            }
            if (a->pfn_ecb(cmd) != VK_SUCCESS) {
                a->ok = false;
                break;
            }
        }
        if (!a->ok) {
            break;
        }
    }
    return NULL;
}

static void test_mt_cmd_pool_reset_and_tls_invalidation(void) {
    VkInstance inst = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue q = VK_NULL_HANDLE;
    VkCommandPool pool_a = VK_NULL_HANDLE;
    DeviceData *dd = setup_rich_mock_device(true, 2U, &inst, &dev, &q, &pool_a);

    PFN_vkCreateCommandPool pfn_ccp = (PFN_vkCreateCommandPool)vkGetDeviceProcAddr(dev, "vkCreateCommandPool");
    PFN_vkDestroyCommandPool pfn_dcp = (PFN_vkDestroyCommandPool)vkGetDeviceProcAddr(dev, "vkDestroyCommandPool");
    PFN_vkResetCommandPool pfn_rcp = (PFN_vkResetCommandPool)vkGetDeviceProcAddr(dev, "vkResetCommandPool");
    PFN_vkAllocateCommandBuffers pfn_acb = (PFN_vkAllocateCommandBuffers)vkGetDeviceProcAddr(dev, "vkAllocateCommandBuffers");
    PFN_vkFreeCommandBuffers pfn_fcb = (PFN_vkFreeCommandBuffers)vkGetDeviceProcAddr(dev, "vkFreeCommandBuffers");
    PFN_vkBeginCommandBuffer pfn_bcb = (PFN_vkBeginCommandBuffer)vkGetDeviceProcAddr(dev, "vkBeginCommandBuffer");
    PFN_vkEndCommandBuffer pfn_ecb = (PFN_vkEndCommandBuffer)vkGetDeviceProcAddr(dev, "vkEndCommandBuffer");
    PFN_vkCmdBindPipeline pfn_bp = (PFN_vkCmdBindPipeline)vkGetDeviceProcAddr(dev, "vkCmdBindPipeline");
    PFN_vkCmdBindDescriptorSets pfn_bds = (PFN_vkCmdBindDescriptorSets)vkGetDeviceProcAddr(dev, "vkCmdBindDescriptorSets");
    PFN_vkCmdPushConstants pfn_pc = (PFN_vkCmdPushConstants)vkGetDeviceProcAddr(dev, "vkCmdPushConstants");

    /* rm_gdpa does not wire ResetCommandPool by default; install a thread-safe stub */
    PFN_vkResetCommandPool orig_rcp = dd->vt.ResetCommandPool;
    dd->vt.ResetCommandPool = mt_noop_ResetCommandPool;

    VkCommandPoolCreateInfo cpci = { .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
    VkCommandPool pool_b = VK_NULL_HANDLE;
    CHECK(pfn_ccp(dev, &cpci, NULL, &pool_b) == VK_SUCCESS);

    VkCommandBuffer cmd_a[2] = { VK_NULL_HANDLE, VK_NULL_HANDLE };
    VkCommandBuffer cmd_b = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = pool_a,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 2U,
    };
    CHECK(pfn_acb(dev, &cbai, cmd_a) == VK_SUCCESS);
    cbai.commandPool = pool_b;
    cbai.commandBufferCount = 1U;
    CHECK(pfn_acb(dev, &cbai, &cmd_b) == VK_SUCCESS);

    /* 1. Per-pool O(1) reset clears only pool_a and preserves pool_b state */
    VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    VkDescriptorSet ds = (VkDescriptorSet)(uintptr_t)0x5555ULL;
    uint32_t pc_vals[4] = { 10U, 20U, 30U, 40U };
    CHECK(pfn_bcb(cmd_a[0], &bi) == VK_SUCCESS);
    pfn_bp(cmd_a[0], VK_PIPELINE_BIND_POINT_COMPUTE, (VkPipeline)(uintptr_t)0xA100ULL);
    pfn_bds(cmd_a[0], VK_PIPELINE_BIND_POINT_COMPUTE, (VkPipelineLayout)(uintptr_t)0xA200ULL, 0U, 1U, &ds, 0U, NULL);
    pfn_pc(cmd_a[0], (VkPipelineLayout)(uintptr_t)0xA200ULL, VK_SHADER_STAGE_COMPUTE_BIT, 0U, sizeof(pc_vals), pc_vals);

    CHECK(pfn_bcb(cmd_b, &bi) == VK_SUCCESS);
    pfn_bp(cmd_b, VK_PIPELINE_BIND_POINT_COMPUTE, (VkPipeline)(uintptr_t)0xB100ULL);
    pfn_bds(cmd_b, VK_PIPELINE_BIND_POINT_COMPUTE, (VkPipelineLayout)(uintptr_t)0xB200ULL, 1U, 1U, &ds, 0U, NULL);
    pfn_pc(cmd_b, (VkPipelineLayout)(uintptr_t)0xB200ULL, VK_SHADER_STAGE_COMPUTE_BIT, 0U, sizeof(pc_vals), pc_vals);

    CHECK(pfn_rcp(dev, pool_a, 0U) == VK_SUCCESS);
    TrackedCommandBuffer *tcb_a0 = layer_find_cmd_buf(cmd_a[0]);
    TrackedCommandBuffer *tcb_b = layer_find_cmd_buf(cmd_b);
    CHECK(tcb_a0 != NULL && tcb_a0->reset.bound_pipelines[1] == VK_NULL_HANDLE &&
          tcb_a0->reset.bound_sets_mask == 0U && tcb_a0->reset.push_const_entry_count == 0U);
    CHECK(tcb_b != NULL && tcb_b->reset.bound_pipelines[1] == (VkPipeline)(uintptr_t)0xB100ULL &&
          (tcb_b->reset.bound_sets_mask & (1U << 1U)) != 0U && tcb_b->reset.push_const_entry_count == 1U);

    /* 2. TLS cache invalidation on vkFreeCommandBuffers and vkDestroyCommandPool */
    pfn_fcb(dev, pool_a, 1U, &cmd_a[0]);
    CHECK(layer_find_cmd_buf(cmd_a[0]) == NULL);
    CHECK(layer_find_cmd_buf(cmd_a[1]) != NULL);
    pfn_dcp(dev, pool_b, NULL);
    CHECK(layer_find_cmd_buf(cmd_b) == NULL);

    /* 3. Concurrent multi-threaded pool resets + cmd recording (4 pools x 4 cmdbufs) */
    VkCommandPool mt_pools[4] = { VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE };
    MtPoolWorkerArg args[4];
    memset(args, 0, sizeof(args));
    for (uint32_t wi = 0U; wi < 4U; ++wi) {
        CHECK(pfn_ccp(dev, &cpci, NULL, &mt_pools[wi]) == VK_SUCCESS);
        cbai.commandPool = mt_pools[wi];
        cbai.commandBufferCount = 4U;
        CHECK(pfn_acb(dev, &cbai, args[wi].cmds) == VK_SUCCESS);
        args[wi].dev = dev;
        args[wi].pool = mt_pools[wi];
        args[wi].pfn_rcp = pfn_rcp;
        args[wi].pfn_bcb = pfn_bcb;
        args[wi].pfn_bp = pfn_bp;
        args[wi].pfn_bds = pfn_bds;
        args[wi].pfn_pc = pfn_pc;
        args[wi].pfn_ecb = pfn_ecb;
        args[wi].iters = 200U;
    }

    /* Swap remaining downstream mock callbacks to thread-safe no-ops during concurrent phase */
    PFN_vkBeginCommandBuffer orig_bcb = dd->vt.BeginCommandBuffer;
    PFN_vkEndCommandBuffer orig_ecb = dd->vt.EndCommandBuffer;
    PFN_vkCmdBindPipeline orig_bp = dd->vt.CmdBindPipeline;
    PFN_vkCmdBindDescriptorSets orig_bds = dd->vt.CmdBindDescriptorSets;
    PFN_vkCmdPushConstants orig_pc = dd->vt.CmdPushConstants;
    dd->vt.BeginCommandBuffer = mt_noop_BeginCommandBuffer;
    dd->vt.EndCommandBuffer = mt_noop_EndCommandBuffer;
    dd->vt.CmdBindPipeline = mt_noop_CmdBindPipeline;
    dd->vt.CmdBindDescriptorSets = mt_noop_CmdBindDescriptorSets;
    dd->vt.CmdPushConstants = mt_noop_CmdPushConstants;

    pthread_t th[4];
    for (uint32_t wi = 0U; wi < 4U; ++wi) {
        CHECK(pthread_create(&th[wi], NULL, mt_pool_worker, &args[wi]) == 0);
    }
    for (uint32_t wi = 0U; wi < 4U; ++wi) {
        CHECK(pthread_join(th[wi], NULL) == 0);
        CHECK(args[wi].ok);
    }

    dd->vt.ResetCommandPool = orig_rcp;
    dd->vt.BeginCommandBuffer = orig_bcb;
    dd->vt.EndCommandBuffer = orig_ecb;
    dd->vt.CmdBindPipeline = orig_bp;
    dd->vt.CmdBindDescriptorSets = orig_bds;
    dd->vt.CmdPushConstants = orig_pc;

    for (uint32_t wi = 0U; wi < 4U; ++wi) {
        pfn_dcp(dev, mt_pools[wi], NULL);
    }
    pfn_dcp(dev, pool_a, NULL);
    PFN_vkDestroyDevice pfn_dd = (PFN_vkDestroyDevice)vkGetDeviceProcAddr(dev, "vkDestroyDevice");
    PFN_vkDestroyInstance pfn_di = (PFN_vkDestroyInstance)vkGetInstanceProcAddr(inst, "vkDestroyInstance");
    pfn_dd(dev, NULL);
    pfn_di(inst, NULL);
}

static _Atomic uintptr_t g_mt_img_seq = 0x900000ULL;
static _Atomic uintptr_t g_mt_view_seq = 0xA00000ULL;
static _Atomic uint32_t  g_mt_view_creates = 0U;
static _Atomic uint32_t  g_mt_view_destroys = 0U;

static VKAPI_ATTR VkResult VKAPI_CALL mt_atomic_CreateImage(
    VkDevice d, const VkImageCreateInfo *ci, const VkAllocationCallbacks *a, VkImage *img)
{
    (void)d; (void)ci; (void)a;
    *img = (VkImage)atomic_fetch_add_explicit(&g_mt_img_seq, 1U, memory_order_relaxed);
    return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL mt_atomic_DestroyImage(
    VkDevice d, VkImage img, const VkAllocationCallbacks *a)
{
    (void)d; (void)img; (void)a;
}

static VKAPI_ATTR VkResult VKAPI_CALL mt_atomic_CreateImageView(
    VkDevice d, const VkImageViewCreateInfo *ci, const VkAllocationCallbacks *a, VkImageView *iv)
{
    (void)d; (void)ci; (void)a;
    atomic_fetch_add_explicit(&g_mt_view_creates, 1U, memory_order_relaxed);
    *iv = (VkImageView)atomic_fetch_add_explicit(&g_mt_view_seq, 1U, memory_order_relaxed);
    return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL mt_atomic_DestroyImageView(
    VkDevice d, VkImageView iv, const VkAllocationCallbacks *a)
{
    (void)d; (void)iv; (void)a;
    atomic_fetch_add_explicit(&g_mt_view_destroys, 1U, memory_order_relaxed);
}

static void test_hashed_cmd_pools_and_state_dirty_reset(void) {
    /* 1. Verify hot 64-byte header + contiguous TrackedCmdResetState layout invariants */
    CHECK(offsetof(TrackedCommandBuffer, cmd) == 0U);
    CHECK(offsetof(TrackedCommandBuffer, next) < 64U);
    CHECK(offsetof(TrackedCommandBuffer, dev) < 64U);
    CHECK(offsetof(TrackedCommandBuffer, active_downstream_cmd) < 64U);
    CHECK(offsetof(TrackedCommandBuffer, pool_node) < 64U);
    CHECK(offsetof(TrackedCommandBuffer, pool_prev) < 64U);
    CHECK(offsetof(TrackedCommandBuffer, pool_next) < 64U);
    CHECK(offsetof(TrackedCommandBuffer, state_dirty) < 64U);
    CHECK(offsetof(TrackedCommandBuffer, has_push_desc_sets) < 64U);
    CHECK(offsetof(TrackedCommandBuffer, reset) == 64U);
    CHECK(sizeof(TrackedCmdResetState) <= 256U);

    VkInstance inst = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue q = VK_NULL_HANDLE;
    VkCommandPool pool0 = VK_NULL_HANDLE;
    DeviceData *dd = setup_rich_mock_device(true, 2U, &inst, &dev, &q, &pool0);

    PFN_vkCreateCommandPool pfn_ccp = (PFN_vkCreateCommandPool)vkGetDeviceProcAddr(dev, "vkCreateCommandPool");
    PFN_vkDestroyCommandPool pfn_dcp = (PFN_vkDestroyCommandPool)vkGetDeviceProcAddr(dev, "vkDestroyCommandPool");
    PFN_vkResetCommandPool pfn_rcp = (PFN_vkResetCommandPool)vkGetDeviceProcAddr(dev, "vkResetCommandPool");
    PFN_vkAllocateCommandBuffers pfn_acb = (PFN_vkAllocateCommandBuffers)vkGetDeviceProcAddr(dev, "vkAllocateCommandBuffers");
    PFN_vkBeginCommandBuffer pfn_bcb = (PFN_vkBeginCommandBuffer)vkGetDeviceProcAddr(dev, "vkBeginCommandBuffer");
    PFN_vkCmdBindPipeline pfn_bp = (PFN_vkCmdBindPipeline)vkGetDeviceProcAddr(dev, "vkCmdBindPipeline");
    PFN_vkCmdSetViewport pfn_vp = (PFN_vkCmdSetViewport)vkGetDeviceProcAddr(dev, "vkCmdSetViewport");
    PFN_vkCmdSetScissor pfn_sc = (PFN_vkCmdSetScissor)vkGetDeviceProcAddr(dev, "vkCmdSetScissor");
    PFN_vkCmdSetDepthBias pfn_db = (PFN_vkCmdSetDepthBias)vkGetDeviceProcAddr(dev, "vkCmdSetDepthBias");
    PFN_vkCmdBindVertexBuffers pfn_vb = (PFN_vkCmdBindVertexBuffers)vkGetDeviceProcAddr(dev, "vkCmdBindVertexBuffers");
    PFN_vkCmdBindIndexBuffer pfn_ib = (PFN_vkCmdBindIndexBuffer)vkGetDeviceProcAddr(dev, "vkCmdBindIndexBuffer");
    PFN_vkCmdPushConstants pfn_pc = (PFN_vkCmdPushConstants)vkGetDeviceProcAddr(dev, "vkCmdPushConstants");
    PFN_vkCmdDraw pfn_draw = (PFN_vkCmdDraw)vkGetDeviceProcAddr(dev, "vkCmdDraw");
    PFN_vkDestroyDevice pfn_dd = (PFN_vkDestroyDevice)vkGetDeviceProcAddr(dev, "vkDestroyDevice");
    PFN_vkDestroyInstance pfn_di = (PFN_vkDestroyInstance)vkGetInstanceProcAddr(inst, "vkDestroyInstance");

    PFN_vkResetCommandPool orig_rcp = dd->vt.ResetCommandPool;
    dd->vt.ResetCommandPool = mt_noop_ResetCommandPool;

    /* 2. Create 320 command pools (> CMD_POOL_HASH_BUCKETS=256) to exercise bucket collisions */
    enum { NUM_POOLS = 320 };
    VkCommandPool pools[NUM_POOLS];
    for (uint32_t i = 0U; i < NUM_POOLS; ++i) {
        VkCommandPoolCreateInfo cpci = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            .queueFamilyIndex = (i & 3U),
        };
        CHECK(pfn_ccp(dev, &cpci, NULL, &pools[i]) == VK_SUCCESS);
    }
    pthread_mutex_lock(&dd->cmd_pool_lock);
    for (uint32_t i = 0U; i < NUM_POOLS; ++i) {
        CHECK(layer_find_cmd_pool_qf_locked(dd, pools[i]) == (i & 3U));
    }
    pthread_mutex_unlock(&dd->cmd_pool_lock);

    /* Allocate 2 CBs on pools[0] and 1 CB on pools[256] (likely colliding or distinct pool) */
    VkCommandBuffer cmds_a[2] = { VK_NULL_HANDLE, VK_NULL_HANDLE };
    VkCommandBuffer cmd_b = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = pools[0],
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 2U,
    };
    CHECK(pfn_acb(dev, &cbai, cmds_a) == VK_SUCCESS);
    cbai.commandPool = pools[256];
    cbai.commandBufferCount = 1U;
    CHECK(pfn_acb(dev, &cbai, &cmd_b) == VK_SUCCESS);

    TrackedCommandBuffer *tcb_a0 = layer_find_cmd_buf(cmds_a[0]);
    TrackedCommandBuffer *tcb_a1 = layer_find_cmd_buf(cmds_a[1]);
    TrackedCommandBuffer *tcb_b = layer_find_cmd_buf(cmd_b);
    CHECK(tcb_a0 && tcb_a1 && tcb_b);

    /* 3. Freshly allocated CBs start clean (state_dirty == false); pool reset is a no-op */
    CHECK(!tcb_a0->state_dirty && !tcb_a1->state_dirty && !tcb_b->state_dirty);
    CHECK(pfn_rcp(dev, pools[0], 0U) == VK_SUCCESS);
    CHECK(!tcb_a0->state_dirty && !tcb_a1->state_dirty);

    /* 4. Record rich state on cmds_a[0] and cmd_b, leaving cmds_a[1] untouched */
    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    VkViewport vp = { 0.0f, 0.0f, 1920.0f, 1080.0f, 0.0f, 1.0f };
    VkRect2D sc = { { 0, 0 }, { 1920U, 1080U } };
    VkBuffer vb = (VkBuffer)(uintptr_t)0x3301ULL;
    VkDeviceSize vb_off = 0U;
    uint32_t pc_vals[4] = { 11U, 22U, 33U, 44U };

    CHECK(pfn_bcb(cmds_a[0], &bi) == VK_SUCCESS);
    CHECK(tcb_a0->state_dirty == true);
    pfn_bp(cmds_a[0], VK_PIPELINE_BIND_POINT_GRAPHICS, (VkPipeline)(uintptr_t)0x4401ULL);
    pfn_bp(cmds_a[0], VK_PIPELINE_BIND_POINT_COMPUTE, (VkPipeline)(uintptr_t)0x4402ULL);
    pfn_vp(cmds_a[0], 0U, 1U, &vp);
    pfn_sc(cmds_a[0], 0U, 1U, &sc);
    pfn_db(cmds_a[0], 1.0f, 0.0f, 2.0f);
    pfn_vb(cmds_a[0], 0U, 1U, &vb, &vb_off);
    pfn_ib(cmds_a[0], (VkBuffer)(uintptr_t)0x3302ULL, 0U, VK_INDEX_TYPE_UINT32);
    pfn_pc(cmds_a[0], (VkPipelineLayout)(uintptr_t)0x4403ULL, VK_SHADER_STAGE_COMPUTE_BIT,
           0U, sizeof(pc_vals), pc_vals);
    pfn_draw(cmds_a[0], 3U, 1U, 0U, 0U);
    CHECK(!tcb_a1->state_dirty);

    CHECK(pfn_bcb(cmd_b, &bi) == VK_SUCCESS);
    pfn_bp(cmd_b, VK_PIPELINE_BIND_POINT_COMPUTE, (VkPipeline)(uintptr_t)0x5501ULL);
    pfn_pc(cmd_b, (VkPipelineLayout)(uintptr_t)0x5502ULL, VK_SHADER_STAGE_COMPUTE_BIT,
           0U, sizeof(pc_vals), pc_vals);
    CHECK(tcb_b->state_dirty == true);

    /* 5. Reset pools[0]: clears ALL reset fields of cmds_a[0], preserves cmd_b on pools[256] */
    CHECK(pfn_rcp(dev, pools[0], 0U) == VK_SUCCESS);
    TrackedCmdResetState zero_reset;
    memset(&zero_reset, 0, sizeof(zero_reset));
    CHECK(tcb_a0->state_dirty == false);
    CHECK(tcb_a0->active_downstream_cmd == cmds_a[0]);
    CHECK(memcmp(&tcb_a0->reset, &zero_reset, sizeof(zero_reset)) == 0);
    CHECK(tcb_a0->push_const_shadow[0] == 0U);
    /* pool[256] untouched */
    CHECK(tcb_b->state_dirty == true);
    CHECK(tcb_b->reset.bound_pipelines[1] == (VkPipeline)(uintptr_t)0x5501ULL);
    CHECK(tcb_b->reset.push_const_entry_count == 1U);

    /* 6. Double-reset of pools[0] hits !state_dirty fast path and leaves everything clean */
    CHECK(pfn_rcp(dev, pools[0], 0U) == VK_SUCCESS);
    CHECK(tcb_a0->state_dirty == false);
    CHECK(memcmp(&tcb_a0->reset, &zero_reset, sizeof(zero_reset)) == 0);
    CHECK(tcb_b->reset.bound_pipelines[1] == (VkPipeline)(uintptr_t)0x5501ULL);

    /* Cleanup */
    dd->vt.ResetCommandPool = orig_rcp;
    for (uint32_t i = 0U; i < NUM_POOLS; ++i) {
        pfn_dcp(dev, pools[i], NULL);
    }
    CHECK(layer_find_cmd_buf(cmds_a[0]) == NULL);
    CHECK(layer_find_cmd_buf(cmd_b) == NULL);
    pfn_dcp(dev, pool0, NULL);
    pfn_dd(dev, NULL);
    pfn_di(inst, NULL);
}

typedef struct MtImageWorkerArg {
    VkDevice dev;
    DeviceData *dd;
    PFN_vkCreateImage pfn_ci;
    PFN_vkDestroyImage pfn_di;
    uint32_t tid;
    uint32_t iters;
    bool ok;
} MtImageWorkerArg;

static void *mt_image_worker(void *raw) {
    MtImageWorkerArg *a = (MtImageWorkerArg *)raw;
    a->ok = true;
    const VkFormat fmts[4] = {
        VK_FORMAT_R16G16B16A16_SFLOAT,
        VK_FORMAT_R8G8B8A8_UNORM,
        VK_FORMAT_R32_SFLOAT,
        VK_FORMAT_R16G16_SFLOAT,
    };
    const VkImageUsageFlags usages[4] = {
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT,
        VK_IMAGE_USAGE_SAMPLED_BIT,
        VK_IMAGE_USAGE_STORAGE_BIT,
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
    };

    for (uint32_t it = 0U; it < a->iters; ++it) {
        VkImage imgs[4] = { VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE };
        for (uint32_t k = 0U; k < 4U; ++k) {
            VkImageCreateInfo ici;
            memset(&ici, 0, sizeof(ici));
            ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            ici.imageType = VK_IMAGE_TYPE_2D;
            ici.format = fmts[(a->tid + k) & 3U];
            ici.extent.width = 64U;
            ici.extent.height = 64U;
            ici.extent.depth = 1U;
            ici.mipLevels = 1U;
            ici.arrayLayers = 1U;
            ici.usage = usages[(a->tid + k) & 3U];
            if (a->pfn_ci(a->dev, &ici, NULL, &imgs[k]) != VK_SUCCESS || imgs[k] == VK_NULL_HANDLE) {
                a->ok = false;
                return NULL;
            }
            VkFormat got_fmt = VK_FORMAT_UNDEFINED;
            VkImageUsageFlags got_usage = 0U;
            if (!layer_lookup_image_info(a->dd, imgs[k], &got_fmt, &got_usage) ||
                got_fmt != ici.format || got_usage != ici.usage) {
                a->ok = false;
                return NULL;
            }
            if (k == 0U && ((it & 15U) == 0U)) {
                VkImageView v1 = layer_get_or_create_cached_image_view(a->dd, imgs[k], VK_FORMAT_UNDEFINED);
                VkImageView v2 = layer_get_or_create_cached_image_view(a->dd, imgs[k], ici.format);
                if (v1 == VK_NULL_HANDLE || v1 != v2) {
                    a->ok = false;
                    return NULL;
                }
            }
        }
        for (uint32_t k = 0U; k < 4U; ++k) {
            a->pfn_di(a->dev, imgs[k], NULL);
            if (layer_lookup_image_info(a->dd, imgs[k], NULL, NULL)) {
                a->ok = false;
                return NULL;
            }
        }
    }
    return NULL;
}

static void test_sharded_images_concurrent_and_cached_view_fastpath(void) {
    VkInstance inst = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue q = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    DeviceData *dd = setup_rich_mock_device(true, 2U, &inst, &dev, &q, &pool);

    PFN_vkCreateImage pfn_ci = (PFN_vkCreateImage)vkGetDeviceProcAddr(dev, "vkCreateImage");
    PFN_vkDestroyImage pfn_di_img = (PFN_vkDestroyImage)vkGetDeviceProcAddr(dev, "vkDestroyImage");
    PFN_vkDestroyDevice pfn_dd = (PFN_vkDestroyDevice)vkGetDeviceProcAddr(dev, "vkDestroyDevice");
    PFN_vkDestroyInstance pfn_di = (PFN_vkDestroyInstance)vkGetInstanceProcAddr(inst, "vkDestroyInstance");

    PFN_vkCreateImage orig_ci = dd->vt.CreateImage;
    PFN_vkDestroyImage orig_di = dd->vt.DestroyImage;
    PFN_vkCreateImageView orig_civ = dd->vt.CreateImageView;
    PFN_vkDestroyImageView orig_div = dd->vt.DestroyImageView;
    dd->vt.CreateImage = mt_atomic_CreateImage;
    dd->vt.DestroyImage = mt_atomic_DestroyImage;
    dd->vt.CreateImageView = mt_atomic_CreateImageView;
    dd->vt.DestroyImageView = mt_atomic_DestroyImageView;
    atomic_store_explicit(&g_mt_view_creates, 0U, memory_order_relaxed);
    atomic_store_explicit(&g_mt_view_destroys, 0U, memory_order_relaxed);

    /* 1. cached_view_count == 0 fast path on vkDestroyImage */
    CHECK(atomic_load_explicit(&dd->cached_view_count, memory_order_acquire) == 0U);
    VkImageCreateInfo ici;
    memset(&ici, 0, sizeof(ici));
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = VK_FORMAT_R16G16B16A16_SFLOAT;
    ici.extent.width = 128U;
    ici.extent.height = 128U;
    ici.extent.depth = 1U;
    ici.mipLevels = 1U;
    ici.arrayLayers = 1U;
    ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT;

    VkImage img_noview = VK_NULL_HANDLE;
    CHECK(pfn_ci(dev, &ici, NULL, &img_noview) == VK_SUCCESS);
    VkFormat fmt = VK_FORMAT_UNDEFINED;
    VkImageUsageFlags usage = 0U;
    CHECK(layer_lookup_image_info(dd, img_noview, &fmt, &usage));
    CHECK(fmt == VK_FORMAT_R16G16B16A16_SFLOAT &&
          usage == (VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT));
    pfn_di_img(dev, img_noview, NULL);
    CHECK(!layer_lookup_image_info(dd, img_noview, NULL, NULL));
    CHECK(atomic_load_explicit(&dd->cached_view_count, memory_order_acquire) == 0U);

    /* 2. Cached view create increments cached_view_count, destroy decrements back to 0 */
    VkImage img_withview = VK_NULL_HANDLE;
    CHECK(pfn_ci(dev, &ici, NULL, &img_withview) == VK_SUCCESS);
    VkImageView v1 = layer_get_or_create_cached_image_view(dd, img_withview, VK_FORMAT_UNDEFINED);
    VkImageView v2 = layer_get_or_create_cached_image_view(dd, img_withview, VK_FORMAT_R16G16B16A16_SFLOAT);
    CHECK(v1 != VK_NULL_HANDLE && v1 == v2);
    CHECK(atomic_load_explicit(&dd->cached_view_count, memory_order_acquire) == 1U);
    CHECK(atomic_load_explicit(&g_mt_view_creates, memory_order_relaxed) == 1U);
    pfn_di_img(dev, img_withview, NULL);
    CHECK(atomic_load_explicit(&dd->cached_view_count, memory_order_acquire) == 0U);
    CHECK(atomic_load_explicit(&g_mt_view_destroys, memory_order_relaxed) == 1U);

    /* 3. 4 concurrent threads exercising sharded image create/resolve/view/destroy */
    MtImageWorkerArg wargs[4];
    pthread_t th[4];
    for (uint32_t t = 0U; t < 4U; ++t) {
        wargs[t].dev = dev;
        wargs[t].dd = dd;
        wargs[t].pfn_ci = pfn_ci;
        wargs[t].pfn_di = pfn_di_img;
        wargs[t].tid = t;
        wargs[t].iters = 250U;
        wargs[t].ok = false;
        CHECK(pthread_create(&th[t], NULL, mt_image_worker, &wargs[t]) == 0);
    }
    for (uint32_t t = 0U; t < 4U; ++t) {
        CHECK(pthread_join(th[t], NULL) == 0);
        CHECK(wargs[t].ok);
    }
    CHECK(atomic_load_explicit(&dd->cached_view_count, memory_order_acquire) == 0U);
    CHECK(atomic_load_explicit(&g_mt_view_creates, memory_order_relaxed) ==
          atomic_load_explicit(&g_mt_view_destroys, memory_order_relaxed));

    dd->vt.CreateImage = orig_ci;
    dd->vt.DestroyImage = orig_di;
    dd->vt.CreateImageView = orig_civ;
    dd->vt.DestroyImageView = orig_div;

    pfn_dd(dev, NULL);
    pfn_di(inst, NULL);
}

static void test_direct_mapped_tls_cmd_buf_cache_64(void) {
    VkInstance inst = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue q = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    (void)setup_rich_mock_device(true, 2U, &inst, &dev, &q, &pool);

    PFN_vkAllocateCommandBuffers pfn_acb = (PFN_vkAllocateCommandBuffers)vkGetDeviceProcAddr(dev, "vkAllocateCommandBuffers");
    PFN_vkFreeCommandBuffers pfn_fcb = (PFN_vkFreeCommandBuffers)vkGetDeviceProcAddr(dev, "vkFreeCommandBuffers");
    PFN_vkDestroyCommandPool pfn_dcp = (PFN_vkDestroyCommandPool)vkGetDeviceProcAddr(dev, "vkDestroyCommandPool");
    PFN_vkDestroyDevice pfn_dd = (PFN_vkDestroyDevice)vkGetDeviceProcAddr(dev, "vkDestroyDevice");
    PFN_vkDestroyInstance pfn_di = (PFN_vkDestroyInstance)vkGetInstanceProcAddr(inst, "vkDestroyInstance");

    /* Allocate 96 CBs (> 64 direct-mapped TLS slots) to force both hits and slot evictions */
    enum { NUM_CBS = 96 };
    VkCommandBuffer cmds[NUM_CBS];
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = NUM_CBS,
    };
    CHECK(pfn_acb(dev, &cbai, cmds) == VK_SUCCESS);

    TrackedCommandBuffer *cbs[NUM_CBS];
    for (uint32_t i = 0U; i < NUM_CBS; ++i) {
        cbs[i] = layer_find_cmd_buf(cmds[i]);
        CHECK(cbs[i] != NULL && cbs[i]->cmd == cmds[i]);
    }
    /* Re-probe in forward, reverse, and strided orders (hits + direct-mapped evictions) */
    for (uint32_t round = 0U; round < 3U; ++round) {
        for (uint32_t i = 0U; i < NUM_CBS; ++i) {
            uint32_t idx = (round == 0U) ? i : (round == 1U ? (NUM_CBS - 1U - i) : ((i * 17U) % NUM_CBS));
            CHECK(layer_find_cmd_buf(cmds[idx]) == cbs[idx]);
        }
    }

    /* Free even-indexed CBs -> g_cmd_buf_free_gen must invalidate stale TLS slots */
    for (uint32_t i = 0U; i < NUM_CBS; i += 2U) {
        pfn_fcb(dev, pool, 1U, &cmds[i]);
    }
    for (uint32_t i = 0U; i < NUM_CBS; ++i) {
        TrackedCommandBuffer *got = layer_find_cmd_buf(cmds[i]);
        if ((i & 1U) == 0U) {
            CHECK(got == NULL);
        } else {
            CHECK(got == cbs[i] && got->cmd == cmds[i]);
        }
    }

    /* Destroy pool -> all remaining CBs invalidated from TLS */
    pfn_dcp(dev, pool, NULL);
    for (uint32_t i = 0U; i < NUM_CBS; ++i) {
        CHECK(layer_find_cmd_buf(cmds[i]) == NULL);
    }

    pfn_dd(dev, NULL);
    pfn_di(inst, NULL);
}

static void test_push_desc_inline_retention_and_heap_fallback(void) {
    VkInstance inst = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue q = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    (void)setup_rich_mock_device(true, 2U, &inst, &dev, &q, &pool);

    PFN_vkAllocateCommandBuffers pfn_acb = (PFN_vkAllocateCommandBuffers)vkGetDeviceProcAddr(dev, "vkAllocateCommandBuffers");
    PFN_vkFreeCommandBuffers pfn_fcb = (PFN_vkFreeCommandBuffers)vkGetDeviceProcAddr(dev, "vkFreeCommandBuffers");
    PFN_vkBeginCommandBuffer pfn_bcb = (PFN_vkBeginCommandBuffer)vkGetDeviceProcAddr(dev, "vkBeginCommandBuffer");
    PFN_vkEndCommandBuffer pfn_ecb = (PFN_vkEndCommandBuffer)vkGetDeviceProcAddr(dev, "vkEndCommandBuffer");
    PFN_vkResetCommandBuffer pfn_rcb = (PFN_vkResetCommandBuffer)vkGetDeviceProcAddr(dev, "vkResetCommandBuffer");
    PFN_vkCmdPushDescriptorSetKHR pfn_pds = (PFN_vkCmdPushDescriptorSetKHR)vkGetDeviceProcAddr(dev, "vkCmdPushDescriptorSetKHR");
    PFN_vkDestroyDevice pfn_dd = (PFN_vkDestroyDevice)vkGetDeviceProcAddr(dev, "vkDestroyDevice");
    PFN_vkDestroyInstance pfn_di = (PFN_vkDestroyInstance)vkGetInstanceProcAddr(inst, "vkDestroyInstance");

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1U,
    };
    CHECK(pfn_acb(dev, &cbai, &cmd) == VK_SUCCESS);

    VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    CHECK(pfn_bcb(cmd, &bi) == VK_SUCCESS);

    VkPipelineLayout pl = (VkPipelineLayout)(uintptr_t)0xC100ULL;

    /* 1. Inline writes (descriptorCount <= 2) + heap fallback (> 2) + >8 writes to force realloc! */
    VkDescriptorImageInfo imgs_inline[2] = {
        { .imageView = (VkImageView)(uintptr_t)0x6001ULL, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
        { .imageView = (VkImageView)(uintptr_t)0x6002ULL, .imageLayout = VK_IMAGE_LAYOUT_GENERAL },
    };
    VkDescriptorBufferInfo bufs_inline[2] = {
        { .buffer = (VkBuffer)(uintptr_t)0x6101ULL, .offset = 0U, .range = 128U },
        { .buffer = (VkBuffer)(uintptr_t)0x6102ULL, .offset = 128U, .range = 256U },
    };
    VkBufferView texels_inline[2] = {
        (VkBufferView)(uintptr_t)0x6201ULL,
        (VkBufferView)(uintptr_t)0x6202ULL,
    };
    VkDescriptorImageInfo imgs_heap[4] = {
        { .imageView = (VkImageView)(uintptr_t)0x6301ULL, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
        { .imageView = (VkImageView)(uintptr_t)0x6302ULL, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
        { .imageView = (VkImageView)(uintptr_t)0x6303ULL, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
        { .imageView = (VkImageView)(uintptr_t)0x6304ULL, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
    };
    VkDescriptorBufferInfo bufs_heap[3] = {
        { .buffer = (VkBuffer)(uintptr_t)0x6401ULL, .offset = 0U, .range = 64U },
        { .buffer = (VkBuffer)(uintptr_t)0x6402ULL, .offset = 64U, .range = 64U },
        { .buffer = (VkBuffer)(uintptr_t)0x6403ULL, .offset = 128U, .range = 64U },
    };
    VkBufferView texels_heap[3] = {
        (VkBufferView)(uintptr_t)0x6501ULL,
        (VkBufferView)(uintptr_t)0x6502ULL,
        (VkBufferView)(uintptr_t)0x6503ULL,
    };

    VkWriteDescriptorSet ws[10];
    memset(ws, 0, sizeof(ws));
    ws[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    ws[0].dstBinding = 0U; ws[0].descriptorCount = 2U;
    ws[0].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE; ws[0].pImageInfo = imgs_inline;

    ws[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    ws[1].dstBinding = 1U; ws[1].descriptorCount = 2U;
    ws[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; ws[1].pBufferInfo = bufs_inline;

    ws[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    ws[2].dstBinding = 2U; ws[2].descriptorCount = 2U;
    ws[2].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER; ws[2].pTexelBufferView = texels_inline;

    ws[3].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    ws[3].dstBinding = 3U; ws[3].descriptorCount = 4U;
    ws[3].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE; ws[3].pImageInfo = imgs_heap;

    ws[4].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    ws[4].dstBinding = 4U; ws[4].descriptorCount = 3U;
    ws[4].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER; ws[4].pBufferInfo = bufs_heap;

    ws[5].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    ws[5].dstBinding = 5U; ws[5].descriptorCount = 3U;
    ws[5].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER; ws[5].pTexelBufferView = texels_heap;

    for (uint32_t k = 6U; k < 10U; ++k) {
        ws[k].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        ws[k].dstBinding = k; ws[k].descriptorCount = 1U;
        ws[k].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; ws[k].pBufferInfo = &bufs_inline[0];
    }

    pfn_pds(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0U, 10U, ws);

    /* Clobber caller stack arrays to verify deep copy */
    memset(imgs_inline, 0, sizeof(imgs_inline));
    memset(bufs_inline, 0, sizeof(bufs_inline));
    memset(texels_inline, 0, sizeof(texels_inline));
    memset(imgs_heap, 0, sizeof(imgs_heap));
    memset(bufs_heap, 0, sizeof(bufs_heap));
    memset(texels_heap, 0, sizeof(texels_heap));

    TrackedCommandBuffer *cb = layer_find_cmd_buf(cmd);
    CHECK(cb != NULL && cb->has_push_desc_sets && cb->has_push_desc_alloc);
    TrackedPushDescSet *pds = &cb->push_desc_sets[0][0];
    CHECK(pds->valid && pds->write_count == 10U && pds->write_cap >= 16U && pds->writes != NULL);

    /* Verify inline writes used ZERO heap allocations and >2 writes used heap fallback */
    CHECK(pds->writes[0].image_infos == NULL &&
          pds->writes[0].inline_img[0].imageView == (VkImageView)(uintptr_t)0x6001ULL &&
          pds->writes[0].inline_img[1].imageView == (VkImageView)(uintptr_t)0x6002ULL);
    CHECK(pds->writes[1].buffer_infos == NULL &&
          pds->writes[1].inline_buf[0].buffer == (VkBuffer)(uintptr_t)0x6101ULL &&
          pds->writes[1].inline_buf[1].buffer == (VkBuffer)(uintptr_t)0x6102ULL);
    CHECK(pds->writes[2].texel_views == NULL &&
          pds->writes[2].inline_texel[0] == (VkBufferView)(uintptr_t)0x6201ULL &&
          pds->writes[2].inline_texel[1] == (VkBufferView)(uintptr_t)0x6202ULL);
    CHECK(pds->writes[3].image_infos != NULL &&
          pds->writes[3].image_infos[3].imageView == (VkImageView)(uintptr_t)0x6304ULL);
    CHECK(pds->writes[4].buffer_infos != NULL &&
          pds->writes[4].buffer_infos[2].buffer == (VkBuffer)(uintptr_t)0x6403ULL);
    CHECK(pds->writes[5].texel_views != NULL &&
          pds->writes[5].texel_views[2] == (VkBufferView)(uintptr_t)0x6503ULL);

    /* Trigger split and verify replay sees valid resolved pointers even after realloc */
    g_rm.pds_rec_count = 0U;
    record_valid_sentinel(dev, cmd, 31U);
    CHECK(cb->reset.split_active && cb->split_cmd_post != VK_NULL_HANDLE);
    bool replayed = false;
    for (uint32_t i = 0U; i < g_rm.pds_rec_count; ++i) {
        if (g_rm.pds_rec_cmds[i] == cb->split_cmd_post &&
            g_rm.pds_rec_bps[i] == VK_PIPELINE_BIND_POINT_GRAPHICS &&
            g_rm.pds_rec_sets[i] == 0U && g_rm.pds_rec_wcounts[i] == 10U &&
            g_rm.pds_rec_img_views[i] == (VkImageView)(uintptr_t)0x6001ULL &&
            g_rm.pds_rec_bufs[i] == (VkBuffer)(uintptr_t)0x6101ULL &&
            g_rm.pds_rec_texel_views[i] == (VkBufferView)(uintptr_t)0x6201ULL) {
            replayed = true;
        }
    }
    CHECK(replayed);
    CHECK(pfn_ecb(cmd) == VK_SUCCESS);

    /* 2. Reset CB: retains pds->writes buffer & capacity while clearing write_count/valid! */
    TrackedPushDescWrite *saved_writes = pds->writes;
    uint32_t saved_cap = pds->write_cap;
    CHECK(pfn_rcb(cmd, 0U) == VK_SUCCESS);
    CHECK(!cb->state_dirty && !cb->has_push_desc_sets && cb->has_push_desc_alloc);
    CHECK(!pds->valid && pds->write_count == 0U);
    CHECK(pds->writes == saved_writes && pds->write_cap == saved_cap);

    /* 3. Second recording reuses exact same writes buffer with zero realloc */
    CHECK(pfn_bcb(cmd, &bi) == VK_SUCCESS);
    VkDescriptorImageInfo img2 = { .imageView = (VkImageView)(uintptr_t)0x7001ULL, .imageLayout = VK_IMAGE_LAYOUT_GENERAL };
    VkWriteDescriptorSet w2;
    memset(&w2, 0, sizeof(w2));
    w2.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w2.dstBinding = 0U; w2.descriptorCount = 1U;
    w2.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE; w2.pImageInfo = &img2;
    pfn_pds(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0U, 1U, &w2);
    CHECK(pds->writes == saved_writes && pds->write_cap == saved_cap && pds->write_count == 1U);
    CHECK(pds->writes[0].image_infos == NULL &&
          pds->writes[0].inline_img[0].imageView == (VkImageView)(uintptr_t)0x7001ULL);
    CHECK(pfn_ecb(cmd) == VK_SUCCESS);

    /* Reset then free: verifies retained capacity is still freed via has_push_desc_alloc */
    CHECK(pfn_rcb(cmd, 0U) == VK_SUCCESS);
    CHECK(!cb->has_push_desc_sets && cb->has_push_desc_alloc);
    pfn_fcb(dev, pool, 1U, &cmd);
    CHECK(layer_find_cmd_buf(cmd) == NULL);

    pfn_dd(dev, NULL);
    pfn_di(inst, NULL);
}

typedef struct EagainMockCtx {
    uint32_t exec_calls;
    uint32_t wait_avail_calls;
    uint32_t eagain_count;
    int      wait_avail_rc;
    uint32_t last_wait_syncobj;
    uint64_t last_wait_point;
    int      last_timeout_ms;
} EagainMockCtx;

static int eagain_mock_exec_timeline(
    void *user, uint32_t bank_idx,
    uint32_t wait_syncobj, uint64_t wait_point,
    uint32_t signal_syncobj, uint64_t signal_point)
{
    (void)bank_idx;
    (void)wait_syncobj;
    (void)wait_point;
    (void)signal_syncobj;
    (void)signal_point;
    EagainMockCtx *c = (EagainMockCtx *)user;
    uint32_t call = c->exec_calls++;
    return (call < c->eagain_count) ? -EAGAIN : 0;
}

static int eagain_mock_wait_available(void *user, uint32_t syncobj, uint64_t point, int timeout_ms) {
    EagainMockCtx *c = (EagainMockCtx *)user;
    c->wait_avail_calls++;
    c->last_wait_syncobj = syncobj;
    c->last_wait_point = point;
    c->last_timeout_ms = timeout_ms;
    return c->wait_avail_rc;
}

static void test_exec_timeline_eagain_wait_available_retry(void) {
    /* 1. Transient -EAGAIN from threaded Vulkan submit waits WAIT_AVAILABLE and succeeds. */
    EagainMockCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.eagain_count = 1U;
    ctx.wait_avail_rc = 0;

    AneRuntimeHooks hooks;
    memset(&hooks, 0, sizeof(hooks));
    hooks.exec_timeline = eagain_mock_exec_timeline;
    hooks.timeline_wait_available = eagain_mock_wait_available;
    hooks.user = &ctx;

    AneH16Program prog;
    memset(&prog, 0, sizeof(prog));
    prog.fd = -1;
    prog.bank_count = 3U;
    prog.hooks = &hooks;
    ane_tracker_init(&prog.tracker, 3U, 1000, NULL);

    CHECK(ane_h16_exec_timeline(&prog, 0U, 42U, 7ULL, 43U, 7ULL) == 0);
    CHECK(ctx.exec_calls == 2U);
    CHECK(ctx.wait_avail_calls == 1U);
    CHECK(ctx.last_wait_syncobj == 42U);
    CHECK(ctx.last_wait_point == 7ULL);
    CHECK(ctx.last_timeout_ms == 1000);
    CHECK(!ane_tracker_is_quarantined(&prog.tracker));

    /* 2. Timeout while waiting for timeline point to materialize fails without infinite loop. */
    memset(&ctx, 0, sizeof(ctx));
    ctx.eagain_count = 5U;
    ctx.wait_avail_rc = -ETIMEDOUT;
    CHECK(ane_h16_exec_timeline(&prog, 1U, 42U, 8ULL, 43U, 8ULL) == -ETIMEDOUT);
    CHECK(ctx.exec_calls == 1U);
    CHECK(ctx.wait_avail_calls == 1U);
    CHECK(ane_tracker_is_quarantined(&prog.tracker));

    /* 3. -EAGAIN with wait_syncobj == 0 does not call wait_available. */
    memset(&ctx, 0, sizeof(ctx));
    ctx.eagain_count = 1U;
    ctx.wait_avail_rc = 0;
    memset(&prog, 0, sizeof(prog));
    prog.fd = -1;
    prog.bank_count = 3U;
    prog.hooks = &hooks;
    ane_tracker_init(&prog.tracker, 3U, 1000, NULL);
    CHECK(ane_h16_exec_timeline(&prog, 0U, 0U, 0ULL, 43U, 9ULL) == -EAGAIN);
    CHECK(ctx.exec_calls == 1U);
    CHECK(ctx.wait_avail_calls == 0U);
}

int main(void) {
    RUN_TEST(test_sentinel_pure_ane_1080p_1440p);
    RUN_TEST(test_sentinel_hybrid_modes_and_rejections);
    RUN_TEST(test_hwx_section_builder);
    RUN_TEST(test_hwx_tensor_descriptor_strides_m5);
    RUN_TEST(test_hwx_cache_lookup);
    RUN_TEST(test_quarantine_state_machine);
    RUN_TEST(test_spirv_and_loader_negotiation);
    RUN_TEST(test_mock_device_ext_autoenable_and_passthrough);
    RUN_TEST(test_c2_after_sentinel_has_prior_and_secondary_m6);
    RUN_TEST(test_h2_gen_mismatch_slots_m4_m5_and_preserve_cmdbuf);
    RUN_TEST(test_h3_m1_failure_recovery_and_m2_quarantine_cleanup);
    RUN_TEST(test_m3_abi_v33_timeline_multibank);
    RUN_TEST(test_push_offset24_and_push_constants2);
    RUN_TEST(test_push_data_ext_and_hndl_direct_handles);
    RUN_TEST(test_after_sentinel_non_swallow_and_status_overwrite);
    RUN_TEST(test_mid_cmdbuf_split_state_replay_and_post_dispatch);
    RUN_TEST(test_m1_m2_m3_l1_audit_guarantees);
    RUN_TEST(test_high1_ext_dynamic_state_xfb_rt_forwarding_and_replay);
    RUN_TEST(test_high2_push_constants_and_push_descriptors_replay);
    RUN_TEST(test_medium1_begin_flags_preservation);
    RUN_TEST(test_medium2_cond_render_xfb_indexed_query_split_guard);
    RUN_TEST(test_hybrid_weights_discovery_and_policy_helpers);
    RUN_TEST(test_hybrid_cmat_and_fp16_autoenable_fallback);
    RUN_TEST(test_hybrid_tile_and_scale1_submit_paths);
    RUN_TEST(test_hybrid_gpu_fp16_fallback_and_quarantine);
    RUN_TEST(test_fp8_e4m3fn_bit_exact_roundtrip);
    RUN_TEST(test_scratch_post_stem_header_and_geometry);
    RUN_TEST(test_scratch_post_stem_routes_and_submits);
    RUN_TEST(test_overnight_preset_aware_protocol_and_cache);
    RUN_TEST(test_overnight_perf_route_cache_timeline_and_fence);
    RUN_TEST(test_p3_micro_cleanups);
    RUN_TEST(test_wsplit_dual_half_4bank_dispatch);
    RUN_TEST(test_wsplit_dual_half_6bank_dispatch);
    RUN_TEST(test_postpass_cmat_numerical_accuracy);
    RUN_TEST(test_postpass_spirv_patcher_and_guards);
    RUN_TEST(test_postpass_cmat_layer_e2e_routes);
    RUN_TEST(test_odd_dim_1728x1117_ane_tile);
    RUN_TEST(test_abi_v32_gate_and_auto_route_order);
    RUN_TEST(test_dll_auto_extract_fsr4w);
    RUN_TEST(test_mt_cmd_pool_reset_and_tls_invalidation);
    RUN_TEST(test_hashed_cmd_pools_and_state_dirty_reset);
    RUN_TEST(test_sharded_images_concurrent_and_cached_view_fastpath);
    RUN_TEST(test_direct_mapped_tls_cmd_buf_cache_64);
    RUN_TEST(test_push_desc_inline_retention_and_heap_fallback);
    RUN_TEST(test_exec_timeline_eagain_wait_available_retry);

    printf("\nSummary: %d passed, %d failed\n", g_passed, g_failed);
    return (g_failed == 0) ? 0 : 1;
}
