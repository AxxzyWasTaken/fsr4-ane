/* SPDX-License-Identifier: MIT */
#ifndef AURORA_FSR4_ANE_VK_HYBRID_EXEC_H
#define AURORA_FSR4_ANE_VK_HYBRID_EXEC_H

#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif

#include <vulkan/vulkan.h>

#include "fsr4_ane_protocol.h"
#include "fsr4_hybrid.h"

#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct DeviceData;
struct Fsr4AneBoundResources;
struct VkAneBankState;

/* Must match ANE_FRAME_SLOTS / ANE_MAX_BANKS in layer_internal.h */
#define HYBRID_FRAME_SLOTS 3U
#define HYBRID_MAX_BANKS   2U

typedef enum VkHybridExecRoute {
    VK_HYBRID_ROUTE_NONE = 0,
    VK_HYBRID_ROUTE_PURE_ANE = 1,
    VK_HYBRID_ROUTE_HYBRID_TILE = 2,
    VK_HYBRID_ROUTE_HYBRID_SCALE1 = 3,
    VK_HYBRID_ROUTE_GPU_FP16 = 4
} VkHybridExecRoute;

typedef struct VkHybridRoutePlan {
    VkHybridExecRoute     route;
    uint64_t              ane_program_gen;
    uint64_t              hybrid_state_gen;
    Fsr4AneSentinelHeader ane_hdr;
    Fsr4AneGeometry       ane_geom;
    fsr4_tile_plan_t      tile_plan;
    /* Dual Horizontal-Half (W-Split) ANE Dispatch (e.g. 2 x 896xH for s1_w=1728) */
    bool                  wsplit;
    uint32_t              wsplit_mid_x;       /* Scale-1 split X (e.g. 864) */
    uint32_t              wsplit_half_w;      /* Scale-1 ANE half width (e.g. 896) */
    uint32_t              wsplit_right_in_x0; /* Scale-1 right input start X (e.g. 832) */
    uint32_t              wsplit_right_src_x; /* Scale-1 right output crop X (e.g. 32) */
    const char           *reason;
} VkHybridRoutePlan;

typedef struct VkHybridBuffer {
    VkBuffer       buffer;
    VkDeviceMemory memory;
    VkDeviceSize   size;
    uint64_t       bda;
    bool           valid;
} VkHybridBuffer;

typedef struct VkHybridPipe {
    VkDescriptorSetLayout dsl;
    VkPipelineLayout      pl;
    VkPipeline            pipe;
} VkHybridPipe;

typedef struct VkHybridScratchDsCache {
    bool         valid;
    VkBuffer     buf[3];
    VkDeviceSize off[3];
    VkDeviceSize range[3];
} VkHybridScratchDsCache;

typedef struct VkHybridHeadBdaDsCache {
    bool         valid;
    VkBuffer     buf[4];
    VkDeviceSize off[4];
    VkDeviceSize range[4];
} VkHybridHeadBdaDsCache;

typedef struct VkHybridGpuUnetCmdCache {
    bool         valid;
    uint64_t     state_generation;
    uint32_t     qf;
    uint32_t     width;
    uint32_t     height;
    uint32_t     flags;
    uint32_t     reserved0;
    uint32_t     reserved1;
    uint32_t     strip_in_y;
    uint32_t     strip_padded_h;
    uint32_t     out_y_limit;
    bool         skip_pre_barrier;
    bool         prepass_bda;
    uint64_t     prepass_s1_bda;
    bool         postpass_bda;
    uint64_t     postpass_head_bda;
    VkBuffer     in_buffer;
    VkDeviceSize in_offset;
    VkDeviceSize in_range;
    VkBuffer     out_buffer;
    VkDeviceSize out_offset;
    VkDeviceSize out_range;
} VkHybridGpuUnetCmdCache;

typedef struct VkHybridTilePackCmdCache {
    bool         valid;
    uint64_t     state_generation;
    uint32_t     qf;
    uint32_t     width;
    uint32_t     height;
    uint32_t     flags;
    uint32_t     reserved0;
    uint32_t     reserved1;
    uint32_t     ane_in_y;
    uint32_t     ane_grid_w;
    uint32_t     ane_grid_h;
    bool         acquire_in_foreign;
    bool         prepass_bda;
    uint64_t     prepass_s1_bda;
    VkBuffer     in_buffer;
    VkDeviceSize in_offset;
    VkDeviceSize in_range;
    VkBuffer     bank_in_buffer;
} VkHybridTilePackCmdCache;

typedef struct VkHybridRouteCache {
    bool              valid;
    uint32_t          width;
    uint32_t          height;
    uint16_t          mode;
    uint32_t          flags;
    uint16_t          in_channels;
    uint16_t          out_channels;
    uint16_t          tile_x;
    uint16_t          tile_y;
    uint16_t          tile_w;
    uint16_t          tile_h;
    uint64_t          model_hash;
    uint32_t          reserved0;
    uint32_t          reserved1;
    bool              input_is_buffer;
    bool              output_is_buffer;
    bool              quarantined;
    bool              interop_ready;
    bool              can_parallel_ane;
    uint32_t          gpu_cores;
    bool              gpu_cmat_f16_8x8;
    uint64_t          ane_program_gen;
    bool              ane_program_loaded;
    uint16_t          ane_loaded_mode;
    uint32_t          ane_loaded_grid_w;
    uint32_t          ane_loaded_grid_h;
    uint32_t          ane_bank_count;
    int               wsplit_env;
    uint64_t          hybrid_state_gen;
    VkHybridRoutePlan plan;
} VkHybridRouteCache;

typedef struct VkHybridFrameSlot {
    VkDescriptorSet ds_stem_sampled;
    VkDescriptorSet ds_stem_storage;
    VkDescriptorSet ds_tile_pack_sampled;
    VkDescriptorSet ds_tile_pack_storage;
    VkDescriptorSet ds_s1_head;
    VkDescriptorSet ds_tile_stitch;
    VkDescriptorSet ds_s1_enc_b1;
    VkDescriptorSet ds_s1_down_ane;
    VkDescriptorSet ds_s1_up_ane;
    VkDescriptorSet ds_scratch_unpack_gpu;
    VkDescriptorSet ds_scratch_unpack_ane;
    VkDescriptorSet ds_scratch_unpack_ane_r;
    VkDescriptorSet ds_scratch_pack_gpu;
    VkDescriptorSet ds_scratch_pack_ane;
    VkDescriptorSet ds_scratch_pack_ane_r;
    VkDescriptorSet ds_s1_scratch_in;
    VkDescriptorSet ds_s1_scratch_out;
    VkDescriptorSet ds_s1_head_bda_gpu;
    VkDescriptorSet ds_s1_head_bda_ane;
    VkDescriptorSet ds_s1_head_bda_ane_r;

    VkHybridScratchDsCache ds_scratch_unpack_gpu_cache;
    VkHybridScratchDsCache ds_scratch_unpack_ane_cache;
    VkHybridScratchDsCache ds_scratch_unpack_ane_r_cache;
    VkHybridScratchDsCache ds_scratch_pack_gpu_cache;
    VkHybridScratchDsCache ds_scratch_pack_ane_cache;
    VkHybridScratchDsCache ds_scratch_pack_ane_r_cache;
    VkHybridScratchDsCache ds_s1_scratch_in_cache;
    VkHybridScratchDsCache ds_s1_scratch_out_cache;
    VkHybridHeadBdaDsCache ds_s1_head_bda_gpu_cache;
    VkHybridHeadBdaDsCache ds_s1_head_bda_ane_cache;
    VkHybridHeadBdaDsCache ds_s1_head_bda_ane_r_cache;

    VkCommandBuffer cmd_gpu_unet;
    VkCommandBuffer cmd_tile_pack;
    VkCommandBuffer cmd_tile_unpack;
    VkCommandBuffer cmd_s1_enc;
    VkCommandBuffer cmd_s1_dec;

    VkHybridGpuUnetCmdCache  cmd_gpu_unet_cache;
    VkHybridTilePackCmdCache cmd_tile_pack_cache;

    VkFence         recycle_fence;
    bool            recycle_fence_pending;
    uint64_t        slot_done_point;
} VkHybridFrameSlot;

typedef struct VkHybridExecState {
    pthread_mutex_t lock;
    bool            lock_init;

    bool            pipelines_ready;
    bool            use_cmat;
    bool            use_cmat_bda;
    VkDescriptorPool desc_pool;

    VkHybridPipe    p_stem_sampled;
    VkHybridPipe    p_stem_storage;
    VkHybridPipe    p_tile_pack_sampled;
    VkHybridPipe    p_tile_pack_storage;
    VkHybridPipe    p_s1;
    VkHybridPipe    p_s1_head;
    VkHybridPipe    p_s2;
    VkHybridPipe    p_s3;
    VkHybridPipe    p_down;
    VkHybridPipe    p_up;
    VkHybridPipe    p_s1_down;
    VkHybridPipe    p_s2_down;
    VkHybridPipe    p_s3_up;
    VkHybridPipe    p_s2_up;
    VkHybridPipe    p_down_ane;
    VkHybridPipe    p_up_ane;
    VkHybridPipe    p_stitch;
    VkHybridPipe    p_scratch_unpack;
    VkHybridPipe    p_scratch_unpack_f16_planar;
    VkHybridPipe    p_scratch_pack;
    VkHybridPipe    p_s1_scratch_in_fmt[3];
    VkHybridPipe    p_s1_scratch_out_fmt[3];
    VkHybridPipe    p_s1_head_bda_gpu;
    VkHybridPipe    p_s1_head_bda_ane;
    VkHybridPipe    p_ane_head_pack;

    /* Cached GPU-packed weights per device & dll/model hash (+ optional preset) */
    bool                    weights_loaded;
    uint64_t                loaded_model_hash;
    bool                    loaded_has_preset;
    uint32_t                loaded_preset;
    uint32_t                preset_warn_mask;
    char                    loaded_weights_path[512];
    VkHybridBuffer          b_weights;
    fsr4_hybrid_gpu_slice_t slices[FSR4_HYBRID_GPU_SLICE_COUNT];

    /* Memoized route plan for zero-syscall steady-state frames */
    VkHybridRouteCache      route_cache;

    /* Scratch feature maps (grown monotonically on larger resolutions) */
    bool            scratch_ready;
    uint64_t        state_generation;
    uint64_t        cap_s1_bytes;
    uint64_t        cap_s2_bytes;
    uint64_t        cap_s3_bytes;

    VkHybridBuffer  b_s1_a;
    VkHybridBuffer  b_s1_b;
    VkHybridBuffer  b_s1_skip_unet;
    VkHybridBuffer  b_s1_skip_bank[HYBRID_MAX_BANKS];
    VkHybridBuffer  b_s2_a;
    VkHybridBuffer  b_s2_b;
    VkHybridBuffer  b_s2_skip;
    VkHybridBuffer  b_s3_a;
    VkHybridBuffer  b_s3_b;
    VkHybridBuffer  b_dummy;

    /* Native FP16 cmat-8x8 postpass BDA output (32 B/S1-px) + 64-byte indirect metadata block */
    VkHybridBuffer  b_head_meta;
    uint64_t        head_meta_bda;
    VkHybridBuffer  b_postpass_head;
    uint64_t        postpass_head_bda;
    uint64_t        cap_postpass_head_bytes;
    bool            head_meta_cached;
    uint64_t        head_meta_cached_bda;
    uint32_t        head_meta_cached_stride;
    uint32_t        head_meta_cached_w_m1;
    uint32_t        head_meta_cached_h_m1;

    /* Native FP16 cmat-8x8 prepass stem BDA output (32 B/S1-px) + 64-byte indirect metadata block */
    VkHybridBuffer  b_prepass_meta;
    uint64_t        prepass_meta_bda;
    VkHybridBuffer  b_prepass_s1;
    uint64_t        prepass_s1_bda;
    uint64_t        cap_prepass_s1_bytes;
    bool            prepass_bda_armed;
    uint32_t        prepass_armed_s1_w;
    uint32_t        prepass_armed_s1_h;
    bool            prepass_meta_cached;
    uint64_t        prepass_meta_cached_bda;
    uint32_t        prepass_meta_cached_w;
    uint32_t        prepass_meta_cached_h;

    /* Static descriptor sets referencing internal scratch + weight slices */
    VkDescriptorSet ds_e1_b0;
    VkDescriptorSet ds_e1_b1;
    VkDescriptorSet ds_down12;
    VkDescriptorSet ds_e2_b0;
    VkDescriptorSet ds_e2_b1;
    VkDescriptorSet ds_down23;
    VkDescriptorSet ds_b3_b0;
    VkDescriptorSet ds_b3_b1;
    VkDescriptorSet ds_b3_b2;
    VkDescriptorSet ds_up32;
    VkDescriptorSet ds_d2_b0;
    VkDescriptorSet ds_d2_b1;
    VkDescriptorSet ds_up21;
    VkDescriptorSet ds_d1_b0;
    VkDescriptorSet ds_e1_b1_down12;
    VkDescriptorSet ds_e2_b1_down23;
    VkDescriptorSet ds_b3_b2_up32;
    VkDescriptorSet ds_d2_b1_up21;

    VkCommandPool     cmd_pool;
    uint32_t          cmd_pool_qf;
    VkHybridFrameSlot slots[HYBRID_FRAME_SLOTS];
    uint32_t          next_slot;
    VkSemaphore       tl_slot_done;
    uint64_t          tl_slot_seq;
} VkHybridExecState;

/* Route name string for debug logging / diagnostics */
const char *vk_hybrid_route_name(VkHybridExecRoute route);

/* Estimate Apple Silicon GPU core count from VkPhysicalDeviceProperties.deviceName */
uint32_t vk_hybrid_estimate_gpu_cores(const char *device_name);

/* Parse AURORA_FSR4_ANE_MODE=auto|pure|scale1|tile|gpu override */
fsr4_hybrid_mode_t vk_hybrid_parse_mode_env(bool *out_has_override);

/* Resolve .fsr4w (or extracted graph/ dir) path from env or cache dir */
int vk_hybrid_resolve_weights_path(
    const char *override_dir,
    uint64_t model_hash,
    char *out_path,
    size_t out_path_size);

int vk_hybrid_resolve_weights_path_preset(
    const char *override_dir,
    uint64_t model_hash,
    bool has_preset,
    uint32_t preset,
    bool *out_used_fallback,
    char *out_path,
    size_t out_path_size);

/* Lifecycle (called from layer_vkCreateDevice / layer_vkDestroyDevice) */
void vk_hybrid_exec_init(struct DeviceData *dev);
void vk_hybrid_exec_destroy(struct DeviceData *dev);

/* Check whether GPU_FP16 fallback can service a probe/frame when ANE is absent/quarantined */
bool vk_hybrid_can_run_gpu_only(
    struct DeviceData *dev,
    const Fsr4AneSentinelHeader *hdr);

/* Capability flags bitmask for StatusBuf[1] */
uint32_t vk_hybrid_capability_bits(const struct DeviceData *dev);

/* Lazily allocate 64B indirect metadata BDA block for patched postpass shaders (0 on failure) */
uint64_t vk_hybrid_ensure_postpass_meta(struct DeviceData *dev);

/* Lazily allocate 64B indirect metadata BDA block for patched prepass shaders (0 on failure) */
uint64_t vk_hybrid_ensure_prepass_meta(struct DeviceData *dev);

/* Arm native 8x8 FP16 prepass BDA output buffer for (s1_w, s1_h) after sentinel confirms layout */
bool vk_hybrid_arm_prepass_s1(struct DeviceData *dev, uint32_t s1_w, uint32_t s1_h);

/* Check if prepass BDA is armed for (groupCountX*32, groupCountY) and emit meta update if needed */
bool vk_hybrid_try_prepare_prepass_cmd(
    struct DeviceData *dev,
    VkCommandBuffer cmd,
    uint32_t group_count_x,
    uint32_t group_count_y,
    uint32_t *out_s1_w,
    uint32_t *out_s1_h);

/* Ensure cmat-8x8 postpass head pipelines, weights, metadata, and BDA head buffer are ready */
bool vk_hybrid_ensure_postpass_head_ready(
    struct DeviceData *dev,
    const Fsr4AneSentinelHeader *hdr,
    uint32_t s1_w,
    uint32_t s1_h);

/*
 * Select execution route (HYBRID_TILE / HYBRID_SCALE1 / PURE_ANE / GPU_FP16),
 * ensure weights, GPU scratch buffers, and ANE program (if applicable) are ready.
 * Returns true if the sentinel should be intercepted; false for passthrough.
 */
bool vk_hybrid_prepare_route(
    struct DeviceData *dev,
    const Fsr4AneSentinelHeader *hdr,
    const Fsr4AneGeometry *geom,
    const struct Fsr4AneBoundResources *res,
    VkHybridRoutePlan *out_plan);

/* Wait for a standalone GPU_FP16 slot recycle fence OUTSIDE locks */
bool vk_hybrid_wait_gpu_slot_unlocked(struct DeviceData *dev, uint32_t slot_idx);

/* Record full-frame or top-strip (out_y_limit = split_y) 16-dispatch GPU U-Net */
bool vk_hybrid_record_gpu_unet_cmd(
    struct DeviceData *dev,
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
    const struct Fsr4AneBoundResources *res,
    VkCommandBuffer *out_cmd);

/* Record HYBRID_TILE Stage-1 bottom-strip S2D pack into ANE dma-buf */
bool vk_hybrid_record_tile_pack_cmd(
    struct DeviceData *dev,
    uint32_t slot_idx,
    const struct VkAneBankState *bank,
    bool acquire_in_foreign,
    uint32_t qf,
    bool prepass_bda,
    const Fsr4AneSentinelHeader *hdr,
    const Fsr4AneGeometry *ane_geom,
    const fsr4_tile_plan_t *plan,
    const struct Fsr4AneBoundResources *res,
    VkCommandBuffer *out_cmd);

/* Record HYBRID_TILE Stage-3 bottom-strip direct-out ANE-only stitch + status */
bool vk_hybrid_record_tile_unpack_cmd(
    struct DeviceData *dev,
    uint32_t slot_idx,
    const struct VkAneBankState *bank,
    uint32_t qf,
    bool postpass_bda,
    const Fsr4AneSentinelHeader *hdr,
    const Fsr4AneGeometry *ane_geom,
    const fsr4_tile_plan_t *plan,
    const struct Fsr4AneBoundResources *res,
    VkCommandBuffer *out_cmd);

/* Record HYBRID_TILE W-Split Stage-1 dual-half ScratchBuffer -> ANE (bank_left, bank_right) */
bool vk_hybrid_record_tile_pack_wsplit_cmd(
    struct DeviceData *dev,
    uint32_t slot_idx,
    const struct VkAneBankState *bank_left,
    bool acquire_left_foreign,
    const struct VkAneBankState *bank_right,
    bool acquire_right_foreign,
    uint32_t qf,
    bool prepass_bda,
    const Fsr4AneSentinelHeader *hdr,
    const VkHybridRoutePlan *route,
    const struct Fsr4AneBoundResources *res,
    VkCommandBuffer *out_cmd);

/* Record HYBRID_TILE W-Split Stage-3 dual-half ANE (bank_left, bank_right) -> ScratchBuffer + status */
bool vk_hybrid_record_tile_unpack_wsplit_cmd(
    struct DeviceData *dev,
    uint32_t slot_idx,
    const struct VkAneBankState *bank_left,
    const struct VkAneBankState *bank_right,
    uint32_t qf,
    bool postpass_bda,
    const Fsr4AneSentinelHeader *hdr,
    const VkHybridRoutePlan *route,
    const struct Fsr4AneBoundResources *res,
    VkCommandBuffer *out_cmd);

/* Record HYBRID_SCALE1 Stage-1 GPU Scale-1 Encoder -> ANE Scale-2 dma-buf */
bool vk_hybrid_record_scale1_enc_cmd(
    struct DeviceData *dev,
    uint32_t slot_idx,
    uint32_t bank_idx,
    const struct VkAneBankState *bank,
    bool acquire_in_foreign,
    uint32_t qf,
    bool prepass_bda,
    const Fsr4AneSentinelHeader *hdr,
    const Fsr4AneGeometry *ane_geom,
    const struct Fsr4AneBoundResources *res,
    VkCommandBuffer *out_cmd);

/* Record HYBRID_SCALE1 Stage-3 ANE Scale-2+3 dma-buf -> GPU Scale-1 Decoder -> outTex + status */
bool vk_hybrid_record_scale1_dec_cmd(
    struct DeviceData *dev,
    uint32_t slot_idx,
    uint32_t bank_idx,
    const struct VkAneBankState *bank,
    uint32_t qf,
    bool postpass_bda,
    const Fsr4AneSentinelHeader *hdr,
    const Fsr4AneGeometry *ane_geom,
    const struct Fsr4AneBoundResources *res,
    VkCommandBuffer *out_cmd);

/* Record PURE_ANE post-stem Stage-1 ScratchBuffer -> ANE planar dma-buf */
bool vk_hybrid_record_scratch_pure_pack_cmd(
    struct DeviceData *dev,
    uint32_t slot_idx,
    const struct VkAneBankState *bank,
    bool acquire_in_foreign,
    uint32_t qf,
    bool prepass_bda,
    const Fsr4AneSentinelHeader *hdr,
    const Fsr4AneGeometry *ane_geom,
    const struct Fsr4AneBoundResources *res,
    VkCommandBuffer *out_cmd);

/* Record PURE_ANE post-stem Stage-3 ANE planar dma-buf -> ScratchBuffer + zero borders + status */
bool vk_hybrid_record_scratch_pure_unpack_cmd(
    struct DeviceData *dev,
    uint32_t slot_idx,
    const struct VkAneBankState *bank,
    uint32_t qf,
    bool postpass_bda,
    const Fsr4AneSentinelHeader *hdr,
    const Fsr4AneGeometry *ane_geom,
    const struct Fsr4AneBoundResources *res,
    VkCommandBuffer *out_cmd);

#ifdef __cplusplus
}
#endif

#endif /* AURORA_FSR4_ANE_VK_HYBRID_EXEC_H */
