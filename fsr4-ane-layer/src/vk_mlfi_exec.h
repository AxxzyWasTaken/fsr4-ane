/* SPDX-License-Identifier: MIT */
#ifndef AURORA_FSR4_ANE_VK_MLFI_EXEC_H
#define AURORA_FSR4_ANE_VK_MLFI_EXEC_H

#include "ane_h16_runtime.h"
#include "fsr4_ane_protocol.h"

#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct DeviceData;
struct TrackedCommandBuffer;
struct Fsr4AneBoundResources;

#define MLFI_MAX_SPLITS     6U
#define MLFI_FRAME_SLOTS    3U
#define MLFI_MAX_BANKS      3U

typedef struct MlfiCmdSplit {
    Fsr4AneSentinelHeader hdr;
    Fsr4AneGeometry       geom;
    VkBuffer              in_buf;
    VkDeviceSize          in_offset;
    VkDeviceSize          in_range;
    VkBuffer              out_buf;
    VkDeviceSize          out_offset;
    VkDeviceSize          out_range;
    VkBuffer              status_buf;
    VkDeviceSize          status_offset;
    VkDeviceSize          status_range;
    uint32_t              stage_idx;
} MlfiCmdSplit;

typedef struct VkMlfiBank {
    VkBuffer       in_buf;
    VkDeviceMemory in_mem;
    VkDeviceSize   in_size;
    VkBuffer       out_buf;
    VkDeviceMemory out_mem;
    VkDeviceSize   out_size;
    bool           valid;
    bool           in_foreign;
    uint64_t       last_ane_point;
    uint64_t       last_done_point;
} VkMlfiBank;

typedef struct VkMlfiProgramSlot {
    bool          loaded;
    uint32_t      ane_w;
    uint32_t      ane_h;
    uint32_t      in_c;
    uint32_t      out_c;
    AneH16Program prog;
    uint32_t      bank_count;
    uint32_t      next_bank;
    VkMlfiBank    banks[MLFI_MAX_BANKS];
    uint32_t      wait_syncobj;
    uint32_t      signal_syncobj;
} VkMlfiProgramSlot;

typedef struct VkMlfiFrameSlot {
    VkDescriptorSet ds_pack[MLFI_MAX_SPLITS];
    VkDescriptorSet ds_unpack[MLFI_MAX_SPLITS];
    VkCommandBuffer cmd_pack[MLFI_MAX_SPLITS];
    VkCommandBuffer cmd_unpack[MLFI_MAX_SPLITS];
    uint64_t        slot_done_point;
} VkMlfiFrameSlot;

typedef struct VkMlfiState {
    /* Strict lock order: submit_lock -> lock */
    pthread_mutex_t   submit_lock;
    pthread_mutex_t   lock;
    bool              lock_init;
    bool              pipelines_ready;
    VkDescriptorPool  desc_pool;
    VkDescriptorSetLayout dsl_ssbo2;
    VkPipelineLayout  pl_stageB_pack;
    VkPipeline        pipe_stageB_pack;
    VkPipelineLayout  pl_stageB_unpack;
    VkPipeline        pipe_stageB_unpack;
    VkPipelineLayout  pl_tiled16;
    VkPipeline        pipe_tiled16;

    VkCommandPool     cmd_pool;
    uint32_t          cmd_pool_qf;
    VkMlfiFrameSlot   frame_slots[MLFI_FRAME_SLOTS];
    uint32_t          next_frame_slot;
    VkSemaphore       tl_slot_done;
    uint64_t          tl_slot_seq;

    bool              use_timeline;
    VkSemaphore       tl_gpu_to_ane;
    VkSemaphore       tl_ane_to_gpu;
    uint64_t          tl_seq;

    VkMlfiProgramSlot stages[FSR4_ANE_MLFI_STAGE_COUNT];
    _Atomic bool      quarantined;
} VkMlfiState;

void vk_mlfi_init(struct DeviceData *dev);
void vk_mlfi_destroy(struct DeviceData *dev);

/* Ensures the .hwx for hdr->mode is loaded and ready for submit-time execution. */
bool vk_mlfi_prepare_stage(
    struct DeviceData *dev,
    const Fsr4AneSentinelHeader *hdr,
    const Fsr4AneGeometry *geom);

/* Submits a single VkSubmitInfo whose batch contains one primary cmdbuf with mlfi_split_count > 0. */
VkResult vk_mlfi_submit_one(
    struct DeviceData *dev,
    VkQueue queue,
    uint32_t queue_family_index,
    const VkSubmitInfo *si,
    uint32_t mlfi_cb_idx,
    struct TrackedCommandBuffer *cb,
    VkFence caller_fence);

/* Submits a single VkSubmitInfo2 whose batch contains one primary cmdbuf with mlfi_split_count > 0. */
VkResult vk_mlfi_submit2_one(
    struct DeviceData *dev,
    VkQueue queue,
    uint32_t queue_family_index,
    const VkSubmitInfo2 *si,
    uint32_t mlfi_cb_idx,
    struct TrackedCommandBuffer *cb,
    VkFence caller_fence);

#ifdef __cplusplus
}
#endif

#endif /* AURORA_FSR4_ANE_VK_MLFI_EXEC_H */
