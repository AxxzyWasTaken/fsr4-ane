/* SPDX-License-Identifier: MIT */
#define _GNU_SOURCE

#include "layer_internal.h"
#include "vk_mlfi_exec.h"

#include "mlfi_stageB_pack_spv.h"
#include "mlfi_stageB_unpack_softmax_spv.h"
#include "mlfi_tiled16_copy_spv.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef struct MlfiStageBPackPC {
    uint32_t active_w;
    uint32_t active_h;
    uint32_t ane_w;
    uint32_t ane_h;
    uint32_t scratch_base_u32;
    uint32_t scratch_row_stride_u32;
    uint32_t ane_row_stride_u32;
    uint32_t ane_plane_stride_u32;
} MlfiStageBPackPC;

typedef struct MlfiStageBUnpackPC {
    uint32_t active_w;
    uint32_t active_h;
    uint32_t ane_w;
    uint32_t ane_h;
    uint32_t scratch_base_u32;
    uint32_t scratch_row_stride_u32;
    uint32_t ane_row_stride_u32;
    uint32_t ane_plane_stride_u32;
    uint32_t clear_bx_end;
    uint32_t clear_by_end;
} MlfiStageBUnpackPC;

typedef struct MlfiTiled16PC {
    uint32_t w;
    uint32_t h;
    uint32_t c_tiles;
    uint32_t dir;
    uint32_t scratch_base_u32;
    uint32_t scratch_row_stride_u32;
    uint32_t scratch_plane_stride_u32;
    uint32_t ane_row_stride_u32;
    uint32_t ane_plane_stride_u32;
} MlfiTiled16PC;

static const char *mlfi_stage_name(uint32_t stage_idx) {
    switch (stage_idx) {
        case FSR4_ANE_MLFI_STAGE_B:  return "stageB";
        case FSR4_ANE_MLFI_STAGE_A1: return "A1";
        case FSR4_ANE_MLFI_STAGE_A2: return "A2";
        case FSR4_ANE_MLFI_STAGE_A3: return "A3";
        case FSR4_ANE_MLFI_STAGE_A4: return "A4";
        default:                     return "unknown";
    }
}

static uint32_t mlfi_pick_mem_type(const DeviceData *dev, uint32_t bits) {
    const VkPhysicalDeviceMemoryProperties *mp = &dev->mem_props;
    for (uint32_t i = 0; i < mp->memoryTypeCount; ++i) {
        if ((bits & (1U << i)) != 0U &&
            (mp->memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0U) {
            return i;
        }
    }
    for (uint32_t i = 0; i < mp->memoryTypeCount; ++i) {
        if ((bits & (1U << i)) != 0U) {
            return i;
        }
    }
    return UINT32_MAX;
}

static bool mlfi_import_dmabuf(
    DeviceData *dev,
    int fd,
    uint64_t required_size,
    VkBuffer *out_buf,
    VkDeviceMemory *out_mem,
    VkDeviceSize *out_size)
{
    *out_buf = VK_NULL_HANDLE;
    *out_mem = VK_NULL_HANDLE;
    *out_size = 0;
    if (fd < 0 || required_size == 0ULL || !dev->vt.GetMemoryFdPropertiesKHR) {
        if (fd >= 0) close(fd);
        return false;
    }

    off_t len = lseek(fd, 0, SEEK_END);
    uint64_t alloc_size = required_size;
    if (len > 0) {
        if ((uint64_t)len < required_size) {
            close(fd);
            return false;
        }
        alloc_size = (uint64_t)len;
    } else {
        long ps = sysconf(_SC_PAGESIZE);
        uint64_t page = (ps > 0) ? (uint64_t)ps : 4096ULL;
        alloc_size = (required_size + page - 1ULL) & ~(page - 1ULL);
    }

    VkMemoryFdPropertiesKHR fd_props;
    memset(&fd_props, 0, sizeof(fd_props));
    fd_props.sType = VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR;
    if (dev->vt.GetMemoryFdPropertiesKHR(
            dev->device, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, fd, &fd_props) != VK_SUCCESS) {
        close(fd);
        return false;
    }

    VkExternalMemoryBufferCreateInfo ext_buf;
    memset(&ext_buf, 0, sizeof(ext_buf));
    ext_buf.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
    ext_buf.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;

    VkBufferCreateInfo bci;
    memset(&bci, 0, sizeof(bci));
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.pNext = &ext_buf;
    bci.size = alloc_size;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VkBuffer buf = VK_NULL_HANDLE;
    if (dev->vt.CreateBuffer(dev->device, &bci, NULL, &buf) != VK_SUCCESS) {
        close(fd);
        return false;
    }

    VkMemoryRequirements req;
    memset(&req, 0, sizeof(req));
    dev->vt.GetBufferMemoryRequirements(dev->device, buf, &req);

    uint32_t mem_idx = mlfi_pick_mem_type(dev, fd_props.memoryTypeBits & req.memoryTypeBits);
    if (mem_idx == UINT32_MAX || req.size > alloc_size) {
        dev->vt.DestroyBuffer(dev->device, buf, NULL);
        close(fd);
        return false;
    }

    VkImportMemoryFdInfoKHR imp;
    memset(&imp, 0, sizeof(imp));
    imp.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR;
    imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
    imp.fd = fd;

    VkMemoryDedicatedAllocateInfo dedicated;
    memset(&dedicated, 0, sizeof(dedicated));
    dedicated.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO;
    dedicated.buffer = buf;
    if (dev->dmabuf_dedicated_only) {
        imp.pNext = &dedicated;
    }

    VkMemoryAllocateInfo mai;
    memset(&mai, 0, sizeof(mai));
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.pNext = &imp;
    mai.allocationSize = alloc_size;
    mai.memoryTypeIndex = mem_idx;

    VkDeviceMemory mem = VK_NULL_HANDLE;
    if (dev->vt.AllocateMemory(dev->device, &mai, NULL, &mem) != VK_SUCCESS) {
        dev->vt.DestroyBuffer(dev->device, buf, NULL);
        close(fd);
        return false;
    }

    if (dev->vt.BindBufferMemory(dev->device, buf, mem, 0) != VK_SUCCESS) {
        dev->vt.DestroyBuffer(dev->device, buf, NULL);
        dev->vt.FreeMemory(dev->device, mem, NULL);
        return false;
    }

    *out_buf = buf;
    *out_mem = mem;
    *out_size = alloc_size;
    return true;
}

static bool mlfi_create_pipe(
    DeviceData *dev,
    VkDescriptorSetLayout dsl,
    const uint32_t *spv,
    size_t spv_bytes,
    uint32_t pc_bytes,
    VkPipelineLayout *out_pl,
    VkPipeline *out_pipe)
{
    *out_pl = VK_NULL_HANDLE;
    *out_pipe = VK_NULL_HANDLE;

    VkPushConstantRange pcr;
    memset(&pcr, 0, sizeof(pcr));
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0U;
    pcr.size = pc_bytes;

    VkPipelineLayoutCreateInfo plci;
    memset(&plci, 0, sizeof(plci));
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1U;
    plci.pSetLayouts = &dsl;
    plci.pushConstantRangeCount = 1U;
    plci.pPushConstantRanges = &pcr;
    if (dev->vt.CreatePipelineLayout(dev->device, &plci, NULL, out_pl) != VK_SUCCESS) {
        return false;
    }

    VkShaderModuleCreateInfo smci;
    memset(&smci, 0, sizeof(smci));
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = spv_bytes;
    smci.pCode = spv;
    VkShaderModule sm = VK_NULL_HANDLE;
    if (dev->vt.CreateShaderModule(dev->device, &smci, NULL, &sm) != VK_SUCCESS) {
        dev->vt.DestroyPipelineLayout(dev->device, *out_pl, NULL);
        *out_pl = VK_NULL_HANDLE;
        return false;
    }

    VkComputePipelineCreateInfo cpci;
    memset(&cpci, 0, sizeof(cpci));
    cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = sm;
    cpci.stage.pName = "main";
    cpci.layout = *out_pl;

    VkResult r = dev->vt.CreateComputePipelines(dev->device, VK_NULL_HANDLE, 1U, &cpci, NULL, out_pipe);
    dev->vt.DestroyShaderModule(dev->device, sm, NULL);
    if (r != VK_SUCCESS) {
        dev->vt.DestroyPipelineLayout(dev->device, *out_pl, NULL);
        *out_pl = VK_NULL_HANDLE;
        *out_pipe = VK_NULL_HANDLE;
        return false;
    }
    return true;
}

static bool mlfi_create_timeline_sem(DeviceData *dev, bool export_opaque, VkSemaphore *out_sem) {
    *out_sem = VK_NULL_HANDLE;

    VkExportSemaphoreCreateInfo esci;
    memset(&esci, 0, sizeof(esci));
    esci.sType = VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO;
    esci.handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;

    VkSemaphoreTypeCreateInfo tci;
    memset(&tci, 0, sizeof(tci));
    tci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
    tci.pNext = export_opaque ? (const void *)&esci : NULL;
    tci.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    tci.initialValue = 0ULL;

    VkSemaphoreCreateInfo sci;
    memset(&sci, 0, sizeof(sci));
    sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    sci.pNext = &tci;
    if (dev->vt.CreateSemaphore(dev->device, &sci, NULL, out_sem) != VK_SUCCESS) {
        *out_sem = VK_NULL_HANDLE;
        return false;
    }
    return true;
}

static void mlfi_unload_slot_locked(DeviceData *dev, VkMlfiProgramSlot *ps) {
    if (!ps->loaded) {
        return;
    }
    if (ps->wait_syncobj != 0U) {
        ane_h16_destroy_syncobj(&ps->prog, ps->wait_syncobj);
        ps->wait_syncobj = 0U;
    }
    if (ps->signal_syncobj != 0U) {
        ane_h16_destroy_syncobj(&ps->prog, ps->signal_syncobj);
        ps->signal_syncobj = 0U;
    }
    for (uint32_t b = 0; b < MLFI_MAX_BANKS; ++b) {
        VkMlfiBank *bk = &ps->banks[b];
        if (bk->in_buf != VK_NULL_HANDLE && dev->vt.DestroyBuffer)
            dev->vt.DestroyBuffer(dev->device, bk->in_buf, NULL);
        if (bk->in_mem != VK_NULL_HANDLE && dev->vt.FreeMemory)
            dev->vt.FreeMemory(dev->device, bk->in_mem, NULL);
        if (bk->out_buf != VK_NULL_HANDLE && dev->vt.DestroyBuffer)
            dev->vt.DestroyBuffer(dev->device, bk->out_buf, NULL);
        if (bk->out_mem != VK_NULL_HANDLE && dev->vt.FreeMemory)
            dev->vt.FreeMemory(dev->device, bk->out_mem, NULL);
        memset(bk, 0, sizeof(*bk));
    }
    ane_h16_unload(&ps->prog);
    memset(ps, 0, sizeof(*ps));
}

static void mlfi_destroy_cmd_pool_locked(DeviceData *dev) {
    VkMlfiState *st = &dev->mlfi;
    if (st->cmd_pool != VK_NULL_HANDLE && dev->vt.DestroyCommandPool) {
        dev->vt.DestroyCommandPool(dev->device, st->cmd_pool, NULL);
    }
    st->cmd_pool = VK_NULL_HANDLE;
    st->cmd_pool_qf = UINT32_MAX;
    for (uint32_t f = 0; f < MLFI_FRAME_SLOTS; ++f) {
        memset(st->frame_slots[f].cmd_pack, 0, sizeof(st->frame_slots[f].cmd_pack));
        memset(st->frame_slots[f].cmd_unpack, 0, sizeof(st->frame_slots[f].cmd_unpack));
    }
}

static void mlfi_destroy_pipelines_locked(DeviceData *dev) {
    VkMlfiState *st = &dev->mlfi;
    if (st->tl_gpu_to_ane != VK_NULL_HANDLE && dev->vt.DestroySemaphore)
        dev->vt.DestroySemaphore(dev->device, st->tl_gpu_to_ane, NULL);
    st->tl_gpu_to_ane = VK_NULL_HANDLE;
    if (st->tl_ane_to_gpu != VK_NULL_HANDLE && dev->vt.DestroySemaphore)
        dev->vt.DestroySemaphore(dev->device, st->tl_ane_to_gpu, NULL);
    st->tl_ane_to_gpu = VK_NULL_HANDLE;
    if (st->tl_slot_done != VK_NULL_HANDLE && dev->vt.DestroySemaphore)
        dev->vt.DestroySemaphore(dev->device, st->tl_slot_done, NULL);
    st->tl_slot_done = VK_NULL_HANDLE;
    if (st->pipe_stageB_pack != VK_NULL_HANDLE && dev->vt.DestroyPipeline)
        dev->vt.DestroyPipeline(dev->device, st->pipe_stageB_pack, NULL);
    st->pipe_stageB_pack = VK_NULL_HANDLE;
    if (st->pl_stageB_pack != VK_NULL_HANDLE && dev->vt.DestroyPipelineLayout)
        dev->vt.DestroyPipelineLayout(dev->device, st->pl_stageB_pack, NULL);
    st->pl_stageB_pack = VK_NULL_HANDLE;
    if (st->pipe_stageB_unpack != VK_NULL_HANDLE && dev->vt.DestroyPipeline)
        dev->vt.DestroyPipeline(dev->device, st->pipe_stageB_unpack, NULL);
    st->pipe_stageB_unpack = VK_NULL_HANDLE;
    if (st->pl_stageB_unpack != VK_NULL_HANDLE && dev->vt.DestroyPipelineLayout)
        dev->vt.DestroyPipelineLayout(dev->device, st->pl_stageB_unpack, NULL);
    st->pl_stageB_unpack = VK_NULL_HANDLE;
    if (st->pipe_tiled16 != VK_NULL_HANDLE && dev->vt.DestroyPipeline)
        dev->vt.DestroyPipeline(dev->device, st->pipe_tiled16, NULL);
    st->pipe_tiled16 = VK_NULL_HANDLE;
    if (st->pl_tiled16 != VK_NULL_HANDLE && dev->vt.DestroyPipelineLayout)
        dev->vt.DestroyPipelineLayout(dev->device, st->pl_tiled16, NULL);
    st->pl_tiled16 = VK_NULL_HANDLE;
    if (st->desc_pool != VK_NULL_HANDLE && dev->vt.DestroyDescriptorPool)
        dev->vt.DestroyDescriptorPool(dev->device, st->desc_pool, NULL);
    st->desc_pool = VK_NULL_HANDLE;
    for (uint32_t f = 0; f < MLFI_FRAME_SLOTS; ++f) {
        memset(st->frame_slots[f].ds_pack, 0, sizeof(st->frame_slots[f].ds_pack));
        memset(st->frame_slots[f].ds_unpack, 0, sizeof(st->frame_slots[f].ds_unpack));
        st->frame_slots[f].slot_done_point = 0ULL;
    }
    if (st->dsl_ssbo2 != VK_NULL_HANDLE && dev->vt.DestroyDescriptorSetLayout)
        dev->vt.DestroyDescriptorSetLayout(dev->device, st->dsl_ssbo2, NULL);
    st->dsl_ssbo2 = VK_NULL_HANDLE;
    st->use_timeline = false;
    st->pipelines_ready = false;
}

static bool mlfi_wait_timelines_unlocked(
    DeviceData *dev,
    VkSemaphore tl_done,
    uint64_t done_pt,
    VkSemaphore tl_a2g,
    uint64_t ane_pt)
{
    VkSemaphore sems[2];
    uint64_t vals[2];
    uint32_t cnt = 0U;
    if (tl_done != VK_NULL_HANDLE && done_pt > 0ULL) {
        sems[cnt] = tl_done;
        vals[cnt] = done_pt;
        cnt++;
    }
    if (tl_a2g != VK_NULL_HANDLE && ane_pt > 0ULL) {
        sems[cnt] = tl_a2g;
        vals[cnt] = ane_pt;
        cnt++;
    }
    if (cnt == 0U) {
        return true;
    }
    if (!dev->vt.WaitSemaphores) {
        return false;
    }
    VkSemaphoreWaitInfo wi;
    memset(&wi, 0, sizeof(wi));
    wi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
    wi.semaphoreCount = cnt;
    wi.pSemaphores = sems;
    wi.pValues = vals;
    uint64_t timeout_ms = (dev->timeout_ms > 0) ? (uint64_t)dev->timeout_ms
                                                : (uint64_t)ANE_DEFAULT_TIMEOUT_MS;
    uint64_t timeout_ns = timeout_ms * 1000000ULL;
    return dev->vt.WaitSemaphores(dev->device, &wi, timeout_ns) == VK_SUCCESS;
}

void vk_mlfi_init(DeviceData *dev) {
    memset(&dev->mlfi, 0, sizeof(dev->mlfi));
    pthread_mutex_init(&dev->mlfi.submit_lock, NULL);
    pthread_mutex_init(&dev->mlfi.lock, NULL);
    dev->mlfi.lock_init = true;
    dev->mlfi.cmd_pool_qf = UINT32_MAX;
    atomic_init(&dev->mlfi.quarantined, false);
}

void vk_mlfi_destroy(DeviceData *dev) {
    VkMlfiState *st = &dev->mlfi;
    if (!st->lock_init) {
        return;
    }
    pthread_mutex_lock(&st->submit_lock);
    pthread_mutex_lock(&st->lock);
    for (uint32_t s = 0; s < FSR4_ANE_MLFI_STAGE_COUNT; ++s) {
        mlfi_unload_slot_locked(dev, &st->stages[s]);
    }
    mlfi_destroy_cmd_pool_locked(dev);
    mlfi_destroy_pipelines_locked(dev);
    pthread_mutex_unlock(&st->lock);
    pthread_mutex_unlock(&st->submit_lock);
    pthread_mutex_destroy(&st->lock);
    pthread_mutex_destroy(&st->submit_lock);
    memset(st, 0, sizeof(*st));
}

static bool mlfi_ensure_pipelines_locked(DeviceData *dev) {
    VkMlfiState *st = &dev->mlfi;
    if (st->pipelines_ready) {
        return true;
    }
    if (!dev->opaque_timeline_supported ||
        !dev->vt.CreateDescriptorSetLayout || !dev->vt.CreateDescriptorPool ||
        !dev->vt.AllocateDescriptorSets || !dev->vt.UpdateDescriptorSets ||
        !dev->vt.CreatePipelineLayout || !dev->vt.CreateShaderModule ||
        !dev->vt.CreateComputePipelines || !dev->vt.CreateSemaphore ||
        !dev->vt.GetSemaphoreFdKHR || !dev->vt.WaitSemaphores ||
        !dev->vt.CreateCommandPool || !dev->vt.AllocateCommandBuffers ||
        !dev->vt.ResetCommandBuffer || !dev->vt.BeginCommandBuffer ||
        !dev->vt.EndCommandBuffer || !dev->vt.CmdBindPipeline ||
        !dev->vt.CmdBindDescriptorSets || !dev->vt.CmdPushConstants ||
        !dev->vt.CmdDispatch || !dev->vt.CmdPipelineBarrier) {
        return false;
    }

    VkDescriptorSetLayoutBinding b[2];
    memset(b, 0, sizeof(b));
    for (uint32_t i = 0; i < 2U; ++i) {
        b[i].binding = i;
        b[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        b[i].descriptorCount = 1U;
        b[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dslci;
    memset(&dslci, 0, sizeof(dslci));
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = 2U;
    dslci.pBindings = b;
    if (dev->vt.CreateDescriptorSetLayout(dev->device, &dslci, NULL, &st->dsl_ssbo2) != VK_SUCCESS) {
        goto fail;
    }

    if (!mlfi_create_pipe(dev, st->dsl_ssbo2, mlfi_stageB_pack_spv_words, mlfi_stageB_pack_spv_size,
                          (uint32_t)sizeof(MlfiStageBPackPC), &st->pl_stageB_pack, &st->pipe_stageB_pack) ||
        !mlfi_create_pipe(dev, st->dsl_ssbo2, mlfi_stageB_unpack_softmax_spv_words, mlfi_stageB_unpack_softmax_spv_size,
                          (uint32_t)sizeof(MlfiStageBUnpackPC), &st->pl_stageB_unpack, &st->pipe_stageB_unpack) ||
        !mlfi_create_pipe(dev, st->dsl_ssbo2, mlfi_tiled16_copy_spv_words, mlfi_tiled16_copy_spv_size,
                          (uint32_t)sizeof(MlfiTiled16PC), &st->pl_tiled16, &st->pipe_tiled16)) {
        layer_log_err("MLFI: failed to create pack/unpack compute pipelines");
        goto fail;
    }

    uint32_t total_sets = MLFI_FRAME_SLOTS * MLFI_MAX_SPLITS * 2U;
    VkDescriptorPoolSize ps;
    memset(&ps, 0, sizeof(ps));
    ps.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    ps.descriptorCount = total_sets * 2U;

    VkDescriptorPoolCreateInfo dpci;
    memset(&dpci, 0, sizeof(dpci));
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = total_sets;
    dpci.poolSizeCount = 1U;
    dpci.pPoolSizes = &ps;
    if (dev->vt.CreateDescriptorPool(dev->device, &dpci, NULL, &st->desc_pool) != VK_SUCCESS) {
        goto fail;
    }

    VkDescriptorSetLayout layouts[MLFI_MAX_SPLITS * 2U];
    for (uint32_t i = 0; i < MLFI_MAX_SPLITS * 2U; ++i) layouts[i] = st->dsl_ssbo2;

    for (uint32_t f = 0; f < MLFI_FRAME_SLOTS; ++f) {
        VkDescriptorSet sets[MLFI_MAX_SPLITS * 2U];
        VkDescriptorSetAllocateInfo dsai;
        memset(&dsai, 0, sizeof(dsai));
        dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool = st->desc_pool;
        dsai.descriptorSetCount = MLFI_MAX_SPLITS * 2U;
        dsai.pSetLayouts = layouts;
        if (dev->vt.AllocateDescriptorSets(dev->device, &dsai, sets) != VK_SUCCESS) {
            goto fail;
        }
        for (uint32_t k = 0; k < MLFI_MAX_SPLITS; ++k) {
            st->frame_slots[f].ds_pack[k] = sets[k * 2U + 0U];
            st->frame_slots[f].ds_unpack[k] = sets[k * 2U + 1U];
        }
    }

    if (!mlfi_create_timeline_sem(dev, true, &st->tl_gpu_to_ane) ||
        !mlfi_create_timeline_sem(dev, true, &st->tl_ane_to_gpu) ||
        !mlfi_create_timeline_sem(dev, false, &st->tl_slot_done)) {
        layer_log_err("MLFI: failed to create timeline semaphores");
        goto fail;
    }

    st->use_timeline = true;
    st->pipelines_ready = true;
    return true;

fail:
    mlfi_destroy_pipelines_locked(dev);
    return false;
}

/* Caller holds st->submit_lock and does NOT hold st->lock. */
static bool mlfi_ensure_cmd_pool_submit_locked(DeviceData *dev, uint32_t qf) {
    VkMlfiState *st = &dev->mlfi;

    pthread_mutex_lock(&st->lock);
    if (st->cmd_pool != VK_NULL_HANDLE && st->cmd_pool_qf == qf) {
        pthread_mutex_unlock(&st->lock);
        return true;
    }
    if (st->cmd_pool != VK_NULL_HANDLE) {
        uint64_t max_done_pt = 0ULL;
        for (uint32_t f = 0; f < MLFI_FRAME_SLOTS; ++f) {
            if (st->frame_slots[f].slot_done_point > max_done_pt) {
                max_done_pt = st->frame_slots[f].slot_done_point;
            }
        }
        VkSemaphore tl_done = st->tl_slot_done;
        pthread_mutex_unlock(&st->lock);

        if (!mlfi_wait_timelines_unlocked(dev, tl_done, max_done_pt, VK_NULL_HANDLE, 0ULL)) {
            layer_log_err("MLFI: timed out draining command pool on queue family switch; quarantining");
            atomic_store_explicit(&st->quarantined, true, memory_order_release);
            return false;
        }

        pthread_mutex_lock(&st->lock);
        for (uint32_t f = 0; f < MLFI_FRAME_SLOTS; ++f) {
            if (st->frame_slots[f].slot_done_point <= max_done_pt) {
                st->frame_slots[f].slot_done_point = 0ULL;
            }
        }
        mlfi_destroy_cmd_pool_locked(dev);
    }

    VkCommandPoolCreateInfo cpci;
    memset(&cpci, 0, sizeof(cpci));
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = qf;
    if (dev->vt.CreateCommandPool(dev->device, &cpci, NULL, &st->cmd_pool) != VK_SUCCESS) {
        st->cmd_pool = VK_NULL_HANDLE;
        pthread_mutex_unlock(&st->lock);
        return false;
    }
    for (uint32_t f = 0; f < MLFI_FRAME_SLOTS; ++f) {
        VkCommandBuffer cmds[MLFI_MAX_SPLITS * 2U];
        VkCommandBufferAllocateInfo cbai;
        memset(&cbai, 0, sizeof(cbai));
        cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool = st->cmd_pool;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = MLFI_MAX_SPLITS * 2U;
        if (dev->vt.AllocateCommandBuffers(dev->device, &cbai, cmds) != VK_SUCCESS) {
            mlfi_destroy_cmd_pool_locked(dev);
            pthread_mutex_unlock(&st->lock);
            return false;
        }
        for (uint32_t k = 0; k < MLFI_MAX_SPLITS; ++k) {
            st->frame_slots[f].cmd_pack[k] = cmds[k * 2U + 0U];
            st->frame_slots[f].cmd_unpack[k] = cmds[k * 2U + 1U];
        }
    }
    st->cmd_pool_qf = qf;
    pthread_mutex_unlock(&st->lock);
    return true;
}

static bool mlfi_import_timeline_for_slot_locked(DeviceData *dev, VkMlfiProgramSlot *ps) {
    VkMlfiState *st = &dev->mlfi;
    if (!st->use_timeline || !ps->prog.info.timeline_multibank_supported ||
        st->tl_gpu_to_ane == VK_NULL_HANDLE || st->tl_ane_to_gpu == VK_NULL_HANDLE) {
        return false;
    }
    VkSemaphoreGetFdInfoKHR gfi;
    memset(&gfi, 0, sizeof(gfi));
    gfi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR;
    gfi.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;

    int in_fd = -1, out_fd = -1;
    gfi.semaphore = st->tl_gpu_to_ane;
    if (dev->vt.GetSemaphoreFdKHR(dev->device, &gfi, &in_fd) != VK_SUCCESS || in_fd < 0) {
        return false;
    }
    gfi.semaphore = st->tl_ane_to_gpu;
    if (dev->vt.GetSemaphoreFdKHR(dev->device, &gfi, &out_fd) != VK_SUCCESS || out_fd < 0) {
        close(in_fd);
        return false;
    }
    uint32_t w_h = 0U, s_h = 0U;
    int e1 = ane_h16_import_syncobj_fd(&ps->prog, in_fd, &w_h);
    int e2 = (e1 == 0) ? ane_h16_import_syncobj_fd(&ps->prog, out_fd, &s_h) : e1;
    close(in_fd);
    close(out_fd);
    if (e1 != 0 || e2 != 0) {
        if (w_h != 0U) ane_h16_destroy_syncobj(&ps->prog, w_h);
        if (s_h != 0U) ane_h16_destroy_syncobj(&ps->prog, s_h);
        return false;
    }
    ps->wait_syncobj = w_h;
    ps->signal_syncobj = s_h;
    return true;
}

static bool mlfi_resolve_hwx_path(
    const DeviceData *dev,
    uint32_t stage_idx,
    const Fsr4AneGeometry *geom,
    char *out_path,
    size_t out_sz)
{
    char cache_dir[384];
    const char *override_dir = getenv("AURORA_FSR4_ANE_CACHE_DIR");
    if (ane_cache_get_dir((override_dir && override_dir[0]) ? override_dir : NULL,
                          cache_dir, sizeof(cache_dir)) != 0) {
        return false;
    }
    const char *soc = ane_chip_family_name(dev->ane_info.chip_family);
    const char *sname = mlfi_stage_name(stage_idx);
    snprintf(out_path, out_sz, "%s/mlfi_%s_%s_%ux%u_c%uto%u.hwx",
             cache_dir, sname, soc,
             geom->grid_w, geom->grid_h,
             geom->ane_in_channels, geom->ane_out_channels);
    return access(out_path, R_OK) == 0;
}

bool vk_mlfi_prepare_stage(
    DeviceData *dev,
    const Fsr4AneSentinelHeader *hdr,
    const Fsr4AneGeometry *geom)
{
    if (!dev || !hdr || !geom || !dev->interop_ready || !dev->ane_device_present) {
        return false;
    }
    VkMlfiState *st = &dev->mlfi;
    if (!st->lock_init || atomic_load_explicit(&st->quarantined, memory_order_acquire)) {
        return false;
    }
    uint32_t s = hdr->mode;
    if (s >= FSR4_ANE_MLFI_STAGE_COUNT) {
        return false;
    }

    /* Fast path: check resident stage under st->lock without taking submit_lock */
    pthread_mutex_lock(&st->lock);
    if (!mlfi_ensure_pipelines_locked(dev)) {
        pthread_mutex_unlock(&st->lock);
        return false;
    }

    VkMlfiProgramSlot *ps = &st->stages[s];
    if (ps->loaded &&
        ps->ane_w == geom->grid_w && ps->ane_h == geom->grid_h &&
        ps->in_c == geom->ane_in_channels && ps->out_c == geom->ane_out_channels) {
        pthread_mutex_unlock(&st->lock);
        return true;
    }
    pthread_mutex_unlock(&st->lock);

    char hwx_path[512];
    if (!mlfi_resolve_hwx_path(dev, s, geom, hwx_path, sizeof(hwx_path))) {
        layer_log_warn("MLFI: missing cached HWX '%s'; passthrough", hwx_path);
        return false;
    }

    /* Slow path (initial load or geometry change): serialize with submit_lock -> lock */
    pthread_mutex_lock(&st->submit_lock);
    if (atomic_load_explicit(&st->quarantined, memory_order_acquire)) {
        pthread_mutex_unlock(&st->submit_lock);
        return false;
    }

    pthread_mutex_lock(&st->lock);
    if (!mlfi_ensure_pipelines_locked(dev)) {
        pthread_mutex_unlock(&st->lock);
        pthread_mutex_unlock(&st->submit_lock);
        return false;
    }

    ps = &st->stages[s];
    if (ps->loaded &&
        ps->ane_w == geom->grid_w && ps->ane_h == geom->grid_h &&
        ps->in_c == geom->ane_in_channels && ps->out_c == geom->ane_out_channels) {
        pthread_mutex_unlock(&st->lock);
        pthread_mutex_unlock(&st->submit_lock);
        return true;
    }

    if (ps->loaded) {
        /* Drain in-flight MLFI GPU/ANE work OUTSIDE st->lock before unloading DMA-BUFs */
        uint64_t max_done_pt = 0ULL;
        uint64_t max_ane_pt = 0ULL;
        for (uint32_t f = 0; f < MLFI_FRAME_SLOTS; ++f) {
            if (st->frame_slots[f].slot_done_point > max_done_pt) {
                max_done_pt = st->frame_slots[f].slot_done_point;
            }
        }
        for (uint32_t b = 0; b < MLFI_MAX_BANKS; ++b) {
            if (ps->banks[b].last_ane_point > max_ane_pt) {
                max_ane_pt = ps->banks[b].last_ane_point;
            }
        }
        VkSemaphore tl_done = st->tl_slot_done;
        VkSemaphore tl_a2g = st->tl_ane_to_gpu;
        pthread_mutex_unlock(&st->lock);

        if (!mlfi_wait_timelines_unlocked(dev, tl_done, max_done_pt, tl_a2g, max_ane_pt)) {
            layer_log_err("MLFI: timed out draining stage %s for reload; quarantining",
                          mlfi_stage_name(s));
            atomic_store_explicit(&st->quarantined, true, memory_order_release);
            pthread_mutex_unlock(&st->submit_lock);
            return false;
        }

        pthread_mutex_lock(&st->lock);
        for (uint32_t f = 0; f < MLFI_FRAME_SLOTS; ++f) {
            if (st->frame_slots[f].slot_done_point <= max_done_pt) {
                st->frame_slots[f].slot_done_point = 0ULL;
            }
        }
        mlfi_unload_slot_locked(dev, ps);
    }

    const char *dev_override = getenv("AURORA_FSR4_ANE_DEV");
    const char *dev_path = (dev_override && dev_override[0]) ? dev_override : NULL;
    uint32_t req_banks = st->use_timeline ? 2U : 1U;
    int rc = ane_h16_load_hwx_file_banks(
        dev_path,
        hwx_path,
        geom->in_surface_bytes,
        geom->out_surface_bytes,
        dev->timeout_ms,
        req_banks,
        &ps->prog);
    if (rc != 0 && req_banks > 1U) {
        rc = ane_h16_load_hwx_file_banks(
            dev_path,
            hwx_path,
            geom->in_surface_bytes,
            geom->out_surface_bytes,
            dev->timeout_ms,
            1U,
            &ps->prog);
    }
    if (rc != 0) {
        layer_log_err("MLFI: failed to load '%s' (rc=%d)", hwx_path, rc);
        pthread_mutex_unlock(&st->lock);
        pthread_mutex_unlock(&st->submit_lock);
        return false;
    }

    ps->bank_count = (ps->prog.bank_count > MLFI_MAX_BANKS) ? MLFI_MAX_BANKS : ps->prog.bank_count;
    if (ps->bank_count == 0U) ps->bank_count = 1U;

    bool ok = (ps->prog.in_surface_index >= 0 && ps->prog.out_surface_index >= 0);
    for (uint32_t b = 0; ok && b < ps->bank_count; ++b) {
        int in_fd = ane_h16_export_dmabuf_bank(&ps->prog, b, (uint32_t)ps->prog.in_surface_index, true);
        int out_fd = ane_h16_export_dmabuf_bank(&ps->prog, b, (uint32_t)ps->prog.out_surface_index, false);
        if (in_fd < 0 || out_fd < 0) {
            if (in_fd >= 0) close(in_fd);
            if (out_fd >= 0) close(out_fd);
            ok = false;
            break;
        }
        VkMlfiBank *bk = &ps->banks[b];
        bool in_ok = mlfi_import_dmabuf(
            dev, in_fd, ps->prog.in_surface_size, &bk->in_buf, &bk->in_mem, &bk->in_size);
        if (!in_ok) {
            close(out_fd);
            ok = false;
            break;
        }
        bool out_ok = mlfi_import_dmabuf(
            dev, out_fd, ps->prog.out_surface_size, &bk->out_buf, &bk->out_mem, &bk->out_size);
        if (!out_ok) {
            if (bk->in_buf != VK_NULL_HANDLE && dev->vt.DestroyBuffer)
                dev->vt.DestroyBuffer(dev->device, bk->in_buf, NULL);
            if (bk->in_mem != VK_NULL_HANDLE && dev->vt.FreeMemory)
                dev->vt.FreeMemory(dev->device, bk->in_mem, NULL);
            memset(bk, 0, sizeof(*bk));
            ok = false;
            break;
        }
        bk->valid = true;
        bk->in_foreign = false;
        bk->last_ane_point = 0ULL;
        bk->last_done_point = 0ULL;
    }

    if (ok && st->use_timeline) {
        if (!mlfi_import_timeline_for_slot_locked(dev, ps)) {
            layer_log_warn("MLFI: timeline import failed for stage %s", mlfi_stage_name(s));
            ok = false;
        }
    }

    if (!ok) {
        ps->loaded = true; /* allow cleanup */
        mlfi_unload_slot_locked(dev, ps);
        pthread_mutex_unlock(&st->lock);
        pthread_mutex_unlock(&st->submit_lock);
        return false;
    }

    ps->loaded = true;
    ps->ane_w = geom->grid_w;
    ps->ane_h = geom->grid_h;
    ps->in_c = geom->ane_in_channels;
    ps->out_c = geom->ane_out_channels;
    ps->next_bank = 0U;
    layer_log_info("MLFI: loaded stage=%s %ux%u c=%u->%u banks=%u (%s)",
                   mlfi_stage_name(s), ps->ane_w, ps->ane_h, ps->in_c, ps->out_c, ps->bank_count, hwx_path);
    pthread_mutex_unlock(&st->lock);
    pthread_mutex_unlock(&st->submit_lock);
    return true;
}

static void mlfi_update_ds(DeviceData *dev, VkDescriptorSet ds,
                           VkBuffer b0, VkDeviceSize b0_sz,
                           VkBuffer b1, VkDeviceSize b1_sz)
{
    VkDescriptorBufferInfo bi[2];
    memset(bi, 0, sizeof(bi));
    bi[0].buffer = b0; bi[0].offset = 0; bi[0].range = b0_sz ? b0_sz : VK_WHOLE_SIZE;
    bi[1].buffer = b1; bi[1].offset = 0; bi[1].range = b1_sz ? b1_sz : VK_WHOLE_SIZE;

    VkWriteDescriptorSet w[2];
    memset(w, 0, sizeof(w));
    for (uint32_t i = 0; i < 2U; ++i) {
        w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[i].dstSet = ds;
        w[i].dstBinding = i;
        w[i].descriptorCount = 1U;
        w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w[i].pBufferInfo = &bi[i];
    }
    dev->vt.UpdateDescriptorSets(dev->device, 2U, w, 0U, NULL);
}

static void mlfi_emit_mem_barrier(DeviceData *dev, VkCommandBuffer cmd,
                                  VkAccessFlags src_acc, VkAccessFlags dst_acc)
{
    VkMemoryBarrier mb;
    memset(&mb, 0, sizeof(mb));
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = src_acc;
    mb.dstAccessMask = dst_acc;
    dev->vt.CmdPipelineBarrier(
        cmd,
        VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
        0U, 1U, &mb, 0U, NULL, 0U, NULL);
}

static void mlfi_emit_foreign_barrier(
    DeviceData *dev, VkCommandBuffer cmd, VkBuffer buf, VkDeviceSize sz,
    uint32_t src_qf, uint32_t dst_qf, VkAccessFlags src_acc, VkAccessFlags dst_acc)
{
    VkBufferMemoryBarrier bb;
    memset(&bb, 0, sizeof(bb));
    bb.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    bb.srcAccessMask = src_acc;
    bb.dstAccessMask = dst_acc;
    bb.srcQueueFamilyIndex = src_qf;
    bb.dstQueueFamilyIndex = dst_qf;
    bb.buffer = buf;
    bb.offset = 0;
    bb.size = sz;
    dev->vt.CmdPipelineBarrier(
        cmd,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0U, 0U, NULL, 1U, &bb, 0U, NULL);
}

static void mlfi_resolve_ane_strides(const VkMlfiProgramSlot *ps, const Fsr4AneGeometry *geom,
                                     uint32_t *out_in_row_u32, uint32_t *out_in_plane_u32,
                                     uint32_t *out_out_row_u32, uint32_t *out_out_plane_u32)
{
    int in_idx = ps->prog.in_surface_index;
    int out_idx = ps->prog.out_surface_index;
    uint32_t sc = ps->prog.surface_count;
    if (sc > DRM_ANE_H16_SURFACES) {
        sc = DRM_ANE_H16_SURFACES;
    }
    const AneHwxSurfaceLayout *li =
        (in_idx >= 0 && (uint32_t)in_idx < sc) ? &ps->prog.surfaces[in_idx].layout : NULL;
    const AneHwxSurfaceLayout *lo =
        (out_idx >= 0 && (uint32_t)out_idx < sc) ? &ps->prog.surfaces[out_idx].layout : NULL;
    uint64_t in_r = (li && li->valid && li->row_stride_bytes) ? li->row_stride_bytes : geom->row_stride_bytes;
    uint64_t in_p = (li && li->valid && li->plane_stride_bytes) ? li->plane_stride_bytes : geom->plane_stride_bytes;
    uint64_t out_r = (lo && lo->valid && lo->row_stride_bytes) ? lo->row_stride_bytes : geom->row_stride_bytes;
    uint64_t out_p = (lo && lo->valid && lo->plane_stride_bytes) ? lo->plane_stride_bytes : geom->plane_stride_bytes;
    *out_in_row_u32 = (uint32_t)(in_r / 4ULL);
    *out_in_plane_u32 = (uint32_t)(in_p / 4ULL);
    *out_out_row_u32 = (uint32_t)(out_r / 4ULL);
    *out_out_plane_u32 = (uint32_t)(out_p / 4ULL);
}

static bool mlfi_record_pack_unpack_pair(
    DeviceData *dev,
    uint32_t qf,
    const MlfiCmdSplit *sp,
    const VkMlfiProgramSlot *ps,
    const VkMlfiBank *bk,
    bool acquire_in_foreign,
    VkDescriptorSet ds_pack,
    VkDescriptorSet ds_unpack,
    VkCommandBuffer cmd_pack,
    VkCommandBuffer cmd_unpack,
    bool emit_status_ok)
{
    VkMlfiState *st = &dev->mlfi;
    uint32_t in_row_u32, in_plane_u32, out_row_u32, out_plane_u32;
    mlfi_resolve_ane_strides(ps, &sp->geom, &in_row_u32, &in_plane_u32, &out_row_u32, &out_plane_u32);

    mlfi_update_ds(dev, ds_pack, sp->in_buf, VK_WHOLE_SIZE, bk->in_buf, bk->in_size);
    mlfi_update_ds(dev, ds_unpack, sp->out_buf, VK_WHOLE_SIZE, bk->out_buf, bk->out_size);

    VkCommandBufferBeginInfo bi;
    memset(&bi, 0, sizeof(bi));
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;

    /* ---- Record PACK ---- */
    if (dev->vt.ResetCommandBuffer(cmd_pack, 0U) != VK_SUCCESS ||
        dev->vt.BeginCommandBuffer(cmd_pack, &bi) != VK_SUCCESS) {
        return false;
    }
    mlfi_emit_mem_barrier(dev, cmd_pack, VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
    if (acquire_in_foreign) {
        mlfi_emit_foreign_barrier(dev, cmd_pack, bk->in_buf, bk->in_size,
                                  VK_QUEUE_FAMILY_FOREIGN_EXT, qf, 0U, VK_ACCESS_SHADER_WRITE_BIT);
    }

    if (sp->stage_idx == FSR4_ANE_MLFI_STAGE_B) {
        MlfiStageBPackPC pc;
        pc.active_w = sp->hdr.width;
        pc.active_h = sp->hdr.height;
        pc.ane_w = sp->geom.grid_w;
        pc.ane_h = sp->geom.grid_h;
        pc.scratch_base_u32 = (uint32_t)(sp->in_offset / 4ULL);
        pc.scratch_row_stride_u32 = sp->hdr.reserved0 / 4U;
        pc.ane_row_stride_u32 = in_row_u32;
        pc.ane_plane_stride_u32 = in_plane_u32;

        dev->vt.CmdBindPipeline(cmd_pack, VK_PIPELINE_BIND_POINT_COMPUTE, st->pipe_stageB_pack);
        dev->vt.CmdBindDescriptorSets(cmd_pack, VK_PIPELINE_BIND_POINT_COMPUTE,
                                      st->pl_stageB_pack, 0U, 1U, &ds_pack, 0U, NULL);
        dev->vt.CmdPushConstants(cmd_pack, st->pl_stageB_pack, VK_SHADER_STAGE_COMPUTE_BIT,
                                 0U, (uint32_t)sizeof(pc), &pc);
        uint32_t gx = (((pc.ane_w + 1U) / 2U) + 15U) / 16U;
        uint32_t gy = (pc.ane_h + 7U) / 8U;
        dev->vt.CmdDispatch(cmd_pack, gx, gy, 1U);
    } else {
        MlfiTiled16PC pc;
        pc.w = sp->geom.grid_w;
        pc.h = sp->geom.grid_h;
        pc.c_tiles = sp->geom.ane_in_channels / 16U;
        pc.dir = 0U;
        pc.scratch_base_u32 = (uint32_t)(sp->in_offset / 4ULL);
        pc.scratch_row_stride_u32 = sp->hdr.reserved0 / 4U;
        pc.scratch_plane_stride_u32 = sp->hdr.reserved1 / 4U;
        pc.ane_row_stride_u32 = in_row_u32;
        pc.ane_plane_stride_u32 = in_plane_u32;

        dev->vt.CmdBindPipeline(cmd_pack, VK_PIPELINE_BIND_POINT_COMPUTE, st->pipe_tiled16);
        dev->vt.CmdBindDescriptorSets(cmd_pack, VK_PIPELINE_BIND_POINT_COMPUTE,
                                      st->pl_tiled16, 0U, 1U, &ds_pack, 0U, NULL);
        dev->vt.CmdPushConstants(cmd_pack, st->pl_tiled16, VK_SHADER_STAGE_COMPUTE_BIT,
                                 0U, (uint32_t)sizeof(pc), &pc);
        uint32_t gx = (((pc.w + 1U) / 2U) + 7U) / 8U;
        uint32_t gy = (pc.h + 7U) / 8U;
        dev->vt.CmdDispatch(cmd_pack, gx, gy, pc.c_tiles);
    }

    mlfi_emit_foreign_barrier(dev, cmd_pack, bk->in_buf, bk->in_size,
                              qf, VK_QUEUE_FAMILY_FOREIGN_EXT, VK_ACCESS_SHADER_WRITE_BIT, 0U);
    if (dev->vt.EndCommandBuffer(cmd_pack) != VK_SUCCESS) {
        return false;
    }

    /* ---- Record UNPACK ---- */
    if (dev->vt.ResetCommandBuffer(cmd_unpack, 0U) != VK_SUCCESS ||
        dev->vt.BeginCommandBuffer(cmd_unpack, &bi) != VK_SUCCESS) {
        return false;
    }
    mlfi_emit_foreign_barrier(dev, cmd_unpack, bk->out_buf, bk->out_size,
                              VK_QUEUE_FAMILY_FOREIGN_EXT, qf, 0U, VK_ACCESS_SHADER_READ_BIT);

    if (sp->stage_idx == FSR4_ANE_MLFI_STAGE_B) {
        MlfiStageBUnpackPC pc;
        pc.active_w = sp->hdr.width;
        pc.active_h = sp->hdr.height;
        pc.ane_w = sp->geom.grid_w;
        pc.ane_h = sp->geom.grid_h;
        pc.scratch_base_u32 = (uint32_t)(sp->out_offset / 4ULL);
        pc.scratch_row_stride_u32 = sp->hdr.reserved1 / 4U;
        pc.ane_row_stride_u32 = out_row_u32;
        pc.ane_plane_stride_u32 = out_plane_u32;
        uint32_t max_cols = pc.scratch_row_stride_u32 / 3U; /* 962 for mlfi_4k */
        uint32_t want_cols = pc.active_w + 34U;
        pc.clear_bx_end = (want_cols < max_cols) ? want_cols : max_cols;
        pc.clear_by_end = pc.active_h + 2U;

        dev->vt.CmdBindPipeline(cmd_unpack, VK_PIPELINE_BIND_POINT_COMPUTE, st->pipe_stageB_unpack);
        dev->vt.CmdBindDescriptorSets(cmd_unpack, VK_PIPELINE_BIND_POINT_COMPUTE,
                                      st->pl_stageB_unpack, 0U, 1U, &ds_unpack, 0U, NULL);
        dev->vt.CmdPushConstants(cmd_unpack, st->pl_stageB_unpack, VK_SHADER_STAGE_COMPUTE_BIT,
                                 0U, (uint32_t)sizeof(pc), &pc);
        uint32_t gx = (pc.clear_bx_end + 15U) / 16U;
        uint32_t gy = (pc.clear_by_end + 7U) / 8U;
        dev->vt.CmdDispatch(cmd_unpack, gx, gy, 1U);
    } else {
        MlfiTiled16PC pc;
        pc.w = sp->geom.grid_w;
        pc.h = sp->geom.grid_h;
        pc.c_tiles = sp->geom.ane_out_channels / 16U;
        pc.dir = 1U;
        pc.scratch_base_u32 = (uint32_t)(sp->out_offset / 4ULL);
        pc.scratch_row_stride_u32 = sp->hdr.reserved0 / 4U;
        pc.scratch_plane_stride_u32 = sp->hdr.reserved1 / 4U;
        pc.ane_row_stride_u32 = out_row_u32;
        pc.ane_plane_stride_u32 = out_plane_u32;

        dev->vt.CmdBindPipeline(cmd_unpack, VK_PIPELINE_BIND_POINT_COMPUTE, st->pipe_tiled16);
        dev->vt.CmdBindDescriptorSets(cmd_unpack, VK_PIPELINE_BIND_POINT_COMPUTE,
                                      st->pl_tiled16, 0U, 1U, &ds_unpack, 0U, NULL);
        dev->vt.CmdPushConstants(cmd_unpack, st->pl_tiled16, VK_SHADER_STAGE_COMPUTE_BIT,
                                 0U, (uint32_t)sizeof(pc), &pc);
        uint32_t max_bx = pc.scratch_row_stride_u32 / 8U;
        uint32_t gx = (max_bx + 7U) / 8U;
        uint32_t gy = ((pc.h + 2U) + 7U) / 8U;
        dev->vt.CmdDispatch(cmd_unpack, gx, gy, pc.c_tiles);
    }

    mlfi_emit_foreign_barrier(dev, cmd_unpack, bk->out_buf, bk->out_size,
                              qf, VK_QUEUE_FAMILY_FOREIGN_EXT, VK_ACCESS_SHADER_READ_BIT, 0U);
    mlfi_emit_mem_barrier(dev, cmd_unpack, VK_ACCESS_SHADER_WRITE_BIT,
                          VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

    if (emit_status_ok && sp->status_buf != VK_NULL_HANDLE && dev->vt.CmdFillBuffer) {
        VkDeviceSize off = sp->status_offset;
        dev->vt.CmdFillBuffer(cmd_unpack, sp->status_buf, off + 0U, 4U, FSR4_ANE_STATUS_LAYER_OK);
        dev->vt.CmdFillBuffer(cmd_unpack, sp->status_buf, off + 4U, 4U, FSR4_ANE_CAP_MID_CMDBUF_SPLIT);
        dev->vt.CmdFillBuffer(cmd_unpack, sp->status_buf, off + 8U, 4U, sp->hdr.frame_index);
        dev->vt.CmdFillBuffer(cmd_unpack, sp->status_buf, off + 12U, 4U, sp->hdr.checksum);
        VkMemoryBarrier mb;
        memset(&mb, 0, sizeof(mb));
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT | VK_ACCESS_MEMORY_READ_BIT;
        dev->vt.CmdPipelineBarrier(
            cmd_unpack, VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
            0U, 1U, &mb, 0U, NULL, 0U, NULL);
    }

    return dev->vt.EndCommandBuffer(cmd_unpack) == VK_SUCCESS;
}

static bool mlfi_cb_has_active_post(const TrackedCommandBuffer *cb) {
    return cb && cb->reset.split_active && cb->reset.split_post_has_cmds &&
           cb->split_cmd_post != VK_NULL_HANDLE;
}

static const void *mlfi_chain_pnext_with_timeline(
    const void *orig_pnext,
    const VkTimelineSemaphoreSubmitInfo *orig_tl,
    VkTimelineSemaphoreSubmitInfo *our_tl)
{
    our_tl->sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
    our_tl->pNext = orig_tl ? orig_tl->pNext : orig_pnext;
    return our_tl;
}

/*
 * Pre-Step-0 fallback: replace cb->cmd at mlfi_cb_idx with
 * [cb->cmd, cb->mlfi_seg_cmds[0..n-1]] (and splice split_cmd_post on any other
 * split cmdbuf in the batch), preserving pre_cbs, post_cbs, pNext, flags,
 * wait/signal semaphores, timeline values, deviceMasks, and caller_fence.
 */
static VkResult mlfi_submit_fallback_all_segments(
    DeviceData *dev,
    VkQueue queue,
    const VkSubmitInfo *si1,
    const VkSubmitInfo2 *si2,
    uint32_t mlfi_cb_idx,
    const TrackedCommandBuffer *cb,
    VkFence caller_fence)
{
    uint32_t n = (cb && cb->reset.mlfi_split_count <= MLFI_MAX_SPLITS)
                     ? cb->reset.mlfi_split_count
                     : 0U;
    uint32_t seg_cnt = 0U;
    for (uint32_t k = 0; k < n; ++k) {
        if (cb->mlfi_seg_cmds[k] != VK_NULL_HANDLE) {
            seg_cnt++;
        }
    }

    if (si2) {
        uint32_t extra = 0U;
        for (uint32_t i = 0; i < si2->commandBufferInfoCount; ++i) {
            if (i == mlfi_cb_idx) {
                extra += seg_cnt;
            } else if (mlfi_cb_has_active_post(
                           layer_find_cmd_buf(si2->pCommandBufferInfos[i].commandBuffer))) {
                extra++;
            }
        }
        if (extra == 0U) {
            return dev->vt.QueueSubmit2(queue, 1U, si2, caller_fence);
        }

        uint32_t total = si2->commandBufferInfoCount + extra;
        VkCommandBufferSubmitInfo stack_cbis[64];
        VkCommandBufferSubmitInfo *cbis =
            (total <= 64U) ? stack_cbis
                           : (VkCommandBufferSubmitInfo *)malloc(
                                 (size_t)total * sizeof(VkCommandBufferSubmitInfo));
        if (!cbis) {
            return VK_ERROR_OUT_OF_HOST_MEMORY;
        }
        uint32_t w = 0U;
        for (uint32_t i = 0; i < si2->commandBufferInfoCount; ++i) {
            cbis[w++] = si2->pCommandBufferInfos[i];
            if (i == mlfi_cb_idx) {
                for (uint32_t k = 0; k < n; ++k) {
                    if (cb->mlfi_seg_cmds[k] != VK_NULL_HANDLE) {
                        memset(&cbis[w], 0, sizeof(cbis[w]));
                        cbis[w].sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
                        cbis[w].commandBuffer = cb->mlfi_seg_cmds[k];
                        cbis[w].deviceMask = si2->pCommandBufferInfos[i].deviceMask;
                        w++;
                    }
                }
            } else {
                TrackedCommandBuffer *ocb =
                    layer_find_cmd_buf(si2->pCommandBufferInfos[i].commandBuffer);
                if (mlfi_cb_has_active_post(ocb)) {
                    memset(&cbis[w], 0, sizeof(cbis[w]));
                    cbis[w].sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
                    cbis[w].commandBuffer = ocb->split_cmd_post;
                    cbis[w].deviceMask = si2->pCommandBufferInfos[i].deviceMask;
                    w++;
                }
            }
        }
        VkSubmitInfo2 mod = *si2;
        mod.commandBufferInfoCount = w;
        mod.pCommandBufferInfos = cbis;
        VkResult res = dev->vt.QueueSubmit2(queue, 1U, &mod, caller_fence);
        if (cbis != stack_cbis) {
            free(cbis);
        }
        return res;
    }

    uint32_t extra = 0U;
    for (uint32_t i = 0; i < si1->commandBufferCount; ++i) {
        if (i == mlfi_cb_idx) {
            extra += seg_cnt;
        } else if (mlfi_cb_has_active_post(layer_find_cmd_buf(si1->pCommandBuffers[i]))) {
            extra++;
        }
    }
    if (extra == 0U) {
        return dev->vt.QueueSubmit(queue, 1U, si1, caller_fence);
    }

    uint32_t total = si1->commandBufferCount + extra;
    VkCommandBuffer stack_cbs[64];
    VkCommandBuffer *cbs =
        (total <= 64U) ? stack_cbs
                       : (VkCommandBuffer *)malloc((size_t)total * sizeof(VkCommandBuffer));
    if (!cbs) {
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }
    uint32_t w = 0U;
    for (uint32_t i = 0; i < si1->commandBufferCount; ++i) {
        cbs[w++] = si1->pCommandBuffers[i];
        if (i == mlfi_cb_idx) {
            for (uint32_t k = 0; k < n; ++k) {
                if (cb->mlfi_seg_cmds[k] != VK_NULL_HANDLE) {
                    cbs[w++] = cb->mlfi_seg_cmds[k];
                }
            }
        } else {
            TrackedCommandBuffer *ocb = layer_find_cmd_buf(si1->pCommandBuffers[i]);
            if (mlfi_cb_has_active_post(ocb)) {
                cbs[w++] = ocb->split_cmd_post;
            }
        }
    }
    VkSubmitInfo mod = *si1;
    mod.commandBufferCount = w;
    mod.pCommandBuffers = cbs;
    VkResult res = dev->vt.QueueSubmit(queue, 1U, &mod, caller_fence);
    if (cbs != stack_cbs) {
        free(cbs);
    }
    return res;
}

/*
 * Post-Step-0 recovery submit (consistent with vk_sentinel_submit.c s_err):
 * After Step 0 has consumed the caller's wait semaphores, wait on (wait_sem, wait_val)
 * to order after already-submitted GPU/ANE work, execute remaining cb->mlfi_seg_cmds[start_seg..n-1]
 * plus caller post_cbs, and signal caller signalSemaphores + (tl_done, done_pt) + caller_fence.
 */
static VkResult mlfi_submit_recovery(
    DeviceData *dev,
    VkQueue queue,
    const VkSubmitInfo *si1,
    const VkSubmitInfo2 *si2,
    const VkTimelineSemaphoreSubmitInfo *tsi1,
    uint32_t mlfi_cb_idx,
    const TrackedCommandBuffer *cb,
    uint32_t start_seg,
    VkSemaphore wait_sem,
    uint64_t wait_val,
    VkSemaphore tl_done,
    uint64_t done_pt,
    VkFence caller_fence)
{
    uint32_t n = cb->reset.mlfi_split_count;
    uint32_t total_cbs = si2 ? si2->commandBufferInfoCount : si1->commandBufferCount;
    uint32_t seg_cnt = 0U;
    for (uint32_t k = start_seg; k < n; ++k) {
        if (cb->mlfi_seg_cmds[k] != VK_NULL_HANDLE) {
            seg_cnt++;
        }
    }
    uint32_t post_cnt = 0U;
    for (uint32_t i = mlfi_cb_idx + 1U; i < total_cbs; ++i) {
        post_cnt++;
        VkCommandBuffer pc = si2 ? si2->pCommandBufferInfos[i].commandBuffer : si1->pCommandBuffers[i];
        if (mlfi_cb_has_active_post(layer_find_cmd_buf(pc))) {
            post_cnt++;
        }
    }
    uint32_t c_cnt = seg_cnt + post_cnt;
    bool has_wait = (wait_sem != VK_NULL_HANDLE && wait_val > 0ULL);

    if (si2) {
        VkCommandBufferSubmitInfo cbis_stack[64];
        VkCommandBufferSubmitInfo *cbis =
            (c_cnt <= 64U) ? cbis_stack
                           : (VkCommandBufferSubmitInfo *)malloc(
                                 (size_t)c_cnt * sizeof(VkCommandBufferSubmitInfo));
        uint32_t sig_cnt = si2->signalSemaphoreInfoCount + 1U;
        VkSemaphoreSubmitInfo sigs_stack[64];
        VkSemaphoreSubmitInfo *sigs =
            (sig_cnt <= 64U) ? sigs_stack
                             : (VkSemaphoreSubmitInfo *)malloc(
                                   (size_t)sig_cnt * sizeof(VkSemaphoreSubmitInfo));
        if (!cbis || !sigs) {
            if (cbis && cbis != cbis_stack) free(cbis);
            if (sigs && sigs != sigs_stack) free(sigs);
            return VK_ERROR_OUT_OF_HOST_MEMORY;
        }
        uint32_t dev_mask = si2->pCommandBufferInfos[mlfi_cb_idx].deviceMask;
        uint32_t w = 0U;
        for (uint32_t k = start_seg; k < n; ++k) {
            if (cb->mlfi_seg_cmds[k] != VK_NULL_HANDLE) {
                memset(&cbis[w], 0, sizeof(cbis[w]));
                cbis[w].sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
                cbis[w].commandBuffer = cb->mlfi_seg_cmds[k];
                cbis[w].deviceMask = dev_mask;
                w++;
            }
        }
        for (uint32_t i = mlfi_cb_idx + 1U; i < total_cbs; ++i) {
            cbis[w++] = si2->pCommandBufferInfos[i];
            TrackedCommandBuffer *ocb =
                layer_find_cmd_buf(si2->pCommandBufferInfos[i].commandBuffer);
            if (mlfi_cb_has_active_post(ocb)) {
                memset(&cbis[w], 0, sizeof(cbis[w]));
                cbis[w].sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
                cbis[w].commandBuffer = ocb->split_cmd_post;
                cbis[w].deviceMask = si2->pCommandBufferInfos[i].deviceMask;
                w++;
            }
        }

        for (uint32_t i = 0; i < si2->signalSemaphoreInfoCount; ++i) {
            sigs[i] = si2->pSignalSemaphoreInfos[i];
        }
        memset(&sigs[si2->signalSemaphoreInfoCount], 0, sizeof(VkSemaphoreSubmitInfo));
        sigs[si2->signalSemaphoreInfoCount].sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
        sigs[si2->signalSemaphoreInfoCount].semaphore = tl_done;
        sigs[si2->signalSemaphoreInfoCount].value = done_pt;
        sigs[si2->signalSemaphoreInfoCount].stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;

        VkSemaphoreSubmitInfo w_sem;
        memset(&w_sem, 0, sizeof(w_sem));
        w_sem.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
        w_sem.semaphore = wait_sem;
        w_sem.value = wait_val;
        w_sem.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;

        VkSubmitInfo2 s_err;
        memset(&s_err, 0, sizeof(s_err));
        s_err.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
        s_err.pNext = si2->pNext;
        s_err.flags = si2->flags;
        s_err.waitSemaphoreInfoCount = has_wait ? 1U : 0U;
        s_err.pWaitSemaphoreInfos = has_wait ? &w_sem : NULL;
        s_err.commandBufferInfoCount = w;
        s_err.pCommandBufferInfos = w ? cbis : NULL;
        s_err.signalSemaphoreInfoCount = sig_cnt;
        s_err.pSignalSemaphoreInfos = sigs;

        VkResult res = dev->vt.QueueSubmit2(queue, 1U, &s_err, caller_fence);
        if (cbis != cbis_stack) free(cbis);
        if (sigs != sigs_stack) free(sigs);
        return res;
    }

    VkCommandBuffer cbs_stack[64];
    VkCommandBuffer *cbs =
        (c_cnt <= 64U) ? cbs_stack
                       : (VkCommandBuffer *)malloc((size_t)c_cnt * sizeof(VkCommandBuffer));
    uint32_t sig_cnt = si1->signalSemaphoreCount + 1U;
    VkSemaphore sigs_stack[64];
    uint64_t vals_stack[64];
    VkSemaphore *sigs =
        (sig_cnt <= 64U) ? sigs_stack
                         : (VkSemaphore *)malloc((size_t)sig_cnt * sizeof(VkSemaphore));
    uint64_t *sig_vals =
        (sig_cnt <= 64U) ? vals_stack
                         : (uint64_t *)malloc((size_t)sig_cnt * sizeof(uint64_t));
    if (!cbs || !sigs || !sig_vals) {
        if (cbs && cbs != cbs_stack) free(cbs);
        if (sigs && sigs != sigs_stack) free(sigs);
        if (sig_vals && sig_vals != vals_stack) free(sig_vals);
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }

    uint32_t w = 0U;
    for (uint32_t k = start_seg; k < n; ++k) {
        if (cb->mlfi_seg_cmds[k] != VK_NULL_HANDLE) {
            cbs[w++] = cb->mlfi_seg_cmds[k];
        }
    }
    for (uint32_t i = mlfi_cb_idx + 1U; i < total_cbs; ++i) {
        VkCommandBuffer pc = si1->pCommandBuffers[i];
        cbs[w++] = pc;
        TrackedCommandBuffer *ocb = layer_find_cmd_buf(pc);
        if (mlfi_cb_has_active_post(ocb)) {
            cbs[w++] = ocb->split_cmd_post;
        }
    }

    for (uint32_t i = 0; i < si1->signalSemaphoreCount; ++i) {
        sigs[i] = si1->pSignalSemaphores[i];
        sig_vals[i] = (tsi1 && i < tsi1->signalSemaphoreValueCount && tsi1->pSignalSemaphoreValues)
                          ? tsi1->pSignalSemaphoreValues[i]
                          : 0ULL;
    }
    sigs[si1->signalSemaphoreCount] = tl_done;
    sig_vals[si1->signalSemaphoreCount] = done_pt;

    VkPipelineStageFlags w_stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    VkTimelineSemaphoreSubmitInfo ts;
    memset(&ts, 0, sizeof(ts));
    ts.waitSemaphoreValueCount = has_wait ? 1U : 0U;
    ts.pWaitSemaphoreValues = has_wait ? &wait_val : NULL;
    ts.signalSemaphoreValueCount = sig_cnt;
    ts.pSignalSemaphoreValues = sig_vals;

    VkSubmitInfo s_err;
    memset(&s_err, 0, sizeof(s_err));
    s_err.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    s_err.pNext = mlfi_chain_pnext_with_timeline(si1->pNext, tsi1, &ts);
    s_err.waitSemaphoreCount = has_wait ? 1U : 0U;
    s_err.pWaitSemaphores = has_wait ? &wait_sem : NULL;
    s_err.pWaitDstStageMask = has_wait ? &w_stage : NULL;
    s_err.commandBufferCount = w;
    s_err.pCommandBuffers = w ? cbs : NULL;
    s_err.signalSemaphoreCount = sig_cnt;
    s_err.pSignalSemaphores = sigs;

    VkResult res = dev->vt.QueueSubmit(queue, 1U, &s_err, caller_fence);
    if (cbs != cbs_stack) free(cbs);
    if (sigs != sigs_stack) free(sigs);
    if (sig_vals != vals_stack) free(sig_vals);
    return res;
}

/* Shared submit implementation (used for both QueueSubmit & QueueSubmit2) */
static VkResult mlfi_submit_chain_common(
    DeviceData *dev,
    VkQueue queue,
    uint32_t qf,
    const VkSubmitInfo *si1,
    const VkSubmitInfo2 *si2,
    uint32_t mlfi_cb_idx,
    TrackedCommandBuffer *cb,
    VkFence caller_fence)
{
    VkMlfiState *st = &dev->mlfi;
    uint32_t n = cb->reset.mlfi_split_count;
    uint32_t total_cbs = si2 ? si2->commandBufferInfoCount : si1->commandBufferCount;
    if (!st->lock_init || n == 0U || n > MLFI_MAX_SPLITS || mlfi_cb_idx >= total_cbs ||
        atomic_load_explicit(&st->quarantined, memory_order_acquire)) {
        return mlfi_submit_fallback_all_segments(dev, queue, si1, si2, mlfi_cb_idx, cb, caller_fence);
    }

    /*
     * Serialize timeline reservation + Step 0..n-1 GPU/ANE submits across all queues
     * under st->submit_lock so device-wide timeline points on tl_gpu_to_ane and
     * tl_ane_to_gpu are strictly monotonically submitted without interleaving.
     * Lock order is always submit_lock -> st->lock; timeline waits run outside st->lock.
     */
    pthread_mutex_lock(&st->submit_lock);
    if (atomic_load_explicit(&st->quarantined, memory_order_acquire)) {
        pthread_mutex_unlock(&st->submit_lock);
        return mlfi_submit_fallback_all_segments(dev, queue, si1, si2, mlfi_cb_idx, cb, caller_fence);
    }

    pthread_mutex_lock(&st->lock);
    if (!mlfi_ensure_pipelines_locked(dev) || !st->use_timeline) {
        pthread_mutex_unlock(&st->lock);
        pthread_mutex_unlock(&st->submit_lock);
        return mlfi_submit_fallback_all_segments(dev, queue, si1, si2, mlfi_cb_idx, cb, caller_fence);
    }
    pthread_mutex_unlock(&st->lock);

    if (!mlfi_ensure_cmd_pool_submit_locked(dev, qf)) {
        pthread_mutex_unlock(&st->submit_lock);
        return mlfi_submit_fallback_all_segments(dev, queue, si1, si2, mlfi_cb_idx, cb, caller_fence);
    }

    pthread_mutex_lock(&st->lock);
    VkMlfiProgramSlot *slots_used[MLFI_MAX_SPLITS];
    uint32_t banks_used[MLFI_MAX_SPLITS];
    for (uint32_t k = 0; k < n; ++k) {
        uint32_t sidx = cb->mlfi_splits[k].stage_idx;
        if (sidx >= FSR4_ANE_MLFI_STAGE_COUNT || !st->stages[sidx].loaded ||
            st->stages[sidx].wait_syncobj == 0U || st->stages[sidx].signal_syncobj == 0U ||
            st->stages[sidx].bank_count == 0U || st->stages[sidx].bank_count > MLFI_MAX_BANKS) {
            pthread_mutex_unlock(&st->lock);
            pthread_mutex_unlock(&st->submit_lock);
            return mlfi_submit_fallback_all_segments(dev, queue, si1, si2, mlfi_cb_idx, cb, caller_fence);
        }
        slots_used[k] = &st->stages[sidx];
    }

    for (uint32_t k = 0; k < n; ++k) {
        uint32_t b = slots_used[k]->next_bank % slots_used[k]->bank_count;
        if (!slots_used[k]->banks[b].valid) {
            pthread_mutex_unlock(&st->lock);
            pthread_mutex_unlock(&st->submit_lock);
            return mlfi_submit_fallback_all_segments(dev, queue, si1, si2, mlfi_cb_idx, cb, caller_fence);
        }
        banks_used[k] = b;
        slots_used[k]->next_bank = (b + 1U) % slots_used[k]->bank_count;
    }

    uint32_t fidx = st->next_frame_slot % MLFI_FRAME_SLOTS;
    st->next_frame_slot = (fidx + 1U) % MLFI_FRAME_SLOTS;
    VkMlfiFrameSlot *fs = &st->frame_slots[fidx];

    /* Collect pending frame-slot and bank completion points before releasing st->lock */
    uint64_t done_wait_pt = fs->slot_done_point;
    uint64_t bank_ane_wait_pt = 0ULL;
    for (uint32_t k = 0; k < n; ++k) {
        const VkMlfiBank *bk = &slots_used[k]->banks[banks_used[k]];
        if (bk->last_ane_point > bank_ane_wait_pt) {
            bank_ane_wait_pt = bk->last_ane_point;
        }
        if (bk->last_done_point > done_wait_pt) {
            done_wait_pt = bk->last_done_point;
        }
    }
    VkSemaphore tl_g2a = st->tl_gpu_to_ane;
    VkSemaphore tl_a2g = st->tl_ane_to_gpu;
    VkSemaphore tl_done = st->tl_slot_done;
    pthread_mutex_unlock(&st->lock);

    /* Wait for frame slot and selected ANE banks OUTSIDE st->lock (still under submit_lock) */
    if (!mlfi_wait_timelines_unlocked(dev, tl_done, done_wait_pt, tl_a2g, bank_ane_wait_pt)) {
        layer_log_err("MLFI: slot/bank timeline wait timeout (done_pt=%llu ane_pt=%llu); quarantining",
                      (unsigned long long)done_wait_pt, (unsigned long long)bank_ane_wait_pt);
        atomic_store_explicit(&st->quarantined, true, memory_order_release);
        pthread_mutex_unlock(&st->submit_lock);
        return mlfi_submit_fallback_all_segments(dev, queue, si1, si2, mlfi_cb_idx, cb, caller_fence);
    }

    pthread_mutex_lock(&st->lock);
    if (fs->slot_done_point <= done_wait_pt) {
        fs->slot_done_point = 0ULL;
    }
    for (uint32_t k = 0; k < n; ++k) {
        VkMlfiBank *bk = &slots_used[k]->banks[banks_used[k]];
        if (bk->last_ane_point <= bank_ane_wait_pt) {
            bk->last_ane_point = 0ULL;
        }
        if (bk->last_done_point <= done_wait_pt) {
            bk->last_done_point = 0ULL;
        }
    }

    /* Record all pack/unpack command buffers without mutating bk->in_foreign before submit */
    for (uint32_t k = 0; k < n; ++k) {
        const VkMlfiBank *bk = &slots_used[k]->banks[banks_used[k]];
        bool acquire_in_foreign = bk->in_foreign;
        for (uint32_t j = 0; j < k; ++j) {
            if (slots_used[j] == slots_used[k] && banks_used[j] == banks_used[k]) {
                acquire_in_foreign = true;
                break;
            }
        }
        bool is_last = (k + 1U == n);
        if (!mlfi_record_pack_unpack_pair(
                dev, qf, &cb->mlfi_splits[k], slots_used[k], bk, acquire_in_foreign,
                fs->ds_pack[k], fs->ds_unpack[k],
                fs->cmd_pack[k], fs->cmd_unpack[k],
                is_last)) {
            pthread_mutex_unlock(&st->lock);
            pthread_mutex_unlock(&st->submit_lock);
            return mlfi_submit_fallback_all_segments(dev, queue, si1, si2, mlfi_cb_idx, cb, caller_fence);
        }
    }

    /* Compute next timeline points; commit st->tl_seq after Step 0 and slot_done_point after final submit */
    uint64_t pt_base = st->tl_seq + 1ULL;
    uint64_t done_pt = st->tl_slot_seq + 1ULL;
    pthread_mutex_unlock(&st->lock);

    /* Extract wait/signal timeline values from si1 pNext */
    const VkTimelineSemaphoreSubmitInfo *tsi1 = NULL;
    if (si1) {
        const VkBaseInStructure *p = (const VkBaseInStructure *)si1->pNext;
        while (p) {
            if (p->sType == VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO) {
                tsi1 = (const VkTimelineSemaphoreSubmitInfo *)p;
                break;
            }
            p = p->pNext;
        }
    }

    uint32_t pre_extra = 0U;
    for (uint32_t i = 0; i < mlfi_cb_idx; ++i) {
        VkCommandBuffer pc = si2 ? si2->pCommandBufferInfos[i].commandBuffer : si1->pCommandBuffers[i];
        if (mlfi_cb_has_active_post(layer_find_cmd_buf(pc))) {
            pre_extra++;
        }
    }
    uint32_t post_cnt = 0U;
    for (uint32_t i = mlfi_cb_idx + 1U; i < total_cbs; ++i) {
        post_cnt++;
        VkCommandBuffer pc = si2 ? si2->pCommandBufferInfos[i].commandBuffer : si1->pCommandBuffers[i];
        if (mlfi_cb_has_active_post(layer_find_cmd_buf(pc))) {
            post_cnt++;
        }
    }

    /* --- Step 0: [caller pre_cbs..., cb->cmd, cmd_pack[0]] -> signal(tl_g2a, pt_base) --- */
    {
        uint32_t c_cnt = mlfi_cb_idx + pre_extra + 2U;
        VkResult res;
        if (si2) {
            VkCommandBufferSubmitInfo cbis_stack[64];
            VkCommandBufferSubmitInfo *cbis =
                (c_cnt <= 64U) ? cbis_stack
                               : (VkCommandBufferSubmitInfo *)malloc(
                                     (size_t)c_cnt * sizeof(VkCommandBufferSubmitInfo));
            if (!cbis) {
                pthread_mutex_unlock(&st->submit_lock);
                return VK_ERROR_OUT_OF_HOST_MEMORY;
            }
            uint32_t w = 0U;
            for (uint32_t i = 0; i < mlfi_cb_idx; ++i) {
                cbis[w++] = si2->pCommandBufferInfos[i];
                TrackedCommandBuffer *ocb =
                    layer_find_cmd_buf(si2->pCommandBufferInfos[i].commandBuffer);
                if (mlfi_cb_has_active_post(ocb)) {
                    memset(&cbis[w], 0, sizeof(cbis[w]));
                    cbis[w].sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
                    cbis[w].commandBuffer = ocb->split_cmd_post;
                    cbis[w].deviceMask = si2->pCommandBufferInfos[i].deviceMask;
                    w++;
                }
            }
            cbis[w++] = si2->pCommandBufferInfos[mlfi_cb_idx];
            memset(&cbis[w], 0, sizeof(cbis[w]));
            cbis[w].sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
            cbis[w].commandBuffer = fs->cmd_pack[0];
            cbis[w].deviceMask = si2->pCommandBufferInfos[mlfi_cb_idx].deviceMask;
            w++;

            VkSemaphoreSubmitInfo sig;
            memset(&sig, 0, sizeof(sig));
            sig.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
            sig.semaphore = tl_g2a;
            sig.value = pt_base;
            sig.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;

            VkSubmitInfo2 s0;
            memset(&s0, 0, sizeof(s0));
            s0.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
            s0.pNext = si2->pNext;
            s0.flags = si2->flags;
            s0.waitSemaphoreInfoCount = si2->waitSemaphoreInfoCount;
            s0.pWaitSemaphoreInfos = si2->pWaitSemaphoreInfos;
            s0.commandBufferInfoCount = w;
            s0.pCommandBufferInfos = cbis;
            s0.signalSemaphoreInfoCount = 1U;
            s0.pSignalSemaphoreInfos = &sig;
            res = dev->vt.QueueSubmit2(queue, 1U, &s0, VK_NULL_HANDLE);
            if (cbis != cbis_stack) free(cbis);
        } else {
            VkCommandBuffer cbs_stack[64];
            VkCommandBuffer *cbs =
                (c_cnt <= 64U) ? cbs_stack
                               : (VkCommandBuffer *)malloc((size_t)c_cnt * sizeof(VkCommandBuffer));
            if (!cbs) {
                pthread_mutex_unlock(&st->submit_lock);
                return VK_ERROR_OUT_OF_HOST_MEMORY;
            }
            uint32_t w = 0U;
            for (uint32_t i = 0; i < mlfi_cb_idx; ++i) {
                VkCommandBuffer pc = si1->pCommandBuffers[i];
                cbs[w++] = pc;
                TrackedCommandBuffer *ocb = layer_find_cmd_buf(pc);
                if (mlfi_cb_has_active_post(ocb)) {
                    cbs[w++] = ocb->split_cmd_post;
                }
            }
            cbs[w++] = cb->cmd;
            cbs[w++] = fs->cmd_pack[0];

            VkTimelineSemaphoreSubmitInfo ts;
            memset(&ts, 0, sizeof(ts));
            ts.waitSemaphoreValueCount = tsi1 ? tsi1->waitSemaphoreValueCount : 0U;
            ts.pWaitSemaphoreValues = tsi1 ? tsi1->pWaitSemaphoreValues : NULL;
            ts.signalSemaphoreValueCount = 1U;
            ts.pSignalSemaphoreValues = &pt_base;

            VkSubmitInfo s0;
            memset(&s0, 0, sizeof(s0));
            s0.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            s0.pNext = mlfi_chain_pnext_with_timeline(si1->pNext, tsi1, &ts);
            s0.waitSemaphoreCount = si1->waitSemaphoreCount;
            s0.pWaitSemaphores = si1->pWaitSemaphores;
            s0.pWaitDstStageMask = si1->pWaitDstStageMask;
            s0.commandBufferCount = w;
            s0.pCommandBuffers = cbs;
            s0.signalSemaphoreCount = 1U;
            s0.pSignalSemaphores = &tl_g2a;
            res = dev->vt.QueueSubmit(queue, 1U, &s0, VK_NULL_HANDLE);
            if (cbs != cbs_stack) free(cbs);
        }
        if (res != VK_SUCCESS) {
            /* Step 0 failed before consuming caller waits; slot_done_point remains 0 */
            pthread_mutex_unlock(&st->submit_lock);
            return res;
        }
    }

    /* Step 0 succeeded: commit reserved timeline range and bank 0 foreign ownership */
    pthread_mutex_lock(&st->lock);
    st->tl_seq = pt_base + (uint64_t)n - 1ULL;
    slots_used[0]->banks[banks_used[0]].in_foreign = true;
    pthread_mutex_unlock(&st->lock);

    /* --- Pipeline stages k = 0 .. n-1: ANE[k] -> GPU(unpack[k], seg[k], [pack[k+1]]) --- */
    for (uint32_t k = 0; k < n; ++k) {
        uint64_t pt = pt_base + (uint64_t)k;
        VkMlfiProgramSlot *ps = slots_used[k];
        int ane_err = ane_h16_exec_timeline(
            &ps->prog, banks_used[k], ps->wait_syncobj, pt, ps->signal_syncobj, pt);
        if (ane_err != 0) {
            layer_log_err("MLFI: H16_EXEC_TIMELINE failed stage=%s bank=%u err=%d; quarantining",
                          mlfi_stage_name(cb->mlfi_splits[k].stage_idx), banks_used[k], ane_err);
            atomic_store_explicit(&st->quarantined, true, memory_order_release);
            VkResult rec_res = mlfi_submit_recovery(
                dev, queue, si1, si2, tsi1, mlfi_cb_idx, cb, k,
                tl_g2a, pt, tl_done, done_pt, caller_fence);
            if (rec_res == VK_SUCCESS) {
                pthread_mutex_lock(&st->lock);
                st->tl_slot_seq = done_pt;
                fs->slot_done_point = done_pt;
                pthread_mutex_unlock(&st->lock);
            }
            pthread_mutex_unlock(&st->submit_lock);
            return rec_res;
        }

        /* Record bank completion point on tl_ane_to_gpu immediately after ANE accepts work */
        pthread_mutex_lock(&st->lock);
        ps->banks[banks_used[k]].last_ane_point = pt;
        pthread_mutex_unlock(&st->lock);

        bool is_last = (k + 1U == n);
        bool has_seg = (cb->mlfi_seg_cmds[k] != VK_NULL_HANDLE);
        uint32_t c_cnt = is_last ? (1U + (has_seg ? 1U : 0U) + post_cnt)
                                 : (2U + (has_seg ? 1U : 0U));

        VkResult res;
        bool alloc_failed = false;
        if (si2) {
            VkCommandBufferSubmitInfo cbis_stack[64];
            VkCommandBufferSubmitInfo *cbis =
                (c_cnt <= 64U) ? cbis_stack
                               : (VkCommandBufferSubmitInfo *)malloc(
                                     (size_t)c_cnt * sizeof(VkCommandBufferSubmitInfo));
            if (!cbis) {
                alloc_failed = true;
                res = VK_ERROR_OUT_OF_HOST_MEMORY;
            } else {
                uint32_t dev_mask = si2->pCommandBufferInfos[mlfi_cb_idx].deviceMask;
                uint32_t w = 0U;
                memset(&cbis[w], 0, sizeof(cbis[w]));
                cbis[w].sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
                cbis[w].commandBuffer = fs->cmd_unpack[k];
                cbis[w].deviceMask = dev_mask;
                w++;
                if (has_seg) {
                    memset(&cbis[w], 0, sizeof(cbis[w]));
                    cbis[w].sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
                    cbis[w].commandBuffer = cb->mlfi_seg_cmds[k];
                    cbis[w].deviceMask = dev_mask;
                    w++;
                }
                if (!is_last) {
                    memset(&cbis[w], 0, sizeof(cbis[w]));
                    cbis[w].sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
                    cbis[w].commandBuffer = fs->cmd_pack[k + 1U];
                    cbis[w].deviceMask = dev_mask;
                    w++;
                } else {
                    for (uint32_t i = mlfi_cb_idx + 1U; i < total_cbs; ++i) {
                        cbis[w++] = si2->pCommandBufferInfos[i];
                        TrackedCommandBuffer *ocb =
                            layer_find_cmd_buf(si2->pCommandBufferInfos[i].commandBuffer);
                        if (mlfi_cb_has_active_post(ocb)) {
                            memset(&cbis[w], 0, sizeof(cbis[w]));
                            cbis[w].sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
                            cbis[w].commandBuffer = ocb->split_cmd_post;
                            cbis[w].deviceMask = si2->pCommandBufferInfos[i].deviceMask;
                            w++;
                        }
                    }
                }

                VkSemaphoreSubmitInfo w_sem;
                memset(&w_sem, 0, sizeof(w_sem));
                w_sem.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
                w_sem.semaphore = tl_a2g;
                w_sem.value = pt;
                w_sem.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;

                if (!is_last) {
                    VkSemaphoreSubmitInfo s_sem;
                    memset(&s_sem, 0, sizeof(s_sem));
                    s_sem.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
                    s_sem.semaphore = tl_g2a;
                    s_sem.value = pt + 1ULL;
                    s_sem.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;

                    VkSubmitInfo2 sk;
                    memset(&sk, 0, sizeof(sk));
                    sk.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
                    sk.waitSemaphoreInfoCount = 1U;
                    sk.pWaitSemaphoreInfos = &w_sem;
                    sk.commandBufferInfoCount = w;
                    sk.pCommandBufferInfos = cbis;
                    sk.signalSemaphoreInfoCount = 1U;
                    sk.pSignalSemaphoreInfos = &s_sem;
                    res = dev->vt.QueueSubmit2(queue, 1U, &sk, VK_NULL_HANDLE);
                } else {
                    uint32_t sig_cnt = si2->signalSemaphoreInfoCount + 1U;
                    VkSemaphoreSubmitInfo sigs_stack[64];
                    VkSemaphoreSubmitInfo *sigs =
                        (sig_cnt <= 64U) ? sigs_stack
                                         : (VkSemaphoreSubmitInfo *)malloc(
                                               (size_t)sig_cnt * sizeof(VkSemaphoreSubmitInfo));
                    if (!sigs) {
                        alloc_failed = true;
                        res = VK_ERROR_OUT_OF_HOST_MEMORY;
                    } else {
                        for (uint32_t i = 0; i < si2->signalSemaphoreInfoCount; ++i) {
                            sigs[i] = si2->pSignalSemaphoreInfos[i];
                        }
                        memset(&sigs[si2->signalSemaphoreInfoCount], 0, sizeof(VkSemaphoreSubmitInfo));
                        sigs[si2->signalSemaphoreInfoCount].sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
                        sigs[si2->signalSemaphoreInfoCount].semaphore = tl_done;
                        sigs[si2->signalSemaphoreInfoCount].value = done_pt;
                        sigs[si2->signalSemaphoreInfoCount].stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;

                        VkSubmitInfo2 sk;
                        memset(&sk, 0, sizeof(sk));
                        sk.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
                        sk.pNext = si2->pNext;
                        sk.flags = si2->flags;
                        sk.waitSemaphoreInfoCount = 1U;
                        sk.pWaitSemaphoreInfos = &w_sem;
                        sk.commandBufferInfoCount = w;
                        sk.pCommandBufferInfos = cbis;
                        sk.signalSemaphoreInfoCount = sig_cnt;
                        sk.pSignalSemaphoreInfos = sigs;
                        res = dev->vt.QueueSubmit2(queue, 1U, &sk, caller_fence);
                        if (sigs != sigs_stack) free(sigs);
                    }
                }
                if (cbis != cbis_stack) free(cbis);
            }
        } else {
            VkCommandBuffer cbs_stack[64];
            VkCommandBuffer *cbs =
                (c_cnt <= 64U) ? cbs_stack
                               : (VkCommandBuffer *)malloc((size_t)c_cnt * sizeof(VkCommandBuffer));
            if (!cbs) {
                alloc_failed = true;
                res = VK_ERROR_OUT_OF_HOST_MEMORY;
            } else {
                uint32_t w = 0U;
                cbs[w++] = fs->cmd_unpack[k];
                if (has_seg) {
                    cbs[w++] = cb->mlfi_seg_cmds[k];
                }
                if (!is_last) {
                    cbs[w++] = fs->cmd_pack[k + 1U];
                } else {
                    for (uint32_t i = mlfi_cb_idx + 1U; i < total_cbs; ++i) {
                        VkCommandBuffer pc = si1->pCommandBuffers[i];
                        cbs[w++] = pc;
                        TrackedCommandBuffer *ocb = layer_find_cmd_buf(pc);
                        if (mlfi_cb_has_active_post(ocb)) {
                            cbs[w++] = ocb->split_cmd_post;
                        }
                    }
                }

                VkPipelineStageFlags w_stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
                if (!is_last) {
                    uint64_t next_pt = pt + 1ULL;
                    VkTimelineSemaphoreSubmitInfo ts;
                    memset(&ts, 0, sizeof(ts));
                    ts.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
                    ts.waitSemaphoreValueCount = 1U;
                    ts.pWaitSemaphoreValues = &pt;
                    ts.signalSemaphoreValueCount = 1U;
                    ts.pSignalSemaphoreValues = &next_pt;

                    VkSubmitInfo sk;
                    memset(&sk, 0, sizeof(sk));
                    sk.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
                    sk.pNext = &ts;
                    sk.waitSemaphoreCount = 1U;
                    sk.pWaitSemaphores = &tl_a2g;
                    sk.pWaitDstStageMask = &w_stage;
                    sk.commandBufferCount = w;
                    sk.pCommandBuffers = cbs;
                    sk.signalSemaphoreCount = 1U;
                    sk.pSignalSemaphores = &tl_g2a;
                    res = dev->vt.QueueSubmit(queue, 1U, &sk, VK_NULL_HANDLE);
                } else {
                    uint32_t sig_cnt = si1->signalSemaphoreCount + 1U;
                    VkSemaphore sigs_stack[64];
                    uint64_t vals_stack[64];
                    VkSemaphore *sigs =
                        (sig_cnt <= 64U) ? sigs_stack
                                         : (VkSemaphore *)malloc((size_t)sig_cnt * sizeof(VkSemaphore));
                    uint64_t *sig_vals =
                        (sig_cnt <= 64U) ? vals_stack
                                         : (uint64_t *)malloc((size_t)sig_cnt * sizeof(uint64_t));
                    if (!sigs || !sig_vals) {
                        if (sigs && sigs != sigs_stack) free(sigs);
                        if (sig_vals && sig_vals != vals_stack) free(sig_vals);
                        alloc_failed = true;
                        res = VK_ERROR_OUT_OF_HOST_MEMORY;
                    } else {
                        for (uint32_t i = 0; i < si1->signalSemaphoreCount; ++i) {
                            sigs[i] = si1->pSignalSemaphores[i];
                            sig_vals[i] =
                                (tsi1 && i < tsi1->signalSemaphoreValueCount && tsi1->pSignalSemaphoreValues)
                                    ? tsi1->pSignalSemaphoreValues[i]
                                    : 0ULL;
                        }
                        sigs[si1->signalSemaphoreCount] = tl_done;
                        sig_vals[si1->signalSemaphoreCount] = done_pt;

                        VkTimelineSemaphoreSubmitInfo ts;
                        memset(&ts, 0, sizeof(ts));
                        ts.waitSemaphoreValueCount = 1U;
                        ts.pWaitSemaphoreValues = &pt;
                        ts.signalSemaphoreValueCount = sig_cnt;
                        ts.pSignalSemaphoreValues = sig_vals;

                        VkSubmitInfo sk;
                        memset(&sk, 0, sizeof(sk));
                        sk.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
                        sk.pNext = mlfi_chain_pnext_with_timeline(si1->pNext, tsi1, &ts);
                        sk.waitSemaphoreCount = 1U;
                        sk.pWaitSemaphores = &tl_a2g;
                        sk.pWaitDstStageMask = &w_stage;
                        sk.commandBufferCount = w;
                        sk.pCommandBuffers = cbs;
                        sk.signalSemaphoreCount = sig_cnt;
                        sk.pSignalSemaphores = sigs;
                        res = dev->vt.QueueSubmit(queue, 1U, &sk, caller_fence);
                        if (sigs != sigs_stack) free(sigs);
                        if (sig_vals != vals_stack) free(sig_vals);
                    }
                }
                if (cbs != cbs_stack) free(cbs);
            }
        }

        if (res != VK_SUCCESS) {
            layer_log_err("MLFI: GPU submit failed stage=%s (res=%d); quarantining",
                          mlfi_stage_name(cb->mlfi_splits[k].stage_idx), (int)res);
            atomic_store_explicit(&st->quarantined, true, memory_order_release);
            if (!is_last || alloc_failed) {
                VkResult rec_res = mlfi_submit_recovery(
                    dev, queue, si1, si2, tsi1, mlfi_cb_idx, cb, k,
                    tl_a2g, pt, tl_done, done_pt, caller_fence);
                if (rec_res == VK_SUCCESS) {
                    pthread_mutex_lock(&st->lock);
                    st->tl_slot_seq = done_pt;
                    fs->slot_done_point = done_pt;
                    pthread_mutex_unlock(&st->lock);
                }
                pthread_mutex_unlock(&st->submit_lock);
                return rec_res;
            }
            pthread_mutex_unlock(&st->submit_lock);
            return res;
        }

        if (!is_last) {
            pthread_mutex_lock(&st->lock);
            slots_used[k + 1U]->banks[banks_used[k + 1U]].in_foreign = true;
            pthread_mutex_unlock(&st->lock);
        } else {
            pthread_mutex_lock(&st->lock);
            st->tl_slot_seq = done_pt;
            fs->slot_done_point = done_pt;
            for (uint32_t j = 0; j < n; ++j) {
                slots_used[j]->banks[banks_used[j]].last_done_point = done_pt;
            }
            pthread_mutex_unlock(&st->lock);
        }
    }

    pthread_mutex_unlock(&st->submit_lock);
    return VK_SUCCESS;
}

VkResult vk_mlfi_submit_one(
    DeviceData *dev,
    VkQueue queue,
    uint32_t queue_family_index,
    const VkSubmitInfo *si,
    uint32_t mlfi_cb_idx,
    TrackedCommandBuffer *cb,
    VkFence caller_fence)
{
    return mlfi_submit_chain_common(dev, queue, queue_family_index, si, NULL, mlfi_cb_idx, cb, caller_fence);
}

VkResult vk_mlfi_submit2_one(
    DeviceData *dev,
    VkQueue queue,
    uint32_t queue_family_index,
    const VkSubmitInfo2 *si,
    uint32_t mlfi_cb_idx,
    TrackedCommandBuffer *cb,
    VkFence caller_fence)
{
    return mlfi_submit_chain_common(dev, queue, queue_family_index, NULL, si, mlfi_cb_idx, cb, caller_fence);
}
