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
    return dev->vt.CreateSemaphore(dev->device, &sci, NULL, out_sem) == VK_SUCCESS;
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
        if (!bk->valid) continue;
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

void vk_mlfi_init(DeviceData *dev) {
    memset(&dev->mlfi, 0, sizeof(dev->mlfi));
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
    pthread_mutex_lock(&st->lock);
    for (uint32_t s = 0; s < FSR4_ANE_MLFI_STAGE_COUNT; ++s) {
        mlfi_unload_slot_locked(dev, &st->stages[s]);
    }
    if (st->tl_gpu_to_ane != VK_NULL_HANDLE && dev->vt.DestroySemaphore)
        dev->vt.DestroySemaphore(dev->device, st->tl_gpu_to_ane, NULL);
    if (st->tl_ane_to_gpu != VK_NULL_HANDLE && dev->vt.DestroySemaphore)
        dev->vt.DestroySemaphore(dev->device, st->tl_ane_to_gpu, NULL);
    if (st->tl_slot_done != VK_NULL_HANDLE && dev->vt.DestroySemaphore)
        dev->vt.DestroySemaphore(dev->device, st->tl_slot_done, NULL);
    for (uint32_t f = 0; f < MLFI_FRAME_SLOTS; ++f) {
        if (st->frame_slots[f].recycle_fence != VK_NULL_HANDLE && dev->vt.DestroyFence)
            dev->vt.DestroyFence(dev->device, st->frame_slots[f].recycle_fence, NULL);
    }
    if (st->cmd_pool != VK_NULL_HANDLE && dev->vt.DestroyCommandPool)
        dev->vt.DestroyCommandPool(dev->device, st->cmd_pool, NULL);
    if (st->pipe_stageB_pack != VK_NULL_HANDLE && dev->vt.DestroyPipeline)
        dev->vt.DestroyPipeline(dev->device, st->pipe_stageB_pack, NULL);
    if (st->pl_stageB_pack != VK_NULL_HANDLE && dev->vt.DestroyPipelineLayout)
        dev->vt.DestroyPipelineLayout(dev->device, st->pl_stageB_pack, NULL);
    if (st->pipe_stageB_unpack != VK_NULL_HANDLE && dev->vt.DestroyPipeline)
        dev->vt.DestroyPipeline(dev->device, st->pipe_stageB_unpack, NULL);
    if (st->pl_stageB_unpack != VK_NULL_HANDLE && dev->vt.DestroyPipelineLayout)
        dev->vt.DestroyPipelineLayout(dev->device, st->pl_stageB_unpack, NULL);
    if (st->pipe_tiled16 != VK_NULL_HANDLE && dev->vt.DestroyPipeline)
        dev->vt.DestroyPipeline(dev->device, st->pipe_tiled16, NULL);
    if (st->pl_tiled16 != VK_NULL_HANDLE && dev->vt.DestroyPipelineLayout)
        dev->vt.DestroyPipelineLayout(dev->device, st->pl_tiled16, NULL);
    if (st->desc_pool != VK_NULL_HANDLE && dev->vt.DestroyDescriptorPool)
        dev->vt.DestroyDescriptorPool(dev->device, st->desc_pool, NULL);
    if (st->dsl_ssbo2 != VK_NULL_HANDLE && dev->vt.DestroyDescriptorSetLayout)
        dev->vt.DestroyDescriptorSetLayout(dev->device, st->dsl_ssbo2, NULL);
    pthread_mutex_unlock(&st->lock);
    pthread_mutex_destroy(&st->lock);
    memset(st, 0, sizeof(*st));
}

static bool mlfi_ensure_pipelines_locked(DeviceData *dev) {
    VkMlfiState *st = &dev->mlfi;
    if (st->pipelines_ready) {
        return true;
    }
    if (!dev->vt.CreateDescriptorSetLayout || !dev->vt.CreateDescriptorPool ||
        !dev->vt.AllocateDescriptorSets || !dev->vt.CreatePipelineLayout ||
        !dev->vt.CreateShaderModule || !dev->vt.CreateComputePipelines ||
        !dev->vt.CreateSemaphore || !dev->vt.CreateFence) {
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
        return false;
    }

    if (!mlfi_create_pipe(dev, st->dsl_ssbo2, mlfi_stageB_pack_spv_words, mlfi_stageB_pack_spv_size,
                          (uint32_t)sizeof(MlfiStageBPackPC), &st->pl_stageB_pack, &st->pipe_stageB_pack) ||
        !mlfi_create_pipe(dev, st->dsl_ssbo2, mlfi_stageB_unpack_softmax_spv_words, mlfi_stageB_unpack_softmax_spv_size,
                          (uint32_t)sizeof(MlfiStageBUnpackPC), &st->pl_stageB_unpack, &st->pipe_stageB_unpack) ||
        !mlfi_create_pipe(dev, st->dsl_ssbo2, mlfi_tiled16_copy_spv_words, mlfi_tiled16_copy_spv_size,
                          (uint32_t)sizeof(MlfiTiled16PC), &st->pl_tiled16, &st->pipe_tiled16)) {
        layer_log_err("MLFI: failed to create pack/unpack compute pipelines");
        return false;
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
        return false;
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
            return false;
        }
        for (uint32_t k = 0; k < MLFI_MAX_SPLITS; ++k) {
            st->frame_slots[f].ds_pack[k] = sets[k * 2U + 0U];
            st->frame_slots[f].ds_unpack[k] = sets[k * 2U + 1U];
        }
        VkFenceCreateInfo fci;
        memset(&fci, 0, sizeof(fci));
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        if (dev->vt.CreateFence(dev->device, &fci, NULL, &st->frame_slots[f].recycle_fence) != VK_SUCCESS) {
            return false;
        }
    }

    if (dev->opaque_timeline_supported && dev->vt.GetSemaphoreFdKHR) {
        if (mlfi_create_timeline_sem(dev, true, &st->tl_gpu_to_ane) &&
            mlfi_create_timeline_sem(dev, true, &st->tl_ane_to_gpu) &&
            mlfi_create_timeline_sem(dev, false, &st->tl_slot_done)) {
            st->use_timeline = true;
        }
    }

    st->pipelines_ready = true;
    return true;
}

static bool mlfi_ensure_cmd_pool_locked(DeviceData *dev, uint32_t qf) {
    VkMlfiState *st = &dev->mlfi;
    if (st->cmd_pool != VK_NULL_HANDLE && st->cmd_pool_qf == qf) {
        return true;
    }
    if (st->cmd_pool != VK_NULL_HANDLE) {
        if (dev->vt.DeviceWaitIdle) dev->vt.DeviceWaitIdle(dev->device);
        dev->vt.DestroyCommandPool(dev->device, st->cmd_pool, NULL);
        st->cmd_pool = VK_NULL_HANDLE;
    }
    VkCommandPoolCreateInfo cpci;
    memset(&cpci, 0, sizeof(cpci));
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = qf;
    if (dev->vt.CreateCommandPool(dev->device, &cpci, NULL, &st->cmd_pool) != VK_SUCCESS) {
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
            return false;
        }
        for (uint32_t k = 0; k < MLFI_MAX_SPLITS; ++k) {
            st->frame_slots[f].cmd_pack[k] = cmds[k * 2U + 0U];
            st->frame_slots[f].cmd_unpack[k] = cmds[k * 2U + 1U];
        }
    }
    st->cmd_pool_qf = qf;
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
    if (atomic_load_explicit(&dev->mlfi.quarantined, memory_order_acquire)) {
        return false;
    }
    uint32_t s = hdr->mode;
    if (s >= FSR4_ANE_MLFI_STAGE_COUNT) {
        return false;
    }

    VkMlfiState *st = &dev->mlfi;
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

    char hwx_path[512];
    if (!mlfi_resolve_hwx_path(dev, s, geom, hwx_path, sizeof(hwx_path))) {
        layer_log_warn("MLFI: missing cached HWX '%s'; passthrough", hwx_path);
        pthread_mutex_unlock(&st->lock);
        return false;
    }

    if (ps->loaded) {
        if (dev->vt.DeviceWaitIdle) dev->vt.DeviceWaitIdle(dev->device);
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
        return false;
    }

    ps->bank_count = (ps->prog.bank_count > MLFI_MAX_BANKS) ? MLFI_MAX_BANKS : ps->prog.bank_count;
    if (ps->bank_count == 0U) ps->bank_count = 1U;

    bool ok = true;
    for (uint32_t b = 0; b < ps->bank_count; ++b) {
        int in_fd = ane_h16_export_dmabuf_bank(&ps->prog, b, (uint32_t)ps->prog.in_surface_index, true);
        int out_fd = ane_h16_export_dmabuf_bank(&ps->prog, b, (uint32_t)ps->prog.out_surface_index, false);
        if (in_fd < 0 || out_fd < 0) {
            if (in_fd >= 0) close(in_fd);
            if (out_fd >= 0) close(out_fd);
            ok = false;
            break;
        }
        VkMlfiBank *bk = &ps->banks[b];
        if (!mlfi_import_dmabuf(dev, in_fd, ps->prog.in_surface_size, &bk->in_buf, &bk->in_mem, &bk->in_size) ||
            !mlfi_import_dmabuf(dev, out_fd, ps->prog.out_surface_size, &bk->out_buf, &bk->out_mem, &bk->out_size)) {
            ok = false;
            break;
        }
        bk->valid = true;
        bk->in_foreign = false;
        bk->last_ane_point = 0ULL;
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
    const AneHwxSurfaceLayout *li = &ps->prog.surfaces[ps->prog.in_surface_index].layout;
    const AneHwxSurfaceLayout *lo = &ps->prog.surfaces[ps->prog.out_surface_index].layout;
    uint64_t in_r = (li->valid && li->row_stride_bytes) ? li->row_stride_bytes : geom->row_stride_bytes;
    uint64_t in_p = (li->valid && li->plane_stride_bytes) ? li->plane_stride_bytes : geom->plane_stride_bytes;
    uint64_t out_r = (lo->valid && lo->row_stride_bytes) ? lo->row_stride_bytes : geom->row_stride_bytes;
    uint64_t out_p = (lo->valid && lo->plane_stride_bytes) ? lo->plane_stride_bytes : geom->plane_stride_bytes;
    *out_in_row_u32 = (uint32_t)(in_r / 4ULL);
    *out_in_plane_u32 = (uint32_t)(in_p / 4ULL);
    *out_out_row_u32 = (uint32_t)(out_r / 4ULL);
    *out_out_plane_u32 = (uint32_t)(out_p / 4ULL);
}

static bool mlfi_record_pack_unpack_pair(
    DeviceData *dev,
    uint32_t qf,
    const MlfiCmdSplit *sp,
    VkMlfiProgramSlot *ps,
    VkMlfiBank *bk,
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
    if (bk->in_foreign) {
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
        uint32_t gx = ((pc.ane_w / 2U) + 15U) / 16U;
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
        uint32_t gx = ((pc.w / 2U) + 7U) / 8U;
        uint32_t gy = (pc.h + 7U) / 8U;
        dev->vt.CmdDispatch(cmd_pack, gx, gy, pc.c_tiles);
    }

    mlfi_emit_foreign_barrier(dev, cmd_pack, bk->in_buf, bk->in_size,
                              qf, VK_QUEUE_FAMILY_FOREIGN_EXT, VK_ACCESS_SHADER_WRITE_BIT, 0U);
    bk->in_foreign = true;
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
        uint32_t want_cols = pc.ane_w + 34U;
        pc.clear_bx_end = (want_cols < max_cols) ? want_cols : max_cols;
        pc.clear_by_end = pc.ane_h + 2U;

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

static bool mlfi_wait_frame_slot(DeviceData *dev, VkMlfiFrameSlot *fs) {
    VkMlfiState *st = &dev->mlfi;
    if (st->use_timeline && st->tl_slot_done != VK_NULL_HANDLE && fs->slot_done_point > 0ULL &&
        dev->vt.WaitSemaphores) {
        VkSemaphoreWaitInfo wi;
        memset(&wi, 0, sizeof(wi));
        wi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
        wi.semaphoreCount = 1U;
        wi.pSemaphores = &st->tl_slot_done;
        wi.pValues = &fs->slot_done_point;
        uint64_t timeout_ns = (uint64_t)dev->timeout_ms * 1000000ULL;
        if (dev->vt.WaitSemaphores(dev->device, &wi, timeout_ns) != VK_SUCCESS) {
            return false;
        }
        fs->slot_done_point = 0ULL;
    } else if (fs->recycle_fence_pending && dev->vt.WaitForFences && dev->vt.ResetFences) {
        uint64_t timeout_ns = (uint64_t)dev->timeout_ms * 1000000ULL;
        if (dev->vt.WaitForFences(dev->device, 1U, &fs->recycle_fence, VK_TRUE, timeout_ns) != VK_SUCCESS) {
            return false;
        }
        dev->vt.ResetFences(dev->device, 1U, &fs->recycle_fence);
        fs->recycle_fence_pending = false;
    }
    return true;
}

/* Shared submit implementation via QueueSubmit2 (used for both QueueSubmit & QueueSubmit2!) */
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
    if (n == 0U || n > MLFI_MAX_SPLITS ||
        atomic_load_explicit(&st->quarantined, memory_order_acquire)) {
        if (si2) return dev->vt.QueueSubmit2(queue, 1U, si2, caller_fence);
        return dev->vt.QueueSubmit(queue, 1U, si1, caller_fence);
    }

    pthread_mutex_lock(&st->lock);
    if (!st->use_timeline || !mlfi_ensure_pipelines_locked(dev) || !mlfi_ensure_cmd_pool_locked(dev, qf)) {
        pthread_mutex_unlock(&st->lock);
        if (si2) return dev->vt.QueueSubmit2(queue, 1U, si2, caller_fence);
        return dev->vt.QueueSubmit(queue, 1U, si1, caller_fence);
    }

    VkMlfiProgramSlot *slots_used[MLFI_MAX_SPLITS];
    uint32_t banks_used[MLFI_MAX_SPLITS];
    for (uint32_t k = 0; k < n; ++k) {
        uint32_t sidx = cb->mlfi_splits[k].stage_idx;
        if (sidx >= FSR4_ANE_MLFI_STAGE_COUNT || !st->stages[sidx].loaded ||
            st->stages[sidx].wait_syncobj == 0U || st->stages[sidx].signal_syncobj == 0U) {
            pthread_mutex_unlock(&st->lock);
            if (si2) return dev->vt.QueueSubmit2(queue, 1U, si2, caller_fence);
            return dev->vt.QueueSubmit(queue, 1U, si1, caller_fence);
        }
        slots_used[k] = &st->stages[sidx];
        banks_used[k] = slots_used[k]->next_bank % slots_used[k]->bank_count;
        slots_used[k]->next_bank = (banks_used[k] + 1U) % slots_used[k]->bank_count;
    }

    uint32_t fidx = st->next_frame_slot % MLFI_FRAME_SLOTS;
    st->next_frame_slot = (fidx + 1U) % MLFI_FRAME_SLOTS;
    VkMlfiFrameSlot *fs = &st->frame_slots[fidx];

    /* Wait for frame slot outside lock if pending */
    pthread_mutex_unlock(&st->lock);
    if (!mlfi_wait_frame_slot(dev, fs)) {
        layer_log_err("MLFI: frame slot wait timeout; quarantining MLFI");
        atomic_store_explicit(&st->quarantined, true, memory_order_release);
        if (si2) return dev->vt.QueueSubmit2(queue, 1U, si2, caller_fence);
        return dev->vt.QueueSubmit(queue, 1U, si1, caller_fence);
    }
    pthread_mutex_lock(&st->lock);

    /* Record all pack/unpack command buffers for the chain */
    for (uint32_t k = 0; k < n; ++k) {
        VkMlfiBank *bk = &slots_used[k]->banks[banks_used[k]];
        bool is_last = (k + 1U == n);
        if (!mlfi_record_pack_unpack_pair(
                dev, qf, &cb->mlfi_splits[k], slots_used[k], bk,
                fs->ds_pack[k], fs->ds_unpack[k],
                fs->cmd_pack[k], fs->cmd_unpack[k],
                is_last)) {
            pthread_mutex_unlock(&st->lock);
            if (si2) return dev->vt.QueueSubmit2(queue, 1U, si2, caller_fence);
            return dev->vt.QueueSubmit(queue, 1U, si1, caller_fence);
        }
    }

    /* Reserve timeline points [pt_base .. pt_base + n - 1] */
    uint64_t pt_base = st->tl_seq + 1ULL;
    st->tl_seq += (uint64_t)n;
    uint64_t done_pt = ++st->tl_slot_seq;
    fs->slot_done_point = done_pt;
    VkSemaphore tl_g2a = st->tl_gpu_to_ane;
    VkSemaphore tl_a2g = st->tl_ane_to_gpu;
    VkSemaphore tl_done = st->tl_slot_done;
    pthread_mutex_unlock(&st->lock);

    /* Extract caller prefix/suffix command buffers & wait/signal semaphores */
    uint32_t total_cbs = si2 ? si2->commandBufferInfoCount : si1->commandBufferCount;
    uint32_t n_pre = mlfi_cb_idx;
    uint32_t n_post = (total_cbs > mlfi_cb_idx + 1U) ? (total_cbs - mlfi_cb_idx - 1U) : 0U;

    /* Helper to extract wait/signal timeline values from si1 pNext */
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

    /* --- Step 0: [caller pre_cbs..., cb->cmd, cmd_pack[0]] -> signal(tl_g2a, pt_base) --- */
    {
        uint32_t c_cnt = n_pre + 2U;
        VkCommandBuffer cbs_stack[64];
        VkCommandBuffer *cbs = (c_cnt <= 64U) ? cbs_stack
                                              : (VkCommandBuffer *)malloc((size_t)c_cnt * sizeof(VkCommandBuffer));
        if (!cbs) return VK_ERROR_OUT_OF_HOST_MEMORY;
        for (uint32_t i = 0; i < n_pre; ++i) {
            cbs[i] = si2 ? si2->pCommandBufferInfos[i].commandBuffer : si1->pCommandBuffers[i];
        }
        cbs[n_pre + 0U] = cb->cmd;
        cbs[n_pre + 1U] = fs->cmd_pack[0];

        VkResult res;
        if (si2) {
            VkCommandBufferSubmitInfo cbis_stack[64];
            VkCommandBufferSubmitInfo *cbis = (c_cnt <= 64U) ? cbis_stack
                : (VkCommandBufferSubmitInfo *)malloc((size_t)c_cnt * sizeof(VkCommandBufferSubmitInfo));
            if (!cbis) { if (cbs != cbs_stack) free(cbs); return VK_ERROR_OUT_OF_HOST_MEMORY; }
            for (uint32_t i = 0; i < c_cnt; ++i) {
                memset(&cbis[i], 0, sizeof(cbis[i]));
                cbis[i].sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
                cbis[i].commandBuffer = cbs[i];
            }
            VkSemaphoreSubmitInfo sig;
            memset(&sig, 0, sizeof(sig));
            sig.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
            sig.semaphore = tl_g2a;
            sig.value = pt_base;
            sig.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;

            VkSubmitInfo2 s0;
            memset(&s0, 0, sizeof(s0));
            s0.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
            s0.waitSemaphoreInfoCount = si2->waitSemaphoreInfoCount;
            s0.pWaitSemaphoreInfos = si2->pWaitSemaphoreInfos;
            s0.commandBufferInfoCount = c_cnt;
            s0.pCommandBufferInfos = cbis;
            s0.signalSemaphoreInfoCount = 1U;
            s0.pSignalSemaphoreInfos = &sig;
            res = dev->vt.QueueSubmit2(queue, 1U, &s0, VK_NULL_HANDLE);
            if (cbis != cbis_stack) free(cbis);
        } else {
            VkTimelineSemaphoreSubmitInfo ts;
            memset(&ts, 0, sizeof(ts));
            ts.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
            ts.waitSemaphoreValueCount = tsi1 ? tsi1->waitSemaphoreValueCount : 0U;
            ts.pWaitSemaphoreValues = tsi1 ? tsi1->pWaitSemaphoreValues : NULL;
            ts.signalSemaphoreValueCount = 1U;
            ts.pSignalSemaphoreValues = &pt_base;

            VkSubmitInfo s0;
            memset(&s0, 0, sizeof(s0));
            s0.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            s0.pNext = &ts;
            s0.waitSemaphoreCount = si1->waitSemaphoreCount;
            s0.pWaitSemaphores = si1->pWaitSemaphores;
            s0.pWaitDstStageMask = si1->pWaitDstStageMask;
            s0.commandBufferCount = c_cnt;
            s0.pCommandBuffers = cbs;
            s0.signalSemaphoreCount = 1U;
            s0.pSignalSemaphores = &tl_g2a;
            res = dev->vt.QueueSubmit(queue, 1U, &s0, VK_NULL_HANDLE);
        }
        if (cbs != cbs_stack) free(cbs);
        if (res != VK_SUCCESS) {
            return res;
        }
    }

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
            return VK_ERROR_DEVICE_LOST;
        }

        bool is_last = (k + 1U == n);
        uint32_t c_cnt = is_last ? (2U + n_post) : 3U;
        VkCommandBuffer cbs_stack[64];
        VkCommandBuffer *cbs = (c_cnt <= 64U) ? cbs_stack
                                              : (VkCommandBuffer *)malloc((size_t)c_cnt * sizeof(VkCommandBuffer));
        if (!cbs) return VK_ERROR_OUT_OF_HOST_MEMORY;
        cbs[0] = fs->cmd_unpack[k];
        cbs[1] = cb->mlfi_seg_cmds[k];
        if (!is_last) {
            cbs[2] = fs->cmd_pack[k + 1U];
        } else {
            for (uint32_t i = 0; i < n_post; ++i) {
                cbs[2U + i] = si2 ? si2->pCommandBufferInfos[mlfi_cb_idx + 1U + i].commandBuffer
                                  : si1->pCommandBuffers[mlfi_cb_idx + 1U + i];
            }
        }

        VkResult res;
        if (si2) {
            VkCommandBufferSubmitInfo cbis_stack[64];
            VkCommandBufferSubmitInfo *cbis = (c_cnt <= 64U) ? cbis_stack
                : (VkCommandBufferSubmitInfo *)malloc((size_t)c_cnt * sizeof(VkCommandBufferSubmitInfo));
            if (!cbis) { if (cbs != cbs_stack) free(cbs); return VK_ERROR_OUT_OF_HOST_MEMORY; }
            for (uint32_t i = 0; i < c_cnt; ++i) {
                memset(&cbis[i], 0, sizeof(cbis[i]));
                cbis[i].sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
                cbis[i].commandBuffer = cbs[i];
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
                sk.commandBufferInfoCount = c_cnt;
                sk.pCommandBufferInfos = cbis;
                sk.signalSemaphoreInfoCount = 1U;
                sk.pSignalSemaphoreInfos = &s_sem;
                res = dev->vt.QueueSubmit2(queue, 1U, &sk, VK_NULL_HANDLE);
            } else {
                uint32_t sig_cnt = si2->signalSemaphoreInfoCount + 1U;
                VkSemaphoreSubmitInfo sigs_stack[64];
                VkSemaphoreSubmitInfo *sigs = (sig_cnt <= 64U) ? sigs_stack
                    : (VkSemaphoreSubmitInfo *)malloc((size_t)sig_cnt * sizeof(VkSemaphoreSubmitInfo));
                if (!sigs) {
                    if (cbis != cbis_stack) free(cbis);
                    if (cbs != cbs_stack) free(cbs);
                    return VK_ERROR_OUT_OF_HOST_MEMORY;
                }
                for (uint32_t i = 0; i < si2->signalSemaphoreInfoCount; ++i) sigs[i] = si2->pSignalSemaphoreInfos[i];
                memset(&sigs[si2->signalSemaphoreInfoCount], 0, sizeof(VkSemaphoreSubmitInfo));
                sigs[si2->signalSemaphoreInfoCount].sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
                sigs[si2->signalSemaphoreInfoCount].semaphore = tl_done;
                sigs[si2->signalSemaphoreInfoCount].value = done_pt;
                sigs[si2->signalSemaphoreInfoCount].stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;

                VkSubmitInfo2 sk;
                memset(&sk, 0, sizeof(sk));
                sk.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
                sk.waitSemaphoreInfoCount = 1U;
                sk.pWaitSemaphoreInfos = &w_sem;
                sk.commandBufferInfoCount = c_cnt;
                sk.pCommandBufferInfos = cbis;
                sk.signalSemaphoreInfoCount = sig_cnt;
                sk.pSignalSemaphoreInfos = sigs;
                res = dev->vt.QueueSubmit2(queue, 1U, &sk, caller_fence);
                if (sigs != sigs_stack) free(sigs);
            }
            if (cbis != cbis_stack) free(cbis);
        } else {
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
                sk.commandBufferCount = c_cnt;
                sk.pCommandBuffers = cbs;
                sk.signalSemaphoreCount = 1U;
                sk.pSignalSemaphores = &tl_g2a;
                res = dev->vt.QueueSubmit(queue, 1U, &sk, VK_NULL_HANDLE);
            } else {
                uint32_t sig_cnt = si1->signalSemaphoreCount + 1U;
                VkSemaphore sigs_stack[64];
                uint64_t vals_stack[64];
                VkSemaphore *sigs = (sig_cnt <= 64U) ? sigs_stack
                    : (VkSemaphore *)malloc((size_t)sig_cnt * sizeof(VkSemaphore));
                uint64_t *sig_vals = (sig_cnt <= 64U) ? vals_stack
                    : (uint64_t *)malloc((size_t)sig_cnt * sizeof(uint64_t));
                if (!sigs || !sig_vals) {
                    if (sigs && sigs != sigs_stack) free(sigs);
                    if (sig_vals && sig_vals != vals_stack) free(sig_vals);
                    if (cbs != cbs_stack) free(cbs);
                    return VK_ERROR_OUT_OF_HOST_MEMORY;
                }
                for (uint32_t i = 0; i < si1->signalSemaphoreCount; ++i) {
                    sigs[i] = si1->pSignalSemaphores[i];
                    sig_vals[i] = (tsi1 && i < tsi1->signalSemaphoreValueCount) ? tsi1->pSignalSemaphoreValues[i] : 0ULL;
                }
                sigs[si1->signalSemaphoreCount] = tl_done;
                sig_vals[si1->signalSemaphoreCount] = done_pt;

                VkTimelineSemaphoreSubmitInfo ts;
                memset(&ts, 0, sizeof(ts));
                ts.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
                ts.waitSemaphoreValueCount = 1U;
                ts.pWaitSemaphoreValues = &pt;
                ts.signalSemaphoreValueCount = sig_cnt;
                ts.pSignalSemaphoreValues = sig_vals;

                VkSubmitInfo sk;
                memset(&sk, 0, sizeof(sk));
                sk.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
                sk.pNext = &ts;
                sk.waitSemaphoreCount = 1U;
                sk.pWaitSemaphores = &tl_a2g;
                sk.pWaitDstStageMask = &w_stage;
                sk.commandBufferCount = c_cnt;
                sk.pCommandBuffers = cbs;
                sk.signalSemaphoreCount = sig_cnt;
                sk.pSignalSemaphores = sigs;
                res = dev->vt.QueueSubmit(queue, 1U, &sk, caller_fence);
                if (sigs != sigs_stack) free(sigs);
                if (sig_vals != vals_stack) free(sig_vals);
            }
        }
        if (cbs != cbs_stack) free(cbs);
        if (res != VK_SUCCESS) {
            return res;
        }
    }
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
