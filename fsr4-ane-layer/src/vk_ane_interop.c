/* SPDX-License-Identifier: MIT */
#define _GNU_SOURCE

#include "layer_internal.h"

#include "fsr4_pack_s2d_spv.h"
#include "fsr4_unpack_d2s_spv.h"
#include "fsr4_planar_copy_spv.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef struct PackUnpackPushConstants {
    uint32_t grid_w;
    uint32_t grid_h;
    uint32_t channels;
    uint32_t row_stride_u32;
    uint32_t origin_x;
    uint32_t origin_y;
    uint32_t layout_dcr;
    uint32_t plane_stride_u32;
} PackUnpackPushConstants;

typedef struct PlanarCopyPushConstants {
    uint32_t grid_w;
    uint32_t grid_h;
    uint32_t channels;
    uint32_t row_stride_u32;
    uint32_t direction;
    uint32_t tight_is_fp32;
    uint32_t tight_row_elems;
    uint32_t plane_stride_u32;
} PlanarCopyPushConstants;

static uint32_t pick_memory_type_index(const DeviceData *dev, uint32_t type_bits) {
    for (uint32_t i = 0; i < dev->mem_props.memoryTypeCount && i < 32U; ++i) {
        if ((type_bits & (1U << i)) != 0U &&
            (dev->mem_props.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0U) {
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

/*
 * Imports a Linux dma-buf fd as a device-only VkBuffer
 * (VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT).
 * NEVER calls vkMapMemory (required for O_RDONLY ANE output surfaces).
 * Takes ownership of `fd` on both success and failure (closes on error).
 */
static bool import_dmabuf_device_only(
    DeviceData *dev,
    int fd,
    uint64_t required_size,
    VkAneDmaBufBuffer *out_buf)
{
    memset(out_buf, 0, sizeof(*out_buf));
    if (fd < 0 || required_size == 0ULL || !dev->vt.GetMemoryFdPropertiesKHR) {
        if (fd >= 0) {
            close(fd);
        }
        return false;
    }

    off_t dmabuf_len = lseek(fd, 0, SEEK_END);
    uint64_t alloc_size = required_size;
    if (dmabuf_len > 0) {
        if ((uint64_t)dmabuf_len < required_size) {
            layer_log_err("dma-buf size %lld < required %llu",
                          (long long)dmabuf_len, (unsigned long long)required_size);
            close(fd);
            return false;
        }
        alloc_size = (uint64_t)dmabuf_len;
    } else {
        long ps = sysconf(_SC_PAGESIZE);
        uint64_t page = (ps > 0) ? (uint64_t)ps : 4096ULL;
        alloc_size = (required_size + page - 1ULL) & ~(page - 1ULL);
    }

    VkMemoryFdPropertiesKHR fd_props;
    memset(&fd_props, 0, sizeof(fd_props));
    fd_props.sType = VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR;
    VkResult res = dev->vt.GetMemoryFdPropertiesKHR(
        dev->device, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, fd, &fd_props);
    if (res != VK_SUCCESS) {
        layer_log_err("vkGetMemoryFdPropertiesKHR failed: %d", (int)res);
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

    VkBuffer buffer = VK_NULL_HANDLE;
    res = dev->vt.CreateBuffer(dev->device, &bci, NULL, &buffer);
    if (res != VK_SUCCESS) {
        layer_log_err("vkCreateBuffer for dma-buf failed: %d", (int)res);
        close(fd);
        return false;
    }

    VkMemoryRequirements req;
    memset(&req, 0, sizeof(req));
    dev->vt.GetBufferMemoryRequirements(dev->device, buffer, &req);

    uint32_t valid_bits = fd_props.memoryTypeBits & req.memoryTypeBits;
    uint32_t mem_idx = pick_memory_type_index(dev, valid_bits);
    if (mem_idx == UINT32_MAX || req.size > alloc_size) {
        layer_log_err("No compatible memory type for dma-buf (fd=0x%x buf=0x%x req=%llu alloc=%llu)",
                      fd_props.memoryTypeBits, req.memoryTypeBits,
                      (unsigned long long)req.size, (unsigned long long)alloc_size);
        dev->vt.DestroyBuffer(dev->device, buffer, NULL);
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
    dedicated.buffer = buffer;

    if (dev->dmabuf_dedicated_only) {
        imp.pNext = &dedicated;
    }

    VkMemoryAllocateInfo mai;
    memset(&mai, 0, sizeof(mai));
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.pNext = &imp;
    mai.allocationSize = alloc_size;
    mai.memoryTypeIndex = mem_idx;

    VkDeviceMemory memory = VK_NULL_HANDLE;
    res = dev->vt.AllocateMemory(dev->device, &mai, NULL, &memory);
    if (res != VK_SUCCESS) {
        layer_log_err("vkAllocateMemory(DMA_BUF_EXT) failed: %d", (int)res);
        dev->vt.DestroyBuffer(dev->device, buffer, NULL);
        close(fd);
        return false;
    }

    res = dev->vt.BindBufferMemory(dev->device, buffer, memory, 0);
    if (res != VK_SUCCESS) {
        layer_log_err("vkBindBufferMemory(DMA_BUF_EXT) failed: %d", (int)res);
        dev->vt.DestroyBuffer(dev->device, buffer, NULL);
        dev->vt.FreeMemory(dev->device, memory, NULL);
        return false;
    }

    out_buf->buffer = buffer;
    out_buf->memory = memory;
    out_buf->size = alloc_size;
    out_buf->valid = true;
    return true;
}

static void destroy_dmabuf_buffer(DeviceData *dev, VkAneDmaBufBuffer *buf) {
    if (!buf || !buf->valid) {
        return;
    }
    if (buf->buffer != VK_NULL_HANDLE && dev->vt.DestroyBuffer) {
        dev->vt.DestroyBuffer(dev->device, buf->buffer, NULL);
    }
    if (buf->memory != VK_NULL_HANDLE && dev->vt.FreeMemory) {
        dev->vt.FreeMemory(dev->device, buf->memory, NULL);
    }
    memset(buf, 0, sizeof(*buf));
}

static bool create_compute_pipeline(
    DeviceData *dev,
    const uint32_t *spv_words,
    size_t spv_bytes,
    const VkDescriptorSetLayoutBinding *bindings,
    uint32_t binding_count,
    uint32_t push_constant_bytes,
    VkDescriptorSetLayout *out_dsl,
    VkPipelineLayout *out_pl,
    VkPipeline *out_pipe)
{
    VkDescriptorSetLayoutCreateInfo dsl_ci;
    memset(&dsl_ci, 0, sizeof(dsl_ci));
    dsl_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dsl_ci.bindingCount = binding_count;
    dsl_ci.pBindings = bindings;

    if (dev->vt.CreateDescriptorSetLayout(dev->device, &dsl_ci, NULL, out_dsl) != VK_SUCCESS) {
        return false;
    }

    VkPushConstantRange pcr;
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = push_constant_bytes;

    VkPipelineLayoutCreateInfo pl_ci;
    memset(&pl_ci, 0, sizeof(pl_ci));
    pl_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pl_ci.setLayoutCount = 1U;
    pl_ci.pSetLayouts = out_dsl;
    pl_ci.pushConstantRangeCount = 1U;
    pl_ci.pPushConstantRanges = &pcr;

    if (dev->vt.CreatePipelineLayout(dev->device, &pl_ci, NULL, out_pl) != VK_SUCCESS) {
        return false;
    }

    VkShaderModuleCreateInfo sm_ci;
    memset(&sm_ci, 0, sizeof(sm_ci));
    sm_ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    sm_ci.codeSize = spv_bytes;
    sm_ci.pCode = spv_words;

    VkShaderModule mod = VK_NULL_HANDLE;
    if (dev->vt.CreateShaderModule(dev->device, &sm_ci, NULL, &mod) != VK_SUCCESS) {
        return false;
    }

    VkComputePipelineCreateInfo cp_ci;
    memset(&cp_ci, 0, sizeof(cp_ci));
    cp_ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cp_ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cp_ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cp_ci.stage.module = mod;
    cp_ci.stage.pName = "main";
    cp_ci.layout = *out_pl;

    VkResult res = dev->vt.CreateComputePipelines(dev->device, VK_NULL_HANDLE, 1U, &cp_ci, NULL, out_pipe);
    dev->vt.DestroyShaderModule(dev->device, mod, NULL);
    return res == VK_SUCCESS;
}

static bool create_sync_fd_semaphore(DeviceData *dev, VkSemaphore *out_sem) {
    VkExportSemaphoreCreateInfo esci;
    memset(&esci, 0, sizeof(esci));
    esci.sType = VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO;
    esci.handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;

    VkSemaphoreCreateInfo sci;
    memset(&sci, 0, sizeof(sci));
    sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    sci.pNext = &esci;

    return dev->vt.CreateSemaphore(dev->device, &sci, NULL, out_sem) == VK_SUCCESS;
}

static bool create_local_timeline_semaphore(DeviceData *dev, VkSemaphore *out_sem) {
    if (!dev->vt.CreateSemaphore || !dev->vt.WaitSemaphores ||
        !(dev->timeline_semaphore_enabled || dev->opaque_timeline_supported)) {
        return false;
    }
    VkSemaphoreTypeCreateInfo tci;
    memset(&tci, 0, sizeof(tci));
    tci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
    tci.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    tci.initialValue = 0ULL;

    VkSemaphoreCreateInfo sci;
    memset(&sci, 0, sizeof(sci));
    sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    sci.pNext = &tci;

    return dev->vt.CreateSemaphore(dev->device, &sci, NULL, out_sem) == VK_SUCCESS;
}

static bool create_opaque_timeline_semaphore(DeviceData *dev, VkSemaphore *out_sem) {
    VkExportSemaphoreCreateInfo esci;
    memset(&esci, 0, sizeof(esci));
    esci.sType = VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO;
    esci.handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;

    VkSemaphoreTypeCreateInfo tci;
    memset(&tci, 0, sizeof(tci));
    tci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
    tci.pNext = &esci;
    tci.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    tci.initialValue = 0ULL;

    VkSemaphoreCreateInfo sci;
    memset(&sci, 0, sizeof(sci));
    sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    sci.pNext = &tci;

    return dev->vt.CreateSemaphore(dev->device, &sci, NULL, out_sem) == VK_SUCCESS;
}

static bool setup_timeline_semaphores(DeviceData *dev, VkAneInteropState *st) {
    if (!dev->opaque_timeline_supported || !dev->vt.GetSemaphoreFdKHR ||
        st->prog.fd < 0 || !st->prog.info.timeline_multibank_supported) {
        return false;
    }

    VkSemaphore tl_in = VK_NULL_HANDLE;
    VkSemaphore tl_out = VK_NULL_HANDLE;
    if (!create_opaque_timeline_semaphore(dev, &tl_in) ||
        !create_opaque_timeline_semaphore(dev, &tl_out)) {
        if (tl_in != VK_NULL_HANDLE) dev->vt.DestroySemaphore(dev->device, tl_in, NULL);
        if (tl_out != VK_NULL_HANDLE) dev->vt.DestroySemaphore(dev->device, tl_out, NULL);
        return false;
    }

    VkSemaphoreGetFdInfoKHR gfi;
    memset(&gfi, 0, sizeof(gfi));
    gfi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR;
    gfi.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;

    int in_fd = -1;
    gfi.semaphore = tl_in;
    if (dev->vt.GetSemaphoreFdKHR(dev->device, &gfi, &in_fd) != VK_SUCCESS || in_fd < 0) {
        dev->vt.DestroySemaphore(dev->device, tl_in, NULL);
        dev->vt.DestroySemaphore(dev->device, tl_out, NULL);
        return false;
    }

    int out_fd = -1;
    gfi.semaphore = tl_out;
    if (dev->vt.GetSemaphoreFdKHR(dev->device, &gfi, &out_fd) != VK_SUCCESS || out_fd < 0) {
        close(in_fd);
        dev->vt.DestroySemaphore(dev->device, tl_in, NULL);
        dev->vt.DestroySemaphore(dev->device, tl_out, NULL);
        return false;
    }

    uint32_t wait_handle = 0U;
    uint32_t sig_handle = 0U;
    int e1 = ane_h16_import_syncobj_fd(&st->prog, in_fd, &wait_handle);
    int e2 = (e1 == 0) ? ane_h16_import_syncobj_fd(&st->prog, out_fd, &sig_handle) : e1;
    close(in_fd);
    close(out_fd);

    if (e1 != 0 || e2 != 0) {
        ane_h16_destroy_syncobj(&st->prog, wait_handle);
        ane_h16_destroy_syncobj(&st->prog, sig_handle);
        dev->vt.DestroySemaphore(dev->device, tl_in, NULL);
        dev->vt.DestroySemaphore(dev->device, tl_out, NULL);
        return false;
    }

    st->tl_gpu_to_ane = tl_in;
    st->tl_ane_to_gpu = tl_out;
    st->ane_wait_syncobj = wait_handle;
    st->ane_signal_syncobj = sig_handle;
    st->tl_seq = 0ULL;
    st->use_timeline = true;
    return true;
}

static void destroy_timeline_semaphores(DeviceData *dev, VkAneInteropState *st) {
    if (st->ane_wait_syncobj != 0U) {
        ane_h16_destroy_syncobj(&st->prog, st->ane_wait_syncobj);
        st->ane_wait_syncobj = 0U;
    }
    if (st->ane_signal_syncobj != 0U) {
        ane_h16_destroy_syncobj(&st->prog, st->ane_signal_syncobj);
        st->ane_signal_syncobj = 0U;
    }
    if (st->tl_gpu_to_ane != VK_NULL_HANDLE && dev->vt.DestroySemaphore) {
        dev->vt.DestroySemaphore(dev->device, st->tl_gpu_to_ane, NULL);
        st->tl_gpu_to_ane = VK_NULL_HANDLE;
    }
    if (st->tl_ane_to_gpu != VK_NULL_HANDLE && dev->vt.DestroySemaphore) {
        dev->vt.DestroySemaphore(dev->device, st->tl_ane_to_gpu, NULL);
        st->tl_ane_to_gpu = VK_NULL_HANDLE;
    }
    st->use_timeline = false;
    st->tl_seq = 0ULL;
}

static bool ensure_pipelines_locked(DeviceData *dev) {
    VkAneInteropState *st = &dev->ane;
    if (st->pipelines_ready) {
        return true;
    }

    /* M4: Pack S2D reads inputs as VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE (texelFetch) */
    VkDescriptorSetLayoutBinding pack_b[3];
    memset(pack_b, 0, sizeof(pack_b));
    pack_b[0].binding = 0U;
    pack_b[0].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    pack_b[0].descriptorCount = 1U;
    pack_b[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pack_b[1].binding = 1U;
    pack_b[1].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    pack_b[1].descriptorCount = 1U;
    pack_b[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pack_b[2].binding = 2U;
    pack_b[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    pack_b[2].descriptorCount = 1U;
    pack_b[2].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

    /* Unpack D2S bindings: 0=ane_out SSBO, 1=outTex0, 2=outTex1 */
    VkDescriptorSetLayoutBinding unpack_b[3];
    memset(unpack_b, 0, sizeof(unpack_b));
    unpack_b[0].binding = 0U;
    unpack_b[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    unpack_b[0].descriptorCount = 1U;
    unpack_b[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    unpack_b[1].binding = 1U;
    unpack_b[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    unpack_b[1].descriptorCount = 1U;
    unpack_b[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    unpack_b[2].binding = 2U;
    unpack_b[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    unpack_b[2].descriptorCount = 1U;
    unpack_b[2].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

    /* Planar copy bindings: 0=src SSBO, 1=dst SSBO */
    VkDescriptorSetLayoutBinding planar_b[2];
    memset(planar_b, 0, sizeof(planar_b));
    planar_b[0].binding = 0U;
    planar_b[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    planar_b[0].descriptorCount = 1U;
    planar_b[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    planar_b[1].binding = 1U;
    planar_b[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    planar_b[1].descriptorCount = 1U;
    planar_b[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

    if (!create_compute_pipeline(dev, fsr4_pack_s2d_spv_words, fsr4_pack_s2d_spv_size,
                                 pack_b, 3U, sizeof(PackUnpackPushConstants),
                                 &st->dsl_pack, &st->pl_pack, &st->pipe_pack)) {
        return false;
    }
    if (!create_compute_pipeline(dev, fsr4_unpack_d2s_spv_words, fsr4_unpack_d2s_spv_size,
                                 unpack_b, 3U, sizeof(PackUnpackPushConstants),
                                 &st->dsl_unpack, &st->pl_unpack, &st->pipe_unpack)) {
        return false;
    }
    if (!create_compute_pipeline(dev, fsr4_planar_copy_spv_words, fsr4_planar_copy_spv_size,
                                 planar_b, 2U, sizeof(PlanarCopyPushConstants),
                                 &st->dsl_planar, &st->pl_planar, &st->pipe_planar)) {
        return false;
    }

    /* H2: Per-in-flight-frame descriptor sets (ANE_FRAME_SLOTS x 4 sets) */
    VkDescriptorPoolSize pool_sizes[3];
    pool_sizes[0].type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    pool_sizes[0].descriptorCount = 2U * ANE_FRAME_SLOTS;
    pool_sizes[1].type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    pool_sizes[1].descriptorCount = 2U * ANE_FRAME_SLOTS;
    pool_sizes[2].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    pool_sizes[2].descriptorCount = 6U * ANE_FRAME_SLOTS;

    VkDescriptorPoolCreateInfo dp_ci;
    memset(&dp_ci, 0, sizeof(dp_ci));
    dp_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dp_ci.maxSets = 4U * ANE_FRAME_SLOTS;
    dp_ci.poolSizeCount = 3U;
    dp_ci.pPoolSizes = pool_sizes;

    if (dev->vt.CreateDescriptorPool(dev->device, &dp_ci, NULL, &st->desc_pool) != VK_SUCCESS) {
        return false;
    }

    for (uint32_t i = 0; i < ANE_FRAME_SLOTS; ++i) {
        VkDescriptorSetLayout layouts[4] = {
            st->dsl_pack, st->dsl_unpack, st->dsl_planar, st->dsl_planar
        };
        VkDescriptorSet sets[4] = {0};
        VkDescriptorSetAllocateInfo ds_ai;
        memset(&ds_ai, 0, sizeof(ds_ai));
        ds_ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ds_ai.descriptorPool = st->desc_pool;
        ds_ai.descriptorSetCount = 4U;
        ds_ai.pSetLayouts = layouts;

        if (dev->vt.AllocateDescriptorSets(dev->device, &ds_ai, sets) != VK_SUCCESS) {
            return false;
        }
        st->slots[i].ds_pack = sets[0];
        st->slots[i].ds_unpack = sets[1];
        st->slots[i].ds_planar_pack = sets[2];
        st->slots[i].ds_planar_unpack = sets[3];

        if (dev->sync_fd_supported) {
            if (!create_sync_fd_semaphore(dev, &st->slots[i].sem_gpu_to_ane) ||
                !create_sync_fd_semaphore(dev, &st->slots[i].sem_ane_to_gpu)) {
                return false;
            }
        }

        VkFenceCreateInfo fci;
        memset(&fci, 0, sizeof(fci));
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        if (dev->vt.CreateFence(dev->device, &fci, NULL, &st->slots[i].recycle_fence) != VK_SUCCESS) {
            return false;
        }
    }

    if (st->tl_slot_done == VK_NULL_HANDLE) {
        (void)create_local_timeline_semaphore(dev, &st->tl_slot_done);
    }

    st->pipelines_ready = true;
    return true;
}

void vk_ane_interop_init(DeviceData *dev) {
    memset(&dev->ane, 0, sizeof(dev->ane));
    dev->ane.prog.fd = -1;
    dev->ane.prog.in_surface_index = -1;
    dev->ane.prog.out_surface_index = -1;
    dev->ane.cmd_pool_qf = UINT32_MAX;
    dev->ane.program_generation = 1ULL;
    atomic_store_explicit(&dev->ane.session_quarantined, false, memory_order_release);
}

void vk_ane_quarantine_session_locked(DeviceData *dev, const char *reason) {
    VkAneInteropState *st = &dev->ane;
    if (reason) {
        layer_log_err("Quarantining ANE session: %s", reason);
    }
    atomic_store_explicit(&st->session_quarantined, true, memory_order_release);
    ane_tracker_force_quarantine(&st->prog.tracker);

    if (st->program_loaded) {
        uint32_t banks = st->bank_count ? st->bank_count : 1U;
        if (banks > ANE_MAX_BANKS) {
            banks = ANE_MAX_BANKS;
        }
        for (uint32_t b = 0; b < banks; ++b) {
            if (st->quarantined_bank_count < ANE_MAX_BANKS) {
                uint32_t q = st->quarantined_bank_count++;
                st->quarantined_in_gpu[q] = st->banks[b].in_gpu;
                st->quarantined_out_gpu[q] = st->banks[b].out_gpu;
            }
            memset(&st->banks[b], 0, sizeof(st->banks[b]));
        }
        st->program_loaded = false;
        st->bank_count = 0;
        st->program_generation++;
    }
}

/* Wait for every pending slot recycle_fence and drain ANE fences WITHOUT holding ane_lock */
static bool wait_all_slots_and_ane_unlocked(DeviceData *dev) {
    VkAneInteropState *st = &dev->ane;
    VkFence fences[ANE_FRAME_SLOTS];
    uint32_t fence_slots[ANE_FRAME_SLOTS];
    uint32_t fence_cnt = 0;
    VkSemaphore slot_tl_sem = VK_NULL_HANDLE;
    uint64_t slot_tl_max = 0ULL;
    int drain_fds[ANE_MAX_IN_FLIGHT_FENCES];
    uint32_t fd_cnt = 0;
    uint32_t tl_syncobj = 0U;
    uint64_t tl_max_point = 0ULL;
    int timeout_ms = dev->timeout_ms;

    pthread_mutex_lock(&dev->ane_lock);
    for (uint32_t i = 0; i < ANE_FRAME_SLOTS; ++i) {
        if (st->slots[i].recycle_fence_pending && st->slots[i].recycle_fence != VK_NULL_HANDLE) {
            fences[fence_cnt] = st->slots[i].recycle_fence;
            fence_slots[fence_cnt] = i;
            fence_cnt++;
        }
        if (st->slots[i].slot_done_point > slot_tl_max) {
            slot_tl_max = st->slots[i].slot_done_point;
        }
    }
    if (slot_tl_max != 0ULL) {
        slot_tl_sem = st->tl_slot_done;
    }
    if (st->program_loaded) {
        if (st->use_timeline && st->ane_signal_syncobj != 0U) {
            tl_syncobj = st->ane_signal_syncobj;
            for (uint32_t b = 0; b < st->bank_count && b < ANE_MAX_BANKS; ++b) {
                if (st->banks[b].last_ane_point > tl_max_point) {
                    tl_max_point = st->banks[b].last_ane_point;
                }
            }
        } else {
            while (fd_cnt < ANE_MAX_IN_FLIGHT_FENCES) {
                int fd = ane_tracker_pop_oldest_fd(&st->prog.tracker);
                if (fd < 0) {
                    break;
                }
                drain_fds[fd_cnt++] = fd;
            }
        }
    }
    pthread_mutex_unlock(&dev->ane_lock);

    bool ok = true;
    for (uint32_t i = 0; i < fd_cnt; ++i) {
        if (ane_tracker_wait_and_close_fd(&st->prog.tracker, drain_fds[i]) != 0) {
            ok = false;
        }
    }
    if (tl_syncobj != 0U && tl_max_point != 0ULL) {
        if (ane_h16_timeline_wait_and_check(&st->prog, tl_syncobj, tl_max_point, timeout_ms) != 0) {
            ok = false;
        }
    }
    if (slot_tl_sem != VK_NULL_HANDLE && slot_tl_max != 0ULL && dev->vt.WaitSemaphores) {
        VkSemaphoreWaitInfo wi;
        memset(&wi, 0, sizeof(wi));
        wi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
        wi.semaphoreCount = 1U;
        wi.pSemaphores = &slot_tl_sem;
        wi.pValues = &slot_tl_max;
        uint64_t timeout_ns = (uint64_t)timeout_ms * 1000000ULL;
        if (dev->vt.WaitSemaphores(dev->device, &wi, timeout_ns) != VK_SUCCESS) {
            ok = false;
        }
    }
    if (fence_cnt > 0U && dev->vt.WaitForFences) {
        uint64_t timeout_ns = (uint64_t)timeout_ms * 1000000ULL;
        VkResult r = dev->vt.WaitForFences(dev->device, fence_cnt, fences, VK_TRUE, timeout_ns);
        if (r != VK_SUCCESS) {
            ok = false;
        } else if (dev->vt.ResetFences) {
            (void)dev->vt.ResetFences(dev->device, fence_cnt, fences);
        }
    }

    pthread_mutex_lock(&dev->ane_lock);
    if (!ok || ane_tracker_is_quarantined(&st->prog.tracker)) {
        vk_ane_quarantine_session_locked(dev, "drain/wait failed");
        pthread_mutex_unlock(&dev->ane_lock);
        return false;
    }
    for (uint32_t i = 0; i < fence_cnt; ++i) {
        st->slots[fence_slots[i]].recycle_fence_pending = false;
    }
    if (slot_tl_max != 0ULL) {
        for (uint32_t i = 0; i < ANE_FRAME_SLOTS; ++i) {
            if (st->slots[i].slot_done_point <= slot_tl_max) {
                st->slots[i].slot_done_point = 0ULL;
            }
        }
    }
    for (uint32_t b = 0; b < st->bank_count && b < ANE_MAX_BANKS; ++b) {
        st->banks[b].last_ane_point = 0ULL;
    }
    pthread_mutex_unlock(&dev->ane_lock);
    return true;
}

bool vk_ane_wait_slot_and_banks_unlocked(
    DeviceData *dev,
    uint32_t slot_idx,
    uint32_t bank_left_idx,
    uint32_t bank_right_idx)
{
    VkAneInteropState *st = &dev->ane;
    if (atomic_load_explicit(&st->session_quarantined, memory_order_acquire)) {
        return false;
    }

    VkFence slot_fence = VK_NULL_HANDLE;
    VkSemaphore slot_tl_sem = VK_NULL_HANDLE;
    uint64_t slot_tl_pt = 0ULL;
    int old_fd = -1;
    uint32_t tl_syncobj = 0U;
    uint64_t bank_left_pt = 0ULL;
    uint64_t bank_right_pt = 0ULL;
    uint64_t bank_pt = 0ULL;
    int timeout_ms = dev->timeout_ms;

    pthread_mutex_lock(&dev->ane_lock);
    if (atomic_load_explicit(&st->session_quarantined, memory_order_acquire)) {
        pthread_mutex_unlock(&dev->ane_lock);
        return false;
    }
    if (slot_idx < ANE_FRAME_SLOTS) {
        if (st->slots[slot_idx].recycle_fence_pending) {
            slot_fence = st->slots[slot_idx].recycle_fence;
        }
        if (st->slots[slot_idx].slot_done_point != 0ULL && st->tl_slot_done != VK_NULL_HANDLE) {
            slot_tl_sem = st->tl_slot_done;
            slot_tl_pt = st->slots[slot_idx].slot_done_point;
        }
    }
    if (st->program_loaded) {
        if (st->use_timeline) {
            tl_syncobj = st->ane_signal_syncobj;
            if (bank_left_idx < st->bank_count && bank_left_idx < ANE_MAX_BANKS) {
                bank_left_pt = st->banks[bank_left_idx].last_ane_point;
                if (bank_left_pt > bank_pt) {
                    bank_pt = bank_left_pt;
                }
            }
            if (bank_right_idx < st->bank_count && bank_right_idx < ANE_MAX_BANKS) {
                bank_right_pt = st->banks[bank_right_idx].last_ane_point;
                if (bank_right_pt > bank_pt) {
                    bank_pt = bank_right_pt;
                }
            }
        } else {
            /* Single-bank v3.2: drain oldest fence if any in-flight */
            old_fd = ane_tracker_pop_oldest_fd(&st->prog.tracker);
        }
    }
    pthread_mutex_unlock(&dev->ane_lock);

    /* Wait OUTSIDE locks (M3) */
    bool ok = true;
    if (old_fd >= 0) {
        if (ane_tracker_wait_and_close_fd(&st->prog.tracker, old_fd) != 0) {
            ok = false;
        }
    }
    if (ok && tl_syncobj != 0U && bank_pt != 0ULL) {
        if (ane_h16_timeline_wait_and_check(&st->prog, tl_syncobj, bank_pt, timeout_ms) != 0) {
            ok = false;
        }
    }
    if (ok && slot_tl_sem != VK_NULL_HANDLE && slot_tl_pt != 0ULL && dev->vt.WaitSemaphores) {
        VkSemaphoreWaitInfo wi;
        memset(&wi, 0, sizeof(wi));
        wi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
        wi.semaphoreCount = 1U;
        wi.pSemaphores = &slot_tl_sem;
        wi.pValues = &slot_tl_pt;
        uint64_t timeout_ns = (uint64_t)timeout_ms * 1000000ULL;
        if (dev->vt.WaitSemaphores(dev->device, &wi, timeout_ns) != VK_SUCCESS) {
            ok = false;
        }
    }
    if (ok && slot_fence != VK_NULL_HANDLE && dev->vt.WaitForFences) {
        uint64_t timeout_ns = (uint64_t)timeout_ms * 1000000ULL;
        VkResult r = dev->vt.WaitForFences(dev->device, 1U, &slot_fence, VK_TRUE, timeout_ns);
        if (r != VK_SUCCESS) {
            ok = false;
        } else if (dev->vt.ResetFences) {
            (void)dev->vt.ResetFences(dev->device, 1U, &slot_fence);
        }
    }

    pthread_mutex_lock(&dev->ane_lock);
    if (!ok || ane_tracker_is_quarantined(&st->prog.tracker)) {
        vk_ane_quarantine_session_locked(dev, "slot/bank wait error");
        pthread_mutex_unlock(&dev->ane_lock);
        return false;
    }
    if (slot_fence != VK_NULL_HANDLE && slot_idx < ANE_FRAME_SLOTS) {
        st->slots[slot_idx].recycle_fence_pending = false;
    }
    if (slot_tl_pt != 0ULL && slot_idx < ANE_FRAME_SLOTS &&
        st->slots[slot_idx].slot_done_point == slot_tl_pt) {
        st->slots[slot_idx].slot_done_point = 0ULL;
    }
    if (bank_left_pt != 0ULL && bank_left_idx < ANE_MAX_BANKS &&
        st->banks[bank_left_idx].last_ane_point == bank_left_pt) {
        st->banks[bank_left_idx].last_ane_point = 0ULL;
    }
    if (bank_right_pt != 0ULL && bank_right_idx < ANE_MAX_BANKS &&
        st->banks[bank_right_idx].last_ane_point == bank_right_pt) {
        st->banks[bank_right_idx].last_ane_point = 0ULL;
    }
    pthread_mutex_unlock(&dev->ane_lock);
    return true;
}

bool vk_ane_wait_slot_and_bank_unlocked(
    DeviceData *dev,
    uint32_t slot_idx,
    uint32_t bank_idx)
{
    return vk_ane_wait_slot_and_banks_unlocked(dev, slot_idx, bank_idx, UINT32_MAX);
}

static void unload_active_program_unlocked(DeviceData *dev) {
    VkAneInteropState *st = &dev->ane;
    if (!wait_all_slots_and_ane_unlocked(dev)) {
        return;
    }

    pthread_mutex_lock(&dev->ane_lock);
    if (!st->program_loaded) {
        pthread_mutex_unlock(&dev->ane_lock);
        return;
    }
    destroy_timeline_semaphores(dev, st);
    uint32_t banks = st->bank_count ? st->bank_count : 1U;
    if (banks > ANE_MAX_BANKS) {
        banks = ANE_MAX_BANKS;
    }
    for (uint32_t b = 0; b < banks; ++b) {
        destroy_dmabuf_buffer(dev, &st->banks[b].in_gpu);
        destroy_dmabuf_buffer(dev, &st->banks[b].out_gpu);
        memset(&st->banks[b], 0, sizeof(st->banks[b]));
    }
    ane_h16_unload(&st->prog);
    st->program_loaded = false;
    st->bank_count = 0;
    st->program_generation++;
    pthread_mutex_unlock(&dev->ane_lock);
}

void vk_ane_interop_destroy(DeviceData *dev) {
    /*
     * M2 & M3: Wait for device idle OUTSIDE locks before tearing down ANY
     * Vulkan buffer/semaphore/pipeline (including quarantined handles).
     */
    if (dev->vt.DeviceWaitIdle) {
        (void)dev->vt.DeviceWaitIdle(dev->device);
    }

    pthread_mutex_lock(&dev->ane_lock);
    VkAneInteropState *st = &dev->ane;

    destroy_timeline_semaphores(dev, st);

    /* Close ANE fd cleanly so kernel drains/releases any ANE session first */
    if (st->prog.fd >= 0) {
        if (!atomic_load_explicit(&st->session_quarantined, memory_order_acquire)) {
            (void)ane_tracker_drain_all(&st->prog.tracker);
        }
        close(st->prog.fd);
        st->prog.fd = -1;
    }

    /* Always destroy ALL active bank buffers */
    for (uint32_t b = 0; b < ANE_MAX_BANKS; ++b) {
        destroy_dmabuf_buffer(dev, &st->banks[b].in_gpu);
        destroy_dmabuf_buffer(dev, &st->banks[b].out_gpu);
        memset(&st->banks[b], 0, sizeof(st->banks[b]));
    }
    st->program_loaded = false;
    st->bank_count = 0;

    /*
     * M2 fix: ALWAYS destroy quarantined Vulkan handles after vkDeviceWaitIdle
     * (fixes inverted `if (!st->session_quarantined)` leak).
     */
    for (uint32_t q = 0; q < ANE_MAX_BANKS; ++q) {
        destroy_dmabuf_buffer(dev, &st->quarantined_in_gpu[q]);
        destroy_dmabuf_buffer(dev, &st->quarantined_out_gpu[q]);
    }
    st->quarantined_bank_count = 0;

    if (st->cmd_pool != VK_NULL_HANDLE && dev->vt.DestroyCommandPool) {
        dev->vt.DestroyCommandPool(dev->device, st->cmd_pool, NULL);
        st->cmd_pool = VK_NULL_HANDLE;
    }

    for (uint32_t i = 0; i < ANE_FRAME_SLOTS; ++i) {
        if (st->slots[i].recycle_fence != VK_NULL_HANDLE && dev->vt.DestroyFence) {
            dev->vt.DestroyFence(dev->device, st->slots[i].recycle_fence, NULL);
            st->slots[i].recycle_fence = VK_NULL_HANDLE;
        }
        if (st->slots[i].sem_gpu_to_ane != VK_NULL_HANDLE && dev->vt.DestroySemaphore) {
            dev->vt.DestroySemaphore(dev->device, st->slots[i].sem_gpu_to_ane, NULL);
            st->slots[i].sem_gpu_to_ane = VK_NULL_HANDLE;
        }
        if (st->slots[i].sem_ane_to_gpu != VK_NULL_HANDLE && dev->vt.DestroySemaphore) {
            dev->vt.DestroySemaphore(dev->device, st->slots[i].sem_ane_to_gpu, NULL);
            st->slots[i].sem_ane_to_gpu = VK_NULL_HANDLE;
        }
        st->slots[i].cmd_pack = VK_NULL_HANDLE;
        st->slots[i].cmd_unpack = VK_NULL_HANDLE;
        st->slots[i].cmd_drain = VK_NULL_HANDLE;
        st->slots[i].recycle_fence_pending = false;
        st->slots[i].slot_done_point = 0ULL;
    }

    if (st->tl_slot_done != VK_NULL_HANDLE && dev->vt.DestroySemaphore) {
        dev->vt.DestroySemaphore(dev->device, st->tl_slot_done, NULL);
        st->tl_slot_done = VK_NULL_HANDLE;
    }
    st->tl_slot_seq = 0ULL;

    if (st->desc_pool != VK_NULL_HANDLE && dev->vt.DestroyDescriptorPool) {
        dev->vt.DestroyDescriptorPool(dev->device, st->desc_pool, NULL);
        st->desc_pool = VK_NULL_HANDLE;
    }
    if (st->pipe_pack != VK_NULL_HANDLE && dev->vt.DestroyPipeline) {
        dev->vt.DestroyPipeline(dev->device, st->pipe_pack, NULL);
        st->pipe_pack = VK_NULL_HANDLE;
    }
    if (st->pl_pack != VK_NULL_HANDLE && dev->vt.DestroyPipelineLayout) {
        dev->vt.DestroyPipelineLayout(dev->device, st->pl_pack, NULL);
        st->pl_pack = VK_NULL_HANDLE;
    }
    if (st->dsl_pack != VK_NULL_HANDLE && dev->vt.DestroyDescriptorSetLayout) {
        dev->vt.DestroyDescriptorSetLayout(dev->device, st->dsl_pack, NULL);
        st->dsl_pack = VK_NULL_HANDLE;
    }
    if (st->pipe_unpack != VK_NULL_HANDLE && dev->vt.DestroyPipeline) {
        dev->vt.DestroyPipeline(dev->device, st->pipe_unpack, NULL);
        st->pipe_unpack = VK_NULL_HANDLE;
    }
    if (st->pl_unpack != VK_NULL_HANDLE && dev->vt.DestroyPipelineLayout) {
        dev->vt.DestroyPipelineLayout(dev->device, st->pl_unpack, NULL);
        st->pl_unpack = VK_NULL_HANDLE;
    }
    if (st->dsl_unpack != VK_NULL_HANDLE && dev->vt.DestroyDescriptorSetLayout) {
        dev->vt.DestroyDescriptorSetLayout(dev->device, st->dsl_unpack, NULL);
        st->dsl_unpack = VK_NULL_HANDLE;
    }
    if (st->pipe_planar != VK_NULL_HANDLE && dev->vt.DestroyPipeline) {
        dev->vt.DestroyPipeline(dev->device, st->pipe_planar, NULL);
        st->pipe_planar = VK_NULL_HANDLE;
    }
    if (st->pl_planar != VK_NULL_HANDLE && dev->vt.DestroyPipelineLayout) {
        dev->vt.DestroyPipelineLayout(dev->device, st->pl_planar, NULL);
        st->pl_planar = VK_NULL_HANDLE;
    }
    if (st->dsl_planar != VK_NULL_HANDLE && dev->vt.DestroyDescriptorSetLayout) {
        dev->vt.DestroyDescriptorSetLayout(dev->device, st->dsl_planar, NULL);
        st->dsl_planar = VK_NULL_HANDLE;
    }
    st->pipelines_ready = false;
    pthread_mutex_unlock(&dev->ane_lock);
}

bool vk_ane_ensure_cmd_pool_locked(DeviceData *dev, uint32_t queue_family_index) {
    VkAneInteropState *st = &dev->ane;
    if (st->cmd_pool != VK_NULL_HANDLE && st->cmd_pool_qf == queue_family_index) {
        return true;
    }
    if (st->cmd_pool != VK_NULL_HANDLE) {
        /* Caller must have drained all pending fences before switching queue families */
        dev->vt.DestroyCommandPool(dev->device, st->cmd_pool, NULL);
        st->cmd_pool = VK_NULL_HANDLE;
        for (uint32_t i = 0; i < ANE_FRAME_SLOTS; ++i) {
            st->slots[i].cmd_pack = VK_NULL_HANDLE;
            st->slots[i].cmd_unpack = VK_NULL_HANDLE;
            st->slots[i].cmd_drain = VK_NULL_HANDLE;
        }
    }

    VkCommandPoolCreateInfo cp_ci;
    memset(&cp_ci, 0, sizeof(cp_ci));
    cp_ci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cp_ci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cp_ci.queueFamilyIndex = queue_family_index;

    if (dev->vt.CreateCommandPool(dev->device, &cp_ci, NULL, &st->cmd_pool) != VK_SUCCESS) {
        return false;
    }

    VkCommandBufferAllocateInfo cb_ai;
    memset(&cb_ai, 0, sizeof(cb_ai));
    cb_ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cb_ai.commandPool = st->cmd_pool;
    cb_ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cb_ai.commandBufferCount = 3U * ANE_FRAME_SLOTS;

    VkCommandBuffer bufs[3U * ANE_FRAME_SLOTS];
    memset(bufs, 0, sizeof(bufs));
    if (dev->vt.AllocateCommandBuffers(dev->device, &cb_ai, bufs) != VK_SUCCESS) {
        dev->vt.DestroyCommandPool(dev->device, st->cmd_pool, NULL);
        st->cmd_pool = VK_NULL_HANDLE;
        return false;
    }
    for (uint32_t i = 0; i < ANE_FRAME_SLOTS; ++i) {
        st->slots[i].cmd_pack = bufs[3U * i + 0U];
        st->slots[i].cmd_unpack = bufs[3U * i + 1U];
        st->slots[i].cmd_drain = bufs[3U * i + 2U];
    }
    st->cmd_pool_qf = queue_family_index;
    return true;
}

bool vk_ane_ensure_program_banks(
    DeviceData *dev,
    const Fsr4AneSentinelHeader *hdr,
    const Fsr4AneGeometry *geom,
    uint32_t requested_banks,
    uint64_t *out_generation)
{
    VkAneInteropState *st = &dev->ane;
    if (!dev->interop_ready ||
        atomic_load_explicit(&st->session_quarantined, memory_order_acquire)) {
        return false;
    }

    uint32_t want_banks = requested_banks;
    if (want_banks < 1U) {
        want_banks = 1U;
    }
    if (want_banks > ANE_MAX_BANKS) {
        want_banks = ANE_MAX_BANKS;
    }
    if (!(dev->ane_info.timeline_multibank_supported && dev->opaque_timeline_supported)) {
        want_banks = 1U;
    }

    uint64_t hash64 = ((uint64_t)hdr->model_hash_hi << 32) | (uint64_t)hdr->model_hash_lo;
    uint32_t preset = 0U;
    bool has_preset = fsr4_ane_header_extract_preset(hdr, &preset);

    pthread_mutex_lock(&dev->ane_lock);
    if (atomic_load_explicit(&st->session_quarantined, memory_order_acquire)) {
        pthread_mutex_unlock(&dev->ane_lock);
        return false;
    }

    if (st->kernel_max_banks != 0U && want_banks > st->kernel_max_banks) {
        want_banks = st->kernel_max_banks;
    }

    if (!ensure_pipelines_locked(dev)) {
        pthread_mutex_unlock(&dev->ane_lock);
        layer_log_err("Failed to initialize internal Vulkan compute pipelines");
        return false;
    }

    bool matches =
        st->program_loaded &&
        st->loaded_mode == hdr->mode &&
        st->loaded_grid_w == geom->grid_w &&
        st->loaded_grid_h == geom->grid_h &&
        st->loaded_ane_in_c == geom->ane_in_channels &&
        st->loaded_ane_out_c == geom->ane_out_channels &&
        st->loaded_model_hash == hash64 &&
        st->loaded_has_preset == has_preset &&
        (!has_preset || st->loaded_preset == preset) &&
        (st->bank_count >= want_banks);

    if (matches) {
        bool healthy = !ane_tracker_is_quarantined(&st->prog.tracker);
        if (healthy && out_generation) {
            *out_generation = st->program_generation;
        }
        pthread_mutex_unlock(&dev->ane_lock);
        return healthy;
    }

    bool need_unload = st->program_loaded;
    pthread_mutex_unlock(&dev->ane_lock);

    /* Resolution or mode changed: drain previous work OUTSIDE locks before tearing down */
    if (need_unload) {
        layer_log_info("Resolution/mode change -> %ux%u (banks=%u); reloading ANE program",
                       geom->grid_w, geom->grid_h, want_banks);
        unload_active_program_unlocked(dev);
        if (atomic_load_explicit(&st->session_quarantined, memory_order_acquire)) {
            return false;
        }
    }

    char hwx_path[512];
    int err = ane_cache_resolve_hwx(
        NULL, dev->ane_info.chip_family, hdr, geom, hwx_path, sizeof(hwx_path));
    if (err != 0) {
        layer_log_info("No cached .hwx found for %s %ux%u (err=%d); passthrough",
                       ane_chip_family_name(dev->ane_info.chip_family),
                       geom->grid_w, geom->grid_h, err);
        return false;
    }

    AneH16Program new_prog;
    err = ane_h16_load_hwx_file_banks(
        dev->ane_info.dev_path,
        hwx_path,
        geom->in_surface_bytes,
        geom->out_surface_bytes,
        dev->timeout_ms,
        want_banks,
        &new_prog);
    if (err != 0) {
        layer_log_warn("Failed to load %s onto %s (err=%d)",
                       hwx_path, dev->ane_info.dev_path, err);
        return false;
    }

    uint32_t actual_banks = new_prog.bank_count ? new_prog.bank_count : 1U;
    if (actual_banks > ANE_MAX_BANKS) {
        actual_banks = ANE_MAX_BANKS;
    }

    VkAneBankState new_banks[ANE_MAX_BANKS];
    memset(new_banks, 0, sizeof(new_banks));
    for (uint32_t b = 0; b < actual_banks; ++b) {
        int in_fd = ane_h16_export_dmabuf_bank(&new_prog, b, (uint32_t)new_prog.in_surface_index, true);
        if (in_fd < 0) {
            layer_log_err("Failed to export ANE bank %u input dma-buf (err=%d)", b, in_fd);
            goto fail_banks;
        }
        int out_fd = ane_h16_export_dmabuf_bank(&new_prog, b, (uint32_t)new_prog.out_surface_index, false);
        if (out_fd < 0) {
            layer_log_err("Failed to export ANE bank %u output dma-buf (err=%d)", b, out_fd);
            close(in_fd);
            goto fail_banks;
        }
        if (!import_dmabuf_device_only(dev, in_fd, new_prog.in_surface_size, &new_banks[b].in_gpu)) {
            close(out_fd);
            goto fail_banks;
        }
        if (!import_dmabuf_device_only(dev, out_fd, new_prog.out_surface_size, &new_banks[b].out_gpu)) {
            goto fail_banks;
        }
    }

    pthread_mutex_lock(&dev->ane_lock);
    if (atomic_load_explicit(&st->session_quarantined, memory_order_acquire) || st->program_loaded) {
        pthread_mutex_unlock(&dev->ane_lock);
        goto fail_banks;
    }

    st->prog = new_prog;
    st->bank_count = actual_banks;
    if (actual_banks < want_banks &&
        (st->kernel_max_banks == 0U || actual_banks < st->kernel_max_banks)) {
        st->kernel_max_banks = actual_banks;
        layer_log_info("Kernel ANE ABI capped surface banks at %u (requested %u)",
                       actual_banks, want_banks);
    }
    st->next_bank = 0U;
    for (uint32_t b = 0; b < actual_banks; ++b) {
        st->banks[b] = new_banks[b];
    }

    /* Try ABI v3.3 persistent OPAQUE_FD timeline semaphore setup; fall back to v3.2 SYNC_FD cleanly */
    if (actual_banks >= 2U && setup_timeline_semaphores(dev, st)) {
        layer_log_info("Enabled ABI v3.3 multi-bank (%u banks) + OPAQUE_FD timeline execution",
                       actual_banks);
    } else if (!dev->sync_fd_supported) {
        /* Neither timeline nor SYNC_FD available */
        for (uint32_t b = 0; b < actual_banks; ++b) {
            destroy_dmabuf_buffer(dev, &st->banks[b].in_gpu);
            destroy_dmabuf_buffer(dev, &st->banks[b].out_gpu);
            memset(&st->banks[b], 0, sizeof(st->banks[b]));
        }
        ane_h16_unload(&st->prog);
        st->bank_count = 0U;
        pthread_mutex_unlock(&dev->ane_lock);
        return false;
    }

    st->program_loaded = true;
    st->program_generation++;
    st->loaded_mode = hdr->mode;
    st->loaded_grid_w = geom->grid_w;
    st->loaded_grid_h = geom->grid_h;
    st->loaded_ane_in_c = geom->ane_in_channels;
    st->loaded_ane_out_c = geom->ane_out_channels;
    st->loaded_model_hash = hash64;
    st->loaded_has_preset = has_preset;
    st->loaded_preset = preset;
    if (out_generation) {
        *out_generation = st->program_generation;
    }
    pthread_mutex_unlock(&dev->ane_lock);

    layer_log_info("Loaded %s (grid=%ux%u in=%u out=%u banks=%u timeline=%d gen=%llu)",
                   hwx_path, geom->grid_w, geom->grid_h,
                   geom->ane_in_channels, geom->ane_out_channels,
                   actual_banks, (int)st->use_timeline,
                   (unsigned long long)st->program_generation);
    return true;

fail_banks:
    for (uint32_t b = 0; b < actual_banks; ++b) {
        destroy_dmabuf_buffer(dev, &new_banks[b].in_gpu);
        destroy_dmabuf_buffer(dev, &new_banks[b].out_gpu);
    }
    ane_h16_unload(&new_prog);
    return false;
}

bool vk_ane_ensure_program(
    DeviceData *dev,
    const Fsr4AneSentinelHeader *hdr,
    const Fsr4AneGeometry *geom,
    uint64_t *out_generation)
{
    return vk_ane_ensure_program_banks(dev, hdr, geom, 2U, out_generation);
}

static void emit_pre_pack_barrier(DeviceData *dev, VkCommandBuffer cmd) {
    VkMemoryBarrier mb;
    memset(&mb, 0, sizeof(mb));
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;

    dev->vt.CmdPipelineBarrier(
        cmd,
        VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
        0, 1U, &mb, 0, NULL, 0, NULL);
}

static void emit_foreign_acquire(
    DeviceData *dev, VkCommandBuffer cmd, VkBuffer buf, uint32_t qf)
{
    VkBufferMemoryBarrier b;
    memset(&b, 0, sizeof(b));
    b.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    b.srcAccessMask = 0;
    b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                      VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_FOREIGN_EXT;
    b.dstQueueFamilyIndex = qf;
    b.buffer = buf;
    b.offset = 0;
    b.size = VK_WHOLE_SIZE;

    dev->vt.CmdPipelineBarrier(
        cmd,
        VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
        0, 0, NULL, 1U, &b, 0, NULL);
}

static void emit_foreign_release(
    DeviceData *dev, VkCommandBuffer cmd, VkBuffer buf, uint32_t qf)
{
    VkBufferMemoryBarrier b;
    memset(&b, 0, sizeof(b));
    b.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    b.srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                      VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    b.dstAccessMask = 0;
    b.srcQueueFamilyIndex = qf;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_FOREIGN_EXT;
    b.buffer = buf;
    b.offset = 0;
    b.size = VK_WHOLE_SIZE;

    dev->vt.CmdPipelineBarrier(
        cmd,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
        0, 0, NULL, 1U, &b, 0, NULL);
}

/* M4: Full ALL_COMMANDS destination barrier after unpack */
static void emit_post_unpack_barrier(DeviceData *dev, VkCommandBuffer cmd) {
    VkMemoryBarrier mb;
    memset(&mb, 0, sizeof(mb));
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;

    dev->vt.CmdPipelineBarrier(
        cmd,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
        0, 1U, &mb, 0, NULL, 0, NULL);
}

/* M5: Resolve exact ANE row & plane strides from parsed HWX surface descriptors */
static void resolve_surface_strides(
    const AneH16Program *prog,
    int surf_idx,
    const Fsr4AneGeometry *geom,
    uint32_t *out_row_u32,
    uint32_t *out_plane_u32)
{
    uint32_t row_u32 = geom->row_stride_u32;
    uint32_t plane_u32 = (uint32_t)(geom->plane_stride_bytes / 4ULL);

    if (prog && surf_idx >= 0 && (uint32_t)surf_idx < prog->surface_count) {
        const AneSurfaceDesc *sd = &prog->surfaces[surf_idx];
        if (sd->layout.valid &&
            sd->layout.row_stride_bytes >= (uint64_t)geom->grid_w * 2ULL &&
            (sd->layout.row_stride_bytes % 4ULL) == 0ULL &&
            sd->layout.plane_stride_bytes >= (uint64_t)geom->grid_h * sd->layout.row_stride_bytes &&
            (sd->layout.plane_stride_bytes % 4ULL) == 0ULL) {
            row_u32 = (uint32_t)(sd->layout.row_stride_bytes / 4ULL);
            plane_u32 = (uint32_t)(sd->layout.plane_stride_bytes / 4ULL);
        }
    }

    *out_row_u32 = row_u32;
    *out_plane_u32 = plane_u32;
}

void vk_ane_record_pack_commands(
    DeviceData *dev,
    VkAneFrameSlot *slot,
    const VkAneBankState *bank,
    bool acquire_in_foreign,
    VkCommandBuffer cmd,
    uint32_t queue_family_index,
    const Fsr4AneSentinelHeader *hdr,
    const Fsr4AneGeometry *geom,
    const Fsr4AneBoundResources *res)
{
    VkAneInteropState *st = &dev->ane;

    emit_pre_pack_barrier(dev, cmd);

    if (acquire_in_foreign) {
        emit_foreign_acquire(dev, cmd, bank->in_gpu.buffer, queue_family_index);
    }

    uint32_t row_stride_u32 = 0U;
    uint32_t plane_stride_u32 = 0U;
    resolve_surface_strides(&st->prog, st->prog.in_surface_index, geom,
                            &row_stride_u32, &plane_stride_u32);

    if (geom->s2d_factor == 2U && !res->input_is_buffer) {
        VkImageLayout lay0 = (res->in_layouts[0] != VK_IMAGE_LAYOUT_UNDEFINED)
                                 ? res->in_layouts[0]
                                 : VK_IMAGE_LAYOUT_GENERAL;
        VkImageLayout lay1 = (res->in_views[1] != VK_NULL_HANDLE &&
                              res->in_layouts[1] != VK_IMAGE_LAYOUT_UNDEFINED)
                                 ? res->in_layouts[1]
                                 : lay0;

        VkDescriptorImageInfo img0 = {
            .sampler = VK_NULL_HANDLE,
            .imageView = res->in_views[0],
            .imageLayout = lay0,
        };
        VkDescriptorImageInfo img1 = {
            .sampler = VK_NULL_HANDLE,
            .imageView = (res->in_views[1] != VK_NULL_HANDLE) ? res->in_views[1] : res->in_views[0],
            .imageLayout = lay1,
        };
        VkDescriptorBufferInfo buf_ane = {
            .buffer = bank->in_gpu.buffer,
            .offset = 0,
            .range = VK_WHOLE_SIZE,
        };

        VkWriteDescriptorSet writes[3];
        memset(writes, 0, sizeof(writes));
        writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[0].dstSet = slot->ds_pack;
        writes[0].dstBinding = 0U;
        writes[0].descriptorCount = 1U;
        writes[0].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        writes[0].pImageInfo = &img0;

        writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[1].dstSet = slot->ds_pack;
        writes[1].dstBinding = 1U;
        writes[1].descriptorCount = 1U;
        writes[1].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        writes[1].pImageInfo = &img1;

        writes[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[2].dstSet = slot->ds_pack;
        writes[2].dstBinding = 2U;
        writes[2].descriptorCount = 1U;
        writes[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[2].pBufferInfo = &buf_ane;

        dev->vt.UpdateDescriptorSets(dev->device, 3U, writes, 0, NULL);

        PackUnpackPushConstants pc;
        memset(&pc, 0, sizeof(pc));
        pc.grid_w = geom->grid_w;
        pc.grid_h = geom->grid_h;
        pc.channels = hdr->in_channels;
        pc.row_stride_u32 = row_stride_u32;
        pc.origin_x = hdr->tile_x;
        pc.origin_y = hdr->tile_y;
        pc.layout_dcr = ((hdr->flags & FSR4_ANE_FLAG_LAYOUT_DCR) != 0U) ? 1U : 0U;
        pc.plane_stride_u32 = plane_stride_u32;

        dev->vt.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, st->pipe_pack);
        dev->vt.CmdBindDescriptorSets(
            cmd, VK_PIPELINE_BIND_POINT_COMPUTE, st->pl_pack, 0U, 1U, &slot->ds_pack, 0U, NULL);
        dev->vt.CmdPushConstants(
            cmd, st->pl_pack, VK_SHADER_STAGE_COMPUTE_BIT, 0U, sizeof(pc), &pc);

        uint32_t pairs_x = (geom->grid_w + 1U) / 2U;
        uint32_t gx = (pairs_x + 15U) / 16U;
        uint32_t gy = (geom->grid_h + 7U) / 8U;
        dev->vt.CmdDispatch(cmd, gx, gy, 1U);
    } else {
        VkDescriptorBufferInfo src_bi = {
            .buffer = res->in_buffer,
            .offset = res->in_offset,
            .range = (res->in_range != 0U) ? res->in_range : VK_WHOLE_SIZE,
        };
        VkDescriptorBufferInfo dst_bi = {
            .buffer = bank->in_gpu.buffer,
            .offset = 0,
            .range = VK_WHOLE_SIZE,
        };

        VkWriteDescriptorSet writes[2];
        memset(writes, 0, sizeof(writes));
        writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[0].dstSet = slot->ds_planar_pack;
        writes[0].dstBinding = 0U;
        writes[0].descriptorCount = 1U;
        writes[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[0].pBufferInfo = &src_bi;

        writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[1].dstSet = slot->ds_planar_pack;
        writes[1].dstBinding = 1U;
        writes[1].descriptorCount = 1U;
        writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[1].pBufferInfo = &dst_bi;

        dev->vt.UpdateDescriptorSets(dev->device, 2U, writes, 0, NULL);

        PlanarCopyPushConstants pc;
        memset(&pc, 0, sizeof(pc));
        pc.grid_w = geom->grid_w;
        pc.grid_h = geom->grid_h;
        pc.channels = geom->ane_in_channels;
        pc.row_stride_u32 = row_stride_u32;
        pc.direction = 0U;
        pc.tight_is_fp32 = ((hdr->flags & FSR4_ANE_FLAG_BUFFER_FP32) != 0U) ? 1U : 0U;
        pc.tight_row_elems = geom->grid_w;
        pc.plane_stride_u32 = plane_stride_u32;

        dev->vt.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, st->pipe_planar);
        dev->vt.CmdBindDescriptorSets(
            cmd, VK_PIPELINE_BIND_POINT_COMPUTE, st->pl_planar, 0U, 1U, &slot->ds_planar_pack, 0U, NULL);
        dev->vt.CmdPushConstants(
            cmd, st->pl_planar, VK_SHADER_STAGE_COMPUTE_BIT, 0U, sizeof(pc), &pc);

        uint32_t pairs_per_row = (geom->grid_w + 1U) / 2U;
        uint32_t total = geom->ane_in_channels * geom->grid_h * pairs_per_row;
        uint32_t gx = (total + 255U) / 256U;
        dev->vt.CmdDispatch(cmd, gx, 1U, 1U);
    }

    emit_foreign_release(dev, cmd, bank->in_gpu.buffer, queue_family_index);
}

void vk_ane_record_unpack_commands(
    DeviceData *dev,
    VkAneFrameSlot *slot,
    const VkAneBankState *bank,
    VkCommandBuffer cmd,
    uint32_t queue_family_index,
    const Fsr4AneSentinelHeader *hdr,
    const Fsr4AneGeometry *geom,
    const Fsr4AneBoundResources *res)
{
    VkAneInteropState *st = &dev->ane;

    emit_foreign_acquire(dev, cmd, bank->out_gpu.buffer, queue_family_index);

    uint32_t row_stride_u32 = 0U;
    uint32_t plane_stride_u32 = 0U;
    resolve_surface_strides(&st->prog, st->prog.out_surface_index, geom,
                            &row_stride_u32, &plane_stride_u32);

    if (geom->s2d_factor == 2U && !res->output_is_buffer) {
        VkImageLayout lay0 = (res->out_layouts[0] != VK_IMAGE_LAYOUT_UNDEFINED)
                                 ? res->out_layouts[0]
                                 : VK_IMAGE_LAYOUT_GENERAL;
        VkImageLayout lay1 = (res->out_views[1] != VK_NULL_HANDLE &&
                              res->out_layouts[1] != VK_IMAGE_LAYOUT_UNDEFINED)
                                 ? res->out_layouts[1]
                                 : lay0;

        VkDescriptorBufferInfo buf_ane = {
            .buffer = bank->out_gpu.buffer,
            .offset = 0,
            .range = VK_WHOLE_SIZE,
        };
        VkDescriptorImageInfo img0 = {
            .sampler = VK_NULL_HANDLE,
            .imageView = res->out_views[0],
            .imageLayout = lay0,
        };
        VkDescriptorImageInfo img1 = {
            .sampler = VK_NULL_HANDLE,
            .imageView = (res->out_views[1] != VK_NULL_HANDLE) ? res->out_views[1] : res->out_views[0],
            .imageLayout = lay1,
        };

        VkWriteDescriptorSet writes[3];
        memset(writes, 0, sizeof(writes));
        writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[0].dstSet = slot->ds_unpack;
        writes[0].dstBinding = 0U;
        writes[0].descriptorCount = 1U;
        writes[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[0].pBufferInfo = &buf_ane;

        writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[1].dstSet = slot->ds_unpack;
        writes[1].dstBinding = 1U;
        writes[1].descriptorCount = 1U;
        writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        writes[1].pImageInfo = &img0;

        writes[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[2].dstSet = slot->ds_unpack;
        writes[2].dstBinding = 2U;
        writes[2].descriptorCount = 1U;
        writes[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        writes[2].pImageInfo = &img1;

        dev->vt.UpdateDescriptorSets(dev->device, 3U, writes, 0, NULL);

        PackUnpackPushConstants pc;
        memset(&pc, 0, sizeof(pc));
        pc.grid_w = geom->grid_w;
        pc.grid_h = geom->grid_h;
        pc.channels = hdr->out_channels;
        pc.row_stride_u32 = row_stride_u32;
        pc.origin_x = hdr->tile_x;
        pc.origin_y = hdr->tile_y;
        pc.layout_dcr = ((hdr->flags & FSR4_ANE_FLAG_LAYOUT_DCR) != 0U) ? 1U : 0U;
        pc.plane_stride_u32 = plane_stride_u32;

        dev->vt.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, st->pipe_unpack);
        dev->vt.CmdBindDescriptorSets(
            cmd, VK_PIPELINE_BIND_POINT_COMPUTE, st->pl_unpack, 0U, 1U, &slot->ds_unpack, 0U, NULL);
        dev->vt.CmdPushConstants(
            cmd, st->pl_unpack, VK_SHADER_STAGE_COMPUTE_BIT, 0U, sizeof(pc), &pc);

        uint32_t pairs_x = (geom->grid_w + 1U) / 2U;
        uint32_t gx = (pairs_x + 15U) / 16U;
        uint32_t gy = (geom->grid_h + 7U) / 8U;
        dev->vt.CmdDispatch(cmd, gx, gy, 1U);
    } else {
        VkDescriptorBufferInfo src_bi = {
            .buffer = bank->out_gpu.buffer,
            .offset = 0,
            .range = VK_WHOLE_SIZE,
        };
        VkDescriptorBufferInfo dst_bi = {
            .buffer = res->out_buffer,
            .offset = res->out_offset,
            .range = (res->out_range != 0U) ? res->out_range : VK_WHOLE_SIZE,
        };

        VkWriteDescriptorSet writes[2];
        memset(writes, 0, sizeof(writes));
        writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[0].dstSet = slot->ds_planar_unpack;
        writes[0].dstBinding = 0U;
        writes[0].descriptorCount = 1U;
        writes[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[0].pBufferInfo = &src_bi;

        writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[1].dstSet = slot->ds_planar_unpack;
        writes[1].dstBinding = 1U;
        writes[1].descriptorCount = 1U;
        writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[1].pBufferInfo = &dst_bi;

        dev->vt.UpdateDescriptorSets(dev->device, 2U, writes, 0, NULL);

        PlanarCopyPushConstants pc;
        memset(&pc, 0, sizeof(pc));
        pc.grid_w = geom->grid_w;
        pc.grid_h = geom->grid_h;
        pc.channels = geom->ane_out_channels;
        pc.row_stride_u32 = row_stride_u32;
        pc.direction = 1U;
        pc.tight_is_fp32 = ((hdr->flags & FSR4_ANE_FLAG_BUFFER_FP32) != 0U) ? 1U : 0U;
        pc.tight_row_elems = geom->grid_w;
        pc.plane_stride_u32 = plane_stride_u32;

        dev->vt.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, st->pipe_planar);
        dev->vt.CmdBindDescriptorSets(
            cmd, VK_PIPELINE_BIND_POINT_COMPUTE, st->pl_planar, 0U, 1U, &slot->ds_planar_unpack, 0U, NULL);
        dev->vt.CmdPushConstants(
            cmd, st->pl_planar, VK_SHADER_STAGE_COMPUTE_BIT, 0U, sizeof(pc), &pc);

        uint32_t total_elems = geom->ane_out_channels * geom->grid_h * geom->grid_w;
        uint32_t items = pc.tight_is_fp32 ? total_elems : ((total_elems + 1U) / 2U);
        uint32_t gx = (items + 255U) / 256U;
        dev->vt.CmdDispatch(cmd, gx, 1U, 1U);
    }

    emit_foreign_release(dev, cmd, bank->out_gpu.buffer, queue_family_index);
    if (res->status_buffer != VK_NULL_HANDLE) {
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
    emit_post_unpack_barrier(dev, cmd);
}

bool vk_ane_record_drain_commands_pair(
    DeviceData *dev,
    VkCommandBuffer cmd,
    VkBuffer in_buf0,
    VkBuffer in_buf1,
    uint32_t queue_family_index)
{
    if (cmd == VK_NULL_HANDLE || in_buf0 == VK_NULL_HANDLE ||
        !dev->vt.ResetCommandBuffer || !dev->vt.BeginCommandBuffer ||
        !dev->vt.EndCommandBuffer || !dev->vt.CmdPipelineBarrier) {
        return false;
    }
    if (dev->vt.ResetCommandBuffer(cmd, 0) != VK_SUCCESS) {
        return false;
    }
    VkCommandBufferBeginInfo bi;
    memset(&bi, 0, sizeof(bi));
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (dev->vt.BeginCommandBuffer(cmd, &bi) != VK_SUCCESS) {
        return false;
    }
    emit_foreign_acquire(dev, cmd, in_buf0, queue_family_index);
    if (in_buf1 != VK_NULL_HANDLE) {
        emit_foreign_acquire(dev, cmd, in_buf1, queue_family_index);
    }
    return dev->vt.EndCommandBuffer(cmd) == VK_SUCCESS;
}

bool vk_ane_record_drain_commands(
    DeviceData *dev,
    VkCommandBuffer cmd,
    VkBuffer in_buf,
    uint32_t queue_family_index)
{
    return vk_ane_record_drain_commands_pair(dev, cmd, in_buf, VK_NULL_HANDLE, queue_family_index);
}
