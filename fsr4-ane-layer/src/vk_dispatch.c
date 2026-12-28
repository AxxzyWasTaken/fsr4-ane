/* SPDX-License-Identifier: MIT */
#define _GNU_SOURCE

#include "layer_internal.h"
#include "vk_postpass_spirv.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static pthread_mutex_t g_layer_lock = PTHREAD_MUTEX_INITIALIZER;
static InstanceData *g_instances = NULL;
static PhysicalDeviceMapEntry *g_phys_devs = NULL;
static DeviceData *g_devices = NULL;
static TrackedQueue *g_queues = NULL;

/* Lock-free hot-path caches (updated under g_layer_lock; invalidated on destroy) */
static _Atomic uintptr_t g_fast_dev = 0U;
#define FAST_QUEUE_SLOTS 8U
static _Atomic uintptr_t g_fast_queues[FAST_QUEUE_SLOTS];
static _Atomic uint64_t  g_cmd_buf_free_gen = 1ULL;

#define CMD_TLS_SLOTS 64U
typedef struct CmdBufTlsEntry {
    VkCommandBuffer       cmd;
    TrackedCommandBuffer *cb;
} CmdBufTlsEntry;

typedef struct CmdBufTlsCache {
    uint64_t       free_gen;
    CmdBufTlsEntry entries[CMD_TLS_SLOTS];
} CmdBufTlsCache;

static _Thread_local CmdBufTlsCache g_cmd_tls;

#if UINTPTR_MAX == UINT64_MAX
_Static_assert(offsetof(TrackedCommandBuffer, next) < 64U,
               "TrackedCommandBuffer.next must reside in hot 64-byte header");
_Static_assert(offsetof(TrackedCommandBuffer, state_dirty) < 64U,
               "TrackedCommandBuffer.state_dirty must reside in hot 64-byte header");
_Static_assert(offsetof(TrackedCommandBuffer, has_push_desc_sets) < 64U,
               "TrackedCommandBuffer.has_push_desc_sets must reside in hot 64-byte header");
_Static_assert(offsetof(TrackedCommandBuffer, reset) == 64U,
               "TrackedCommandBuffer.reset must immediately follow 64-byte header");
#endif

static bool profile_env_enabled(void) {
    const char *env = getenv("FSR4_ANE_PROFILE");
    if (!env || env[0] == '\0') {
        env = getenv("AURORA_FSR4_ANE_PROFILE");
    }
    return (env && env[0] == '1');
}

static bool debug_enabled(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *env = getenv("AURORA_FSR4_ANE_DEBUG");
        if (!env || env[0] == '\0') {
            env = getenv("FSR4_ANE_DEBUG");
        }
        cached = (env && env[0] == '1') ? 1 : 0;
    }
    return cached != 0;
}

void layer_log_info(const char *fmt, ...) {
    if (!debug_enabled()) {
        return;
    }
    va_list ap;
    va_start(ap, fmt);
    fprintf(stderr, "[fsr4-ane] ");
    vfprintf(stderr, fmt, ap);
    fprintf(stderr, "\n");
    va_end(ap);
}

void layer_log_warn(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    fprintf(stderr, "[fsr4-ane] WARN: ");
    vfprintf(stderr, fmt, ap);
    fprintf(stderr, "\n");
    va_end(ap);
}

void layer_log_err(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    fprintf(stderr, "[fsr4-ane] ERROR: ");
    vfprintf(stderr, fmt, ap);
    fprintf(stderr, "\n");
    va_end(ap);
}

static inline uint64_t hash_u64(uint64_t v) {
    v ^= v >> 33;
    v *= 0xff51afd7ed558ccdULL;
    v ^= v >> 33;
    return v;
}

InstanceData *layer_find_instance(void *dispatch_key) {
    pthread_mutex_lock(&g_layer_lock);
    InstanceData *it = g_instances;
    while (it && it->dispatch_key != dispatch_key) {
        it = it->next;
    }
    pthread_mutex_unlock(&g_layer_lock);
    return it;
}

InstanceData *layer_find_instance_by_phys_dev(VkPhysicalDevice phys_dev) {
    void *key = vk_dispatch_key(phys_dev);
    pthread_mutex_lock(&g_layer_lock);
    PhysicalDeviceMapEntry *pe = g_phys_devs;
    while (pe && pe->phys_dev != phys_dev && pe->dispatch_key != key) {
        pe = pe->next;
    }
    InstanceData *inst = pe ? pe->inst : NULL;
    if (!inst) {
        InstanceData *it = g_instances;
        while (it && it->dispatch_key != key) {
            it = it->next;
        }
        inst = it;
    }
    pthread_mutex_unlock(&g_layer_lock);
    return inst;
}

DeviceData *layer_find_device(void *dispatch_key) {
    DeviceData *fast = (DeviceData *)atomic_load_explicit(&g_fast_dev, memory_order_acquire);
    if (__builtin_expect(fast != NULL && fast->dispatch_key == dispatch_key, 1)) {
        return fast;
    }
    pthread_mutex_lock(&g_layer_lock);
    DeviceData *it = g_devices;
    while (it && it->dispatch_key != dispatch_key) {
        it = it->next;
    }
    pthread_mutex_unlock(&g_layer_lock);
    return it;
}

TrackedQueue *layer_find_queue(VkQueue queue) {
    for (uint32_t i = 0; i < FAST_QUEUE_SLOTS; ++i) {
        TrackedQueue *q = (TrackedQueue *)atomic_load_explicit(&g_fast_queues[i], memory_order_acquire);
        if (!q) {
            continue;
        }
        if (q->queue == queue) {
            return q;
        }
    }
    pthread_mutex_lock(&g_layer_lock);
    TrackedQueue *it = g_queues;
    while (it && it->queue != queue) {
        it = it->next;
    }
    pthread_mutex_unlock(&g_layer_lock);
    return it;
}

TrackedCommandBuffer *layer_find_cmd_buf(VkCommandBuffer cmd) {
    if (__builtin_expect(cmd == VK_NULL_HANDLE, 0)) {
        return NULL;
    }
    uint64_t h = hash_u64((uint64_t)(uintptr_t)cmd);
    size_t idx = (size_t)(h & (CMD_TLS_SLOTS - 1U));
    uint64_t gen = atomic_load_explicit(&g_cmd_buf_free_gen, memory_order_acquire);
    if (__builtin_expect(g_cmd_tls.free_gen == gen, 1)) {
        if (__builtin_expect(g_cmd_tls.entries[idx].cmd == cmd, 1)) {
            return g_cmd_tls.entries[idx].cb;
        }
    } else {
        memset(g_cmd_tls.entries, 0, sizeof(g_cmd_tls.entries));
        g_cmd_tls.free_gen = gen;
    }

    DeviceData *dev = layer_find_device(vk_dispatch_key(cmd));
    if (!dev) {
        return NULL;
    }
    size_t b = (size_t)(h & (CMD_BUF_HASH_BUCKETS - 1U));
    size_t shard = b & (CMD_BUF_LOCK_SHARDS - 1U);
    pthread_rwlock_rdlock(&dev->cmd_buf_locks[shard]);
    TrackedCommandBuffer *it = dev->cmd_bufs[b];
    while (it && it->cmd != cmd) {
        it = it->next;
    }
    pthread_rwlock_unlock(&dev->cmd_buf_locks[shard]);

    if (it) {
        g_cmd_tls.entries[idx].cmd = cmd;
        g_cmd_tls.entries[idx].cb = it;
    }
    return it;
}

TrackedDescriptorSet *layer_find_desc_set_locked(DeviceData *dev, VkDescriptorSet set) {
    size_t b = (size_t)(hash_u64((uint64_t)(uintptr_t)set) & (HASH_BUCKETS - 1U));
    TrackedDescriptorSet *it = dev->desc_sets[b];
    while (it && it->set != set) {
        it = it->next;
    }
    return it;
}

TrackedDescriptorSet *layer_find_or_create_desc_set_wrlocked(
    DeviceData *dev, VkDescriptorSet set, VkDescriptorPool pool)
{
    TrackedDescriptorSet *existing = layer_find_desc_set_locked(dev, set);
    if (existing) {
        if (pool != VK_NULL_HANDLE) {
            existing->pool = pool;
        }
        return existing;
    }
    TrackedDescriptorSet *ds = (TrackedDescriptorSet *)calloc(1, sizeof(*ds));
    if (!ds) {
        return NULL;
    }
    ds->set = set;
    ds->pool = pool;
    size_t b = (size_t)(hash_u64((uint64_t)(uintptr_t)set) & (HASH_BUCKETS - 1U));
    ds->next = dev->desc_sets[b];
    dev->desc_sets[b] = ds;
    return ds;
}

void layer_remove_desc_set_wrlocked(DeviceData *dev, VkDescriptorSet set) {
    size_t b = (size_t)(hash_u64((uint64_t)(uintptr_t)set) & (HASH_BUCKETS - 1U));
    TrackedDescriptorSet **pp = &dev->desc_sets[b];
    while (*pp) {
        if ((*pp)->set == set) {
            TrackedDescriptorSet *rm = *pp;
            *pp = rm->next;
            free(rm);
            return;
        }
        pp = &(*pp)->next;
    }
}

void layer_remove_desc_sets_for_pool_wrlocked(DeviceData *dev, VkDescriptorPool pool) {
    for (size_t b = 0; b < HASH_BUCKETS; ++b) {
        TrackedDescriptorSet **pp = &dev->desc_sets[b];
        while (*pp) {
            if ((*pp)->pool == pool) {
                TrackedDescriptorSet *rm = *pp;
                *pp = rm->next;
                free(rm);
            } else {
                pp = &(*pp)->next;
            }
        }
    }
}

uint32_t layer_find_cmd_pool_qf_locked(DeviceData *dev, VkCommandPool pool) {
    size_t pb = (size_t)(hash_u64((uint64_t)(uintptr_t)pool) & (CMD_POOL_HASH_BUCKETS - 1U));
    TrackedCommandPool *it = dev->cmd_pools[pb];
    while (it) {
        if (it->pool == pool) {
            return it->queue_family_index;
        }
        it = it->next;
    }
    return 0U;
}

static VkImageAspectFlags aspect_for_format(VkFormat fmt) {
    switch (fmt) {
    case VK_FORMAT_D16_UNORM:
    case VK_FORMAT_X8_D24_UNORM_PACK32:
    case VK_FORMAT_D32_SFLOAT:
        return VK_IMAGE_ASPECT_DEPTH_BIT;
    case VK_FORMAT_S8_UINT:
        return VK_IMAGE_ASPECT_STENCIL_BIT;
    case VK_FORMAT_D16_UNORM_S8_UINT:
    case VK_FORMAT_D24_UNORM_S8_UINT:
    case VK_FORMAT_D32_SFLOAT_S8_UINT:
        return VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
    default:
        return VK_IMAGE_ASPECT_COLOR_BIT;
    }
}

TrackedImage *layer_find_image_locked(DeviceData *dev, VkImage image) {
    size_t b = (size_t)(hash_u64((uint64_t)(uintptr_t)image) & (IMAGE_HASH_BUCKETS - 1U));
    TrackedImage *it = dev->images[b];
    while (it && it->image != image) {
        it = it->next;
    }
    return it;
}

bool layer_lookup_image_info(
    DeviceData *dev, VkImage image, VkFormat *out_format, VkImageUsageFlags *out_usage)
{
    if (!dev || image == VK_NULL_HANDLE) {
        return false;
    }
    size_t b = (size_t)(hash_u64((uint64_t)(uintptr_t)image) & (IMAGE_HASH_BUCKETS - 1U));
    size_t shard = b & (IMAGE_LOCK_SHARDS - 1U);
    pthread_rwlock_rdlock(&dev->image_locks[shard]);
    TrackedImage *it = dev->images[b];
    while (it && it->image != image) {
        it = it->next;
    }
    bool found = (it != NULL);
    if (found) {
        if (out_format) {
            *out_format = it->format;
        }
        if (out_usage) {
            *out_usage = it->usage;
        }
    }
    pthread_rwlock_unlock(&dev->image_locks[shard]);
    return found;
}

VkImageView layer_get_or_create_cached_image_view(
    DeviceData *dev, VkImage image, VkFormat format_hint)
{
    if (!dev || image == VK_NULL_HANDLE || !dev->vt.CreateImageView) {
        return VK_NULL_HANDLE;
    }

    size_t b = (size_t)(hash_u64((uint64_t)(uintptr_t)image) & (HASH_BUCKETS - 1U));
    VkFormat eff_fmt = format_hint;

    if (eff_fmt == VK_FORMAT_UNDEFINED) {
        (void)layer_lookup_image_info(dev, image, &eff_fmt, NULL);
    }
    if (eff_fmt != VK_FORMAT_UNDEFINED) {
        pthread_rwlock_rdlock(&dev->handle_lock);
        CachedImageView *it = dev->cached_views[b];
        while (it) {
            if (it->image == image && it->format == eff_fmt) {
                VkImageView existing = it->view;
                pthread_rwlock_unlock(&dev->handle_lock);
                return existing;
            }
            it = it->next;
        }
        pthread_rwlock_unlock(&dev->handle_lock);
    }

    if (eff_fmt == VK_FORMAT_UNDEFINED) {
        layer_log_warn("Cannot create cached VkImageView: unknown format for VkImage %p",
                       (void *)(uintptr_t)image);
        return VK_NULL_HANDLE;
    }

    VkImageViewCreateInfo ivci;
    memset(&ivci, 0, sizeof(ivci));
    ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    ivci.image = image;
    ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    ivci.format = eff_fmt;
    ivci.components.r = VK_COMPONENT_SWIZZLE_IDENTITY;
    ivci.components.g = VK_COMPONENT_SWIZZLE_IDENTITY;
    ivci.components.b = VK_COMPONENT_SWIZZLE_IDENTITY;
    ivci.components.a = VK_COMPONENT_SWIZZLE_IDENTITY;
    ivci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    ivci.subresourceRange.baseMipLevel = 0U;
    ivci.subresourceRange.levelCount = 1U;
    ivci.subresourceRange.baseArrayLayer = 0U;
    ivci.subresourceRange.layerCount = 1U;

    VkImageView new_view = VK_NULL_HANDLE;
    VkResult res = dev->vt.CreateImageView(dev->device, &ivci, NULL, &new_view);
    if (res != VK_SUCCESS || new_view == VK_NULL_HANDLE) {
        layer_log_warn("vkCreateImageView failed for VkImage %p (fmt=%d res=%d)",
                       (void *)(uintptr_t)image, (int)eff_fmt, (int)res);
        return VK_NULL_HANDLE;
    }

    CachedImageView *entry = (CachedImageView *)calloc(1, sizeof(*entry));
    if (!entry) {
        if (dev->vt.DestroyImageView) {
            dev->vt.DestroyImageView(dev->device, new_view, NULL);
        }
        return VK_NULL_HANDLE;
    }
    entry->image = image;
    entry->format = eff_fmt;
    entry->view = new_view;

    VkImageView duplicate_to_destroy = VK_NULL_HANDLE;
    VkImageView result_view = new_view;

    pthread_rwlock_wrlock(&dev->handle_lock);
    CachedImageView *it = dev->cached_views[b];
    while (it) {
        if (it->image == image && it->format == eff_fmt) {
            result_view = it->view;
            duplicate_to_destroy = new_view;
            break;
        }
        it = it->next;
    }
    if (duplicate_to_destroy == VK_NULL_HANDLE) {
        entry->next = dev->cached_views[b];
        dev->cached_views[b] = entry;
        entry = NULL;
        atomic_fetch_add_explicit(&dev->cached_view_count, 1U, memory_order_release);
    }
    pthread_rwlock_unlock(&dev->handle_lock);

    if (duplicate_to_destroy != VK_NULL_HANDLE) {
        if (dev->vt.DestroyImageView) {
            dev->vt.DestroyImageView(dev->device, duplicate_to_destroy, NULL);
        }
        free(entry);
    }
    return result_view;
}

void layer_destroy_all_cached_image_views(DeviceData *dev) {
    if (!dev) {
        return;
    }
    CachedImageView *to_destroy = NULL;
    pthread_rwlock_wrlock(&dev->handle_lock);
    for (size_t b = 0; b < HASH_BUCKETS; ++b) {
        CachedImageView *it = dev->cached_views[b];
        while (it) {
            CachedImageView *nx = it->next;
            it->next = to_destroy;
            to_destroy = it;
            it = nx;
        }
        dev->cached_views[b] = NULL;
    }
    atomic_store_explicit(&dev->cached_view_count, 0U, memory_order_release);
    pthread_rwlock_unlock(&dev->handle_lock);

    while (to_destroy) {
        CachedImageView *nx = to_destroy->next;
        if (to_destroy->view != VK_NULL_HANDLE && dev->vt.DestroyImageView) {
            dev->vt.DestroyImageView(dev->device, to_destroy->view, NULL);
        }
        free(to_destroy);
        to_destroy = nx;
    }
}

void layer_reset_push_desc_set(TrackedPushDescSet *pds) {
    if (!pds) {
        return;
    }
    if (pds->writes) {
        for (uint32_t i = 0; i < pds->write_count; ++i) {
            if (pds->writes[i].image_infos) {
                free(pds->writes[i].image_infos);
            }
            if (pds->writes[i].buffer_infos) {
                free(pds->writes[i].buffer_infos);
            }
            if (pds->writes[i].texel_views) {
                free(pds->writes[i].texel_views);
            }
        }
    }
    pds->valid = false;
    pds->layout = VK_NULL_HANDLE;
    pds->write_count = 0U;
}

void layer_reset_cmd_buf_push_desc_sets(TrackedCommandBuffer *cb) {
    if (!cb) {
        return;
    }
    for (uint32_t bp = 0; bp < 2U; ++bp) {
        for (uint32_t s = 0; s < MAX_TRACKED_SETS; ++s) {
            if (cb->push_desc_sets[bp][s].valid || cb->push_desc_sets[bp][s].write_count > 0U) {
                layer_reset_push_desc_set(&cb->push_desc_sets[bp][s]);
            }
        }
    }
}

void layer_free_push_desc_set(TrackedPushDescSet *pds) {
    if (!pds) {
        return;
    }
    layer_reset_push_desc_set(pds);
    free(pds->writes);
    memset(pds, 0, sizeof(*pds));
}

void layer_free_cmd_buf_push_desc_sets(TrackedCommandBuffer *cb) {
    if (!cb) {
        return;
    }
    for (uint32_t bp = 0; bp < 2U; ++bp) {
        for (uint32_t s = 0; s < MAX_TRACKED_SETS; ++s) {
            layer_free_push_desc_set(&cb->push_desc_sets[bp][s]);
        }
    }
}

static void reset_cmd_buf_state(TrackedCommandBuffer *cb) {
    if (!cb->state_dirty) {
        return;
    }
    if (__builtin_expect(cb->has_push_desc_sets, 0)) {
        layer_reset_cmd_buf_push_desc_sets(cb);
        cb->has_push_desc_sets = false;
    }
    if (__builtin_expect(cb->reset.push_const_shadow_len > 0U, 0)) {
        memset(cb->push_const_shadow, 0, cb->reset.push_const_shadow_len);
    }
    if (__builtin_expect(cb->reset.has_sentinel, 0)) {
        cb->sentinel_program_gen = 0ULL;
        memset(&cb->sentinel_route, 0, sizeof(cb->sentinel_route));
        memset(&cb->sentinel_hdr, 0, sizeof(cb->sentinel_hdr));
        memset(&cb->sentinel_geom, 0, sizeof(cb->sentinel_geom));
        memset(&cb->sentinel_res, 0, sizeof(cb->sentinel_res));
    }

    cb->active_downstream_cmd = cb->cmd;
    memset(&cb->reset, 0, sizeof(cb->reset));
    cb->state_dirty = false;
}

static bool layer_try_begin_split_into(
    DeviceData *dev,
    TrackedCommandBuffer *cb,
    VkCommandBuffer prev_cmd,
    VkCommandBuffer *target_slot,
    bool set_split_active)
{
    if (!dev || !cb || !target_slot || cb->level != VK_COMMAND_BUFFER_LEVEL_PRIMARY) {
        return false;
    }
    if (cb->reset.active_render_pass != 0U ||
        cb->reset.active_query_depth != 0U ||
        cb->reset.active_cond_render_depth != 0U ||
        cb->reset.active_xfb_depth != 0U ||
        cb->reset.has_unreplayable_state ||
        cb->reset.bound_pipelines[2] != VK_NULL_HANDLE) {
        layer_log_warn("Cannot split cmdbuf mid-scope (rp=%u query=%u cond=%u xfb=%u unreplay=%d rt=%d); fallback",
                       cb->reset.active_render_pass, cb->reset.active_query_depth,
                       cb->reset.active_cond_render_depth, cb->reset.active_xfb_depth,
                       cb->reset.has_unreplayable_state ? 1 : 0,
                       cb->reset.bound_pipelines[2] != VK_NULL_HANDLE ? 1 : 0);
        return false;
    }
    if (!dev->vt.CreateCommandPool || !dev->vt.AllocateCommandBuffers ||
        !dev->vt.BeginCommandBuffer || !dev->vt.EndCommandBuffer ||
        !dev->vt.ResetCommandBuffer) {
        return false;
    }

    if (cb->split_pool == VK_NULL_HANDLE) {
        VkCommandPoolCreateInfo cpci;
        memset(&cpci, 0, sizeof(cpci));
        cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cpci.queueFamilyIndex = cb->queue_family_index;
        if (dev->vt.CreateCommandPool(dev->device, &cpci, NULL, &cb->split_pool) != VK_SUCCESS) {
            cb->split_pool = VK_NULL_HANDLE;
            return false;
        }
    }
    if (*target_slot == VK_NULL_HANDLE) {
        VkCommandBufferAllocateInfo cbai;
        memset(&cbai, 0, sizeof(cbai));
        cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool = cb->split_pool;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1U;
        if (dev->vt.AllocateCommandBuffers(dev->device, &cbai, target_slot) != VK_SUCCESS) {
            *target_slot = VK_NULL_HANDLE;
            return false;
        }
    }

    if (dev->vt.ResetCommandBuffer(*target_slot, 0) != VK_SUCCESS) {
        return false;
    }

    VkCommandBufferBeginInfo bi;
    memset(&bi, 0, sizeof(bi));
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = cb->reset.begin_flags &
               (VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT |
                VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT);
    if (dev->vt.BeginCommandBuffer(*target_slot, &bi) != VK_SUCCESS) {
        return false;
    }

    VkCommandBuffer post = *target_slot;

    /* Cleanly close active debug labels on prev_cmd before switching to post */
    if (cb->reset.label_depth > 0U && dev->vt.CmdEndDebugUtilsLabelEXT) {
        for (uint32_t i = 0; i < cb->reset.label_depth; ++i) {
            dev->vt.CmdEndDebugUtilsLabelEXT(prev_cmd);
        }
    }

    /* Re-open active debug labels in bottom-to-top order on cmd_post */
    if (cb->reset.label_depth > 0U && dev->vt.CmdBeginDebugUtilsLabelEXT) {
        for (uint32_t i = 0; i < cb->reset.label_depth; ++i) {
            VkDebugUtilsLabelEXT lbl;
            memset(&lbl, 0, sizeof(lbl));
            lbl.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_LABEL_EXT;
            lbl.pLabelName = cb->label_stack[i].name;
            memcpy(lbl.color, cb->label_stack[i].color, sizeof(lbl.color));
            dev->vt.CmdBeginDebugUtilsLabelEXT(post, &lbl);
        }
    }

    /* Replay pipelines (graphics, compute & ray tracing) */
    if (dev->vt.CmdBindPipeline) {
        if (cb->reset.bound_pipelines[0] != VK_NULL_HANDLE) {
            dev->vt.CmdBindPipeline(post, VK_PIPELINE_BIND_POINT_GRAPHICS, cb->reset.bound_pipelines[0]);
        }
        if (cb->reset.bound_pipelines[1] != VK_NULL_HANDLE) {
            dev->vt.CmdBindPipeline(post, VK_PIPELINE_BIND_POINT_COMPUTE, cb->reset.bound_pipelines[1]);
        }
        if (cb->reset.bound_pipelines[2] != VK_NULL_HANDLE) {
            dev->vt.CmdBindPipeline(post, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, cb->reset.bound_pipelines[2]);
        }
    }

    /* Replay VK_EXT_descriptor_heap bindings */
    if (cb->reset.has_resource_heap && dev->vt.CmdBindResourceHeapEXT) {
        dev->vt.CmdBindResourceHeapEXT(post, &cb->resource_heap);
    }
    if (cb->reset.has_sampler_heap && dev->vt.CmdBindSamplerHeapEXT) {
        dev->vt.CmdBindSamplerHeapEXT(post, &cb->sampler_heap);
    }

    /* Replay VK_EXT_descriptor_buffer bindings and offsets */
    if (cb->reset.has_desc_buffers && cb->reset.desc_buffer_count > 0U && dev->vt.CmdBindDescriptorBuffersEXT) {
        dev->vt.CmdBindDescriptorBuffersEXT(post, cb->reset.desc_buffer_count, cb->desc_buffers);
    }
    if (dev->vt.CmdSetDescriptorBufferOffsetsEXT) {
        for (uint32_t bp = 0; bp < 2U; ++bp) {
            VkPipelineBindPoint pbp =
                (bp == 0U) ? VK_PIPELINE_BIND_POINT_GRAPHICS : VK_PIPELINE_BIND_POINT_COMPUTE;
            for (uint32_t i = 0; i < cb->reset.db_offset_count[bp]; ++i) {
                const TrackedDescBufOffsets *r = &cb->db_offsets[bp][i];
                dev->vt.CmdSetDescriptorBufferOffsetsEXT(
                    post, pbp, r->layout, r->first_set, r->set_count,
                    r->buffer_indices, r->offsets);
            }
        }
    }
    if (dev->vt.CmdBindDescriptorBufferEmbeddedSamplersEXT) {
        for (uint32_t bp = 0; bp < 2U; ++bp) {
            VkPipelineBindPoint pbp =
                (bp == 0U) ? VK_PIPELINE_BIND_POINT_GRAPHICS : VK_PIPELINE_BIND_POINT_COMPUTE;
            for (uint32_t i = 0; i < cb->reset.emb_sampler_count[bp]; ++i) {
                dev->vt.CmdBindDescriptorBufferEmbeddedSamplersEXT(
                    post, pbp, cb->emb_samplers[bp][i].layout, cb->emb_samplers[bp][i].set);
            }
        }
    }

    /* Replay VkDescriptorSet bindings (graphics & compute) */
    if (dev->vt.CmdBindDescriptorSets) {
        for (uint32_t bp = 0; bp < 2U; ++bp) {
            VkPipelineBindPoint pbp =
                (bp == 0U) ? VK_PIPELINE_BIND_POINT_GRAPHICS : VK_PIPELINE_BIND_POINT_COMPUTE;
            for (uint32_t i = 0; i < cb->reset.ds_bind_count[bp]; ++i) {
                const TrackedDescSetBind *r = &cb->ds_binds[bp][i];
                dev->vt.CmdBindDescriptorSets(
                    post, pbp, r->layout, r->first_set, r->set_count, r->sets,
                    r->dyn_off_count, r->dyn_off_count ? r->dyn_offs : NULL);
            }
        }
    }

    /* High-2: Replay shadowed push descriptors (graphics & compute) */
    if (dev->vt.CmdPushDescriptorSetKHR || dev->vt.CmdPushDescriptorSet) {
        for (uint32_t bp = 0; bp < 2U; ++bp) {
            VkPipelineBindPoint pbp =
                (bp == 0U) ? VK_PIPELINE_BIND_POINT_GRAPHICS : VK_PIPELINE_BIND_POINT_COMPUTE;
            for (uint32_t s = 0; s < MAX_TRACKED_SETS; ++s) {
                const TrackedPushDescSet *pds = &cb->push_desc_sets[bp][s];
                if (!pds->valid || pds->write_count == 0U || !pds->writes) {
                    continue;
                }
                VkWriteDescriptorSet stack_writes[32];
                VkWriteDescriptorSet *warr = stack_writes;
                if (pds->write_count > 32U) {
                    warr = (VkWriteDescriptorSet *)malloc(
                        (size_t)pds->write_count * sizeof(VkWriteDescriptorSet));
                    if (!warr) {
                        continue;
                    }
                }
                for (uint32_t i = 0; i < pds->write_count; ++i) {
                    const TrackedPushDescWrite *pw = &pds->writes[i];
                    warr[i] = pw->write;
                    if (pw->kind == TRACKED_PUSH_DESC_IMAGE) {
                        warr[i].pImageInfo = pw->image_infos ? pw->image_infos : pw->inline_img;
                    } else if (pw->kind == TRACKED_PUSH_DESC_BUFFER) {
                        warr[i].pBufferInfo = pw->buffer_infos ? pw->buffer_infos : pw->inline_buf;
                    } else if (pw->kind == TRACKED_PUSH_DESC_TEXEL) {
                        warr[i].pTexelBufferView = pw->texel_views ? pw->texel_views : pw->inline_texel;
                    }
                }
                if (dev->vt.CmdPushDescriptorSetKHR) {
                    dev->vt.CmdPushDescriptorSetKHR(post, pbp, pds->layout, s, pds->write_count, warr);
                } else {
                    dev->vt.CmdPushDescriptorSet(post, pbp, pds->layout, s, pds->write_count, warr);
                }
                if (warr != stack_writes) {
                    free(warr);
                }
            }
        }
    }

    /* High-2: Replay shadowed push constants across ALL shader stages */
    if (cb->reset.push_const_entry_count > 0U) {
        for (uint32_t i = 0; i < cb->reset.push_const_entry_count; ++i) {
            const TrackedPushConstantEntry *e = &cb->push_const_entries[i];
            if (e->size == 0U) {
                continue;
            }
            if (dev->vt.CmdPushConstants) {
                dev->vt.CmdPushConstants(post, e->layout, e->stage_flags, e->offset, e->size, e->data);
            } else if (dev->vt.CmdPushConstants2 || dev->vt.CmdPushConstants2KHR) {
                VkPushConstantsInfo pci;
                memset(&pci, 0, sizeof(pci));
                pci.sType = VK_STRUCTURE_TYPE_PUSH_CONSTANTS_INFO;
                pci.layout = e->layout;
                pci.stageFlags = e->stage_flags;
                pci.offset = e->offset;
                pci.size = e->size;
                pci.pValues = e->data;
                if (dev->vt.CmdPushConstants2) {
                    dev->vt.CmdPushConstants2(post, &pci);
                } else {
                    dev->vt.CmdPushConstants2KHR(post, &pci);
                }
            }
        }
    }

    /* High-2: Replay shadowed vkCmdPushDataEXT ranges */
    if (cb->reset.push_data_entry_count > 0U && dev->vt.CmdPushDataEXT) {
        for (uint32_t i = 0; i < cb->reset.push_data_entry_count; ++i) {
            const TrackedPushDataEntry *e = &cb->push_data_entries[i];
            if (e->size == 0U) {
                continue;
            }
            VkPushDataInfoEXT pdi;
            memset(&pdi, 0, sizeof(pdi));
            pdi.sType = e->sType;
            pdi.offset = e->offset;
            pdi.data.address = e->data;
            pdi.data.size = e->size;
            dev->vt.CmdPushDataEXT(post, &pdi);
        }
    }

    /* Replay graphics dynamic state (viewports, scissors, vertex/index/XFB buffers, scalars) */
    if (cb->reset.has_viewports && cb->reset.viewport_count > 0U) {
        if (cb->reset.viewports_with_count && dev->vt.CmdSetViewportWithCount) {
            dev->vt.CmdSetViewportWithCount(post, cb->reset.viewport_count, cb->viewports);
        } else if (dev->vt.CmdSetViewport) {
            dev->vt.CmdSetViewport(post, 0U, cb->reset.viewport_count, cb->viewports);
        }
    }
    if (cb->reset.has_scissors && cb->reset.scissor_count > 0U) {
        if (cb->reset.scissors_with_count && dev->vt.CmdSetScissorWithCount) {
            dev->vt.CmdSetScissorWithCount(post, cb->reset.scissor_count, cb->scissors);
        } else if (dev->vt.CmdSetScissor) {
            dev->vt.CmdSetScissor(post, 0U, cb->reset.scissor_count, cb->scissors);
        }
    }
    if (cb->reset.vb_bound_mask != 0U) {
        for (uint32_t i = 0; i < MAX_TRACKED_VBS; ++i) {
            if ((cb->reset.vb_bound_mask & (1U << i)) == 0U) {
                continue;
            }
            if ((cb->vb_has_sizes[i] || cb->vb_has_strides[i]) && dev->vt.CmdBindVertexBuffers2) {
                dev->vt.CmdBindVertexBuffers2(
                    post, i, 1U, &cb->vb_buffers[i], &cb->vb_offsets[i],
                    cb->vb_has_sizes[i] ? &cb->vb_sizes[i] : NULL,
                    cb->vb_has_strides[i] ? &cb->vb_strides[i] : NULL);
            } else if (dev->vt.CmdBindVertexBuffers) {
                dev->vt.CmdBindVertexBuffers(post, i, 1U, &cb->vb_buffers[i], &cb->vb_offsets[i]);
            }
        }
    }
    if (cb->reset.has_index_buffer) {
        if (cb->ib_has_size && dev->vt.CmdBindIndexBuffer2) {
            dev->vt.CmdBindIndexBuffer2(post, cb->ib_buffer, cb->ib_offset, cb->ib_size, cb->ib_type);
        } else if (dev->vt.CmdBindIndexBuffer) {
            dev->vt.CmdBindIndexBuffer(post, cb->ib_buffer, cb->ib_offset, cb->ib_type);
        }
    }
    if (cb->reset.xfb_bound_mask != 0U && dev->vt.CmdBindTransformFeedbackBuffersEXT) {
        for (uint32_t i = 0; i < MAX_TRACKED_XFB_BUFS; ++i) {
            if ((cb->reset.xfb_bound_mask & (1U << i)) == 0U) {
                continue;
            }
            dev->vt.CmdBindTransformFeedbackBuffersEXT(
                post, i, 1U, &cb->xfb_buffers[i], &cb->xfb_offsets[i],
                cb->xfb_has_sizes[i] ? &cb->xfb_sizes[i] : NULL);
        }
    }
    if (cb->reset.has_blend_constants && dev->vt.CmdSetBlendConstants) {
        dev->vt.CmdSetBlendConstants(post, cb->blend_constants);
    }
    if (cb->reset.has_depth_bias && dev->vt.CmdSetDepthBias) {
        dev->vt.CmdSetDepthBias(post, cb->depth_bias_const, cb->depth_bias_clamp, cb->depth_bias_slope);
    }
    if (cb->reset.has_depth_bias_enable && dev->vt.CmdSetDepthBiasEnable) {
        dev->vt.CmdSetDepthBiasEnable(post, cb->depth_bias_enable);
    }
    if (cb->reset.has_depth_bounds && dev->vt.CmdSetDepthBounds) {
        dev->vt.CmdSetDepthBounds(post, cb->min_depth_bounds, cb->max_depth_bounds);
    }
    if (cb->reset.has_depth_test_enable && dev->vt.CmdSetDepthTestEnable) {
        dev->vt.CmdSetDepthTestEnable(post, cb->depth_test_enable);
    }
    if (cb->reset.has_depth_write_enable && dev->vt.CmdSetDepthWriteEnable) {
        dev->vt.CmdSetDepthWriteEnable(post, cb->depth_write_enable);
    }
    if (cb->reset.has_depth_compare_op && dev->vt.CmdSetDepthCompareOp) {
        dev->vt.CmdSetDepthCompareOp(post, cb->depth_compare_op);
    }
    if (cb->reset.has_depth_bounds_test_enable && dev->vt.CmdSetDepthBoundsTestEnable) {
        dev->vt.CmdSetDepthBoundsTestEnable(post, cb->depth_bounds_test_enable);
    }
    if (cb->reset.has_stencil_test_enable && dev->vt.CmdSetStencilTestEnable) {
        dev->vt.CmdSetStencilTestEnable(post, cb->stencil_test_enable);
    }
    if (cb->reset.has_stencil_op[0] && dev->vt.CmdSetStencilOp) {
        dev->vt.CmdSetStencilOp(post, VK_STENCIL_FACE_FRONT_BIT,
                                cb->stencil_fail_op[0], cb->stencil_pass_op[0],
                                cb->stencil_depth_fail_op[0], cb->stencil_compare_op[0]);
    }
    if (cb->reset.has_stencil_op[1] && dev->vt.CmdSetStencilOp) {
        dev->vt.CmdSetStencilOp(post, VK_STENCIL_FACE_BACK_BIT,
                                cb->stencil_fail_op[1], cb->stencil_pass_op[1],
                                cb->stencil_depth_fail_op[1], cb->stencil_compare_op[1]);
    }
    if (cb->reset.has_stencil_compare_mask[0] && dev->vt.CmdSetStencilCompareMask) {
        dev->vt.CmdSetStencilCompareMask(post, VK_STENCIL_FACE_FRONT_BIT, cb->stencil_compare_mask[0]);
    }
    if (cb->reset.has_stencil_compare_mask[1] && dev->vt.CmdSetStencilCompareMask) {
        dev->vt.CmdSetStencilCompareMask(post, VK_STENCIL_FACE_BACK_BIT, cb->stencil_compare_mask[1]);
    }
    if (cb->reset.has_stencil_ref[0] && dev->vt.CmdSetStencilReference) {
        dev->vt.CmdSetStencilReference(post, VK_STENCIL_FACE_FRONT_BIT, cb->stencil_ref[0]);
    }
    if (cb->reset.has_stencil_ref[1] && dev->vt.CmdSetStencilReference) {
        dev->vt.CmdSetStencilReference(post, VK_STENCIL_FACE_BACK_BIT, cb->stencil_ref[1]);
    }
    if (cb->reset.has_stencil_write_mask[0] && dev->vt.CmdSetStencilWriteMask) {
        dev->vt.CmdSetStencilWriteMask(post, VK_STENCIL_FACE_FRONT_BIT, cb->stencil_write_mask[0]);
    }
    if (cb->reset.has_stencil_write_mask[1] && dev->vt.CmdSetStencilWriteMask) {
        dev->vt.CmdSetStencilWriteMask(post, VK_STENCIL_FACE_BACK_BIT, cb->stencil_write_mask[1]);
    }
    if (cb->reset.has_cull_mode && dev->vt.CmdSetCullMode) {
        dev->vt.CmdSetCullMode(post, cb->cull_mode);
    }
    if (cb->reset.has_front_face && dev->vt.CmdSetFrontFace) {
        dev->vt.CmdSetFrontFace(post, cb->front_face);
    }
    if (cb->reset.has_prim_topology && dev->vt.CmdSetPrimitiveTopology) {
        dev->vt.CmdSetPrimitiveTopology(post, cb->prim_topology);
    }
    if (cb->reset.has_prim_restart_enable && dev->vt.CmdSetPrimitiveRestartEnable) {
        dev->vt.CmdSetPrimitiveRestartEnable(post, cb->prim_restart_enable);
    }
    if (cb->reset.has_rasterizer_discard_enable && dev->vt.CmdSetRasterizerDiscardEnable) {
        dev->vt.CmdSetRasterizerDiscardEnable(post, cb->rasterizer_discard_enable);
    }
    if (cb->reset.has_patch_ctrl_pts && dev->vt.CmdSetPatchControlPointsEXT) {
        dev->vt.CmdSetPatchControlPointsEXT(post, cb->patch_ctrl_pts);
    }
    if (cb->reset.has_logic_op && dev->vt.CmdSetLogicOpEXT) {
        dev->vt.CmdSetLogicOpEXT(post, cb->logic_op);
    }
    if (cb->reset.has_color_write_enable && cb->reset.color_write_enable_count > 0U && dev->vt.CmdSetColorWriteEnableEXT) {
        dev->vt.CmdSetColorWriteEnableEXT(post, cb->reset.color_write_enable_count, cb->color_write_enables);
    }
    if (cb->reset.has_vertex_input && dev->vt.CmdSetVertexInputEXT) {
        dev->vt.CmdSetVertexInputEXT(
            post, cb->reset.vi_binding_count, cb->reset.vi_binding_count ? cb->vi_bindings : NULL,
            cb->reset.vi_attrib_count, cb->reset.vi_attrib_count ? cb->vi_attribs : NULL);
    }
    if (cb->reset.has_sample_locations && dev->vt.CmdSetSampleLocationsEXT) {
        VkSampleLocationsInfoEXT sli = cb->sample_locations_info;
        sli.pNext = NULL;
        sli.pSampleLocations = sli.sampleLocationsCount ? cb->sample_locations_pts : NULL;
        dev->vt.CmdSetSampleLocationsEXT(post, &sli);
    }
    if (cb->reset.has_rasterization_samples && dev->vt.CmdSetRasterizationSamplesEXT) {
        dev->vt.CmdSetRasterizationSamplesEXT(post, cb->rasterization_samples);
    }
    if (cb->reset.has_polygon_mode && dev->vt.CmdSetPolygonModeEXT) {
        dev->vt.CmdSetPolygonModeEXT(post, cb->polygon_mode);
    }
    if (cb->reset.has_alpha_to_coverage_enable && dev->vt.CmdSetAlphaToCoverageEnableEXT) {
        dev->vt.CmdSetAlphaToCoverageEnableEXT(post, cb->alpha_to_coverage_enable);
    }
    if (cb->reset.color_blend_enable_mask != 0U && dev->vt.CmdSetColorBlendEnableEXT) {
        for (uint32_t i = 0; i < MAX_TRACKED_COLOR_ATTACHMENTS; ++i) {
            if ((cb->reset.color_blend_enable_mask & (1U << i)) != 0U) {
                dev->vt.CmdSetColorBlendEnableEXT(post, i, 1U, &cb->color_blend_enables[i]);
            }
        }
    }
    if (cb->reset.color_blend_eq_mask != 0U && dev->vt.CmdSetColorBlendEquationEXT) {
        for (uint32_t i = 0; i < MAX_TRACKED_COLOR_ATTACHMENTS; ++i) {
            if ((cb->reset.color_blend_eq_mask & (1U << i)) != 0U) {
                dev->vt.CmdSetColorBlendEquationEXT(post, i, 1U, &cb->color_blend_eqs[i]);
            }
        }
    }
    if (cb->reset.color_write_mask_mask != 0U && dev->vt.CmdSetColorWriteMaskEXT) {
        for (uint32_t i = 0; i < MAX_TRACKED_COLOR_ATTACHMENTS; ++i) {
            if ((cb->reset.color_write_mask_mask & (1U << i)) != 0U) {
                dev->vt.CmdSetColorWriteMaskEXT(post, i, 1U, &cb->color_write_masks[i]);
            }
        }
    }
    if (cb->reset.has_fragment_shading_rate && dev->vt.CmdSetFragmentShadingRateKHR) {
        dev->vt.CmdSetFragmentShadingRateKHR(post, &cb->fragment_size, cb->fragment_combiner_ops);
    }

    cb->active_downstream_cmd = post;
    cb->state_dirty = true;
    if (set_split_active) {
        cb->reset.split_active = true;
        cb->reset.split_post_has_cmds = false;
    }
    return true;
}

bool layer_try_begin_cmd_post_split(DeviceData *dev, TrackedCommandBuffer *cb) {
    if (!cb || cb->reset.split_active) {
        return false;
    }
    return layer_try_begin_split_into(dev, cb, cb->cmd, &cb->split_cmd_post, true);
}

bool layer_try_begin_mlfi_split(DeviceData *dev, TrackedCommandBuffer *cb, uint32_t split_idx) {
    if (!cb || split_idx >= MLFI_MAX_SPLITS || cb->reset.split_active) {
        return false;
    }
    return layer_try_begin_split_into(
        dev, cb, cb->active_downstream_cmd, &cb->mlfi_seg_cmds[split_idx], false);
}

static VkLayerInstanceCreateInfo *find_instance_chain_info(const VkInstanceCreateInfo *pCreateInfo) {
    VkLayerInstanceCreateInfo *ci = (VkLayerInstanceCreateInfo *)pCreateInfo->pNext;
    while (ci && !(ci->sType == VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO &&
                   ci->function == VK_LAYER_LINK_INFO)) {
        ci = (VkLayerInstanceCreateInfo *)ci->pNext;
    }
    return ci;
}

static VkLayerDeviceCreateInfo *find_device_chain_info(const VkDeviceCreateInfo *pCreateInfo) {
    VkLayerDeviceCreateInfo *ci = (VkLayerDeviceCreateInfo *)pCreateInfo->pNext;
    while (ci && !(ci->sType == VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO &&
                   ci->function == VK_LAYER_LINK_INFO)) {
        ci = (VkLayerDeviceCreateInfo *)ci->pNext;
    }
    return ci;
}

static int parse_timeout_env(void) {
    const char *env = getenv("AURORA_FSR4_ANE_TIMEOUT_MS");
    if (!env || env[0] == '\0') {
        return ANE_DEFAULT_TIMEOUT_MS;
    }
    long v = strtol(env, NULL, 10);
    if (v < ANE_MIN_TIMEOUT_MS) {
        return ANE_MIN_TIMEOUT_MS;
    }
    if (v > ANE_MAX_TIMEOUT_MS) {
        return ANE_MAX_TIMEOUT_MS;
    }
    return (int)v;
}

static bool ext_list_contains(const char *const *list, uint32_t count, const char *name) {
    for (uint32_t i = 0; i < count; ++i) {
        if (list[i] && strcmp(list[i], name) == 0) {
            return true;
        }
    }
    return false;
}

static bool phys_dev_supports_ext(
    const VkExtensionProperties *props, uint32_t count, const char *name)
{
    for (uint32_t i = 0; i < count; ++i) {
        if (strcmp(props[i].extensionName, name) == 0) {
            return true;
        }
    }
    return false;
}

/* -------------------------------------------------------------------------
 * Instance / PhysicalDevice interception
 * ------------------------------------------------------------------------- */

static VKAPI_ATTR VkResult VKAPI_CALL layer_vkCreateInstance(
    const VkInstanceCreateInfo *pCreateInfo,
    const VkAllocationCallbacks *pAllocator,
    VkInstance *pInstance)
{
    VkLayerInstanceCreateInfo *chain = find_instance_chain_info(pCreateInfo);
    if (!chain || !chain->u.pLayerInfo) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }

    PFN_vkGetInstanceProcAddr gipa = chain->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    chain->u.pLayerInfo = chain->u.pLayerInfo->pNext;

    PFN_vkCreateInstance next_create =
        (PFN_vkCreateInstance)gipa(VK_NULL_HANDLE, "vkCreateInstance");
    if (!next_create) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }

    VkResult res = next_create(pCreateInfo, pAllocator, pInstance);
    if (res != VK_SUCCESS) {
        return res;
    }

    InstanceData *inst = (InstanceData *)calloc(1, sizeof(*inst));
    if (!inst) {
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }
    inst->instance = *pInstance;
    inst->dispatch_key = vk_dispatch_key(*pInstance);
    inst->api_version = (pCreateInfo->pApplicationInfo && pCreateInfo->pApplicationInfo->apiVersion)
                            ? pCreateInfo->pApplicationInfo->apiVersion
                            : VK_API_VERSION_1_0;

    inst->vt.GetInstanceProcAddr = gipa;
    inst->vt.DestroyInstance =
        (PFN_vkDestroyInstance)gipa(*pInstance, "vkDestroyInstance");
    inst->vt.EnumeratePhysicalDevices =
        (PFN_vkEnumeratePhysicalDevices)gipa(*pInstance, "vkEnumeratePhysicalDevices");
    inst->vt.EnumerateDeviceExtensionProperties =
        (PFN_vkEnumerateDeviceExtensionProperties)gipa(*pInstance, "vkEnumerateDeviceExtensionProperties");
    inst->vt.GetPhysicalDeviceProperties =
        (PFN_vkGetPhysicalDeviceProperties)gipa(*pInstance, "vkGetPhysicalDeviceProperties");
    inst->vt.GetPhysicalDeviceFeatures2 =
        (PFN_vkGetPhysicalDeviceFeatures2)gipa(*pInstance, "vkGetPhysicalDeviceFeatures2");
    if (!inst->vt.GetPhysicalDeviceFeatures2) {
        inst->vt.GetPhysicalDeviceFeatures2 =
            (PFN_vkGetPhysicalDeviceFeatures2)gipa(*pInstance, "vkGetPhysicalDeviceFeatures2KHR");
    }
    inst->vt.GetPhysicalDeviceCooperativeMatrixPropertiesKHR =
        (PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR)gipa(
            *pInstance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
    inst->vt.GetPhysicalDeviceMemoryProperties =
        (PFN_vkGetPhysicalDeviceMemoryProperties)gipa(*pInstance, "vkGetPhysicalDeviceMemoryProperties");
    inst->vt.GetPhysicalDeviceExternalBufferProperties =
        (PFN_vkGetPhysicalDeviceExternalBufferProperties)gipa(*pInstance, "vkGetPhysicalDeviceExternalBufferProperties");
    if (!inst->vt.GetPhysicalDeviceExternalBufferProperties) {
        inst->vt.GetPhysicalDeviceExternalBufferProperties =
            (PFN_vkGetPhysicalDeviceExternalBufferProperties)gipa(*pInstance, "vkGetPhysicalDeviceExternalBufferPropertiesKHR");
    }
    inst->vt.GetPhysicalDeviceExternalSemaphoreProperties =
        (PFN_vkGetPhysicalDeviceExternalSemaphoreProperties)gipa(*pInstance, "vkGetPhysicalDeviceExternalSemaphoreProperties");
    if (!inst->vt.GetPhysicalDeviceExternalSemaphoreProperties) {
        inst->vt.GetPhysicalDeviceExternalSemaphoreProperties =
            (PFN_vkGetPhysicalDeviceExternalSemaphoreProperties)gipa(*pInstance, "vkGetPhysicalDeviceExternalSemaphorePropertiesKHR");
    }
    inst->vt.CreateDevice =
        (PFN_vkCreateDevice)gipa(*pInstance, "vkCreateDevice");

    pthread_mutex_lock(&g_layer_lock);
    inst->next = g_instances;
    g_instances = inst;
    pthread_mutex_unlock(&g_layer_lock);

    layer_log_info("Initialized %s on VkInstance %p", LAYER_NAME, (void *)*pInstance);
    return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL layer_vkDestroyInstance(
    VkInstance instance,
    const VkAllocationCallbacks *pAllocator)
{
    if (instance == VK_NULL_HANDLE) {
        return;
    }
    void *key = vk_dispatch_key(instance);
    InstanceData *inst = NULL;

    pthread_mutex_lock(&g_layer_lock);
    InstanceData **pp = &g_instances;
    while (*pp) {
        if ((*pp)->dispatch_key == key) {
            inst = *pp;
            *pp = inst->next;
            break;
        }
        pp = &(*pp)->next;
    }
    if (inst) {
        PhysicalDeviceMapEntry **pe = &g_phys_devs;
        while (*pe) {
            if ((*pe)->inst == inst) {
                PhysicalDeviceMapEntry *rm = *pe;
                *pe = rm->next;
                free(rm);
            } else {
                pe = &(*pe)->next;
            }
        }
    }
    pthread_mutex_unlock(&g_layer_lock);

    if (inst) {
        if (inst->vt.DestroyInstance) {
            inst->vt.DestroyInstance(instance, pAllocator);
        }
        free(inst);
    }
}

static VKAPI_ATTR VkResult VKAPI_CALL layer_vkEnumeratePhysicalDevices(
    VkInstance instance,
    uint32_t *pPhysicalDeviceCount,
    VkPhysicalDevice *pPhysicalDevices)
{
    InstanceData *inst = layer_find_instance(vk_dispatch_key(instance));
    if (!inst || !inst->vt.EnumeratePhysicalDevices) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    VkResult res = inst->vt.EnumeratePhysicalDevices(instance, pPhysicalDeviceCount, pPhysicalDevices);
    if ((res == VK_SUCCESS || res == VK_INCOMPLETE) && pPhysicalDevices && pPhysicalDeviceCount) {
        pthread_mutex_lock(&g_layer_lock);
        for (uint32_t i = 0; i < *pPhysicalDeviceCount; ++i) {
            VkPhysicalDevice pd = pPhysicalDevices[i];
            PhysicalDeviceMapEntry *it = g_phys_devs;
            bool found = false;
            while (it) {
                if (it->phys_dev == pd) {
                    it->inst = inst;
                    found = true;
                    break;
                }
                it = it->next;
            }
            if (!found) {
                PhysicalDeviceMapEntry *e = (PhysicalDeviceMapEntry *)calloc(1, sizeof(*e));
                if (e) {
                    e->phys_dev = pd;
                    e->dispatch_key = vk_dispatch_key(pd);
                    e->inst = inst;
                    e->next = g_phys_devs;
                    g_phys_devs = e;
                }
            }
        }
        pthread_mutex_unlock(&g_layer_lock);
    }
    return res;
}

/* -------------------------------------------------------------------------
 * Device / Queue / Pool / CommandBuffer interception
 * ------------------------------------------------------------------------- */

static const char *const kRequiredDeviceExts[] = {
    VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME,
    VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME,
    VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME,
    VK_EXT_QUEUE_FAMILY_FOREIGN_EXTENSION_NAME,
};

static const char *const kOptionalHybridDeviceExts[] = {
    VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME,
    VK_KHR_16BIT_STORAGE_EXTENSION_NAME,
    VK_KHR_VULKAN_MEMORY_MODEL_EXTENSION_NAME,
    VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME,
    VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME,
#ifdef VK_EXT_PIPELINE_ROBUSTNESS_EXTENSION_NAME
    VK_EXT_PIPELINE_ROBUSTNESS_EXTENSION_NAME,
#endif
};

static bool phys_dev_supports_cmat_f16_8x8(
    const InstanceData *inst,
    VkPhysicalDevice physicalDevice)
{
    if (!inst || !inst->vt.GetPhysicalDeviceCooperativeMatrixPropertiesKHR) {
        return false;
    }
    uint32_t count = 0U;
    if (inst->vt.GetPhysicalDeviceCooperativeMatrixPropertiesKHR(
            physicalDevice, &count, NULL) != VK_SUCCESS || count == 0U) {
        return false;
    }
    VkCooperativeMatrixPropertiesKHR *props =
        (VkCooperativeMatrixPropertiesKHR *)calloc(count, sizeof(*props));
    if (!props) {
        return false;
    }
    for (uint32_t i = 0U; i < count; ++i) {
        props[i].sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
    }
    bool found = false;
    if (inst->vt.GetPhysicalDeviceCooperativeMatrixPropertiesKHR(
            physicalDevice, &count, props) == VK_SUCCESS) {
        for (uint32_t i = 0U; i < count; ++i) {
            if (props[i].MSize == 8U && props[i].NSize == 8U && props[i].KSize == 8U &&
                props[i].AType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                props[i].BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                props[i].CType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                props[i].ResultType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                props[i].scope == VK_SCOPE_SUBGROUP_KHR) {
                found = true;
                break;
            }
        }
    }
    free(props);
    return found;
}

static VKAPI_ATTR VkResult VKAPI_CALL layer_vkCreateDevice(
    VkPhysicalDevice physicalDevice,
    const VkDeviceCreateInfo *pCreateInfo,
    const VkAllocationCallbacks *pAllocator,
    VkDevice *pDevice)
{
    VkLayerDeviceCreateInfo *chain = find_device_chain_info(pCreateInfo);
    if (!chain || !chain->u.pLayerInfo) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }

    PFN_vkGetInstanceProcAddr gipa = chain->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    PFN_vkGetDeviceProcAddr gdpa = chain->u.pLayerInfo->pfnNextGetDeviceProcAddr;
    chain->u.pLayerInfo = chain->u.pLayerInfo->pNext;

    PFN_vkCreateDevice next_create =
        (PFN_vkCreateDevice)gipa(VK_NULL_HANDLE, "vkCreateDevice");
    if (!next_create) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }

    InstanceData *inst = layer_find_instance_by_phys_dev(physicalDevice);

    /* Query supported physical device extensions to auto-enable ANE & hybrid GPU extensions */
    VkExtensionProperties *avail_exts = NULL;
    uint32_t avail_count = 0;
    if (inst && inst->vt.EnumerateDeviceExtensionProperties) {
        if (inst->vt.EnumerateDeviceExtensionProperties(physicalDevice, NULL, &avail_count, NULL) == VK_SUCCESS &&
            avail_count > 0U) {
            avail_exts = (VkExtensionProperties *)calloc(avail_count, sizeof(*avail_exts));
            if (avail_exts) {
                if (inst->vt.EnumerateDeviceExtensionProperties(
                        physicalDevice, NULL, &avail_count, avail_exts) != VK_SUCCESS) {
                    free(avail_exts);
                    avail_exts = NULL;
                    avail_count = 0;
                }
            }
        }
    }

    bool phys_has_cmat_ext =
        avail_exts && phys_dev_supports_ext(avail_exts, avail_count, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
#ifdef VK_EXT_PIPELINE_ROBUSTNESS_EXTENSION_NAME
    bool phys_has_pr_ext =
        avail_exts && phys_dev_supports_ext(avail_exts, avail_count, VK_EXT_PIPELINE_ROBUSTNESS_EXTENSION_NAME);
#else
    bool phys_has_pr_ext = false;
#endif

    /* Query physical device FP16 / 16-bit storage / Vulkan memory model / Timeline Semaphore /
     * Buffer Device Address / shaderInt64 / Cooperative Matrix / Pipeline Robustness support */
    bool phys_f16 = false;
    bool phys_16bit = false;
    bool phys_vmm = false;
    bool phys_timeline = false;
    bool phys_bda = false;
    bool phys_int64 = false;
    bool phys_cmat = false;
    bool phys_cmat_8x8 = false;
    bool phys_pr = false;
    if (inst && inst->vt.GetPhysicalDeviceFeatures2) {
#ifdef VK_EXT_PIPELINE_ROBUSTNESS_EXTENSION_NAME
        VkPhysicalDevicePipelineRobustnessFeaturesEXT q_pr;
        memset(&q_pr, 0, sizeof(q_pr));
        q_pr.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_ROBUSTNESS_FEATURES_EXT;
#endif
        VkPhysicalDeviceCooperativeMatrixFeaturesKHR q_cmat;
        memset(&q_cmat, 0, sizeof(q_cmat));
        q_cmat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
#ifdef VK_EXT_PIPELINE_ROBUSTNESS_EXTENSION_NAME
        q_cmat.pNext = phys_has_pr_ext ? (void *)&q_pr : NULL;
#endif

        VkPhysicalDeviceBufferDeviceAddressFeatures q_bda;
        memset(&q_bda, 0, sizeof(q_bda));
        q_bda.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES;
        if (phys_has_cmat_ext) {
            q_bda.pNext = (void *)&q_cmat;
        }
#ifdef VK_EXT_PIPELINE_ROBUSTNESS_EXTENSION_NAME
        else if (phys_has_pr_ext) {
            q_bda.pNext = (void *)&q_pr;
        }
#endif

        VkPhysicalDeviceTimelineSemaphoreFeatures q_tl;
        memset(&q_tl, 0, sizeof(q_tl));
        q_tl.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES;
        q_tl.pNext = &q_bda;

        VkPhysicalDeviceVulkanMemoryModelFeatures q_vmm;
        memset(&q_vmm, 0, sizeof(q_vmm));
        q_vmm.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES;
        q_vmm.pNext = &q_tl;

        VkPhysicalDevice16BitStorageFeatures q_16bit;
        memset(&q_16bit, 0, sizeof(q_16bit));
        q_16bit.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
        q_16bit.pNext = &q_vmm;

        VkPhysicalDeviceShaderFloat16Int8Features q_f16i8;
        memset(&q_f16i8, 0, sizeof(q_f16i8));
        q_f16i8.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
        q_f16i8.pNext = &q_16bit;

        VkPhysicalDeviceFeatures2 q_f2;
        memset(&q_f2, 0, sizeof(q_f2));
        q_f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        q_f2.pNext = &q_f16i8;

        inst->vt.GetPhysicalDeviceFeatures2(physicalDevice, &q_f2);
        phys_f16 = (q_f16i8.shaderFloat16 != VK_FALSE);
        phys_16bit = (q_16bit.storageBuffer16BitAccess != VK_FALSE);
        phys_vmm = (q_vmm.vulkanMemoryModel != VK_FALSE) &&
                   (q_vmm.vulkanMemoryModelDeviceScope != VK_FALSE);
        phys_timeline = (q_tl.timelineSemaphore != VK_FALSE);
        phys_bda = (q_bda.bufferDeviceAddress != VK_FALSE);
        phys_int64 = (q_f2.features.shaderInt64 != VK_FALSE);
        phys_cmat = phys_has_cmat_ext && (q_cmat.cooperativeMatrix != VK_FALSE);
        if (phys_cmat) {
            phys_cmat_8x8 = phys_dev_supports_cmat_f16_8x8(inst, physicalDevice);
        }
#ifdef VK_EXT_PIPELINE_ROBUSTNESS_EXTENSION_NAME
        phys_pr = phys_has_pr_ext && (q_pr.pipelineRobustness != VK_FALSE);
#endif
    }

    VkDeviceCreateInfo mod_ci = *pCreateInfo;
    const char **ext_names = NULL;
    uint32_t orig_count = pCreateInfo->enabledExtensionCount;
    uint32_t new_count = orig_count;

    size_t req_n = sizeof(kRequiredDeviceExts) / sizeof(kRequiredDeviceExts[0]);
    size_t opt_n = sizeof(kOptionalHybridDeviceExts) / sizeof(kOptionalHybridDeviceExts[0]);
    ext_names = (const char **)calloc(orig_count + req_n + opt_n, sizeof(const char *));
    if (ext_names) {
        for (uint32_t i = 0; i < orig_count; ++i) {
            ext_names[i] = pCreateInfo->ppEnabledExtensionNames[i];
        }
        for (size_t r = 0; r < req_n; ++r) {
            const char *name = kRequiredDeviceExts[r];
            if (!ext_list_contains(ext_names, new_count, name) &&
                avail_exts && phys_dev_supports_ext(avail_exts, avail_count, name)) {
                ext_names[new_count++] = name;
                layer_log_info("Auto-enabling device extension %s", name);
            }
        }
        for (size_t r = 0; r < opt_n; ++r) {
            const char *name = kOptionalHybridDeviceExts[r];
            if (!ext_list_contains(ext_names, new_count, name) &&
                avail_exts && phys_dev_supports_ext(avail_exts, avail_count, name)) {
                ext_names[new_count++] = name;
                layer_log_info("Auto-enabling hybrid GPU extension %s", name);
            }
        }
        mod_ci.enabledExtensionCount = new_count;
        mod_ci.ppEnabledExtensionNames = ext_names;
    }

    /* Inspect caller's pNext chain to enable FP16/16-bit/VMM/timeline/BDA/int64/cmat without duplicating sTypes */
    VkPhysicalDeviceFeatures2 *caller_f2 = NULL;
    VkPhysicalDeviceVulkan11Features *caller_v11 = NULL;
    VkPhysicalDeviceVulkan12Features *caller_v12 = NULL;
    VkPhysicalDevice16BitStorageFeatures *caller_16bit = NULL;
    VkPhysicalDeviceShaderFloat16Int8Features *caller_f16i8 = NULL;
    VkPhysicalDeviceVulkanMemoryModelFeatures *caller_vmm = NULL;
    VkPhysicalDeviceTimelineSemaphoreFeatures *caller_tl = NULL;
    VkPhysicalDeviceBufferDeviceAddressFeatures *caller_bda = NULL;
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR *caller_cmat = NULL;
#ifdef VK_EXT_PIPELINE_ROBUSTNESS_EXTENSION_NAME
    VkPhysicalDevicePipelineRobustnessFeaturesEXT *caller_pr = NULL;
#endif
    for (const VkBaseInStructure *cur = (const VkBaseInStructure *)pCreateInfo->pNext;
         cur != NULL; cur = cur->pNext) {
        if (cur->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2) {
            caller_f2 = (VkPhysicalDeviceFeatures2 *)(uintptr_t)cur;
        } else if (cur->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES) {
            caller_v11 = (VkPhysicalDeviceVulkan11Features *)(uintptr_t)cur;
        } else if (cur->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES) {
            caller_v12 = (VkPhysicalDeviceVulkan12Features *)(uintptr_t)cur;
        } else if (cur->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES) {
            caller_16bit = (VkPhysicalDevice16BitStorageFeatures *)(uintptr_t)cur;
        } else if (cur->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES) {
            caller_f16i8 = (VkPhysicalDeviceShaderFloat16Int8Features *)(uintptr_t)cur;
        } else if (cur->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES) {
            caller_vmm = (VkPhysicalDeviceVulkanMemoryModelFeatures *)(uintptr_t)cur;
        } else if (cur->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES) {
            caller_tl = (VkPhysicalDeviceTimelineSemaphoreFeatures *)(uintptr_t)cur;
        } else if (cur->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES) {
            caller_bda = (VkPhysicalDeviceBufferDeviceAddressFeatures *)(uintptr_t)cur;
        } else if (cur->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR) {
            caller_cmat = (VkPhysicalDeviceCooperativeMatrixFeaturesKHR *)(uintptr_t)cur;
        }
#ifdef VK_EXT_PIPELINE_ROBUSTNESS_EXTENSION_NAME
        else if (cur->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_ROBUSTNESS_FEATURES_EXT) {
            caller_pr = (VkPhysicalDevicePipelineRobustnessFeaturesEXT *)(uintptr_t)cur;
        }
#endif
    }

    VkBool32 orig_f2_int64 = VK_FALSE;
    VkBool32 orig_v11_sbuf16 = VK_FALSE;
    VkBool32 orig_v12_f16 = VK_FALSE;
    VkBool32 orig_v12_vmm = VK_FALSE;
    VkBool32 orig_v12_vmm_ds = VK_FALSE;
    VkBool32 orig_v12_tl = VK_FALSE;
    VkBool32 orig_v12_bda = VK_FALSE;
    VkBool32 orig_16bit_sbuf = VK_FALSE;
    VkBool32 orig_f16i8_f16 = VK_FALSE;
    VkBool32 orig_vmm_m = VK_FALSE;
    VkBool32 orig_vmm_ds = VK_FALSE;
    VkBool32 orig_tl_en = VK_FALSE;
    VkBool32 orig_bda_en = VK_FALSE;
    VkBool32 orig_cmat_en = VK_FALSE;
    VkBool32 orig_pr_en = VK_FALSE;
    bool patched_f2 = false;
    bool patched_v11 = false, patched_v12 = false;
    bool patched_16bit = false, patched_f16i8 = false, patched_vmm = false;
    bool patched_tl = false, patched_bda = false, patched_cmat = false, patched_pr = false;

    VkPhysicalDeviceFeatures mod_feats;
    memset(&mod_feats, 0, sizeof(mod_feats));
    VkPhysicalDevice16BitStorageFeatures add_16bit;
    VkPhysicalDeviceShaderFloat16Int8Features add_f16i8;
    VkPhysicalDeviceVulkanMemoryModelFeatures add_vmm;
    VkPhysicalDeviceTimelineSemaphoreFeatures add_tl;
    VkPhysicalDeviceBufferDeviceAddressFeatures add_bda;
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR add_cmat;
#ifdef VK_EXT_PIPELINE_ROBUSTNESS_EXTENSION_NAME
    VkPhysicalDevicePipelineRobustnessFeaturesEXT add_pr;
    memset(&add_pr, 0, sizeof(add_pr));
#endif
    memset(&add_16bit, 0, sizeof(add_16bit));
    memset(&add_f16i8, 0, sizeof(add_f16i8));
    memset(&add_vmm, 0, sizeof(add_vmm));
    memset(&add_tl, 0, sizeof(add_tl));
    memset(&add_bda, 0, sizeof(add_bda));
    memset(&add_cmat, 0, sizeof(add_cmat));

    const void *pnext_head = mod_ci.pNext;
    bool en_16bit = false;
    bool en_f16 = false;
    bool en_vmm = false;
    bool en_tl = false;
    bool en_bda = false;
    bool en_int64 = false;
    bool en_cmat = false;
    bool en_pr = false;

    if (caller_f2) {
        orig_f2_int64 = caller_f2->features.shaderInt64;
        if (!orig_f2_int64 && phys_int64) {
            caller_f2->features.shaderInt64 = VK_TRUE;
            patched_f2 = true;
        }
        en_int64 = (caller_f2->features.shaderInt64 != VK_FALSE);
    } else if (pCreateInfo->pEnabledFeatures) {
        mod_feats = *pCreateInfo->pEnabledFeatures;
        if (!mod_feats.shaderInt64 && phys_int64) {
            mod_feats.shaderInt64 = VK_TRUE;
            mod_ci.pEnabledFeatures = &mod_feats;
        }
        en_int64 = (mod_feats.shaderInt64 != VK_FALSE);
    } else if (phys_int64) {
        mod_feats.shaderInt64 = VK_TRUE;
        mod_ci.pEnabledFeatures = &mod_feats;
        en_int64 = true;
    }

    if (caller_v11) {
        orig_v11_sbuf16 = caller_v11->storageBuffer16BitAccess;
        if (!orig_v11_sbuf16 && phys_16bit) {
            caller_v11->storageBuffer16BitAccess = VK_TRUE;
            patched_v11 = true;
        }
        en_16bit = (caller_v11->storageBuffer16BitAccess != VK_FALSE);
    } else if (caller_16bit) {
        orig_16bit_sbuf = caller_16bit->storageBuffer16BitAccess;
        if (!orig_16bit_sbuf && phys_16bit) {
            caller_16bit->storageBuffer16BitAccess = VK_TRUE;
            patched_16bit = true;
        }
        en_16bit = (caller_16bit->storageBuffer16BitAccess != VK_FALSE);
    } else if (phys_16bit) {
        add_16bit.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
        add_16bit.pNext = (void *)(uintptr_t)pnext_head;
        add_16bit.storageBuffer16BitAccess = VK_TRUE;
        pnext_head = &add_16bit;
        en_16bit = true;
    }

    if (caller_v12) {
        orig_v12_f16 = caller_v12->shaderFloat16;
        orig_v12_vmm = caller_v12->vulkanMemoryModel;
        orig_v12_vmm_ds = caller_v12->vulkanMemoryModelDeviceScope;
        orig_v12_tl = caller_v12->timelineSemaphore;
        orig_v12_bda = caller_v12->bufferDeviceAddress;
        if (!orig_v12_f16 && phys_f16) {
            caller_v12->shaderFloat16 = VK_TRUE;
            patched_v12 = true;
        }
        if ((!orig_v12_vmm || !orig_v12_vmm_ds) && phys_vmm) {
            caller_v12->vulkanMemoryModel = VK_TRUE;
            caller_v12->vulkanMemoryModelDeviceScope = VK_TRUE;
            patched_v12 = true;
        }
        if (!orig_v12_tl && phys_timeline) {
            caller_v12->timelineSemaphore = VK_TRUE;
            patched_v12 = true;
        }
        if (!orig_v12_bda && phys_bda) {
            caller_v12->bufferDeviceAddress = VK_TRUE;
            patched_v12 = true;
        }
        en_f16 = (caller_v12->shaderFloat16 != VK_FALSE);
        en_vmm = (caller_v12->vulkanMemoryModel != VK_FALSE) &&
                 (caller_v12->vulkanMemoryModelDeviceScope != VK_FALSE);
        en_tl = (caller_v12->timelineSemaphore != VK_FALSE);
        en_bda = (caller_v12->bufferDeviceAddress != VK_FALSE);
    } else {
        if (caller_f16i8) {
            orig_f16i8_f16 = caller_f16i8->shaderFloat16;
            if (!orig_f16i8_f16 && phys_f16) {
                caller_f16i8->shaderFloat16 = VK_TRUE;
                patched_f16i8 = true;
            }
            en_f16 = (caller_f16i8->shaderFloat16 != VK_FALSE);
        } else if (phys_f16) {
            add_f16i8.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
            add_f16i8.pNext = (void *)(uintptr_t)pnext_head;
            add_f16i8.shaderFloat16 = VK_TRUE;
            pnext_head = &add_f16i8;
            en_f16 = true;
        }

        if (caller_vmm) {
            orig_vmm_m = caller_vmm->vulkanMemoryModel;
            orig_vmm_ds = caller_vmm->vulkanMemoryModelDeviceScope;
            if ((!orig_vmm_m || !orig_vmm_ds) && phys_vmm) {
                caller_vmm->vulkanMemoryModel = VK_TRUE;
                caller_vmm->vulkanMemoryModelDeviceScope = VK_TRUE;
                patched_vmm = true;
            }
            en_vmm = (caller_vmm->vulkanMemoryModel != VK_FALSE) &&
                     (caller_vmm->vulkanMemoryModelDeviceScope != VK_FALSE);
        } else if (phys_vmm) {
            add_vmm.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES;
            add_vmm.pNext = (void *)(uintptr_t)pnext_head;
            add_vmm.vulkanMemoryModel = VK_TRUE;
            add_vmm.vulkanMemoryModelDeviceScope = VK_TRUE;
            pnext_head = &add_vmm;
            en_vmm = true;
        }

        if (caller_tl) {
            orig_tl_en = caller_tl->timelineSemaphore;
            if (!orig_tl_en && phys_timeline) {
                caller_tl->timelineSemaphore = VK_TRUE;
                patched_tl = true;
            }
            en_tl = (caller_tl->timelineSemaphore != VK_FALSE);
        } else if (phys_timeline) {
            add_tl.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES;
            add_tl.pNext = (void *)(uintptr_t)pnext_head;
            add_tl.timelineSemaphore = VK_TRUE;
            pnext_head = &add_tl;
            en_tl = true;
        }

        if (caller_bda) {
            orig_bda_en = caller_bda->bufferDeviceAddress;
            if (!orig_bda_en && phys_bda) {
                caller_bda->bufferDeviceAddress = VK_TRUE;
                patched_bda = true;
            }
            en_bda = (caller_bda->bufferDeviceAddress != VK_FALSE);
        } else if (phys_bda) {
            add_bda.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES;
            add_bda.pNext = (void *)(uintptr_t)pnext_head;
            add_bda.bufferDeviceAddress = VK_TRUE;
            pnext_head = &add_bda;
            en_bda = true;
        }
    }

    if (phys_cmat && phys_cmat_8x8 && en_vmm && en_f16 && en_16bit) {
        if (caller_cmat) {
            orig_cmat_en = caller_cmat->cooperativeMatrix;
            if (!orig_cmat_en) {
                caller_cmat->cooperativeMatrix = VK_TRUE;
                patched_cmat = true;
            }
            en_cmat = (caller_cmat->cooperativeMatrix != VK_FALSE);
        } else {
            add_cmat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
            add_cmat.pNext = (void *)(uintptr_t)pnext_head;
            add_cmat.cooperativeMatrix = VK_TRUE;
            pnext_head = &add_cmat;
            en_cmat = true;
        }
    }
#ifdef VK_EXT_PIPELINE_ROBUSTNESS_EXTENSION_NAME
    if (phys_pr) {
        if (caller_pr) {
            orig_pr_en = caller_pr->pipelineRobustness;
            if (!orig_pr_en) {
                caller_pr->pipelineRobustness = VK_TRUE;
                patched_pr = true;
            }
            en_pr = (caller_pr->pipelineRobustness != VK_FALSE);
        } else {
            add_pr.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_ROBUSTNESS_FEATURES_EXT;
            add_pr.pNext = (void *)(uintptr_t)pnext_head;
            add_pr.pipelineRobustness = VK_TRUE;
            pnext_head = &add_pr;
            en_pr = true;
        }
    }
#endif
    mod_ci.pNext = pnext_head;

    VkResult res = next_create(physicalDevice, &mod_ci, pAllocator, pDevice);

    /* Restore any temporarily enabled caller feature bits immediately */
    if (patched_f2) {
        caller_f2->features.shaderInt64 = orig_f2_int64;
    }
    if (patched_v11) {
        caller_v11->storageBuffer16BitAccess = orig_v11_sbuf16;
    }
    if (patched_v12) {
        caller_v12->shaderFloat16 = orig_v12_f16;
        caller_v12->vulkanMemoryModel = orig_v12_vmm;
        caller_v12->vulkanMemoryModelDeviceScope = orig_v12_vmm_ds;
        caller_v12->timelineSemaphore = orig_v12_tl;
        caller_v12->bufferDeviceAddress = orig_v12_bda;
    }
    if (patched_16bit) {
        caller_16bit->storageBuffer16BitAccess = orig_16bit_sbuf;
    }
    if (patched_f16i8) {
        caller_f16i8->shaderFloat16 = orig_f16i8_f16;
    }
    if (patched_vmm) {
        caller_vmm->vulkanMemoryModel = orig_vmm_m;
        caller_vmm->vulkanMemoryModelDeviceScope = orig_vmm_ds;
    }
    if (patched_tl) {
        caller_tl->timelineSemaphore = orig_tl_en;
    }
    if (patched_bda) {
        caller_bda->bufferDeviceAddress = orig_bda_en;
    }
    if (patched_cmat) {
        caller_cmat->cooperativeMatrix = orig_cmat_en;
    }
#ifdef VK_EXT_PIPELINE_ROBUSTNESS_EXTENSION_NAME
    if (patched_pr) {
        caller_pr->pipelineRobustness = orig_pr_en;
    }
#else
    (void)orig_pr_en;
    (void)patched_pr;
#endif

    if (res != VK_SUCCESS) {
        free(avail_exts);
        free(ext_names);
        return res;
    }

    DeviceData *dev = (DeviceData *)calloc(1, sizeof(*dev));
    if (!dev) {
        free(avail_exts);
        free(ext_names);
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }

    dev->device = *pDevice;
    dev->phys_dev = physicalDevice;
    dev->dispatch_key = vk_dispatch_key(*pDevice);
    dev->inst = inst;
    dev->timeout_ms = parse_timeout_env();
    dev->prof_enabled = profile_env_enabled();
    pthread_mutex_init(&dev->cmd_pool_lock, NULL);
    for (uint32_t s = 0U; s < CMD_BUF_LOCK_SHARDS; ++s) {
        pthread_rwlock_init(&dev->cmd_buf_locks[s], NULL);
    }
    for (uint32_t s = 0U; s < IMAGE_LOCK_SHARDS; ++s) {
        pthread_rwlock_init(&dev->image_locks[s], NULL);
    }
    pthread_rwlock_init(&dev->desc_lock, NULL);
    pthread_rwlock_init(&dev->handle_lock, NULL);
    pthread_mutex_init(&dev->ane_lock, NULL);
    atomic_store_explicit(&dev->cached_view_count, 0U, memory_order_relaxed);
    atomic_store_explicit(&dev->postpass_pipe_count, 0U, memory_order_relaxed);
    atomic_store_explicit(&dev->prepass_pipe_count, 0U, memory_order_relaxed);
    atomic_store_explicit(&dev->fast_prepass_orig_pipe, 0U, memory_order_relaxed);

    const char *const *final_exts = mod_ci.ppEnabledExtensionNames;
    uint32_t final_ext_count = mod_ci.enabledExtensionCount;
    dev->ext_external_memory_fd =
        ext_list_contains(final_exts, final_ext_count, VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME);
    dev->ext_external_memory_dma_buf =
        ext_list_contains(final_exts, final_ext_count, VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME);
    dev->ext_external_semaphore_fd =
        ext_list_contains(final_exts, final_ext_count, VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME);
    dev->ext_queue_family_foreign =
        ext_list_contains(final_exts, final_ext_count, VK_EXT_QUEUE_FAMILY_FOREIGN_EXTENSION_NAME);
    dev->ext_shader_float16_int8 =
        ext_list_contains(final_exts, final_ext_count, VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME);
    dev->ext_16bit_storage =
        ext_list_contains(final_exts, final_ext_count, VK_KHR_16BIT_STORAGE_EXTENSION_NAME);
    dev->ext_vulkan_memory_model =
        ext_list_contains(final_exts, final_ext_count, VK_KHR_VULKAN_MEMORY_MODEL_EXTENSION_NAME);
    dev->ext_cooperative_matrix =
        ext_list_contains(final_exts, final_ext_count, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
#ifdef VK_EXT_PIPELINE_ROBUSTNESS_EXTENSION_NAME
    dev->ext_pipeline_robustness =
        ext_list_contains(final_exts, final_ext_count, VK_EXT_PIPELINE_ROBUSTNESS_EXTENSION_NAME);
#endif

    free(avail_exts);
    free(ext_names);

    /* Populate device dispatch table */
    dev->vt.GetDeviceProcAddr = gdpa;
#define LOAD_DEV_FN(name) dev->vt.name = (PFN_vk##name)gdpa(*pDevice, "vk" #name)
    LOAD_DEV_FN(DestroyDevice);
    LOAD_DEV_FN(GetDeviceQueue);
    LOAD_DEV_FN(GetDeviceQueue2);
    LOAD_DEV_FN(DeviceWaitIdle);
    LOAD_DEV_FN(QueueSubmit);
    LOAD_DEV_FN(QueueSubmit2);
    LOAD_DEV_FN(QueueWaitIdle);

    LOAD_DEV_FN(CreateCommandPool);
    LOAD_DEV_FN(DestroyCommandPool);
    LOAD_DEV_FN(ResetCommandPool);
    LOAD_DEV_FN(AllocateCommandBuffers);
    LOAD_DEV_FN(FreeCommandBuffers);
    LOAD_DEV_FN(BeginCommandBuffer);
    LOAD_DEV_FN(EndCommandBuffer);
    LOAD_DEV_FN(ResetCommandBuffer);

    LOAD_DEV_FN(CreateBuffer);
    LOAD_DEV_FN(DestroyBuffer);
    LOAD_DEV_FN(GetBufferMemoryRequirements);
    LOAD_DEV_FN(AllocateMemory);
    LOAD_DEV_FN(FreeMemory);
    LOAD_DEV_FN(MapMemory);
    LOAD_DEV_FN(UnmapMemory);
    LOAD_DEV_FN(BindBufferMemory);

    LOAD_DEV_FN(CreateImage);
    LOAD_DEV_FN(DestroyImage);
    LOAD_DEV_FN(CreateImageView);
    LOAD_DEV_FN(DestroyImageView);

    LOAD_DEV_FN(CreateSemaphore);
    LOAD_DEV_FN(DestroySemaphore);
    LOAD_DEV_FN(WaitSemaphores);
    LOAD_DEV_FN(GetSemaphoreCounterValue);
    LOAD_DEV_FN(CreateFence);
    LOAD_DEV_FN(DestroyFence);
    LOAD_DEV_FN(WaitForFences);
    LOAD_DEV_FN(ResetFences);
    LOAD_DEV_FN(CreateQueryPool);
    LOAD_DEV_FN(DestroyQueryPool);
    LOAD_DEV_FN(GetQueryPoolResults);

    LOAD_DEV_FN(CreateShaderModule);
    LOAD_DEV_FN(DestroyShaderModule);
    LOAD_DEV_FN(GetBufferDeviceAddress);
    LOAD_DEV_FN(CreateDescriptorSetLayout);
    LOAD_DEV_FN(DestroyDescriptorSetLayout);
    LOAD_DEV_FN(CreatePipelineLayout);
    LOAD_DEV_FN(DestroyPipelineLayout);
    LOAD_DEV_FN(CreateComputePipelines);
    LOAD_DEV_FN(DestroyPipeline);
    LOAD_DEV_FN(CreateDescriptorPool);
    LOAD_DEV_FN(DestroyDescriptorPool);
    LOAD_DEV_FN(ResetDescriptorPool);
    LOAD_DEV_FN(AllocateDescriptorSets);
    LOAD_DEV_FN(FreeDescriptorSets);
    LOAD_DEV_FN(UpdateDescriptorSets);

    LOAD_DEV_FN(CmdBindPipeline);
    LOAD_DEV_FN(CmdBindDescriptorSets);
    LOAD_DEV_FN(CmdBindDescriptorSets2);
    LOAD_DEV_FN(CmdBindDescriptorSets2KHR);
    LOAD_DEV_FN(CmdBindDescriptorBuffersEXT);
    LOAD_DEV_FN(CmdSetDescriptorBufferOffsetsEXT);
    LOAD_DEV_FN(CmdBindDescriptorBufferEmbeddedSamplersEXT);
    LOAD_DEV_FN(CmdBindResourceHeapEXT);
    LOAD_DEV_FN(CmdBindSamplerHeapEXT);
    LOAD_DEV_FN(CmdPushConstants);
    LOAD_DEV_FN(CmdPushConstants2);
    LOAD_DEV_FN(CmdPushConstants2KHR);
    LOAD_DEV_FN(CmdPushDataEXT);
    LOAD_DEV_FN(CmdPushDescriptorSet);
    LOAD_DEV_FN(CmdPushDescriptorSetKHR);
    LOAD_DEV_FN(CmdPushDescriptorSetWithTemplate);
    LOAD_DEV_FN(CmdPushDescriptorSetWithTemplateKHR);

    LOAD_DEV_FN(CmdBindVertexBuffers);
    LOAD_DEV_FN(CmdBindVertexBuffers2);
    LOAD_DEV_FN(CmdBindIndexBuffer);
    LOAD_DEV_FN(CmdBindIndexBuffer2);
    LOAD_DEV_FN(CmdSetViewport);
    LOAD_DEV_FN(CmdSetViewportWithCount);
    LOAD_DEV_FN(CmdSetScissor);
    LOAD_DEV_FN(CmdSetScissorWithCount);
    LOAD_DEV_FN(CmdSetBlendConstants);
    LOAD_DEV_FN(CmdSetDepthBias);
    LOAD_DEV_FN(CmdSetDepthBias2EXT);
    LOAD_DEV_FN(CmdSetDepthBiasEnable);
    LOAD_DEV_FN(CmdSetDepthBounds);
    LOAD_DEV_FN(CmdSetDepthTestEnable);
    LOAD_DEV_FN(CmdSetDepthWriteEnable);
    LOAD_DEV_FN(CmdSetDepthCompareOp);
    LOAD_DEV_FN(CmdSetDepthBoundsTestEnable);
    LOAD_DEV_FN(CmdSetStencilTestEnable);
    LOAD_DEV_FN(CmdSetStencilOp);
    LOAD_DEV_FN(CmdSetStencilCompareMask);
    LOAD_DEV_FN(CmdSetStencilReference);
    LOAD_DEV_FN(CmdSetStencilWriteMask);
    LOAD_DEV_FN(CmdSetCullMode);
    LOAD_DEV_FN(CmdSetFrontFace);
    LOAD_DEV_FN(CmdSetPrimitiveTopology);
    LOAD_DEV_FN(CmdSetPrimitiveRestartEnable);
    LOAD_DEV_FN(CmdSetRasterizerDiscardEnable);
    LOAD_DEV_FN(CmdSetPatchControlPointsEXT);
    LOAD_DEV_FN(CmdSetLogicOpEXT);
    LOAD_DEV_FN(CmdSetColorWriteEnableEXT);
    LOAD_DEV_FN(CmdSetVertexInputEXT);
    LOAD_DEV_FN(CmdSetSampleLocationsEXT);
    LOAD_DEV_FN(CmdSetRasterizationSamplesEXT);
    LOAD_DEV_FN(CmdSetPolygonModeEXT);
    LOAD_DEV_FN(CmdSetAlphaToCoverageEnableEXT);
    LOAD_DEV_FN(CmdSetColorBlendEnableEXT);
    LOAD_DEV_FN(CmdSetColorBlendEquationEXT);
    LOAD_DEV_FN(CmdSetColorWriteMaskEXT);
    LOAD_DEV_FN(CmdSetFragmentShadingRateKHR);

    LOAD_DEV_FN(CmdBindTransformFeedbackBuffersEXT);
    LOAD_DEV_FN(CmdBeginTransformFeedbackEXT);
    LOAD_DEV_FN(CmdEndTransformFeedbackEXT);
    LOAD_DEV_FN(CmdDrawIndirectByteCountEXT);

    LOAD_DEV_FN(CmdTraceRaysKHR);
    LOAD_DEV_FN(CmdTraceRaysIndirectKHR);
    LOAD_DEV_FN(CmdTraceRaysIndirect2KHR);
    LOAD_DEV_FN(CmdBuildAccelerationStructuresKHR);
    LOAD_DEV_FN(CmdBuildAccelerationStructuresIndirectKHR);
    LOAD_DEV_FN(CmdCopyAccelerationStructureKHR);
    LOAD_DEV_FN(CmdCopyAccelerationStructureToMemoryKHR);
    LOAD_DEV_FN(CmdCopyMemoryToAccelerationStructureKHR);
    LOAD_DEV_FN(CmdWriteAccelerationStructuresPropertiesKHR);
    LOAD_DEV_FN(CmdExecuteGeneratedCommandsEXT);

    LOAD_DEV_FN(CmdBeginDebugUtilsLabelEXT);
    LOAD_DEV_FN(CmdEndDebugUtilsLabelEXT);
    LOAD_DEV_FN(CmdInsertDebugUtilsLabelEXT);

    LOAD_DEV_FN(CmdDispatch);
    LOAD_DEV_FN(CmdDispatchIndirect);
    LOAD_DEV_FN(CmdDispatchBase);
    LOAD_DEV_FN(CmdDraw);
    LOAD_DEV_FN(CmdDrawIndexed);
    LOAD_DEV_FN(CmdDrawIndirect);
    LOAD_DEV_FN(CmdDrawIndexedIndirect);
    LOAD_DEV_FN(CmdDrawIndirectCount);
    LOAD_DEV_FN(CmdDrawIndexedIndirectCount);
    LOAD_DEV_FN(CmdDrawMeshTasksEXT);
    LOAD_DEV_FN(CmdDrawMeshTasksIndirectEXT);
    LOAD_DEV_FN(CmdDrawMeshTasksIndirectCountEXT);

    LOAD_DEV_FN(CmdPipelineBarrier);
    LOAD_DEV_FN(CmdPipelineBarrier2);
    LOAD_DEV_FN(CmdSetEvent);
    LOAD_DEV_FN(CmdSetEvent2);
    LOAD_DEV_FN(CmdResetEvent);
    LOAD_DEV_FN(CmdResetEvent2);
    LOAD_DEV_FN(CmdWaitEvents);
    LOAD_DEV_FN(CmdWaitEvents2);

    LOAD_DEV_FN(CmdCopyBuffer);
    LOAD_DEV_FN(CmdCopyBuffer2);
    LOAD_DEV_FN(CmdCopyImage);
    LOAD_DEV_FN(CmdCopyImage2);
    LOAD_DEV_FN(CmdCopyBufferToImage);
    LOAD_DEV_FN(CmdCopyBufferToImage2);
    LOAD_DEV_FN(CmdCopyImageToBuffer);
    LOAD_DEV_FN(CmdCopyImageToBuffer2);
    LOAD_DEV_FN(CmdBlitImage);
    LOAD_DEV_FN(CmdBlitImage2);
    LOAD_DEV_FN(CmdResolveImage);
    LOAD_DEV_FN(CmdResolveImage2);
    LOAD_DEV_FN(CmdClearColorImage);
    LOAD_DEV_FN(CmdClearDepthStencilImage);
    LOAD_DEV_FN(CmdClearAttachments);
    LOAD_DEV_FN(CmdFillBuffer);
    LOAD_DEV_FN(CmdUpdateBuffer);

    LOAD_DEV_FN(CmdBeginRenderPass);
    LOAD_DEV_FN(CmdBeginRenderPass2);
    LOAD_DEV_FN(CmdNextSubpass);
    LOAD_DEV_FN(CmdNextSubpass2);
    LOAD_DEV_FN(CmdEndRenderPass);
    LOAD_DEV_FN(CmdEndRenderPass2);
    LOAD_DEV_FN(CmdBeginRendering);
    LOAD_DEV_FN(CmdEndRendering);

    LOAD_DEV_FN(CmdBeginQuery);
    LOAD_DEV_FN(CmdEndQuery);
    LOAD_DEV_FN(CmdBeginQueryIndexedEXT);
    LOAD_DEV_FN(CmdEndQueryIndexedEXT);
    LOAD_DEV_FN(CmdResetQueryPool);
    LOAD_DEV_FN(CmdWriteTimestamp);
    LOAD_DEV_FN(CmdWriteTimestamp2);
    LOAD_DEV_FN(CmdCopyQueryPoolResults);
    LOAD_DEV_FN(CmdBeginConditionalRenderingEXT);
    LOAD_DEV_FN(CmdEndConditionalRenderingEXT);
    LOAD_DEV_FN(CmdExecuteCommands);

    LOAD_DEV_FN(GetMemoryFdPropertiesKHR);
    LOAD_DEV_FN(GetSemaphoreFdKHR);
    LOAD_DEV_FN(ImportSemaphoreFdKHR);
#undef LOAD_DEV_FN

    /* KHR/EXT fallbacks for Vulkan 1.1/1.2/1.3/1.4 promoted commands */
#define LOAD_KHR_FALLBACK(core, khr) \
    if (!dev->vt.core) { dev->vt.core = (PFN_vk##core)gdpa(*pDevice, "vk" #khr); }
    LOAD_KHR_FALLBACK(QueueSubmit2, QueueSubmit2KHR);
    LOAD_KHR_FALLBACK(GetBufferDeviceAddress, GetBufferDeviceAddressKHR);
    LOAD_KHR_FALLBACK(WaitSemaphores, WaitSemaphoresKHR);
    LOAD_KHR_FALLBACK(GetSemaphoreCounterValue, GetSemaphoreCounterValueKHR);
    LOAD_KHR_FALLBACK(CmdDispatchBase, CmdDispatchBaseKHR);
    LOAD_KHR_FALLBACK(CmdDrawIndirectCount, CmdDrawIndirectCountKHR);
    LOAD_KHR_FALLBACK(CmdDrawIndexedIndirectCount, CmdDrawIndexedIndirectCountKHR);
    LOAD_KHR_FALLBACK(CmdPipelineBarrier2, CmdPipelineBarrier2KHR);
    LOAD_KHR_FALLBACK(CmdSetEvent2, CmdSetEvent2KHR);
    LOAD_KHR_FALLBACK(CmdResetEvent2, CmdResetEvent2KHR);
    LOAD_KHR_FALLBACK(CmdWaitEvents2, CmdWaitEvents2KHR);
    LOAD_KHR_FALLBACK(CmdCopyBuffer2, CmdCopyBuffer2KHR);
    LOAD_KHR_FALLBACK(CmdCopyImage2, CmdCopyImage2KHR);
    LOAD_KHR_FALLBACK(CmdCopyBufferToImage2, CmdCopyBufferToImage2KHR);
    LOAD_KHR_FALLBACK(CmdCopyImageToBuffer2, CmdCopyImageToBuffer2KHR);
    LOAD_KHR_FALLBACK(CmdBlitImage2, CmdBlitImage2KHR);
    LOAD_KHR_FALLBACK(CmdResolveImage2, CmdResolveImage2KHR);
    LOAD_KHR_FALLBACK(CmdBeginRenderPass2, CmdBeginRenderPass2KHR);
    LOAD_KHR_FALLBACK(CmdNextSubpass2, CmdNextSubpass2KHR);
    LOAD_KHR_FALLBACK(CmdEndRenderPass2, CmdEndRenderPass2KHR);
    LOAD_KHR_FALLBACK(CmdBeginRendering, CmdBeginRenderingKHR);
    LOAD_KHR_FALLBACK(CmdEndRendering, CmdEndRenderingKHR);
    LOAD_KHR_FALLBACK(CmdWriteTimestamp2, CmdWriteTimestamp2KHR);
    LOAD_KHR_FALLBACK(CmdPushConstants2, CmdPushConstants2KHR);
    LOAD_KHR_FALLBACK(CmdBindDescriptorSets2, CmdBindDescriptorSets2KHR);
    LOAD_KHR_FALLBACK(CmdPushDescriptorSetWithTemplate, CmdPushDescriptorSetWithTemplateKHR);
    LOAD_KHR_FALLBACK(CmdBindVertexBuffers2, CmdBindVertexBuffers2EXT);
    LOAD_KHR_FALLBACK(CmdBindIndexBuffer2, CmdBindIndexBuffer2KHR);
    LOAD_KHR_FALLBACK(CmdSetViewportWithCount, CmdSetViewportWithCountEXT);
    LOAD_KHR_FALLBACK(CmdSetScissorWithCount, CmdSetScissorWithCountEXT);
    LOAD_KHR_FALLBACK(CmdSetDepthBiasEnable, CmdSetDepthBiasEnableEXT);
    LOAD_KHR_FALLBACK(CmdSetDepthTestEnable, CmdSetDepthTestEnableEXT);
    LOAD_KHR_FALLBACK(CmdSetDepthWriteEnable, CmdSetDepthWriteEnableEXT);
    LOAD_KHR_FALLBACK(CmdSetDepthCompareOp, CmdSetDepthCompareOpEXT);
    LOAD_KHR_FALLBACK(CmdSetDepthBoundsTestEnable, CmdSetDepthBoundsTestEnableEXT);
    LOAD_KHR_FALLBACK(CmdSetStencilTestEnable, CmdSetStencilTestEnableEXT);
    LOAD_KHR_FALLBACK(CmdSetStencilOp, CmdSetStencilOpEXT);
    LOAD_KHR_FALLBACK(CmdSetCullMode, CmdSetCullModeEXT);
    LOAD_KHR_FALLBACK(CmdSetFrontFace, CmdSetFrontFaceEXT);
    LOAD_KHR_FALLBACK(CmdSetPrimitiveTopology, CmdSetPrimitiveTopologyEXT);
    LOAD_KHR_FALLBACK(CmdSetPrimitiveRestartEnable, CmdSetPrimitiveRestartEnableEXT);
    LOAD_KHR_FALLBACK(CmdSetRasterizerDiscardEnable, CmdSetRasterizerDiscardEnableEXT);
#undef LOAD_KHR_FALLBACK

    if (inst && inst->vt.GetPhysicalDeviceProperties) {
        inst->vt.GetPhysicalDeviceProperties(physicalDevice, &dev->phys_props);
    }
    dev->gpu_cores = vk_hybrid_estimate_gpu_cores(dev->phys_props.deviceName);
    dev->gpu_fp16_supported =
        en_f16 && en_16bit &&
        (dev->vt.MapMemory != NULL) && (dev->vt.UnmapMemory != NULL);
    const char *disable_cmat = getenv("AURORA_FSR4_ANE_DISABLE_CMAT");
    bool cmat_disabled = (disable_cmat && disable_cmat[0] == '1');
    dev->gpu_cmat_f16_8x8 =
        dev->gpu_fp16_supported && en_cmat && phys_cmat_8x8 &&
        dev->ext_cooperative_matrix && !cmat_disabled;
    dev->bda_supported = en_bda && (dev->vt.GetBufferDeviceAddress != NULL);
    dev->shader_int64_supported = en_int64;
    dev->pipeline_robustness_supported = en_pr && dev->ext_pipeline_robustness;
    const char *cmat_pp_env = getenv("AURORA_FSR4_CMAT_POSTPASS");
    bool cmat_pp_disabled = (cmat_pp_env && cmat_pp_env[0] == '0');
    dev->cmat_postpass_enabled =
        dev->gpu_cmat_f16_8x8 && dev->bda_supported &&
        dev->shader_int64_supported && !cmat_pp_disabled;
    const char *cmat_pre_env = getenv("AURORA_FSR4_CMAT_PREPASS");
    bool cmat_pre_disabled = (cmat_pre_env && cmat_pre_env[0] == '0');
    dev->cmat_prepass_enabled =
        dev->gpu_cmat_f16_8x8 && dev->bda_supported &&
        dev->shader_int64_supported && !cmat_pre_disabled;
    dev->timeline_semaphore_enabled = en_tl && (dev->vt.WaitSemaphores != NULL);

    if (inst && inst->vt.GetPhysicalDeviceMemoryProperties) {
        inst->vt.GetPhysicalDeviceMemoryProperties(physicalDevice, &dev->mem_props);
    }

    /* Check DMA-BUF importability and SYNC_FD / OPAQUE_FD timeline semaphore capabilities */
    if (inst && inst->vt.GetPhysicalDeviceExternalBufferProperties &&
        dev->ext_external_memory_fd && dev->ext_external_memory_dma_buf) {
        VkPhysicalDeviceExternalBufferInfo ebi;
        memset(&ebi, 0, sizeof(ebi));
        ebi.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO;
        ebi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                    VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                    VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        ebi.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;

        VkExternalBufferProperties ebp;
        memset(&ebp, 0, sizeof(ebp));
        ebp.sType = VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES;
        inst->vt.GetPhysicalDeviceExternalBufferProperties(physicalDevice, &ebi, &ebp);

        VkExternalMemoryFeatureFlags feats = ebp.externalMemoryProperties.externalMemoryFeatures;
        dev->dmabuf_importable =
            (feats & VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT) != 0U;
        dev->dmabuf_dedicated_only =
            (feats & VK_EXTERNAL_MEMORY_FEATURE_DEDICATED_ONLY_BIT) != 0U;
    }

    if (inst && inst->vt.GetPhysicalDeviceExternalSemaphoreProperties &&
        dev->ext_external_semaphore_fd) {
        VkPhysicalDeviceExternalSemaphoreInfo esi;
        memset(&esi, 0, sizeof(esi));
        esi.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_SEMAPHORE_INFO;
        esi.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;

        VkExternalSemaphoreProperties esp;
        memset(&esp, 0, sizeof(esp));
        esp.sType = VK_STRUCTURE_TYPE_EXTERNAL_SEMAPHORE_PROPERTIES;
        inst->vt.GetPhysicalDeviceExternalSemaphoreProperties(physicalDevice, &esi, &esp);

        VkExternalSemaphoreFeatureFlags sfeats = esp.externalSemaphoreFeatures;
        dev->sync_fd_supported =
            ((sfeats & VK_EXTERNAL_SEMAPHORE_FEATURE_EXPORTABLE_BIT) != 0U) &&
            ((sfeats & VK_EXTERNAL_SEMAPHORE_FEATURE_IMPORTABLE_BIT) != 0U);

        /* Also probe OPAQUE_FD timeline semaphore support for ABI v3.3 */
        VkSemaphoreTypeCreateInfo tl_type;
        memset(&tl_type, 0, sizeof(tl_type));
        tl_type.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
        tl_type.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        tl_type.initialValue = 0ULL;

        VkPhysicalDeviceExternalSemaphoreInfo esi_tl;
        memset(&esi_tl, 0, sizeof(esi_tl));
        esi_tl.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_SEMAPHORE_INFO;
        esi_tl.pNext = &tl_type;
        esi_tl.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;

        VkExternalSemaphoreProperties esp_tl;
        memset(&esp_tl, 0, sizeof(esp_tl));
        esp_tl.sType = VK_STRUCTURE_TYPE_EXTERNAL_SEMAPHORE_PROPERTIES;
        inst->vt.GetPhysicalDeviceExternalSemaphoreProperties(physicalDevice, &esi_tl, &esp_tl);

        VkExternalSemaphoreFeatureFlags tl_feats = esp_tl.externalSemaphoreFeatures;
        dev->opaque_timeline_supported =
            ((tl_feats & VK_EXTERNAL_SEMAPHORE_FEATURE_EXPORTABLE_BIT) != 0U) &&
            ((tl_feats & VK_EXTERNAL_SEMAPHORE_FEATURE_IMPORTABLE_BIT) != 0U) &&
            (dev->vt.WaitSemaphores != NULL);
    }

    /* Probe ANE hardware (non-fatal if absent: falls back to passthrough) */
    if (ane_probe_first_device(&dev->ane_info) == 0 && dev->ane_info.dmabuf_sync_supported) {
        dev->ane_device_present = true;
        layer_log_info("Detected ANE device %s (%s, ABI v%u.%d, timeline_multibank=%d)",
                       dev->ane_info.dev_path,
                       ane_chip_family_name(dev->ane_info.chip_family),
                       dev->ane_info.abi_version,
                       dev->ane_info.drm_minor,
                       (int)dev->ane_info.timeline_multibank_supported);
    } else {
        dev->ane_device_present = false;
        layer_log_info("No ABI v3.2+ ANE device detected; layer will pass through");
    }

    dev->interop_ready =
        dev->ane_device_present &&
        dev->ext_external_memory_fd &&
        dev->ext_external_memory_dma_buf &&
        dev->ext_external_semaphore_fd &&
        dev->ext_queue_family_foreign &&
        dev->dmabuf_importable &&
        (dev->sync_fd_supported ||
         (dev->ane_info.timeline_multibank_supported && dev->opaque_timeline_supported)) &&
        dev->vt.GetMemoryFdPropertiesKHR != NULL &&
        dev->vt.GetSemaphoreFdKHR != NULL &&
        dev->vt.ImportSemaphoreFdKHR != NULL;

    vk_ane_interop_init(dev);
    vk_hybrid_exec_init(dev);
    vk_mlfi_init(dev);

    pthread_mutex_lock(&g_layer_lock);
    dev->next = g_devices;
    g_devices = dev;
    atomic_store_explicit(&g_fast_dev, (uintptr_t)dev, memory_order_release);
    pthread_mutex_unlock(&g_layer_lock);

    layer_log_info("Device %p created (gpu=%s cores=%u fp16=%d cmat8x8=%d cmat_postpass=%d interop_ready=%d opaque_timeline=%d)",
                   (void *)*pDevice,
                   dev->phys_props.deviceName[0] ? dev->phys_props.deviceName : "<unknown>",
                   dev->gpu_cores,
                   (int)dev->gpu_fp16_supported,
                   (int)dev->gpu_cmat_f16_8x8,
                   (int)dev->cmat_postpass_enabled,
                   (int)dev->interop_ready,
                   (int)dev->opaque_timeline_supported);
    return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL layer_vkDestroyDevice(
    VkDevice device,
    const VkAllocationCallbacks *pAllocator)
{
    if (device == VK_NULL_HANDLE) {
        return;
    }
    void *key = vk_dispatch_key(device);
    DeviceData *dev = NULL;

    pthread_mutex_lock(&g_layer_lock);
    DeviceData **pp = &g_devices;
    while (*pp) {
        if ((*pp)->dispatch_key == key) {
            dev = *pp;
            *pp = dev->next;
            break;
        }
        pp = &(*pp)->next;
    }
    if (dev) {
        TrackedQueue *dead_queues = NULL;
        TrackedQueue **qp = &g_queues;
        while (*qp) {
            if ((*qp)->dev == dev) {
                TrackedQueue *rm = *qp;
                *qp = rm->next;
                rm->next = dead_queues;
                dead_queues = rm;
            } else {
                qp = &(*qp)->next;
            }
        }
        atomic_store_explicit(&g_fast_dev, (uintptr_t)g_devices, memory_order_release);
        for (uint32_t fi = 0U; fi < FAST_QUEUE_SLOTS; ++fi) {
            TrackedQueue *fq = (TrackedQueue *)atomic_load_explicit(&g_fast_queues[fi], memory_order_relaxed);
            if (fq && fq->dev == dev) {
                atomic_store_explicit(&g_fast_queues[fi], 0U, memory_order_release);
            }
        }
        atomic_fetch_add_explicit(&g_cmd_buf_free_gen, 1ULL, memory_order_acq_rel);
        while (dead_queues) {
            TrackedQueue *rm = dead_queues;
            dead_queues = rm->next;
            free(rm);
        }
    }
    pthread_mutex_unlock(&g_layer_lock);

    if (dev) {
        if (dev->prof_qp != VK_NULL_HANDLE && dev->vt.DestroyQueryPool) {
            if (dev->vt.DeviceWaitIdle) {
                (void)dev->vt.DeviceWaitIdle(dev->device);
            }
            dev->vt.DestroyQueryPool(dev->device, dev->prof_qp, NULL);
            dev->prof_qp = VK_NULL_HANDLE;
        }
        vk_ane_interop_destroy(dev);
        vk_hybrid_exec_destroy(dev);
        vk_mlfi_destroy(dev);
        layer_destroy_all_cached_image_views(dev);

        VkCommandPool *split_pools_to_destroy = NULL;
        size_t split_pool_cnt = 0U;
        size_t split_pool_cap = 0U;
        VkPipeline *fast_pipes_to_destroy = NULL;
        size_t fast_pipe_cnt = 0U;
        size_t fast_pipe_cap = 0U;

        pthread_rwlock_wrlock(&dev->handle_lock);
        for (size_t b = 0; b < HASH_BUCKETS; ++b) {
            TrackedPostpassShader *ps = dev->postpass_shaders[b];
            while (ps) {
                TrackedPostpassShader *nx = ps->next;
                free(ps->words);
                free(ps);
                ps = nx;
            }
            dev->postpass_shaders[b] = NULL;

            TrackedPostpassPipeline *pp = dev->postpass_pipes[b];
            while (pp) {
                TrackedPostpassPipeline *nx = pp->next;
                if (pp->fast_pipe != VK_NULL_HANDLE) {
                    if (fast_pipe_cnt == fast_pipe_cap) {
                        size_t ncap = fast_pipe_cap ? fast_pipe_cap * 2U : 8U;
                        VkPipeline *np = (VkPipeline *)realloc(
                            fast_pipes_to_destroy, ncap * sizeof(*np));
                        if (np) {
                            fast_pipes_to_destroy = np;
                            fast_pipe_cap = ncap;
                        }
                    }
                    if (fast_pipe_cnt < fast_pipe_cap) {
                        fast_pipes_to_destroy[fast_pipe_cnt++] = pp->fast_pipe;
                    }
                }
                free(pp);
                pp = nx;
            }
            dev->postpass_pipes[b] = NULL;
        }
        atomic_store_explicit(&dev->postpass_pipe_count, 0U, memory_order_relaxed);
        atomic_store_explicit(&dev->prepass_pipe_count, 0U, memory_order_relaxed);
        atomic_store_explicit(&dev->fast_prepass_orig_pipe, 0U, memory_order_relaxed);
        pthread_rwlock_unlock(&dev->handle_lock);

        for (size_t b = 0; b < IMAGE_HASH_BUCKETS; ++b) {
            size_t shard = b & (IMAGE_LOCK_SHARDS - 1U);
            pthread_rwlock_wrlock(&dev->image_locks[shard]);
            TrackedImage *ti = dev->images[b];
            dev->images[b] = NULL;
            pthread_rwlock_unlock(&dev->image_locks[shard]);
            while (ti) {
                TrackedImage *nx = ti->next;
                free(ti);
                ti = nx;
            }
        }

        pthread_rwlock_wrlock(&dev->desc_lock);
        for (size_t b = 0; b < HASH_BUCKETS; ++b) {
            TrackedDescriptorSet *ds = dev->desc_sets[b];
            while (ds) {
                TrackedDescriptorSet *nx = ds->next;
                free(ds);
                ds = nx;
            }
            dev->desc_sets[b] = NULL;
        }
        pthread_rwlock_unlock(&dev->desc_lock);

        pthread_mutex_lock(&dev->cmd_pool_lock);
        for (size_t b = 0; b < CMD_BUF_HASH_BUCKETS; ++b) {
            size_t shard = b & (CMD_BUF_LOCK_SHARDS - 1U);
            pthread_rwlock_wrlock(&dev->cmd_buf_locks[shard]);
            TrackedCommandBuffer *cb = dev->cmd_bufs[b];
            dev->cmd_bufs[b] = NULL;
            pthread_rwlock_unlock(&dev->cmd_buf_locks[shard]);
            while (cb) {
                TrackedCommandBuffer *nx = cb->next;
                if (cb->split_pool != VK_NULL_HANDLE) {
                    if (split_pool_cnt == split_pool_cap) {
                        size_t ncap = split_pool_cap ? split_pool_cap * 2U : 8U;
                        VkCommandPool *np = (VkCommandPool *)realloc(
                            split_pools_to_destroy, ncap * sizeof(*np));
                        if (np) {
                            split_pools_to_destroy = np;
                            split_pool_cap = ncap;
                        }
                    }
                    if (split_pool_cnt < split_pool_cap) {
                        split_pools_to_destroy[split_pool_cnt++] = cb->split_pool;
                    }
                }
                if (cb->has_push_desc_alloc || cb->has_push_desc_sets) {
                    layer_free_cmd_buf_push_desc_sets(cb);
                }
                free(cb);
                cb = nx;
            }
        }
        for (size_t b = 0; b < CMD_POOL_HASH_BUCKETS; ++b) {
            TrackedCommandPool *cp = dev->cmd_pools[b];
            while (cp) {
                TrackedCommandPool *nx = cp->next;
                free(cp);
                cp = nx;
            }
            dev->cmd_pools[b] = NULL;
        }
        pthread_mutex_unlock(&dev->cmd_pool_lock);
        atomic_fetch_add_explicit(&g_cmd_buf_free_gen, 1ULL, memory_order_acq_rel);

        for (size_t i = 0; i < split_pool_cnt; ++i) {
            if (dev->vt.DestroyCommandPool) {
                dev->vt.DestroyCommandPool(dev->device, split_pools_to_destroy[i], NULL);
            }
        }
        free(split_pools_to_destroy);

        for (size_t i = 0; i < fast_pipe_cnt; ++i) {
            if (dev->vt.DestroyPipeline) {
                dev->vt.DestroyPipeline(dev->device, fast_pipes_to_destroy[i], NULL);
            }
        }
        free(fast_pipes_to_destroy);

        if (dev->vt.DestroyDevice) {
            dev->vt.DestroyDevice(device, pAllocator);
        }
        pthread_mutex_destroy(&dev->ane_lock);
        pthread_rwlock_destroy(&dev->handle_lock);
        pthread_rwlock_destroy(&dev->desc_lock);
        for (uint32_t s = 0U; s < IMAGE_LOCK_SHARDS; ++s) {
            pthread_rwlock_destroy(&dev->image_locks[s]);
        }
        for (uint32_t s = 0U; s < CMD_BUF_LOCK_SHARDS; ++s) {
            pthread_rwlock_destroy(&dev->cmd_buf_locks[s]);
        }
        pthread_mutex_destroy(&dev->cmd_pool_lock);
        free(dev);
    }
}

static void track_queue(DeviceData *dev, VkQueue queue, uint32_t queue_family_index) {
    if (queue == VK_NULL_HANDLE) {
        return;
    }
    pthread_mutex_lock(&g_layer_lock);
    TrackedQueue *it = g_queues;
    while (it) {
        if (it->queue == queue) {
            it->dev = dev;
            it->queue_family_index = queue_family_index;
            pthread_mutex_unlock(&g_layer_lock);
            return;
        }
        it = it->next;
    }
    TrackedQueue *q = (TrackedQueue *)calloc(1, sizeof(*q));
    if (q) {
        q->queue = queue;
        q->dispatch_key = vk_dispatch_key(queue);
        q->dev = dev;
        q->queue_family_index = queue_family_index;
        q->next = g_queues;
        g_queues = q;
        for (uint32_t fi = 0U; fi < FAST_QUEUE_SLOTS; ++fi) {
            if (atomic_load_explicit(&g_fast_queues[fi], memory_order_relaxed) == 0U) {
                atomic_store_explicit(&g_fast_queues[fi], (uintptr_t)q, memory_order_release);
                break;
            }
        }
    }
    pthread_mutex_unlock(&g_layer_lock);
}

static VKAPI_ATTR void VKAPI_CALL layer_vkGetDeviceQueue(
    VkDevice device,
    uint32_t queueFamilyIndex,
    uint32_t queueIndex,
    VkQueue *pQueue)
{
    DeviceData *dev = layer_find_device(vk_dispatch_key(device));
    if (!dev || !dev->vt.GetDeviceQueue) {
        return;
    }
    dev->vt.GetDeviceQueue(device, queueFamilyIndex, queueIndex, pQueue);
    if (pQueue) {
        track_queue(dev, *pQueue, queueFamilyIndex);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkGetDeviceQueue2(
    VkDevice device,
    const VkDeviceQueueInfo2 *pQueueInfo,
    VkQueue *pQueue)
{
    DeviceData *dev = layer_find_device(vk_dispatch_key(device));
    if (!dev || !dev->vt.GetDeviceQueue2) {
        return;
    }
    dev->vt.GetDeviceQueue2(device, pQueueInfo, pQueue);
    if (pQueue && pQueueInfo) {
        track_queue(dev, *pQueue, pQueueInfo->queueFamilyIndex);
    }
}

static VKAPI_ATTR VkResult VKAPI_CALL layer_vkCreateCommandPool(
    VkDevice device,
    const VkCommandPoolCreateInfo *pCreateInfo,
    const VkAllocationCallbacks *pAllocator,
    VkCommandPool *pCommandPool)
{
    DeviceData *dev = layer_find_device(vk_dispatch_key(device));
    if (!dev || !dev->vt.CreateCommandPool) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    VkResult res = dev->vt.CreateCommandPool(device, pCreateInfo, pAllocator, pCommandPool);
    if (res == VK_SUCCESS && pCommandPool && pCreateInfo) {
        TrackedCommandPool *cp = (TrackedCommandPool *)calloc(1, sizeof(*cp));
        if (cp) {
            cp->pool = *pCommandPool;
            cp->queue_family_index = pCreateInfo->queueFamilyIndex;
            size_t pb = (size_t)(hash_u64((uint64_t)(uintptr_t)cp->pool) & (CMD_POOL_HASH_BUCKETS - 1U));
            pthread_mutex_lock(&dev->cmd_pool_lock);
            cp->next = dev->cmd_pools[pb];
            dev->cmd_pools[pb] = cp;
            pthread_mutex_unlock(&dev->cmd_pool_lock);
        }
    }
    return res;
}

static VKAPI_ATTR void VKAPI_CALL layer_vkDestroyCommandPool(
    VkDevice device,
    VkCommandPool commandPool,
    const VkAllocationCallbacks *pAllocator)
{
    DeviceData *dev = layer_find_device(vk_dispatch_key(device));
    if (!dev) {
        return;
    }
    if (commandPool != VK_NULL_HANDLE) {
        VkCommandPool *split_pools = NULL;
        size_t sp_cnt = 0U;
        size_t sp_cap = 0U;
        TrackedCommandBuffer *to_free = NULL;

        size_t pb = (size_t)(hash_u64((uint64_t)(uintptr_t)commandPool) & (CMD_POOL_HASH_BUCKETS - 1U));
        pthread_mutex_lock(&dev->cmd_pool_lock);
        TrackedCommandPool **cp = &dev->cmd_pools[pb];
        TrackedCommandPool *rm_pool = NULL;
        while (*cp) {
            if ((*cp)->pool == commandPool) {
                rm_pool = *cp;
                *cp = rm_pool->next;
                break;
            }
            cp = &(*cp)->next;
        }
        if (rm_pool) {
            TrackedCommandBuffer *cb = rm_pool->pool_head;
            rm_pool->pool_head = NULL;
            while (cb) {
                TrackedCommandBuffer *pool_nx = cb->pool_next;
                size_t b = (size_t)(hash_u64((uint64_t)(uintptr_t)cb->cmd) & (CMD_BUF_HASH_BUCKETS - 1U));
                size_t shard = b & (CMD_BUF_LOCK_SHARDS - 1U);
                pthread_rwlock_wrlock(&dev->cmd_buf_locks[shard]);
                TrackedCommandBuffer **pp = &dev->cmd_bufs[b];
                while (*pp) {
                    if (*pp == cb) {
                        *pp = cb->next;
                        break;
                    }
                    pp = &(*pp)->next;
                }
                pthread_rwlock_unlock(&dev->cmd_buf_locks[shard]);
                cb->pool_node = NULL;
                cb->pool_prev = NULL;
                cb->pool_next = NULL;
                cb->next = to_free;
                to_free = cb;
                cb = pool_nx;
            }
            free(rm_pool);
        }
        pthread_mutex_unlock(&dev->cmd_pool_lock);

        if (to_free) {
            atomic_fetch_add_explicit(&g_cmd_buf_free_gen, 1ULL, memory_order_acq_rel);
            while (to_free) {
                TrackedCommandBuffer *rm = to_free;
                to_free = rm->next;
                if (rm->split_pool != VK_NULL_HANDLE) {
                    if (sp_cnt == sp_cap) {
                        size_t ncap = sp_cap ? sp_cap * 2U : 4U;
                        VkCommandPool *np = (VkCommandPool *)realloc(
                            split_pools, ncap * sizeof(*np));
                        if (np) {
                            split_pools = np;
                            sp_cap = ncap;
                        }
                    }
                    if (sp_cnt < sp_cap) {
                        split_pools[sp_cnt++] = rm->split_pool;
                    }
                }
                if (rm->has_push_desc_alloc || rm->has_push_desc_sets) {
                    layer_free_cmd_buf_push_desc_sets(rm);
                }
                free(rm);
            }
        }

        for (size_t i = 0; i < sp_cnt; ++i) {
            if (dev->vt.DestroyCommandPool) {
                dev->vt.DestroyCommandPool(dev->device, split_pools[i], NULL);
            }
        }
        free(split_pools);
    }
    if (dev->vt.DestroyCommandPool) {
        dev->vt.DestroyCommandPool(device, commandPool, pAllocator);
    }
}

static VKAPI_ATTR VkResult VKAPI_CALL layer_vkResetCommandPool(
    VkDevice device,
    VkCommandPool commandPool,
    VkCommandPoolResetFlags flags)
{
    DeviceData *dev = layer_find_device(vk_dispatch_key(device));
    if (!dev || !dev->vt.ResetCommandPool) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    VkResult res = dev->vt.ResetCommandPool(device, commandPool, flags);
    if (res == VK_SUCCESS) {
        size_t pb = (size_t)(hash_u64((uint64_t)(uintptr_t)commandPool) & (CMD_POOL_HASH_BUCKETS - 1U));
        pthread_mutex_lock(&dev->cmd_pool_lock);
        TrackedCommandPool *cp = dev->cmd_pools[pb];
        while (cp && cp->pool != commandPool) {
            cp = cp->next;
        }
        if (cp) {
            for (TrackedCommandBuffer *cb = cp->pool_head; cb; cb = cb->pool_next) {
                reset_cmd_buf_state(cb);
            }
        }
        pthread_mutex_unlock(&dev->cmd_pool_lock);
    }
    return res;
}

static VKAPI_ATTR VkResult VKAPI_CALL layer_vkAllocateCommandBuffers(
    VkDevice device,
    const VkCommandBufferAllocateInfo *pAllocateInfo,
    VkCommandBuffer *pCommandBuffers)
{
    DeviceData *dev = layer_find_device(vk_dispatch_key(device));
    if (!dev || !dev->vt.AllocateCommandBuffers) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    VkResult res = dev->vt.AllocateCommandBuffers(device, pAllocateInfo, pCommandBuffers);
    if (res == VK_SUCCESS && pAllocateInfo && pCommandBuffers) {
        size_t pb = (size_t)(hash_u64((uint64_t)(uintptr_t)pAllocateInfo->commandPool) & (CMD_POOL_HASH_BUCKETS - 1U));
        pthread_mutex_lock(&dev->cmd_pool_lock);
        TrackedCommandPool *cp = dev->cmd_pools[pb];
        while (cp && cp->pool != pAllocateInfo->commandPool) {
            cp = cp->next;
        }
        uint32_t qf = cp ? cp->queue_family_index : 0U;
        for (uint32_t i = 0; i < pAllocateInfo->commandBufferCount; ++i) {
            TrackedCommandBuffer *cb = (TrackedCommandBuffer *)calloc(1, sizeof(*cb));
            if (cb) {
                cb->cmd = pCommandBuffers[i];
                cb->active_downstream_cmd = pCommandBuffers[i];
                cb->dispatch_key = vk_dispatch_key(pCommandBuffers[i]);
                cb->dev = dev;
                cb->pool = pAllocateInfo->commandPool;
                cb->queue_family_index = qf;
                cb->level = pAllocateInfo->level;
                if (cp) {
                    cb->pool_node = cp;
                    cb->pool_next = cp->pool_head;
                    if (cp->pool_head) {
                        cp->pool_head->pool_prev = cb;
                    }
                    cp->pool_head = cb;
                }
                size_t b = (size_t)(hash_u64((uint64_t)(uintptr_t)cb->cmd) & (CMD_BUF_HASH_BUCKETS - 1U));
                size_t shard = b & (CMD_BUF_LOCK_SHARDS - 1U);
                pthread_rwlock_wrlock(&dev->cmd_buf_locks[shard]);
                cb->next = dev->cmd_bufs[b];
                dev->cmd_bufs[b] = cb;
                pthread_rwlock_unlock(&dev->cmd_buf_locks[shard]);
            }
        }
        pthread_mutex_unlock(&dev->cmd_pool_lock);
    }
    return res;
}

static VKAPI_ATTR void VKAPI_CALL layer_vkFreeCommandBuffers(
    VkDevice device,
    VkCommandPool commandPool,
    uint32_t commandBufferCount,
    const VkCommandBuffer *pCommandBuffers)
{
    DeviceData *dev = layer_find_device(vk_dispatch_key(device));
    if (!dev) {
        return;
    }
    if (pCommandBuffers && commandBufferCount > 0U) {
        VkCommandPool *split_pools = NULL;
        size_t sp_cnt = 0U;
        size_t sp_cap = 0U;
        TrackedCommandBuffer *to_free = NULL;

        pthread_mutex_lock(&dev->cmd_pool_lock);
        for (uint32_t i = 0; i < commandBufferCount; ++i) {
            VkCommandBuffer cmd = pCommandBuffers[i];
            if (cmd == VK_NULL_HANDLE) {
                continue;
            }
            size_t b = (size_t)(hash_u64((uint64_t)(uintptr_t)cmd) & (CMD_BUF_HASH_BUCKETS - 1U));
            size_t shard = b & (CMD_BUF_LOCK_SHARDS - 1U);
            TrackedCommandBuffer *rm = NULL;
            pthread_rwlock_wrlock(&dev->cmd_buf_locks[shard]);
            TrackedCommandBuffer **pp = &dev->cmd_bufs[b];
            while (*pp) {
                if ((*pp)->cmd == cmd) {
                    rm = *pp;
                    *pp = rm->next;
                    break;
                }
                pp = &(*pp)->next;
            }
            pthread_rwlock_unlock(&dev->cmd_buf_locks[shard]);
            if (rm) {
                if (rm->pool_node) {
                    if (rm->pool_prev) {
                        rm->pool_prev->pool_next = rm->pool_next;
                    } else if (rm->pool_node->pool_head == rm) {
                        rm->pool_node->pool_head = rm->pool_next;
                    }
                    if (rm->pool_next) {
                        rm->pool_next->pool_prev = rm->pool_prev;
                    }
                    rm->pool_node = NULL;
                    rm->pool_prev = NULL;
                    rm->pool_next = NULL;
                }
                rm->next = to_free;
                to_free = rm;
            }
        }
        pthread_mutex_unlock(&dev->cmd_pool_lock);

        if (to_free) {
            atomic_fetch_add_explicit(&g_cmd_buf_free_gen, 1ULL, memory_order_acq_rel);
            while (to_free) {
                TrackedCommandBuffer *rm = to_free;
                to_free = rm->next;
                if (rm->split_pool != VK_NULL_HANDLE) {
                    if (sp_cnt == sp_cap) {
                        size_t ncap = sp_cap ? sp_cap * 2U : 4U;
                        VkCommandPool *np = (VkCommandPool *)realloc(
                            split_pools, ncap * sizeof(*np));
                        if (np) {
                            split_pools = np;
                            sp_cap = ncap;
                        }
                    }
                    if (sp_cnt < sp_cap) {
                        split_pools[sp_cnt++] = rm->split_pool;
                    }
                }
                if (rm->has_push_desc_alloc || rm->has_push_desc_sets) {
                    layer_free_cmd_buf_push_desc_sets(rm);
                }
                free(rm);
            }
        }

        for (size_t i = 0; i < sp_cnt; ++i) {
            if (dev->vt.DestroyCommandPool) {
                dev->vt.DestroyCommandPool(dev->device, split_pools[i], NULL);
            }
        }
        free(split_pools);
    }
    if (dev->vt.FreeCommandBuffers) {
        dev->vt.FreeCommandBuffers(device, commandPool, commandBufferCount, pCommandBuffers);
    }
}

static VKAPI_ATTR VkResult VKAPI_CALL layer_vkBeginCommandBuffer(
    VkCommandBuffer commandBuffer,
    const VkCommandBufferBeginInfo *pBeginInfo)
{
    TrackedCommandBuffer *cb = layer_find_cmd_buf(commandBuffer);
    DeviceData *dev = cb ? cb->dev : layer_find_device(vk_dispatch_key(commandBuffer));
    if (!dev || !dev->vt.BeginCommandBuffer) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (cb) {
        reset_cmd_buf_state(cb);
        cb->reset.begin_flags = pBeginInfo ? pBeginInfo->flags : 0U;
        cb->state_dirty = true;
    }
    return dev->vt.BeginCommandBuffer(commandBuffer, pBeginInfo);
}

static VKAPI_ATTR VkResult VKAPI_CALL layer_vkEndCommandBuffer(
    VkCommandBuffer commandBuffer)
{
    TrackedCommandBuffer *cb = layer_find_cmd_buf(commandBuffer);
    DeviceData *dev = cb ? cb->dev : layer_find_device(vk_dispatch_key(commandBuffer));
    if (!dev || !dev->vt.EndCommandBuffer) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    VkResult res = dev->vt.EndCommandBuffer(commandBuffer);
    if (cb && cb->reset.split_active && cb->split_cmd_post != VK_NULL_HANDLE) {
        VkResult res_post = dev->vt.EndCommandBuffer(cb->split_cmd_post);
        if (res == VK_SUCCESS && res_post != VK_SUCCESS) {
            res = res_post;
        }
    }
    if (cb && cb->reset.mlfi_split_count > 0U) {
        for (uint32_t k = 0; k < cb->reset.mlfi_split_count; ++k) {
            if (cb->mlfi_seg_cmds[k] != VK_NULL_HANDLE) {
                VkResult rs = dev->vt.EndCommandBuffer(cb->mlfi_seg_cmds[k]);
                if (res == VK_SUCCESS && rs != VK_SUCCESS) {
                    res = rs;
                }
            }
        }
    }
    return res;
}

static VKAPI_ATTR VkResult VKAPI_CALL layer_vkResetCommandBuffer(
    VkCommandBuffer commandBuffer,
    VkCommandBufferResetFlags flags)
{
    TrackedCommandBuffer *cb = layer_find_cmd_buf(commandBuffer);
    DeviceData *dev = cb ? cb->dev : layer_find_device(vk_dispatch_key(commandBuffer));
    if (!dev || !dev->vt.ResetCommandBuffer) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (cb) {
        if (cb->split_cmd_post != VK_NULL_HANDLE) {
            (void)dev->vt.ResetCommandBuffer(cb->split_cmd_post, 0);
        }
        for (uint32_t k = 0; k < MLFI_MAX_SPLITS; ++k) {
            if (cb->mlfi_seg_cmds[k] != VK_NULL_HANDLE) {
                (void)dev->vt.ResetCommandBuffer(cb->mlfi_seg_cmds[k], 0);
            }
        }
        reset_cmd_buf_state(cb);
    }
    return dev->vt.ResetCommandBuffer(commandBuffer, flags);
}

static VKAPI_ATTR VkResult VKAPI_CALL layer_vkAllocateDescriptorSets(
    VkDevice device,
    const VkDescriptorSetAllocateInfo *pAllocateInfo,
    VkDescriptorSet *pDescriptorSets)
{
    DeviceData *dev = layer_find_device(vk_dispatch_key(device));
    if (!dev || !dev->vt.AllocateDescriptorSets) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    VkResult res = dev->vt.AllocateDescriptorSets(device, pAllocateInfo, pDescriptorSets);
    if (res == VK_SUCCESS && pAllocateInfo && pDescriptorSets) {
        pthread_rwlock_wrlock(&dev->desc_lock);
        for (uint32_t i = 0; i < pAllocateInfo->descriptorSetCount; ++i) {
            (void)layer_find_or_create_desc_set_wrlocked(
                dev, pDescriptorSets[i], pAllocateInfo->descriptorPool);
        }
        pthread_rwlock_unlock(&dev->desc_lock);
    }
    return res;
}

static VKAPI_ATTR VkResult VKAPI_CALL layer_vkFreeDescriptorSets(
    VkDevice device,
    VkDescriptorPool descriptorPool,
    uint32_t descriptorSetCount,
    const VkDescriptorSet *pDescriptorSets)
{
    DeviceData *dev = layer_find_device(vk_dispatch_key(device));
    if (!dev || !dev->vt.FreeDescriptorSets) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (pDescriptorSets) {
        pthread_rwlock_wrlock(&dev->desc_lock);
        for (uint32_t i = 0; i < descriptorSetCount; ++i) {
            layer_remove_desc_set_wrlocked(dev, pDescriptorSets[i]);
        }
        pthread_rwlock_unlock(&dev->desc_lock);
    }
    return dev->vt.FreeDescriptorSets(device, descriptorPool, descriptorSetCount, pDescriptorSets);
}

static VKAPI_ATTR VkResult VKAPI_CALL layer_vkResetDescriptorPool(
    VkDevice device,
    VkDescriptorPool descriptorPool,
    VkDescriptorPoolResetFlags flags)
{
    DeviceData *dev = layer_find_device(vk_dispatch_key(device));
    if (!dev || !dev->vt.ResetDescriptorPool) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    pthread_rwlock_wrlock(&dev->desc_lock);
    layer_remove_desc_sets_for_pool_wrlocked(dev, descriptorPool);
    pthread_rwlock_unlock(&dev->desc_lock);
    return dev->vt.ResetDescriptorPool(device, descriptorPool, flags);
}

static VKAPI_ATTR void VKAPI_CALL layer_vkDestroyDescriptorPool(
    VkDevice device,
    VkDescriptorPool descriptorPool,
    const VkAllocationCallbacks *pAllocator)
{
    DeviceData *dev = layer_find_device(vk_dispatch_key(device));
    if (!dev) {
        return;
    }
    pthread_rwlock_wrlock(&dev->desc_lock);
    layer_remove_desc_sets_for_pool_wrlocked(dev, descriptorPool);
    pthread_rwlock_unlock(&dev->desc_lock);
    if (dev->vt.DestroyDescriptorPool) {
        dev->vt.DestroyDescriptorPool(device, descriptorPool, pAllocator);
    }
}

static VKAPI_ATTR VkResult VKAPI_CALL layer_vkCreateImage(
    VkDevice device,
    const VkImageCreateInfo *pCreateInfo,
    const VkAllocationCallbacks *pAllocator,
    VkImage *pImage)
{
    DeviceData *dev = layer_find_device(vk_dispatch_key(device));
    if (!dev || !dev->vt.CreateImage) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    VkResult res = dev->vt.CreateImage(device, pCreateInfo, pAllocator, pImage);
    if (res == VK_SUCCESS && pImage && *pImage != VK_NULL_HANDLE && pCreateInfo) {
        TrackedImage *ti = (TrackedImage *)calloc(1, sizeof(*ti));
        if (ti) {
            ti->image = *pImage;
            ti->format = pCreateInfo->format;
            ti->extent = pCreateInfo->extent;
            ti->image_type = pCreateInfo->imageType;
            ti->usage = pCreateInfo->usage;
            ti->aspect = aspect_for_format(pCreateInfo->format);
            ti->mip_levels = pCreateInfo->mipLevels;
            ti->array_layers = pCreateInfo->arrayLayers;
            size_t b = (size_t)(hash_u64((uint64_t)(uintptr_t)ti->image) & (IMAGE_HASH_BUCKETS - 1U));
            size_t shard = b & (IMAGE_LOCK_SHARDS - 1U);
            pthread_rwlock_wrlock(&dev->image_locks[shard]);
            ti->next = dev->images[b];
            dev->images[b] = ti;
            pthread_rwlock_unlock(&dev->image_locks[shard]);
        }
    }
    return res;
}

static VKAPI_ATTR void VKAPI_CALL layer_vkDestroyImage(
    VkDevice device,
    VkImage image,
    const VkAllocationCallbacks *pAllocator)
{
    DeviceData *dev = layer_find_device(vk_dispatch_key(device));
    if (!dev) {
        return;
    }
    if (image != VK_NULL_HANDLE) {
        uint64_t h = hash_u64((uint64_t)(uintptr_t)image);
        size_t ib = (size_t)(h & (IMAGE_HASH_BUCKETS - 1U));
        size_t shard = ib & (IMAGE_LOCK_SHARDS - 1U);

        pthread_rwlock_wrlock(&dev->image_locks[shard]);
        TrackedImage **tpp = &dev->images[ib];
        while (*tpp) {
            if ((*tpp)->image == image) {
                TrackedImage *rm = *tpp;
                *tpp = rm->next;
                free(rm);
                break;
            }
            tpp = &(*tpp)->next;
        }
        pthread_rwlock_unlock(&dev->image_locks[shard]);

        CachedImageView *views_to_destroy = NULL;
        if (__builtin_expect(
                atomic_load_explicit(&dev->cached_view_count, memory_order_acquire) != 0U, 0)) {
            size_t vb = (size_t)(h & (HASH_BUCKETS - 1U));
            uint32_t removed = 0U;
            pthread_rwlock_wrlock(&dev->handle_lock);
            CachedImageView **vpp = &dev->cached_views[vb];
            while (*vpp) {
                if ((*vpp)->image == image) {
                    CachedImageView *rm = *vpp;
                    *vpp = rm->next;
                    rm->next = views_to_destroy;
                    views_to_destroy = rm;
                    removed++;
                } else {
                    vpp = &(*vpp)->next;
                }
            }
            if (removed > 0U) {
                atomic_fetch_sub_explicit(&dev->cached_view_count, removed, memory_order_acq_rel);
            }
            pthread_rwlock_unlock(&dev->handle_lock);
        }

        while (views_to_destroy) {
            CachedImageView *nx = views_to_destroy->next;
            if (views_to_destroy->view != VK_NULL_HANDLE && dev->vt.DestroyImageView) {
                dev->vt.DestroyImageView(dev->device, views_to_destroy->view, NULL);
            }
            free(views_to_destroy);
            views_to_destroy = nx;
        }
    }
    if (dev->vt.DestroyImage) {
        dev->vt.DestroyImage(device, image, pAllocator);
    }
}

/* -------------------------------------------------------------------------
 * Native FP16 cmat-8x8 postpass shader/pipeline interception
 * ------------------------------------------------------------------------- */

VkPipeline layer_find_postpass_fast_pipeline_locked(
    DeviceData *dev,
    VkPipeline orig_pipe,
    TrackedCompanionKind *out_kind) {
    if (out_kind) {
        *out_kind = TRACKED_COMPANION_NONE;
    }
    if (!dev || orig_pipe == VK_NULL_HANDLE) {
        return VK_NULL_HANDLE;
    }
    size_t b = (size_t)(hash_u64((uint64_t)(uintptr_t)orig_pipe) & (HASH_BUCKETS - 1U));
    TrackedPostpassPipeline *it = dev->postpass_pipes[b];
    while (it) {
        if (it->orig_pipe == orig_pipe) {
            if (out_kind) {
                *out_kind = it->kind;
            }
            return it->fast_pipe;
        }
        it = it->next;
    }
    return VK_NULL_HANDLE;
}

static bool stage_has_inline_shader_module(
    const VkPipelineShaderStageCreateInfo *stage,
    const uint32_t **out_words,
    size_t *out_word_count)
{
    if (!stage) {
        return false;
    }
    for (const VkBaseInStructure *cur = (const VkBaseInStructure *)stage->pNext;
         cur != NULL; cur = cur->pNext) {
        if (cur->sType == VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO) {
            const VkShaderModuleCreateInfo *smci = (const VkShaderModuleCreateInfo *)cur;
            if (smci->pCode && smci->codeSize >= 20U && (smci->codeSize & 3U) == 0U) {
                if (out_words) {
                    *out_words = smci->pCode;
                }
                if (out_word_count) {
                    *out_word_count = smci->codeSize / 4U;
                }
                return true;
            }
        }
    }
    return false;
}

static bool ci_is_warm_module_id_lookup(const VkComputePipelineCreateInfo *ci) {
    if (!ci || ci->stage.module != VK_NULL_HANDLE) {
        return false;
    }
    if (stage_has_inline_shader_module(&ci->stage, NULL, NULL)) {
        return false;
    }
    bool has_mod_id = false;
    for (const VkBaseInStructure *cur = (const VkBaseInStructure *)ci->stage.pNext;
         cur != NULL; cur = cur->pNext) {
        if (cur->sType == VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_MODULE_IDENTIFIER_CREATE_INFO_EXT) {
            has_mod_id = true;
            break;
        }
    }
    if (!has_mod_id) {
        return false;
    }
    bool fail_on_compile =
        (ci->flags & VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT) != 0U;
    for (const VkBaseInStructure *cur = (const VkBaseInStructure *)ci->pNext;
         cur != NULL; cur = cur->pNext) {
        if (cur->sType == VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO) {
            const VkPipelineCreateFlags2CreateInfo *f2 =
                (const VkPipelineCreateFlags2CreateInfo *)cur;
            if ((f2->flags & VK_PIPELINE_CREATE_2_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT) != 0ULL) {
                fail_on_compile = true;
            }
        }
    }
    return fail_on_compile;
}

static VKAPI_ATTR VkResult VKAPI_CALL layer_vkCreateShaderModule(
    VkDevice device,
    const VkShaderModuleCreateInfo *pCreateInfo,
    const VkAllocationCallbacks *pAllocator,
    VkShaderModule *pShaderModule)
{
    DeviceData *dev = layer_find_device(vk_dispatch_key(device));
    if (!dev || !dev->vt.CreateShaderModule) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    VkResult res = dev->vt.CreateShaderModule(device, pCreateInfo, pAllocator, pShaderModule);
    if (res == VK_SUCCESS && (dev->cmat_postpass_enabled || dev->cmat_prepass_enabled) &&
        pShaderModule && *pShaderModule != VK_NULL_HANDLE &&
        pCreateInfo && pCreateInfo->pCode &&
        pCreateInfo->codeSize >= 20U && (pCreateInfo->codeSize & 3U) == 0U) {
        size_t word_count = pCreateInfo->codeSize / 4U;
        bool is_post = dev->cmat_postpass_enabled &&
                       fsr4_postpass_spirv_is_candidate(pCreateInfo->pCode, word_count);
        bool is_pre = !is_post && dev->cmat_prepass_enabled &&
                      fsr4_prepass_spirv_is_candidate(pCreateInfo->pCode, word_count);
        if (is_post || is_pre) {
            uint32_t *copy = (uint32_t *)malloc(pCreateInfo->codeSize);
            TrackedPostpassShader *ps = (TrackedPostpassShader *)calloc(1, sizeof(*ps));
            if (copy && ps) {
                memcpy(copy, pCreateInfo->pCode, pCreateInfo->codeSize);
                ps->module = *pShaderModule;
                ps->words = copy;
                ps->word_count = word_count;
                ps->is_prepass = is_pre;
                size_t b = (size_t)(hash_u64((uint64_t)(uintptr_t)*pShaderModule) & (HASH_BUCKETS - 1U));
                pthread_rwlock_wrlock(&dev->handle_lock);
                ps->next = dev->postpass_shaders[b];
                dev->postpass_shaders[b] = ps;
                pthread_rwlock_unlock(&dev->handle_lock);
            } else {
                free(copy);
                free(ps);
            }
        }
    }
    return res;
}

static VKAPI_ATTR void VKAPI_CALL layer_vkDestroyShaderModule(
    VkDevice device,
    VkShaderModule shaderModule,
    const VkAllocationCallbacks *pAllocator)
{
    DeviceData *dev = layer_find_device(vk_dispatch_key(device));
    if (!dev) {
        return;
    }
    if (shaderModule != VK_NULL_HANDLE) {
        size_t b = (size_t)(hash_u64((uint64_t)(uintptr_t)shaderModule) & (HASH_BUCKETS - 1U));
        pthread_rwlock_wrlock(&dev->handle_lock);
        TrackedPostpassShader **pp = &dev->postpass_shaders[b];
        while (*pp) {
            if ((*pp)->module == shaderModule) {
                TrackedPostpassShader *rm = *pp;
                *pp = rm->next;
                free(rm->words);
                free(rm);
                break;
            }
            pp = &(*pp)->next;
        }
        pthread_rwlock_unlock(&dev->handle_lock);
    }
    if (dev->vt.DestroyShaderModule) {
        dev->vt.DestroyShaderModule(device, shaderModule, pAllocator);
    }
}

static VKAPI_ATTR VkResult VKAPI_CALL layer_vkCreateComputePipelines(
    VkDevice device,
    VkPipelineCache pipelineCache,
    uint32_t createInfoCount,
    const VkComputePipelineCreateInfo *pCreateInfos,
    const VkAllocationCallbacks *pAllocator,
    VkPipeline *pPipelines)
{
    DeviceData *dev = layer_find_device(vk_dispatch_key(device));
    if (!dev || !dev->vt.CreateComputePipelines) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }

    /* On warm Fossilize caches, vkd3d-proton probes pipelines via VK_EXT_shader_module_identifier
     * without passing SPIR-V. Return VK_PIPELINE_COMPILE_REQUIRED so vkd3d-proton falls back to
     * supplying SPIR-V, allowing us to detect & patch 3-scale INT8 postpass shaders cleanly. */
    if ((dev->cmat_postpass_enabled || dev->cmat_prepass_enabled) &&
        createInfoCount > 0U && pCreateInfos && pPipelines) {
        bool all_warm_id = true;
        for (uint32_t i = 0U; i < createInfoCount; ++i) {
            if (!ci_is_warm_module_id_lookup(&pCreateInfos[i])) {
                all_warm_id = false;
                break;
            }
        }
        if (all_warm_id) {
            for (uint32_t i = 0U; i < createInfoCount; ++i) {
                pPipelines[i] = VK_NULL_HANDLE;
            }
            return VK_PIPELINE_COMPILE_REQUIRED;
        }
    }

    VkResult res = dev->vt.CreateComputePipelines(
        device, pipelineCache, createInfoCount, pCreateInfos, pAllocator, pPipelines);
    if (res != VK_SUCCESS || (!dev->cmat_postpass_enabled && !dev->cmat_prepass_enabled) ||
        !pCreateInfos || !pPipelines ||
        !dev->vt.CreateShaderModule || !dev->vt.DestroyShaderModule) {
        return res;
    }

    for (uint32_t i = 0U; i < createInfoCount; ++i) {
        if (pPipelines[i] == VK_NULL_HANDLE) {
            continue;
        }
        const VkComputePipelineCreateInfo *ci = &pCreateInfos[i];
        uint32_t *spv_copy = NULL;
        const uint32_t *src_words = NULL;
        size_t src_word_count = 0U;
        bool is_prepass = false;

        if (ci->stage.module != VK_NULL_HANDLE) {
            size_t b = (size_t)(hash_u64((uint64_t)(uintptr_t)ci->stage.module) & (HASH_BUCKETS - 1U));
            pthread_rwlock_rdlock(&dev->handle_lock);
            TrackedPostpassShader *ps = dev->postpass_shaders[b];
            while (ps) {
                if (ps->module == ci->stage.module) {
                    spv_copy = (uint32_t *)malloc(ps->word_count * sizeof(uint32_t));
                    if (spv_copy) {
                        memcpy(spv_copy, ps->words, ps->word_count * sizeof(uint32_t));
                        src_words = spv_copy;
                        src_word_count = ps->word_count;
                        is_prepass = ps->is_prepass;
                    }
                    break;
                }
                ps = ps->next;
            }
            pthread_rwlock_unlock(&dev->handle_lock);
        } else {
            const uint32_t *inline_w = NULL;
            size_t inline_n = 0U;
            if (stage_has_inline_shader_module(&ci->stage, &inline_w, &inline_n)) {
                if (dev->cmat_postpass_enabled && fsr4_postpass_spirv_is_candidate(inline_w, inline_n)) {
                    src_words = inline_w;
                    src_word_count = inline_n;
                    is_prepass = false;
                } else if (dev->cmat_prepass_enabled && fsr4_prepass_spirv_is_candidate(inline_w, inline_n)) {
                    src_words = inline_w;
                    src_word_count = inline_n;
                    is_prepass = true;
                }
            }
        }

        if (!src_words || src_word_count == 0U) {
            free(spv_copy);
            continue;
        }

        uint64_t meta_bda = is_prepass
                                ? vk_hybrid_ensure_prepass_meta(dev)
                                : vk_hybrid_ensure_postpass_meta(dev);
        uint32_t *patched_words = NULL;
        size_t patched_word_count = 0U;
        Fsr4PostpassPatchStats stats;
        memset(&stats, 0, sizeof(stats));

        bool patched_ok = (meta_bda != 0ULL) &&
            (is_prepass
                 ? fsr4_prepass_spirv_patch(src_words, src_word_count, meta_bda,
                                            &patched_words, &patched_word_count, &stats)
                 : fsr4_postpass_spirv_patch(src_words, src_word_count, meta_bda,
                                             &patched_words, &patched_word_count, &stats));
        if (!patched_ok) {
            layer_log_info("%s candidate patch failed (meta_bda=%llu, words=%zu)",
                           is_prepass ? "Prepass" : "Postpass",
                           (unsigned long long)meta_bda, src_word_count);
        }
        if (patched_ok) {
            VkShaderModuleCreateInfo smci;
            memset(&smci, 0, sizeof(smci));
            smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
            smci.codeSize = patched_word_count * sizeof(uint32_t);
            smci.pCode = patched_words;

            VkShaderModule fast_sm = VK_NULL_HANDLE;
            if (dev->vt.CreateShaderModule(device, &smci, NULL, &fast_sm) == VK_SUCCESS &&
                fast_sm != VK_NULL_HANDLE) {
                VkComputePipelineCreateInfo fast_ci = *ci;
                fast_ci.flags &= ~VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT;
                fast_ci.stage.module = fast_sm;

                /* Strip inline shader module / module identifier from stage.pNext head if present */
                const VkBaseInStructure *spn = (const VkBaseInStructure *)fast_ci.stage.pNext;
                while (spn &&
                       (spn->sType == VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO ||
                        spn->sType == VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_MODULE_IDENTIFIER_CREATE_INFO_EXT)) {
                    spn = spn->pNext;
                }
                fast_ci.stage.pNext = spn;

                /* Clear FAIL_ON_PIPELINE_COMPILE_REQUIRED in flags2 if at pNext head */
                VkPipelineCreateFlags2CreateInfo fast_f2;
                if (fast_ci.pNext &&
                    ((const VkBaseInStructure *)fast_ci.pNext)->sType ==
                        VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO) {
                    fast_f2 = *(const VkPipelineCreateFlags2CreateInfo *)fast_ci.pNext;
                    fast_f2.flags &= ~VK_PIPELINE_CREATE_2_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT;
                    fast_ci.pNext = &fast_f2;
                }

                VkPipeline fast_pipe = VK_NULL_HANDLE;
                VkResult fres = dev->vt.CreateComputePipelines(
                    device, VK_NULL_HANDLE, 1U, &fast_ci, NULL, &fast_pipe);
                dev->vt.DestroyShaderModule(device, fast_sm, NULL);

                if (fres == VK_SUCCESS && fast_pipe != VK_NULL_HANDLE) {
                    TrackedPostpassPipeline *tp =
                        (TrackedPostpassPipeline *)calloc(1, sizeof(*tp));
                    if (tp) {
                        tp->orig_pipe = pPipelines[i];
                        tp->fast_pipe = fast_pipe;
                        tp->kind = is_prepass
                                       ? TRACKED_COMPANION_PREPASS_FP8
                                       : (stats.is_fp8_cmat ? TRACKED_COMPANION_POSTPASS_FP8
                                                            : TRACKED_COMPANION_POSTPASS_INT8);
                        size_t b = (size_t)(hash_u64((uint64_t)(uintptr_t)pPipelines[i]) & (HASH_BUCKETS - 1U));
                        pthread_rwlock_wrlock(&dev->handle_lock);
                        tp->next = dev->postpass_pipes[b];
                        dev->postpass_pipes[b] = tp;
                        atomic_fetch_add_explicit(&dev->postpass_pipe_count, 1U, memory_order_release);
                        if (is_prepass) {
                            uint32_t old_pre = atomic_load_explicit(&dev->prepass_pipe_count, memory_order_relaxed);
                            atomic_store_explicit(&dev->fast_prepass_orig_pipe,
                                                  (old_pre == 0U) ? (uintptr_t)pPipelines[i] : 0U,
                                                  memory_order_release);
                            atomic_store_explicit(&dev->prepass_pipe_count, old_pre + 1U, memory_order_release);
                        }
                        pthread_rwlock_unlock(&dev->handle_lock);
                        if (is_prepass) {
                            layer_log_info("Patched FSR4 3-scale FP8 WMMA prepass pipeline %p -> %p "
                                           "(CoopMatMulAdd %u -> %u, words %u -> %u)",
                                           (void *)pPipelines[i], (void *)fast_pipe,
                                           stats.orig_sdot_count, stats.patched_sdot_count,
                                           stats.orig_word_count, stats.patched_word_count);
                        } else {
                            layer_log_info("Patched FSR4 3-scale %s postpass pipeline %p -> %p "
                                           "(%s %u -> %u, words %u -> %u, stride=%u)",
                                           stats.is_fp8_cmat ? "FP8 WMMA" : "INT8",
                                           (void *)pPipelines[i], (void *)fast_pipe,
                                           stats.is_fp8_cmat ? "CoopMatMulAdd" : "OpSDot",
                                           stats.orig_sdot_count, stats.patched_sdot_count,
                                           stats.orig_word_count, stats.patched_word_count,
                                           stats.scratch_stride_u32);
                        }
                    } else if (dev->vt.DestroyPipeline) {
                        dev->vt.DestroyPipeline(device, fast_pipe, NULL);
                    }
                } else {
                    layer_log_warn("Companion cmat-8x8 %s pipeline creation failed (res=%d); keeping original",
                                   is_prepass ? "prepass" : "postpass", (int)fres);
                }
            }
            free(patched_words);
        }
        free(spv_copy);
    }
    return res;
}

static VKAPI_ATTR void VKAPI_CALL layer_vkDestroyPipeline(
    VkDevice device,
    VkPipeline pipeline,
    const VkAllocationCallbacks *pAllocator)
{
    DeviceData *dev = layer_find_device(vk_dispatch_key(device));
    if (!dev) {
        return;
    }
    VkPipeline fast_to_destroy = VK_NULL_HANDLE;
    if (pipeline != VK_NULL_HANDLE) {
        size_t b = (size_t)(hash_u64((uint64_t)(uintptr_t)pipeline) & (HASH_BUCKETS - 1U));
        pthread_rwlock_wrlock(&dev->handle_lock);
        TrackedPostpassPipeline **pp = &dev->postpass_pipes[b];
        while (*pp) {
            if ((*pp)->orig_pipe == pipeline) {
                TrackedPostpassPipeline *rm = *pp;
                *pp = rm->next;
                fast_to_destroy = rm->fast_pipe;
                atomic_fetch_sub_explicit(&dev->postpass_pipe_count, 1U, memory_order_relaxed);
                if (rm->kind == TRACKED_COMPANION_PREPASS_FP8) {
                    uint32_t old_pre = atomic_load_explicit(&dev->prepass_pipe_count, memory_order_relaxed);
                    uint32_t new_pre = (old_pre > 0U) ? (old_pre - 1U) : 0U;
                    if (new_pre == 0U ||
                        atomic_load_explicit(&dev->fast_prepass_orig_pipe, memory_order_relaxed) ==
                            (uintptr_t)pipeline) {
                        atomic_store_explicit(&dev->fast_prepass_orig_pipe, 0U, memory_order_release);
                    }
                    atomic_store_explicit(&dev->prepass_pipe_count, new_pre, memory_order_release);
                }
                free(rm);
                break;
            }
            pp = &(*pp)->next;
        }
        pthread_rwlock_unlock(&dev->handle_lock);
    }
    if (fast_to_destroy != VK_NULL_HANDLE && dev->vt.DestroyPipeline) {
        dev->vt.DestroyPipeline(device, fast_to_destroy, NULL);
    }
    if (dev->vt.DestroyPipeline) {
        dev->vt.DestroyPipeline(device, pipeline, pAllocator);
    }
}

/* -------------------------------------------------------------------------
 * Transparent mid-command-buffer split forwarding + bind/dynamic/label/pass/query
 * tracking across all vkCmd* entry points.
 * ------------------------------------------------------------------------- */

static inline DeviceData *resolve_cmd_state(VkCommandBuffer cmd, TrackedCommandBuffer **out_cb, VkCommandBuffer *out_dst) {
    TrackedCommandBuffer *cb = layer_find_cmd_buf(cmd);
    if (out_cb) {
        *out_cb = cb;
    }
    if (__builtin_expect(cb != NULL, 1)) {
        if (__builtin_expect(!cb->state_dirty, 0)) {
            cb->state_dirty = true;
        }
        *out_dst = cb->active_downstream_cmd;
        return cb->dev;
    }
    *out_dst = cmd;
    return layer_find_device(vk_dispatch_key(cmd));
}

static inline DeviceData *mark_cmd_recorded(VkCommandBuffer cmd, VkCommandBuffer *out_dst) {
    TrackedCommandBuffer *cb = NULL;
    DeviceData *dev = resolve_cmd_state(cmd, &cb, out_dst);
    if (__builtin_expect(cb != NULL, 1)) {
        if (__builtin_expect(cb->reset.split_active, 0)) {
            cb->reset.split_post_has_cmds = true;
        } else if (__builtin_expect(cb->reset.has_sentinel, 0)) {
            cb->reset.after_sentinel = true;
        }
        if (__builtin_expect(!cb->reset.has_prior_cmds, 0)) {
            cb->reset.has_prior_cmds = true;
        }
    }
    return dev;
}

static uint32_t bind_point_index(VkPipelineBindPoint bp) {
    if (bp == VK_PIPELINE_BIND_POINT_GRAPHICS) {
        return 0U;
    }
    if (bp == VK_PIPELINE_BIND_POINT_COMPUTE) {
        return 1U;
    }
    return UINT32_MAX;
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdBindPipeline(
    VkCommandBuffer cmd, VkPipelineBindPoint pipelineBindPoint, VkPipeline pipeline)
{
    TrackedCommandBuffer *cb = NULL;
    VkCommandBuffer dst = cmd;
    DeviceData *dev = resolve_cmd_state(cmd, &cb, &dst);
    if (cb && cb->level == VK_COMMAND_BUFFER_LEVEL_PRIMARY) {
        uint32_t bpi = bind_point_index(pipelineBindPoint);
        if (bpi < 2U) {
            cb->reset.bound_pipelines[bpi] = pipeline;
        } else if (pipelineBindPoint == VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR) {
            cb->reset.bound_pipelines[2] = pipeline;
        }
    }
    if (dev && dev->vt.CmdBindPipeline) {
        dev->vt.CmdBindPipeline(dst, pipelineBindPoint, pipeline);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdPushDescriptorSetWithTemplate(
    VkCommandBuffer cmd, VkDescriptorUpdateTemplate descriptorUpdateTemplate,
    VkPipelineLayout layout, uint32_t set, const void *pData)
{
    TrackedCommandBuffer *cb = NULL;
    VkCommandBuffer dst = cmd;
    DeviceData *dev = resolve_cmd_state(cmd, &cb, &dst);
    if (!dev) {
        return;
    }
    if (cb && cb->level == VK_COMMAND_BUFFER_LEVEL_PRIMARY && !cb->reset.split_active) {
        cb->reset.has_unreplayable_state = true;
    }
    if (dev->vt.CmdPushDescriptorSetWithTemplate) {
        dev->vt.CmdPushDescriptorSetWithTemplate(dst, descriptorUpdateTemplate, layout, set, pData);
    } else if (dev->vt.CmdPushDescriptorSetWithTemplateKHR) {
        dev->vt.CmdPushDescriptorSetWithTemplateKHR(dst, descriptorUpdateTemplate, layout, set, pData);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdPushDescriptorSetWithTemplateKHR(
    VkCommandBuffer cmd, VkDescriptorUpdateTemplate descriptorUpdateTemplate,
    VkPipelineLayout layout, uint32_t set, const void *pData)
{
    TrackedCommandBuffer *cb = NULL;
    VkCommandBuffer dst = cmd;
    DeviceData *dev = resolve_cmd_state(cmd, &cb, &dst);
    if (!dev) {
        return;
    }
    if (cb && cb->level == VK_COMMAND_BUFFER_LEVEL_PRIMARY && !cb->reset.split_active) {
        cb->reset.has_unreplayable_state = true;
    }
    if (dev->vt.CmdPushDescriptorSetWithTemplateKHR) {
        dev->vt.CmdPushDescriptorSetWithTemplateKHR(dst, descriptorUpdateTemplate, layout, set, pData);
    } else if (dev->vt.CmdPushDescriptorSetWithTemplate) {
        dev->vt.CmdPushDescriptorSetWithTemplate(dst, descriptorUpdateTemplate, layout, set, pData);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdBindDescriptorBuffersEXT(
    VkCommandBuffer cmd, uint32_t bufferCount, const VkDescriptorBufferBindingInfoEXT *pBindingInfos)
{
    TrackedCommandBuffer *cb = NULL;
    VkCommandBuffer dst = cmd;
    DeviceData *dev = resolve_cmd_state(cmd, &cb, &dst);
    if (cb && cb->level == VK_COMMAND_BUFFER_LEVEL_PRIMARY && pBindingInfos) {
        uint32_t cnt = (bufferCount > MAX_TRACKED_DESC_BUFS) ? MAX_TRACKED_DESC_BUFS : bufferCount;
        cb->reset.has_desc_buffers = (cnt > 0U);
        cb->reset.desc_buffer_count = cnt;
        for (uint32_t i = 0; i < cnt; ++i) {
            cb->desc_buffers[i] = pBindingInfos[i];
            cb->desc_buffers[i].pNext = NULL;
        }
    }
    if (dev && dev->vt.CmdBindDescriptorBuffersEXT) {
        dev->vt.CmdBindDescriptorBuffersEXT(dst, bufferCount, pBindingInfos);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdSetDescriptorBufferOffsetsEXT(
    VkCommandBuffer cmd, VkPipelineBindPoint pipelineBindPoint, VkPipelineLayout layout,
    uint32_t firstSet, uint32_t setCount, const uint32_t *pBufferIndices, const VkDeviceSize *pOffsets)
{
    TrackedCommandBuffer *cb = NULL;
    VkCommandBuffer dst = cmd;
    DeviceData *dev = resolve_cmd_state(cmd, &cb, &dst);
    if (cb && cb->level == VK_COMMAND_BUFFER_LEVEL_PRIMARY && pBufferIndices && pOffsets) {
        uint32_t bpi = bind_point_index(pipelineBindPoint);
        if (bpi < 2U && setCount > 0U) {
            uint32_t cnt = (setCount > MAX_TRACKED_SETS) ? MAX_TRACKED_SETS : setCount;
            uint32_t slot = cb->reset.db_offset_count[bpi];
            for (uint32_t i = 0; i < cb->reset.db_offset_count[bpi]; ++i) {
                if (cb->db_offsets[bpi][i].first_set == firstSet &&
                    cb->db_offsets[bpi][i].set_count == cnt) {
                    slot = i;
                    break;
                }
            }
            if (slot >= MAX_TRACKED_DB_OFFS) {
                memmove(&cb->db_offsets[bpi][0], &cb->db_offsets[bpi][1],
                        (MAX_TRACKED_DB_OFFS - 1U) * sizeof(cb->db_offsets[bpi][0]));
                slot = MAX_TRACKED_DB_OFFS - 1U;
            } else if (slot == cb->reset.db_offset_count[bpi]) {
                cb->reset.db_offset_count[bpi]++;
            }
            TrackedDescBufOffsets *r = &cb->db_offsets[bpi][slot];
            r->layout = layout;
            r->first_set = firstSet;
            r->set_count = cnt;
            for (uint32_t i = 0; i < cnt; ++i) {
                r->buffer_indices[i] = pBufferIndices[i];
                r->offsets[i] = pOffsets[i];
            }
        } else if (bpi >= 2U && !cb->reset.split_active) {
            cb->reset.has_unreplayable_state = true;
        }
    }
    if (dev && dev->vt.CmdSetDescriptorBufferOffsetsEXT) {
        dev->vt.CmdSetDescriptorBufferOffsetsEXT(
            dst, pipelineBindPoint, layout, firstSet, setCount, pBufferIndices, pOffsets);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdBindDescriptorBufferEmbeddedSamplersEXT(
    VkCommandBuffer cmd, VkPipelineBindPoint pipelineBindPoint, VkPipelineLayout layout, uint32_t set)
{
    TrackedCommandBuffer *cb = NULL;
    VkCommandBuffer dst = cmd;
    DeviceData *dev = resolve_cmd_state(cmd, &cb, &dst);
    if (cb && cb->level == VK_COMMAND_BUFFER_LEVEL_PRIMARY) {
        uint32_t bpi = bind_point_index(pipelineBindPoint);
        if (bpi < 2U) {
            uint32_t slot = cb->reset.emb_sampler_count[bpi];
            for (uint32_t i = 0; i < cb->reset.emb_sampler_count[bpi]; ++i) {
                if (cb->emb_samplers[bpi][i].set == set) {
                    slot = i;
                    break;
                }
            }
            if (slot >= MAX_TRACKED_DB_OFFS) {
                memmove(&cb->emb_samplers[bpi][0], &cb->emb_samplers[bpi][1],
                        (MAX_TRACKED_DB_OFFS - 1U) * sizeof(cb->emb_samplers[bpi][0]));
                slot = MAX_TRACKED_DB_OFFS - 1U;
            } else if (slot == cb->reset.emb_sampler_count[bpi]) {
                cb->reset.emb_sampler_count[bpi]++;
            }
            cb->emb_samplers[bpi][slot].layout = layout;
            cb->emb_samplers[bpi][slot].set = set;
        } else if (!cb->reset.split_active) {
            cb->reset.has_unreplayable_state = true;
        }
    }
    if (dev && dev->vt.CmdBindDescriptorBufferEmbeddedSamplersEXT) {
        dev->vt.CmdBindDescriptorBufferEmbeddedSamplersEXT(dst, pipelineBindPoint, layout, set);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdBindResourceHeapEXT(
    VkCommandBuffer cmd, const VkBindHeapInfoEXT *pBindInfo)
{
    TrackedCommandBuffer *cb = NULL;
    VkCommandBuffer dst = cmd;
    DeviceData *dev = resolve_cmd_state(cmd, &cb, &dst);
    if (cb && cb->level == VK_COMMAND_BUFFER_LEVEL_PRIMARY && pBindInfo) {
        cb->reset.has_resource_heap = true;
        cb->resource_heap = *pBindInfo;
        cb->resource_heap.pNext = NULL;
    }
    if (dev && dev->vt.CmdBindResourceHeapEXT) {
        dev->vt.CmdBindResourceHeapEXT(dst, pBindInfo);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdBindSamplerHeapEXT(
    VkCommandBuffer cmd, const VkBindHeapInfoEXT *pBindInfo)
{
    TrackedCommandBuffer *cb = NULL;
    VkCommandBuffer dst = cmd;
    DeviceData *dev = resolve_cmd_state(cmd, &cb, &dst);
    if (cb && cb->level == VK_COMMAND_BUFFER_LEVEL_PRIMARY && pBindInfo) {
        cb->reset.has_sampler_heap = true;
        cb->sampler_heap = *pBindInfo;
        cb->sampler_heap.pNext = NULL;
    }
    if (dev && dev->vt.CmdBindSamplerHeapEXT) {
        dev->vt.CmdBindSamplerHeapEXT(dst, pBindInfo);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdBindVertexBuffers(
    VkCommandBuffer cmd, uint32_t firstBinding, uint32_t bindingCount,
    const VkBuffer *pBuffers, const VkDeviceSize *pOffsets)
{
    TrackedCommandBuffer *cb = NULL;
    VkCommandBuffer dst = cmd;
    DeviceData *dev = resolve_cmd_state(cmd, &cb, &dst);
    if (cb && cb->level == VK_COMMAND_BUFFER_LEVEL_PRIMARY && pBuffers && pOffsets) {
        for (uint32_t i = 0; i < bindingCount; ++i) {
            uint32_t idx = firstBinding + i;
            if (idx < MAX_TRACKED_VBS) {
                cb->reset.vb_bound_mask |= (1U << idx);
                cb->vb_buffers[idx] = pBuffers[i];
                cb->vb_offsets[idx] = pOffsets[i];
                cb->vb_has_sizes[idx] = false;
                cb->vb_has_strides[idx] = false;
            }
        }
    }
    if (dev && dev->vt.CmdBindVertexBuffers) {
        dev->vt.CmdBindVertexBuffers(dst, firstBinding, bindingCount, pBuffers, pOffsets);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdBindVertexBuffers2(
    VkCommandBuffer cmd, uint32_t firstBinding, uint32_t bindingCount,
    const VkBuffer *pBuffers, const VkDeviceSize *pOffsets,
    const VkDeviceSize *pSizes, const VkDeviceSize *pStrides)
{
    TrackedCommandBuffer *cb = NULL;
    VkCommandBuffer dst = cmd;
    DeviceData *dev = resolve_cmd_state(cmd, &cb, &dst);
    if (cb && cb->level == VK_COMMAND_BUFFER_LEVEL_PRIMARY && pBuffers && pOffsets) {
        for (uint32_t i = 0; i < bindingCount; ++i) {
            uint32_t idx = firstBinding + i;
            if (idx < MAX_TRACKED_VBS) {
                cb->reset.vb_bound_mask |= (1U << idx);
                cb->vb_buffers[idx] = pBuffers[i];
                cb->vb_offsets[idx] = pOffsets[i];
                cb->vb_has_sizes[idx] = (pSizes != NULL);
                cb->vb_sizes[idx] = pSizes ? pSizes[i] : 0U;
                cb->vb_has_strides[idx] = (pStrides != NULL);
                cb->vb_strides[idx] = pStrides ? pStrides[i] : 0U;
            }
        }
    }
    if (dev && dev->vt.CmdBindVertexBuffers2) {
        dev->vt.CmdBindVertexBuffers2(dst, firstBinding, bindingCount, pBuffers, pOffsets, pSizes, pStrides);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdBindIndexBuffer(
    VkCommandBuffer cmd, VkBuffer buffer, VkDeviceSize offset, VkIndexType indexType)
{
    TrackedCommandBuffer *cb = NULL;
    VkCommandBuffer dst = cmd;
    DeviceData *dev = resolve_cmd_state(cmd, &cb, &dst);
    if (cb && cb->level == VK_COMMAND_BUFFER_LEVEL_PRIMARY) {
        cb->reset.has_index_buffer = true;
        cb->ib_buffer = buffer;
        cb->ib_offset = offset;
        cb->ib_size = 0U;
        cb->ib_type = indexType;
        cb->ib_has_size = false;
    }
    if (dev && dev->vt.CmdBindIndexBuffer) {
        dev->vt.CmdBindIndexBuffer(dst, buffer, offset, indexType);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdBindIndexBuffer2(
    VkCommandBuffer cmd, VkBuffer buffer, VkDeviceSize offset, VkDeviceSize size, VkIndexType indexType)
{
    TrackedCommandBuffer *cb = NULL;
    VkCommandBuffer dst = cmd;
    DeviceData *dev = resolve_cmd_state(cmd, &cb, &dst);
    if (cb && cb->level == VK_COMMAND_BUFFER_LEVEL_PRIMARY) {
        cb->reset.has_index_buffer = true;
        cb->ib_buffer = buffer;
        cb->ib_offset = offset;
        cb->ib_size = size;
        cb->ib_type = indexType;
        cb->ib_has_size = true;
    }
    if (dev && dev->vt.CmdBindIndexBuffer2) {
        dev->vt.CmdBindIndexBuffer2(dst, buffer, offset, size, indexType);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdSetViewport(
    VkCommandBuffer cmd, uint32_t firstViewport, uint32_t viewportCount, const VkViewport *pViewports)
{
    TrackedCommandBuffer *cb = NULL;
    VkCommandBuffer dst = cmd;
    DeviceData *dev = resolve_cmd_state(cmd, &cb, &dst);
    if (cb && cb->level == VK_COMMAND_BUFFER_LEVEL_PRIMARY && pViewports) {
        cb->reset.has_viewports = true;
        cb->reset.viewports_with_count = false;
        for (uint32_t i = 0; i < viewportCount; ++i) {
            uint32_t idx = firstViewport + i;
            if (idx < MAX_TRACKED_VIEWPORTS) {
                cb->viewports[idx] = pViewports[i];
                if (idx + 1U > cb->reset.viewport_count) {
                    cb->reset.viewport_count = idx + 1U;
                }
            }
        }
    }
    if (dev && dev->vt.CmdSetViewport) {
        dev->vt.CmdSetViewport(dst, firstViewport, viewportCount, pViewports);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdSetViewportWithCount(
    VkCommandBuffer cmd, uint32_t viewportCount, const VkViewport *pViewports)
{
    TrackedCommandBuffer *cb = NULL;
    VkCommandBuffer dst = cmd;
    DeviceData *dev = resolve_cmd_state(cmd, &cb, &dst);
    if (cb && cb->level == VK_COMMAND_BUFFER_LEVEL_PRIMARY && pViewports) {
        uint32_t cnt = (viewportCount > MAX_TRACKED_VIEWPORTS) ? MAX_TRACKED_VIEWPORTS : viewportCount;
        cb->reset.has_viewports = (cnt > 0U);
        cb->reset.viewports_with_count = true;
        cb->reset.viewport_count = cnt;
        for (uint32_t i = 0; i < cnt; ++i) {
            cb->viewports[i] = pViewports[i];
        }
    }
    if (dev && dev->vt.CmdSetViewportWithCount) {
        dev->vt.CmdSetViewportWithCount(dst, viewportCount, pViewports);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdSetScissor(
    VkCommandBuffer cmd, uint32_t firstScissor, uint32_t scissorCount, const VkRect2D *pScissors)
{
    TrackedCommandBuffer *cb = NULL;
    VkCommandBuffer dst = cmd;
    DeviceData *dev = resolve_cmd_state(cmd, &cb, &dst);
    if (cb && cb->level == VK_COMMAND_BUFFER_LEVEL_PRIMARY && pScissors) {
        cb->reset.has_scissors = true;
        cb->reset.scissors_with_count = false;
        for (uint32_t i = 0; i < scissorCount; ++i) {
            uint32_t idx = firstScissor + i;
            if (idx < MAX_TRACKED_VIEWPORTS) {
                cb->scissors[idx] = pScissors[i];
                if (idx + 1U > cb->reset.scissor_count) {
                    cb->reset.scissor_count = idx + 1U;
                }
            }
        }
    }
    if (dev && dev->vt.CmdSetScissor) {
        dev->vt.CmdSetScissor(dst, firstScissor, scissorCount, pScissors);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdSetScissorWithCount(
    VkCommandBuffer cmd, uint32_t scissorCount, const VkRect2D *pScissors)
{
    TrackedCommandBuffer *cb = NULL;
    VkCommandBuffer dst = cmd;
    DeviceData *dev = resolve_cmd_state(cmd, &cb, &dst);
    if (cb && cb->level == VK_COMMAND_BUFFER_LEVEL_PRIMARY && pScissors) {
        uint32_t cnt = (scissorCount > MAX_TRACKED_VIEWPORTS) ? MAX_TRACKED_VIEWPORTS : scissorCount;
        cb->reset.has_scissors = (cnt > 0U);
        cb->reset.scissors_with_count = true;
        cb->reset.scissor_count = cnt;
        for (uint32_t i = 0; i < cnt; ++i) {
            cb->scissors[i] = pScissors[i];
        }
    }
    if (dev && dev->vt.CmdSetScissorWithCount) {
        dev->vt.CmdSetScissorWithCount(dst, scissorCount, pScissors);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdSetBlendConstants(
    VkCommandBuffer cmd, const float blendConstants[4])
{
    TrackedCommandBuffer *cb = NULL;
    VkCommandBuffer dst = cmd;
    DeviceData *dev = resolve_cmd_state(cmd, &cb, &dst);
    if (cb && cb->level == VK_COMMAND_BUFFER_LEVEL_PRIMARY && blendConstants) {
        cb->reset.has_blend_constants = true;
        memcpy(cb->blend_constants, blendConstants, sizeof(cb->blend_constants));
    }
    if (dev && dev->vt.CmdSetBlendConstants) {
        dev->vt.CmdSetBlendConstants(dst, blendConstants);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdSetDepthBias(
    VkCommandBuffer cmd, float depthBiasConstantFactor, float depthBiasClamp, float depthBiasSlopeFactor)
{
    TrackedCommandBuffer *cb = NULL;
    VkCommandBuffer dst = cmd;
    DeviceData *dev = resolve_cmd_state(cmd, &cb, &dst);
    if (cb && cb->level == VK_COMMAND_BUFFER_LEVEL_PRIMARY) {
        cb->reset.has_depth_bias = true;
        cb->depth_bias_const = depthBiasConstantFactor;
        cb->depth_bias_clamp = depthBiasClamp;
        cb->depth_bias_slope = depthBiasSlopeFactor;
    }
    if (dev && dev->vt.CmdSetDepthBias) {
        dev->vt.CmdSetDepthBias(dst, depthBiasConstantFactor, depthBiasClamp, depthBiasSlopeFactor);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdSetDepthBias2EXT(
    VkCommandBuffer cmd, const VkDepthBiasInfoEXT *pDepthBiasInfo)
{
    TrackedCommandBuffer *cb = NULL;
    VkCommandBuffer dst = cmd;
    DeviceData *dev = resolve_cmd_state(cmd, &cb, &dst);
    if (cb && cb->level == VK_COMMAND_BUFFER_LEVEL_PRIMARY && pDepthBiasInfo) {
        cb->reset.has_depth_bias = true;
        cb->depth_bias_const = pDepthBiasInfo->depthBiasConstantFactor;
        cb->depth_bias_clamp = pDepthBiasInfo->depthBiasClamp;
        cb->depth_bias_slope = pDepthBiasInfo->depthBiasSlopeFactor;
    }
    if (dev && dev->vt.CmdSetDepthBias2EXT) {
        dev->vt.CmdSetDepthBias2EXT(dst, pDepthBiasInfo);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdSetDepthBiasEnable(
    VkCommandBuffer cmd, VkBool32 depthBiasEnable)
{
    TrackedCommandBuffer *cb = NULL;
    VkCommandBuffer dst = cmd;
    DeviceData *dev = resolve_cmd_state(cmd, &cb, &dst);
    if (cb && cb->level == VK_COMMAND_BUFFER_LEVEL_PRIMARY) {
        cb->reset.has_depth_bias_enable = true;
        cb->depth_bias_enable = depthBiasEnable;
    }
    if (dev && dev->vt.CmdSetDepthBiasEnable) {
        dev->vt.CmdSetDepthBiasEnable(dst, depthBiasEnable);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdSetDepthBounds(
    VkCommandBuffer cmd, float minDepthBounds, float maxDepthBounds)
{
    TrackedCommandBuffer *cb = NULL;
    VkCommandBuffer dst = cmd;
    DeviceData *dev = resolve_cmd_state(cmd, &cb, &dst);
    if (cb && cb->level == VK_COMMAND_BUFFER_LEVEL_PRIMARY) {
        cb->reset.has_depth_bounds = true;
        cb->min_depth_bounds = minDepthBounds;
        cb->max_depth_bounds = maxDepthBounds;
    }
    if (dev && dev->vt.CmdSetDepthBounds) {
        dev->vt.CmdSetDepthBounds(dst, minDepthBounds, maxDepthBounds);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdSetDepthTestEnable(
    VkCommandBuffer cmd, VkBool32 depthTestEnable)
{
    TrackedCommandBuffer *cb = NULL;
    VkCommandBuffer dst = cmd;
    DeviceData *dev = resolve_cmd_state(cmd, &cb, &dst);
    if (cb && cb->level == VK_COMMAND_BUFFER_LEVEL_PRIMARY) {
        cb->reset.has_depth_test_enable = true;
        cb->depth_test_enable = depthTestEnable;
    }
    if (dev && dev->vt.CmdSetDepthTestEnable) {
        dev->vt.CmdSetDepthTestEnable(dst, depthTestEnable);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdSetDepthWriteEnable(
    VkCommandBuffer cmd, VkBool32 depthWriteEnable)
{
    TrackedCommandBuffer *cb = NULL;
    VkCommandBuffer dst = cmd;
    DeviceData *dev = resolve_cmd_state(cmd, &cb, &dst);
    if (cb && cb->level == VK_COMMAND_BUFFER_LEVEL_PRIMARY) {
        cb->reset.has_depth_write_enable = true;
        cb->depth_write_enable = depthWriteEnable;
    }
    if (dev && dev->vt.CmdSetDepthWriteEnable) {
        dev->vt.CmdSetDepthWriteEnable(dst, depthWriteEnable);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdSetDepthCompareOp(
    VkCommandBuffer cmd, VkCompareOp depthCompareOp)
{
    TrackedCommandBuffer *cb = NULL;
    VkCommandBuffer dst = cmd;
    DeviceData *dev = resolve_cmd_state(cmd, &cb, &dst);
    if (cb && cb->level == VK_COMMAND_BUFFER_LEVEL_PRIMARY) {
        cb->reset.has_depth_compare_op = true;
        cb->depth_compare_op = depthCompareOp;
    }
    if (dev && dev->vt.CmdSetDepthCompareOp) {
        dev->vt.CmdSetDepthCompareOp(dst, depthCompareOp);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdSetDepthBoundsTestEnable(
    VkCommandBuffer cmd, VkBool32 depthBoundsTestEnable)
{
    TrackedCommandBuffer *cb = NULL;
    VkCommandBuffer dst = cmd;
    DeviceData *dev = resolve_cmd_state(cmd, &cb, &dst);
    if (cb && cb->level == VK_COMMAND_BUFFER_LEVEL_PRIMARY) {
        cb->reset.has_depth_bounds_test_enable = true;
        cb->depth_bounds_test_enable = depthBoundsTestEnable;
    }
    if (dev && dev->vt.CmdSetDepthBoundsTestEnable) {
        dev->vt.CmdSetDepthBoundsTestEnable(dst, depthBoundsTestEnable);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdSetStencilTestEnable(
    VkCommandBuffer cmd, VkBool32 stencilTestEnable)
{
    TrackedCommandBuffer *cb = NULL;
    VkCommandBuffer dst = cmd;
    DeviceData *dev = resolve_cmd_state(cmd, &cb, &dst);
    if (cb && cb->level == VK_COMMAND_BUFFER_LEVEL_PRIMARY) {
        cb->reset.has_stencil_test_enable = true;
        cb->stencil_test_enable = stencilTestEnable;
    }
    if (dev && dev->vt.CmdSetStencilTestEnable) {
        dev->vt.CmdSetStencilTestEnable(dst, stencilTestEnable);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdSetStencilOp(
    VkCommandBuffer cmd, VkStencilFaceFlags faceMask,
    VkStencilOp failOp, VkStencilOp passOp, VkStencilOp depthFailOp, VkCompareOp compareOp)
{
    TrackedCommandBuffer *cb = NULL;
    VkCommandBuffer dst = cmd;
    DeviceData *dev = resolve_cmd_state(cmd, &cb, &dst);
    if (cb && cb->level == VK_COMMAND_BUFFER_LEVEL_PRIMARY) {
        if ((faceMask & VK_STENCIL_FACE_FRONT_BIT) != 0U) {
            cb->reset.has_stencil_op[0] = true;
            cb->stencil_fail_op[0] = failOp;
            cb->stencil_pass_op[0] = passOp;
            cb->stencil_depth_fail_op[0] = depthFailOp;
            cb->stencil_compare_op[0] = compareOp;
        }
        if ((faceMask & VK_STENCIL_FACE_BACK_BIT) != 0U) {
            cb->reset.has_stencil_op[1] = true;
            cb->stencil_fail_op[1] = failOp;
            cb->stencil_pass_op[1] = passOp;
            cb->stencil_depth_fail_op[1] = depthFailOp;
            cb->stencil_compare_op[1] = compareOp;
        }
    }
    if (dev && dev->vt.CmdSetStencilOp) {
        dev->vt.CmdSetStencilOp(dst, faceMask, failOp, passOp, depthFailOp, compareOp);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdSetStencilCompareMask(
    VkCommandBuffer cmd, VkStencilFaceFlags faceMask, uint32_t compareMask)
{
    TrackedCommandBuffer *cb = NULL;
    VkCommandBuffer dst = cmd;
    DeviceData *dev = resolve_cmd_state(cmd, &cb, &dst);
    if (cb && cb->level == VK_COMMAND_BUFFER_LEVEL_PRIMARY) {
        if ((faceMask & VK_STENCIL_FACE_FRONT_BIT) != 0U) {
            cb->reset.has_stencil_compare_mask[0] = true;
            cb->stencil_compare_mask[0] = compareMask;
        }
        if ((faceMask & VK_STENCIL_FACE_BACK_BIT) != 0U) {
            cb->reset.has_stencil_compare_mask[1] = true;
            cb->stencil_compare_mask[1] = compareMask;
        }
    }
    if (dev && dev->vt.CmdSetStencilCompareMask) {
        dev->vt.CmdSetStencilCompareMask(dst, faceMask, compareMask);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdSetStencilReference(
    VkCommandBuffer cmd, VkStencilFaceFlags faceMask, uint32_t reference)
{
    TrackedCommandBuffer *cb = NULL;
    VkCommandBuffer dst = cmd;
    DeviceData *dev = resolve_cmd_state(cmd, &cb, &dst);
    if (cb && cb->level == VK_COMMAND_BUFFER_LEVEL_PRIMARY) {
        if ((faceMask & VK_STENCIL_FACE_FRONT_BIT) != 0U) {
            cb->reset.has_stencil_ref[0] = true;
            cb->stencil_ref[0] = reference;
        }
        if ((faceMask & VK_STENCIL_FACE_BACK_BIT) != 0U) {
            cb->reset.has_stencil_ref[1] = true;
            cb->stencil_ref[1] = reference;
        }
    }
    if (dev && dev->vt.CmdSetStencilReference) {
        dev->vt.CmdSetStencilReference(dst, faceMask, reference);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdSetStencilWriteMask(
    VkCommandBuffer cmd, VkStencilFaceFlags faceMask, uint32_t writeMask)
{
    TrackedCommandBuffer *cb = NULL;
    VkCommandBuffer dst = cmd;
    DeviceData *dev = resolve_cmd_state(cmd, &cb, &dst);
    if (cb && cb->level == VK_COMMAND_BUFFER_LEVEL_PRIMARY) {
        if ((faceMask & VK_STENCIL_FACE_FRONT_BIT) != 0U) {
            cb->reset.has_stencil_write_mask[0] = true;
            cb->stencil_write_mask[0] = writeMask;
        }
        if ((faceMask & VK_STENCIL_FACE_BACK_BIT) != 0U) {
            cb->reset.has_stencil_write_mask[1] = true;
            cb->stencil_write_mask[1] = writeMask;
        }
    }
    if (dev && dev->vt.CmdSetStencilWriteMask) {
        dev->vt.CmdSetStencilWriteMask(dst, faceMask, writeMask);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdSetCullMode(
    VkCommandBuffer cmd, VkCullModeFlags cullMode)
{
    TrackedCommandBuffer *cb = NULL;
    VkCommandBuffer dst = cmd;
    DeviceData *dev = resolve_cmd_state(cmd, &cb, &dst);
    if (cb && cb->level == VK_COMMAND_BUFFER_LEVEL_PRIMARY) {
        cb->reset.has_cull_mode = true;
        cb->cull_mode = cullMode;
    }
    if (dev && dev->vt.CmdSetCullMode) {
        dev->vt.CmdSetCullMode(dst, cullMode);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdSetFrontFace(
    VkCommandBuffer cmd, VkFrontFace frontFace)
{
    TrackedCommandBuffer *cb = NULL;
    VkCommandBuffer dst = cmd;
    DeviceData *dev = resolve_cmd_state(cmd, &cb, &dst);
    if (cb && cb->level == VK_COMMAND_BUFFER_LEVEL_PRIMARY) {
        cb->reset.has_front_face = true;
        cb->front_face = frontFace;
    }
    if (dev && dev->vt.CmdSetFrontFace) {
        dev->vt.CmdSetFrontFace(dst, frontFace);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdSetPrimitiveTopology(
    VkCommandBuffer cmd, VkPrimitiveTopology primitiveTopology)
{
    TrackedCommandBuffer *cb = NULL;
    VkCommandBuffer dst = cmd;
    DeviceData *dev = resolve_cmd_state(cmd, &cb, &dst);
    if (cb && cb->level == VK_COMMAND_BUFFER_LEVEL_PRIMARY) {
        cb->reset.has_prim_topology = true;
        cb->prim_topology = primitiveTopology;
    }
    if (dev && dev->vt.CmdSetPrimitiveTopology) {
        dev->vt.CmdSetPrimitiveTopology(dst, primitiveTopology);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdSetPrimitiveRestartEnable(
    VkCommandBuffer cmd, VkBool32 primitiveRestartEnable)
{
    TrackedCommandBuffer *cb = NULL;
    VkCommandBuffer dst = cmd;
    DeviceData *dev = resolve_cmd_state(cmd, &cb, &dst);
    if (cb && cb->level == VK_COMMAND_BUFFER_LEVEL_PRIMARY) {
        cb->reset.has_prim_restart_enable = true;
        cb->prim_restart_enable = primitiveRestartEnable;
    }
    if (dev && dev->vt.CmdSetPrimitiveRestartEnable) {
        dev->vt.CmdSetPrimitiveRestartEnable(dst, primitiveRestartEnable);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdSetRasterizerDiscardEnable(
    VkCommandBuffer cmd, VkBool32 rasterizerDiscardEnable)
{
    TrackedCommandBuffer *cb = NULL;
    VkCommandBuffer dst = cmd;
    DeviceData *dev = resolve_cmd_state(cmd, &cb, &dst);
    if (cb && cb->level == VK_COMMAND_BUFFER_LEVEL_PRIMARY) {
        cb->reset.has_rasterizer_discard_enable = true;
        cb->rasterizer_discard_enable = rasterizerDiscardEnable;
    }
    if (dev && dev->vt.CmdSetRasterizerDiscardEnable) {
        dev->vt.CmdSetRasterizerDiscardEnable(dst, rasterizerDiscardEnable);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdSetPatchControlPointsEXT(
    VkCommandBuffer cmd, uint32_t patchControlPoints)
{
    TrackedCommandBuffer *cb = NULL;
    VkCommandBuffer dst = cmd;
    DeviceData *dev = resolve_cmd_state(cmd, &cb, &dst);
    if (cb && cb->level == VK_COMMAND_BUFFER_LEVEL_PRIMARY) {
        cb->reset.has_patch_ctrl_pts = true;
        cb->patch_ctrl_pts = patchControlPoints;
    }
    if (dev && dev->vt.CmdSetPatchControlPointsEXT) {
        dev->vt.CmdSetPatchControlPointsEXT(dst, patchControlPoints);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdSetLogicOpEXT(
    VkCommandBuffer cmd, VkLogicOp logicOp)
{
    TrackedCommandBuffer *cb = NULL;
    VkCommandBuffer dst = cmd;
    DeviceData *dev = resolve_cmd_state(cmd, &cb, &dst);
    if (cb && cb->level == VK_COMMAND_BUFFER_LEVEL_PRIMARY) {
        cb->reset.has_logic_op = true;
        cb->logic_op = logicOp;
    }
    if (dev && dev->vt.CmdSetLogicOpEXT) {
        dev->vt.CmdSetLogicOpEXT(dst, logicOp);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdSetColorWriteEnableEXT(
    VkCommandBuffer cmd, uint32_t attachmentCount, const VkBool32 *pColorWriteEnables)
{
    TrackedCommandBuffer *cb = NULL;
    VkCommandBuffer dst = cmd;
    DeviceData *dev = resolve_cmd_state(cmd, &cb, &dst);
    if (cb && cb->level == VK_COMMAND_BUFFER_LEVEL_PRIMARY && pColorWriteEnables) {
        uint32_t cnt = (attachmentCount > MAX_TRACKED_COLOR_ATTACHMENTS)
                           ? MAX_TRACKED_COLOR_ATTACHMENTS
                           : attachmentCount;
        cb->reset.has_color_write_enable = (cnt > 0U);
        cb->reset.color_write_enable_count = cnt;
        for (uint32_t i = 0; i < cnt; ++i) {
            cb->color_write_enables[i] = pColorWriteEnables[i];
        }
    }
    if (dev && dev->vt.CmdSetColorWriteEnableEXT) {
        dev->vt.CmdSetColorWriteEnableEXT(dst, attachmentCount, pColorWriteEnables);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdSetVertexInputEXT(
    VkCommandBuffer cmd,
    uint32_t vertexBindingDescriptionCount,
    const VkVertexInputBindingDescription2EXT *pVertexBindingDescriptions,
    uint32_t vertexAttributeDescriptionCount,
    const VkVertexInputAttributeDescription2EXT *pVertexAttributeDescriptions)
{
    TrackedCommandBuffer *cb = NULL;
    VkCommandBuffer dst = cmd;
    DeviceData *dev = resolve_cmd_state(cmd, &cb, &dst);
    if (cb && cb->level == VK_COMMAND_BUFFER_LEVEL_PRIMARY) {
        cb->reset.has_vertex_input = true;
        uint32_t bcnt = (vertexBindingDescriptionCount > MAX_TRACKED_VBS)
                            ? MAX_TRACKED_VBS
                            : vertexBindingDescriptionCount;
        cb->reset.vi_binding_count = pVertexBindingDescriptions ? bcnt : 0U;
        for (uint32_t i = 0; i < cb->reset.vi_binding_count; ++i) {
            cb->vi_bindings[i] = pVertexBindingDescriptions[i];
            cb->vi_bindings[i].pNext = NULL;
        }
        uint32_t acnt = (vertexAttributeDescriptionCount > MAX_TRACKED_VERTEX_ATTRIBS)
                            ? MAX_TRACKED_VERTEX_ATTRIBS
                            : vertexAttributeDescriptionCount;
        cb->reset.vi_attrib_count = pVertexAttributeDescriptions ? acnt : 0U;
        for (uint32_t i = 0; i < cb->reset.vi_attrib_count; ++i) {
            cb->vi_attribs[i] = pVertexAttributeDescriptions[i];
            cb->vi_attribs[i].pNext = NULL;
        }
    }
    if (dev && dev->vt.CmdSetVertexInputEXT) {
        dev->vt.CmdSetVertexInputEXT(
            dst, vertexBindingDescriptionCount, pVertexBindingDescriptions,
            vertexAttributeDescriptionCount, pVertexAttributeDescriptions);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdSetSampleLocationsEXT(
    VkCommandBuffer cmd, const VkSampleLocationsInfoEXT *pSampleLocationsInfo)
{
    TrackedCommandBuffer *cb = NULL;
    VkCommandBuffer dst = cmd;
    DeviceData *dev = resolve_cmd_state(cmd, &cb, &dst);
    if (cb && cb->level == VK_COMMAND_BUFFER_LEVEL_PRIMARY && pSampleLocationsInfo) {
        cb->reset.has_sample_locations = true;
        cb->sample_locations_info = *pSampleLocationsInfo;
        cb->sample_locations_info.pNext = NULL;
        uint32_t cnt = (pSampleLocationsInfo->sampleLocationsCount > MAX_TRACKED_SAMPLE_LOCS)
                           ? MAX_TRACKED_SAMPLE_LOCS
                           : pSampleLocationsInfo->sampleLocationsCount;
        if (pSampleLocationsInfo->pSampleLocations && cnt > 0U) {
            memcpy(cb->sample_locations_pts, pSampleLocationsInfo->pSampleLocations,
                   (size_t)cnt * sizeof(VkSampleLocationEXT));
            cb->sample_locations_info.sampleLocationsCount = cnt;
            cb->sample_locations_info.pSampleLocations = cb->sample_locations_pts;
        } else {
            cb->sample_locations_info.sampleLocationsCount = 0U;
            cb->sample_locations_info.pSampleLocations = NULL;
        }
    }
    if (dev && dev->vt.CmdSetSampleLocationsEXT) {
        dev->vt.CmdSetSampleLocationsEXT(dst, pSampleLocationsInfo);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdSetRasterizationSamplesEXT(
    VkCommandBuffer cmd, VkSampleCountFlagBits rasterizationSamples)
{
    TrackedCommandBuffer *cb = NULL;
    VkCommandBuffer dst = cmd;
    DeviceData *dev = resolve_cmd_state(cmd, &cb, &dst);
    if (cb && cb->level == VK_COMMAND_BUFFER_LEVEL_PRIMARY) {
        cb->reset.has_rasterization_samples = true;
        cb->rasterization_samples = rasterizationSamples;
    }
    if (dev && dev->vt.CmdSetRasterizationSamplesEXT) {
        dev->vt.CmdSetRasterizationSamplesEXT(dst, rasterizationSamples);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdSetPolygonModeEXT(
    VkCommandBuffer cmd, VkPolygonMode polygonMode)
{
    TrackedCommandBuffer *cb = NULL;
    VkCommandBuffer dst = cmd;
    DeviceData *dev = resolve_cmd_state(cmd, &cb, &dst);
    if (cb && cb->level == VK_COMMAND_BUFFER_LEVEL_PRIMARY) {
        cb->reset.has_polygon_mode = true;
        cb->polygon_mode = polygonMode;
    }
    if (dev && dev->vt.CmdSetPolygonModeEXT) {
        dev->vt.CmdSetPolygonModeEXT(dst, polygonMode);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdSetAlphaToCoverageEnableEXT(
    VkCommandBuffer cmd, VkBool32 alphaToCoverageEnable)
{
    TrackedCommandBuffer *cb = NULL;
    VkCommandBuffer dst = cmd;
    DeviceData *dev = resolve_cmd_state(cmd, &cb, &dst);
    if (cb && cb->level == VK_COMMAND_BUFFER_LEVEL_PRIMARY) {
        cb->reset.has_alpha_to_coverage_enable = true;
        cb->alpha_to_coverage_enable = alphaToCoverageEnable;
    }
    if (dev && dev->vt.CmdSetAlphaToCoverageEnableEXT) {
        dev->vt.CmdSetAlphaToCoverageEnableEXT(dst, alphaToCoverageEnable);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdSetColorBlendEnableEXT(
    VkCommandBuffer cmd, uint32_t firstAttachment, uint32_t attachmentCount,
    const VkBool32 *pColorBlendEnables)
{
    TrackedCommandBuffer *cb = NULL;
    VkCommandBuffer dst = cmd;
    DeviceData *dev = resolve_cmd_state(cmd, &cb, &dst);
    if (cb && cb->level == VK_COMMAND_BUFFER_LEVEL_PRIMARY && pColorBlendEnables) {
        for (uint32_t i = 0; i < attachmentCount; ++i) {
            uint32_t idx = firstAttachment + i;
            if (idx < MAX_TRACKED_COLOR_ATTACHMENTS) {
                cb->reset.color_blend_enable_mask |= (1U << idx);
                cb->color_blend_enables[idx] = pColorBlendEnables[i];
            }
        }
    }
    if (dev && dev->vt.CmdSetColorBlendEnableEXT) {
        dev->vt.CmdSetColorBlendEnableEXT(dst, firstAttachment, attachmentCount, pColorBlendEnables);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdSetColorBlendEquationEXT(
    VkCommandBuffer cmd, uint32_t firstAttachment, uint32_t attachmentCount,
    const VkColorBlendEquationEXT *pColorBlendEquations)
{
    TrackedCommandBuffer *cb = NULL;
    VkCommandBuffer dst = cmd;
    DeviceData *dev = resolve_cmd_state(cmd, &cb, &dst);
    if (cb && cb->level == VK_COMMAND_BUFFER_LEVEL_PRIMARY && pColorBlendEquations) {
        for (uint32_t i = 0; i < attachmentCount; ++i) {
            uint32_t idx = firstAttachment + i;
            if (idx < MAX_TRACKED_COLOR_ATTACHMENTS) {
                cb->reset.color_blend_eq_mask |= (1U << idx);
                cb->color_blend_eqs[idx] = pColorBlendEquations[i];
            }
        }
    }
    if (dev && dev->vt.CmdSetColorBlendEquationEXT) {
        dev->vt.CmdSetColorBlendEquationEXT(dst, firstAttachment, attachmentCount, pColorBlendEquations);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdSetColorWriteMaskEXT(
    VkCommandBuffer cmd, uint32_t firstAttachment, uint32_t attachmentCount,
    const VkColorComponentFlags *pColorWriteMasks)
{
    TrackedCommandBuffer *cb = NULL;
    VkCommandBuffer dst = cmd;
    DeviceData *dev = resolve_cmd_state(cmd, &cb, &dst);
    if (cb && cb->level == VK_COMMAND_BUFFER_LEVEL_PRIMARY && pColorWriteMasks) {
        for (uint32_t i = 0; i < attachmentCount; ++i) {
            uint32_t idx = firstAttachment + i;
            if (idx < MAX_TRACKED_COLOR_ATTACHMENTS) {
                cb->reset.color_write_mask_mask |= (1U << idx);
                cb->color_write_masks[idx] = pColorWriteMasks[i];
            }
        }
    }
    if (dev && dev->vt.CmdSetColorWriteMaskEXT) {
        dev->vt.CmdSetColorWriteMaskEXT(dst, firstAttachment, attachmentCount, pColorWriteMasks);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdSetFragmentShadingRateKHR(
    VkCommandBuffer cmd, const VkExtent2D *pFragmentSize,
    const VkFragmentShadingRateCombinerOpKHR combinerOps[2])
{
    TrackedCommandBuffer *cb = NULL;
    VkCommandBuffer dst = cmd;
    DeviceData *dev = resolve_cmd_state(cmd, &cb, &dst);
    if (cb && cb->level == VK_COMMAND_BUFFER_LEVEL_PRIMARY && pFragmentSize && combinerOps) {
        cb->reset.has_fragment_shading_rate = true;
        cb->fragment_size = *pFragmentSize;
        cb->fragment_combiner_ops[0] = combinerOps[0];
        cb->fragment_combiner_ops[1] = combinerOps[1];
    }
    if (dev && dev->vt.CmdSetFragmentShadingRateKHR) {
        dev->vt.CmdSetFragmentShadingRateKHR(dst, pFragmentSize, combinerOps);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdBindTransformFeedbackBuffersEXT(
    VkCommandBuffer cmd, uint32_t firstBinding, uint32_t bindingCount,
    const VkBuffer *pBuffers, const VkDeviceSize *pOffsets, const VkDeviceSize *pSizes)
{
    TrackedCommandBuffer *cb = NULL;
    VkCommandBuffer dst = cmd;
    DeviceData *dev = resolve_cmd_state(cmd, &cb, &dst);
    if (cb && cb->level == VK_COMMAND_BUFFER_LEVEL_PRIMARY && pBuffers && pOffsets) {
        for (uint32_t i = 0; i < bindingCount; ++i) {
            uint32_t idx = firstBinding + i;
            if (idx < MAX_TRACKED_XFB_BUFS) {
                cb->reset.xfb_bound_mask |= (1U << idx);
                cb->xfb_buffers[idx] = pBuffers[i];
                cb->xfb_offsets[idx] = pOffsets[i];
                cb->xfb_has_sizes[idx] = (pSizes != NULL);
                cb->xfb_sizes[idx] = pSizes ? pSizes[i] : 0U;
            }
        }
    }
    if (dev && dev->vt.CmdBindTransformFeedbackBuffersEXT) {
        dev->vt.CmdBindTransformFeedbackBuffersEXT(
            dst, firstBinding, bindingCount, pBuffers, pOffsets, pSizes);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdBeginTransformFeedbackEXT(
    VkCommandBuffer cmd, uint32_t firstCounterBuffer, uint32_t counterBufferCount,
    const VkBuffer *pCounterBuffers, const VkDeviceSize *pCounterBufferOffsets)
{
    TrackedCommandBuffer *cb = NULL;
    VkCommandBuffer dst = cmd;
    DeviceData *dev = resolve_cmd_state(cmd, &cb, &dst);
    if (cb) {
        cb->reset.active_xfb_depth++;
        if (cb->reset.split_active) cb->reset.split_post_has_cmds = true;
        else if (cb->reset.has_sentinel) cb->reset.after_sentinel = true;
        cb->reset.has_prior_cmds = true;
    }
    if (dev && dev->vt.CmdBeginTransformFeedbackEXT) {
        dev->vt.CmdBeginTransformFeedbackEXT(
            dst, firstCounterBuffer, counterBufferCount, pCounterBuffers, pCounterBufferOffsets);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdEndTransformFeedbackEXT(
    VkCommandBuffer cmd, uint32_t firstCounterBuffer, uint32_t counterBufferCount,
    const VkBuffer *pCounterBuffers, const VkDeviceSize *pCounterBufferOffsets)
{
    TrackedCommandBuffer *cb = NULL;
    VkCommandBuffer dst = cmd;
    DeviceData *dev = resolve_cmd_state(cmd, &cb, &dst);
    if (cb) {
        if (cb->reset.active_xfb_depth > 0U) cb->reset.active_xfb_depth--;
        if (cb->reset.split_active) cb->reset.split_post_has_cmds = true;
        else if (cb->reset.has_sentinel) cb->reset.after_sentinel = true;
        cb->reset.has_prior_cmds = true;
    }
    if (dev && dev->vt.CmdEndTransformFeedbackEXT) {
        dev->vt.CmdEndTransformFeedbackEXT(
            dst, firstCounterBuffer, counterBufferCount, pCounterBuffers, pCounterBufferOffsets);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdDrawIndirectByteCountEXT(
    VkCommandBuffer cmd, uint32_t instanceCount, uint32_t firstInstance,
    VkBuffer counterBuffer, VkDeviceSize counterBufferOffset,
    uint32_t counterOffset, uint32_t vertexStride)
{
    VkCommandBuffer dst = cmd;
    DeviceData *dev = mark_cmd_recorded(cmd, &dst);
    if (dev && dev->vt.CmdDrawIndirectByteCountEXT) {
        dev->vt.CmdDrawIndirectByteCountEXT(
            dst, instanceCount, firstInstance, counterBuffer, counterBufferOffset,
            counterOffset, vertexStride);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdTraceRaysKHR(
    VkCommandBuffer cmd,
    const VkStridedDeviceAddressRegionKHR *pRaygenShaderBindingTable,
    const VkStridedDeviceAddressRegionKHR *pMissShaderBindingTable,
    const VkStridedDeviceAddressRegionKHR *pHitShaderBindingTable,
    const VkStridedDeviceAddressRegionKHR *pCallableShaderBindingTable,
    uint32_t width, uint32_t height, uint32_t depth)
{
    VkCommandBuffer dst = cmd;
    DeviceData *dev = mark_cmd_recorded(cmd, &dst);
    if (dev && dev->vt.CmdTraceRaysKHR) {
        dev->vt.CmdTraceRaysKHR(
            dst, pRaygenShaderBindingTable, pMissShaderBindingTable,
            pHitShaderBindingTable, pCallableShaderBindingTable, width, height, depth);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdTraceRaysIndirectKHR(
    VkCommandBuffer cmd,
    const VkStridedDeviceAddressRegionKHR *pRaygenShaderBindingTable,
    const VkStridedDeviceAddressRegionKHR *pMissShaderBindingTable,
    const VkStridedDeviceAddressRegionKHR *pHitShaderBindingTable,
    const VkStridedDeviceAddressRegionKHR *pCallableShaderBindingTable,
    VkDeviceAddress indirectDeviceAddress)
{
    VkCommandBuffer dst = cmd;
    DeviceData *dev = mark_cmd_recorded(cmd, &dst);
    if (dev && dev->vt.CmdTraceRaysIndirectKHR) {
        dev->vt.CmdTraceRaysIndirectKHR(
            dst, pRaygenShaderBindingTable, pMissShaderBindingTable,
            pHitShaderBindingTable, pCallableShaderBindingTable, indirectDeviceAddress);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdTraceRaysIndirect2KHR(
    VkCommandBuffer cmd, VkDeviceAddress indirectDeviceAddress)
{
    VkCommandBuffer dst = cmd;
    DeviceData *dev = mark_cmd_recorded(cmd, &dst);
    if (dev && dev->vt.CmdTraceRaysIndirect2KHR) {
        dev->vt.CmdTraceRaysIndirect2KHR(dst, indirectDeviceAddress);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdBuildAccelerationStructuresKHR(
    VkCommandBuffer cmd, uint32_t infoCount,
    const VkAccelerationStructureBuildGeometryInfoKHR *pInfos,
    const VkAccelerationStructureBuildRangeInfoKHR *const *ppBuildRangeInfos)
{
    VkCommandBuffer dst = cmd;
    DeviceData *dev = mark_cmd_recorded(cmd, &dst);
    if (dev && dev->vt.CmdBuildAccelerationStructuresKHR) {
        dev->vt.CmdBuildAccelerationStructuresKHR(dst, infoCount, pInfos, ppBuildRangeInfos);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdBuildAccelerationStructuresIndirectKHR(
    VkCommandBuffer cmd, uint32_t infoCount,
    const VkAccelerationStructureBuildGeometryInfoKHR *pInfos,
    const VkDeviceAddress *pIndirectDeviceAddresses,
    const uint32_t *pIndirectStrides,
    const uint32_t *const *ppMaxPrimitiveCounts)
{
    VkCommandBuffer dst = cmd;
    DeviceData *dev = mark_cmd_recorded(cmd, &dst);
    if (dev && dev->vt.CmdBuildAccelerationStructuresIndirectKHR) {
        dev->vt.CmdBuildAccelerationStructuresIndirectKHR(
            dst, infoCount, pInfos, pIndirectDeviceAddresses, pIndirectStrides, ppMaxPrimitiveCounts);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdCopyAccelerationStructureKHR(
    VkCommandBuffer cmd, const VkCopyAccelerationStructureInfoKHR *pInfo)
{
    VkCommandBuffer dst = cmd;
    DeviceData *dev = mark_cmd_recorded(cmd, &dst);
    if (dev && dev->vt.CmdCopyAccelerationStructureKHR) {
        dev->vt.CmdCopyAccelerationStructureKHR(dst, pInfo);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdCopyAccelerationStructureToMemoryKHR(
    VkCommandBuffer cmd, const VkCopyAccelerationStructureToMemoryInfoKHR *pInfo)
{
    VkCommandBuffer dst = cmd;
    DeviceData *dev = mark_cmd_recorded(cmd, &dst);
    if (dev && dev->vt.CmdCopyAccelerationStructureToMemoryKHR) {
        dev->vt.CmdCopyAccelerationStructureToMemoryKHR(dst, pInfo);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdCopyMemoryToAccelerationStructureKHR(
    VkCommandBuffer cmd, const VkCopyMemoryToAccelerationStructureInfoKHR *pInfo)
{
    VkCommandBuffer dst = cmd;
    DeviceData *dev = mark_cmd_recorded(cmd, &dst);
    if (dev && dev->vt.CmdCopyMemoryToAccelerationStructureKHR) {
        dev->vt.CmdCopyMemoryToAccelerationStructureKHR(dst, pInfo);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdWriteAccelerationStructuresPropertiesKHR(
    VkCommandBuffer cmd, uint32_t accelerationStructureCount,
    const VkAccelerationStructureKHR *pAccelerationStructures,
    VkQueryType queryType, VkQueryPool queryPool, uint32_t firstQuery)
{
    VkCommandBuffer dst = cmd;
    DeviceData *dev = mark_cmd_recorded(cmd, &dst);
    if (dev && dev->vt.CmdWriteAccelerationStructuresPropertiesKHR) {
        dev->vt.CmdWriteAccelerationStructuresPropertiesKHR(
            dst, accelerationStructureCount, pAccelerationStructures, queryType, queryPool, firstQuery);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdExecuteGeneratedCommandsEXT(
    VkCommandBuffer cmd, VkBool32 isPreprocessed,
    const VkGeneratedCommandsInfoEXT *pGeneratedCommandsInfo)
{
    VkCommandBuffer dst = cmd;
    DeviceData *dev = mark_cmd_recorded(cmd, &dst);
    if (dev && dev->vt.CmdExecuteGeneratedCommandsEXT) {
        dev->vt.CmdExecuteGeneratedCommandsEXT(dst, isPreprocessed, pGeneratedCommandsInfo);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdBeginDebugUtilsLabelEXT(
    VkCommandBuffer cmd, const VkDebugUtilsLabelEXT *pLabelInfo)
{
    TrackedCommandBuffer *cb = NULL;
    VkCommandBuffer dst = cmd;
    DeviceData *dev = resolve_cmd_state(cmd, &cb, &dst);
    if (cb && cb->level == VK_COMMAND_BUFFER_LEVEL_PRIMARY && pLabelInfo) {
        if (cb->reset.label_depth < MAX_TRACKED_LABELS) {
            TrackedDebugLabel *slot = &cb->label_stack[cb->reset.label_depth];
            memset(slot, 0, sizeof(*slot));
            if (pLabelInfo->pLabelName) {
                snprintf(slot->name, sizeof(slot->name), "%s", pLabelInfo->pLabelName);
            }
            memcpy(slot->color, pLabelInfo->color, sizeof(slot->color));
            cb->reset.label_depth++;
        }
    }
    if (dev && dev->vt.CmdBeginDebugUtilsLabelEXT) {
        dev->vt.CmdBeginDebugUtilsLabelEXT(dst, pLabelInfo);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdEndDebugUtilsLabelEXT(VkCommandBuffer cmd) {
    TrackedCommandBuffer *cb = NULL;
    VkCommandBuffer dst = cmd;
    DeviceData *dev = resolve_cmd_state(cmd, &cb, &dst);
    if (cb && cb->level == VK_COMMAND_BUFFER_LEVEL_PRIMARY && cb->reset.label_depth > 0U) {
        cb->reset.label_depth--;
    }
    if (dev && dev->vt.CmdEndDebugUtilsLabelEXT) {
        dev->vt.CmdEndDebugUtilsLabelEXT(dst);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdInsertDebugUtilsLabelEXT(
    VkCommandBuffer cmd, const VkDebugUtilsLabelEXT *pLabelInfo)
{
    TrackedCommandBuffer *cb = NULL;
    VkCommandBuffer dst = cmd;
    DeviceData *dev = resolve_cmd_state(cmd, &cb, &dst);
    if (dev && dev->vt.CmdInsertDebugUtilsLabelEXT) {
        dev->vt.CmdInsertDebugUtilsLabelEXT(dst, pLabelInfo);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdDraw(
    VkCommandBuffer cmd, uint32_t vc, uint32_t ic, uint32_t fv, uint32_t fi)
{
    VkCommandBuffer dst = cmd;
    DeviceData *dev = mark_cmd_recorded(cmd, &dst);
    if (dev && dev->vt.CmdDraw) {
        dev->vt.CmdDraw(dst, vc, ic, fv, fi);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdDrawIndexed(
    VkCommandBuffer cmd, uint32_t ic, uint32_t instc, uint32_t fi, int32_t vo, uint32_t finst)
{
    VkCommandBuffer dst = cmd;
    DeviceData *dev = mark_cmd_recorded(cmd, &dst);
    if (dev && dev->vt.CmdDrawIndexed) {
        dev->vt.CmdDrawIndexed(dst, ic, instc, fi, vo, finst);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdDrawIndirect(
    VkCommandBuffer cmd, VkBuffer buffer, VkDeviceSize offset, uint32_t drawCount, uint32_t stride)
{
    VkCommandBuffer dst = cmd;
    DeviceData *dev = mark_cmd_recorded(cmd, &dst);
    if (dev && dev->vt.CmdDrawIndirect) {
        dev->vt.CmdDrawIndirect(dst, buffer, offset, drawCount, stride);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdDrawIndexedIndirect(
    VkCommandBuffer cmd, VkBuffer buffer, VkDeviceSize offset, uint32_t drawCount, uint32_t stride)
{
    VkCommandBuffer dst = cmd;
    DeviceData *dev = mark_cmd_recorded(cmd, &dst);
    if (dev && dev->vt.CmdDrawIndexedIndirect) {
        dev->vt.CmdDrawIndexedIndirect(dst, buffer, offset, drawCount, stride);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdDrawIndirectCount(
    VkCommandBuffer cmd, VkBuffer buffer, VkDeviceSize offset, VkBuffer countBuffer,
    VkDeviceSize countBufferOffset, uint32_t maxDrawCount, uint32_t stride)
{
    VkCommandBuffer dst = cmd;
    DeviceData *dev = mark_cmd_recorded(cmd, &dst);
    if (dev && dev->vt.CmdDrawIndirectCount) {
        dev->vt.CmdDrawIndirectCount(dst, buffer, offset, countBuffer, countBufferOffset, maxDrawCount, stride);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdDrawIndexedIndirectCount(
    VkCommandBuffer cmd, VkBuffer buffer, VkDeviceSize offset, VkBuffer countBuffer,
    VkDeviceSize countBufferOffset, uint32_t maxDrawCount, uint32_t stride)
{
    VkCommandBuffer dst = cmd;
    DeviceData *dev = mark_cmd_recorded(cmd, &dst);
    if (dev && dev->vt.CmdDrawIndexedIndirectCount) {
        dev->vt.CmdDrawIndexedIndirectCount(dst, buffer, offset, countBuffer, countBufferOffset, maxDrawCount, stride);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdDrawMeshTasksEXT(
    VkCommandBuffer cmd, uint32_t gx, uint32_t gy, uint32_t gz)
{
    VkCommandBuffer dst = cmd;
    DeviceData *dev = mark_cmd_recorded(cmd, &dst);
    if (dev && dev->vt.CmdDrawMeshTasksEXT) {
        dev->vt.CmdDrawMeshTasksEXT(dst, gx, gy, gz);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdDrawMeshTasksIndirectEXT(
    VkCommandBuffer cmd, VkBuffer buffer, VkDeviceSize offset, uint32_t drawCount, uint32_t stride)
{
    VkCommandBuffer dst = cmd;
    DeviceData *dev = mark_cmd_recorded(cmd, &dst);
    if (dev && dev->vt.CmdDrawMeshTasksIndirectEXT) {
        dev->vt.CmdDrawMeshTasksIndirectEXT(dst, buffer, offset, drawCount, stride);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdDrawMeshTasksIndirectCountEXT(
    VkCommandBuffer cmd, VkBuffer buffer, VkDeviceSize offset, VkBuffer countBuffer,
    VkDeviceSize countBufferOffset, uint32_t maxDrawCount, uint32_t stride)
{
    VkCommandBuffer dst = cmd;
    DeviceData *dev = mark_cmd_recorded(cmd, &dst);
    if (dev && dev->vt.CmdDrawMeshTasksIndirectCountEXT) {
        dev->vt.CmdDrawMeshTasksIndirectCountEXT(
            dst, buffer, offset, countBuffer, countBufferOffset, maxDrawCount, stride);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdDispatchIndirect(
    VkCommandBuffer cmd, VkBuffer buffer, VkDeviceSize offset)
{
    VkCommandBuffer dst = cmd;
    DeviceData *dev = mark_cmd_recorded(cmd, &dst);
    if (dev && dev->vt.CmdDispatchIndirect) {
        dev->vt.CmdDispatchIndirect(dst, buffer, offset);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdDispatchBase(
    VkCommandBuffer cmd, uint32_t bx, uint32_t by, uint32_t bz,
    uint32_t gx, uint32_t gy, uint32_t gz)
{
    VkCommandBuffer dst = cmd;
    DeviceData *dev = mark_cmd_recorded(cmd, &dst);
    if (dev && dev->vt.CmdDispatchBase) {
        dev->vt.CmdDispatchBase(dst, bx, by, bz, gx, gy, gz);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdPipelineBarrier(
    VkCommandBuffer cmd, VkPipelineStageFlags srcStageMask, VkPipelineStageFlags dstStageMask,
    VkDependencyFlags dependencyFlags, uint32_t memoryBarrierCount, const VkMemoryBarrier *pMemoryBarriers,
    uint32_t bufferMemoryBarrierCount, const VkBufferMemoryBarrier *pBufferMemoryBarriers,
    uint32_t imageMemoryBarrierCount, const VkImageMemoryBarrier *pImageMemoryBarriers)
{
    VkCommandBuffer dst = cmd;
    DeviceData *dev = mark_cmd_recorded(cmd, &dst);
    if (dev && dev->vt.CmdPipelineBarrier) {
        dev->vt.CmdPipelineBarrier(
            dst, srcStageMask, dstStageMask, dependencyFlags,
            memoryBarrierCount, pMemoryBarriers,
            bufferMemoryBarrierCount, pBufferMemoryBarriers,
            imageMemoryBarrierCount, pImageMemoryBarriers);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdPipelineBarrier2(
    VkCommandBuffer cmd, const VkDependencyInfo *pDependencyInfo)
{
    VkCommandBuffer dst = cmd;
    DeviceData *dev = mark_cmd_recorded(cmd, &dst);
    if (dev && dev->vt.CmdPipelineBarrier2) {
        dev->vt.CmdPipelineBarrier2(dst, pDependencyInfo);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdSetEvent(
    VkCommandBuffer cmd, VkEvent event, VkPipelineStageFlags stageMask)
{
    VkCommandBuffer dst = cmd;
    DeviceData *dev = mark_cmd_recorded(cmd, &dst);
    if (dev && dev->vt.CmdSetEvent) {
        dev->vt.CmdSetEvent(dst, event, stageMask);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdSetEvent2(
    VkCommandBuffer cmd, VkEvent event, const VkDependencyInfo *pDependencyInfo)
{
    VkCommandBuffer dst = cmd;
    DeviceData *dev = mark_cmd_recorded(cmd, &dst);
    if (dev && dev->vt.CmdSetEvent2) {
        dev->vt.CmdSetEvent2(dst, event, pDependencyInfo);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdResetEvent(
    VkCommandBuffer cmd, VkEvent event, VkPipelineStageFlags stageMask)
{
    VkCommandBuffer dst = cmd;
    DeviceData *dev = mark_cmd_recorded(cmd, &dst);
    if (dev && dev->vt.CmdResetEvent) {
        dev->vt.CmdResetEvent(dst, event, stageMask);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdResetEvent2(
    VkCommandBuffer cmd, VkEvent event, VkPipelineStageFlags2 stageMask)
{
    VkCommandBuffer dst = cmd;
    DeviceData *dev = mark_cmd_recorded(cmd, &dst);
    if (dev && dev->vt.CmdResetEvent2) {
        dev->vt.CmdResetEvent2(dst, event, stageMask);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdWaitEvents(
    VkCommandBuffer cmd, uint32_t eventCount, const VkEvent *pEvents,
    VkPipelineStageFlags srcStageMask, VkPipelineStageFlags dstStageMask,
    uint32_t memoryBarrierCount, const VkMemoryBarrier *pMemoryBarriers,
    uint32_t bufferMemoryBarrierCount, const VkBufferMemoryBarrier *pBufferMemoryBarriers,
    uint32_t imageMemoryBarrierCount, const VkImageMemoryBarrier *pImageMemoryBarriers)
{
    VkCommandBuffer dst = cmd;
    DeviceData *dev = mark_cmd_recorded(cmd, &dst);
    if (dev && dev->vt.CmdWaitEvents) {
        dev->vt.CmdWaitEvents(
            dst, eventCount, pEvents, srcStageMask, dstStageMask,
            memoryBarrierCount, pMemoryBarriers,
            bufferMemoryBarrierCount, pBufferMemoryBarriers,
            imageMemoryBarrierCount, pImageMemoryBarriers);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdWaitEvents2(
    VkCommandBuffer cmd, uint32_t eventCount, const VkEvent *pEvents,
    const VkDependencyInfo *pDependencyInfos)
{
    VkCommandBuffer dst = cmd;
    DeviceData *dev = mark_cmd_recorded(cmd, &dst);
    if (dev && dev->vt.CmdWaitEvents2) {
        dev->vt.CmdWaitEvents2(dst, eventCount, pEvents, pDependencyInfos);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdCopyBuffer(
    VkCommandBuffer cmd, VkBuffer src, VkBuffer dstBuf, uint32_t cnt, const VkBufferCopy *regions)
{
    VkCommandBuffer dst = cmd;
    DeviceData *dev = mark_cmd_recorded(cmd, &dst);
    if (dev && dev->vt.CmdCopyBuffer) {
        dev->vt.CmdCopyBuffer(dst, src, dstBuf, cnt, regions);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdCopyBuffer2(
    VkCommandBuffer cmd, const VkCopyBufferInfo2 *pCopyBufferInfo)
{
    VkCommandBuffer dst = cmd;
    DeviceData *dev = mark_cmd_recorded(cmd, &dst);
    if (dev && dev->vt.CmdCopyBuffer2) {
        dev->vt.CmdCopyBuffer2(dst, pCopyBufferInfo);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdCopyImage(
    VkCommandBuffer cmd, VkImage src, VkImageLayout sl, VkImage dstImg, VkImageLayout dl,
    uint32_t cnt, const VkImageCopy *regions)
{
    VkCommandBuffer dst = cmd;
    DeviceData *dev = mark_cmd_recorded(cmd, &dst);
    if (dev && dev->vt.CmdCopyImage) {
        dev->vt.CmdCopyImage(dst, src, sl, dstImg, dl, cnt, regions);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdCopyImage2(
    VkCommandBuffer cmd, const VkCopyImageInfo2 *pCopyImageInfo)
{
    VkCommandBuffer dst = cmd;
    DeviceData *dev = mark_cmd_recorded(cmd, &dst);
    if (dev && dev->vt.CmdCopyImage2) {
        dev->vt.CmdCopyImage2(dst, pCopyImageInfo);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdCopyBufferToImage(
    VkCommandBuffer cmd, VkBuffer src, VkImage dstImg, VkImageLayout dl,
    uint32_t cnt, const VkBufferImageCopy *regions)
{
    VkCommandBuffer dst = cmd;
    DeviceData *dev = mark_cmd_recorded(cmd, &dst);
    if (dev && dev->vt.CmdCopyBufferToImage) {
        dev->vt.CmdCopyBufferToImage(dst, src, dstImg, dl, cnt, regions);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdCopyBufferToImage2(
    VkCommandBuffer cmd, const VkCopyBufferToImageInfo2 *pInfo)
{
    VkCommandBuffer dst = cmd;
    DeviceData *dev = mark_cmd_recorded(cmd, &dst);
    if (dev && dev->vt.CmdCopyBufferToImage2) {
        dev->vt.CmdCopyBufferToImage2(dst, pInfo);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdCopyImageToBuffer(
    VkCommandBuffer cmd, VkImage src, VkImageLayout sl, VkBuffer dstBuf,
    uint32_t cnt, const VkBufferImageCopy *regions)
{
    VkCommandBuffer dst = cmd;
    DeviceData *dev = mark_cmd_recorded(cmd, &dst);
    if (dev && dev->vt.CmdCopyImageToBuffer) {
        dev->vt.CmdCopyImageToBuffer(dst, src, sl, dstBuf, cnt, regions);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdCopyImageToBuffer2(
    VkCommandBuffer cmd, const VkCopyImageToBufferInfo2 *pInfo)
{
    VkCommandBuffer dst = cmd;
    DeviceData *dev = mark_cmd_recorded(cmd, &dst);
    if (dev && dev->vt.CmdCopyImageToBuffer2) {
        dev->vt.CmdCopyImageToBuffer2(dst, pInfo);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdBlitImage(
    VkCommandBuffer cmd, VkImage src, VkImageLayout sl, VkImage dstImg, VkImageLayout dl,
    uint32_t cnt, const VkImageBlit *regions, VkFilter filter)
{
    VkCommandBuffer dst = cmd;
    DeviceData *dev = mark_cmd_recorded(cmd, &dst);
    if (dev && dev->vt.CmdBlitImage) {
        dev->vt.CmdBlitImage(dst, src, sl, dstImg, dl, cnt, regions, filter);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdBlitImage2(
    VkCommandBuffer cmd, const VkBlitImageInfo2 *pBlitImageInfo)
{
    VkCommandBuffer dst = cmd;
    DeviceData *dev = mark_cmd_recorded(cmd, &dst);
    if (dev && dev->vt.CmdBlitImage2) {
        dev->vt.CmdBlitImage2(dst, pBlitImageInfo);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdResolveImage(
    VkCommandBuffer cmd, VkImage src, VkImageLayout sl, VkImage dstImg, VkImageLayout dl,
    uint32_t cnt, const VkImageResolve *regions)
{
    VkCommandBuffer dst = cmd;
    DeviceData *dev = mark_cmd_recorded(cmd, &dst);
    if (dev && dev->vt.CmdResolveImage) {
        dev->vt.CmdResolveImage(dst, src, sl, dstImg, dl, cnt, regions);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdResolveImage2(
    VkCommandBuffer cmd, const VkResolveImageInfo2 *pResolveImageInfo)
{
    VkCommandBuffer dst = cmd;
    DeviceData *dev = mark_cmd_recorded(cmd, &dst);
    if (dev && dev->vt.CmdResolveImage2) {
        dev->vt.CmdResolveImage2(dst, pResolveImageInfo);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdClearColorImage(
    VkCommandBuffer cmd, VkImage image, VkImageLayout imageLayout,
    const VkClearColorValue *pColor, uint32_t rangeCount, const VkImageSubresourceRange *pRanges)
{
    VkCommandBuffer dst = cmd;
    DeviceData *dev = mark_cmd_recorded(cmd, &dst);
    if (dev && dev->vt.CmdClearColorImage) {
        dev->vt.CmdClearColorImage(dst, image, imageLayout, pColor, rangeCount, pRanges);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdClearDepthStencilImage(
    VkCommandBuffer cmd, VkImage image, VkImageLayout imageLayout,
    const VkClearDepthStencilValue *pDepthStencil, uint32_t rangeCount,
    const VkImageSubresourceRange *pRanges)
{
    VkCommandBuffer dst = cmd;
    DeviceData *dev = mark_cmd_recorded(cmd, &dst);
    if (dev && dev->vt.CmdClearDepthStencilImage) {
        dev->vt.CmdClearDepthStencilImage(dst, image, imageLayout, pDepthStencil, rangeCount, pRanges);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdClearAttachments(
    VkCommandBuffer cmd, uint32_t attachmentCount, const VkClearAttachment *pAttachments,
    uint32_t rectCount, const VkClearRect *pRects)
{
    VkCommandBuffer dst = cmd;
    DeviceData *dev = mark_cmd_recorded(cmd, &dst);
    if (dev && dev->vt.CmdClearAttachments) {
        dev->vt.CmdClearAttachments(dst, attachmentCount, pAttachments, rectCount, pRects);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdFillBuffer(
    VkCommandBuffer cmd, VkBuffer dstBuffer, VkDeviceSize dstOffset, VkDeviceSize size, uint32_t data)
{
    VkCommandBuffer dst = cmd;
    DeviceData *dev = mark_cmd_recorded(cmd, &dst);
    if (dev && dev->vt.CmdFillBuffer) {
        dev->vt.CmdFillBuffer(dst, dstBuffer, dstOffset, size, data);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdUpdateBuffer(
    VkCommandBuffer cmd, VkBuffer dstBuffer, VkDeviceSize dstOffset,
    VkDeviceSize dataSize, const void *pData)
{
    VkCommandBuffer dst = cmd;
    DeviceData *dev = mark_cmd_recorded(cmd, &dst);
    if (dev && dev->vt.CmdUpdateBuffer) {
        dev->vt.CmdUpdateBuffer(dst, dstBuffer, dstOffset, dataSize, pData);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdBeginRenderPass(
    VkCommandBuffer cmd, const VkRenderPassBeginInfo *pInfo, VkSubpassContents contents)
{
    TrackedCommandBuffer *cb = NULL;
    VkCommandBuffer dst = cmd;
    DeviceData *dev = resolve_cmd_state(cmd, &cb, &dst);
    if (cb) {
        cb->reset.active_render_pass++;
        if (cb->reset.split_active) cb->reset.split_post_has_cmds = true;
        else if (cb->reset.has_sentinel) cb->reset.after_sentinel = true;
        cb->reset.has_prior_cmds = true;
    }
    if (dev && dev->vt.CmdBeginRenderPass) {
        dev->vt.CmdBeginRenderPass(dst, pInfo, contents);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdBeginRenderPass2(
    VkCommandBuffer cmd, const VkRenderPassBeginInfo *pInfo, const VkSubpassBeginInfo *pSubpass)
{
    TrackedCommandBuffer *cb = NULL;
    VkCommandBuffer dst = cmd;
    DeviceData *dev = resolve_cmd_state(cmd, &cb, &dst);
    if (cb) {
        cb->reset.active_render_pass++;
        if (cb->reset.split_active) cb->reset.split_post_has_cmds = true;
        else if (cb->reset.has_sentinel) cb->reset.after_sentinel = true;
        cb->reset.has_prior_cmds = true;
    }
    if (dev && dev->vt.CmdBeginRenderPass2) {
        dev->vt.CmdBeginRenderPass2(dst, pInfo, pSubpass);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdNextSubpass(
    VkCommandBuffer cmd, VkSubpassContents contents)
{
    VkCommandBuffer dst = cmd;
    DeviceData *dev = mark_cmd_recorded(cmd, &dst);
    if (dev && dev->vt.CmdNextSubpass) {
        dev->vt.CmdNextSubpass(dst, contents);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdNextSubpass2(
    VkCommandBuffer cmd, const VkSubpassBeginInfo *pSubpassBeginInfo,
    const VkSubpassEndInfo *pSubpassEndInfo)
{
    VkCommandBuffer dst = cmd;
    DeviceData *dev = mark_cmd_recorded(cmd, &dst);
    if (dev && dev->vt.CmdNextSubpass2) {
        dev->vt.CmdNextSubpass2(dst, pSubpassBeginInfo, pSubpassEndInfo);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdEndRenderPass(VkCommandBuffer cmd) {
    TrackedCommandBuffer *cb = NULL;
    VkCommandBuffer dst = cmd;
    DeviceData *dev = resolve_cmd_state(cmd, &cb, &dst);
    if (cb) {
        if (cb->reset.active_render_pass > 0U) cb->reset.active_render_pass--;
        if (cb->reset.split_active) cb->reset.split_post_has_cmds = true;
        else if (cb->reset.has_sentinel) cb->reset.after_sentinel = true;
        cb->reset.has_prior_cmds = true;
    }
    if (dev && dev->vt.CmdEndRenderPass) {
        dev->vt.CmdEndRenderPass(dst);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdEndRenderPass2(
    VkCommandBuffer cmd, const VkSubpassEndInfo *pSubpassEndInfo)
{
    TrackedCommandBuffer *cb = NULL;
    VkCommandBuffer dst = cmd;
    DeviceData *dev = resolve_cmd_state(cmd, &cb, &dst);
    if (cb) {
        if (cb->reset.active_render_pass > 0U) cb->reset.active_render_pass--;
        if (cb->reset.split_active) cb->reset.split_post_has_cmds = true;
        else if (cb->reset.has_sentinel) cb->reset.after_sentinel = true;
        cb->reset.has_prior_cmds = true;
    }
    if (dev && dev->vt.CmdEndRenderPass2) {
        dev->vt.CmdEndRenderPass2(dst, pSubpassEndInfo);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdBeginRendering(
    VkCommandBuffer cmd, const VkRenderingInfo *pRenderingInfo)
{
    TrackedCommandBuffer *cb = NULL;
    VkCommandBuffer dst = cmd;
    DeviceData *dev = resolve_cmd_state(cmd, &cb, &dst);
    if (cb) {
        cb->reset.active_render_pass++;
        if (cb->reset.split_active) cb->reset.split_post_has_cmds = true;
        else if (cb->reset.has_sentinel) cb->reset.after_sentinel = true;
        cb->reset.has_prior_cmds = true;
    }
    if (dev && dev->vt.CmdBeginRendering) {
        dev->vt.CmdBeginRendering(dst, pRenderingInfo);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdEndRendering(VkCommandBuffer cmd) {
    TrackedCommandBuffer *cb = NULL;
    VkCommandBuffer dst = cmd;
    DeviceData *dev = resolve_cmd_state(cmd, &cb, &dst);
    if (cb) {
        if (cb->reset.active_render_pass > 0U) cb->reset.active_render_pass--;
        if (cb->reset.split_active) cb->reset.split_post_has_cmds = true;
        else if (cb->reset.has_sentinel) cb->reset.after_sentinel = true;
        cb->reset.has_prior_cmds = true;
    }
    if (dev && dev->vt.CmdEndRendering) {
        dev->vt.CmdEndRendering(dst);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdBeginQuery(
    VkCommandBuffer cmd, VkQueryPool queryPool, uint32_t query, VkQueryControlFlags flags)
{
    TrackedCommandBuffer *cb = NULL;
    VkCommandBuffer dst = cmd;
    DeviceData *dev = resolve_cmd_state(cmd, &cb, &dst);
    if (cb) {
        cb->reset.active_query_depth++;
        if (cb->reset.split_active) cb->reset.split_post_has_cmds = true;
        else if (cb->reset.has_sentinel) cb->reset.after_sentinel = true;
        cb->reset.has_prior_cmds = true;
    }
    if (dev && dev->vt.CmdBeginQuery) {
        dev->vt.CmdBeginQuery(dst, queryPool, query, flags);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdEndQuery(
    VkCommandBuffer cmd, VkQueryPool queryPool, uint32_t query)
{
    TrackedCommandBuffer *cb = NULL;
    VkCommandBuffer dst = cmd;
    DeviceData *dev = resolve_cmd_state(cmd, &cb, &dst);
    if (cb) {
        if (cb->reset.active_query_depth > 0U) cb->reset.active_query_depth--;
        if (cb->reset.split_active) cb->reset.split_post_has_cmds = true;
        else if (cb->reset.has_sentinel) cb->reset.after_sentinel = true;
        cb->reset.has_prior_cmds = true;
    }
    if (dev && dev->vt.CmdEndQuery) {
        dev->vt.CmdEndQuery(dst, queryPool, query);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdBeginQueryIndexedEXT(
    VkCommandBuffer cmd, VkQueryPool queryPool, uint32_t query, VkQueryControlFlags flags, uint32_t index)
{
    TrackedCommandBuffer *cb = NULL;
    VkCommandBuffer dst = cmd;
    DeviceData *dev = resolve_cmd_state(cmd, &cb, &dst);
    if (cb) {
        cb->reset.active_query_depth++;
        if (cb->reset.split_active) cb->reset.split_post_has_cmds = true;
        else if (cb->reset.has_sentinel) cb->reset.after_sentinel = true;
        cb->reset.has_prior_cmds = true;
    }
    if (dev && dev->vt.CmdBeginQueryIndexedEXT) {
        dev->vt.CmdBeginQueryIndexedEXT(dst, queryPool, query, flags, index);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdEndQueryIndexedEXT(
    VkCommandBuffer cmd, VkQueryPool queryPool, uint32_t query, uint32_t index)
{
    TrackedCommandBuffer *cb = NULL;
    VkCommandBuffer dst = cmd;
    DeviceData *dev = resolve_cmd_state(cmd, &cb, &dst);
    if (cb) {
        if (cb->reset.active_query_depth > 0U) cb->reset.active_query_depth--;
        if (cb->reset.split_active) cb->reset.split_post_has_cmds = true;
        else if (cb->reset.has_sentinel) cb->reset.after_sentinel = true;
        cb->reset.has_prior_cmds = true;
    }
    if (dev && dev->vt.CmdEndQueryIndexedEXT) {
        dev->vt.CmdEndQueryIndexedEXT(dst, queryPool, query, index);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdResetQueryPool(
    VkCommandBuffer cmd, VkQueryPool queryPool, uint32_t firstQuery, uint32_t queryCount)
{
    VkCommandBuffer dst = cmd;
    DeviceData *dev = mark_cmd_recorded(cmd, &dst);
    if (dev && dev->vt.CmdResetQueryPool) {
        dev->vt.CmdResetQueryPool(dst, queryPool, firstQuery, queryCount);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdWriteTimestamp(
    VkCommandBuffer cmd, VkPipelineStageFlagBits pipelineStage, VkQueryPool queryPool, uint32_t query)
{
    VkCommandBuffer dst = cmd;
    DeviceData *dev = mark_cmd_recorded(cmd, &dst);
    if (dev && dev->vt.CmdWriteTimestamp) {
        dev->vt.CmdWriteTimestamp(dst, pipelineStage, queryPool, query);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdWriteTimestamp2(
    VkCommandBuffer cmd, VkPipelineStageFlags2 stage, VkQueryPool queryPool, uint32_t query)
{
    VkCommandBuffer dst = cmd;
    DeviceData *dev = mark_cmd_recorded(cmd, &dst);
    if (dev && dev->vt.CmdWriteTimestamp2) {
        dev->vt.CmdWriteTimestamp2(dst, stage, queryPool, query);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdCopyQueryPoolResults(
    VkCommandBuffer cmd, VkQueryPool queryPool, uint32_t firstQuery, uint32_t queryCount,
    VkBuffer dstBuffer, VkDeviceSize dstOffset, VkDeviceSize stride, VkQueryResultFlags flags)
{
    VkCommandBuffer dst = cmd;
    DeviceData *dev = mark_cmd_recorded(cmd, &dst);
    if (dev && dev->vt.CmdCopyQueryPoolResults) {
        dev->vt.CmdCopyQueryPoolResults(
            dst, queryPool, firstQuery, queryCount, dstBuffer, dstOffset, stride, flags);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdBeginConditionalRenderingEXT(
    VkCommandBuffer cmd, const VkConditionalRenderingBeginInfoEXT *pConditionalRenderingBegin)
{
    TrackedCommandBuffer *cb = NULL;
    VkCommandBuffer dst = cmd;
    DeviceData *dev = resolve_cmd_state(cmd, &cb, &dst);
    if (cb) {
        cb->reset.active_cond_render_depth++;
        if (cb->reset.split_active) cb->reset.split_post_has_cmds = true;
        else if (cb->reset.has_sentinel) cb->reset.after_sentinel = true;
        cb->reset.has_prior_cmds = true;
    }
    if (dev && dev->vt.CmdBeginConditionalRenderingEXT) {
        dev->vt.CmdBeginConditionalRenderingEXT(dst, pConditionalRenderingBegin);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdEndConditionalRenderingEXT(VkCommandBuffer cmd) {
    TrackedCommandBuffer *cb = NULL;
    VkCommandBuffer dst = cmd;
    DeviceData *dev = resolve_cmd_state(cmd, &cb, &dst);
    if (cb) {
        if (cb->reset.active_cond_render_depth > 0U) cb->reset.active_cond_render_depth--;
        if (cb->reset.split_active) cb->reset.split_post_has_cmds = true;
        else if (cb->reset.has_sentinel) cb->reset.after_sentinel = true;
        cb->reset.has_prior_cmds = true;
    }
    if (dev && dev->vt.CmdEndConditionalRenderingEXT) {
        dev->vt.CmdEndConditionalRenderingEXT(dst);
    }
}

static VKAPI_ATTR void VKAPI_CALL layer_vkCmdExecuteCommands(
    VkCommandBuffer cmd, uint32_t commandBufferCount, const VkCommandBuffer *pCommandBuffers)
{
    VkCommandBuffer dst = cmd;
    DeviceData *dev = mark_cmd_recorded(cmd, &dst);
    if (dev && dev->vt.CmdExecuteCommands) {
        dev->vt.CmdExecuteCommands(dst, commandBufferCount, pCommandBuffers);
    }
}

/* -------------------------------------------------------------------------
 * Layer enumeration & Vulkan Loader Interface v2 entry points
 * ------------------------------------------------------------------------- */

static void fill_layer_props(VkLayerProperties *p) {
    memset(p, 0, sizeof(*p));
    snprintf(p->layerName, sizeof(p->layerName), "%s", LAYER_NAME);
    p->specVersion = LAYER_API_VERSION;
    p->implementationVersion = LAYER_IMPL_VERSION;
    snprintf(p->description, sizeof(p->description), "%s", LAYER_DESCRIPTION);
}

LAYER_EXPORT VKAPI_ATTR VkResult VKAPI_CALL vkEnumerateInstanceLayerProperties(
    uint32_t *pPropertyCount,
    VkLayerProperties *pProperties)
{
    if (!pPropertyCount) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (!pProperties) {
        *pPropertyCount = 1U;
        return VK_SUCCESS;
    }
    if (*pPropertyCount < 1U) {
        *pPropertyCount = 0U;
        return VK_INCOMPLETE;
    }
    fill_layer_props(&pProperties[0]);
    *pPropertyCount = 1U;
    return VK_SUCCESS;
}

LAYER_EXPORT VKAPI_ATTR VkResult VKAPI_CALL vkEnumerateInstanceExtensionProperties(
    const char *pLayerName,
    uint32_t *pPropertyCount,
    VkExtensionProperties *pProperties)
{
    (void)pProperties;
    if (pLayerName && strcmp(pLayerName, LAYER_NAME) == 0) {
        if (pPropertyCount) {
            *pPropertyCount = 0U;
        }
        return VK_SUCCESS;
    }
    return VK_ERROR_LAYER_NOT_PRESENT;
}

LAYER_EXPORT VKAPI_ATTR VkResult VKAPI_CALL vkEnumerateDeviceLayerProperties(
    VkPhysicalDevice physicalDevice,
    uint32_t *pPropertyCount,
    VkLayerProperties *pProperties)
{
    (void)physicalDevice;
    return vkEnumerateInstanceLayerProperties(pPropertyCount, pProperties);
}

LAYER_EXPORT VKAPI_ATTR VkResult VKAPI_CALL vkEnumerateDeviceExtensionProperties(
    VkPhysicalDevice physicalDevice,
    const char *pLayerName,
    uint32_t *pPropertyCount,
    VkExtensionProperties *pProperties)
{
    if (pLayerName && strcmp(pLayerName, LAYER_NAME) == 0) {
        if (pPropertyCount) {
            *pPropertyCount = 0U;
        }
        return VK_SUCCESS;
    }
    InstanceData *inst = layer_find_instance_by_phys_dev(physicalDevice);
    if (!inst || !inst->vt.EnumerateDeviceExtensionProperties) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    return inst->vt.EnumerateDeviceExtensionProperties(
        physicalDevice, pLayerName, pPropertyCount, pProperties);
}

LAYER_EXPORT VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetDeviceProcAddr(
    VkDevice device,
    const char *pName)
{
    if (!pName) {
        return NULL;
    }
#define MATCH_DEV(fn) if (strcmp(pName, #fn) == 0) return (PFN_vkVoidFunction)layer_##fn
#define MATCH_ALIAS(alias, fn) if (strcmp(pName, #alias) == 0) return (PFN_vkVoidFunction)layer_##fn
#define MATCH_OPT_DEV(name, fn, member) do { \
    if (strcmp(pName, #name) == 0) { \
        if (device == VK_NULL_HANDLE) return (PFN_vkVoidFunction)layer_##fn; \
        DeviceData *_d = layer_find_device(vk_dispatch_key(device)); \
        return (_d && _d->vt.member) ? (PFN_vkVoidFunction)layer_##fn : NULL; \
    } \
} while (0)
    if (strcmp(pName, "vkGetDeviceProcAddr") == 0) {
        return (PFN_vkVoidFunction)vkGetDeviceProcAddr;
    }
    MATCH_DEV(vkDestroyDevice);
    MATCH_DEV(vkGetDeviceQueue);
    MATCH_DEV(vkGetDeviceQueue2);
    MATCH_DEV(vkQueueSubmit);
    MATCH_DEV(vkQueueSubmit2);
    MATCH_ALIAS(vkQueueSubmit2KHR, vkQueueSubmit2);

    MATCH_DEV(vkCreateCommandPool);
    MATCH_DEV(vkDestroyCommandPool);
    MATCH_DEV(vkResetCommandPool);
    MATCH_DEV(vkAllocateCommandBuffers);
    MATCH_DEV(vkFreeCommandBuffers);
    MATCH_DEV(vkBeginCommandBuffer);
    MATCH_DEV(vkEndCommandBuffer);
    MATCH_DEV(vkResetCommandBuffer);

    MATCH_DEV(vkCreateImage);
    MATCH_DEV(vkDestroyImage);

    MATCH_DEV(vkCreateShaderModule);
    MATCH_DEV(vkDestroyShaderModule);
    MATCH_DEV(vkCreateComputePipelines);
    MATCH_DEV(vkDestroyPipeline);

    MATCH_DEV(vkAllocateDescriptorSets);
    MATCH_DEV(vkFreeDescriptorSets);
    MATCH_DEV(vkResetDescriptorPool);
    MATCH_DEV(vkDestroyDescriptorPool);
    MATCH_DEV(vkUpdateDescriptorSets);

    MATCH_DEV(vkCmdBindPipeline);
    MATCH_DEV(vkCmdBindDescriptorSets);
    MATCH_OPT_DEV(vkCmdBindDescriptorSets2, vkCmdBindDescriptorSets2, CmdBindDescriptorSets2);
    MATCH_OPT_DEV(vkCmdBindDescriptorSets2KHR, vkCmdBindDescriptorSets2KHR, CmdBindDescriptorSets2);
    MATCH_OPT_DEV(vkCmdBindDescriptorBuffersEXT, vkCmdBindDescriptorBuffersEXT, CmdBindDescriptorBuffersEXT);
    MATCH_OPT_DEV(vkCmdSetDescriptorBufferOffsetsEXT, vkCmdSetDescriptorBufferOffsetsEXT, CmdSetDescriptorBufferOffsetsEXT);
    MATCH_OPT_DEV(vkCmdBindDescriptorBufferEmbeddedSamplersEXT, vkCmdBindDescriptorBufferEmbeddedSamplersEXT, CmdBindDescriptorBufferEmbeddedSamplersEXT);
    MATCH_OPT_DEV(vkCmdBindResourceHeapEXT, vkCmdBindResourceHeapEXT, CmdBindResourceHeapEXT);
    MATCH_OPT_DEV(vkCmdBindSamplerHeapEXT, vkCmdBindSamplerHeapEXT, CmdBindSamplerHeapEXT);
    if (strcmp(pName, "vkCmdPushDescriptorSet") == 0) {
        if (device == VK_NULL_HANDLE) {
            return (PFN_vkVoidFunction)layer_vkCmdPushDescriptorSet;
        }
        DeviceData *d = layer_find_device(vk_dispatch_key(device));
        return (d && (d->vt.CmdPushDescriptorSet || d->vt.CmdPushDescriptorSetKHR))
                   ? (PFN_vkVoidFunction)layer_vkCmdPushDescriptorSet
                   : NULL;
    }
    if (strcmp(pName, "vkCmdPushDescriptorSetKHR") == 0) {
        if (device == VK_NULL_HANDLE) {
            return (PFN_vkVoidFunction)layer_vkCmdPushDescriptorSetKHR;
        }
        DeviceData *d = layer_find_device(vk_dispatch_key(device));
        return (d && (d->vt.CmdPushDescriptorSetKHR || d->vt.CmdPushDescriptorSet))
                   ? (PFN_vkVoidFunction)layer_vkCmdPushDescriptorSetKHR
                   : NULL;
    }
    MATCH_OPT_DEV(vkCmdPushDescriptorSetWithTemplate, vkCmdPushDescriptorSetWithTemplate, CmdPushDescriptorSetWithTemplate);
    if (strcmp(pName, "vkCmdPushDescriptorSetWithTemplateKHR") == 0) {
        if (device == VK_NULL_HANDLE) {
            return (PFN_vkVoidFunction)layer_vkCmdPushDescriptorSetWithTemplateKHR;
        }
        DeviceData *d = layer_find_device(vk_dispatch_key(device));
        return (d && (d->vt.CmdPushDescriptorSetWithTemplateKHR || d->vt.CmdPushDescriptorSetWithTemplate))
                   ? (PFN_vkVoidFunction)layer_vkCmdPushDescriptorSetWithTemplateKHR
                   : NULL;
    }
    MATCH_DEV(vkCmdPushConstants);
    MATCH_OPT_DEV(vkCmdPushConstants2, vkCmdPushConstants2, CmdPushConstants2);
    if (strcmp(pName, "vkCmdPushConstants2KHR") == 0) {
        if (device == VK_NULL_HANDLE) {
            return (PFN_vkVoidFunction)layer_vkCmdPushConstants2KHR;
        }
        DeviceData *d = layer_find_device(vk_dispatch_key(device));
        return (d && (d->vt.CmdPushConstants2KHR || d->vt.CmdPushConstants2))
                   ? (PFN_vkVoidFunction)layer_vkCmdPushConstants2KHR
                   : NULL;
    }
    MATCH_OPT_DEV(vkCmdPushDataEXT, vkCmdPushDataEXT, CmdPushDataEXT);

    MATCH_DEV(vkCmdBindVertexBuffers);
    MATCH_OPT_DEV(vkCmdBindVertexBuffers2, vkCmdBindVertexBuffers2, CmdBindVertexBuffers2);
    MATCH_OPT_DEV(vkCmdBindVertexBuffers2EXT, vkCmdBindVertexBuffers2, CmdBindVertexBuffers2);
    MATCH_DEV(vkCmdBindIndexBuffer);
    MATCH_OPT_DEV(vkCmdBindIndexBuffer2, vkCmdBindIndexBuffer2, CmdBindIndexBuffer2);
    MATCH_OPT_DEV(vkCmdBindIndexBuffer2KHR, vkCmdBindIndexBuffer2, CmdBindIndexBuffer2);
    MATCH_DEV(vkCmdSetViewport);
    MATCH_OPT_DEV(vkCmdSetViewportWithCount, vkCmdSetViewportWithCount, CmdSetViewportWithCount);
    MATCH_OPT_DEV(vkCmdSetViewportWithCountEXT, vkCmdSetViewportWithCount, CmdSetViewportWithCount);
    MATCH_DEV(vkCmdSetScissor);
    MATCH_OPT_DEV(vkCmdSetScissorWithCount, vkCmdSetScissorWithCount, CmdSetScissorWithCount);
    MATCH_OPT_DEV(vkCmdSetScissorWithCountEXT, vkCmdSetScissorWithCount, CmdSetScissorWithCount);
    MATCH_DEV(vkCmdSetBlendConstants);
    MATCH_DEV(vkCmdSetDepthBias);
    MATCH_OPT_DEV(vkCmdSetDepthBias2EXT, vkCmdSetDepthBias2EXT, CmdSetDepthBias2EXT);
    MATCH_OPT_DEV(vkCmdSetDepthBiasEnable, vkCmdSetDepthBiasEnable, CmdSetDepthBiasEnable);
    MATCH_OPT_DEV(vkCmdSetDepthBiasEnableEXT, vkCmdSetDepthBiasEnable, CmdSetDepthBiasEnable);
    MATCH_DEV(vkCmdSetDepthBounds);
    MATCH_OPT_DEV(vkCmdSetDepthTestEnable, vkCmdSetDepthTestEnable, CmdSetDepthTestEnable);
    MATCH_OPT_DEV(vkCmdSetDepthTestEnableEXT, vkCmdSetDepthTestEnable, CmdSetDepthTestEnable);
    MATCH_OPT_DEV(vkCmdSetDepthWriteEnable, vkCmdSetDepthWriteEnable, CmdSetDepthWriteEnable);
    MATCH_OPT_DEV(vkCmdSetDepthWriteEnableEXT, vkCmdSetDepthWriteEnable, CmdSetDepthWriteEnable);
    MATCH_OPT_DEV(vkCmdSetDepthCompareOp, vkCmdSetDepthCompareOp, CmdSetDepthCompareOp);
    MATCH_OPT_DEV(vkCmdSetDepthCompareOpEXT, vkCmdSetDepthCompareOp, CmdSetDepthCompareOp);
    MATCH_OPT_DEV(vkCmdSetDepthBoundsTestEnable, vkCmdSetDepthBoundsTestEnable, CmdSetDepthBoundsTestEnable);
    MATCH_OPT_DEV(vkCmdSetDepthBoundsTestEnableEXT, vkCmdSetDepthBoundsTestEnable, CmdSetDepthBoundsTestEnable);
    MATCH_OPT_DEV(vkCmdSetStencilTestEnable, vkCmdSetStencilTestEnable, CmdSetStencilTestEnable);
    MATCH_OPT_DEV(vkCmdSetStencilTestEnableEXT, vkCmdSetStencilTestEnable, CmdSetStencilTestEnable);
    MATCH_OPT_DEV(vkCmdSetStencilOp, vkCmdSetStencilOp, CmdSetStencilOp);
    MATCH_OPT_DEV(vkCmdSetStencilOpEXT, vkCmdSetStencilOp, CmdSetStencilOp);
    MATCH_DEV(vkCmdSetStencilCompareMask);
    MATCH_DEV(vkCmdSetStencilReference);
    MATCH_DEV(vkCmdSetStencilWriteMask);
    MATCH_OPT_DEV(vkCmdSetCullMode, vkCmdSetCullMode, CmdSetCullMode);
    MATCH_OPT_DEV(vkCmdSetCullModeEXT, vkCmdSetCullMode, CmdSetCullMode);
    MATCH_OPT_DEV(vkCmdSetFrontFace, vkCmdSetFrontFace, CmdSetFrontFace);
    MATCH_OPT_DEV(vkCmdSetFrontFaceEXT, vkCmdSetFrontFace, CmdSetFrontFace);
    MATCH_OPT_DEV(vkCmdSetPrimitiveTopology, vkCmdSetPrimitiveTopology, CmdSetPrimitiveTopology);
    MATCH_OPT_DEV(vkCmdSetPrimitiveTopologyEXT, vkCmdSetPrimitiveTopology, CmdSetPrimitiveTopology);
    MATCH_OPT_DEV(vkCmdSetPrimitiveRestartEnable, vkCmdSetPrimitiveRestartEnable, CmdSetPrimitiveRestartEnable);
    MATCH_OPT_DEV(vkCmdSetPrimitiveRestartEnableEXT, vkCmdSetPrimitiveRestartEnable, CmdSetPrimitiveRestartEnable);
    MATCH_OPT_DEV(vkCmdSetRasterizerDiscardEnable, vkCmdSetRasterizerDiscardEnable, CmdSetRasterizerDiscardEnable);
    MATCH_OPT_DEV(vkCmdSetRasterizerDiscardEnableEXT, vkCmdSetRasterizerDiscardEnable, CmdSetRasterizerDiscardEnable);
    MATCH_OPT_DEV(vkCmdSetPatchControlPointsEXT, vkCmdSetPatchControlPointsEXT, CmdSetPatchControlPointsEXT);
    MATCH_OPT_DEV(vkCmdSetLogicOpEXT, vkCmdSetLogicOpEXT, CmdSetLogicOpEXT);
    MATCH_OPT_DEV(vkCmdSetColorWriteEnableEXT, vkCmdSetColorWriteEnableEXT, CmdSetColorWriteEnableEXT);
    MATCH_OPT_DEV(vkCmdSetVertexInputEXT, vkCmdSetVertexInputEXT, CmdSetVertexInputEXT);
    MATCH_OPT_DEV(vkCmdSetSampleLocationsEXT, vkCmdSetSampleLocationsEXT, CmdSetSampleLocationsEXT);
    MATCH_OPT_DEV(vkCmdSetRasterizationSamplesEXT, vkCmdSetRasterizationSamplesEXT, CmdSetRasterizationSamplesEXT);
    MATCH_OPT_DEV(vkCmdSetPolygonModeEXT, vkCmdSetPolygonModeEXT, CmdSetPolygonModeEXT);
    MATCH_OPT_DEV(vkCmdSetAlphaToCoverageEnableEXT, vkCmdSetAlphaToCoverageEnableEXT, CmdSetAlphaToCoverageEnableEXT);
    MATCH_OPT_DEV(vkCmdSetColorBlendEnableEXT, vkCmdSetColorBlendEnableEXT, CmdSetColorBlendEnableEXT);
    MATCH_OPT_DEV(vkCmdSetColorBlendEquationEXT, vkCmdSetColorBlendEquationEXT, CmdSetColorBlendEquationEXT);
    MATCH_OPT_DEV(vkCmdSetColorWriteMaskEXT, vkCmdSetColorWriteMaskEXT, CmdSetColorWriteMaskEXT);
    MATCH_OPT_DEV(vkCmdSetFragmentShadingRateKHR, vkCmdSetFragmentShadingRateKHR, CmdSetFragmentShadingRateKHR);

    MATCH_OPT_DEV(vkCmdBindTransformFeedbackBuffersEXT, vkCmdBindTransformFeedbackBuffersEXT, CmdBindTransformFeedbackBuffersEXT);
    MATCH_OPT_DEV(vkCmdBeginTransformFeedbackEXT, vkCmdBeginTransformFeedbackEXT, CmdBeginTransformFeedbackEXT);
    MATCH_OPT_DEV(vkCmdEndTransformFeedbackEXT, vkCmdEndTransformFeedbackEXT, CmdEndTransformFeedbackEXT);
    MATCH_OPT_DEV(vkCmdDrawIndirectByteCountEXT, vkCmdDrawIndirectByteCountEXT, CmdDrawIndirectByteCountEXT);

    MATCH_OPT_DEV(vkCmdTraceRaysKHR, vkCmdTraceRaysKHR, CmdTraceRaysKHR);
    MATCH_OPT_DEV(vkCmdTraceRaysIndirectKHR, vkCmdTraceRaysIndirectKHR, CmdTraceRaysIndirectKHR);
    MATCH_OPT_DEV(vkCmdTraceRaysIndirect2KHR, vkCmdTraceRaysIndirect2KHR, CmdTraceRaysIndirect2KHR);
    MATCH_OPT_DEV(vkCmdBuildAccelerationStructuresKHR, vkCmdBuildAccelerationStructuresKHR, CmdBuildAccelerationStructuresKHR);
    MATCH_OPT_DEV(vkCmdBuildAccelerationStructuresIndirectKHR, vkCmdBuildAccelerationStructuresIndirectKHR, CmdBuildAccelerationStructuresIndirectKHR);
    MATCH_OPT_DEV(vkCmdCopyAccelerationStructureKHR, vkCmdCopyAccelerationStructureKHR, CmdCopyAccelerationStructureKHR);
    MATCH_OPT_DEV(vkCmdCopyAccelerationStructureToMemoryKHR, vkCmdCopyAccelerationStructureToMemoryKHR, CmdCopyAccelerationStructureToMemoryKHR);
    MATCH_OPT_DEV(vkCmdCopyMemoryToAccelerationStructureKHR, vkCmdCopyMemoryToAccelerationStructureKHR, CmdCopyMemoryToAccelerationStructureKHR);
    MATCH_OPT_DEV(vkCmdWriteAccelerationStructuresPropertiesKHR, vkCmdWriteAccelerationStructuresPropertiesKHR, CmdWriteAccelerationStructuresPropertiesKHR);
    MATCH_OPT_DEV(vkCmdExecuteGeneratedCommandsEXT, vkCmdExecuteGeneratedCommandsEXT, CmdExecuteGeneratedCommandsEXT);

    MATCH_OPT_DEV(vkCmdBeginDebugUtilsLabelEXT, vkCmdBeginDebugUtilsLabelEXT, CmdBeginDebugUtilsLabelEXT);
    MATCH_OPT_DEV(vkCmdEndDebugUtilsLabelEXT, vkCmdEndDebugUtilsLabelEXT, CmdEndDebugUtilsLabelEXT);
    MATCH_OPT_DEV(vkCmdInsertDebugUtilsLabelEXT, vkCmdInsertDebugUtilsLabelEXT, CmdInsertDebugUtilsLabelEXT);

    MATCH_DEV(vkCmdDispatch);
    MATCH_DEV(vkCmdDispatchIndirect);
    MATCH_DEV(vkCmdDispatchBase);
    MATCH_ALIAS(vkCmdDispatchBaseKHR, vkCmdDispatchBase);
    MATCH_DEV(vkCmdDraw);
    MATCH_DEV(vkCmdDrawIndexed);
    MATCH_DEV(vkCmdDrawIndirect);
    MATCH_DEV(vkCmdDrawIndexedIndirect);
    MATCH_DEV(vkCmdDrawIndirectCount);
    MATCH_ALIAS(vkCmdDrawIndirectCountKHR, vkCmdDrawIndirectCount);
    MATCH_DEV(vkCmdDrawIndexedIndirectCount);
    MATCH_ALIAS(vkCmdDrawIndexedIndirectCountKHR, vkCmdDrawIndexedIndirectCount);
    MATCH_OPT_DEV(vkCmdDrawMeshTasksEXT, vkCmdDrawMeshTasksEXT, CmdDrawMeshTasksEXT);
    MATCH_OPT_DEV(vkCmdDrawMeshTasksIndirectEXT, vkCmdDrawMeshTasksIndirectEXT, CmdDrawMeshTasksIndirectEXT);
    MATCH_OPT_DEV(vkCmdDrawMeshTasksIndirectCountEXT, vkCmdDrawMeshTasksIndirectCountEXT, CmdDrawMeshTasksIndirectCountEXT);

    MATCH_DEV(vkCmdPipelineBarrier);
    MATCH_DEV(vkCmdPipelineBarrier2);
    MATCH_ALIAS(vkCmdPipelineBarrier2KHR, vkCmdPipelineBarrier2);
    MATCH_DEV(vkCmdSetEvent);
    MATCH_DEV(vkCmdSetEvent2);
    MATCH_ALIAS(vkCmdSetEvent2KHR, vkCmdSetEvent2);
    MATCH_DEV(vkCmdResetEvent);
    MATCH_DEV(vkCmdResetEvent2);
    MATCH_ALIAS(vkCmdResetEvent2KHR, vkCmdResetEvent2);
    MATCH_DEV(vkCmdWaitEvents);
    MATCH_DEV(vkCmdWaitEvents2);
    MATCH_ALIAS(vkCmdWaitEvents2KHR, vkCmdWaitEvents2);

    MATCH_DEV(vkCmdCopyBuffer);
    MATCH_DEV(vkCmdCopyBuffer2);
    MATCH_ALIAS(vkCmdCopyBuffer2KHR, vkCmdCopyBuffer2);
    MATCH_DEV(vkCmdCopyImage);
    MATCH_DEV(vkCmdCopyImage2);
    MATCH_ALIAS(vkCmdCopyImage2KHR, vkCmdCopyImage2);
    MATCH_DEV(vkCmdCopyBufferToImage);
    MATCH_DEV(vkCmdCopyBufferToImage2);
    MATCH_ALIAS(vkCmdCopyBufferToImage2KHR, vkCmdCopyBufferToImage2);
    MATCH_DEV(vkCmdCopyImageToBuffer);
    MATCH_DEV(vkCmdCopyImageToBuffer2);
    MATCH_ALIAS(vkCmdCopyImageToBuffer2KHR, vkCmdCopyImageToBuffer2);
    MATCH_DEV(vkCmdBlitImage);
    MATCH_DEV(vkCmdBlitImage2);
    MATCH_ALIAS(vkCmdBlitImage2KHR, vkCmdBlitImage2);
    MATCH_DEV(vkCmdResolveImage);
    MATCH_DEV(vkCmdResolveImage2);
    MATCH_ALIAS(vkCmdResolveImage2KHR, vkCmdResolveImage2);
    MATCH_DEV(vkCmdClearColorImage);
    MATCH_DEV(vkCmdClearDepthStencilImage);
    MATCH_DEV(vkCmdClearAttachments);
    MATCH_DEV(vkCmdFillBuffer);
    MATCH_DEV(vkCmdUpdateBuffer);

    MATCH_DEV(vkCmdBeginRenderPass);
    MATCH_DEV(vkCmdBeginRenderPass2);
    MATCH_ALIAS(vkCmdBeginRenderPass2KHR, vkCmdBeginRenderPass2);
    MATCH_DEV(vkCmdNextSubpass);
    MATCH_DEV(vkCmdNextSubpass2);
    MATCH_ALIAS(vkCmdNextSubpass2KHR, vkCmdNextSubpass2);
    MATCH_DEV(vkCmdEndRenderPass);
    MATCH_DEV(vkCmdEndRenderPass2);
    MATCH_ALIAS(vkCmdEndRenderPass2KHR, vkCmdEndRenderPass2);
    MATCH_DEV(vkCmdBeginRendering);
    MATCH_ALIAS(vkCmdBeginRenderingKHR, vkCmdBeginRendering);
    MATCH_DEV(vkCmdEndRendering);
    MATCH_ALIAS(vkCmdEndRenderingKHR, vkCmdEndRendering);

    MATCH_DEV(vkCmdBeginQuery);
    MATCH_DEV(vkCmdEndQuery);
    MATCH_OPT_DEV(vkCmdBeginQueryIndexedEXT, vkCmdBeginQueryIndexedEXT, CmdBeginQueryIndexedEXT);
    MATCH_OPT_DEV(vkCmdEndQueryIndexedEXT, vkCmdEndQueryIndexedEXT, CmdEndQueryIndexedEXT);
    MATCH_DEV(vkCmdResetQueryPool);
    MATCH_DEV(vkCmdWriteTimestamp);
    MATCH_DEV(vkCmdWriteTimestamp2);
    MATCH_ALIAS(vkCmdWriteTimestamp2KHR, vkCmdWriteTimestamp2);
    MATCH_DEV(vkCmdCopyQueryPoolResults);
    MATCH_OPT_DEV(vkCmdBeginConditionalRenderingEXT, vkCmdBeginConditionalRenderingEXT, CmdBeginConditionalRenderingEXT);
    MATCH_OPT_DEV(vkCmdEndConditionalRenderingEXT, vkCmdEndConditionalRenderingEXT, CmdEndConditionalRenderingEXT);
    MATCH_DEV(vkCmdExecuteCommands);
#undef MATCH_OPT_DEV
#undef MATCH_ALIAS
#undef MATCH_DEV

    if (device == VK_NULL_HANDLE) {
        return NULL;
    }
    DeviceData *dev = layer_find_device(vk_dispatch_key(device));
    if (!dev || !dev->vt.GetDeviceProcAddr) {
        return NULL;
    }
    return dev->vt.GetDeviceProcAddr(device, pName);
}

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL layer_vkGetPhysicalDeviceProcAddr(
    VkInstance instance,
    const char *pName)
{
    if (!pName) {
        return NULL;
    }
    if (strcmp(pName, "vkEnumerateDeviceLayerProperties") == 0) {
        return (PFN_vkVoidFunction)vkEnumerateDeviceLayerProperties;
    }
    if (strcmp(pName, "vkEnumerateDeviceExtensionProperties") == 0) {
        return (PFN_vkVoidFunction)vkEnumerateDeviceExtensionProperties;
    }
    if (instance == VK_NULL_HANDLE) {
        return NULL;
    }
    InstanceData *inst = layer_find_instance(vk_dispatch_key(instance));
    if (!inst || !inst->vt.GetInstanceProcAddr) {
        return NULL;
    }
    return inst->vt.GetInstanceProcAddr(instance, pName);
}

LAYER_EXPORT VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetInstanceProcAddr(
    VkInstance instance,
    const char *pName)
{
    if (!pName) {
        return NULL;
    }
    if (strcmp(pName, "vkGetInstanceProcAddr") == 0) {
        return (PFN_vkVoidFunction)vkGetInstanceProcAddr;
    }
    if (strcmp(pName, "vkGetDeviceProcAddr") == 0) {
        return (PFN_vkVoidFunction)vkGetDeviceProcAddr;
    }
    if (strcmp(pName, "vkCreateInstance") == 0) {
        return (PFN_vkVoidFunction)layer_vkCreateInstance;
    }
    if (strcmp(pName, "vkDestroyInstance") == 0) {
        return (PFN_vkVoidFunction)layer_vkDestroyInstance;
    }
    if (strcmp(pName, "vkEnumeratePhysicalDevices") == 0) {
        return (PFN_vkVoidFunction)layer_vkEnumeratePhysicalDevices;
    }
    if (strcmp(pName, "vkCreateDevice") == 0) {
        return (PFN_vkVoidFunction)layer_vkCreateDevice;
    }
    if (strcmp(pName, "vkEnumerateInstanceLayerProperties") == 0) {
        return (PFN_vkVoidFunction)vkEnumerateInstanceLayerProperties;
    }
    if (strcmp(pName, "vkEnumerateInstanceExtensionProperties") == 0) {
        return (PFN_vkVoidFunction)vkEnumerateInstanceExtensionProperties;
    }
    if (strcmp(pName, "vkEnumerateDeviceLayerProperties") == 0) {
        return (PFN_vkVoidFunction)vkEnumerateDeviceLayerProperties;
    }
    if (strcmp(pName, "vkEnumerateDeviceExtensionProperties") == 0) {
        return (PFN_vkVoidFunction)vkEnumerateDeviceExtensionProperties;
    }

    PFN_vkVoidFunction dev_fn = vkGetDeviceProcAddr(VK_NULL_HANDLE, pName);
    if (dev_fn) {
        return dev_fn;
    }

    if (instance == VK_NULL_HANDLE) {
        return NULL;
    }
    InstanceData *inst = layer_find_instance(vk_dispatch_key(instance));
    if (!inst || !inst->vt.GetInstanceProcAddr) {
        return NULL;
    }
    return inst->vt.GetInstanceProcAddr(instance, pName);
}

LAYER_EXPORT VKAPI_ATTR VkResult VKAPI_CALL vkNegotiateLoaderLayerInterfaceVersion(
    VkNegotiateLayerInterface *pVersionStruct)
{
    if (!pVersionStruct || pVersionStruct->sType != LAYER_NEGOTIATE_INTERFACE_STRUCT) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (pVersionStruct->loaderLayerInterfaceVersion > CURRENT_LOADER_LAYER_INTERFACE_VERSION) {
        pVersionStruct->loaderLayerInterfaceVersion = CURRENT_LOADER_LAYER_INTERFACE_VERSION;
    }
    pVersionStruct->pfnGetInstanceProcAddr = vkGetInstanceProcAddr;
    pVersionStruct->pfnGetDeviceProcAddr = vkGetDeviceProcAddr;
    pVersionStruct->pfnGetPhysicalDeviceProcAddr = layer_vkGetPhysicalDeviceProcAddr;
    return VK_SUCCESS;
}
