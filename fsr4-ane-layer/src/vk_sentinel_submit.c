/* SPDX-License-Identifier: MIT */
#define _GNU_SOURCE

#include "layer_internal.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static inline uint64_t prof_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static void prof_ensure_query_pool(DeviceData *dev) {
    if (!dev->prof_enabled || dev->prof_qp != VK_NULL_HANDLE || !dev->vt.CreateQueryPool) {
        return;
    }
    VkQueryPoolCreateInfo ci;
    memset(&ci, 0, sizeof(ci));
    ci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    ci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    ci.queryCount = ANE_FRAME_SLOTS * 6U;
    (void)dev->vt.CreateQueryPool(dev->device, &ci, NULL, &dev->prof_qp);
}

static void prof_harvest_slot_ts(DeviceData *dev, uint32_t slot_idx) {
    if (!dev->prof_enabled || slot_idx >= ANE_FRAME_SLOTS ||
        !dev->prof_slot_has_ts[slot_idx] || dev->prof_qp == VK_NULL_HANDLE ||
        !dev->vt.GetQueryPoolResults) {
        return;
    }
    dev->prof_slot_has_ts[slot_idx] = false;
    uint64_t ts[6];
    memset(ts, 0, sizeof(ts));
    VkResult r = dev->vt.GetQueryPoolResults(
        dev->device, dev->prof_qp, slot_idx * 6U, 6U,
        sizeof(ts), ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT);
    if (r != VK_SUCCESS) {
        return;
    }
    double period = (double)dev->phys_props.limits.timestampPeriod;
    if (period <= 0.0) {
        period = 1.0;
    }
    if (ts[1] >= ts[0] && ts[3] >= ts[2] && ts[5] >= ts[4] && ts[5] >= ts[0]) {
        dev->prof_gpu_pack_ns += (uint64_t)((double)(ts[1] - ts[0]) * period);
        dev->prof_gpu_gap12_ns += (ts[2] >= ts[1]) ? (uint64_t)((double)(ts[2] - ts[1]) * period) : 0ULL;
        dev->prof_gpu_unet_ns += (uint64_t)((double)(ts[3] - ts[2]) * period);
        dev->prof_gpu_wait_ane_ns += (ts[4] >= ts[3]) ? (uint64_t)((double)(ts[4] - ts[3]) * period) : 0ULL;
        dev->prof_gpu_unpack_ns += (uint64_t)((double)(ts[5] - ts[4]) * period);
        dev->prof_gpu_total_ns += (uint64_t)((double)(ts[5] - ts[0]) * period);
        dev->prof_gpu_samples++;
    }
}

static void prof_record_frame(
    DeviceData *dev,
    VkHybridExecRoute route,
    uint32_t w,
    uint32_t h,
    uint64_t wait_ns,
    uint64_t rec_ns,
    uint64_t s1_ns,
    uint64_t ane_ns,
    uint64_t sgpu_ns,
    uint64_t s3_ns)
{
    dev->prof_frames++;
    dev->prof_wait_ns += wait_ns;
    dev->prof_rec_ns += rec_ns;
    dev->prof_s1_ns += s1_ns;
    dev->prof_ane_ns += ane_ns;
    dev->prof_sgpu_ns += sgpu_ns;
    dev->prof_s3_ns += s3_ns;
    if ((dev->prof_frames % 120ULL) == 0ULL) {
        double n = 120.0;
        double gn = dev->prof_gpu_samples ? (double)dev->prof_gpu_samples : 1.0;
        fprintf(stderr,
                "[fsr4-ane-prof] f=%llu route=%s %ux%u | "
                "cpu_us: wait=%.1f rec=%.1f s1=%.1f ane=%.1f sgpu=%.1f s3=%.1f | "
                "gpu_ms(n=%llu): pack=%.3f gap12=%.3f unet=%.3f wait_ane=%.3f unpack=%.3f total=%.3f\n",
                (unsigned long long)dev->prof_frames,
                vk_hybrid_route_name(route), w, h,
                (double)dev->prof_wait_ns / (n * 1e3),
                (double)dev->prof_rec_ns / (n * 1e3),
                (double)dev->prof_s1_ns / (n * 1e3),
                (double)dev->prof_ane_ns / (n * 1e3),
                (double)dev->prof_sgpu_ns / (n * 1e3),
                (double)dev->prof_s3_ns / (n * 1e3),
                (unsigned long long)dev->prof_gpu_samples,
                (double)dev->prof_gpu_pack_ns / (gn * 1e6),
                (double)dev->prof_gpu_gap12_ns / (gn * 1e6),
                (double)dev->prof_gpu_unet_ns / (gn * 1e6),
                (double)dev->prof_gpu_wait_ane_ns / (gn * 1e6),
                (double)dev->prof_gpu_unpack_ns / (gn * 1e6),
                (double)dev->prof_gpu_total_ns / (gn * 1e6));
        dev->prof_wait_ns = 0ULL;
        dev->prof_rec_ns = 0ULL;
        dev->prof_s1_ns = 0ULL;
        dev->prof_ane_ns = 0ULL;
        dev->prof_sgpu_ns = 0ULL;
        dev->prof_s3_ns = 0ULL;
        dev->prof_gpu_pack_ns = 0ULL;
        dev->prof_gpu_gap12_ns = 0ULL;
        dev->prof_gpu_unet_ns = 0ULL;
        dev->prof_gpu_wait_ane_ns = 0ULL;
        dev->prof_gpu_unpack_ns = 0ULL;
        dev->prof_gpu_total_ns = 0ULL;
        dev->prof_gpu_samples = 0ULL;
    }
}

#define FSR4_STATUS_WORD_LAYER_ACK    FSR4_ANE_STATUS_LAYER_ACK
#define FSR4_STATUS_WORD_LAYER_OK     FSR4_ANE_STATUS_LAYER_OK
#define FSR4_STATUS_WORD_QUARANTINED  FSR4_ANE_STATUS_QUARANTINED

static void apply_descriptor_write(
    TrackedBinding bindings[MAX_TRACKED_BINDINGS],
    const VkWriteDescriptorSet *w)
{
    if (!w || w->dstBinding >= MAX_TRACKED_BINDINGS || w->descriptorCount == 0U) {
        return;
    }
    uint32_t b = w->dstBinding;
    bindings[b].valid = true;
    bindings[b].type = w->descriptorType;

    switch (w->descriptorType) {
    case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
    case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
    case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
        if (w->pImageInfo) {
            bindings[b].image_view = w->pImageInfo[0].imageView;
            bindings[b].image_layout = w->pImageInfo[0].imageLayout;
        }
        break;
    case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
    case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
    case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
        if (w->pBufferInfo) {
            bindings[b].buffer = w->pBufferInfo[0].buffer;
            bindings[b].offset = w->pBufferInfo[0].offset;
            bindings[b].range = w->pBufferInfo[0].range;
        }
        break;
    default:
        break;
    }
}

VKAPI_ATTR void VKAPI_CALL layer_vkUpdateDescriptorSets(
    VkDevice device,
    uint32_t descriptorWriteCount,
    const VkWriteDescriptorSet *pDescriptorWrites,
    uint32_t descriptorCopyCount,
    const VkCopyDescriptorSet *pDescriptorCopies)
{
    DeviceData *dev = layer_find_device(vk_dispatch_key(device));
    if (!dev || !dev->vt.UpdateDescriptorSets) {
        return;
    }

    bool need_track = false;
    if (pDescriptorWrites) {
        for (uint32_t i = 0; i < descriptorWriteCount; ++i) {
            if (pDescriptorWrites[i].dstBinding < MAX_TRACKED_BINDINGS &&
                pDescriptorWrites[i].descriptorCount > 0U) {
                need_track = true;
                break;
            }
        }
    }
    if (!need_track && pDescriptorCopies) {
        for (uint32_t i = 0; i < descriptorCopyCount; ++i) {
            if (pDescriptorCopies[i].srcBinding < MAX_TRACKED_BINDINGS &&
                pDescriptorCopies[i].dstBinding < MAX_TRACKED_BINDINGS) {
                need_track = true;
                break;
            }
        }
    }
    if (need_track) {
        pthread_rwlock_wrlock(&dev->desc_lock);
        for (uint32_t i = 0; i < descriptorWriteCount; ++i) {
            const VkWriteDescriptorSet *w = &pDescriptorWrites[i];
            if (w->dstBinding >= MAX_TRACKED_BINDINGS || w->descriptorCount == 0U) {
                continue;
            }
            TrackedDescriptorSet *ds =
                layer_find_or_create_desc_set_wrlocked(dev, w->dstSet, VK_NULL_HANDLE);
            if (ds) {
                apply_descriptor_write(ds->bindings, w);
            }
        }
        for (uint32_t i = 0; i < descriptorCopyCount; ++i) {
            const VkCopyDescriptorSet *c = &pDescriptorCopies[i];
            if (c->srcBinding >= MAX_TRACKED_BINDINGS ||
                c->dstBinding >= MAX_TRACKED_BINDINGS) {
                continue;
            }
            TrackedDescriptorSet *src = layer_find_desc_set_locked(dev, c->srcSet);
            TrackedDescriptorSet *dst =
                layer_find_or_create_desc_set_wrlocked(dev, c->dstSet, VK_NULL_HANDLE);
            if (src && dst) {
                dst->bindings[c->dstBinding] = src->bindings[c->srcBinding];
            }
        }
        pthread_rwlock_unlock(&dev->desc_lock);
    }

    dev->vt.UpdateDescriptorSets(
        device, descriptorWriteCount, pDescriptorWrites, descriptorCopyCount, pDescriptorCopies);
}

static uint32_t ds_bind_point_index(VkPipelineBindPoint bp) {
    if (bp == VK_PIPELINE_BIND_POINT_GRAPHICS) {
        return 0U;
    }
    if (bp == VK_PIPELINE_BIND_POINT_COMPUTE) {
        return 1U;
    }
    return UINT32_MAX;
}

static void record_ds_bind_state(
    TrackedCommandBuffer *cb,
    VkPipelineBindPoint pipelineBindPoint,
    VkPipelineLayout layout,
    uint32_t firstSet,
    uint32_t descriptorSetCount,
    const VkDescriptorSet *pDescriptorSets,
    uint32_t dynamicOffsetCount,
    const uint32_t *pDynamicOffsets)
{
    if (!cb || cb->level != VK_COMMAND_BUFFER_LEVEL_PRIMARY || !pDescriptorSets || descriptorSetCount == 0U) {
        return;
    }
    if (__builtin_expect(!cb->state_dirty, 0)) {
        cb->state_dirty = true;
    }
    if (pipelineBindPoint == VK_PIPELINE_BIND_POINT_COMPUTE) {
        for (uint32_t i = 0; i < descriptorSetCount; ++i) {
            uint32_t idx = firstSet + i;
            if (idx < MAX_TRACKED_SETS) {
                cb->bound_sets[idx] = pDescriptorSets[i];
                cb->reset.bound_sets_mask |= (uint8_t)(1U << idx);
                cb->reset.push_bindings_set_mask &= (uint8_t)~(1U << idx);
            }
        }
    }

    uint32_t bpi = ds_bind_point_index(pipelineBindPoint);
    if (bpi >= 2U) {
        if (!cb->reset.split_active) {
            cb->reset.has_unreplayable_state = true;
        }
        return;
    }
    if (__builtin_expect(cb->has_push_desc_sets, 0)) {
        for (uint32_t i = 0; i < descriptorSetCount; ++i) {
            uint32_t idx = firstSet + i;
            if (idx < MAX_TRACKED_SETS) {
                layer_reset_push_desc_set(&cb->push_desc_sets[bpi][idx]);
            }
        }
    }
    uint32_t cnt = (descriptorSetCount > MAX_TRACKED_SETS) ? MAX_TRACKED_SETS : descriptorSetCount;
    uint32_t dcnt = (dynamicOffsetCount > MAX_TRACKED_DYN_OFFS) ? MAX_TRACKED_DYN_OFFS : dynamicOffsetCount;

    uint32_t slot = cb->reset.ds_bind_count[bpi];
    for (uint32_t i = 0; i < cb->reset.ds_bind_count[bpi]; ++i) {
        if (cb->ds_binds[bpi][i].first_set == firstSet &&
            cb->ds_binds[bpi][i].set_count == cnt) {
            slot = i;
            break;
        }
    }
    if (slot >= MAX_TRACKED_DS_BINDS) {
        memmove(&cb->ds_binds[bpi][0], &cb->ds_binds[bpi][1],
                (MAX_TRACKED_DS_BINDS - 1U) * sizeof(cb->ds_binds[bpi][0]));
        slot = MAX_TRACKED_DS_BINDS - 1U;
    } else if (slot == cb->reset.ds_bind_count[bpi]) {
        cb->reset.ds_bind_count[bpi]++;
    }

    TrackedDescSetBind *r = &cb->ds_binds[bpi][slot];
    r->layout = layout;
    r->first_set = firstSet;
    r->set_count = cnt;
    for (uint32_t i = 0; i < cnt; ++i) {
        r->sets[i] = pDescriptorSets[i];
    }
    r->dyn_off_count = (pDynamicOffsets && dcnt > 0U) ? dcnt : 0U;
    for (uint32_t i = 0; i < r->dyn_off_count; ++i) {
        r->dyn_offs[i] = pDynamicOffsets[i];
    }
}

VKAPI_ATTR void VKAPI_CALL layer_vkCmdBindDescriptorSets(
    VkCommandBuffer commandBuffer,
    VkPipelineBindPoint pipelineBindPoint,
    VkPipelineLayout layout,
    uint32_t firstSet,
    uint32_t descriptorSetCount,
    const VkDescriptorSet *pDescriptorSets,
    uint32_t dynamicOffsetCount,
    const uint32_t *pDynamicOffsets)
{
    TrackedCommandBuffer *cb = layer_find_cmd_buf(commandBuffer);
    DeviceData *dev = cb ? cb->dev : layer_find_device(vk_dispatch_key(commandBuffer));
    if (!dev || !dev->vt.CmdBindDescriptorSets) {
        return;
    }

    record_ds_bind_state(cb, pipelineBindPoint, layout, firstSet, descriptorSetCount,
                         pDescriptorSets, dynamicOffsetCount, pDynamicOffsets);

    VkCommandBuffer dst = (cb && cb->active_downstream_cmd != VK_NULL_HANDLE)
                              ? cb->active_downstream_cmd
                              : commandBuffer;
    dev->vt.CmdBindDescriptorSets(
        dst, pipelineBindPoint, layout, firstSet, descriptorSetCount,
        pDescriptorSets, dynamicOffsetCount, pDynamicOffsets);
}

static void handle_bind_descriptor_sets2(
    VkCommandBuffer commandBuffer,
    const VkBindDescriptorSetsInfo *pInfo,
    bool prefer_khr)
{
    TrackedCommandBuffer *cb = layer_find_cmd_buf(commandBuffer);
    DeviceData *dev = cb ? cb->dev : layer_find_device(vk_dispatch_key(commandBuffer));
    if (!dev) {
        return;
    }

    if (pInfo) {
        if ((pInfo->stageFlags & VK_SHADER_STAGE_COMPUTE_BIT) != 0U) {
            record_ds_bind_state(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pInfo->layout,
                                 pInfo->firstSet, pInfo->descriptorSetCount, pInfo->pDescriptorSets,
                                 pInfo->dynamicOffsetCount, pInfo->pDynamicOffsets);
        }
        if ((pInfo->stageFlags & VK_SHADER_STAGE_ALL_GRAPHICS) != 0U) {
            record_ds_bind_state(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pInfo->layout,
                                 pInfo->firstSet, pInfo->descriptorSetCount, pInfo->pDescriptorSets,
                                 pInfo->dynamicOffsetCount, pInfo->pDynamicOffsets);
        }
        if ((pInfo->stageFlags & ~(VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_ALL_GRAPHICS)) != 0U &&
            cb && cb->level == VK_COMMAND_BUFFER_LEVEL_PRIMARY && !cb->reset.split_active) {
            cb->reset.has_unreplayable_state = true;
            if (__builtin_expect(!cb->state_dirty, 0)) {
                cb->state_dirty = true;
            }
        }
    }

    VkCommandBuffer dst = (cb && cb->active_downstream_cmd != VK_NULL_HANDLE)
                              ? cb->active_downstream_cmd
                              : commandBuffer;
    if (prefer_khr && dev->vt.CmdBindDescriptorSets2KHR) {
        dev->vt.CmdBindDescriptorSets2KHR(dst, pInfo);
    } else if (dev->vt.CmdBindDescriptorSets2) {
        dev->vt.CmdBindDescriptorSets2(dst, pInfo);
    } else if (dev->vt.CmdBindDescriptorSets2KHR) {
        dev->vt.CmdBindDescriptorSets2KHR(dst, pInfo);
    }
}

VKAPI_ATTR void VKAPI_CALL layer_vkCmdBindDescriptorSets2(
    VkCommandBuffer commandBuffer,
    const VkBindDescriptorSetsInfo *pBindDescriptorSetsInfo)
{
    handle_bind_descriptor_sets2(commandBuffer, pBindDescriptorSetsInfo, false);
}

VKAPI_ATTR void VKAPI_CALL layer_vkCmdBindDescriptorSets2KHR(
    VkCommandBuffer commandBuffer,
    const VkBindDescriptorSetsInfo *pBindDescriptorSetsInfo)
{
    handle_bind_descriptor_sets2(commandBuffer, pBindDescriptorSetsInfo, true);
}

static void shadow_push_descriptor_set(
    TrackedCommandBuffer *cb,
    VkPipelineBindPoint pipelineBindPoint,
    VkPipelineLayout layout,
    uint32_t set,
    uint32_t descriptorWriteCount,
    const VkWriteDescriptorSet *pDescriptorWrites)
{
    if (!cb || cb->level != VK_COMMAND_BUFFER_LEVEL_PRIMARY ||
        set >= MAX_TRACKED_SETS || !pDescriptorWrites || descriptorWriteCount == 0U) {
        return;
    }
    if (__builtin_expect(!cb->state_dirty, 0)) {
        cb->state_dirty = true;
    }
    uint32_t bpi = ds_bind_point_index(pipelineBindPoint);
    if (bpi >= 2U) {
        if (!cb->reset.split_active) {
            cb->reset.has_unreplayable_state = true;
        }
        return;
    }

    TrackedPushDescSet *pds = &cb->push_desc_sets[bpi][set];
    if (pds->valid && pds->layout != layout) {
        layer_reset_push_desc_set(pds);
    }
    pds->layout = layout;
    pds->valid = true;
    cb->has_push_desc_sets = true;

    for (uint32_t i = 0; i < descriptorWriteCount; ++i) {
        const VkWriteDescriptorSet *w = &pDescriptorWrites[i];
        if (w->descriptorCount == 0U) {
            continue;
        }

        TrackedPushDescKind kind = TRACKED_PUSH_DESC_NONE;
        switch (w->descriptorType) {
        case VK_DESCRIPTOR_TYPE_SAMPLER:
        case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
        case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
        case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
        case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
            if (w->pImageInfo) {
                kind = TRACKED_PUSH_DESC_IMAGE;
            }
            break;
        case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
        case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
        case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
        case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
            if (w->pBufferInfo) {
                kind = TRACKED_PUSH_DESC_BUFFER;
            }
            break;
        case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
        case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
            if (w->pTexelBufferView) {
                kind = TRACKED_PUSH_DESC_TEXEL;
            }
            break;
        default:
            break;
        }
        if (kind == TRACKED_PUSH_DESC_NONE) {
            if (!cb->reset.split_active) {
                cb->reset.has_unreplayable_state = true;
            }
            continue;
        }

        TrackedPushDescWrite copy;
        memset(&copy, 0, sizeof(copy));
        copy.write = *w;
        copy.write.pNext = NULL;
        copy.write.dstSet = VK_NULL_HANDLE;
        copy.write.pImageInfo = NULL;
        copy.write.pBufferInfo = NULL;
        copy.write.pTexelBufferView = NULL;
        copy.kind = (uint8_t)kind;

        if (kind == TRACKED_PUSH_DESC_IMAGE) {
            if (w->descriptorCount <= MAX_INLINE_PUSH_DESC_INFOS) {
                memcpy(copy.inline_img, w->pImageInfo,
                       (size_t)w->descriptorCount * sizeof(VkDescriptorImageInfo));
            } else {
                copy.image_infos = (VkDescriptorImageInfo *)malloc(
                    (size_t)w->descriptorCount * sizeof(VkDescriptorImageInfo));
                if (!copy.image_infos) {
                    continue;
                }
                memcpy(copy.image_infos, w->pImageInfo,
                       (size_t)w->descriptorCount * sizeof(VkDescriptorImageInfo));
            }
        } else if (kind == TRACKED_PUSH_DESC_BUFFER) {
            if (w->descriptorCount <= MAX_INLINE_PUSH_DESC_INFOS) {
                memcpy(copy.inline_buf, w->pBufferInfo,
                       (size_t)w->descriptorCount * sizeof(VkDescriptorBufferInfo));
            } else {
                copy.buffer_infos = (VkDescriptorBufferInfo *)malloc(
                    (size_t)w->descriptorCount * sizeof(VkDescriptorBufferInfo));
                if (!copy.buffer_infos) {
                    continue;
                }
                memcpy(copy.buffer_infos, w->pBufferInfo,
                       (size_t)w->descriptorCount * sizeof(VkDescriptorBufferInfo));
            }
        } else if (kind == TRACKED_PUSH_DESC_TEXEL) {
            if (w->descriptorCount <= MAX_INLINE_PUSH_DESC_INFOS) {
                memcpy(copy.inline_texel, w->pTexelBufferView,
                       (size_t)w->descriptorCount * sizeof(VkBufferView));
            } else {
                copy.texel_views = (VkBufferView *)malloc(
                    (size_t)w->descriptorCount * sizeof(VkBufferView));
                if (!copy.texel_views) {
                    continue;
                }
                memcpy(copy.texel_views, w->pTexelBufferView,
                       (size_t)w->descriptorCount * sizeof(VkBufferView));
            }
        }

        /* Update matching (dstBinding, dstArrayElement, descriptorCount) in place if present */
        uint32_t match_idx = UINT32_MAX;
        for (uint32_t j = 0; j < pds->write_count; ++j) {
            const VkWriteDescriptorSet *ew = &pds->writes[j].write;
            if (ew->dstBinding == w->dstBinding &&
                ew->dstArrayElement == w->dstArrayElement &&
                ew->descriptorCount == w->descriptorCount) {
                match_idx = j;
                break;
            }
        }
        if (match_idx != UINT32_MAX) {
            if (pds->writes[match_idx].image_infos) {
                free(pds->writes[match_idx].image_infos);
            }
            if (pds->writes[match_idx].buffer_infos) {
                free(pds->writes[match_idx].buffer_infos);
            }
            if (pds->writes[match_idx].texel_views) {
                free(pds->writes[match_idx].texel_views);
            }
            pds->writes[match_idx] = copy;
            continue;
        }

        if (pds->write_count == pds->write_cap) {
            uint32_t ncap = pds->write_cap ? (pds->write_cap * 2U) : 8U;
            TrackedPushDescWrite *nw = (TrackedPushDescWrite *)realloc(
                pds->writes, (size_t)ncap * sizeof(*nw));
            if (!nw) {
                free(copy.image_infos);
                free(copy.buffer_infos);
                free(copy.texel_views);
                continue;
            }
            pds->writes = nw;
            pds->write_cap = ncap;
            cb->has_push_desc_alloc = true;
        }
        pds->writes[pds->write_count++] = copy;
    }
}

static void handle_push_descriptor_set(
    VkCommandBuffer commandBuffer,
    VkPipelineBindPoint pipelineBindPoint,
    VkPipelineLayout layout,
    uint32_t set,
    uint32_t descriptorWriteCount,
    const VkWriteDescriptorSet *pDescriptorWrites,
    bool prefer_khr)
{
    TrackedCommandBuffer *cb = layer_find_cmd_buf(commandBuffer);
    DeviceData *dev = cb ? cb->dev : layer_find_device(vk_dispatch_key(commandBuffer));
    if (!dev) {
        return;
    }

    if (cb && cb->level == VK_COMMAND_BUFFER_LEVEL_PRIMARY &&
        set < MAX_TRACKED_SETS && pDescriptorWrites) {
        if (__builtin_expect(!cb->state_dirty, 0)) {
            cb->state_dirty = true;
        }
        if (pipelineBindPoint == VK_PIPELINE_BIND_POINT_COMPUTE) {
            if ((cb->reset.push_bindings_set_mask & (uint8_t)(1U << set)) == 0U) {
                cb->push_bindings_valid_mask[set] = 0U;
                cb->reset.push_bindings_set_mask |= (uint8_t)(1U << set);
            }
            for (uint32_t i = 0; i < descriptorWriteCount; ++i) {
                const VkWriteDescriptorSet *w = &pDescriptorWrites[i];
                if (w->dstBinding < MAX_TRACKED_BINDINGS && w->descriptorCount > 0U) {
                    apply_descriptor_write(cb->push_bindings[set], w);
                    cb->push_bindings_valid_mask[set] |= (uint16_t)(1U << w->dstBinding);
                }
            }
        }
        shadow_push_descriptor_set(
            cb, pipelineBindPoint, layout, set, descriptorWriteCount, pDescriptorWrites);
    }

    VkCommandBuffer dst = (cb && cb->active_downstream_cmd != VK_NULL_HANDLE)
                              ? cb->active_downstream_cmd
                              : commandBuffer;
    if (prefer_khr && dev->vt.CmdPushDescriptorSetKHR) {
        dev->vt.CmdPushDescriptorSetKHR(
            dst, pipelineBindPoint, layout, set, descriptorWriteCount, pDescriptorWrites);
    } else if (dev->vt.CmdPushDescriptorSet) {
        dev->vt.CmdPushDescriptorSet(
            dst, pipelineBindPoint, layout, set, descriptorWriteCount, pDescriptorWrites);
    } else if (dev->vt.CmdPushDescriptorSetKHR) {
        dev->vt.CmdPushDescriptorSetKHR(
            dst, pipelineBindPoint, layout, set, descriptorWriteCount, pDescriptorWrites);
    }
}

VKAPI_ATTR void VKAPI_CALL layer_vkCmdPushDescriptorSet(
    VkCommandBuffer commandBuffer,
    VkPipelineBindPoint pipelineBindPoint,
    VkPipelineLayout layout,
    uint32_t set,
    uint32_t descriptorWriteCount,
    const VkWriteDescriptorSet *pDescriptorWrites)
{
    handle_push_descriptor_set(
        commandBuffer, pipelineBindPoint, layout, set, descriptorWriteCount, pDescriptorWrites, false);
}

VKAPI_ATTR void VKAPI_CALL layer_vkCmdPushDescriptorSetKHR(
    VkCommandBuffer commandBuffer,
    VkPipelineBindPoint pipelineBindPoint,
    VkPipelineLayout layout,
    uint32_t set,
    uint32_t descriptorWriteCount,
    const VkWriteDescriptorSet *pDescriptorWrites)
{
    handle_push_descriptor_set(
        commandBuffer, pipelineBindPoint, layout, set, descriptorWriteCount, pDescriptorWrites, true);
}

static void shadow_push_bytes(
    TrackedCommandBuffer *cb,
    uint32_t offset,
    uint32_t size,
    const void *pValues)
{
    /* M6: Never track sentinel push constants on secondary command buffers */
    if (!cb || cb->level != VK_COMMAND_BUFFER_LEVEL_PRIMARY ||
        pValues == NULL || size == 0U || offset >= sizeof(cb->push_const_shadow)) {
        return;
    }
    if (__builtin_expect(!cb->state_dirty, 0)) {
        cb->state_dirty = true;
    }
    size_t copy_len = size;
    if ((size_t)offset + copy_len > sizeof(cb->push_const_shadow)) {
        copy_len = sizeof(cb->push_const_shadow) - (size_t)offset;
    }
    memcpy(cb->push_const_shadow + offset, pValues, copy_len);
    uint32_t end = offset + (uint32_t)copy_len;
    if (end > cb->reset.push_const_shadow_len) {
        cb->reset.push_const_shadow_len = end;
    }
}

static void shadow_push_constant_entry(
    TrackedCommandBuffer *cb,
    VkPipelineLayout layout,
    VkShaderStageFlags stageFlags,
    uint32_t offset,
    uint32_t size,
    const void *pValues)
{
    if (!cb || cb->level != VK_COMMAND_BUFFER_LEVEL_PRIMARY ||
        pValues == NULL || size == 0U || stageFlags == 0U) {
        return;
    }
    if (__builtin_expect(!cb->state_dirty, 0)) {
        cb->state_dirty = true;
    }
    uint32_t copy_len = (size > LAYER_PUSH_SHADOW_SIZE) ? LAYER_PUSH_SHADOW_SIZE : size;

    /* Fast path: common vkd3d pattern updates the most recent push constant range in place */
    if (cb->reset.push_const_entry_count > 0U) {
        TrackedPushConstantEntry *last = &cb->push_const_entries[cb->reset.push_const_entry_count - 1U];
        if (__builtin_expect(
                last->stage_flags == stageFlags && last->offset == offset && last->size == copy_len,
                1)) {
            last->layout = layout;
            memcpy(last->data, pValues, copy_len);
            return;
        }
    }

    /* Remove matching (stage_flags, offset, size) so the updated entry lands at tail in order */
    for (uint32_t i = 0; i < cb->reset.push_const_entry_count; ++i) {
        const TrackedPushConstantEntry *e = &cb->push_const_entries[i];
        if (e->stage_flags == stageFlags && e->offset == offset && e->size == copy_len) {
            if (i + 1U < cb->reset.push_const_entry_count) {
                memmove(&cb->push_const_entries[i], &cb->push_const_entries[i + 1U],
                        (size_t)(cb->reset.push_const_entry_count - i - 1U) * sizeof(cb->push_const_entries[0]));
            }
            cb->reset.push_const_entry_count--;
            break;
        }
    }

    if (cb->reset.push_const_entry_count >= MAX_TRACKED_PUSH_ENTRIES) {
        memmove(&cb->push_const_entries[0], &cb->push_const_entries[1],
                (size_t)(MAX_TRACKED_PUSH_ENTRIES - 1U) * sizeof(cb->push_const_entries[0]));
        cb->reset.push_const_entry_count = MAX_TRACKED_PUSH_ENTRIES - 1U;
    }

    TrackedPushConstantEntry *dst = &cb->push_const_entries[cb->reset.push_const_entry_count++];
    dst->layout = layout;
    dst->stage_flags = stageFlags;
    dst->offset = offset;
    dst->size = copy_len;
    memcpy(dst->data, pValues, copy_len);
}

static void shadow_push_data_entry(
    TrackedCommandBuffer *cb,
    const VkPushDataInfoEXT *pPushDataInfo)
{
    if (!cb || cb->level != VK_COMMAND_BUFFER_LEVEL_PRIMARY ||
        !pPushDataInfo || !pPushDataInfo->data.address || pPushDataInfo->data.size == 0U) {
        return;
    }
    if (__builtin_expect(!cb->state_dirty, 0)) {
        cb->state_dirty = true;
    }
    uint32_t copy_len = (pPushDataInfo->data.size > (size_t)LAYER_PUSH_SHADOW_SIZE)
                            ? LAYER_PUSH_SHADOW_SIZE
                            : (uint32_t)pPushDataInfo->data.size;
    uint32_t offset = pPushDataInfo->offset;

    for (uint32_t i = 0; i < cb->reset.push_data_entry_count; ++i) {
        if (cb->push_data_entries[i].offset == offset &&
            cb->push_data_entries[i].size == copy_len) {
            if (i + 1U < cb->reset.push_data_entry_count) {
                memmove(&cb->push_data_entries[i], &cb->push_data_entries[i + 1U],
                        (size_t)(cb->reset.push_data_entry_count - i - 1U) * sizeof(cb->push_data_entries[0]));
            }
            cb->reset.push_data_entry_count--;
            break;
        }
    }

    if (cb->reset.push_data_entry_count >= MAX_TRACKED_PUSH_DATA_ENTRIES) {
        memmove(&cb->push_data_entries[0], &cb->push_data_entries[1],
                (size_t)(MAX_TRACKED_PUSH_DATA_ENTRIES - 1U) * sizeof(cb->push_data_entries[0]));
        cb->reset.push_data_entry_count = MAX_TRACKED_PUSH_DATA_ENTRIES - 1U;
    }

    TrackedPushDataEntry *dst = &cb->push_data_entries[cb->reset.push_data_entry_count++];
    dst->sType = pPushDataInfo->sType;
    dst->offset = offset;
    dst->size = copy_len;
    memcpy(dst->data, pPushDataInfo->data.address, copy_len);
}

VKAPI_ATTR void VKAPI_CALL layer_vkCmdPushConstants(
    VkCommandBuffer commandBuffer,
    VkPipelineLayout layout,
    VkShaderStageFlags stageFlags,
    uint32_t offset,
    uint32_t size,
    const void *pValues)
{
    TrackedCommandBuffer *cb = layer_find_cmd_buf(commandBuffer);
    DeviceData *dev = cb ? cb->dev : layer_find_device(vk_dispatch_key(commandBuffer));
    if (!dev || !dev->vt.CmdPushConstants) {
        return;
    }

    shadow_push_constant_entry(cb, layout, stageFlags, offset, size, pValues);
    if ((stageFlags & VK_SHADER_STAGE_COMPUTE_BIT) != 0U) {
        shadow_push_bytes(cb, offset, size, pValues);
    }

    VkCommandBuffer dst = (cb && cb->active_downstream_cmd != VK_NULL_HANDLE)
                              ? cb->active_downstream_cmd
                              : commandBuffer;
    dev->vt.CmdPushConstants(dst, layout, stageFlags, offset, size, pValues);
}

VKAPI_ATTR void VKAPI_CALL layer_vkCmdPushConstants2(
    VkCommandBuffer commandBuffer,
    const VkPushConstantsInfo *pPushConstantsInfo)
{
    TrackedCommandBuffer *cb = layer_find_cmd_buf(commandBuffer);
    DeviceData *dev = cb ? cb->dev : layer_find_device(vk_dispatch_key(commandBuffer));
    if (!dev) {
        return;
    }

    if (pPushConstantsInfo) {
        shadow_push_constant_entry(
            cb, pPushConstantsInfo->layout, pPushConstantsInfo->stageFlags,
            pPushConstantsInfo->offset, pPushConstantsInfo->size, pPushConstantsInfo->pValues);
        if ((pPushConstantsInfo->stageFlags & VK_SHADER_STAGE_COMPUTE_BIT) != 0U) {
            shadow_push_bytes(cb, pPushConstantsInfo->offset, pPushConstantsInfo->size,
                              pPushConstantsInfo->pValues);
        }
    }

    VkCommandBuffer dst = (cb && cb->active_downstream_cmd != VK_NULL_HANDLE)
                              ? cb->active_downstream_cmd
                              : commandBuffer;
    if (dev->vt.CmdPushConstants2) {
        dev->vt.CmdPushConstants2(dst, pPushConstantsInfo);
    } else if (dev->vt.CmdPushConstants2KHR) {
        dev->vt.CmdPushConstants2KHR(dst, pPushConstantsInfo);
    }
}

VKAPI_ATTR void VKAPI_CALL layer_vkCmdPushConstants2KHR(
    VkCommandBuffer commandBuffer,
    const VkPushConstantsInfo *pPushConstantsInfo)
{
    TrackedCommandBuffer *cb = layer_find_cmd_buf(commandBuffer);
    DeviceData *dev = cb ? cb->dev : layer_find_device(vk_dispatch_key(commandBuffer));
    if (!dev) {
        return;
    }

    if (pPushConstantsInfo) {
        shadow_push_constant_entry(
            cb, pPushConstantsInfo->layout, pPushConstantsInfo->stageFlags,
            pPushConstantsInfo->offset, pPushConstantsInfo->size, pPushConstantsInfo->pValues);
        if ((pPushConstantsInfo->stageFlags & VK_SHADER_STAGE_COMPUTE_BIT) != 0U) {
            shadow_push_bytes(cb, pPushConstantsInfo->offset, pPushConstantsInfo->size,
                              pPushConstantsInfo->pValues);
        }
    }

    VkCommandBuffer dst = (cb && cb->active_downstream_cmd != VK_NULL_HANDLE)
                              ? cb->active_downstream_cmd
                              : commandBuffer;
    if (dev->vt.CmdPushConstants2KHR) {
        dev->vt.CmdPushConstants2KHR(dst, pPushConstantsInfo);
    } else if (dev->vt.CmdPushConstants2) {
        dev->vt.CmdPushConstants2(dst, pPushConstantsInfo);
    }
}

VKAPI_ATTR void VKAPI_CALL layer_vkCmdPushDataEXT(
    VkCommandBuffer commandBuffer,
    const VkPushDataInfoEXT *pPushDataInfo)
{
    TrackedCommandBuffer *cb = layer_find_cmd_buf(commandBuffer);
    DeviceData *dev = cb ? cb->dev : layer_find_device(vk_dispatch_key(commandBuffer));
    if (!dev) {
        return;
    }

    if (pPushDataInfo && pPushDataInfo->data.address != NULL && pPushDataInfo->data.size > 0U) {
        shadow_push_data_entry(cb, pPushDataInfo);
        uint32_t sz = (pPushDataInfo->data.size > (size_t)LAYER_PUSH_SHADOW_SIZE)
                          ? LAYER_PUSH_SHADOW_SIZE
                          : (uint32_t)pPushDataInfo->data.size;
        shadow_push_bytes(cb, pPushDataInfo->offset, sz, pPushDataInfo->data.address);
    }

    VkCommandBuffer dst = (cb && cb->active_downstream_cmd != VK_NULL_HANDLE)
                              ? cb->active_downstream_cmd
                              : commandBuffer;
    if (dev->vt.CmdPushDataEXT) {
        dev->vt.CmdPushDataEXT(dst, pPushDataInfo);
    }
}

/*
 * Scan the 256-byte push-constant shadow at every 4-byte-aligned offset for a
 * valid Fsr4AneSentinelHeader ('FSR4'+'ANE1' + FNV-1a checksum) and an optional
 * Fsr4AneVkHandlesExt ('HNDL' + FNV-1a checksum).
 */
static bool scan_push_shadow(
    const TrackedCommandBuffer *cb,
    Fsr4AneSentinelHeader *out_hdr,
    Fsr4AneGeometry *out_geom,
    bool *out_has_ext,
    Fsr4AneVkHandlesExt *out_ext,
    uint32_t *out_hdr_off)
{
    *out_has_ext = false;
    if (!cb || cb->reset.push_const_shadow_len < sizeof(Fsr4AneSentinelHeader)) {
        return false;
    }

    uint32_t len = cb->reset.push_const_shadow_len;
    if (len > sizeof(cb->push_const_shadow)) {
        len = (uint32_t)sizeof(cb->push_const_shadow);
    }

    bool found_hdr = false;
    uint32_t hdr_off = 0U;

    for (uint32_t off = 0U; off + sizeof(Fsr4AneSentinelHeader) <= len; off += 4U) {
        uint32_t m0 = 0U;
        uint32_t m1 = 0U;
        memcpy(&m0, cb->push_const_shadow + off, sizeof(m0));
        memcpy(&m1, cb->push_const_shadow + off + 4U, sizeof(m1));
        if (m0 != FSR4_ANE_MAGIC || m1 != FSR4_ANE_MAGIC_EX) {
            continue;
        }
        Fsr4AneSentinelHeader cand;
        memcpy(&cand, cb->push_const_shadow + off, sizeof(cand));
        if (fsr4_ane_validate_header(&cand, out_geom)) {
            *out_hdr = cand;
            hdr_off = off;
            found_hdr = true;
            break;
        }
        layer_log_warn("Rejected malformed FSR4-ANE sentinel header at push offset %u", off);
    }

    if (!found_hdr) {
        return false;
    }
    if (out_hdr_off) {
        *out_hdr_off = hdr_off;
    }

    /* L1: Require 'HNDL' to immediately follow the 64-byte header (contiguous 160B block) */
    uint32_t adj_off = hdr_off + (uint32_t)sizeof(Fsr4AneSentinelHeader);
    if (adj_off + sizeof(Fsr4AneVkHandlesExt) <= len) {
        uint32_t em = 0U;
        memcpy(&em, cb->push_const_shadow + adj_off, sizeof(em));
        if (em == FSR4_ANE_EXT_MAGIC) {
            Fsr4AneVkHandlesExt ext_cand;
            memcpy(&ext_cand, cb->push_const_shadow + adj_off, sizeof(ext_cand));
            if (fsr4_ane_validate_handles_ext(&ext_cand)) {
                *out_ext = ext_cand;
                *out_has_ext = true;
                return true;
            }
        }
    }

    return true;
}

static const TrackedBinding *lookup_binding_rdlocked(
    DeviceData *dev, const TrackedCommandBuffer *cb, uint8_t set_idx, uint8_t bind_idx)
{
    if (set_idx >= MAX_TRACKED_SETS || bind_idx >= MAX_TRACKED_BINDINGS) {
        return NULL;
    }
    if ((cb->reset.push_bindings_set_mask & (uint8_t)(1U << set_idx)) != 0U &&
        (cb->push_bindings_valid_mask[set_idx] & (uint16_t)(1U << bind_idx)) != 0U &&
        cb->push_bindings[set_idx][bind_idx].valid) {
        return &cb->push_bindings[set_idx][bind_idx];
    }
    if ((cb->reset.bound_sets_mask & (uint8_t)(1U << set_idx)) == 0U) {
        return NULL;
    }
    VkDescriptorSet set = cb->bound_sets[set_idx];
    if (set == VK_NULL_HANDLE) {
        return NULL;
    }
    TrackedDescriptorSet *ds = layer_find_desc_set_locked(dev, set);
    if (!ds || !ds->bindings[bind_idx].valid) {
        return NULL;
    }
    return &ds->bindings[bind_idx];
}

/*
 * M3: Only resolve native-Vulkan StatusBuf from the explicit protocol slot
 * (out_set, out_binding_base + 4) when the sentinel's descriptor set bindings
 * match (never guess an arbitrary 16-byte pushed storage buffer).
 */
static void find_status_buffer_rdlocked(
    DeviceData *dev,
    const TrackedCommandBuffer *cb,
    const Fsr4AneSentinelHeader *hdr,
    VkBuffer *out_buf,
    VkDeviceSize *out_off,
    VkDeviceSize *out_range)
{
    *out_buf = VK_NULL_HANDLE;
    *out_off = 0;
    *out_range = 0;

    if ((uint32_t)hdr->out_binding_base + 4U >= MAX_TRACKED_BINDINGS) {
        return;
    }
    const TrackedBinding *in0 =
        lookup_binding_rdlocked(dev, cb, hdr->in_set, hdr->in_binding_base);
    const TrackedBinding *out0 =
        lookup_binding_rdlocked(dev, cb, hdr->out_set, hdr->out_binding_base);
    if (!in0 || !out0) {
        return;
    }
    const TrackedBinding *tb =
        lookup_binding_rdlocked(dev, cb, hdr->out_set, (uint8_t)(hdr->out_binding_base + 4U));
    if (tb && tb->type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER && tb->buffer != VK_NULL_HANDLE) {
        *out_buf = tb->buffer;
        *out_off = tb->offset;
        *out_range = tb->range;
    }
}

static bool extract_bound_resources_rdlocked(
    DeviceData *dev,
    const TrackedCommandBuffer *cb,
    const Fsr4AneSentinelHeader *hdr,
    Fsr4AneBoundResources *out_res)
{
    memset(out_res, 0, sizeof(*out_res));
    out_res->input_is_buffer = (hdr->flags & FSR4_ANE_FLAG_INPUT_IS_BUFFER) != 0U;
    out_res->output_is_buffer = (hdr->flags & FSR4_ANE_FLAG_OUTPUT_IS_BUFFER) != 0U;

    const TrackedBinding *in0 =
        lookup_binding_rdlocked(dev, cb, hdr->in_set, hdr->in_binding_base);
    if (!in0) {
        return false;
    }
    if (out_res->input_is_buffer) {
        if (in0->buffer == VK_NULL_HANDLE) {
            return false;
        }
        out_res->in_buffer = in0->buffer;
        out_res->in_offset = in0->offset;
        out_res->in_range = in0->range;
    } else {
        if (in0->image_view == VK_NULL_HANDLE) {
            return false;
        }
        out_res->in_is_storage_image = (in0->type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        out_res->in_views[0] = in0->image_view;
        out_res->in_layouts[0] = in0->image_layout;
        if (hdr->in_channels > 4U) {
            const TrackedBinding *in1 =
                lookup_binding_rdlocked(dev, cb, hdr->in_set, (uint8_t)(hdr->in_binding_base + 1U));
            if (!in1 || in1->image_view == VK_NULL_HANDLE) {
                return false;
            }
            out_res->in_views[1] = in1->image_view;
            out_res->in_layouts[1] = in1->image_layout;
        }
    }

    const TrackedBinding *out0 =
        lookup_binding_rdlocked(dev, cb, hdr->out_set, hdr->out_binding_base);
    if (!out0) {
        return false;
    }
    if (out_res->output_is_buffer) {
        if (out0->buffer == VK_NULL_HANDLE) {
            return false;
        }
        out_res->out_buffer = out0->buffer;
        out_res->out_offset = out0->offset;
        out_res->out_range = out0->range;
    } else {
        if (out0->image_view == VK_NULL_HANDLE) {
            return false;
        }
        out_res->out_views[0] = out0->image_view;
        out_res->out_layouts[0] = out0->image_layout;
        if (hdr->out_channels > 4U) {
            const TrackedBinding *out1 =
                lookup_binding_rdlocked(dev, cb, hdr->out_set, (uint8_t)(hdr->out_binding_base + 1U));
            if (!out1 || out1->image_view == VK_NULL_HANDLE) {
                return false;
            }
            out_res->out_views[1] = out1->image_view;
            out_res->out_layouts[1] = out1->image_layout;
        }
    }

    find_status_buffer_rdlocked(
        dev, cb, hdr, &out_res->status_buffer, &out_res->status_offset, &out_res->status_range);
    return true;
}

static void resolve_status_buffer(
    DeviceData *dev,
    const TrackedCommandBuffer *cb,
    const Fsr4AneSentinelHeader *hdr,
    bool has_ext,
    const Fsr4AneVkHandlesExt *ext,
    VkBuffer *out_buf,
    VkDeviceSize *out_off,
    VkDeviceSize *out_range)
{
    *out_buf = VK_NULL_HANDLE;
    *out_off = 0;
    *out_range = 0;

    if (has_ext && ext && ext->status_vk_buffer != 0ULL) {
        *out_buf = (VkBuffer)(uintptr_t)ext->status_vk_buffer;
        *out_off = (VkDeviceSize)ext->status_vk_offset;
        *out_range = 16U;
        return;
    }

    pthread_rwlock_rdlock(&dev->desc_lock);
    find_status_buffer_rdlocked(dev, cb, hdr, out_buf, out_off, out_range);
    pthread_rwlock_unlock(&dev->desc_lock);
}

static void emit_status_fill_and_barrier(
    DeviceData *dev,
    VkCommandBuffer commandBuffer,
    VkBuffer status_buf,
    VkDeviceSize status_off,
    VkDeviceSize status_range,
    uint32_t word,
    uint32_t cap_bits,
    uint32_t frame_index,
    uint32_t checksum)
{
    if (status_buf == VK_NULL_HANDLE || !dev->vt.CmdFillBuffer) {
        return;
    }
    bool full_status = (status_range == 0U || status_range == VK_WHOLE_SIZE || status_range >= 16U);
    if (full_status) {
        dev->vt.CmdFillBuffer(commandBuffer, status_buf, status_off + 4U, 4U, cap_bits);
        dev->vt.CmdFillBuffer(commandBuffer, status_buf, status_off + 8U, 4U, frame_index);
        dev->vt.CmdFillBuffer(commandBuffer, status_buf, status_off + 12U, 4U, checksum);
    }
    dev->vt.CmdFillBuffer(commandBuffer, status_buf, status_off, 4U, word);
    if (dev->vt.CmdPipelineBarrier) {
        VkMemoryBarrier mb;
        memset(&mb, 0, sizeof(mb));
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        dev->vt.CmdPipelineBarrier(
            commandBuffer,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
            0, 1U, &mb, 0, NULL, 0, NULL);
    }
}

/* M2: Resolve per-slot VkFormat with TrackedImage fallback */
static VkFormat resolve_direct_image_format(
    DeviceData *dev,
    VkImage img,
    uint32_t packed_fmt,
    bool per_slot,
    uint32_t slot)
{
    if (per_slot) {
        uint32_t f = (slot == 0U) ? (packed_fmt & 0xFFFFU) : ((packed_fmt >> 16) & 0xFFFFU);
        return (f != 0U) ? (VkFormat)f : VK_FORMAT_UNDEFINED;
    }
    if (packed_fmt == 0U) {
        return VK_FORMAT_UNDEFINED;
    }
    if (slot == 0U) {
        return (VkFormat)packed_fmt;
    }
    /* Slot 1 without per-slot packing: prefer TrackedImage's own format if distinct */
    VkFormat tracked_fmt = VK_FORMAT_UNDEFINED;
    (void)layer_lookup_image_info(dev, img, &tracked_fmt, NULL);
    return (tracked_fmt != VK_FORMAT_UNDEFINED) ? tracked_fmt : (VkFormat)packed_fmt;
}

/* M1: Direct-handle DX12 UAV-capable ML tensors live in VK_IMAGE_LAYOUT_GENERAL */
static VkImageLayout resolve_direct_input_layout(
    DeviceData *dev,
    VkImage img,
    uint16_t ext_flags)
{
    if ((ext_flags & FSR4_ANE_EXT_FLAG_IN_LAYOUT_SHADER_READ) != 0U) {
        VkImageUsageFlags usage = 0U;
        if (!layer_lookup_image_info(dev, img, NULL, &usage) ||
            (usage & VK_IMAGE_USAGE_STORAGE_BIT) == 0U) {
            return VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        }
    }
    return VK_IMAGE_LAYOUT_GENERAL;
}

/*
 * Resolve direct native Vulkan handles from Fsr4AneVkHandlesExt ('HNDL').
 * Returns false if direct handles are absent/zeroed so caller falls back to
 * native Vulkan descriptor-set tracking seamlessly.
 */
static bool resolve_handles_ext_resources(
    DeviceData *dev,
    const TrackedCommandBuffer *cb,
    const Fsr4AneSentinelHeader *hdr,
    const Fsr4AneVkHandlesExt *ext,
    Fsr4AneBoundResources *out_res)
{
    if (!dev || !hdr || !ext ||
        ext->in_vk_images[0] == 0ULL || ext->out_vk_images[0] == 0ULL) {
        return false;
    }

    memset(out_res, 0, sizeof(*out_res));
    out_res->input_is_buffer =
        ((hdr->flags & FSR4_ANE_FLAG_INPUT_IS_BUFFER) != 0U) ||
        ((ext->flags & FSR4_ANE_EXT_FLAG_IN_IS_BUFFER) != 0U);
    out_res->output_is_buffer =
        ((hdr->flags & FSR4_ANE_FLAG_OUTPUT_IS_BUFFER) != 0U) ||
        ((ext->flags & FSR4_ANE_EXT_FLAG_OUT_IS_BUFFER) != 0U);
    bool per_slot = (ext->flags & FSR4_ANE_EXT_FLAG_PER_SLOT_FORMATS) != 0U;

    if (out_res->input_is_buffer) {
        out_res->in_buffer = (VkBuffer)(uintptr_t)ext->in_vk_images[0];
        out_res->in_offset = (VkDeviceSize)ext->in_vk_images[1];
        out_res->in_range = (ext->in_vk_images[2] != 0ULL)
                                ? (VkDeviceSize)ext->in_vk_images[2]
                                : VK_WHOLE_SIZE;
    } else {
        VkImage img0 = (VkImage)(uintptr_t)ext->in_vk_images[0];
        VkFormat fmt0 = resolve_direct_image_format(dev, img0, ext->in_vk_format, per_slot, 0U);
        out_res->in_views[0] = layer_get_or_create_cached_image_view(dev, img0, fmt0);
        out_res->in_layouts[0] = resolve_direct_input_layout(dev, img0, ext->flags);
        if (out_res->in_views[0] == VK_NULL_HANDLE) {
            return false;
        }
        if (hdr->in_channels > 4U) {
            if (ext->in_vk_images[1] == 0ULL) {
                return false;
            }
            VkImage img1 = (VkImage)(uintptr_t)ext->in_vk_images[1];
            VkFormat fmt1 = resolve_direct_image_format(dev, img1, ext->in_vk_format, per_slot, 1U);
            out_res->in_views[1] = layer_get_or_create_cached_image_view(dev, img1, fmt1);
            out_res->in_layouts[1] = resolve_direct_input_layout(dev, img1, ext->flags);
            if (out_res->in_views[1] == VK_NULL_HANDLE) {
                return false;
            }
        }
    }

    if (out_res->output_is_buffer) {
        out_res->out_buffer = (VkBuffer)(uintptr_t)ext->out_vk_images[0];
        out_res->out_offset = (VkDeviceSize)ext->out_vk_images[1];
        out_res->out_range = (ext->out_vk_images[2] != 0ULL)
                                 ? (VkDeviceSize)ext->out_vk_images[2]
                                 : VK_WHOLE_SIZE;
    } else {
        VkImage img0 = (VkImage)(uintptr_t)ext->out_vk_images[0];
        VkFormat fmt0 = resolve_direct_image_format(dev, img0, ext->out_vk_format, per_slot, 0U);
        out_res->out_views[0] = layer_get_or_create_cached_image_view(dev, img0, fmt0);
        out_res->out_layouts[0] = VK_IMAGE_LAYOUT_GENERAL;
        if (out_res->out_views[0] == VK_NULL_HANDLE) {
            return false;
        }
        if (hdr->out_channels > 4U) {
            if (ext->out_vk_images[1] == 0ULL) {
                return false;
            }
            VkImage img1 = (VkImage)(uintptr_t)ext->out_vk_images[1];
            VkFormat fmt1 = resolve_direct_image_format(dev, img1, ext->out_vk_format, per_slot, 1U);
            out_res->out_views[1] = layer_get_or_create_cached_image_view(dev, img1, fmt1);
            out_res->out_layouts[1] = VK_IMAGE_LAYOUT_GENERAL;
            if (out_res->out_views[1] == VK_NULL_HANDLE) {
                return false;
            }
        }
    }

    resolve_status_buffer(
        dev, cb, hdr, true, ext,
        &out_res->status_buffer, &out_res->status_offset, &out_res->status_range);
    return true;
}

VKAPI_ATTR void VKAPI_CALL layer_vkCmdDispatch(
    VkCommandBuffer commandBuffer,
    uint32_t groupCountX,
    uint32_t groupCountY,
    uint32_t groupCountZ)
{
    TrackedCommandBuffer *cb = layer_find_cmd_buf(commandBuffer);
    DeviceData *dev = cb ? cb->dev : layer_find_device(vk_dispatch_key(commandBuffer));
    if (!dev || !dev->vt.CmdDispatch) {
        return;
    }

    /* M6: Pass through immediately for secondary command buffers */
    if (!cb || cb->level == VK_COMMAND_BUFFER_LEVEL_SECONDARY) {
        dev->vt.CmdDispatch(commandBuffer, groupCountX, groupCountY, groupCountZ);
        return;
    }
    if (__builtin_expect(!cb->state_dirty, 0)) {
        cb->state_dirty = true;
    }

    VkCommandBuffer dst = (cb->active_downstream_cmd != VK_NULL_HANDLE)
                              ? cb->active_downstream_cmd
                              : commandBuffer;

    if (groupCountX != 1U || groupCountY != 1U || groupCountZ != 1U) {
        if (!cb->reset.split_active && !cb->reset.has_sentinel && !cb->reset.prepass_intercepted &&
            dev->cmat_prepass_enabled &&
            !atomic_load_explicit(&dev->ane.session_quarantined, memory_order_acquire) &&
            cb->reset.bound_pipelines[1] != VK_NULL_HANDLE &&
            groupCountZ == 1U && dev->vt.CmdBindPipeline) {
            VkPipeline orig_pipe = cb->reset.bound_pipelines[1];
            TrackedCompanionKind ckind = TRACKED_COMPANION_NONE;
            VkPipeline fast_pipe = VK_NULL_HANDLE;
            uint32_t pre_cnt = atomic_load_explicit(&dev->prepass_pipe_count, memory_order_acquire);
            if (__builtin_expect(pre_cnt > 0U, 0)) {
                uintptr_t fast_orig = (pre_cnt == 1U)
                    ? atomic_load_explicit(&dev->fast_prepass_orig_pipe, memory_order_acquire)
                    : 0U;
                if (fast_orig == 0U || fast_orig == (uintptr_t)orig_pipe) {
                    pthread_rwlock_rdlock(&dev->handle_lock);
                    fast_pipe = layer_find_postpass_fast_pipeline_locked(dev, orig_pipe, &ckind);
                    pthread_rwlock_unlock(&dev->handle_lock);
                }
            }
            if (fast_pipe != VK_NULL_HANDLE && ckind == TRACKED_COMPANION_PREPASS_FP8) {
                cb->reset.saw_prepass_pipeline = true;
                uint32_t pre_w = 0U, pre_h = 0U;
                if (vk_hybrid_try_prepare_prepass_cmd(
                        dev, dst, groupCountX, groupCountY, &pre_w, &pre_h)) {
                    dev->vt.CmdBindPipeline(dst, VK_PIPELINE_BIND_POINT_COMPUTE, fast_pipe);
                    dev->vt.CmdDispatch(dst, groupCountX, groupCountY, groupCountZ);
                    dev->vt.CmdBindPipeline(dst, VK_PIPELINE_BIND_POINT_COMPUTE, orig_pipe);
                    cb->reset.prepass_intercepted = true;
                    cb->reset.prepass_s1_w = pre_w;
                    cb->reset.prepass_s1_h = pre_h;
                    cb->reset.has_prior_cmds = true;
                    static _Atomic uint32_t logged_pre_intercept = 0U;
                    if (atomic_exchange(&logged_pre_intercept, 1U) == 0U) {
                        layer_log_info("Intercepted FSR4 3-scale FP8 WMMA prepass dispatch (%ux%u, s1=%ux%u)",
                                       groupCountX, groupCountY, pre_w, pre_h);
                    }
                    return;
                }
            }
        }
        if (cb->reset.split_active) {
            cb->reset.split_post_has_cmds = true;
            if (cb->reset.has_sentinel && !cb->reset.postpass_intercepted &&
                (cb->sentinel_hdr.flags & FSR4_ANE_FLAG_SCRATCH_POST_STEM) != 0U &&
                dev->cmat_postpass_enabled &&
                cb->reset.bound_pipelines[1] != VK_NULL_HANDLE &&
                groupCountZ == 1U && dev->vt.CmdBindPipeline) {
                VkPipeline orig_pipe = cb->reset.bound_pipelines[1];
                TrackedCompanionKind ckind = TRACKED_COMPANION_NONE;
                VkPipeline fast_pipe = VK_NULL_HANDLE;
                if (atomic_load_explicit(&dev->postpass_pipe_count, memory_order_acquire) > 0U) {
                    pthread_rwlock_rdlock(&dev->handle_lock);
                    fast_pipe = layer_find_postpass_fast_pipeline_locked(
                        dev, orig_pipe, &ckind);
                    pthread_rwlock_unlock(&dev->handle_lock);
                }
                if (fast_pipe != VK_NULL_HANDLE &&
                    (ckind == TRACKED_COMPANION_POSTPASS_INT8 ||
                     ckind == TRACKED_COMPANION_POSTPASS_FP8)) {
                    bool fast_is_fp8 = (ckind == TRACKED_COMPANION_POSTPASS_FP8);
                    uint32_t s1_w = (cb->sentinel_hdr.width + 1U) / 2U;
                    uint32_t s1_h = (cb->sentinel_hdr.height + 1U) / 2U;
                    uint32_t s1_h_even = cb->sentinel_hdr.height / 2U;
                    bool dims_ok = false;
                    if (s1_w > 0U && s1_h > 0U) {
                        if (fast_is_fp8) {
                            /* FP8 WMMA postpass: LocalSize 32x1x1 covers 64x2 output px = 32x1 S1 px */
                            uint32_t exp_gx = (s1_w + 31U) / 32U;
                            dims_ok = (groupCountX == exp_gx) &&
                                      (groupCountY == s1_h || groupCountY == s1_h_even);
                        } else {
                            /* INT8 postpass: LocalSize 256x1x1 covers 32x32 output px = 16x16 S1 px */
                            uint32_t exp_gx = (s1_w + 15U) / 16U;
                            uint32_t exp_gy = (s1_h + 15U) / 16U;
                            uint32_t exp_gy_even = (s1_h_even + 15U) / 16U;
                            dims_ok = (groupCountX == exp_gx) &&
                                      (groupCountY == exp_gy || groupCountY == exp_gy_even);
                        }
                    }
                    if (dims_ok &&
                        vk_hybrid_ensure_postpass_head_ready(dev, &cb->sentinel_hdr, s1_w, s1_h)) {
                        dev->vt.CmdBindPipeline(dst, VK_PIPELINE_BIND_POINT_COMPUTE, fast_pipe);
                        dev->vt.CmdDispatch(dst, groupCountX, groupCountY, groupCountZ);
                        dev->vt.CmdBindPipeline(dst, VK_PIPELINE_BIND_POINT_COMPUTE, orig_pipe);
                        cb->reset.postpass_intercepted = true;
                        cb->reset.has_prior_cmds = true;
                        static _Atomic uint32_t logged_intercept = 0U;
                        if (atomic_exchange(&logged_intercept, 1U) == 0U) {
                            layer_log_info("Intercepted FSR4 3-scale %s postpass dispatch (%ux%u, s1=%ux%u)",
                                           fast_is_fp8 ? "FP8 WMMA" : "INT8",
                                           groupCountX, groupCountY, s1_w, s1_h);
                        }
                        return;
                    }
                }
            }
        } else if (cb->reset.has_sentinel) {
            cb->reset.after_sentinel = true;
        }
        cb->reset.has_prior_cmds = true;
        dev->vt.CmdDispatch(dst, groupCountX, groupCountY, groupCountZ);
        return;
    }

    Fsr4AneSentinelHeader hdr;
    Fsr4AneGeometry geom;
    Fsr4AneVkHandlesExt ext;
    bool has_ext = false;
    uint32_t hdr_off = 0U;
    if (!scan_push_shadow(cb, &hdr, &geom, &has_ext, &ext, &hdr_off)) {
        if (cb->reset.split_active) {
            cb->reset.split_post_has_cmds = true;
        } else if (cb->reset.has_sentinel) {
            cb->reset.after_sentinel = true;
        }
        cb->reset.has_prior_cmds = true;
        dev->vt.CmdDispatch(dst, groupCountX, groupCountY, groupCountZ);
        return;
    }

    /* L1: Wipe BOTH 8-byte header magic AND 4-byte 'HNDL' magic after consumption */
    memset(cb->push_const_shadow + hdr_off, 0, 8U);
    if (has_ext) {
        uint32_t adj_off = hdr_off + (uint32_t)sizeof(Fsr4AneSentinelHeader);
        if (adj_off + 4U <= sizeof(cb->push_const_shadow)) {
            memset(cb->push_const_shadow + adj_off, 0, 4U);
        }
    }

    bool quarantined = atomic_load_explicit(&dev->ane.session_quarantined, memory_order_acquire);
    bool is_probe = (hdr.flags & FSR4_ANE_FLAG_PROBE_ONLY) != 0U;
    bool can_gpu_only = (is_probe || quarantined || !dev->interop_ready)
                            ? vk_hybrid_can_run_gpu_only(dev, &hdr)
                            : false;
    uint32_t cap_bits = is_probe ? vk_hybrid_capability_bits(dev) : 0U;

    /* Probe-only handshake from OptiScaler / client: acknowledge with H1 + capability bitmask */
    if (is_probe) {
        VkBuffer status_buf = VK_NULL_HANDLE;
        VkDeviceSize status_off = 0;
        VkDeviceSize status_range = 0;
        resolve_status_buffer(dev, cb, &hdr, has_ext, &ext, &status_buf, &status_off, &status_range);
        if (cb->reset.split_active) {
            cb->reset.split_post_has_cmds = true;
        }
        if ((hdr.flags & FSR4_ANE_FLAG_MLFI_STAGE) != 0U) {
            bool mlfi_q = atomic_load_explicit(&dev->mlfi.quarantined, memory_order_acquire);
            if (mlfi_q && status_buf != VK_NULL_HANDLE && dev->vt.CmdFillBuffer) {
                emit_status_fill_and_barrier(
                    dev, dst, status_buf, status_off, status_range,
                    FSR4_STATUS_WORD_QUARANTINED, FSR4_ANE_CAP_NONE,
                    hdr.frame_index, hdr.checksum);
                return;
            }
            if (dev->interop_ready && !mlfi_q &&
                vk_mlfi_prepare_stage(dev, &hdr, &geom) &&
                status_buf != VK_NULL_HANDLE && dev->vt.CmdFillBuffer) {
                emit_status_fill_and_barrier(
                    dev, dst, status_buf, status_off, status_range,
                    FSR4_STATUS_WORD_LAYER_ACK, FSR4_ANE_CAP_MID_CMDBUF_SPLIT,
                    hdr.frame_index, hdr.checksum);
                return;
            }
            dev->vt.CmdDispatch(dst, groupCountX, groupCountY, groupCountZ);
            return;
        }
        if (((dev->interop_ready && !quarantined) || can_gpu_only) &&
            status_buf != VK_NULL_HANDLE && dev->vt.CmdFillBuffer) {
            emit_status_fill_and_barrier(
                dev, dst, status_buf, status_off, status_range,
                FSR4_STATUS_WORD_LAYER_ACK, cap_bits,
                hdr.frame_index, hdr.checksum);
            return;
        }
        if (quarantined && status_buf != VK_NULL_HANDLE && dev->vt.CmdFillBuffer) {
            emit_status_fill_and_barrier(
                dev, dst, status_buf, status_off, status_range,
                FSR4_STATUS_WORD_QUARANTINED, FSR4_ANE_CAP_NONE,
                hdr.frame_index, hdr.checksum);
            return;
        }
        dev->vt.CmdDispatch(dst, groupCountX, groupCountY, groupCountZ);
        return;
    }

    /* MLFI (AMD FSR 4.0.0 ML Frame Generation) multi-split ANE stage path */
    if ((hdr.flags & FSR4_ANE_FLAG_MLFI_STAGE) != 0U) {
        if ((hdr.flags & FSR4_ANE_FLAG_PASSTHROUGH_HINT) != 0U ||
            cb->reset.has_sentinel || cb->reset.mlfi_split_count >= MLFI_MAX_SPLITS) {
            cb->reset.has_prior_cmds = true;
            dev->vt.CmdDispatch(dst, groupCountX, groupCountY, groupCountZ);
            return;
        }
        Fsr4AneBoundResources mres;
        bool mhave = has_ext && resolve_handles_ext_resources(dev, cb, &hdr, &ext, &mres);
        if (!mhave || mres.in_buffer == VK_NULL_HANDLE || mres.out_buffer == VK_NULL_HANDLE ||
            !vk_mlfi_prepare_stage(dev, &hdr, &geom)) {
            cb->reset.has_prior_cmds = true;
            dev->vt.CmdDispatch(dst, groupCountX, groupCountY, groupCountZ);
            return;
        }
        uint32_t sidx = cb->reset.mlfi_split_count;
        MlfiCmdSplit *sp = &cb->mlfi_splits[sidx];
        memset(sp, 0, sizeof(*sp));
        sp->hdr = hdr;
        sp->geom = geom;
        sp->in_buf = mres.in_buffer;
        sp->in_offset = mres.in_offset;
        sp->in_range = mres.in_range;
        sp->out_buf = mres.out_buffer;
        sp->out_offset = mres.out_offset;
        sp->out_range = mres.out_range;
        sp->status_buf = mres.status_buffer;
        sp->status_offset = mres.status_offset;
        sp->status_range = mres.status_range;
        sp->stage_idx = hdr.mode;

        dev->vt.CmdDispatch(dst, groupCountX, groupCountY, groupCountZ);
        if (layer_try_begin_mlfi_split(dev, cb, sidx)) {
            cb->reset.mlfi_split_count = sidx + 1U;
        }
        return;
    }

    /* Only one sentinel split per primary command buffer */
    if (cb->reset.has_sentinel) {
        if (cb->reset.split_active) {
            cb->reset.split_post_has_cmds = true;
        } else {
            cb->reset.after_sentinel = true;
        }
        cb->reset.has_prior_cmds = true;
        dev->vt.CmdDispatch(dst, groupCountX, groupCountY, groupCountZ);
        return;
    }

    if ((hdr.flags & FSR4_ANE_FLAG_PASSTHROUGH_HINT) != 0U) {
        cb->reset.has_prior_cmds = true;
        dev->vt.CmdDispatch(dst, groupCountX, groupCountY, groupCountZ);
        return;
    }

    if (quarantined && !can_gpu_only) {
        VkBuffer status_buf = VK_NULL_HANDLE;
        VkDeviceSize status_off = 0;
        VkDeviceSize status_range = 0;
        resolve_status_buffer(dev, cb, &hdr, has_ext, &ext, &status_buf, &status_off, &status_range);
        if (status_buf != VK_NULL_HANDLE && dev->vt.CmdFillBuffer) {
            emit_status_fill_and_barrier(
                dev, dst, status_buf, status_off, status_range,
                FSR4_STATUS_WORD_QUARANTINED, FSR4_ANE_CAP_NONE,
                hdr.frame_index, hdr.checksum);
            return;
        }
        cb->reset.has_prior_cmds = true;
        dev->vt.CmdDispatch(dst, groupCountX, groupCountY, groupCountZ);
        return;
    }

    if (!dev->interop_ready && !can_gpu_only) {
        cb->reset.has_prior_cmds = true;
        dev->vt.CmdDispatch(dst, groupCountX, groupCountY, groupCountZ);
        return;
    }

    Fsr4AneBoundResources res;
    bool have_res = false;
    if (has_ext) {
        have_res = resolve_handles_ext_resources(dev, cb, &hdr, &ext, &res);
    }
    if (!have_res) {
        pthread_rwlock_rdlock(&dev->desc_lock);
        have_res = extract_bound_resources_rdlocked(dev, cb, &hdr, &res);
        pthread_rwlock_unlock(&dev->desc_lock);
    }
    if (!have_res) {
        layer_log_warn("Sentinel missing required input/output bindings/handles; passthrough");
        cb->reset.has_prior_cmds = true;
        dev->vt.CmdDispatch(dst, groupCountX, groupCountY, groupCountZ);
        return;
    }

    VkHybridRoutePlan route_plan;
    if (!vk_hybrid_prepare_route(dev, &hdr, &geom, &res, &route_plan)) {
        if (quarantined && res.status_buffer != VK_NULL_HANDLE && dev->vt.CmdFillBuffer) {
            emit_status_fill_and_barrier(
                dev, dst, res.status_buffer, res.status_offset, res.status_range,
                FSR4_STATUS_WORD_QUARANTINED, FSR4_ANE_CAP_NONE,
                hdr.frame_index, hdr.checksum);
            return;
        }
        cb->reset.has_prior_cmds = true;
        dev->vt.CmdDispatch(dst, groupCountX, groupCountY, groupCountZ);
        return;
    }

    /*
     * Latch sentinel metadata and selected route on cmd_pre, record the tiny
     * (1,1,1) fallback sentinel dispatch on cmd_pre (overwritten with LAYER_OK
     * on successful execution, or left as 0xDEAD0001 on submit-time fallback),
     * then transparently split subsequent recording onto cmd_post!
     */
    cb->reset.has_sentinel = true;
    cb->reset.postpass_intercepted = false;
    cb->reset.after_sentinel = false;
    cb->sentinel_program_gen = route_plan.ane_program_gen;
    cb->sentinel_route = route_plan;
    cb->sentinel_hdr = hdr;
    cb->sentinel_geom = geom;
    cb->sentinel_res = res;

    dev->vt.CmdDispatch(dst, groupCountX, groupCountY, groupCountZ);

    if (layer_try_begin_cmd_post_split(dev, cb) &&
        (hdr.flags & FSR4_ANE_FLAG_SCRATCH_POST_STEM) != 0U &&
        cb->reset.saw_prepass_pipeline && dev->cmat_prepass_enabled) {
        uint32_t s1_w = (hdr.width + 1U) / 2U;
        uint32_t s1_h = (hdr.height + 1U) / 2U;
        (void)vk_hybrid_arm_prepass_s1(dev, s1_w, s1_h);
    }
}

static bool should_intercept_cb(const TrackedCommandBuffer *cb) {
    if (!cb || !cb->reset.has_sentinel) {
        return false;
    }
    if (cb->level != VK_COMMAND_BUFFER_LEVEL_PRIMARY) {
        return false;
    }
    if (cb->reset.after_sentinel) {
        layer_log_warn("Commands recorded after FSR4-ANE sentinel; passing submit through safely");
        return false;
    }
    return true;
}

/* -------------------------------------------------------------------------
 * Shared ANE GPU -> ANE -> GPU bridge (ABI v3.3 timeline OR ABI v3.2 SYNC_FD)
 * Called OUTSIDE ane_lock / handle_lock (M3).
 * ------------------------------------------------------------------------- */

static bool execute_ane_bridge_unlocked(
    DeviceData *dev,
    VkAneFrameSlot *slot,
    uint32_t bank_idx,
    bool is_wsplit,
    uint32_t bank_right_idx,
    bool use_timeline,
    uint32_t wait_syncobj,
    uint32_t signal_syncobj,
    uint64_t tl_point,
    uint64_t tl_point_out,
    bool *out_gpu_sem_consumed)
{
    VkAneInteropState *st = &dev->ane;
    *out_gpu_sem_consumed = false;

    if (use_timeline) {
        /* Timeline semaphores are monotonic and never stranded in binary signaled state */
        *out_gpu_sem_consumed = true;
        int ane_err = ane_h16_exec_timeline(
            &st->prog, bank_idx, wait_syncobj, tl_point, signal_syncobj, tl_point);
        if (ane_err != 0) {
            layer_log_err("DRM_IOCTL_ANE_H16_EXEC_TIMELINE failed (bank=%u err=%d)", bank_idx, ane_err);
            pthread_mutex_lock(&dev->ane_lock);
            vk_ane_quarantine_session_locked(dev, "H16_EXEC_TIMELINE failure");
            pthread_mutex_unlock(&dev->ane_lock);
            return false;
        }
        if (is_wsplit) {
            /* Chain right half strictly after left half on signal_syncobj (tl_point -> tl_point_out) */
            int ane_err_r = ane_h16_exec_timeline(
                &st->prog, bank_right_idx, signal_syncobj, tl_point, signal_syncobj, tl_point_out);
            if (ane_err_r != 0) {
                layer_log_err("DRM_IOCTL_ANE_H16_EXEC_TIMELINE (right) failed (bank=%u err=%d)",
                              bank_right_idx, ane_err_r);
                pthread_mutex_lock(&dev->ane_lock);
                if (bank_idx < ANE_MAX_BANKS) {
                    st->banks[bank_idx].last_ane_point = tl_point;
                }
                vk_ane_quarantine_session_locked(dev, "H16_EXEC_TIMELINE right failure");
                pthread_mutex_unlock(&dev->ane_lock);
                return false;
            }
        }
        pthread_mutex_lock(&dev->ane_lock);
        if (bank_idx < ANE_MAX_BANKS) {
            st->banks[bank_idx].last_ane_point = tl_point;
        }
        if (is_wsplit && bank_right_idx < ANE_MAX_BANKS) {
            st->banks[bank_right_idx].last_ane_point = tl_point_out;
        }
        pthread_mutex_unlock(&dev->ane_lock);
        return true;
    }

    /* ABI v3.2 SYNC_FD fallback path */
    VkSemaphoreGetFdInfoKHR get_fd;
    memset(&get_fd, 0, sizeof(get_fd));
    get_fd.sType = VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR;
    get_fd.semaphore = slot->sem_gpu_to_ane;
    get_fd.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;

    int in_fd = -1;
    VkResult res = dev->vt.GetSemaphoreFdKHR(dev->device, &get_fd, &in_fd);
    if (res != VK_SUCCESS) {
        layer_log_err("vkGetSemaphoreFdKHR(SYNC_FD) failed: %d", (int)res);
        /* sem_gpu_to_ane was NOT exported/reset; caller recovery must wait/drain it */
        *out_gpu_sem_consumed = false;
        return false;
    }
    /* Per VK_KHR_external_semaphore_fd, exporting SYNC_FD resets the semaphore payload */
    *out_gpu_sem_consumed = true;

    int out_fd = -1;
    int ane_err = ane_h16_exec_sync_bank(&st->prog, bank_idx, in_fd, &out_fd);
    if (in_fd >= 0) {
        close(in_fd);
    }
    if (ane_err != 0 || out_fd < 0) {
        layer_log_err("DRM_IOCTL_ANE_H16_EXEC_SYNC failed (bank=%u err=%d)", bank_idx, ane_err);
        pthread_mutex_lock(&dev->ane_lock);
        if (ane_tracker_is_quarantined(&st->prog.tracker) || ane_err == -EIO || ane_err == -ENODEV) {
            vk_ane_quarantine_session_locked(dev, "H16_EXEC_SYNC failure");
        }
        pthread_mutex_unlock(&dev->ane_lock);
        return false;
    }

    VkImportSemaphoreFdInfoKHR imp_fd;
    memset(&imp_fd, 0, sizeof(imp_fd));
    imp_fd.sType = VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR;
    imp_fd.semaphore = slot->sem_ane_to_gpu;
    imp_fd.flags = VK_SEMAPHORE_IMPORT_TEMPORARY_BIT;
    imp_fd.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
    imp_fd.fd = out_fd;

    res = dev->vt.ImportSemaphoreFdKHR(dev->device, &imp_fd);
    if (res != VK_SUCCESS) {
        layer_log_err("vkImportSemaphoreFdKHR(SYNC_FD) failed: %d", (int)res);
        close(out_fd);
        (void)ane_tracker_drain_all(&st->prog.tracker);
        pthread_mutex_lock(&dev->ane_lock);
        vk_ane_quarantine_session_locked(dev, "ImportSemaphoreFdKHR failure");
        pthread_mutex_unlock(&dev->ane_lock);
        return false;
    }
    return true;
}

static bool record_internal_cmd(
    DeviceData *dev,
    VkAneFrameSlot *slot,
    const VkAneBankState *bank,
    bool acquire_in_foreign,
    VkCommandBuffer cmd,
    uint32_t qf,
    const TrackedCommandBuffer *sentinel_cb,
    bool is_pack)
{
    if (cmd == VK_NULL_HANDLE || !dev->vt.ResetCommandBuffer ||
        !dev->vt.BeginCommandBuffer || !dev->vt.EndCommandBuffer) {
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
    const Fsr4AneSentinelHeader *use_hdr =
        (sentinel_cb->sentinel_route.ane_hdr.magic == FSR4_ANE_MAGIC)
            ? &sentinel_cb->sentinel_route.ane_hdr
            : &sentinel_cb->sentinel_hdr;
    const Fsr4AneGeometry *use_geom =
        (sentinel_cb->sentinel_route.ane_geom.grid_w != 0U)
            ? &sentinel_cb->sentinel_route.ane_geom
            : &sentinel_cb->sentinel_geom;
    if (is_pack) {
        vk_ane_record_pack_commands(
            dev, slot, bank, acquire_in_foreign, cmd, qf,
            use_hdr, use_geom, &sentinel_cb->sentinel_res);
    } else {
        vk_ane_record_unpack_commands(
            dev, slot, bank, cmd, qf,
            use_hdr, use_geom, &sentinel_cb->sentinel_res);
    }
    return dev->vt.EndCommandBuffer(cmd) == VK_SUCCESS;
}

static const VkTimelineSemaphoreSubmitInfo *find_timeline_info(const void *pNext) {
    const VkBaseInStructure *cur = (const VkBaseInStructure *)pNext;
    while (cur) {
        if (cur->sType == VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO) {
            return (const VkTimelineSemaphoreSubmitInfo *)cur;
        }
        cur = cur->pNext;
    }
    return NULL;
}

/*
 * Preserve caller pNext chains on VkSubmitInfo (M1):
 * If orig_tl is present, chain our replacement VkTimelineSemaphoreSubmitInfo to
 * orig_tl->pNext; if orig_tl is absent and we need a timeline struct (ABI v3.3),
 * prepend our VkTimelineSemaphoreSubmitInfo directly onto si->pNext!
 */
static const void *chain_pnext_with_timeline(
    const void *orig_pnext,
    const VkTimelineSemaphoreSubmitInfo *orig_tl,
    VkTimelineSemaphoreSubmitInfo *our_tl,
    bool need_our_tl)
{
    if (!need_our_tl) {
        return orig_pnext;
    }
    our_tl->sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
    our_tl->pNext = orig_tl ? orig_tl->pNext : orig_pnext;
    return our_tl;
}

typedef struct PreparedSubmitCtx {
    VkHybridExecRoute route;
    uint32_t          qf;
    uint32_t          slot_idx;
    uint32_t          bank_idx;
    uint32_t          bank_right_idx;
    bool              is_wsplit;
    bool              postpass_bda;
    bool              uses_hybrid_slot;
    uint32_t          hybrid_slot_idx;
    VkAneFrameSlot   *slot;
    VkAneBankState    bank_copy;
    VkAneBankState    bank_right_copy;
    VkCommandBuffer   cmd_stage1;
    VkCommandBuffer   cmd_gpu_concurrent;
    VkCommandBuffer   cmd_stage3;
    bool              use_timeline;
    VkSemaphore       tl_gpu_to_ane;
    VkSemaphore       tl_ane_to_gpu;
    uint32_t          ane_wait_syncobj;
    uint32_t          ane_signal_syncobj;
    uint64_t          tl_point;
    uint64_t          tl_point_out;
    uint64_t          prof_wait_ns;
    uint64_t          prof_rec_ns;
} PreparedSubmitCtx;

static bool prepare_gpu_fp16_submit(
    DeviceData *dev,
    uint32_t qf,
    const TrackedCommandBuffer *sentinel_cb,
    PreparedSubmitCtx *out_ctx)
{
    VkHybridExecState *hs = &dev->hybrid;
    if (!dev->gpu_fp16_supported || !hs->lock_init) {
        return false;
    }

    pthread_mutex_lock(&hs->lock);
    uint32_t hslot = hs->next_slot;
    hs->next_slot = (hslot + 1U) % HYBRID_FRAME_SLOTS;
    pthread_mutex_unlock(&hs->lock);

    if (!vk_hybrid_wait_gpu_slot_unlocked(dev, hslot)) {
        return false;
    }

    uint32_t s1_w = (sentinel_cb->sentinel_hdr.width + 1U) / 2U;
    uint32_t s1_h = (sentinel_cb->sentinel_hdr.height + 1U) / 2U;
    bool prepass_bda = sentinel_cb->reset.prepass_intercepted &&
                       sentinel_cb->reset.prepass_s1_w == s1_w &&
                       sentinel_cb->reset.prepass_s1_h == s1_h;
    VkCommandBuffer cmd_gpu = VK_NULL_HANDLE;
    if (!vk_hybrid_record_gpu_unet_cmd(
            dev, hslot, qf, 0U, sentinel_cb->sentinel_hdr.height, 0U, true, false,
            prepass_bda, sentinel_cb->reset.postpass_intercepted,
            &sentinel_cb->sentinel_hdr, &sentinel_cb->sentinel_res, &cmd_gpu)) {
        return false;
    }

    out_ctx->route = VK_HYBRID_ROUTE_GPU_FP16;
    out_ctx->postpass_bda = sentinel_cb->reset.postpass_intercepted;
    out_ctx->uses_hybrid_slot = true;
    out_ctx->hybrid_slot_idx = hslot;
    out_ctx->cmd_stage1 = cmd_gpu;
    return true;
}

/*
 * Pre-validate generation, wait for slot/bank OUTSIDE locks, and pre-record
 * all internal command buffers BEFORE submitting Stage 1 (H2/H3/M3).
 * Returns false to fall through safely to unmodified caller submit.
 */
static bool prepare_sentinel_submit(
    DeviceData *dev,
    uint32_t qf,
    const TrackedCommandBuffer *sentinel_cb,
    PreparedSubmitCtx *out_ctx)
{
    memset(out_ctx, 0, sizeof(*out_ctx));
    VkAneInteropState *st = &dev->ane;

    VkHybridExecRoute route = sentinel_cb->sentinel_route.route;
    if (route == VK_HYBRID_ROUTE_NONE) {
        route = VK_HYBRID_ROUTE_PURE_ANE;
    }

    if (route == VK_HYBRID_ROUTE_GPU_FP16) {
        return prepare_gpu_fp16_submit(dev, qf, sentinel_cb, out_ctx);
    }

    if (atomic_load_explicit(&st->session_quarantined, memory_order_acquire)) {
        /* Clean quarantine fallback to GPU_FP16 if weights are available */
        if (vk_hybrid_can_run_gpu_only(dev, &sentinel_cb->sentinel_hdr)) {
            VkHybridRoutePlan fb;
            if (vk_hybrid_prepare_route(dev, &sentinel_cb->sentinel_hdr, &sentinel_cb->sentinel_geom,
                                        &sentinel_cb->sentinel_res, &fb) &&
                fb.route == VK_HYBRID_ROUTE_GPU_FP16) {
                return prepare_gpu_fp16_submit(dev, qf, sentinel_cb, out_ctx);
            }
        }
        return false;
    }

    /* 1. Pick slot & bank(s) and check program generation (H2) under brief lock */
    bool is_wsplit = (route == VK_HYBRID_ROUTE_HYBRID_TILE && sentinel_cb->sentinel_route.wsplit);
    uint32_t slot_idx = 0U;
    uint32_t bank_idx = 0U;
    uint32_t bank_right_idx = UINT32_MAX;
    pthread_mutex_lock(&dev->ane_lock);
    if (atomic_load_explicit(&st->session_quarantined, memory_order_acquire) ||
        !st->program_loaded ||
        sentinel_cb->sentinel_program_gen != st->program_generation) {
        pthread_mutex_unlock(&dev->ane_lock);
        return false;
    }
    uint32_t bank_count = st->bank_count ? st->bank_count : 1U;
    if (bank_count > ANE_MAX_BANKS) {
        bank_count = ANE_MAX_BANKS;
    }
    if (is_wsplit && (!st->use_timeline || bank_count < 4U)) {
        pthread_mutex_unlock(&dev->ane_lock);
        return false;
    }
    slot_idx = st->next_slot;
    st->next_slot = (st->next_slot + 1U) % ANE_FRAME_SLOTS;
    if (is_wsplit) {
        uint32_t pair_count = bank_count / 2U;
        uint32_t pair_idx = (st->next_bank / 2U) % pair_count;
        bank_idx = 2U * pair_idx;
        bank_right_idx = bank_idx + 1U;
        st->next_bank = (2U * ((pair_idx + 1U) % pair_count)) % bank_count;
    } else {
        bank_idx = st->next_bank;
        st->next_bank = (st->next_bank + 1U) % bank_count;
    }
    pthread_mutex_unlock(&dev->ane_lock);

    bool is_scratch_post_stem =
        (sentinel_cb->sentinel_hdr.flags & FSR4_ANE_FLAG_SCRATCH_POST_STEM) != 0U;

    /* 2. Wait for slot recycle_fence/tl_slot_done and prior bank(s) ANE fence OUTSIDE locks (M3) */
    uint64_t t_wait0 = dev->prof_enabled ? prof_now_ns() : 0ULL;
    if (!vk_ane_wait_slot_and_banks_unlocked(dev, slot_idx, bank_idx, bank_right_idx)) {
        return false;
    }
    if (route != VK_HYBRID_ROUTE_PURE_ANE || is_scratch_post_stem) {
        if (!vk_hybrid_wait_gpu_slot_unlocked(dev, slot_idx)) {
            return false;
        }
    }
    uint64_t t_wait1 = dev->prof_enabled ? prof_now_ns() : 0ULL;
    if (dev->prof_enabled) {
        prof_ensure_query_pool(dev);
        prof_harvest_slot_ts(dev, slot_idx);
    }

    /* 3. Re-validate generation & snapshot bank/timeline state under ane_lock */
    pthread_mutex_lock(&dev->ane_lock);
    if (atomic_load_explicit(&st->session_quarantined, memory_order_acquire) ||
        !st->program_loaded ||
        sentinel_cb->sentinel_program_gen != st->program_generation ||
        (is_wsplit && (!st->use_timeline || st->bank_count < 4U)) ||
        !vk_ane_ensure_cmd_pool_locked(dev, qf)) {
        pthread_mutex_unlock(&dev->ane_lock);
        return false;
    }

    VkAneFrameSlot *slot = &st->slots[slot_idx];
    VkAneBankState bank_copy = st->banks[bank_idx];
    VkAneBankState bank_right_copy;
    memset(&bank_right_copy, 0, sizeof(bank_right_copy));
    if (is_wsplit) {
        bank_right_copy = st->banks[bank_right_idx];
    }
    bool use_timeline = st->use_timeline;
    VkSemaphore tl_in = st->tl_gpu_to_ane;
    VkSemaphore tl_out = st->tl_ane_to_gpu;
    uint32_t wait_so = st->ane_wait_syncobj;
    uint32_t sig_so = st->ane_signal_syncobj;

    VkCommandBuffer cmd_s1 = VK_NULL_HANDLE;
    VkCommandBuffer cmd_gpu = VK_NULL_HANDLE;
    VkCommandBuffer cmd_s3 = VK_NULL_HANDLE;
    bool rec_ok = true;

    if (route == VK_HYBRID_ROUTE_PURE_ANE && !is_scratch_post_stem) {
        bool pack_ok = record_internal_cmd(
            dev, slot, &bank_copy, bank_copy.in_foreign, slot->cmd_pack, qf, sentinel_cb, true);
        bool unpack_ok = pack_ok && record_internal_cmd(
            dev, slot, &bank_copy, false, slot->cmd_unpack, qf, sentinel_cb, false);
        rec_ok = pack_ok && unpack_ok;
        cmd_s1 = slot->cmd_pack;
        cmd_s3 = slot->cmd_unpack;
    }
    pthread_mutex_unlock(&dev->ane_lock);

    /* 4. Record hybrid / scratch-post-stem GPU command buffers OUTSIDE ane_lock (strict lock hierarchy) */
    uint32_t s1_w_cb = (sentinel_cb->sentinel_hdr.width + 1U) / 2U;
    uint32_t s1_h_cb = (sentinel_cb->sentinel_hdr.height + 1U) / 2U;
    bool prepass_bda = sentinel_cb->reset.prepass_intercepted &&
                       sentinel_cb->reset.prepass_s1_w == s1_w_cb &&
                       sentinel_cb->reset.prepass_s1_h == s1_h_cb;
    bool postpass_bda = sentinel_cb->reset.postpass_intercepted;
    if (rec_ok && route == VK_HYBRID_ROUTE_PURE_ANE && is_scratch_post_stem) {
        rec_ok = vk_hybrid_record_scratch_pure_pack_cmd(
            dev, slot_idx, &bank_copy, bank_copy.in_foreign, qf, prepass_bda,
            &sentinel_cb->sentinel_hdr, &sentinel_cb->sentinel_route.ane_geom,
            &sentinel_cb->sentinel_res, &cmd_s1);
        if (rec_ok) {
            rec_ok = vk_hybrid_record_scratch_pure_unpack_cmd(
                dev, slot_idx, &bank_copy, qf, postpass_bda,
                &sentinel_cb->sentinel_hdr, &sentinel_cb->sentinel_route.ane_geom,
                &sentinel_cb->sentinel_res, &cmd_s3);
        }
    } else if (rec_ok && route == VK_HYBRID_ROUTE_HYBRID_TILE && is_wsplit) {
        const fsr4_tile_plan_t *tp = &sentinel_cb->sentinel_route.tile_plan;
        rec_ok = vk_hybrid_record_tile_pack_wsplit_cmd(
            dev, slot_idx,
            &bank_copy, bank_copy.in_foreign,
            &bank_right_copy, bank_right_copy.in_foreign,
            qf, prepass_bda, &sentinel_cb->sentinel_hdr, &sentinel_cb->sentinel_route,
            &sentinel_cb->sentinel_res, &cmd_s1);
        if (rec_ok) {
            /* Always emit pre-compute barrier on Stage 2b (skip_pre_barrier=false):
             * Stage 2b is batched right behind Stage 1 in the same QueueSubmit call
             * (s1_batch[1]) with 0 wait semaphores; without an explicit initial
             * COMPUTE->COMPUTE barrier, drivers with sibling compute queues
             * (Borealis G17P) may dispatch Stage 2b concurrently with Stage 1
             * (pass0_post) or Frame N-1 Stage 3 (postpass), racing on scratch and
             * single-buffered b_postpass_head. */
            rec_ok = vk_hybrid_record_gpu_unet_cmd(
                dev, slot_idx, qf, tp->gpu.in_y, tp->gpu.padded_h, tp->split_y, false,
                false, prepass_bda, postpass_bda,
                &sentinel_cb->sentinel_hdr, &sentinel_cb->sentinel_res, &cmd_gpu);
        }
        if (rec_ok) {
            rec_ok = vk_hybrid_record_tile_unpack_wsplit_cmd(
                dev, slot_idx, &bank_copy, &bank_right_copy, qf, postpass_bda,
                &sentinel_cb->sentinel_hdr, &sentinel_cb->sentinel_route,
                &sentinel_cb->sentinel_res, &cmd_s3);
        }
    } else if (rec_ok && route == VK_HYBRID_ROUTE_HYBRID_TILE) {
        const fsr4_tile_plan_t *tp = &sentinel_cb->sentinel_route.tile_plan;
        rec_ok = vk_hybrid_record_tile_pack_cmd(
            dev, slot_idx, &bank_copy, bank_copy.in_foreign, qf, prepass_bda,
            &sentinel_cb->sentinel_hdr, &sentinel_cb->sentinel_route.ane_geom,
            tp, &sentinel_cb->sentinel_res, &cmd_s1);
        if (rec_ok) {
            /* Always emit pre-compute barrier on Stage 2b (skip_pre_barrier=false):
             * Stage 2b is batched right behind Stage 1 in the same QueueSubmit call
             * (s1_batch[1]) with 0 wait semaphores; without an explicit initial
             * COMPUTE->COMPUTE barrier, drivers with sibling compute queues
             * (Borealis G17P) may dispatch Stage 2b concurrently with Stage 1
             * (pass0_post) or Frame N-1 Stage 3 (postpass), racing on scratch and
             * single-buffered b_postpass_head. */
            rec_ok = vk_hybrid_record_gpu_unet_cmd(
                dev, slot_idx, qf, tp->gpu.in_y, tp->gpu.padded_h, tp->split_y, false,
                false, prepass_bda, postpass_bda,
                &sentinel_cb->sentinel_hdr, &sentinel_cb->sentinel_res, &cmd_gpu);
        }
        if (rec_ok) {
            rec_ok = vk_hybrid_record_tile_unpack_cmd(
                dev, slot_idx, &bank_copy, qf, postpass_bda,
                &sentinel_cb->sentinel_hdr, &sentinel_cb->sentinel_route.ane_geom,
                tp, &sentinel_cb->sentinel_res, &cmd_s3);
        }
    } else if (rec_ok && route == VK_HYBRID_ROUTE_HYBRID_SCALE1) {
        rec_ok = vk_hybrid_record_scale1_enc_cmd(
            dev, slot_idx, bank_idx, &bank_copy, bank_copy.in_foreign, qf, prepass_bda,
            &sentinel_cb->sentinel_hdr, &sentinel_cb->sentinel_route.ane_geom,
            &sentinel_cb->sentinel_res, &cmd_s1);
        if (rec_ok) {
            rec_ok = vk_hybrid_record_scale1_dec_cmd(
                dev, slot_idx, bank_idx, &bank_copy, qf, postpass_bda,
                &sentinel_cb->sentinel_hdr, &sentinel_cb->sentinel_route.ane_geom,
                &sentinel_cb->sentinel_res, &cmd_s3);
        }
    }

    if (!rec_ok || cmd_s1 == VK_NULL_HANDLE || cmd_s3 == VK_NULL_HANDLE) {
        return false;
    }

    uint64_t tl_pt = 0ULL;
    uint64_t tl_pt_out = 0ULL;
    if (use_timeline) {
        pthread_mutex_lock(&dev->ane_lock);
        if (atomic_load_explicit(&st->session_quarantined, memory_order_acquire) ||
            !st->program_loaded ||
            sentinel_cb->sentinel_program_gen != st->program_generation) {
            pthread_mutex_unlock(&dev->ane_lock);
            return false;
        }
        tl_pt = ++st->tl_seq;
        tl_pt_out = is_wsplit ? (++st->tl_seq) : tl_pt;
        pthread_mutex_unlock(&dev->ane_lock);
    }

    out_ctx->route = route;
    out_ctx->qf = qf;
    out_ctx->slot_idx = slot_idx;
    out_ctx->bank_idx = bank_idx;
    out_ctx->bank_right_idx = bank_right_idx;
    out_ctx->is_wsplit = is_wsplit;
    out_ctx->postpass_bda = postpass_bda;
    out_ctx->uses_hybrid_slot = (route != VK_HYBRID_ROUTE_PURE_ANE) || is_scratch_post_stem;
    out_ctx->slot = slot;
    out_ctx->bank_copy = bank_copy;
    out_ctx->bank_right_copy = bank_right_copy;
    out_ctx->cmd_stage1 = cmd_s1;
    out_ctx->cmd_gpu_concurrent = cmd_gpu;
    out_ctx->cmd_stage3 = cmd_s3;
    out_ctx->use_timeline = use_timeline;
    out_ctx->tl_gpu_to_ane = tl_in;
    out_ctx->tl_ane_to_gpu = tl_out;
    out_ctx->ane_wait_syncobj = wait_so;
    out_ctx->ane_signal_syncobj = sig_so;
    out_ctx->tl_point = tl_pt;
    out_ctx->tl_point_out = tl_pt_out;
    if (dev->prof_enabled) {
        uint64_t t_rec1 = prof_now_ns();
        out_ctx->prof_wait_ns = t_wait1 - t_wait0;
        out_ctx->prof_rec_ns = t_rec1 - t_wait1;
    }
    return true;
}

static bool cb_can_run_sentinel(const DeviceData *dev, const TrackedCommandBuffer *cb) {
    if (!should_intercept_cb(cb)) {
        return false;
    }
    if (cb->sentinel_route.route == VK_HYBRID_ROUTE_GPU_FP16) {
        return dev->gpu_fp16_supported;
    }
    bool quarantined = atomic_load_explicit(&dev->ane.session_quarantined, memory_order_acquire);
    if (dev->interop_ready && !quarantined) {
        return true;
    }
    return vk_hybrid_can_run_gpu_only((DeviceData *)(uintptr_t)dev, &cb->sentinel_hdr);
}

static bool cb_has_active_post(const TrackedCommandBuffer *cb) {
    return cb && cb->reset.split_active && cb->reset.split_post_has_cmds && cb->split_cmd_post != VK_NULL_HANDLE;
}

#define SENTINEL_STACK_CMD_CAP 32U
#define SENTINEL_STACK_SIG_CAP 16U

/*
 * Submit a QueueSubmit batch with slot recycling:
 * - If caller_fence == VK_NULL_HANDLE, attach recycle_fence directly (0 extra submits).
 * - If caller_fence != VK_NULL_HANDLE and tl_slot_done is available, append
 *   tl_slot_done to signal semaphores on the same submit (0 extra empty submits!).
 * - Otherwise fall back to an empty QueueSubmit(queue, 0, NULL, rf).
 */
static VkResult submit_v1_with_slot_recycle(
    DeviceData *dev,
    VkQueue queue,
    const VkSubmitInfo *base_si,
    const void *orig_pnext,
    const VkTimelineSemaphoreSubmitInfo *orig_tl,
    const VkTimelineSemaphoreSubmitInfo *base_tl,
    VkFence caller_fence,
    VkFence rf,
    VkSemaphore tl_slot_done,
    uint64_t *tl_slot_seq,
    pthread_mutex_t *slot_lock,
    bool *out_rf_pending,
    uint64_t *out_slot_done_pt)
{
    bool attach_rf = (caller_fence == VK_NULL_HANDLE && rf != VK_NULL_HANDLE);
    bool use_tl_done = (!attach_rf && tl_slot_done != VK_NULL_HANDLE &&
                        dev->vt.WaitSemaphores != NULL);

    if (use_tl_done) {
        uint64_t done_pt = 0ULL;
        pthread_mutex_lock(slot_lock);
        done_pt = ++(*tl_slot_seq);
        pthread_mutex_unlock(slot_lock);

        uint32_t orig_sig_cnt = base_si->signalSemaphoreCount;
        uint32_t sig_cnt = orig_sig_cnt + 1U;
        VkSemaphore stack_sems[SENTINEL_STACK_SIG_CAP];
        uint64_t stack_vals[SENTINEL_STACK_SIG_CAP];
        VkSemaphore *sems = (sig_cnt <= SENTINEL_STACK_SIG_CAP)
            ? stack_sems
            : (VkSemaphore *)calloc(sig_cnt, sizeof(*sems));
        uint64_t *vals = (sig_cnt <= SENTINEL_STACK_SIG_CAP)
            ? stack_vals
            : (uint64_t *)calloc(sig_cnt, sizeof(*vals));
        if (sems && vals) {
            const VkTimelineSemaphoreSubmitInfo *src_tl = base_tl ? base_tl : orig_tl;
            for (uint32_t i = 0; i < orig_sig_cnt; ++i) {
                sems[i] = base_si->pSignalSemaphores[i];
                vals[i] = (src_tl && i < src_tl->signalSemaphoreValueCount && src_tl->pSignalSemaphoreValues)
                              ? src_tl->pSignalSemaphoreValues[i]
                              : 0ULL;
            }
            sems[orig_sig_cnt] = tl_slot_done;
            vals[orig_sig_cnt] = done_pt;

            VkTimelineSemaphoreSubmitInfo tl_mod;
            memset(&tl_mod, 0, sizeof(tl_mod));
            tl_mod.waitSemaphoreValueCount = src_tl ? src_tl->waitSemaphoreValueCount : 0U;
            tl_mod.pWaitSemaphoreValues = src_tl ? src_tl->pWaitSemaphoreValues : NULL;
            tl_mod.signalSemaphoreValueCount = sig_cnt;
            tl_mod.pSignalSemaphoreValues = vals;

            VkSubmitInfo mod = *base_si;
            mod.pNext = chain_pnext_with_timeline(orig_pnext, orig_tl, &tl_mod, true);
            mod.signalSemaphoreCount = sig_cnt;
            mod.pSignalSemaphores = sems;

            VkResult res = dev->vt.QueueSubmit(queue, 1U, &mod, caller_fence);
            if (sems != stack_sems) {
                free(sems);
            }
            if (vals != stack_vals) {
                free(vals);
            }
            if (res == VK_SUCCESS) {
                pthread_mutex_lock(slot_lock);
                *out_slot_done_pt = done_pt;
                pthread_mutex_unlock(slot_lock);
            }
            return res;
        }
        if (sems != stack_sems) {
            free(sems);
        }
        if (vals != stack_vals) {
            free(vals);
        }
    }

    VkResult res = dev->vt.QueueSubmit(queue, 1U, base_si, attach_rf ? rf : caller_fence);
    if (res == VK_SUCCESS && rf != VK_NULL_HANDLE) {
        if (attach_rf || dev->vt.QueueSubmit(queue, 0U, NULL, rf) == VK_SUCCESS) {
            pthread_mutex_lock(slot_lock);
            *out_rf_pending = true;
            pthread_mutex_unlock(slot_lock);
        }
    }
    return res;
}

static VkResult submit_v2_with_slot_recycle(
    DeviceData *dev,
    VkQueue queue,
    const VkSubmitInfo2 *base_si,
    VkFence caller_fence,
    VkFence rf,
    VkSemaphore tl_slot_done,
    uint64_t *tl_slot_seq,
    pthread_mutex_t *slot_lock,
    bool *out_rf_pending,
    uint64_t *out_slot_done_pt)
{
    bool attach_rf = (caller_fence == VK_NULL_HANDLE && rf != VK_NULL_HANDLE);
    bool use_tl_done = (!attach_rf && tl_slot_done != VK_NULL_HANDLE &&
                        dev->vt.WaitSemaphores != NULL);

    if (use_tl_done) {
        uint64_t done_pt = 0ULL;
        pthread_mutex_lock(slot_lock);
        done_pt = ++(*tl_slot_seq);
        pthread_mutex_unlock(slot_lock);

        uint32_t orig_sig_cnt = base_si->signalSemaphoreInfoCount;
        uint32_t sig_cnt = orig_sig_cnt + 1U;
        VkSemaphoreSubmitInfo stack_sigs[SENTINEL_STACK_SIG_CAP];
        VkSemaphoreSubmitInfo *sigs = (sig_cnt <= SENTINEL_STACK_SIG_CAP)
            ? stack_sigs
            : (VkSemaphoreSubmitInfo *)calloc(sig_cnt, sizeof(*sigs));
        if (sigs) {
            for (uint32_t i = 0; i < orig_sig_cnt; ++i) {
                sigs[i] = base_si->pSignalSemaphoreInfos[i];
            }
            memset(&sigs[orig_sig_cnt], 0, sizeof(sigs[0]));
            sigs[orig_sig_cnt].sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
            sigs[orig_sig_cnt].semaphore = tl_slot_done;
            sigs[orig_sig_cnt].value = done_pt;
            sigs[orig_sig_cnt].stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;

            VkSubmitInfo2 mod = *base_si;
            mod.signalSemaphoreInfoCount = sig_cnt;
            mod.pSignalSemaphoreInfos = sigs;

            VkResult res = dev->vt.QueueSubmit2(queue, 1U, &mod, caller_fence);
            if (sigs != stack_sigs) {
                free(sigs);
            }
            if (res == VK_SUCCESS) {
                pthread_mutex_lock(slot_lock);
                *out_slot_done_pt = done_pt;
                pthread_mutex_unlock(slot_lock);
            }
            return res;
        }
    }

    VkResult res = dev->vt.QueueSubmit2(queue, 1U, base_si, attach_rf ? rf : caller_fence);
    if (res == VK_SUCCESS && rf != VK_NULL_HANDLE) {
        if (attach_rf || dev->vt.QueueSubmit2(queue, 0U, NULL, rf) == VK_SUCCESS) {
            pthread_mutex_lock(slot_lock);
            *out_rf_pending = true;
            pthread_mutex_unlock(slot_lock);
        }
    }
    return res;
}

/*
 * Passthrough submit helper that splices split_cmd_post immediately after any
 * split command buffer so caller post-sentinel commands are NEVER dropped on
 * fallback/quarantine.
 */
static VkResult submit_passthrough_spliced_v1(
    DeviceData *dev,
    VkQueue queue,
    const VkSubmitInfo *si,
    VkFence caller_fence)
{
    uint32_t extra = 0U;
    for (uint32_t i = 0; i < si->commandBufferCount; ++i) {
        if (cb_has_active_post(layer_find_cmd_buf(si->pCommandBuffers[i]))) {
            extra++;
        }
    }
    if (extra == 0U) {
        return dev->vt.QueueSubmit(queue, 1U, si, caller_fence);
    }

    uint32_t total = si->commandBufferCount + extra;
    VkCommandBuffer stack_cmds[SENTINEL_STACK_CMD_CAP];
    VkCommandBuffer *cmds = (total <= SENTINEL_STACK_CMD_CAP)
                                ? stack_cmds
                                : (VkCommandBuffer *)calloc(total, sizeof(VkCommandBuffer));
    if (!cmds) {
        return dev->vt.QueueSubmit(queue, 1U, si, caller_fence);
    }
    uint32_t w = 0U;
    for (uint32_t i = 0; i < si->commandBufferCount; ++i) {
        VkCommandBuffer c = si->pCommandBuffers[i];
        cmds[w++] = c;
        TrackedCommandBuffer *cb = layer_find_cmd_buf(c);
        if (cb_has_active_post(cb)) {
            cmds[w++] = cb->split_cmd_post;
        }
    }

    VkSubmitInfo mod = *si;
    mod.commandBufferCount = w;
    mod.pCommandBuffers = cmds;
    VkResult res = dev->vt.QueueSubmit(queue, 1U, &mod, caller_fence);
    if (cmds != stack_cmds) {
        free(cmds);
    }
    return res;
}

static VkResult submit_one_with_sentinel_v1_impl(
    DeviceData *dev,
    VkQueue queue,
    uint32_t qf,
    const VkSubmitInfo *si,
    uint32_t sentinel_idx,
    TrackedCommandBuffer *sentinel_cb,
    VkFence caller_fence)
{
    PreparedSubmitCtx ctx;
    if (!prepare_sentinel_submit(dev, qf, sentinel_cb, &ctx)) {
        return submit_passthrough_spliced_v1(dev, queue, si, caller_fence);
    }

    /* Fast single-submit path for 100% Borealis GPU_FP16 mode (zero ANE sync overhead) */
    if (ctx.route == VK_HYBRID_ROUTE_GPU_FP16) {
        uint32_t extra = 1U;
        for (uint32_t i = 0; i < si->commandBufferCount; ++i) {
            if (cb_has_active_post(layer_find_cmd_buf(si->pCommandBuffers[i]))) {
                extra++;
            }
        }
        uint32_t total = si->commandBufferCount + extra;
        VkCommandBuffer stack_cmds[SENTINEL_STACK_CMD_CAP];
        VkCommandBuffer *cmds = (total <= SENTINEL_STACK_CMD_CAP)
                                    ? stack_cmds
                                    : (VkCommandBuffer *)calloc(total, sizeof(VkCommandBuffer));
        if (!cmds) {
            return submit_passthrough_spliced_v1(dev, queue, si, caller_fence);
        }
        uint32_t w = 0U;
        for (uint32_t i = 0; i < si->commandBufferCount; ++i) {
            VkCommandBuffer c = si->pCommandBuffers[i];
            cmds[w++] = c;
            if (i == sentinel_idx) {
                cmds[w++] = ctx.cmd_stage1;
            }
            TrackedCommandBuffer *cb = layer_find_cmd_buf(c);
            if (cb_has_active_post(cb)) {
                cmds[w++] = cb->split_cmd_post;
            }
        }
        VkSubmitInfo mod = *si;
        mod.commandBufferCount = w;
        mod.pCommandBuffers = cmds;
        const VkTimelineSemaphoreSubmitInfo *orig_tl_gpu = find_timeline_info(si->pNext);
        VkHybridFrameSlot *hsl = &dev->hybrid.slots[ctx.hybrid_slot_idx];
        VkResult res = submit_v1_with_slot_recycle(
            dev, queue, &mod, si->pNext, orig_tl_gpu, NULL, caller_fence,
            hsl->recycle_fence, dev->hybrid.tl_slot_done, &dev->hybrid.tl_slot_seq,
            &dev->hybrid.lock, &hsl->recycle_fence_pending, &hsl->slot_done_point);
        if (res == VK_SUCCESS && ctx.postpass_bda) {
            vk_hybrid_commit_head_meta_cache(dev, ctx.hybrid_slot_idx);
        }
        if (cmds != stack_cmds) {
            free(cmds);
        }
        return res;
    }

    /*
     * Stage 1: [prior_cmds..., cmd_pre, ctx.cmd_stage1] -> signals GPU->ANE semaphore
     * Stage 2: ANE executes (+ concurrent GPU top-strip in HYBRID_TILE)
     * Stage 3: [ctx.cmd_stage3, (cmd_post if split), trailing_cmds...] -> signals caller
     */
    uint32_t pre_extra = 0U;
    for (uint32_t i = 0; i < sentinel_idx; ++i) {
        if (cb_has_active_post(layer_find_cmd_buf(si->pCommandBuffers[i]))) {
            pre_extra++;
        }
    }
    bool has_split_post = cb_has_active_post(sentinel_cb);
    uint32_t post_extra = has_split_post ? 1U : 0U;
    for (uint32_t i = sentinel_idx + 1U; i < si->commandBufferCount; ++i) {
        if (cb_has_active_post(layer_find_cmd_buf(si->pCommandBuffers[i]))) {
            post_extra++;
        }
    }

    uint32_t pre_count = sentinel_idx + 2U + pre_extra;
    uint32_t trailing = si->commandBufferCount - (sentinel_idx + 1U);
    uint32_t post_count = 1U + trailing + post_extra;

    VkCommandBuffer stack_pre[SENTINEL_STACK_CMD_CAP];
    VkCommandBuffer stack_post[SENTINEL_STACK_CMD_CAP];
    VkCommandBuffer *pre_cmds = (pre_count <= SENTINEL_STACK_CMD_CAP)
                                    ? stack_pre
                                    : (VkCommandBuffer *)calloc(pre_count, sizeof(VkCommandBuffer));
    VkCommandBuffer *post_cmds = (post_count <= SENTINEL_STACK_CMD_CAP)
                                     ? stack_post
                                     : (VkCommandBuffer *)calloc(post_count, sizeof(VkCommandBuffer));
    if (!pre_cmds || !post_cmds) {
        if (pre_cmds != stack_pre) {
            free(pre_cmds);
        }
        if (post_cmds != stack_post) {
            free(post_cmds);
        }
        return submit_passthrough_spliced_v1(dev, queue, si, caller_fence);
    }

    uint32_t pw = 0U;
    for (uint32_t i = 0; i < sentinel_idx; ++i) {
        VkCommandBuffer c = si->pCommandBuffers[i];
        pre_cmds[pw++] = c;
        TrackedCommandBuffer *cb = layer_find_cmd_buf(c);
        if (cb_has_active_post(cb)) {
            pre_cmds[pw++] = cb->split_cmd_post;
        }
    }
    pre_cmds[pw++] = si->pCommandBuffers[sentinel_idx];
    pre_cmds[pw++] = ctx.cmd_stage1;
    pre_count = pw;

    uint32_t qw = 0U;
    post_cmds[qw++] = ctx.cmd_stage3;
    if (has_split_post) {
        post_cmds[qw++] = sentinel_cb->split_cmd_post;
    }
    for (uint32_t i = sentinel_idx + 1U; i < si->commandBufferCount; ++i) {
        VkCommandBuffer c = si->pCommandBuffers[i];
        post_cmds[qw++] = c;
        TrackedCommandBuffer *cb = layer_find_cmd_buf(c);
        if (cb_has_active_post(cb)) {
            post_cmds[qw++] = cb->split_cmd_post;
        }
    }
    post_count = qw;

    const VkTimelineSemaphoreSubmitInfo *orig_tl = find_timeline_info(si->pNext);
    uint64_t sig_val = ctx.use_timeline ? ctx.tl_point : 0ULL;
    uint64_t wait_out_val = ctx.use_timeline ? ctx.tl_point_out : 0ULL;
    VkSemaphore s1_sig_sem = ctx.use_timeline ? ctx.tl_gpu_to_ane : ctx.slot->sem_gpu_to_ane;
    VkSemaphore s3_wait_sem = ctx.use_timeline ? ctx.tl_ane_to_gpu : ctx.slot->sem_ane_to_gpu;

    /* Stage 1: [prior..., cmd_pre, cmd_pack] -> signal GPU->ANE semaphore */
    VkTimelineSemaphoreSubmitInfo tl1;
    memset(&tl1, 0, sizeof(tl1));
    bool need_tl1 = (orig_tl != NULL) || ctx.use_timeline;
    if (need_tl1) {
        tl1.waitSemaphoreValueCount = orig_tl ? orig_tl->waitSemaphoreValueCount : 0U;
        tl1.pWaitSemaphoreValues = orig_tl ? orig_tl->pWaitSemaphoreValues : NULL;
        tl1.signalSemaphoreValueCount = 1U;
        tl1.pSignalSemaphoreValues = &sig_val;
    }

    VkSubmitInfo s1_batch[2];
    memset(s1_batch, 0, sizeof(s1_batch));
    s1_batch[0].sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    s1_batch[0].pNext = chain_pnext_with_timeline(si->pNext, orig_tl, &tl1, need_tl1);
    s1_batch[0].waitSemaphoreCount = si->waitSemaphoreCount;
    s1_batch[0].pWaitSemaphores = si->pWaitSemaphores;
    s1_batch[0].pWaitDstStageMask = si->pWaitDstStageMask;
    s1_batch[0].commandBufferCount = pre_count;
    s1_batch[0].pCommandBuffers = pre_cmds;
    s1_batch[0].signalSemaphoreCount = 1U;
    s1_batch[0].pSignalSemaphores = &s1_sig_sem;

    uint32_t s1_batch_count = 1U;
    if (ctx.cmd_gpu_concurrent != VK_NULL_HANDLE) {
        /* Batch Stage 2b (HYBRID_TILE top-strip GPU U-Net) immediately behind
         * Stage 1 in the same QueueSubmit call so Stage 1 still signals
         * s1_sig_sem to ANE on completion while Stage 2b is already queued on
         * the GPU without the CPU-side ANE ioctl gap or cross-queue preemption.
         */
        s1_batch[1].sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        s1_batch[1].commandBufferCount = 1U;
        s1_batch[1].pCommandBuffers = &ctx.cmd_gpu_concurrent;
        s1_batch_count = 2U;
    }

    uint64_t t_s1_0 = dev->prof_enabled ? prof_now_ns() : 0ULL;
    VkResult res = dev->vt.QueueSubmit(queue, s1_batch_count, s1_batch, VK_NULL_HANDLE);
    uint64_t t_s1_1 = dev->prof_enabled ? prof_now_ns() : 0ULL;
    if (pre_cmds != stack_pre) {
        free(pre_cmds);
    }
    if (res != VK_SUCCESS) {
        if (post_cmds != stack_post) {
            free(post_cmds);
        }
        return res;
    }

    /* M4: Track in_foreign strictly at submit time after Stage 1 succeeded */
    pthread_mutex_lock(&dev->ane_lock);
    if (dev->ane.program_loaded) {
        if (ctx.bank_idx < ANE_MAX_BANKS) {
            dev->ane.banks[ctx.bank_idx].in_foreign = true;
        }
        if (ctx.is_wsplit && ctx.bank_right_idx < ANE_MAX_BANKS) {
            dev->ane.banks[ctx.bank_right_idx].in_foreign = true;
        }
    }
    pthread_mutex_unlock(&dev->ane_lock);
    if (ctx.uses_hybrid_slot) {
        vk_hybrid_mark_slot_ane_pending(dev, ctx.slot_idx);
    }

    /* Stage 2: ANE bridge (timeline on v3.3, SYNC_FD on v3.2), OUTSIDE locks */
    bool gpu_sem_consumed = false;
    uint64_t t_ane_0 = dev->prof_enabled ? prof_now_ns() : 0ULL;
    bool bridge_ok = execute_ane_bridge_unlocked(
        dev, ctx.slot, ctx.bank_idx, ctx.is_wsplit, ctx.bank_right_idx,
        ctx.use_timeline, ctx.ane_wait_syncobj, ctx.ane_signal_syncobj,
        ctx.tl_point, ctx.tl_point_out, &gpu_sem_consumed);
    uint64_t t_ane_1 = dev->prof_enabled ? prof_now_ns() : 0ULL;

    /* M2: Never queue Stage 3 behind a quarantined session or failed ANE bridge */
    bool quarantined =
        atomic_load_explicit(&dev->ane.session_quarantined, memory_order_acquire) ||
        ane_tracker_is_quarantined(&dev->ane.prog.tracker);

    if (!bridge_ok || quarantined) {
        /*
         * H3 & M1: Post-Stage-1 recovery.
         * - Drain sem_gpu_to_ane if unconsumed (v3.2) or order after tl_gpu_to_ane (v3.3).
         * - Acquire bank in_gpu back from FOREIGN_EXT if not quarantined (record cmd_drain lazily here).
         * - ALWAYS execute split cmd_post + trailing caller cmdbufs and signal caller
         *   semaphores + fence, preserving caller pNext!
         */
        bool need_wait_drain = ctx.use_timeline || !gpu_sem_consumed;
        bool include_foreign_acquire = false;
        if (!quarantined && ctx.slot->cmd_drain != VK_NULL_HANDLE) {
            pthread_mutex_lock(&dev->ane_lock);
            include_foreign_acquire = vk_ane_record_drain_commands_pair(
                dev, ctx.slot->cmd_drain, ctx.bank_copy.in_gpu.buffer,
                ctx.is_wsplit ? ctx.bank_right_copy.in_gpu.buffer : VK_NULL_HANDLE,
                ctx.qf);
            pthread_mutex_unlock(&dev->ane_lock);
        }
        if (include_foreign_acquire) {
            post_cmds[0] = ctx.slot->cmd_drain;
        }
        uint32_t err_cmd_count = include_foreign_acquire ? post_count : (post_count - 1U);
        const VkCommandBuffer *err_cmds =
            include_foreign_acquire ? post_cmds : (err_cmd_count ? &post_cmds[1] : NULL);

        VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        VkTimelineSemaphoreSubmitInfo tl_err;
        memset(&tl_err, 0, sizeof(tl_err));
        bool need_tl_err = (orig_tl != NULL) || ctx.use_timeline;
        if (need_tl_err) {
            tl_err.waitSemaphoreValueCount = need_wait_drain ? 1U : 0U;
            tl_err.pWaitSemaphoreValues = need_wait_drain ? &sig_val : NULL;
            tl_err.signalSemaphoreValueCount = orig_tl ? orig_tl->signalSemaphoreValueCount : 0U;
            tl_err.pSignalSemaphoreValues = orig_tl ? orig_tl->pSignalSemaphoreValues : NULL;
        }

        VkSubmitInfo s_err;
        memset(&s_err, 0, sizeof(s_err));
        s_err.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        s_err.pNext = chain_pnext_with_timeline(si->pNext, orig_tl, &tl_err, need_tl_err);
        s_err.waitSemaphoreCount = need_wait_drain ? 1U : 0U;
        s_err.pWaitSemaphores = need_wait_drain ? &s1_sig_sem : NULL;
        s_err.pWaitDstStageMask = need_wait_drain ? &wait_stage : NULL;
        s_err.commandBufferCount = err_cmd_count;
        s_err.pCommandBuffers = err_cmds;
        s_err.signalSemaphoreCount = si->signalSemaphoreCount;
        s_err.pSignalSemaphores = si->pSignalSemaphores;

        VkResult r2 = submit_v1_with_slot_recycle(
            dev, queue, &s_err, si->pNext, orig_tl, need_tl_err ? &tl_err : NULL, caller_fence,
            ctx.slot->recycle_fence, dev->ane.tl_slot_done, &dev->ane.tl_slot_seq,
            &dev->ane_lock, &ctx.slot->recycle_fence_pending, &ctx.slot->slot_done_point);
        if (post_cmds != stack_post) {
            free(post_cmds);
        }

        if (r2 != VK_SUCCESS && dev->vt.QueueWaitIdle) {
            (void)dev->vt.QueueWaitIdle(queue);
        }
        if (r2 == VK_SUCCESS && include_foreign_acquire) {
            pthread_mutex_lock(&dev->ane_lock);
            if (ctx.bank_idx < ANE_MAX_BANKS) {
                dev->ane.banks[ctx.bank_idx].in_foreign = false;
            }
            if (ctx.is_wsplit && ctx.bank_right_idx < ANE_MAX_BANKS) {
                dev->ane.banks[ctx.bank_right_idx].in_foreign = false;
            }
            pthread_mutex_unlock(&dev->ane_lock);
        }
        return r2;
    }

    /* Stage 2b (HYBRID_TILE) was batched right behind Stage 1 above. */
    uint64_t t_sgpu_0 = 0ULL;
    uint64_t t_sgpu_1 = 0ULL;

    /* Stage 3: wait ANE->GPU semaphore -> [cmd_stage3, (cmd_post), trailing] -> caller signals + fence */
    VkTimelineSemaphoreSubmitInfo tl3;
    memset(&tl3, 0, sizeof(tl3));
    bool need_tl3 = (orig_tl != NULL) || ctx.use_timeline;
    if (need_tl3) {
        tl3.waitSemaphoreValueCount = 1U;
        tl3.pWaitSemaphoreValues = &wait_out_val;
        tl3.signalSemaphoreValueCount = orig_tl ? orig_tl->signalSemaphoreValueCount : 0U;
        tl3.pSignalSemaphoreValues = orig_tl ? orig_tl->pSignalSemaphoreValues : NULL;
    }

    VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    VkSubmitInfo s3;
    memset(&s3, 0, sizeof(s3));
    s3.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    s3.pNext = chain_pnext_with_timeline(si->pNext, orig_tl, &tl3, need_tl3);
    s3.waitSemaphoreCount = 1U;
    s3.pWaitSemaphores = &s3_wait_sem;
    s3.pWaitDstStageMask = &wait_stage;
    s3.commandBufferCount = post_count;
    s3.pCommandBuffers = post_cmds;
    s3.signalSemaphoreCount = si->signalSemaphoreCount;
    s3.pSignalSemaphores = si->pSignalSemaphores;

    uint64_t t_s3_0 = dev->prof_enabled ? prof_now_ns() : 0ULL;
    res = submit_v1_with_slot_recycle(
        dev, queue, &s3, si->pNext, orig_tl, need_tl3 ? &tl3 : NULL, caller_fence,
        ctx.slot->recycle_fence, dev->ane.tl_slot_done, &dev->ane.tl_slot_seq,
        &dev->ane_lock, &ctx.slot->recycle_fence_pending, &ctx.slot->slot_done_point);
    uint64_t t_s3_1 = dev->prof_enabled ? prof_now_ns() : 0ULL;
    if (res == VK_SUCCESS) {
        if (ctx.postpass_bda) {
            vk_hybrid_commit_head_meta_cache(dev, ctx.slot_idx);
        }
        if (dev->prof_enabled) {
            if (ctx.route == VK_HYBRID_ROUTE_HYBRID_TILE && !ctx.is_wsplit &&
                ctx.slot_idx < ANE_FRAME_SLOTS && dev->prof_qp != VK_NULL_HANDLE) {
                dev->prof_slot_has_ts[ctx.slot_idx] = true;
            }
            prof_record_frame(dev, ctx.route, sentinel_cb->sentinel_hdr.width, sentinel_cb->sentinel_hdr.height,
                              ctx.prof_wait_ns, ctx.prof_rec_ns,
                              t_s1_1 - t_s1_0, t_ane_1 - t_ane_0, t_sgpu_1 - t_sgpu_0, t_s3_1 - t_s3_0);
        }
    } else if (dev->vt.QueueWaitIdle) {
        (void)dev->vt.QueueWaitIdle(queue);
    }
    if (post_cmds != stack_post) {
        free(post_cmds);
    }
    return res;
}

static VkResult submit_one_with_sentinel_v1(
    DeviceData *dev,
    VkQueue queue,
    uint32_t qf,
    const VkSubmitInfo *si,
    uint32_t sentinel_idx,
    TrackedCommandBuffer *sentinel_cb,
    VkFence caller_fence)
{
    vk_hybrid_submit_begin(dev);
    VkResult res = submit_one_with_sentinel_v1_impl(
        dev, queue, qf, si, sentinel_idx, sentinel_cb, caller_fence);
    vk_hybrid_submit_end(dev);
    return res;
}

VKAPI_ATTR VkResult VKAPI_CALL layer_vkQueueSubmit(
    VkQueue queue,
    uint32_t submitCount,
    const VkSubmitInfo *pSubmits,
    VkFence fence)
{
    TrackedQueue *tq = layer_find_queue(queue);
    DeviceData *dev = tq ? tq->dev : layer_find_device(vk_dispatch_key(queue));
    if (!dev || !dev->vt.QueueSubmit) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }

    /* Fast path: scan for any interceptable sentinel OR any split cmd_post requiring splicing */
    bool need_intercept = false;
    if (pSubmits) {
        for (uint32_t s = 0; s < submitCount && !need_intercept; ++s) {
            for (uint32_t c = 0; c < pSubmits[s].commandBufferCount; ++c) {
                TrackedCommandBuffer *cb = layer_find_cmd_buf(pSubmits[s].pCommandBuffers[c]);
                if (cb_can_run_sentinel(dev, cb) || cb_has_active_post(cb) ||
                    (cb && cb->reset.mlfi_split_count > 0U)) {
                    need_intercept = true;
                    break;
                }
            }
        }
    }
    if (!need_intercept) {
        return dev->vt.QueueSubmit(queue, submitCount, pSubmits, fence);
    }

    uint32_t qf = tq ? tq->queue_family_index : 0U;
    for (uint32_t s = 0; s < submitCount; ++s) {
        VkFence sub_fence = (s + 1U == submitCount) ? fence : VK_NULL_HANDLE;
        const VkSubmitInfo *si = &pSubmits[s];

        uint32_t start = 0U;
        while (start < si->commandBufferCount || (start == 0U && si->commandBufferCount == 0U)) {
            uint32_t spec_idx = UINT32_MAX;
            TrackedCommandBuffer *spec_cb = NULL;
            bool spec_is_mlfi = false;
            uint32_t end = si->commandBufferCount;
            for (uint32_t c = start; c < si->commandBufferCount; ++c) {
                TrackedCommandBuffer *cb = layer_find_cmd_buf(si->pCommandBuffers[c]);
                bool is_up = cb_can_run_sentinel(dev, cb);
                bool is_mlfi = (!is_up && cb && cb->reset.mlfi_split_count > 0U);
                if (is_up || is_mlfi) {
                    if (!spec_cb) {
                        spec_idx = c;
                        spec_cb = cb;
                        spec_is_mlfi = is_mlfi;
                    } else {
                        end = c;
                        break;
                    }
                }
            }
            VkSubmitInfo chunk = *si;
            chunk.commandBufferCount = end - start;
            chunk.pCommandBuffers = si->pCommandBuffers + start;
            if (start > 0U) {
                chunk.waitSemaphoreCount = 0U;
                chunk.pWaitSemaphores = NULL;
                chunk.pWaitDstStageMask = NULL;
            }
            bool is_last = (end >= si->commandBufferCount);
            if (!is_last) {
                chunk.signalSemaphoreCount = 0U;
                chunk.pSignalSemaphores = NULL;
            }
            VkFence chunk_fence = is_last ? sub_fence : VK_NULL_HANDLE;
            VkResult res;
            if (spec_cb && !spec_is_mlfi) {
                res = submit_one_with_sentinel_v1(dev, queue, qf, &chunk, spec_idx - start, spec_cb, chunk_fence);
            } else if (spec_cb && spec_is_mlfi) {
                res = vk_mlfi_submit_one(dev, queue, qf, &chunk, spec_idx - start, spec_cb, chunk_fence);
            } else {
                res = submit_passthrough_spliced_v1(dev, queue, &chunk, chunk_fence);
            }
            if (res != VK_SUCCESS) {
                return res;
            }
            if (is_last) {
                break;
            }
            start = end;
        }
    }
    return VK_SUCCESS;
}

static VkResult submit_passthrough_spliced_v2(
    DeviceData *dev,
    VkQueue queue,
    const VkSubmitInfo2 *si,
    VkFence caller_fence)
{
    uint32_t extra = 0U;
    for (uint32_t i = 0; i < si->commandBufferInfoCount; ++i) {
        if (cb_has_active_post(layer_find_cmd_buf(si->pCommandBufferInfos[i].commandBuffer))) {
            extra++;
        }
    }
    if (extra == 0U) {
        return dev->vt.QueueSubmit2(queue, 1U, si, caller_fence);
    }

    uint32_t total = si->commandBufferInfoCount + extra;
    VkCommandBufferSubmitInfo stack_cmds[SENTINEL_STACK_CMD_CAP];
    VkCommandBufferSubmitInfo *cmds =
        (total <= SENTINEL_STACK_CMD_CAP)
            ? stack_cmds
            : (VkCommandBufferSubmitInfo *)calloc(total, sizeof(*cmds));
    if (!cmds) {
        return dev->vt.QueueSubmit2(queue, 1U, si, caller_fence);
    }
    uint32_t w = 0U;
    for (uint32_t i = 0; i < si->commandBufferInfoCount; ++i) {
        cmds[w++] = si->pCommandBufferInfos[i];
        TrackedCommandBuffer *cb = layer_find_cmd_buf(si->pCommandBufferInfos[i].commandBuffer);
        if (cb_has_active_post(cb)) {
            memset(&cmds[w], 0, sizeof(cmds[w]));
            cmds[w].sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
            cmds[w].commandBuffer = cb->split_cmd_post;
            cmds[w].deviceMask = si->pCommandBufferInfos[i].deviceMask;
            w++;
        }
    }

    VkSubmitInfo2 mod = *si;
    mod.commandBufferInfoCount = w;
    mod.pCommandBufferInfos = cmds;
    VkResult res = dev->vt.QueueSubmit2(queue, 1U, &mod, caller_fence);
    if (cmds != stack_cmds) {
        free(cmds);
    }
    return res;
}

static VkResult submit_one_with_sentinel_v2_impl(
    DeviceData *dev,
    VkQueue queue,
    uint32_t qf,
    const VkSubmitInfo2 *si,
    uint32_t sentinel_idx,
    TrackedCommandBuffer *sentinel_cb,
    VkFence caller_fence)
{
    PreparedSubmitCtx ctx;
    if (!prepare_sentinel_submit(dev, qf, sentinel_cb, &ctx)) {
        return submit_passthrough_spliced_v2(dev, queue, si, caller_fence);
    }

    /* Fast single-submit path for 100% Borealis GPU_FP16 mode (zero ANE sync overhead) */
    if (ctx.route == VK_HYBRID_ROUTE_GPU_FP16) {
        uint32_t extra = 1U;
        for (uint32_t i = 0; i < si->commandBufferInfoCount; ++i) {
            if (cb_has_active_post(layer_find_cmd_buf(si->pCommandBufferInfos[i].commandBuffer))) {
                extra++;
            }
        }
        uint32_t total = si->commandBufferInfoCount + extra;
        VkCommandBufferSubmitInfo stack_cmds[SENTINEL_STACK_CMD_CAP];
        VkCommandBufferSubmitInfo *cmds =
            (total <= SENTINEL_STACK_CMD_CAP)
                ? stack_cmds
                : (VkCommandBufferSubmitInfo *)calloc(total, sizeof(*cmds));
        if (!cmds) {
            return submit_passthrough_spliced_v2(dev, queue, si, caller_fence);
        }
        uint32_t w = 0U;
        for (uint32_t i = 0; i < si->commandBufferInfoCount; ++i) {
            cmds[w++] = si->pCommandBufferInfos[i];
            if (i == sentinel_idx) {
                memset(&cmds[w], 0, sizeof(cmds[w]));
                cmds[w].sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
                cmds[w].commandBuffer = ctx.cmd_stage1;
                cmds[w].deviceMask = si->pCommandBufferInfos[i].deviceMask;
                w++;
            }
            TrackedCommandBuffer *cb = layer_find_cmd_buf(si->pCommandBufferInfos[i].commandBuffer);
            if (cb_has_active_post(cb)) {
                memset(&cmds[w], 0, sizeof(cmds[w]));
                cmds[w].sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
                cmds[w].commandBuffer = cb->split_cmd_post;
                cmds[w].deviceMask = si->pCommandBufferInfos[i].deviceMask;
                w++;
            }
        }
        VkSubmitInfo2 mod = *si;
        mod.commandBufferInfoCount = w;
        mod.pCommandBufferInfos = cmds;
        VkHybridFrameSlot *hsl = &dev->hybrid.slots[ctx.hybrid_slot_idx];
        VkResult res = submit_v2_with_slot_recycle(
            dev, queue, &mod, caller_fence,
            hsl->recycle_fence, dev->hybrid.tl_slot_done, &dev->hybrid.tl_slot_seq,
            &dev->hybrid.lock, &hsl->recycle_fence_pending, &hsl->slot_done_point);
        if (res == VK_SUCCESS && ctx.postpass_bda) {
            vk_hybrid_commit_head_meta_cache(dev, ctx.hybrid_slot_idx);
        }
        if (cmds != stack_cmds) {
            free(cmds);
        }
        return res;
    }

    uint32_t pre_extra = 0U;
    for (uint32_t i = 0; i < sentinel_idx; ++i) {
        if (cb_has_active_post(layer_find_cmd_buf(si->pCommandBufferInfos[i].commandBuffer))) {
            pre_extra++;
        }
    }
    bool has_split_post = cb_has_active_post(sentinel_cb);
    uint32_t post_extra = has_split_post ? 1U : 0U;
    for (uint32_t i = sentinel_idx + 1U; i < si->commandBufferInfoCount; ++i) {
        if (cb_has_active_post(layer_find_cmd_buf(si->pCommandBufferInfos[i].commandBuffer))) {
            post_extra++;
        }
    }

    uint32_t pre_count = sentinel_idx + 2U + pre_extra;
    uint32_t trailing = si->commandBufferInfoCount - (sentinel_idx + 1U);
    uint32_t post_count = 1U + trailing + post_extra;

    VkCommandBufferSubmitInfo stack_pre[SENTINEL_STACK_CMD_CAP];
    VkCommandBufferSubmitInfo stack_post[SENTINEL_STACK_CMD_CAP];
    VkCommandBufferSubmitInfo *pre_cmds =
        (pre_count <= SENTINEL_STACK_CMD_CAP)
            ? stack_pre
            : (VkCommandBufferSubmitInfo *)calloc(pre_count, sizeof(*pre_cmds));
    VkCommandBufferSubmitInfo *post_cmds =
        (post_count <= SENTINEL_STACK_CMD_CAP)
            ? stack_post
            : (VkCommandBufferSubmitInfo *)calloc(post_count, sizeof(*post_cmds));
    if (!pre_cmds || !post_cmds) {
        if (pre_cmds != stack_pre) {
            free(pre_cmds);
        }
        if (post_cmds != stack_post) {
            free(post_cmds);
        }
        return submit_passthrough_spliced_v2(dev, queue, si, caller_fence);
    }

    uint32_t pw = 0U;
    for (uint32_t i = 0; i < sentinel_idx; ++i) {
        pre_cmds[pw++] = si->pCommandBufferInfos[i];
        TrackedCommandBuffer *cb = layer_find_cmd_buf(si->pCommandBufferInfos[i].commandBuffer);
        if (cb_has_active_post(cb)) {
            memset(&pre_cmds[pw], 0, sizeof(pre_cmds[pw]));
            pre_cmds[pw].sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
            pre_cmds[pw].commandBuffer = cb->split_cmd_post;
            pre_cmds[pw].deviceMask = si->pCommandBufferInfos[i].deviceMask;
            pw++;
        }
    }
    pre_cmds[pw++] = si->pCommandBufferInfos[sentinel_idx];
    memset(&pre_cmds[pw], 0, sizeof(pre_cmds[pw]));
    pre_cmds[pw].sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
    pre_cmds[pw].commandBuffer = ctx.cmd_stage1;
    pre_cmds[pw].deviceMask = si->pCommandBufferInfos[sentinel_idx].deviceMask;
    pw++;
    pre_count = pw;

    uint32_t qw = 0U;
    memset(&post_cmds[qw], 0, sizeof(post_cmds[qw]));
    post_cmds[qw].sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
    post_cmds[qw].commandBuffer = ctx.cmd_stage3;
    post_cmds[qw].deviceMask = si->pCommandBufferInfos[sentinel_idx].deviceMask;
    qw++;
    if (has_split_post) {
        memset(&post_cmds[qw], 0, sizeof(post_cmds[qw]));
        post_cmds[qw].sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
        post_cmds[qw].commandBuffer = sentinel_cb->split_cmd_post;
        post_cmds[qw].deviceMask = si->pCommandBufferInfos[sentinel_idx].deviceMask;
        qw++;
    }
    for (uint32_t i = sentinel_idx + 1U; i < si->commandBufferInfoCount; ++i) {
        post_cmds[qw++] = si->pCommandBufferInfos[i];
        TrackedCommandBuffer *cb = layer_find_cmd_buf(si->pCommandBufferInfos[i].commandBuffer);
        if (cb_has_active_post(cb)) {
            memset(&post_cmds[qw], 0, sizeof(post_cmds[qw]));
            post_cmds[qw].sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
            post_cmds[qw].commandBuffer = cb->split_cmd_post;
            post_cmds[qw].deviceMask = si->pCommandBufferInfos[i].deviceMask;
            qw++;
        }
    }
    post_count = qw;

    VkSemaphoreSubmitInfo sig_ane;
    memset(&sig_ane, 0, sizeof(sig_ane));
    sig_ane.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
    sig_ane.semaphore = ctx.use_timeline ? ctx.tl_gpu_to_ane : ctx.slot->sem_gpu_to_ane;
    sig_ane.value = ctx.use_timeline ? ctx.tl_point : 0ULL;
    sig_ane.stageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;

    VkSubmitInfo2 s1_batch[2];
    memset(s1_batch, 0, sizeof(s1_batch));
    s1_batch[0].sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
    s1_batch[0].pNext = si->pNext;
    s1_batch[0].flags = si->flags;
    s1_batch[0].waitSemaphoreInfoCount = si->waitSemaphoreInfoCount;
    s1_batch[0].pWaitSemaphoreInfos = si->pWaitSemaphoreInfos;
    s1_batch[0].commandBufferInfoCount = pre_count;
    s1_batch[0].pCommandBufferInfos = pre_cmds;
    s1_batch[0].signalSemaphoreInfoCount = 1U;
    s1_batch[0].pSignalSemaphoreInfos = &sig_ane;

    VkCommandBufferSubmitInfo cbi_gpu;
    uint32_t s1_batch_count = 1U;
    if (ctx.cmd_gpu_concurrent != VK_NULL_HANDLE) {
        /* Batch Stage 2b (HYBRID_TILE top-strip GPU U-Net) immediately behind
         * Stage 1 in the same QueueSubmit2 call so Stage 1 still signals
         * sig_ane to ANE on completion while Stage 2b is already queued on
         * the GPU without the CPU-side ANE ioctl gap or cross-queue preemption.
         */
        memset(&cbi_gpu, 0, sizeof(cbi_gpu));
        cbi_gpu.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
        cbi_gpu.commandBuffer = ctx.cmd_gpu_concurrent;
        cbi_gpu.deviceMask = si->pCommandBufferInfos[sentinel_idx].deviceMask;

        s1_batch[1].sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
        s1_batch[1].commandBufferInfoCount = 1U;
        s1_batch[1].pCommandBufferInfos = &cbi_gpu;
        s1_batch_count = 2U;
    }

    uint64_t t_s1_0 = dev->prof_enabled ? prof_now_ns() : 0ULL;
    VkResult res = dev->vt.QueueSubmit2(queue, s1_batch_count, s1_batch, VK_NULL_HANDLE);
    uint64_t t_s1_1 = dev->prof_enabled ? prof_now_ns() : 0ULL;
    if (pre_cmds != stack_pre) {
        free(pre_cmds);
    }
    if (res != VK_SUCCESS) {
        if (post_cmds != stack_post) {
            free(post_cmds);
        }
        return res;
    }

    /* M4: Track in_foreign strictly at submit time */
    pthread_mutex_lock(&dev->ane_lock);
    if (dev->ane.program_loaded) {
        if (ctx.bank_idx < ANE_MAX_BANKS) {
            dev->ane.banks[ctx.bank_idx].in_foreign = true;
        }
        if (ctx.is_wsplit && ctx.bank_right_idx < ANE_MAX_BANKS) {
            dev->ane.banks[ctx.bank_right_idx].in_foreign = true;
        }
    }
    pthread_mutex_unlock(&dev->ane_lock);
    if (ctx.uses_hybrid_slot) {
        vk_hybrid_mark_slot_ane_pending(dev, ctx.slot_idx);
    }

    bool gpu_sem_consumed = false;
    uint64_t t_ane_0 = dev->prof_enabled ? prof_now_ns() : 0ULL;
    bool bridge_ok = execute_ane_bridge_unlocked(
        dev, ctx.slot, ctx.bank_idx, ctx.is_wsplit, ctx.bank_right_idx,
        ctx.use_timeline, ctx.ane_wait_syncobj, ctx.ane_signal_syncobj,
        ctx.tl_point, ctx.tl_point_out, &gpu_sem_consumed);
    uint64_t t_ane_1 = dev->prof_enabled ? prof_now_ns() : 0ULL;

    bool quarantined =
        atomic_load_explicit(&dev->ane.session_quarantined, memory_order_acquire) ||
        ane_tracker_is_quarantined(&dev->ane.prog.tracker);

    if (!bridge_ok || quarantined) {
        bool need_wait_drain = ctx.use_timeline || !gpu_sem_consumed;
        bool include_foreign_acquire = false;
        if (!quarantined && ctx.slot->cmd_drain != VK_NULL_HANDLE) {
            pthread_mutex_lock(&dev->ane_lock);
            include_foreign_acquire = vk_ane_record_drain_commands_pair(
                dev, ctx.slot->cmd_drain, ctx.bank_copy.in_gpu.buffer,
                ctx.is_wsplit ? ctx.bank_right_copy.in_gpu.buffer : VK_NULL_HANDLE,
                ctx.qf);
            pthread_mutex_unlock(&dev->ane_lock);
        }
        if (include_foreign_acquire) {
            post_cmds[0].commandBuffer = ctx.slot->cmd_drain;
        }
        uint32_t err_cmd_count = include_foreign_acquire ? post_count : (post_count - 1U);
        const VkCommandBufferSubmitInfo *err_cmds =
            include_foreign_acquire ? post_cmds : (err_cmd_count ? &post_cmds[1] : NULL);

        VkSemaphoreSubmitInfo wait_drain;
        memset(&wait_drain, 0, sizeof(wait_drain));
        wait_drain.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
        wait_drain.semaphore = sig_ane.semaphore;
        wait_drain.value = sig_ane.value;
        wait_drain.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;

        VkSubmitInfo2 s_err;
        memset(&s_err, 0, sizeof(s_err));
        s_err.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
        s_err.pNext = si->pNext;
        s_err.flags = si->flags;
        s_err.waitSemaphoreInfoCount = need_wait_drain ? 1U : 0U;
        s_err.pWaitSemaphoreInfos = need_wait_drain ? &wait_drain : NULL;
        s_err.commandBufferInfoCount = err_cmd_count;
        s_err.pCommandBufferInfos = err_cmds;
        s_err.signalSemaphoreInfoCount = si->signalSemaphoreInfoCount;
        s_err.pSignalSemaphoreInfos = si->pSignalSemaphoreInfos;

        VkResult r2 = submit_v2_with_slot_recycle(
            dev, queue, &s_err, caller_fence,
            ctx.slot->recycle_fence, dev->ane.tl_slot_done, &dev->ane.tl_slot_seq,
            &dev->ane_lock, &ctx.slot->recycle_fence_pending, &ctx.slot->slot_done_point);
        if (post_cmds != stack_post) {
            free(post_cmds);
        }

        if (r2 != VK_SUCCESS && dev->vt.QueueWaitIdle) {
            (void)dev->vt.QueueWaitIdle(queue);
        }
        if (r2 == VK_SUCCESS && include_foreign_acquire) {
            pthread_mutex_lock(&dev->ane_lock);
            if (ctx.bank_idx < ANE_MAX_BANKS) {
                dev->ane.banks[ctx.bank_idx].in_foreign = false;
            }
            if (ctx.is_wsplit && ctx.bank_right_idx < ANE_MAX_BANKS) {
                dev->ane.banks[ctx.bank_right_idx].in_foreign = false;
            }
            pthread_mutex_unlock(&dev->ane_lock);
        }
        return r2;
    }

    /* Stage 2b (HYBRID_TILE) was batched right behind Stage 1 above. */
    uint64_t t_sgpu_0 = 0ULL;
    uint64_t t_sgpu_1 = 0ULL;

    VkSemaphoreSubmitInfo wait_ane;
    memset(&wait_ane, 0, sizeof(wait_ane));
    wait_ane.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
    wait_ane.semaphore = ctx.use_timeline ? ctx.tl_ane_to_gpu : ctx.slot->sem_ane_to_gpu;
    wait_ane.value = ctx.use_timeline ? ctx.tl_point_out : 0ULL;
    wait_ane.stageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;

    VkSubmitInfo2 s3;
    memset(&s3, 0, sizeof(s3));
    s3.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
    s3.pNext = si->pNext;
    s3.flags = si->flags;
    s3.waitSemaphoreInfoCount = 1U;
    s3.pWaitSemaphoreInfos = &wait_ane;
    s3.commandBufferInfoCount = post_count;
    s3.pCommandBufferInfos = post_cmds;
    s3.signalSemaphoreInfoCount = si->signalSemaphoreInfoCount;
    s3.pSignalSemaphoreInfos = si->pSignalSemaphoreInfos;

    uint64_t t_s3_0 = dev->prof_enabled ? prof_now_ns() : 0ULL;
    res = submit_v2_with_slot_recycle(
        dev, queue, &s3, caller_fence,
        ctx.slot->recycle_fence, dev->ane.tl_slot_done, &dev->ane.tl_slot_seq,
        &dev->ane_lock, &ctx.slot->recycle_fence_pending, &ctx.slot->slot_done_point);
    uint64_t t_s3_1 = dev->prof_enabled ? prof_now_ns() : 0ULL;
    if (res == VK_SUCCESS) {
        if (ctx.postpass_bda) {
            vk_hybrid_commit_head_meta_cache(dev, ctx.slot_idx);
        }
        if (dev->prof_enabled) {
            if (ctx.route == VK_HYBRID_ROUTE_HYBRID_TILE && !ctx.is_wsplit &&
                ctx.slot_idx < ANE_FRAME_SLOTS && dev->prof_qp != VK_NULL_HANDLE) {
                dev->prof_slot_has_ts[ctx.slot_idx] = true;
            }
            prof_record_frame(dev, ctx.route, sentinel_cb->sentinel_hdr.width, sentinel_cb->sentinel_hdr.height,
                              ctx.prof_wait_ns, ctx.prof_rec_ns,
                              t_s1_1 - t_s1_0, t_ane_1 - t_ane_0, t_sgpu_1 - t_sgpu_0, t_s3_1 - t_s3_0);
        }
    } else if (dev->vt.QueueWaitIdle) {
        (void)dev->vt.QueueWaitIdle(queue);
    }
    if (post_cmds != stack_post) {
        free(post_cmds);
    }
    return res;
}

static VkResult submit_one_with_sentinel_v2(
    DeviceData *dev,
    VkQueue queue,
    uint32_t qf,
    const VkSubmitInfo2 *si,
    uint32_t sentinel_idx,
    TrackedCommandBuffer *sentinel_cb,
    VkFence caller_fence)
{
    vk_hybrid_submit_begin(dev);
    VkResult res = submit_one_with_sentinel_v2_impl(
        dev, queue, qf, si, sentinel_idx, sentinel_cb, caller_fence);
    vk_hybrid_submit_end(dev);
    return res;
}

VKAPI_ATTR VkResult VKAPI_CALL layer_vkQueueSubmit2(
    VkQueue queue,
    uint32_t submitCount,
    const VkSubmitInfo2 *pSubmits,
    VkFence fence)
{
    TrackedQueue *tq = layer_find_queue(queue);
    DeviceData *dev = tq ? tq->dev : layer_find_device(vk_dispatch_key(queue));
    if (!dev || !dev->vt.QueueSubmit2) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }

    bool need_intercept = false;
    if (pSubmits) {
        for (uint32_t s = 0; s < submitCount && !need_intercept; ++s) {
            for (uint32_t c = 0; c < pSubmits[s].commandBufferInfoCount; ++c) {
                TrackedCommandBuffer *cb =
                    layer_find_cmd_buf(pSubmits[s].pCommandBufferInfos[c].commandBuffer);
                if (cb_can_run_sentinel(dev, cb) || cb_has_active_post(cb) ||
                    (cb && cb->reset.mlfi_split_count > 0U)) {
                    need_intercept = true;
                    break;
                }
            }
        }
    }
    if (!need_intercept) {
        return dev->vt.QueueSubmit2(queue, submitCount, pSubmits, fence);
    }

    uint32_t qf = tq ? tq->queue_family_index : 0U;
    for (uint32_t s = 0; s < submitCount; ++s) {
        VkFence sub_fence = (s + 1U == submitCount) ? fence : VK_NULL_HANDLE;
        const VkSubmitInfo2 *si = &pSubmits[s];

        uint32_t start = 0U;
        while (start < si->commandBufferInfoCount || (start == 0U && si->commandBufferInfoCount == 0U)) {
            uint32_t spec_idx = UINT32_MAX;
            TrackedCommandBuffer *spec_cb = NULL;
            bool spec_is_mlfi = false;
            uint32_t end = si->commandBufferInfoCount;
            for (uint32_t c = start; c < si->commandBufferInfoCount; ++c) {
                TrackedCommandBuffer *cb =
                    layer_find_cmd_buf(si->pCommandBufferInfos[c].commandBuffer);
                bool is_up = cb_can_run_sentinel(dev, cb);
                bool is_mlfi = (!is_up && cb && cb->reset.mlfi_split_count > 0U);
                if (is_up || is_mlfi) {
                    if (!spec_cb) {
                        spec_idx = c;
                        spec_cb = cb;
                        spec_is_mlfi = is_mlfi;
                    } else {
                        end = c;
                        break;
                    }
                }
            }
            VkSubmitInfo2 chunk = *si;
            chunk.commandBufferInfoCount = end - start;
            chunk.pCommandBufferInfos = si->pCommandBufferInfos + start;
            if (start > 0U) {
                chunk.waitSemaphoreInfoCount = 0U;
                chunk.pWaitSemaphoreInfos = NULL;
            }
            bool is_last = (end >= si->commandBufferInfoCount);
            if (!is_last) {
                chunk.signalSemaphoreInfoCount = 0U;
                chunk.pSignalSemaphoreInfos = NULL;
            }
            VkFence chunk_fence = is_last ? sub_fence : VK_NULL_HANDLE;
            VkResult res;
            if (spec_cb && !spec_is_mlfi) {
                res = submit_one_with_sentinel_v2(dev, queue, qf, &chunk, spec_idx - start, spec_cb, chunk_fence);
            } else if (spec_cb && spec_is_mlfi) {
                res = vk_mlfi_submit2_one(dev, queue, qf, &chunk, spec_idx - start, spec_cb, chunk_fence);
            } else {
                res = submit_passthrough_spliced_v2(dev, queue, &chunk, chunk_fence);
            }
            if (res != VK_SUCCESS) {
                return res;
            }
            if (is_last) {
                break;
            }
            start = end;
        }
    }
    return VK_SUCCESS;
}
