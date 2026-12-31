/* SPDX-License-Identifier: MIT */
#ifndef AURORA_FSR4_ANE_LAYER_INTERNAL_H
#define AURORA_FSR4_ANE_LAYER_INTERNAL_H

#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif

#include <vulkan/vulkan.h>
#include <vulkan/vk_layer.h>

#ifndef VK_EXT_descriptor_heap
typedef struct VkDeviceAddressRangeEXT {
    VkDeviceAddress address;
    VkDeviceSize    size;
} VkDeviceAddressRangeEXT;

typedef struct VkBindHeapInfoEXT {
    VkStructureType         sType;
    const void             *pNext;
    VkDeviceAddressRangeEXT heapRange;
    VkDeviceSize            reservedRangeOffset;
    VkDeviceSize            reservedRangeSize;
} VkBindHeapInfoEXT;

typedef struct VkHostAddressRangeConstEXT {
    const void *address;
    size_t      size;
} VkHostAddressRangeConstEXT;

typedef struct VkPushDataInfoEXT {
    VkStructureType            sType;
    const void                *pNext;
    uint32_t                   offset;
    VkHostAddressRangeConstEXT data;
} VkPushDataInfoEXT;

typedef void (VKAPI_PTR *PFN_vkCmdBindResourceHeapEXT)(
    VkCommandBuffer          commandBuffer,
    const VkBindHeapInfoEXT *pBindInfo);
typedef void (VKAPI_PTR *PFN_vkCmdBindSamplerHeapEXT)(
    VkCommandBuffer          commandBuffer,
    const VkBindHeapInfoEXT *pBindInfo);
typedef void (VKAPI_PTR *PFN_vkCmdPushDataEXT)(
    VkCommandBuffer          commandBuffer,
    const VkPushDataInfoEXT *pPushDataInfo);
#endif

#include "ane_h16_runtime.h"
#include "fsr4_ane_protocol.h"
#include "vk_hybrid_exec.h"
#include "vk_mlfi_exec.h"

#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LAYER_NAME                  "VK_LAYER_AURORA_fsr4_ane"
#define LAYER_DESCRIPTION           "Aurora Apple Neural Engine zero-copy FSR 4 U-Net offload layer"
#define LAYER_IMPL_VERSION          2U
#define LAYER_API_VERSION           VK_MAKE_API_VERSION(0, 1, 4, 0)

#define LAYER_EXPORT                __attribute__((visibility("default")))

#define MAX_TRACKED_SETS            8U
#define MAX_TRACKED_BINDINGS        16U
#define HASH_BUCKETS                256U
#define CMD_BUF_HASH_BUCKETS        4096U
#define CMD_POOL_HASH_BUCKETS       256U
#define IMAGE_HASH_BUCKETS          8192U
#define CMD_BUF_LOCK_SHARDS         64U
#define IMAGE_LOCK_SHARDS           64U
#define LAYER_PUSH_SHADOW_SIZE      256U
#define MAX_INLINE_PUSH_DESC_INFOS  2U

/* Per-in-flight-frame descriptor & command buffer ring (H2) */
#define ANE_FRAME_SLOTS             3U
/* Runtime surface banks: up to 6 on ABI v3.3+ (3 single-tile, 6 W-split = 3 frames in flight),
 * with automatic fallback to 4 on ABI v3.3 kernels capped at 4 banks, and 1 on ABI v3.2 */
#define ANE_MAX_BANKS               6U

/* Logging helper gated by AURORA_FSR4_ANE_DEBUG=1 (or always for errors) */
void layer_log_info(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
void layer_log_warn(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
void layer_log_err(const char *fmt, ...) __attribute__((format(printf, 1, 2)));

static inline void *vk_dispatch_key(const void *handle) {
    return *(void *const *)handle;
}

/* Instance dispatch table */
typedef struct InstanceDispatch {
    PFN_vkGetInstanceProcAddr                          GetInstanceProcAddr;
    PFN_vkDestroyInstance                              DestroyInstance;
    PFN_vkEnumeratePhysicalDevices                     EnumeratePhysicalDevices;
    PFN_vkEnumerateDeviceExtensionProperties           EnumerateDeviceExtensionProperties;
    PFN_vkGetPhysicalDeviceProperties                  GetPhysicalDeviceProperties;
    PFN_vkGetPhysicalDeviceFeatures2                   GetPhysicalDeviceFeatures2;
    PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR GetPhysicalDeviceCooperativeMatrixPropertiesKHR;
    PFN_vkGetPhysicalDeviceMemoryProperties            GetPhysicalDeviceMemoryProperties;
    PFN_vkGetPhysicalDeviceExternalBufferProperties    GetPhysicalDeviceExternalBufferProperties;
    PFN_vkGetPhysicalDeviceExternalSemaphoreProperties GetPhysicalDeviceExternalSemaphoreProperties;
    PFN_vkCreateDevice                                 CreateDevice;
} InstanceDispatch;

typedef struct InstanceData {
    VkInstance            instance;
    void                 *dispatch_key;
    InstanceDispatch      vt;
    uint32_t              api_version;
    struct InstanceData  *next;
} InstanceData;

typedef struct PhysicalDeviceMapEntry {
    void                           *dispatch_key;
    VkPhysicalDevice                phys_dev;
    InstanceData                   *inst;
    struct PhysicalDeviceMapEntry  *next;
} PhysicalDeviceMapEntry;

/* Device dispatch table */
typedef struct DeviceDispatch {
    PFN_vkGetDeviceProcAddr            GetDeviceProcAddr;
    PFN_vkDestroyDevice                DestroyDevice;
    PFN_vkGetDeviceQueue               GetDeviceQueue;
    PFN_vkGetDeviceQueue2              GetDeviceQueue2;
    PFN_vkDeviceWaitIdle               DeviceWaitIdle;
    PFN_vkQueueSubmit                  QueueSubmit;
    PFN_vkQueueSubmit2                 QueueSubmit2;
    PFN_vkQueueWaitIdle                QueueWaitIdle;

    PFN_vkCreateCommandPool            CreateCommandPool;
    PFN_vkDestroyCommandPool           DestroyCommandPool;
    PFN_vkResetCommandPool             ResetCommandPool;
    PFN_vkAllocateCommandBuffers       AllocateCommandBuffers;
    PFN_vkFreeCommandBuffers           FreeCommandBuffers;
    PFN_vkBeginCommandBuffer           BeginCommandBuffer;
    PFN_vkEndCommandBuffer             EndCommandBuffer;
    PFN_vkResetCommandBuffer           ResetCommandBuffer;

    PFN_vkCreateBuffer                 CreateBuffer;
    PFN_vkDestroyBuffer                DestroyBuffer;
    PFN_vkGetBufferMemoryRequirements  GetBufferMemoryRequirements;
    PFN_vkAllocateMemory               AllocateMemory;
    PFN_vkFreeMemory                   FreeMemory;
    PFN_vkMapMemory                    MapMemory;
    PFN_vkUnmapMemory                  UnmapMemory;
    PFN_vkBindBufferMemory             BindBufferMemory;

    PFN_vkCreateImage                  CreateImage;
    PFN_vkDestroyImage                 DestroyImage;
    PFN_vkCreateImageView              CreateImageView;
    PFN_vkDestroyImageView             DestroyImageView;

    PFN_vkCreateSemaphore              CreateSemaphore;
    PFN_vkDestroySemaphore             DestroySemaphore;
    PFN_vkWaitSemaphores               WaitSemaphores;
    PFN_vkGetSemaphoreCounterValue     GetSemaphoreCounterValue;
    PFN_vkCreateFence                  CreateFence;
    PFN_vkDestroyFence                 DestroyFence;
    PFN_vkWaitForFences                WaitForFences;
    PFN_vkResetFences                  ResetFences;
    PFN_vkCreateQueryPool              CreateQueryPool;
    PFN_vkDestroyQueryPool             DestroyQueryPool;
    PFN_vkGetQueryPoolResults          GetQueryPoolResults;

    PFN_vkCreateShaderModule           CreateShaderModule;
    PFN_vkDestroyShaderModule          DestroyShaderModule;
    PFN_vkGetBufferDeviceAddress       GetBufferDeviceAddress;
    PFN_vkCreateDescriptorSetLayout    CreateDescriptorSetLayout;
    PFN_vkDestroyDescriptorSetLayout   DestroyDescriptorSetLayout;
    PFN_vkCreatePipelineLayout         CreatePipelineLayout;
    PFN_vkDestroyPipelineLayout        DestroyPipelineLayout;
    PFN_vkCreateComputePipelines       CreateComputePipelines;
    PFN_vkDestroyPipeline              DestroyPipeline;
    PFN_vkCreateDescriptorPool         CreateDescriptorPool;
    PFN_vkDestroyDescriptorPool        DestroyDescriptorPool;
    PFN_vkResetDescriptorPool          ResetDescriptorPool;
    PFN_vkAllocateDescriptorSets       AllocateDescriptorSets;
    PFN_vkFreeDescriptorSets           FreeDescriptorSets;
    PFN_vkUpdateDescriptorSets         UpdateDescriptorSets;

    /* Bind & push */
    PFN_vkCmdBindPipeline                           CmdBindPipeline;
    PFN_vkCmdBindDescriptorSets                     CmdBindDescriptorSets;
    PFN_vkCmdBindDescriptorSets2                    CmdBindDescriptorSets2;
    PFN_vkCmdBindDescriptorSets2KHR                 CmdBindDescriptorSets2KHR;
    PFN_vkCmdBindDescriptorBuffersEXT               CmdBindDescriptorBuffersEXT;
    PFN_vkCmdSetDescriptorBufferOffsetsEXT          CmdSetDescriptorBufferOffsetsEXT;
    PFN_vkCmdBindDescriptorBufferEmbeddedSamplersEXT CmdBindDescriptorBufferEmbeddedSamplersEXT;
    PFN_vkCmdBindResourceHeapEXT                    CmdBindResourceHeapEXT;
    PFN_vkCmdBindSamplerHeapEXT                     CmdBindSamplerHeapEXT;
    PFN_vkCmdPushConstants                          CmdPushConstants;
    PFN_vkCmdPushConstants2                         CmdPushConstants2;
    PFN_vkCmdPushConstants2KHR                      CmdPushConstants2KHR;
    PFN_vkCmdPushDataEXT                            CmdPushDataEXT;
    PFN_vkCmdPushDescriptorSet                      CmdPushDescriptorSet;
    PFN_vkCmdPushDescriptorSetKHR                   CmdPushDescriptorSetKHR;
    PFN_vkCmdPushDescriptorSetWithTemplate          CmdPushDescriptorSetWithTemplate;
    PFN_vkCmdPushDescriptorSetWithTemplateKHR       CmdPushDescriptorSetWithTemplateKHR;

    /* Vertex / index buffers & graphics dynamic state */
    PFN_vkCmdBindVertexBuffers                      CmdBindVertexBuffers;
    PFN_vkCmdBindVertexBuffers2                     CmdBindVertexBuffers2;
    PFN_vkCmdBindIndexBuffer                        CmdBindIndexBuffer;
    PFN_vkCmdBindIndexBuffer2                       CmdBindIndexBuffer2;
    PFN_vkCmdSetViewport                            CmdSetViewport;
    PFN_vkCmdSetViewportWithCount                   CmdSetViewportWithCount;
    PFN_vkCmdSetScissor                             CmdSetScissor;
    PFN_vkCmdSetScissorWithCount                    CmdSetScissorWithCount;
    PFN_vkCmdSetBlendConstants                      CmdSetBlendConstants;
    PFN_vkCmdSetDepthBias                           CmdSetDepthBias;
    PFN_vkCmdSetDepthBias2EXT                       CmdSetDepthBias2EXT;
    PFN_vkCmdSetDepthBiasEnable                     CmdSetDepthBiasEnable;
    PFN_vkCmdSetDepthBounds                         CmdSetDepthBounds;
    PFN_vkCmdSetDepthTestEnable                     CmdSetDepthTestEnable;
    PFN_vkCmdSetDepthWriteEnable                    CmdSetDepthWriteEnable;
    PFN_vkCmdSetDepthCompareOp                      CmdSetDepthCompareOp;
    PFN_vkCmdSetDepthBoundsTestEnable               CmdSetDepthBoundsTestEnable;
    PFN_vkCmdSetStencilTestEnable                   CmdSetStencilTestEnable;
    PFN_vkCmdSetStencilOp                           CmdSetStencilOp;
    PFN_vkCmdSetStencilCompareMask                  CmdSetStencilCompareMask;
    PFN_vkCmdSetStencilReference                    CmdSetStencilReference;
    PFN_vkCmdSetStencilWriteMask                    CmdSetStencilWriteMask;
    PFN_vkCmdSetCullMode                            CmdSetCullMode;
    PFN_vkCmdSetFrontFace                           CmdSetFrontFace;
    PFN_vkCmdSetPrimitiveTopology                   CmdSetPrimitiveTopology;
    PFN_vkCmdSetPrimitiveRestartEnable              CmdSetPrimitiveRestartEnable;
    PFN_vkCmdSetRasterizerDiscardEnable             CmdSetRasterizerDiscardEnable;
    PFN_vkCmdSetPatchControlPointsEXT               CmdSetPatchControlPointsEXT;
    PFN_vkCmdSetLogicOpEXT                          CmdSetLogicOpEXT;
    PFN_vkCmdSetColorWriteEnableEXT                 CmdSetColorWriteEnableEXT;
    PFN_vkCmdSetVertexInputEXT                      CmdSetVertexInputEXT;
    PFN_vkCmdSetSampleLocationsEXT                  CmdSetSampleLocationsEXT;
    PFN_vkCmdSetRasterizationSamplesEXT             CmdSetRasterizationSamplesEXT;
    PFN_vkCmdSetPolygonModeEXT                      CmdSetPolygonModeEXT;
    PFN_vkCmdSetAlphaToCoverageEnableEXT            CmdSetAlphaToCoverageEnableEXT;
    PFN_vkCmdSetColorBlendEnableEXT                 CmdSetColorBlendEnableEXT;
    PFN_vkCmdSetColorBlendEquationEXT               CmdSetColorBlendEquationEXT;
    PFN_vkCmdSetColorWriteMaskEXT                   CmdSetColorWriteMaskEXT;
    PFN_vkCmdSetFragmentShadingRateKHR              CmdSetFragmentShadingRateKHR;

    /* Transform feedback */
    PFN_vkCmdBindTransformFeedbackBuffersEXT        CmdBindTransformFeedbackBuffersEXT;
    PFN_vkCmdBeginTransformFeedbackEXT              CmdBeginTransformFeedbackEXT;
    PFN_vkCmdEndTransformFeedbackEXT                CmdEndTransformFeedbackEXT;
    PFN_vkCmdDrawIndirectByteCountEXT               CmdDrawIndirectByteCountEXT;

    /* Ray tracing & Device-Generated Commands */
    PFN_vkCmdTraceRaysKHR                               CmdTraceRaysKHR;
    PFN_vkCmdTraceRaysIndirectKHR                       CmdTraceRaysIndirectKHR;
    PFN_vkCmdTraceRaysIndirect2KHR                      CmdTraceRaysIndirect2KHR;
    PFN_vkCmdBuildAccelerationStructuresKHR             CmdBuildAccelerationStructuresKHR;
    PFN_vkCmdBuildAccelerationStructuresIndirectKHR     CmdBuildAccelerationStructuresIndirectKHR;
    PFN_vkCmdCopyAccelerationStructureKHR               CmdCopyAccelerationStructureKHR;
    PFN_vkCmdCopyAccelerationStructureToMemoryKHR       CmdCopyAccelerationStructureToMemoryKHR;
    PFN_vkCmdCopyMemoryToAccelerationStructureKHR       CmdCopyMemoryToAccelerationStructureKHR;
    PFN_vkCmdWriteAccelerationStructuresPropertiesKHR   CmdWriteAccelerationStructuresPropertiesKHR;
    PFN_vkCmdExecuteGeneratedCommandsEXT                CmdExecuteGeneratedCommandsEXT;

    /* Debug utils labels */
    PFN_vkCmdBeginDebugUtilsLabelEXT                CmdBeginDebugUtilsLabelEXT;
    PFN_vkCmdEndDebugUtilsLabelEXT                  CmdEndDebugUtilsLabelEXT;
    PFN_vkCmdInsertDebugUtilsLabelEXT               CmdInsertDebugUtilsLabelEXT;

    /* Compute, draw & mesh */
    PFN_vkCmdDispatch                               CmdDispatch;
    PFN_vkCmdDispatchIndirect                       CmdDispatchIndirect;
    PFN_vkCmdDispatchBase                           CmdDispatchBase;
    PFN_vkCmdDraw                                   CmdDraw;
    PFN_vkCmdDrawIndexed                            CmdDrawIndexed;
    PFN_vkCmdDrawIndirect                           CmdDrawIndirect;
    PFN_vkCmdDrawIndexedIndirect                    CmdDrawIndexedIndirect;
    PFN_vkCmdDrawIndirectCount                      CmdDrawIndirectCount;
    PFN_vkCmdDrawIndexedIndirectCount               CmdDrawIndexedIndirectCount;
    PFN_vkCmdDrawMeshTasksEXT                       CmdDrawMeshTasksEXT;
    PFN_vkCmdDrawMeshTasksIndirectEXT               CmdDrawMeshTasksIndirectEXT;
    PFN_vkCmdDrawMeshTasksIndirectCountEXT          CmdDrawMeshTasksIndirectCountEXT;

    /* Barriers & events */
    PFN_vkCmdPipelineBarrier           CmdPipelineBarrier;
    PFN_vkCmdPipelineBarrier2          CmdPipelineBarrier2;
    PFN_vkCmdSetEvent                  CmdSetEvent;
    PFN_vkCmdSetEvent2                 CmdSetEvent2;
    PFN_vkCmdResetEvent                CmdResetEvent;
    PFN_vkCmdResetEvent2               CmdResetEvent2;
    PFN_vkCmdWaitEvents                CmdWaitEvents;
    PFN_vkCmdWaitEvents2               CmdWaitEvents2;

    /* Copies, blits, clears, fills, updates, resolves */
    PFN_vkCmdCopyBuffer                CmdCopyBuffer;
    PFN_vkCmdCopyBuffer2               CmdCopyBuffer2;
    PFN_vkCmdCopyImage                 CmdCopyImage;
    PFN_vkCmdCopyImage2                CmdCopyImage2;
    PFN_vkCmdCopyBufferToImage         CmdCopyBufferToImage;
    PFN_vkCmdCopyBufferToImage2        CmdCopyBufferToImage2;
    PFN_vkCmdCopyImageToBuffer         CmdCopyImageToBuffer;
    PFN_vkCmdCopyImageToBuffer2        CmdCopyImageToBuffer2;
    PFN_vkCmdBlitImage                 CmdBlitImage;
    PFN_vkCmdBlitImage2                CmdBlitImage2;
    PFN_vkCmdResolveImage              CmdResolveImage;
    PFN_vkCmdResolveImage2             CmdResolveImage2;
    PFN_vkCmdClearColorImage           CmdClearColorImage;
    PFN_vkCmdClearDepthStencilImage    CmdClearDepthStencilImage;
    PFN_vkCmdClearAttachments          CmdClearAttachments;
    PFN_vkCmdFillBuffer                CmdFillBuffer;
    PFN_vkCmdUpdateBuffer              CmdUpdateBuffer;

    /* Render passes & dynamic rendering */
    PFN_vkCmdBeginRenderPass           CmdBeginRenderPass;
    PFN_vkCmdBeginRenderPass2          CmdBeginRenderPass2;
    PFN_vkCmdNextSubpass               CmdNextSubpass;
    PFN_vkCmdNextSubpass2              CmdNextSubpass2;
    PFN_vkCmdEndRenderPass             CmdEndRenderPass;
    PFN_vkCmdEndRenderPass2            CmdEndRenderPass2;
    PFN_vkCmdBeginRendering            CmdBeginRendering;
    PFN_vkCmdEndRendering              CmdEndRendering;

    /* Queries, timestamps, conditional rendering & secondary command execution */
    PFN_vkCmdBeginQuery                     CmdBeginQuery;
    PFN_vkCmdEndQuery                       CmdEndQuery;
    PFN_vkCmdBeginQueryIndexedEXT           CmdBeginQueryIndexedEXT;
    PFN_vkCmdEndQueryIndexedEXT             CmdEndQueryIndexedEXT;
    PFN_vkCmdResetQueryPool                 CmdResetQueryPool;
    PFN_vkCmdWriteTimestamp                 CmdWriteTimestamp;
    PFN_vkCmdWriteTimestamp2                CmdWriteTimestamp2;
    PFN_vkCmdCopyQueryPoolResults           CmdCopyQueryPoolResults;
    PFN_vkCmdBeginConditionalRenderingEXT   CmdBeginConditionalRenderingEXT;
    PFN_vkCmdEndConditionalRenderingEXT     CmdEndConditionalRenderingEXT;
    PFN_vkCmdExecuteCommands                CmdExecuteCommands;

    /* External memory / semaphore fd extensions */
    PFN_vkGetMemoryFdPropertiesKHR     GetMemoryFdPropertiesKHR;
    PFN_vkGetSemaphoreFdKHR            GetSemaphoreFdKHR;
    PFN_vkImportSemaphoreFdKHR         ImportSemaphoreFdKHR;
} DeviceDispatch;

/* Tracked descriptor binding */
typedef struct TrackedBinding {
    bool             valid;
    VkDescriptorType type;
    VkImageView      image_view;
    VkImageLayout    image_layout;
    VkBuffer         buffer;
    VkDeviceSize     offset;
    VkDeviceSize     range;
} TrackedBinding;

typedef struct TrackedDescriptorSet {
    VkDescriptorSet              set;
    VkDescriptorPool             pool;
    TrackedBinding               bindings[MAX_TRACKED_BINDINGS];
    struct TrackedDescriptorSet *next;
} TrackedDescriptorSet;

typedef struct TrackedCommandPool {
    VkCommandPool                 pool;
    uint32_t                      queue_family_index;
    struct TrackedCommandBuffer  *pool_head;
    struct TrackedCommandPool    *next;
} TrackedCommandPool;

/* Tracked VkImage metadata (populated at vkCreateImage, cleaned up at vkDestroyImage) */
typedef struct TrackedImage {
    VkImage               image;
    VkFormat              format;
    VkExtent3D            extent;
    VkImageType           image_type;
    VkImageUsageFlags     usage;
    VkImageAspectFlags    aspect;
    uint32_t              mip_levels;
    uint32_t              array_layers;
    struct TrackedImage  *next;
} TrackedImage;

/* Layer-owned VkImageView cache keyed by (VkImage, VkFormat) for direct handle passing */
typedef struct CachedImageView {
    VkImage                  image;
    VkFormat                 format;
    VkImageView              view;
    struct CachedImageView  *next;
} CachedImageView;

/* Tracked candidate AMD FSR 4.1 3-scale postpass or FP8 prepass shader SPIR-V */
typedef enum TrackedCompanionKind {
    TRACKED_COMPANION_NONE          = 0,
    TRACKED_COMPANION_POSTPASS_INT8 = 1,
    TRACKED_COMPANION_POSTPASS_FP8  = 2,
    TRACKED_COMPANION_PREPASS_FP8   = 3,
} TrackedCompanionKind;

typedef struct TrackedPostpassShader {
    VkShaderModule                module;
    uint32_t                     *words;
    size_t                        word_count;
    bool                          is_prepass;
    struct TrackedPostpassShader *next;
} TrackedPostpassShader;

/* Tracked companion BDA-bypass compute pipeline for a 3-scale postpass or FP8 prepass pipeline */
typedef struct TrackedPostpassPipeline {
    VkPipeline                      orig_pipe;
    VkPipeline                      fast_pipe;
    TrackedCompanionKind            kind;
    struct TrackedPostpassPipeline *next;
} TrackedPostpassPipeline;

/* Resolved input/output Vulkan handles and tracked layouts for a sentinel dispatch */
typedef struct Fsr4AneBoundResources {
    bool          input_is_buffer;
    bool          output_is_buffer;
    bool          in_is_storage_image;
    VkImageView   in_views[2];
    VkImageLayout in_layouts[2];
    VkImageView   out_views[2];
    VkImageLayout out_layouts[2];
    VkBuffer      in_buffer;
    VkDeviceSize  in_offset;
    VkDeviceSize  in_range;
    VkBuffer      out_buffer;
    VkDeviceSize  out_offset;
    VkDeviceSize  out_range;
    VkBuffer      status_buffer;
    VkDeviceSize  status_offset;
    VkDeviceSize  status_range;
} Fsr4AneBoundResources;

#define MAX_TRACKED_DS_BINDS          16U
#define MAX_TRACKED_DYN_OFFS          16U
#define MAX_TRACKED_DESC_BUFS         8U
#define MAX_TRACKED_DB_OFFS           8U
#define MAX_TRACKED_VIEWPORTS         16U
#define MAX_TRACKED_VBS               16U
#define MAX_TRACKED_LABELS            16U
#define MAX_TRACKED_COLOR_ATTACHMENTS 16U
#define MAX_TRACKED_VERTEX_ATTRIBS    32U
#define MAX_TRACKED_SAMPLE_LOCS       16U
#define MAX_TRACKED_XFB_BUFS          4U
#define MAX_TRACKED_PUSH_ENTRIES      16U
#define MAX_TRACKED_PUSH_DATA_ENTRIES 8U

typedef struct TrackedPushConstantEntry {
    VkPipelineLayout   layout;
    VkShaderStageFlags stage_flags;
    uint32_t           offset;
    uint32_t           size;
    uint8_t            data[LAYER_PUSH_SHADOW_SIZE];
} TrackedPushConstantEntry;

typedef struct TrackedPushDataEntry {
    VkStructureType sType;
    uint32_t        offset;
    uint32_t        size;
    uint8_t         data[LAYER_PUSH_SHADOW_SIZE];
} TrackedPushDataEntry;

typedef enum TrackedPushDescKind {
    TRACKED_PUSH_DESC_NONE   = 0,
    TRACKED_PUSH_DESC_IMAGE  = 1,
    TRACKED_PUSH_DESC_BUFFER = 2,
    TRACKED_PUSH_DESC_TEXEL  = 3,
} TrackedPushDescKind;

typedef struct TrackedPushDescWrite {
    VkWriteDescriptorSet    write;
    uint8_t                 kind;
    VkDescriptorImageInfo  *image_infos;   /* heap-allocated only when descriptorCount > MAX_INLINE_PUSH_DESC_INFOS */
    VkDescriptorBufferInfo *buffer_infos;  /* heap-allocated only when descriptorCount > MAX_INLINE_PUSH_DESC_INFOS */
    VkBufferView           *texel_views;   /* heap-allocated only when descriptorCount > MAX_INLINE_PUSH_DESC_INFOS */
    union {
        VkDescriptorImageInfo  inline_img[MAX_INLINE_PUSH_DESC_INFOS];
        VkDescriptorBufferInfo inline_buf[MAX_INLINE_PUSH_DESC_INFOS];
        VkBufferView           inline_texel[MAX_INLINE_PUSH_DESC_INFOS];
    };
} TrackedPushDescWrite;

typedef struct TrackedPushDescSet {
    bool                  valid;
    VkPipelineLayout      layout;
    uint32_t              write_count;
    uint32_t              write_cap;
    TrackedPushDescWrite *writes;
} TrackedPushDescSet;

typedef struct TrackedDescSetBind {
    VkPipelineLayout layout;
    uint32_t         first_set;
    uint32_t         set_count;
    VkDescriptorSet  sets[MAX_TRACKED_SETS];
    uint32_t         dyn_off_count;
    uint32_t         dyn_offs[MAX_TRACKED_DYN_OFFS];
} TrackedDescSetBind;

typedef struct TrackedDescBufOffsets {
    VkPipelineLayout layout;
    uint32_t         first_set;
    uint32_t         set_count;
    uint32_t         buffer_indices[MAX_TRACKED_SETS];
    VkDeviceSize     offsets[MAX_TRACKED_SETS];
} TrackedDescBufOffsets;

typedef struct TrackedEmbeddedSampler {
    VkPipelineLayout layout;
    uint32_t         set;
} TrackedEmbeddedSampler;

typedef struct TrackedDebugLabel {
    char  name[128];
    float color[4];
} TrackedDebugLabel;

/* Contiguous scalar/flag/count state cleared by reset_cmd_buf_state() in a single memset */
typedef struct TrackedCmdResetState {
    /* 8-byte aligned */
    VkPipeline                    bound_pipelines[3]; /* 0=GRAPHICS, 1=COMPUTE, 2=RAY_TRACING_KHR */

    /* 4-byte aligned */
    VkCommandBufferUsageFlags     begin_flags;
    uint32_t                      mlfi_split_count;
    uint32_t                      active_render_pass;
    uint32_t                      active_query_depth;
    uint32_t                      active_cond_render_depth;
    uint32_t                      active_xfb_depth;
    uint32_t                      ds_bind_count[2];
    uint32_t                      push_const_entry_count;
    uint32_t                      push_data_entry_count;
    uint32_t                      desc_buffer_count;
    uint32_t                      db_offset_count[2];
    uint32_t                      emb_sampler_count[2];
    uint32_t                      viewport_count;
    uint32_t                      scissor_count;
    uint32_t                      vb_bound_mask;
    uint32_t                      color_write_enable_count;
    uint32_t                      vi_binding_count;
    uint32_t                      vi_attrib_count;
    uint32_t                      color_blend_enable_mask;
    uint32_t                      color_blend_eq_mask;
    uint32_t                      color_write_mask_mask;
    uint32_t                      xfb_bound_mask;
    uint32_t                      label_depth;
    uint32_t                      push_const_shadow_len;
    uint32_t                      prepass_s1_w;
    uint32_t                      prepass_s1_h;

    /* 1-byte aligned */
    uint8_t                       bound_sets_mask;
    uint8_t                       push_bindings_set_mask;
    bool                          split_active;
    bool                          split_post_has_cmds;
    bool                          has_desc_buffers;
    bool                          has_resource_heap;
    bool                          has_sampler_heap;
    bool                          has_viewports;
    bool                          viewports_with_count;
    bool                          has_scissors;
    bool                          scissors_with_count;
    bool                          has_index_buffer;
    bool                          has_blend_constants;
    bool                          has_depth_bias;
    bool                          has_depth_bias_enable;
    bool                          has_depth_bounds;
    bool                          has_depth_test_enable;
    bool                          has_depth_write_enable;
    bool                          has_depth_compare_op;
    bool                          has_depth_bounds_test_enable;
    bool                          has_stencil_test_enable;
    bool                          has_stencil_op[2];
    bool                          has_stencil_compare_mask[2];
    bool                          has_stencil_ref[2];
    bool                          has_stencil_write_mask[2];
    bool                          has_cull_mode;
    bool                          has_front_face;
    bool                          has_prim_topology;
    bool                          has_prim_restart_enable;
    bool                          has_rasterizer_discard_enable;
    bool                          has_patch_ctrl_pts;
    bool                          has_logic_op;
    bool                          has_color_write_enable;
    bool                          has_vertex_input;
    bool                          has_sample_locations;
    bool                          has_rasterization_samples;
    bool                          has_polygon_mode;
    bool                          has_alpha_to_coverage_enable;
    bool                          has_fragment_shading_rate;
    bool                          has_prior_cmds;
    bool                          after_sentinel;
    bool                          has_unreplayable_state;
    bool                          has_sentinel;
    bool                          saw_prepass_pipeline;
    bool                          prepass_intercepted;
    bool                          postpass_intercepted;
} TrackedCmdResetState;

typedef struct TrackedCommandBuffer {
    /* Hot 64-byte cache-line header: hash lookup, pool list, fast dispatch, dirty flag */
    VkCommandBuffer               cmd;
    struct TrackedCommandBuffer  *next;
    struct DeviceData            *dev;
    VkCommandBuffer               active_downstream_cmd;
    TrackedCommandPool           *pool_node;
    struct TrackedCommandBuffer  *pool_prev;
    struct TrackedCommandBuffer  *pool_next;
    VkCommandBufferLevel          level;
    bool                          state_dirty;
    bool                          has_push_desc_sets;
    bool                          has_push_desc_alloc;
    uint8_t                       _hdr_pad;

    /* Contiguous per-reset scalar/flag/count state right after hot header */
    TrackedCmdResetState          reset;

    /* Persistent command-buffer & split-pool metadata */
    void                         *dispatch_key;
    VkCommandPool                 pool;
    uint32_t                      queue_family_index;
    VkCommandPool                 split_pool;
    VkCommandBuffer               split_cmd_post;
    VkCommandBuffer               mlfi_seg_cmds[MLFI_MAX_SPLITS];

    /* Tracked bind & dynamic state payloads replayed onto cmd_post upon split */
    TrackedDescSetBind            ds_binds[2][MAX_TRACKED_DS_BINDS];
    TrackedPushDescSet            push_desc_sets[2][MAX_TRACKED_SETS]; /* 0=GRAPHICS, 1=COMPUTE */
    TrackedPushConstantEntry      push_const_entries[MAX_TRACKED_PUSH_ENTRIES];
    TrackedPushDataEntry          push_data_entries[MAX_TRACKED_PUSH_DATA_ENTRIES];

    VkDescriptorBufferBindingInfoEXT desc_buffers[MAX_TRACKED_DESC_BUFS];
    TrackedDescBufOffsets         db_offsets[2][MAX_TRACKED_DB_OFFS];
    TrackedEmbeddedSampler        emb_samplers[2][MAX_TRACKED_DB_OFFS];

    VkBindHeapInfoEXT             resource_heap;
    VkBindHeapInfoEXT             sampler_heap;

    VkViewport                    viewports[MAX_TRACKED_VIEWPORTS];
    VkRect2D                      scissors[MAX_TRACKED_VIEWPORTS];

    VkBuffer                      vb_buffers[MAX_TRACKED_VBS];
    VkDeviceSize                  vb_offsets[MAX_TRACKED_VBS];
    VkDeviceSize                  vb_sizes[MAX_TRACKED_VBS];
    VkDeviceSize                  vb_strides[MAX_TRACKED_VBS];
    bool                          vb_has_sizes[MAX_TRACKED_VBS];
    bool                          vb_has_strides[MAX_TRACKED_VBS];

    VkBuffer                      ib_buffer;
    VkDeviceSize                  ib_offset;
    VkDeviceSize                  ib_size;
    VkIndexType                   ib_type;
    bool                          ib_has_size;

    float                         blend_constants[4];
    float                         depth_bias_const;
    float                         depth_bias_clamp;
    float                         depth_bias_slope;
    VkBool32                      depth_bias_enable;
    float                         min_depth_bounds;
    float                         max_depth_bounds;
    VkBool32                      depth_test_enable;
    VkBool32                      depth_write_enable;
    VkCompareOp                   depth_compare_op;
    VkBool32                      depth_bounds_test_enable;
    VkBool32                      stencil_test_enable;
    VkStencilOp                   stencil_fail_op[2];
    VkStencilOp                   stencil_pass_op[2];
    VkStencilOp                   stencil_depth_fail_op[2];
    VkCompareOp                   stencil_compare_op[2];
    uint32_t                      stencil_compare_mask[2];
    uint32_t                      stencil_ref[2];
    uint32_t                      stencil_write_mask[2];
    VkCullModeFlags               cull_mode;
    VkFrontFace                   front_face;
    VkPrimitiveTopology           prim_topology;
    VkBool32                      prim_restart_enable;
    VkBool32                      rasterizer_discard_enable;
    uint32_t                      patch_ctrl_pts;
    VkLogicOp                     logic_op;
    VkBool32                      color_write_enables[MAX_TRACKED_COLOR_ATTACHMENTS];
    VkVertexInputBindingDescription2EXT   vi_bindings[MAX_TRACKED_VBS];
    VkVertexInputAttributeDescription2EXT vi_attribs[MAX_TRACKED_VERTEX_ATTRIBS];
    VkSampleLocationsInfoEXT      sample_locations_info;
    VkSampleLocationEXT           sample_locations_pts[MAX_TRACKED_SAMPLE_LOCS];
    VkSampleCountFlagBits         rasterization_samples;
    VkPolygonMode                 polygon_mode;
    VkBool32                      alpha_to_coverage_enable;
    VkBool32                      color_blend_enables[MAX_TRACKED_COLOR_ATTACHMENTS];
    VkColorBlendEquationEXT       color_blend_eqs[MAX_TRACKED_COLOR_ATTACHMENTS];
    VkColorComponentFlags         color_write_masks[MAX_TRACKED_COLOR_ATTACHMENTS];
    VkExtent2D                    fragment_size;
    VkFragmentShadingRateCombinerOpKHR fragment_combiner_ops[2];

    VkBuffer                      xfb_buffers[MAX_TRACKED_XFB_BUFS];
    VkDeviceSize                  xfb_offsets[MAX_TRACKED_XFB_BUFS];
    VkDeviceSize                  xfb_sizes[MAX_TRACKED_XFB_BUFS];
    bool                          xfb_has_sizes[MAX_TRACKED_XFB_BUFS];

    TrackedDebugLabel             label_stack[MAX_TRACKED_LABELS];

    /* Recording state payloads (C2 / M6) */
    uint16_t                      push_bindings_valid_mask[MAX_TRACKED_SETS];
    uint8_t                       push_const_shadow[LAYER_PUSH_SHADOW_SIZE];

    VkDescriptorSet               bound_sets[MAX_TRACKED_SETS];
    TrackedBinding                push_bindings[MAX_TRACKED_SETS][MAX_TRACKED_BINDINGS];

    /* Captured sentinel dispatch (never mutates game cmdbuf; validated at submit time) */
    uint64_t                      sentinel_program_gen;
    VkHybridRoutePlan             sentinel_route;
    Fsr4AneSentinelHeader         sentinel_hdr;
    Fsr4AneGeometry               sentinel_geom;
    Fsr4AneBoundResources         sentinel_res;

    /* Multi-split MLFI (FSR 4.0.0 ML FG) stages on this command buffer */
    MlfiCmdSplit                  mlfi_splits[MLFI_MAX_SPLITS];
} TrackedCommandBuffer;

typedef struct TrackedQueue {
    VkQueue               queue;
    void                 *dispatch_key;
    struct DeviceData    *dev;
    uint32_t              queue_family_index;
    struct TrackedQueue  *next;
} TrackedQueue;

/* Imported dma-buf Vulkan buffer (device-only, never CPU mapped) */
typedef struct VkAneDmaBufBuffer {
    VkBuffer       buffer;
    VkDeviceMemory memory;
    VkDeviceSize   size;
    bool           valid;
} VkAneDmaBufBuffer;

/* Per-in-flight-frame Vulkan slot (H2: eliminates mutable shared descriptor races) */
typedef struct VkAneFrameSlot {
    VkDescriptorSet ds_pack;
    VkDescriptorSet ds_unpack;
    VkDescriptorSet ds_planar_pack;
    VkDescriptorSet ds_planar_unpack;

    VkCommandBuffer cmd_pack;
    VkCommandBuffer cmd_unpack;
    VkCommandBuffer cmd_drain;

    VkFence         recycle_fence;
    bool            recycle_fence_pending;
    uint64_t        slot_done_point;

    /* ABI v3.2 SYNC_FD binary semaphores */
    VkSemaphore     sem_gpu_to_ane;
    VkSemaphore     sem_ane_to_gpu;
} VkAneFrameSlot;

/* Per-surface-bank state (1 bank on ABI v3.2, 2 banks on ABI v3.3) */
typedef struct VkAneBankState {
    VkAneDmaBufBuffer in_gpu;
    VkAneDmaBufBuffer out_gpu;
    bool              in_foreign;
    uint64_t          last_ane_point;
} VkAneBankState;

/* Loaded ANE program + Vulkan interop pipelines/resources for one DeviceData */
typedef struct VkAneInteropState {
    bool                  pipelines_ready;
    VkDescriptorPool      desc_pool;

    /* Pipelines: pack_s2d (SAMPLED_IMAGE), unpack_d2s (STORAGE_IMAGE), planar_copy */
    VkDescriptorSetLayout dsl_pack;
    VkPipelineLayout      pl_pack;
    VkPipeline            pipe_pack;

    VkDescriptorSetLayout dsl_unpack;
    VkPipelineLayout      pl_unpack;
    VkPipeline            pipe_unpack;

    VkDescriptorSetLayout dsl_planar;
    VkPipelineLayout      pl_planar;
    VkPipeline            pipe_planar;

    /* Internal command pool & per-in-flight-frame slots */
    VkCommandPool         cmd_pool;
    uint32_t              cmd_pool_qf;
    VkAneFrameSlot        slots[ANE_FRAME_SLOTS];
    uint32_t              next_slot;
    VkSemaphore           tl_slot_done;
    uint64_t              tl_slot_seq;

    /* ABI v3.3 persistent OPAQUE_FD timeline semaphores + drm_syncobj handles */
    bool                  use_timeline;
    VkSemaphore           tl_gpu_to_ane;
    VkSemaphore           tl_ane_to_gpu;
    uint32_t              ane_wait_syncobj;
    uint32_t              ane_signal_syncobj;
    uint64_t              tl_seq;

    /* Currently loaded ANE program & generation counter (H2) */
    bool                  program_loaded;
    uint64_t              program_generation;
    uint16_t              loaded_mode;
    uint32_t              loaded_grid_w;
    uint32_t              loaded_grid_h;
    uint32_t              loaded_ane_in_c;
    uint32_t              loaded_ane_out_c;
    uint64_t              loaded_model_hash;
    bool                  loaded_has_preset;
    uint32_t              loaded_preset;

    AneH16Program         prog;
    uint32_t              bank_count;
    uint32_t              kernel_max_banks;
    uint32_t              next_bank;
    VkAneBankState        banks[ANE_MAX_BANKS];

    /* Quarantined resources kept alive until vkDestroyDevice (after vkDeviceWaitIdle) */
    _Atomic bool          session_quarantined;
    uint32_t              quarantined_bank_count;
    VkAneDmaBufBuffer     quarantined_in_gpu[ANE_MAX_BANKS];
    VkAneDmaBufBuffer     quarantined_out_gpu[ANE_MAX_BANKS];
} VkAneInteropState;

typedef struct DeviceData {
    VkDevice                         device;
    VkPhysicalDevice                 phys_dev;
    void                            *dispatch_key;
    InstanceData                    *inst;
    DeviceDispatch                   vt;

    /* Capabilities */
    bool                             ext_external_memory_fd;
    bool                             ext_external_memory_dma_buf;
    bool                             ext_external_semaphore_fd;
    bool                             ext_queue_family_foreign;
    bool                             ext_shader_float16_int8;
    bool                             ext_16bit_storage;
    bool                             ext_vulkan_memory_model;
    bool                             ext_cooperative_matrix;
    bool                             ext_pipeline_robustness;
    bool                             pipeline_robustness_supported;
    bool                             gpu_fp16_supported;
    bool                             gpu_cmat_f16_8x8;
    bool                             bda_supported;
    bool                             shader_int64_supported;
    bool                             cmat_postpass_enabled;
    bool                             cmat_prepass_enabled;
    uint32_t                         gpu_cores;
    bool                             dmabuf_importable;
    bool                             dmabuf_dedicated_only;
    bool                             sync_fd_supported;
    bool                             timeline_semaphore_enabled;
    bool                             opaque_timeline_supported;
    bool                             ane_device_present;
    bool                             interop_ready;
    AneDeviceInfo                    ane_info;
    int                              timeout_ms;

    VkPhysicalDeviceProperties       phys_props;
    VkPhysicalDeviceMemoryProperties mem_props;

    /*
     * Fine-grained locking (M3):
     *   cmd_pool_lock (mutex):   guards cmd_pools and each pool's intrusive cb list.
     *   cmd_buf_locks[64] (rw):  sharded per-bucket locks for cmd_bufs (lock order:
     *                            cmd_pool_lock -> cmd_buf_locks[shard]).
     *   image_locks[64] (rw):    sharded per-bucket locks for images (decoupled from
     *                            handle_lock).
     *   desc_lock (rwlock):      guards desc_sets ONLY (isolated from cmdbuf recording).
     *   handle_lock (rwlock):    guards cached_views, postpass_shaders, postpass_pipes.
     *   ane_lock (mutex):        guards ONLY dev->ane metadata transitions;
     *                            never held across QueueSubmit, WaitForFences,
     *                            WaitSemaphores, DeviceWaitIdle, or poll().
     */
    pthread_mutex_t                  cmd_pool_lock;
    pthread_rwlock_t                 cmd_buf_locks[CMD_BUF_LOCK_SHARDS];
    pthread_rwlock_t                 image_locks[IMAGE_LOCK_SHARDS];
    pthread_rwlock_t                 desc_lock;
    pthread_rwlock_t                 handle_lock;
    TrackedDescriptorSet            *desc_sets[HASH_BUCKETS];
    TrackedCommandPool              *cmd_pools[CMD_POOL_HASH_BUCKETS];
    TrackedCommandBuffer            *cmd_bufs[CMD_BUF_HASH_BUCKETS];
    TrackedImage                    *images[IMAGE_HASH_BUCKETS];
    CachedImageView                 *cached_views[HASH_BUCKETS];
    _Atomic uint32_t                 cached_view_count;
    TrackedPostpassShader           *postpass_shaders[HASH_BUCKETS];
    TrackedPostpassPipeline         *postpass_pipes[HASH_BUCKETS];
    _Atomic uint32_t                 postpass_pipe_count;
    _Atomic uint32_t                 prepass_pipe_count;
    _Atomic uintptr_t                fast_prepass_orig_pipe;

    pthread_mutex_t                  ane_lock;
    VkAneInteropState                ane;
    VkHybridExecState                hybrid;
    /* Cross-route slot sync, BDA realloc quiesce, and head_meta submit commit (guarded by hybrid.lock) */
    pthread_cond_t                   hybrid_submit_cv;
    uint32_t                         hybrid_active_submits;
    uint32_t                         hybrid_realloc_waiters;
    bool                             hybrid_slot_ane_pending[HYBRID_FRAME_SLOTS];
    uint64_t                         hybrid_slot_head_meta_bda[HYBRID_FRAME_SLOTS];
    uint32_t                         hybrid_slot_head_meta_w[HYBRID_FRAME_SLOTS];
    uint32_t                         hybrid_slot_head_meta_h[HYBRID_FRAME_SLOTS];
    VkMlfiState                      mlfi;

    /* Optional opt-in live profiler (FSR4_ANE_PROFILE=1, zero overhead when off) */
    bool                             prof_enabled;
    VkQueryPool                      prof_qp;
    bool                             prof_slot_has_ts[ANE_FRAME_SLOTS];
    uint64_t                         prof_frames;
    uint64_t                         prof_wait_ns;
    uint64_t                         prof_rec_ns;
    uint64_t                         prof_s1_ns;
    uint64_t                         prof_ane_ns;
    uint64_t                         prof_sgpu_ns;
    uint64_t                         prof_s3_ns;
    uint64_t                         prof_gpu_pack_ns;
    uint64_t                         prof_gpu_gap12_ns;
    uint64_t                         prof_gpu_unet_ns;
    uint64_t                         prof_gpu_wait_ane_ns;
    uint64_t                         prof_gpu_unpack_ns;
    uint64_t                         prof_gpu_total_ns;
    uint64_t                         prof_gpu_samples;

    struct DeviceData               *next;
} DeviceData;

/* Dispatch lookup helpers (vk_dispatch.c) */
InstanceData *layer_find_instance(void *dispatch_key);
InstanceData *layer_find_instance_by_phys_dev(VkPhysicalDevice phys_dev);
DeviceData   *layer_find_device(void *dispatch_key);
TrackedQueue *layer_find_queue(VkQueue queue);
TrackedCommandBuffer *layer_find_cmd_buf(VkCommandBuffer cmd);

TrackedDescriptorSet *layer_find_or_create_desc_set_wrlocked(
    DeviceData *dev, VkDescriptorSet set, VkDescriptorPool pool);
TrackedDescriptorSet *layer_find_desc_set_locked(DeviceData *dev, VkDescriptorSet set);
void layer_remove_desc_set_wrlocked(DeviceData *dev, VkDescriptorSet set);
void layer_remove_desc_sets_for_pool_wrlocked(DeviceData *dev, VkDescriptorPool pool);
uint32_t layer_find_cmd_pool_qf_locked(DeviceData *dev, VkCommandPool pool);

TrackedImage *layer_find_image_locked(DeviceData *dev, VkImage image);
bool layer_lookup_image_info(
    DeviceData *dev, VkImage image, VkFormat *out_format, VkImageUsageFlags *out_usage);
VkPipeline layer_find_postpass_fast_pipeline_locked(
    DeviceData *dev, VkPipeline orig_pipe, TrackedCompanionKind *out_kind);
VkImageView layer_get_or_create_cached_image_view(
    DeviceData *dev, VkImage image, VkFormat format_hint);
void layer_destroy_all_cached_image_views(DeviceData *dev);
void layer_reset_push_desc_set(TrackedPushDescSet *pds);
void layer_reset_cmd_buf_push_desc_sets(TrackedCommandBuffer *cb);
void layer_free_push_desc_set(TrackedPushDescSet *pds);
void layer_free_cmd_buf_push_desc_sets(TrackedCommandBuffer *cb);
bool layer_try_begin_cmd_post_split(DeviceData *dev, TrackedCommandBuffer *cb);
bool layer_try_begin_mlfi_split(DeviceData *dev, TrackedCommandBuffer *cb, uint32_t split_idx);

/* Interop lifecycle & command recording (vk_ane_interop.c) */
void vk_ane_interop_init(DeviceData *dev);
void vk_ane_interop_destroy(DeviceData *dev);
void vk_ane_quarantine_session_locked(DeviceData *dev, const char *reason);
bool vk_ane_ensure_program_banks(
    DeviceData *dev,
    const Fsr4AneSentinelHeader *hdr,
    const Fsr4AneGeometry *geom,
    uint32_t requested_banks,
    uint64_t *out_generation);
bool vk_ane_ensure_program(
    DeviceData *dev,
    const Fsr4AneSentinelHeader *hdr,
    const Fsr4AneGeometry *geom,
    uint64_t *out_generation);
bool vk_ane_ensure_cmd_pool_locked(DeviceData *dev, uint32_t queue_family_index);
bool vk_ane_wait_slot_and_banks_unlocked(
    DeviceData *dev,
    uint32_t slot_idx,
    uint32_t bank_left_idx,
    uint32_t bank_right_idx);
bool vk_ane_wait_slot_and_bank_unlocked(
    DeviceData *dev,
    uint32_t slot_idx,
    uint32_t bank_idx);
void vk_ane_record_pack_commands(
    DeviceData *dev,
    VkAneFrameSlot *slot,
    const VkAneBankState *bank,
    bool acquire_in_foreign,
    VkCommandBuffer cmd,
    uint32_t queue_family_index,
    const Fsr4AneSentinelHeader *hdr,
    const Fsr4AneGeometry *geom,
    const Fsr4AneBoundResources *res);
void vk_ane_record_unpack_commands(
    DeviceData *dev,
    VkAneFrameSlot *slot,
    const VkAneBankState *bank,
    VkCommandBuffer cmd,
    uint32_t queue_family_index,
    const Fsr4AneSentinelHeader *hdr,
    const Fsr4AneGeometry *geom,
    const Fsr4AneBoundResources *res);
bool vk_ane_record_drain_commands(
    DeviceData *dev,
    VkCommandBuffer cmd,
    VkBuffer in_buf,
    uint32_t queue_family_index);
bool vk_ane_record_drain_commands_pair(
    DeviceData *dev,
    VkCommandBuffer cmd,
    VkBuffer in_buf0,
    VkBuffer in_buf1,
    uint32_t queue_family_index);

/* Hybrid submit-time synchronization & head_meta commit helpers (vk_hybrid_exec.c) */
void vk_hybrid_submit_begin(DeviceData *dev);
void vk_hybrid_submit_end(DeviceData *dev);
void vk_hybrid_mark_slot_ane_pending(DeviceData *dev, uint32_t slot_idx);
void vk_hybrid_commit_head_meta_cache(DeviceData *dev, uint32_t slot_idx);

/* Sentinel & queue submit interception (vk_sentinel_submit.c) */
VKAPI_ATTR void VKAPI_CALL layer_vkUpdateDescriptorSets(
    VkDevice device,
    uint32_t descriptorWriteCount,
    const VkWriteDescriptorSet *pDescriptorWrites,
    uint32_t descriptorCopyCount,
    const VkCopyDescriptorSet *pDescriptorCopies);
VKAPI_ATTR void VKAPI_CALL layer_vkCmdBindDescriptorSets(
    VkCommandBuffer commandBuffer,
    VkPipelineBindPoint pipelineBindPoint,
    VkPipelineLayout layout,
    uint32_t firstSet,
    uint32_t descriptorSetCount,
    const VkDescriptorSet *pDescriptorSets,
    uint32_t dynamicOffsetCount,
    const uint32_t *pDynamicOffsets);
VKAPI_ATTR void VKAPI_CALL layer_vkCmdBindDescriptorSets2(
    VkCommandBuffer commandBuffer,
    const VkBindDescriptorSetsInfo *pBindDescriptorSetsInfo);
VKAPI_ATTR void VKAPI_CALL layer_vkCmdBindDescriptorSets2KHR(
    VkCommandBuffer commandBuffer,
    const VkBindDescriptorSetsInfo *pBindDescriptorSetsInfo);
VKAPI_ATTR void VKAPI_CALL layer_vkCmdPushDescriptorSet(
    VkCommandBuffer commandBuffer,
    VkPipelineBindPoint pipelineBindPoint,
    VkPipelineLayout layout,
    uint32_t set,
    uint32_t descriptorWriteCount,
    const VkWriteDescriptorSet *pDescriptorWrites);
VKAPI_ATTR void VKAPI_CALL layer_vkCmdPushDescriptorSetKHR(
    VkCommandBuffer commandBuffer,
    VkPipelineBindPoint pipelineBindPoint,
    VkPipelineLayout layout,
    uint32_t set,
    uint32_t descriptorWriteCount,
    const VkWriteDescriptorSet *pDescriptorWrites);
VKAPI_ATTR void VKAPI_CALL layer_vkCmdPushConstants(
    VkCommandBuffer commandBuffer,
    VkPipelineLayout layout,
    VkShaderStageFlags stageFlags,
    uint32_t offset,
    uint32_t size,
    const void *pValues);
VKAPI_ATTR void VKAPI_CALL layer_vkCmdPushConstants2(
    VkCommandBuffer commandBuffer,
    const VkPushConstantsInfo *pPushConstantsInfo);
VKAPI_ATTR void VKAPI_CALL layer_vkCmdPushConstants2KHR(
    VkCommandBuffer commandBuffer,
    const VkPushConstantsInfo *pPushConstantsInfo);
VKAPI_ATTR void VKAPI_CALL layer_vkCmdPushDataEXT(
    VkCommandBuffer commandBuffer,
    const VkPushDataInfoEXT *pPushDataInfo);
VKAPI_ATTR void VKAPI_CALL layer_vkCmdDispatch(
    VkCommandBuffer commandBuffer,
    uint32_t groupCountX,
    uint32_t groupCountY,
    uint32_t groupCountZ);
VKAPI_ATTR VkResult VKAPI_CALL layer_vkQueueSubmit(
    VkQueue queue,
    uint32_t submitCount,
    const VkSubmitInfo *pSubmits,
    VkFence fence);
VKAPI_ATTR VkResult VKAPI_CALL layer_vkQueueSubmit2(
    VkQueue queue,
    uint32_t submitCount,
    const VkSubmitInfo2 *pSubmits,
    VkFence fence);

/* Exported Vulkan loader layer entry points (vk_dispatch.c) */
LAYER_EXPORT VKAPI_ATTR VkResult VKAPI_CALL vkNegotiateLoaderLayerInterfaceVersion(
    VkNegotiateLayerInterface *pVersionStruct);
LAYER_EXPORT VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetInstanceProcAddr(
    VkInstance instance, const char *pName);
LAYER_EXPORT VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetDeviceProcAddr(
    VkDevice device, const char *pName);
LAYER_EXPORT VKAPI_ATTR VkResult VKAPI_CALL vkEnumerateInstanceLayerProperties(
    uint32_t *pPropertyCount, VkLayerProperties *pProperties);
LAYER_EXPORT VKAPI_ATTR VkResult VKAPI_CALL vkEnumerateInstanceExtensionProperties(
    const char *pLayerName, uint32_t *pPropertyCount, VkExtensionProperties *pProperties);
LAYER_EXPORT VKAPI_ATTR VkResult VKAPI_CALL vkEnumerateDeviceLayerProperties(
    VkPhysicalDevice physicalDevice, uint32_t *pPropertyCount, VkLayerProperties *pProperties);
LAYER_EXPORT VKAPI_ATTR VkResult VKAPI_CALL vkEnumerateDeviceExtensionProperties(
    VkPhysicalDevice physicalDevice, const char *pLayerName,
    uint32_t *pPropertyCount, VkExtensionProperties *pProperties);

#ifdef __cplusplus
}
#endif

#endif /* AURORA_FSR4_ANE_LAYER_INTERNAL_H */
