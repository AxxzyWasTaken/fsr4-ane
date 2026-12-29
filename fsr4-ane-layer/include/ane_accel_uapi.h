/* SPDX-License-Identifier: MIT */
#ifndef AURORA_FSR4_ANE_ACCEL_UAPI_H
#define AURORA_FSR4_ANE_ACCEL_UAPI_H

/*
 * Self-contained Linux UAPI definitions for Aurora 7.3 drivers/accel/ane
 * (ABI v3 minor 2 & minor 3: H15/H16/H17 zero-copy dma-buf, sync_file,
 * multi-bank surface sets, and persistent drm_syncobj timeline execution).
 * Matches include/uapi/drm/ane_accel.h, include/uapi/drm/drm.h, and
 * include/uapi/linux/sync_file.h bit-for-bit on 64-bit Linux (aarch64/x86_64).
 */

#include <linux/ioctl.h>
#include <linux/types.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifndef DRM_IOCTL_BASE
#define DRM_IOCTL_BASE                  'd'
#endif
#ifndef DRM_COMMAND_BASE
#define DRM_COMMAND_BASE                0x40
#endif
#ifndef DRM_IOW
#define DRM_IOW(nr, type)               _IOW(DRM_IOCTL_BASE, nr, type)
#endif
#ifndef DRM_IOWR
#define DRM_IOWR(nr, type)              _IOWR(DRM_IOCTL_BASE, nr, type)
#endif

#ifndef DRM_CLOEXEC
#define DRM_CLOEXEC                     02000000U /* O_CLOEXEC */
#endif
#ifndef DRM_RDWR
#define DRM_RDWR                        00000002U /* O_RDWR */
#endif

struct aurora_drm_version {
    int32_t  version_major;
    int32_t  version_minor;
    int32_t  version_patchlevel;
    uint32_t _pad0;
    size_t   name_len;
    char    *name;
    size_t   date_len;
    char    *date;
    size_t   desc_len;
    char    *desc;
};

#define AURORA_DRM_IOCTL_VERSION \
    DRM_IOWR(0x00, struct aurora_drm_version)

/* ANE ABI versions and chip families */
#define DRM_ANE_ABI_V1                  1U
#define DRM_ANE_ABI_V2                  2U
#define DRM_ANE_ABI_V3                  3U

#define DRM_ANE_CHIP_H13                13U
#define DRM_ANE_CHIP_H14                14U
#define DRM_ANE_CHIP_H15                15U
#define DRM_ANE_CHIP_H16                16U
#define DRM_ANE_CHIP_H17                17U

/* ANE command numbers */
#define DRM_ANE_GET_CAPS                0x00U
#define DRM_ANE_H16_LOAD                0x07U
#define DRM_ANE_H16_EXEC                0x08U
#define DRM_ANE_H16_EXPORT_DMABUF       0x09U
#define DRM_ANE_H16_EXEC_SYNC           0x0aU
#define DRM_ANE_H16_EXEC_TIMELINE       0x0bU

/* ABI v3 host-built LOAD sections */
#define DRM_ANE_H16_SECTION_GENERIC             1U
#define DRM_ANE_H16_SECTION_OPERATION           2U
#define DRM_ANE_H16_SECTION_PROCEDURE           3U
#define DRM_ANE_H16_SECTION_TEXT_PROPERTIES     4U
#define DRM_ANE_H16_SECTIONS                    4U

#define DRM_ANE_H16_SECTION_MIN                 0x28U
#define DRM_ANE_H16_SECTION_MAX                 0x10000U

#define DRM_ANE_H16_RESOURCE_GENERIC            1002U
#define DRM_ANE_H16_RESOURCE_OPERATION          1003U
#define DRM_ANE_H16_RESOURCE_PROCEDURE          1004U
#define DRM_ANE_H16_RESOURCE_TEXT_PROPERTIES    1005U
#define DRM_ANE_H16_RESOURCE_TEXT               1006U
#define DRM_ANE_H16_RESOURCE_KERNEL             1007U

#define DRM_ANE_H16_SURFACES                    4U
#define DRM_ANE_H16_MIN_MULTIBANK_MAX           4U
#define DRM_ANE_H16_MAX_BANKS                   6U
#define DRM_ANE_H16_SURFACE_DIR_INPUT           1U
#define DRM_ANE_H16_SURFACE_DIR_OUTPUT          2U

#define DRM_ANE_H16_EXEC_IN_PLACE               (1U << 0)
#define DRM_ANE_H16_EXEC_SYNC_OUT_FENCE         (1U << 1)

struct drm_ane_get_caps {
    __u32 flags;
    __u32 size;
    __u32 abi_version;
    __u32 chip_family;
    __u32 section_size;
    __u32 bind_size;
    __u32 exec_io_size;
    __u32 pad;
};

struct drm_ane_h16_section {
    __u32 kind;
    __u32 size;
    __u64 data_ptr;
};

struct drm_ane_h16_load {
    __u64 hwx_ptr;
    __u64 hwx_size;
    __u64 sections_ptr;
    __u32 section_count;
    __u32 flags;
    __u32 surface_count;
    __u8  bank_count;
    __u8  reserved[3];
    __u64 surface_size[DRM_ANE_H16_SURFACES];
    __u32 surface_direction[DRM_ANE_H16_SURFACES];
};

struct drm_ane_h16_exec {
    __u64 buffers_ptr;
    __u32 count;
    __u32 flags;
};

struct drm_ane_h16_export_dmabuf {
    __u32 index;
    __u32 flags;
    __s32 fd;
    __u8  bank_idx;
    __u8  reserved[3];
};

struct drm_ane_h16_exec_sync {
    __u64 buffers_ptr;
    __u32 count;
    __u32 flags;
    __s32 in_fence_fd;
    __s32 out_fence_fd;
    __u8  bank_idx;
    __u8  reserved[7];
};

struct drm_ane_h16_exec_timeline {
    __u32 count;
    __u32 flags;
    __u32 wait_syncobj;
    __u32 signal_syncobj;
    __u64 wait_point;
    __u64 signal_point;
    __u8  bank_idx;
    __u8  reserved[7];
};

#define DRM_IOCTL_ANE_GET_CAPS \
    DRM_IOWR(DRM_COMMAND_BASE + DRM_ANE_GET_CAPS, struct drm_ane_get_caps)
#define DRM_IOCTL_ANE_H16_LOAD \
    DRM_IOWR(DRM_COMMAND_BASE + DRM_ANE_H16_LOAD, struct drm_ane_h16_load)
#define DRM_IOCTL_ANE_H16_EXEC \
    DRM_IOW(DRM_COMMAND_BASE + DRM_ANE_H16_EXEC, struct drm_ane_h16_exec)
#define DRM_IOCTL_ANE_H16_EXPORT_DMABUF \
    DRM_IOWR(DRM_COMMAND_BASE + DRM_ANE_H16_EXPORT_DMABUF, \
             struct drm_ane_h16_export_dmabuf)
#define DRM_IOCTL_ANE_H16_EXEC_SYNC \
    DRM_IOWR(DRM_COMMAND_BASE + DRM_ANE_H16_EXEC_SYNC, \
             struct drm_ane_h16_exec_sync)
#define DRM_IOCTL_ANE_H16_EXEC_TIMELINE \
    DRM_IOW(DRM_COMMAND_BASE + DRM_ANE_H16_EXEC_TIMELINE, \
            struct drm_ane_h16_exec_timeline)

/* DRM syncobj UAPI (include/uapi/drm/drm.h) for ABI v3.3 timeline execution */
#define AURORA_DRM_SYNCOBJ_CREATE_SIGNALED              (1U << 0)
#define AURORA_DRM_SYNCOBJ_FD_TO_HANDLE_IMPORT_SYNC_FILE (1U << 0)
#define AURORA_DRM_SYNCOBJ_FD_TO_HANDLE_TIMELINE        (1U << 1)
#define AURORA_DRM_SYNCOBJ_HANDLE_TO_FD_EXPORT_SYNC_FILE (1U << 0)
#define AURORA_DRM_SYNCOBJ_HANDLE_TO_FD_TIMELINE        (1U << 1)
#define AURORA_DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL          (1U << 0)
#define AURORA_DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT   (1U << 1)
#define AURORA_DRM_SYNCOBJ_WAIT_FLAGS_WAIT_AVAILABLE    (1U << 2)

struct aurora_drm_syncobj_create {
    __u32 handle;
    __u32 flags;
};

struct aurora_drm_syncobj_destroy {
    __u32 handle;
    __u32 pad;
};

struct aurora_drm_syncobj_handle {
    __u32 handle;
    __u32 flags;
    __s32 fd;
    __u32 pad;
    __u64 point;
};

struct aurora_drm_syncobj_timeline_wait {
    __u64 handles;
    __u64 points;
    __s64 timeout_nsec;
    __u32 count_handles;
    __u32 flags;
    __u32 first_signaled;
    __u32 pad;
    __u64 deadline_nsec;
};

#define AURORA_DRM_IOCTL_SYNCOBJ_CREATE \
    DRM_IOWR(0xBF, struct aurora_drm_syncobj_create)
#define AURORA_DRM_IOCTL_SYNCOBJ_DESTROY \
    DRM_IOWR(0xC0, struct aurora_drm_syncobj_destroy)
#define AURORA_DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD \
    DRM_IOWR(0xC1, struct aurora_drm_syncobj_handle)
#define AURORA_DRM_IOCTL_SYNCOBJ_FD_TO_HANDLE \
    DRM_IOWR(0xC2, struct aurora_drm_syncobj_handle)
#define AURORA_DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT \
    DRM_IOWR(0xCA, struct aurora_drm_syncobj_timeline_wait)

/* Linux sync_file info ioctl (include/uapi/linux/sync_file.h) */
struct aurora_sync_file_info {
    char  name[32];
    __s32 status;
    __u32 flags;
    __u32 num_fences;
    __u32 pad;
    __u64 sync_fence_info;
};

#define AURORA_SYNC_IOC_MAGIC           '>'
#define AURORA_SYNC_IOC_FILE_INFO \
    _IOWR(AURORA_SYNC_IOC_MAGIC, 4, struct aurora_sync_file_info)

/* Compile-time UAPI ABI size checks matching Linux 64-bit */
#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(struct drm_ane_get_caps) == 32, "drm_ane_get_caps size mismatch");
_Static_assert(sizeof(struct drm_ane_h16_section) == 16, "drm_ane_h16_section size mismatch");
_Static_assert(sizeof(struct drm_ane_h16_load) == 88, "drm_ane_h16_load size mismatch");
_Static_assert(sizeof(struct drm_ane_h16_exec) == 16, "drm_ane_h16_exec size mismatch");
_Static_assert(sizeof(struct drm_ane_h16_export_dmabuf) == 16, "drm_ane_h16_export_dmabuf size mismatch");
_Static_assert(sizeof(struct drm_ane_h16_exec_sync) == 32, "drm_ane_h16_exec_sync size mismatch");
_Static_assert(sizeof(struct drm_ane_h16_exec_timeline) == 40, "drm_ane_h16_exec_timeline size mismatch");
_Static_assert(sizeof(struct aurora_drm_syncobj_handle) == 24, "drm_syncobj_handle size mismatch");
_Static_assert(sizeof(struct aurora_drm_syncobj_timeline_wait) == 48, "drm_syncobj_timeline_wait size mismatch");
_Static_assert(sizeof(struct aurora_sync_file_info) == 56, "aurora_sync_file_info size mismatch");
#endif

#ifdef __cplusplus
}
#endif

#endif /* AURORA_FSR4_ANE_ACCEL_UAPI_H */
