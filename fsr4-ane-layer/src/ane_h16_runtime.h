/* SPDX-License-Identifier: MIT */
#ifndef AURORA_FSR4_ANE_H16_RUNTIME_H
#define AURORA_FSR4_ANE_H16_RUNTIME_H

#include "ane_accel_uapi.h"
#include "fsr4_ane_protocol.h"

#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ANE_MAX_IN_FLIGHT_FENCES    8U
#define ANE_DEFAULT_TIMEOUT_MS      5000
#define ANE_MIN_TIMEOUT_MS          100
#define ANE_MAX_TIMEOUT_MS          30000

typedef struct AneDeviceInfo {
    char     dev_path[128];
    char     driver_name[32];
    int32_t  drm_major;
    int32_t  drm_minor;
    uint32_t abi_version;
    uint32_t chip_family;
    bool     wedged;
    bool     dmabuf_sync_supported;
    bool     timeline_multibank_supported;
} AneDeviceInfo;

/* Parsed HWX surface tensor descriptor strides (from LC_DESCRIPTOR subtype 3) */
typedef struct AneHwxSurfaceLayout {
    bool     valid;
    uint32_t direction;
    uint32_t width;
    uint32_t height;
    uint32_t channels;
    uint32_t element_bytes;
    uint64_t row_stride_bytes;
    uint64_t plane_stride_bytes;
    uint64_t batch_stride_bytes;
} AneHwxSurfaceLayout;

typedef struct AneHwxSections {
    uint8_t *generic;
    size_t   generic_size;
    uint8_t *operation;
    size_t   operation_size;
    uint8_t *procedure;
    size_t   procedure_size;
    uint8_t *text_properties;
    size_t   text_properties_size;
    uint32_t chip_family;
    uint32_t task_count;
    uint32_t surface_count;
    AneHwxSurfaceLayout surface_layouts[DRM_ANE_H16_SURFACES];
} AneHwxSections;

typedef struct AneSurfaceDesc {
    uint32_t            index;
    uint32_t            direction;
    uint64_t            size;
    AneHwxSurfaceLayout layout;
} AneSurfaceDesc;

/*
 * Injectable fence wait ops for deterministic host unit testing.
 * wait_and_check returns:
 *   0          : fence signaled cleanly (status > 0)
 *  -ETIMEDOUT  : timed out waiting for fence
 *  -errno      : kernel fence signaled negative error or poll/ioctl failed
 * is_signaled returns true if the fence has signaled (success or error).
 */
typedef struct AneFenceOps {
    int  (*wait_and_check)(int fd, int timeout_ms, void *user);
    bool (*is_signaled)(int fd, void *user);
    void (*close_fd)(int fd, void *user);
    void *user;
} AneFenceOps;

/*
 * Optional injectable ABI v3.3 timeline/sync_exec ops for deterministic host testing.
 * When NULL, real DRM ioctls on prog->fd are issued.
 */
typedef struct AneRuntimeHooks {
    int  (*exec_sync_bank)(void *user, uint32_t bank_idx, int in_fence_fd, int *out_fence_fd);
    int  (*exec_timeline)(void *user, uint32_t bank_idx,
                          uint32_t wait_syncobj, uint64_t wait_point,
                          uint32_t signal_syncobj, uint64_t signal_point);
    int  (*timeline_wait_available)(void *user, uint32_t syncobj, uint64_t point, int timeout_ms);
    int  (*timeline_wait_and_check)(void *user, uint32_t syncobj, uint64_t point, int timeout_ms);
    bool (*check_wedged)(void *user);
    void *user;
} AneRuntimeHooks;

typedef enum AneQuarantineState {
    ANE_HEALTH_OK = 0,
    ANE_HEALTH_ERROR_RECOVERABLE = 1,
    ANE_HEALTH_QUARANTINED = 2
} AneQuarantineState;

typedef struct AneTrackedFence {
    int      fd;
    uint64_t submit_seq;
} AneTrackedFence;

typedef struct AneQuarantineTracker {
    AneTrackedFence   ring[ANE_MAX_IN_FLIGHT_FENCES];
    uint32_t          head;
    uint32_t          count;
    uint32_t          max_in_flight;
    int               timeout_ms;
    uint64_t          next_seq;
    _Atomic int       state;          /* AneQuarantineState */
    uint32_t          consecutive_errors;
    AneFenceOps       ops;
} AneQuarantineTracker;

typedef struct AneH16Program {
    int                  fd;
    AneDeviceInfo        info;
    uint32_t             bank_count;
    uint32_t             surface_count;
    AneSurfaceDesc       surfaces[DRM_ANE_H16_SURFACES];
    int                  in_surface_index;
    int                  out_surface_index;
    uint64_t             in_surface_size;
    uint64_t             out_surface_size;
    char                 loaded_hwx_path[512];
    AneQuarantineTracker tracker;
    const AneRuntimeHooks *hooks;
    uint64_t             exec_count;
} AneH16Program;

/* Chip name helper ("h15", "h16", "h17", or "unknown") */
const char *ane_chip_family_name(uint32_t chip_family);

/* Mode name helper ("auto", "pure", "hybrid_s1", "hybrid_tile") */
const char *ane_mode_name(uint16_t mode);

/* Hardware discovery & sysfs health */
bool ane_device_is_wedged(const char *dev_path);
int  ane_probe_device_path(const char *dev_path, AneDeviceInfo *out_info);
int  ane_probe_first_device(AneDeviceInfo *out_info);

/* HWX parser & ABI v3 section builder */
void ane_hwx_sections_free(AneHwxSections *sec);
int  ane_hwx_chip_family(const uint8_t *hwx, size_t hwx_size, uint32_t *out_chip);
int  ane_hwx_build_sections(const uint8_t *hwx, size_t hwx_size, AneHwxSections *out_sec);

/* Cache resolution (~/.cache/aurora-fsr4-ane/) */
int ane_cache_get_dir(const char *override_dir, char *out_dir, size_t out_dir_size);
int ane_cache_resolve_hwx(
    const char *override_dir,
    uint32_t chip_family,
    const Fsr4AneSentinelHeader *hdr,
    const Fsr4AneGeometry *geom,
    char *out_path,
    size_t out_path_size);

/* Sync-file fence utilities */
int  ane_dup_fd_cloexec(int fd);
int  ane_sync_file_wait_and_check(int fd, int timeout_ms);
bool ane_sync_file_is_signaled(int fd);

/* Quarantine tracker state machine (strict: any unexpected fence/ANE error quarantines) */
void ane_tracker_init(
    AneQuarantineTracker *tr,
    uint32_t max_in_flight,
    int timeout_ms,
    const AneFenceOps *ops_or_null);
bool ane_tracker_is_quarantined(const AneQuarantineTracker *tr);
AneQuarantineState ane_tracker_state(const AneQuarantineTracker *tr);
void ane_tracker_force_quarantine(AneQuarantineTracker *tr);
int  ane_tracker_push_fence(AneQuarantineTracker *tr, int fence_fd);
int  ane_tracker_pop_oldest_fd(AneQuarantineTracker *tr);
int  ane_tracker_wait_and_close_fd(AneQuarantineTracker *tr, int fence_fd);
int  ane_tracker_drain_oldest(AneQuarantineTracker *tr);
int  ane_tracker_drain_all(AneQuarantineTracker *tr);

/* Program load / dma-buf export / async fenced & timeline execution / unload */
int  ane_h16_load_hwx_buffer_banks(
    const char *dev_path,
    const uint8_t *hwx,
    size_t hwx_size,
    uint64_t min_in_bytes,
    uint64_t min_out_bytes,
    int timeout_ms,
    uint32_t requested_banks,
    AneH16Program *out_prog);
int  ane_h16_load_hwx_file_banks(
    const char *dev_path,
    const char *hwx_path,
    uint64_t min_in_bytes,
    uint64_t min_out_bytes,
    int timeout_ms,
    uint32_t requested_banks,
    AneH16Program *out_prog);
int  ane_h16_load_hwx_buffer(
    const char *dev_path,
    const uint8_t *hwx,
    size_t hwx_size,
    uint64_t min_in_bytes,
    uint64_t min_out_bytes,
    int timeout_ms,
    AneH16Program *out_prog);
int  ane_h16_load_hwx_file(
    const char *dev_path,
    const char *hwx_path,
    uint64_t min_in_bytes,
    uint64_t min_out_bytes,
    int timeout_ms,
    AneH16Program *out_prog);

int  ane_h16_export_dmabuf_bank(
    const AneH16Program *prog,
    uint32_t bank_idx,
    uint32_t surface_index,
    bool rdwr);
int  ane_h16_export_dmabuf(const AneH16Program *prog, uint32_t surface_index, bool rdwr);

int  ane_h16_exec_sync_bank(
    AneH16Program *prog,
    uint32_t bank_idx,
    int in_fence_fd,
    int *out_fence_fd);
int  ane_h16_exec_sync(AneH16Program *prog, int in_fence_fd, int *out_fence_fd);

/* ABI v3.3 persistent drm_syncobj timeline helpers */
int  ane_h16_import_syncobj_fd(const AneH16Program *prog, int opaque_fd, uint32_t *out_handle);
void ane_h16_destroy_syncobj(const AneH16Program *prog, uint32_t handle);
int  ane_h16_exec_timeline(
    AneH16Program *prog,
    uint32_t bank_idx,
    uint32_t wait_syncobj,
    uint64_t wait_point,
    uint32_t signal_syncobj,
    uint64_t signal_point);
int  ane_h16_timeline_wait_and_check(
    AneH16Program *prog,
    uint32_t syncobj,
    uint64_t point,
    int timeout_ms);

void ane_h16_unload(AneH16Program *prog);

#ifdef __cplusplus
}
#endif

#endif /* AURORA_FSR4_ANE_H16_RUNTIME_H */
