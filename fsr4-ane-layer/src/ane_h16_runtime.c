/* SPDX-License-Identifier: MIT */
#define _GNU_SOURCE

#include "ane_h16_runtime.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define HWX_MAGIC           0xbeeffaceU
#define HWX_CPU_TYPE        0x80U
#define HWX_FILE_TYPE       2U
#define HWX_FLAGS           0x200000U
#define HWX_LC_SEGMENT_64   0x19U
#define HWX_LC_DESCRIPTOR   4U
#define HWX_LC_BUF_REF      0x40U
#define HWX_TENSOR_DESC_MIN 0xd48U
#define HWX_PROLOGUE_BYTES  16U
#define HWX_TASK_ALIGN      16U
#define HWX_MAX_FILE_BYTES  (64U * 1024U * 1024U)
#define HWX_MAX_BAR_SLOTS   64U

static inline uint32_t rd_u32_le(const uint8_t *p) {
    return ((uint32_t)p[0]) |
           ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static inline uint64_t rd_u64_le(const uint8_t *p) {
    return ((uint64_t)rd_u32_le(p)) |
           ((uint64_t)rd_u32_le(p + 4) << 32);
}

static inline void wr_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xffU);
    p[1] = (uint8_t)((v >> 8) & 0xffU);
    p[2] = (uint8_t)((v >> 16) & 0xffU);
    p[3] = (uint8_t)((v >> 24) & 0xffU);
}

static inline void wr_u64_le(uint8_t *p, uint64_t v) {
    wr_u32_le(p, (uint32_t)(v & 0xffffffffU));
    wr_u32_le(p + 4, (uint32_t)(v >> 32));
}

static int read_fixed_name(const uint8_t *buf, size_t buf_len, size_t off, char out[17]) {
    if (off > buf_len || buf_len - off < 16U) {
        return -EINVAL;
    }
    const uint8_t *raw = buf + off;
    size_t nul = 16U;
    for (size_t i = 0; i < 16U; ++i) {
        if (raw[i] == 0U) {
            nul = i;
            break;
        }
    }
    if (nul == 16U) {
        return -EINVAL;
    }
    memcpy(out, raw, nul);
    out[nul] = '\0';
    return 0;
}

const char *ane_chip_family_name(uint32_t chip_family) {
    switch (chip_family) {
    case DRM_ANE_CHIP_H13: return "h13";
    case DRM_ANE_CHIP_H14: return "h14";
    case DRM_ANE_CHIP_H15: return "h15";
    case DRM_ANE_CHIP_H16: return "h16";
    case DRM_ANE_CHIP_H17: return "h17";
    default:               return "unknown";
    }
}

const char *ane_mode_name(uint16_t mode) {
    switch (mode) {
    case FSR4_ANE_MODE_AUTO:          return "auto";
    case FSR4_ANE_MODE_PURE_ANE:      return "pure";
    case FSR4_ANE_MODE_HYBRID_SCALE1: return "hybrid_s1";
    case FSR4_ANE_MODE_HYBRID_TILE:   return "hybrid_tile";
    default:                          return "unknown";
    }
}

static int ioctl_retry(int fd, unsigned long req, void *arg) {
    int rc;
    do {
        rc = ioctl(fd, req, arg);
    } while (rc < 0 && errno == EINTR);
    return (rc < 0) ? -errno : 0;
}

bool ane_device_is_wedged(const char *dev_path) {
    if (!dev_path || dev_path[0] == '\0') {
        return false;
    }
    const char *base = strrchr(dev_path, '/');
    const char *node = base ? (base + 1) : dev_path;
    char sysfs[256];
    int n = snprintf(sysfs, sizeof(sysfs), "/sys/class/accel/%s/device/wedged", node);
    if (n <= 0 || (size_t)n >= sizeof(sysfs)) {
        return false;
    }
    int fd = open(sysfs, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return false;
    }
    char buf[16];
    ssize_t r = read(fd, buf, sizeof(buf) - 1U);
    close(fd);
    if (r <= 0) {
        return false;
    }
    buf[r] = '\0';
    return buf[0] == '1';
}

static bool prog_check_wedged(const AneH16Program *prog) {
    if (!prog) {
        return false;
    }
    if (prog->hooks && prog->hooks->check_wedged) {
        return prog->hooks->check_wedged(prog->hooks->user);
    }
    return ane_device_is_wedged(prog->info.dev_path);
}

int ane_probe_device_path(const char *dev_path, AneDeviceInfo *out_info) {
    if (!dev_path || !out_info) {
        return -EINVAL;
    }
    memset(out_info, 0, sizeof(*out_info));

    int fd = open(dev_path, O_RDWR | O_CLOEXEC);
    if (fd < 0) {
        return -errno;
    }

    struct aurora_drm_version probe;
    memset(&probe, 0, sizeof(probe));
    int err = ioctl_retry(fd, AURORA_DRM_IOCTL_VERSION, &probe);
    if (err != 0) {
        close(fd);
        return err;
    }

    char name_buf[64];
    char date_buf[64];
    char desc_buf[128];
    memset(name_buf, 0, sizeof(name_buf));
    memset(date_buf, 0, sizeof(date_buf));
    memset(desc_buf, 0, sizeof(desc_buf));

    struct aurora_drm_version ver;
    memset(&ver, 0, sizeof(ver));
    ver.name_len = probe.name_len < (sizeof(name_buf) - 1U) ? probe.name_len : (sizeof(name_buf) - 1U);
    ver.name = name_buf;
    ver.date_len = probe.date_len < (sizeof(date_buf) - 1U) ? probe.date_len : (sizeof(date_buf) - 1U);
    ver.date = date_buf;
    ver.desc_len = probe.desc_len < (sizeof(desc_buf) - 1U) ? probe.desc_len : (sizeof(desc_buf) - 1U);
    ver.desc = desc_buf;

    err = ioctl_retry(fd, AURORA_DRM_IOCTL_VERSION, &ver);
    if (err != 0) {
        close(fd);
        return err;
    }

    if (strncmp(name_buf, "ane", 3) != 0 || (ver.name_len != 3 && name_buf[3] != '\0')) {
        close(fd);
        return -ENODEV;
    }

    struct drm_ane_get_caps caps;
    memset(&caps, 0, sizeof(caps));
    err = ioctl_retry(fd, DRM_IOCTL_ANE_GET_CAPS, &caps);
    close(fd);
    if (err != 0) {
        return err;
    }

    snprintf(out_info->dev_path, sizeof(out_info->dev_path), "%s", dev_path);
    snprintf(out_info->driver_name, sizeof(out_info->driver_name), "%s", name_buf);
    out_info->drm_major = ver.version_major;
    out_info->drm_minor = ver.version_minor;
    out_info->abi_version = caps.abi_version;
    out_info->chip_family = caps.chip_family;
    out_info->wedged = ane_device_is_wedged(dev_path);
    bool supported_chip =
        (caps.chip_family == DRM_ANE_CHIP_H15 ||
         caps.chip_family == DRM_ANE_CHIP_H16 ||
         caps.chip_family == DRM_ANE_CHIP_H17);
    out_info->dmabuf_sync_supported =
        (caps.abi_version == DRM_ANE_ABI_V3) &&
        (ver.version_minor >= 2) &&
        !out_info->wedged &&
        supported_chip;
    out_info->timeline_multibank_supported =
        out_info->dmabuf_sync_supported && (ver.version_minor >= 3);
    return 0;
}

int ane_probe_first_device(AneDeviceInfo *out_info) {
    if (!out_info) {
        return -EINVAL;
    }

    const char *env_dev = getenv("AURORA_FSR4_ANE_DEV");
    if (env_dev && env_dev[0] != '\0') {
        int err = ane_probe_device_path(env_dev, out_info);
        if (err == 0 && !out_info->dmabuf_sync_supported) {
            return -ENOTSUP;
        }
        return err;
    }

    for (int i = 0; i < 8; ++i) {
        char path[64];
        snprintf(path, sizeof(path), "/dev/accel/accel%d", i);
        AneDeviceInfo info;
        if (ane_probe_device_path(path, &info) == 0 && info.dmabuf_sync_supported) {
            *out_info = info;
            return 0;
        }
    }
    return -ENODEV;
}

void ane_hwx_sections_free(AneHwxSections *sec) {
    if (!sec) {
        return;
    }
    free(sec->generic);
    free(sec->operation);
    free(sec->procedure);
    free(sec->text_properties);
    memset(sec, 0, sizeof(*sec));
}

int ane_hwx_chip_family(const uint8_t *hwx, size_t hwx_size, uint32_t *out_chip) {
    if (!hwx || !out_chip || hwx_size < 32U) {
        return -EINVAL;
    }
    uint32_t subtype = rd_u32_le(hwx + 8U);
    switch (subtype) {
    case 6U: *out_chip = DRM_ANE_CHIP_H15; return 0;
    case 7U: *out_chip = DRM_ANE_CHIP_H16; return 0;
    case 9U: *out_chip = DRM_ANE_CHIP_H17; return 0;
    default: return -ENOTSUP;
    }
}

static uint32_t popcount16(uint16_t v) {
    uint32_t c = 0;
    while (v != 0U) {
        c += (uint32_t)(v & 1U);
        v >>= 1;
    }
    return c;
}

/* Parse an Apple HWX LC_DESCRIPTOR subtype 3 tensor descriptor for exact strides */
static bool parse_hwx_tensor_desc(
    const uint8_t *c,
    size_t len,
    AneHwxSurfaceLayout *out_layout,
    char out_short_name[9])
{
    memset(out_layout, 0, sizeof(*out_layout));
    memset(out_short_name, 0, 9);
    if (!c || len < HWX_TENSOR_DESC_MIN) {
        return false;
    }
    uint32_t direction = rd_u32_le(c + 0x14U);
    uint32_t format = rd_u32_le(c + 0x24U);
    uint32_t channels = rd_u32_le(c + 0x2cU);
    uint32_t height = rd_u32_le(c + 0x30U);
    uint32_t width = rd_u32_le(c + 0x34U);
    uint64_t batch = rd_u64_le(c + 0x50U);
    uint64_t plane = rd_u64_le(c + 0x58U);
    uint64_t row = rd_u64_le(c + 0x60U);
    uint32_t elem_bytes = rd_u32_le(c + 0x68U);
    uint32_t shortoff = rd_u32_le(c + 0x7cU);

    if ((direction != DRM_ANE_H16_SURFACE_DIR_INPUT &&
         direction != DRM_ANE_H16_SURFACE_DIR_OUTPUT) ||
        channels == 0U || height == 0U || width == 0U) {
        return false;
    }
    /* Match kernel hwx_formats: fp16=(5,2), int8=(2,1), uint8=(3,1) */
    if (!((format == 5U && elem_bytes == 2U) ||
          ((format == 2U || format == 3U) && elem_bytes == 1U))) {
        return false;
    }
    uint64_t min_row = (uint64_t)width * (uint64_t)elem_bytes;
    if (row < min_row || plane < (uint64_t)height * row ||
        batch < (uint64_t)channels * plane) {
        return false;
    }

    if (shortoff < len) {
        size_t avail = len - (size_t)shortoff;
        size_t max_copy = (avail < 8U) ? avail : 8U;
        for (size_t i = 0; i < max_copy; ++i) {
            uint8_t ch = c[shortoff + i];
            out_short_name[i] = (char)ch;
            if (ch == 0U) {
                break;
            }
        }
    }

    out_layout->valid = true;
    out_layout->direction = direction;
    out_layout->width = width;
    out_layout->height = height;
    out_layout->channels = channels;
    out_layout->element_bytes = elem_bytes;
    out_layout->row_stride_bytes = row;
    out_layout->plane_stride_bytes = plane;
    out_layout->batch_stride_bytes = batch;
    return true;
}

int ane_hwx_build_sections(const uint8_t *hwx, size_t hwx_size, AneHwxSections *out_sec) {
    if (!hwx || !out_sec || hwx_size < 32U || hwx_size > HWX_MAX_FILE_BYTES) {
        return -EINVAL;
    }
    memset(out_sec, 0, sizeof(*out_sec));

    uint32_t magic = rd_u32_le(hwx + 0x00U);
    uint32_t cpu_type = rd_u32_le(hwx + 0x04U);
    uint32_t chip_family = 0;
    int err = ane_hwx_chip_family(hwx, hwx_size, &chip_family);
    if (err != 0) {
        return err;
    }
    uint32_t file_type = rd_u32_le(hwx + 0x0cU);
    uint32_t ncmds = rd_u32_le(hwx + 0x10U);
    uint32_t sizeofcmds = rd_u32_le(hwx + 0x14U);
    uint32_t flags = rd_u32_le(hwx + 0x18U);
    uint32_t reserved = rd_u32_le(hwx + 0x1cU);

    if (magic != HWX_MAGIC || cpu_type != HWX_CPU_TYPE ||
        file_type != HWX_FILE_TYPE || flags != HWX_FLAGS || reserved != 0U) {
        return -EINVAL;
    }
    if ((size_t)sizeofcmds > hwx_size - 32U) {
        return -EINVAL;
    }
    size_t cmd_end = 32U + (size_t)sizeofcmds;

    bool has_text = false;
    uint64_t text_size = 0;
    uint32_t text_offset = 0;

    bool has_kernel = false;
    uint64_t kernel_addr = 0;

    bool has_scratch = false;
    uint64_t scratch_addr = 0;
    uint64_t scratch_size = 0;

    struct {
        uint32_t direction;
        uint64_t addr;
        uint64_t vmsize;
    } surfaces[DRM_ANE_H16_SURFACES];
    uint32_t surface_count = 0;

    struct {
        AneHwxSurfaceLayout layout;
        char short_name[9];
    } parsed_tensors[DRM_ANE_H16_SURFACES];
    uint32_t tensor_count = 0;

    struct {
        uint64_t vm;
        char name[9];
    } buf_refs[DRM_ANE_H16_SURFACES];
    uint32_t ref_count = 0;

    const uint8_t *prog_desc = NULL;
    size_t prog_desc_size = 0;

    size_t cursor = 32U;
    for (uint32_t ci = 0; ci < ncmds; ++ci) {
        if (cursor + 8U > cmd_end) {
            return -EINVAL;
        }
        uint32_t cmd = rd_u32_le(hwx + cursor);
        uint32_t cmdsize = rd_u32_le(hwx + cursor + 4U);
        if (cmdsize < 8U || (size_t)cmdsize > cmd_end - cursor) {
            return -EINVAL;
        }
        if (cmd == HWX_LC_SEGMENT_64) {
            if (cmdsize < 72U) {
                return -EINVAL;
            }
            char segname[17];
            if (read_fixed_name(hwx, hwx_size, cursor + 8U, segname) != 0) {
                return -EINVAL;
            }
            uint64_t vmsize = rd_u64_le(hwx + cursor + 0x20U);
            uint32_t initprot = rd_u32_le(hwx + cursor + 0x3cU);
            uint32_t nsects = rd_u32_le(hwx + cursor + 0x40U);
            if (nsects > (cmdsize - 72U) / 80U || (size_t)72U + (size_t)nsects * 80U != (size_t)cmdsize) {
                return -EINVAL;
            }
            for (uint32_t si = 0; si < nsects; ++si) {
                size_t soff = cursor + 72U + (size_t)si * 80U;
                char sectname[17];
                if (read_fixed_name(hwx, hwx_size, soff, sectname) != 0) {
                    return -EINVAL;
                }
                uint64_t saddr = rd_u64_le(hwx + soff + 0x20U);
                uint64_t ssize = rd_u64_le(hwx + soff + 0x28U);
                uint32_t sfileoff = rd_u32_le(hwx + soff + 0x30U);

                if (strcmp(segname, "__TEXT") == 0 && strcmp(sectname, "__text") == 0) {
                    has_text = true;
                    text_size = ssize;
                    text_offset = sfileoff;
                } else if (strcmp(segname, "__KERN_0") == 0 && strcmp(sectname, "__kern_0") == 0) {
                    has_kernel = true;
                    kernel_addr = saddr;
                } else if (strcmp(segname, "__DATA") == 0 && strcmp(sectname, "__bss") == 0) {
                    has_scratch = true;
                    scratch_addr = saddr;
                    scratch_size = ssize;
                } else if (strcmp(segname, "__FVMLIB") == 0) {
                    if (surface_count >= DRM_ANE_H16_SURFACES) {
                        return -EINVAL;
                    }
                    surfaces[surface_count].direction = initprot;
                    surfaces[surface_count].addr = saddr;
                    surfaces[surface_count].vmsize = vmsize;
                    surface_count++;
                }
            }
        } else if (cmd == HWX_LC_DESCRIPTOR) {
            if (cmdsize < 12U) {
                return -EINVAL;
            }
            uint32_t subtype = rd_u32_le(hwx + cursor + 8U);
            if (subtype == 4U) {
                prog_desc = hwx + cursor;
                prog_desc_size = cmdsize;
            } else if (subtype == 3U && tensor_count < DRM_ANE_H16_SURFACES) {
                if (parse_hwx_tensor_desc(hwx + cursor, cmdsize,
                                          &parsed_tensors[tensor_count].layout,
                                          parsed_tensors[tensor_count].short_name)) {
                    tensor_count++;
                }
            }
        } else if (cmd == HWX_LC_BUF_REF) {
            if (cmdsize == 32U && ref_count < DRM_ANE_H16_SURFACES) {
                buf_refs[ref_count].vm = rd_u64_le(hwx + cursor + 0x10U);
                memset(buf_refs[ref_count].name, 0, sizeof(buf_refs[ref_count].name));
                memcpy(buf_refs[ref_count].name, hwx + cursor + 0x18U, 8U);
                ref_count++;
            }
        }
        cursor += cmdsize;
    }

    if (!has_text || !prog_desc || surface_count == 0U) {
        return -EINVAL;
    }
    if ((uint64_t)text_offset > hwx_size || text_size > hwx_size - text_offset) {
        return -EINVAL;
    }
    const uint8_t *text_bytes = hwx + text_offset;
    size_t text_len = (size_t)text_size;

    /* Pair parsed HWX tensor descriptors (row/plane strides) with surfaces */
    uint32_t used_tensors = 0;
    for (uint32_t i = 0; i < surface_count; ++i) {
        int matched_t = -1;
        /* Primary match: via LC_BUF_REF (vm -> short name -> tensor short name) */
        for (uint32_t r = 0; r < ref_count; ++r) {
            if (buf_refs[r].vm != surfaces[i].addr || buf_refs[r].name[0] == '\0') {
                continue;
            }
            for (uint32_t t = 0; t < tensor_count; ++t) {
                if ((used_tensors & (1U << t)) != 0U) {
                    continue;
                }
                if (parsed_tensors[t].layout.direction == surfaces[i].direction &&
                    strcmp(parsed_tensors[t].short_name, buf_refs[r].name) == 0) {
                    matched_t = (int)t;
                    break;
                }
            }
            if (matched_t >= 0) {
                break;
            }
        }
        /* Fallback match: first unused tensor with matching direction */
        if (matched_t < 0) {
            for (uint32_t t = 0; t < tensor_count; ++t) {
                if ((used_tensors & (1U << t)) != 0U) {
                    continue;
                }
                if (parsed_tensors[t].layout.direction == surfaces[i].direction) {
                    matched_t = (int)t;
                    break;
                }
            }
        }
        if (matched_t >= 0) {
            used_tensors |= (1U << (uint32_t)matched_t);
            out_sec->surface_layouts[i] = parsed_tensors[matched_t].layout;
        }
    }

    /* Walk task stream to count tasks and gather BAR slot bitmask (0..63). */
    size_t stream_off = HWX_PROLOGUE_BYTES;
    uint32_t task_count = 0;
    uint64_t bar_slot_mask = 0;

    while (stream_off < text_len) {
        if (text_len - stream_off < HWX_TASK_ALIGN) {
            return -EINVAL;
        }
        uint32_t w0 = rd_u32_le(text_bytes + stream_off);
        size_t words = (size_t)((w0 >> 16) & 0x7ffU);
        if (words == 0U) {
            stream_off += HWX_TASK_ALIGN;
            continue;
        }
        if (words < 9U || words > (text_len - stream_off) / 4U) {
            return -EINVAL;
        }
        size_t task_end = stream_off + 4U * words;
        uint32_t w8 = rd_u32_le(text_bytes + stream_off + 32U);
        size_t hdr_words = ((w8 & 3U) == 3U) ? 10U : 9U;
        size_t rec = stream_off + 4U * hdr_words;
        if (rec > task_end) {
            return -EINVAL;
        }
        while (rec < task_end) {
            if (task_end - rec < 4U) {
                return -EINVAL;
            }
            uint32_t h = rd_u32_le(text_bytes + rec);
            rec += 4U;
            size_t count;
            if (((h >> 31) & 1U) == 1U) {
                uint16_t mask = (uint16_t)((h >> 15) & 0xffffU);
                count = 1U + (size_t)popcount16(mask);
            } else {
                if (((h >> 29) & 1U) == 1U) {
                    uint32_t slot = (h >> 23) & 0x3fU;
                    bar_slot_mask |= (1ULL << slot);
                }
                count = (size_t)((h >> 15) & 0x3fU) + 1U;
            }
            if (count > (task_end - rec) / 4U) {
                return -EINVAL;
            }
            rec += 4U * count;
        }
        task_count++;
        if (task_end < text_len) {
            stream_off = (task_end + (HWX_TASK_ALIGN - 1U)) & ~(size_t)(HWX_TASK_ALIGN - 1U);
        } else {
            stream_off = task_end;
        }
    }

    /* Assign buffer IDs: output = 4, inputs = 5, 6, ..., scratch = next. */
    uint32_t next_in = 5U;
    uint32_t surf_ids[DRM_ANE_H16_SURFACES];
    for (uint32_t i = 0; i < surface_count; ++i) {
        if (surfaces[i].direction == DRM_ANE_H16_SURFACE_DIR_OUTPUT) {
            surf_ids[i] = 4U;
        } else if (surfaces[i].direction == DRM_ANE_H16_SURFACE_DIR_INPUT) {
            surf_ids[i] = next_in++;
        } else {
            return -EINVAL;
        }
    }
    uint32_t scratch_id = next_in;

    /* 1. GENERIC section */
    size_t entries = (size_t)surface_count + (has_scratch ? 1U : 0U);
    size_t generic_size = 0x208U + entries * 0x30U;
    uint8_t *generic = (uint8_t *)calloc(1, generic_size);
    if (!generic) {
        return -ENOMEM;
    }
    wr_u32_le(generic + 0x000U, 1U);
    wr_u32_le(generic + 0x004U, 0x10U);
    wr_u32_le(generic + 0x204U, (uint32_t)entries);
    for (uint32_t i = 0; i < surface_count; ++i) {
        size_t base = 0x208U + (size_t)i * 0x30U;
        wr_u32_le(generic + base + 0x00U, 1U);
        wr_u32_le(generic + base + 0x04U, surf_ids[i]);
        wr_u32_le(generic + base + 0x08U, surfaces[i].direction - 1U);
        wr_u32_le(generic + base + 0x10U, surfaces[i].direction);
        wr_u64_le(generic + base + 0x20U, surfaces[i].vmsize);
        wr_u32_le(generic + base + 0x28U, 0xffffU);
    }
    if (has_scratch) {
        size_t base = 0x208U + (size_t)surface_count * 0x30U;
        wr_u32_le(generic + base + 0x00U, 1U);
        wr_u32_le(generic + base + 0x04U, scratch_id);
        wr_u32_le(generic + base + 0x08U, 0U);
        wr_u32_le(generic + base + 0x10U, 1U);
        wr_u64_le(generic + base + 0x20U, scratch_size);
        wr_u32_le(generic + base + 0x28U, 0xffffU);
    }

    /* 2. OPERATION section (ascending BAR slot -> resource/buffer tag) */
    uint32_t bind_slots[HWX_MAX_BAR_SLOTS];
    uint32_t bind_tags[HWX_MAX_BAR_SLOTS];
    uint32_t bind_count = 0;
    bool has_kernel_binding = false;

    for (uint32_t slot = 0; slot < HWX_MAX_BAR_SLOTS; ++slot) {
        if ((bar_slot_mask & (1ULL << slot)) == 0ULL) {
            continue;
        }
        size_t off = 0x10U * (size_t)(slot + 1U);
        if (off + 8U > prog_desc_size) {
            free(generic);
            return -EINVAL;
        }
        uint64_t vm_base = rd_u64_le(prog_desc + off);
        if (vm_base == 0ULL) {
            continue;
        }
        uint32_t tag = 0;
        bool matched = false;
        for (uint32_t i = 0; i < surface_count; ++i) {
            if (surfaces[i].addr == vm_base) {
                tag = surf_ids[i];
                matched = true;
                break;
            }
        }
        if (!matched && has_scratch && scratch_addr == vm_base) {
            tag = scratch_id;
            matched = true;
        }
        if (!matched && has_kernel && kernel_addr == vm_base) {
            tag = DRM_ANE_H16_RESOURCE_KERNEL;
            has_kernel_binding = true;
            matched = true;
        }
        if (!matched) {
            free(generic);
            return -EINVAL;
        }
        bind_slots[bind_count] = slot;
        bind_tags[bind_count] = tag;
        bind_count++;
    }

    if (bind_count == 0U || (has_kernel && !has_kernel_binding)) {
        free(generic);
        return -EINVAL;
    }

    size_t operation_size = 0x410U;
    uint8_t *operation = (uint8_t *)calloc(1, operation_size);
    size_t procedure_size = 0x38U;
    uint8_t *procedure = (uint8_t *)calloc(1, procedure_size);
    size_t text_props_size = 0x28U;
    uint8_t *text_props = (uint8_t *)calloc(1, text_props_size);

    if (!operation || !procedure || !text_props) {
        free(generic);
        free(operation);
        free(procedure);
        free(text_props);
        return -ENOMEM;
    }

    wr_u32_le(operation + 0x00U, 1U);
    wr_u32_le(operation + 0x0cU, bind_count);
    for (uint32_t j = 0; j < bind_count; ++j) {
        wr_u32_le(operation + 0x10U + 8U * j, bind_slots[j]);
        wr_u32_le(operation + 0x14U + 8U * j, bind_tags[j]);
    }

    /* 3. PROCEDURE section */
    wr_u32_le(procedure + 0x00U, 1U);
    wr_u32_le(procedure + 0x04U, 0U);
    wr_u64_le(procedure + 0x08U, 0x18ULL);
    wr_u64_le(procedure + 0x10U, 0x20ULL);
    static const uint32_t proc_words[8] = {1U, 3U, 0U, 0U, 1U, 0U, 0xffffffffU, 4U};
    for (size_t i = 0; i < 8U; ++i) {
        wr_u32_le(procedure + 0x18U + 4U * i, proc_words[i]);
    }

    /* 4. TEXT_PROPERTIES section */
    wr_u32_le(text_props + 0x00U, 1U);
    wr_u32_le(text_props + 0x0cU, task_count);
    wr_u64_le(text_props + 0x20U, text_size);

    out_sec->generic = generic;
    out_sec->generic_size = generic_size;
    out_sec->operation = operation;
    out_sec->operation_size = operation_size;
    out_sec->procedure = procedure;
    out_sec->procedure_size = procedure_size;
    out_sec->text_properties = text_props;
    out_sec->text_properties_size = text_props_size;
    out_sec->chip_family = chip_family;
    out_sec->task_count = task_count;
    out_sec->surface_count = surface_count;
    return 0;
}

int ane_cache_get_dir(const char *override_dir, char *out_dir, size_t out_dir_size) {
    if (!out_dir || out_dir_size == 0U) {
        return -EINVAL;
    }
    if (override_dir && override_dir[0] != '\0') {
        int n = snprintf(out_dir, out_dir_size, "%s", override_dir);
        return (n > 0 && (size_t)n < out_dir_size) ? 0 : -ENAMETOOLONG;
    }
    const char *env_cache = getenv("AURORA_FSR4_ANE_CACHE_DIR");
    if (env_cache && env_cache[0] != '\0') {
        int n = snprintf(out_dir, out_dir_size, "%s", env_cache);
        return (n > 0 && (size_t)n < out_dir_size) ? 0 : -ENAMETOOLONG;
    }
    const char *xdg = getenv("XDG_CACHE_HOME");
    if (xdg && xdg[0] != '\0') {
        int n = snprintf(out_dir, out_dir_size, "%s/aurora-fsr4-ane", xdg);
        return (n > 0 && (size_t)n < out_dir_size) ? 0 : -ENAMETOOLONG;
    }
    const char *home = getenv("HOME");
    if (home && home[0] != '\0') {
        int n = snprintf(out_dir, out_dir_size, "%s/.cache/aurora-fsr4-ane", home);
        return (n > 0 && (size_t)n < out_dir_size) ? 0 : -ENAMETOOLONG;
    }
    return -ENOENT;
}

static bool file_is_regular_readable(const char *path) {
    struct stat st;
    if (stat(path, &st) != 0) {
        return false;
    }
    return S_ISREG(st.st_mode) && access(path, R_OK) == 0;
}

static const char *resolution_tag_for_dims(uint32_t w, uint32_t h) {
    if (w == 1920U && h == 1080U) return "1080p";
    if (w == 2560U && h == 1440U) return "1440p";
    if (w == 3840U && h == 2160U) return "4k";
    return NULL;
}

int ane_cache_resolve_hwx(
    const char *override_dir,
    uint32_t chip_family,
    const Fsr4AneSentinelHeader *hdr,
    const Fsr4AneGeometry *geom,
    char *out_path,
    size_t out_path_size)
{
    if (!hdr || !geom || !out_path || out_path_size == 0U) {
        return -EINVAL;
    }

    if (!override_dir) {
        const char *explicit_hwx = getenv("AURORA_FSR4_ANE_HWX");
        if (explicit_hwx && explicit_hwx[0] != '\0') {
            if (!file_is_regular_readable(explicit_hwx)) {
                return -ENOENT;
            }
            int n = snprintf(out_path, out_path_size, "%s", explicit_hwx);
            return (n > 0 && (size_t)n < out_path_size) ? 0 : -ENAMETOOLONG;
        }
    }

    char cache_dir[384];
    int err = ane_cache_get_dir(override_dir, cache_dir, sizeof(cache_dir));
    if (err != 0) {
        return err;
    }

    const char *soc = ane_chip_family_name(chip_family);
    const char *mode_s = ane_mode_name(hdr->mode);
    bool is_post_stem = (hdr->flags & FSR4_ANE_FLAG_SCRATCH_POST_STEM) != 0U;
    bool is_subwidth_tile = (hdr->mode == FSR4_ANE_MODE_HYBRID_TILE) &&
                            (hdr->tile_w > 0U) && (hdr->tile_w < hdr->width);
    const char *short_mode = NULL;
    const char *res_tag = NULL;
    if (is_post_stem) {
        if (hdr->mode == FSR4_ANE_MODE_HYBRID_TILE) {
            short_mode = "post_stem_tile";
            res_tag = is_subwidth_tile ? NULL : resolution_tag_for_dims(hdr->width, hdr->height);
        } else {
            short_mode = "post_stem";
            res_tag = resolution_tag_for_dims(hdr->width, hdr->height);
        }
    } else if (hdr->mode == FSR4_ANE_MODE_HYBRID_TILE) {
        short_mode = "tile";
        res_tag = is_subwidth_tile ? NULL : resolution_tag_for_dims(hdr->width, hdr->height);
    } else if (hdr->mode == FSR4_ANE_MODE_HYBRID_SCALE1) {
        short_mode = "scale1";
        res_tag = resolution_tag_for_dims(geom->grid_w * 4U, geom->grid_h * 4U);
    }

    uint64_t hash64 = ((uint64_t)hdr->model_hash_hi << 32) | (uint64_t)hdr->model_hash_lo;
    uint32_t preset = 0U;
    bool has_preset = fsr4_ane_header_extract_preset(hdr, &preset);

    char candidates[24][512];
    int count = 0;

    if (has_preset) {
        if (is_post_stem) {
            bool strict_ch = (geom->ane_out_channels != 16U);
            if (hash64 != 0ULL) {
                snprintf(candidates[count++], sizeof(candidates[0]),
                         "%s/fsr4_%016llx_p%u_%s_%s_%ux%u_c%uto%u.hwx",
                         cache_dir, (unsigned long long)hash64, preset, soc, short_mode,
                         geom->grid_w, geom->grid_h,
                         geom->ane_in_channels, geom->ane_out_channels);
                if (!strict_ch && res_tag) {
                    snprintf(candidates[count++], sizeof(candidates[0]),
                             "%s/fsr4_%016llx_p%u_%s_%s_%s.hwx",
                             cache_dir, (unsigned long long)hash64, preset, soc, short_mode, res_tag);
                }
            }
            if (!strict_ch) {
                snprintf(candidates[count++], sizeof(candidates[0]),
                         "%s/fsr4_default_p%u_%s_%s_%ux%u.hwx",
                         cache_dir, preset, soc, short_mode, geom->grid_w, geom->grid_h);
                if (res_tag) {
                    snprintf(candidates[count++], sizeof(candidates[0]),
                             "%s/fsr4_default_p%u_%s_%s_%s.hwx",
                             cache_dir, preset, soc, short_mode, res_tag);
                }
            } else {
                snprintf(candidates[count++], sizeof(candidates[0]),
                         "%s/fsr4_default_p%u_%s_%s_%ux%u_c%uto%u.hwx",
                         cache_dir, preset, soc, short_mode, geom->grid_w, geom->grid_h,
                         geom->ane_in_channels, geom->ane_out_channels);
            }
        } else {
            if (hash64 != 0ULL) {
                snprintf(candidates[count++], sizeof(candidates[0]),
                         "%s/fsr4_%016llx_p%u_%s_%s_%ux%u_c%uto%u.hwx",
                         cache_dir, (unsigned long long)hash64, preset, soc, mode_s,
                         geom->grid_w, geom->grid_h,
                         geom->ane_in_channels, geom->ane_out_channels);
                if (short_mode && res_tag) {
                    snprintf(candidates[count++], sizeof(candidates[0]),
                             "%s/fsr4_%016llx_p%u_%s_%s_%s.hwx",
                             cache_dir, (unsigned long long)hash64, preset, soc, short_mode, res_tag);
                }
            }
            snprintf(candidates[count++], sizeof(candidates[0]),
                     "%s/fsr4_default_p%u_%s_%s_%ux%u.hwx",
                     cache_dir, preset, soc, mode_s, geom->grid_w, geom->grid_h);
            if (short_mode && res_tag) {
                snprintf(candidates[count++], sizeof(candidates[0]),
                         "%s/fsr4_default_p%u_%s_%s_%s.hwx",
                         cache_dir, preset, soc, short_mode, res_tag);
            }
        }

        for (int i = 0; i < count; ++i) {
            if (file_is_regular_readable(candidates[i])) {
                int n = snprintf(out_path, out_path_size, "%s", candidates[i]);
                return (n > 0 && (size_t)n < out_path_size) ? 0 : -ENAMETOOLONG;
            }
        }

        /* Preset 5 (Ultra Performance) uses incompatible weights; never silently fall back. */
        const char *strict_env = getenv("AURORA_FSR4_ANE_STRICT_PRESET");
        if (preset == 5U || (strict_env && strict_env[0] == '1')) {
            return -ENOENT;
        }
        count = 0;
    }

    if (is_post_stem) {
        bool strict_ch = (geom->ane_out_channels != 16U);
        if (hash64 != 0ULL) {
            snprintf(candidates[count++], sizeof(candidates[0]),
                     "%s/fsr4_%016llx_%s_%s_%ux%u_c%uto%u.hwx",
                     cache_dir, (unsigned long long)hash64, soc, short_mode,
                     geom->grid_w, geom->grid_h,
                     geom->ane_in_channels, geom->ane_out_channels);
            if (!strict_ch && res_tag) {
                snprintf(candidates[count++], sizeof(candidates[0]),
                         "%s/fsr4_%016llx_%s_%s_%s.hwx",
                         cache_dir, (unsigned long long)hash64, soc, short_mode, res_tag);
            }
            if (hdr->mode == FSR4_ANE_MODE_HYBRID_TILE) {
                snprintf(candidates[count++], sizeof(candidates[0]),
                         "%s/fsr4_%016llx_%s_post_stem_%ux%u_c%uto%u.hwx",
                         cache_dir, (unsigned long long)hash64, soc,
                         geom->grid_w, geom->grid_h,
                         geom->ane_in_channels, geom->ane_out_channels);
            }
        }
        if (!strict_ch) {
            snprintf(candidates[count++], sizeof(candidates[0]),
                     "%s/fsr4_default_%s_%s_%ux%u.hwx",
                     cache_dir, soc, short_mode, geom->grid_w, geom->grid_h);
            if (res_tag) {
                snprintf(candidates[count++], sizeof(candidates[0]),
                         "%s/fsr4_default_%s_%s_%s.hwx",
                         cache_dir, soc, short_mode, res_tag);
            }
            if (hdr->mode == FSR4_ANE_MODE_HYBRID_TILE) {
                snprintf(candidates[count++], sizeof(candidates[0]),
                         "%s/fsr4_default_%s_post_stem_%ux%u.hwx",
                         cache_dir, soc, geom->grid_w, geom->grid_h);
            }
        }
    } else {
        if (hash64 != 0ULL) {
            snprintf(candidates[count++], sizeof(candidates[0]),
                     "%s/fsr4_%016llx_%s_%s_%ux%u_c%uto%u.hwx",
                     cache_dir, (unsigned long long)hash64, soc, mode_s,
                     geom->grid_w, geom->grid_h,
                     geom->ane_in_channels, geom->ane_out_channels);
            if (short_mode) {
                snprintf(candidates[count++], sizeof(candidates[0]),
                         "%s/fsr4_%016llx_%s_%s_%ux%u_c%uto%u.hwx",
                         cache_dir, (unsigned long long)hash64, soc, short_mode,
                         geom->grid_w, geom->grid_h,
                         geom->ane_in_channels, geom->ane_out_channels);
                if (res_tag) {
                    snprintf(candidates[count++], sizeof(candidates[0]),
                             "%s/fsr4_%016llx_%s_%s_%s.hwx",
                             cache_dir, (unsigned long long)hash64, soc, short_mode, res_tag);
                }
            }
            snprintf(candidates[count++], sizeof(candidates[0]),
                     "%s/fsr4_%016llx_%s_%ux%u.hwx",
                     cache_dir, (unsigned long long)hash64, soc,
                     geom->grid_w, geom->grid_h);
        }
        snprintf(candidates[count++], sizeof(candidates[0]),
                 "%s/fsr4_default_%s_%s_%ux%u.hwx",
                 cache_dir, soc, mode_s, geom->grid_w, geom->grid_h);
        if (short_mode) {
            snprintf(candidates[count++], sizeof(candidates[0]),
                     "%s/fsr4_default_%s_%s_%ux%u.hwx",
                     cache_dir, soc, short_mode, geom->grid_w, geom->grid_h);
            if (res_tag) {
                snprintf(candidates[count++], sizeof(candidates[0]),
                         "%s/fsr4_default_%s_%s_%s.hwx",
                         cache_dir, soc, short_mode, res_tag);
            }
        }
        if (hdr->mode == FSR4_ANE_MODE_HYBRID_TILE) {
            snprintf(candidates[count++], sizeof(candidates[0]),
                     "%s/fsr4_default_%s_pure_%ux%u.hwx",
                     cache_dir, soc, geom->grid_w, geom->grid_h);
        }
        snprintf(candidates[count++], sizeof(candidates[0]),
                 "%s/fsr4_default_%s_%ux%u.hwx",
                 cache_dir, soc, geom->grid_w, geom->grid_h);
    }

    for (int i = 0; i < count; ++i) {
        if (file_is_regular_readable(candidates[i])) {
            int n = snprintf(out_path, out_path_size, "%s", candidates[i]);
            return (n > 0 && (size_t)n < out_path_size) ? 0 : -ENAMETOOLONG;
        }
    }
    return -ENOENT;
}

int ane_dup_fd_cloexec(int fd) {
    if (fd < 0) {
        return -EINVAL;
    }
    int dup_fd = fcntl(fd, F_DUPFD_CLOEXEC, 0);
    return (dup_fd < 0) ? -errno : dup_fd;
}

int ane_sync_file_wait_and_check(int fd, int timeout_ms) {
    if (fd < 0) {
        return -EINVAL;
    }
    struct pollfd pfd;
    pfd.fd = fd;
    pfd.events = POLLIN;
    pfd.revents = 0;

    for (;;) {
        int rc = poll(&pfd, 1, timeout_ms);
        if (rc < 0) {
            if (errno == EINTR) {
                continue;
            }
            return -errno;
        }
        if (rc == 0) {
            return -ETIMEDOUT;
        }
        if ((pfd.revents & (POLLERR | POLLNVAL)) != 0) {
            return -EIO;
        }
        break;
    }

    struct aurora_sync_file_info info;
    memset(&info, 0, sizeof(info));
    int err = ioctl_retry(fd, AURORA_SYNC_IOC_FILE_INFO, &info);
    if (err != 0) {
        return err;
    }
    if (info.status < 0) {
        return info.status;
    }
    if (info.status == 0) {
        return -EAGAIN;
    }
    return 0;
}

bool ane_sync_file_is_signaled(int fd) {
    if (fd < 0) {
        return false;
    }
    struct pollfd pfd;
    pfd.fd = fd;
    pfd.events = POLLIN;
    pfd.revents = 0;
    for (;;) {
        int rc = poll(&pfd, 1, 0);
        if (rc < 0) {
            if (errno == EINTR) {
                continue;
            }
            return false;
        }
        return (rc > 0) && ((pfd.revents & POLLIN) != 0);
    }
}

static int default_fence_wait(int fd, int timeout_ms, void *user) {
    (void)user;
    return ane_sync_file_wait_and_check(fd, timeout_ms);
}

static bool default_fence_is_signaled(int fd, void *user) {
    (void)user;
    return ane_sync_file_is_signaled(fd);
}

static void default_fence_close(int fd, void *user) {
    (void)user;
    if (fd >= 0) {
        close(fd);
    }
}

void ane_tracker_init(
    AneQuarantineTracker *tr,
    uint32_t max_in_flight,
    int timeout_ms,
    const AneFenceOps *ops_or_null)
{
    if (!tr) {
        return;
    }
    memset(tr, 0, sizeof(*tr));
    for (uint32_t i = 0; i < ANE_MAX_IN_FLIGHT_FENCES; ++i) {
        tr->ring[i].fd = -1;
    }
    if (max_in_flight == 0U) {
        max_in_flight = 1U;
    }
    if (max_in_flight > ANE_MAX_IN_FLIGHT_FENCES) {
        max_in_flight = ANE_MAX_IN_FLIGHT_FENCES;
    }
    if (timeout_ms < ANE_MIN_TIMEOUT_MS) {
        timeout_ms = ANE_DEFAULT_TIMEOUT_MS;
    } else if (timeout_ms > ANE_MAX_TIMEOUT_MS) {
        timeout_ms = ANE_MAX_TIMEOUT_MS;
    }
    tr->max_in_flight = max_in_flight;
    tr->timeout_ms = timeout_ms;
    atomic_store_explicit(&tr->state, (int)ANE_HEALTH_OK, memory_order_release);

    if (ops_or_null) {
        tr->ops = *ops_or_null;
    } else {
        tr->ops.wait_and_check = default_fence_wait;
        tr->ops.is_signaled = default_fence_is_signaled;
        tr->ops.close_fd = default_fence_close;
        tr->ops.user = NULL;
    }
}

bool ane_tracker_is_quarantined(const AneQuarantineTracker *tr) {
    if (!tr) {
        return true;
    }
    return atomic_load_explicit(&tr->state, memory_order_acquire) == (int)ANE_HEALTH_QUARANTINED;
}

AneQuarantineState ane_tracker_state(const AneQuarantineTracker *tr) {
    if (!tr) {
        return ANE_HEALTH_QUARANTINED;
    }
    return (AneQuarantineState)atomic_load_explicit(&tr->state, memory_order_acquire);
}

void ane_tracker_force_quarantine(AneQuarantineTracker *tr) {
    if (!tr) {
        return;
    }
    atomic_store_explicit(&tr->state, (int)ANE_HEALTH_QUARANTINED, memory_order_release);
}

int ane_tracker_pop_oldest_fd(AneQuarantineTracker *tr) {
    if (!tr || tr->count == 0U) {
        return -1;
    }
    int fd = tr->ring[tr->head].fd;
    tr->ring[tr->head].fd = -1;
    tr->ring[tr->head].submit_seq = 0;
    tr->head = (tr->head + 1U) % ANE_MAX_IN_FLIGHT_FENCES;
    tr->count--;
    return fd;
}

/*
 * Wait on a previously popped fence fd (callable WITHOUT holding any mutex)
 * and apply strict M2 quarantine on ANY unexpected fence error (including
 * -EIO, -ETIMEDOUT, -ENODEV, or unsignaled fence).
 */
int ane_tracker_wait_and_close_fd(AneQuarantineTracker *tr, int fence_fd) {
    if (!tr || fence_fd < 0) {
        return -EINVAL;
    }
    int err = tr->ops.wait_and_check(fence_fd, tr->timeout_ms, tr->ops.user);
    if (err != 0 || !tr->ops.is_signaled(fence_fd, tr->ops.user)) {
        /*
         * Strict M2 quarantine: ANY unexpected fence/ANE error (including
         * -EIO, -ETIMEDOUT, -ENODEV, or unsignaled status) quarantines
         * immediately so no subsequent frame can queue behind a wedged or
         * faulted ANE session.
         */
        tr->consecutive_errors++;
        atomic_store_explicit(&tr->state, (int)ANE_HEALTH_QUARANTINED, memory_order_release);
        if (err == 0) {
            err = -EIO;
        }
    } else {
        tr->consecutive_errors = 0;
        if (!ane_tracker_is_quarantined(tr)) {
            atomic_store_explicit(&tr->state, (int)ANE_HEALTH_OK, memory_order_release);
        }
    }
    tr->ops.close_fd(fence_fd, tr->ops.user);
    return err;
}

int ane_tracker_drain_oldest(AneQuarantineTracker *tr) {
    if (!tr) {
        return -EINVAL;
    }
    if (tr->count == 0U) {
        return 0;
    }
    int fd = ane_tracker_pop_oldest_fd(tr);
    if (fd < 0) {
        return 0;
    }
    return ane_tracker_wait_and_close_fd(tr, fd);
}

int ane_tracker_push_fence(AneQuarantineTracker *tr, int fence_fd) {
    if (!tr || fence_fd < 0) {
        return -EINVAL;
    }
    if (ane_tracker_is_quarantined(tr)) {
        tr->ops.close_fd(fence_fd, tr->ops.user);
        return -ECANCELED;
    }

    int first_err = 0;
    while (tr->count >= tr->max_in_flight) {
        int derr = ane_tracker_drain_oldest(tr);
        if (derr != 0 && first_err == 0) {
            first_err = derr;
        }
    }

    if (ane_tracker_is_quarantined(tr)) {
        tr->ops.close_fd(fence_fd, tr->ops.user);
        return (first_err != 0) ? first_err : -ECANCELED;
    }

    uint32_t tail = (tr->head + tr->count) % ANE_MAX_IN_FLIGHT_FENCES;
    tr->ring[tail].fd = fence_fd;
    tr->ring[tail].submit_seq = ++tr->next_seq;
    tr->count++;
    return first_err;
}

int ane_tracker_drain_all(AneQuarantineTracker *tr) {
    if (!tr) {
        return -EINVAL;
    }
    int first_err = 0;
    while (tr->count > 0U) {
        int err = ane_tracker_drain_oldest(tr);
        if (err != 0 && first_err == 0) {
            first_err = err;
        }
    }
    return first_err;
}

int ane_h16_load_hwx_buffer_banks(
    const char *dev_path,
    const uint8_t *hwx,
    size_t hwx_size,
    uint64_t min_in_bytes,
    uint64_t min_out_bytes,
    int timeout_ms,
    uint32_t requested_banks,
    AneH16Program *out_prog)
{
    if (!hwx || hwx_size < 32U || !out_prog) {
        return -EINVAL;
    }
    memset(out_prog, 0, sizeof(*out_prog));
    out_prog->fd = -1;
    out_prog->in_surface_index = -1;
    out_prog->out_surface_index = -1;

    AneDeviceInfo info;
    int err = dev_path ? ane_probe_device_path(dev_path, &info)
                       : ane_probe_first_device(&info);
    if (err != 0) {
        return err;
    }
    if (!info.dmabuf_sync_supported || info.wedged) {
        return info.wedged ? -EIO : -ENOTSUP;
    }

    AneHwxSections sec;
    err = ane_hwx_build_sections(hwx, hwx_size, &sec);
    if (err != 0) {
        return err;
    }
    if (sec.chip_family != info.chip_family) {
        ane_hwx_sections_free(&sec);
        return -EINVAL;
    }

    uint32_t bank_count = requested_banks;
    if (bank_count < 1U) {
        bank_count = 1U;
    }
    if (!info.timeline_multibank_supported) {
        bank_count = 1U;
    } else if (bank_count > DRM_ANE_H16_MAX_BANKS) {
        bank_count = DRM_ANE_H16_MAX_BANKS;
    }

    int fd = open(info.dev_path, O_RDWR | O_CLOEXEC);
    if (fd < 0) {
        ane_hwx_sections_free(&sec);
        return -errno;
    }

    struct drm_ane_h16_section ksecs[DRM_ANE_H16_SECTIONS];
    memset(ksecs, 0, sizeof(ksecs));
    ksecs[0].kind = DRM_ANE_H16_SECTION_GENERIC;
    ksecs[0].size = (uint32_t)sec.generic_size;
    ksecs[0].data_ptr = (uint64_t)(uintptr_t)sec.generic;

    ksecs[1].kind = DRM_ANE_H16_SECTION_OPERATION;
    ksecs[1].size = (uint32_t)sec.operation_size;
    ksecs[1].data_ptr = (uint64_t)(uintptr_t)sec.operation;

    ksecs[2].kind = DRM_ANE_H16_SECTION_PROCEDURE;
    ksecs[2].size = (uint32_t)sec.procedure_size;
    ksecs[2].data_ptr = (uint64_t)(uintptr_t)sec.procedure;

    ksecs[3].kind = DRM_ANE_H16_SECTION_TEXT_PROPERTIES;
    ksecs[3].size = (uint32_t)sec.text_properties_size;
    ksecs[3].data_ptr = (uint64_t)(uintptr_t)sec.text_properties;

    struct drm_ane_h16_load load;
    memset(&load, 0, sizeof(load));
    load.hwx_ptr = (uint64_t)(uintptr_t)hwx;
    load.hwx_size = (uint64_t)hwx_size;
    load.sections_ptr = (uint64_t)(uintptr_t)ksecs;
    load.section_count = DRM_ANE_H16_SECTIONS;
    load.flags = 0;
    /* Minor 2 expects bank_count == 0 (old pad); minor 3 accepts 2..DRM_ANE_H16_MAX_BANKS */
    load.bank_count = (bank_count > 1U) ? (uint8_t)bank_count : 0U;

    err = ioctl_retry(fd, DRM_IOCTL_ANE_H16_LOAD, &load);
    if (err == -EINVAL && bank_count > DRM_ANE_H16_MIN_MULTIBANK_MAX) {
        /* Graceful fallback for ABI v3.3 kernels capped at 4 surface banks */
        bank_count = DRM_ANE_H16_MIN_MULTIBANK_MAX;
        memset(&load, 0, sizeof(load));
        load.hwx_ptr = (uint64_t)(uintptr_t)hwx;
        load.hwx_size = (uint64_t)hwx_size;
        load.sections_ptr = (uint64_t)(uintptr_t)ksecs;
        load.section_count = DRM_ANE_H16_SECTIONS;
        load.flags = 0;
        load.bank_count = (uint8_t)bank_count;
        err = ioctl_retry(fd, DRM_IOCTL_ANE_H16_LOAD, &load);
    }
    if (err != 0) {
        ane_hwx_sections_free(&sec);
        close(fd);
        return err;
    }

    if (load.surface_count == 0U || load.surface_count > DRM_ANE_H16_SURFACES) {
        ane_hwx_sections_free(&sec);
        close(fd);
        return -EPROTO;
    }

    int in_idx = -1;
    int out_idx = -1;
    for (uint32_t i = 0; i < load.surface_count; ++i) {
        out_prog->surfaces[i].index = i;
        out_prog->surfaces[i].size = load.surface_size[i];
        out_prog->surfaces[i].direction = load.surface_direction[i];
        if (i < sec.surface_count) {
            out_prog->surfaces[i].layout = sec.surface_layouts[i];
        }
        if (load.surface_direction[i] == DRM_ANE_H16_SURFACE_DIR_INPUT && in_idx < 0) {
            in_idx = (int)i;
        } else if (load.surface_direction[i] == DRM_ANE_H16_SURFACE_DIR_OUTPUT && out_idx < 0) {
            out_idx = (int)i;
        }
    }
    ane_hwx_sections_free(&sec);

    if (in_idx < 0 || out_idx < 0) {
        close(fd);
        return -EINVAL;
    }
    if (load.surface_size[in_idx] < min_in_bytes ||
        load.surface_size[out_idx] < min_out_bytes) {
        close(fd);
        return -ENOSPC;
    }

    out_prog->fd = fd;
    out_prog->info = info;
    out_prog->bank_count = bank_count;
    out_prog->surface_count = load.surface_count;
    out_prog->in_surface_index = in_idx;
    out_prog->out_surface_index = out_idx;
    out_prog->in_surface_size = load.surface_size[in_idx];
    out_prog->out_surface_size = load.surface_size[out_idx];
    ane_tracker_init(&out_prog->tracker, bank_count > 1U ? bank_count : 2U, timeout_ms, NULL);
    return 0;
}

int ane_h16_load_hwx_buffer(
    const char *dev_path,
    const uint8_t *hwx,
    size_t hwx_size,
    uint64_t min_in_bytes,
    uint64_t min_out_bytes,
    int timeout_ms,
    AneH16Program *out_prog)
{
    return ane_h16_load_hwx_buffer_banks(
        dev_path, hwx, hwx_size, min_in_bytes, min_out_bytes, timeout_ms, 1U, out_prog);
}

int ane_h16_load_hwx_file_banks(
    const char *dev_path,
    const char *hwx_path,
    uint64_t min_in_bytes,
    uint64_t min_out_bytes,
    int timeout_ms,
    uint32_t requested_banks,
    AneH16Program *out_prog)
{
    if (!hwx_path || !out_prog) {
        return -EINVAL;
    }
    int fd = open(hwx_path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return -errno;
    }
    struct stat st;
    if (fstat(fd, &st) != 0) {
        int e = -errno;
        close(fd);
        return e;
    }
    if (!S_ISREG(st.st_mode) || st.st_size < 32 || (uint64_t)st.st_size > HWX_MAX_FILE_BYTES) {
        close(fd);
        return -EINVAL;
    }
    size_t len = (size_t)st.st_size;
    uint8_t *buf = (uint8_t *)malloc(len);
    if (!buf) {
        close(fd);
        return -ENOMEM;
    }
    size_t got = 0;
    while (got < len) {
        ssize_t r = read(fd, buf + got, len - got);
        if (r < 0) {
            if (errno == EINTR) {
                continue;
            }
            int e = -errno;
            free(buf);
            close(fd);
            return e;
        }
        if (r == 0) {
            break;
        }
        got += (size_t)r;
    }
    close(fd);
    if (got != len) {
        free(buf);
        return -EIO;
    }

    int err = ane_h16_load_hwx_buffer_banks(
        dev_path, buf, len, min_in_bytes, min_out_bytes, timeout_ms, requested_banks, out_prog);
    free(buf);
    if (err == 0) {
        snprintf(out_prog->loaded_hwx_path, sizeof(out_prog->loaded_hwx_path), "%s", hwx_path);
    }
    return err;
}

int ane_h16_load_hwx_file(
    const char *dev_path,
    const char *hwx_path,
    uint64_t min_in_bytes,
    uint64_t min_out_bytes,
    int timeout_ms,
    AneH16Program *out_prog)
{
    return ane_h16_load_hwx_file_banks(
        dev_path, hwx_path, min_in_bytes, min_out_bytes, timeout_ms, 1U, out_prog);
}

int ane_h16_export_dmabuf_bank(
    const AneH16Program *prog,
    uint32_t bank_idx,
    uint32_t surface_index,
    bool rdwr)
{
    if (!prog || prog->fd < 0 || surface_index >= prog->surface_count) {
        return -EINVAL;
    }
    uint32_t banks = prog->bank_count ? prog->bank_count : 1U;
    if (bank_idx >= banks) {
        return -EINVAL;
    }
    /* Output surfaces are strictly read-only in drivers/accel/ane ABI v3.2+. */
    if (rdwr && prog->surfaces[surface_index].direction == DRM_ANE_H16_SURFACE_DIR_OUTPUT) {
        return -EACCES;
    }
    struct drm_ane_h16_export_dmabuf exp;
    memset(&exp, 0, sizeof(exp));
    exp.index = surface_index;
    exp.flags = DRM_CLOEXEC | (rdwr ? DRM_RDWR : 0U);
    exp.fd = -1;
    exp.bank_idx = (uint8_t)bank_idx;

    int err = ioctl_retry(prog->fd, DRM_IOCTL_ANE_H16_EXPORT_DMABUF, &exp);
    if (err != 0) {
        return err;
    }
    if (exp.fd < 0) {
        return -EIO;
    }
    return exp.fd;
}

int ane_h16_export_dmabuf(const AneH16Program *prog, uint32_t surface_index, bool rdwr) {
    return ane_h16_export_dmabuf_bank(prog, 0U, surface_index, rdwr);
}

int ane_h16_exec_sync_bank(
    AneH16Program *prog,
    uint32_t bank_idx,
    int in_fence_fd,
    int *out_fence_fd)
{
    if (!prog || !out_fence_fd) {
        return -EINVAL;
    }
    *out_fence_fd = -1;
    if (ane_tracker_is_quarantined(&prog->tracker)) {
        return -ECANCELED;
    }
    /* Avoid per-frame sysfs open/read/close on the hot path; check via mock hook or every 128 frames */
    bool should_check_wedge =
        (prog->hooks && prog->hooks->check_wedged) ||
        ((__atomic_add_fetch(&prog->exec_count, 1ULL, __ATOMIC_RELAXED) & 127ULL) == 0ULL);
    if (should_check_wedge && prog_check_wedged(prog)) {
        ane_tracker_force_quarantine(&prog->tracker);
        return -EIO;
    }

    uint32_t banks = prog->bank_count ? prog->bank_count : 1U;
    if (bank_idx >= banks) {
        return -EINVAL;
    }

    if (prog->hooks && prog->hooks->exec_sync_bank) {
        int out_fd = -1;
        int herr = prog->hooks->exec_sync_bank(prog->hooks->user, bank_idx, in_fence_fd, &out_fd);
        if (herr != 0 || out_fd < 0) {
            ane_tracker_force_quarantine(&prog->tracker);
            return (herr != 0) ? herr : -EIO;
        }
        *out_fence_fd = out_fd;
        return 0;
    }

    if (prog->fd < 0) {
        return -EINVAL;
    }

    struct drm_ane_h16_exec_sync exec;
    memset(&exec, 0, sizeof(exec));
    exec.buffers_ptr = 0;
    exec.count = prog->surface_count;
    exec.flags = DRM_ANE_H16_EXEC_IN_PLACE | DRM_ANE_H16_EXEC_SYNC_OUT_FENCE;
    exec.in_fence_fd = in_fence_fd;
    exec.out_fence_fd = -1;
    exec.bank_idx = (uint8_t)bank_idx;

    int err = ioctl_retry(prog->fd, DRM_IOCTL_ANE_H16_EXEC_SYNC, &exec);
    if (err != 0) {
        if (err == -EIO || err == -ENODEV || err == -ECANCELED || prog_check_wedged(prog)) {
            ane_tracker_force_quarantine(&prog->tracker);
        }
        return err;
    }
    if (exec.out_fence_fd < 0) {
        ane_tracker_force_quarantine(&prog->tracker);
        return -EIO;
    }

    int monitor_fd = ane_dup_fd_cloexec(exec.out_fence_fd);
    if (monitor_fd < 0) {
        (void)ane_tracker_push_fence(&prog->tracker, exec.out_fence_fd);
        return monitor_fd;
    }

    int track_err = ane_tracker_push_fence(&prog->tracker, monitor_fd);
    if (track_err != 0 && ane_tracker_is_quarantined(&prog->tracker)) {
        close(exec.out_fence_fd);
        return track_err;
    }

    *out_fence_fd = exec.out_fence_fd;
    return 0;
}

int ane_h16_exec_sync(AneH16Program *prog, int in_fence_fd, int *out_fence_fd) {
    return ane_h16_exec_sync_bank(prog, 0U, in_fence_fd, out_fence_fd);
}

int ane_h16_import_syncobj_fd(const AneH16Program *prog, int opaque_fd, uint32_t *out_handle) {
    if (!prog || prog->fd < 0 || opaque_fd < 0 || !out_handle) {
        return -EINVAL;
    }
    *out_handle = 0U;
    struct aurora_drm_syncobj_handle req;
    memset(&req, 0, sizeof(req));
    req.fd = opaque_fd;
    req.flags = 0U;
    int err = ioctl_retry(prog->fd, AURORA_DRM_IOCTL_SYNCOBJ_FD_TO_HANDLE, &req);
    if (err != 0) {
        return err;
    }
    if (req.handle == 0U) {
        return -EIO;
    }
    *out_handle = req.handle;
    return 0;
}

void ane_h16_destroy_syncobj(const AneH16Program *prog, uint32_t handle) {
    if (!prog || prog->fd < 0 || handle == 0U) {
        return;
    }
    struct aurora_drm_syncobj_destroy req;
    memset(&req, 0, sizeof(req));
    req.handle = handle;
    (void)ioctl_retry(prog->fd, AURORA_DRM_IOCTL_SYNCOBJ_DESTROY, &req);
}

static int ane_h16_wait_syncobj_available(
    const AneH16Program *prog,
    uint32_t syncobj,
    uint64_t point,
    int timeout_ms)
{
    if (!prog || syncobj == 0U) {
        return -EINVAL;
    }
    if (prog->hooks && prog->hooks->timeline_wait_available) {
        return prog->hooks->timeline_wait_available(prog->hooks->user, syncobj, point, timeout_ms);
    }
    if (prog->fd < 0) {
        return -EINVAL;
    }

    struct timespec ts;
    memset(&ts, 0, sizeof(ts));
    clock_gettime(CLOCK_MONOTONIC, &ts);
    int64_t now_ns = (int64_t)ts.tv_sec * 1000000000LL + (int64_t)ts.tv_nsec;
    int64_t abs_timeout = now_ns + (int64_t)timeout_ms * 1000000LL;

    uint32_t handle_val = syncobj;
    uint64_t point_val = point;
    struct aurora_drm_syncobj_timeline_wait w;
    memset(&w, 0, sizeof(w));
    w.handles = (uint64_t)(uintptr_t)&handle_val;
    w.points = (uint64_t)(uintptr_t)&point_val;
    w.timeout_nsec = abs_timeout;
    w.count_handles = 1U;
    w.flags = AURORA_DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL |
              AURORA_DRM_SYNCOBJ_WAIT_FLAGS_WAIT_AVAILABLE;

    int err = ioctl_retry(prog->fd, AURORA_DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, &w);
    return (err == -ETIME) ? -ETIMEDOUT : err;
}

int ane_h16_exec_timeline(
    AneH16Program *prog,
    uint32_t bank_idx,
    uint32_t wait_syncobj,
    uint64_t wait_point,
    uint32_t signal_syncobj,
    uint64_t signal_point)
{
    if (!prog) {
        return -EINVAL;
    }
    if (ane_tracker_is_quarantined(&prog->tracker)) {
        return -ECANCELED;
    }
    /* Avoid per-frame sysfs open/read/close on the hot path; check via mock hook or every 128 frames */
    bool should_check_wedge =
        (prog->hooks && prog->hooks->check_wedged) ||
        ((__atomic_add_fetch(&prog->exec_count, 1ULL, __ATOMIC_RELAXED) & 127ULL) == 0ULL);
    if (should_check_wedge && prog_check_wedged(prog)) {
        ane_tracker_force_quarantine(&prog->tracker);
        return -EIO;
    }

    uint32_t banks = prog->bank_count ? prog->bank_count : 1U;
    if (bank_idx >= banks) {
        return -EINVAL;
    }

    int avail_timeout_ms = (prog->tracker.timeout_ms > 0) ? prog->tracker.timeout_ms : 1000;

    if (prog->hooks && prog->hooks->exec_timeline) {
        int herr = prog->hooks->exec_timeline(
            prog->hooks->user, bank_idx,
            wait_syncobj, wait_point, signal_syncobj, signal_point);
        for (unsigned attempt = 0U;
             attempt < 2U && herr == -EAGAIN && wait_syncobj != 0U &&
             prog->hooks->timeline_wait_available != NULL;
             ++attempt) {
            int werr = ane_h16_wait_syncobj_available(prog, wait_syncobj, wait_point, avail_timeout_ms);
            if (werr != 0) {
                herr = werr;
                break;
            }
            herr = prog->hooks->exec_timeline(
                prog->hooks->user, bank_idx,
                wait_syncobj, wait_point, signal_syncobj, signal_point);
        }
        if (herr != 0) {
            if (herr == -EIO || herr == -ENODEV || herr == -ECANCELED ||
                herr == -ETIMEDOUT || prog_check_wedged(prog)) {
                ane_tracker_force_quarantine(&prog->tracker);
            }
        }
        return herr;
    }

    if (prog->fd < 0) {
        return -EINVAL;
    }

    struct drm_ane_h16_exec_timeline exec;
    memset(&exec, 0, sizeof(exec));
    exec.count = prog->surface_count;
    exec.flags = DRM_ANE_H16_EXEC_IN_PLACE;
    exec.wait_syncobj = wait_syncobj;
    exec.signal_syncobj = signal_syncobj;
    exec.wait_point = wait_point;
    exec.signal_point = signal_point;
    exec.bank_idx = (uint8_t)bank_idx;

    int err = ioctl_retry(prog->fd, DRM_IOCTL_ANE_H16_EXEC_TIMELINE, &exec);
    /*
     * When the Vulkan queue is in VK_QUEUE_SUBMIT_MODE_THREADED (e.g. after an
     * offloaded sparse bind or wait-before-signal), vkQueueSubmit returns before
     * its worker thread installs the dma_fence onto the shared OPAQUE_FD timeline
     * syncobj. DRM_IOCTL_ANE_H16_EXEC_TIMELINE returns -EAGAIN in that window.
     * Wait only for the timeline point to become available (not GPU completion),
     * then retry submission to the ANE.
     */
    for (unsigned attempt = 0U; attempt < 2U && err == -EAGAIN && wait_syncobj != 0U; ++attempt) {
        int werr = ane_h16_wait_syncobj_available(prog, wait_syncobj, wait_point, avail_timeout_ms);
        if (werr != 0) {
            err = werr;
            break;
        }
        err = ioctl_retry(prog->fd, DRM_IOCTL_ANE_H16_EXEC_TIMELINE, &exec);
    }
    if (err != 0) {
        if (err == -EIO || err == -ENODEV || err == -ECANCELED ||
            err == -ETIMEDOUT || prog_check_wedged(prog)) {
            ane_tracker_force_quarantine(&prog->tracker);
        }
    }
    return err;
}

int ane_h16_timeline_wait_and_check(
    AneH16Program *prog,
    uint32_t syncobj,
    uint64_t point,
    int timeout_ms)
{
    if (!prog || syncobj == 0U || point == 0ULL) {
        return 0;
    }
    if (ane_tracker_is_quarantined(&prog->tracker)) {
        return -ECANCELED;
    }

    if (prog->hooks && prog->hooks->timeline_wait_and_check) {
        int herr = prog->hooks->timeline_wait_and_check(prog->hooks->user, syncobj, point, timeout_ms);
        if (herr != 0 || prog_check_wedged(prog)) {
            ane_tracker_force_quarantine(&prog->tracker);
            return (herr != 0) ? herr : -EIO;
        }
        return 0;
    }

    if (prog->fd < 0) {
        return -EINVAL;
    }

    struct timespec ts;
    memset(&ts, 0, sizeof(ts));
    clock_gettime(CLOCK_MONOTONIC, &ts);
    int64_t now_ns = (int64_t)ts.tv_sec * 1000000000LL + (int64_t)ts.tv_nsec;
    int64_t abs_timeout = now_ns + (int64_t)timeout_ms * 1000000LL;

    uint32_t handle_val = syncobj;
    uint64_t point_val = point;
    struct aurora_drm_syncobj_timeline_wait w;
    memset(&w, 0, sizeof(w));
    w.handles = (uint64_t)(uintptr_t)&handle_val;
    w.points = (uint64_t)(uintptr_t)&point_val;
    w.timeout_nsec = abs_timeout;
    w.count_handles = 1U;
    w.flags = AURORA_DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL |
              AURORA_DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT;

    int err = ioctl_retry(prog->fd, AURORA_DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, &w);
    if (err != 0) {
        /* Inspect underlying dma_fence error status via SYNC_FILE export on error/timeout only */
        struct aurora_drm_syncobj_handle exp;
        memset(&exp, 0, sizeof(exp));
        exp.handle = syncobj;
        exp.flags = AURORA_DRM_SYNCOBJ_HANDLE_TO_FD_EXPORT_SYNC_FILE |
                    AURORA_DRM_SYNCOBJ_HANDLE_TO_FD_TIMELINE;
        exp.point = point;
        exp.fd = -1;
        if (ioctl_retry(prog->fd, AURORA_DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD, &exp) == 0 && exp.fd >= 0) {
            int ferr = ane_sync_file_wait_and_check(exp.fd, 0);
            close(exp.fd);
            if (ferr != 0 && ferr != -EAGAIN && ferr != -ETIMEDOUT) {
                err = ferr;
            }
        }
        (void)prog_check_wedged(prog);
        ane_tracker_force_quarantine(&prog->tracker);
        return (err == -ETIME) ? -ETIMEDOUT : err;
    }
    return 0;
}

void ane_h16_unload(AneH16Program *prog) {
    if (!prog) {
        return;
    }
    (void)ane_tracker_drain_all(&prog->tracker);
    if (prog->fd >= 0) {
        close(prog->fd);
        prog->fd = -1;
    }
    prog->bank_count = 0;
    prog->surface_count = 0;
    prog->in_surface_index = -1;
    prog->out_surface_index = -1;
    prog->in_surface_size = 0;
    prog->out_surface_size = 0;
    prog->loaded_hwx_path[0] = '\0';
}
