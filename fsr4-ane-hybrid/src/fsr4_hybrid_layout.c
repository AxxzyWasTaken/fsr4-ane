/* SPDX-License-Identifier: MIT */
#include "fsr4_hybrid_layout.h"

#include <limits.h>
#include <string.h>

#define FSR4_MAX_DIM_GUARD 16384u
#define FSR4_MAX_CH_GUARD  1024u

bool fsr4_surface_layout_compute(
    uint32_t channels,
    uint32_t height,
    uint32_t width,
    fsr4_surface_layout_t *out)
{
    if (!out || channels == 0u || height == 0u || width == 0u) {
        return false;
    }
    if (channels > FSR4_MAX_CH_GUARD ||
        height > FSR4_MAX_DIM_GUARD ||
        width > FSR4_MAX_DIM_GUARD) {
        return false;
    }

    uint32_t row_f16 = fsr4_ane_row_stride_f16(width);
    if (row_f16 < width || row_f16 > (UINT32_MAX / FSR4_ANE_ELEM_BYTES)) {
        return false;
    }
    uint32_t row_bytes = row_f16 * FSR4_ANE_ELEM_BYTES;

    uint64_t plane_f16 = (uint64_t)height * (uint64_t)row_f16;
    uint64_t plane_bytes = (uint64_t)height * (uint64_t)row_bytes;
    uint64_t total_f16 = (uint64_t)channels * plane_f16;
    uint64_t total_bytes = (uint64_t)channels * plane_bytes;
    uint64_t dmabuf_bytes = fsr4_align_up_u64(total_bytes, FSR4_ANE_DMABUF_ALIGN);

    memset(out, 0, sizeof(*out));
    out->channels = channels;
    out->height = height;
    out->width = width;
    out->row_stride_f16 = row_f16;
    out->row_stride_bytes = row_bytes;
    out->plane_stride_f16 = plane_f16;
    out->plane_stride_bytes = plane_bytes;
    out->total_f16 = total_f16;
    out->total_bytes = total_bytes;
    out->dmabuf_bytes = dmabuf_bytes;
    return true;
}

uint64_t fsr4_surface_elem_offset_f16(
    const fsr4_surface_layout_t *layout,
    uint32_t c,
    uint32_t y,
    uint32_t x)
{
    if (!layout) {
        return 0u;
    }
    return ((uint64_t)c * layout->plane_stride_f16) +
           ((uint64_t)y * (uint64_t)layout->row_stride_f16) +
           (uint64_t)x;
}

uint64_t fsr4_gpu_packed_skip_bytes(uint32_t channels, uint32_t height, uint32_t width)
{
    if (channels == 0u || height == 0u || width == 0u) {
        return 0u;
    }
    uint32_t padded_c = fsr4_align_up_u32(channels, 4u);
    return (uint64_t)height * (uint64_t)width * (uint64_t)padded_c * (uint64_t)FSR4_ANE_ELEM_BYTES;
}
