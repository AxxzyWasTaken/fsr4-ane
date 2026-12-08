# `VK_LAYER_AURORA_fsr4_ane` Sentinel Dispatch Protocol (v1)

This document defines the bit-exact Vulkan interface between a caller (OptiScaler
via `vkd3d-proton` / `winevulkan` or a native Linux Vulkan harness) and the
native aarch64 implicit Vulkan layer `VK_LAYER_AURORA_fsr4_ane`.

All constants and structs are defined in [`include/fsr4_ane_protocol.h`](include/fsr4_ane_protocol.h).

---

## 1. Activation & Fallback

- **Implicit layer name:** `VK_LAYER_AURORA_fsr4_ane`
- **Enable environment variable:** `ENABLE_AURORA_FSR4_ANE=1`
- **Disable override:** `DISABLE_AURORA_FSR4_ANE=1`
- **Optional environment variables:**
  - `AURORA_FSR4_ANE_CACHE_DIR`: override `.hwx` cache directory (default: `$XDG_CACHE_HOME/aurora-fsr4-ane` or `$HOME/.cache/aurora-fsr4-ane`).
  - `AURORA_FSR4_ANE_HWX`: explicit path to a single `.hwx` file (useful for standalone testing; bypasses cache filename lookup).
  - `AURORA_FSR4_ANE_DEV`: explicit `/dev/accel/accel*` device node (default: auto-probe `/dev/accel/accel0..7` for driver `"ane"`, ABI v3 minor >= 2).
  - `AURORA_FSR4_ANE_TIMEOUT_MS`: ANE `sync_file` drain timeout in milliseconds (default: `5000`, clamped `[100, 30000]`).
  - `AURORA_FSR4_ANE_DEBUG=1`: emit diagnostic messages to `stderr`.

**Automatic Device Extensions:** During `vkCreateDevice`, the layer inspects
`vkEnumerateDeviceExtensionProperties` and enables any supported extensions from:
- `VK_KHR_external_memory_fd`
- `VK_EXT_external_memory_dma_buf`
- `VK_KHR_external_semaphore_fd`
- `VK_EXT_queue_family_foreign`

If any required extension, `/dev/accel/accel*` ABI v3 minor >= 2, or a matching
`.hwx` program is missing—or if an ANE execution times out and triggers session
quarantine—the layer falls back cleanly to **passthrough** and forwards the
caller's original `vkCmdDispatch` unmodified.

---

## 2. Sentinel Header (64 Bytes, Little-Endian)

The caller populates `Fsr4AneSentinelHeader` (`sizeof == 64`), calls
`fsr4_ane_header_finalize(&hdr)` (which sets `magic`, `magic_ex`, `version`,
`reserved = 0`, and computes the 32-bit FNV-1a `checksum` over bytes `0..59`),
and pushes it via `vkCmdPushConstants(..., offset = 0, size >= 64, &hdr)` on the
compute pipeline before issuing `vkCmdDispatch(cmd, 1, 1, 1)`.

| Byte Offset | Size | Field | Description |
|---:|---:|---|---|
| `0x00` | 4 | `magic` | `0x46535234` (`"FSR4"`) |
| `0x04` | 4 | `magic_ex` | `0x414E4531` (`"ANE1"`) |
| `0x08` | 2 | `version` | `1` (`FSR4_ANE_PROTOCOL_VERSION`) |
| `0x0A` | 2 | `mode` | `0=AUTO`, `1=PURE_ANE`, `2=HYBRID_SCALE1`, `3=HYBRID_TILE` |
| `0x0C` | 4 | `flags` | Bitmask (`FSR4_ANE_FLAG_*`) |
| `0x10` | 4 | `width` | Full output width `W` (`PURE_ANE`/`AUTO`/`TILE`) or planar grid `Wg` (`HYBRID_SCALE1`) |
| `0x14` | 4 | `height` | Full output height `H` (`PURE_ANE`/`AUTO`/`TILE`) or planar grid `Hg` (`HYBRID_SCALE1`) |
| `0x18` | 2 | `in_channels` | Logical input channels (`7` for 2x2 S2D -> `28` ANE ch; `Cin` for planar) |
| `0x1A` | 2 | `out_channels` | Logical output channels (`8` for 2x2 D2S -> `32` ANE ch; `Cout` for planar) |
| `0x1C` | 2 | `tile_x` | Even pixel X origin (`HYBRID_TILE` only, else `0`) |
| `0x1E` | 2 | `tile_y` | Even pixel Y origin (`HYBRID_TILE` only, else `0`) |
| `0x20` | 2 | `tile_w` | Even tile width (`HYBRID_TILE` only, else `0`) |
| `0x22` | 2 | `tile_h` | Even tile height (`HYBRID_TILE` only, else `0`) |
| `0x24` | 4 | `model_hash_lo` | Low 32 bits of 64-bit model/DLL cache key (`0` = default) |
| `0x28` | 4 | `model_hash_hi` | High 32 bits of 64-bit model/DLL cache key (`0` = default) |
| `0x2C` | 1 | `in_set` | Descriptor set index holding input resource(s) |
| `0x2D` | 1 | `in_binding_base` | First binding index for input resource(s) |
| `0x2E` | 1 | `out_set` | Descriptor set index holding output resource(s) |
| `0x2F` | 1 | `out_binding_base` | First binding index for output resource(s) |
| `0x30` | 4 | `frame_index` | Monotonic caller frame counter |
| `0x34` | 4 | `reserved0` | Must be `0` |
| `0x38` | 4 | `reserved1` | Must be `0` |
| `0x3C` | 4 | `checksum` | FNV-1a 32-bit over bytes `[0x00..0x3B]` |

---

## 3. Descriptor Bindings & Surface Geometry

The layer tracks `vkUpdateDescriptorSets`, `vkCmdBindDescriptorSets`, and
`vkCmdPushDescriptorSet` / `vkCmdPushDescriptorSetKHR` to resolve the bound
`VkImageView` / `VkBuffer` handles without modifying caller descriptors.

### Mode A: `AUTO` / `PURE_ANE` / `HYBRID_TILE` (2x2 S2D / D2S)
- **Inputs** (`in_set`, starting at `in_binding_base`):
  - `in_binding_base + 0`: `VK_DESCRIPTOR_TYPE_STORAGE_IMAGE` (or `SAMPLED_IMAGE`), `RGBA16F` carrying logical channels `0..3`.
  - `in_binding_base + 1`: `VK_DESCRIPTOR_TYPE_STORAGE_IMAGE` (or `SAMPLED_IMAGE`), `RGBA16F` carrying logical channels `4..6` (or `4..7` if `in_channels == 8`). Required when `in_channels > 4`.
- **Outputs** (`out_set`, starting at `out_binding_base`):
  - `out_binding_base + 0`: `VK_DESCRIPTOR_TYPE_STORAGE_IMAGE`, `RGBA16F` receiving logical channels `0..3`.
  - `out_binding_base + 1`: `VK_DESCRIPTOR_TYPE_STORAGE_IMAGE`, `RGBA16F` receiving logical channels `4..7`. Required when `out_channels > 4`.
- **ANE Surface Layout (H15/H16/H17):**
  - `grid_w = active_w / 2`, `grid_h = active_h / 2`
  - `row_stride_bytes = alignUp(2 * grid_w, 64)`
  - `plane_stride_bytes = grid_h * row_stride_bytes`
  - Input surface: `[1, 4 * in_channels, grid_h, grid_w]` planar FP16 (for 7-ch input: `[1, 28, H/2, W/2]`).
  - Output surface: `[1, 4 * out_channels, grid_h, grid_w]` planar FP16 (for 8-ch output: `[1, 32, H/2, W/2]`).
  - Subpixel channel mapping:
    - Default (CRD, `FSR4_ANE_FLAG_LAYOUT_DCR == 0`): `ane_c = c * 4 + dy * 2 + dx`
    - Optional (DCR, `FSR4_ANE_FLAG_LAYOUT_DCR != 0`): `ane_c = (dy * 2 + dx) * C + c`

### Mode B: `HYBRID_SCALE1` (Scale-2+3 Planar Buffer Offload)
- Both `FSR4_ANE_FLAG_INPUT_IS_BUFFER` and `FSR4_ANE_FLAG_OUTPUT_IS_BUFFER` must be set.
- **Input** (`in_set`, `in_binding_base`): `VK_DESCRIPTOR_TYPE_STORAGE_BUFFER` holding tightly-packed `[1, in_channels, height, width]` (FP16 by default, or FP32 if `FSR4_ANE_FLAG_BUFFER_FP32` is set).
- **Output** (`out_set`, `out_binding_base`): `VK_DESCRIPTOR_TYPE_STORAGE_BUFFER` receiving tightly-packed `[1, out_channels, height, width]`.
- **ANE Surface Layout:** `[1, C, height, width]` planar FP16 with `row_stride_bytes = alignUp(2 * width, 64)`.

---

## 4. Command Buffer & Queue Submission Splitting

The layer never re-records arbitrary game draw or compute commands. Two clean
submission patterns are supported on both `vkQueueSubmit` and `vkQueueSubmit2`:

1. **Dedicated ML Command Buffer (`FSR4_ANE_FLAG_DEDICATED_CMDBUF`, recommended for OptiScaler):**
   - Caller records a command buffer containing only descriptor binds, sentinel push constants, and `vkCmdDispatch(cmd, 1, 1, 1)`.
   - At `vkQueueSubmit` / `vkQueueSubmit2`, the layer replaces that command buffer in the batch with:
     1. Preceding command buffers + internal `cmd_pack` (acquires `in_dmabuf` from `VK_QUEUE_FAMILY_FOREIGN_EXT` if needed, runs pack shader, releases `in_dmabuf` to `VK_QUEUE_FAMILY_FOREIGN_EXT`, signals `sem_gpu_to_ane` via `SYNC_FD`).
     2. `vkGetSemaphoreFdKHR(SYNC_FD)` -> `DRM_IOCTL_ANE_H16_EXEC_SYNC(in_fd, OUT_FENCE)` -> `vkImportSemaphoreFdKHR(sem_ane_to_gpu, out_fd, TEMPORARY, SYNC_FD)`.
     3. Internal `cmd_unpack` (waits on `sem_ane_to_gpu`, acquires `out_dmabuf` from `VK_QUEUE_FAMILY_FOREIGN_EXT`, runs unpack shader, releases `out_dmabuf` to `VK_QUEUE_FAMILY_FOREIGN_EXT`, emits compute->shader barrier) + any trailing command buffers, preserving original signal semaphores and `VkFence`.
2. **Tail-of-PrePass Command Buffer (non-dedicated):**
   - If the command buffer already contains game commands prior to the sentinel, the layer records the `pack` shader + `VK_QUEUE_FAMILY_FOREIGN_EXT` release inline at the sentinel point (replacing the dummy dispatch).
   - At `vkQueueSubmit` / `vkQueueSubmit2`, the pre-pass command buffer signals `sem_gpu_to_ane`, triggers `DRM_IOCTL_ANE_H16_EXEC_SYNC`, and immediately chains the internal `cmd_unpack` command buffer waiting on `sem_ane_to_gpu` before signaling the caller's semaphores and `VkFence`.

---

## 5. `.hwx` Cache Lookup Order

For a requested `(model_hash, soc, mode, grid_w, grid_h, ane_in_c, ane_out_c)`:

1. If `AURORA_FSR4_ANE_HWX` is set, load that exact file.
2. Otherwise search `<cache_dir>` in order:
   - `fsr4_<hash16>_<soc>_<mode>_<grid_w>x<grid_h>_c<in>to<out>.hwx`
   - `fsr4_<hash16>_<soc>_<grid_w>x<grid_h>.hwx`
   - `fsr4_default_<soc>_<mode>_<grid_w>x<grid_h>.hwx`
   - `fsr4_default_<soc>_<grid_w>x<grid_h>.hwx`

where `<soc>` is `h15`, `h16`, or `h17` from `DRM_IOCTL_ANE_GET_CAPS` and
`<hash16>` is `((uint64_t)model_hash_hi << 32) | model_hash_lo` formatted as
16 lowercase hex digits. Resolution or mode changes cleanly drain pending ANE
fences, tear down imported Vulkan buffers, unload the old ANE program, and load
the new `.hwx` with zero leaks.

---

## 6. Quarantine & Fault Safety

Every `DRM_IOCTL_ANE_H16_EXEC_SYNC` call returns an `out_fence_fd` (`sync_file`).
The layer duplicates `out_fence_fd` (`F_DUPFD_CLOEXEC`) into a bounded in-flight
fence ring before transferring the primary fd to Vulkan (`vkImportSemaphoreFdKHR`).

Before reusing ANE surfaces or tearing down a program, the layer drains the
tracked fence with `poll(timeout_ms)` + `SYNC_IOC_FILE_INFO`. If a fence times
out without signaling (`!sync_file_is_signaled()`), ANE DMA may still be live on
those surfaces:
- The program enters **QUARANTINED** state permanently for the session.
- Its `dma-buf` Vulkan buffers are never written again by Borealis.
- All subsequent sentinel dispatches fall back to passthrough without hanging
  or corrupting GPU memory.
