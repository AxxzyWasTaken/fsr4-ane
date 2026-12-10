# fsr4-ane — FSR 4 U-Net for VANE (Apple Silicon ANE) + Borealis Hybrid Stack

Open-source Apple Neural Engine (H16/H17 via [VANE](https://github.com/aurora-silicon/vane)) and Borealis GPU (`VK_KHR_cooperative_matrix` 8×8 FP16) offload stack for the FSR 4.1.x 3-scale FasterNet U-Net on Apple Silicon Linux.

> **Zero proprietary binaries or weights:** This repository contains **no** AMD DLLs, shaders, `.fsr4w` weight packs, or compiled `.hwx` files. Use `--synthetic` to generate deterministic random-weight models with the exact FSR 4.1.x topology for VANE compiler development and ANE benchmarking, or supply your own local `amdxcffx64.dll` for local runtime extraction.

## Quick Start: FSR 4 as a VANE Compiler / ANE Target (No DLL Needed)

The FSR 4.1.x full model is a **39-convolution, 3-scale FasterNet U-Net** (124,872 params) that heavily stresses VANE's L2 SRAM cascade planner, strip tiling, skip-connection lifetimes, `PartialConv` (Scale 2 `cp=16/32`, Scale 3 grouped `cp=32/64, groups=2`), and `ConvTranspose2x2` upsampling.

Our matching VANE compiler branch (with FP8 E4M3FN frontend, zero-copy `PartialConv`, native `ConvTranspose2x2` phase-conv, `3×3 s=2 -> 2×2` valid conv lowering, and MAC-aware 2D interval-knapsack L2 strip cascade DP) is published at:
- **[`AxxzyWasTaken/vane` (`feat/fsr4-w-tile`)](https://github.com/AxxzyWasTaken/vane/tree/feat/fsr4-w-tile)**

Generate synthetic-weight `graph.json`, `model.onnx`, and `weights.safetensors`, and compile them with VANE:

```bash
# Default suite: wsplit-tile, hybrid-1080p, pure-720p, pure-1080p
VANE_BIN=/path/to/vane ./tools/bench_fsr4_vane.sh

# Enable W-strip tiling (requires feat/fsr4-w-tile or equivalent)
VANE_BIN=/path/to/vane ./tools/bench_fsr4_vane.sh --allow-w-strip wsplit-tile pure-1080p

# Test VANE's ONNX frontend instead of compile-graph
VANE_BIN=/path/to/vane ./tools/bench_fsr4_vane.sh --frontend onnx wsplit-tile

# Generate graph.json + model.onnx + weights.safetensors only (no VANE needed)
./tools/bench_fsr4_vane.sh --generate-only wsplit-tile pure-1080p
```

Or invoke `fsr4_extract.py` directly for any custom resolution (divisible by 8):

```bash
python3 tools/fsr4_extract.py extract \
  --synthetic \
  --mode post_stem \
  --out-w 1792 --out-h 584 \
  --target h16 \
  --out-dir build/fsr4_896x292
```

### Benchmark Profiles Included in `tools/bench_fsr4_vane.sh`

| Profile | Mode | Output Res | ANE Tensor | Nodes | Why it's a hard VANE target |
| --- | --- | --- | --- | ---: | --- |
| `wsplit-tile` | `post_stem` | `1792×584` | `16×292×896` | 61 | Live W-split 4-bank ANE tile; heavy L2 pressure across 3 scales + skip adds |
| `wsplit-small` | `post_stem` | `1792×424` | `16×212×896` | 61 | Smaller W-split tile (`896×212`) |
| `hybrid-1080p` | `hybrid` | `1920×248` | Scale 2+3 strip | 46 | 1080p 20% bottom strip (`HYBRID_TILE` mode) |
| `hybrid-1440p` | `hybrid` | `2560×320` | Scale 2+3 strip | 46 | 1440p 20% bottom strip (`HYBRID_TILE` mode) |
| `pure-720p` | `pure_ane` | `1280×720` | Full 3-scale | 67 | Full 39-conv U-Net including stem & head (29 MB unstripped scratch) |
| `pure-1080p` | `pure_ane` | `1920×1080` | Full 3-scale | 67 | Full 39-conv U-Net at 1080p (66 MB unstripped scratch — extreme DRAM/L2 cascade stress) |
| `pure-1728` | `pure_ane` | `1728×1120` | Full 3-scale | 67 | Half-res 16" MacBook Pro native full U-Net |

## Repository Layout

- **`tools/fsr4_extract.py`** — Runtime-only FSR 4 weight extractor + `--synthetic` topology generator emitting VANE `graph.json` + `.bin`, `model.onnx`, `weights.safetensors`, and `cache_key.json`.
- **`tools/bench_fsr4_vane.sh`** — One-command synthetic VANE graph/ONNX generator and compiler benchmark wrapper.
- **`tools/fsr4_pack_weights.py`** — Packs an extracted `graph/` directory into the compact `.fsr4w` (`FSR4W001`) local cache format.
- **`tools/install-fsr4-ane.sh`** — Local layer installer and `.fsr4w`/`.hwx` cache builder (takes your local `--dll /path/to/amdxcffx64.dll`).
- **`fsr4-ane-hybrid/`** — Borealis GPU FP16 U-Net (`VK_KHR_cooperative_matrix` 8×8 `f16matmad8x8` Wave-4 W=8 TG-cached fused blocks with zero-binding `PhysicalStorageBuffer64` BDA fast paths and scalar-2×2 fallback), odd-dimension-capable tile planner, policy engine, and `fsr4-hybrid-bench`.
- **`fsr4-ane-layer/`** — ARM64 Vulkan implicit layer (`VK_LAYER_AURORA_fsr4_ane`) with transparent mid-command-buffer splitting, native FP16 `cmat-8x8` Postpass v2 BDA bypass (`vk_postpass_spirv`: 32 B/S1-px packed activations, 5,760 B TG occupancy, sunk unpacks), 6-bank (auto-fallback to 4-bank) dual horizontal-half (W-split) H16/H17 ANE dispatch (`/dev/accel/accel0`), odd-dimension (`1728×1117`) & `>=1280×720` `HYBRID_TILE` ANE unlock, and `fsr4-layer-e2e` live verifier.
- **`optiscaler-patch/`** — Source-only OptiScaler integration patch and DX12 sentinel bridge (`ID3D12DXVKInteropDevice1`).

## Building the Vulkan Layer & Hybrid Library

Requires `glslc`, `aarch64-linux-gnu-gcc` (or native `gcc` on ARM64), and `python3`:

```bash
# Build Borealis hybrid library + Vulkan implicit layer + host unit tests
make all

# Run host unit tests only
make test
```

## License

MIT — see [LICENSE](LICENSE).
