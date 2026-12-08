#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
#
# install-fsr4-ane.sh
#
# 1-command installer for Aurora FSR 4 ANE + Borealis Hybrid Offload:
#   1. Installs libVkLayer_aurora_fsr4_ane.so + VkLayer_aurora_fsr4_ane.json into
#      ~/.local/share/vulkan/implicit_layer.d/ with an absolute library_path.
#   2. When --dll <path/to/amdxcffx64.dll> is provided, extracts weights locally
#      with tools/fsr4_extract.py, packs .fsr4w with tools/fsr4_pack_weights.py,
#      and compiles pure, tile (1080p 1920x248, 1440p 2560x320, 4k 3840x464), and
#      scale1 (1080p, 1440p) .hwx caches into ~/.cache/aurora-fsr4-ane/ using vane.

set -euo pipefail

BUNDLE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

XDG_DATA_DIR="${XDG_DATA_HOME:-${HOME}/.local/share}"
XDG_CACHE_DIR="${XDG_CACHE_HOME:-${HOME}/.cache}"

IMPLICIT_LAYER_DIR="${XDG_DATA_DIR}/vulkan/implicit_layer.d"
LIB_INSTALL_DIR="${HOME}/.local/lib/aurora-fsr4-ane"
CACHE_DIR="${AURORA_FSR4_ANE_CACHE_DIR:-${XDG_CACHE_DIR}/aurora-fsr4-ane}"

LAYER_SO_SRC="${BUNDLE_DIR}/layer/libVkLayer_aurora_fsr4_ane.so"
LAYER_JSON_SRC="${BUNDLE_DIR}/layer/VkLayer_aurora_fsr4_ane.json"
EXTRACTOR_BIN="${BUNDLE_DIR}/tools/fsr4_extract.py"
PACKER_BIN="${BUNDLE_DIR}/tools/fsr4_pack_weights.py"
VANE_BIN="${VANE_BIN:-}"

DLL_PATH=""
TARGET="h16"
PRESET="1"
MODEL="auto"
INSTALL_LAYER=1
BUILD_CACHE=0
USE_SYMLINKS=1
UNINSTALL=0
DRY_RUN=0

usage() {
    cat <<'EOF'
Usage: ./install-fsr4-ane.sh [options]

Installs VK_LAYER_AURORA_fsr4_ane into ~/.local/share/vulkan/implicit_layer.d/
and optionally extracts .fsr4w weights + compiles pure, tile, and scale1 .hwx
caches into ~/.cache/aurora-fsr4-ane/ from a user-supplied local FSR 4 DLL.

Options:
  --dll <path>          Local amdxcffx64.dll (or FSR 4 DLL) to extract & compile
  --cache-dir <dir>     Cache directory (default: ~/.cache/aurora-fsr4-ane)
  --target <h16|h17>    ANE target chip family (default: h16)
  --preset <0..5>       FSR 4 quality preset (default: 1)
  --model <variant>     auto|fp8|int8|int8_rdna2|int8_lite (default: auto)
  --vane <path>         Explicit path to local vane compiler binary
  --lib-dir <dir>       Install dir for .so (default: ~/.local/lib/aurora-fsr4-ane)
  --implicit-dir <dir>  Vulkan implicit_layer.d dir
  --install-layer-only  Install only the Vulkan implicit layer
  --cache-only          Only extract .fsr4w and compile .hwx caches
  --no-symlinks         Copy default cache aliases instead of symlinking
  --uninstall           Remove installed Vulkan implicit layer .json and .so
  --dry-run             Print planned actions without writing files
  -h, --help            Show this help and exit

Compiled cache set (when --dll is given):
  - Weights : fsr4_<hash16>.fsr4w + fsr4_default.fsr4w
  - pure    : 1080p (1920x1080 -> 960x540), 1440p (2560x1440 -> 1280x720)
  - tile    : 1080p (1920x248 -> 960x124), 1440p (2560x320 -> 1280x160),
              4k    (3840x464 -> 1920x232)
  - post_stem_tile (real-game ScratchBuffer 20% ANE strip, 16->16):
              1080p (1920x248 -> 960x124), 1440p (2560x320 -> 1280x160),
              4k    (3840x464 -> 1920x232)
  - scale1  : 1080p (1920x1080 -> 480x270), 1440p (2560x1440 -> 640x360)
EOF
}

log() {
    printf '[install-fsr4-ane] %s\n' "$*"
}

die() {
    printf '[install-fsr4-ane] ERROR: %s\n' "$*" >&2
    exit 1
}

run_cmd() {
    if [[ "${DRY_RUN}" -eq 1 ]]; then
        printf '[dry-run] '
        printf '%q ' "$@"
        printf '\n'
    else
        "$@"
    fi
}

install_alias() {
    local target_name="$1"
    local alias_name="$2"
    local src_full="${CACHE_DIR}/${target_name}"
    local dst_full="${CACHE_DIR}/${alias_name}"
    if [[ "${USE_SYMLINKS}" -eq 1 ]]; then
        ln -sfn "${target_name}" "${dst_full}"
    else
        install -m 0644 "${src_full}" "${dst_full}"
    fi
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dll)
            [[ $# -ge 2 ]] || die "--dll requires a path"
            DLL_PATH="$2"; BUILD_CACHE=1; shift 2 ;;
        --cache-dir)
            [[ $# -ge 2 ]] || die "--cache-dir requires a path"
            CACHE_DIR="$2"; shift 2 ;;
        --target)
            [[ $# -ge 2 ]] || die "--target requires h16 or h17"
            TARGET="$2"; shift 2 ;;
        --preset)
            [[ $# -ge 2 ]] || die "--preset requires 0..5"
            PRESET="$2"; shift 2 ;;
        --model)
            [[ $# -ge 2 ]] || die "--model requires a variant"
            MODEL="$2"; shift 2 ;;
        --vane)
            [[ $# -ge 2 ]] || die "--vane requires a path"
            VANE_BIN="$2"; shift 2 ;;
        --lib-dir)
            [[ $# -ge 2 ]] || die "--lib-dir requires a path"
            LIB_INSTALL_DIR="$2"; shift 2 ;;
        --implicit-dir)
            [[ $# -ge 2 ]] || die "--implicit-dir requires a path"
            IMPLICIT_LAYER_DIR="$2"; shift 2 ;;
        --install-layer-only)
            INSTALL_LAYER=1; BUILD_CACHE=0; shift ;;
        --cache-only)
            INSTALL_LAYER=0; BUILD_CACHE=1; shift ;;
        --no-symlinks)
            USE_SYMLINKS=0; shift ;;
        --uninstall)
            UNINSTALL=1; shift ;;
        --dry-run)
            DRY_RUN=1; shift ;;
        -h|--help)
            usage; exit 0 ;;
        *)
            die "Unknown option: $1 (use --help)" ;;
    esac
done

case "${TARGET}" in
    h16|h17) ;;
    *) die "Unsupported --target '${TARGET}' (expected h16 or h17)" ;;
esac

if [[ "${UNINSTALL}" -eq 1 ]]; then
    run_cmd rm -f "${IMPLICIT_LAYER_DIR}/VkLayer_aurora_fsr4_ane.json"
    run_cmd rm -f "${LIB_INSTALL_DIR}/libVkLayer_aurora_fsr4_ane.so"
    log "Removed VK_LAYER_AURORA_fsr4_ane from ${IMPLICIT_LAYER_DIR} and ${LIB_INSTALL_DIR}"
    exit 0
fi

# ---------------------------------------------------------------------------
# 1. Install Vulkan implicit layer (.so + absolute-path .json manifest)
# ---------------------------------------------------------------------------
if [[ "${INSTALL_LAYER}" -eq 1 ]]; then
    [[ -f "${LAYER_SO_SRC}" ]] || die "Missing layer binary: ${LAYER_SO_SRC}"
    [[ -f "${LAYER_JSON_SRC}" ]] || die "Missing layer manifest: ${LAYER_JSON_SRC}"

    run_cmd mkdir -p "${LIB_INSTALL_DIR}" "${IMPLICIT_LAYER_DIR}"
    ABS_LIB_DIR="$(cd "${LIB_INSTALL_DIR}" 2>/dev/null && pwd || printf '%s' "${LIB_INSTALL_DIR}")"
    INSTALLED_SO="${ABS_LIB_DIR}/libVkLayer_aurora_fsr4_ane.so"
    INSTALLED_JSON="${IMPLICIT_LAYER_DIR}/VkLayer_aurora_fsr4_ane.json"

    run_cmd install -m 0755 "${LAYER_SO_SRC}" "${INSTALLED_SO}"

    if [[ "${DRY_RUN}" -eq 1 ]]; then
        log "[dry-run] Write ${INSTALLED_JSON} with library_path=${INSTALLED_SO}"
    else
        python3 - "${LAYER_JSON_SRC}" "${INSTALLED_JSON}" "${INSTALLED_SO}" <<'PY'
import json, pathlib, sys
src, dst, so_path = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3]
data = json.loads(src.read_text(encoding="utf-8"))
data["layer"]["library_path"] = so_path
dst.write_text(json.dumps(data, indent=4) + "\n", encoding="utf-8")
PY
        chmod 0644 "${INSTALLED_JSON}"
    fi

    log "Installed Vulkan implicit layer:"
    log "  library:  ${INSTALLED_SO}"
    log "  manifest: ${INSTALLED_JSON}"
    log "  enable:   ENABLE_AURORA_FSR4_ANE=1"
fi

# ---------------------------------------------------------------------------
# 2. Extract .fsr4w weights and compile pure, tile, and scale1 .hwx caches
# ---------------------------------------------------------------------------
if [[ "${BUILD_CACHE}" -eq 1 ]]; then
    [[ -n "${DLL_PATH}" ]] || die "--cache-only requires --dll <path>"
    [[ -f "${DLL_PATH}" ]] || die "Local FSR 4 DLL not found: ${DLL_PATH}"
    [[ -f "${EXTRACTOR_BIN}" ]] || die "Missing extractor: ${EXTRACTOR_BIN}"
    [[ -f "${PACKER_BIN}" ]] || die "Missing weight packer: ${PACKER_BIN}"

    if [[ -z "${VANE_BIN}" ]]; then
        if command -v vane >/dev/null 2>&1; then
            VANE_BIN="$(command -v vane)"
        else
            for cand in \
                "${HOME}/.local/bin/vane" \
                "/usr/local/bin/vane" \
                "${BUNDLE_DIR}/../vane-fsr4/.lake/build/bin/vane" \
                "${HOME}/aurora/wt/vane-fsr4/.lake/build/bin/vane" \
                "${HOME}/aurora/vane/.lake/build/bin/vane"
            do
                if [[ -x "${cand}" ]]; then
                    VANE_BIN="${cand}"
                    break
                fi
            done
        fi
    fi
    [[ -n "${VANE_BIN}" && -x "${VANE_BIN}" ]] || \
        die "Could not locate executable 'vane' compiler (pass --vane <path> or add vane to PATH)"

    run_cmd mkdir -p "${CACHE_DIR}"

    SCRATCH_DIR=""
    cleanup() {
        if [[ -n "${SCRATCH_DIR}" && -d "${SCRATCH_DIR}" ]]; then
            rm -rf "${SCRATCH_DIR}"
        fi
    }
    trap cleanup EXIT

    if [[ "${DRY_RUN}" -eq 0 ]]; then
        SCRATCH_DIR="$(mktemp -d "${CACHE_DIR}/.tmp-build-XXXXXX")"
    else
        SCRATCH_DIR="${CACHE_DIR}/.tmp-build-dryrun"
    fi

    WEIGHTS_PACKED=0

    # Helper: extract graph, optionally pack .fsr4w once, compile HWX with vane, install aliases
    compile_entry() {
        local kind="$1"       # pure | tile | scale1
        local res_tag="$2"    # 1080p | 1440p | 4k
        local ext_mode="$3"   # pure_ane | hybrid
        local out_w="$4"
        local out_h="$5"

        local work_ext="${SCRATCH_DIR}/extract_${kind}_${res_tag}_${out_w}x${out_h}"
        local work_hwx="${SCRATCH_DIR}/hwx_${kind}_${res_tag}_${out_w}x${out_h}"

        log "Extracting ${kind} ${res_tag} (${out_w}x${out_h}, mode=${ext_mode})..."
        run_cmd python3 "${EXTRACTOR_BIN}" extract \
            --input "${DLL_PATH}" \
            --out-dir "${work_ext}" \
            --out-w "${out_w}" \
            --out-h "${out_h}" \
            --target "${TARGET}" \
            --mode "${ext_mode}" \
            --preset "${PRESET}" \
            --model "${MODEL}"

        # Pack canonical 39-layer .fsr4w once from the first full pure_ane extraction
        if [[ "${WEIGHTS_PACKED}" -eq 0 && "${ext_mode}" == "pure_ane" ]]; then
            if [[ "${DRY_RUN}" -eq 1 ]]; then
                log "[dry-run] Pack ${work_ext}/graph -> ${CACHE_DIR}/fsr4_<hash16>.fsr4w (+ fsr4_default.fsr4w)"
            else
                local w_hash16
                w_hash16="$(python3 - "${work_ext}/cache_key.json" <<'PY'
import json, pathlib, sys
ck = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
print(f"{int(ck['dll_hash_lo']) & 0xFFFFFFFFFFFFFFFF:016x}")
PY
                )"
                local w_hashed="fsr4_${w_hash16}.fsr4w"
                python3 "${PACKER_BIN}" "${work_ext}" "${CACHE_DIR}/${w_hashed}"
                python3 "${PACKER_BIN}" --verify "${CACHE_DIR}/${w_hashed}"
                install_alias "${w_hashed}" "fsr4_default.fsr4w"
                log "  weights:  ${CACHE_DIR}/${w_hashed} (alias fsr4_default.fsr4w)"
            fi
            WEIGHTS_PACKED=1
        fi

        log "Compiling ${kind} ${res_tag} (${out_w}x${out_h}) -> ${TARGET} HWX via vane..."
        run_cmd "${VANE_BIN}" compile-graph \
            --spec "${work_ext}/graph/graph.json" \
            --out-dir "${work_hwx}"

        if [[ "${DRY_RUN}" -eq 1 ]]; then
            log "[dry-run] Install ${work_hwx}/program.hwx into ${CACHE_DIR} (${kind}/${res_tag})"
            return 0
        fi

        [[ -f "${work_hwx}/program.hwx" ]] || die "vane did not emit ${work_hwx}/program.hwx"

        local hash16 grid_w grid_h ane_in ane_out
        read -r hash16 grid_w grid_h ane_in ane_out < <(
            python3 - "${work_ext}/cache_key.json" "${work_ext}/graph/graph.json" <<'PY'
import json, pathlib, sys
ck = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
gr = json.loads(pathlib.Path(sys.argv[2]).read_text(encoding="utf-8"))
hash16 = f"{int(ck['dll_hash_lo']) & 0xFFFFFFFFFFFFFFFF:016x}"
inp = gr["inputs"][0]
grid_w, grid_h, ane_in = int(inp["w"]), int(inp["h"]), int(inp["c"])
out_id = gr.get("output") or gr["nodes"][-1]["id"]
ane_out = ane_in
for n in gr["nodes"]:
    if n["id"] == out_id:
        ane_out = int(n.get("cout", n.get("cin", ane_out)))
        break
print(hash16, grid_w, grid_h, ane_in, ane_out)
PY
        )

        local layer_mode
        case "${kind}" in
            pure)           layer_mode="pure" ;;
            tile)           layer_mode="hybrid_tile" ;;
            post_stem_tile) layer_mode="post_stem_tile" ;;
            scale1)         layer_mode="hybrid_s1" ;;
            *)              die "Internal error: unknown kind ${kind}" ;;
        esac

        local hashed_name="fsr4_${hash16}_${TARGET}_${layer_mode}_${grid_w}x${grid_h}_c${ane_in}to${ane_out}.hwx"
        install -m 0644 "${work_hwx}/program.hwx" "${CACHE_DIR}/${hashed_name}"
        log "  installed: ${CACHE_DIR}/${hashed_name}"

        install_alias "${hashed_name}" "fsr4_default_${TARGET}_${layer_mode}_${grid_w}x${grid_h}.hwx"
        if [[ "${kind}" == "tile" ]]; then
            install_alias "${hashed_name}" "fsr4_${hash16}_${TARGET}_tile_${res_tag}.hwx"
            install_alias "${hashed_name}" "fsr4_default_${TARGET}_tile_${grid_w}x${grid_h}.hwx"
            install_alias "${hashed_name}" "fsr4_default_${TARGET}_tile_${res_tag}.hwx"
        elif [[ "${kind}" == "post_stem_tile" ]]; then
            install_alias "${hashed_name}" "fsr4_${hash16}_${TARGET}_post_stem_tile_${res_tag}.hwx"
            install_alias "${hashed_name}" "fsr4_default_${TARGET}_post_stem_tile_${res_tag}.hwx"
        elif [[ "${kind}" == "scale1" ]]; then
            install_alias "${hashed_name}" "fsr4_${hash16}_${TARGET}_scale1_${res_tag}.hwx"
            install_alias "${hashed_name}" "fsr4_default_${TARGET}_scale1_${grid_w}x${grid_h}.hwx"
            install_alias "${hashed_name}" "fsr4_default_${TARGET}_scale1_${res_tag}.hwx"
        fi
    }

    log "Building FSR 4 ANE + Hybrid cache in ${CACHE_DIR} (target=${TARGET}, preset=${PRESET}, model=${MODEL})"

    # 1. Pure ANE full-frame programs (1080p, 1440p) + canonical .fsr4w weights
    compile_entry "pure"   "1080p" "pure_ane" 1920 1080
    compile_entry "pure"   "1440p" "pure_ane" 2560 1440

    # 2. HYBRID_TILE bottom-20% + 32px halo ANE strip programs (8px aligned, zero dummy rows)
    compile_entry "tile"   "1080p" "pure_ane" 1920 248
    compile_entry "tile"   "1440p" "pure_ane" 2560 320
    compile_entry "tile"   "4k"    "pure_ane" 3840 464

    # 2b. Real-game ScratchBuffer post-stem HYBRID_TILE bottom-20% + 32px halo ANE strips (16->16)
    compile_entry "post_stem_tile" "1080p" "post_stem" 1920 248
    compile_entry "post_stem_tile" "1440p" "post_stem" 2560 320
    compile_entry "post_stem_tile" "4k"    "post_stem" 3840 464

    # 3. HYBRID_SCALE1 Scale 2+3 ANE programs (1080p, 1440p)
    compile_entry "scale1" "1080p" "hybrid"   1920 1080
    compile_entry "scale1" "1440p" "hybrid"   2560 1440

    log "All weights (.fsr4w) and HWX caches ready in ${CACHE_DIR}."
fi
