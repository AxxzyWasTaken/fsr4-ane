#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
#
# aurora-fsr4-ane-install.sh
#
# User-facing installer and HWX cache builder for VK_LAYER_AURORA_fsr4_ane:
#   1. Installs libVkLayer_aurora_fsr4_ane.so + VkLayer_aurora_fsr4_ane.json
#      into ~/.local/share/vulkan/implicit_layer.d/ with an absolute library_path.
#   2. Optionally extracts weights from a user-supplied local FSR 4 DLL via
#      fsr4_extract.py and compiles H16/H17 .hwx programs with vane into
#      ~/.cache/aurora-fsr4-ane/ using ane_h16_runtime.c's exact naming scheme.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LAYER_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

XDG_DATA_DIR="${XDG_DATA_HOME:-${HOME}/.local/share}"
XDG_CACHE_DIR="${XDG_CACHE_HOME:-${HOME}/.cache}"

IMPLICIT_LAYER_DIR="${XDG_DATA_DIR}/vulkan/implicit_layer.d"
LIB_INSTALL_DIR="${HOME}/.local/lib/aurora-fsr4-ane"
CACHE_DIR="${AURORA_FSR4_ANE_CACHE_DIR:-${XDG_CACHE_DIR}/aurora-fsr4-ane}"

LAYER_SO_SRC="${LAYER_ROOT}/build/libVkLayer_aurora_fsr4_ane.so"
LAYER_JSON_SRC="${LAYER_ROOT}/VkLayer_aurora_fsr4_ane.json"

EXTRACTOR_BIN="${AURORA_FSR4_EXTRACTOR:-}"
VANE_BIN="${VANE_BIN:-}"

DLL_PATH=""
TARGET="h16"
MODE="pure_ane"
PRESET="1"
MODEL="auto"
STRIP_HEIGHT=""
RESOLUTIONS=()
INSTALL_LAYER=1
BUILD_CACHE=0
MAKE_DEFAULT_LINK=1
USE_SYMLINKS=1
UNINSTALL=0
DRY_RUN=0

usage() {
    cat <<'EOF'
Usage: aurora-fsr4-ane-install.sh [options]

Installs VK_LAYER_AURORA_fsr4_ane into the user's Vulkan implicit layer directory
and optionally populates ~/.cache/aurora-fsr4-ane/ from a user-supplied local
FSR 4 DLL using fsr4_extract.py + vane.

Layer installation options:
  --layer-so <path>         Path to libVkLayer_aurora_fsr4_ane.so
                            (default: <repo>/build/libVkLayer_aurora_fsr4_ane.so)
  --layer-json <path>       Path to VkLayer_aurora_fsr4_ane.json template
                            (default: <repo>/VkLayer_aurora_fsr4_ane.json)
  --lib-dir <dir>           Destination directory for installed .so
                            (default: ~/.local/lib/aurora-fsr4-ane)
  --implicit-dir <dir>      Destination Vulkan implicit_layer.d directory
                            (default: $XDG_DATA_HOME/vulkan/implicit_layer.d)
  --install-layer-only      Install only the Vulkan layer (skip cache build)
  --cache-only              Only populate HWX cache (skip Vulkan layer install)
  --uninstall               Remove installed implicit layer .json and .so

HWX cache population options:
  --dll <path>              User-supplied local FSR 4 DLL to extract & compile
  --cache-dir <dir>         Cache output directory
                            (default: $AURORA_FSR4_ANE_CACHE_DIR or ~/.cache/aurora-fsr4-ane)
  --res <WxH>               Full output resolution to compile (repeatable;
                            default: 1920x1080 and 2560x1440)
  --target <h16|h17>        ANE target SoC family (default: h16)
  --mode <pure_ane|hybrid>  Extraction mode (default: pure_ane)
  --preset <0..5>           FSR 4 quality preset (default: 1)
  --model <variant>         auto|fp8|int8|int8_rdna2|int8_lite (default: auto)
  --strip-height <val>      Optional strip height passed to fsr4_extract.py/vane
  --extractor <path>        Explicit path to fsr4_extract.py
  --vane <path>             Explicit path to vane compiler binary
  --no-default              Do not create fsr4_default_<soc>_<mode>_<gw>x<gh>.hwx aliases
  --no-symlinks             Copy instead of symlinking default aliases

General options:
  --dry-run                 Print planned actions without writing files
  -h, --help                Show this help and exit

Cache filename convention (matches src/ane_h16_runtime.c):
  - Hashed:  fsr4_<hash16>_<soc>_<mode>_<grid_w>x<grid_h>_c<ane_in>to<ane_out>.hwx
  - Default: fsr4_default_<soc>_<mode>_<grid_w>x<grid_h>.hwx
  where <mode> is "pure" (grid = W/2 x H/2) or "hybrid_s1" (grid = W/4 x H/4),
  and <hash16> is the lowercase 16-hex-digit dll_hash_lo from cache_key.json.
EOF
}

log() {
    printf '[aurora-fsr4-ane-install] %s\n' "$*"
}

die() {
    printf '[aurora-fsr4-ane-install] ERROR: %s\n' "$*" >&2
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

while [[ $# -gt 0 ]]; do
    case "$1" in
        --layer-so)
            [[ $# -ge 2 ]] || die "--layer-so requires an argument"
            LAYER_SO_SRC="$2"; shift 2 ;;
        --layer-json)
            [[ $# -ge 2 ]] || die "--layer-json requires an argument"
            LAYER_JSON_SRC="$2"; shift 2 ;;
        --lib-dir)
            [[ $# -ge 2 ]] || die "--lib-dir requires an argument"
            LIB_INSTALL_DIR="$2"; shift 2 ;;
        --implicit-dir)
            [[ $# -ge 2 ]] || die "--implicit-dir requires an argument"
            IMPLICIT_LAYER_DIR="$2"; shift 2 ;;
        --cache-dir)
            [[ $# -ge 2 ]] || die "--cache-dir requires an argument"
            CACHE_DIR="$2"; shift 2 ;;
        --dll)
            [[ $# -ge 2 ]] || die "--dll requires an argument"
            DLL_PATH="$2"; BUILD_CACHE=1; shift 2 ;;
        --res)
            [[ $# -ge 2 ]] || die "--res requires WxH"
            RESOLUTIONS+=("$2"); shift 2 ;;
        --target)
            [[ $# -ge 2 ]] || die "--target requires h16|h17"
            TARGET="$2"; shift 2 ;;
        --mode)
            [[ $# -ge 2 ]] || die "--mode requires pure_ane|hybrid"
            MODE="$2"; shift 2 ;;
        --preset)
            [[ $# -ge 2 ]] || die "--preset requires 0..5"
            PRESET="$2"; shift 2 ;;
        --model)
            [[ $# -ge 2 ]] || die "--model requires a variant"
            MODEL="$2"; shift 2 ;;
        --strip-height)
            [[ $# -ge 2 ]] || die "--strip-height requires a value"
            STRIP_HEIGHT="$2"; shift 2 ;;
        --extractor)
            [[ $# -ge 2 ]] || die "--extractor requires a path"
            EXTRACTOR_BIN="$2"; shift 2 ;;
        --vane)
            [[ $# -ge 2 ]] || die "--vane requires a path"
            VANE_BIN="$2"; shift 2 ;;
        --install-layer-only)
            INSTALL_LAYER=1; BUILD_CACHE=0; shift ;;
        --cache-only)
            INSTALL_LAYER=0; BUILD_CACHE=1; shift ;;
        --no-default)
            MAKE_DEFAULT_LINK=0; shift ;;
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
    [[ -f "${LAYER_SO_SRC}" ]] || die "Layer library not found: ${LAYER_SO_SRC} (run 'make arm64' first)"
    [[ -f "${LAYER_JSON_SRC}" ]] || die "Layer manifest not found: ${LAYER_JSON_SRC}"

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
# 2. Extract weights from user-supplied local DLL & compile .hwx cache
# ---------------------------------------------------------------------------
if [[ "${BUILD_CACHE}" -eq 1 ]]; then
    [[ -n "${DLL_PATH}" ]] || die "--cache-only requires --dll <path>"
    [[ -f "${DLL_PATH}" ]] || die "Local FSR 4 DLL not found: ${DLL_PATH}"

    if [[ -z "${EXTRACTOR_BIN}" ]]; then
        for cand in \
            "${LAYER_ROOT}/../optiscaler-fsr4-ane/extractor/fsr4_extract.py" \
            "${LAYER_ROOT}/extractor/fsr4_extract.py" \
            "${HOME}/aurora/wt/optiscaler-fsr4-ane/extractor/fsr4_extract.py"
        do
            if [[ -f "${cand}" ]]; then
                EXTRACTOR_BIN="${cand}"
                break
            fi
        done
    fi
    [[ -n "${EXTRACTOR_BIN}" && -f "${EXTRACTOR_BIN}" ]] || \
        die "Could not locate fsr4_extract.py (pass --extractor <path>)"

    if [[ -z "${VANE_BIN}" ]]; then
        if command -v vane >/dev/null 2>&1; then
            VANE_BIN="$(command -v vane)"
        else
            for cand in \
                "${LAYER_ROOT}/../vane-fsr4/.lake/build/bin/vane" \
                "${LAYER_ROOT}/../../vane/.lake/build/bin/vane" \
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
        die "Could not locate executable 'vane' compiler (pass --vane <path> or add to PATH)"

    if [[ "${#RESOLUTIONS[@]}" -eq 0 ]]; then
        RESOLUTIONS=("1920x1080" "2560x1440")
    fi

    case "${MODE}" in
        pure_ane) LAYER_MODE_NAME="pure" ;;
        hybrid)   LAYER_MODE_NAME="hybrid_s1" ;;
        *)        die "Unsupported --mode '${MODE}' (expected pure_ane or hybrid)" ;;
    esac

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

    log "Populating HWX cache in ${CACHE_DIR} (target=${TARGET}, mode=${MODE}, preset=${PRESET}, model=${MODEL})"

    for res in "${RESOLUTIONS[@]}"; do
        if [[ ! "${res}" =~ ^([0-9]+)x([0-9]+)$ ]]; then
            die "Invalid resolution '${res}' (expected WxH, e.g. 1920x1080)"
        fi
        OUT_W="${BASH_REMATCH[1]}"
        OUT_H="${BASH_REMATCH[2]}"
        WORK_EXT="${SCRATCH_DIR}/extract_${OUT_W}x${OUT_H}"
        WORK_HWX="${SCRATCH_DIR}/hwx_${OUT_W}x${OUT_H}"

        EXTRACT_ARGS=(
            python3 "${EXTRACTOR_BIN}" extract
            --input "${DLL_PATH}"
            --out-dir "${WORK_EXT}"
            --out-w "${OUT_W}"
            --out-h "${OUT_H}"
            --target "${TARGET}"
            --mode "${MODE}"
            --preset "${PRESET}"
            --model "${MODEL}"
        )
        if [[ -n "${STRIP_HEIGHT}" ]]; then
            EXTRACT_ARGS+=(--strip-height "${STRIP_HEIGHT}")
        fi
        log "Extracting ${OUT_W}x${OUT_H}..."
        run_cmd "${EXTRACT_ARGS[@]}"

        VANE_ARGS=(
            "${VANE_BIN}" compile-graph
            --spec "${WORK_EXT}/graph/graph.json"
            --out-dir "${WORK_HWX}"
        )
        if [[ -n "${STRIP_HEIGHT}" ]]; then
            VANE_ARGS+=(--strip-height "${STRIP_HEIGHT}")
        fi
        log "Compiling ${OUT_W}x${OUT_H} -> H16/H17 HWX via vane..."
        run_cmd "${VANE_ARGS[@]}"

        if [[ "${DRY_RUN}" -eq 1 ]]; then
            log "[dry-run] Install ${WORK_HWX}/program.hwx into ${CACHE_DIR} using ane_h16_runtime.c naming"
            continue
        fi

        [[ -f "${WORK_HWX}/program.hwx" ]] || die "vane did not emit ${WORK_HWX}/program.hwx"

        # Compute exact ane_h16_runtime.c cache filenames from cache_key.json + graph.json
        read -r HASH16 GRID_W GRID_H ANE_IN ANE_OUT < <(
            python3 - "${WORK_EXT}/cache_key.json" "${WORK_EXT}/graph/graph.json" <<'PY'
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

        HASHED_NAME="fsr4_${HASH16}_${TARGET}_${LAYER_MODE_NAME}_${GRID_W}x${GRID_H}_c${ANE_IN}to${ANE_OUT}.hwx"
        DEFAULT_NAME="fsr4_default_${TARGET}_${LAYER_MODE_NAME}_${GRID_W}x${GRID_H}.hwx"

        install -m 0644 "${WORK_HWX}/program.hwx" "${CACHE_DIR}/${HASHED_NAME}"
        log "  installed: ${CACHE_DIR}/${HASHED_NAME}"

        if [[ "${MAKE_DEFAULT_LINK}" -eq 1 ]]; then
            if [[ "${USE_SYMLINKS}" -eq 1 ]]; then
                ln -sfn "${HASHED_NAME}" "${CACHE_DIR}/${DEFAULT_NAME}"
            else
                install -m 0644 "${WORK_HWX}/program.hwx" "${CACHE_DIR}/${DEFAULT_NAME}"
            fi
            log "  alias:     ${CACHE_DIR}/${DEFAULT_NAME} -> ${HASHED_NAME}"
        fi
    done

    log "HWX cache ready in ${CACHE_DIR}"
fi
