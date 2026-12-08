#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Generate synthetic-weight FSR 4.1.x 3-scale FasterNet U-Net graphs and compile
# them with VANE (zero AMD binaries or proprietary weights required).
#
# Usage:
#   VANE_BIN=/path/to/vane ./tools/bench_fsr4_vane.sh [options] [profile...]
#
# Profiles (default: all):
#   wsplit-tile    post_stem 1792x584  (896x292 post-stem tile, 61 graph nodes)
#   wsplit-small   post_stem 1792x424  (896x212 post-stem tile, 61 graph nodes)
#   hybrid-1080p   hybrid    1920x248  (1080p 20% strip, Scale 2+3, 46 nodes)
#   hybrid-1440p   hybrid    2560x320  (1440p 20% strip, Scale 2+3, 46 nodes)
#   pure-720p      pure_ane  1280x720  (full 39-conv U-Net, 67 nodes)
#   pure-1080p     pure_ane  1920x1080 (full 39-conv U-Net, 67 nodes)
#   pure-1728      pure_ane  1728x1120 (full 39-conv U-Net, 67 nodes)
#
# Options:
#   --target <h16|h17>        ANE target (default: h16)
#   --frontend <graph|onnx>   VANE frontend (default: graph)
#   --strip-height <val>      Pass --strip-height <off|auto|N> to vane (default: auto)
#   --allow-w-strip           Pass --allow-w-strip to vane
#   --out-dir <dir>           Output directory (default: ./build/vane-bench)
#   --seed <N>                Synthetic weight RNG seed (default: 42)
#   --generate-only           Only emit graph.json / model.onnx / weights.safetensors

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXTRACTOR="${SCRIPT_DIR}/fsr4_extract.py"
VANE_BIN="${VANE_BIN:-vane}"
TARGET="${TARGET:-h16}"
FRONTEND="graph"
STRIP_HEIGHT="auto"
ALLOW_W_STRIP=0
OUT_DIR="${OUT_DIR:-$(pwd)/build/vane-bench}"
SEED=42
GENERATE_ONLY=0
PROFILES=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --target)        TARGET="$2"; shift 2 ;;
        --frontend)      FRONTEND="$2"; shift 2 ;;
        --strip-height)  STRIP_HEIGHT="$2"; shift 2 ;;
        --allow-w-strip) ALLOW_W_STRIP=1; shift ;;
        --out-dir)       OUT_DIR="$2"; shift 2 ;;
        --seed)          SEED="$2"; shift 2 ;;
        --generate-only) GENERATE_ONLY=1; shift ;;
        -h|--help)
            sed -n '2,27p' "$0" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        *)
            PROFILES+=("$1"); shift ;;
    esac
done

if [[ ${#PROFILES[@]} -eq 0 ]]; then
    PROFILES=(wsplit-tile hybrid-1080p pure-720p pure-1080p)
fi

if [[ "${GENERATE_ONLY}" -eq 0 ]] && ! command -v "${VANE_BIN}" >/dev/null 2>&1; then
    echo "error: VANE compiler not found (set VANE_BIN=/path/to/vane or pass --generate-only)" >&2
    exit 1
fi

profile_spec() {
    case "$1" in
        wsplit-tile)  echo "post_stem 1792 584" ;;
        wsplit-small) echo "post_stem 1792 424" ;;
        hybrid-1080p) echo "hybrid 1920 248" ;;
        hybrid-1440p) echo "hybrid 2560 320" ;;
        pure-720p)    echo "pure_ane 1280 720" ;;
        pure-1080p)   echo "pure_ane 1920 1080" ;;
        pure-1728)    echo "pure_ane 1728 1120" ;;
        *)
            echo "error: unknown profile '$1'" >&2
            exit 1
            ;;
    esac
}

mkdir -p "${OUT_DIR}"

for prof in "${PROFILES[@]}"; do
    read -r mode out_w out_h <<< "$(profile_spec "${prof}")"
    pdir="${OUT_DIR}/${prof}_${TARGET}"
    mkdir -p "${pdir}"

    echo "=== [${prof}] mode=${mode} out=${out_w}x${out_h} target=${TARGET} (synthetic seed=${SEED}) ==="
    python3 "${EXTRACTOR}" extract \
        --synthetic \
        --seed "${SEED}" \
        --mode "${mode}" \
        --out-w "${out_w}" \
        --out-h "${out_h}" \
        --target "${TARGET}" \
        --out-dir "${pdir}" >/dev/null

    if [[ "${GENERATE_ONLY}" -eq 1 ]]; then
        echo "  generated: ${pdir}/graph/graph.json  ${pdir}/model.onnx  ${pdir}/weights.safetensors"
        continue
    fi

    vane_args=(--strip-height "${STRIP_HEIGHT}" --out-dir "${pdir}/hwx")
    if [[ "${ALLOW_W_STRIP}" -eq 1 ]]; then
        vane_args+=(--allow-w-strip)
    fi

    t0=$(date +%s%3N)
    if [[ "${FRONTEND}" == "onnx" ]]; then
        "${VANE_BIN}" compile-onnx --target "${TARGET}" --model "${pdir}/model.onnx" "${vane_args[@]}"
    else
        "${VANE_BIN}" compile-graph --spec "${pdir}/graph/graph.json" "${vane_args[@]}"
    fi
    t1=$(date +%s%3N)
    echo "  compile_ms=$((t1 - t0)) hwx=${pdir}/hwx/program.hwx"
done
