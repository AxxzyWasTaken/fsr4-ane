#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
fsr4_pack_weights.py

Standalone converter that packs an extracted FSR 4.1.x U-Net `graph/` directory
(emitted by `fsr4_extract.py`) into the compact flat `.fsr4w` binary cache format
("FSR4W001" + 32-bit FNV-1a payload checksum) matching `fsr4_hybrid_weights.c`
bit-for-bit.

Zero proprietary weights are embedded or distributed by this script; it operates
strictly on weights extracted locally by the user.
"""

from __future__ import annotations

import argparse
import pathlib
import struct
import sys
from dataclasses import dataclass
from typing import Optional

FSR4W_MAGIC = b"FSR4W001"
FSR4W_VERSION = 1
FSR4W_HEADER_FMT = "<8sIIII2I"
FSR4W_HEADER_SIZE = struct.calcsize(FSR4W_HEADER_FMT)
assert FSR4W_HEADER_SIZE == 32


@dataclass(frozen=True)
class LayerSpec:
    name: str
    w_file: str
    b_file: str
    w_file_g1: Optional[str]
    b_file_g1: Optional[str]
    cin: int
    cout: int
    w_elems: int
    b_elems: int
    is_down: bool = False
    is_up: bool = False


# Exact 39-layer canonical order matching k_layer_specs[] in fsr4_hybrid_weights.c
LAYER_SPECS: tuple[LayerSpec, ...] = (
    # Stem 28->16
    LayerSpec("stem", "stem_weights.bin", "stem_bias.bin", None, None, 28, 16, 16 * 28, 16),
    # Scale 1 Enc b0..b1
    LayerSpec("e1.b0.c3",  "enc1.b0_c3x3_weights.bin", "enc1.b0_c3x3_bias.bin", None, None, 16, 16, 16 * 16 * 9, 16),
    LayerSpec("e1.b0.exp", "enc1.b0_exp_weights.bin",  "enc1.b0_exp_bias.bin",  None, None, 16, 32, 32 * 16, 32),
    LayerSpec("e1.b0.con", "enc1.b0_con_weights.bin",  "enc1.b0_con_bias.bin",  None, None, 32, 16, 16 * 32, 16),
    LayerSpec("e1.b1.c3",  "enc1.b1_c3x3_weights.bin", "enc1.b1_c3x3_bias.bin", None, None, 16, 16, 16 * 16 * 9, 16),
    LayerSpec("e1.b1.exp", "enc1.b1_exp_weights.bin",  "enc1.b1_exp_bias.bin",  None, None, 16, 32, 32 * 16, 32),
    LayerSpec("e1.b1.con", "enc1.b1_con_weights.bin",  "enc1.b1_con_bias.bin",  None, None, 32, 16, 16 * 32, 16),
    # Down 1->2 (2x2 stride 2; accepts VANE 3x3-padded or native 2x2)
    LayerSpec("down12", "down12_weights.bin", "down12_bias.bin", None, None, 16, 32, 32 * 16 * 4, 32, is_down=True),
    # Scale 2 Enc b0..b1
    LayerSpec("e2.b0.pc",  "enc2.b0_pconv_weights.bin", "enc2.b0_pconv_bias.bin", None, None, 16, 16, 16 * 16 * 9, 16),
    LayerSpec("e2.b0.exp", "enc2.b0_exp_weights.bin",   "enc2.b0_exp_bias.bin",   None, None, 32, 64, 64 * 32, 64),
    LayerSpec("e2.b0.con", "enc2.b0_con_weights.bin",   "enc2.b0_con_bias.bin",   None, None, 64, 32, 32 * 64, 32),
    LayerSpec("e2.b1.pc",  "enc2.b1_pconv_weights.bin", "enc2.b1_pconv_bias.bin", None, None, 16, 16, 16 * 16 * 9, 16),
    LayerSpec("e2.b1.exp", "enc2.b1_exp_weights.bin",   "enc2.b1_exp_bias.bin",   None, None, 32, 64, 64 * 32, 64),
    LayerSpec("e2.b1.con", "enc2.b1_con_weights.bin",   "enc2.b1_con_bias.bin",   None, None, 64, 32, 32 * 64, 32),
    # Down 2->3
    LayerSpec("down23", "down23_weights.bin", "down23_bias.bin", None, None, 32, 64, 64 * 32 * 4, 64, is_down=True),
    # Scale 3 Bottleneck b0..b2 (split 2-group gpconv)
    LayerSpec(
        "b3.b0.gp",
        "bottleneck.b0_gpconv_g0_weights.bin", "bottleneck.b0_gpconv_g0_bias.bin",
        "bottleneck.b0_gpconv_g1_weights.bin", "bottleneck.b0_gpconv_g1_bias.bin",
        16, 32, 32 * 16 * 9, 32,
    ),
    LayerSpec("b3.b0.exp", "bottleneck.b0_exp_weights.bin", "bottleneck.b0_exp_bias.bin", None, None, 64, 128, 128 * 64, 128),
    LayerSpec("b3.b0.con", "bottleneck.b0_con_weights.bin", "bottleneck.b0_con_bias.bin", None, None, 128, 64, 64 * 128, 64),
    LayerSpec(
        "b3.b1.gp",
        "bottleneck.b1_gpconv_g0_weights.bin", "bottleneck.b1_gpconv_g0_bias.bin",
        "bottleneck.b1_gpconv_g1_weights.bin", "bottleneck.b1_gpconv_g1_bias.bin",
        16, 32, 32 * 16 * 9, 32,
    ),
    LayerSpec("b3.b1.exp", "bottleneck.b1_exp_weights.bin", "bottleneck.b1_exp_bias.bin", None, None, 64, 128, 128 * 64, 128),
    LayerSpec("b3.b1.con", "bottleneck.b1_con_weights.bin", "bottleneck.b1_con_bias.bin", None, None, 128, 64, 64 * 128, 64),
    LayerSpec(
        "b3.b2.gp",
        "bottleneck.b2_gpconv_g0_weights.bin", "bottleneck.b2_gpconv_g0_bias.bin",
        "bottleneck.b2_gpconv_g1_weights.bin", "bottleneck.b2_gpconv_g1_bias.bin",
        16, 32, 32 * 16 * 9, 32,
    ),
    LayerSpec("b3.b2.exp", "bottleneck.b2_exp_weights.bin", "bottleneck.b2_exp_bias.bin", None, None, 64, 128, 128 * 64, 128),
    LayerSpec("b3.b2.con", "bottleneck.b2_con_weights.bin", "bottleneck.b2_con_bias.bin", None, None, 128, 64, 64 * 128, 64),
    # Up 3->2: ConvT 2x2 (IOHW -> OIHW, bias replicated x4)
    LayerSpec("up32", "up32_weights.bin", "up32_bias.bin", None, None, 64, 32, 32 * 64 * 4, 32 * 4, is_up=True),
    # Scale 2 Dec b0..b1
    LayerSpec("d2.b0.pc",  "dec2.b0_pconv_weights.bin", "dec2.b0_pconv_bias.bin", None, None, 16, 16, 16 * 16 * 9, 16),
    LayerSpec("d2.b0.exp", "dec2.b0_exp_weights.bin",   "dec2.b0_exp_bias.bin",   None, None, 32, 64, 64 * 32, 64),
    LayerSpec("d2.b0.con", "dec2.b0_con_weights.bin",   "dec2.b0_con_bias.bin",   None, None, 64, 32, 32 * 64, 32),
    LayerSpec("d2.b1.pc",  "dec2.b1_pconv_weights.bin", "dec2.b1_pconv_bias.bin", None, None, 16, 16, 16 * 16 * 9, 16),
    LayerSpec("d2.b1.exp", "dec2.b1_exp_weights.bin",   "dec2.b1_exp_bias.bin",   None, None, 32, 64, 64 * 32, 64),
    LayerSpec("d2.b1.con", "dec2.b1_con_weights.bin",   "dec2.b1_con_bias.bin",   None, None, 64, 32, 32 * 64, 32),
    # Up 2->1: ConvT 2x2 (IOHW -> OIHW, bias replicated x4)
    LayerSpec("up21", "up21_weights.bin", "up21_bias.bin", None, None, 32, 16, 16 * 32 * 4, 16 * 4, is_up=True),
    # Scale 1 Dec b0..b1
    LayerSpec("d1.b0.c3",  "dec1.b0_c3x3_weights.bin", "dec1.b0_c3x3_bias.bin", None, None, 16, 16, 16 * 16 * 9, 16),
    LayerSpec("d1.b0.exp", "dec1.b0_exp_weights.bin",  "dec1.b0_exp_bias.bin",  None, None, 16, 32, 32 * 16, 32),
    LayerSpec("d1.b0.con", "dec1.b0_con_weights.bin",  "dec1.b0_con_bias.bin",  None, None, 32, 16, 16 * 32, 16),
    LayerSpec("d1.b1.c3",  "dec1.b1_c3x3_weights.bin", "dec1.b1_c3x3_bias.bin", None, None, 16, 16, 16 * 16 * 9, 16),
    LayerSpec("d1.b1.exp", "dec1.b1_exp_weights.bin",  "dec1.b1_exp_bias.bin",  None, None, 16, 32, 32 * 16, 32),
    LayerSpec("d1.b1.con", "dec1.b1_con_weights.bin",  "dec1.b1_con_bias.bin",  None, None, 32, 16, 16 * 32, 16),
    # Head 16->32 (pre-D2S)
    LayerSpec("head", "head_weights.bin", "head_bias.bin", None, None, 16, 32, 32 * 16, 32),
)
assert len(LAYER_SPECS) == 39


def fnv1a_32(data: bytes | bytearray | memoryview) -> int:
    h = 2166136261
    for b in data:
        h = ((h ^ b) * 16777619) & 0xFFFFFFFF
    return h


def resolve_bin_dir(src_dir: pathlib.Path) -> pathlib.Path:
    if (src_dir / "graph" / "stem_weights.bin").is_file():
        return src_dir / "graph"
    if (src_dir / "stem_weights.bin").is_file():
        return src_dir
    raise FileNotFoundError(
        f"Could not find stem_weights.bin under {src_dir} or {src_dir / 'graph'}"
    )


def load_layer(bin_dir: pathlib.Path, sp: LayerSpec) -> tuple[bytes, bytes]:
    if sp.w_file_g1 is not None and sp.b_file_g1 is not None:
        w0 = (bin_dir / sp.w_file).read_bytes()
        w1 = (bin_dir / sp.w_file_g1).read_bytes()
        b0 = (bin_dir / sp.b_file).read_bytes()
        b1 = (bin_dir / sp.b_file_g1).read_bytes()
        half_w = (sp.w_elems // 2) * 2
        half_b = (sp.b_elems // 2) * 2
        if len(w0) != half_w or len(w1) != half_w or len(b0) != half_b or len(b1) != half_b:
            raise ValueError(
                f"{sp.name}: unexpected split gpconv sizes "
                f"(w0={len(w0)}, w1={len(w1)}, exp={half_w}; b0={len(b0)}, b1={len(b1)}, exp={half_b})"
            )
        return w0 + w1, b0 + b1

    raw_w = (bin_dir / sp.w_file).read_bytes()
    raw_b = (bin_dir / sp.b_file).read_bytes()

    if sp.is_down:
        bytes_2x2 = sp.cout * sp.cin * 4 * 2
        bytes_3x3 = sp.cout * sp.cin * 9 * 2
        bytes_b = sp.cout * 2
        if len(raw_b) != bytes_b:
            raise ValueError(f"{sp.name}: bias size {len(raw_b)} != {bytes_b}")
        if len(raw_w) == bytes_2x2:
            return raw_w, raw_b
        if len(raw_w) == bytes_3x3:
            pairs = sp.cout * sp.cin
            out_w = bytearray(bytes_2x2)
            for p in range(pairs):
                s = p * 18  # 9 * 2 bytes
                d = p * 8   # 4 * 2 bytes
                out_w[d + 0:d + 2] = raw_w[s + 0:s + 2]    # ky=0, kx=0
                out_w[d + 2:d + 4] = raw_w[s + 2:s + 4]    # ky=0, kx=1
                out_w[d + 4:d + 6] = raw_w[s + 6:s + 8]    # ky=1, kx=0
                out_w[d + 6:d + 8] = raw_w[s + 8:s + 10]   # ky=1, kx=1
            return bytes(out_w), raw_b
        raise ValueError(f"{sp.name}: down weight size {len(raw_w)} not {bytes_2x2} or {bytes_3x3}")

    if sp.is_up:
        bytes_w = sp.cin * sp.cout * 4 * 2
        bytes_b1 = sp.cout * 2
        bytes_b4 = sp.cout * 4 * 2
        if len(raw_w) != bytes_w:
            raise ValueError(f"{sp.name}: up weight size {len(raw_w)} != {bytes_w}")
        if len(raw_b) not in (bytes_b1, bytes_b4):
            raise ValueError(f"{sp.name}: up bias size {len(raw_b)} not {bytes_b1} or {bytes_b4}")
        out_w = bytearray(bytes_w)
        for oc in range(sp.cout):
            for ic in range(sp.cin):
                s = (ic * sp.cout + oc) * 8
                d = (oc * sp.cin + ic) * 8
                out_w[d:d + 8] = raw_w[s:s + 8]
        if len(raw_b) == bytes_b1:
            out_b = bytearray(bytes_b4)
            for oc in range(sp.cout):
                elem = raw_b[oc * 2:oc * 2 + 2]
                for ph in range(4):
                    d = (oc * 4 + ph) * 2
                    out_b[d:d + 2] = elem
            return bytes(out_w), bytes(out_b)
        return bytes(out_w), raw_b

    exp_w = sp.w_elems * 2
    exp_b = sp.b_elems * 2
    if len(raw_w) != exp_w or len(raw_b) != exp_b:
        raise ValueError(
            f"{sp.name}: size mismatch (w={len(raw_w)} exp={exp_w}, b={len(raw_b)} exp={exp_b})"
        )
    return raw_w, raw_b


def pack_weights(src_dir: pathlib.Path, out_path: pathlib.Path) -> tuple[int, int]:
    bin_dir = resolve_bin_dir(src_dir)
    payload = bytearray()
    total_f16 = 0
    for sp in LAYER_SPECS:
        w_bytes, b_bytes = load_layer(bin_dir, sp)
        payload.extend(w_bytes)
        payload.extend(b_bytes)
        total_f16 += sp.w_elems + sp.b_elems

    assert len(payload) == total_f16 * 2
    checksum = fnv1a_32(payload)
    hdr = struct.pack(
        FSR4W_HEADER_FMT,
        FSR4W_MAGIC,
        FSR4W_VERSION,
        len(LAYER_SPECS),
        total_f16,
        checksum,
        0,
        0,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp_path.write_bytes(hdr + payload)
    tmp_path.replace(out_path)
    return total_f16, checksum


def verify_fsr4w(path: pathlib.Path) -> tuple[int, int]:
    raw = path.read_bytes()
    if len(raw) < FSR4W_HEADER_SIZE:
        raise ValueError(f"{path}: truncated header ({len(raw)} bytes)")
    magic, version, layer_count, total_f16, checksum, r0, r1 = struct.unpack(
        FSR4W_HEADER_FMT, raw[:FSR4W_HEADER_SIZE]
    )
    exp_elems = sum(sp.w_elems + sp.b_elems for sp in LAYER_SPECS)
    if magic != FSR4W_MAGIC:
        raise ValueError(f"{path}: bad magic {magic!r}")
    if version != FSR4W_VERSION:
        raise ValueError(f"{path}: unsupported version {version}")
    if layer_count != len(LAYER_SPECS) or total_f16 != exp_elems:
        raise ValueError(
            f"{path}: shape mismatch (layers={layer_count}, elems={total_f16}, exp={exp_elems})"
        )
    payload = raw[FSR4W_HEADER_SIZE:]
    if len(payload) != exp_elems * 2:
        raise ValueError(f"{path}: payload size {len(payload)} != {exp_elems * 2}")
    calc = fnv1a_32(payload)
    if calc != checksum:
        raise ValueError(f"{path}: FNV-1a mismatch (hdr=0x{checksum:08x}, calc=0x{calc:08x})")
    if r0 != 0 or r1 != 0:
        raise ValueError(f"{path}: non-zero reserved fields ({r0}, {r1})")
    return total_f16, checksum


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(
        description="Pack an extracted FSR 4.1.x graph/ directory into a .fsr4w cache file."
    )
    ap.add_argument(
        "--verify",
        metavar="FILE.fsr4w",
        help="Verify an existing .fsr4w file header, size, and FNV-1a checksum.",
    )
    ap.add_argument(
        "graph_dir",
        nargs="?",
        help="Extracted model directory or graph/ directory containing stem_weights.bin.",
    )
    ap.add_argument(
        "output",
        nargs="?",
        help="Output .fsr4w file path.",
    )
    args = ap.parse_args(argv)

    if args.verify:
        total_f16, csum = verify_fsr4w(pathlib.Path(args.verify))
        print(
            f"OK {args.verify}: magic=FSR4W001 layers=39 f16_elems={total_f16} "
            f"bytes={FSR4W_HEADER_SIZE + total_f16 * 2} fnv1a=0x{csum:08x}"
        )
        return 0

    if not args.graph_dir or not args.output:
        ap.error("Provide <graph_dir> <output.fsr4w>, or --verify <file.fsr4w>")

    out_path = pathlib.Path(args.output)
    total_f16, csum = pack_weights(pathlib.Path(args.graph_dir), out_path)
    print(
        f"Packed {out_path}: layers=39 f16_elems={total_f16} "
        f"bytes={FSR4W_HEADER_SIZE + total_f16 * 2} fnv1a=0x{csum:08x}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
