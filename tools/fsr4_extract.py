#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Runtime-only FSR 4 weight extractor and VANE graph/SafeTensors/ONNX emitter.

Reads a user's local FidelityFX FSR 4 runtime DLL (amdxcffx64.dll,
amd_fidelityfx_upscaler_dx12.dll, amd_fidelityfx_dx12.dll) or a local
extracted initializer blob (initializers.bin) strictly at runtime on the
user's machine, parses FP8 E4M3FN / FP8 E5M2 / INT8 weights and scales in
memory, applies ANE algebraic lowerings, and emits:

  1. graph.json + <node>_{weights,bias}.bin  (vane compile-graph format)
  2. weights.safetensors                     (HuggingFace SafeTensors v1)
  3. model.onnx                              (ONNX IR v9 / opset 19 protobuf)
  4. cache_key.json                          (local .hwx shader-cache descriptor)

Zero proprietary AMD binaries, shaders, or weights are bundled or embedded.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import pathlib
import struct
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Constants and binary magic tags
# ---------------------------------------------------------------------------

ABI_VERSION = 1

# Structured runtime weight-pack container magic (used for self-describing
# extracted initializer packs and synthetic mock-DLL tests).
FSR4_PACK_MAGIC = b"FSR4WPK1"
FSR4_PACK_VERSION = 1

# MSVC RTTI provider class names used by FidelityFX SDK 2.x / amdxcffx64.dll
# (verified from OptiScaler/OptiScaler/fsr4/FSR4Models.cpp:20-25).
RTTI_PROVIDER_CLASSES: Tuple[Tuple[str, str], ...] = (
    ("fp8", "ffxProvider_FSR4"),
    ("int8", "ffxProvider_FSR4_Int8"),
    ("int8_rdna2", "ffxProvider_FSR4_Int8_Navi2"),
    ("int8_lite", "ffxProvider_FSR4Lite_Int8"),
)

# MSVC RTTI model class names in FidelityFX SDK 2.x modular upscaler DLLs
# (vtable[1] is GetInitializers(preset) returning (data, size) in .rdata).
RTTI_MODEL_CLASSES: Tuple[Tuple[str, str], ...] = (
    ("fp8", "Fsr4UpscalerModel"),
    ("int8", "Fsr4Int8UpscalerModel"),
    ("int8_rdna2", "Fsr4Int8navi2UpscalerModel"),
    ("int8_lite", "Fsr4LiteInt8UpscalerModel"),
)

# Provider auto-selection preference order (matches FidelityFX provider ranking).
PROVIDER_PRIORITY: Dict[str, int] = {
    "fp8": 4,
    "int8": 3,
    "int8_rdna2": 2,
    "int8_lite": 1,
}

# Real FSR 4.1 (fsr4_model_v07) InitializerBuffer byte sizes.
REAL_FSR4_FULL_USED_SIZE = 130976
REAL_FSR4_FULL_ALLOC_SIZE = 131072
REAL_FSR4_LITE_USED_SIZE = 27296
REAL_FSR4_LITE_ALLOC_SIZE = 27392
REAL_FSR4_KNOWN_BLOB_SIZES = frozenset(
    (
        REAL_FSR4_FULL_USED_SIZE,
        REAL_FSR4_FULL_ALLOC_SIZE,
        REAL_FSR4_LITE_USED_SIZE,
        REAL_FSR4_LITE_ALLOC_SIZE,
    )
)

# Preset labels matching OptiScaler/fsr4/FSR4Presets.cpp and menu_common.cpp.
PRESET_NAMES: Dict[int, str] = {
    0: "native_aa",
    1: "quality",
    2: "balanced",
    3: "performance",
    4: "drs",
    5: "ultra_performance",
}

# Tensor dtype codes inside FSR4WPK1 structured initializer packs.
DTYPE_F32 = 0
DTYPE_F16 = 1
DTYPE_FP8_E4M3FN = 2
DTYPE_FP8_E5M2 = 3
DTYPE_INT8 = 4
DTYPE_INT32 = 5

DTYPE_NAMES: Dict[int, str] = {
    DTYPE_F32: "F32",
    DTYPE_F16: "F16",
    DTYPE_FP8_E4M3FN: "F8_E4M3",
    DTYPE_FP8_E5M2: "F8_E5M2",
    DTYPE_INT8: "I8",
    DTYPE_INT32: "I32",
}

DTYPE_ITEMSIZE: Dict[int, int] = {
    DTYPE_F32: 4,
    DTYPE_F16: 2,
    DTYPE_FP8_E4M3FN: 1,
    DTYPE_FP8_E5M2: 1,
    DTYPE_INT8: 1,
    DTYPE_INT32: 4,
}


# ---------------------------------------------------------------------------
# Bit-exact FP8 (OCP E4M3FN & IEEE E5M2) and INT8 dequantization
# ---------------------------------------------------------------------------

def _build_fp8_e4m3fn_lut() -> np.ndarray:
    """Build exact 256-entry float32 lookup table for OCP FP8 E4M3FN.

    Layout: 1 sign bit, 4 exponent bits (bias = 7), 3 mantissa bits.
    No infinities; 0x7F (+NaN) and 0xFF (-NaN) map to NaN.
    Max finite magnitude is 0x7E -> 2^(15-7) * (1 + 6/8) = 448.0.
    """
    lut = np.empty(256, dtype=np.float32)
    for b in range(256):
        sign = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0x0F
        mant = b & 0x07
        if exp == 0x0F and mant == 0x07:
            lut[b] = np.nan
        elif exp == 0:
            # Subnormal (and +/-0.0 when mant == 0): (-1)^s * 2^-6 * (mant / 8)
            lut[b] = np.float32(sign * math.ldexp(mant / 8.0, -6))
        else:
            lut[b] = np.float32(sign * math.ldexp(1.0 + mant / 8.0, exp - 7))
    return lut


def _build_fp8_e5m2_lut() -> np.ndarray:
    """Build exact 256-entry float32 lookup table for IEEE FP8 E5M2.

    Layout: 1 sign bit, 5 exponent bits (bias = 15), 2 mantissa bits.
    exp == 31, mant == 0 -> +/-Inf; exp == 31, mant != 0 -> NaN.
    """
    lut = np.empty(256, dtype=np.float32)
    for b in range(256):
        sign = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 2) & 0x1F
        mant = b & 0x03
        if exp == 0x1F:
            lut[b] = np.float32(sign * math.inf) if mant == 0 else np.nan
        elif exp == 0:
            lut[b] = np.float32(sign * math.ldexp(mant / 4.0, -14))
        else:
            lut[b] = np.float32(sign * math.ldexp(1.0 + mant / 4.0, exp - 15))
    return lut


FP8_E4M3FN_LUT: np.ndarray = _build_fp8_e4m3fn_lut()
FP8_E5M2_LUT: np.ndarray = _build_fp8_e5m2_lut()


def decode_fp8_e4m3fn(raw: bytes, shape: Tuple[int, ...]) -> np.ndarray:
    """Decode raw OCP FP8 E4M3FN bytes to float32 array."""
    u8 = np.frombuffer(raw, dtype=np.uint8)
    expected = int(np.prod(shape))
    if u8.size != expected:
        raise ValueError(f"FP8 E4M3FN byte count {u8.size} != expected {expected} for shape {shape}")
    out = FP8_E4M3FN_LUT[u8].reshape(shape)
    if not np.all(np.isfinite(out)):
        raise ValueError(f"FP8 E4M3FN tensor of shape {shape} contains NaN")
    return out


def encode_fp8_e4m3fn(arr: np.ndarray) -> bytes:
    """Quantize float32/float64 array to nearest OCP FP8 E4M3FN byte codes."""
    vals = np.asarray(arr, dtype=np.float32).ravel()
    # Valid finite code points (exclude 0x7F and 0xFF NaN slots)
    valid_codes = np.array([i for i in range(256) if i not in (0x7F, 0xFF)], dtype=np.uint8)
    valid_vals = FP8_E4M3FN_LUT[valid_codes]
    # Sort valid values for binary search quantization
    order = np.argsort(valid_vals, kind="stable")
    sorted_vals = valid_vals[order]
    sorted_codes = valid_codes[order]
    clipped = np.clip(vals, -448.0, 448.0)
    idx = np.searchsorted(sorted_vals, clipped)
    idx_hi = np.clip(idx, 0, sorted_vals.size - 1)
    idx_lo = np.clip(idx - 1, 0, sorted_vals.size - 1)
    choose_lo = np.abs(clipped - sorted_vals[idx_lo]) <= np.abs(clipped - sorted_vals[idx_hi])
    best = np.where(choose_lo, idx_lo, idx_hi)
    return sorted_codes[best].tobytes()


def decode_fp8_e5m2(raw: bytes, shape: Tuple[int, ...]) -> np.ndarray:
    """Decode raw IEEE FP8 E5M2 bytes to float32 array."""
    u8 = np.frombuffer(raw, dtype=np.uint8)
    expected = int(np.prod(shape))
    if u8.size != expected:
        raise ValueError(f"FP8 E5M2 byte count {u8.size} != expected {expected} for shape {shape}")
    out = FP8_E5M2_LUT[u8].reshape(shape)
    if not np.all(np.isfinite(out)):
        raise ValueError(f"FP8 E5M2 tensor of shape {shape} contains NaN/Inf")
    return out


def dequantize_tensor_to_fp16(
    raw: bytes,
    dtype_code: int,
    shape: Tuple[int, ...],
    scales: Optional[np.ndarray] = None,
    zero_points: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Decode and dequantize FP8 / INT8 / INT32 / F16 / F32 tensor to finite IEEE FP16."""
    expected = int(np.prod(shape))
    if dtype_code == DTYPE_FP8_E4M3FN:
        f32 = decode_fp8_e4m3fn(raw, shape)
    elif dtype_code == DTYPE_FP8_E5M2:
        f32 = decode_fp8_e5m2(raw, shape)
    elif dtype_code == DTYPE_INT8:
        q = np.frombuffer(raw, dtype=np.int8)
        if q.size != expected:
            raise ValueError(f"INT8 element count {q.size} != expected {expected}")
        f32 = q.reshape(shape).astype(np.float32)
    elif dtype_code == DTYPE_INT32:
        q = np.frombuffer(raw, dtype="<i4")
        if q.size != expected:
            raise ValueError(f"INT32 element count {q.size} != expected {expected}")
        f32 = q.reshape(shape).astype(np.float32)
    elif dtype_code == DTYPE_F16:
        arr = np.frombuffer(raw, dtype="<f2")
        if arr.size != expected:
            raise ValueError(f"F16 element count {arr.size} != expected {expected}")
        f32 = arr.reshape(shape).astype(np.float32)
    elif dtype_code == DTYPE_F32:
        arr = np.frombuffer(raw, dtype="<f4")
        if arr.size != expected:
            raise ValueError(f"F32 element count {arr.size} != expected {expected}")
        f32 = arr.reshape(shape).copy()
    else:
        raise ValueError(f"Unsupported dtype code: {dtype_code}")

    if zero_points is not None:
        zp = np.asarray(zero_points, dtype=np.float32)
        if zp.ndim == 1 and f32.ndim >= 2 and zp.size == shape[0]:
            zp = zp.reshape((shape[0],) + (1,) * (f32.ndim - 1))
        f32 = f32 - zp

    if scales is not None:
        sc = np.asarray(scales, dtype=np.float32)
        if sc.ndim == 1 and f32.ndim >= 2 and sc.size == shape[0]:
            sc = sc.reshape((shape[0],) + (1,) * (f32.ndim - 1))
        f32 = f32 * sc

    if not np.all(np.isfinite(f32)):
        raise ValueError(f"Dequantized tensor of shape {shape} contains NaN/Inf")
    max_abs = float(np.max(np.abs(f32))) if f32.size > 0 else 0.0
    if max_abs > 65504.0:
        raise ValueError(f"Dequantized tensor max |val|={max_abs} overflows IEEE FP16 range")
    return f32.astype("<f2")


# ---------------------------------------------------------------------------
# Pure-Python PE32+ (x86_64) parser, RCDATA walker, and RTTI / DXBC scanner
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class PESection:
    name: str
    virtual_size: int
    virtual_addr: int
    raw_size: int
    raw_ptr: int
    characteristics: int


@dataclasses.dataclass
class PEResourceBlob:
    res_type: Any
    res_name: Any
    lang_id: int
    rva: int
    file_offset: int
    size: int
    data: bytes


@dataclasses.dataclass
class DiscoveredFSR4Model:
    provider: str  # "fp8", "int8", "int8_rdna2", "int8_lite"
    method: str  # "rtti_vtable" or "text_switch"
    model_class: str  # MSVC RTTI class name if resolved via RTTI, else ""
    preset_blobs: Dict[int, Tuple[int, int]]  # preset -> (file_offset, byte_size)


@dataclasses.dataclass
class PEInfo:
    is_pe: bool
    machine: int
    sections: List[PESection]
    rtti_providers: List[str]
    dxbc_offsets: List[Tuple[int, int]]  # (file_offset, byte_size)
    rcdata_blobs: List[PEResourceBlob]
    candidate_init_blobs: List[Tuple[str, int, int]]  # (section_or_source, offset, size)
    image_base: int = 0
    fxzf_spirv_offsets: List[Tuple[int, int]] = dataclasses.field(default_factory=list)  # (file_offset, uncomp_size)
    discovered_models: List[DiscoveredFSR4Model] = dataclasses.field(default_factory=list)


def _validate_real_fsr4_blob_signature(blob: bytes) -> Optional[str]:
    """Verify whether a raw byte slice matches a real FSR 4.1 InitializerBuffer.

    Returns inferred provider family ("fp8", "int8", or "int8_lite") or None if invalid.
    """
    n = len(blob)
    if n not in REAL_FSR4_KNOWN_BLOB_SIZES:
        return None
    if n < 1088:
        return None

    # Stem weight at [0..1024): FP16 [KH=2, Cout=16, KW=2, Cin_pad=8] with ch7 zero-padded.
    stem_w = np.frombuffer(blob[0:1024], dtype="<f2").reshape(2, 16, 2, 8)
    if not np.all(np.isfinite(stem_w)):
        return None
    stem_abs = np.abs(stem_w.astype(np.float32))
    max_stem = float(np.max(stem_abs))
    if not (1e-4 < max_stem < 32.0):
        return None
    if float(np.max(stem_abs[:, :, :, 7])) > 1e-4:
        return None

    # Stem bias at [1024..1088): 16x IEEE FP32.
    stem_b = np.frombuffer(blob[1024:1088], dtype="<f4")
    if not np.all(np.isfinite(stem_b)):
        return None
    if float(np.max(np.abs(stem_b))) >= 64.0:
        return None

    if n in (REAL_FSR4_LITE_USED_SIZE, REAL_FSR4_LITE_ALLOC_SIZE):
        # Verify p1.c3x3 bias at [3456..3520) is signed INT32 (small integers).
        b_i32 = np.frombuffer(blob[3456:3456 + 64], dtype="<i4")
        if int(np.max(np.abs(b_i32))) < 1_000_000:
            return "int8_lite"
        return None

    # Full 3-scale blob (130976 or 131072 bytes): distinguish FP8 (FP32 bias) vs INT8 (INT32 bias)
    # at offset 3456 (enc1.b0.c3x3.bias, 16x4B).
    b_f32 = np.frombuffer(blob[3456:3456 + 64], dtype="<f4")
    b_i32 = np.frombuffer(blob[3456:3456 + 64], dtype="<i4")
    max_i32 = int(np.max(np.abs(b_i32)))
    if np.all(np.isfinite(b_f32)) and 1e-5 < float(np.max(np.abs(b_f32))) < 64.0 and max_i32 > 1_000_000:
        return "fp8"
    if max_i32 < 1_000_000:
        return "int8"
    return None


class PEParser:
    """Minimal read-only PE32+ (x86_64) parser with zero external dependencies."""

    IMAGE_FILE_MACHINE_AMD64 = 0x8664
    PE32_PLUS_MAGIC = 0x20B
    RT_RCDATA = 10

    def __init__(self, data: bytes) -> None:
        self.data = data
        self.sections: List[PESection] = []
        self.rsrc_dir_rva: int = 0
        self.rsrc_dir_size: int = 0
        self.machine: int = 0
        self.image_base: int = 0

    def is_valid_pe(self) -> bool:
        if len(self.data) < 0x40 or self.data[0:2] != b"MZ":
            return False
        pe_off = struct.unpack_from("<I", self.data, 0x3C)[0]
        if pe_off + 24 > len(self.data):
            return False
        return self.data[pe_off:pe_off + 4] == b"PE\x00\x00"

    def rva_to_offset(self, rva: int) -> Optional[int]:
        for sec in self.sections:
            span = max(sec.virtual_size, sec.raw_size)
            if sec.virtual_addr <= rva < sec.virtual_addr + span:
                off = sec.raw_ptr + (rva - sec.virtual_addr)
                if 0 <= off <= len(self.data):
                    return off
        return None

    def offset_to_rva(self, file_off: int) -> Optional[int]:
        for sec in self.sections:
            if sec.raw_ptr <= file_off < sec.raw_ptr + sec.raw_size:
                return sec.virtual_addr + (file_off - sec.raw_ptr)
        return None

    def section_for_rva(self, rva: int) -> Optional[PESection]:
        for sec in self.sections:
            span = max(sec.virtual_size, sec.raw_size)
            if sec.virtual_addr <= rva < sec.virtual_addr + span:
                return sec
        return None

    def parse(self) -> PEInfo:
        if not self.is_valid_pe():
            return PEInfo(
                is_pe=False,
                machine=0,
                sections=[],
                rtti_providers=[],
                dxbc_offsets=[],
                rcdata_blobs=[],
                candidate_init_blobs=[],
            )

        pe_off = struct.unpack_from("<I", self.data, 0x3C)[0]
        machine, num_sections, _, _, _, opt_size, _ = struct.unpack_from(
            "<HHIIIHH", self.data, pe_off + 4
        )
        self.machine = machine
        opt_off = pe_off + 24
        if opt_off + opt_size > len(self.data):
            raise ValueError("Truncated PE optional header")

        magic = struct.unpack_from("<H", self.data, opt_off)[0]
        if magic == self.PE32_PLUS_MAGIC:
            if opt_size >= 32:
                self.image_base = struct.unpack_from("<Q", self.data, opt_off + 24)[0]
            if opt_size >= 112 + 3 * 8:
                # DataDirectory starts at offset 112 in PE32+ Optional Header.
                # Entry 2 = Resource Directory Table.
                num_rva = struct.unpack_from("<I", self.data, opt_off + 108)[0]
                if num_rva > 2:
                    self.rsrc_dir_rva, self.rsrc_dir_size = struct.unpack_from(
                        "<II", self.data, opt_off + 112 + 2 * 8
                    )

        sec_off = opt_off + opt_size
        self.sections = []
        for i in range(num_sections):
            entry_off = sec_off + i * 40
            if entry_off + 40 > len(self.data):
                break
            raw_name, vsize, vaddr, rsize, rptr, _, _, _, _, chars = struct.unpack_from(
                "<8sIIIIIIHHI", self.data, entry_off
            )
            name = raw_name.split(b"\x00", 1)[0].decode("ascii", errors="replace")
            self.sections.append(PESection(name, vsize, vaddr, rsize, rptr, chars))

        rtti_providers = self._scan_rtti_providers()
        dxbc_offsets = self._scan_dxbc_containers()
        fxzf_spirv_offsets = self._scan_fxzf_spirv_containers()
        rcdata_blobs = self._walk_rcdata()
        discovered_models = self._discover_real_fsr4_models()
        candidates = self._find_candidate_initializer_blobs(rcdata_blobs, discovered_models)

        return PEInfo(
            is_pe=True,
            machine=machine,
            sections=self.sections,
            rtti_providers=rtti_providers,
            dxbc_offsets=dxbc_offsets,
            rcdata_blobs=rcdata_blobs,
            candidate_init_blobs=candidates,
            image_base=self.image_base,
            fxzf_spirv_offsets=fxzf_spirv_offsets,
            discovered_models=discovered_models,
        )

    def _scan_rtti_providers(self) -> List[str]:
        found: List[str] = []
        for variant, cls_name in RTTI_PROVIDER_CLASSES:
            # MSVC RTTI TypeDescriptor mangles class names as ".?AV<name>@@"
            needle_rtti = f".?AV{cls_name}@@".encode("ascii")
            needle_plain = cls_name.encode("ascii")
            if needle_rtti in self.data or needle_plain in self.data:
                found.append(variant)
        return found

    def _scan_dxbc_containers(self) -> List[Tuple[int, int]]:
        """Locate embedded DXBC/DXIL containers in PE sections."""
        results: List[Tuple[int, int]] = []
        pos = 0
        n = len(self.data)
        while True:
            idx = self.data.find(b"DXBC", pos)
            if idx == -1 or idx + 32 > n:
                break
            # DXBC header: 4B magic, 16B checksum, 4B version (1), 4B total_size, 4B chunk_count
            version, total_size, chunk_count = struct.unpack_from("<III", self.data, idx + 20)
            if version == 1 and 32 <= total_size <= n - idx and 1 <= chunk_count <= 64:
                results.append((idx, total_size))
                pos = idx + total_size
            else:
                pos = idx + 4
        return results

    def _scan_fxzf_spirv_containers(self) -> List[Tuple[int, int]]:
        """Locate embedded FXZF zlib-compressed SPIR-V containers (FidelityFX Vulkan DLLs)."""
        results: List[Tuple[int, int]] = []
        pos = 0
        n = len(self.data)
        while True:
            idx = self.data.find(b"FXZF", pos)
            if idx == -1 or idx + 10 > n:
                break
            uncomp_sz = struct.unpack_from("<I", self.data, idx + 4)[0]
            cmf, flg = self.data[idx + 8], self.data[idx + 9]
            if (
                40 <= uncomp_sz <= 16 * 1024 * 1024
                and (uncomp_sz % 4) == 0
                and (cmf & 0x0F) == 8
                and ((cmf * 256 + flg) % 31) == 0
            ):
                results.append((idx, uncomp_sz))
            pos = idx + 4
        return results

    def _extract_case_blob_ref(self, case_off: int) -> Optional[Tuple[int, int]]:
        """Parse one preset switch arm in .text to extract (blob_file_offset, blob_size)."""
        n = len(self.data)

        def scan_block(start_off: int, limit: int = 96) -> Tuple[Optional[int], Optional[int], Optional[int]]:
            blob_off: Optional[int] = None
            blob_sz: Optional[int] = None
            jump_target: Optional[int] = None
            end_off = min(start_off + limit, n)
            p = start_off
            while p < end_off:
                b0 = self.data[p]
                # Stop at function return or padding
                if b0 in (0xC3, 0xCC):
                    break
                # lea r64, [rip + rel32]: 48/4C 8D modrm(mod=0,rm=5) rel32
                if p + 7 <= end_off and b0 in (0x48, 0x4C) and self.data[p + 1] == 0x8D:
                    modrm = self.data[p + 2]
                    if (modrm & 0xC7) == 0x05:
                        rel32 = struct.unpack_from("<i", self.data, p + 3)[0]
                        cur_rva = self.offset_to_rva(p)
                        if cur_rva is not None:
                            target_rva = (cur_rva + 7 + rel32) & 0xFFFFFFFF
                            sec = self.section_for_rva(target_rva)
                            # Must reference non-executable data section (.rdata/.data)
                            if sec is not None and not (sec.characteristics & 0x20000000):
                                t_off = self.rva_to_offset(target_rva)
                                if t_off is not None and blob_off is None:
                                    blob_off = t_off
                        p += 7
                        continue
                # mov reg, imm32 (optional REX 41/48/49 + B8..BF + imm32)
                if p + 5 <= end_off and 0xB8 <= b0 <= 0xBF:
                    imm = struct.unpack_from("<I", self.data, p + 1)[0]
                    if imm in REAL_FSR4_KNOWN_BLOB_SIZES:
                        blob_sz = imm
                        p += 5
                        continue
                if p + 6 <= end_off and b0 in (0x41, 0x48, 0x49) and 0xB8 <= self.data[p + 1] <= 0xBF:
                    imm = struct.unpack_from("<I", self.data, p + 2)[0]
                    if imm in REAL_FSR4_KNOWN_BLOB_SIZES:
                        blob_sz = imm
                        p += 6
                        continue
                # mov r/m, imm32 (optional REX + C7 modrm ... imm32)
                if p + 6 <= end_off and (b0 == 0xC7 or (0x40 <= b0 <= 0x4F and self.data[p + 1] == 0xC7)):
                    op_pos = p if b0 == 0xC7 else p + 1
                    if op_pos + 2 < end_off:
                        modrm = self.data[op_pos + 1]
                        if (modrm & 0x38) == 0:
                            mod = (modrm >> 6) & 3
                            rm = modrm & 7
                            imm_pos = op_pos + 2
                            if mod != 3 and rm == 4:
                                imm_pos += 1  # SIB
                            if mod == 0 and rm == 5:
                                imm_pos += 4  # RIP-relative disp32
                            elif mod == 1:
                                imm_pos += 1  # disp8
                            elif mod == 2:
                                imm_pos += 4  # disp32
                            if imm_pos + 4 <= end_off:
                                imm = struct.unpack_from("<I", self.data, imm_pos)[0]
                                if imm in REAL_FSR4_KNOWN_BLOB_SIZES:
                                    blob_sz = imm
                                    p = imm_pos + 4
                                    continue
                # Record first short/near unconditional jmp in case size or pointer is tail-merged
                if b0 == 0xEB and p + 2 <= end_off and jump_target is None:
                    rel8 = struct.unpack_from("<b", self.data, p + 1)[0]
                    jump_target = p + 2 + rel8
                    break
                if b0 == 0xE9 and p + 5 <= end_off and jump_target is None:
                    rel32 = struct.unpack_from("<i", self.data, p + 1)[0]
                    jump_target = p + 5 + rel32
                    break
                p += 1
            return blob_off, blob_sz, jump_target

        blob_off, blob_sz, jmp_off = scan_block(case_off)
        if (blob_off is None or blob_sz is None) and jmp_off is not None and 0 <= jmp_off < n:
            b2, s2, _ = scan_block(jmp_off, limit=64)
            if blob_off is None:
                blob_off = b2
            if blob_sz is None:
                blob_sz = s2

        if blob_off is None or blob_sz is None:
            return None
        if blob_off + blob_sz > n:
            return None
        if _validate_real_fsr4_blob_signature(self.data[blob_off:blob_off + blob_sz]) is None:
            return None
        return (blob_off, blob_sz)

    def _parse_preset_switch_at(self, start_off: int, max_scan: int = 256) -> Optional[Dict[int, Tuple[int, int]]]:
        """Parse an MSVC x64 6-preset jump table (`cmp reg, 5` -> 6-entry RVA table) near `start_off`."""
        n = len(self.data)
        end_off = min(start_off + max_scan, n)
        p = start_off
        while p + 3 <= end_off:
            # cmp reg32, 5: 83 F8..FF 05
            if self.data[p] == 0x83 and 0xF8 <= self.data[p + 1] <= 0xFF and self.data[p + 2] == 0x05:
                # Look ahead up to 64 bytes for `mov r32, [base + idx*4 + disp32]` followed by `jmp *reg`
                w_end = min(p + 64, n)
                q = p + 3
                while q + 7 <= w_end:
                    b = self.data[q]
                    if b == 0x8B:
                        modrm = self.data[q + 1]
                        sib = self.data[q + 2]
                        if (modrm & 0xC7) == 0x84 and (sib >> 6) == 2:
                            jt_rva = struct.unpack_from("<I", self.data, q + 3)[0]
                            # Confirm an indirect `jmp reg` (`FF E0..E7`) appears shortly after
                            jmp_win = self.data[q + 7:min(q + 28, n)]
                            has_ind_jmp = any(
                                jmp_win[k] == 0xFF and 0xE0 <= jmp_win[k + 1] <= 0xE7
                                for k in range(len(jmp_win) - 1)
                            )
                            if has_ind_jmp:
                                jt_off = self.rva_to_offset(jt_rva)
                                if jt_off is not None and jt_off + 24 <= n:
                                    case_rvas = struct.unpack_from("<6I", self.data, jt_off)
                                    presets: Dict[int, Tuple[int, int]] = {}
                                    ok = True
                                    for preset_idx, c_rva in enumerate(case_rvas):
                                        c_off = self.rva_to_offset(c_rva)
                                        if c_off is None:
                                            ok = False
                                            break
                                        ref = self._extract_case_blob_ref(c_off)
                                        if ref is None:
                                            ok = False
                                            break
                                        presets[preset_idx] = ref
                                    if ok and len(presets) == 6:
                                        return presets
                    q += 1
            p += 1
        return None

    def _discover_rtti_vtable_models(self) -> List[DiscoveredFSR4Model]:
        """Resolve FidelityFX SDK 2.x Fsr4*UpscalerModel vtables via MSVC x64 RTTI."""
        if self.image_base == 0:
            return []
        rdata_secs = [s for s in self.sections if not (s.characteristics & 0x20000000) and s.raw_size > 0]
        if not rdata_secs:
            return []

        found: List[DiscoveredFSR4Model] = []
        n = len(self.data)
        for provider, cls_name in RTTI_MODEL_CLASSES:
            needle = f".?AV{cls_name}@@\x00".encode("ascii")
            name_off = self.data.find(needle)
            if name_off == -1:
                continue
            name_rva = self.offset_to_rva(name_off)
            if name_rva is None or name_rva < 16:
                continue
            td_rva = name_rva - 16
            col_pat = struct.pack("<IIII", 1, 0, 0, td_rva)

            resolved = False
            for sec in rdata_secs:
                sec_start = sec.raw_ptr
                sec_end = min(sec.raw_ptr + sec.raw_size, n)
                pos = sec_start
                while True:
                    col_off = self.data.find(col_pat, pos, sec_end)
                    if col_off == -1 or col_off + 24 > sec_end:
                        break
                    pos = col_off + 4
                    col_rva = self.offset_to_rva(col_off)
                    if col_rva is None:
                        continue
                    self_rva = struct.unpack_from("<I", self.data, col_off + 20)[0]
                    if self_rva != col_rva:
                        continue
                    # Locate vtable meta-pointer (QWORD image_base + col_rva)
                    col_va_bytes = struct.pack("<Q", self.image_base + col_rva)
                    for vsec in rdata_secs:
                        vs = vsec.raw_ptr
                        ve = min(vsec.raw_ptr + vsec.raw_size, n)
                        vp = vs
                        while True:
                            meta_off = self.data.find(col_va_bytes, vp, ve)
                            if meta_off == -1 or meta_off + 24 > ve:
                                break
                            vp = meta_off + 8
                            # vtable[1] is GetInitializers(uint32_t preset)
                            v1_va = struct.unpack_from("<Q", self.data, meta_off + 16)[0]
                            if v1_va <= self.image_base:
                                continue
                            v1_off = self.rva_to_offset(v1_va - self.image_base)
                            if v1_off is None:
                                continue
                            presets = self._parse_preset_switch_at(v1_off, max_scan=256)
                            if presets is not None:
                                found.append(
                                    DiscoveredFSR4Model(
                                        provider=provider,
                                        method="rtti_vtable",
                                        model_class=cls_name,
                                        preset_blobs=presets,
                                    )
                                )
                                resolved = True
                                break
                        if resolved:
                            break
                    if resolved:
                        break
                if resolved:
                    break
        return found

    def _discover_text_switch_models(
        self, existing: List[DiscoveredFSR4Model]
    ) -> List[DiscoveredFSR4Model]:
        """Fallback `.text` 6-preset switch scanner (supports amdxcffx64.dll and stripped DLLs)."""
        seen_sets = {tuple(sorted(m.preset_blobs.items())) for m in existing}
        text_secs = [s for s in self.sections if (s.characteristics & 0x20000000) and s.raw_size > 0]
        if not text_secs:
            return []

        found: List[DiscoveredFSR4Model] = []
        n = len(self.data)
        for sec in text_secs:
            sec_start = sec.raw_ptr
            sec_end = min(sec.raw_ptr + sec.raw_size, n)
            pos = sec_start
            while pos + 3 <= sec_end:
                idx = self.data.find(b"\x83", pos, sec_end)
                if idx == -1 or idx + 3 > sec_end:
                    break
                pos = idx + 1
                if 0xF8 <= self.data[idx + 1] <= 0xFF and self.data[idx + 2] == 0x05:
                    presets = self._parse_preset_switch_at(idx, max_scan=16)
                    if presets is None:
                        continue
                    sig = tuple(sorted(presets.items()))
                    if sig in seen_sets:
                        continue
                    p0_off, p0_sz = presets[0]
                    provider = _validate_real_fsr4_blob_signature(self.data[p0_off:p0_off + p0_sz])
                    if provider is None:
                        continue
                    seen_sets.add(sig)
                    found.append(
                        DiscoveredFSR4Model(
                            provider=provider,
                            method="text_switch",
                            model_class="",
                            preset_blobs=presets,
                        )
                    )
        return found

    def _discover_real_fsr4_models(self) -> List[DiscoveredFSR4Model]:
        models = self._discover_rtti_vtable_models()
        models.extend(self._discover_text_switch_models(models))
        return models

    def _walk_rcdata(self) -> List[PEResourceBlob]:
        if self.rsrc_dir_rva == 0 or self.rsrc_dir_size == 0:
            return []
        rsrc_base = self.rva_to_offset(self.rsrc_dir_rva)
        if rsrc_base is None:
            return []
        blobs: List[PEResourceBlob] = []

        def read_dir(dir_rel: int, depth: int, path: List[Any]) -> None:
            if depth > 3:
                return
            off = rsrc_base + dir_rel
            if off + 16 > len(self.data):
                return
            _, _, _, _, n_named, n_id = struct.unpack_from("<IIHHHH", self.data, off)
            total = n_named + n_id
            for i in range(total):
                e_off = off + 16 + i * 8
                if e_off + 8 > len(self.data):
                    break
                name_or_id, data_or_sub = struct.unpack_from("<II", self.data, e_off)
                if name_or_id & 0x80000000:
                    str_off = rsrc_base + (name_or_id & 0x7FFFFFFF)
                    if str_off + 2 <= len(self.data):
                        slen = struct.unpack_from("<H", self.data, str_off)[0]
                        raw_u16 = self.data[str_off + 2:str_off + 2 + slen * 2]
                        key: Any = raw_u16.decode("utf-16le", errors="replace")
                    else:
                        key = f"name_{name_or_id & 0x7FFFFFFF}"
                else:
                    key = name_or_id

                if data_or_sub & 0x80000000:
                    read_dir(data_or_sub & 0x7FFFFFFF, depth + 1, path + [key])
                else:
                    de_off = rsrc_base + data_or_sub
                    if de_off + 16 > len(self.data):
                        continue
                    data_rva, data_size, _, _ = struct.unpack_from("<IIII", self.data, de_off)
                    file_off = self.rva_to_offset(data_rva)
                    if file_off is None or file_off + data_size > len(self.data):
                        continue
                    res_type = path[0] if len(path) >= 1 else None
                    res_name = path[1] if len(path) >= 2 else key
                    lang_id = key if isinstance(key, int) else 0
                    if res_type == self.RT_RCDATA or (isinstance(res_type, str) and "FSR4" in res_type.upper()):
                        blobs.append(
                            PEResourceBlob(
                                res_type=res_type,
                                res_name=res_name,
                                lang_id=lang_id,
                                rva=data_rva,
                                file_offset=file_off,
                                size=data_size,
                                data=self.data[file_off:file_off + data_size],
                            )
                        )

        read_dir(0, 0, [])
        return blobs

    def _find_candidate_initializer_blobs(
        self,
        rcdata_blobs: List[PEResourceBlob],
        discovered_models: Sequence[DiscoveredFSR4Model] = (),
    ) -> List[Tuple[str, int, int]]:
        """Identify structured FSR4WPK1 packs or discovered real FSR 4.1 initializer blobs."""
        candidates: List[Tuple[str, int, int]] = []
        # 1. Dynamically discovered real FSR 4.1 InitializerBuffer blobs in .rdata
        seen_real: set[Tuple[str, int, int]] = set()
        for m in discovered_models:
            for preset_idx, (off, sz) in sorted(m.preset_blobs.items()):
                key = (m.provider, off, sz)
                if key not in seen_real:
                    seen_real.add(key)
                    candidates.append((f"fsr4:{m.provider}:p{preset_idx}", off, sz))

        # 2. Explicit FSR4WPK1 packs inside RCDATA or any section
        for blob in rcdata_blobs:
            if blob.data.startswith(FSR4_PACK_MAGIC):
                candidates.append((f"rsrc:{blob.res_name}", blob.file_offset, blob.size))
            elif 65536 <= blob.size <= 524288:
                candidates.append((f"rsrc_raw:{blob.res_name}", blob.file_offset, blob.size))

        # 3. Direct scan for FSR4WPK1 inside .rdata / .data
        for sec in self.sections:
            if sec.raw_size == 0 or sec.raw_ptr + sec.raw_size > len(self.data):
                continue
            sec_bytes = self.data[sec.raw_ptr:sec.raw_ptr + sec.raw_size]
            pos = 0
            while True:
                idx = sec_bytes.find(FSR4_PACK_MAGIC, pos)
                if idx == -1:
                    break
                abs_off = sec.raw_ptr + idx
                if abs_off + 24 <= len(self.data):
                    _, _, total_len = struct.unpack_from("<8sII", self.data, abs_off)
                    if 24 <= total_len <= len(self.data) - abs_off:
                        candidates.append((f"section:{sec.name}", abs_off, total_len))
                        pos = idx + total_len
                        continue
                pos = idx + 8
        return candidates


# ---------------------------------------------------------------------------
# Structured FSR4 Weight Pack (FSR4WPK1) & Schema-Driven Raw Initializer Reader
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class ExtractedTensor:
    name: str
    dtype_code: int
    shape: Tuple[int, ...]
    raw_quant: bytes
    scales: Optional[np.ndarray]
    zero_points: Optional[np.ndarray]
    fp16: np.ndarray  # Dequantized finite IEEE FP16 in canonical OIHW / [Cout] layout


@dataclasses.dataclass
class ExtractedLayerSpec:
    id: str
    role: str  # stem_down2x2, convnext_block, fasternet_block, down2x2, up2x2, skip_fuse, head_up2x2
    scale: int  # 1 (H/2), 2 (H/4), 3 (H/8)
    activation: str  # "none", "relu", "gelu", "silu", "leaky_relu"
    weights_name: str
    bias_name: Optional[str] = None
    extra: Dict[str, Any] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass
class ExtractedModel:
    source_path: str
    dll_sha256: str
    model_variant: str
    preset: int
    in_channels: int
    out_channels: int
    c1: int
    c2: int
    c3: int
    n1: int
    n2: int
    n3: int
    pconv_ratio: float
    skip_mode: str  # "concat" or "add"
    activation: str  # "gelu", "silu", "relu"
    tensors: Dict[str, ExtractedTensor]
    rtti_providers: List[str]
    dxbc_count: int
    fxzf_spirv_count: int = 0
    stem_activation: Optional[str] = None  # None -> legacy (same as activation); "none" for real FSR 4.1
    scale1_block_type: str = "dw3x3"  # "dw3x3" (legacy) or "dense3x3" (real FSR 4.1)
    scale2_block_type: str = "slice_pconv"  # "slice_pconv" (legacy) or "partial_conv" (real FSR 4.1)
    scale3_block_type: str = "slice_pconv"  # "slice_pconv" (legacy) or "grouped_partial_conv" (real FSR 4.1)
    scale3_pconv_groups: int = 1
    arch_version: str = "synthetic"  # "fsr4_v07_full", "fsr4_v07_lite", or "synthetic"


def pack_fsr4_weight_container(
    metadata: Dict[str, Any],
    tensors: Sequence[Tuple[str, int, Sequence[int], bytes, Optional[np.ndarray], Optional[np.ndarray]]],
) -> bytes:
    """Serialize a structured FSR4WPK1 binary container (used by tests & schema converters).

    Binary layout:
      [0..8)   magic = b"FSR4WPK1"
      [8..12)  version = uint32 LE (1)
      [12..16) total_bytes = uint32 LE
      [16..20) header_json_len = uint32 LE
      [20..24) flags = uint32 LE (0)
      [24..24+header_json_len) UTF-8 JSON manifest with tensor offsets relative to payload start
      [aligned to 16B] payload bytes
    """
    payload = bytearray()
    entries = []
    for name, dtype_code, shape, raw_bytes, scales, zps in tensors:
        # Align each chunk to 16 bytes
        if len(payload) % 16:
            payload.extend(b"\x00" * (16 - (len(payload) % 16)))
        data_off = len(payload)
        payload.extend(raw_bytes)
        data_len = len(raw_bytes)

        scale_off = -1
        scale_len = 0
        if scales is not None:
            if len(payload) % 16:
                payload.extend(b"\x00" * (16 - (len(payload) % 16)))
            sc_bytes = np.asarray(scales, dtype="<f4").tobytes()
            scale_off = len(payload)
            scale_len = len(sc_bytes)
            payload.extend(sc_bytes)

        zp_off = -1
        zp_len = 0
        if zps is not None:
            if len(payload) % 16:
                payload.extend(b"\x00" * (16 - (len(payload) % 16)))
            zp_bytes = np.asarray(zps, dtype="<f4").tobytes()
            zp_off = len(payload)
            zp_len = len(zp_bytes)
            payload.extend(zp_bytes)

        entries.append(
            {
                "name": name,
                "dtype": dtype_code,
                "shape": [int(d) for d in shape],
                "data_offset": data_off,
                "data_size": data_len,
                "scale_offset": scale_off,
                "scale_size": scale_len,
                "zp_offset": zp_off,
                "zp_size": zp_len,
            }
        )

    manifest = {"metadata": metadata, "tensors": entries}
    header_bytes = json.dumps(manifest, separators=(",", ":"), sort_keys=True).encode("utf-8")
    pad_hdr = (- (24 + len(header_bytes))) % 16
    payload_start = 24 + len(header_bytes) + pad_hdr
    total_bytes = payload_start + len(payload)

    out = bytearray()
    out.extend(
        struct.pack(
            "<8sIIII",
            FSR4_PACK_MAGIC,
            FSR4_PACK_VERSION,
            total_bytes,
            len(header_bytes),
            0,
        )
    )
    out.extend(header_bytes)
    out.extend(b"\x00" * pad_hdr)
    out.extend(payload)
    assert len(out) == total_bytes
    return bytes(out)


def parse_fsr4_weight_container(
    blob: bytes,
    source_path: str,
    dll_sha256: str,
    rtti_providers: List[str],
    dxbc_count: int,
) -> ExtractedModel:
    """Parse an FSR4WPK1 container in memory and dequantize all tensors to FP16."""
    if len(blob) < 24 or blob[:8] != FSR4_PACK_MAGIC:
        raise ValueError("Invalid FSR4WPK1 container magic")
    version, total_bytes, hdr_len, _flags = struct.unpack_from("<IIII", blob, 8)
    if version != FSR4_PACK_VERSION:
        raise ValueError(f"Unsupported FSR4WPK1 version {version}")
    if total_bytes > len(blob) or 24 + hdr_len > total_bytes:
        raise ValueError(f"Truncated FSR4WPK1 container: total={total_bytes}, avail={len(blob)}")

    manifest = json.loads(blob[24:24 + hdr_len].decode("utf-8"))
    pad_hdr = (-(24 + hdr_len)) % 16
    payload_base = 24 + hdr_len + pad_hdr
    payload = blob[payload_base:total_bytes]

    meta = manifest.get("metadata", {})
    tensors: Dict[str, ExtractedTensor] = {}
    for entry in manifest["tensors"]:
        name = entry["name"]
        dtype_code = int(entry["dtype"])
        shape = tuple(int(d) for d in entry["shape"])
        d_off = int(entry["data_offset"])
        d_sz = int(entry["data_size"])
        raw = payload[d_off:d_off + d_sz]
        if len(raw) != d_sz:
            raise ValueError(f"Tensor '{name}' truncated in payload")

        scales = None
        if entry.get("scale_offset", -1) >= 0 and entry.get("scale_size", 0) > 0:
            s_off = int(entry["scale_offset"])
            s_sz = int(entry["scale_size"])
            scales = np.frombuffer(payload[s_off:s_off + s_sz], dtype="<f4").copy()

        zps = None
        if entry.get("zp_offset", -1) >= 0 and entry.get("zp_size", 0) > 0:
            z_off = int(entry["zp_offset"])
            z_sz = int(entry["zp_size"])
            zps = np.frombuffer(payload[z_off:z_off + z_sz], dtype="<f4").copy()

        fp16 = dequantize_tensor_to_fp16(raw, dtype_code, shape, scales, zps)
        tensors[name] = ExtractedTensor(
            name=name,
            dtype_code=dtype_code,
            shape=shape,
            raw_quant=raw,
            scales=scales,
            zero_points=zps,
            fp16=fp16,
        )

    return ExtractedModel(
        source_path=source_path,
        dll_sha256=dll_sha256,
        model_variant=str(meta.get("model_variant", "fp8")),
        preset=int(meta.get("preset", 1)),
        in_channels=int(meta.get("in_channels", 7)),
        out_channels=int(meta.get("out_channels", 8)),
        c1=int(meta.get("c1", 16)),
        c2=int(meta.get("c2", 32)),
        c3=int(meta.get("c3", 64)),
        n1=int(meta.get("n1", 2)),
        n2=int(meta.get("n2", 2)),
        n3=int(meta.get("n3", 2)),
        pconv_ratio=float(meta.get("pconv_ratio", 0.25)),
        skip_mode=str(meta.get("skip_mode", "concat")),
        activation=str(meta.get("activation", "gelu")),
        tensors=tensors,
        rtti_providers=rtti_providers,
        dxbc_count=dxbc_count,
    )


def parse_raw_initializer_with_schema(
    blob: bytes,
    schema: Dict[str, Any],
    source_path: str,
    dll_sha256: str,
    rtti_providers: List[str],
    dxbc_count: int,
) -> ExtractedModel:
    """Parse a raw t18 / initializers.bin blob using a declarative JSON offset schema.

    Schema format (zero proprietary weights stored in schema):
      {
        "model_variant": "int8",
        "preset": 1,
        "in_channels": 7, "out_channels": 8,
        "c1": 16, "c2": 32, "c3": 64, "n1": 2, "n2": 2, "n3": 2,
        "pconv_ratio": 0.25, "skip_mode": "concat", "activation": "gelu",
        "base_offset": 0,
        "tensors": [
          {
            "name": "stem.weight",
            "dtype": "F8_E4M3" | "I8" | "F16" | "F32" | "I32",
            "shape": [16, 7, 2, 2],
            "layout": "OIHW" | "OHWI",
            "offset": 0,
            "scale_offset": 448,
            "scale_count": 16,
            "scale_dtype": "F32"
          }
        ]
      }
    """
    dtype_str_to_code = {v: k for k, v in DTYPE_NAMES.items()}
    base_off = int(schema.get("base_offset", 0))
    tensors: Dict[str, ExtractedTensor] = {}

    for entry in schema["tensors"]:
        name = entry["name"]
        dtype_str = entry["dtype"].upper()
        if dtype_str not in dtype_str_to_code:
            raise ValueError(f"Schema tensor '{name}': unknown dtype '{dtype_str}'")
        dtype_code = dtype_str_to_code[dtype_str]
        shape = tuple(int(d) for d in entry["shape"])
        elem_size = DTYPE_ITEMSIZE[dtype_code]
        nbytes = int(np.prod(shape)) * elem_size
        off = base_off + int(entry["offset"])
        if off < 0 or off + nbytes > len(blob):
            raise ValueError(
                f"Schema tensor '{name}' range [{off}, {off + nbytes}) exceeds blob size {len(blob)}"
            )
        raw = blob[off:off + nbytes]

        scales = None
        if "scale_offset" in entry and entry["scale_offset"] is not None:
            sc_off = base_off + int(entry["scale_offset"])
            sc_cnt = int(entry.get("scale_count", 1))
            sc_dt = entry.get("scale_dtype", "F32").upper()
            np_dt = "<f2" if sc_dt == "F16" else "<f4"
            sc_bytes = sc_cnt * (2 if sc_dt == "F16" else 4)
            scales = np.frombuffer(blob[sc_off:sc_off + sc_bytes], dtype=np_dt).astype(np.float32)
        elif "scale_value" in entry and entry["scale_value"] is not None:
            scales = np.array([float(entry["scale_value"])], dtype=np.float32)

        zps = None
        if "zp_offset" in entry and entry["zp_offset"] is not None:
            zp_off = base_off + int(entry["zp_offset"])
            zp_cnt = int(entry.get("zp_count", 1))
            zps = np.frombuffer(blob[zp_off:zp_off + zp_cnt * 4], dtype="<f4").copy()

        layout = entry.get("layout", "OIHW").upper()
        if layout == "OHWI" and len(shape) == 4:
            ohwi_shape = (shape[0], shape[2], shape[3], shape[1])
            fp16 = dequantize_tensor_to_fp16(raw, dtype_code, ohwi_shape, scales, zps)
            fp16 = np.ascontiguousarray(np.transpose(fp16, (0, 3, 1, 2)))
        else:
            fp16 = dequantize_tensor_to_fp16(raw, dtype_code, shape, scales, zps)

        tensors[name] = ExtractedTensor(
            name=name,
            dtype_code=dtype_code,
            shape=tuple(fp16.shape),
            raw_quant=raw,
            scales=scales,
            zero_points=zps,
            fp16=fp16,
        )

    return ExtractedModel(
        source_path=source_path,
        dll_sha256=dll_sha256,
        model_variant=str(schema.get("model_variant", "int8")),
        preset=int(schema.get("preset", 1)),
        in_channels=int(schema.get("in_channels", 7)),
        out_channels=int(schema.get("out_channels", 8)),
        c1=int(schema.get("c1", 16)),
        c2=int(schema.get("c2", 32)),
        c3=int(schema.get("c3", 64)),
        n1=int(schema.get("n1", 2)),
        n2=int(schema.get("n2", 2)),
        n3=int(schema.get("n3", 2)),
        pconv_ratio=float(schema.get("pconv_ratio", 0.25)),
        skip_mode=str(schema.get("skip_mode", "concat")),
        activation=str(schema.get("activation", "gelu")),
        tensors=tensors,
        rtti_providers=rtti_providers,
        dxbc_count=dxbc_count,
    )


# ---------------------------------------------------------------------------
# Verified Real FSR 4.1 (fsr4_model_v07) InitializerBuffer Layouts & Parser
# ---------------------------------------------------------------------------

# Tuple layout: (layer_prefix, w_off, kh, kw, cout, cin_per_g, is_transpose, fp8_wmma_tiled, b_off)
RealLayerLayout = Tuple[str, int, int, int, int, int, bool, bool, int]

# Full 3-scale U-Net (38 quantized convs + FP16 stem = 39 convs, 124,872 params, 130,976B used).
# Identical byte offsets across FP8, INT8, and INT8 RDNA2 in FSR 4.1.0 and 4.1.2.
REAL_FSR4_FULL_LAYERS: Tuple[RealLayerLayout, ...] = (
    # pass1: Scale 1 Enc b0 (dense 3x3)
    ("enc1.b0.c3x3", 1152, 3, 3, 16, 16, False, True, 3456),
    ("enc1.b0.pw_expand", 3584, 1, 1, 32, 16, False, True, 4096),
    ("enc1.b0.pw_contract", 4224, 1, 1, 16, 32, False, True, 4736),
    # pass2: Scale 1 Enc b1 (dense 3x3 -> Skip1)
    ("enc1.b1.c3x3", 4864, 3, 3, 16, 16, False, True, 7168),
    ("enc1.b1.pw_expand", 7296, 1, 1, 32, 16, False, True, 7808),
    ("enc1.b1.pw_contract", 7936, 1, 1, 16, 32, False, True, 8448),
    # pass3: Down1->2 (Conv2x2 s=2)
    ("down12", 8576, 2, 2, 32, 16, False, True, 10624),
    # pass4: Scale 2 Enc b0 (PartialConv cp=16/32)
    ("enc2.b0.pconv", 10752, 3, 3, 16, 16, False, True, 13056),
    ("enc2.b0.pw_expand", 13184, 1, 1, 64, 32, False, True, 15232),
    ("enc2.b0.pw_contract", 15488, 1, 1, 32, 64, False, True, 17536),
    # pass5: Scale 2 Enc b1 (PartialConv cp=16/32 -> Skip2)
    ("enc2.b1.pconv", 17664, 3, 3, 16, 16, False, True, 19968),
    ("enc2.b1.pw_expand", 20096, 1, 1, 64, 32, False, True, 22144),
    ("enc2.b1.pw_contract", 22400, 1, 1, 32, 64, False, True, 24448),
    # pass6: Down2->3 (Conv2x2 s=2)
    ("down23", 24576, 2, 2, 64, 32, False, True, 32768),
    # pass7: Scale 3 Bottleneck b0 (Grouped PartialConv cp=32/64, groups=2)
    ("bottleneck.b0.gpconv", 33024, 3, 3, 32, 16, False, True, 37632),
    ("bottleneck.b0.pw_expand", 37760, 1, 1, 128, 64, False, True, 45952),
    ("bottleneck.b0.pw_contract", 46464, 1, 1, 64, 128, False, True, 54656),
    # pass8: Scale 3 Bottleneck b1
    ("bottleneck.b1.gpconv", 54912, 3, 3, 32, 16, False, True, 59520),
    ("bottleneck.b1.pw_expand", 59648, 1, 1, 128, 64, False, True, 67840),
    ("bottleneck.b1.pw_contract", 68352, 1, 1, 64, 128, False, True, 76544),
    # pass9: Scale 3 Bottleneck b2 + Up3->2 (ConvTranspose2x2 + Add(Skip2))
    ("bottleneck.b2.gpconv", 76800, 3, 3, 32, 16, False, True, 81408),
    ("bottleneck.b2.pw_expand", 81536, 1, 1, 128, 64, False, True, 89728),
    ("bottleneck.b2.pw_contract", 90240, 1, 1, 64, 128, False, True, 98432),
    ("up32", 98688, 2, 2, 32, 64, True, False, 106880),
    # pass10: Scale 2 Dec b0
    ("dec2.b0.pconv", 107008, 3, 3, 16, 16, False, True, 109312),
    ("dec2.b0.pw_expand", 109440, 1, 1, 64, 32, False, True, 111488),
    ("dec2.b0.pw_contract", 111744, 1, 1, 32, 64, False, True, 113792),
    # pass11: Scale 2 Dec b1 + Up2->1 (ConvTranspose2x2 + Add(Skip1))
    ("dec2.b1.pconv", 113920, 3, 3, 16, 16, False, True, 116224),
    ("dec2.b1.pw_expand", 116352, 1, 1, 64, 32, False, True, 118400),
    ("dec2.b1.pw_contract", 118656, 1, 1, 32, 64, False, True, 120704),
    ("up21", 120832, 2, 2, 16, 32, True, False, 122880),
    # pass12: Scale 1 Dec b0
    ("dec1.b0.c3x3", 123008, 3, 3, 16, 16, False, True, 125312),
    ("dec1.b0.pw_expand", 125440, 1, 1, 32, 16, False, True, 125952),
    ("dec1.b0.pw_contract", 126080, 1, 1, 16, 32, False, True, 126592),
    # postpass: Scale 1 Dec b1 + Head (flat layout even in FP8)
    ("dec1.b1.c3x3", 126720, 3, 3, 16, 16, False, False, 129024),
    ("dec1.b1.pw_expand", 129152, 1, 1, 32, 16, False, False, 129664),
    ("dec1.b1.pw_contract", 129792, 1, 1, 16, 32, False, False, 130304),
    ("head", 130432, 2, 2, 8, 16, True, False, 130944),
)

# Verified exact per-layer power-of-two quantization exponents (w_exp, b_exp):
#   real_w = q_w * 2^(-w_exp), real_b = q_b * 2^(-b_exp)
REAL_FSR4_FULL_INT8_EXPONENTS_P04: Tuple[Tuple[int, int], ...] = (
    # pass1 (enc1.b0)
    (7, 13), (7, 13), (7, 12),
    # pass2 (enc1.b1)
    (7, 13), (7, 12), (7, 12),
    # pass3 (down12)
    (8, 13),
    # pass4 (enc2.b0)
    (7, 13), (8, 14), (8, 14),
    # pass5 (enc2.b1)
    (7, 13), (8, 13), (8, 13),
    # pass6 (down23)
    (8, 13),
    # pass7 (bottleneck.b0)
    (7, 12), (7, 12), (7, 12),
    # pass8 (bottleneck.b1)
    (8, 13), (7, 11), (7, 12),
    # pass9 (bottleneck.b2 + up32)
    (8, 12), (7, 11), (7, 11), (9, 13),
    # pass10 (dec2.b0)
    (8, 12), (7, 11), (7, 11),
    # pass11 (dec2.b1 + up21)
    (8, 12), (8, 12), (8, 12), (9, 12),
    # pass12 (dec1.b0)
    (7, 12), (7, 12), (7, 11),
    # postpass (dec1.b1 + head)
    (7, 11), (7, 10), (7, 10), (7, 11),
)

REAL_FSR4_FULL_INT8_EXPONENTS_P5: Tuple[Tuple[int, int], ...] = (
    # pass1 (enc1.b0)
    (7, 13), (7, 13), (7, 12),
    # pass2 (enc1.b1)
    (7, 12), (7, 11), (7, 11),
    # pass3 (down12)
    (8, 13),
    # pass4 (enc2.b0)
    (7, 13), (8, 13), (8, 14),
    # pass5 (enc2.b1)
    (7, 13), (8, 13), (8, 13),
    # pass6 (down23)
    (8, 13),
    # pass7 (bottleneck.b0)
    (7, 12), (7, 12), (7, 12),
    # pass8 (bottleneck.b1)
    (8, 13), (7, 11), (7, 12),
    # pass9 (bottleneck.b2 + up32)
    (8, 12), (7, 11), (7, 11), (9, 13),
    # pass10 (dec2.b0)
    (7, 11), (8, 12), (8, 12),
    # pass11 (dec2.b1 + up21)
    (8, 12), (8, 12), (8, 12), (9, 13),
    # pass12 (dec1.b0)
    (7, 12), (7, 11), (7, 11),
    # postpass (dec1.b1 + head)
    (7, 11), (7, 11), (7, 10), (7, 11),
)

# Compact 2-scale U-Net (INT8 Lite / FSR4L-i8: 15 quantized convs + FP16 stem = 16 convs, 24,936 params).
REAL_FSR4_LITE_LAYERS: Tuple[RealLayerLayout, ...] = (
    # pass1: Scale 1 Enc b0 + Down1->2
    ("enc1.b0.c3x3", 1152, 3, 3, 16, 16, False, False, 3456),
    ("enc1.b0.pw_expand", 3584, 1, 1, 32, 16, False, False, 4096),
    ("enc1.b0.pw_contract", 4224, 1, 1, 16, 32, False, False, 4736),
    ("down12", 4864, 2, 2, 32, 16, False, False, 6912),
    # pass2: Scale 2 Bottleneck b0
    ("enc2.b0.pconv", 7040, 3, 3, 16, 16, False, False, 9344),
    ("enc2.b0.pw_expand", 9472, 1, 1, 64, 32, False, False, 11520),
    ("enc2.b0.pw_contract", 11776, 1, 1, 32, 64, False, False, 13824),
    # pass3: Scale 2 Bottleneck b1 + Up2->1 (+ Add(Skip1))
    ("enc2.b1.pconv", 13952, 3, 3, 16, 16, False, False, 16256),
    ("enc2.b1.pw_expand", 16384, 1, 1, 64, 32, False, False, 18432),
    ("enc2.b1.pw_contract", 18688, 1, 1, 32, 64, False, False, 20736),
    ("up21", 20864, 2, 2, 16, 32, True, False, 22912),
    # postpass: Scale 1 Dec b0 + Head
    ("dec1.b0.c3x3", 23040, 3, 3, 16, 16, False, False, 25344),
    ("dec1.b0.pw_expand", 25472, 1, 1, 32, 16, False, False, 25984),
    ("dec1.b0.pw_contract", 26112, 1, 1, 16, 32, False, False, 26624),
    ("head", 26752, 2, 2, 8, 16, True, False, 27264),
)

REAL_FSR4_LITE_INT8_EXPONENTS_P04: Tuple[Tuple[int, int], ...] = (
    (7, 13), (7, 12), (7, 11), (8, 13),
    (7, 13), (7, 12), (7, 11),
    (7, 12), (7, 11), (7, 11), (8, 13),
    (7, 12), (7, 11), (7, 10), (6, 10),
)

REAL_FSR4_LITE_INT8_EXPONENTS_P5: Tuple[Tuple[int, int], ...] = (
    (7, 13), (7, 13), (7, 11), (7, 12),
    (7, 13), (7, 12), (7, 11),
    (8, 13), (7, 11), (7, 11), (8, 12),
    (7, 11), (7, 11), (7, 10), (7, 10),
)


def untile_wmma_16x16_to_khkw_co_ci(
    arr_1d: np.ndarray, kh: int, kw: int, cout: int, cin_per_g: int
) -> np.ndarray:
    """Untile RDNA4 16x16 WMMA weight tile layout `[Cout/16, Cin/16, KH, KW, 16, 16]`
    to flat `[KH, KW, Cout, Cin_per_g]`."""
    if cout % 16 != 0 or cin_per_g % 16 != 0:
        raise ValueError(f"WMMA 16x16 untiling requires Cout({cout}), Cin({cin_per_g}) divisible by 16")
    ot = cout // 16
    it = cin_per_g // 16
    tiled = arr_1d.reshape(ot, it, kh, kw, 16, 16)
    return np.ascontiguousarray(tiled.transpose(2, 3, 0, 4, 1, 5).reshape(kh, kw, cout, cin_per_g))


def parse_real_fsr4_initializer_blob(
    blob: bytes,
    provider: str,
    preset: int,
    source_path: str,
    dll_sha256: str,
    rtti_providers: List[str],
    dxbc_count: int,
    fxzf_spirv_count: int = 0,
) -> ExtractedModel:
    """Parse a real FSR 4.1.0 / 4.1.2 InitializerBuffer blob directly in memory.

    Supports all four official providers (`fp8`, `int8`, `int8_rdna2`, `int8_lite`)
    and all six presets (`0..5`).
    """
    is_lite = provider == "int8_lite" or len(blob) in (REAL_FSR4_LITE_USED_SIZE, REAL_FSR4_LITE_ALLOC_SIZE)
    min_required = REAL_FSR4_LITE_USED_SIZE if is_lite else REAL_FSR4_FULL_USED_SIZE
    if len(blob) < min_required:
        raise ValueError(
            f"InitializerBuffer too small for '{provider}': got {len(blob)}B, need >= {min_required}B"
        )

    is_fp8 = provider == "fp8"
    layers = REAL_FSR4_LITE_LAYERS if is_lite else REAL_FSR4_FULL_LAYERS
    if is_lite:
        exponents = REAL_FSR4_LITE_INT8_EXPONENTS_P5 if preset == 5 else REAL_FSR4_LITE_INT8_EXPONENTS_P04
    else:
        exponents = REAL_FSR4_FULL_INT8_EXPONENTS_P5 if preset == 5 else REAL_FSR4_FULL_INT8_EXPONENTS_P04

    tensors: Dict[str, ExtractedTensor] = {}

    # 1. Stem: FP16 [KH=2, Cout=16, KW=2, Cin_pad=8] at [0..1024), FP32 [16] bias at [1024..1088)
    stem_pad_f16 = np.frombuffer(blob[0:1024], dtype="<f2").reshape(2, 16, 2, 8)
    if not np.all(np.isfinite(stem_pad_f16)):
        raise ValueError("Real FSR 4.1 stem.weight contains NaN/Inf")
    stem_oihw = np.ascontiguousarray(stem_pad_f16[:, :, :, :7].transpose(1, 3, 0, 2), dtype="<f2")
    tensors["stem.weight"] = ExtractedTensor(
        name="stem.weight",
        dtype_code=DTYPE_F16,
        shape=tuple(stem_oihw.shape),
        raw_quant=stem_oihw.tobytes(),
        scales=None,
        zero_points=None,
        fp16=stem_oihw,
    )
    stem_b_raw = blob[1024:1088]
    stem_b_f16 = dequantize_tensor_to_fp16(stem_b_raw, DTYPE_F32, (16,))
    tensors["stem.bias"] = ExtractedTensor(
        name="stem.bias",
        dtype_code=DTYPE_F32,
        shape=(16,),
        raw_quant=stem_b_raw,
        scales=None,
        zero_points=None,
        fp16=stem_b_f16,
    )

    # 2. All quantized U-Net convolutions and biases
    for (prefix, w_off, kh, kw, cout, cin_per_g, is_transpose, fp8_wmma_tiled, b_off), (w_exp, b_exp) in zip(
        layers, exponents
    ):
        n_w = kh * kw * cout * cin_per_g
        w_slice = blob[w_off:w_off + n_w]
        b_slice = blob[b_off:b_off + cout * 4]
        if len(w_slice) != n_w or len(b_slice) != cout * 4:
            raise ValueError(f"Truncated layer '{prefix}' in InitializerBuffer")

        if is_fp8:
            raw_u8 = np.frombuffer(w_slice, dtype=np.uint8)
            if fp8_wmma_tiled:
                grid_u8 = untile_wmma_16x16_to_khkw_co_ci(raw_u8, kh, kw, cout, cin_per_g)
            else:
                grid_u8 = raw_u8.reshape(kh, kw, cout, cin_per_g)
            # Canonical layout: [Cin, Cout, KH, KW] (IOHW) for ConvTranspose2x2, else [Cout, Cin, KH, KW] (OIHW)
            canon_u8 = np.ascontiguousarray(
                grid_u8.transpose(3, 2, 0, 1) if is_transpose else grid_u8.transpose(2, 3, 0, 1)
            )
            w_fp16 = dequantize_tensor_to_fp16(canon_u8.tobytes(), DTYPE_FP8_E4M3FN, tuple(canon_u8.shape))
            tensors[f"{prefix}.weight"] = ExtractedTensor(
                name=f"{prefix}.weight",
                dtype_code=DTYPE_FP8_E4M3FN,
                shape=tuple(canon_u8.shape),
                raw_quant=canon_u8.tobytes(),
                scales=None,
                zero_points=None,
                fp16=w_fp16,
            )
            b_fp16 = dequantize_tensor_to_fp16(b_slice, DTYPE_F32, (cout,))
            tensors[f"{prefix}.bias"] = ExtractedTensor(
                name=f"{prefix}.bias",
                dtype_code=DTYPE_F32,
                shape=(cout,),
                raw_quant=b_slice,
                scales=None,
                zero_points=None,
                fp16=b_fp16,
            )
        else:
            raw_i8 = np.frombuffer(w_slice, dtype=np.int8).reshape(kh, kw, cout, cin_per_g)
            canon_i8 = np.ascontiguousarray(
                raw_i8.transpose(3, 2, 0, 1) if is_transpose else raw_i8.transpose(2, 3, 0, 1)
            )
            w_scale = np.array([math.ldexp(1.0, -w_exp)], dtype=np.float32)
            w_fp16 = dequantize_tensor_to_fp16(
                canon_i8.tobytes(), DTYPE_INT8, tuple(canon_i8.shape), scales=w_scale
            )
            tensors[f"{prefix}.weight"] = ExtractedTensor(
                name=f"{prefix}.weight",
                dtype_code=DTYPE_INT8,
                shape=tuple(canon_i8.shape),
                raw_quant=canon_i8.tobytes(),
                scales=w_scale,
                zero_points=None,
                fp16=w_fp16,
            )
            b_scale = np.array([math.ldexp(1.0, -b_exp)], dtype=np.float32)
            b_fp16 = dequantize_tensor_to_fp16(b_slice, DTYPE_INT32, (cout,), scales=b_scale)
            tensors[f"{prefix}.bias"] = ExtractedTensor(
                name=f"{prefix}.bias",
                dtype_code=DTYPE_INT32,
                shape=(cout,),
                raw_quant=b_slice,
                scales=b_scale,
                zero_points=None,
                fp16=b_fp16,
            )

    if is_lite:
        return ExtractedModel(
            source_path=source_path,
            dll_sha256=dll_sha256,
            model_variant="int8_lite",
            preset=preset,
            in_channels=7,
            out_channels=8,
            c1=16,
            c2=32,
            c3=0,
            n1=1,
            n2=2,
            n3=0,
            pconv_ratio=0.5,
            skip_mode="add",
            activation="relu",
            tensors=tensors,
            rtti_providers=rtti_providers,
            dxbc_count=dxbc_count,
            fxzf_spirv_count=fxzf_spirv_count,
            stem_activation="none",
            scale1_block_type="dense3x3",
            scale2_block_type="partial_conv",
            scale3_block_type="grouped_partial_conv",
            scale3_pconv_groups=2,
            arch_version="fsr4_v07_lite",
        )

    return ExtractedModel(
        source_path=source_path,
        dll_sha256=dll_sha256,
        model_variant=provider,
        preset=preset,
        in_channels=7,
        out_channels=8,
        c1=16,
        c2=32,
        c3=64,
        n1=2,
        n2=2,
        n3=3,
        pconv_ratio=0.5,
        skip_mode="add",
        activation="relu",
        tensors=tensors,
        rtti_providers=rtti_providers,
        dxbc_count=dxbc_count,
        fxzf_spirv_count=fxzf_spirv_count,
        stem_activation="none",
        scale1_block_type="dense3x3",
        scale2_block_type="partial_conv",
        scale3_block_type="grouped_partial_conv",
        scale3_pconv_groups=2,
        arch_version="fsr4_v07_full",
    )


def build_synthetic_fsr4_model(
    model_variant: str = "fp8",
    preset: int = 1,
    seed: int = 42,
) -> ExtractedModel:
    """Build a deterministic random-weight FSR 4.1.x model with the exact real topology.

    Useful for VANE compiler development and ANE hardware benchmarking without
    supplying a local amdxcffx64.dll. Every tensor shape, convolution op, and
    dataflow edge matches the real 39-conv (full) or 16-conv (int8_lite) graph.
    """
    is_lite = model_variant == "int8_lite"
    arch_version = "fsr4_v07_lite" if is_lite else "fsr4_v07_full"
    variant_label = "int8_lite" if is_lite else (model_variant if model_variant != "auto" else "fp8")
    layers = REAL_FSR4_LITE_LAYERS if is_lite else REAL_FSR4_FULL_LAYERS
    dll_sha256 = hashlib.sha256(
        f"synthetic:{arch_version}:{variant_label}:p{preset}:seed{seed}".encode("utf-8")
    ).hexdigest()

    rng = np.random.default_rng(seed)
    tensors: Dict[str, ExtractedTensor] = {}

    # 1. Stem: [16, 7, 2, 2] FP16 + [16] bias
    stem_w = rng.normal(0.0, 0.05, size=(16, 7, 2, 2)).astype("<f2")
    stem_b = np.zeros((16,), dtype="<f2")
    tensors["stem.weight"] = ExtractedTensor(
        name="stem.weight",
        dtype_code=DTYPE_F16,
        shape=tuple(stem_w.shape),
        raw_quant=stem_w.tobytes(),
        scales=None,
        zero_points=None,
        fp16=stem_w,
    )
    tensors["stem.bias"] = ExtractedTensor(
        name="stem.bias",
        dtype_code=DTYPE_F16,
        shape=(16,),
        raw_quant=stem_b.tobytes(),
        scales=None,
        zero_points=None,
        fp16=stem_b,
    )

    # 2. All U-Net convs with well-scaled FP16 Xavier-like weights (finite, non-saturating)
    for prefix, _w_off, kh, kw, cout, cin_per_g, is_transpose, _wmma, _b_off in layers:
        shape = (cin_per_g, cout, kh, kw) if is_transpose else (cout, cin_per_g, kh, kw)
        std = float(0.25 / math.sqrt(max(1, cin_per_g * kh * kw)))
        w_fp16 = rng.normal(0.0, std, size=shape).astype("<f2")
        b_fp16 = rng.normal(0.0, 0.01, size=(cout,)).astype("<f2")
        tensors[f"{prefix}.weight"] = ExtractedTensor(
            name=f"{prefix}.weight",
            dtype_code=DTYPE_F16,
            shape=shape,
            raw_quant=w_fp16.tobytes(),
            scales=None,
            zero_points=None,
            fp16=w_fp16,
        )
        tensors[f"{prefix}.bias"] = ExtractedTensor(
            name=f"{prefix}.bias",
            dtype_code=DTYPE_F16,
            shape=(cout,),
            raw_quant=b_fp16.tobytes(),
            scales=None,
            zero_points=None,
            fp16=b_fp16,
        )

    return ExtractedModel(
        source_path=f"<synthetic:{arch_version}:seed={seed}>",
        dll_sha256=dll_sha256,
        model_variant=variant_label,
        preset=preset,
        in_channels=7,
        out_channels=8,
        c1=16,
        c2=32,
        c3=0 if is_lite else 64,
        n1=1 if is_lite else 2,
        n2=2,
        n3=0 if is_lite else 3,
        pconv_ratio=0.5,
        skip_mode="add",
        activation="relu",
        tensors=tensors,
        rtti_providers=[],
        dxbc_count=0,
        fxzf_spirv_count=0,
        stem_activation="none",
        scale1_block_type="dense3x3",
        scale2_block_type="partial_conv",
        scale3_block_type="grouped_partial_conv",
        scale3_pconv_groups=2,
        arch_version=arch_version,
    )


def validate_and_summarize_weights(model: ExtractedModel) -> Dict[str, Any]:
    """Verify every extracted FP16 tensor is finite with sensible weight/bias statistics."""
    w_chunks: List[np.ndarray] = []
    b_chunks: List[np.ndarray] = []
    nan_count = 0
    inf_count = 0
    total_params = 0

    for name, t in model.tensors.items():
        if t.fp16.dtype != np.float16:
            raise ValueError(f"Tensor '{name}' expected float16, got {t.fp16.dtype}")
        f32 = t.fp16.astype(np.float32)
        n_nan = int(np.isnan(f32).sum())
        n_inf = int(np.isinf(f32).sum())
        nan_count += n_nan
        inf_count += n_inf
        if n_nan or n_inf:
            raise ValueError(f"Tensor '{name}' contains non-finite values (nan={n_nan}, inf={n_inf})")
        total_params += int(f32.size)
        flat = f32.ravel()
        if name.endswith(".bias"):
            b_chunks.append(flat)
        else:
            if flat.size > 0 and float(np.max(np.abs(flat))) == 0.0:
                raise ValueError(f"Weight tensor '{name}' is identically zero")
            w_chunks.append(flat)

    all_w = np.concatenate(w_chunks) if w_chunks else np.zeros((0,), dtype=np.float32)
    all_b = np.concatenate(b_chunks) if b_chunks else np.zeros((0,), dtype=np.float32)

    def _stats(arr: np.ndarray) -> Dict[str, float]:
        if arr.size == 0:
            return {"count": 0, "mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
        return {
            "count": int(arr.size),
            "mean": round(float(np.mean(arr)), 6),
            "std": round(float(np.std(arr)), 6),
            "min": round(float(np.min(arr)), 6),
            "max": round(float(np.max(arr)), 6),
        }

    return {
        "tensor_count": len(model.tensors),
        "total_params": total_params,
        "nan_count": nan_count,
        "inf_count": inf_count,
        "all_finite": (nan_count == 0 and inf_count == 0),
        "weights": _stats(all_w),
        "biases": _stats(all_b),
    }


def lower_grouped_partial_conv_to_block_diag(
    w_grouped: np.ndarray, groups: int
) -> np.ndarray:
    """Expand grouped 3x3 weights `[Cp, Cp/G, 3, 3]` into algebraically identical
    block-diagonal dense `[Cp, Cp, 3, 3]` FP16 weights for native `partial_conv`."""
    if w_grouped.ndim != 4:
        raise ValueError(f"Expected 4D grouped weights, got shape {w_grouped.shape}")
    cp, cin_g, kh, kw = w_grouped.shape
    if groups <= 1 or cp != cin_g * groups:
        raise ValueError(f"Invalid grouped shape {w_grouped.shape} for groups={groups}")
    w_bd = np.zeros((cp, cp, kh, kw), dtype="<f2")
    for g in range(groups):
        c0 = g * cin_g
        c1 = c0 + cin_g
        w_bd[c0:c1, c0:c1, :, :] = w_grouped[c0:c1, :, :, :]
    return w_bd


# ---------------------------------------------------------------------------
# ANE Algebraic Lowering Transforms
# ---------------------------------------------------------------------------

def lower_stem_down2x2_to_conv1x1_s2d(w_2x2: np.ndarray) -> np.ndarray:
    """Convert Pass 0 DownscaleStridedConv2x2 [Cout, Cin, 2, 2] to conv1x1 [Cout, Cin*4].

    Matches Borealis GPU pre-pack 2x2 Space-to-Depth channel order:
      in_s2d[c * 4 + dy * 2 + dx, y, x] = in_full[c, 2*y + dy, 2*x + dx]
    """
    if w_2x2.ndim != 4 or w_2x2.shape[2:] != (2, 2):
        raise ValueError(f"Expected [Cout, Cin, 2, 2] stem weights, got {w_2x2.shape}")
    cout, cin, _, _ = w_2x2.shape
    return np.ascontiguousarray(w_2x2.reshape(cout, cin * 4), dtype="<f2")


def lower_down2x2_to_conv3x3_s2(w_2x2: np.ndarray) -> np.ndarray:
    """Zero-pad DownscaleStridedConv2x2 [Cout, Cin, 2, 2] into top-left [0:2, 0:2] of 3x3.

    For even H, W, Vane/Tiling.lean computes padTop=0, padLeft=0 for conv3x3(stride=2, pad=same),
    making this bit-identical to Conv2d(k=2, s=2, pad=0), while ANE's stride-2 sparse kernel
    encoding skips all 5 zero taps in hardware.
    """
    if w_2x2.ndim != 4 or w_2x2.shape[2:] != (2, 2):
        raise ValueError(f"Expected [Cout, Cin, 2, 2] downscale weights, got {w_2x2.shape}")
    cout, cin, _, _ = w_2x2.shape
    w_3x3 = np.zeros((cout, cin, 3, 3), dtype="<f2")
    w_3x3[:, :, 0:2, 0:2] = w_2x2
    return w_3x3


def lower_convtranspose2x2_to_conv1x1_d2s(
    w_ct: np.ndarray, bias: Optional[np.ndarray] = None
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Convert non-overlapping ConvTranspose2d(k=2, s=2) [Cin, Cout, 2, 2] to conv1x1 [4*Cout, Cin].

    Output plane order matches Borealis GPU post-unpack 2x2 Depth-to-Space:
      out_full[co, 2*y + dy, 2*x + dx] = out_pre_d2s[co * 4 + dy * 2 + dx, y, x]
    """
    if w_ct.ndim != 4 or w_ct.shape[2:] != (2, 2):
        raise ValueError(f"Expected [Cin, Cout, 2, 2] ConvTranspose weights, got {w_ct.shape}")
    cin, cout, _, _ = w_ct.shape
    # Transpose [Cin, Cout, 2, 2] -> [Cout, 2, 2, Cin] -> [Cout*4, Cin]
    w_1x1 = np.ascontiguousarray(np.transpose(w_ct, (1, 2, 3, 0)).reshape(cout * 4, cin), dtype="<f2")
    b_1x1 = None
    if bias is not None:
        if bias.shape != (cout,):
            raise ValueError(f"Bias shape {bias.shape} != ({cout},)")
        b_1x1 = np.ascontiguousarray(np.repeat(bias, 4), dtype="<f2")
    return w_1x1, b_1x1


def lower_convtranspose2x2_to_p2_row_pair(
    w_ct: np.ndarray, bias: Optional[np.ndarray] = None
) -> Tuple[np.ndarray, Optional[np.ndarray], np.ndarray, Optional[np.ndarray]]:
    """Split ConvTranspose2d(k=2, s=2) [Cin, Cout, 2, 2] into even (dy=0) and odd (dy=1)
    conv1x1(Cin -> 2*Cout) tasks for hardware-native H16 result DMA interleave P = 2.

    Each task emits channels ordered as [c0(dx=0), c0(dx=1), c1(dx=0), c1(dx=1), ...]
    which P = 2 DMA writes directly into even/odd rows of [1, Cout, 2*H, 2*W].
    """
    if w_ct.ndim != 4 or w_ct.shape[2:] != (2, 2):
        raise ValueError(f"Expected [Cin, Cout, 2, 2] ConvTranspose weights, got {w_ct.shape}")
    cin, cout, _, _ = w_ct.shape
    # dy=0: [Cin, Cout, 2(dx)] -> [Cout, 2, Cin] -> [2*Cout, Cin]
    w_even = np.ascontiguousarray(np.transpose(w_ct[:, :, 0, :], (1, 2, 0)).reshape(2 * cout, cin), dtype="<f2")
    w_odd = np.ascontiguousarray(np.transpose(w_ct[:, :, 1, :], (1, 2, 0)).reshape(2 * cout, cin), dtype="<f2")
    b_pair = None
    if bias is not None:
        if bias.shape != (cout,):
            raise ValueError(f"Bias shape {bias.shape} != ({cout},)")
        b_pair = np.ascontiguousarray(np.repeat(bias, 2), dtype="<f2")
    return w_even, b_pair, w_odd, b_pair


# ---------------------------------------------------------------------------
# SafeTensors v1 Writer (100% compatible with Vane/Frontend/SafeTensors.lean)
# ---------------------------------------------------------------------------

def write_safetensors(
    out_path: pathlib.Path,
    tensors: Dict[str, Tuple[str, Tuple[int, ...], bytes]],
    metadata: Optional[Dict[str, str]] = None,
) -> None:
    """Write a validated HuggingFace SafeTensors v1 archive."""
    header: Dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in sorted(metadata.items())}

    payload = bytearray()
    for name in sorted(tensors.keys()):
        dtype_str, shape, raw = tensors[name]
        begin = len(payload)
        payload.extend(raw)
        end = len(payload)
        header[name] = {
            "dtype": dtype_str,
            "shape": [int(d) for d in shape],
            "data_offsets": [begin, end],
        }

    header_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        f.write(payload)


# ---------------------------------------------------------------------------
# Pure-Python ONNX Protobuf Writer (IR v9 / opset 19, zero external deps)
# ---------------------------------------------------------------------------

def _pb_varint(val: int) -> bytes:
    if val < 0:
        val &= (1 << 64) - 1
    out = bytearray()
    while True:
        b = val & 0x7F
        val >>= 7
        if val:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _pb_key(field_num: int, wire_type: int) -> bytes:
    return _pb_varint((field_num << 3) | wire_type)


def _pb_int64(field_num: int, val: int) -> bytes:
    return _pb_key(field_num, 0) + _pb_varint(val)


def _pb_bytes(field_num: int, data: bytes) -> bytes:
    return _pb_key(field_num, 2) + _pb_varint(len(data)) + data


def _pb_str(field_num: int, s: str) -> bytes:
    return _pb_bytes(field_num, s.encode("utf-8"))


def _pb_attr_ints(name: str, vals: Sequence[int]) -> bytes:
    # AttributeProto: name(1), ints(8 repeated int64), type(20)=INTS(7)
    msg = bytearray()
    msg += _pb_str(1, name)
    for v in vals:
        msg += _pb_int64(8, int(v))
    msg += _pb_int64(20, 7)
    return bytes(msg)


def _pb_attr_int(name: str, val: int) -> bytes:
    # AttributeProto: name(1), i(3), type(20)=INT(2)
    return _pb_str(1, name) + _pb_int64(3, int(val)) + _pb_int64(20, 2)


def _pb_attr_float(name: str, val: float) -> bytes:
    # AttributeProto: name(1), f(2 fixed32), type(20)=FLOAT(1)
    return _pb_str(1, name) + _pb_key(2, 5) + struct.pack("<f", float(val)) + _pb_int64(20, 1)


def _pb_tensor_fp16(name: str, arr: np.ndarray) -> bytes:
    # TensorProto: dims(1), data_type(2)=FLOAT16(10), name(8), raw_data(9)
    a16 = np.ascontiguousarray(arr, dtype="<f2")
    msg = bytearray()
    for d in a16.shape:
        msg += _pb_int64(1, int(d))
    msg += _pb_int64(2, 10)  # FLOAT16
    msg += _pb_str(8, name)
    msg += _pb_bytes(9, a16.tobytes())
    return bytes(msg)


def _pb_tensor_int64(name: str, vals: Sequence[int]) -> bytes:
    a64 = np.asarray(vals, dtype="<i8")
    msg = bytearray()
    for d in a64.shape:
        msg += _pb_int64(1, int(d))
    msg += _pb_int64(2, 7)  # INT64
    msg += _pb_str(8, name)
    msg += _pb_bytes(9, a64.tobytes())
    return bytes(msg)


def _pb_value_info(name: str, elem_type: int, shape: Sequence[int]) -> bytes:
    # TensorShapeProto.Dimension: dim_value(1)
    shape_msg = bytearray()
    for d in shape:
        dim_msg = _pb_int64(1, int(d))
        shape_msg += _pb_bytes(1, dim_msg)
    # TypeProto.Tensor: elem_type(1), shape(2)
    tensor_type = _pb_int64(1, elem_type) + _pb_bytes(2, bytes(shape_msg))
    # TypeProto: tensor_type(1)
    type_proto = _pb_bytes(1, tensor_type)
    # ValueInfoProto: name(1), type(2)
    return _pb_str(1, name) + _pb_bytes(2, type_proto)


def _pb_node(
    op_type: str,
    inputs: Sequence[str],
    outputs: Sequence[str],
    name: str,
    attrs: Sequence[bytes] = (),
) -> bytes:
    msg = bytearray()
    for inp in inputs:
        msg += _pb_str(1, inp)
    for out in outputs:
        msg += _pb_str(2, out)
    msg += _pb_str(3, name)
    msg += _pb_str(4, op_type)
    for a in attrs:
        msg += _pb_bytes(5, a)
    return bytes(msg)


def build_onnx_model(
    model: ExtractedModel,
    out_w: int,
    out_h: int,
    mode: str = "pure_ane",
) -> bytes:
    """Emit a valid ONNX IR v9 / opset 19 protobuf graph for the extracted FSR 4 U-Net."""
    h2, w2 = out_h // 2, out_w // 2
    h4, w4 = out_h // 4, out_w // 4

    nodes: List[bytes] = []
    inits: List[bytes] = []

    def add_fp16_init(name: str, arr: np.ndarray) -> str:
        inits.append(_pb_tensor_fp16(name, arr))
        return name

    def add_act(x: str, act: str, prefix: str) -> str:
        if act == "none":
            return x
        out = f"{prefix}_{act}"
        if act == "relu":
            nodes.append(_pb_node("Relu", [x], [out], out))
        elif act == "gelu":
            nodes.append(_pb_node("Gelu", [x], [out], out))
        elif act == "silu":
            sig = f"{prefix}_sig"
            nodes.append(_pb_node("Sigmoid", [x], [sig], sig))
            nodes.append(_pb_node("Mul", [x, sig], [out], out))
        elif act == "leaky_relu":
            nodes.append(_pb_node("LeakyRelu", [x], [out], out, [_pb_attr_float("alpha", 0.01)]))
        else:
            raise ValueError(f"Unsupported activation '{act}'")
        return out

    def add_conv(
        x: str,
        w_key: str,
        b_key: Optional[str],
        prefix: str,
        kernel: int,
        stride: int = 1,
        pad: int = 0,
        groups: int = 1,
        w_override: Optional[np.ndarray] = None,
        b_override: Optional[np.ndarray] = None,
    ) -> str:
        w_arr = w_override if w_override is not None else model.tensors[w_key].fp16
        w_name = add_fp16_init(f"{prefix}.weight", w_arr)
        inp_list = [x, w_name]
        if b_override is not None:
            inp_list.append(add_fp16_init(f"{prefix}.bias", b_override))
        elif b_key is not None and b_key in model.tensors:
            inp_list.append(add_fp16_init(f"{prefix}.bias", model.tensors[b_key].fp16))
        attrs = [
            _pb_attr_ints("kernel_shape", [kernel, kernel]),
            _pb_attr_ints("strides", [stride, stride]),
            _pb_attr_ints("pads", [pad, pad, pad, pad]),
            _pb_attr_int("group", groups),
        ]
        out = f"{prefix}_out"
        nodes.append(_pb_node("Conv", inp_list, [out], prefix, attrs))
        return out

    def add_conv_transpose2x2(x: str, w_key: str, b_key: Optional[str], prefix: str) -> str:
        w_name = add_fp16_init(f"{prefix}.weight", model.tensors[w_key].fp16)
        inp_list = [x, w_name]
        if b_key is not None and b_key in model.tensors:
            inp_list.append(add_fp16_init(f"{prefix}.bias", model.tensors[b_key].fp16))
        attrs = [
            _pb_attr_ints("kernel_shape", [2, 2]),
            _pb_attr_ints("strides", [2, 2]),
            _pb_attr_ints("pads", [0, 0, 0, 0]),
        ]
        out = f"{prefix}_out"
        nodes.append(_pb_node("ConvTranspose", inp_list, [out], prefix, attrs))
        return out

    stem_act = model.stem_activation if model.stem_activation is not None else model.activation

    def add_scale1_block(x: str, prefix: str, c: int) -> str:
        if model.scale1_block_type == "dense3x3":
            h = add_conv(x, f"{prefix}.c3x3.weight", f"{prefix}.c3x3.bias", f"{prefix}_c3x3", 3, 1, 1, groups=1)
        else:
            h = add_conv(x, f"{prefix}.dw.weight", f"{prefix}.dw.bias", f"{prefix}_dw", 3, 1, 1, groups=c)
        h = add_conv(h, f"{prefix}.pw_expand.weight", f"{prefix}.pw_expand.bias", f"{prefix}_exp", 1, 1, 0)
        h = add_act(h, model.activation, f"{prefix}_exp")
        h = add_conv(h, f"{prefix}.pw_contract.weight", f"{prefix}.pw_contract.bias", f"{prefix}_con", 1, 1, 0)
        out = f"{prefix}_res"
        nodes.append(_pb_node("Add", [x, h], [out], out))
        return out

    def add_fasternet_block(x: str, prefix: str, c: int, grouped: bool = False) -> str:
        c_p = max(1, int(round(c * model.pconv_ratio)))
        s0 = f"{prefix}_starts0"
        e0 = f"{prefix}_ends0"
        ax = f"{prefix}_axes"
        s1 = f"{prefix}_starts1"
        e1 = f"{prefix}_ends1"
        inits.append(_pb_tensor_int64(s0, [0]))
        inits.append(_pb_tensor_int64(e0, [c_p]))
        inits.append(_pb_tensor_int64(ax, [1]))
        inits.append(_pb_tensor_int64(s1, [c_p]))
        inits.append(_pb_tensor_int64(e1, [c]))
        p_head = f"{prefix}_slice_head"
        p_tail = f"{prefix}_slice_tail"
        nodes.append(_pb_node("Slice", [x, s0, e0, ax], [p_head], p_head))
        nodes.append(_pb_node("Slice", [x, s1, e1, ax], [p_tail], p_tail))
        if grouped and model.scale3_block_type == "grouped_partial_conv":
            p_conv = add_conv(
                p_head,
                f"{prefix}.gpconv.weight",
                f"{prefix}.gpconv.bias",
                f"{prefix}_gpconv",
                3,
                1,
                1,
                groups=model.scale3_pconv_groups,
            )
        else:
            p_conv = add_conv(p_head, f"{prefix}.pconv.weight", f"{prefix}.pconv.bias", f"{prefix}_pconv", 3, 1, 1)
        merged = f"{prefix}_pcat"
        nodes.append(_pb_node("Concat", [p_conv, p_tail], [merged], merged, [_pb_attr_int("axis", 1)]))
        h = add_conv(merged, f"{prefix}.pw_expand.weight", f"{prefix}.pw_expand.bias", f"{prefix}_exp", 1, 1, 0)
        h = add_act(h, model.activation, f"{prefix}_exp")
        h = add_conv(h, f"{prefix}.pw_contract.weight", f"{prefix}.pw_contract.bias", f"{prefix}_con", 1, 1, 0)
        out = f"{prefix}_res"
        nodes.append(_pb_node("Add", [x, h], [out], out))
        return out

    if mode == "stock_scale1":
        inp_shape = [1, model.in_channels * 4, h2, w2]
        out_shape = [1, model.out_channels * 4, h2, w2]
        stem_w = lower_stem_down2x2_to_conv1x1_s2d(model.tensors["stem.weight"].fp16)[:, :, None, None]
        cur = add_conv("input_s2d", "stem.weight", "stem.bias", "stem", 1, 1, 0, w_override=stem_w)
        cur = add_act(cur, stem_act, "stem")
        for i in range(model.n1):
            cur = add_scale1_block(cur, f"enc1.b{i}", model.c1)
        head_w, head_b = lower_convtranspose2x2_to_conv1x1_d2s(
            model.tensors["head.weight"].fp16,
            model.tensors["head.bias"].fp16 if "head.bias" in model.tensors else None,
        )
        cur = add_conv(
            cur,
            "head.weight",
            None,
            "head",
            1,
            1,
            0,
            w_override=head_w[:, :, None, None],
            b_override=head_b,
        )
        inp_vi = _pb_value_info("input_s2d", 10, inp_shape)
        out_vi = _pb_value_info(cur, 10, out_shape)
    elif mode == "hybrid":
        inp_shape = [1, model.c2, h4, w4]
        out_shape = [1, model.c2, h4, w4]
        cur = "input_s2"
        for i in range(model.n2):
            cur = add_fasternet_block(cur, f"enc2.b{i}", model.c2)
        if model.n3 > 0:
            skip2 = cur
            cur = add_conv(cur, "down23.weight", "down23.bias", "down23", 2, 2, 0)
            for i in range(model.n3):
                cur = add_fasternet_block(cur, f"bottleneck.b{i}", model.c3, grouped=True)
            cur = add_conv_transpose2x2(cur, "up32.weight", "up32.bias", "up32")
            if model.skip_mode == "concat":
                cat2 = "dec2_skip_cat"
                nodes.append(_pb_node("Concat", [cur, skip2], [cat2], cat2, [_pb_attr_int("axis", 1)]))
                cur = add_conv(cat2, "dec2.fuse.weight", "dec2.fuse.bias", "dec2_fuse", 1, 1, 0)
            else:
                add2 = "dec2_skip_add"
                nodes.append(_pb_node("Add", [cur, skip2], [add2], add2))
                cur = add2
            for i in range(model.n2):
                cur = add_fasternet_block(cur, f"dec2.b{i}", model.c2)
        inp_vi = _pb_value_info("input_s2", 10, inp_shape)
        out_vi = _pb_value_info(cur, 10, out_shape)
    elif mode in ("post_stem", "post_stem_head"):
        # Post-stem U-Net: [1, C1, H/2, W/2] -> [1, C1, H/2, W/2] (post_stem)
        # or [1, 4*Cout=32, H/2, W/2] pre-activated sigmoid outputs in [0, 1] (post_stem_head).
        inp_shape = [1, model.c1, h2, w2]
        out_shape = [1, model.out_channels * 4, h2, w2] if mode == "post_stem_head" else [1, model.c1, h2, w2]
        cur = "input_s1"
        for i in range(model.n1):
            cur = add_scale1_block(cur, f"enc1.b{i}", model.c1)
        skip1 = cur
        cur = add_conv(cur, "down12.weight", "down12.bias", "down12", 2, 2, 0)
        for i in range(model.n2):
            cur = add_fasternet_block(cur, f"enc2.b{i}", model.c2)
        if model.n3 > 0:
            skip2 = cur
            cur = add_conv(cur, "down23.weight", "down23.bias", "down23", 2, 2, 0)
            for i in range(model.n3):
                cur = add_fasternet_block(cur, f"bottleneck.b{i}", model.c3, grouped=True)
            cur = add_conv_transpose2x2(cur, "up32.weight", "up32.bias", "up32")
            if model.skip_mode == "concat":
                cat2 = "dec2_skip_cat"
                nodes.append(_pb_node("Concat", [cur, skip2], [cat2], cat2, [_pb_attr_int("axis", 1)]))
                cur = add_conv(cat2, "dec2.fuse.weight", "dec2.fuse.bias", "dec2_fuse", 1, 1, 0)
            else:
                add2 = "dec2_skip_add"
                nodes.append(_pb_node("Add", [cur, skip2], [add2], add2))
                cur = add2
            for i in range(model.n2):
                cur = add_fasternet_block(cur, f"dec2.b{i}", model.c2)
        cur = add_conv_transpose2x2(cur, "up21.weight", "up21.bias", "up21")
        if model.skip_mode == "concat":
            cat1 = "dec1_skip_cat"
            nodes.append(_pb_node("Concat", [cur, skip1], [cat1], cat1, [_pb_attr_int("axis", 1)]))
            cur = add_conv(cat1, "dec1.fuse.weight", "dec1.fuse.bias", "dec1_fuse", 1, 1, 0)
        else:
            add1 = "dec1_skip_add"
            nodes.append(_pb_node("Add", [cur, skip1], [add1], add1))
            cur = add1
        n_dec1 = model.n1 if mode == "post_stem_head" else max(0, model.n1 - 1)
        for i in range(n_dec1):
            cur = add_scale1_block(cur, f"dec1.b{i}", model.c1)
        if mode == "post_stem_head":
            head_w, head_b = lower_convtranspose2x2_to_conv1x1_d2s(
                model.tensors["head.weight"].fp16,
                model.tensors["head.bias"].fp16 if "head.bias" in model.tensors else None,
            )
            head_w = head_w.copy()
            head_w[:4] = (head_w[:4].astype(np.float32) * 2.0).astype("<f2")
            if head_b is not None:
                head_b = head_b.copy()
                head_b[:4] = (head_b[:4].astype(np.float32) * 2.0).astype("<f2")
            cur = add_conv(
                cur,
                "head.weight",
                "head.bias",
                "head",
                1,
                1,
                0,
                w_override=head_w[:, :, None, None],
                b_override=head_b,
            )
            sig_out = "head_sigmoid"
            nodes.append(_pb_node("Sigmoid", [cur], [sig_out], sig_out))
            cur = sig_out
        inp_vi = _pb_value_info("input_s1", 10, inp_shape)
        out_vi = _pb_value_info(cur, 10, out_shape)
    else:
        # Pure ANE mode: S2D pre-packed input [1, 4*Cin, H/2, W/2], pre-D2S output [1, 4*Cout, H/2, W/2]
        inp_shape = [1, model.in_channels * 4, h2, w2]
        out_shape = [1, model.out_channels * 4, h2, w2]
        stem_w = lower_stem_down2x2_to_conv1x1_s2d(model.tensors["stem.weight"].fp16)[:, :, None, None]
        cur = add_conv("input_s2d", "stem.weight", "stem.bias", "stem", 1, 1, 0, w_override=stem_w)
        cur = add_act(cur, stem_act, "stem")
        for i in range(model.n1):
            cur = add_scale1_block(cur, f"enc1.b{i}", model.c1)
        skip1 = cur
        cur = add_conv(cur, "down12.weight", "down12.bias", "down12", 2, 2, 0)
        for i in range(model.n2):
            cur = add_fasternet_block(cur, f"enc2.b{i}", model.c2)
        if model.n3 > 0:
            skip2 = cur
            cur = add_conv(cur, "down23.weight", "down23.bias", "down23", 2, 2, 0)
            for i in range(model.n3):
                cur = add_fasternet_block(cur, f"bottleneck.b{i}", model.c3, grouped=True)
            cur = add_conv_transpose2x2(cur, "up32.weight", "up32.bias", "up32")
            if model.skip_mode == "concat":
                cat2 = "dec2_skip_cat"
                nodes.append(_pb_node("Concat", [cur, skip2], [cat2], cat2, [_pb_attr_int("axis", 1)]))
                cur = add_conv(cat2, "dec2.fuse.weight", "dec2.fuse.bias", "dec2_fuse", 1, 1, 0)
            else:
                add2 = "dec2_skip_add"
                nodes.append(_pb_node("Add", [cur, skip2], [add2], add2))
                cur = add2
            for i in range(model.n2):
                cur = add_fasternet_block(cur, f"dec2.b{i}", model.c2)
        cur = add_conv_transpose2x2(cur, "up21.weight", "up21.bias", "up21")
        if model.skip_mode == "concat":
            cat1 = "dec1_skip_cat"
            nodes.append(_pb_node("Concat", [cur, skip1], [cat1], cat1, [_pb_attr_int("axis", 1)]))
            cur = add_conv(cat1, "dec1.fuse.weight", "dec1.fuse.bias", "dec1_fuse", 1, 1, 0)
        else:
            add1 = "dec1_skip_add"
            nodes.append(_pb_node("Add", [cur, skip1], [add1], add1))
            cur = add1
        for i in range(model.n1):
            cur = add_scale1_block(cur, f"dec1.b{i}", model.c1)
        head_w, head_b = lower_convtranspose2x2_to_conv1x1_d2s(
            model.tensors["head.weight"].fp16,
            model.tensors["head.bias"].fp16 if "head.bias" in model.tensors else None,
        )
        cur = add_conv(
            cur,
            "head.weight",
            None,
            "head",
            1,
            1,
            0,
            w_override=head_w[:, :, None, None],
            b_override=head_b,
        )
        inp_vi = _pb_value_info("input_s2d", 10, inp_shape)
        out_vi = _pb_value_info(cur, 10, out_shape)

    # Assemble GraphProto: node(1), name(2), initializer(5), input(11), output(12)
    graph = bytearray()
    for nd in nodes:
        graph += _pb_bytes(1, nd)
    graph += _pb_str(2, f"fsr4_{model.model_variant}_p{model.preset}_{mode}")
    for ini in inits:
        graph += _pb_bytes(5, ini)
    graph += _pb_bytes(11, inp_vi)
    graph += _pb_bytes(12, out_vi)

    # OperatorSetIdProto: domain(1)="", version(2)=19
    opset = _pb_str(1, "") + _pb_int64(2, 19)

    # ModelProto: ir_version(1)=9, producer_name(2), graph(7), opset_import(8)
    model_pb = bytearray()
    model_pb += _pb_int64(1, 9)
    model_pb += _pb_str(2, "aurora-fsr4-extract")
    model_pb += _pb_bytes(7, bytes(graph))
    model_pb += _pb_bytes(8, opset)
    return bytes(model_pb)


# ---------------------------------------------------------------------------
# VANE compile-graph Emitter (exact schema from Vane/Cli/Graph.lean)
# ---------------------------------------------------------------------------

def emit_vane_graph_dir(
    model: ExtractedModel,
    out_dir: pathlib.Path,
    out_w: int,
    out_h: int,
    target: str = "h16",
    mode: str = "pure_ane",
    placement: str = "auto",
    upsample_op: str = "conv_transpose2x2",
    gpconv_mode: str = "split_groups",
    strip_height: Optional[str] = None,
) -> Dict[str, Any]:
    """Emit VANE-ready graph.json + little-endian FP16 weight/bias .bin files.

    upsample_op:
      - "conv_transpose2x2" (default): emits native VANE `conv_transpose2x2` node
        referencing `[Cin, Cout, 2, 2]` FP16 weights (lowered by VANE to P=2 DMA interleave).
      - "p2_split": emits explicit even/odd conv1x1(Cin->2*Cout) tasks with P=2 metadata.

    gpconv_mode:
      - "split_groups" (default): lowers grouped partial conv (cp=32, groups=2) into
        exact 2x dense `conv3x3(16->16)` + passthrough `slice` + `concat(axis=1)`.
      - "block_diag_pconv": lowers grouped partial conv into algebraically identical
        block-diagonal `[32, 32, 3, 3]` native `partial_conv(cin=64, cp=32)`.
    """
    div = 8 if model.n3 > 0 else 4
    if out_w % div != 0 or out_h % div != 0:
        scale_desc = "3-scale" if model.n3 > 0 else "2-scale"
        raise ValueError(f"Output resolution {out_w}x{out_h} must be divisible by {div} for {scale_desc} U-Net")

    out_dir.mkdir(parents=True, exist_ok=True)
    nodes: List[Dict[str, Any]] = []
    stem_act = model.stem_activation if model.stem_activation is not None else model.activation

    def write_bin(fname: str, arr: np.ndarray) -> str:
        raw = np.ascontiguousarray(arr, dtype="<f2").tobytes()
        (out_dir / fname).write_bytes(raw)
        return fname

    def act_field(act: str) -> Dict[str, Any]:
        if act == "none":
            return {}
        if act == "relu":
            return {"relu": True}
        return {"act": act}

    def add_conv1x1(
        nid: str,
        inp: str,
        w_2d: np.ndarray,
        b_1d: Optional[np.ndarray],
        act: str = "none",
        extra: Optional[Dict[str, Any]] = None,
    ) -> str:
        if w_2d.ndim == 4:
            w_2d = w_2d.reshape(w_2d.shape[0], w_2d.shape[1])
        cout, cin = w_2d.shape
        node: Dict[str, Any] = {
            "id": nid,
            "op": "conv1x1",
            "inputs": [inp],
            "cin": int(cin),
            "cout": int(cout),
            "weights": write_bin(f"{nid}_weights.bin", w_2d),
        }
        if b_1d is not None:
            node["bias"] = write_bin(f"{nid}_bias.bin", b_1d)
        node.update(act_field(act))
        if extra:
            node.update(extra)
        nodes.append(node)
        return nid

    def add_conv3x3(
        nid: str,
        inp: str,
        w_4d: np.ndarray,
        b_1d: Optional[np.ndarray],
        conv_mode: str = "dense",
        stride: int = 1,
        act: str = "none",
    ) -> str:
        cout = int(w_4d.shape[0])
        cin = cout if conv_mode == "depthwise" else int(w_4d.shape[1])
        node: Dict[str, Any] = {
            "id": nid,
            "op": "conv3x3",
            "mode": conv_mode,
            "inputs": [inp],
            "cin": cin,
            "cout": cout,
            "stride": stride,
            "pad": "same",
            "weights": write_bin(f"{nid}_weights.bin", w_4d),
        }
        if b_1d is not None:
            node["bias"] = write_bin(f"{nid}_bias.bin", b_1d)
        node.update(act_field(act))
        nodes.append(node)
        return nid

    def add_partial_conv(
        nid: str,
        inp: str,
        cin: int,
        cp: int,
        w_4d: np.ndarray,
        b_1d: Optional[np.ndarray],
        act: str = "none",
    ) -> str:
        node: Dict[str, Any] = {
            "id": nid,
            "op": "partial_conv",
            "inputs": [inp],
            "cin": int(cin),
            "cp": int(cp),
            "weights": write_bin(f"{nid}_weights.bin", w_4d),
        }
        if b_1d is not None:
            node["bias"] = write_bin(f"{nid}_bias.bin", b_1d)
        node.update(act_field(act))
        nodes.append(node)
        return nid

    def add_scale1_block(x: str, prefix: str, c: int) -> str:
        if model.scale1_block_type == "dense3x3":
            spatial = add_conv3x3(
                f"{prefix}_c3x3",
                x,
                model.tensors[f"{prefix}.c3x3.weight"].fp16,
                model.tensors[f"{prefix}.c3x3.bias"].fp16 if f"{prefix}.c3x3.bias" in model.tensors else None,
                conv_mode="dense",
                stride=1,
                act="none",
            )
        else:
            spatial = add_conv3x3(
                f"{prefix}_dw",
                x,
                model.tensors[f"{prefix}.dw.weight"].fp16,
                model.tensors[f"{prefix}.dw.bias"].fp16 if f"{prefix}.dw.bias" in model.tensors else None,
                conv_mode="depthwise",
                stride=1,
                act="none",
            )
        exp = add_conv1x1(
            f"{prefix}_exp",
            spatial,
            model.tensors[f"{prefix}.pw_expand.weight"].fp16,
            model.tensors[f"{prefix}.pw_expand.bias"].fp16 if f"{prefix}.pw_expand.bias" in model.tensors else None,
            act=model.activation,
        )
        con = add_conv1x1(
            f"{prefix}_con",
            exp,
            model.tensors[f"{prefix}.pw_contract.weight"].fp16,
            model.tensors[f"{prefix}.pw_contract.bias"].fp16 if f"{prefix}.pw_contract.bias" in model.tensors else None,
            act="none",
        )
        res = f"{prefix}_res"
        nodes.append({"id": res, "op": "pe", "pe_op": "add", "inputs": [x, con]})
        return res

    def add_scale2_block(x: str, prefix: str, c: int, h: int, w: int) -> str:
        c_p = max(1, int(round(c * model.pconv_ratio)))
        w_pconv = model.tensors[f"{prefix}.pconv.weight"].fp16
        b_pconv = model.tensors[f"{prefix}.pconv.bias"].fp16 if f"{prefix}.pconv.bias" in model.tensors else None
        if model.scale2_block_type == "partial_conv":
            merged = add_partial_conv(f"{prefix}_pconv", x, c, c_p, w_pconv, b_pconv, act="none")
        else:
            s_head = f"{prefix}_slice_head"
            s_tail = f"{prefix}_slice_tail"
            nodes.append({
                "id": s_head,
                "op": "slice",
                "inputs": [x],
                "begin": [0, 0, 0, 0],
                "end": [1, c_p, h, w],
                "step": [1, 1, 1, 1],
            })
            nodes.append({
                "id": s_tail,
                "op": "slice",
                "inputs": [x],
                "begin": [0, c_p, 0, 0],
                "end": [1, c, h, w],
                "step": [1, 1, 1, 1],
            })
            pconv = add_conv3x3(f"{prefix}_pconv", s_head, w_pconv, b_pconv, conv_mode="dense", stride=1, act="none")
            merged = f"{prefix}_pcat"
            nodes.append({"id": merged, "op": "concat", "axis": 1, "inputs": [pconv, s_tail]})
        exp = add_conv1x1(
            f"{prefix}_exp",
            merged,
            model.tensors[f"{prefix}.pw_expand.weight"].fp16,
            model.tensors[f"{prefix}.pw_expand.bias"].fp16 if f"{prefix}.pw_expand.bias" in model.tensors else None,
            act=model.activation,
        )
        con = add_conv1x1(
            f"{prefix}_con",
            exp,
            model.tensors[f"{prefix}.pw_contract.weight"].fp16,
            model.tensors[f"{prefix}.pw_contract.bias"].fp16 if f"{prefix}.pw_contract.bias" in model.tensors else None,
            act="none",
        )
        res = f"{prefix}_res"
        nodes.append({"id": res, "op": "pe", "pe_op": "add", "inputs": [x, con]})
        return res

    def add_scale3_block(x: str, prefix: str, c: int, h: int, w: int) -> str:
        if model.scale3_block_type != "grouped_partial_conv":
            return add_scale2_block(x, prefix, c, h, w)

        c_p = max(1, int(round(c * model.pconv_ratio)))
        groups = model.scale3_pconv_groups
        w_gp = model.tensors[f"{prefix}.gpconv.weight"].fp16
        b_gp = model.tensors[f"{prefix}.gpconv.bias"].fp16 if f"{prefix}.gpconv.bias" in model.tensors else None

        if gpconv_mode == "block_diag_pconv":
            w_bd = lower_grouped_partial_conv_to_block_diag(w_gp, groups)
            merged = add_partial_conv(f"{prefix}_gpconv", x, c, c_p, w_bd, b_gp, act="none")
        else:
            c_g = c_p // groups
            cat_inputs: List[str] = []
            for g in range(groups):
                c0 = g * c_g
                c1 = c0 + c_g
                s_g = f"{prefix}_slice_g{g}"
                nodes.append({
                    "id": s_g,
                    "op": "slice",
                    "inputs": [x],
                    "begin": [0, c0, 0, 0],
                    "end": [1, c1, h, w],
                    "step": [1, 1, 1, 1],
                })
                conv_g = add_conv3x3(
                    f"{prefix}_gpconv_g{g}",
                    s_g,
                    w_gp[c0:c1],
                    b_gp[c0:c1] if b_gp is not None else None,
                    conv_mode="dense",
                    stride=1,
                    act="none",
                )
                cat_inputs.append(conv_g)
            s_tail = f"{prefix}_slice_tail"
            nodes.append({
                "id": s_tail,
                "op": "slice",
                "inputs": [x],
                "begin": [0, c_p, 0, 0],
                "end": [1, c, h, w],
                "step": [1, 1, 1, 1],
            })
            cat_inputs.append(s_tail)
            merged = f"{prefix}_pcat"
            nodes.append({"id": merged, "op": "concat", "axis": 1, "inputs": cat_inputs})

        exp = add_conv1x1(
            f"{prefix}_exp",
            merged,
            model.tensors[f"{prefix}.pw_expand.weight"].fp16,
            model.tensors[f"{prefix}.pw_expand.bias"].fp16 if f"{prefix}.pw_expand.bias" in model.tensors else None,
            act=model.activation,
        )
        con = add_conv1x1(
            f"{prefix}_con",
            exp,
            model.tensors[f"{prefix}.pw_contract.weight"].fp16,
            model.tensors[f"{prefix}.pw_contract.bias"].fp16 if f"{prefix}.pw_contract.bias" in model.tensors else None,
            act="none",
        )
        res = f"{prefix}_res"
        nodes.append({"id": res, "op": "pe", "pe_op": "add", "inputs": [x, con]})
        return res

    def add_upsample2x2(x: str, w_key: str, b_key: Optional[str], prefix: str, out_h_up: int, out_w_up: int) -> str:
        w_ct = model.tensors[w_key].fp16
        b_ct = model.tensors[b_key].fp16 if (b_key and b_key in model.tensors) else None
        cin, cout, _, _ = w_ct.shape
        if upsample_op == "conv_transpose2x2":
            node: Dict[str, Any] = {
                "id": prefix,
                "op": "conv_transpose2x2",
                "inputs": [x],
                "cin": int(cin),
                "cout": int(cout),
                "weights": write_bin(f"{prefix}_weights.bin", w_ct),
            }
            if b_ct is not None:
                node["bias"] = write_bin(f"{prefix}_bias.bin", b_ct)
            nodes.append(node)
            return prefix

        # Explicit P=2 row-pair split metadata
        w_even, b_even, w_odd, b_odd = lower_convtranspose2x2_to_p2_row_pair(w_ct, b_ct)
        row_stride_bytes = ((4 * (out_w_up // 2) + 63) // 64) * 64
        even_id = add_conv1x1(
            f"{prefix}_even_p2",
            x,
            w_even,
            b_even,
            extra={
                "ane_interleave_p": 2,
                "ane_row_phase": 0,
                "ane_out_row_stride": 2 * row_stride_bytes,
                "ane_out_shape": [1, int(cout), out_h_up, out_w_up],
            },
        )
        odd_id = add_conv1x1(
            f"{prefix}_odd_p2",
            x,
            w_odd,
            b_odd,
            extra={
                "ane_interleave_p": 2,
                "ane_row_phase": 1,
                "ane_out_offset": row_stride_bytes,
                "ane_out_row_stride": 2 * row_stride_bytes,
                "ane_out_shape": [1, int(cout), out_h_up, out_w_up],
            },
        )
        join_id = f"{prefix}_p2_join"
        nodes.append({
            "id": join_id,
            "op": "depth_to_space_p2_join",
            "inputs": [even_id, odd_id],
            "out_shape": [1, int(cout), out_h_up, out_w_up],
        })
        return join_id

    h2, w2 = out_h // 2, out_w // 2
    h4, w4 = out_h // 4, out_w // 4
    h8, w8 = out_h // 8, out_w // 8

    if mode == "stock_scale1":
        # Scale 1 + Head subgraph
        inputs = [{"name": "x", "c": model.in_channels * 4, "h": h2, "w": w2}]
        stem_w = lower_stem_down2x2_to_conv1x1_s2d(model.tensors["stem.weight"].fp16)
        stem_b = model.tensors["stem.bias"].fp16 if "stem.bias" in model.tensors else None
        cur = add_conv1x1("stem", "x", stem_w, stem_b, act=stem_act)
        for i in range(model.n1):
            cur = add_scale1_block(cur, f"enc1.b{i}", model.c1)
        head_w, head_b = lower_convtranspose2x2_to_conv1x1_d2s(
            model.tensors["head.weight"].fp16,
            model.tensors["head.bias"].fp16 if "head.bias" in model.tensors else None,
        )
        cur = add_conv1x1("head", cur, head_w, head_b, act="none")
    elif mode == "hybrid":
        # Hybrid Scale 2 + (Scale 3 Bottleneck + Decoder 2 for 3-scale) subgraph (H/4 x W/4)
        inputs = [{"name": "x_s2", "c": model.c2, "h": h4, "w": w4}]
        cur = "x_s2"
        for i in range(model.n2):
            cur = add_scale2_block(cur, f"enc2.b{i}", model.c2, h4, w4)
        if model.n3 > 0:
            skip2 = cur
            cur = add_conv3x3(
                "down23",
                cur,
                lower_down2x2_to_conv3x3_s2(model.tensors["down23.weight"].fp16),
                model.tensors["down23.bias"].fp16 if "down23.bias" in model.tensors else None,
                conv_mode="dense",
                stride=2,
                act="none",
            )
            for i in range(model.n3):
                cur = add_scale3_block(cur, f"bottleneck.b{i}", model.c3, h8, w8)
            cur = add_upsample2x2(cur, "up32.weight", "up32.bias", "up32", h4, w4)
            if model.skip_mode == "concat":
                cat2 = "dec2_skip_cat"
                nodes.append({"id": cat2, "op": "concat", "axis": 1, "inputs": [cur, skip2]})
                cur = add_conv1x1(
                    "dec2_fuse",
                    cat2,
                    model.tensors["dec2.fuse.weight"].fp16,
                    model.tensors["dec2.fuse.bias"].fp16 if "dec2.fuse.bias" in model.tensors else None,
                    act="none",
                )
            else:
                add2 = "dec2_skip_add"
                nodes.append({"id": add2, "op": "pe", "pe_op": "add", "inputs": [cur, skip2]})
                cur = add2
            for i in range(model.n2):
                cur = add_scale2_block(cur, f"dec2.b{i}", model.c2, h4, w4)
    elif mode in ("post_stem", "post_stem_head"):
        # Post-stem U-Net: [1, C1=16, H/2, W/2] -> [1, C1=16, H/2, W/2] (post_stem)
        # or [1, 32, H/2, W/2] pre-activated sigmoid head outputs (post_stem_head).
        # For post_stem_head, channels 0..3 (rho) scale weights & bias by 2.0 so a single
        # fused sigmoid produces (tanh(z) + 1) / 2 in [0, 1] alongside channels 4..31.
        inputs = [{"name": "x_s1", "c": model.c1, "h": h2, "w": w2}]
        cur = "x_s1"
        for i in range(model.n1):
            cur = add_scale1_block(cur, f"enc1.b{i}", model.c1)
        skip1 = cur
        cur = add_conv3x3(
            "down12",
            cur,
            lower_down2x2_to_conv3x3_s2(model.tensors["down12.weight"].fp16),
            model.tensors["down12.bias"].fp16 if "down12.bias" in model.tensors else None,
            conv_mode="dense",
            stride=2,
            act="none",
        )
        for i in range(model.n2):
            cur = add_scale2_block(cur, f"enc2.b{i}", model.c2, h4, w4)
        if model.n3 > 0:
            skip2 = cur
            cur = add_conv3x3(
                "down23",
                cur,
                lower_down2x2_to_conv3x3_s2(model.tensors["down23.weight"].fp16),
                model.tensors["down23.bias"].fp16 if "down23.bias" in model.tensors else None,
                conv_mode="dense",
                stride=2,
                act="none",
            )
            for i in range(model.n3):
                cur = add_scale3_block(cur, f"bottleneck.b{i}", model.c3, h8, w8)
            cur = add_upsample2x2(cur, "up32.weight", "up32.bias", "up32", h4, w4)
            if model.skip_mode == "concat":
                cat2 = "dec2_skip_cat"
                nodes.append({"id": cat2, "op": "concat", "axis": 1, "inputs": [cur, skip2]})
                cur = add_conv1x1(
                    "dec2_fuse",
                    cat2,
                    model.tensors["dec2.fuse.weight"].fp16,
                    model.tensors["dec2.fuse.bias"].fp16 if "dec2.fuse.bias" in model.tensors else None,
                    act="none",
                )
            else:
                add2 = "dec2_skip_add"
                nodes.append({"id": add2, "op": "pe", "pe_op": "add", "inputs": [cur, skip2]})
                cur = add2
            for i in range(model.n2):
                cur = add_scale2_block(cur, f"dec2.b{i}", model.c2, h4, w4)
        cur = add_upsample2x2(cur, "up21.weight", "up21.bias", "up21", h2, w2)
        if model.skip_mode == "concat":
            cat1 = "dec1_skip_cat"
            nodes.append({"id": cat1, "op": "concat", "axis": 1, "inputs": [cur, skip1]})
            cur = add_conv1x1(
                "dec1_fuse",
                cat1,
                model.tensors["dec1.fuse.weight"].fp16,
                model.tensors["dec1.fuse.bias"].fp16 if "dec1.fuse.bias" in model.tensors else None,
                act="none",
            )
        else:
            add1 = "dec1_skip_add"
            nodes.append({"id": add1, "op": "pe", "pe_op": "add", "inputs": [cur, skip1]})
            cur = add1
        n_dec1 = model.n1 if mode == "post_stem_head" else max(0, model.n1 - 1)
        for i in range(n_dec1):
            cur = add_scale1_block(cur, f"dec1.b{i}", model.c1)
        if mode == "post_stem_head":
            head_w, head_b = lower_convtranspose2x2_to_conv1x1_d2s(
                model.tensors["head.weight"].fp16,
                model.tensors["head.bias"].fp16 if "head.bias" in model.tensors else None,
            )
            head_w = head_w.copy()
            head_w[:4] = (head_w[:4].astype(np.float32) * 2.0).astype("<f2")
            if head_b is not None:
                head_b = head_b.copy()
                head_b[:4] = (head_b[:4].astype(np.float32) * 2.0).astype("<f2")
            cur = add_conv1x1("head", cur, head_w, head_b, act="sigmoid")
    else:
        # Full Pure ANE U-Net (H/2 x W/2 S2D in -> H/2 x W/2 pre-D2S out)
        inputs = [{"name": "x", "c": model.in_channels * 4, "h": h2, "w": w2}]
        stem_w = lower_stem_down2x2_to_conv1x1_s2d(model.tensors["stem.weight"].fp16)
        stem_b = model.tensors["stem.bias"].fp16 if "stem.bias" in model.tensors else None
        cur = add_conv1x1("stem", "x", stem_w, stem_b, act=stem_act)
        for i in range(model.n1):
            cur = add_scale1_block(cur, f"enc1.b{i}", model.c1)
        skip1 = cur
        cur = add_conv3x3(
            "down12",
            cur,
            lower_down2x2_to_conv3x3_s2(model.tensors["down12.weight"].fp16),
            model.tensors["down12.bias"].fp16 if "down12.bias" in model.tensors else None,
            conv_mode="dense",
            stride=2,
            act="none",
        )
        for i in range(model.n2):
            cur = add_scale2_block(cur, f"enc2.b{i}", model.c2, h4, w4)
        if model.n3 > 0:
            skip2 = cur
            cur = add_conv3x3(
                "down23",
                cur,
                lower_down2x2_to_conv3x3_s2(model.tensors["down23.weight"].fp16),
                model.tensors["down23.bias"].fp16 if "down23.bias" in model.tensors else None,
                conv_mode="dense",
                stride=2,
                act="none",
            )
            for i in range(model.n3):
                cur = add_scale3_block(cur, f"bottleneck.b{i}", model.c3, h8, w8)
            cur = add_upsample2x2(cur, "up32.weight", "up32.bias", "up32", h4, w4)
            if model.skip_mode == "concat":
                cat2 = "dec2_skip_cat"
                nodes.append({"id": cat2, "op": "concat", "axis": 1, "inputs": [cur, skip2]})
                cur = add_conv1x1(
                    "dec2_fuse",
                    cat2,
                    model.tensors["dec2.fuse.weight"].fp16,
                    model.tensors["dec2.fuse.bias"].fp16 if "dec2.fuse.bias" in model.tensors else None,
                    act="none",
                )
            else:
                add2 = "dec2_skip_add"
                nodes.append({"id": add2, "op": "pe", "pe_op": "add", "inputs": [cur, skip2]})
                cur = add2
            for i in range(model.n2):
                cur = add_scale2_block(cur, f"dec2.b{i}", model.c2, h4, w4)
        cur = add_upsample2x2(cur, "up21.weight", "up21.bias", "up21", h2, w2)
        if model.skip_mode == "concat":
            cat1 = "dec1_skip_cat"
            nodes.append({"id": cat1, "op": "concat", "axis": 1, "inputs": [cur, skip1]})
            cur = add_conv1x1(
                "dec1_fuse",
                cat1,
                model.tensors["dec1.fuse.weight"].fp16,
                model.tensors["dec1.fuse.bias"].fp16 if "dec1.fuse.bias" in model.tensors else None,
                act="none",
            )
        else:
            add1 = "dec1_skip_add"
            nodes.append({"id": add1, "op": "pe", "pe_op": "add", "inputs": [cur, skip1]})
            cur = add1
        for i in range(model.n1):
            cur = add_scale1_block(cur, f"dec1.b{i}", model.c1)
        head_w, head_b = lower_convtranspose2x2_to_conv1x1_d2s(
            model.tensors["head.weight"].fp16,
            model.tensors["head.bias"].fp16 if "head.bias" in model.tensors else None,
        )
        cur = add_conv1x1("head", cur, head_w, head_b, act="none")

    graph_spec: Dict[str, Any] = {
        "target": target,
        "placement": placement,
        "inputs": inputs,
        "nodes": nodes,
        "output": cur,
    }
    if strip_height is not None:
        graph_spec["strip_height"] = strip_height
    (out_dir / "graph.json").write_text(json.dumps(graph_spec, indent=2) + "\n", encoding="utf-8")
    return graph_spec


# ---------------------------------------------------------------------------
# High-Level Extraction Entry Point
# ---------------------------------------------------------------------------

def extract_from_local_binary(
    input_path: Optional[pathlib.Path],
    out_dir: pathlib.Path,
    out_w: int,
    out_h: int,
    target: str = "h16",
    mode: str = "pure_ane",
    preset: int = 1,
    model_filter: str = "auto",
    schema_path: Optional[pathlib.Path] = None,
    upsample_op: str = "conv_transpose2x2",
    gpconv_mode: str = "split_groups",
    strip_height: Optional[str] = None,
    include_raw_quant: bool = False,
    synthetic: bool = False,
    seed: int = 42,
) -> Dict[str, Any]:
    """Extract FSR 4 weights from a local user DLL/blob (or synthetic weights) and emit VANE artifacts."""
    extracted: Optional[ExtractedModel] = None
    if synthetic:
        extracted = build_synthetic_fsr4_model(
            model_variant=model_filter,
            preset=preset,
            seed=seed,
        )
        dll_sha256 = extracted.dll_sha256
    else:
        if input_path is None or not input_path.is_file():
            raise FileNotFoundError(f"Local FSR 4 binary not found: {input_path}")

        raw_bytes = input_path.read_bytes()
        dll_sha256 = hashlib.sha256(raw_bytes).hexdigest()

        pe = PEParser(raw_bytes).parse()

        if schema_path is not None:
            schema = json.loads(schema_path.read_text(encoding="utf-8"))
            extracted = parse_raw_initializer_with_schema(
                raw_bytes,
                schema,
                str(input_path),
                dll_sha256,
                pe.rtti_providers,
                len(pe.dxbc_offsets),
            )
        elif raw_bytes.startswith(FSR4_PACK_MAGIC):
            extracted = parse_fsr4_weight_container(
                raw_bytes, str(input_path), dll_sha256, pe.rtti_providers, len(pe.dxbc_offsets)
            )
        elif pe.is_pe:
            # 1. Real FSR 4.1.0 / 4.1.2 DLLs discovered via RTTI vtable or .text 6-preset switch
            if pe.discovered_models:
                candidates = list(pe.discovered_models)
                if model_filter != "auto":
                    matched = [m for m in candidates if m.provider == model_filter]
                    if not matched:
                        avail = [m.provider for m in candidates]
                        raise ValueError(
                            f"Requested model '{model_filter}' not found in '{input_path.name}' "
                            f"(discovered providers: {avail})"
                        )
                    chosen = matched[0]
                else:
                    candidates.sort(key=lambda m: PROVIDER_PRIORITY.get(m.provider, 0), reverse=True)
                    chosen = candidates[0]

                if preset not in chosen.preset_blobs:
                    raise ValueError(
                        f"Preset {preset} not found for provider '{chosen.provider}' in '{input_path.name}'"
                    )
                blob_off, blob_sz = chosen.preset_blobs[preset]
                extracted = parse_real_fsr4_initializer_blob(
                    raw_bytes[blob_off:blob_off + blob_sz],
                    provider=chosen.provider,
                    preset=preset,
                    source_path=str(input_path),
                    dll_sha256=dll_sha256,
                    rtti_providers=pe.rtti_providers,
                    dxbc_count=len(pe.dxbc_offsets),
                    fxzf_spirv_count=len(pe.fxzf_spirv_offsets),
                )
            else:
                # 2. Fallback: self-describing FSR4WPK1 packs in PE RCDATA / sections (mock DLLs & test fixtures)
                parsed_packs: List[ExtractedModel] = []
                for _src, off, sz in pe.candidate_init_blobs:
                    chunk = raw_bytes[off:off + sz]
                    if chunk.startswith(FSR4_PACK_MAGIC):
                        parsed_packs.append(
                            parse_fsr4_weight_container(
                                chunk, str(input_path), dll_sha256, pe.rtti_providers, len(pe.dxbc_offsets)
                            )
                        )
                if not parsed_packs:
                    raise RuntimeError(
                        f"Parsed PE32+ '{input_path.name}' (sha256={dll_sha256[:16]}..., "
                        f"RTTI providers={pe.rtti_providers}, DXBC containers={len(pe.dxbc_offsets)}, "
                        f"FXZF SPIR-V={len(pe.fxzf_spirv_offsets)}, RCDATA blobs={len(pe.rcdata_blobs)}): "
                        f"no FSR 4.1 initializer table or FSR4WPK1 pack found. "
                        f"Supply a version-matched --schema <layout.json> mapping the DLL's initializer offsets."
                    )

                def score_pack(m: ExtractedModel) -> Tuple[int, int]:
                    var_ok = 1 if (model_filter == "auto" or m.model_variant == model_filter) else 0
                    pre_ok = 1 if m.preset == preset else 0
                    return (var_ok, pre_ok)

                parsed_packs.sort(key=score_pack, reverse=True)
                extracted = parsed_packs[0]
        else:
            # Auto-detect raw FSR 4.1 InitializerBuffer blob without requiring --schema
            inferred = _validate_real_fsr4_blob_signature(raw_bytes)
            if inferred is not None:
                provider = inferred if model_filter == "auto" else model_filter
                extracted = parse_real_fsr4_initializer_blob(
                    raw_bytes,
                    provider=provider,
                    preset=preset,
                    source_path=str(input_path),
                    dll_sha256=dll_sha256,
                    rtti_providers=[],
                    dxbc_count=0,
                    fxzf_spirv_count=0,
                )
            else:
                raise ValueError(
                    f"Input '{input_path}' is neither a PE32+ DLL, a recognized FSR 4.1 InitializerBuffer, "
                    f"nor an FSR4WPK1 pack; pass --schema for custom raw initializers.bin"
                )

    weight_stats = validate_and_summarize_weights(extracted)

    out_dir.mkdir(parents=True, exist_ok=True)
    graph_dir = out_dir / "graph"
    graph_spec = emit_vane_graph_dir(
        extracted,
        graph_dir,
        out_w=out_w,
        out_h=out_h,
        target=target,
        mode=mode,
        upsample_op=upsample_op,
        gpconv_mode=gpconv_mode,
        strip_height=strip_height,
    )

    # Emit SafeTensors (dequantized FP16 + optional raw quantized + scales)
    st_tensors: Dict[str, Tuple[str, Tuple[int, ...], bytes]] = {}
    total_params = 0
    for name, t in extracted.tensors.items():
        total_params += int(t.fp16.size)
        st_tensors[name] = ("F16", tuple(t.fp16.shape), np.ascontiguousarray(t.fp16, dtype="<f2").tobytes())
        if include_raw_quant and t.dtype_code in (DTYPE_FP8_E4M3FN, DTYPE_FP8_E5M2, DTYPE_INT8):
            st_tensors[f"{name}.quant"] = (DTYPE_NAMES[t.dtype_code], t.shape, t.raw_quant)
            if t.scales is not None:
                st_tensors[f"{name}.scale"] = (
                    "F32",
                    tuple(t.scales.shape),
                    np.ascontiguousarray(t.scales, dtype="<f4").tobytes(),
                )

    st_path = out_dir / "weights.safetensors"
    write_safetensors(
        st_path,
        st_tensors,
        metadata={
            "source_sha256": dll_sha256,
            "arch_version": extracted.arch_version,
            "model_variant": extracted.model_variant,
            "preset": str(extracted.preset),
            "preset_name": PRESET_NAMES.get(extracted.preset, "custom"),
            "mode": mode,
            "target": target,
            "out_width": str(out_w),
            "out_height": str(out_h),
            "abi_version": str(ABI_VERSION),
        },
    )

    # Emit ONNX protobuf
    onnx_path = out_dir / "model.onnx"
    onnx_bytes = build_onnx_model(extracted, out_w=out_w, out_h=out_h, mode=mode)
    onnx_path.write_bytes(onnx_bytes)

    # Emit shader-cache key descriptor (mode 0700 cache dir convention)
    cache_filename = (
        f"{dll_sha256}_{target}_{extracted.model_variant}_p{extracted.preset}_{mode}_{out_w}x{out_h}_v{ABI_VERSION}.hwx"
    )
    cache_info = {
        "dll_sha256": dll_sha256,
        "dll_hash_lo": int(dll_sha256[:16], 16),
        "dll_hash_hi": int(dll_sha256[16:32], 16),
        "arch_version": extracted.arch_version,
        "model_variant": extracted.model_variant,
        "preset": extracted.preset,
        "preset_name": PRESET_NAMES.get(extracted.preset, "custom"),
        "mode": mode,
        "target": target,
        "out_width": out_w,
        "out_height": out_h,
        "abi_version": ABI_VERSION,
        "total_params": total_params,
        "node_count": len(graph_spec["nodes"]),
        "weight_stats": weight_stats,
        "rtti_providers": extracted.rtti_providers,
        "dxbc_containers": extracted.dxbc_count,
        "fxzf_spirv_containers": extracted.fxzf_spirv_count,
        "cache_relative_path": f"~/.cache/aurora-fsr4-ane/{cache_filename}",
        "artifacts": {
            "graph_json": str(graph_dir / "graph.json"),
            "safetensors": str(st_path),
            "onnx": str(onnx_path),
        },
    }
    (out_dir / "cache_key.json").write_text(json.dumps(cache_info, indent=2) + "\n", encoding="utf-8")
    return cache_info


def inspect_local_binary(input_path: pathlib.Path) -> Dict[str, Any]:
    """Inspect a local FSR 4 DLL/blob without writing any extracted weights."""
    raw_bytes = input_path.read_bytes()
    sha = hashlib.sha256(raw_bytes).hexdigest()
    pe = PEParser(raw_bytes).parse()
    return {
        "path": str(input_path),
        "size_bytes": len(raw_bytes),
        "sha256": sha,
        "is_pe": pe.is_pe,
        "machine": hex(pe.machine),
        "image_base": hex(pe.image_base),
        "sections": [dataclasses.asdict(s) for s in pe.sections],
        "rtti_providers": pe.rtti_providers,
        "dxbc_container_count": len(pe.dxbc_offsets),
        "fxzf_spirv_container_count": len(pe.fxzf_spirv_offsets),
        "rcdata_blob_count": len(pe.rcdata_blobs),
        "discovered_models": [
            {
                "provider": m.provider,
                "method": m.method,
                "model_class": m.model_class,
                "presets": {
                    str(p): {"offset": off, "size": sz} for p, (off, sz) in sorted(m.preset_blobs.items())
                },
            }
            for m in pe.discovered_models
        ],
        "candidate_initializer_blobs": [
            {"source": s, "offset": o, "size": sz} for s, o, sz in pe.candidate_init_blobs
        ],
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Runtime-only FSR 4 weight extractor for VANE / Apple Silicon ANE."
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_insp = sub.add_parser("inspect", help="Inspect a local FSR 4 DLL/blob (PE sections, RTTI, DXBC/SPIR-V)")
    p_insp.add_argument("--input", type=pathlib.Path, required=True)

    p_ext = sub.add_parser("extract", help="Extract weights and emit VANE graph + SafeTensors + ONNX")
    p_ext.add_argument("--input", type=pathlib.Path, default=None, help="Local FSR 4 DLL or initializer blob")
    p_ext.add_argument(
        "--synthetic",
        action="store_true",
        help="Generate deterministic random FP16 weights with the exact FSR 4.1.x topology (no DLL required)",
    )
    p_ext.add_argument("--seed", type=int, default=42, help="RNG seed for --synthetic mode (default: 42)")
    p_ext.add_argument("--out-dir", type=pathlib.Path, required=True, help="Output directory")
    p_ext.add_argument("--out-w", type=int, default=1920, help="Target output width (multiple of 8)")
    p_ext.add_argument("--out-h", type=int, default=1080, help="Target output height (multiple of 8)")
    p_ext.add_argument("--target", choices=["h16", "h17"], default="h16")
    p_ext.add_argument(
        "--mode",
        choices=["pure_ane", "hybrid", "stock_scale1", "post_stem", "post_stem_head"],
        default="pure_ane",
    )
    p_ext.add_argument("--preset", type=int, choices=range(6), default=1)
    p_ext.add_argument("--model", choices=["auto", "fp8", "int8", "int8_rdna2", "int8_lite"], default="auto")
    p_ext.add_argument("--schema", type=pathlib.Path, default=None, help="Optional JSON offset schema for raw t18 blob")
    p_ext.add_argument("--upsample-op", choices=["conv_transpose2x2", "p2_split"], default="conv_transpose2x2")
    p_ext.add_argument(
        "--gpconv-mode",
        choices=["split_groups", "block_diag_pconv"],
        default="split_groups",
        help="Lowering for Scale 3 grouped partial conv (cp=32, groups=2)",
    )
    p_ext.add_argument(
        "--strip-height",
        type=str,
        default=None,
        help="Optional strip_height field in graph.json ('off', 'auto', or integer)",
    )
    p_ext.add_argument("--include-raw-quant", action="store_true", help="Also store raw FP8/INT8 + scales in SafeTensors")

    args = ap.parse_args(argv)
    if args.cmd == "inspect":
        info = inspect_local_binary(args.input)
        print(json.dumps(info, indent=2))
        return 0

    if not args.synthetic and args.input is None:
        ap.error("extract requires either --input <dll_or_blob> or --synthetic")

    info = extract_from_local_binary(
        input_path=args.input,
        out_dir=args.out_dir,
        out_w=args.out_w,
        out_h=args.out_h,
        target=args.target,
        mode=args.mode,
        preset=args.preset,
        model_filter=args.model,
        schema_path=args.schema,
        upsample_op=args.upsample_op,
        gpconv_mode=args.gpconv_mode,
        strip_height=args.strip_height,
        include_raw_quant=args.include_raw_quant,
        synthetic=args.synthetic,
        seed=args.seed,
    )
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
