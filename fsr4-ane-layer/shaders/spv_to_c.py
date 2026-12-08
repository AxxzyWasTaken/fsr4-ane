#!/usr/bin/env python3
"""Convert a compiled SPIR-V binary into an embedded C uint32_t header."""

import struct
import sys
from pathlib import Path


def main() -> int:
    if len(sys.argv) != 4:
        print(f"Usage: {sys.argv[0]} <input.spv> <output.h> <symbol_name>", file=sys.stderr)
        return 2

    in_path = Path(sys.argv[1])
    out_path = Path(sys.argv[2])
    sym = sys.argv[3]

    raw = in_path.read_bytes()
    if len(raw) == 0 or (len(raw) % 4) != 0:
        print(f"Invalid SPIR-V size: {len(raw)} bytes", file=sys.stderr)
        return 1

    words = struct.unpack(f"<{len(raw) // 4}I", raw)
    if words[0] != 0x07230203:
        print(f"Invalid SPIR-V magic: 0x{words[0]:08x}", file=sys.stderr)
        return 1

    guard = f"AURORA_FSR4_ANE_SPV_{sym.upper()}_H"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "/* SPDX-License-Identifier: MIT */",
        f"/* Generated from {in_path.name} ({len(raw)} bytes, {len(words)} words) */",
        f"#ifndef {guard}",
        f"#define {guard}",
        "",
        "#include <stddef.h>",
        "#include <stdint.h>",
        "",
        f"static const uint32_t {sym}_words[] = {{",
    ]

    for i in range(0, len(words), 8):
        chunk = ", ".join(f"0x{w:08x}U" for w in words[i : i + 8])
        lines.append(f"    {chunk},")

    lines.extend([
        "};",
        "",
        f"static const size_t {sym}_size = sizeof({sym}_words);",
        "",
        f"#endif /* {guard} */",
        "",
    ])

    out_path.write_text("\n".join(lines), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
