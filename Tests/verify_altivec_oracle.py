#!/usr/bin/env python3
# Copyright (C) 2026 Lubos Dolezel
# SPDX-License-Identifier: GPL-2.0-or-later

"""Verify one 1000-case QEMU-generated block per AltiVec descriptor, without QEMU."""

import hashlib
import math
import struct
import subprocess
import sys
import tempfile
from pathlib import Path


ESTIMATES = {"vrefp", "vrsqrtefp", "vexptefp", "vlogefp"}


def estimate_valid(name: str, output: bytes, cases: bytes) -> bool:
    for number in range(1000):
        block = output[number * 64:(number + 1) * 64]
        source = cases[number * 64 + 16:number * 64 + 32]
        if int.from_bytes(block[28:32], "big") != ((0x10000 if number & 1 else 0) |
                                                    (1 if number & 2 else 0)):
            return False
        if block[32:36] != bytes(4) or block[36:52] != cases[number * 64:number * 64 + 16]:
            return False
        if block[52:] != bytes(12):
            return False
        for lane in range(4):
            xb = int.from_bytes(source[lane * 4:lane * 4 + 4], "big")
            rb = int.from_bytes(block[lane * 4:lane * 4 + 4], "big")
            x = struct.unpack(">f", source[lane * 4:lane * 4 + 4])[0]
            r = struct.unpack(">f", block[lane * 4:lane * 4 + 4])[0]
            if number & 1 and xb & 0x7f800000 == 0 and xb & 0x7fffff:
                x = math.copysign(0.0, x)
            if math.isnan(x):
                if rb & 0x7f800000 != 0x7f800000 or rb & 0x00400000 == 0:
                    return False
                continue
            if name == "vrefp":
                exact = (math.copysign(math.inf, x) if x == 0 else
                         math.copysign(0.0, x) if math.isinf(x) else 1 / x)
                bound = 1 / 4096
            elif name == "vrsqrtefp":
                if x < 0:
                    if not math.isnan(r):
                        return False
                    continue
                exact = (math.copysign(math.inf, x) if x == 0 else
                         0.0 if math.isinf(x) else 1 / math.sqrt(x))
                bound = 1 / 4096
            elif name == "vexptefp":
                if x == -math.inf:
                    exact = 0.0
                elif x == math.inf:
                    exact = math.inf
                else:
                    try:
                        exact = 2 ** x
                    except OverflowError:
                        exact = math.inf
                bound = 1 / 16
            else:
                if x < 0:
                    if not math.isnan(r):
                        return False
                    continue
                exact = -math.inf if x == 0 else math.inf if math.isinf(x) else math.log2(x)
                if math.isfinite(exact) and abs(r - exact) > 1 / 32:
                    return False
                continue
            if number & 1 and math.isfinite(exact) and 0 < abs(exact) < 2 ** -126:
                if r != math.copysign(0.0, exact):
                    return False
                continue
            if math.isfinite(exact) and 0 < abs(exact) < 2 ** -149:
                if r != math.copysign(0.0, exact):
                    return False
                continue
            if math.isfinite(exact) and abs(exact) > (2 - 2 ** -23) * 2 ** 127:
                if r != math.copysign(math.inf, exact):
                    return False
                continue
            if math.isinf(exact):
                if r != exact:
                    return False
            elif exact == 0:
                if r != exact and not (number & 1 and abs(r) < 2 ** -126):
                    return False
            elif not math.isfinite(r) or abs((r - exact) / exact) > bound:
                return False
    return True


def mtvscr_valid(output: bytes, cases: bytes) -> bool:
    for number in range(1000):
        block = output[number * 64:(number + 1) * 64]
        source = cases[number * 64:(number + 1) * 64]
        if block[:16] != source[48:64]:
            return False
        expected_vscr = int.from_bytes(source[28:32], "big") & 0x00010001
        if int.from_bytes(block[28:32], "big") != expected_vscr:
            return False
        if block[32:36] != bytes(4) or block[36:52] != source[:16] or block[52:] != bytes(12):
            return False
    return True


def main() -> int:
    if len(sys.argv) != 4:
        return 2
    runner, table, cases = map(Path, sys.argv[1:])
    failures = 0
    rows = [line.split("\t") for line in table.read_text().splitlines() if line and not line.startswith("#")]
    case_data = cases.read_bytes()
    with tempfile.TemporaryDirectory(prefix="altivec-oracle-") as temporary:
        output = Path(temporary) / "output.bin"
        for instruction, word, dest, expected, comparison in rows:
            for core in ("interpreter", "cached", "jit"):
                subprocess.run([runner, core, word, dest, cases, output], check=True)
                result = output.read_bytes()
                if comparison == "manual":
                    valid = (estimate_valid(instruction, result, case_data)
                             if instruction in ESTIMATES else mtvscr_valid(result, case_data))
                else:
                    actual = hashlib.sha256(result).hexdigest()
                    valid = actual == expected
                if not valid:
                    print(f"{instruction} {core}: compact oracle mismatch")
                    failures += 1
    print(f"{len(rows)} descriptors, {len(rows) * 1000} cases per core, {failures} differences")
    return failures != 0


if __name__ == "__main__":
    raise SystemExit(main())
