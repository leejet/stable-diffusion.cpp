#!/usr/bin/env python3
"""Check that a Windows ROCm build directory actually loads on Windows.

Windows refuses PE images whose SizeOfImage approaches 2 GiB and fails the load
with ERROR_BAD_EXE_FORMAT (WinError 193 / 0xC000007B). The failure is silent
from the outside: the packaged zip looks complete, but sd-cli.exe exits with
0xC000007B without printing anything. A multi-arch HIP build embeds the device
code of every GPU target into a single .hip_fat section, so this guard checks
the image size and runs the shipped binary before the artifact is packaged.

Usage:
    python scripts/check_windows_artifact.py --dir build/bin
"""

import argparse
import os
import re
import struct
import subprocess
import sys

PE32_PLUS_MAGIC = 0x20B
DEFAULT_MAX_IMAGE_GIB = 1.75
COMMIT_RE = re.compile(r"commit\s+(unknown|[0-9a-fA-F]{7,40})")


def read_pe(path):
    """Return (size_of_image, [(name, virtual_address, virtual_size), ...])."""
    with open(path, "rb") as f:
        dos = f.read(0x40)
        if len(dos) < 0x40 or dos[:2] != b"MZ":
            raise ValueError(f"{path}: not a PE file")
        pe_off = struct.unpack_from("<I", dos, 0x3C)[0]
        f.seek(pe_off)
        hdr = f.read(24)
        if hdr[:4] != b"PE\0\0":
            raise ValueError(f"{path}: bad PE signature")
        num_sections = struct.unpack_from("<H", hdr, 6)[0]
        opt_size = struct.unpack_from("<H", hdr, 20)[0]
        opt = f.read(opt_size)
        if len(opt) < opt_size:
            raise ValueError(f"{path}: truncated optional header")
        magic = struct.unpack_from("<H", opt, 0)[0]
        if magic != PE32_PLUS_MAGIC:
            raise ValueError(f"{path}: not a PE32+ image (magic 0x{magic:x})")
        size_of_image = struct.unpack_from("<I", opt, 56)[0]
        sections = []
        for _ in range(num_sections):
            sh = f.read(40)
            if len(sh) < 40:
                raise ValueError(f"{path}: truncated section table")
            name = sh[:8].rstrip(b"\0").decode("ascii", "replace")
            virtual_size, virtual_address = struct.unpack_from("<II", sh, 8)
            sections.append((name, virtual_address, virtual_size))
        return size_of_image, sections


def check_image(path, max_image_bytes):
    failures = []
    size_of_image, sections = read_pe(path)
    gib = size_of_image / float(1 << 30)
    biggest = max(sections, key=lambda s: s[2])
    print(f"  {os.path.basename(path)}: SizeOfImage {size_of_image} B ({gib:.3f} GiB), "
          f"largest section {biggest[0]} {biggest[2] / float(1 << 30):.3f} GiB")
    if size_of_image > max_image_bytes:
        failures.append(
            f"{os.path.basename(path)}: SizeOfImage {gib:.3f} GiB exceeds the "
            f"{max_image_bytes / float(1 << 30):.2f} GiB loader ceiling "
            f"(the image will fail to load with 0xC000007B)")
    for name, virtual_address, virtual_size in sections:
        if virtual_address + virtual_size > size_of_image:
            failures.append(
                f"{os.path.basename(path)}: section {name} ends at "
                f"0x{virtual_address + virtual_size:x}, beyond SizeOfImage")
    return failures


def check_launch(bin_dir):
    exe = os.path.join(bin_dir, "sd-cli.exe")
    if not os.path.exists(exe):
        return [f"{exe}: missing"]
    env = dict(os.environ)
    env["PATH"] = os.path.abspath(bin_dir) + os.pathsep + env.get("PATH", "")
    try:
        result = subprocess.run([exe, "--version"], env=env, capture_output=True,
                                text=True, errors="replace", timeout=180)
    except subprocess.TimeoutExpired:
        return [f"{exe}: --version timed out"]
    output = (result.stdout or "") + (result.stderr or "")
    if result.returncode != 0:
        code = result.returncode & 0xFFFFFFFF
        hint = ""
        if code == 0xC0000135:
            hint = " (STATUS_DLL_NOT_FOUND: the HIP runtime is not on PATH)"
        elif code == 0xC000007B:
            hint = " (STATUS_INVALID_IMAGE_FORMAT: the image exceeds the PE loader limits)"
        return [f"{exe}: --version exited with rc={result.returncode} "
                f"(0x{code:08x}); expected 0{hint}"]
    match = COMMIT_RE.search(output)
    if not match:
        return [f"{exe}: --version printed no commit line (output: {output.strip()[:200]!r})"]
    print(f"  sd-cli.exe --version: commit {match.group(1)}")
    return []


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", default="build/bin",
                        help="directory holding stable-diffusion.dll and sd-cli.exe (default: build/bin)")
    parser.add_argument("--max-image-gib", type=float, default=DEFAULT_MAX_IMAGE_GIB,
                        help="maximum SizeOfImage in GiB (default: %(default)s)")
    args = parser.parse_args()

    bin_dir = os.path.abspath(args.dir)
    dll = os.path.join(bin_dir, "stable-diffusion.dll")
    if not os.path.exists(dll):
        print(f"error: {dll} not found")
        return 1

    print(f"checking {bin_dir}")
    failures = []
    try:
        failures += check_image(dll, int(args.max_image_gib * (1 << 30)))
    except (OSError, ValueError) as exc:
        failures.append(str(exc))
    failures += check_launch(bin_dir)

    if failures:
        print("\nFAILED:")
        for item in failures:
            print(f"  - {item}")
        return 1
    print("\nOK: artifact loads on Windows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
