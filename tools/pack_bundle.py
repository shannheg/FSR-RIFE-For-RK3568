#!/usr/bin/env python3
"""
Pack 64-bit rife_memc ELF + 32-bit libc2filterplugin.so + RK3568 .rknn model
into a single self-contained executable binary: ./rife_memc_bundle

Layout:
  [ rife_memc (64-bit ELF) ]
  [ libc2filterplugin.so (32-bit ELF, optional if --no-plugin) ]
  [ rife_flow.rknn (optional if --no-model) ]
  [ BundleFooter (48 bytes, little-endian, magic = b"RIFEBNDL") ]

Linux executes the leading 64-bit ELF directly and ignores trailing payload bytes.
At startup, rife_memc opens /proc/self/exe, validates the footer + CRC32, and
extracts the embedded .so and .rknn into tmpfs (/dev/rife_rt/) cleanly.
"""

import argparse
import os
import stat
import struct
import zlib

MAGIC = b"RIFEBNDL"
VERSION = 1
# struct BundleFooter (48 bytes, matches src/common/BundleFormat.h):
#   char     magic[8];
#   uint32_t version;
#   uint32_t flags;
#   uint64_t plugin_offset;
#   uint64_t plugin_size;
#   uint64_t model_offset;
#   uint64_t model_size;
#   uint32_t payload_crc32;
#   uint32_t reserved;
FOOTER_FMT = "<8sIIQQQQII"
assert struct.calcsize(FOOTER_FMT) == 56


# 解析命令行参数，校验 64 位主程序与 32 位插件 ELF 格式并拼接模型与 56 字节 CRC32 尾标生成单文件包。
def main():
    parser = argparse.ArgumentParser(description="Pack single-file ./rife_memc executable bundle")
    parser.add_argument("--bin", required=True, help="Path to 64-bit rife_memc ELF executable")
    parser.add_argument("--plugin", required=True, help="Path to 32-bit libc2filterplugin.so")
    parser.add_argument("--model", required=True, help="Path to RK3568 .rknn model file")
    parser.add_argument("--out", required=True, help="Output single-file executable path")
    args = parser.parse_args()

    with open(args.bin, "rb") as f:
        elf_bytes = f.read()
    with open(args.plugin, "rb") as f:
        plugin_bytes = f.read()
    with open(args.model, "rb") as f:
        model_bytes = f.read()

    # Basic ELF sanity checks (64-bit main binary, 32-bit Codec2 filter plugin for v909!)
    if not elf_bytes.startswith(b"\x7fELF") or elf_bytes[4] != 2:
        raise ValueError(f"--bin must be a 64-bit ELF executable (got class={elf_bytes[4]})")
    if not plugin_bytes.startswith(b"\x7fELF") or plugin_bytes[4] != 1:
        raise ValueError(f"--plugin must be a 32-bit ELF .so for v909 c2@1.1-service (got class={plugin_bytes[4]})")

    plugin_offset = len(elf_bytes)
    plugin_size = len(plugin_bytes)
    model_offset = plugin_offset + plugin_size
    model_size = len(model_bytes)

    crc = zlib.crc32(plugin_bytes)
    crc = zlib.crc32(model_bytes, crc) & 0xFFFFFFFF

    footer = struct.pack(
        FOOTER_FMT,
        MAGIC,
        VERSION,
        0,
        plugin_offset,
        plugin_size,
        model_offset,
        model_size,
        crc,
        0,
    )

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "wb") as f:
        f.write(elf_bytes)
        f.write(plugin_bytes)
        f.write(model_bytes)
        f.write(footer)

    # Mark executable (+x) on Unix hosts
    try:
        st = os.stat(args.out)
        os.chmod(args.out, st.st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    except OSError:
        pass

    total_mb = os.path.getsize(args.out) / (1024.0 * 1024.0)
    print(f"[OK] Packed single executable: {args.out} ({total_mb:.2f} MB)")
    print(f"     base ELF (64-bit): {len(elf_bytes):>10d} B @ 0")
    print(f"     plugin   (32-bit): {plugin_size:>10d} B @ {plugin_offset}")
    print(f"     model    (.rknn) : {model_size:>10d} B @ {model_offset}")
    print(f"     payload  CRC32   : 0x{crc:08X}")


if __name__ == "__main__":
    main()
