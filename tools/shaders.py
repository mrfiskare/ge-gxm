#!/usr/bin/env python3
"""Embed the pinned NativeRes GXP assets without a runtime compiler."""
import pathlib
import struct
import sys

root, output = map(pathlib.Path, sys.argv[1:3])


def for_vita3k(data):
    """Has Vita3K 4691 run this program as the console does.

    SMLSI can give the registers of the instructions after it offsets of their
    own. Vita3K adds the first one, which is not always 0, only to those that
    repeat; the compiler counts on it for loads and additions as well.
    """
    data = bytearray(data)
    for count, start in ((0x3c, 0x40), (0x44, 0x48)):
        first = 0
        for i in range(struct.unpack_from("<I", data, count)[0]):
            at = start + struct.unpack_from("<I", data, start)[0] + 8*i
            low, high = struct.unpack_from("<II", data, at)
            if high >> 20 == 0xfa1:
                first = low >> 24 & 3 if high & 8 else 0
            else:
                add = first*{0xe8: 1, 0x08: 2}.get(high >> 24, 0)
                struct.pack_into("<I", data, at, low & ~(127 << 21) | ((low >> 21) + add & 127) << 21)
    return bytes(data)


# By lights, bones and texture coordinates (shaders/mesh.cg).
MESHES = tuple(f"mesh_{lights}{bones}{texgen}_v" for lights in range(3) for bones in (0, 4, 8) for texgen in range(3))
lines = ["/* NativeRes shader assets, GPL-3.0-or-later. See THIRD_PARTY.md. */"]
for name in ("nativeres_color_v", "nativeres_color_f", "nativeres_texture_v", "nativeres_texture_tint_f",
             "nativeres_color_read_f", "nativeres_textured_v", "nativeres_textured_fix_ge_f",
             "nativeres_textured_read_nodepth_f", "planes_f", "pixel_f", "pixel_v", "depth_f", "pixel_depth_f",
             "pixel_fixed_f", "pixel_fixed_depth_f", "depth_load_f", "recast_f",
             "pixel_fast_f", "pixel_fast_depth_f", "pixel_fast_lin_depth_f",
             "pixel_fast_batched_f", "pixel_fast_depth_batched_f", "pixel_fast_lin_depth_batched_f",
             "pixel_quick_plain_f", "pixel_quick_textured_f",
             "quick_plain_f", "quick_plain_tested_f", "quick_textured_f", "quick_textured_tested_f",
             "quick_plain_read_f", "quick_textured_read_f",
             "quick_short_f", "quick_short_fog_f", "quick_short_tested_f", "quick_short_fog_tested_f") + MESHES:
    folder = root if name.startswith('nativeres_') else pathlib.Path('shaders')
    data = (folder / f"{name}.gxp").read_bytes()
    if data[:4] != b"GXP\0":
        raise ValueError(f"Invalid GXP: {name}")
    if "--vita3k" in sys.argv[3:] and name in MESHES:
        data = for_vita3k(data)
    lines.append(f"static const _Alignas(16) unsigned char {name}[] = {{")
    for start in range(0, len(data), 16):
        lines.append("    " + ", ".join(f"0x{byte:02x}" for byte in data[start:start+16]) + ",")
    lines.append("};")
lines.append("static const unsigned char *const mesh_programs[] = {" + ", ".join(MESHES) + "};")
output.write_text("\n".join(lines) + "\n", encoding="ascii")
