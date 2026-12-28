#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Prints the sections of the front end's code that a frame's draws run again
and again, for a linker to put side by side.

A draw runs some 30 KB of code, as much as the first instruction cache of a
Cortex-A9 holds, and four lines at most of one place in it. Spread over the
library as they come, its functions push each other out: in four recorded
frames, simulated with that cache, a fifth to two fifths fewer lines are
fetched again with this order. The code is the same, only its addresses change.

The functions are named by patterns over their demangled names, so that new
hashes don't matter: the most lines fetched for their size come first. A
pattern without a function is reported, not an error.

    hot_order.py [--nm-prefix arm-vita-eabi-] [--symbols] LIBRARY-OR-OBJECT

--symbols: the names of the functions, for lld's --symbol-ordering-file.
"""
import argparse
import re
import subprocess
import sys

HOT = [
    r"^__aeabi_uidivmod$",
    r"prepared::Fixed>::describe$",
    r"models::Models>::place$",
    r"mesh::View>::of$",
    r"^__aeabi_uidiv$",
    r"Visitor>::waits$",
    r"Textures>::again$",
    r"Visitor>::draw_whole::<gefront::Memory>$",
    r"Visitor>::digest_of$",
    r"models::Models>::find::<",
    r"^(memcmp|__aeabi_memcmp|compiler_builtins::mem::.*)$",
    r"Visitor>::draw_prepared$",
    r"models::Models>::key$",
    r"mesh::View>::(verdict|checked)$",
    r"^gefront::mesh::describe$",
    r"Visitor>::draw_waiting::<",
    r"Scratch>::packs$",
    r"mesh::Bounds>::skinned$",
    r"Textures>::palette_digest$",
    r"^(__memcpy_neon|gefront::copy::.*|memcpy|__aeabi_memcpy\d?)$",
    r"vram::Vram>::newer$",
    r"^gefront::fetch::<.*>::\{closure",
    r"prepared::Mixes>::settle$",
    r"texels::TextureCache>::touch$",
    r"vram::Vram>::target$",
    r"VertexFormat>::decode_3d$",
    r"^__(udivmodsi4|aeabi_ul2f|floatuntisf|aeabi_l2f)$",
    r"vram::Vram>::(clean|plain)$",
    r"list::List>::run::<gefront::Memory>$",
    r"gesimd::Matrix>::of$",
    r"^gefront::on_planes$",
    r"Visitor>::carry::<gefront::Memory>$",
    r"list::Windows>::read::<",
    r"VertexFormat>::layout$",
    r"^__(floattisf|floattidf|aeabi_f2lz)$",
    r"TriSetup>::from_xy_i32$",
    r"Textures>::decode$",
    r"gesimd::Matrix>::combined$",
    r"vram::Vram>::claim_depth$",
    r"^gefront::fetch::<gefront::Memory>$",
    r"VertexFormat>::decode_normal$",
    r"^nativeres_core::blend::stencil$",
    r"^gefront::vertex_stq$",
    r"mesh::Mesh>::opaque::<",
    r"^gefront::sprite_uv_planes$",
    r"Textures>::digest_of$",
    r"Visitor>::judge$",
    r"Visitor>::draw_rows::<gefront::Memory>$",
    r"Visitor>::draw_rows::<.*>::\{closure",
    r"ge_state::Matrices>::upload$",
    r"Visitor>::window$",
    r"Derived>::light$",
    r"Visitor>::close$",
    r"Visitor>::flush_immediate::<",
    r"vram::Vram>::release$",
    r"Visitor>::draw_(split|triangles)::<gefront::Memory>$",
    r"^gefront::fetch_from_bytes$",
    r"Visitor>::draw::<gefront::Memory>$",
    r"^gefront::frame_texture$",
    r"^gefront::fixed_plane_with$",
    r"Derived>::transform$",
    r"Visitor>::read_pieces::<gefront::Memory>$",
    r"Visitor>::gather$",
    r"^gefront::to_texel_centers$",
    r"^(memset|__aeabi_memset\d?)$",
    r"vram::Vram>::claim$",
    r"Visitor>::judge::\{closure",
    r"mesh::View>::classify_vertices$",
    r"kept::Kept>::next$",
    r"prepared::Store>::keep$",
    r"geclip::near_point$",
    r"Visitor>::draw_rows::<nativeres_core::patch::CurveMemory<gefront::Memory>>$",
]


def demangled(symbols, candidates):
    """Their names, by the first of these tools that knows Rust's newer names:
    binutils 2.34, which comes with some vitasdks, prints them unchanged."""
    for tool in candidates:
        try:
            known = subprocess.run([tool], input="_RNvCs1234_7mycrate3foo", capture_output=True, text=True).stdout
        except FileNotFoundError:
            continue
        if "mycrate" in known and "::foo" in known:
            return subprocess.run([tool], input="\n".join(symbols), capture_output=True, text=True, check=True).stdout.split("\n")
    sys.exit("%s: none of %s reads Rust's symbol names; binutils 2.36 or later has one that does" % (sys.argv[0], ", ".join(candidates)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("library")
    parser.add_argument("--nm-prefix", default="arm-vita-eabi-")
    parser.add_argument("--symbols", action="store_true")
    args = parser.parse_args()
    headers = subprocess.run([args.nm_prefix + "objdump", "-h", args.library], capture_output=True, text=True, check=True).stdout
    sections = sorted(set(re.findall(r" (\.text\.[^ \n]+)", headers)))
    # (Some are named .text.unlikely.… by the compiler: not what runs often.)
    symbols = [s[len(".text."):] for s in sections]
    names = demangled(symbols, [args.nm_prefix + "c++filt", "c++filt", "rustfilt"])
    names = [re.sub(r"\[[0-9a-f]+\]", "", name) for name in names]
    placed = {}
    for pattern in HOT:
        regex = re.compile(pattern)
        found = [i for i, name in enumerate(names[:len(symbols)]) if regex.search(name)]
        if not found: print(f"hot_order: nothing matches {pattern}", file=sys.stderr)
        for i in found: placed.setdefault(i)
    for i in placed: print(symbols[i] if args.symbols else sections[i])


main()
