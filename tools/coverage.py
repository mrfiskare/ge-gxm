#!/usr/bin/env python3
"""Inventory every GE opcode; do not infer coverage from register storage."""
import argparse
import csv
import re
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('ppsspp', type=Path, help='PPSSPP source checkout')
p.add_argument('csv', type=Path)
args = p.parse_args()
source = (args.ppsspp / 'GPU/ge_constants.h').read_text(encoding='utf-8-sig')
enum = source.split('enum GECommand : uint8_t {', 1)[1].split('};', 1)[0]
names, code = {}, -1
for name, value in re.findall(r'\bGE_CMD_(\w+)\b\s*(?:=\s*(0[xX][\da-fA-F]+|\d+))?\s*,', enum):
    code = int(value, 0) if value else code + 1
    if not 0 <= code <= 255 or code in names:
        raise ValueError(f'Unexpected GE opcode {name}: {code}')
    names[code] = name

groups = [
    ('restricted', 'List walk; control flow without asynchronous GE callback/sync timing', (0,1,2,8,10,11,12,15,16,19,20,255)),
    ('restricted', 'Points, lines/strips, triangle lists/strips/fans and rectangles, the last kind drawn repeated, textured or not; 8/16/32-bit indices or unindexed', (4,18,80,85,88)),
    ('restricted', 'NativeRes patch tessellation; control points indexed or not, textured, skinned, one morph target', (5,6,54,55,56)),
    ('restricted', 'GE matrix/viewport arithmetic, skinning, near clipping and supported culling', (28,29,42,43,58,59,60,61,62,63,66,67,68,69,70,71,76,77,155)),
    ('restricted', 'Morph targets for unskinned transform-mode draws, textured or not, every colour format', tuple(range(44,52))),
    ('restricted', 'Lighting with combined specular only', tuple(range(23,28))+(81,83,84,86,87)+tuple(range(91,155))),
    ('restricted', 'Texture coordinate generation: the texture matrix over the model position, the coordinates read or the normal, projective or not where every corner\'s q is positive; shade mapping from two lights', (64,65,192,193)),
    ('restricted', 'Every buffer a list draws into, up to eight, each with a depth buffer, at any address with a stride and a region of up to 1024 pixels; every draw buffer format; any scissor; the depth range clipped to', (21,22,156,157,158,159,210,212,213,214,215)),
    ('restricted', 'RGB and depth clear; depth comparisons; ABGR8888 bit masks', (35,211,222,231,232,233)),
    ('restricted', 'Texture combine, point/bilinear, fixed and dynamic mip; packed, swizzled, indexed and DXT decoding; buffers narrower than the texture; the draw buffer sampled as a texture', (30,72,73,74,75,208)+tuple(range(160,178))+tuple(range(184,192))+tuple(range(194,203))),
    ('restricted', 'RAM or ordinary VRAM transfer in 16/32-bit rows, overlapping ranges and VRAM mirrors included', (178,179,180,181,234,235,236,238)),
    ('restricted', 'Add/subtract/reverse/min/max/absdiff via destination read; RGB fixed factors', (33,223,224,225)),
    ('restricted', 'ABGR8888 stencil tests with masked pass, fail and depth-fail operations', (36,220,221)),
    ('restricted', 'Fog, dither, alpha/color tests, line antialias and RGB logic operations', (31,32,34,37,39,40,205,206,207,216,217,218,219,226,227,228,229,230)),
    ('restricted', 'Vertices given as registers, each kind drawn as it completes; the state the draw asks for has to be the state the list is in', tuple(range(240,250))),
    ('restricted', 'Texture cache flush; the translation uploads a texture before the draw that reads it, so the wait for an upload has nothing to wait for', (203,204)),
    ('disable-only', 'Only disabled state accepted; no native enabled implementation', (38,)),
]
mapping = {opcode: (status, behavior) for status, behavior, codes in groups for opcode in codes}
if len(mapping) != sum(len(codes) for _, _, codes in groups):
    raise ValueError('Duplicate coverage entry')
with args.csv.open('w', encoding='utf-8', newline='') as stream:
    writer = csv.writer(stream, lineterminator='\n')
    writer.writerow(['opcode', 'ppsspp_name', 'implementation', 'scope'])
    for code in range(256):
        name = names.get(code, '')
        status, scope = mapping.get(code, ('unsupported', 'Submission rejects opcode'))
        if status == 'unsupported' and (not name or name.startswith('UNKNOWN_')):
            status = 'unknown'; scope = 'No semantics assumed; submission rejects opcode'
        writer.writerow([f'{code:02X}', name, status, scope])
