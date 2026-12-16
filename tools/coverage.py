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
    ('restricted', 'Through-mode triangle lists and rectangles; 8/16-bit indices or unindexed', (4,18,80,85,88)),
    ('restricted', 'Matrix upload and unlit in-bounds triangle transforms; no clipping or exact GE arithmetic', (58,59,60,61,62,63,66,67,68,69,70,71,76,77)),
    ('register-only', 'Texture matrix register storage; no implemented texture projection path', (64,65)),
    ('restricted', 'Zero origin, fixed region/depth range, limited framebuffer and inclusive untextured rectangle scissor', (21,22,156,157,158,159,210,212,213,214,215)),
    ('restricted', 'RGB and depth clear; depth comparisons; full-channel RGB masks', (35,211,222,231,232,233)),
    ('restricted', 'Through-mode rectangle texture; single level; packed linear RGBA8888 RAM; nearest; replace', (30,160,168,184,192,194,195,198,199,200,201,203,204)),
    ('restricted', 'Nonoverlapping main-RAM transfer, checked 16/32-bit row copies', (178,179,180,181,234,235,236,238)),
    ('restricted', 'Untextured source-alpha/inverse-source-alpha add equation via native destination read', (33,223)),
    ('disable-only', 'Only disabled state accepted; no native enabled implementation', tuple(range(23,30))+(31,32,34)+tuple(range(36,41))),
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
