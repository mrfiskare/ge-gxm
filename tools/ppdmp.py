"""Bounded reader and command coverage audit for PPSSPPGE v2–6 recordings.

Layout: PPSSPP GPU/Debugger/{RecordFormat.h,Playback.cpp}. Never extracts ZIP
members onto the filesystem. Only REGISTERS packets contain live GE opcodes.
"""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import struct
import zipfile

import cramjam

LIMIT = 128 << 20
COMMAND = struct.Struct('<BII')
MIN = {0:2048, 6:12, 7:4, 9:12, 10:8, 11:4, **dict.fromkeys(range(24,32),16)}


def packets(data, places=False):
    """Each packet's kind and bytes and, with `places`, the offset of those
    bytes and the buffer they are part of."""
    magic, version = struct.unpack_from('<8sI', data)
    if magic != b'PPSSPPGE' or not 2 <= version <= 6:
        raise ValueError('unsupported header')
    pos = 12 if version <= 3 else 24
    count, size = struct.unpack_from('<II', data, pos)
    pos += 8

    def unpack(length):
        nonlocal pos
        packed, = struct.unpack_from('<I', data, pos)
        pos += 4
        if length > LIMIT or packed > len(data)-pos:
            raise ValueError('invalid section size')
        src = memoryview(data)[pos:pos+packed]
        pos += packed
        dest = bytearray(length)
        codec = cramjam.snappy.decompress_raw_into if version < 5 else cramjam.zstd.decompress_into
        if codec(src, dest) != length:
            raise ValueError('unexpected expanded size')
        return memoryview(dest)

    commands = unpack(count * COMMAND.size)
    buf = unpack(size)
    for kind, length, start in COMMAND.iter_unpack(commands):
        if 12 <= kind < 16 or kind > 31 or length < MIN.get(kind, 0) or start+length > size:
            raise ValueError(f'invalid packet {kind} at {start} length {length}')
        yield (kind, buf[start:start+length], start, buf) if places else (kind, buf[start:start+length])


def recordings(root):
    for path in sorted(root.rglob('*')):
        if not path.is_file():
            continue
        if path.suffix.lower() == '.zip':
            with zipfile.ZipFile(path) as archive:
                for entry in archive.infolist():
                    if entry.filename.lower().endswith('.ppdmp'):
                        if entry.file_size > LIMIT:
                            raise ValueError(f'oversized dump {path}')
                        yield str(path.relative_to(root))+':'+entry.filename, archive.read(entry)
        elif path.suffix.lower()=='.ppdmp':
            if path.stat().st_size > LIMIT:
                raise ValueError(f'oversized dump {path}')
            yield str(path.relative_to(root)), path.read_bytes()


def audit(root, coverage):
    with coverage.open(encoding='utf8') as f:
        rows = {int(r['opcode'],16):r for r in csv.DictReader(f)}
    aggregate = Counter()
    results = []
    for name,data in recordings(root):
        ops, kinds = Counter(), Counter()
        for kind, payload in packets(data):
            kinds[kind] += 1
            if kind == 1:
                ops.update(payload[3::4])
        aggregate.update(ops)
        results.append(dict(name=name, packets=kinds, registers=ops,
                            unsupported=[rows[i]['ppsspp_name'] for i in sorted(ops)
                                         if rows[i]['implementation'] in ('unsupported','unknown')]))
    if not results:
        raise ValueError('No recordings found')
    return {'recordings':results, 'checklist':[dict(row, occurrences=aggregate[i]) for i,row in rows.items()]}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--coverage',type=Path,default=Path('build/coverage.csv'))
    parser.add_argument('--output',type=Path,default=Path('build/dump-audit.json'))
    args = parser.parse_args()
    result = audit(args.root,args.coverage)
    args.output.write_text(json.dumps(result, indent=2))
    print(len(result['recordings']), 'recordings,', sum(r['occurrences'] for r in result['checklist']), 'GE words')
    print('Most frequent unsupported operations:', sorted(((r['occurrences'],r['ppsspp_name']) for r in result['checklist']
            if r['implementation']=='unsupported' and r['occurrences']),reverse=True)[:20])
