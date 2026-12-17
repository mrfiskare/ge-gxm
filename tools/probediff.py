"""Compare the app's mismatched probe readbacks with a PPSSPP software-renderer oracle.

guest.pixels holds, per failed probe, a 16-byte header (magic, bytes, rows,
expected CRC) and `rows` rows of 480 ABGR8888 pixels. An oracle file holds a
16-byte header and `rows` rows of 512 pixels, as written by the patched
pspautotests exact tests under PPSSPP's software renderer.
"""
from pathlib import Path
import argparse
import struct

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('pixels', type=Path)
p.add_argument('jobs', type=Path, help='jobs.txt from the same run')
p.add_argument('oracle', type=Path, help='directory of <name>.bin oracles')
p.add_argument('--log', type=Path, help='guest.log, to name the failing jobs')
p.add_argument('--only', nargs='*', help='limit to these job names')
p.add_argument('--max', type=int, default=12, help='mismatching pixels to print per job')
args = p.parse_args()

names = [n.strip().removesuffix('.gep') for n in args.jobs.read_text().splitlines() if n.strip()]
failed = []
if args.log:
    for line in args.log.read_text(errors='replace').splitlines():
        if line.startswith('PROBE '):
            f = dict(w.split('=', 1) for w in line.split()[2:] if '=' in w)
            if f['crc'] != f['expected']:
                failed.append(names[int(line.split()[1])])

data = args.pixels.read_bytes()
at = 0
index = 0
while at + 16 <= len(data):
    magic, size, rows, crc = struct.unpack_from('<4sIII', data, at)
    at += 16
    body = data[at:at + rows * 480 * 4]
    at += rows * 480 * 4
    name = failed[index] if index < len(failed) else f'probe{index}'
    index += 1
    if args.only and name not in args.only:
        continue
    path = args.oracle / (name + '.bin')
    if not path.is_file():
        print(f'{name}: no oracle')
        continue
    ref = path.read_bytes()
    refrows, bpp, refcrc = struct.unpack_from('<III', ref, 4)
    print(f'=== {name} rows={rows} (oracle rows={refrows} bpp={bpp} crc={refcrc:08x}, expected {crc:08x})')
    shown = 0
    bad = 0
    columns = {}
    rowset = {}
    for y in range(min(rows, refrows)):
        for x in range(480):
            got = struct.unpack_from('<I', body, (y * 480 + x) * 4)[0]
            want = struct.unpack_from('<I', ref, 16 + (y * 512 + x) * 4)[0]
            if got & 0xffffff != want & 0xffffff:
                bad += 1
                columns[x] = columns.get(x, 0) + 1
                rowset[y] = rowset.get(y, 0) + 1
                if shown < args.max:
                    print(f'  {x},{y}: got {got:08x} want {want:08x}')
                    shown += 1
    print(f'  mismatching pixels: {bad} in {len(rowset)} rows, {len(columns)} columns')
    if bad:
        print('  rows:', sorted(rowset)[:16], '... columns:', sorted(columns)[:16])
