"""Make GXM replay jobs ending immediately after selected recorded draw commands."""
import argparse
from pathlib import Path
import struct

import ppplay

DRAW = {4, 5, 6}
CONTROL = {8, 9, 10, 11, 14}


def cuts(job, draws, display=None):
    magic, size, rows, words, writes, blob_size, address, format_word = ppplay.HEADER.unpack_from(job)
    start = ppplay.HEADER.size
    table = start + size
    blobs = table + writes*ppplay.WRITE.size
    if magic != ppplay.MAGIC or words*4 > size or len(job) != blobs + blob_size:
        raise ValueError('not a complete GEPF job')
    memory = job[start:table]
    commands = [w for w, in struct.iter_unpack('<I',memory[:words*4])]
    if any(w>>24 in CONTROL for w in commands):
        raise ValueError('cut requires the straight-line list generated from a framedump')
    boundaries = [i+1 for i,w in enumerate(commands) if w>>24 in DRAW]
    feed = list(ppplay.WRITE.iter_unpack(job[table:blobs]))
    if display is not None:
        address, stride, form = display
        format_word = stride | form<<16
    for draw in draws:
        if not 1 <= draw <= len(boundaries):
            raise ValueError(f'draw {draw} outside 1..{len(boundaries)}')
        end = boundaries[draw-1]
        if end+2 > words:
            raise ValueError('job is missing its FINISH and END space')
        at = end*4
        # Preserve relocated addresses. Drop writes at and beyond the first
        # replaced command so a later CPU upload cannot alter this readback.
        before = [w for w in feed if w[0] < at]
        prefix = memory[:at] + struct.pack('<II', 0x0f000000, 0x0c000000) + memory[at+8:]
        header = ppplay.HEADER.pack(magic,size,rows,end+2,len(before),blob_size,address,format_word)
        yield draw, header + prefix + b''.join(ppplay.WRITE.pack(*w) for w in before) + job[blobs:]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recording', type=Path, help='one .ppdmp recording or converted .gep job')
    parser.add_argument('output', type=Path, help='local output directory')
    parser.add_argument('draw', nargs='+', type=int, help='1-based PRIM/BEZIER/SPLINE counts')
    parser.add_argument('--display', nargs=3, type=lambda s: int(s,0), metavar=('ADDR','STRIDE','FORMAT'),
                        help='read an offscreen buffer instead of the recorded display')
    args = parser.parse_args()
    job = args.recording.read_bytes()
    if args.recording.suffix == '.ppdmp':
        job, _ = ppplay.convert(job)
    args.output.mkdir(parents=True, exist_ok=True)
    paths = []
    for draw, body in cuts(job, args.draw, args.display):
        path = args.output/f'draw-{draw:06}.gep'
        path.write_bytes(body)
        paths.append(str(path.resolve()))
    (args.output/'jobs.txt').write_text('\n'.join(paths)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
