"""Turn a PPSSPP GE recording into a job the conformance app can replay.

The packet layout is PPSSPP's GPU/Debugger/{RecordFormat.h,Playback.cpp}, and
the order of everything follows its DumpExecute and the PSP replayer that made
the references of hrydgard/ppsspp-framedumps (pspautotests
utils/ppdmp-playback): the saved context is restored, each resource packet
places its bytes in guest memory and queues the register writes that point at
them, REGISTERS packets contribute the recorded command words, and what the
CPU wrote to video memory lands between the draws it came between.

A job is one display list, the memory it reads, and a table of video memory
writes, each with the place in the list it belongs at: the app stalls the list
there, as the game's CPU would have. It also names the buffer the recording
displayed, which is the one to compare with a screenshot.

What this cannot carry is counted, not hidden: see `counts` in the report.
"""
from pathlib import Path
import argparse
import json
import struct

import numpy as np

from ppdmp import packets, recordings

BASE = 0x0800_0000
ALIGN = 16
VRAM = 0x0020_0000
# The app's JOB_MEMORY (app/main.c).
LIMIT = 40 << 20
MAGIC = b'GEPF'
HEADER = struct.Struct('<4s7I')
# Where in the list, destination, bytes per row, bytes between rows, rows,
# and where the bytes are; or, with FILL set, the byte to fill with.
WRITE = struct.Struct('<6I')
FILL = 0xffff_ff00
# Context words that address memory, run the list or load something: every
# address a replay reads is queued with the data it points at.
SKIP = {0x00, 0x01, 0x02, 0x04, 0x05, 0x06, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0e, 0x0f, 0x10, 0x13, 0x14,
        0xc4, 0xea, 0xf7, *range(0xa0, 0xa8)}


class Unplayable(ValueError):
    """A recording that does not make a job, and why."""


def is_vram(address):
    return address & 0x3f80_0000 == 0x0400_0000


def context_words(payload):
    """The command words of a saved context. PPSSPP's old layout holds the
    matrices as plain floats after 209 registers, a palette load and the five
    matrix numbers; the new one is commands throughout, up to an END."""
    words = list(struct.unpack_from('<512I', payload))[17:]
    if 0x0c00_0000 in words:
        return words[:words.index(0x0c00_0000)]
    numbers, floats = words[210:215], iter(words[215:215+148])
    out = words[:209]
    for number, data, size in ((0x2a, 0x2b, 96), (0x3a, 0x3b, 12), (0x3c, 0x3d, 12), (0x3e, 0x3f, 16), (0x40, 0x41, 12)):
        out.append(number << 24)
        out += [data << 24 | next(floats) >> 8 for _ in range(size)]
    return out + numbers


def through_bounds(vtype, data, count):
    """The pixels a through-mode draw can reach, or None if its vertices are
    not simple to read (Playback.cpp ThroughModeBounds)."""
    if not vtype & 0x80_0000 or vtype & 0x1800 or vtype & 0x1c_0000 or not count:
        return None
    offset, align, position = 0, 1, None
    sizes, colors = (0, 1, 2, 4), (0, 0, 0, 0, 2, 2, 2, 4)
    for size, n in ((sizes[vtype >> 9 & 3], (vtype >> 14 & 7) + 1), (sizes[vtype & 3], 2),
                    (colors[vtype >> 2 & 7], 1), (sizes[vtype >> 5 & 3], 3), (sizes[vtype >> 7 & 3], 3)):
        if size:
            offset = (offset + size - 1) & -size
            position = offset
            offset += size*n
            align = max(align, size)
    size = sizes[vtype >> 7 & 3]
    stride = (offset + align - 1) & -align
    if not size or stride*count > len(data):
        return None
    kind = {1: '<i1', 2: '<i2', 4: '<f4'}[size]
    raw = np.frombuffer(data, np.uint8, stride*count).reshape(count, stride)
    xy = raw[:, position:position + 2*size].copy().view(kind).astype(np.float64)
    if not np.all(np.abs(xy) <= 32768) or size == 4 and not np.all(np.abs(xy) <= 4096):
        return None
    low, high = np.trunc(xy).min(axis=0) - 1, np.trunc(xy).max(axis=0) + 1
    return int(low[0]), int(low[1]), int(high[0]), int(high[1])


def needed_targets(frame, version):
    """Which snapshots of a render target hold bytes that a later snapshot
    leaves out as unchanged (Playback.cpp MarkNeededTargets)."""
    needed = set()
    if version < 6:
        return needed
    source = np.full(VRAM >> 8, -1)
    for i, (kind, payload) in enumerate(frame):
        if not 0x18 <= kind <= 0x1f:
            continue
        address, _, flags = struct.unpack_from('<IiI', payload)
        if not is_vram(address):
            continue
        start = address & VRAM-1
        blocks = slice(start >> 8, (start + min(len(payload)-16, VRAM-start) + 255) >> 8)
        if flags & 2:
            needed.update(int(n) for n in np.unique(source[blocks]) if n >= 0 and n & 1 == 1)
        else:
            # The low bit says whether it was a render target's.
            source[blocks] = i*2 | flags & 1
    return {n >> 1 for n in needed}


class Builder:
    def __init__(self, frame, version):
        self.frame, self.version = frame, version
        self.commands, self.queued = [], []
        self.window, self.known = bytearray(), {}
        self.blobs, self.held, self.writes = bytearray(), {}, []
        # Every register as the list last set it, for the state the packets
        # between its commands depend on.
        self.regs = [0]*256
        self.bufw, self.tex = [0]*8, [0]*8
        self.vertices = b''
        # Video memory the list has drawn over, and that the CPU has written.
        self.drawn, self.written = np.zeros(VRAM, bool), np.zeros(VRAM, bool)
        self.areas, self.targets = set(), []
        self.display = None
        self.relocations = []
        self.counts = dict.fromkeys(('registers', 'resources', 'writes', 'write_bytes', 'kept_out', 'other_memory',
            'edram_translation', 'repeated_context', 'writes_over_drawn', 'drawn_over_written', 'prims'), 0)

    def place(self, payload):
        """Where in the window these bytes are. A recording repeats the same
        texture or vertex block many times, and PPSSPP maps each one once."""
        if payload not in self.known:
            self.window += bytes(-len(self.window) % ALIGN)
            self.known[payload] = len(self.window)
            self.window += payload
        self.counts['resources'] += 1
        return self.known[payload]

    def point(self, low, high, at, extra=0):
        """Queue the two register writes for a place in the window, whose
        address is only known once the list's length is."""
        self.queued += [('high', high, at, extra), ('low', low, at, 0)]

    def write(self, address, payload, skip=None):
        """A CPU write to video memory here in the list, around the bytes
        `skip` marks."""
        start = address & VRAM-1
        payload = payload[:VRAM-start]
        if not payload:
            return
        if payload not in self.held:
            self.held[payload] = len(self.blobs)
            self.blobs += payload + bytes(-len(payload) % 4)
        blob, end = self.held[payload], start + len(payload)
        if skip is None or not skip[start:end].any():
            self.emit(start, len(payload), 0, 1, blob)
            return
        edges = np.flatnonzero(np.diff(np.concatenate(([1], skip[start:end].view(np.int8), [1]))))
        runs = edges.reshape(-1, 2)
        self.counts['kept_out'] += len(payload) - int((runs[:, 1]-runs[:, 0]).sum())
        i = 0
        while i < len(runs):
            at, size = int(runs[i][0]), int(runs[i][1]-runs[i][0])
            pitch, rows = int(runs[i+1][0])-at if i+1 < len(runs) else 0, 1
            while i+rows < len(runs) and runs[i+rows][0] == at+rows*pitch and runs[i+rows][1]-runs[i+rows][0] == size:
                rows += 1
            self.emit(start + at, size, pitch, rows, blob + at)
            i += rows

    def emit(self, start, size, pitch, rows, blob):
        # The list runs up to here first, with what was queued for later
        # commands still to come.
        self.writes.append((len(self.commands), start, size, pitch, rows, blob))
        self.counts['writes'] += 1
        self.counts['write_bytes'] += size*rows
        for row in range(rows):
            area = slice(start + row*pitch, start + row*pitch + size)
            self.written[area] = True
            self.counts['writes_over_drawn'] += int(self.drawn[area].any())

    def draw(self, prim):
        """Record what a draw can touch (Playback.cpp MarkDrawn)."""
        r = self.regs
        self.counts['prims'] += 1
        address = (r[0x9c] & 0xff_fff0 | (r[0x9d] & 0xff_0000) << 8) & VRAM-1
        stride, form = r[0x9d] & 0x7fc, r[0xd2] & 3
        depth = (r[0x9e] & 0xff_fff0 | (r[0x9f] & 0xff_0000) << 8) & VRAM-1
        target = (address, r[0x9d] & 0xff_ffff, form, r[0x16] & 0xf_ffff, depth, r[0x9f] & 0xff_ffff)
        bpp = 4 if form == 3 else 2
        x1 = y1 = 0
        x2, y2 = min(r[0x16] & 1023, r[0xd5] & 1023), min(r[0x16] >> 10 & 1023, r[0xd5] >> 10 & 1023)
        if target not in self.targets:
            self.targets.append(target)
            rows = min(y2+1, (VRAM-address) // max(stride*bpp, 1))
            self.counts['drawn_over_written'] += int((self.written & ~self.drawn)[address:address + rows*stride*bpp].any())
        bounds = through_bounds(r[0x12], self.vertices, prim & 0xffff) if prim is not None else None
        if bounds:
            x1, y1, x2, y2 = max(x1, bounds[0]), max(y1, bounds[1]), min(x2, bounds[2]), min(y2, bounds[3])
            if x1 > x2 or y1 > y2:
                return
        self.mark(address, stride*bpp, bpp, x1, y1, x2, y2)
        writes_depth = r[0xd3] & 0x400 if r[0xd3] & 1 else r[0x23] & 1 and not r[0xe7] & 1
        width = r[0x9f] & 0x7fc
        if writes_depth and width:
            self.mark(depth, width*2, 2, 0, y1 & ~7, width-1, y2 | 7)

    def mark(self, *area):
        if area in self.areas:
            return
        self.areas.add(area)
        base, pitch, bpp, x1, y1, x2, y2 = area
        for y in range(y1, y2+1):
            row = base + y*pitch
            self.drawn[min(row + x1*bpp, VRAM):min(row + (x2+1)*bpp, VRAM)] = True

    def registers(self, payload):
        self.commands += self.queued
        self.queued = []
        high = [(t >> 8) & 0xff_0000 if isinstance(t, int) else t for t in self.tex]
        for word, in struct.iter_unpack('<I', payload[:len(payload) & ~3]):
            op = word >> 24
            if 0xa8 <= op <= 0xaf:
                # The game's own address is not one this replay has: the
                # upper bits come from the packet that placed the texture.
                level, width = op-0xa8, word & 0xffff
                same = width == self.bufw[level]
                self.bufw[level] = width
                if same:
                    word = 0
                elif isinstance(high[level], int):
                    word = op << 24 | high[level] | width
                else:
                    word = ('high', op, high[level][0], width)
            elif 0xa0 <= op <= 0xa7:
                word = 0
            if isinstance(word, int):
                self.regs[word >> 24] = word
                if op in (4, 5, 6):
                    self.draw(word if op == 4 else None)
            self.commands.append(word)
            self.counts['registers'] += 1

    def run(self):
        needed = needed_targets(self.frame, self.version)
        copy_to = palette = palette_flags = 0
        initial_palette = False
        i = -1
        while i+1 < len(self.frame):
            i += 1
            kind, payload = self.frame[i]
            if kind == 0:
                if i:
                    # Only the first one is the state the recording starts
                    # from; a later one comes with a palette of its own.
                    self.counts['repeated_context'] += 1
                    if i+1 < len(self.frame) and self.frame[i+1][0] == 4:
                        i += 1
                    continue
                words = [w for w in context_words(payload) if w >> 24 not in SKIP]
                for word in words:
                    self.regs[word >> 24] = word
                self.commands += words
                initial_palette = True
            elif kind == 1:
                initial_palette = False
                self.registers(payload)
            elif kind in (2, 3):
                if kind == 2:
                    self.vertices = payload
                self.point(0x01 if kind == 2 else 0x02, 0x10, self.place(payload))
            elif kind == 4:
                # With an address, the palette goes where the game had it;
                # the list still names that place. Only video memory is
                # there to write to, so any other is moved into the window.
                if palette and is_vram(palette):
                    if not palette_flags & 1:
                        self.write(palette, payload)
                else:
                    self.point(0xb0, 0xb1, self.place(payload))
                    if initial_palette and not palette:
                        # The palette the GE held when the recording began.
                        self.queued += [0xc400_0000 | len(payload)//32 & 0x3f, self.regs[0xb1] or 0xb100_0000,
                                        self.regs[0xb0] or 0xb000_0000]
                        initial_palette = False
                palette = 0
            elif kind == 5:
                self.point(0xb2, 0xb3, self.place(payload), self.regs[0xb3] & 0xffff)
            elif 0x10 <= kind <= 0x17:
                level, at = kind-0x10, self.place(payload)
                if self.tex[level] != (at,):
                    self.point(0xa0+level, 0xa8+level, at, self.bufw[level])
                    self.tex[level] = (at,)
            elif 0x18 <= kind <= 0x1f:
                level = kind-0x18
                address, width, flags = struct.unpack_from('<IiI', payload)
                width &= 0xffff
                if (self.tex[level], self.bufw[level]) != (address, width):
                    self.queued += [(0xa8+level) << 24 | address >> 8 & 0xff_0000 | width, (0xa0+level) << 24 | address & 0xff_ffff]
                    self.tex[level], self.bufw[level] = address, width
                unchanged = self.version >= 6 and flags & 2
                if is_vram(address) and not unchanged and (not flags & 1 or i in needed):
                    self.write(address, payload[16:], self.drawn)
            elif kind == 6:
                address, value, size = struct.unpack_from('<IiI', payload)
                if is_vram(address) and size:
                    start = address & VRAM-1
                    self.emit(start, min(size, VRAM-start), 0, 1, FILL | value & 0xff)
                else:
                    self.counts['other_memory'] += 1
            elif kind == 7:
                copy_to, = struct.unpack_from('<I', payload)
            elif kind == 8:
                if is_vram(copy_to):
                    self.write(copy_to, payload)
                else:
                    self.counts['other_memory'] += 1
            elif kind == 9:
                address, stride, form = struct.unpack_from('<III', payload)
                # A display turned off leaves the last buffer drawn.
                self.display = (address, stride, form & 0xff) if address else None
            elif kind == 10:
                palette, palette_flags = struct.unpack_from('<II', payload)
            elif kind == 11:
                self.counts['edram_translation'] += 1
        self.commands += self.queued
        if not self.counts['prims']:
            raise Unplayable('no draws')
        if not self.display:
            r = self.regs
            self.display = (0x0400_0000 | (r[0x9c] & 0x1f_fff0), r[0x9d] & 0x7fc, r[0xd2] & 3)

    def prelude(self):
        """Clear every buffer the list draws into. Nothing else says what
        they held, and the last job must not show through."""
        out = []
        for address, width, form, region, depth, depth_width in self.targets:
            right, bottom = region & 1023, region >> 10
            at = self.place(struct.pack('<I3hxxI3hxx', 0, 0, 0, 0, 0, right+1, bottom+1, 0))
            out += [0x9c00_0000 | address, 0x9d00_0000 | width, 0xd200_0000 | form, 0x9e00_0000 | depth,
                    0x9f00_0000 | depth_width, 0x1500_0000, 0x1600_0000 | region, 0xd400_0000,
                    0xd500_0000 | min(bottom, 271) << 10 | min(right, 479), 0xd300_0701, 0x1280_011c,
                    ('high', 0x10, at, 0), ('low', 0x01, at, 0), 0x0406_0002]
        return out + [0xd300_0000]

    def job(self, limit):
        head = self.prelude()
        commands = head + self.commands + [0x0f00_0000, 0x0c00_0000]
        start = (len(commands)*4 + ALIGN-1) // ALIGN * ALIGN
        for i, word in enumerate(commands):
            if not isinstance(word, int):
                half, op, at, extra = word
                address = BASE + start + at
                commands[i] = op << 24 | (address & 0xff_ffff if half == 'low' else address >> 8 & 0xff_0000 | extra)
        memory = struct.pack('<%dI' % len(commands), *commands)
        memory += bytes(start - len(memory)) + self.window
        # The GE reads a little past a texture whose buffer is narrower than
        # it is. A multiple of four, so the app can read whole words.
        memory += bytes(64*1024 + -len(memory) % 4)
        if len(memory) > limit:
            raise Unplayable(f'needs {len(memory)} bytes of memory')
        address, stride, form = self.display
        writes = b''.join(WRITE.pack(4*(len(head) + at), *rest) for at, *rest in self.writes)
        return HEADER.pack(MAGIC, len(memory), 272, len(commands), len(self.writes), len(self.blobs), address,
                           stride | form << 16) + memory + writes + self.blobs


def convert(data, limit=LIMIT):
    """A recording as a job and what there is to know about it."""
    version, = struct.unpack_from('<I', data, 8)
    builder = Builder([(kind, bytes(payload)) for kind, payload in packets(data)], version)
    builder.run()
    job = builder.job(limit)
    address, stride, form = builder.display
    return job, dict(counts=builder.counts, targets=[list(t) for t in builder.targets], bytes=len(job),
                     display=dict(address=address, stride=stride, format=form))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('root', type=Path, help='directory of .ppdmp or .zip recordings')
    p.add_argument('--export', type=Path, required=True)
    p.add_argument('--limit', type=int, default=LIMIT, help='most guest memory a job may need (default: %(default)s)')
    p.add_argument('--report', type=Path, default=Path('build/dump-replay.json'))
    args = p.parse_args()
    args.export.mkdir(parents=True, exist_ok=True)
    report, taken = [], set()
    for name, data in recordings(args.root):
        entry = dict(recording=name)
        parts = [Path(part).stem for part in name.split(':')]
        job = 'dump-' + '-'.join(''.join(c if c.isalnum() else '_' for c in part).strip('_')[:60] for part in parts)
        while job in taken:
            job += '_'
        taken.add(job)
        try:
            body, about = convert(data, args.limit)
            (args.export/f'{job}.gep').write_bytes(body)
            entry.update(about, job=job)
        except (ValueError, struct.error) as error:
            entry['skipped'] = str(error)
        report.append(entry)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2))
    print(len(report), 'recordings,', sum('job' in r for r in report), 'jobs')
    for r in report:
        if 'job' not in r:
            print('  skipped', r['recording'], r['skipped'])


if __name__ == '__main__':
    main()
