"""Turn a PPSSPP GE recording into a guest memory snapshot this library can
replay, one job per recorded frame.

The packet layout is PPSSPP's GPU/Debugger/{RecordFormat.h,Playback.cpp}, and
the assembly mirrors its DumpExecute: each resource packet places its bytes in
guest memory and queues the register writes that point at them, and REGISTERS
packets contribute the recorded command words between those writes. Here the
memory is one window the replayer owns, so every address is the window's, and
the draw buffer is the caller's surface rather than the recorded one.

Packets this cannot carry are counted, not hidden: recorded framebuffer and
depth contents, VRAM memsets and copies, and display settings. The replayer
itself drops the commands `ge_accepts` rejects and reports how many.
"""
from pathlib import Path
import argparse
import json
import struct

from ppdmp import packets, recordings

BASE = 0x0800_0000
ALIGN = 16


class Window:
    """A bump allocator over the guest memory the replay owns."""

    def __init__(self, start):
        self.data = bytearray()
        self.start = start
        self.known = {}

    def place(self, payload):
        """Where these bytes are, placing them if they are not there already:
        a recording repeats the same texture or vertex block many times over a
        frame, and PPSSPP's own replay maps each one once."""
        key = bytes(payload)
        if key in self.known:
            return self.known[key]
        pad = -len(self.data) % ALIGN
        self.data += bytes(pad)
        at = self.start + len(self.data)
        self.data += key
        self.known[key] = at
        return at


def frames(data):
    """The packets of each recorded frame, split after a DISPLAY that follows
    commands: a recording opens with its context and display settings, which
    belong to the frame that follows them."""
    frame = []
    for kind, payload in packets(data):
        frame.append((kind, bytes(payload)))
        if kind == 9 and any(k == 1 for k, _ in frame):
            yield frame
            frame = []
    if any(k == 1 for k, _ in frame):
        yield frame


def build(frame, limit, start=0):
    """One frame's command list and the memory it reads, or a reason it cannot
    be built. Returns (list words, window bytes, counts). The data follows the
    list, so this runs twice: once to measure the list, once with the data
    where it will be."""
    commands, queued, chunks = [], [], []
    memcpy_dest = clut_addr = 0
    counts = {'registers': 0, 'resources': 0, 'framebuf': 0, 'skipped-framebuf': 0,
              'memory': 0, 'skipped-memory': 0, 'skipped-display': 0, 'skipped-edram': 0}
    # The recorded low halves of the registers whose upper address bits a
    # resource packet rewrites, as PPSSPP keeps them.
    bufw = [0]*8
    transfer_width = 0
    window = Window(start)
    base_upper = None

    def pointer(cmd, addr, upper_cmd, extra=0):
        nonlocal base_upper
        queued.append((upper_cmd << 24) | ((addr >> 8) & 0x00ff0000) | extra)
        queued.append((cmd << 24) | (addr & 0x00ffffff))

    for kind, payload in frame:
        if kind == 1:
            words = list(struct.unpack_from('<%dI' % (len(payload)//4), payload))
            for word in words:
                op = word >> 24
                if 0xa8 <= op <= 0xaf:
                    bufw[op-0xa8] = word & 0xffff
                if op == 0xb3:
                    transfer_width = word & 0xffff
            commands += queued
            queued = []
            commands += words
            counts['registers'] += len(words)
        elif kind == 0:
            # The saved context is a command list in its own right.
            words = list(struct.unpack_from('<%dI' % (len(payload)//4), payload))
            # Control flow and the registers that only prepare a later
            # command go: every address this replay reads is queued with the
            # data it points at, as PPSSPP's recorder also leaves them out of
            # the command stream it records.
            commands += [w for w in words if w >> 24 not in
                         (0x00, 0x01, 0x02, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0e, 0x0f, 0x10, 0x13, 0x14)]
        elif kind in (2, 3):
            at = window.place(payload)
            pointer(0x01 if kind == 2 else 0x02, BASE + at, 0x10)
            counts['resources'] += 1
        elif kind == 4:
            # A palette the recording holds. When it recorded the address
            # too, the palette was loaded from video memory, so it goes
            # there and the list keeps its own address, which lets a replay
            # that drew that buffer itself read what it drew (ppsspp-ref
            # Playback.cpp DumpExecute::Clut). A palette from anywhere else
            # is placed in the window the replay owns, and the list is
            # pointed at it.
            if clut_addr & 0x3f800000 == 0x04000000:
                chunks.append((clut_addr, bytes(payload)))
                counts['memory'] += 1
            else:
                at = window.place(payload)
                pointer(0xb0, BASE + at, 0xb1)
                counts['resources'] += 1
            clut_addr = 0
        elif kind == 5:
            at = window.place(payload)
            pointer(0xb2, BASE + at, 0xb3, transfer_width)
            counts['resources'] += 1
        elif 0x10 <= kind <= 0x17:
            level = kind - 0x10
            at = window.place(payload)
            pointer(0xa0 + level, BASE + at, 0xa8 + level, bufw[level])
            counts['resources'] += 1
        elif 0x18 <= kind <= 0x1f:
            # A texture the recording found in video memory: the pixels as
            # they were, at the address the game read them from, so a replay
            # that has drawn that buffer itself can use what it drew and one
            # that has not still has something to read (ppsspp-ref
            # Playback.cpp DumpExecute::Framebuf).
            level = kind - 0x18
            address, width, flags = struct.unpack_from('<IiI', payload)
            pointer(0xa0 + level, address, 0xa8 + level, width & 0xffff)
            if not flags & 2 and len(payload) > 16:
                chunks.append((address, bytes(payload[16:])))
                counts['framebuf'] += 1
            else:
                counts['skipped-framebuf'] += 1
        elif kind == 6:
            # A memset the recording saw, which PPSSPP's own replay applies
            # when it lands in video memory and drops otherwise
            # (ppsspp-ref Playback.cpp DumpExecute::Memset).
            dest, value, size = struct.unpack_from('<IiI', payload)
            size = min(size, 0x200000)
            if dest & 0x3f800000 == 0x04000000 and size:
                chunks.append((dest, bytes([value & 0xff])*size))
                counts['memory'] += 1
            else:
                counts['skipped-memory'] += 1
        elif kind == 7:
            memcpy_dest = struct.unpack_from('<I', payload)[0]
        elif kind == 8:
            if memcpy_dest & 0x3f800000 == 0x04000000 and payload:
                chunks.append((memcpy_dest, bytes(payload)))
                counts['memory'] += 1
            else:
                counts['skipped-memory'] += 1
        elif kind == 9:
            counts['skipped-display'] += 1
        elif kind == 10:
            clut_addr = struct.unpack_from('<I', payload)[0]
        elif kind == 11:
            counts['skipped-edram'] += 1
    commands += queued
    if not counts['registers']:
        return None, None, counts, 'no commands'
    # The draw buffer is the caller's surface: point the list at the window's
    # own start with the screen's stride and region, and finish the list.
    head = [0x9c00_0000, 0x9d00_0000 | 512, 0x1500_0000, 0x1600_0000 | (271 << 10) | 479, 0x1300_0000]
    commands = head + commands + [0x0f00_0000, 0x0c00_0000]
    image = bytearray(struct.pack('<%dI' % len(commands), *commands))
    image += bytes(-len(image) % ALIGN)
    if start and len(image) != start:
        return None, None, counts, f'list moved from {start} to {len(image)}'
    image += window.data
    # The GE reads a little past a texture whose buffer is narrower than it
    # is, into whatever the game left there; PPSSPP's own replay maps its
    # resources into a memory block where those reads land on other data.
    image += bytes(64*1024)
    if len(image) > limit:
        return None, None, counts, f'needs {len(image)} bytes'
    # The pixels of video memory the recording holds, each at its own
    # address, after the list and the data it reads.
    pixels = bytearray()
    for address, payload in chunks:
        pixels += struct.pack('<II', address, len(payload)) + payload
        pixels += bytes(-len(payload) % 4)
    return commands, (bytes(image), bytes(pixels)), counts, None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path, help='directory of .ppdmp or .zip recordings')
    p.add_argument('--export', type=Path, required=True)
    p.add_argument('--limit', type=int, default=6*1024*1024)
    p.add_argument('--frames', type=int, default=1, help='frames per recording')
    p.add_argument('--report', type=Path, default=Path('build/dump-replay.json'))
    args = p.parse_args()
    args.export.mkdir(parents=True, exist_ok=True)
    report = []
    for name, data in recordings(args.root):
        # Recordings share leading numbers and member names, so the job
        # takes both, cleaned down to what a file name can hold.
        parts = [Path(part).stem for part in name.split(':')]
        short = '-'.join(''.join(c if c.isalnum() else '_' for c in part).strip('_')[:24] for part in parts)
        for index, frame in enumerate(frames(data)):
            if index >= args.frames:
                break
            try:
                words, _, counts, why = build(frame, args.limit)
                if words is not None:
                    start = (len(words)*4 + ALIGN-1) // ALIGN * ALIGN
                    words, image, counts, why = build(frame, args.limit, start)
                else:
                    image = None
            except (ValueError, struct.error) as error:
                words, image, counts, why = None, None, {}, str(error)
            entry = dict(recording=name, frame=index, counts=counts, skipped=why)
            if image is not None:
                job = f'dump-{short}-{index}'
                # Two recordings of the same report share a short name.
                while (args.export/f'{job}.gep').exists():
                    job += '_'
                # 'GEPD': like a probe job, but the fourth word counts the
                # list's words instead of an expected checksum, and a fifth
                # says how many bytes of video memory follow the list's own.
                memory, pixels = image
                (args.export/f'{job}.gep').write_bytes(
                    struct.pack('<4sIIII', b'GEPD', len(memory), 272, len(words), len(pixels))
                    + memory + pixels)
                entry['job'] = job
                entry['bytes'] = len(memory) + len(pixels)
            report.append(entry)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2))
    built = [r for r in report if 'job' in r]
    print(len(report), 'frames,', len(built), 'built;',
          sum(r['counts'].get('registers', 0) for r in built), 'command words,',
          sum(r['counts'].get('resources', 0) for r in built), 'resources placed')
    for r in report:
        if 'job' not in r:
            print('  skipped', r['recording'], r['frame'], r['skipped'])


if __name__ == '__main__':
    main()
