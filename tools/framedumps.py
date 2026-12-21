"""Replay PPSSPP's frame dump collection and compare it with what a PSP drew.

  python tools/framedumps.py run    <ppsspp-framedumps> --ppsspp <PPSSPP>
  python tools/framedumps.py report <ppsspp-framedumps> --ppsspp <PPSSPP>

`run` converts every dump (tools/ppplay.py), replays it in the pinned Vita3K
(tools/replay_vita3k.py) and gives it one outcome. It can be stopped at any
time: the same command goes on where it ended, as long as the package, the
converter and the collection are the same. A dump that takes the app down or
hangs it costs only itself; it is tried once more on its own before it counts
as crashed. `report` judges the saved pictures again without replaying.

For a console, `pack` writes the job file for some dumps, and `collect` reads
the log and the pixels back:

  python tools/framedumps.py pack <collection> --only NAMES.txt --file probes.bin
  python tools/framedumps.py collect <collection> --ppsspp <PPSSPP> --file probes.bin --log LOG --pixels PIXELS

Outcomes: `exact` is the PSP's picture, bit for bit. `close` is a picture that
PPSSPP's Tools/image_compare.py, with the settings of the collection's own
tools/compare.py, finds no difference in: no area of three by three pixels off
by more than 12 levels from everything next to it, and no 8x8 block whose mean
is off by more than 8. `wrong` is any other picture. `refused` did not finish
the list, `crashed` did not come back, and `no reference` has a picture but
nothing to compare it with. Nothing from the collection is written outside the
output directory, which is ignored by Git.
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import hashlib
import json
import re
import struct
import subprocess
import sys
import time

import numpy as np
from PIL import Image

import ppplay
import vita3k

TOOLS = Path(__file__).resolve().parent
PIXELS = struct.Struct('<4s3I')
DEPTH = 512*272*2
PICTURE = 272*480*4
DUMP = re.compile(r'^DUMP (\d+) (rc=.*)$', re.M)
GE_COMMANDS = {0x04: 'PRIM', 0xC4: 'CLUTLOAD'}


def fault_command(word):
    """Describe the GE command word retained by ge_fault()."""
    opcode = word >> 24
    return dict(word=f'0x{word:08X}', opcode=f'0x{opcode:02X}', name=GE_COMMANDS.get(opcode, 'unknown'))


def colour_verdict(entry, compared, has_picture, has_reference):
    if entry.get('crashed'):
        return dict(outcome='crashed')
    if entry['rc'] != 0:
        return dict(outcome='refused')
    if not has_picture:
        return dict(outcome='crashed', evidence_error='successful return without a complete colour capture')
    if not has_reference:
        return dict(outcome='no reference')
    return compared


def digest(*paths):
    h = hashlib.sha256()
    for path in paths:
        h.update(path.read_bytes())
    return h.hexdigest()


def commit(collection):
    return subprocess.run(['git', '-C', str(collection), 'rev-parse', 'HEAD'], capture_output=True, text=True, check=True).stdout.strip()


def convert(task):
    """Runs in a worker: one dump to one job file."""
    dump, job, limit = task
    try:
        body, about = ppplay.convert(Path(dump).read_bytes(), limit)
    except (ValueError, struct.error) as error:
        return dict(error=str(error))
    Path(job).write_bytes(body)
    return about


def load(path):
    return np.asarray(Image.open(path).convert('RGB'))[:272, :480].astype(np.int16)


def judge(task):
    """Runs in a worker: one picture against its reference."""
    picture, reference, tools = task
    sys.path.insert(0, tools)
    import image_compare
    options = argparse.Namespace(tolerance=12, radius=1, min_neighbors=5, block=8, block_tolerance=8.0, crop=(480, 272))
    ours, psp = load(picture), load(reference)
    difference = np.abs(ours - psp)
    _, _, area, blocks, bias = image_compare.compare(ours, psp, options)
    area, blocks = int(area.sum()), int(blocks.sum())
    pixels = int(difference.any(axis=2).sum())
    return dict(outcome='exact' if not pixels else 'close' if not area and not blocks else 'wrong',
        pixels=pixels, largest=int(difference.max()), mean=round(float(difference.mean()), 3), area=area, blocks=blocks,
        bias=[round(float(-b), 2) for b in bias], black_reference=not psp.any(), black_picture=not ours.any())


def judge_depth(task):
    """Runs in a worker: one depth buffer against the PSP's, over the part the
    display shows. The GE's depths are whole numbers, so nearly right is a
    count of pixels one apart, and everything else is a difference."""
    ours, reference = task
    data = Path(reference).read_bytes()
    width, height = struct.unpack_from('<2I', data)
    psp = np.frombuffer(data, '<u2', width*height, 8).reshape(height, width)[:272, :480].astype(np.int32)
    with np.load(ours) as held:
        difference = np.abs(held['depth'][:272, :psp.shape[1]][:, :480].astype(np.int32) - psp)
    far = int((difference > 1).sum())
    return dict(depth_outcome='exact' if not difference.any() else 'within one' if not far else 'different',
        depth_pixels=int((difference != 0).sum()), depth_far=far, depth_largest=int(difference.max()))


def parse(log, pixels, names):
    """What the app said about each job, with the picture where there is one."""
    said = {int(i): dict(word.split('=', 1) for word in rest.split()) for i, rest in DUMP.findall(log)}
    started = [int(i) for i in re.findall(r'^JOB (\d+)$', log, re.M)]
    pictures, depths, at = {}, {}, 0
    while at + PIXELS.size <= len(pixels):
        magic, index, rows, _ = PIXELS.unpack_from(pixels, at)
        size = {b'PIXF': PICTURE, b'DEPF': DEPTH}.get(magic)
        if not size or rows != 272:
            raise ValueError(f'the pixel file is damaged at {at}')
        at += PIXELS.size
        if at + size > len(pixels):
            break  # What was being written when the app stopped.
        if magic == b'PIXF':
            pictures[index] = np.frombuffer(pixels, np.uint8, size, at).reshape(272, 480, 4)[:, :, :3]
        else:
            depths[index] = np.frombuffer(pixels, '<u2', size//2, at).reshape(272, 512)
        at += size
    done = {}
    for index, line in said.items():
        fault = int(line['fault'], 16)
        entry = dict(rc=int(line['rc']), fault=line['fault'], stage=int(line['stage']), dropped=int(line['dropped']),
            ops=[] if line['ops'] == '-' else line['ops'].split(','), elapsed_us=int(line['elapsed_us']))
        if entry['rc'] < 0 and fault:
            entry['fault_command'] = fault_command(fault)
        # Older packages read one drawn buffer back instead of video memory.
        entry.update({name: int(line[name]) for name in ('rows', 'columns', 'lost') if name in line})
        done[names[index]] = entry, pictures.get(index), depths.get(index)
    unfinished = [names[i] for i in started if i not in said]
    return done, unfinished


class Run:
    def __init__(self, args):
        self.args = args
        self.collection = args.collection.resolve(strict=True)
        self.dumps = {path.stem: path for path in sorted((self.collection/'dumps').glob('*.ppdmp'))}
        if not self.dumps:
            sys.exit(f'{self.collection} has no dumps/*.ppdmp')
        self.names = list(self.dumps)
        if args.only:
            wanted = [line for line in args.only.read_text(encoding='utf-8').splitlines() if line]
            missing = [name for name in wanted if name not in self.dumps]
            if missing:
                sys.exit(f'not in the collection: {missing[:3]}')
            self.names = wanted
        self.about = dict(collection=commit(self.collection), package=digest(args.vpk), converter=digest(TOOLS/'ppplay.py', TOOLS/'ppdmp.py'),
            platform=args.platform)
        manifest = args.vpk.with_suffix('.build.json')
        self.build = json.loads(manifest.read_text(encoding='utf-8')) if manifest.is_file() else None
        if self.build is not None and self.build['package'] != self.about['package']:
            sys.exit('Build manifest does not belong to this VPK')
        key = hashlib.sha256(json.dumps(self.about, sort_keys=True).encode()).hexdigest()[:12]
        self.home = (args.out/f'{args.platform.split()[0].lower()}-{key}').resolve()
        (self.home/'pictures').mkdir(parents=True, exist_ok=True)
        (self.home/'depth').mkdir(exist_ok=True)
        (self.home/'run.json').write_text(json.dumps(self.about, indent=1))
        self.journal = self.home/'results.jsonl'
        self.sessions = self.home/'sessions.jsonl'
        # What happened to dumps that took a whole run down, kept apart from
        # what they gave when tried again alone.
        self.lost = self.home/'batch-failures.jsonl'
        self.results = {}
        if self.journal.is_file():
            for line in self.journal.read_text(encoding='utf-8').splitlines():
                try:
                    entry = json.loads(line)
                except ValueError:
                    continue  # The line being written when the run was stopped.
                self.results[entry['name']] = entry

    def save(self, name, entry, picture=None, depth=None):
        if picture is not None:
            Image.fromarray(picture).save(self.home/'pictures'/f'{name}.png')
        if depth is not None:
            np.savez_compressed(self.home/'depth'/f'{name}.npz', depth=depth)
        entry = dict(entry, name=name)
        self.results[name] = entry
        with self.journal.open('a', encoding='utf-8') as f:
            f.write(json.dumps(entry) + '\n')

    def convert(self, pool, names, home):
        """Job files for these dumps, and what the converter said of each."""
        home.mkdir(parents=True, exist_ok=True)
        tasks = [(str(self.dumps[name]), str(home/f'{i:04}.gep'), self.args.limit) for i, name in enumerate(names)]
        ready = []
        for name, task, about in zip(names, tasks, pool.map(convert, tasks)):
            if 'error' in about:
                self.save(name, dict(rc=None, refused='converter: ' + about['error']))
            else:
                ready.append((name, Path(task[1]), about))
        return ready

    def replay(self, jobs):
        """One emulator run. Returns the dump that it did not survive."""
        listing = self.home/'jobs.txt'
        listing.write_text('\n'.join(str(path) for _, path, _ in jobs), encoding='utf-8')
        command = [sys.executable, str(TOOLS/'replay_vita3k.py'), '--vpk', str(self.args.vpk), '--job-list', str(listing),
            '--profile', str(self.home/'profile'), '--probes-only', '--stall-timeout', str(self.args.stall_timeout),
            '--timeout', str(self.args.stall_timeout*(len(jobs)+2))]
        text = subprocess.run(command, capture_output=True, text=True, errors='replace').stdout
        found = re.search(r'^Evidence: (.+)$', text, re.M)
        if not found:
            sys.exit('replay_vita3k.py did not run:\n' + text[-2000:])
        evidence = Path(found[1].strip())
        # A rebuild between batches must not mix two binaries in one journal.
        # Use the digest recorded by the replay, before accepting any results.
        identity = evidence/'vpk.sha256'
        if not identity.is_file() or identity.read_text(encoding='ascii').strip() != self.about['package']:
            sys.exit(f'VPK changed during the corpus run; batch not recorded: {evidence}')
        pixels = evidence/'guest.pixels'
        log = (evidence/'guest.log').read_text(errors='replace') if (evidence/'guest.log').is_file() else ''
        done, unfinished = parse(log, pixels.read_bytes() if pixels.is_file() else b'', [name for name, _, _ in jobs])
        about = {name: what for name, _, what in jobs}
        if unfinished:
            ended = re.search(r'^Emulator shutdown: (.+)$', text, re.M)
            with self.lost.open('a', encoding='utf-8') as f:
                f.write(json.dumps(dict(name=unfinished[-1], alone=len(jobs) == 1, completed_before=len(done),
                    previous=list(done)[-1] if done else None, shutdown=ended[1] if ended else None, evidence=evidence.name)) + '\n')
        for name, (entry, *images) in done.items():
            self.save(name, dict(entry, converted=about[name], evidence=evidence.name), *images)
        # The pictures are kept one by one; the raw file is large.
        pixels.unlink(missing_ok=True)
        if 'INIT rc=0' not in log:
            sys.exit(f'the app did not start: see {evidence}')
        return unfinished[-1] if unfinished else None

    def run(self):
        waiting = [name for name in self.names if name not in self.results]
        if waiting:
            with self.sessions.open('a', encoding='utf-8') as f:
                f.write(json.dumps(dict(build=self.build, batch=self.args.batch, limit=self.args.limit,
                    stall_timeout=self.args.stall_timeout, vita3k=f'{vita3k.BUILD}-{vita3k.COMMIT}',
                    queued=len(waiting))) + '\n')
        print(f'{len(self.names)} dumps, {len(waiting)} to do; results in {self.home}', flush=True)
        began, suspects = time.monotonic(), []
        with ProcessPoolExecutor(self.args.workers) as pool:
            while waiting:
                batch, waiting = waiting[:self.args.batch], waiting[self.args.batch:]
                jobs = self.convert(pool, batch, self.home/'jobs')
                while jobs:
                    lost = self.replay(jobs)
                    before = len(jobs)
                    jobs = [job for job in jobs if job[0] not in self.results and job[0] != lost]
                    if lost:
                        suspects.append(lost)
                        print(f'  did not come back: {lost}', flush=True)
                    elif len(jobs) == before:
                        sys.exit('the app stopped without running a job')
                for path in (self.home/'jobs').glob('*.gep'):
                    path.unlink()
                done = sum(name in self.results for name in self.names)
                print(f'{done}/{len(self.names)} after {time.monotonic()-began:.0f} s', flush=True)
            for name in suspects:
                jobs = self.convert(pool, [name], self.home/'jobs')
                if self.replay(jobs) or name not in self.results:
                    self.save(name, dict(rc=None, crashed=True, converted=jobs[0][2]))

    def report(self):
        tools = str((self.args.ppsspp/'Tools').resolve(strict=True))
        judged = [name for name in self.names if self.results.get(name, {}).get('rc') == 0]
        pictures = {name for name in judged if (self.home/'pictures'/f'{name}.png').is_file()}
        colour_refs = {name for name in self.names if (self.collection/'ref'/f'{name}-psp.png').is_file()}
        depth_refs = {name for name in self.names if (self.collection/'ref'/f'{name}-psp-depth.bin').is_file()}
        tasks = {name: (str(self.home/'pictures'/f'{name}.png'), str(self.collection/'ref'/f'{name}-psp.png'), tools)
            for name in judged if name in pictures and name in colour_refs}
        with ProcessPoolExecutor(self.args.workers) as pool:
            verdicts = dict(zip(tasks, pool.map(judge, tasks.values(), chunksize=8)))
        tasks = {name: (str(self.home/'depth'/f'{name}.npz'), str(self.collection/'ref'/f'{name}-psp-depth.bin')) for name in judged
            if name in depth_refs and (self.home/'depth'/f'{name}.npz').is_file()}
        with ProcessPoolExecutor(self.args.workers) as pool:
            depths = dict(zip(tasks, pool.map(judge_depth, tasks.values(), chunksize=8)))
        out = []
        for name in self.names:
            entry = self.results.get(name)
            if entry is None:
                entry, verdict = dict(name=name), dict(outcome='pending')
            else:
                verdict = colour_verdict(entry, verdicts.get(name), name in pictures, name in colour_refs)
            reason = ('reference missing' if name not in depth_refs else
                      'capture missing' if entry.get('rc') == 0 else 'replay incomplete')
            out.append({**entry, **verdict, **depths.get(name, dict(depth_outcome='not compared', depth_reason=reason))})
        totals = Counter(entry['outcome'] for entry in out)
        failures = [json.loads(line) for line in self.lost.read_text(encoding='utf-8').splitlines()] if self.lost.is_file() else []
        names = set(self.names)
        in_batches = {f['name'] for f in failures if not f['alone'] and f['name'] in names}
        alone = {f['name'] for f in failures if f['alone'] and f['name'] in names}
        summary = dict(self.about, vita3k=f'{vita3k.BUILD}-{vita3k.COMMIT}' if self.args.platform == 'Vita3K' else None, dumps=len(self.names),
            build=self.build, comparator=digest(Path(tools)/'image_compare.py'),
            totals={kind: totals[kind] for kind in ('exact', 'close', 'wrong', 'refused', 'crashed', 'no reference')},
            pending=totals['pending'], reference_counts=dict(colour=len(colour_refs), depth=len(depth_refs)),
            depth={kind: sum(entry['depth_outcome'] == kind for entry in out) for kind in ('exact', 'within one', 'different', 'not compared')},
            batch_failures=dict(lost_in_a_batch=len(in_batches), recovered_alone=len(in_batches - alone), lost_alone=len(alone)))
        (self.home/'report.json').write_text(json.dumps(dict(summary, results=out), indent=1), encoding='utf-8')
        print(json.dumps(summary, indent=1))
        print(f'Report: {self.home/"report.json"}')
        return totals['pending'] == 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=('run', 'report', 'pack', 'collect'))
    p.add_argument('collection', type=Path)
    p.add_argument('--ppsspp', type=Path, help='a PPSSPP checkout, for Tools/image_compare.py')
    p.add_argument('--vpk', type=Path, default=Path('build/vita/gecheck.vpk'))
    p.add_argument('--out', type=Path, default=Path('build/framedumps'))
    p.add_argument('--only', type=Path, help='file with the names of the dumps to run, one per line')
    p.add_argument('--batch', type=int, default=100, help='dumps per emulator run (default: %(default)s)')
    p.add_argument('--limit', type=int, default=ppplay.LIMIT, help='most guest memory per dump (default: %(default)s)')
    p.add_argument('--stall-timeout', type=float, default=90, help='seconds one dump may take (default: %(default)s)')
    p.add_argument('--workers', type=int, default=6, help='processes that convert and compare (default: %(default)s)')
    p.add_argument('--file', type=Path, help='the job file for a console')
    p.add_argument('--log', type=Path)
    p.add_argument('--pixels', type=Path)
    args = p.parse_args()
    args.platform = 'Vita' if args.command in ('pack', 'collect') else 'Vita3K'
    if args.command != 'pack' and not args.ppsspp:
        p.error('--ppsspp is needed to compare pictures')
    if not args.vpk.is_file():
        p.error(f'{args.vpk} does not exist: run tools/build.sh first')
    args.vpk = args.vpk.resolve()
    run = Run(args)
    if args.command == 'run':
        run.run()
    elif args.command == 'pack':
        with ProcessPoolExecutor(args.workers) as pool:
            jobs = run.convert(pool, run.names, run.home/'jobs')
        with args.file.open('wb') as f:
            for _, path, _ in jobs:
                f.write(path.read_bytes())
                path.unlink()
        args.file.with_suffix('.json').write_text(json.dumps([(name, about) for name, _, about in jobs]))
        print(f'{len(jobs)} jobs, {args.file.stat().st_size} bytes in {args.file}')
        return
    elif args.command == 'collect':
        jobs = json.loads(args.file.with_suffix('.json').read_text())
        done, unfinished = parse(args.log.read_text(errors='replace'), args.pixels.read_bytes(), [name for name, _ in jobs])
        for name, (entry, *images) in done.items():
            run.save(name, dict(entry, converted=dict(jobs)[name]), *images)
        for name in unfinished:
            run.save(name, dict(rc=None, crashed=True))
        run.names = [name for name, _ in jobs]
    if not run.report():
        sys.exit('Incomplete replay journal; pending dumps were not counted as passes or failures')


if __name__ == '__main__':
    main()
