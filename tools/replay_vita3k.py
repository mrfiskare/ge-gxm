"""Run this project's VPK in Vita3K and save the evidence.

  python tools/replay_vita3k.py

It uses the official Vita3K build pinned in tools/vita3k.py, which it downloads
on first use, and needs no Vita firmware. The run generates its own
configuration and profile under build/, so it neither reads nor changes the
Vita3K settings, apps or saves you already have. Evidence goes to a new
build/vita3k-<time>/ directory for each run. The exit code is 0 if every case
passed; whether the emulator also shut down cleanly is reported separately.
"""
from collections import Counter
from pathlib import Path
import argparse
import hashlib
import re
import shutil
import subprocess
import time

import vita3k

TITLE = 'GEGPU0001'
p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
vita3k.add_arguments(p)
p.add_argument('--vpk', type=Path, default=Path('build/vita/gecheck.vpk'))
p.add_argument('--profile', type=Path, default=vita3k.PROFILE,
    help='disposable Vita3K data directory, created if missing (default: %(default)s)')
p.add_argument('--timeout', type=float, default=600, help='seconds to wait for the results (default: %(default)s)')
p.add_argument('--async-pipelines', action='store_true')
p.add_argument('--cold', action='store_true', help="start without this title's shader cache, and keep the new one as evidence")
p.add_argument('--probes', type=Path, help='directory of external geprobe snapshots')
p.add_argument('--job-list', type=Path, help='file naming the snapshots to run, one path per line, instead of --probes')
p.add_argument('--stall-timeout', type=float, help='give up when the log has not grown for this many seconds')
p.add_argument('--probes-only', action='store_true', help='skip the built-in suite (debugging loop)')
p.add_argument('--trace-dumps', action='store_true', help='log recorded frame render and write checkpoints')
p.add_argument('--warm-from', type=Path, help='shader-cache-generated directory from a matching cold run')
args = p.parse_args()
if not args.vpk.is_file():
    p.error(f'{args.vpk} does not exist: run tools/build.sh first')
digest = hashlib.sha256(args.vpk.read_bytes()).hexdigest()
if args.probes and args.job_list:
    p.error('pass either --probes or --job-list')
jobs = [Path(line) for line in args.job_list.read_text(encoding='utf-8').splitlines() if line] if args.job_list else \
    sorted(args.probes.glob('*.gep')) if args.probes else []
if (args.probes or args.job_list) and not jobs:
    p.error('no .gep jobs')
if args.warm_from:
    seed = args.warm_from.resolve(strict=True)
    if (seed.parent / 'vpk.sha256').read_text().strip() != digest:
        p.error('the warm seed belongs to a different package')

exe = vita3k.resolve(args)
profile = args.profile.resolve()
app = profile / 'ux0/app' / TITLE
data = profile / 'ux0/data'
data.mkdir(parents=True, exist_ok=True)
evidence = Path('build').resolve() / ('vita3k-' + str(time.time_ns()))
evidence.mkdir(parents=True)
print(f'Evidence: {evidence.relative_to(Path.cwd())}', flush=True)

# Only this title's own files, left by an earlier run, are replaced.
shutil.rmtree(app, ignore_errors=True)
log, stop, pixels, probes, quick, trace = (data / f'gegpu0001.{x}' for x in ('log', 'stop', 'pixels', 'probes', 'quick', 'trace'))
for path in (log, stop, pixels, probes, quick, trace):
    path.unlink(missing_ok=True)
if jobs:
    with probes.open('wb') as f:
        for job in jobs:
            with job.open('rb') as source:
                shutil.copyfileobj(source, f, 1 << 20)
    (evidence / 'jobs.txt').write_text('\n'.join(job.name for job in jobs), encoding='utf-8')
if args.probes_only:
    quick.write_bytes(b'1\n')
if args.trace_dumps:
    trace.write_bytes(b'1\n')
(evidence / 'vpk.sha256').write_text(digest + '\n')
config = evidence / 'config.yml'
config.write_text(vita3k.CONFIG.format(profile=profile.as_posix(), pipelines=str(args.async_pipelines).lower()), encoding='utf-8')

# Vita3K keeps its shader cache beside the executable or in its data directory.
caches = [root / 'cache/shaders' / TITLE for root in (exe.parent, profile)]
if args.cold or args.warm_from:
    for cache in caches:
        shutil.rmtree(cache, ignore_errors=True)
    if args.warm_from:
        for cache in caches:
            shutil.copytree(seed, cache)

with (evidence / 'emulator.log').open('wb') as output:
    proc = subprocess.Popen([str(exe), '--config-location', str(config), '--frontend', 'sdl',
        str(args.vpk.resolve())], cwd=evidence, env=vita3k.environment(), stdout=output, stderr=subprocess.STDOUT)
    try:
        until = time.monotonic() + args.timeout
        grew, size = time.monotonic(), 0
        while time.monotonic() < until and proc.poll() is None:
            result = log.read_text(errors='replace') if log.is_file() else ''
            if 'PRESENTED' in result or 'DONE' in result:
                break
            if len(result) != size:
                grew, size = time.monotonic(), len(result)
            elif args.stall_timeout and time.monotonic() - grew > args.stall_timeout:
                print(f'The log has not grown for {args.stall_timeout:g} s: giving up')
                break
            time.sleep(.25)
        stop.write_bytes(b'1\n')
        try:
            proc.wait(timeout=12)
        except subprocess.TimeoutExpired:
            pass
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
            ended = 'killed, it did not exit'
        else:
            ended = f'exit code {proc.returncode}'
        for path in (stop, probes, quick, trace):
            path.unlink(missing_ok=True)

result = log.read_text(errors='replace') if log.is_file() else ''
(evidence / 'guest.log').write_text(result)
if pixels.is_file():
    shutil.copyfile(pixels, evidence / 'guest.pixels')
if args.cold:
    for cache in caches:
        if cache.exists():
            shutil.copytree(cache, evidence / 'shader-cache-generated', dirs_exist_ok=True)
print(f'VPK SHA256: {digest}')
print(f'Emulator SHA256: {hashlib.sha256(exe.read_bytes()).hexdigest()}')
for line in result.splitlines():
    if not line.startswith(('PROBE ', 'DUMP ', 'JOB ', 'TRACE ', 'PROGRESS ')) and (not line.startswith('CASE ') or ' mismatches=0 rc=0 ' not in line):
        print(line)
if 'PRESENTED' not in result:
    print(f'The app did not finish: see {evidence / "emulator.log"}')

suite = re.search(r'^SUITE cases=(\d+) failed=0$', result, re.M)
checks = re.findall(r'^CASE (\d+) .* scale=([12]) pixels=(\d+) mismatches=0 rc=0 ', result.split('SUITE')[0], re.M)
expected = [(str(i), str(s), str(480*272*s*s)) for s in (1, 2) for i in range(int(suite[1])//2)] if suite else []
success = 'PRESENTED' in result and (
    'SUITE skipped' in result if args.probes_only else bool(expected) and checks == expected)
if jobs:
    found = re.findall(r'^PROBE (\d+) rc=(-?\d+) fault=(\w+) crc=(\w+) expected=(\w+)', result, re.M)
    if found:
        print(Counter('fault '+fault[:2] if rc != '0' else 'match' if a == b else 'mismatch' for _, rc, fault, a, b in found))
    frames = re.findall(r'^DUMP \d+ rc=(-?\d+) ', result, re.M)
    if frames:
        print(f'Recorded frames rendered: {frames.count("0")}/{len(frames)}')
    success = success and f'PROBES count={len(jobs)} failed=0' in result
clean = 'DONE rc=0 cleanup=0' in result and proc.returncode == 0
print('Emulator shutdown: ' + ('clean' if clean else f'not clean ({ended}); this does not change the results above'))
print('Vita3K conformance: ' + ('PASS' if success else 'FAIL'), flush=True)
raise SystemExit(0 if success else 1)
