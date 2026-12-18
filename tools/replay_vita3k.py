"""Run this project's VPK in Vita3K and save the evidence.

All it needs is a Vita3K executable; the official builds from
https://github.com/Vita3K/Vita3K/releases work, and no Vita firmware is needed:

  python tools/replay_vita3k.py --exe <Vita3K>

--exe can also be given as GE_VITA3K_EXE. The run generates its own
configuration and profile under build/, so it neither reads nor changes the
Vita3K settings, apps or saves you already have. Evidence goes to a new
build/vita3k-<time>/ directory for each run. The exit code is 0 if every case
passed; whether the emulator also shut down cleanly is reported separately.
"""
from collections import Counter
from pathlib import Path
import argparse
import hashlib
import os
import re
import shutil
import subprocess
import time

TITLE = 'GEGPU0001'
CONFIG = """---
pref-path: {profile}/
initial-setup: true
show-welcome: false
check-for-updates: false
backend-renderer: Vulkan
resolution-multiplier: 1
disable-surface-sync: false
async-pipeline-compilation: {pipelines}
...
"""

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument('--exe', type=Path, default=os.environ.get('GE_VITA3K_EXE'), help='a Vita3K executable')
p.add_argument('--vpk', type=Path, default=Path('build/vita/gecheck.vpk'))
p.add_argument('--profile', type=Path, default=Path('build/vita3k-profile'),
    help='disposable Vita3K data directory, created if missing (default: %(default)s)')
p.add_argument('--timeout', type=float, default=600, help='seconds to wait for the results (default: %(default)s)')
p.add_argument('--async-pipelines', action='store_true')
p.add_argument('--cold', action='store_true', help="start without this title's shader cache, and keep the new one as evidence")
p.add_argument('--probes', type=Path, help='directory of external geprobe snapshots')
p.add_argument('--probes-only', action='store_true', help='skip the built-in suite (debugging loop)')
p.add_argument('--warm-from', type=Path, help='shader-cache-generated directory from a matching cold run')
args = p.parse_args()
if not args.exe:
    p.error('--exe or GE_VITA3K_EXE is required')
exe = Path(args.exe).resolve(strict=True)
if not args.vpk.is_file():
    p.error(f'{args.vpk} does not exist: run tools/build.sh first')
digest = hashlib.sha256(args.vpk.read_bytes()).hexdigest()
jobs = sorted(args.probes.glob('*.gep')) if args.probes else []
if args.probes and not 1 <= len(jobs) <= 512:
    p.error('expected 1..512 .gep jobs')
if args.warm_from:
    seed = args.warm_from.resolve(strict=True)
    if (seed.parent / 'vpk.sha256').read_text().strip() != digest:
        p.error('the warm seed belongs to a different package')

profile = args.profile.resolve()
app = profile / 'ux0/app' / TITLE
data = profile / 'ux0/data'
data.mkdir(parents=True, exist_ok=True)
evidence = Path('build').resolve() / ('vita3k-' + str(time.time_ns()))
evidence.mkdir(parents=True)
print(f'Evidence: {evidence.relative_to(Path.cwd())}', flush=True)

# Only this title's own files, left by an earlier run, are replaced.
shutil.rmtree(app, ignore_errors=True)
log, stop, pixels, probes, quick = (data / f'gegpu0001.{x}' for x in ('log', 'stop', 'pixels', 'probes', 'quick'))
for path in (log, stop, pixels, probes, quick):
    path.unlink(missing_ok=True)
if jobs:
    with probes.open('wb') as f:
        for job in jobs:
            f.write(job.read_bytes())
    (evidence / 'jobs.txt').write_text('\n'.join(job.name for job in jobs))
if args.probes_only:
    quick.write_bytes(b'1\n')
(evidence / 'vpk.sha256').write_text(digest + '\n')
config = evidence / 'config.yml'
config.write_text(CONFIG.format(profile=profile.as_posix(), pipelines=str(args.async_pipelines).lower()), encoding='utf-8')

# Vita3K keeps its shader cache beside the executable or in its data directory.
caches = [root / 'cache/shaders' / TITLE for root in (exe.parent, profile)]
if args.cold or args.warm_from:
    for cache in caches:
        shutil.rmtree(cache, ignore_errors=True)
    if args.warm_from:
        for cache in caches:
            shutil.copytree(seed, cache)

with (evidence / 'emulator.log').open('wb') as output:
    # Given the package, Vita3K installs and runs it. Older builds look up
    # --installed-path in their default profile rather than in this one.
    proc = subprocess.Popen([str(exe), '--config-location', str(config), '--frontend', 'sdl',
        str(args.vpk.resolve())], cwd=evidence, stdout=output, stderr=subprocess.STDOUT)
    try:
        until = time.monotonic() + args.timeout
        while time.monotonic() < until and proc.poll() is None:
            result = log.read_text(errors='replace') if log.is_file() else ''
            if 'PRESENTED' in result or 'DONE' in result:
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
        for path in (stop, probes, quick):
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
    if not line.startswith(('PROBE ', 'DUMP ')) and (not line.startswith('CASE ') or ' mismatches=0 rc=0 ' not in line):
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
