"""Install this project's VPK into a Vita3K profile and run it, saving the evidence.

Point --exe, --config and --profile at a Vita3K executable, the config.yml
to run with and a disposable profile directory: the run installs into that
profile, snapshots the configuration and writes per-run evidence under
build/. Never aim it at a profile holding games or saves of your own.
"""
from pathlib import Path
import argparse
import hashlib
import subprocess
import time
import zipfile
import re
import shutil

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--exe', type=Path, required=True)
p.add_argument('--config', type=Path, required=True)
p.add_argument('--profile', type=Path, required=True)
p.add_argument('--vpk', type=Path, default=Path('build/vita/gecheck.vpk'))
p.add_argument('--async-pipelines', action='store_true')
p.add_argument('--cold', action='store_true')
p.add_argument('--probes', type=Path, help='directory of external geprobe snapshots')
p.add_argument('--probes-only', action='store_true', help='skip the built-in suite (debugging loop)')
p.add_argument('--warm-from', type=Path, help='shader-cache-generated directory from a matching cold run')
args = p.parse_args()
exe, config, profile = (x.resolve(strict=True) for x in (args.exe, args.config, args.profile))
if 'Vita3K.exe' in subprocess.check_output(['tasklist', '/FI', 'IMAGENAME eq Vita3K.exe'], text=True):
    raise SystemExit('Existing Vita3K session left untouched')
cfg = config.read_bytes()
default_cfg = exe.parent / 'config.yml'
original_default = default_cfg.read_bytes()
if not any(line.strip(' \"\'').replace('\\', '/').rstrip('/') == str(profile).replace('\\', '/')
           for line in (x.split(':', 1)[1] for x in cfg.decode().splitlines() if x.startswith('pref-path:'))):
    raise SystemExit('Profile must match the isolated config')
if b'disable-surface-sync: false' not in cfg:
    raise SystemExit('Profile must enable surface synchronization')
app = profile / 'ux0/app/GEGPU0001'
digest = hashlib.sha256(args.vpk.read_bytes()).hexdigest()
with zipfile.ZipFile(args.vpk) as archive:
    if (app / 'sce_sys/param.sfo').read_bytes() != archive.read('sce_sys/param.sfo'):
        raise SystemExit('Install the matching GEGPU0001 title first')
    payload = archive.read('eboot.bin')
candidate = app / ('ge-' + digest[:16] + '.bin')
oracle = profile / 'ux0/data/gegpu0001.log'
stop = oracle.with_suffix('.stop')
probe_path=oracle.with_suffix('.probes')
quick_path=oracle.with_suffix('.quick')
probe_owned=False
quick_owned=False
if candidate.exists() or stop.exists() or probe_path.exists() or quick_path.exists():
    raise SystemExit('Candidate or stop path already exists')
shader_cache = exe.parent / 'cache/shaders/GEGPU0001'
cache_backup = None
cache_isolated = False
stop_owned = False
with candidate.open('xb') as f:
    f.write(payload)
try:
    # This build validates -r against the default pref-path before applying CLI overrides.
    effective = cfg if args.async_pipelines else re.sub(rb'(?m)^async-pipeline-compilation: true', b'async-pipeline-compilation: false', cfg)
    evidence = Path('build') / ('vita3k-' + str(time.time_ns()))
    evidence.mkdir()
    for path, data in ((config, cfg), (default_cfg, original_default)):
        backup = evidence / ('default.yml' if path == default_cfg else 'profile.yml')
        backup.write_bytes(data)
        if backup.read_bytes() != data:
            raise RuntimeError('Config backup verification failed')
    for prior in (oracle,oracle.with_suffix('.pixels')):
        if prior.is_file():
            prior.rename(evidence.resolve() / ('previous-guest.log' if prior==oracle else 'previous-guest.pixels'))
    if args.cold or args.warm_from:
        if shader_cache.exists():
            backup = evidence.resolve() / 'shader-cache-before'
            shader_cache.rename(backup)
            cache_backup = backup
        cache_isolated = True
        if args.warm_from:
            seed = args.warm_from.resolve(strict=True)
            if seed.name != 'shader-cache-generated' or not seed.is_relative_to(Path('build').resolve()):
                raise ValueError('Warm seed must come from this checkout’s prior cold run')
            if (seed.parent / 'vpk.sha256').read_text().strip() != digest:
                raise ValueError('Warm seed belongs to a different package')
            shutil.copytree(seed, shader_cache)
    print(f'Evidence: {evidence}', flush=True)
    if args.probes:
        jobs=sorted(args.probes.glob('*.gep'))
        if not jobs or len(jobs)>512:
            raise ValueError('Expected 1..512 jobs')
        with probe_path.open('xb') as f:
            probe_owned=True
            for job in jobs:
                f.write(job.read_bytes())
        (evidence/'jobs.txt').write_text('\n'.join(j.name for j in jobs))
    if args.probes_only:
        with quick_path.open('xb') as f:
            quick_owned=True
            f.write(b'1\n')
    (evidence / 'vpk.sha256').write_text(digest + '\n')
    default_cfg.write_bytes(effective)
    with subprocess.Popen([str(exe), '--config-location', str(default_cfg), '--frontend', 'sdl',
                           '--installed-path', 'GEGPU0001', '--self', candidate.name], cwd=exe.parent) as proc:
        try:
            until = time.monotonic() + 180
            while time.monotonic() < until and proc.poll() is None:
                time.sleep(.25)
                if oracle.is_file():
                    result = oracle.read_text(errors='replace')
                    if 'PRESENTED' in result or 'DONE' in result:
                        break
            if proc.poll() is None:
                with stop.open('xb') as f:
                    stop_owned = True
                    f.write(b'1\n')
                try:
                    proc.wait(timeout=12)
                except subprocess.TimeoutExpired:
                    pass
            print(f'VPK SHA256: {digest}', flush=True)
            print(f'Emulator SHA256: {hashlib.sha256(exe.read_bytes()).hexdigest()}', flush=True)
            result = oracle.read_text(errors='replace') if oracle.is_file() else ''
            for line in result.splitlines():
                if not line.startswith('PROBE ') and (not line.startswith('CASE ') or ' mismatches=0 rc=0 ' not in line):
                    print(line, flush=True)
            (evidence / 'guest.log').write_text(result)
            clean = proc.poll() == 0 and 'DONE rc=0 cleanup=0' in result
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=10)
    shutil.copyfile(exe.parent / 'vita3k.log', evidence / 'emulator.log')
    for source,dest in ((oracle,'guest-current.log'),(oracle.with_suffix('.pixels'),'guest.pixels')):
        if source.is_file(): shutil.copyfile(source,evidence/dest)
    suite = re.search(r'^SUITE cases=(\d+) failed=0$',result,re.M)
    checks = re.findall(r'^CASE (\d+) .* scale=([12]) pixels=(\d+) mismatches=0 rc=0 ',result.split('SUITE')[0],re.M)
    expected = [(str(i),str(s),str(480*272*s*s)) for s in (1,2) for i in range(cols)] if suite and (cols:=int(suite[1])//2)>=11 else []
    success = clean and expected and checks == expected and len(checks)==int(suite[1]) and 'PRESENTED' in result
    if args.probes_only:
        success = clean and 'SUITE skipped' in result and 'PRESENTED' in result
    if args.probes:
        from collections import Counter
        probes=re.findall(r'^PROBE (\d+) rc=(-?\d+) fault=(\w+) crc=(\w+) expected=(\w+)',result,re.M)
        print(Counter('fault '+fault[:2] if rc!='0' else 'match' if a==b else 'mismatch' for _,rc,fault,a,b in probes))
        success=success and len(probes)==len(jobs) and f'PROBES count={len(jobs)} failed=0' in result
finally:
    candidate.unlink()
    if probe_owned:
        probe_path.unlink()
    if quick_owned:
        quick_path.unlink()
    if stop_owned:
        stop.unlink()
    if cache_isolated and shader_cache.exists():
        shader_cache.rename(evidence.resolve() / 'shader-cache-generated')
    if cache_backup is not None:
        cache_backup.rename(shader_cache)
    if config.read_bytes() != cfg:
        config.write_bytes(cfg)
    if default_cfg.read_bytes() != original_default:
        default_cfg.write_bytes(original_default)
if config.read_bytes() != cfg or default_cfg.read_bytes() != original_default:
    raise SystemExit('Config restoration failed')
print('Vita3K conformance: ' + ('PASS' if success else 'FAIL'), flush=True)
raise SystemExit(0 if success else 1)
