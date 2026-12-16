"""Run the candidate SELF in the already provisioned VitaHomebrewLab profile."""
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
if candidate.exists() or stop.exists():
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
    if oracle.is_file():
        oracle.rename(evidence.resolve() / 'previous-guest.log')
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
    (evidence / 'vpk.sha256').write_text(digest + '\n')
    default_cfg.write_bytes(effective)
    with subprocess.Popen([str(exe), '--config-location', str(default_cfg), '--frontend', 'sdl',
                           '--installed-path', 'GEGPU0001', '--self', candidate.name], cwd=exe.parent) as proc:
        try:
            until = time.monotonic() + 25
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
            print(result or 'No fresh guest results', flush=True)
            (evidence / 'guest.log').write_text(result)
            clean = proc.poll() == 0 and 'DONE rc=0 cleanup=0' in result
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=10)
    shutil.copyfile(exe.parent / 'vita3k.log', evidence / 'emulator.log')
    success = clean and 'SUITE cases=22 failed=0' in result and 'PRESENTED' in result
finally:
    candidate.unlink()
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
