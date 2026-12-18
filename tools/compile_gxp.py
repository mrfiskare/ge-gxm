"""Compile this project's Cg sources to GXP with Vita3K and your own shader compiler.

The Vita's shader compiler (`libshacccg.suprx`) cannot be redistributed, so the
compiled `.gxp` files are committed and an ordinary build needs none of this.
Regenerating them needs, as flags or the matching environment variables:

  --exe      GE_VITA3K_EXE      a Vita3K executable
  --profile  GE_VITA3K_PROFILE  the Vita3K data directory to run against; it
                                has to hold ur0/data/libshacccg.suprx, which
                                you extract from a PS Vita you own
  --config   GE_VITA3K_CONFIG   the config.yml to run with; by default the one
                                beside the executable

Use a disposable Vita3K profile rather than one holding games or saves. The
script runs Vita3K with the NativeRes shader compiler homebrew that
`tools/build.sh` fetches into `.deps/`, copies the sources into that profile
and copies each result back beside its `.cg`. It writes nothing outside
`build/`, that profile and the compiled shaders, and restores the executable's
own `config.yml` before it exits.

  python tools/compile_gxp.py --exe <Vita3K> --profile <profile> shaders/pixel_f.cg
"""
from pathlib import Path
import argparse
import hashlib
import os
import subprocess
import sys
import time
import zipfile
import shutil

# The build of the Vita's shader compiler this project's shaders were compiled
# with; another dump is another compiler, and its output is not these shaders.
LIBSHACCCG_SHA256 = '188adb8c34c3983d63244c32d981fd7b518a8dcfd200f5886233fface6b5fa40'

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('sources', nargs='+', type=Path, help='the .cg files to compile')
parser.add_argument('--exe', type=Path, default=os.environ.get('GE_VITA3K_EXE'),
    help='a Vita3K executable')
parser.add_argument('--profile', type=Path, default=os.environ.get('GE_VITA3K_PROFILE'),
    help='its data directory, holding ur0/data/libshacccg.suprx')
parser.add_argument('--config', type=Path, default=os.environ.get('GE_VITA3K_CONFIG'),
    help="the config.yml to run with (default: the executable's own)")
args = parser.parse_args()
if not args.exe or not args.profile:
    parser.error('--exe and --profile, or GE_VITA3K_EXE and GE_VITA3K_PROFILE, are required')
exe = Path(args.exe).resolve(strict=True)
profile = Path(args.profile).resolve(strict=True)
compiler = Path('.deps/nativeres/target/nativeres_shadercompiler.vpk')
if not compiler.exists():
    sys.exit(f'No shader compiler at {compiler}: run tools/build.sh from the repository root first')
suprx = profile/'ur0/data/libshacccg.suprx'
if not suprx.exists():
    sys.exit(f'No shader compiler module at {suprx}')
if hashlib.sha256(suprx.read_bytes()).hexdigest() != LIBSHACCCG_SHA256:
    sys.exit(f'{suprx} is not the verified compiler (expected SHA-256 {LIBSHACCCG_SHA256})')


def session_running():
    """Whether a Vita3K process is already running, or None if it cannot be told."""
    try:
        if os.name == 'nt':
            listing = subprocess.check_output(['tasklist','/FI','IMAGENAME eq Vita3K.exe'],text=True)
            return 'Vita3K.exe' in listing
        return bool(subprocess.run(['pgrep','-f','Vita3K'],capture_output=True).stdout.strip())
    except (OSError, subprocess.SubprocessError):
        return None


running = session_running()
if running:
    sys.exit('A Vita3K session is already running: close it first')
if running is None:
    print('Could not tell whether Vita3K is running: close any session before continuing')
inputs = [path.resolve(strict=True) for path in args.sources]
if any(path.suffix != '.cg' for path in inputs):
    sys.exit('Supply .cg files')
work = profile/'ux0/data/nativeres/shaders'
candidate = profile/'ux0/app/GEGPU0001/ge-compiler.bin'
if work.exists() or candidate.exists():
    sys.exit('Compiler workspace busy')
config = exe.parent/'config.yml'
original = config.read_bytes()
effective = Path(args.config).read_bytes() if args.config else original
evidence = Path('build')/('compiler-'+str(time.time_ns()))
evidence.mkdir(parents=True)
backup = evidence/'original.yml'
backup.write_bytes(original)
if backup.read_bytes() != original: sys.exit('Backup failed')
work.mkdir(parents=True)
owned = False
try:
    for path in inputs: shutil.copyfile(path,work/path.name)
    with zipfile.ZipFile(compiler) as archive, candidate.open('xb') as f:
        owned = True
        f.write(archive.read('eboot.bin'))
    config.write_bytes(effective)
    proc = subprocess.run([str(exe),'--config-location',str(config),'--frontend','sdl',
        '--installed-path','GEGPU0001','--self',candidate.name],cwd=exe.parent,timeout=100)
    print('compiler exit',proc.returncode)
finally:
    config.write_bytes(original)
    if owned: candidate.unlink()
    work.rename((evidence/'shaders').resolve())
    log = exe.parent/'vita3k.log'
    if log.exists(): shutil.copyfile(log,evidence/'emulator.log')
    print(evidence)
    if config.read_bytes() != original: raise RuntimeError('config restoration failed')
done = evidence/'shaders/done.txt'
if done.exists(): print(done.read_text(errors='replace'))
for path in inputs:
    result = evidence/'shaders'/path.with_suffix('.gxp').name
    if not result.exists() or result.read_bytes()[:4] != b'GXP\0':
        sys.exit(f'No GXP for {path.name}')
for path in inputs:
    dest = path.with_suffix('.gxp')
    shutil.copyfile(evidence/'shaders'/dest.name,dest)
