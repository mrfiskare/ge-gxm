"""Compile this project's Cg sources to GXP with Vita3K and your own shader compiler.

The Vita's shader compiler (`libshacccg.suprx`) cannot be redistributed, so the
compiled `.gxp` files are committed and an ordinary build needs none of this.
Regenerating them needs that module, extracted from a PS Vita you own. Name it
once with --shacccg or GE_LIBSHACCCG; it is copied into the disposable Vita3K
profile in build/ and found there afterwards.

  python tools/compile_gxp.py --shacccg <libshacccg.suprx> shaders/pixel_f.cg

The script runs the NativeRes shader compiler homebrew that `tools/build.sh`
fetches into `.deps/`, in the official Vita3K build pinned in tools/vita3k.py,
and writes each result beside its `.cg`.
"""
from pathlib import Path
import argparse
import hashlib
import os
import re
import shutil
import subprocess
import sys
import time

import vita3k

# The build of the Vita's shader compiler this project's shaders were compiled
# with; another dump is another compiler, and its output is not these shaders.
LIBSHACCCG_SHA256 = '188adb8c34c3983d63244c32d981fd7b518a8dcfd200f5886233fface6b5fa40'

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('sources', nargs='+', type=Path, help='the .cg files to compile')
parser.add_argument('--shacccg', type=Path, default=os.environ.get('GE_LIBSHACCCG'), help='your libshacccg.suprx')
parser.add_argument('--profile', type=Path, default=vita3k.PROFILE,
    help='disposable Vita3K data directory (default: %(default)s)')
vita3k.add_arguments(parser)
args = parser.parse_args()
inputs = [path.resolve(strict=True) for path in args.sources]
if any(path.suffix != '.cg' for path in inputs):
    parser.error('supply .cg files')
compiler = Path('.deps/nativeres/target/nativeres_shadercompiler.vpk').resolve()
if not compiler.exists():
    sys.exit(f'No shader compiler at {compiler}: run tools/build.sh from the repository root first')
profile = args.profile.resolve()
module = profile/'ur0/data/libshacccg.suprx'
if args.shacccg:
    module.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.shacccg, module)
if not module.exists():
    parser.error('--shacccg or GE_LIBSHACCCG is required the first time')
if hashlib.sha256(module.read_bytes()).hexdigest() != LIBSHACCCG_SHA256:
    sys.exit(f'{module} is not the verified compiler (expected SHA-256 {LIBSHACCCG_SHA256})')
exe = vita3k.resolve(args)

evidence = Path('build').resolve()/('compiler-'+str(time.time_ns()))
evidence.mkdir(parents=True)
work = profile/'ux0/data/nativeres/shaders'
shutil.rmtree(work, ignore_errors=True)
work.mkdir(parents=True)
for path in inputs:
    # The compiler takes one file: what it includes from its folder goes in.
    text = path.read_bytes().decode('utf-8').replace('\r\n', '\n')
    text = re.sub(r'(?m)^#include "([\w.]+)"$', lambda m: (path.parent/m[1]).read_bytes().decode('utf-8').replace('\r\n', '\n'), text)
    (work/path.name).write_bytes(text.encode('utf-8'))
config = evidence/'config.yml'
config.write_text(vita3k.CONFIG.format(profile=profile.as_posix(), pipelines='false'), encoding='utf-8')
done = work/'done.txt'
with (evidence/'emulator.log').open('wb') as output:
    proc = subprocess.Popen([str(exe), '--config-location', str(config), '--frontend', 'sdl', str(compiler)],
        cwd=evidence, env=vita3k.environment(), stdout=output, stderr=subprocess.STDOUT)
    try:
        proc.wait(timeout=100)
    except subprocess.TimeoutExpired:
        print('The emulator did not exit by itself')
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
shutil.copytree(work, evidence/'shaders')
print(evidence.relative_to(Path.cwd()))
if done.exists():
    print(done.read_text(errors='replace'))
for path in inputs:
    result = work/path.with_suffix('.gxp').name
    if not result.exists() or result.read_bytes()[:4] != b'GXP\0':
        sys.exit(f'No GXP for {path.name}: see {evidence/"emulator.log"}')
for path in inputs:
    shutil.copyfile(work/path.with_suffix('.gxp').name, path.with_suffix('.gxp'))
