"""The Vita3K build this project is tested with, downloaded and checked on first use.

Results are only comparable between runs of the same emulator, so every tool
here uses one unmodified official build. To move to a newer one, change the
constants below and measure everything in docs/validation.md again.

  python tools/vita3k.py          # download it if needed, and say where it is
"""
from pathlib import Path
import hashlib
import os
import platform
import shutil
import subprocess
import sys
import urllib.request

BUILD = '4691'
COMMIT = '8041ef142'
RELEASE = f'https://github.com/Vita3K/Vita3K-builds/releases/download/{BUILD}/'
# The official release files by platform: name, SHA-256, executable.
ASSETS = {
    ('Windows', 'AMD64'): (f'vita3k-{BUILD}-{COMMIT}-windows-x86_64.7z',
        'a53450fb1b2114327e1039e729c8c0295d9030dbc2ef2c5dc74a1b77945a5221', 'Vita3K.exe'),
    ('Linux', 'x86_64'): ('Vita3K-x86_64.AppImage',
        'cebbeb9b4f9be50c4df34cb452ba61831afad01c7845a13bef11f0000a54cb2d', 'Vita3K-x86_64.AppImage'),
}
HOME = Path('build')/f'vita3k-stock-{BUILD}'
PROFILE = Path('build/vita3k-profile')
CONFIG = """---
pref-path: {profile}/
initial-setup: true
show-welcome: false
check-for-updates: false
backend-renderer: Vulkan
resolution-multiplier: 1
disable-surface-sync: false
async-pipeline-compilation: {pipelines}
high-accuracy: true
...
"""


def environment():
    """Run an AppImage without needing FUSE."""
    return dict(os.environ, APPIMAGE_EXTRACT_AND_RUN='1')


def fetch():
    """The pinned official build, downloaded into build/ if it is not there."""
    asset = ASSETS.get((platform.system(), platform.machine()))
    if not asset:
        sys.exit(f'No pinned Vita3K for this platform: install official build {BUILD} from '
            f'{RELEASE.replace("/download/", "/tag/")} and pass it with --exe')
    name, digest, program = asset
    exe = HOME/program
    if exe.is_file():
        return exe.resolve()
    print(f'Downloading official Vita3K build {BUILD} ({name})', flush=True)
    part = HOME.with_name(HOME.name + '.part')
    shutil.rmtree(part, ignore_errors=True)
    part.mkdir(parents=True)
    archive = part/name
    with urllib.request.urlopen(RELEASE + name) as source, archive.open('wb') as f:
        shutil.copyfileobj(source, f)
    if hashlib.sha256(archive.read_bytes()).hexdigest() != digest:
        sys.exit(f'{archive} does not have the expected SHA-256 {digest}')
    if archive.suffix == '.7z':
        # Windows' own tar reads 7z archives; one from Git Bash does not.
        tar = Path(os.environ['SystemRoot'])/'System32/tar.exe'
        subprocess.run([str(tar), '-xf', name], cwd=part, check=True)
        archive.unlink()
    else:
        archive.chmod(0o755)
    shutil.rmtree(HOME, ignore_errors=True)
    part.rename(HOME)
    return exe.resolve()


def add_arguments(parser):
    parser.add_argument('--exe', type=Path, default=os.environ.get('GE_VITA3K_EXE'),
        help=f'a Vita3K executable (default: official build {BUILD}, downloaded into build/)')
    parser.add_argument('--any-build', action='store_true',
        help=f'accept an --exe that is not official build {BUILD}; its results do not count as this project\'s')


def resolve(args):
    """The executable to run, which has to be the pinned build unless told otherwise."""
    if not args.exe:
        return fetch()
    exe = Path(args.exe).resolve(strict=True)
    version = subprocess.run([str(exe), '--version'], cwd=exe.parent, env=environment(),
        capture_output=True, text=True, errors='replace').stdout.strip()
    if f'{BUILD}-{COMMIT}' not in version.split():
        if not args.any_build:
            sys.exit(f'{exe} is "{version}", not official build {BUILD}-{COMMIT}. Leave out --exe to use that one, '
                'or pass --any-build for an experiment')
        print(f'NOT THE PINNED VITA3K: "{version}". Do not record these results as this project\'s.', flush=True)
    return exe


if __name__ == '__main__':
    print(fetch())
