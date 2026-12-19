"""Record the identity of a VPK produced by build.sh (outside the VPK)."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile


def git(*args):
    result = subprocess.run(['git', *args], capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


def main(vpk):
    dirty = git('status', '--porcelain', '--untracked-files=normal')
    # An exported source archive may live inside another checkout. Don't
    # misidentify it as a build of that checkout's tree.
    source = git('rev-parse', '--show-prefix') == '' and dirty == ''
    with ZipFile(vpk) as package:
        manifest = dict(package=hashlib.sha256(vpk.read_bytes()).hexdigest(),
                        eboot=hashlib.sha256(package.read('eboot.bin')).hexdigest(),
                        revision=git('rev-parse', 'HEAD') if source else None,
                        tree=git('rev-parse', 'HEAD^{tree}') if source else None,
                        nativeres=git('-C', '.deps/nativeres', 'rev-parse', 'HEAD'))
    vpk.with_suffix('.build.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main(Path(sys.argv[1]))
