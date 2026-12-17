"""Compile project Cg sources using the installed VitaHomebrewLab compiler profile."""
from pathlib import Path
import hashlib
import subprocess
import sys
import time
import zipfile
import shutil

exe=Path('C:/Git/vita3k-dev/builds/phase51-release-rc1/Vita3K/Vita3K.exe')
lab=Path('C:/Git/vita3k-dev/builds/phase51-master')
profile=lab/'profile'
compiler=Path('.deps/nativeres/target/nativeres_shadercompiler.vpk')
if hashlib.sha256((profile/'ur0/data/libshacccg.suprx').read_bytes()).hexdigest()!='188adb8c34c3983d63244c32d981fd7b518a8dcfd200f5886233fface6b5fa40':
    sys.exit('Expected the verified lab compiler')
if 'Vita3K.exe' in subprocess.check_output(['tasklist','/FI','IMAGENAME eq Vita3K.exe'],text=True):
    sys.exit('Existing Vita3K session')
inputs=[Path(x).resolve(strict=True) for x in sys.argv[1:]]
if not inputs or any(p.suffix!='.cg' for p in inputs):
    sys.exit('Supply .cg files')
work=profile/'ux0/data/nativeres/shaders'
candidate=profile/'ux0/app/GEGPU0001/ge-compiler.bin'
if work.exists() or candidate.exists():
    sys.exit('Compiler workspace busy')
config=exe.parent/'config.yml'
original=config.read_bytes()
effective=(lab/'Vita3K/config.yml').read_bytes()
evidence=Path('build')/('compiler-'+str(time.time_ns()))
evidence.mkdir()
backup=evidence/'original.yml'
backup.write_bytes(original)
if backup.read_bytes()!=original: sys.exit('Backup failed')
work.mkdir(parents=True)
owned=False
try:
    for path in inputs: shutil.copyfile(path,work/path.name)
    with zipfile.ZipFile(compiler) as archive, candidate.open('xb') as f:
        owned=True
        f.write(archive.read('eboot.bin'))
    config.write_bytes(effective)
    proc=subprocess.run([str(exe),'--config-location',str(config),'--frontend','sdl','--installed-path','GEGPU0001','--self',candidate.name],cwd=exe.parent,timeout=100)
    print('compiler exit',proc.returncode)
finally:
    config.write_bytes(original)
    if owned: candidate.unlink()
    work.rename((evidence/'shaders').resolve())
    shutil.copyfile(exe.parent/'vita3k.log',evidence/'emulator.log')
    print(evidence)
    if config.read_bytes()!=original: raise RuntimeError('config restoration failed')
done=evidence/'shaders/done.txt'
if done.exists(): print(done.read_text(errors='replace'))
for path in inputs:
    result=evidence/'shaders'/path.with_suffix('.gxp').name
    if not result.exists() or result.read_bytes()[:4]!=b'GXP\0':
        sys.exit(f'No GXP for {path.name}')
for path in inputs:
    dest=path.with_suffix('.gxp')
    shutil.copyfile(evidence/'shaders'/dest.name,dest)
