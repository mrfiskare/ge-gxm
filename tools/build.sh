#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
pin=8140645230b629130330e36bafb4a6d48edeffd0
if [ ! -e .deps/nativeres ]; then
    mkdir -p .deps/nativeres
    git -C .deps/nativeres init -q
    git -C .deps/nativeres fetch --depth 1 https://github.com/Divi-0/adrenaline-native-res.git "$pin"
    git -C .deps/nativeres checkout -q --detach FETCH_HEAD
fi
test "$(git -C .deps/nativeres rev-parse HEAD)" = "$pin"
test -z "$(git -C .deps/nativeres status --porcelain --untracked-files=no)"
export CARGO_TARGET_DIR="$PWD/build/rust"
nightly=+nightly-2026-10-01
if [ "${1:-}" = host ]; then
    cargo "$nightly" test --release --locked
    exit
fi
export VITASDK="${VITASDK:-/usr/local/vitasdk}"
export PATH="$VITASDK/bin:$PATH"
target=armv7-sony-vita-newlibeabihf
cargo "$nightly" build --release --locked --target "$target" -Z build-std=core,compiler_builtins ${GE_FEATURES:+--features "$GE_FEATURES"}
mkdir -p build/vita
# FOR_VITA3K=1 is a package for the emulator only (tools/shaders.py).
python3 tools/shaders.py .deps/nativeres/vita/shaders build/vita/shader_bytes.h ${FOR_VITA3K:+--vita3k}
arm-vita-eabi-gcc -std=c11 -O2 ${GXM_CFLAGS:-} -Wall -Wextra -Werror -Iinclude -Ibuild/vita -c src/gxm.c -o build/vita/gxm.o
arm-vita-eabi-gcc -std=c11 -O2 -Wall -Wextra -Werror -Iinclude -c src/surfaces.c -o build/vita/surfaces.o
arm-vita-eabi-ar rcsD build/vita/libgegxm.a build/vita/gxm.o build/vita/surfaces.o
# vita-elf-create puts its module tables after the code and fails where that
# ends close below a 64 KiB boundary: __sce_headroom, of vitasdk's linker
# script, moves the data on to the next one then.
arm-vita-eabi-gcc -std=c11 -O2 -Wall -Wextra -Werror -Iinclude ${APP_FLAGS:-} app/main.c app/meshes.c app/gpu.c -Wl,-q -Wl,--defsym,__sce_headroom=0x2000 -o build/vita/gecheck.elf \
    build/vita/libgegxm.a "build/rust/$target/release/libgefront.a" \
    -lSceGxm_stub -lSceDisplay_stub -lSceCtrl_stub -lSceLibKernel_stub -lSceSysmem_stub -lSceKernelThreadMgr_stub -lSceIofilemgr_stub -lScePower_stub -lm
vita-elf-create build/vita/gecheck.elf build/vita/gecheck.velf
vita-make-fself -c build/vita/gecheck.velf build/vita/eboot.bin
vita-mksfoex -s TITLE_ID=GEGPU0001 -s APP_VER=01.00 'GE GXM Conformance' build/vita/param.sfo
vita-pack-vpk -s build/vita/param.sfo -b build/vita/eboot.bin -a THIRD_PARTY.md=THIRD_PARTY.md \
    -a .deps/nativeres/LICENSE=LICENSE build/vita/gecheck.vpk
python3 tools/build_manifest.py build/vita/gecheck.vpk
