# Validation

## Expanded GXM conformance

| Check | Result |
|---|---|
| Built-in GXM suite, Vulkan, cold and matching warm cache | 134/134 each: 67 fixtures at both resolutions, guest exit and teardown passed |
| External PSP exact-color probes, Vulkan, 480×272 | 87/107 CRC matches; 20 rendered mismatches; no rejected mip commands |
| Host GE tests | 5/5, including 23 hardware-derived transfer stride/size observations |
| PPSSPP software reference, CI corpus | 52/52, zero failures, errors or new references; separate software run |
| PPSSPP packet inventory | 55 recordings, 793,309 register words parsed; no translated dump rendering claimed |
| Physical Vita | NOT TESTED |

Package SHA-256: `fb0e47825e1b61b07b08a50daf8ed7bac4ddc2a5fe2040f34a43ab86aef8f5b2`. Cold: `build/vita3k-1797498211451651300/`; warm: `build/vita3k-1797498276536395200/`; PSP probes: `build/vita3k-1797498341173903600/`. `guest.log`, `jobs.txt` and `guest.pixels` identify cases, expected and actual CRC, rejection stages and mismatched raw pixels. Of the 136 exact jobs in that checkout, 29 require initialization or readback features not yet supported by the importer and were not run. The selected probes' exit is deliberately nonzero when CRC or command validation fails.

The cold built-in suite reported median case time per iteration of 20.7 ms at 480×272 and 173.4 ms at 960×544 on this emulator. These are elapsed guest times including transfer and synchronization; they are not physical GPU throughput.

Reproduce the external checks on Windows after building. `<reference-root>` is a directory holding clones of [pspautotests](https://github.com/hrydgard/pspautotests) and [PPSSPP](https://github.com/hrydgard/ppsspp):

```powershell
python tools/geprobe.py <reference-root>/pspautotests/tests/gpu/exact --export build/jobs
python tools/replay_vita3k.py --cold --probes build/jobs --exe <Vita3K.exe> --config <profile-config.yml> --profile <VitaFS>
python -m pip install cramjam==2.15.0
python tools/coverage.py <reference-root>/PPSSPP build/coverage.csv
python tools/ppdmp.py <reference-root>/PPSSPP/frametests/dumps
```

The PPSSPP reference was built in WSL using `HEADLESS=ON`, `HEADLESS_CROSS=ON`, `NO_OPENGL=ON`, `CMAKE_CXX_FLAGS=-DNO_OPENGL=1`, vendored libpng/FFmpeg/zstd, and the pinned upstream submodules. For the Linux headless build, the `PPSSPP_API_ANY_GL` definition in `ppsspp_config.h` was gated on `!defined(NO_OPENGL)`; the local source edit was restored after the build. `PPSSPP_HEADLESS=<binary> python3 frametests.py <corpus>/frametests.json --jobs 4` used the CI corpus at `1e75daa95397a0fded0f9df568688f4202aaa7a0`.

## Initial implementation (historical)

| Check | Result |
|---|---|
| Host front-end regression tests | 4/4 PASS: list stall/call/budget, indexed/scissored rectangles, strided halfword transfer, and rejection before a later transfer |
| Vita3K Vulkan, cold shader cache | 22/22 PASS, guest exit completed with `DONE rc=0 cleanup=0` |
| Vita3K Vulkan, warm seed from that exact cold run | 22/22 PASS, guest exit completed with `DONE rc=0 cleanup=0` |
| VPK structure, SELF header, SFO/title | PASS |
| Physical Vita; PSP-hardware-derived differential fixtures; PPSSPP framedump playback | NOT TESTED |

Cold evidence: `build/vita3k-1797442954387651800/`. Warm evidence: `build/vita3k-1797442967267663300/`. Each suite tested 11 fixtures at 480×272 and 960×544. It compared 7,180,800 RGB pixel positions across the suite and checked the RAM-transfer result. The test read back from GXM before presentation. The display was also submitted and the emulator exited; this does not establish that every controller or image-view action was exercised by automation.

- VPK SHA-256: `5b1d2373e1d2483bc0d37c256444a5ea95a714c5921047fd1b30483783bf17d5`
- Vita3K source: `a4d2e7e738edb899bd7624d0a566c73e1adf4a5d`; executable SHA-256: `348b7397594627c1c0505735993963da8c3a46b84391f351ba4d0114d167586e`. Vulkan, 1× emulator resolution multiplier, surface synchronization enabled and asynchronous pipeline compilation disabled for both runs.
- Warm-run four-iteration timing ranges: 45.5–54.4 ms at 480×272 and 157.6–671.9 ms at 960×544. These are elapsed guest times for repeated submit, wait and readback. They are not GPU execution times, real Vita performance, or evidence of an optimization win.

The first surface's initial CPU read returned zero despite a finished scene. An explicit GXM transfer to a readback allocation resolved it. A faster NativeRes destination-read blend variant gave off-by-one RGB on Vita3K for this probe; the generic variant produced exact integer-reference RGB. Earlier runs reached teardown then hit a host access violation after freeing the scanout buffer; retaining the scanout allocations through process exit fixed the observed failure.

The [opcode inventory](coverage.md) has 256 rows: 71 restricted, 15 disable-only, 2 register-only, 146 unsupported and 22 unknown. Those counts do not measure verified PSP functionality. The initial implementation is not production-ready or a replacement for PPSSPP's renderers.
