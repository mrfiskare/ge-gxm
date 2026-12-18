# Validation

## Measured results

Every emulator run below used Vita3K's Vulkan backend on an isolated lab
profile with a cold shader cache, at a 1x emulator resolution multiplier.

| Check | Result |
|---|---|
| Built-in GXM suite, Vulkan | 226/226: 113 fixtures at 480×272 and 960×544, every pixel compared against an analytic oracle |
| External PSP exact-colour probes, Vulkan, 480×272 | 103/107 CRC matches; the four below are characterized, not hidden |
| Host GE tests | 12/12, including 23 hardware-derived transfer stride/size observations |
| Recorded PPSSPP frames through this front end and GXM backend | 35/39 rendered (`rc=0`); the four refusals are characterized below |
| Opcode inventory | 256 rows: 230 restricted, 22 unknown, 3 unsupported, 1 disable-only |
| Physical Vita | NOT TESTED |

Evidence: suite and probes `build/vita3k-1797583845859090900/`; recorded
frames `build/vita3k-1797583959762296900/`. `guest.log`, `jobs.txt` and
`guest.pixels` identify cases, expected and actual CRC, rejection stages and
mismatched raw pixels. Package SHA-256:
`888bf2554c706e16749385d363449346345c73375a522c72bc8336f052c58653`, which
names the artifact these runs used: the VPK is a zip, and its entry times
change from build to build, so the same sources do not hash the same twice. Vita3K
executable SHA-256:
`12ba947bc4b889a9386b1ea5ca20f39bdc1b45270caa3ceb548ffdc9692c5ab4`.

### The four hardware probes that still differ

| Probe | What it draws | What is known |
|---|---|---|
| `pixel` `exp95 alpha test`, jobs 0 and 1 | A bilinear-filtered through-mode sprite, modulated with texture alpha, against an alpha test for more than zero | Unresolved. The sprite's coordinate planes, corner selection and swap follow PPSSPP's `DrawRectangle` (probes exp57, exp122, exp129), and the colour-only probes of the same sprite pass, so the difference is in how the tested alpha is formed. Not reproduced in a built-in fixture yet. |
| `texture` `exp58 mip level slope`, job 0 | A slope-mode mip level | The level needs the GE's float-bits logarithm of the pixel's own q (`GELog16`). The fragment program has w's `log2`; turning that into the GE's value needs a second value from the same logarithm, and this shader compiler answers a second value in a fragment's texture address path by evaluating the whole chain once per primitive, which costs whole levels instead of the fraction of one the linear mantissa reading costs. Measured, and left as the smaller error. |
| `texture` `exp93 auto lod`, job 0 | An automatic mip level from the primitive's gradient | The same limitation. |

A constant mip level with filtering is not affected: the level is the same
for every pixel, so the two levels are mixed on the CPU before upload.

### The four recorded frames that do not render

| Frames | Refusal | Why |
|---|---|---|
| 2 | `rc=-3 fault=c4000002` | The frame reads a palette from guest RAM that the recording does not contain. PPSSPP has the whole 32 MiB mapped; a recording carries only the blocks it captured, and filling the rest with zeroes would invent pixels. |
| 1 | `rc=-3 fault=04040004` | The same, for texture memory in VRAM. |
| 1 | `rc=-49 fault=04040015` | A projective generated texture coordinate whose third component is not positive at a corner. The GE samples the last texel there; the GPU's perspective divide, which this translation folds the division into, cannot express it. |

### Timing

The built-in suite's median case took 28.5 ms per iteration at 480×272 and
134.7 ms at 960×544. The 39 recorded frames took 73.6 s of guest time in
total, and across repeated runs 74.3 s (median of five) with the backend's
state cache against 75.5 s (median of three) without it; single runs ranged
from 70.0 s to 76.3 s, so the saving is within a few percent and the
emulator's own spread is of the same size. What the cache changes for certain is the number of GXM calls a
draw makes, not a measured frame rate. All of these are elapsed guest times
on an emulator, including transfer and synchronization; they are not Vita
GPU timings.

## Reproducing

Reproduce the external checks on Windows after building. `<reference-root>` is a directory holding clones of [pspautotests](https://github.com/hrydgard/pspautotests) and [PPSSPP](https://github.com/hrydgard/ppsspp):

```powershell
python tools/geprobe.py <reference-root>/pspautotests/tests/gpu/exact --export build/jobs
python tools/replay_vita3k.py --cold --probes build/jobs --exe <Vita3K.exe> --config <profile-config.yml> --profile <VitaFS>
python -m pip install cramjam==2.15.0
python tools/coverage.py <reference-root>/PPSSPP docs/coverage.csv
python tools/ppplay.py <recordings> --export build/dumps --limit 6291456 --frames 2 --report build/dump-replay.json
python tools/replay_vita3k.py --cold --probes build/dumps --probes-only --exe <Vita3K.exe> --config <profile-config.yml> --profile <VitaFS>
```


## Initial implementation (historical)

The PPSSPP reference was built in WSL using `HEADLESS=ON`, `HEADLESS_CROSS=ON`, `NO_OPENGL=ON`, `CMAKE_CXX_FLAGS=-DNO_OPENGL=1`, vendored libpng/FFmpeg/zstd, and the pinned upstream submodules. For the Linux headless build, the `PPSSPP_API_ANY_GL` definition in `ppsspp_config.h` was gated on `!defined(NO_OPENGL)`; the local source edit was restored after the build. `PPSSPP_HEADLESS=<binary> python3 frametests.py <corpus>/frametests.json --jobs 4` used the CI corpus at `1e75daa95397a0fded0f9df568688f4202aaa7a0`.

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

The [opcode inventory](coverage.md) had 256 rows at that point: 71 restricted, 15 disable-only, 2 register-only, 146 unsupported and 22 unknown. Those counts do not measure verified PSP functionality. The initial implementation is not production-ready or a replacement for PPSSPP's renderers.
