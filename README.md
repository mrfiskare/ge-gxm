<p align="center"><img src="docs/assets/banner.svg" alt="ge-gxm banner: a display list of commands turning into a GPU-drawn triangle" width="760"></p>

# ge-gxm

The translation core of the ecosystem: runs PSP GE display lists and issues native GXM (PowerVR) draws on the PS Vita, at 480×272 or 960×544.

**Status: paused since 29 December 2026 · partial implementation.** In the fork it drew God of War: Chains of Olympus and
Need for Speed: Underground Rivals at 960×544 on a Vita without a failed frame, but with only about 5 to 7 and 11 to 13
native pictures per second. The fork's renderer is now KZODG, which works differently. ge-gxm remains useful as the more
accurate one and for its tools. Newer, unproven work is on `claude/project-thread-zqibn4`.

It is not a complete GE replacement. Unsupported
commands and parameter combinations return errors instead of falling back to a software renderer. Read
[coverage](docs/coverage.md) before integrating it. The built-in suite and 107 PSP probes have been run on a
physical Vita; the full PPSSPP framedump corpus has been measured on Vita3K, with remaining differences
documented in [validation](docs/validation.md).

## Purpose

ge-gxm turns the commands a PSP game sends to its graphics engine (GE) into GXM draws at the Vita's
native resolution. It is the secondary renderer that the
[NativeRes fork](https://github.com/mrfiskare/adrenaline-native-res) will draw with, while Sony's own GE
emulation keeps running unchanged. The list walker, vertex decoder, texture decoding and Bezier/spline
tessellation come from NativeRes's `core` crate. The project adds the GE-to-GXM translation and a
conformance app.

## Scope and non-goals

- **In scope:** bounded display-list execution with stall/resume and budgets, GE transform, lighting,
  texture and framebuffer state on GXM, a C interface for integration, host regression tests and a Vita
  conformance app.
- **Non-goals:** a virtual GE or scheduler, interrupts, a software-rendering fallback, PSP CPU emulation,
  or changes to the game's display lists.

## Ecosystem position

The ecosystem draws PSP games at the Vita's native 960×544 with GXM, alongside Sony's untouched PSP GE
(dual rendering), in an optimized fork of [NativeRes](https://github.com/Divi-0/adrenaline-native-res).

| Repository | Role | Status |
|---|---|---|
| **ge-gxm** (this repository) | PSP GE → Vita GXM translation core | Paused since 29 December 2026: accurate, but too slow in heavy games |
| [ge-bench](https://github.com/mrfiskare/ge-bench) | Baselines, profiling and regression measurements | In use, on a real Vita with real games too |
| [adrenaline-native-res](https://github.com/mrfiskare/adrenaline-native-res) | Integration fork of NativeRes; holds the current renderer, KZODG | Feature work paused for a review, 31 December 2026 |
| [ge-capture](https://github.com/mrfiskare/ge-capture) | Low-overhead, faithful live GE capture and transport | Implemented in the fork for ge-gxm; documentation only; paused |
| [ge-cache](https://github.com/mrfiskare/ge-cache) | Graphics resource reuse and invalidation | First work merged into ge-gxm; documentation only; paused |
| [ge-fast](https://github.com/mrfiskare/ge-fast) | Measured performance patches for ge-gxm | Patches taken into ge-gxm; paused |
| [ge-present](https://github.com/mrfiskare/ge-present) | Nonblocking frame delivery and pacing | Implemented for the ge-gxm build; paused |
| [ge-vita-companion](https://github.com/mrfiskare/ge-vita-companion) | Optional access to a physical Vita for hardware checks | In use |

Current direction: since 29 December 2026 the renderer under development is KZODG, in
[adrenaline-native-res](https://github.com/mrfiskare/adrenaline-native-res/tree/main/kzodg). It doesn't use ge-gxm, so the
repositories that served the ge-gxm build are paused, not abandoned.

## Build and test

You need VitaSDK, Git, Python 3, and Rust nightly `2026-10-01` with `rust-src`. On Windows, run these
commands inside WSL.

```sh
sh tools/build.sh host    # host-side GE regressions
sh tools/build.sh         # Vita static libraries and VPK
```

- The build fetches pinned, GPL-licensed NativeRes source into `.deps/`, and embeds compiled GXP shaders
  from NativeRes and `shaders/`.
- Set `VITASDK` if it isn't `/usr/local/vitasdk`.
- The output is `build/vita/gecheck.vpk` (title `GEGPU0001`). It needs no runtime shader compiler and no
  plugin.

### What you need

| To build and test | Why | Where it comes from |
|---|---|---|
| VitaSDK with `armv7-sony-vita-newlibeabihf` | the GXM backend, the app and the VPK | `VITASDK`, or `/usr/local/vitasdk` |
| Rust nightly `2026-10-01` with `rust-src` | the GE front end, built `no_std` through `-Z build-std` | `rustup toolchain install nightly-2026-10-01` and `rustup component add rust-src --toolchain nightly-2026-10-01` |
| Python 3 | the build's shader table, and every tool in `tools/` | your own installation |
| Git | fetching the pinned NativeRes source | your own installation |
| NativeRes at `8140645230b629130330e36bafb4a6d48edeffd0` | the GE algorithms and GXP programs this project shares with it | fetched into `.deps/` by `tools/build.sh`; see [THIRD_PARTY.md](THIRD_PARTY.md) |

Nothing else is needed to build the VPK or to run the host tests. The rest only reproduces the
measurements in [docs/validation.md](docs/validation.md):

| To reproduce the measurements | Why | Where it comes from |
|---|---|---|
| [Vita3K](https://github.com/Vita3K/Vita3K-builds/releases/tag/4691), official build 4691 | running the VPK and the probe jobs without hardware; no firmware needed | downloaded into `build/` by `tools/vita3k.py` when a tool first needs it |
| `libshacccg.suprx` | recompiling `shaders/*.cg`; the compiled `.gxp` are committed, so only a shader change needs it | extracted from a PS Vita you own, and not redistributable; `tools/compile_gxp.py --shacccg`, or `GE_LIBSHACCCG` |
| A [pspautotests](https://github.com/hrydgard/pspautotests) clone | the jobs `tools/geprobe.py` builds | passed as its first argument |
| A [PPSSPP](https://github.com/hrydgard/ppsspp) checkout | `tools/coverage.py`, which rebuilds `docs/coverage.csv` from the opcode tables | passed as its first argument |
| `cramjam` | `tools/ppdmp.py` and `tools/ppplay.py`, which read PPSSPP GE recordings | `python -m pip install cramjam==2.15.0` |
| Probe snapshots in `build/jobs` and frame recordings in `build/dumps` | the external PSP probes and the recorded-frame corpus | recorded from hardware and games of your own; none are distributed here |

Every tool takes its paths as flags or environment variables, so no install location or checkout
layout is assumed, and nothing outside `build/` and the profile you name is written.

### Conformance app

The app runs every built-in fixture at both resolutions at startup and lists their results in its panel. It also replays recorded PSP hardware probes and recorded PPSSPP frames prepared as `.gep` jobs.

| Button | Action |
|---|---|
| **D-pad** | Select a case |
| **L/R** | Change page |
| **Cross** | Rerun the selection |
| **L+Cross** | Export GPU, analytic-reference and XOR-difference BMP images for the selection |
| **Circle** | Run the suite |
| **Triangle** | Change resolution |
| **Square** | Cycle the GPU, reference, RGB XOR and GPU-alpha views |
| **Select** | Toggle the list |
| **Start** | Quit |

Results and end-to-end render-and-readback timings go to `ux0:data/gegpu0001.log`. The timings include
synchronization and transfer, so they are not GPU timestamps.

### Vita3K

```sh
python tools/replay_vita3k.py
```

The first run downloads official Vita3K build **4691** (`8041ef142`) into `build/` and checks its SHA-256. This is the
one version the project is tested with; it is pinned in [`tools/vita3k.py`](tools/vita3k.py). Other builds give
other pixels, so `--exe` refuses them unless you add `--any-build`, and their results are not recorded here.

It installs the VPK, runs the suite, prints `PASS` or `FAIL` and saves the logs under `build/`. Nothing else has
to be set up: no firmware, no Vita3K configuration and no GPU, as a software Vulkan driver will do. It uses a
profile of its own in `build/vita3k-profile`, so your Vita3K settings, apps and saves stay as they are.

- **Windows:** build in WSL, and run this command in Windows.
- **Linux (x86-64):** run it as it is.
- **macOS and ARM:** not tested, and nothing is downloaded. Install build 4691 yourself and pass it with `--exe`.

Vita3K may crash or hang while it closes, after the results are saved. The script reports that separately.

### Physical Vita

[ge-vita-companion](https://github.com/mrfiskare/ge-vita-companion) can run the suite on a console of your own. It
is optional: no build, host test or Vita3K run needs it. Set it up as its README describes, with `GEGPU0001` in
`allowed_titleids` and the log and stop file below in `write_roots`, then run:

```sh
export GE_VITA_COMPANION="${GE_VITA_COMPANION:-../ge-vita-companion}"
python "$GE_VITA_COMPANION/tools/vitactl.py" status    # exit 4: no Vita, report the run as not run
python "$GE_VITA_COMPANION/tools/vitactl.py" run-app --vpk build/vita/gecheck.vpk \
  --log ux0:data/gegpu0001.log --until "^SUITE cases=" --timeout 900 \
  --stop-file ux0:data/gegpu0001.stop --stopped "^DONE " \
  --out build/hardware/gegpu0001.log
```

It installs the VPK, runs the suite, saves the log and removes the app again. Exit code 0 means only that the log
was collected. The suite passed if the log has `INIT rc=0`, `failed=0` in its `SUITE` line and
`DONE rc=0 cleanup=0`. On Windows, build in WSL and run `vitactl` wherever the Vita can be reached.

## Validation status

Measured results, conditions and reproduction commands are in [docs/validation.md](docs/validation.md).
In summary:

- **Vita3K 4691 (`8041ef142`):** the built-in suite passes 312/312 (the first 156 fixtures at both resolutions) and the PSP
  probes match 105 of 107 CRCs. Of 1,166 recorded frames, 314 are exact, 769 close, 48 wrong and 5 refused; 28 have
  no colour reference and 2 timed out. This run used a software Vulkan driver, whose depths differ from a GPU's. The
  last run on a GPU, before the newest fixes, had 1,002 exact depth buffers, 9 within one step and 98 different. See
  [docs/validation.md](docs/validation.md) for tested revisions and remaining differences.
- **Host:** 138 GE tests and 10 Python tooling tests pass.
- **Physical Vita:** the built-in suite passes 308/308 with the newest fixes. The PSP probe run before them matched 105/107.
  Four of six targeted smoke captures passed colour; the six depth comparisons differed by 2–9 pixels. See
  [validation](docs/validation.md#latest-full-validation).

Emulator timings are functional evidence, not handheld performance.
The [depth-mirror feedback investigation](docs/validation.md#depth-mirror-sprite-feedback-investigation-candidate-on-9d059b0)
records separate candidate results for the six smoke captures, including the remaining bloom mismatch.

## Library integration

1. **Link** `build/vita/libgegxm.a`, then
   `build/rust/armv7-sony-vita-newlibeabihf/release/libgefront.a`, then the VitaSDK GXM imports. The
   public C interfaces are [`ge.h`](include/ge.h) and [`ge_gxm.h`](include/ge_gxm.h).
   The GXP bytecode is embedded in `libgegxm.a`; consumers do not need a runtime shader compiler
   or loose shader files. Keep the public headers and both libraries from the same source revision.
   Preserve `build/vita/gecheck.build.json` alongside the libraries and VPK to record the header,
   library, shader table, and executable hashes.
2. **Set up GXM:** an immediate context, a shader patcher, a render target and a mapped upload arena.
   Create the GE and GXM objects once.
3. **Draw a list.** Begin a GXM scene, call `ge_gxm_begin` with scale 1 or 2, call `ge_start` with the
   guest list PC, then call `ge_gxm_run` (or `ge_gxm_run_memory`) with bounded memory callbacks.
4. **Finish.** End the scene, and wait for GPU completion before recycling the upload storage.
   `app/gpu.c` demonstrates setup, a synchronized readback and presentation.

Run results and state:

- A positive return from a run is a stall (`1`) or an exhausted budget (`2`). Continue the list by
  calling the run function again.
- A negative return invalidates the current list. Draws or writes already emitted are not rolled back,
  and `ge_fault` reports the command word or the failing address. Reset GE state after a failed list,
  unless you deliberately want its partial state.
- Use the same `Ge` across lists to keep GE register state, or `ge_reset` for independent fixtures.
- On the host, the front end can run with a draw callback instead of GXM.

## License and attribution

GPL-3.0-or-later; see [LICENSE](LICENSE). The front end links `nativeres-core` from
[NativeRes](https://github.com/Divi-0/adrenaline-native-res) (GPL-3.0-or-later) at a pinned revision.
Some algorithms are adapted from [PPSSPP](https://github.com/hrydgard/ppsspp) (GPL-2.0-or-later). Sources,
revisions and notices are listed in [THIRD_PARTY.md](THIRD_PARTY.md). No game data, firmware, Sony
shader compiler or frame dumps are included. This is an independent community project, not affiliated
with Sony or with the upstream projects it builds on.

## Contributing

Issues and pull requests are welcome. Keep changes small and measured. Include the commands you ran and
their real output, report host, Vita3K and hardware results separately, and never commit game content or
private dumps.

## AI disclosure

AI assistance is used for project planning, documentation and development. AI-generated changes are subject to testing and review; no claim of hardware validation is made without measured evidence. Contributions and issue reports are welcome.
