<p align="center"><img src="docs/assets/banner.svg" alt="ge-gxm banner: a display list of commands turning into a GPU-drawn triangle" width="760"></p>

# ge-gxm

The translation core of the ecosystem: runs PSP GE display lists and issues native GXM (PowerVR) draws on the PS Vita, at 480×272 or 960×544.

**Status: In development · partial implementation.** It is not a complete GE replacement. Unsupported
commands and parameter combinations return errors instead of falling back to a software renderer. Read
[coverage](docs/coverage.md) before integrating it. Physical Vita hardware has not been tested.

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
| **ge-gxm** (this repository) | PSP GE → Vita GXM translation core | In development |
| [ge-bench](https://github.com/mrfiskare/ge-bench) | Baselines, profiling and regression measurements | Planned · scaffold only |
| [adrenaline-native-res](https://github.com/mrfiskare/adrenaline-native-res) | Integration fork of NativeRes; the final product | Fork · integration planned |
| [ge-capture](https://github.com/mrfiskare/ge-capture) | Low-overhead, faithful live GE capture and transport | Planned · scaffold only |
| [ge-cache](https://github.com/mrfiskare/ge-cache) | Graphics resource reuse and invalidation | Planned · scaffold only |
| [ge-fast](https://github.com/mrfiskare/ge-fast) | Measured performance patches for ge-gxm | Planned · scaffold only |
| [ge-present](https://github.com/mrfiskare/ge-present) | Nonblocking frame delivery and pacing | Planned · scaffold only |

Development order: ge-gxm completion → ge-bench → adrenaline-native-res integration → ge-capture →
ge-cache → ge-fast → ge-present → final integration and hardware validation in the fork.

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

### Conformance app

The app runs every case at both resolutions at startup, and its panel lists 111 cases with their results. It also replays recorded PSP hardware probes and recorded PPSSPP frames placed in `ux0:data/` as `.gep` jobs.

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

For Vita3K pixel diagnostics on an installed build, use `python tools/replay_vita3k.py --cold
--exe <Vita3K.exe> --config <profile-config.yml> --profile <VitaFS>`. Point it only at a dedicated,
disposable emulator profile. It snapshots the configuration and saves per-run evidence under `build/`.
`tests/vita3k-request.json` describes the automated install-and-observe run.

## Validation status

Measured results, conditions and reproduction commands are in [docs/validation.md](docs/validation.md).
In summary:

- **Vita3K (Vulkan):** the built-in suite passes 222/222 cold (111 fixtures at both resolutions), and
  external PSP exact-colour probes match 103 of 107 CRCs. The four that differ are characterized in
  [docs/validation.md](docs/validation.md).
- **Host:** the GE tests pass 12/12.
- **Recorded PPSSPP frames:** 35 of 39 recorded frames render through this front end and the GXM backend
  in Vita3K. Two want a palette and one a texture that the recording does not contain, and one generates
  a projective texture coordinate whose third component is not positive at a corner.
- **Physical Vita:** not tested.

Emulator timings are functional evidence, not handheld performance.

## Library integration

1. **Link** `build/vita/libgegxm.a`, then
   `build/rust/armv7-sony-vita-newlibeabihf/release/libgefront.a`, then the VitaSDK GXM imports. The
   public C interfaces are [`ge.h`](include/ge.h) and [`ge_gxm.h`](include/ge_gxm.h).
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
