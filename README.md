# PSP GE → Vita GXM

This is a **partial implementation**, not the requested complete GE replacement. It runs bounded PSP GE display lists and issues native PowerVR draws. Unsupported commands and parameter combinations return errors instead of invoking a software renderer. See [coverage](docs/coverage.md) before integrating it.

## Build and run

With VitaSDK, Git, Python 3 and Rust nightly `2026-10-01` with `rust-src` installed:

```sh
sh tools/build.sh host    # host-side GE regressions
sh tools/build.sh         # Vita static libraries and VPK
```

On this machine use `wsl.exe -e sh -lc 'sh tools/build.sh'`. The build fetches pinned, GPL-licensed NativeRes source and embeds compiled GXP shaders from NativeRes and `shaders/`. Set `VITASDK` if it isn't `/usr/local/vitasdk`. The package is `build/vita/gecheck.vpk` (title `GEGPU0001`). It does not need a runtime shader compiler or a plugin.

The app runs both resolutions at startup. The panel lists 67 cases and their results at each resolution. **D-pad** selects a case; **L/R** pages; **Cross** reruns the selection; **L+Cross** exports GPU, analytic-reference, and XOR-difference BMP images for the selected case; **Circle** runs the suite; **Triangle** changes resolution; **Square** cycles GPU, reference, RGB XOR, and GPU alpha views; **Select** toggles the list; **Start** quits. Results and end-to-end render-and-readback timings are in `ux0:data/gegpu0001.log`. Timings include synchronization and transfer; they are not GPU timestamps. See [validation](docs/validation.md) for probe commands, exact results, and package identity.

On Windows, the existing VitaHomebrewLab environment can install/test the VPK with `python -m framework.vitalab external-run --project-root C:/Git/psp-to-vita-graphics --request tests/vita3k-request.json --profile phase51-release`. For pixel diagnostics on the same installed title use `python tools/replay_vita3k.py --cold --exe <Vita3K.exe> --config <profile-config.yml> --profile <VitaFS>` from this checkout. Only use the replay runner against the isolated lab profile. It snapshots configuration and saves per-run evidence under `build/`.

## Library integration

Link `build/vita/libgegxm.a` followed by `build/rust/armv7-sony-vita-newlibeabihf/release/libgefront.a` and VitaSDK GXM imports. The public C interfaces are [`ge.h`](include/ge.h) and [`ge_gxm.h`](include/ge_gxm.h). Initialize GXM and create an immediate context, patcher, render target and mapped upload arena. Create the GE and GXM objects once, then begin a GXM scene. Call `ge_gxm_begin` with scale 1 or 2, `ge_start` with the guest list PC, and `ge_gxm_run` (or `ge_gxm_run_memory`) with bounded memory callbacks. End the scene and wait for GPU completion before recycling upload storage. `app/gpu.c` demonstrates setup, a synchronized readback and presentation. Use the same `Ge` across lists to retain GE register state, or `ge_reset` for independent fixtures.

The front end can also run on the host with a draw callback. A positive return from a run means stall (`1`) or budget exhaustion (`2`); continue the list by calling the run function again. A negative return invalidates the current list; already emitted draws or writes are not rolled back. `ge_fault` reports the command word or failing address. Reset GE state after a failed list unless the caller deliberately wants its partial state.
