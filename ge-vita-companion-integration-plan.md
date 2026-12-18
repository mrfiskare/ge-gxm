# ge-vita-companion integration plan for ge-gxm

Instructions for the agent working on ge-gxm. Start when your current task is finished and the working tree is
clean. Delete this file in the last commit of the integration.

## Context

[ge-vita-companion](https://github.com/mrfiskare/ge-vita-companion) gives agents access to a physical PS Vita. Its
`tools/vitactl.py run-app` installs a VPK, launches it, waits for a log line, downloads the log and removes the
app. ge-gxm has only been validated on the host and in Vita3K, and its docs say "Physical Vita: not tested".
The conformance app already fits: title `GEGPU0001`, log `ux0:data/gegpu0001.log`, stop file
`ux0:data/gegpu0001.stop`. No app change should be needed.

Read ge-vita-companion's `docs/integration.md` and `docs/validation.md` first. The second one says what has
already been tried on hardware.

## Steps

1. **Check availability.**

   ```sh
   export GE_VITA_COMPANION="${GE_VITA_COMPANION:-../ge-vita-companion}"
   python "$GE_VITA_COMPANION/tools/vitactl.py" status
   ```

   If the checkout is missing or the exit code is 4, do steps 4 and 5 only and report the hardware run as not
   run. On Windows, build in WSL but run `vitactl` wherever the Vita is reachable.

2. **Build and run the suite.** Record the revision and the VPK's SHA-256 hash.

   ```sh
   sh tools/build.sh host && sh tools/build.sh
   python "$GE_VITA_COMPANION/tools/vitactl.py" run-app --vpk build/vita/gecheck.vpk \
     --log ux0:data/gegpu0001.log --until "^SUITE cases=" --timeout 900 \
     --stop-file ux0:data/gegpu0001.stop --stopped "^DONE " \
     --out build/hardware/gegpu0001.log
   ```

   Exit code 0 means only that the log was collected. The suite passed if the log has `INIT rc=0`, `failed=0` in
   the `SUITE` line, and a clean `DONE` line. After a timeout, inspect the Vita before you run it again.

3. **Investigate differences.** Compare failing cases with the Vita3K results for the same VPK. Fix real defects
   in separate commits with a regression test. Never change an expected result just to match the hardware.

4. **Update the docs with what you observed.**
   - `docs/validation.md`: replace `NOT TESTED` in the "Physical Vita" row with the result, and add the
     revision, VPK hash, firmware, command, date and limitations. Leave the historical section as it is.
   - `README.md`: update the status paragraph and the "Physical Vita" line in "Validation status". Add a short
     "Physical Vita" part with the command from step 2 next to the Vita3K instructions.
   - Timings in this log include readback and synchronization. Do not present them as GPU or game performance.

5. **Update the ecosystem table in `README.md`.**
   - Add this row at the end:

     ```text
     | [ge-vita-companion](https://github.com/mrfiskare/ge-vita-companion) | Optional access to a physical Vita for hardware checks | In development |
     ```

   - ge-bench is no longer a scaffold. Its own README says `Software verified; hardware deferred`.

## Later, if useful

The external PSP probes need `ux0:data/gegpu0001.probes`, and the results in `ux0:data/gegpu0001.pixels`. Neither
file is in ge-vita-companion's default `write_roots`. Ask the owner before adding them to the local config.
`run-app` collects only the log, so upload the probes before the run and download the pixels after it.

## Limits

- Builds, host tests and CI must not need ge-vita-companion or a Vita.
- No reboots, plugin installs or wider `vitactl` limits without the owner's approval.
- Keep device logs under `build/`. Do not commit them, the Vita's address or any personal path.
- Report host, Vita3K and physical-Vita results separately.

## Done when

- The suite result from a physical Vita is documented, or the run is reported as not run with the reason.
- `GEGPU0001` is no longer installed, and `run-app` listed every required cleanup step as successful.
- `sh tools/build.sh host` still passes, and the README table matches the sibling repositories.
