# Validation

## Quick mode

Off by default (`ge_quick` and `ge_gxm_set_quick`; `APP_FLAGS=-DSUITE_QUICK=1` turns it on in the app, `=3` with `GE_MESHES`, which also draws 72 scenes of meshes both ways and
compares them; for Vita3K build that with `FOR_VITA3K=1`, see `tools/shaders.py`). GXM filters and
blends in place of the fragment programs, a texture is sampled at every pixel of the target instead of every PSP
pixel, and a mesh is one draw. The picture is not the GE's exact one. The renderer needs 256 KiB of the shader
patcher's fragment memory: with 64 KiB a Vita refused the quick programs (`0x805b0024`) and drew with much longer ones.

The app runs at an application's usual clocks, 333 MHz CPU and 111 MHz GPU. A game in Adrenaline was measured at 444
and 222 MHz: `APP_FLAGS=-DGAME_CLOCKS` sets those. The log's `CLOCKS` line says which a run had.

On a Vita, 2026-12-22, standalone timing at 333 MHz CPU and 111 MHz GPU, drawn at 960x544, in ms per frame. Measured
on `d9167b7` with the first version of the mode, before sprites took their planes' coordinates and before mip levels.
CPU submit includes the front end.

| Scene | Mode | Front end | CPU submit | GPU wait | Total |
|---|---|---:|---:|---:|---:|
| `heavy` | exact | 14.8 | 29.7 | 38.7 | 68.5 |
| `heavy` | quick | 9.7 | 11.1 | 7.2 | 18.5 |
| `fps60` | exact | 4.4 | 8.2 | 28.3 | 36.6 |
| `fps60` | quick | 3.1 | 3.6 | 6.1 | 9.8 |
| `grid16` | exact | 7.7 | 9.2 | 90.3 | 99.8 |
| `grid16` | quick | 4.5 | 4.9 | 8.3 | 13.3 |

These are synthetic scenes. Seven recorded game frames were replayed on the same Vita that day at 960x544, before the
sprite fix in `157be14`. The times are for replaying a whole recording, in ms, so they are not frame rates:

| Recording | GPU wait, exact | GPU wait, quick | CPU, exact | CPU, quick |
|---|---:|---:|---:|---:|
| God Eater | 1,994 | 89 | 429 | 385 |
| Dante's Inferno | 24,660 | 8,478 | 4,950 | 2,424 |
| God of War | 6,740 | 1,340 | 2,394 | 1,682 |
| Jak and Daxter | 3,575 | 543 | 4,246 | 3,235 |
| GTA | 2,916 | 113 | 4,430 | 1,895 |
| SOCOM | 1,990 | 91 | 1,254 | 1,092 |
| ATV Offroad | 2,943 | 85 | 1,871 | 1,352 |

No quick program was refused in 21 replays, and the exact pictures were those of Vita3K in all seven.

Three later changes save front-end work without changing what is drawn: matrices and lights are kept between draws and
looked at again only when the state counts a change, bones are applied in vector lanes, and all the rows a drawn buffer
is known to hold are remembered. Instructions of the front end for the same recordings in quick mode, counted on x86
with warm caches, against `157be14`:

| God of War | God Eater | Jak and Daxter | SOCOM | ATV Offroad | GTA | Dante's Inferno |
|---:|---:|---:|---:|---:|---:|---:|
| -27.8% | -17.8% | -12.2% | -11.3% | -7.3% | -5.4% | +0.2% |

In Vita3K 4691 the pictures, depths and draw counts of 21 replays are the same with and without them, quick on and off.
The suite passes 310/310 with quick off and differs in the same 33 cases with it on; the 107 probe CRCs are unchanged.
Those runs and counts had the pending glow correction on both sides. 12,000 random lists with overlapping buffers gave
the same output too.

On the Vita, with those three savings and without (`aa4d5d6` against `b755796`), the second drawing of one recorded
frame at 2x and 333 MHz, each build run once, in ms:

| Recording | Front end | Whole frame |
| --- | ---: | ---: |
| God Eater Burst | 283 to 147 | 400 to 263 |
| God of War | 1,039 to 722 | 1,535 to 1,216 |
| Jak and Daxter | 2,462 to 1,999 | 3,030 to 2,563 |
| GTA | 1,082 to 883 | 1,809 to 1,609 |

After that a mesh's vertices are transformed four at a time before its triangles are put together, with the same
24-bit arithmetic, and only those of drawn triangles are lit and coloured. The backend gets each vertex once, with the
triangles' indices. A plain drawn vertex takes about 45% fewer Arm instructions in the front end than at `8ae09a7`
(counted under `qemu-arm`), a culled one fewer still. Over 12,000 random lists in quick mode, the triangles that can
reach the scissor, their vertices and their raster state are the same as at `8ae09a7`, bit for bit. What differs is
bookkeeping: which uniforms of an earlier triangle are left over, and how often a texture is decoded. The suite passes
312/312 in Vita3K 4691 with quick off. These two have not run on a Vita, and the suite not yet with quick on.

On the Vita, at 333 MHz and 960x544, the 14 pictures are identical too. Second drawing of the same recording, in ms:

| Recording | Front end | Change | Whole frame |
|---|---:|---:|---:|
| God of War | 1,379 to 1,092 | -20.8% | -9.7% |
| God Eater | 347 to 284 | -18.2% | -13.8% |
| Jak and Daxter | 2,855 to 2,464 | -13.7% | -10.6% |
| ATV Offroad | 1,301 to 1,191 | -8.4% | -7.5% |
| SOCOM | 1,023 to 943 | -7.9% | -4.7% |
| GTA | 1,199 to 1,137 | -5.2% | -3.4% |
| Dante's Inferno | 2,145 to 2,107 | -1.8% | -0.3% |

In Vita3K 4691, on `c704535` with this mode:

- **Off:** the suite passes 310/310, and the 107 probe CRCs are those of `c704535`.
- **On, suite:** 33 of 310 cases differ from the exact picture. All 14 cases of palettes and kept textures pass.
- **On, 1,166 recordings:** no crash, and the same 5 refused. Of 1,161 pictures 310 differ from the exact one in at
  least one block of 16x16 pixels, 166 in more than 20 of 510 blocks and 89 in more than 100. With the sprite fix of
  `157be14` and the correction for blurs below: 295, 143 and 73.

Known differences:

- Blur passes glow too much, on a Vita as in Vita3K. The GE rounds each half of a blend down and the GPU rounds to the
  nearest, which adds up over the passes. On the Vita the average is 31 of 255 levels too bright in God Eater, 26 in
  Dante's Inferno and 5 in God of War. The colour is now taken down by a little less than half a level for that. In
  Vita3K it leaves 8 of 36 levels in God Eater and 4 of 21 in Dante's Inferno, and turns God of War 1 to 2 too dark.
  It is not enough for blur buffers of 16 bits (Fate/Extra, Shin Sangoku Musou), and Ridge Racer gets slightly worse.
- SOCOM showed thin lines on a Vita at 480x272, where a point sample falls on the edge of a texel. Vita3K does not show
  them. `157be14` removes SOCOM's wrong colours at 960x544 in Vita3K (472 of 510 blocks differed, now none); the lines
  are gone on the Vita as well.
- Mip levels are GXM's choice: the ground of ATV Offroad is closer in two recordings and too blurred in two.
- 16-bit buffers are not rounded or dithered, and what is blended many times adds up to another shade.
- Levels that are not each half the size of the one before, and textures that are not kept, use the largest level.

With the correction for blurs, on a Vita on 2026-12-22: 31 of 310 suite cases differ from the exact picture, all of them
in Vita3K as well. Average brightness of the picture above the exact one, of 255 levels, before and with it:

| Recording | 480x272 | 960x544 |
|---|---:|---:|
| God Eater | +30.9 to +11.3 | +29.6 to +10.4 |
| Dante's Inferno | +26.1 to +9.2 | +18.0 to +2.6 |
| God of War | +4.9 to +2.4 | +3.8 to +1.3 |
| Jak and Daxter | +1.1 to +0.6 | +1.4 to +0.8 |
| GTA | +1.5 to +0.8 | +1.7 to +1.0 |
| SOCOM | +0.1 to -2.8 | +1.8 to -2.8 |
| ATV Offroad | +5.8 to +5.5 | +10.1 to +9.7 |

The times stay nearly the same, except for SOCOM, which takes 6 to 11% longer.

## Kept textures that stay (against `8d23714`)

Measured on 22 December 2026, on a PC except for the first item below. `src/room.rs` decides which kept textures make room,
and checking that one is unchanged reads less.

The input is 1,167 recordings of `hrydgard/ppsspp-framedumps`. Each was replayed as the same frame several times in a
row, with 6 MiB for kept textures and 16 MiB for buffers as in the fork, through the real front end and `gxm.c` over a
GXM that draws nothing. 1,101 of them run to their end; the other 66 stop at the same error before and after.

| Fourth frame, all 1,101 together | Before | After |
|---|---:|---:|
| Textures decoded again | 26,589 | 11,534 |
| Texels uploaded, MiB | 5,285 | 5,059 |
| Waits for the GPU | 35,648 | 35,678 |
| Scenes | 28,648 | 28,678 |

- **On a Vita** (`86ea82c`): 310/310 suite cases pass and the saved picture sums match. The three timing frames of the
  benchmark, heavy, fps60 and grid16, take 0.4 to 1.6% less total time than with PR 2. The recordings were not replayed
  there, so the gain in scenes with more textures than fit is not timed on a Vita.
- 106 recordings decode fewer textures and 6 decode more: five by 2 to 4, Colin McRae Dirt 2 `13012 _0001` by 9 (164 to 173).
  The two GTA Liberty City Stories frames of `15149` go from 1,526 and 1,520 to none. Gran Turismo stays above 900: it
  needs 12 to 22 MiB.
- 23 recordings end more scenes early to make room and 8 fewer: 30 more in all.
- **Same texels:** the texels of every texture bound, in order, are the same in all 1,167 recordings over three frames,
  and none is overwritten before its scene is finished. For this both revisions were built to clear the space beside
  narrower mip levels, which no draw samples. A repeated frame does not change its textures; the host tests do.
- **Instructions on x86-64** (callgrind), four frames: 0.90 of before as geometric mean over 29 recordings, every
  fortieth. Rockman Dash takes half; none takes more. Those with the largest gain hold thousands of pauses in their
  list, which the recording format adds, so a game gains less there. Over 18 recordings picked because their number of
  decodes changed: 0.86, from 0.70 to 0.99.
- **ARM instructions** of one frame (Vita target under `qemu-arm`), in thousands:

| Recording | Before | After |
|---|---:|---:|
| `14861 ULES00718` | 99,531 | 63,571 |
| `16131 ULUS10446` | 88,238 | 63,012 |
| Ridge Racer `ULUS10001` | 108,514 | 94,178 |
| `17213 ULJM05287` | 1,507 | 1,402 |
| Hot Pixel `15826` | 2,846 | 2,788 |
| `15232 ULJM05252` | 13,308 | 13,175 |
| Ghost in the Shell `12519` | 19,108 | 18,989 |

- **Built-in suite:** 310/310 in Vita3K 4691 on Linux with llvmpipe. The corpus was not drawn there again.
- **Host:** 102 GE tests pass, and the Python tests.
- The front end's table of known textures takes 136 KiB instead of 68.
- `gecheck.vpk` SHA-256: `e2e0f81e1e3611a1112b76cdc9b4fd0e944c0af752553ca87e44c4d37dd1b33e`.

## Compatibility fixes on `d9167b7`

Tested in Vita3K 4691 on Linux with llvmpipe, a software Vulkan driver, on 22 December 2026, and at `c178bab`
on a Vita (last items below). The recordings were not replayed on a Vita. The base was replayed in the same setup, since llvmpipe gives other depths than the Windows runs below.

| 1,166 framedumps | `fe2b59b` | With the fixes |
|---|---:|---:|
| Colour exact / close | 295 / 765 | 314 / 769 |
| Wrong | 71 | 48 |
| Refused / no reference / timed out | 5 / 28 / 2 | 5 / 28 / 2 |

No colour verdict got worse and no depth buffer got further from its reference; 14 depth buffers got closer. Of the
frames that passed before, three have more differing pixels: NBA Live 10 `6614 ULES01310_0004` (179 to 200) and two
others by one and two.

Of the 23 frames that now pass, 12 were drawn wrong by the renderer:

| What the GE does | Frames |
|---|---|
| A texture decoded while its alpha did not count is read again once it does | Patlabor `16992`, `17061` (both exact) |
| The low four bits of a buffer's address do nothing | Ultimate Ghosts'n Goblins `12981 _0002`, `20728` |
| Generated texture coordinates add up in 24 bits | Colin McRae Dirt 2 `13012 _0002` |
| Coordinates of a textured line are divided by q at every pixel | `16131 ULUS10094_0003` |
| A sprite's first column is up to nine sixteenths past its left edge | Gran Turismo `14144`, `15802` (both exact) |
| Coordinates too large for the shader's floats still draw | MLB `9308 _0001`, `_0002` |
| A slope keeps the GE's whole depths where no alpha test can fail | The Force Unleashed `9572`, `20148` |

Drawing past a buffer's right edge, which goes on one row below, made no wrong frame pass; it made Tokimeki
Memorial 4 and Symphony of the Night exact. The other 11 say nothing about the renderer on a console:

- Three were Vita3K's: it leaves out a tile whose first pixel is the region clip's end (Juiced 2 `7295 _0001`,
  Initial D `8326 ULJM95001`, both frames). They fail again without that one change.
- Four were the recording converter's: a texture recorded with too few bytes was filled up with zeros
  (`16131 ULUS10581_0002`, Ridge Racer 2 `20839 _0002`, Need for Speed Carbon `21780`, MLB `9308 _0003`). They fail
  again with the old converter.
- Four change with the order of the replay: Rockman Dash (`11443 ULJM05037_0001`, `13910 ULJM05037_0001`) and Silent
  Hill Origins (`ULES00869_0014`, `_0016`).

- **Built-in suite:** 308/308. **PSP probes:** 105/107; `pixel-14` and `pixel-15` differ, as before.
- **Host:** 88 GE tests and 10 Python tests pass.
- **Front-end cost:** ARM instructions per frame, counted as [below](#instruction-counts),
  against `d9167b7`: heavy -0.01%, fps60 +0.07%, grid16 -0.6%. A draw that passes a buffer's right edge is submitted
  once more for every row it goes on; 241 of the recordings hold one.
- `gecheck.vpk` SHA-256: `2ac2e46851eff0241c716beb4cc1e554c0516b16abd8058079d35ce7953a697e`.
- **On a Vita:** the suite passes 308/308. Timed at 333 MHz CPU and 111 MHz GPU, two runs each, the fixes cost 2 to 3%
  of the CPU submit time, which includes the front end. The GPU wait and the checksums are unchanged. The instruction
  counts above did not show this cost, and its cause is not known.

| CPU submit, ms per frame | `d9167b7` | `c178bab` | GPU wait with the fixes |
|---|---:|---:|---:|
| `heavy` | 29.49, 29.62 | 30.49, 30.55 | 38.7 to 38.8 |
| `fps60` | 8.13, 8.19 | 8.41, 8.44 | 27.9 to 28.6 |
| `grid16` | 9.21, 9.19 | 9.34, 9.50 | 90.3 to 90.5 |

## Latest full validation

The depth-mirror sprite feedback renderer revision `1a4eb5228dc2de711142a0e7d5775002dbfe2727`
completed all 1,166 framedumps on pinned Vita3K 4691. The [artifact record and hardware
checks](#bounded-candidate-validation) below identify the tested executable and dependencies.

| Measure | Previous verified build | Feedback revision |
|---|---:|---:|
| Colour exact / close | 294 / 764 | 294 / 768 |
| Wrong / refused / crashed / no reference | 75 / 5 / 0 / 28 | 71 / 5 / 0 / 28 |
| Depth exact / within one / different / not compared | 1,002 / 9 / 98 / 57 | 1,002 / 9 / 98 / 57 |
| Both colour and depth pass | 950 | 954 |
| Batch losses / isolated recoveries | 0 / 0 | 0 / 0 |

The only classification changes were `_0001`, `_0002`, `_0004`, and `_0005` in
the UCES01225 smoke group, all wrong → close. No depth metric changed. The
other per-capture metric changes were the two residual smoke cases below,
`NPUG98755_0001` (10,199 → 6,166 differing pixels, still close), and
ThrillVille `17169 ULES00889_0001` (5,240 → 5,253 differing pixels, failing
neighborhood pixels 3,125 → 3,105, still wrong). All report rows were compared
against the previous full run; the inherited feedback candidate had targeted
results only, and the six smoke comparisons match it on both platforms.

### Final renderer: masked framebuffer feedback

`19f4de372c8c74fb1a53e904bd8c17dfe223eea1` (tree `ea69b34e26d0535a943227c0697d7061b39f7d6a`)
tracks partial colour and stencil writes when deciding whether a later draw can
reuse a framebuffer snapshot. The final RGB regression fixture, with the fix
disabled, read stale pixels at both scales (1,024 and 4,096 mismatches). With
the fix enabled, Vita3K 4691 and physical Vita both passed 298/298 at 480×272
and 960×544. Both platforms ran all 107 probes on the final-fixture VPK,
returning identical CRCs and matching 105 references; only the known
`pixel-14` and `pixel-15` mismatches remained. The physical probe run ended
`DONE rc=-9 cleanup=0`; the suite-only run and three framedumps ran cleanly. The framedumps
were smoke `_0004` and Jak and Daxter (close), and MLB `_0002` (wrong); depth
differed by 8, 3, and 36 pixels, respectively.

The second full 1,166-dump run used the final renderer libraries with the
earlier placement of the synthetic fixture. All verdicts and depth metrics
were unchanged from the feedback revision, with no batch losses or retries.
Only two colour pictures changed: ThrillVille (5,253 → 5,250 differing pixels,
3,105 → 3,168 failing neighborhood pixels, 63 → 62 blocks) and Need for Speed
Most Wanted `22104 ULES00196_0001` (16,859 → 16,856 differing pixels), both
still wrong. The masked-write correction therefore has a demonstrated
synthetic improvement but no additional corpus pass.

| Artifact | SHA-256 |
|---|---|
| Final-fixture VPK | `06732cc7b8cb5882ae0af24a6e52318b7dafbaf2a3311682baff3709fdcfb56b` |
| Final `eboot.bin`, reproduced by clean build | `60b8705720bb1ddea23f3cc8ad1f0dff538b484380db43ca431a985d08893078` |
| Full-corpus and three-dump sample VPK | `4c7a9823704bf700f33384cfb84c69c45857bfe948a522df1d4aed4775d6e0a2` |
| Full-corpus `eboot.bin` | `ce0e2fd3fd86fe081015969252a1648afd44029d728e55a61fb7882c5356a6a8` |
| Shared `libgegxm.a` | `e14d34c096bd283136ce9b87b83c7a347b839f87bc903b44d668bec0a194c45a` |

The front-end and shader table hashes, NativeRes dependency, and toolchain
were unchanged from the [feedback build](#bounded-candidate-validation).
The final ge-bench physical run, under the same conditions, measured 97.59 ms
at 480×272 and 308.08 ms at 960×544 (same 146 common cases).
The two full-corpus Vita3K runs recorded summed guest render times of
3,031 → 3,086 s for the feedback → masked-feedback revision; this is descriptive
only, as sessions and host load were not controlled. The six smoke cases took
61.52 → 61.15 s in those full runs. Neither measure is real-game FPS.

## Front-end work per frame (`d9167b7` against `fe2b59b`)

On a Vita, 2026-12-22, standalone timing at 333 MHz CPU and 111 MHz GPU, in ms per frame. Two runs of each, in the
order `fe2b59b`, `d9167b7`, `d9167b7`, `fe2b59b` (two runs of another build in the middle). CPU submit includes the
front end. Every run drew the expected colour and depth checksums.

| Scene | Revision | Front end | CPU submit | GPU wait | Total |
|---|---|---:|---:|---:|---:|
| `heavy` | `fe2b59b` | 26.07, 25.95 | 41.53, 41.42 | 38.71, 38.62 | 80.37, 80.17 |
| `heavy` | `d9167b7` | 14.76, 14.77 | 29.74, 29.74 | 38.66, 38.70 | 68.53, 68.57 |
| `fps60` | `fe2b59b` | 7.57, 7.56 | 11.54, 11.52 | 28.68, 28.40 | 40.36, 40.05 |
| `fps60` | `d9167b7` | 4.35, 4.36 | 8.21, 8.19 | 28.26, 28.57 | 36.61, 36.89 |

The suite passed on that Vita (308 of 308, twice). 105 of 107 probes match the PSP; `pixel-14` and `pixel-15` do not,
as before. All 107 probe CRCs equal those of `fe2b59b` in Vita3K. Live runs in Adrenaline showed no native frames with
either revision, so they say nothing about games.

In Vita3K 4691 the suite passed (308 of 308) and the 107 probe CRCs are those of `fe2b59b`. Over 1,166 recordings no
colour or depth verdict changed; 1,159 of 1,161 pictures and all 1,137 depth buffers are identical. The other two,
ThrillVille and Need for Speed Most Wanted, also vary between replays of `fe2b59b` itself.

### Instruction counts

These are ARM instructions for one steady frame in `libgefront.a`, built for
`armv7-sony-vita-newlibeabihf` and run under `qemu-arm` 8.2.2 (Cortex-A9) with stub backend callbacks, memory
tracking on and a full-screen clear first. They leave out GXM and the GPU, and are not times: vector instructions
take longer than most others.

| Scene | `fe2b59b` | `d9167b7` | Change |
|---|---:|---:|---:|
| ge-fast `heavy` | 8,322,992 | 3,987,473 | −52.1% |
| ge-fast `fps60` | 2,460,561 | 1,121,947 | −54.4% |
| ge-fast `grid16` | 3,118,599 | 2,075,794 | −33.4% |
| 48 textured strips of 40 16-bit vertices | 12,477,464 | 7,097,648 | −43.1% |

For scale, the recorded Vita front-end times of `fe2b59b` (26.02 ms on heavy, 7.57 ms on fps60) come to 340 and
370 million instructions a second, counted as that replay ran: tracking off and no clear.

Everything handed to the draw callback (vertices, raster state and a sample of texels) was the same as with
`fe2b59b` in 34,000 random lists on the host and 13,000 with the Vita target's code under `qemu-arm`. Half of them
used the backend callbacks, whose arguments and final video memory were compared too. The lists cover all
primitive kinds, vertex formats, indices, skinning, morphing, lighting, fog, texture generation, clipping and
numbers that are not finite. Host tests: 80 passed.

## Previous full validation

Commit `a6085e2` was validated across host tests, official Vita3K 4691 (`8041ef142`, Vulkan,
cold isolated profile, 1× resolution multiplier), and one physical Vita with VitaCompanion 1.12
loaded (firmware, model and clocks not recorded).

- VPK SHA-256: `ee6889382f7dab104223fea7ded73922662a0e4f5eb39864a9662ace44992c12`
- `eboot.bin` SHA-256: `b17299ade9e376a339bbb2a85292e50efcd16c070623e7067028c7a7ab4564bb`
- NativeRes pin: `8140645230b629130330e36bafb4a6d48edeffd0`
- Vita3K 4691 executable SHA-256: `b344fb177d264ff35f4a45ec01c3be87960e623b003e8cb5e13daad527d7be22`
- Framedump collection: `hrydgard/ppsspp-framedumps` commit `e94a1c214cbda54ec8c9cb8d8a35734239760030`

| Platform | Check | Result |
|---|---|---|
| Host | Rust GE unit tests | 70/70 passed |
| Host | Python tooling tests (`tools/`) | 6/6 passed |
| Host | Opcode inventory (`tools/coverage.py`) | 220 implemented, 21 unknown, 10 partial, 4 no-op, 1 untested |
| Vita3K 4691 (`8041ef142`) | Built-in GXM suite | 292/292 passed (146 fixtures at 480×272 and 960×544; unclean exit after pass) |
| Vita3K 4691 (`8041ef142`) | PSP exact-colour probes | 105/107 exact CRC matches (`pixel-14`, `pixel-15` differ) |
| Vita3K 4691 (`8041ef142`) | Full PPSSPP framedumps (1,166) | 294 exact, 764 close (1,058 pass), 75 wrong, 5 refused, 0 crashed, 28 no reference; 0 batch failures (`lost_in_a_batch=0`) |
| Vita3K 4691 (`8041ef142`) | Framedump depth references | 1,002 exact, 9 within one step (1,011 pass), 98 different, 57 not compared |
| Vita3K 4691 (`8041ef142`) | Both colour and depth passing | 950 dumps |
| Physical Vita | Built-in GXM suite | 292/292 passed (`DONE rc=0 cleanup=0`, 386.4 s) |
| Physical Vita | PSP exact-colour probes | 105/107 exact CRC matches (bit-for-bit identical CRCs to Vita3K 4691; only `pixel-14`, `pixel-15` differ) |
| Physical Vita | Targeted 9-dump pack | 9/9 close (0 failing blocks, 0 wrong, 0 refused, 0 crashed); depth 5/9 exact, 4/9 different by 2–4 edge pixels |

Against the consolidated VRAM depth-capture baseline (`276 exact, 711 close, 146 wrong`, depth
`984 exact, 11 within one, 114 different`, `lost_in_a_batch=1`), Vita3K 4691 gained **+71 colour
passes** (73 improved, 0 regressed) and **+16 depth passes** (18 improved, 0 regressed), and batch
failures dropped to zero. The physical-Vita 9-dump pack covered `5915 NPJH50625_0002`,
`7124 ULES00600_0001`, `11573 Call Of Duty Road To Victory`, `9576 NPJH50333_0001` (immediately
after `11573`), `12558 ULJM05489_0001`, `3128 ULUS10521_0001`, `6483 ULUS10656_0001`,
`16131 NPJH50721_0001` and `16131 NPJH50721_0002`: depth was exact on `7124_0001`, `11573`,
`9576_0001`, `12558_0001` and `6483_0001`; the four differences were 2 pixels on `5915` (max 42),
4 pixels on `3128_0001` (max 527), 3 pixels on `16131_0001` (max 2,033) and 3 pixels on
`16131_0002` (max 265).

Of the remaining items:

- **External limitations:** the 5 refusals (`16157 NPJH50589_0002..0004`, `UCES01264_0002`,
  `UCUS98744_0001`) are incomplete recordings missing CLUT or vertex/index bytes, and the 2 probe
  mismatches (`pixel-14`, `pixel-15`) come from `pspautotests` cross-job state leakage (see below).
- **Vita3K-4691-only:** `13910 ULJM05030_0001`, `11443 ULJM05037_0001` and `ULJM05337_0001` lose the
  right half of the screen when sampling the drawn buffer from column 512.
- **Unresolved renderer families:** 6 `20002 UCES01225` smoke captures (which match PPSSPP's software
  renderer while differing from the PSP reference on depth-mirror reads), Brave Story (`16176`,
  `14426`, `14762`), Split/Second (`4472`, `ULES01402_0002`, `15785`), Ridge Racer (`20839`,
  `ULUS10001`, `12240`), Pursuit Force (`11216`), Remember11 (`20639`), MLB (`9308`), Cars
  Race-O-Rama (`ULUS10428_0003..0004`), and remaining smaller groups.

### Prior targeted validation (`c4c7684`)

The self-sampling change retained a snapshot of a drawn buffer for a matching texture that fits
in 8 KiB until `TEXFLUSH` or replacement. The Vita build passed 67 Rust host tests, six Python
tooling tests, and the 288-case GXM suite on both official Vita3K 4691 (`8041ef142`, Vulkan) and a
physical Vita (`eboot.bin` SHA-256
`c3e6bcc03d33c121300f2efa29f42971b786578dfb385224d2c3290ac780bcd3`).

- **Vita3K, six `20002 UCES01225` smoke captures:** against the VRAM depth-loading build,
  mean colour error fell from 2.30–6.82 to 0.12–0.29, and the number of differing pixels fell
  from 41,289–75,110 to 11,666–21,202. All six still exceed the colour threshold; depth was exact.
- **Physical Vita, three targeted captures:** `20002 UCES01225_0001` went from 42,434 to 12,171
  differing pixels and from 343 to 17 failing blocks. It remains `wrong`, with five differing
  depth pixels both before and after. Burnout Dominator and Daxter remained `close` with
  unchanged colour and depth difference counts.
- **Vita3K, 26 other targeted captures:** Jak and Daxter: The Lost Frontier (`NPUG98755_0001`)
  improved from `wrong` to `close`. The other 25 colour classifications and all depth
  classifications were unchanged. Call of Duty (`11573`) exceeded the default 90-second
  replay budget in the first runs and completed in the 180-second rerun (about 109 seconds
  in the guest log, versus 78 seconds in the recorded baseline). The cause of the timing
  difference has not been isolated.

The complete 1,166-dump corpus and the 107 exact-colour probes were not rerun for this change.

## Depth-mirror sprite feedback investigation (candidate on `9d059b0`)

In [PPSSPP issue #20002](https://github.com/hrydgard/ppsspp/issues/20002), the first
smoke downsample in `_0001` (draw 10698) samples RGB565 through `0x04710000` while
drawing to `0x04154000`. The last output row reads past the 272-row depth buffer.
With EDRAM translation `0x400`, those reads map into rows the sprite has already
written in its own colour target. A texture decoded before the sprite starts sees
old bytes there. This is a read-after-write problem; no change to depth swizzling
or the depth comparison is needed to reproduce it. The separate bloom path also
samples its own colour target: to model the PSP's lazy 8-row texture-cache fills,
the candidate copies newly sampled bands without refreshing previously cached rows.
GXM's region clip works on 32×32 tiles, so the copy geometry must cover the
exact rows rather than clipping a full-target quad to an 8-row band.

The table compares the recorded baseline against the candidate on official Vita3K
4691 (`8041ef142`), using the original PSP references and thresholds. PPSSPPHeadless
`de65557` was replayed independently with the software renderer for the comparison.

| Capture | Vita3K differing pixels, before → candidate | Failing blocks, before → candidate | Candidate colour (Vita3K / Vita) | PPSSPP software differing pixels |
|---|---:|---:|---|---:|
| `_0001` | 12,126 → 7,748 | 17 → 0 | close / close | 4,746 |
| `_0002` | 12,221 → 3,479 | 17 → 0 | close / close | 9,627 |
| `_0003` | 11,774 → 4,790 | 46 → 1 | wrong / wrong | 8,045 |
| `_0004` | 15,426 → 3,801 | 29 → 0 | close / close | 13,664 |
| `_0005` | 11,666 → 6,808 | 9 → 0 | close / close | 7,055 |
| `_0006` | 21,202 → 11,297 | 40 → 52 | wrong / wrong | 22,654 |

- **Host:** 72/72 Rust tests and 6/6 Python tests; Vita target builds. Two new
  synthetic fixtures exercise feedback through the fourth mirror and across cache bands.
- **Vita3K 4691:** 296/296 built-in cases at 480×272 and 960×544; 105/107 PSP
  probe CRCs (the same `pixel-14` and `pixel-15` mismatches). Smoke depth remains
  exact in all six captures. In the 13-dump depth group and eight additional
  neighbouring replays, previously passing classifications stayed passing.
  `NPUG98755_0001` improved from 10,199 to 6,166 differing colour pixels and stayed
  `close` with exact depth. Six other mirror cases had unchanged colour and depth
  statistics, as did `11573`.
- **Physical Vita:** 296/296 built-in cases at both scales; 105/107 PSP probe CRCs
  with the same two mismatches. All six smoke dumps returned successfully and had
  the same colour classifications as Vita3K. Their depth comparisons differed by
  2–9 pixels per capture; `_0001` still differed at five pixels. The suite-only run
  ended with `DONE rc=0 cleanup=0`. VitaCompanion 1.12 was loaded; firmware and
  clocks were not measured. Candidate `eboot.bin` SHA-256:
  `f75dbd471f38ad1ec161dbfcc68ecf04cb809a6f585468098787ce4c78968bd3`.

The candidate has not cleared the smoke group. In `_0006`, 1,613 of the 1,622
final pixels exceeding the colour tolerance already have their final RGB at draw
8020, the bloom composite before the mirrored draw at 8027. PPSSPP software and
ge-gxm agree to within 12 per channel at every pixel immediately before bloom
(draw 7983), but diverge during bloom. Using the unchanged comparator, all 40
previously failing 8×8 blocks clear, but 52 different blocks fail (in block rows
12–28 and columns 0–12, zero-based). In those 52 blocks the average signed red
error shifts from −1.37 to +12.03. Removing many small differences therefore
reduces the differing-pixel count and mean error (0.258 → 0.175), while a more
localized, coherent red error triggers more block failures. This is a residual
regression, not a threshold change. Draws 7997–8004 include point-sampled
in-place shifts of the RGB5551 blur target before the bilinear upsample chain.
That localizes an investigation path, but does not yet identify which cache
fills or blend inputs differ from the PSP. In `_0003`, the 13 pixels over tolerance
are present after the smoke composite at draw 10284, but not at the earlier
checkpoints. The collection supplies final PSP captures; the next useful hardware
reference is a native PSP prefix replay of the intermediate bloom targets in `_0006` and the mask in
`_0003`. No PSPLink target was available for that replay. With PSPLink available,
use `pspautotests/utils/ppdmp-playback/run.py --end=N --display=ADDR,STRIDE,FMT`:

| Capture | Draw N | Display override | Checkpoint |
|---|---:|---|---|
| `_0006` | 7983, 8020 | `04088000,512,3` | Main buffer before and after bloom |
| `_0006` | 7996, 8004 | `0416c000,64,1` | 64-wide target before and after self-sampled blur |
| `_0003` | 10274, 10283 | `04154000,256,0` | Mirrored downsample and finished smoke mask |
| `_0003` | 10284 | `04000000,512,3` | Smoke composite |

The full-corpus totals above remain the verified baseline; the targeted runs are
not a full-corpus result. The subsequent bounded variant restricts the intra-sprite
split to through-mode point sampling, caps the band loop at the declared texture
height, and limits the mirrored overlap scan to the scissor. The band cache is a
row-level approximation; filtering across a band seam, horizontal cache-line
ordering, and arbitrary intra-triangle feedback are not established PSP rules.

#### Bounded candidate validation

- Tested source `1a4eb5228dc2de711142a0e7d5775002dbfe2727` (tree
  `5f0ca5b3ef6d3d4418072b08acb141273b253bd8`) rebuilt the tested executable
  byte-for-byte (`3a3c201b95e83e9621261298dc65904b448752be0c838d64afd6ff39d56d7041`).
  Tested VPK SHA-256 `dc9a41391d6f1f169267dda01e0f17e6d1226ea490c6c55744e0b5208f348ea4`.
  NativeRes core `8140645230b629130330e36bafb4a6d48edeffd0`, VitaSDK GCC 10.3.0,
  Rust `1.101.0-nightly (21b707e3f 2026-09-30)`. The clean-build deterministic
  GXM archive hash is `8937ea5da690e50f12c177d27e6c40e945c612e066faa5679c161b6dcf4098d5`;
  `libgefront.a` is `e7d6970172e2144124c0a953b89ec793465f0b7e0d256804c734d6a56d0c7304`;
  the generated shader table is `a826e7965c92fdc199c714482fdfbff4e9dfcff01baf43dc586a0e2e2d9950ae`.
- **Host:** 72/72 Rust tests and 6/6 Python tooling tests. NativeRes's host bridge
  checks and opt-in target plugin build also pass when explicitly selecting this commit.
- **Vita3K 4691:** 296/296 built-ins at both resolutions, 105/107 CRCs for the
  107 PSP probes (same two known mismatches); unclean shutdown after results.
  All six smoke results match the inherited candidate's colour and depth metrics.
- **Physical Vita:** 296/296 built-ins at both resolutions, all six smoke jobs
  returned and colour/depth metrics match the inherited physical results. In
  particular the six depth comparisons still differ by 2–9 pixels. The run
  ended `DONE rc=0 cleanup=0` with VitaCompanion 1.12 loaded.
  The separate 107-probe run matched 105 CRCs (`pixel-14` and `pixel-15`);
  the app reported `DONE rc=-9 cleanup=0` after logging all probes and a passing suite.
- **Timing:** the median of the 146 common physical-Vita synthetic case means
  was 97.80 → 97.42 ms at 480×272 and 308.66 → 308.53 ms at 960×544 in paired
  `ge-bench gxm --on vita --runs 1 --settle 390` runs (ge-bench `921721f`,
  firmware 3.65, 333/111/222/111 MHz CPU/GPU/bus/xbar). Both ended cleanly.
  One run per build is not evidence of a small speedup. The
  comparable six smoke captures recorded 41.35 → 64.02 s of Vita3K guest
  elapsed time (inherited candidate: 62.61 s), from different sessions. This
  indicates a cost to investigate on the feedback path, not a measured game
  FPS change. All figures include submission, synchronization and readback.

### Next compatibility targets

The baseline report groups several superficially different symptoms:

| Cluster | Evidence from the converted draws | Open question |
|---|---|---|
| Brave Story (5 wrong) | All five have exact displayed depth and use the same chain of reinterpreted/restrided 8888 buffers. Four name 512-pixel-stride targets at offsets `0x1ff800` and `0x1ffc00`; the front end truncates targets at the physical VRAM boundary. | Establish which wrapped writes are sampled later. PPSSPP #16176's hardware fix for unused or colour-aliased depth is not by itself evidence that this explains the ge-gxm output. |
| Split/Second (6 wrong, including three under #16131) | Same chain of 4444 → 565 reinterpretations, stride changes and small 8888 reduction targets, all with exact displayed depth. | Check intermediate colour/depth aliasing before attributing the flare to a depth-test error. |
| Ridge Racer / Ridge Racer 2 | Shared 565 small target near the VRAM boundary and 8888 views; also observed depth differences. | Separate target addressing from precision/coverage. |
| Remember11 (2 wrong) | Twelve overlapping bilinear through-mode strips sample the 512×512 RGBA8888 view of their own target (draws 194–205), followed by an untextured-in-format sprite. No translated mirror is involved. | Study ordering within each strip and the bilinear footprint. The PPSSPP #20639 workaround proposal to break batching at each PRIM is insufficient evidence for changing ge-gxm, which already assigns separate PRIM identities. |
| Pursuit Force (2 wrong) | Both have one 8888 target and exact depth. | Isolate the first colour-only divergence; no shared multi-target chain is established. |
| MLB pitching meter (3 wrong) | 5551 offscreen buffers and alternate depth stride/address; two have different displayed depth. | Separate meter compositing from offscreen depth ownership. |
| Cars Race-O-Rama (2 wrong) | Shared 4444 offscreen passes, then the same address interpreted as 565 at stride 512 and 8888 at stride 256. Nearly the whole frame differs; displayed depth is exact. | Isolate the first mismatch in the format/stride changes before generalizing to Split/Second. |

These are investigation groups, not confirmed common root causes or proof of
external limitations. PPSSPP software `de65557` passed the unchanged PSP
comparison on `ULUS10428_0003` (3 differing pixels), `20839 UCES00422_0001` (138)
and `9308 UCUS98758_0002` (45). It was still wrong on the sampled Brave Story,
Split/Second, Pursuit Force and Remember11 cases. Cars `_0003` is a strong next
target: near draw 2365 the game repeatedly samples the second depth mirror at
`0x042cc000` into a 565 target at `0x040883c0`, rebinds that address as 8888
with the same byte pitch, then composites by drawing into 1024-pixel-stride
565 views of the displayed framebuffer. This makes the intermediate mirror
and reinterpretation steps better diagnostic targets than the final depth CRC.
Matching physical-Vita active-target checkpoints at draws 2300, 2364, 2679,
2700 and 2717 differ from PPSSPP software by only 0.023–0.040 RGB levels per
channel on average. The final DISPLAY declares `0x04088000`, 512, raw format
`0xffffff01`. Stock PPSSPP rejects that raw format and falls back to the last
drawn 8888 target at `0x04000000`; the local PSP replay utility instead masks
the high bytes and honors the DISPLAY. PPSSPP's final render-target screenshot
also differs from the collection's PSP reference by only three pixels. This
isolates a display-selection disagreement; it does not justify changing the
renderer or substituting a reference without verified capture provenance.

## Historical full-run results

Every emulator run below used the official Vita3K build 4691 (`8041ef142`),
pinned in `tools/vita3k.py`, with its Vulkan backend on an isolated
profile with a cold shader cache, at a 1x emulator resolution multiplier.

| Check | Result |
|---|---|
| Host GE tests | 63/63, including 23 recorded PSP transfer stride/size observations |
| Built-in GXM suite, official Vita3K Vulkan | 284/284: 142 fixtures at 480×272 and 960×544 |
| Built-in GXM suite, physical Vita | 284/284 on one console |
| PSP exact-colour probes, official Vita3K 4691 | 105/107 CRC matches |
| PSP exact-colour probes, physical Vita | 105/107 CRC matches; `pixel-14` and `pixel-15` differ |
| PPSSPP framedumps, official Vita3K 4691 | 1,166 outcomes: 287 exact, 717 close, 129 wrong, 5 refused, 0 crashed, 28 without colour reference |
| Framedump depth references, official Vita3K 4691 | 984 exact, 11 within one step, 114 different, 57 not compared |
| Opcode inventory | 256 rows: 220 implemented, 10 partial, 4 no-op, 1 untested, 21 unknown |
| PPSSPP framedumps, physical Vita | only the 133 then-wrong dumps: 4 exact, 20 close, 109 wrong |

Baseline package SHA-256: `9da5fc1773b2b0b64fff50b45e925efe1ea09c979cf39a88de81c50960954794`.
A clean export of Git tree `2fdd92120043c0db0bb00f058d21d13fa0048793` rebuilt the same
`eboot.bin` (SHA-256 `2ac62ee85b71804289f43dc35cae1f116e74d74367894ef2ec672cd721dfd888`).
The recorded corpus converter SHA-256 (concatenated `ppplay.py` and `ppdmp.py`) is
`c33b7be08c8882042719638b8e530946ecca1d961b2a4f660c69821023776379`.
The VPK is a zip whose entry timestamps change from build to build. Official Vita3K
executable SHA-256: `b344fb177d264ff35f4a45ec01c3be87960e623b003e8cb5e13daad527d7be22`.
The machine-readable framedump report, pictures, raw logs and device evidence are in ignored
`build/` directories and are not part of the repository.

### Final revision of 19 December 2026

The revision is `60389d3` (Git tree `9c87b515945378197d666f6c8f80ecfdf7dc948d`, VPK SHA-256
`ae6960394210fbc751ebdb4d34e45da78d559f723ae9c6f9639ec6dc3b9600e3`, eboot SHA-256
`749179e041c7f87afbcf7273946667d2aca09fcf0b6b2da8395df4ba59268af0`). It takes infinite and NaN fog
registers by their signs, which turned four wrong dumps exact with none worse. Two dumps were lost in a
batch in the complete run and recovered alone.

### Dumps wrong in Vita3K, run on the console

All 133 dumps that were wrong in Vita3K at `794b69a` were replayed on one physical Vita with that
package, the Ghost in the Shell ones before the fog fix. 24 pass there (4 exact, 20 close) and 109 are
wrong, most by about the same number of pixels as in Vita3K. So an emulator result alone does not show
a renderer fault:

- Princess Maker 5 and Rockman Dash lose the right half of the screen in Vita3K 4691 only. They sample
  the buffer being drawn from its 512th column.
- `NPUG80329_0001 Daxter` is much worse on the console (107,844 pixels off) than in Vita3K (9,862), and
  the two Patlabor dumps are somewhat worse. The cause is not established.
- `14223 NPJH50625_0004` stopped responding once, as the tenth job of a batch. It completed in a later,
  shorter batch, so the stall is not reproduced or explained.

After the fog fix the three `12519 ULUS10020` dumps are 2 exact and 1 close on the console.

### Checks after consolidation

- The point-sampling change (Git tree `ada82e30a70b0747c83fe39a279ef01c3a21639d`, VPK SHA-256
  `2cf8f3a719af0a5eb89df2a2a0096464f6be7bcff21cc953a629ef6210bebdab`) passed 141/141
  built-in fixtures at each scale, on official Vita3K 4691 and on a physical Vita. The
  new case checks that a repeated point sample at −1/32 texel selects texel 0, while
  −1/16 selects the last texel. Vita3K crashed during shutdown after a passing suite;
  the console logged `DONE rc=0 cleanup=0`.
- After switching recorded-frame depth capture to the PSP's VRAM mirror view (Git tree
  `515429be392df62a4b33428b949f57c4756eefe3`), 59 Rust host tests and 5 Python tooling tests
  pass and the Vita target builds. An isolated Vita3K batch of 26 targeted captures stayed at
  10 exact, 7 close, 7 wrong and 2 without colour references. Of its 24 depth comparisons,
  nine moved from different to exact: 19 exact, 5 different and no regressions. The
  historical full-corpus measurements below do not describe the changed depth capture.
- `tools/build.sh` now writes a `.build.json` beside the VPK. It identifies the source
  Git tree for clean builds and records the executable and package hashes. Preserve
  both files when moving a tested package.
- The fixed fractional LOD path samples the two selected levels separately before
  mixing. On the specialized fixed-LOD build (`74c9e6d`, VPK SHA-256
  `a92d906c487aee653ac4dbe2b4dc699aa918b9b0703bb1b925b7361bc8801add`), both Vita3K
  4691 and physical Vita passed all 142 built-in fixtures at each scale. Probes
  remain 105/107 and 100/107 respectively. The 140-dump affected-family run had
  23 exact, 80 close, 34 wrong and 3 without colour references; three prior wrong
  captures became exact. `16131 ULUS10040_0001` was wrong in that batch but close
  in an isolated replay of the same code; batch-dependent pixels remain under investigation.

### PPSSPP framedump collection

The collection is `hrydgard/ppsspp-framedumps` commit
`e94a1c214cbda54ec8c9cb8d8a35734239760030`. All 1,166 dumps have an outcome from
`tools/framedumps.py`; the run used official Vita3K 4691 (`8041ef142`) and the package above.
The before/after colour totals are:

| Run | Exact | Close | Wrong | Refused | Crashed/hung | No reference |
|---|---:|---:|---:|---:|---:|---:|
| Before the handoff's large fix set | 103 | 138 | 673 | 231 | 1 | 20 |
| Handoff after its small fixes | 145 | 210 | 632 | 149 | 8 | 22 |
| Consolidated baseline | 273 | 709 | 148 | 5 | 3 | 28 |
| Synchronized VRAM depth-capture milestone | 276 | 711 | 146 | 5 | 0 | 28 |
| Aligned texture pitch and fixed fractional LOD (`74c9e6d`) | 283 | 717 | 133 | 5 | 0 | 28 |
| Specular clamp, transfer mode mask, AA lines, disjoint slots, per-fragment depth range (`a6085e2`) | 294 | 764 | 75 | 5 | 0 | 28 |

The latest complete corpus run used Git tree `464970b5d6bf62d1b4b4fd2a138c070af557297b`
and VPK SHA-256 `a92d906c487aee653ac4dbe2b4dc699aa918b9b0703bb1b9258d7a837fbf1b`.
It passed 1,000 colour comparisons and 995 depth comparisons; 892 dumps passed both.
Thirteen prior wrong colour outcomes became passes, with no pass-to-fail transition
and no depth outcome changes relative to the preceding full run. Rock Band Unplugged
timed out in a batch once and completed alone; the timeout is recorded separately.

The depth-capture milestone used Git tree `515429be392df62a4b33428b949f57c4756eefe3`
and VPK SHA-256 `695729d8d74a8a8eea0372624caf1173bd6acbdcb265b4fbb8979cfd25a75a0e`.
It compared 1,109 depth images: 984 exact, 11 within one step and 114 different;
57 were not compared. No baseline colour or depth pass regressed. Mana Khemia was
lost once during batch replay and recovered in isolation. All three formerly hung
jobs also completed together, without retry, in a later eight-case verification
batch on `026a2db`, with bounded progress logging and buffered reads. In that run
Call of Duty rendered but failed the colour comparison; its depth was exact.

`exact` is pixel-identical;
`close` passes the collection's `Tools/image_compare.py` thresholds (tolerance 12, 3×3
neighborhoods, 8×8 block mean tolerance 8); `wrong` exceeds them; `refused` is a nonzero GE
return; and `crashed` means no progress for 90 seconds both in the batch and in the isolated retry.
The retry outcome is retained separately from the original batch failure. `no reference` requires
a successful capture and no PSP colour image. All 28 such jobs produced colour captures; eight had
been refused in the original baseline. The collection has 1,135 PSP colour images overall, and three
additional dumps without a colour reference remain refusals.

The five refusals all return `-3`: three `CLUTLOAD` words (`0xc400151e`, `0xc4000e13`,
`0xc400382f`) in `16157 NPJH50589_0002` through `_0004`, and `PRIM` words (`0x040302a0`)
in `UCES01264_0002` and `UCUS98744_0001`. Host replay recorded unmapped palette reads at
`0x00141110` (960 bytes), `0x00171110` (608 bytes) and `0x002f3220` (1,504 bytes).
The original palette registers point outside VRAM and RAM; there is no corresponding palette packet.
Both LittleBigPlanet recordings omit vertices and indices for the failing indexed draw. The converted
draw reaches an unmapped read at `0x0000029c`; this is not evidence that the game used that original
address. No palette or vertex data were synthesized and the refusals are retained in the totals.
PPSSPP's recorder omits the vertex/index packets when its source address is invalid;
its software renderer skips invalid draws and zero-fills invalid CLUT inputs. Those
fallbacks can produce output from an incomplete recording but cannot recover the
missing bytes.
The three baseline hangs were `11573 Call Of Duty Road To Victory Lucky Thirteen Mission Graphics`,
`12858 Mana Khemia 2 Background Disappear During Conversation on Vulkan_3`, and
`ULUS10092_0001 SpongeBob The Yellow Avenger`. Each reached `JOB 0` but did not complete before
the 90-second stall timeout, including its isolated retry in the baseline. All three
completed the display list in a host front end with a mock backend. A subsequent isolated
Vita3K run with write/stall checkpoints completed Mana Khemia in approximately 168 seconds
of guest render time, without a 90-second lapse in progress. This demonstrates that the
original timeout does not establish a deadlock for that case; it is not a passing batch result.
Call of Duty initially stopped inside a GXM submission, before the next write checkpoint.
It completed in the later batch and in an isolated run with GXM fence tracing;
the initial stall could not be reproduced reliably enough to identify a specific fence.
SpongeBob continued making progress through a stream of 45,674 memory-write descriptors,
but did not complete before the diagnostic run's overall deadline. An additional replay-only
change buffers reads of the descriptors and payloads. In the later batch SpongeBob finished
in approximately 69 seconds of guest render time, and Mana Khemia in approximately 98 seconds.
Both were exact in colour and depth.

Grouping the wrong outcomes by collection issue/game family (a useful ranking, not proof of a shared
cause), the largest groups are: issue 16131 "Software renderer issues" (17 dumps), issue 20002
UCES01225 dynamic smoke (6), and issues 12519 (Ghost in the Shell), 14223 (performance captures),
9308 (MLB pitching meter) and 7124 (Yu-Gi-Oh GX), with 3 each. Next are issues 16176 (Brave Story),
14426 (Brave Story), 11216 (Pursuit Force), 9576 (Kurohyou) and several two-dump families. The
ranked per-dump `versus.py` comparison is available to reproduce the PSP/software/renderer
differences. Several 16131 captures have the same error in PPSSPP software and ge-gxm; other members
have software matching the PSP, so they still need separate investigation. These families have not
all been attributed to a demonstrated GE rule; this project is not fully compatible. Of 1,111
available PSP depth references, 1,106 were compared and 170 differ by more than one 16-bit step.
824 dumps in the consolidated baseline pass both colour and depth criteria. The
`12044 ULES01350_0002` capture had regressed from close to wrong. It is now exact on
Vita3K with the texture row pitch fix: a buffer width word with bit 11 set and no
lower pitch bits wraps to zero and selects the minimum 16-byte row, not the full
logical texture width. The companion `_0001` capture also changed from wrong to exact.

To repeat the full run on Windows after building:

```powershell
python tools/framedumps.py run <framedumps> --ppsspp <PPSSPP> --vpk build/vita/gecheck.vpk --batch 100 --workers 6
python tools/framedumps.py report <framedumps> --ppsspp <PPSSPP> --vpk build/vita/gecheck.vpk
```

The run resumes from its journal. The runner limits each job to the app's 40 MiB job region,
keeps a failed batch separate from its one-dump retry, and writes reports and pictures under
ignored `build/framedumps/`. The 40 MiB region was included in the app's `_Static_assert` against
the measured Vita user-memory budget before it was raised from 6 MiB.

For draw-by-draw diagnosis, generate prefixes with `python tools/framecut.py <dump.ppdmp>
build/prefixes 108 109`, then run `python tools/replay_vita3k.py --probes-only --job-list
build/prefixes/jobs.txt`. The cut counts are one-based GE draw commands; shuffling or tessellation can
make those counts differ from the backend's draw count. Use `--display ADDR STRIDE FORMAT` with
`framecut.py` to read an offscreen buffer.

### The Vita3K version

Official build 4691 is the reference: Windows as above, and the Linux AppImage
with llvmpipe, a software Vulkan driver, where the suite also passes 280/280.
Both ran with an empty profile and no firmware.

Earlier results in this repository came from a modified local build, 4229.
Those are superseded and must not be reproduced with it. There, and in
unmodified upstream 4224 (`dbde5491`), eight more probes matched (103/107):
`planes` jobs 12 to 15 and `transform` jobs 1 to 4. Four of the 39 recorded
frames also had other pixels. Upstream changed something between 4224 and 4691;
what, and which is closer to a console, has not been established.

### Physical Vita

| | |
|---|---|
| Date | 2026-12-19 |
| Revision | Consolidated baseline executable, as identified above |
| Package SHA-256 | `9da5fc1773b2b0b64fff50b45e925efe1ea09c979cf39a88de81c50960954794` |
| Command | `vitactl.py run-app --vpk build/vita/gecheck.vpk --log ux0:data/gegpu0001.log --until '^SUITE cases=' --timeout 900 --stop-file ux0:data/gegpu0001.stop --stopped '^DONE ' --out build/vita-hw/final-probes.log` |
| Result | `SUITE cases=280 failed=0`; probes `100/107`; `DONE rc=-9 cleanup=0` after the requested stop |
| Firmware, model and clocks | Not recorded |

This is one console, with VitaCompanion 1.12 loaded. Probe indices 2, 3, 11, 12,
14, 62 and 63 differ from their expected CRCs. The probe file and pixel dump were
removed from `ux0:data`, and a final `vitactl.py status` confirmed the companion and
FTP services online. No framedump was run on the console for this revision. The times
in the log include synchronization and readback, so they say nothing about GPU or game
performance.

The first run on this console, at `641acf8`, failed in `gpu_init`. Vita3K had
accepted all of the following, and a console did not:

| Observed on the console | Cause and change |
|---|---|
| `gpu_init` returned `0x80024302`, no free physical page | newlib's default 128 MiB heap left 112 MiB, less than the app allocates. The heap is now 64 MiB and the build asserts the budget. |
| Ending a scene returned `0x805B0003`, and every later case failed | The scene's notification was not in GXM's notification region. |
| Every case was black | `DF32M_S8` has a mask bit, and the depth surface was loaded from zeroed memory. The format is now `DF32_S8`. |
| 28 logic operation cases kept only the NOR term | The fragment program took bits apart by shifting an `unsigned char` vector. It now does so in float. |
| The app stopped about 12 seconds into the suite on an idle console | It now sends a power tick for every case. That this is the idle display timer is an inference from the fix. |
| Shutdown returned `0x80290006`, `0x805B000C` and `0x80024703` in turn | An immediate frame buffer change, a vertex program that was not released, and a pool that was freed while mapped. |

### Remaining probe differences

| Platform | Probe(s) | Result and status |
|---|---|---|
| Vita3K 4691 and physical Vita | `pixel-14`, `pixel-15` | External `pspautotests` cross-job state leak (not a renderer defect). `ge-gxm` produces `a9c4b200` (`pixel-14`) and `cf7abd04` (`pixel-15`) on both Vita3K 4691 and physical Vita, bit-identical to PPSSPP's software renderer under clean state. In `pspautotests/tests/gpu/exact/jobs.cpp`, `runJobs()` runs jobs 0..15 without resetting `FRAMEBUFPIXFORMAT`, `REGION`, or `SCISSOR` between jobs; job 13 (`exp174 texture cache, job 1`) leaves `GU_PSM_4444` (`0xd2=2`), `REGION=(0..15, 0..15)`, and `SCISSOR=(1..14, 1..14)` across `sceGuStart`, so the reference PSP run that generated `pixel.expected` wrote 16-bit RGBA4444 pixels clipped to `(1..14, 1..14)` into `fbp0` before reading back as 32-bit `GU_PSM_8888`, yielding `68eaaa85` and `2ca7b8d7`. The five `coverage` probes that differed on the console now match. |

Expected CRCs were left unchanged.

### The earlier 39-recording smoke test

This small `.ppdmp` smoke-test set predates the full PSP-referenced collection above and has a
different purpose: it checks that recordings reach the GXM backend. Its refusal notes are retained
as separate evidence and are not the current framedump totals.

#### Four refusals in that smoke test

| Frames | Refusal | Why |
|---|---|---|
| 2 | `rc=-3 fault=c4000002` | The frame reads a palette from guest RAM that the recording does not contain. PPSSPP has the whole 32 MiB mapped; a recording carries only the blocks it captured, and filling the rest with zeroes would invent pixels. |
| 1 | `rc=-3 fault=04040004` | The same, for texture memory in VRAM. |
| 1 | `rc=-49 fault=04040015` | A projective generated texture coordinate whose third component is not positive at a corner. The GE samples the last texel there; the GPU's perspective divide, which this translation folds the division into, cannot express it. |

### Timing

These figures are from the package before the changes above, in the superseded local Vita3K build. The built-in suite's median case took 28.5 ms per iteration at 480×272 and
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
python tools/replay_vita3k.py --cold
python tools/replay_vita3k.py --probes build/jobs --probes-only
python -m pip install cramjam==2.15.0
python tools/coverage.py <reference-root>/PPSSPP docs/coverage.csv
python tools/framedumps.py run <framedumps> --ppsspp <reference-root>/PPSSPP --vpk build/vita/gecheck.vpk --batch 100 --workers 6
python tools/framedumps.py report <framedumps> --ppsspp <reference-root>/PPSSPP --vpk build/vita/gecheck.vpk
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
