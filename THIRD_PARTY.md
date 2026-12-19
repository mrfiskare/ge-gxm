# Third-party source

The GE front end links `nativeres-core` from [NativeRes](https://github.com/Divi-0/adrenaline-native-res/tree/8140645230b629130330e36bafb4a6d48edeffd0), revision `8140645230b629130330e36bafb4a6d48edeffd0`, GPL-3.0-or-later. The same revision supplies `vita/shaders/nativeres_color_{v,f}.gxp`, `nativeres_texture_v.gxp`, `nativeres_texture_tint_f.gxp`, `nativeres_color_read_f.gxp` and the matching `.cg` sources. `tools/build.sh` fetches that exact source and builds against it. Its GPLv3 license is packaged in the VPK. This project's code is GPL-3.0-or-later.

The app's lifecycle follows the GPL-3.0-or-later `homebrew/gxm-standalone` probe in VitaHomebrewLab. Additional NativeRes GXP programs embedded by the build are listed in `tools/shaders.py`; their source is in the pinned checkout. `shaders/` contains this project's compiled GXP and corresponding Cg source.

Line interpolation, patch-line indexing, fixed-plane setup and fragment operations use algorithms from PPSSPP's `GPU/Software/` and `GPU/Common/SplineCommon.cpp`, copyright the PPSSPP Project, GPL-2.0-or-later, distributed here under GPL-3.0-or-later.

The recorded-frame depth readback follows the hardware capture convention in [pspautotests `utils/ppdmp-playback`](https://github.com/hrydgard/pspautotests/tree/56b23ce9491ff1a69b8a1639a40c6923e38131dd/utils/ppdmp-playback). The nearest-filter coordinate rule is documented in [PPSSPP's GE raster pipeline](https://www.ppsspp.org/docs/psp-hardware/gpu/raster-pipeline/#texturing).

No vitaGL, Sony shader compiler, Adrenaline module, game dump, or pspautotests binary is included in the VPK. `tools/geprobe.py` and `tools/ppdmp.py` consume local reference data separately. Regenerating the shaders uses the NativeRes compiler utility from the pinned checkout together with a `libshacccg.suprx` that you extract from a PS Vita you own; that module is not redistributable and is not in this repository.
