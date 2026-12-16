# Third-party source

The GE front end links `nativeres-core` from [NativeRes](https://github.com/Divi-0/adrenaline-native-res/tree/8140645230b629130330e36bafb4a6d48edeffd0), revision `8140645230b629130330e36bafb4a6d48edeffd0`, GPL-3.0-or-later. The same revision supplies `vita/shaders/nativeres_color_{v,f}.gxp`, `nativeres_texture_v.gxp`, `nativeres_texture_tint_f.gxp`, `nativeres_color_read_f.gxp` and the matching `.cg` sources. `tools/build.sh` fetches that exact source and builds against it. Its GPLv3 license is packaged in the VPK. This project's code is GPL-3.0-or-later.

The app's lifecycle follows the GPL-3.0-or-later `homebrew/gxm-standalone` probe in VitaHomebrewLab. No vitaGL, Sony shader compiler, Adrenaline module, game dump, or pspautotests binary is included in the VPK.
