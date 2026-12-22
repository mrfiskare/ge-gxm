/* SPDX-License-Identifier: GPL-3.0-or-later */
#include "ge.h"

/* `vram` is 2 MiB of memory to use. Returns how many of the scenes the GPU's meshes draw otherwise. */
unsigned check_meshes(Ge *, uint8_t *vram, void (*record)(const char *, ...));
