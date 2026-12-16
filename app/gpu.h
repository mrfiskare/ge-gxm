/* SPDX-License-Identifier: GPL-3.0-or-later */
#include "ge_gxm.h"

int gpu_init(void);
int gpu_shutdown(void);
int gpu_render(Ge *, unsigned scale, GeRead, GeWrite, void *, const uint32_t **pixels, uint32_t *stride);
uint32_t *gpu_display_buffer(void);
int gpu_present(void);
