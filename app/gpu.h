/* SPDX-License-Identifier: GPL-3.0-or-later */
#include "ge_gxm.h"

int gpu_init(void);
int gpu_shutdown(void);
/* The most guest memory a recorded frame may need (tools/ppplay.py LIMIT). */
#define JOB_MEMORY (40u*1024u*1024u)
/* A recorded frame: `next` does the memory writes that are due and returns
 * the address the list runs to before the following ones, or 0 for its end.
 * The display names the buffer to read back. Filled in on return: how many of
 * its columns and rows a drawn buffer held, which are the ones in `pixels`,
 * and how many buffers lost their pixels because there were too many. */
typedef struct {
    uint32_t (*next)(void *);
    void *user;
    uint32_t address, stride, format;
    unsigned columns, rows, lost;
} GpuJob;
/* `job` is null for a list that draws one frame of its own. */
int gpu_render(Ge *, unsigned scale, GeRead, GeWrite, void *, GpuJob *job, const uint32_t **pixels, uint32_t *stride);
uint32_t *gpu_display_buffer(void);
int gpu_present(void);
