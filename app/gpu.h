/* SPDX-License-Identifier: GPL-3.0-or-later */
#include "ge_gxm.h"

int gpu_init(void);
/* What ge_quick takes, for the lists from here on; -1 for what the app was
 * built with. */
void gpu_quick(int how);
/* How many draws of the last frame were meshes. */
unsigned gpu_meshes(void);
/* Room for meshes that stay, 0 for none, and how many of the last frame's lay
 * there already. */
#ifndef SUITE_MESHES
#define SUITE_MESHES 0
#endif
unsigned gpu_meshes_held(void);
int gpu_shutdown(void);
/* The most guest memory a recorded frame may need (tools/ppplay.py LIMIT). */
#define JOB_MEMORY (40u*1024u*1024u)
#define JOB_READ_PAGE (64u*1024u)
/* A recorded frame: `next` does the memory writes that are due and returns
 * the address the list runs to before the following ones, or 0 for its end. */
typedef struct {
    uint32_t (*next)(void *);
    void *user;
    void (*progress)(const char *phase, uint32_t stall, int rc);
} GpuJob;
/* `job` is null for a list that draws one frame of its own, whose pixels are
 * returned. What a recorded frame drew is left to gpu_sync. */
int gpu_render(Ge *, unsigned scale, GeRead, GeWrite, void *, GpuJob *job, const uint32_t **pixels, uint32_t *stride);
/* Whether the picture is one the display shows, with the rows that only memory
 * has (ge_gxm_show), or what the buffer itself has. */
extern int gpu_shows;
/* Before the CPU reads or writes video memory. */
int gpu_sync(Ge *, uint32_t address, uint32_t bytes, int writing, GeRead, GeWrite, void *);
/* Forgets every buffer and all state. */
/* See ge_gxm_depth. */
int gpu_depth(uint32_t address, uint32_t stride, const uint32_t **values, uint32_t *pitch, unsigned *width, unsigned *height);
void gpu_reset(Ge *);
uint32_t *gpu_display_buffer(void);
int gpu_present(void);
