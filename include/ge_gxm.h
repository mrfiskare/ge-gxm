/* SPDX-License-Identifier: GPL-3.0-or-later */
#ifndef GE_GXM_H
#define GE_GXM_H
#include "ge.h"
#include <psp2/gxm.h>

typedef struct GeGxm GeGxm;
/* Caller owns the current scene, context, patcher and GPU-mapped arena. Keep
 * them alive until destruction. Target must be 480x272 or 960x544, ABGR8888.
 * Arena must be 16-byte aligned, >=4096 bytes and dedicated to this renderer. */
int ge_gxm_create(GeGxm **out, SceGxmContext *, SceGxmShaderPatcher *, void *arena, uint32_t bytes);
/* After the last scene ends and its GPU work completes. */
void ge_gxm_destroy(GeGxm *);
/* Where the backend gets the pixels already drawn, for a draw that samples
 * the buffer it draws into. Without one, such a draw is refused. */
int ge_gxm_snapshot_source(GeGxm *, GeFrameSnapshot, void *);
/* Call after sceGxmFinish to recycle the upload arena. */
void ge_gxm_recycle(GeGxm *);
/* Within an active scene; call once per scene before ge_gxm_run. */
int ge_gxm_begin(GeGxm *, unsigned scale);
int ge_gxm_run(GeGxm *, Ge *, uint32_t stall, uint32_t budget, GeRead, void *memory_user);
int ge_gxm_run_memory(GeGxm *, Ge *, uint32_t stall, uint32_t budget, GeRead, GeWrite, void *memory_user);
#endif
