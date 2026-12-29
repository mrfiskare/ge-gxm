/* SPDX-License-Identifier: GPL-3.0-or-later */
#ifndef GE_GXM_H
#define GE_GXM_H
#include "ge.h"
#include <psp2/gxm.h>

typedef struct GeGxm GeGxm;
/* The renderer opens and ends every scene it draws in, on surfaces of its own:
 * one for each buffer the GE draws into. The caller owns the context, the
 * patcher and the memory below, all of it mapped for the GPU, and keeps them
 * until the renderer is destroyed. No scene of the caller's may be open while
 * the renderer has one, which is from a run to ge_gxm_end. */
typedef struct {
    /* Vertices and textures of the scene being drawn. 16-byte aligned, at
     * least 4096 bytes. */
    void *arena;
    uint32_t arena_bytes;
    /* The surfaces, colour and depth. One of 512 by 272 pixels at twice the
     * resolution takes 2.2 MiB and 2.6 MiB; the more there is, the fewer are
     * written back to guest memory to make room. 4 KiB aligned. */
    void *buffers;
    uint32_t buffer_bytes;
    /* Where pixels are read back to: GE_GXM_READBACK bytes, which the CPU
     * reads. NULL has it read them in `buffers`, whose first GE_GXM_READBACK
     * bytes the GPU puts them in: a console needs no more, but an emulator may
     * only bring them to memory with the copy. */
    void *readback;
    /* Where decoded textures stay from one frame to the next, which spares
     * decoding them again: 64-byte aligned, and more than GE_KEPT_BYTES. NULL
     * decodes a texture each time a draw changes to it. The CPU only writes
     * here. */
    void *textures;
    uint32_t texture_bytes;
    /* The sizes of the context's own fragment and VDM ring buffers, 0 for
     * GXM's defaults. One scene cannot use more than they hold, so a frame
     * with very many draws is split into several. */
    uint32_t fragment_ring, vdm_ring;
    /* Where the vertices and indices of meshes stay that the front end names
     * (GeMesh.serial), so that a model is copied once and not in every frame:
     * 64-byte aligned. NULL keeps none. The CPU only writes here. */
    void *meshes;
    uint32_t mesh_bytes;
} GeGxmMemory;
enum { GE_GXM_READBACK_STRIDE = 1024, GE_GXM_READBACK_ROWS = 544,
    GE_GXM_READBACK = GE_GXM_READBACK_STRIDE*GE_GXM_READBACK_ROWS*4 };

/* The sizes of GeGxmMemory and GeGxmWork, for a caller in another language to
 * compare with its own before it hands over either. */
void ge_gxm_layout(uint32_t out[2]);
/* Uses the first word of GXM's notification region. -48 if the front end was
 * built from another version of ge.h. */
int ge_gxm_create(GeGxm **out, SceGxmContext *, SceGxmShaderPatcher *, const GeGxmMemory *);
/* After ge_gxm_end. */
void ge_gxm_destroy(GeGxm *);
/* Starts a frame: 1 draws at the PSP's resolution, 2 at twice that. The buffers
 * of the last frame are kept as long as the resolution is. */
int ge_gxm_begin(GeGxm *, unsigned scale);
/* Runs a list, or the part of it before `stall`; see ge_run. */
int ge_gxm_run(GeGxm *, Ge *, uint32_t stall, uint32_t budget, GeRead, void *memory_user);
int ge_gxm_run_memory(GeGxm *, Ge *, uint32_t stall, uint32_t budget, GeRead, GeWrite, void *memory_user);
/* Before the CPU reads or writes video memory; see ge_sync. */
int ge_gxm_sync(GeGxm *, Ge *, uint32_t address, uint32_t bytes, int writing, GeRead, GeWrite, void *memory_user);
/* Ends the open scene and waits for what has been drawn. */
int ge_gxm_end(GeGxm *);
/* After ge_gxm_end, the pixels of the buffer the frame drew into first, at the
 * resolution drawn: `width` by `height` of them from its corner, at most
 * GE_GXM_READBACK_STRIDE by GE_GXM_READBACK_ROWS. Valid until the next call. */
int ge_gxm_pixels(GeGxm *, unsigned width, unsigned height, const uint32_t **pixels, uint32_t *pitch);
/* After ge_gxm_end, the depth buffer at this address and stride, for checking
 * it: 16 bits for each PSP pixel in the low half of a word, and how many pixels
 * of it there are. 1 if the renderer holds none. Valid until the next call. */
int ge_gxm_depth(GeGxm *, uint32_t address, uint32_t stride, const uint32_t **values, uint32_t *pitch,
    unsigned *width, unsigned *height);
/* Drops every buffer. Call it with ge_reset, which forgets them too. */
void ge_gxm_forget(GeGxm *);

/* Optional nonblocking presentation and fencing API (does not affect the
 * synchronous ge_gxm_end / ge_gxm_pixels path used by standalone callers). */
/* Trades the GE's exact pixels for speed and for detail at the target's own
 * resolution; pass the same to ge_quick. Draws that need more of the GE than
 * GXM has get a longer program. Not while a scene is open. */
void ge_gxm_set_quick(GeGxm *, int quick);
/* How many ended scenes the GPU may be behind with before the next one waits:
 * 1, unless told otherwise, up to 15. A Vita can take more; Vita3K 4691 draws
 * some recorded frames wrong with more than one. */
void ge_gxm_set_ahead(GeGxm *, unsigned scenes);
/* In the quick mode, has a thread of its own make the draws, beside the lists'
 * walk: on these cores (0 for any) and with this priority, 0 for no thread, as
 * at first. `queue_bytes`, a power of two, is the room for draws that wait: at
 * least 128 KiB, which quick mode takes anyway. The context is that thread's
 * until ge_gxm_end or ge_gxm_end_async returns. Not while a scene is open. */
int ge_gxm_set_thread(GeGxm *, int cores, int priority, uint32_t queue_bytes);
/* Has that thread look through what the last frame read whenever it has no
 * draws to make (ge_ahead_begin): once per frame, after ge_gxm_begin and
 * ge_memory and before the first list. Until ge_gxm_end, ge_gxm_end_async or
 * ge_gxm_forget it calls `read` beside the walk's own callbacks, so the two
 * can't share a buffer. Does nothing without the thread. */
void ge_gxm_ahead(GeGxm *, Ge *, GeRead read, void *user);
/* In the quick mode draws may be made later than the run that has them, so
 * what goes wrong with one may only be told by a later call, at the latest by
 * the one that ends the frame. */
/* What GXM last said to a quick program it could not make, or 0. Its draws take
 * the longer program instead, which costs several times the GPU's time. All of
 * the renderer's programs need more than 64 KiB of the shader patcher's
 * fragment memory: give it 256. */
int ge_gxm_quick_error(const GeGxm *);
/* Directs GPU completion notifications to a caller-owned word in GXM's
 * notification region (must be initialized to 0 before first use). */
void ge_gxm_set_notification(GeGxm *, volatile uint32_t *slot);
/* What the lists since ge_gxm_begin cost. */
typedef struct {
    uint32_t draws;
    /* Draws that bring pixels in from guest memory, among them. */
    uint32_t loads;
    uint32_t scenes;
    /* Copies of a buffer for draws that sample the buffer they draw into. */
    uint32_t copies;
    /* Copies for the CPU, and how often and how long it waited for the GPU. */
    uint32_t readbacks, waits, wait_us;
    uint32_t vertex_bytes, texture_bytes;
    /* Draws sent to the GPU: several of `draws` may share one. */
    uint32_t submits;
    /* Textures decoded to be kept; texture_bytes counts theirs too. */
    uint32_t textures;
    /* Pixels in `readbacks`, and buffers given up because there was no room. */
    uint32_t readback_pixels, evictions;
    /* Those of the readbacks that were of depth. */
    uint32_t depth_readbacks;
    /* Time in the backend's draws, waits and copies for them included: the
     * rest of a list's is the front end's. */
    uint32_t draw_us;
    /* Those of `draws` whose vertices the GPU moves (GeRaster.mesh). */
    uint32_t meshes;
    /* With ge_gxm_set_thread the time in draw_us, and of wait_us what draws
     * waited, passes beside the lists' walk. This is what the walk waited for
     * that thread, which is all it still costs it. */
    uint32_t behind_us;
    /* Those of `meshes` that lay in the GPU's memory already, and the bytes of
     * vertices and indices put there to stay; vertex_bytes is without them. */
    uint32_t meshes_held, mesh_bytes;
    /* Of wait_us: because the GPU was further behind than ge_gxm_set_ahead
     * allows, because GXM's rings were full, and because the arena was. The
     * rest was for a buffer's pixels or memory, or a texture's place. */
    uint32_t ahead_us, rings_us, arena_us;
    /* Those of `scenes` that had a depth buffer, and of these the ones that
     * began with what it held. The others drew over all of that at once. */
    uint32_t deep_scenes, depth_loads;
    /* Of wait_us: what the walk itself waited, not the thread of
     * ge_gxm_set_thread beside it. And the time sceGxmBeginScene took, on
     * either: it waits by itself where a render target has too many scenes. */
    uint32_t walk_wait_us, begin_us;
    /* Those of `scenes` that kept the depth they left, and those begun because
     * a draw needed depth that the scene before had not: the backend counts on
     * a scene to use it as the same one of the last frame did. */
    uint32_t depth_stores, depth_late;
    /* Ranges of memory the thread had looked through before the walk asked for
     * them (ge_gxm_ahead), and those the walk had to. */
    uint32_t ahead_found, ahead_missed;
} GeGxmWork;
/* (Complete once the frame has ended.) */
void ge_gxm_work(const GeGxm *, GeGxmWork *);
/* A clock in microseconds for wait_us and draw_us, which stay 0 without one. */
void ge_gxm_set_clock(GeGxm *, uint32_t (*now)(void));
/* One scene as the GPU drew it: what is in it, and when, after it was handed
 * over, the call came back, its vertices were done and its pixels were. */
typedef struct {
    uint32_t width, height, address, format, draws, submits, meshes, vertex_bytes;
    uint32_t end_us, vertex_us, pixel_us;
    /* Its depth buffer, GE_NO_DEPTH for none, whether it began with what that
     * held, and how many draws tested depth and wrote it. */
    uint32_t depth, depth_loaded, depth_tests, depth_writes;
} GeGxmScene;
/* Calls this for every scene, NULL for none. For looking into a frame only: it
 * needs the clock, and the processor waits for each scene by itself, which
 * makes the frame slower. */
void ge_gxm_set_scenes(GeGxm *, void (*ended)(const GeGxmScene *));
/* Ends the open scene with a fragment notification without waiting on the CPU.
 * Sets *fence_out to the submitted fence sequence when non-NULL. */
int ge_gxm_end_async(GeGxm *, uint32_t *fence_out);
/* Returns the newest fence value written by the GPU so far. */
uint32_t ge_gxm_fence_done(const GeGxm *);
/* Waits until the GPU has completed `fence` (wrap-safe) and reclaims finished
 * arena segments. */
int ge_gxm_wait_fence(GeGxm *, uint32_t fence);
/* After the frame's lists and before ge_gxm_end_async: has the buffer at this
 * address hold what the PSP's screen would show (ge_show). */
int ge_gxm_show(GeGxm *, Ge *, uint32_t address, uint32_t stride, uint32_t format, GeRead, GeWrite, void *memory_user);
/* Returns the GPU-mapped linear A8B8G8R8 surface backing `display_address`
 * (or the first drawn buffer if 0 or unmatched) for direct presentation without
 * readback or staging copy. Valid while the slot is kept alive by the caller. */
int ge_gxm_present_surface(GeGxm *, uint32_t display_address,
    const void **data, uint32_t *width, uint32_t *height, uint32_t *stride);
#endif
