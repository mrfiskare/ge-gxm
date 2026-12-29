/* SPDX-License-Identifier: GPL-3.0-or-later */
#include "room.h"
#include "surfaces.h"
#include "shader_bytes.h"
#include <math.h>
#include <psp2/kernel/threadmgr.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

enum { BATCH_MAX_TRIS = 256, INDEX_COUNT = BATCH_MAX_TRIS * 3, INDEX_BYTES = INDEX_COUNT * sizeof(uint16_t), LIMIT_BYTES = 16,
    /* The GE's reciprocals, a texture of 256 by 128, on pages of their own so
     * that an emulator does not look at them again with every draw. */
    TABLE = 4096, TABLE_BYTES = 32768 * sizeof(uint32_t),
    /* The parts of a pixel program's uniforms ge.rs fills. */
    PIXEL = 34,
    /* pixel_f.cg as the quick mode has it, without a texture and with one. */
    ANY = 20,
    /* The quick programs, one for each way to blend that a draw has asked for. */
    QUICK = ANY + 2, QUICK_COUNT = 64, QUICK_UNIFORMS = 13,
    QUICK_IDS = 24, QUICK_PROGRAMS = 10, QUICK_SHORT = 6,
    /* Which vector of a mesh's uniforms has in w whether there is a second colour. */
    MESH_SEPARATE = 27,
    /* The uniforms of recast_f.cg. */
    RECAST = 9,
    /* The programs that move a mesh's vertices themselves (mesh.cg): by lights,
     * bones and texture coordinates, and a vertex program for each of the
     * GE's formats they are used with. `vs` in the state is this and more. */
    MESH_PROGRAMS = 27, MESH_FORMATS = 128, MESH = 4,
    /* The draws that wait (Queued), and how many the thread is told of at once. */
    QUEUE_BYTES = 128*1024, TELL_BYTES = 8*1024,
    MAX_ARENA_SEGMENTS = 16,
    /* Scenes of a frame whose use of depth is remembered. */
    PASSES = 48,
    /* What a scene does with depth, or 0. */
    TESTED = 1, WRITTEN = 2 };
#ifndef ENABLE_LIN_BATCH
#define ENABLE_LIN_BATCH 0
#endif
static inline int fence_done(uint32_t done, uint32_t target) {
    return (int32_t)(done - target) >= 0;
}
static const struct { const char *name; float value[4]; } blend_state[] = {
    {"uDither0", {0}}, {"uDither1", {0}}, {"uDither2", {0}}, {"uDither3", {0}},
    {"uSource", {0}}, {"uDestination", {0}}, {"uBlend", {0}}, {"uMinMax", {0}},
    {"uPath", {0}}, {"uStep", {1,1,1,1}}, {"uWiden", {1,1,1,1}}, {"uWidenLow", {0}},
    {"uWrite", {1,1,1,0}}, {"uStencilTest", {-1,256,1,0}}, {"uStencilWrite", {0}},
};
static const unsigned fast_pixel_index[11] = {0, 1, 19, 20, 21, 22, 23, 27, 28, 25, 26};
/* A texture kept from one frame to the next. */
typedef GeHeld Texture;
enum { PALETTE_BYTES = 256*4, FRAGMENTS = QUICK + QUICK_COUNT };
/* Where a program keeps `vectors` float4s in the buffer reserved for its
 * uniforms, in floats. sceGxmSetUniformDataF converts and copies one
 * component at a time; these are plain floats, so the draws that fill dozens
 * of them store them there themselves. -1 if that is not how they are kept. */
static int float4_slot(const SceGxmProgram *program, const char *name, unsigned vectors) {
    const SceGxmProgramParameter *p = sceGxmProgramFindParameterByName(program, name);
    if (!p || sceGxmProgramParameterGetCategory(p) != SCE_GXM_PARAMETER_CATEGORY_UNIFORM
        || sceGxmProgramParameterGetType(p) != SCE_GXM_PARAMETER_TYPE_F32
        || sceGxmProgramParameterGetComponentCount(p) != 4 || sceGxmProgramParameterGetArraySize(p) != vectors
        || sceGxmProgramParameterGetContainerIndex(p) != SCE_GXM_MAX_UNIFORM_BUFFERS) return -1;
    unsigned slot = sceGxmProgramParameterGetResourceIndex(p);
    unsigned size = sceGxmProgramGetDefaultUniformBufferSize(program) / 4;
    return slot % 4 || slot + 4*vectors > size ? -1 : (int)slot;
}
/* A digest of a texture's texels, if anyone asked for it. */
typedef struct { uint32_t sum[4], known; } Sum;
/* Draws that wait to be made: `bytes` each, with what the front end only lends
 * them behind. A console's processor has room for the way of a draw through
 * either half of the renderer, but not through both: one after the other,
 * every draw would bring all of it in again. */
typedef struct { uint32_t bytes, count, index_count; Texture *held; GeHeld *held_mesh; GeRaster raster; GeMesh mesh; } Queued;
#define NO_DRAW 0xffffffffu
static int drain(GeGxm *g);
static void draw_thread_ends(GeGxm *g);
static void ahead_ends(GeGxm *g);
struct GeGxm {
    SceGxmContext *ctx;
    /* Draws not made yet (Queued): how many bytes have been put there, how many
     * of them the thread that makes them knows of, and how many it is done
     * with, all counted on past the end. */
    struct {
        uint8_t *memory;
        uint32_t size, put, told, made;
        /* What went wrong with the first draw that failed. */
        int error;
        /* The texture of the draw being made, which had its place before. */
        Texture *held;
        GeHeld *held_mesh;
        /* The thread, 0 without; what each side sleeps on, and whether it does;
         * and what the front end waits for. */
        int thread, more, done;
        uint32_t asleep, waiting, wanted, quit;
        /* The thread makes the draws under way, not the walk. */
        int beside;
        /* What it does when there are none (ge_gxm_ahead), or NULL. */
        GeAhead *ahead;
    } queue;
    SceGxmShaderPatcher *patch;
    SceGxmShaderPatcherId ids[QUICK_IDS+QUICK_PROGRAMS];
    SceGxmVertexProgram *vs[4];
    SceGxmFragmentProgram *fs[FRAGMENTS];
    struct {
        SceGxmShaderPatcherId ids[MESH_PROGRAMS];
        const SceGxmProgramParameter *wvp[MESH_PROGRAMS];
        uint32_t keys[MESH_FORMATS];
        SceGxmVertexProgram *vs[MESH_FORMATS];
        unsigned count, last;
    } mesh;
    /* The program that brings a buffer's pixels into another of a format or a
     * stride of its own, made when first asked for. */
    struct { SceGxmShaderPatcherId id; SceGxmFragmentProgram *fs; uint32_t uniforms; int16_t slots[RECAST]; } recast;
    int quick;
    /* ge_gxm_set_scenes. */
    void (*scenes)(const GeGxmScene *);
    GeGxmWork scene_from;
    /* The GPU did not finish a scene in 20 seconds: nothing more is drawn. */
    int stopped;
    /* The buffer the open scene draws into. */
    Color *drawn;
    uint32_t quick_keys[QUICK_COUNT];
    unsigned quick_count;
    int quick_error;
    int16_t quick_slots[QUICK_PROGRAMS][QUICK_UNIFORMS];
    uint32_t quick_uniforms[QUICK_PROGRAMS];
    /* Where each uniform lies in its program's buffer, in floats, or -1. The
     * first index: general and fixed LOD programs, with and without depth, then
     * the quick mode's. */
    int16_t pixel_slots[6][PIXEL], fast_slots[2][11], fast_lin_slot;
    const SceGxmProgramParameter *fast_batched_params[2][3];
    const SceGxmProgramParameter *fast_lin_batched_params[2];
    const SceGxmProgramParameter *planes[5];
    unsigned scale;
    const SceGxmProgramParameter *wvp[4], *tint, *fog_scale[2], *tex_size[2], *fix[2], *alpha;
    const SceGxmProgramParameter *blend_params[2][sizeof(blend_state)/sizeof(blend_state[0])];
    uint8_t *arena;
    uint32_t bytes, used, registered;
    /* The GE's reciprocals, and where the arena is free after them. */
    SceGxmTexture reciprocals;
    uint32_t table_end;
    uint32_t texture_offset, texture_bytes;
    /* What tells whether another texture is the one there. */
    Sum texture_sum;
    /* Which decoded texture the arena copy above holds. */
    const uint8_t *last_texture;
    uint32_t last_serial;
    float last_size_w, last_size_h, inv_size_w, inv_size_h;
    /* The kept textures. */
    struct { uint8_t *memory; uint32_t bytes; GeRoom *room; } kept;
    /* The meshes that stay, and what was asked of them since ge_gxm_begin by
     * the thread that walks the lists, which `work` is not for. */
    struct { uint8_t *memory; uint32_t bytes, again, put; GeRoom *room; } meshes;
    Surfaces surfaces;
    /* What pixels leave through: they are drawn into this surface, which
     * nothing samples, and then copied to memory the CPU reads. Copying a
     * surface that is sampled later stops Vita3K 4691. */
    SceGxmColorSurface copy;
    uint32_t *readback;
    volatile uint32_t *completion;
    uint32_t sequence;
    /* Bounded arena segment ring for nonblocking pipelined frames. */
    struct { uint32_t seq, end, uniforms, draws; } segments[MAX_ARENA_SEGMENTS];
    unsigned seg_count;
    /* How many of them may still be drawing when a scene ends. */
    unsigned ahead;
    uint32_t seg_tail;
    uint32_t scene_start;
    /* What the open scene has taken of the context's rings, uniform bytes and
     * draws, what the scenes still drawing have, and what all may take. */
    struct { uint32_t uniforms, draws, before_uniforms, before_draws, most_uniforms, most_draws, largest; uint32_t of[FRAGMENTS]; } ring;
    int async_dirty;
    /* What the lists cost since ge_gxm_begin, and the clock for it. */
    GeGxmWork work;
    uint32_t (*clock)(void);
    /* Whether a scene is open, the buffer it draws into, and the one the
     * frame drew into first. */
    int open;
    /* The open scene has no depth buffer. */
    int bare;
    /* The open scene's depth buffer, or NULL. */
    Depth *deep;
    /* What the draw at hand is sure to write depth to, in every pixel. */
    float buried[4];
    /* What the draw under way needs of depth, what the open scene has, and
     * whether that is less. */
    unsigned need, has, late;
    /* The scenes of the last frame, which one frame after the other has much
     * the same: each buffer's first, second and so on. What a scene did with
     * depth then is what this one gets. */
    struct Pass { GeSurface of; uint32_t nth; uint8_t seen, last, now; } passes[PASSES], *pass;
    /* Draws of the open scene that tested depth, and that wrote it. */
    uint32_t depth_tests, depth_writes;
    int depth_loaded;
    /* The part of the buffer the open scene has drawn over, for draws that
     * sample another part of it, the part such draws have sampled, and the one
     * the draw under way covers. */
    float over[4], taken[4], covers[4];
    GeSurface target, first;
    /* The last copy of a buffer made for draws that sample the buffer they
     * draw into: of which, and the parts of the buffer drawn over since, by
     * the primitive under way and by those before it. */
    struct { int valid, full; GeSurface of; uint32_t primitive, cached_flush, row, column, width, height; uint64_t cached_bands; float drawn[4], now[4]; } aside;
    /* What the context already holds, so a draw sets only what it changes.
     * `held` is 0 before the first draw of a scene: a scene starts with
     * nothing known, and a reserved uniform buffer has to be filled, so the
     * pixel uniforms are only skipped while the draws keep asking for the
     * same ones. */
    struct {
        unsigned held, pixels, vertex_buffer, wvp_set, lines, batch_uniforms, batch_uniform_frag;
        /* The texture the context has bound, which a draw asking for the
         * same arena texels, size and wrapping keeps. A buffer read back as
         * a texture is never kept: it is bound to live pixels. */
        const void *texels;
        unsigned texture_width, texture_height, texture_wrap;
        uint32_t scissor[4];
        unsigned depth_func, depth_write, vs, fragment, cull;
        float pixel[PIXEL][4];
        float quick[QUICK_UNIFORMS][4];
        unsigned sampling;
        float batch_size[4], batch_mode[4], batch_lod[4];
    } state;
    /* Cross-PRIM batch buffer for compatible fast opaque triangles carrying
     * exact per-triangle plane coefficients in BUFFER[2]. */
    struct {
        uint32_t count;
        unsigned fragment;
        unsigned plane_vecs;
        unsigned depth_func, depth_write;
        uint32_t scissor[4];
        const void *texels, *palette;
        unsigned texture_width, texture_height, texture_wrap;
        float size_info[4], tex_mode[4], uv_lod[4];
        GeVertex verts[BATCH_MAX_TRIS * 3];
        float planes[BATCH_MAX_TRIS * 8][4];
    } batch;
};

static int flush_batch(GeGxm *g);

static int same_buffer(const GeSurface *a, const GeSurface *b) {
    return a->address == b->address && a->stride == b->stride && a->format == b->format;
}
/* The next scene that draws into this buffer. NULL if there are too many. */
static struct Pass *next_pass(GeGxm *g, const GeSurface *target) {
    struct Pass *free_one = NULL;
    uint32_t nth = 0;
    for (unsigned i = 0; i < PASSES; ++i) nth += g->passes[i].seen && same_buffer(&g->passes[i].of, target);
    for (unsigned i = 0; i < PASSES; ++i) {
        struct Pass *p = &g->passes[i];
        if (!p->of.stride) { if (!free_one) free_one = p; continue; }
        if (p->nth == nth && same_buffer(&p->of, target)) { p->seen = 1; return p; }
    }
    if (free_one) *free_one = (struct Pass){.of = *target, .nth = nth, .seen = 1,
#ifndef GE_TEST_DEPTH
        .last = WRITTEN,
#endif
    };
    return free_one;
}
static void passes_end(GeGxm *g) {
    for (unsigned i = 0; i < PASSES; ++i) {
        struct Pass *p = &g->passes[i];
        if (!p->seen) memset(p, 0, sizeof *p);
#ifdef GE_TEST_DEPTH
        /* For tests: every scene finds out late. */
        p->now = 0;
#endif
        p->last = p->now;
        p->seen = p->now = 0;
    }
    g->pass = NULL;
}

/* Room for all the uniforms of a fragment program, `fs[fragment]`. */
static int uniforms(GeGxm *g, unsigned fragment, void **out) {
    g->ring.uniforms += g->ring.of[fragment];
    return sceGxmReserveFragmentDefaultUniformBuffer(g->ctx, out);
}

static void recycle(GeGxm *g) {
    g->used = g->table_end;
    g->seg_tail = g->table_end;
    g->scene_start = g->table_end;
    g->seg_count = 0;
    g->ring.before_uniforms = g->ring.before_draws = 0;
    g->async_dirty = 0;
    g->texture_bytes = 0;
    g->last_texture = NULL;
}

static void arena_release(GeGxm *g, uint32_t done) {
    unsigned released = 0;
    while (released < g->seg_count && fence_done(done, g->segments[released].seq)) {
        g->seg_tail = g->segments[released].end;
        g->ring.before_uniforms -= g->segments[released].uniforms;
        g->ring.before_draws -= g->segments[released].draws;
        ++released;
    }
    if (released > 0) {
        if (released < g->seg_count)
            memmove(g->segments, g->segments + released, (g->seg_count - released) * sizeof(g->segments[0]));
        g->seg_count -= released;
        if (g->seg_count == 0) {
            g->async_dirty = 0;
            if ((!g->open && g->seg_tail == g->used) || (g->open && g->scene_start == g->used)) {
                g->used = g->table_end;
                g->seg_tail = g->table_end;
                g->scene_start = g->table_end;
                g->texture_bytes = 0;
                g->last_texture = NULL;
            }
        }
    }
}

/* Waits for the scene of this number. sceGxmNotificationWait waits for the
 * very number, for ever: where more than one scene is under way, the GPU may
 * have gone past it by then, and one that has stopped never gets there. */
static int wait_done(GeGxm *g, uint32_t fence) {
    enum { STEP_US = 100, STEPS = 20000000/STEP_US };
    if (g->stopped) return -60;
    for (unsigned i = 0; !fence_done(*g->completion, fence); ++i) {
        if (i == STEPS) { g->stopped = 1; return -60; }
        sceKernelDelayThread(STEP_US);
    }
    return 0;
}

static int arena_wait_fence(GeGxm *g, uint32_t fence) {
    if (!g->completion) return -1;
    uint32_t done = *g->completion;
    if (fence_done(done, fence)) {
        arena_release(g, done);
        return 0;
    }
    int rc = wait_done(g, fence);
    if (rc) return rc;
    arena_release(g, *g->completion);
    return rc;
}

static void note_wait(GeGxm *g, uint32_t from, uint32_t *why) {
    ++g->work.waits;
    if (!g->clock) return;
    uint32_t took = g->clock() - from;
    g->work.wait_us += took;
    if (why) *why += took;
    if (!g->queue.beside) g->work.walk_wait_us += took;
}

/* Waits until at most this many of the ended scenes are still drawing. The time
 * goes to `why` as well. */
static int wait_earlier(GeGxm *g, unsigned drawing, uint32_t *why) {
    if (g->seg_count <= drawing) return 0;
    uint32_t seq = g->segments[g->seg_count-1-drawing].seq;
    if (fence_done(*g->completion, seq)) return arena_wait_fence(g, seq);
    uint32_t from = g->clock ? g->clock() : 0;
    int rc = arena_wait_fence(g, seq);
    note_wait(g, from, why);
    return rc;
}

/* Pure check: returns 1 if `size` bytes aligned to `align` fit in the arena
 * right now without waiting on any fence or splitting the open scene. */
static int arena_can_fit(const GeGxm *g, uint32_t size, uint32_t align) {
    if (size == 0) size = 1;
    int empty = (g->seg_count == 0) && (!g->open || g->used == g->scene_start);
    if (empty) {
        uint32_t at = (g->table_end + align - 1u) & ~(align - 1u);
        return at <= g->bytes && size <= g->bytes - at;
    }
    uint32_t tail = (g->seg_count > 0) ? g->seg_tail : g->scene_start;
    uint32_t at = (g->used + align - 1u) & ~(align - 1u);
    if (g->used >= tail) {
        if (at <= g->bytes && size <= g->bytes - at) return 1;
        uint32_t wrap_at = (g->table_end + align - 1u) & ~(align - 1u);
        return wrap_at < tail && size < tail - wrap_at;
    }
    return at < tail && size < tail - at;
}

/* Reserves `size` bytes aligned to `align` (power of 2) from the arena ring.
 * Reclaims finished segments and waits on the oldest unfinished segment only
 * if needed; returns 0 with `*offset_out`, 1 if the current open scene alone
 * fills the arena (caller should split the scene), or negative on error. */
static inline int arena_alloc(GeGxm *g, uint32_t size, uint32_t align, uint32_t *offset_out) {
    if (size == 0) size = 1;
    if (!g->seg_count && g->open && g->used >= g->scene_start) {
        uint32_t at = (g->used + align - 1u) & ~(align - 1u);
        if (at <= g->bytes && size <= g->bytes - at) {
            g->used = at + size;
            *offset_out = at;
            return 0;
        }
    }
    if (g->completion) arena_release(g, *g->completion);
    for (;;) {
        int empty = (g->seg_count == 0) && (!g->open || g->used == g->scene_start);
        if (empty) {
            g->used = g->seg_tail = g->scene_start = g->table_end;
            g->texture_bytes = 0;
            g->last_texture = NULL;
            uint32_t at = (g->used + align - 1u) & ~(align - 1u);
            if (at <= g->bytes && size <= g->bytes - at) {
                g->used = at + size;
                *offset_out = at;
                return 0;
            }
            return 1;
        }
        uint32_t tail = (g->seg_count > 0) ? g->seg_tail : g->scene_start;
        uint32_t at = (g->used + align - 1u) & ~(align - 1u);
        if (g->used >= tail) {
            if (at <= g->bytes && size <= g->bytes - at) {
                g->used = at + size;
                *offset_out = at;
                return 0;
            }
            uint32_t wrap_at = (g->table_end + align - 1u) & ~(align - 1u);
            if (wrap_at < tail && size < tail - wrap_at) {
                g->used = wrap_at + size;
                *offset_out = wrap_at;
                return 0;
            }
        } else {
            if (at < tail && size < tail - at) {
                g->used = at + size;
                *offset_out = at;
                return 0;
            }
        }
        if (g->seg_count == 0) return 1;
        int rc = wait_earlier(g, g->seg_count - 1, &g->work.arena_us);
        if (rc) return rc;
    }
}

/* The mip levels of a texture as GXM has them: one after the other, each half
 * the size of the one before, in rows of at least eight texels. The GE's lie in
 * one texture as wide as the largest (ge.rs mip_levels). Returns how many, or 0
 * where GXM has no such texture; `to` may be NULL to ask only for `texels`. */
static unsigned mip_chain(const GeRaster *r, uint32_t texel, uint8_t *to, uint32_t *texels) {
    unsigned levels = r->texture_levels > 1 ? r->texture_levels : r->pixel[23][2] < -1 ? (unsigned)-r->pixel[23][2] : 0;
    unsigned size = (unsigned)r->pixel[29][0] & 255, width = 1u << (size & 15), height = 1u << (size >> 4);
    *texels = 0;
    if (levels < 2 || r->pixel[29][3] != 0 || width != r->texture_width || width < 8) return 0;
    unsigned made = 0;
    for (uint32_t row = 0; made < levels && height && row + height <= r->texture_height; ++made) {
        uint32_t pitch = width < 8 ? 8 : width;
        for (unsigned y = 0; to && y < height; ++y)
            memcpy(to + (*texels + y*pitch)*texel, r->texture + (row + y)*r->texture_width*texel, width*texel);
        *texels += pitch*height;
        row += height;
        width = width > 1 ? width/2 : 1;
        height /= 2;
    }
    return made;
}
/* What a kept texture takes without the mip levels that may follow it. */
static uint32_t kept_size(const GeRaster *r) {
    uint32_t pitch = r->texture_width < 8 ? 8 : r->texture_width;
    return ((r->palette ? PALETTE_BYTES : 0) + pitch*r->texture_height*(r->palette ? 1 : 4) + 63u) & ~63u;
}
static int split(GeGxm *g);
/* The texture of this draw, put with the others if it is new. May end the
 * open scene, where it samples the one that makes room. */
static int keep(GeGxm *g, const GeRaster *r, Texture **out) {
    Texture *t = g->queue.held ? g->queue.held : ge_room_find(g->kept.room, r->texture_serial);
    if (!t) {
        uint32_t texel = r->palette ? 1 : 4, width = r->texture_width, pitch = width < 8 ? 8 : width;
        uint32_t before = r->palette ? PALETTE_BYTES : 0;
        uint32_t size = kept_size(r);
        uint32_t chain = 0, chained = 0;
        if (g->quick && mip_chain(r, texel, NULL, &chained) && size + chained*texel + 63u <= GE_KEPT_BYTES) {
            chain = size;
            size += (chained*texel + 63u) & ~63u;
        }
        int taken;
        while ((taken = ge_room_take(g->kept.room, r->texture_serial, size, *g->completion, &t)) > 0) {
            uint32_t used = t->used;
            if (!fence_done(*g->completion, used)) {
                /* The open scene's own number is the next one. */
                int rc = g->open && used == g->sequence + 1 ? split(g) : 0;
                uint32_t from = g->clock ? g->clock() : 0;
                if (!rc) rc = arena_wait_fence(g, used);
                note_wait(g, from, NULL);
                if (rc) return rc;
            }
        }
        if (taken) return taken;
        uint8_t *to = g->kept.memory + t->at;
        if (before) memcpy(to, r->palette, before);
        to += before;
        if (pitch == width) memcpy(to, r->texture, pitch*r->texture_height*texel);
        else for (unsigned y = 0; y < r->texture_height; ++y) memcpy(to + y*pitch*texel, r->texture + y*width*texel, width*texel);
        if (chain) mip_chain(r, texel, g->kept.memory + t->at + chain, &chained);
        g->work.texture_bytes += size;
        ++g->work.textures;
    }
    *out = t;
    return 0;
}

void ge_gxm_destroy(GeGxm *g) {
    if (!g) return;
    draw_thread_ends(g);
    for (unsigned i = 0; i < sizeof(g->fs)/sizeof(g->fs[0]); ++i)
        if (g->fs[i]) sceGxmShaderPatcherReleaseFragmentProgram(g->patch, g->fs[i]);
    for (unsigned i = 0; i < sizeof(g->vs)/sizeof(g->vs[0]); ++i)
        if (g->vs[i]) sceGxmShaderPatcherReleaseVertexProgram(g->patch, g->vs[i]);
    if (g->recast.fs) sceGxmShaderPatcherReleaseFragmentProgram(g->patch, g->recast.fs);
    if (g->recast.id) sceGxmShaderPatcherUnregisterProgram(g->patch, g->recast.id);
    for (unsigned i = 0; i < g->mesh.count; ++i) sceGxmShaderPatcherReleaseVertexProgram(g->patch, g->mesh.vs[i]);
    for (unsigned i = 0; i < MESH_PROGRAMS; ++i) if (g->mesh.ids[i]) sceGxmShaderPatcherUnregisterProgram(g->patch, g->mesh.ids[i]);
    surfaces_destroy(&g->surfaces);
    ge_room_destroy(g->kept.room);
    ge_room_destroy(g->meshes.room);
    while (g->registered) sceGxmShaderPatcherUnregisterProgram(g->patch, g->ids[--g->registered]);
    free(g->queue.memory);
    free(g);
}

void ge_gxm_layout(uint32_t out[2]) { out[0] = sizeof(GeGxmMemory); out[1] = sizeof(GeGxmWork); }
int ge_gxm_create(GeGxm **out, SceGxmContext *context, SceGxmShaderPatcher *patch, const GeGxmMemory *memory) {
    if (!out || !context || !patch || !memory || !memory->arena || (uintptr_t)memory->arena % 16 || memory->arena_bytes < TABLE + TABLE_BYTES + 3*4096
        || (memory->textures && ((uintptr_t)memory->textures % 64 || memory->texture_bytes < GE_KEPT_BYTES + PALETTE_BYTES))
        || (memory->meshes && ((uintptr_t)memory->meshes % 64 || !memory->mesh_bytes))
        || !memory->buffers || (uintptr_t)memory->buffers % 4096 || memory->buffer_bytes <= GE_GXM_READBACK) return -1;
    *out = NULL;
    /* The front end may have been built from another version of ge.h. */
    static const uint32_t own[GE_LAYOUTS] = GE_LAYOUT;
    uint32_t theirs[GE_LAYOUTS];
    ge_layout(theirs);
    if (memcmp(own, theirs, sizeof own)) return -48;
    GeGxm *g = calloc(1, sizeof(*g));
    if (!g) return -1;
    g->ctx = context; g->patch = patch; g->arena = memory->arena; g->bytes = memory->arena_bytes;
    g->readback = memory->readback ? memory->readback : memory->buffers;
    g->ahead = 1;
    if (memory->textures) { g->kept.memory = memory->textures; g->kept.bytes = memory->texture_bytes; }
    g->meshes.memory = memory->meshes; g->meshes.bytes = memory->mesh_bytes;
    const SceGxmProgram *vp = (const SceGxmProgram *)nativeres_color_v;
    const SceGxmProgram *fp = (const SceGxmProgram *)nativeres_color_f;
    const SceGxmProgram *programs[QUICK_IDS+QUICK_PROGRAMS] = {vp, fp, (const SceGxmProgram *)nativeres_texture_v,
        (const SceGxmProgram *)nativeres_texture_tint_f, (const SceGxmProgram *)nativeres_color_read_f,
        (const SceGxmProgram *)nativeres_textured_v, (const SceGxmProgram *)nativeres_textured_fix_ge_f,
        (const SceGxmProgram *)nativeres_textured_read_nodepth_f,(const SceGxmProgram *)planes_f,(const SceGxmProgram *)pixel_f,
        (const SceGxmProgram *)pixel_v, (const SceGxmProgram *)depth_f, (const SceGxmProgram *)pixel_depth_f,
        (const SceGxmProgram *)pixel_fixed_f, (const SceGxmProgram *)pixel_fixed_depth_f,
        (const SceGxmProgram *)depth_load_f,
        (const SceGxmProgram *)pixel_fast_f, (const SceGxmProgram *)pixel_fast_depth_f,
        (const SceGxmProgram *)pixel_fast_lin_depth_f,
        (const SceGxmProgram *)pixel_fast_batched_f, (const SceGxmProgram *)pixel_fast_depth_batched_f,
        (const SceGxmProgram *)pixel_fast_lin_depth_batched_f};
    /* An eighth stays free for what GXM and other users of the context put
     * there. That a draw takes at most 96 bytes of the VDM ring is a guess. */
    uint32_t fragment_ring = memory->fragment_ring ? memory->fragment_ring : SCE_GXM_DEFAULT_FRAGMENT_RING_BUFFER_SIZE;
    uint32_t vdm_ring = memory->vdm_ring ? memory->vdm_ring : SCE_GXM_DEFAULT_VDM_RING_BUFFER_SIZE;
    g->ring.most_uniforms = fragment_ring - fragment_ring/8;
    g->ring.most_draws = (vdm_ring - vdm_ring/8)/96;
    programs[22] = (const SceGxmProgram *)pixel_quick_plain_f;
    programs[23] = (const SceGxmProgram *)pixel_quick_textured_f;
    /* By Quick.program: 1 textured, 2 tested, 4 one that reads the pixel. */
    static const unsigned char *const quick[] = {quick_plain_f, quick_textured_f, quick_plain_tested_f, quick_textured_tested_f,
        quick_plain_read_f, quick_textured_read_f,
        /* From QUICK_SHORT on: 1 with fog, 2 tested. */
        quick_short_f, quick_short_fog_f, quick_short_tested_f, quick_short_fog_tested_f};
    for (unsigned i = 0; i < QUICK_PROGRAMS; ++i) programs[QUICK_IDS+i] = (const SceGxmProgram *)quick[i];
    int rc;
    /* A scene's notification has to lie in the region GXM sets aside for
     * them: a console refuses to end the scene with any other address. */
    g->completion = sceGxmGetNotificationRegion();
    if (!g->completion) { rc = -5; goto fail; }
    if (g->kept.memory && !(g->kept.room = ge_room_create(g->kept.bytes, GE_KEPT_BYTES + PALETTE_BYTES))) { rc = -6; goto fail; }
    if (g->meshes.memory && !(g->meshes.room = ge_room_create(g->meshes.bytes, 0))) { rc = -6; goto fail; }
    rc = sceGxmColorSurfaceInit(&g->copy, SCE_GXM_COLOR_FORMAT_A8B8G8R8, SCE_GXM_COLOR_SURFACE_LINEAR,
        SCE_GXM_COLOR_SURFACE_SCALE_NONE, SCE_GXM_OUTPUT_REGISTER_SIZE_32BIT, GE_GXM_READBACK_STRIDE,
        GE_GXM_READBACK_ROWS, GE_GXM_READBACK_STRIDE, memory->buffers);
    if (rc) goto fail;
    g->surfaces.memory = (uint8_t *)memory->buffers + GE_GXM_READBACK;
    g->surfaces.bytes = memory->buffer_bytes - GE_GXM_READBACK;
    for (unsigned i = 0; i < sizeof(programs)/sizeof(programs[0]); ++i) {
        if ((rc = sceGxmProgramCheck(programs[i])) ||
            (rc = sceGxmShaderPatcherRegisterProgram(patch, programs[i], &g->ids[i]))) goto fail;
        ++g->registered;
    }
    SceGxmVertexStream stream = {.stride = sizeof(GeVertex), .indexSource = SCE_GXM_INDEX_SOURCE_INDEX_16BIT};
    for (unsigned i = 0; i < 2; ++i) {
        const SceGxmProgram *v = programs[2*i];
        const SceGxmProgramParameter *pos = sceGxmProgramFindParameterByName(v, "aPosition");
        const SceGxmProgramParameter *param = sceGxmProgramFindParameterByName(v, i ? "aTexcoord" : "aColor");
        g->wvp[i] = sceGxmProgramFindParameterByName(v, "wvp");
        if (!pos || !param || !g->wvp[i]) { rc = -5; goto fail; }
        SceGxmVertexAttribute attrs[] = {
            {.offset = 0, .format = SCE_GXM_ATTRIBUTE_FORMAT_F32, .componentCount = 3,
             .regIndex = sceGxmProgramParameterGetResourceIndex(pos)},
            {.offset = i ? offsetof(GeVertex, u) : offsetof(GeVertex, rgba), .format = i ? SCE_GXM_ATTRIBUTE_FORMAT_F32 : SCE_GXM_ATTRIBUTE_FORMAT_U8N,
             .componentCount = i ? 2 : 4, .regIndex = sceGxmProgramParameterGetResourceIndex(param)},
        };
        rc = sceGxmShaderPatcherCreateVertexProgram(patch, g->ids[2*i], attrs, 2, &stream, 1, &g->vs[i]);
        if (rc) goto fail;
    }
    g->tint = sceGxmProgramFindParameterByName(programs[3], "uTintColor");
    g->wvp[2] = sceGxmProgramFindParameterByName(programs[5], "wvp");
    g->alpha = sceGxmProgramFindParameterByName(programs[7], "uAlphaTest");
    if (!g->tint || !g->wvp[2] || !g->alpha) { rc=-5; goto fail; }
    for (unsigned i=0;i<2;i++) {
        g->fog_scale[i] = sceGxmProgramFindParameterByName(programs[6+i], "uFogAndScale");
        g->tex_size[i] = sceGxmProgramFindParameterByName(programs[6+i], "uTexSize");
        g->fix[i] = sceGxmProgramFindParameterByName(programs[6+i], "uBlendFix");
        if (!g->fog_scale[i] || !g->tex_size[i] || !g->fix[i]) { rc = -5; goto fail; }
    }
    const char *names[] = {"aPosition", "aTexcoord", "aColor", "aFog", "aProjected", "aSpecular"};
    SceGxmVertexAttribute advanced[] = {
        {.offset=0,.format=SCE_GXM_ATTRIBUTE_FORMAT_F32,.componentCount=4},
        {.offset=offsetof(GeVertex, u),.format=SCE_GXM_ATTRIBUTE_FORMAT_F32,.componentCount=2},
        {.offset=offsetof(GeVertex, rgba),.format=SCE_GXM_ATTRIBUTE_FORMAT_U8N,.componentCount=4},
        {.offset=offsetof(GeVertex, fog),.format=SCE_GXM_ATTRIBUTE_FORMAT_F32,.componentCount=1},
        {.offset=offsetof(GeVertex, q),.format=SCE_GXM_ATTRIBUTE_FORMAT_F32,.componentCount=1},
        {.offset=offsetof(GeVertex, specular),.format=SCE_GXM_ATTRIBUTE_FORMAT_U8N,.componentCount=4},
    };
    for (unsigned i=0;i<4;i++) {
        const SceGxmProgramParameter *param=sceGxmProgramFindParameterByName(programs[5],names[i]);
        if (!param) { rc=-5; goto fail; }
        advanced[i].regIndex=sceGxmProgramParameterGetResourceIndex(param);
    }
    rc=sceGxmShaderPatcherCreateVertexProgram(patch,g->ids[5],advanced,4,&stream,1,&g->vs[2]);
    if (rc) goto fail;
    /* The GE integer path runs behind its own vertex program, which hands the
     * fragment the PSP pixel position as a varying (pixel_v.cg). */
    for (unsigned i=0;i<6;i++) {
        const SceGxmProgramParameter *param=sceGxmProgramFindParameterByName(programs[10],names[i]);
        if (!param) { rc=-5; goto fail; }
        advanced[i].regIndex=sceGxmProgramParameterGetResourceIndex(param);
    }
    g->wvp[3]=sceGxmProgramFindParameterByName(programs[10],"wvp");
    if (!g->wvp[3]) { rc=-5; goto fail; }
    rc=sceGxmShaderPatcherCreateVertexProgram(patch,g->ids[10],advanced,6,&stream,1,&g->vs[3]);
    if (rc) goto fail;
    for (unsigned j=0;j<2;j++) for (unsigned i = 0; i < sizeof(blend_state)/sizeof(blend_state[0]); ++i)
        g->blend_params[j][i] = sceGxmProgramFindParameterByName(programs[j?7:4], blend_state[i].name);
    const char *plane_names[]={"base","dx","dy","origin","fogColor"};
    for (unsigned i=0;i<5;i++) {
        g->planes[i]=sceGxmProgramFindParameterByName(programs[8],plane_names[i]);
        if (!g->planes[i]) { rc=-5; goto fail; }
    }
    const char *pixel_names[]={"sizeInfo","texMode","env","fogColor","blendMode","fixA","fixB","writeMask",
        "d0","d1","d2","d3","state","test","stencil","alphaOp","colorRef","colorMask","failOp",
        "uvS0","uvS1","uvT0","uvT1","uvLod","frame","depth0","depth1","uvQ0","uvQ1","mips","edgeX","edgeY","edgeC","scissor"};
    static const unsigned pixel_programs[] = {9, 12, 13, 14};
    for (unsigned j=0;j<6;j++) for (unsigned i=0;i<PIXEL;i++) {
        const SceGxmProgram *program=programs[j<4 ? pixel_programs[j] : 18+j];
        g->pixel_slots[j][i]=float4_slot(program,pixel_names[i],1);
        /* All but the first two may do without some. */
        if (g->pixel_slots[j][i]<0 && (j<2 || sceGxmProgramFindParameterByName(program,pixel_names[i]))) { rc=-5; goto fail; }
    }
    static const char *const quick_names[QUICK_UNIFORMS] = {"part","least","alpha","fogColor","fixedSource","test","scissor",
        "stencil","sourceFixed","sourceFrom","targetFixed","targetFrom","alphaOut"};
    for (unsigned j=0;j<QUICK_PROGRAMS;j++) {
        g->quick_uniforms[j]=(sceGxmProgramGetDefaultUniformBufferSize(programs[QUICK_IDS+j]) + 15u) & ~15u;
        if (g->quick_uniforms[j] > g->ring.largest) g->ring.largest = g->quick_uniforms[j];
    }
    for (unsigned j=0;j<QUICK_PROGRAMS;j++) for (unsigned i=0;i<QUICK_UNIFORMS;i++) {
        /* The compiler may leave out what a program has no use for. */
        g->quick_slots[j][i]=float4_slot(programs[QUICK_IDS+j],quick_names[i],1);
        if (g->quick_slots[j][i]<0 && sceGxmProgramFindParameterByName(programs[QUICK_IDS+j],quick_names[i])) { rc=-5; goto fail; }
    }
    static const char *const fast_names[11] = {
        "sizeInfo","texMode","uvS0","uvS1","uvT0","uvT1","uvLod","uvQ0","uvQ1","depth0","depth1"
    };
    for (unsigned j=0;j<2;j++) for (unsigned i=0;i<(j ? 11u : 9u);i++) {
        g->fast_slots[j][i]=float4_slot(programs[16+j],fast_names[i],1);
        if (g->fast_slots[j][i]<0) { rc=-5; goto fail; }
    }
    g->fast_lin_slot = float4_slot(programs[18], "uTri", 9);
    if (g->fast_lin_slot < 0) { rc = -5; goto fail; }
    static const char *const fast_batched_names[3] = {"sizeInfo", "texMode", "uvLod"};
    for (unsigned j=0;j<2;j++) for (unsigned i=0;i<3;i++) {
        g->fast_batched_params[j][i]=sceGxmProgramFindParameterByName(programs[19+j],fast_batched_names[i]);
        if (!g->fast_batched_params[j][i]) { rc=-5; goto fail; }
    }
    for (unsigned i=0;i<2;i++) {
        g->fast_lin_batched_params[i]=sceGxmProgramFindParameterByName(programs[21],fast_batched_names[i]);
        if (!g->fast_lin_batched_params[i]) { rc=-5; goto fail; }
    }
    static const unsigned fragment_id[] = {1, 1, 3, 4, 6, 7, 8, 9, 11, 12, 13, 14, 15, 3, 16, 17, 18, 19, 20, 21};
    for (unsigned i = 0; i < QUICK; ++i) {
        SceGxmBlendInfo blend = {.colorMask = i && i != 12 ? SCE_GXM_COLOR_MASK_R | SCE_GXM_COLOR_MASK_G | SCE_GXM_COLOR_MASK_B : 0,
            .colorFunc = SCE_GXM_BLEND_FUNC_NONE, .alphaFunc = SCE_GXM_BLEND_FUNC_NONE};
        if (i == 3 || i == 5 || (i >= 7 && i != 12 && i < 14) || i >= ANY) blend.colorMask |= SCE_GXM_COLOR_MASK_A;
        rc = sceGxmShaderPatcherCreateFragmentProgram(patch, g->ids[i < ANY ? fragment_id[i] : i+2], SCE_GXM_OUTPUT_REGISTER_FORMAT_UCHAR4,
            SCE_GXM_MULTISAMPLE_NONE, &blend,
            /* Pair each fragment program with the vertex program it runs
             * behind: the varyings are matched against that one. */
            programs[i == 8 || i == 12 || i == 13 ? 2 : i>=6 ? 10 : i==4 || i==5 ? 5 : i == 2 ? 2 : 0], &g->fs[i]);
        if (rc) goto fail;
        g->ring.of[i] = (sceGxmProgramGetDefaultUniformBufferSize(programs[i < ANY ? fragment_id[i] : i+2]) + 15u) & ~15u;
        if (g->ring.of[i] > g->ring.largest) g->ring.largest = g->ring.of[i];
    }
    for (unsigned i = 0; i < INDEX_COUNT; ++i) ((uint16_t *)g->arena)[i] = i;
    /* The textured vertex program's clip limits never change, so they live in
     * a fixed slot: a per-draw copy would make the emulator re-read the whole
     * mapped arena behind that buffer on every draw. (They would cut at the
     * GE's scissor too, but Vita3K 4691 does not clip at them: pixel_f.cg
     * does that.) */
    {
        static const float limits[4]={0,0,1024,1024};
        memcpy(g->arena+INDEX_BYTES,limits,sizeof(limits));
    }
    {
        uint8_t *table = (uint8_t *)(((uintptr_t)g->arena + TABLE + 4095) & ~(uintptr_t)4095);
        ge_reciprocals((uint32_t *)table);
        rc = sceGxmTextureInitLinear(&g->reciprocals, table, SCE_GXM_TEXTURE_FORMAT_U8U8U8U8_ABGR, 256, 128, 0);
        if (!rc) rc = sceGxmTextureSetMagFilter(&g->reciprocals, SCE_GXM_TEXTURE_FILTER_POINT);
        if (!rc) rc = sceGxmTextureSetMinFilter(&g->reciprocals, SCE_GXM_TEXTURE_FILTER_POINT);
        if (!rc) rc = sceGxmTextureSetUAddrMode(&g->reciprocals, SCE_GXM_TEXTURE_ADDR_CLAMP);
        if (!rc) rc = sceGxmTextureSetVAddrMode(&g->reciprocals, SCE_GXM_TEXTURE_ADDR_CLAMP);
        if (rc) goto fail;
        g->table_end = table + TABLE_BYTES - g->arena;
    }
    recycle(g);
    *out = g;
    return 0;
fail:
    ge_gxm_destroy(g);
    return rc;
}

/* Positions are in PSP pixels: the same for every draw. Depths come over 65536
 * and are kept as (depth + 1)/131072, which is exact and leaves 0 below them
 * all and 1 above. */
static const float projection[] = {1.0f/512,0,0,0, 0,-1.0f/512,0,0, 0,0,0.5f,0, -1,1,1.0f/131072,1};

/* What every draw of a scene starts from: nothing known of the context. */
static void context(GeGxm *g, unsigned s) {
    g->state.held = 0;
    /* A readback, or the owner of a shared context, may have bound a texture
     * of its own since. A first draw without a texture sets `held` again. */
    g->state.texels = NULL;
    g->state.pixels = 0;
    g->state.vertex_buffer = 0;
    g->state.wvp_set = 0;
    g->state.lines = 0;
    g->state.batch_uniforms = 0;
    g->state.batch_uniform_frag = 0;
    SceGxmContext *ctx = g->ctx;
    /* A power-of-two viewport: screen = scale x (coordinate/512 - 1) + scale
     * is exact in float for every 1/16 subpixel the GE produces, so a pixel
     * centre never lands on the wrong side of an edge through rounding. */
    sceGxmSetViewport(ctx, 512*s, 512*s, 512*s, -512.0f*s, 0, 1);
    sceGxmSetCullMode(ctx, SCE_GXM_CULL_NONE);
    g->state.cull = 0;
    sceGxmSetFragmentTexture(ctx, 1, &g->reciprocals);
    sceGxmSetRegionClip(ctx, SCE_GXM_REGION_CLIP_NONE, 0, 0, 1023, 1023);
    sceGxmSetTwoSidedEnable(ctx, SCE_GXM_TWO_SIDED_DISABLED);
    sceGxmSetFrontStencilFunc(ctx, SCE_GXM_STENCIL_FUNC_ALWAYS,
        SCE_GXM_STENCIL_OP_KEEP, SCE_GXM_STENCIL_OP_KEEP, SCE_GXM_STENCIL_OP_KEEP, 255, 0);
}

/* The program fetches texels itself, mip levels included. */
static int texture_init(SceGxmTexture *t, const void *texels, const void *palette, unsigned width, unsigned height, uint32_t wrap,
    unsigned linear) {
    SceGxmTextureFilter filter = linear ? SCE_GXM_TEXTURE_FILTER_LINEAR : SCE_GXM_TEXTURE_FILTER_POINT;
    int rc = sceGxmTextureInitLinear(t, texels, palette ? SCE_GXM_TEXTURE_FORMAT_P8_ABGR : SCE_GXM_TEXTURE_FORMAT_U8U8U8U8_ABGR,
        width, height, 1);
    if (!rc && palette) rc = sceGxmTextureSetPalette(t, palette);
    if (!rc) rc = sceGxmTextureSetMinFilter(t, filter);
    if (!rc) rc = sceGxmTextureSetMagFilter(t, filter);
    if (!rc) rc = sceGxmTextureSetUAddrMode(t, wrap & 1 ? SCE_GXM_TEXTURE_ADDR_CLAMP : SCE_GXM_TEXTURE_ADDR_REPEAT);
    if (!rc) rc = sceGxmTextureSetVAddrMode(t, wrap & 0x100 ? SCE_GXM_TEXTURE_ADDR_CLAMP : SCE_GXM_TEXTURE_ADDR_REPEAT);
    return rc;
}

static int end(GeGxm *g);
static int flush_batch(GeGxm *g) {
    uint32_t count = g->batch.count;
    if (!count) return 0;
    g->batch.count = 0;
    if (!g->open) return 0;
    uint32_t vbytes = (count * 3u * (uint32_t)sizeof(GeVertex) + 15u) & ~15u;
    uint32_t pbytes = count * g->batch.plane_vecs * 16u;
    uint32_t off = 0;
    int a_rc = arena_alloc(g, vbytes + pbytes, 16, &off);
    if (a_rc != 0) return a_rc > 0 ? -6 : a_rc;
    void *vptr = g->arena + off;
    void *pptr = g->arena + off + vbytes;
    memcpy(vptr, g->batch.verts, count * 3u * sizeof(GeVertex));
    g->work.vertex_bytes += vbytes + pbytes;
    ++g->work.submits;
    ++g->ring.draws;
    memcpy(pptr, g->batch.planes, pbytes);

    SceGxmContext *ctx = g->ctx;
    unsigned held = g->state.held;
    if (!held || memcmp(g->state.scissor, g->batch.scissor, sizeof g->state.scissor)) {
        sceGxmSetRegionClip(ctx, SCE_GXM_REGION_CLIP_OUTSIDE,
            g->batch.scissor[0]*g->scale, g->batch.scissor[1]*g->scale,
            (g->batch.scissor[2]+1)*g->scale - 1, (g->batch.scissor[3]+1)*g->scale - 1);
        memcpy(g->state.scissor, g->batch.scissor, sizeof g->state.scissor);
    }
    if (!held || g->state.depth_func != g->batch.depth_func) {
        sceGxmSetFrontDepthFunc(ctx, g->batch.depth_func);
        g->state.depth_func = g->batch.depth_func;
    }
    if (!held || g->state.depth_write != g->batch.depth_write) {
        sceGxmSetFrontDepthWriteEnable(ctx, g->batch.depth_write);
        g->state.depth_write = g->batch.depth_write;
    }
    unsigned frag = g->batch.fragment;
    if (g->state.cull) {
        sceGxmSetCullMode(ctx, SCE_GXM_CULL_NONE);
        g->state.cull = 0;
    }
    if (!held || g->state.vs != 3) {
        sceGxmSetVertexProgram(ctx, g->vs[3]);
        g->state.vs = 3;
        g->state.wvp_set = 0;
    }
    if (!held || g->state.fragment != frag) {
        sceGxmSetFragmentProgram(ctx, g->fs[frag]);
        g->state.fragment = frag;
        g->state.pixels = 0;
        g->state.batch_uniforms = 0;
    }
    g->state.held = 1;
    int rc = 0;
    if (!g->state.vertex_buffer) {
        rc = sceGxmSetVertexUniformBuffer(ctx, 1, g->arena + INDEX_BYTES);
        if (!rc) g->state.vertex_buffer = 1;
    }
    if (!rc && (!held || g->state.texels != g->batch.texels
        || g->state.texture_width != g->batch.texture_width
        || g->state.texture_height != g->batch.texture_height
        || g->state.texture_wrap != g->batch.texture_wrap || g->state.sampling)) {
        SceGxmTexture t;
        rc = texture_init(&t, g->batch.texels, g->batch.palette, g->batch.texture_width, g->batch.texture_height,
            g->batch.texture_wrap, 0);
        if (!rc) rc = sceGxmSetFragmentTexture(ctx, 0, &t);
        if (!rc) {
            g->state.texels = g->batch.texels;
            g->state.texture_width = g->batch.texture_width;
            g->state.texture_height = g->batch.texture_height;
            g->state.texture_wrap = g->batch.texture_wrap;
            g->state.sampling = 0;
        }
    }
    if (!rc && !g->state.wvp_set) {
        void *uniform;
        rc = sceGxmReserveVertexDefaultUniformBuffer(ctx, &uniform);
        if (!rc) rc = sceGxmSetUniformDataF(uniform, g->wvp[3], 0, 16, projection);
        if (!rc) g->state.wvp_set = 1;
    }
    int same_u = g->state.batch_uniforms && g->state.batch_uniform_frag == frag
        && memcmp(g->state.batch_size, g->batch.size_info, sizeof g->batch.size_info) == 0
        && memcmp(g->state.batch_mode, g->batch.tex_mode, sizeof g->batch.tex_mode) == 0
        && (frag == 19 || memcmp(g->state.batch_lod, g->batch.uv_lod, sizeof g->batch.uv_lod) == 0);
    if (!rc && !same_u) {
        void *f = NULL;
        rc = uniforms(g, frag, &f);
        if (!rc) {
            if (frag == 19) {
                rc = sceGxmSetUniformDataF(f, g->fast_lin_batched_params[0], 0, 4, g->batch.size_info);
                if (!rc) rc = sceGxmSetUniformDataF(f, g->fast_lin_batched_params[1], 0, 4, g->batch.tex_mode);
            } else {
                unsigned wd = frag == 18;
                rc = sceGxmSetUniformDataF(f, g->fast_batched_params[wd][0], 0, 4, g->batch.size_info);
                if (!rc) rc = sceGxmSetUniformDataF(f, g->fast_batched_params[wd][1], 0, 4, g->batch.tex_mode);
                if (!rc) rc = sceGxmSetUniformDataF(f, g->fast_batched_params[wd][2], 0, 4, g->batch.uv_lod);
            }
        }
        if (!rc) {
            memcpy(g->state.batch_size, g->batch.size_info, sizeof g->batch.size_info);
            memcpy(g->state.batch_mode, g->batch.tex_mode, sizeof g->batch.tex_mode);
            memcpy(g->state.batch_lod, g->batch.uv_lod, sizeof g->batch.uv_lod);
            g->state.batch_uniform_frag = frag;
            g->state.batch_uniforms = 1;
            g->state.pixels = 0;
        }
    }
    if (!rc) rc = sceGxmSetFragmentUniformBuffer(ctx, 2, pptr);
    if (!rc) rc = sceGxmSetVertexStream(ctx, 0, vptr);
    if (!rc) rc = sceGxmDraw(ctx, SCE_GXM_PRIMITIVE_TRIANGLES, SCE_GXM_INDEX_FORMAT_U16, g->arena, count * 3u);
    return rc;
}

/* Ends the scene for one who wants to know what the GPU does in it: waits for
 * the scenes before it, then for both of its halves. */
static int end_timed(GeGxm *g, const SceGxmNotification *notify) {
    /* GXM has 512 places for these; no one else here uses the last. */
    enum { LONGEST_US = 20000000, SCENES_SLOT = 511 };
    volatile uint32_t *moved = sceGxmGetNotificationRegion() + SCENES_SLOT;
    int rc = wait_done(g, g->sequence - 1);
    if (rc) return rc;
    SceGxmNotification vertices = {.address = moved, .value = *moved + 1};
    uint32_t from = g->clock(), now;
    rc = sceGxmEndScene(g->ctx, &vertices, notify);
    if (rc) return rc;
    uint32_t returned = g->clock() - from;
    /* What stops here is found by the caller's own wait. */
    while ((now = g->clock() - from) < LONGEST_US && *moved != vertices.value) sceKernelDelayThread(20);
    uint32_t done = now;
    while ((now = g->clock() - from) < LONGEST_US && !fence_done(*g->completion, notify->value)) sceKernelDelayThread(20);
    const GeGxmWork *w = &g->work, *f = &g->scene_from;
    GeGxmScene scene = {.width = g->target.width, .height = g->target.height, .address = g->target.address,
        .format = g->target.format, .draws = w->draws - f->draws, .submits = w->submits - f->submits,
        .meshes = w->meshes - f->meshes, .vertex_bytes = w->vertex_bytes - f->vertex_bytes,
        .end_us = returned, .vertex_us = done, .pixel_us = now,
        .depth = g->bare ? GE_NO_DEPTH : g->target.depth, .depth_loaded = g->depth_loaded,
        .depth_tests = g->depth_tests, .depth_writes = g->depth_writes};
    g->scene_from = *w;
    g->scenes(&scene);
    return 0;
}
static int end_scene(GeGxm *g, const SceGxmNotification *notify) {
    return g->scenes && g->clock ? end_timed(g, notify) : sceGxmEndScene(g->ctx, NULL, notify);
}

static int end_async_internal(GeGxm *g, uint32_t *fence_out) {
    if (!g->open) {
        if (fence_out) *fence_out = g->sequence;
        return 0;
    }
    int frc = flush_batch(g);
    if (frc) return frc;
    /* Some earlier scenes may still be drawing while this one is recorded, so
     * that the GPU always has the next one (ge_gxm_set_ahead). */
    int wr = wait_earlier(g, g->ahead - 1, &g->work.ahead_us);
    if (wr) return wr;
    g->open = 0;
    uint32_t seq = ++g->sequence;
    SceGxmNotification notify = {.address = g->completion, .value = seq};
    int rc = end_scene(g, &notify);
    if (rc) {
        sceGxmFinish(g->ctx);
        *g->completion = seq;
        recycle(g);
        if (fence_out) *fence_out = seq;
        return rc;
    }
    g->segments[g->seg_count].seq = seq;
    g->segments[g->seg_count].end = g->used;
    g->segments[g->seg_count].uniforms = g->ring.uniforms;
    g->segments[g->seg_count].draws = g->ring.draws;
    ++g->seg_count;
    g->ring.before_uniforms += g->ring.uniforms;
    g->ring.before_draws += g->ring.draws;
    g->async_dirty = 1;
    g->texture_bytes = 0;
    g->last_texture = NULL;
    if (fence_out) *fence_out = seq;
    return 0;
}

/* Ends the open scene without waiting for it. One context's scenes run in
 * order, so a later one may sample or draw over what this one draws; only the
 * CPU has to wait (end). */
static int split(GeGxm *g) {
    return g->completion ? end_async_internal(g, NULL) : end(g);
}

/* Ends the open scene and waits for everything in flight, after which the arena is free. */
static int end(GeGxm *g) {
    int rc = 0;
    int waits = g->open || g->async_dirty || g->seg_count > 0;
    uint32_t from = waits && g->clock ? g->clock() : 0;
    if (g->open) {
        rc = flush_batch(g);
        g->open = 0;
        SceGxmNotification notify = {.address = g->completion, .value = ++g->sequence};
        int erc = end_scene(g, &notify);
        if (!rc) rc = erc;
        if (!erc) {
            int wrc = wait_done(g, notify.value);
            if (wrc) return wrc;
        }
        sceGxmFinish(g->ctx);
        *g->completion = g->sequence;
        recycle(g);
    } else if (g->async_dirty || g->seg_count > 0) {
        rc = wait_done(g, g->sequence);
        if (rc) return rc;
        sceGxmFinish(g->ctx);
        *g->completion = g->sequence;
        recycle(g);
    }
    if (waits) note_wait(g, from, NULL);
    return rc;
}

void ge_gxm_set_clock(GeGxm *g, uint32_t (*now)(void)) { if (g) g->clock = now; }
void ge_gxm_set_scenes(GeGxm *g, void (*ended)(const GeGxmScene *)) {
    if (!g) return;
    g->scenes = ended;
    g->scene_from = g->work;
}
void ge_gxm_work(const GeGxm *g, GeGxmWork *out) {
    if (!g || !out) return;
    *out = g->work;
    out->meshes_held = g->meshes.again;
    out->mesh_bytes = g->meshes.put;
}

void ge_gxm_set_quick(GeGxm *g, int quick) {
    if (!g) return;
    drain(g);
    if (g->open) return;
    g->quick = quick != 0;
    /* Without it every draw is made at once. */
    if (quick && !g->queue.memory && (g->queue.memory = malloc(QUEUE_BYTES))) g->queue.size = QUEUE_BYTES;
}
void ge_gxm_set_ahead(GeGxm *g, unsigned scenes) {
    if (g) g->ahead = scenes < 1 ? 1 : scenes < MAX_ARENA_SEGMENTS ? scenes : MAX_ARENA_SEGMENTS - 1;
}
int ge_gxm_quick_error(const GeGxm *g) { return g ? g->quick_error : -1; }
void ge_gxm_set_notification(GeGxm *g, volatile uint32_t *slot) {
    if (!g || !slot) return;
    drain(g);
    end(g);
    g->completion = slot;
    g->sequence = 0;
    *g->completion = 0;
    if (g->kept.room) ge_room_idle(g->kept.room);
    if (g->meshes.room) ge_room_idle(g->meshes.room);
    recycle(g);
}

int ge_gxm_end_async(GeGxm *g, uint32_t *fence_out) {
    if (!g) return -1;
    ahead_ends(g);
    int late = drain(g);
    g->queue.error = 0;
    int rc = end_async_internal(g, fence_out);
    return rc ? rc : late;
}

uint32_t ge_gxm_fence_done(const GeGxm *g) {
    return (g && g->completion) ? *g->completion : 0;
}

int ge_gxm_wait_fence(GeGxm *g, uint32_t fence) {
    if (!g) return -1;
    drain(g);
    return arena_wait_fence(g, fence);
}

int ge_gxm_present_surface(GeGxm *g, uint32_t display_address,
    const void **data, uint32_t *width, uint32_t *height, uint32_t *stride) {
    if (!g || !data || !width || !height || !stride) return -1;
    drain(g);
    *data = NULL; *width = 0; *height = 0; *stride = 0;
    Color *color = display_address ? surfaces_color_by_address(&g->surfaces, display_address) : NULL;
    if (!color && g->first.stride) color = surfaces_color(&g->surfaces, &g->first);
    if (!color) return -24;
    uint32_t w = color->is.width * g->scale;
    uint32_t h = color->is.height * g->scale;
    uint32_t s = color->is.stride * g->scale;
    if (w > 960) w = 960;
    if (h > 544) h = 544;
    if (!w || !h || s < w) return -24;
    *data = sceGxmColorSurfaceGetData(&color->surface);
    *width = w;
    *height = h;
    *stride = s;
    return 0;
}

/* Two triangles over this part of a surface, in PSP pixels. */
static int quad_rows(GeGxm *g, unsigned vs, float x, float y0, float y1, float u, float v0, float v1) {
    static const uint8_t corner[6][2] = {{0,0}, {1,0}, {0,1}, {1,0}, {1,1}, {0,1}};
    uint32_t qoff = 0;
    int a_rc = arena_alloc(g, 6 * (uint32_t)sizeof(GeVertex), 16, &qoff);
    if (a_rc != 0) return a_rc > 0 ? -6 : a_rc;
    GeVertex *q = (GeVertex *)(g->arena + qoff);
    for (unsigned i = 0; i < 6; ++i) {
        float *f = (float *)&q[i];
        f[0] = x*corner[i][0]; f[1] = corner[i][1] ? y1 : y0; f[2] = 0;
        if (vs) { f[3] = 1; f[4] = u*corner[i][0]; f[5] = corner[i][1] ? v1 : v0; ((uint32_t *)f)[6] = ~0u; f[7] = f[8] = 1; }
        else { ((uint32_t *)f)[3] = ~0u; f[4] = f[5] = f[6] = f[7] = f[8] = 0; }
        ((uint32_t *)f)[9] = 0;
    }
    void *uniform;
    int rc = sceGxmReserveVertexDefaultUniformBuffer(g->ctx, &uniform);
    if (!rc) rc = sceGxmSetUniformDataF(uniform, g->wvp[vs], 0, 16, projection);
    if (!rc) rc = sceGxmSetVertexStream(g->ctx, 0, q);
    if (!rc) rc = sceGxmDraw(g->ctx, SCE_GXM_PRIMITIVE_TRIANGLES, SCE_GXM_INDEX_FORMAT_U16, g->arena, 6);
    return rc;
}
static int solid(const GeVertex *v, uint32_t count, const GeRaster *r, float part[4]);
static int quad(GeGxm *g, unsigned vs, float x, float y, float u, float v) {
    return quad_rows(g, vs, x, 0, y, u, 0, v);
}

/* A render target of this size, between scenes. A console may have no memory
 * for one more: the others make room then, once the GPU is done with them. */
static const float nowhere[4] = {1e9f, 1e9f, -1e9f, -1e9f};
static int overlap(const float a[4], const float b[4]) {
    return a[0] < b[2] && a[2] > b[0] && a[1] < b[3] && a[3] > b[1];
}
static int inside(const float a[4], const float b[4]) {
    return a[0] >= b[0] && a[1] >= b[1] && a[2] <= b[2] && a[3] <= b[3];
}
static SceGxmRenderTarget *render_target(GeGxm *g, uint32_t width, uint32_t height) {
    SceGxmRenderTarget *shape = surfaces_shape(&g->surfaces, width, height);
    if (shape || end(g)) return shape;
    surfaces_drop_shapes(&g->surfaces);
    return surfaces_shape(&g->surfaces, width, height);
}
/* Opens a scene on a buffer the front end has reserved. Its depth buffer may
 * have made room for another since: draws that use none do without. */
static int begin(GeGxm *g, const GeSurface *target) {
    int rc = split(g);
    if (rc) return rc;
    Color *color = surfaces_color(&g->surfaces, target);
    Depth *depth = surfaces_deep(target) ? surfaces_depth(&g->surfaces, target) : NULL;
    if (!color) return -24;
    /* Moving all of a buffer's depth to the GPU's tiles and back takes longer
     * than many a scene's draws. One that turns out to need more than the last
     * frame's did goes on as another scene, which is the same one here. */
    if (!g->late || !g->pass) g->pass = next_pass(g, target);
    g->has = g->late || !g->pass ? WRITTEN : g->pass->last;
    if (g->has < g->need) g->has = g->need;
    if (depth && depth->fresh && g->has) g->has = WRITTEN;
    if (!g->has) depth = NULL;
    g->work.depth_late += g->late;
    g->late = 0;
    uint32_t w = color->is.stride*g->scale, h = color->is.height*g->scale;
    if (!surfaces_shape_exists(&g->surfaces, w, h)) {
        rc = end(g);
        if (rc) return rc;
    }
    SceGxmRenderTarget *shape = render_target(g, w, h);
    if (!shape) return -26;
    /* Loading depth only for this draw to replace it all is time lost. */
    int load = depth && !depth->fresh && !inside(depth->written, g->buried);
    if (depth) sceGxmDepthStencilSurfaceSetForceLoadMode(&depth->surface,
        load ? SCE_GXM_DEPTH_STENCIL_FORCE_LOAD_ENABLED : SCE_GXM_DEPTH_STENCIL_FORCE_LOAD_DISABLED);
    /* (Depth no draw writes is in memory already.) */
    if (depth) sceGxmDepthStencilSurfaceSetForceStoreMode(&depth->surface,
        g->has == WRITTEN ? SCE_GXM_DEPTH_STENCIL_FORCE_STORE_ENABLED : SCE_GXM_DEPTH_STENCIL_FORCE_STORE_DISABLED);
    uint32_t from = g->clock ? g->clock() : 0;
    rc = sceGxmBeginScene(g->ctx, 0, shape, NULL, NULL, NULL, &color->surface, depth ? &depth->surface : NULL);
    if (g->clock) g->work.begin_us += g->clock() - from;
    if (rc) return rc;
    g->work.deep_scenes += !!depth;
    g->work.depth_loads += load;
    g->work.depth_stores += depth && g->has == WRITTEN;
    g->depth_loaded = load;
    g->depth_tests = g->depth_writes = 0;
    g->open = 1;
    g->drawn = color;
    g->ring.uniforms = g->ring.draws = 0;
    ++g->work.scenes;
    g->bare = !depth;
    g->deep = depth;
    memcpy(g->over, g->covers, sizeof g->over);
    memcpy(g->taken, nowhere, sizeof nowhere);
    g->scene_start = g->used;
    g->target = *target;
    if (depth && depth->rows < color->is.height*g->scale) depth->rows = color->is.height*g->scale;
    if (!g->first.stride) g->first = *target;
    context(g, g->scale);
    if (depth && depth->fresh) {
        depth->fresh = 0;
        sceGxmSetVertexProgram(g->ctx, g->vs[0]);
        sceGxmSetFragmentProgram(g->ctx, g->fs[0]);
        sceGxmSetFrontDepthFunc(g->ctx, SCE_GXM_DEPTH_FUNC_ALWAYS);
        sceGxmSetFrontDepthWriteEnable(g->ctx, SCE_GXM_DEPTH_WRITE_ENABLED);
        rc = quad(g, 0, 1024, 1024, 0, 0);
    }
    return rc;
}

/* Opens a scene on the surface pixels leave through. */
static int begin_copy(GeGxm *g) {
    if (!surfaces_shape_exists(&g->surfaces, GE_GXM_READBACK_STRIDE, GE_GXM_READBACK_ROWS)) {
        int rc = end(g);
        if (rc) return rc;
    }
    ++g->work.readbacks;
    SceGxmRenderTarget *shape = render_target(g, GE_GXM_READBACK_STRIDE, GE_GXM_READBACK_ROWS);
    if (!shape) return -26;
    int rc = sceGxmBeginScene(g->ctx, 0, shape, NULL, NULL, NULL, &g->copy, NULL);
    if (rc) return rc;
    g->open = 1;
    g->ring.uniforms = g->ring.draws = 0;
    g->scene_start = g->used;
    memset(&g->target, 0, sizeof g->target);
    context(g, 1);
    sceGxmSetFrontDepthFunc(g->ctx, SCE_GXM_DEPTH_FUNC_ALWAYS);
    sceGxmSetFrontDepthWriteEnable(g->ctx, SCE_GXM_DEPTH_WRITE_DISABLED);
    return 0;
}
/* Ends that scene and copies what it drew to memory the CPU reads. */
static int end_copy(GeGxm *g, unsigned width, unsigned height, int rc) {
    int ended = end(g);
    if (!rc) rc = ended;
    g->work.readback_pixels += width*height;
    /* The scene is over: they are where the GPU has put them. */
    if (g->readback == sceGxmColorSurfaceGetData(&g->copy)) return rc;
    /* A copy from render to linear memory is also what makes the pixels
     * visible to the CPU in an emulator that keeps them to itself. */
    if (!rc) rc = sceGxmTransferCopy(width, height, 0, 0, SCE_GXM_TRANSFER_COLORKEY_NONE,
        SCE_GXM_TRANSFER_FORMAT_U8U8U8U8_ABGR, SCE_GXM_TRANSFER_LINEAR, sceGxmColorSurfaceGetData(&g->copy), 0, 0,
        GE_GXM_READBACK_STRIDE*4, SCE_GXM_TRANSFER_FORMAT_U8U8U8U8_ABGR, SCE_GXM_TRANSFER_LINEAR, g->readback, 0, 0,
        GE_GXM_READBACK_STRIDE*4, NULL, 0, NULL);
    if (!rc) rc = sceGxmTransferFinish();
    return rc;
}

/* Copies rows [row0, row1) of the texture `t`, `height` PSP rows tall, as they
 * are: with the single-instruction tint fragment shader and COLOR_MASK_ALL,
 * which takes some 65 ms less for 960x544 than pixel_f.cg on a console. */
static int copy_quad(GeGxm *g, const SceGxmTexture *t, unsigned width, unsigned height, unsigned row0, unsigned row1) {
    static const float white[4] = {1, 1, 1, 1};
    void *f;
    int rc = sceGxmSetFragmentTexture(g->ctx, 0, t);
    sceGxmSetVertexProgram(g->ctx, g->vs[1]);
    sceGxmSetFragmentProgram(g->ctx, g->fs[13]);
    if (!rc) rc = uniforms(g, 13, &f);
    if (!rc) rc = sceGxmSetUniformDataF(f, g->tint, 0, 4, white);
    return rc ? rc : quad_rows(g, 1, width, row0, row1, 1, (float)row0/height, (float)row1/height);
}

/* The part of its buffer a draw covers: the first column and row, and those
 * past the last. */
static void covered(const GeVertex *v, uint32_t count, const GeRaster *r, float part[4]) {
    for (unsigned j = 0; j < 2; ++j) {
        float low = 1e9f, high = -1e9f;
        for (uint32_t i = 0; i < count; ++i) {
            float at = j ? v[i].y : v[i].x;
            if (at < low) low = at;
            if (at > high) high = at;
        }
        /* A mesh is placed by the GPU, which may round to the next pixel. */
        low = r->mesh ? low - 1 : floorf(low);
        high = r->mesh ? high + 1 : ceilf(high);
        part[j] = low > r->scissor[j] ? low : r->scissor[j];
        part[j+2] = high < r->scissor[j+2] + 1.0f ? high : r->scissor[j+2] + 1.0f;
    }
}
/* The part of a buffer a draw samples, in the same way. */
static void sampled(const GeVertex *v, uint32_t count, const GeRaster *r, float part[4]) {
    const uint32_t size[2] = {r->texture_width, r->texture_height}, from[2] = {r->source_column, r->source_row};
    for (unsigned j = 0; j < 2; ++j) {
        float low = 1e9f, high = -1e9f;
        int whole = 0;
        for (uint32_t i = 0; i < count; ++i) {
            if (!(v[i].q > 0)) { whole = 1; break; }
            float at = (j ? v[i].v : v[i].u)/v[i].q*r->pixel[0][j];
            if (at < low) low = at;
            if (at > high) high = at;
        }
        /* Past an edge it may repeat. */
        if (whole || !(low >= 0 && high <= size[j])) { low = 0; high = size[j]; }
        part[j] = from[j] + (low > 1 ? low - 1 : 0);
        part[j+2] = from[j] + (high + 1 < size[j] ? high + 1 : size[j]);
    }
}
/* Which 8-row texture cache bands (relative to source_row) these vertices read. */
static void sampled_bands(const GeVertex *v, uint32_t count, const GeRaster *r, uint64_t *mask) {
    if (!r->texture_height) { *mask = ~0ULL; return; }
    float low = 1e9f, high = -1e9f;
    int whole = 0;
    for (uint32_t i = 0; i < count; ++i) {
        if (!(v[i].q > 0)) { whole = 1; break; }
        float at = (v[i].v / v[i].q) * r->pixel[0][1];
        if (at < low) low = at;
        if (at > high) high = at;
    }
    if (whole || low < 0.0f || high > (float)r->texture_height) {
        uint32_t b1 = (r->texture_height - 1) >> 3;
        if (b1 >= 63) { *mask = ~0ULL; return; }
        *mask = (1ULL << (b1 + 1)) - 1ULL;
        return;
    }
    /* Bilinear reads neighbor rows; point sampling on an exact 8-row seam
     * (e.g. [0, 8)) must not pull in the next band before it is written. */
    uint32_t first_row, last_row;
    if (r->filter & 0x101) {
        float lo = low - 0.5f, hi = high + 0.5f;
        first_row = lo > 0.0f ? (uint32_t)floorf(lo) : 0;
        last_row = hi > 0.0f ? (uint32_t)floorf(hi) : 0;
    } else {
        first_row = low > 0.0f ? (uint32_t)floorf(low) : 0;
        last_row = high > low + 1e-4f ? (uint32_t)(ceilf(high - 1e-4f) - 1.0f) : first_row;
    }
    if (first_row >= r->texture_height) first_row = r->texture_height - 1;
    if (last_row >= r->texture_height) last_row = r->texture_height - 1;
    if (last_row < first_row) last_row = first_row;
    uint32_t b0 = first_row >> 3, b1 = last_row >> 3;
    if (b0 > 63) b0 = 63;
    if (b1 > 63) b1 = 63;
    *mask = (b1 - b0 >= 63) ? ~0ULL : (((1ULL << (b1 - b0 + 1)) - 1ULL) << b0);
}
static void join(float to[4], const float part[4]) {
    for (unsigned j = 0; j < 2; ++j) {
        if (part[j] < to[j]) to[j] = part[j];
        if (part[j+2] > to[j+2]) to[j+2] = part[j+2];
    }
}

/* Copies rows [row0, row1) of a buffer to where a draw into it can sample it.
 * When preserve is set, rows outside [row0, row1) stay as previously copied
 * so 8-row texture cache bands fill lazily on first read. */
static int copy_aside_rows(GeGxm *g, const GeSurface *of, uint32_t row0, uint32_t row1, int preserve) {
    int rc = split(g);
    if (rc) return rc;
    if (!preserve) {
        g->aside.valid = 0;
        g->aside.full = 0;
        g->aside.cached_flush = 0;
        g->aside.cached_bands = 0;
    }
    Color *to = surfaces_shade(&g->surfaces, of);
    const Color *from = surfaces_color(&g->surfaces, of);
    if (!from) return -24;
    if (!to) return -25;
    if (row1 > from->is.height) row1 = from->is.height;
    if (row0 >= row1) return 0;
    uint32_t width = to->is.stride*g->scale, height = from->is.height*g->scale;
    /* A render target may be given up for this one: not while in use. */
    if (!surfaces_shape_exists(&g->surfaces, width, to->is.height*g->scale)) {
        rc = end(g);
        if (rc) return rc;
    }
    ++g->work.copies;
    SceGxmRenderTarget *shape = render_target(g, width, to->is.height*g->scale);
    if (!shape) return -26;
    rc = sceGxmBeginScene(g->ctx, 0, shape, NULL, NULL, NULL, &to->surface, NULL);
    if (rc) return rc;
    g->open = 1;
    g->ring.uniforms = g->ring.draws = 0;
    g->scene_start = g->used;
    memset(&g->target, 0, sizeof g->target);
    context(g, g->scale);
    sceGxmSetFrontDepthFunc(g->ctx, SCE_GXM_DEPTH_FUNC_ALWAYS);
    sceGxmSetFrontDepthWriteEnable(g->ctx, SCE_GXM_DEPTH_WRITE_DISABLED);
    SceGxmTexture t;
    rc = sceGxmTextureInitLinearStrided(&t, sceGxmColorSurfaceGetData(&from->surface),
        SCE_GXM_TEXTURE_FORMAT_U8U8U8U8_ABGR, width, height, width*4);
    if (!rc) rc = sceGxmTextureSetMagFilter(&t, SCE_GXM_TEXTURE_FILTER_POINT);
    if (!rc) rc = sceGxmTextureSetUAddrMode(&t, SCE_GXM_TEXTURE_ADDR_CLAMP);
    if (!rc) rc = sceGxmTextureSetVAddrMode(&t, SCE_GXM_TEXTURE_ADDR_CLAMP);
    /* Region clipping works in 32-pixel tiles and would overwrite cached rows
     * next to this band. Restrict the copy geometry to the exact rows. */
    if (!rc) rc = copy_quad(g, &t, from->is.stride, from->is.height, row0, row1);
    int ended = split(g);
    if (rc || ended) return rc ? rc : ended;
    g->aside.valid = 1;
    g->aside.of = *of;
    if (!preserve) {
        memcpy(g->aside.drawn, nowhere, sizeof nowhere);
        memcpy(g->aside.now, nowhere, sizeof nowhere);
    }
    return 0;
}
static int copy_aside(GeGxm *g, const GeSurface *of) {
    int rc = copy_aside_rows(g, of, 0, UINT32_MAX, 0);
    if (!rc) g->aside.full = 1;
    return rc;
}

/* The pixels of a buffer, for the CPU: every `step`th one drawn, from this row
 * on, in PSP pixels. */
static int copy_out(GeGxm *g, const GeSurface *from, unsigned row, unsigned width, unsigned height, unsigned step) {
    int rc = split(g);
    if (rc) return rc;
    const Color *color = surfaces_color(&g->surfaces, from);
    if (!color || width > GE_GXM_READBACK_STRIDE || height > GE_GXM_READBACK_ROWS) return -24;
    rc = begin_copy(g);
    if (rc) return rc;
    uint32_t pitch = color->is.stride*g->scale;
    SceGxmTexture t;
    /* Sampling every second pixel takes the first of each two. */
    rc = sceGxmTextureInitLinearStrided(&t, (uint32_t *)sceGxmColorSurfaceGetData(&color->surface) + (size_t)row*g->scale*pitch,
        SCE_GXM_TEXTURE_FORMAT_U8U8U8U8_ABGR, width*step, height*step, pitch*4);
    if (!rc) rc = sceGxmTextureSetMagFilter(&t, SCE_GXM_TEXTURE_FILTER_POINT);
    if (!rc) rc = sceGxmTextureSetUAddrMode(&t, SCE_GXM_TEXTURE_ADDR_CLAMP);
    if (!rc) rc = sceGxmTextureSetVAddrMode(&t, SCE_GXM_TEXTURE_ADDR_CLAMP);
    if (!rc) rc = copy_quad(g, &t, width, height, 0, height);
    return end_copy(g, width, height, rc);
}

int ge_gxm_depth(GeGxm *g, uint32_t address, uint32_t stride, const uint32_t **values, uint32_t *pitch,
        unsigned *width, unsigned *height) {
    if (!g || !values || !pitch || !width || !height) return -1;
    int rc = drain(g);
    if (!rc) rc = split(g);
    if (rc) return rc;
    const Depth *depth = surfaces_depth_at(&g->surfaces, address, stride);
    if (!depth) return 1;
    ++g->work.depth_readbacks;
    /* Its height is rounded up to whole tiles, and Vita3K reads no surface
     * through a texture with more rows than were drawn. */
    unsigned w = depth->width/g->scale, h = depth->rows/g->scale;
    if (w > GE_GXM_READBACK_STRIDE) w = GE_GXM_READBACK_STRIDE;
    if (h > GE_GXM_READBACK_ROWS) h = GE_GXM_READBACK_ROWS;
    rc = begin_copy(g);
    if (rc) return rc;
    SceGxmTexture t;
    rc = sceGxmTextureInitTiled(&t, g->surfaces.memory + depth->at, SCE_GXM_TEXTURE_FORMAT_F32_R, depth->width, depth->rows, 0);
    if (!rc) rc = sceGxmTextureSetMinFilter(&t, SCE_GXM_TEXTURE_FILTER_POINT);
    if (!rc) rc = sceGxmTextureSetMagFilter(&t, SCE_GXM_TEXTURE_FILTER_POINT);
    if (!rc) rc = sceGxmSetFragmentTexture(g->ctx, 0, &t);
    sceGxmSetVertexProgram(g->ctx, g->vs[1]);
    sceGxmSetFragmentProgram(g->ctx, g->fs[8]);
    if (!rc) rc = quad(g, 1, w, h, (float)(w*g->scale)/depth->width, (float)(h*g->scale)/depth->rows);
    *values = g->readback; *pitch = GE_GXM_READBACK_STRIDE; *width = w; *height = h;
    return end_copy(g, w, h, rc);
}

int ge_gxm_begin(GeGxm *g, unsigned s) {
    if (!g || (s != 1 && s != 2)) return -1;
    int rc = 0;
    drain(g);
    g->queue.error = 0;
    if (g->stopped) {
        if (!fence_done(*g->completion, g->sequence)) return -60;
        g->stopped = 0;
    }
    if (g->scale != s) {
        rc = end(g);
        surfaces_forget_all(&g->surfaces);
        g->aside.valid = 0; g->aside.full = 0; g->aside.cached_flush = 0; g->aside.cached_bands = 0;
    } else {
        if (g->open) rc = end(g);
        if (g->completion) arena_release(g, *g->completion);
    }
    g->scale = g->surfaces.scale = s;
    if (g->kept.room) ge_room_frame(g->kept.room);
    if (g->meshes.room) ge_room_frame(g->meshes.room);
    passes_end(g);
    memset(&g->work, 0, sizeof g->work);
    g->meshes.again = g->meshes.put = 0;
    g->scene_from = g->work;
    memset(&g->first, 0, sizeof g->first);
    return rc;
}
int ge_gxm_end(GeGxm *g) {
    if (!g) return -1;
    ahead_ends(g);
    int late = drain(g);
    g->queue.error = 0;
    int rc = end(g);
    return rc ? rc : late;
}
int ge_gxm_pixels(GeGxm *g, unsigned width, unsigned height, const uint32_t **pixels, uint32_t *pitch) {
    if (!g || !pixels || !pitch) return -1;
    drain(g);
    if (!g->first.stride) return -1;
    *pixels = g->readback;
    *pitch = GE_GXM_READBACK_STRIDE;
    return copy_out(g, &g->first, 0, width, height, 1);
}
void ge_gxm_forget(GeGxm *g) {
    if (!g) return;
    ahead_ends(g);
    drain(g);
    g->queue.error = 0;
    end(g);
    g->aside.valid = 0;
    g->aside.full = 0;
    g->aside.cached_flush = 0;
    g->aside.cached_bands = 0;
    surfaces_forget_all(&g->surfaces);
}

typedef struct { GeGxm *g; GeRead read; GeWrite write; void *user; } Submission;
static const uint8_t *read_guest(void *p, uint32_t addr, uint32_t bytes) {
    Submission *s = p;
    return s->read(s->user, addr, bytes);
}
static uint8_t *write_guest(void *p, uint32_t addr, uint32_t bytes) {
    Submission *s = p;
    return s->write(s->user, addr, bytes);
}
static int reserve(void *p, const GeSurface *want) {
    GeGxm *g = ((Submission *)p)->g;
    Color *c = surfaces_color(&g->surfaces, want);
    /* (Only looked at: the draws that wait use it meanwhile.) */
    if (c && c->is.height >= want->height && (!surfaces_deep(want) || surfaces_depth_fits(&g->surfaces, want))) return 0;
    int rc = drain(g);
    if (!rc) rc = split(g);
    if (!rc) rc = surfaces_reserve(&g->surfaces, want);
    g->work.evictions += rc == 1;
    return rc;
}
static int store(void *p, const GeSurface *from, uint32_t row, uint32_t rows, const uint32_t **pixels, uint32_t *pitch) {
    GeGxm *g = ((Submission *)p)->g;
    *pixels = g->readback;
    *pitch = GE_GXM_READBACK_STRIDE;
    int rc = drain(g);
    return rc ? rc : copy_out(g, from, row, from->stride, rows, g->scale);
}
static void forget(void *p, const GeSurface *what) {
    GeGxm *g = ((Submission *)p)->g;
    /* (What went wrong is told at the end.) */
    if (drain(g)) return;
    /* A scene still drawing into it would be drawing into another's pixels. */
    if (g->open && g->target.address == what->address && g->target.stride == what->stride
        && g->target.format == what->format) split(g);
    else if (g->batch.count && g->open) flush_batch(g);
    if (same_buffer(&g->aside.of, what)) { g->aside.valid = 0; g->aside.full = 0; g->aside.cached_flush = 0; g->aside.cached_bands = 0; }
    surfaces_forget(&g->surfaces, what);
}
static int depth_rows(void *p, const GeSurface *of, uint32_t rows, const uint32_t **values, uint32_t *pitch) {
    unsigned width, height;
    int rc = ge_gxm_depth(((Submission *)p)->g, of->depth, of->depth_stride, values, pitch, &width, &height);
    return rc < 0 ? rc : rc ? 0 : (int)(height < rows ? height : rows);
}
static int texture_held(void *p, uint32_t serial) {
    return ge_room_find(((Submission *)p)->g->kept.room, serial) != NULL;
}
static int mesh_held(void *p, uint32_t serial) {
    GeGxm *g = ((Submission *)p)->g;
    return g->meshes.room && ge_room_find(g->meshes.room, serial) != NULL;
}
static int mesh_keep(void *p, uint32_t serial, const uint8_t *vertices, uint32_t bytes, const uint16_t *indices, uint32_t index_count);
static int room_aside(void *p, const GeSurface *of) {
    GeGxm *g = ((Submission *)p)->g;
    const Color *c = &g->surfaces.shade;
    if (c->bytes && c->is.stride == of->stride && c->is.height >= of->height) return 0;
    int rc = drain(g);
    if (!rc) rc = split(g);
    if (rc) return rc;
    /* What the old copy held is gone with it. */
    g->aside.valid = 0; g->aside.full = 0; g->aside.cached_flush = 0; g->aside.cached_bands = 0;
    rc = surfaces_reserve_shade(&g->surfaces, of);
    g->work.evictions += rc == 1;
    return rc;
}
static int forget_depth(void *p, const GeSurface *of) {
    GeGxm *g = ((Submission *)p)->g;
    int rc = drain(g);
    if (!rc) rc = split(g);
    return rc ? rc : surfaces_forget_depth(&g->surfaces, of);
}
static const GeBuffers buffer_calls = {reserve, store, forget, depth_rows, NULL, room_aside, forget_depth, 1, mesh_held, mesh_keep};
static const GeBuffers keeping_calls = {reserve, store, forget, depth_rows, texture_held, room_aside, forget_depth, 1, mesh_held, mesh_keep};
static const GeBuffers *calls(const GeGxm *g) { return g->kept.memory ? &keeping_calls : &buffer_calls; }

/* Whether the region clip alone makes the scissor: it leaves whole tiles of 32
 * pixels, and nothing is drawn past the buffer's own edge. */
static int whole_tiles(const GeRaster *r) {
    return !(r->scissor[0] & 31u) && !(r->scissor[1] & 31u)
        && (r->scissor[2] + 1u >= r->target.width || !((r->scissor[2] + 1u) & 31u))
        && (r->scissor[3] + 1u >= r->target.height || !((r->scissor[3] + 1u) & 31u));
}

/* Whether a draw needs the program that works out every pixel's depth: the
 * depth of a triangle on a slope is the GE's only from there. */
static int slopes(const GeVertex *v, uint32_t count, const GeRaster *r) {
    const float (*pixel)[4] = r->pixel;
    if (!r->depth_test || !(pixel[25][1] || pixel[25][2] || pixel[26][1] || pixel[26][2])) return 0;
    if (r->depth_func != 1 && r->depth_func != 3) return r->depth_func != 0;
    /* No depth fails these two tests, so that program cannot drop a fragment
     * (pixel_f.cg DROP): not for a draw that may have to. */
    if (pixel[13][0] > 0 || pixel[13][1] < 255 || pixel[13][2] < 0 || pixel[16][3] || pixel[14][0] > 0
        || pixel[14][1] < 255 || pixel[14][2] < 0 || pixel[5][3] + pixel[6][3] > 0.5f) return 0;
    if (whole_tiles(r)) return 1;
    for (uint32_t i = 0; i < count; ++i)
        if (v[i].x < r->scissor[0] || v[i].y < r->scissor[1] || v[i].x > r->scissor[2]+1.0f || v[i].y > r->scissor[3]+1.0f) return 0;
    return 1;
}

static int is_fast_opaque(const GeVertex *v, uint32_t count, const GeRaster *r) {
    if (r->shader != 3 || r->depth_fail) return 0;
    if (r->pixel[1][0] != 0.0f && r->pixel[1][0] != 3.0f) return 0;
    if (r->pixel[1][3] < 0.0f || r->pixel[1][3] > 2.5f) return 0;
    if (r->pixel[23][2] > 0.0f) return 0;
    if ((r->filter & 1u) != ((r->filter >> 8) & 1u)) return 0;
    if (r->pixel[3][3] != 0.0f || r->pixel[4][3] != 0.0f) return 0;
    if (r->pixel[12][0] != 0.0f || r->pixel[12][2] >= 0.0f) return 0;
    if (r->pixel[13][0] > 0.0f || r->pixel[13][1] < 255.0f || r->pixel[13][2] < 0.0f) return 0;
    if (r->pixel[14][0] > 0.0f || r->pixel[14][1] < 255.0f || r->pixel[14][2] < 0.0f) return 0;
    if (r->pixel[16][3] != 0.0f || r->pixel[15][0] != 0.0f) return 0;
    if (r->pixel[7][0] != 0.0f || r->pixel[7][1] != 0.0f || r->pixel[7][2] != 0.0f || r->pixel[7][3] < 255.0f) return 0;
    if (r->pixel[24][1] != 0.0f) return 0;
    if (r->pixel[5][3] != 0.0f || r->pixel[6][3] != 0.0f) return 0;
    if (!whole_tiles(r)) return 0;
    for (uint32_t i = 0; i < count; ++i)
        if (v[i].specular != 0) return 0;
    return 1;
}

/* How the quick mode draws this: which program (1 textured, 2 tested), the
 * texture, and for the quick programs, their uniforms and how GXM blends what
 * they return. */
typedef struct { float uniforms[QUICK_UNIFORMS][4]; unsigned program, cut, linear, repeats, height, sampling, width, mips, bias; SceGxmBlendInfo blend; } Quick;
/* Whether the sampler repeats this drawn buffer: a texture of whole rows, with
 * nothing missing, and a power of two each way. */
static int repeats_buffer(const GeRaster *r) {
    uint32_t w = r->texture_width, h = r->texture_height;
    return r->source.address && (r->texture_wrap & 0x101) != 0x101 && w == r->source.stride && !r->source_column
        && !(w & (w - 1)) && h && !(h & (h - 1)) && r->pixel[23][0] == 1 && r->pixel[23][1] == 1;
}
/* Whether the sampler can give a quick program this draw's texture. */
static int quick_texture(const GeVertex *v, uint32_t count, const GeRaster *r, Quick *q) {
    const float (*p)[4] = r->pixel;
    memset(q, 0, sizeof *q);
    /* A depth range that this may leave is tested on the GE's own planes. */
    if (p[5][3] + p[6][3] > 0) return 0;
    if (p[1][0] < 0) return 1;
    /* Coordinates on the GE's planes: only its own program follows them. */
    if (p[1][3] > 0) return 0;
    if (p[23][2] > 0) return 0;
    q->uniforms[0][0] = p[23][0]; q->uniforms[0][1] = p[23][1];
    /* Only the first rows of mip levels stacked in one texture. */
    if (p[23][3] > 0 && !r->source.address) {
        if (p[0][0] != r->texture_width || p[0][1] > r->texture_height) return 0;
        q->height = (unsigned)p[0][1];
        q->uniforms[0][1] = 1;
    }
    /* Most drawn buffers have a stride, and the sampler repeats no such
     * texture. A mesh's vertices are the GPU's to look at. */
    q->repeats = repeats_buffer(r);
    if (r->source.address && (r->texture_wrap & 0x101) != 0x101 && !q->repeats)
        for (uint32_t i = 0; i < count; ++i) {
            float s = v[i].u/v[i].q, t = v[i].v/v[i].q;
            if (!(s >= 0 && s <= 1 && t >= 0 && t <= 1)) return 0;
        }
    q->program = 1;
    q->linear = r->filter >> 8 & 1;
    return 1;
}
/* Has GXM find the mip levels of a kept texture, or takes the fixed one of a
 * draw. Returns how many texels to skip. */
static uint32_t quick_levels(const GeRaster *r, Quick *q) {
    unsigned levels = (unsigned)-r->pixel[23][2], size = (unsigned)r->pixel[29][0] & 255, at = 0;
    unsigned width = 1u << (size & 15), height = 1u << (size >> 4);
    uint32_t skip = 0;
    float level = r->pixel[2][3];
    if (level > 0) at = (unsigned)(level - 0.5f);
    for (; at && levels > 1 && height > 1; --at, --levels) {
        skip += (width < 8 ? 8 : width)*height;
        width = width > 1 ? width/2 : 1;
        height /= 2;
    }
    q->width = width; q->height = height;
    q->uniforms[0][0] = q->uniforms[0][1] = 1;
    if (level < 0) {
        float bias = (level + 100)*8 + 31.5f;
        while (levels > 1 && !(height >> (levels - 1))) --levels;
        q->mips = levels;
        q->bias = bias < 0 ? 0 : bias > 63 ? 63 : (unsigned)bias;
    }
    q->sampling = q->linear | (r->filter & 1) << 1 | (r->filter >> 1 & 1) << 2 | q->mips << 3 | q->bias << 8;
    return skip;
}
/* The colour before any test, which all quick programs make alike, and the
 * tests' limits. */
static int quick_colour(const GeRaster *r, Quick *q) {
    const float (*p)[4] = r->pixel;
    float (*u)[4] = q->uniforms;
    u[0][2] = p[1][2];
    u[2][1] = 1;
    if (q->program & 1) {
        unsigned function = (unsigned)p[1][0], alpha = p[1][1] > 0;
        /* Modulate and replace; decal is replace without the texture's alpha. */
        if (function != 0 && function != 3 && (function != 1 || alpha)) return 0;
        if (function) u[1][0] = u[1][1] = u[1][2] = 1;
        if (function == 3 && alpha) u[1][3] = 1;
        if (!alpha) u[2][0] = 1;
    }
    for (unsigned i = 0; i < 3; ++i) u[3][i] = p[3][i]/255;
    u[3][3] = p[3][3] > 0 ? 0 : 1;
    memcpy(u[5], p[13], sizeof u[5]);
    for (unsigned i = 0; i < 4; ++i) u[6][i] = r->scissor[i];
    return 1;
}
/* One side's factor for a program that blends by itself: what it is, and how
 * much of the other colour and the two alphas is in it. */
static int read_factor(unsigned id, const float fixed[4], float own[4], float from[4]) {
    if (id >= 6 && id < 10) return 0;
    float way = id & 1 ? -1 : 1;
    for (unsigned i = 0; i < 3; ++i) own[i] = id >= 10 ? fixed[i] : id & 1 ? 255 : 0;
    if (id < 10) from[id/2] = way;
    return 1;
}
/* Whether the program that reads the pixel can do what quick_state can't. */
static int read_state(const GeRaster *r, Quick *q) {
    const float (*p)[4] = r->pixel;
    float (*u)[4] = q->uniforms, part[2] = {u[0][0], u[0][1]};
    /* No dither or 16 bits to keep, no logic operation or colour test. */
    if (p[16][3] != 0 || p[12][2] >= 0 || p[24][1] > 0 || p[18][0] != 0) return 0;
    if (p[7][3] != 255 && p[7][3] != 0) return 0;
    if (p[7][0] != p[7][1] || p[7][1] != p[7][2] || (p[7][0] != 0 && p[7][0] != 255)) return 0;
    memset(u, 0, sizeof q->uniforms);
    memcpy(u[0], part, sizeof part);
    q->program &= 1;
    if (!quick_colour(r, q)) return 0;
    q->program |= 4;
    q->blend = (SceGxmBlendInfo){.colorMask = SCE_GXM_COLOR_MASK_ALL,
        .colorFunc = SCE_GXM_BLEND_FUNC_NONE, .alphaFunc = SCE_GXM_BLEND_FUNC_NONE};
    memcpy(u[7], p[14], sizeof u[7]);
    if (p[7][0] == 255) {
        for (unsigned i = 0; i < 3; ++i) u[10][i] = 255;
        u[10][3] = 1;
    } else if (p[4][3] > 0) {
        unsigned equation = (unsigned)p[4][2];
        if (equation > 2) return 0;
        if (!read_factor((unsigned)p[4][0], p[5], u[8], u[9]) || !read_factor((unsigned)p[4][1], p[6], u[10], u[11])) return 0;
        u[8][3] = equation == 2 ? -1 : 1;
        u[10][3] = equation == 1 ? -1 : 1;
    } else {
        for (unsigned i = 0; i < 3; ++i) u[8][i] = 255;
        u[8][3] = 1;
    }
    if (p[7][3] == 255 || p[15][0] == 0) u[12][0] = 1;
    else if (p[15][0] < 0) u[12][1] = 1;
    else if (p[15][0] == 2) u[12][2] = p[15][1];
    else if (p[15][0] != 1) return 0;
    return 1;
}
/* The alpha a buffer has once this is in it (pixel_f.cg heldAlpha): 565 reads
 * as opaque, 5551 has one bit and 4444 four. */
static float held_alpha(const GeRaster *r, float alpha) {
    const float *frame = r->pixel[24];
    if (!(frame[1] > 0)) return alpha;
    return frame[0] == 0 ? 255 : frame[0] == 1 ? (alpha >= 128 ? 255 : 0) : frame[0] == 2 ? floorf(alpha/16)*17 : alpha;
}
/* The alpha that all of a clear's vertices have, or -1. */
static float clear_alpha(const GeVertex *v, uint32_t count) {
    for (uint32_t i = 1; i < count; ++i) if ((v[i].rgba ^ v[0].rgba) >> 24) return -1;
    return count ? (float)(v[0].rgba >> 24) : -1;
}
/* Whether a quick program can do the rest with the state GXM has. */
static int quick_state(const GeGxm *g, const GeVertex *v, uint32_t count, const GeRaster *r, Quick *q) {
    const float (*p)[4] = r->pixel;
    /* Dither only hides the steps of a 16-bit buffer, which this has not. */
    if (p[16][3] != 0 || p[12][2] >= 0 || (p[7][3] != 255 && p[7][3] != 0)
        || p[14][0] > 0 || p[14][1] < 255 || p[14][2] < 0 || p[13][3] != 255) return 0;
    for (unsigned i = 0; i < 3; ++i) if (p[7][i] != 0 && p[7][i] != 255) return 0;
    float (*u)[4] = q->uniforms;
    if (!quick_colour(r, q)) return 0;
    for (unsigned i = 0; i < 3; ++i) u[4][i] = 1;
    /* The GE cuts the colour to whole levels, and again each half of a blend
     * (pixel_f.cg blendTerm). The GPU takes the nearest, which adds up where
     * a game blurs its picture over and over. A little less than half a level,
     * so that what is whole already stays. */
    float cut = -0.4f;
    unsigned right = r->scissor[2] + 1, bottom = r->scissor[3] + 1, tile = 32/g->scale - 1;
    q->cut = r->scissor[0] & tile || r->scissor[1] & tile || (right < r->target.width && right & tile)
        || (bottom < r->target.height && bottom & tile);
    if (q->cut || p[13][0] > 0 || p[13][1] < 255 || p[13][2] < 0) q->program |= 2;
    unsigned mask = (p[7][0] == 0 ? SCE_GXM_COLOR_MASK_R : 0) | (p[7][1] == 0 ? SCE_GXM_COLOR_MASK_G : 0)
        | (p[7][2] == 0 ? SCE_GXM_COLOR_MASK_B : 0) | (p[7][3] == 0 ? SCE_GXM_COLOR_MASK_A : 0);
    q->blend = (SceGxmBlendInfo){.colorMask = mask,
        .colorFunc = SCE_GXM_BLEND_FUNC_NONE, .alphaFunc = SCE_GXM_BLEND_FUNC_NONE};
    /* What the alpha that leaves the program is for: only one thing. */
    unsigned alpha_used = 0;
    if (p[4][3] > 0) {
        static const uint8_t functions[] = {SCE_GXM_BLEND_FUNC_ADD, SCE_GXM_BLEND_FUNC_SUBTRACT,
            SCE_GXM_BLEND_FUNC_REVERSE_SUBTRACT, SCE_GXM_BLEND_FUNC_MIN, SCE_GXM_BLEND_FUNC_MAX};
        unsigned equation = (unsigned)p[4][2], from = (unsigned)p[4][0], to = (unsigned)p[4][1];
        if (equation > 4) return 0;
        unsigned source = SCE_GXM_BLEND_FACTOR_ONE, target = SCE_GXM_BLEND_FACTOR_ONE;
        if (equation < 3) {
            unsigned white = p[5][0] == 255 && p[5][1] == 255 && p[5][2] == 255;
            if (from < 2) source = from ? SCE_GXM_BLEND_FACTOR_ONE_MINUS_DST_COLOR : SCE_GXM_BLEND_FACTOR_DST_COLOR;
            else if (from < 4) { source = from & 1 ? SCE_GXM_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA : SCE_GXM_BLEND_FACTOR_SRC_ALPHA; alpha_used = 1; }
            else if (from < 10) return 0;
            else if (!white) {
                float most = 0;
                for (unsigned i = 0; i < 3; ++i) {
                    if (p[5][i] > most) most = p[5][i];
                    u[4][i] = p[5][i] > 0 ? (p[5][i] + 0.5f)/256 : 0;
                }
                cut += (most + 0.5f)/2560;
            }
            if (to < 2) {
                /* The fixed source is in the colour that this factor takes. */
                if (from >= 10 && !white) {
                    if (p[5][0] != 0 || p[5][1] != 0 || p[5][2] != 0) return 0;
                    source = SCE_GXM_BLEND_FACTOR_ZERO;
                    for (unsigned i = 0; i < 3; ++i) u[4][i] = 1;
                }
                target = to ? SCE_GXM_BLEND_FACTOR_ONE_MINUS_SRC_COLOR : SCE_GXM_BLEND_FACTOR_SRC_COLOR;
            } else if (to < 4) { target = to & 1 ? SCE_GXM_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA : SCE_GXM_BLEND_FACTOR_SRC_ALPHA; alpha_used = 1; }
            else if (to < 10) return 0;
            else {
                float k = p[6][0];
                if (p[6][1] != k || p[6][2] != k) return 0;
                if (k == 0) target = SCE_GXM_BLEND_FACTOR_ZERO;
                else if (k < 255) {
                    /* GXM has no constant: the alpha carries it. */
                    if (alpha_used) return 0;
                    alpha_used = 1;
                    target = SCE_GXM_BLEND_FACTOR_SRC_ALPHA;
                    u[2][1] = 0; u[2][2] = (k + 0.5f)/256;
                    cut += u[2][2]/2 - 0.5f;
                }
            }
        }
        /* Nothing of what is there: no blending at all. */
        if (equation || source != SCE_GXM_BLEND_FACTOR_ONE || target != SCE_GXM_BLEND_FACTOR_ZERO) {
            q->blend.colorFunc = functions[equation];
            q->blend.colorSrc = source;
            q->blend.colorDst = target;
        }
    }
    u[4][3] = cut/255;
    if (p[7][3] == 0) {
        /* The stencil: the draw's own alpha, 0 or a value. A 565 buffer has
         * none and reads as opaque. */
        float op = p[15][0];
        unsigned opaque = p[24][1] > 0 && p[24][0] == 0;
        if (op > 2 || op == 0) return 0;
        float left = op == 2 ? held_alpha(r, p[15][1]) : 0;
        if (op < 0 && !opaque && p[24][1] > 0) {
            /* A buffer of 16 bits holds less than the clear's own. */
            if (!r->clear || (left = clear_alpha(v, count)) < 0) return 0;
            left = held_alpha(r, left);
            op = 2;
        }
        unsigned zero = !opaque && op > 0 && left == 0;
        if (alpha_used && zero) { /* GXM makes the 0 itself. */
        } else if (op > 0 || opaque) {
            if (alpha_used) return 0;
            u[2][1] = 0; u[2][2] = opaque ? 1 : left/255;
        }
        if (q->blend.colorFunc != SCE_GXM_BLEND_FUNC_NONE) {
            q->blend.alphaFunc = SCE_GXM_BLEND_FUNC_ADD;
            q->blend.alphaSrc = zero ? SCE_GXM_BLEND_FACTOR_ZERO : SCE_GXM_BLEND_FACTOR_ONE;
            q->blend.alphaDst = SCE_GXM_BLEND_FACTOR_ZERO;
        }
    }
    return 1;
}
/* The alpha this draw leaves in every pixel it writes, -1 if that is not one
 * value, or -2 if it leaves the alpha as it was. */
static float alpha_left(const GeVertex *v, uint32_t count, const GeRaster *r) {
    float alpha = -1;
    if (r->shader != 3) {
        if (!r->color_write || !r->frame_read || !(r->write[3] > 0)) return -2;
    } else {
        const float (*p)[4] = r->pixel;
        if (p[7][3] == 255) return -2;
        /* A 565 buffer has none and reads as opaque. */
        if (p[24][1] > 0 && p[24][0] == 0) return 255;
        if (p[7][3] != 0 || p[14][0] > 0 || p[14][1] < 255 || p[14][2] < 0 || r->mesh) return -1;
        if (p[15][0] == 1) alpha = 0;
        else if (p[15][0] == 2) alpha = p[15][1];
    }
    if (r->clear) {
        if (!count) return -2;
        alpha = clear_alpha(v, count);
    }
    if (alpha < 0) return -1;
    if (r->shader == 3) return held_alpha(r, alpha);
    /* A buffer of 16 bits keeps fewer steps, but these two. */
    return alpha == 0 || alpha == 255 || r->target.format == 3 ? alpha : -1;
}
/* Whether a clear's sprites leave no gap, and the part they fill. */
static int solid(const GeVertex *v, uint32_t count, const GeRaster *r, float part[4]) {
    if (!r->clear || !count || count % 6) return 0;
    part[0] = part[2] = v[0].x; part[1] = v[0].y; part[3] = v[4].y;
    for (uint32_t i = 0; i < count; i += 6) {
        const GeVertex *q = v + i;
        if (q[0].x != part[2] || q[0].y != part[1] || q[4].y != part[3] || !(q[4].x > q[0].x)
            || q[1].x != q[4].x || q[1].y != q[0].y || q[2].x != q[0].x || q[2].y != q[4].y
            || q[3].x != q[1].x || q[3].y != q[1].y || q[5].x != q[2].x || q[5].y != q[2].y) return 0;
        part[2] = q[4].x;
    }
    for (unsigned j = 0; j < 2; ++j) {
        part[j] = ceilf(part[j] > r->scissor[j] ? part[j] : r->scissor[j]);
        part[j+2] = floorf(part[j+2] < r->scissor[j+2] + 1.0f ? part[j+2] : r->scissor[j+2] + 1.0f);
    }
    return part[0] < part[2] && part[1] < part[3];
}
/* Keeps what is known of a buffer's alpha right through a draw. */
static void follow_alpha(Color *c, const GeVertex *v, uint32_t count, const GeRaster *r) {
    float alpha = alpha_left(v, count, r), part[4];
    if (alpha == -2) return;
    if (alpha >= 0 && solid(v, count, r, part)) {
        float *s = c->same;
        if (alpha == c->alpha && s[0] < s[2]) {
            if (inside(part, s)) return;
            /* Games clear in columns, one draw for each. */
            unsigned across = part[1] == s[1] && part[3] == s[3] && part[0] <= s[2] && part[2] >= s[0];
            unsigned down = part[0] == s[0] && part[2] == s[2] && part[1] <= s[3] && part[3] >= s[1];
            if (across || down) { join(s, part); return; }
            if ((part[2] - part[0])*(part[3] - part[1]) <= (s[2] - s[0])*(s[3] - s[1])) return;
        }
        if (alpha == c->alpha || inside(s, part) || !overlap(s, part)
            || (part[2] - part[0])*(part[3] - part[1]) > (s[2] - s[0])*(s[3] - s[1])) {
            memcpy(s, part, sizeof part);
            c->alpha = alpha;
            return;
        }
    }
    if (alpha == c->alpha) return;
    covered(v, count, r, part);
    if (overlap(c->same, part)) memset(c->same, 0, sizeof c->same);
}
/* A draw that leaves the alpha as it was has GXM read what is there, and draw
 * even what a later surface hides. Where the alpha is known it is written
 * again instead. */
static void whole_colour(const Color *c, const GeRaster *r, Quick *q) {
    if (q->blend.colorMask != (SCE_GXM_COLOR_MASK_R | SCE_GXM_COLOR_MASK_G | SCE_GXM_COLOR_MASK_B)
        || q->blend.colorFunc != SCE_GXM_BLEND_FUNC_NONE) return;
    float alpha = c->alpha;
    if (r->pixel[24][1] > 0 && r->pixel[24][0] == 0) alpha = 255;
    else {
        const float part[4] = {r->scissor[0], r->scissor[1], r->scissor[2] + 1.0f, r->scissor[3] + 1.0f};
        if (!inside(part, c->same)) return;
    }
    q->blend.colorMask = SCE_GXM_COLOR_MASK_ALL;
    q->uniforms[2][1] = 0;
    q->uniforms[2][2] = alpha/255;
}
/* Has one of the short programs draw what it can (short_f.cg): textures
 * without a second colour or a scissor inside GXM's tiles. They take the
 * coordinates as they come, so where the sampler has only part of the texture
 * those in `to`, a copy of `v`, are made to fit, which a mesh's are not. */
static void quick_short(const GeVertex *v, uint32_t count, const GeRaster *r, GeVertex *to, Quick *q) {
    const float (*u)[4] = (const float (*)[4])q->uniforms;
    unsigned part = u[0][0] != 1 || u[0][1] != 1;
    if ((q->program & 5) != 1 || q->cut || (part && r->mesh)) return;
    if (r->mesh) {
        if (r->mesh->lights && r->mesh->uniforms[MESH_SEPARATE][3] != 0) return;
    } else for (uint32_t i = 0; i < count; ++i) if (v[i].specular & 0xffffff) return;
    if (part) for (uint32_t i = 0; i < count; ++i) { to[i].u = v[i].u*u[0][0]; to[i].v = v[i].v*u[0][1]; }
    q->program = QUICK_SHORT + (u[3][3] < 1 ? 1 : 0) + (q->program & 2);
}
/* The place in `fs` of a quick program that blends so, made when a draw first
 * asks for it, or 0. */
static unsigned quick_program(GeGxm *g, const Quick *q) {
    const SceGxmBlendInfo *b = &q->blend;
    uint32_t key = q->program | (uint32_t)b->colorMask << 4 | (uint32_t)b->colorFunc << 8 | (uint32_t)b->alphaFunc << 12
        | (uint32_t)b->colorSrc << 16 | (uint32_t)b->colorDst << 20
        | (uint32_t)b->alphaSrc << 24;
    for (unsigned i = 0; i < g->quick_count; ++i) if (g->quick_keys[i] == key) return g->fs[QUICK + i] ? QUICK + i : 0;
    if (g->quick_count == QUICK_COUNT) return 0;
    unsigned at = g->quick_count;
    /* Without any blending GXM only shades what stays in sight. */
    unsigned plain = (q->program >= QUICK_SHORT || !(q->program & 4)) && b->colorMask == SCE_GXM_COLOR_MASK_ALL && b->colorFunc == SCE_GXM_BLEND_FUNC_NONE
        && b->alphaFunc == SCE_GXM_BLEND_FUNC_NONE;
    int rc = sceGxmShaderPatcherCreateFragmentProgram(g->patch, g->ids[QUICK_IDS + q->program], SCE_GXM_OUTPUT_REGISTER_FORMAT_UCHAR4,
        SCE_GXM_MULTISAMPLE_NONE, plain ? NULL : b, (const SceGxmProgram *)pixel_v, &g->fs[QUICK + at]);
    if (rc) { g->fs[QUICK + at] = NULL; g->quick_error = rc; }
    g->ring.of[QUICK + at] = g->quick_uniforms[q->program];
    /* One that cannot be made is not tried again. */
    g->quick_keys[at] = key;
    ++g->quick_count;
    return g->fs[QUICK + at] ? QUICK + at : 0;
}

/* The attributes of a mesh's vertices, as the GE's VERTEX_TYPE has them. All
 * are plain numbers: the program has what they are times. */
static unsigned mesh_attributes(const GeMesh *m, const SceGxmProgram *program, SceGxmVertexAttribute *out) {
    static const uint8_t whole[] = {0, SCE_GXM_ATTRIBUTE_FORMAT_U8, SCE_GXM_ATTRIBUTE_FORMAT_U16, SCE_GXM_ATTRIBUTE_FORMAT_F32};
    static const uint8_t with_sign[] = {SCE_GXM_ATTRIBUTE_FORMAT_S8, SCE_GXM_ATTRIBUTE_FORMAT_S8, SCE_GXM_ATTRIBUTE_FORMAT_S16, SCE_GXM_ATTRIBUTE_FORMAT_F32};
    unsigned f = m->format, weight = f >> 9 & 3, weights = weight ? (f >> 14 & 7) + 1 : 0;
    /* What a format has not is read from its first bytes, times 0. */
    unsigned texcoord = m->texcoord != GE_NOWHERE, normal = m->normal != GE_NOWHERE, color = m->color != GE_NOWHERE;
    const struct { const char *name; uint32_t offset; unsigned format, components; } all[] = {
        {"aPosition", m->position, f & (1u << 23) ? SCE_GXM_ATTRIBUTE_FORMAT_U16 : with_sign[f >> 7 & 3], 3},
        {"aTexcoord", texcoord ? m->texcoord : 0, texcoord ? whole[f & 3] : SCE_GXM_ATTRIBUTE_FORMAT_U8, 2},
        {"aColor", color ? m->color : 0, SCE_GXM_ATTRIBUTE_FORMAT_U8, 4},
        {"aNormal", normal ? m->normal : 0, normal ? with_sign[f >> 5 & 3] : SCE_GXM_ATTRIBUTE_FORMAT_S8, 3},
        {"aWeights0", m->weights, whole[weight], weights < 4 ? weights : 4},
        {"aWeights1", m->weights + 4*(weight == 3 ? 4 : weight), whole[weight], weights > 4 ? weights - 4 : 0},
    };
    unsigned n = 0;
    for (unsigned i = 0; i < sizeof(all)/sizeof(all[0]); ++i) {
        const SceGxmProgramParameter *param = sceGxmProgramFindParameterByName(program, all[i].name);
        /* The compiler may leave out what a program has no use for. */
        if (!param || sceGxmProgramParameterGetCategory(param) != SCE_GXM_PARAMETER_CATEGORY_ATTRIBUTE || !all[i].components) continue;
        out[n++] = (SceGxmVertexAttribute){.offset = all[i].offset, .format = all[i].format, .componentCount = all[i].components,
            .regIndex = sceGxmProgramParameterGetResourceIndex(param)};
    }
    return n;
}
/* Gives up every program for meshes, none of which may be in use by the GPU,
 * nor the context. */
static int mesh_forget(GeGxm *g) {
    int rc = end(g);
    if (rc) return rc;
    for (unsigned i = 0; i < g->mesh.count; ++i) sceGxmShaderPatcherReleaseVertexProgram(g->patch, g->mesh.vs[i]);
    memset(g->mesh.keys, 0, sizeof g->mesh.keys);
    g->mesh.count = g->mesh.last = 0;
    return 0;
}
/* Finds or makes the vertex program for a mesh, `mesh.vs[*at]`. */
static int mesh_program(GeGxm *g, const GeMesh *m, unsigned *at) {
    unsigned variant = 9*m->lights + 3*(m->bones/4) + m->texgen;
    if (variant >= MESH_PROGRAMS) return -5;
    /* Through meshes have unsigned positions. Keep their layouts distinct
     * from the signed transformed ones. Bit 19 is below the variant. */
    uint32_t key = (m->format & 0x1c7ff) | (m->format & (1u << 23)) >> 4 | variant << 20 | 1u << 31;
    if (g->mesh.keys[g->mesh.last] == key) { *at = g->mesh.last; return 0; }
    for (unsigned i = 0; i < g->mesh.count; ++i) if (g->mesh.keys[i] == key) { *at = g->mesh.last = i; return 0; }
    if (g->mesh.count == MESH_FORMATS) {
        int rc = mesh_forget(g);
        if (rc) return rc;
    }
    const SceGxmProgram *program = (const SceGxmProgram *)mesh_programs[variant];
    int rc = 0;
    if (!g->mesh.ids[variant]) {
        const SceGxmProgramParameter *wvp = sceGxmProgramFindParameterByName(program, "wvp");
        if (!wvp || sceGxmProgramCheck(program)) return -5;
        rc = sceGxmShaderPatcherRegisterProgram(g->patch, program, &g->mesh.ids[variant]);
        if (rc) { g->mesh.ids[variant] = NULL; return rc; }
        g->mesh.wvp[variant] = wvp;
    }
    SceGxmVertexAttribute attributes[6];
    unsigned n = mesh_attributes(m, program, attributes);
    SceGxmVertexStream stream = {.stride = m->stride, .indexSource = SCE_GXM_INDEX_SOURCE_INDEX_16BIT};
    SceGxmVertexProgram *made = NULL;
    rc = sceGxmShaderPatcherCreateVertexProgram(g->patch, g->mesh.ids[variant], attributes, n, &stream, 1, &made);
    if (rc && g->mesh.count) {
        /* The patcher has no room for one more (0x805b0023 on a Vita). */
        rc = mesh_forget(g);
        if (!rc) rc = sceGxmShaderPatcherCreateVertexProgram(g->patch, g->mesh.ids[variant], attributes, n, &stream, 1, &made);
    }
    if (rc) return rc;
    unsigned i = g->mesh.count;
    g->mesh.vs[i] = made;
    g->mesh.keys[i] = key;
    *at = g->mesh.last = i;
    ++g->mesh.count;
    return 0;
}

/* memcmp for a few whole words, which every draw asks for: the compiler makes
 * it a handful of vector instructions. */
static inline int differ(const void *a, const void *b, size_t bytes) {
    const uint32_t *x = a, *y = b;
    uint32_t all = 0;
    for (size_t i = 0; i < bytes/4; ++i) all |= x[i] ^ y[i];
    return all != 0;
}

/* Whether the arena still holds these texels from an earlier draw. The arena
 * is uncached on a console, where reading it takes far longer than putting them
 * there again: only the digests are compared. Rows of a buffer on their way
 * from guest memory are never the same twice. */
static int uploaded(const GeGxm *g, const GeRaster *r, uint32_t bytes, Sum *sum) {
    if (!r->primitive || bytes != g->texture_bytes) return 0;
    ge_digest((const uint32_t *)r->texture, bytes/4, sum->sum);
    sum->known = 1;
    return g->texture_sum.known && !memcmp(g->texture_sum.sum, sum->sum, sizeof sum->sum);
}

/* Draws pixels of another buffer that has the same bytes of video memory in a
 * format or a stride of its own, as they are when read in the target's: what
 * going through guest memory gives, without a wait for the GPU. */
static int recast(GeGxm *g, const GeVertex *vertices, uint32_t count, const GeRaster *r) {
    static const char *const names[RECAST] = {"uTarget", "uSource", "uCut", "uPlace", "uShift", "uValues", "uTimes", "uAgain", "uLeast"};
    /* How each format stores a pixel (vram.rs encode and decode). */
    static const struct { float cut[4], place[4], shift[4], values[4], times[4], again[4], least[4]; } formats[4] = {
        {{1/8.0f,1/4.0f,1/8.0f,0}, {1,32,2048,0}, {1,1/32.0f,1/2048.0f,0}, {32,64,32,1}, {8,4,8,0}, {1/4.0f,1/16.0f,1/4.0f,0}, {0,0,0,255}},
        {{1/8.0f,1/8.0f,1/8.0f,1/128.0f}, {1,32,1024,32768}, {1,1/32.0f,1/1024.0f,1/32768.0f}, {32,32,32,2}, {8,8,8,255}, {1/4.0f,1/4.0f,1/4.0f,0}, {0}},
        {{1/16.0f,1/16.0f,1/16.0f,1/16.0f}, {1,16,256,4096}, {1,1/16.0f,1/256.0f,1/4096.0f}, {16,16,16,16}, {17,17,17,17}, {0}, {0}},
        {{0}, {0}, {0}, {1,1,1,1}, {0}, {0}, {0}},
    };
    SceGxmContext *ctx = g->ctx;
    const Color *from = surfaces_color(&g->surfaces, &r->source);
    if (!from) return -24;
    const SceGxmProgram *program = (const SceGxmProgram *)recast_f;
    int rc = 0;
    if (!g->recast.fs) {
        if (!g->recast.id && ((rc = sceGxmProgramCheck(program)) || (rc = sceGxmShaderPatcherRegisterProgram(g->patch, program, &g->recast.id)))) return rc;
        for (unsigned i = 0; i < RECAST; ++i)
            if ((g->recast.slots[i] = float4_slot(program, names[i], 1)) < 0) return -5;
        g->recast.uniforms = (sceGxmProgramGetDefaultUniformBufferSize(program) + 15u) & ~15u;
        rc = sceGxmShaderPatcherCreateFragmentProgram(g->patch, g->recast.id, SCE_GXM_OUTPUT_REGISTER_FORMAT_UCHAR4,
            SCE_GXM_MULTISAMPLE_NONE, NULL, (const SceGxmProgram *)nativeres_texture_v, &g->recast.fs);
        if (rc) return rc;
    }
    uint32_t bytes = count*sizeof(*vertices), at = 0;
    rc = arena_alloc(g, bytes, 16, &at);
    if (rc > 0) {
        rc = begin(g, &r->target);
        if (!rc) rc = arena_alloc(g, bytes, 16, &at);
    }
    if (rc) return rc > 0 ? -6 : rc;
    memcpy(g->arena + at, vertices, bytes);
    g->work.vertex_bytes += bytes;
    ++g->work.draws;
    ++g->work.loads;
    /* What is known of the target from here on. */
    if (g->drawn && r->target.format) memset(g->drawn->same, 0, sizeof g->drawn->same);
    if (g->aside.valid && same_buffer(&g->aside.of, &r->target)) {
        g->aside.valid = g->aside.full = 0;
        g->aside.cached_flush = 0;
        g->aside.cached_bands = 0;
    }
    join(g->over, g->covers);
    /* Nothing of the state another draw goes on from stays. */
    context(g, g->scale);
    sceGxmSetFrontDepthFunc(ctx, SCE_GXM_DEPTH_FUNC_ALWAYS);
    sceGxmSetFrontDepthWriteEnable(ctx, SCE_GXM_DEPTH_WRITE_DISABLED);
    sceGxmSetVertexProgram(ctx, g->vs[1]);
    sceGxmSetFragmentProgram(ctx, g->recast.fs);
    unsigned width = from->is.stride*g->scale, height = from->is.height*g->scale;
    SceGxmTexture t;
    rc = sceGxmTextureInitLinearStrided(&t, sceGxmColorSurfaceGetData(&from->surface), SCE_GXM_TEXTURE_FORMAT_U8U8U8U8_ABGR, width, height, width*4);
    if (!rc) rc = sceGxmTextureSetMagFilter(&t, SCE_GXM_TEXTURE_FILTER_POINT);
    if (!rc) rc = sceGxmTextureSetUAddrMode(&t, SCE_GXM_TEXTURE_ADDR_CLAMP);
    if (!rc) rc = sceGxmTextureSetVAddrMode(&t, SCE_GXM_TEXTURE_ADDR_CLAMP);
    if (!rc) rc = sceGxmSetFragmentTexture(ctx, 0, &t);
    void *matrix = NULL, *f = NULL;
    if (!rc) rc = sceGxmReserveVertexDefaultUniformBuffer(ctx, &matrix);
    if (!rc) rc = sceGxmSetUniformDataF(matrix, g->wvp[1], 0, 16, projection);
    if (!rc) rc = sceGxmReserveFragmentDefaultUniformBuffer(ctx, &f);
    if (rc) return rc;
    g->ring.uniforms += g->recast.uniforms;
    if (g->recast.uniforms > g->ring.largest) g->ring.largest = g->recast.uniforms;
    float to_pixel = r->target.format == 3 ? 4 : 2, from_pixel = r->source.format == 3 ? 4 : 2;
    const float target[4] = {r->target.stride*to_pixel, to_pixel, (float)((int32_t)(r->target.address & 0x1fffff) - (int32_t)(r->source.address & 0x1fffff)), g->scale};
    const float source[4] = {r->source.stride*from_pixel, from_pixel, 1.0f/width, 1.0f/height};
    const float *values[RECAST] = {target, source, formats[r->source.format & 3].cut, formats[r->source.format & 3].place,
        formats[r->target.format & 3].shift, formats[r->target.format & 3].values, formats[r->target.format & 3].times,
        formats[r->target.format & 3].again, formats[r->target.format & 3].least};
    for (unsigned i = 0; i < RECAST; ++i) memcpy((float *)f + g->recast.slots[i], values[i], 16);
    rc = sceGxmSetVertexStream(ctx, 0, g->arena + at);
    if (rc) return rc;
    ++g->work.submits;
    ++g->ring.draws;
    return sceGxmDraw(ctx, SCE_GXM_PRIMITIVE_TRIANGLES, SCE_GXM_INDEX_FORMAT_U16, g->arena, count);
}

/* Gives up the quick programs once there is room for no more. A game goes
 * through more of them than one frame has, and draws that found no room would
 * have the longer program from then on. Nothing refers to them once the GPU is
 * done, for which this waits. */
static int quick_forget(GeGxm *g) {
    int rc = end(g);
    if (rc) return rc;
    for (unsigned i = 0; i < g->quick_count; ++i) {
        if (g->fs[QUICK + i]) sceGxmShaderPatcherReleaseFragmentProgram(g->patch, g->fs[QUICK + i]);
        g->fs[QUICK + i] = NULL;
    }
    g->quick_count = 0;
    return 0;
}
static int draw(void *p, const GeVertex *vertices, uint32_t count, const uint16_t *indices, uint32_t index_count, const GeRaster *r) {
    Submission *s = p;
    GeGxm *g = s->g;
    SceGxmContext *ctx = g->ctx;
    static const SceGxmDepthFunc depth[] = {
        SCE_GXM_DEPTH_FUNC_NEVER, SCE_GXM_DEPTH_FUNC_ALWAYS, SCE_GXM_DEPTH_FUNC_EQUAL,
        SCE_GXM_DEPTH_FUNC_NOT_EQUAL, SCE_GXM_DEPTH_FUNC_LESS, SCE_GXM_DEPTH_FUNC_LESS_EQUAL,
        SCE_GXM_DEPTH_FUNC_GREATER, SCE_GXM_DEPTH_FUNC_GREATER_EQUAL,
    };
    /* The stencil operation for a depth-rejected fragment, which never
     * reaches the fragment program: draw it first with the depth comparison
     * inverted, writing neither color nor depth, so exactly the fragments the
     * pass below rejects get that operation and the ones it keeps do not. */
    if (r->depth_fail) {
        static const uint8_t opposite[] = {1,0,3,2,7,6,5,4};
        GeRaster first = *r;
        first.depth_fail = 0;
        first.depth_func = opposite[r->depth_func & 7];
        first.depth_write = 0;
        first.color_write = 0;
        for (unsigned i = 0; i < 3; ++i) { first.write[i] = 1.0f; first.pixel[7][i] = 255.0f; }
        first.pixel[15][0] = (float)r->depth_fail;
        int rc = draw(p, vertices, count, indices, index_count, &first);
        if (rc) return rc;
    }
    const GeMesh *mesh = r->mesh;
    GeHeld *held_mesh = mesh ? g->queue.held_mesh : NULL;
    unsigned mesh_vs = 0;
    if (mesh) {
        /* Its corners are all the backend sees of it, which is enough for the
         * quick programs and the one that follows the GE, but not to tell what
         * a draw reads of the buffer it draws into. */
        if (!g->quick || r->shader != 3 || !index_count || !(indices || held_mesh) || (r->source.address && same_buffer(&r->source, &r->target))) return -5;
        int rc = mesh_program(g, mesh, &mesh_vs);
        if (rc) return rc;
    }
    /* This draw may need a new one. */
    if (g->quick_count == QUICK_COUNT) {
        int rc = quick_forget(g);
        if (rc) return rc;
    }
    covered(vertices, count, r, g->covers);
    /* (The two are the range of depths outside which a pixel is dropped.) */
    if (!r->depth_write || r->depth_test || r->pixel[5][3] + r->pixel[6][3] > 0.5f || !solid(vertices, count, r, g->buried))
        memcpy(g->buried, nowhere, sizeof nowhere);
    /* The scene follows the buffer the draw draws into. */
    g->need = r->depth_write ? WRITTEN : r->depth_test ? TESTED : 0;
    g->late = g->open && g->need > g->has && same_buffer(&g->target, &r->target)
        && g->target.depth == r->target.depth && g->target.depth_stride == r->target.depth_stride;
    if (!g->open || g->late || !same_buffer(&g->target, &r->target)
        || overlap(g->covers, g->taken) || g->target.depth != r->target.depth || g->target.depth_stride != r->target.depth_stride) {
        int rc = begin(g, &r->target);
        if (rc) return rc;
        /* Nothing is drawn in it yet: what this draw reads of its own buffer
         * is what earlier scenes left. */
        memcpy(g->over, nowhere, sizeof nowhere);
    }
    /* A batch that waits and this draw each take uniforms once at most. The
     * earlier scene's share is only free again once that scene is done. */
    {
        uint32_t uniform = g->ring.uniforms + 2*g->ring.largest, draws = g->ring.draws + 2;
        int rc = 0;
        while (!rc && g->seg_count && (uniform + g->ring.before_uniforms > g->ring.most_uniforms
            || draws + g->ring.before_draws > g->ring.most_draws))
            rc = wait_earlier(g, g->seg_count - 1, &g->work.rings_us);
        if (!rc && (uniform > g->ring.most_uniforms || draws > g->ring.most_draws)) rc = begin(g, &r->target);
        if (rc) return rc;
    }
    if (r->shader == 5) return count > INDEX_COUNT ? -47 : recast(g, vertices, count, r);
    if (g->bare && (r->depth_test || r->depth_write)) return -27;
    if (g->pass && g->pass->now < g->need) g->pass->now = g->need;
    g->depth_tests += !!r->depth_test;
    if (r->depth_write) {
        const float part[4] = {r->scissor[0], r->scissor[1], r->scissor[2] + 1.0f, r->scissor[3] + 1.0f};
        float *w = g->deep->written;
        if (w[0] < w[2]) join(w, part); else memcpy(w, part, sizeof part);
        ++g->depth_writes;
    }
    uint32_t bytes = held_mesh ? 0 : mesh ? mesh->bytes : count * sizeof(*vertices);
    if (count > INDEX_COUNT || (indices && !mesh && index_count > INDEX_COUNT)) return -47;
    ++g->work.draws;
    if (mesh) ++g->work.meshes;
    if (!r->primitive) ++g->work.loads;
    unsigned advanced=r->shader==1 || r->shader==3;
    unsigned depth_load=r->shader==4;
    /* Both programs that evaluate the GE's planes need the pixel's position,
     * which only pixel_v.cg hands them. */
    unsigned planes=r->shader==2 && r->color_write;
    unsigned textured = (r->texture || r->source.address) && (r->color_write || advanced || depth_load);
    /* What has been drawn into the open scene is not in memory to be sampled
     * until the scene ends. */
    const Color *aside = NULL;
    if (g->aside.primitive != r->primitive) {
        join(g->aside.drawn, g->aside.now);
        memcpy(g->aside.now, nowhere, sizeof nowhere);
        g->aside.primitive = r->primitive;
    }
    int own = r->source.address && same_buffer(&r->source, &r->target);
    if (own && r->apart) {
        /* What earlier scenes drew lies in memory as it will stay. */
        float part[4];
        sampled(vertices, count, r, part);
        if (overlap(part, g->over)) {
            int rc = split(g);
            if (!rc) rc = begin(g, &r->target);
            if (rc) return rc;
        }
        /* Nor does this scene draw over it before all tiles have read it. */
        join(g->taken, part);
        g->aside.cached_flush = 0;
        g->aside.cached_bands = 0;
    } else if (own) {
        /* Within a primitive the copy stays as it is, as the GE's texture
         * cache does: only what earlier ones have drawn since calls for a new
         * one. A mesh may sample its buffer ten thousand times. A source that
         * fits in the 8 KiB cache fills 8-row bands lazily on first read and
         * keeps them until TEXFLUSH (0xcb). */
        if (r->texture_flush) {
            uint64_t needed;
            sampled_bands(vertices, count, r, &needed);
            int same_cache = g->aside.valid && g->surfaces.shade.bytes && same_buffer(&g->aside.of, &r->target)
                && g->aside.of.height >= r->source.height && g->aside.cached_flush == r->texture_flush
                && g->aside.row == r->source_row && g->aside.column == r->source_column
                && g->aside.width == r->texture_width && g->aside.height == r->texture_height;
            if (!same_cache) g->aside.cached_bands = 0;
            uint64_t missing = needed & ~g->aside.cached_bands;
            if (missing) {
                uint32_t b = 0;
                int keep = same_cache;
                while (b < 64) {
                    if (!((missing >> b) & 1ULL)) { ++b; continue; }
                    uint32_t b0 = b;
                    while (b < 64 && ((missing >> b) & 1ULL)) ++b;
                    int rc = copy_aside_rows(g, &r->source, r->source_row + b0*8, r->source_row + b*8, keep);
                    if (rc) return rc;
                    keep = 1;
                }
                int rc = begin(g, &r->target);
                if (rc) return rc;
            }
            g->aside.cached_flush = r->texture_flush;
            g->aside.row = r->source_row;
            g->aside.column = r->source_column;
            g->aside.width = r->texture_width;
            g->aside.height = r->texture_height;
            g->aside.cached_bands |= needed;
        } else {
            float part[4];
            const float *drawn = g->aside.drawn;
            sampled(vertices, count, r, part);
            int clean = part[0] >= drawn[2] || part[2] <= drawn[0] || part[1] >= drawn[3] || part[3] <= drawn[1];
            int usable = g->aside.valid && g->aside.full && g->surfaces.shade.bytes && same_buffer(&g->aside.of, &r->target)
                && g->aside.of.height >= r->source.height && clean;
            if (!usable) {
                /* All of it: this draw may cover fewer rows than it samples. */
                int rc = copy_aside(g, &r->source);
                if (!rc) rc = begin(g, &r->target);
                if (rc) return rc;
            }
            g->aside.cached_flush = 0;
            g->aside.cached_bands = 0;
        }
        aside = &g->surfaces.shade;
    } else if (textured) {
        g->aside.cached_flush = 0;
        g->aside.cached_bands = 0;
    }
    /* color_write describes the simple full-RGB path, not whether the
     * generic shader changes any framebuffer bytes. A partially masked RGB
     * draw or a stencil-only pass still changes what a later texture reads. */
    if (g->aside.valid && same_buffer(&g->aside.of, &r->target) &&
        (r->color_write || (r->shader == 3 && (r->pixel[7][0] < 255 || r->pixel[7][1] < 255 ||
         r->pixel[7][2] < 255 || r->pixel[7][3] < 255)))) {
        float part[4];
        /* Pixels brought in from memory were never in the copy. */
        if (!r->primitive) { g->aside.valid = 0; g->aside.full = 0; g->aside.cached_flush = 0; g->aside.cached_bands = 0; }
        covered(vertices, count, r, part);
        join(g->aside.now, part);
    }
    join(g->over, g->covers);
    if (g->drawn) follow_alpha(g->drawn, vertices, count, r);
    Texture *kept = NULL;
    const void *kept_texels = NULL, *palette = NULL;
    if (textured && !r->source.address && r->texture_kept && g->kept.memory) {
        int rc = keep(g, r, &kept);
        if (!rc && !g->open) rc = begin(g, &r->target);
        if (rc) return rc;
        kept_texels = palette = g->kept.memory + kept->at;
        if (r->palette) kept_texels = (const uint8_t *)palette + PALETTE_BYTES;
        else palette = NULL;
        kept->used = g->sequence + 1;
    }
    /* Try safe cross-PRIM batching for fast opaque non-feedback 3-vertex
     * triangles. Checked before arena_alloc so flushing a previous batch never
     * invalidates a newly allocated texture or drains mid-draw. */
    unsigned fast_opaque_cached = 0;
    unsigned fast_writes_depth = 0;
    if (!g->quick && !indices && count == 3 && r->shader == 3 && !r->depth_fail && !r->source.address && r->texture
        && !(g->aside.valid && same_buffer(&g->aside.of, &r->target))) {
        fast_opaque_cached = is_fast_opaque(vertices, count, r) ? 2u : 1u;
    }
    if (fast_opaque_cached == 2u) {
        fast_writes_depth = slopes(vertices, count, r);
        unsigned writes_depth = fast_writes_depth;
        unsigned is_lin = writes_depth && r->pixel[1][0] == 0.0f && r->pixel[1][3] == 1.0f
            && r->pixel[0][3] != 0.0f && r->pixel[23][0] == 1.0f && r->pixel[23][1] == 1.0f && r->pixel[23][3] == 0.0f;
#if !ENABLE_LIN_BATCH
        if (!is_lin)
#endif
        {
        unsigned bfrag = is_lin ? 19u : (writes_depth ? 18u : 17u);
        unsigned bpvecs = is_lin ? 7u : 8u;
        unsigned bdepth_func = r->depth_test ? depth[r->depth_func] : SCE_GXM_DEPTH_FUNC_ALWAYS;
        unsigned bdepth_write = r->depth_write ? SCE_GXM_DEPTH_WRITE_ENABLED : SCE_GXM_DEPTH_WRITE_DISABLED;
        unsigned btw = r->texture_width, bth = r->texture_height;
        unsigned bnarrow = btw < 8;
        uint32_t btex_size = (bnarrow ? 8 : btw) * bth * 4u;
        unsigned btex_known = r->texture == g->last_texture
            && r->texture_serial && r->texture_serial == g->last_serial && btex_size == g->texture_bytes;
        Sum bsum = {.known = 0};
        unsigned btex_upload = !kept && !btex_known && (bnarrow || !uploaded(g, r, btex_size, &bsum));
        float bsize_w = r->texture_levels == 1 ? r->pixel[0][0] : (float)btw;
        float bsize_h = r->texture_levels == 1 ? r->pixel[0][1] : (float)bth;
        float bsize_info[4] = {bsize_w, bsize_h, r->pixel[0][2], r->pixel[0][3]};
        float btex_mode[4];
        if (is_lin) {
            btex_mode[0] = 1.0f / bsize_w;
            btex_mode[1] = 1.0f / bsize_h;
            btex_mode[2] = r->pixel[1][2] * (1.0f / 256.0f);
            btex_mode[3] = 0.0f;
        } else {
            memcpy(btex_mode, r->pixel[1], sizeof btex_mode);
        }
        const void *btexels = kept ? kept_texels : g->arena + g->texture_offset;

        int can_append = g->batch.count > 0 && g->batch.count < BATCH_MAX_TRIS && !btex_upload
            && g->batch.fragment == bfrag
            && g->batch.depth_func == bdepth_func
            && g->batch.depth_write == bdepth_write
            && memcmp(g->batch.scissor, r->scissor, sizeof r->scissor) == 0
            && g->batch.texels == btexels
            && g->batch.texture_width == btw
            && g->batch.texture_height == bth
            && g->batch.texture_wrap == r->texture_wrap
            && memcmp(g->batch.size_info, bsize_info, sizeof bsize_info) == 0
            && memcmp(g->batch.tex_mode, btex_mode, sizeof btex_mode) == 0
            && (bfrag == 19u || memcmp(g->batch.uv_lod, r->pixel[23], sizeof bsize_info) == 0);
        if (can_append) {
            uint32_t nc = g->batch.count + 1u;
            uint32_t need = ((nc * 3u * (uint32_t)sizeof(GeVertex) + 15u) & ~15u) + nc * bpvecs * 16u;
            if (!arena_can_fit(g, need, 16)) {
                int frc = flush_batch(g);
                if (frc) return frc;
                can_append = 0;
            }
        }
        if (!can_append) {
            int frc = flush_batch(g);
            if (frc) return frc;
            if (btex_upload) {
                uint32_t toff = 0;
                uint32_t tneed = (btex_size + 15u) & ~15u;
                int a_rc = arena_alloc(g, tneed, 16, &toff);
                if (a_rc > 0) {
                    int brc = begin(g, &r->target);
                    if (brc) return brc;
                    a_rc = arena_alloc(g, tneed, 16, &toff);
                }
                if (a_rc != 0) return a_rc > 0 ? -6 : a_rc;
                if (bnarrow) for (unsigned y = 0; y < bth; ++y)
                    memcpy(g->arena + toff + y*32, (const uint32_t *)r->texture + y*btw, btw*4);
                else memcpy(g->arena + toff, r->texture, btex_size);
                g->texture_offset = toff;
                g->texture_bytes = btex_size;
                g->texture_sum = bsum;
                g->work.texture_bytes += btex_size;
                btexels = g->arena + toff;
            }
            if (!kept) { g->last_texture = r->texture; g->last_serial = r->texture_serial; }
            uint32_t need1 = ((3u * (uint32_t)sizeof(GeVertex) + 15u) & ~15u) + bpvecs * 16u;
            if (arena_can_fit(g, need1, 16)) {
                g->batch.fragment = bfrag;
                g->batch.plane_vecs = bpvecs;
                g->batch.depth_func = bdepth_func;
                g->batch.depth_write = bdepth_write;
                memcpy(g->batch.scissor, r->scissor, sizeof r->scissor);
                g->batch.texels = btexels;
                g->batch.palette = palette;
                g->batch.texture_width = btw;
                g->batch.texture_height = bth;
                g->batch.texture_wrap = r->texture_wrap;
                memcpy(g->batch.size_info, bsize_info, sizeof bsize_info);
                memcpy(g->batch.tex_mode, btex_mode, sizeof btex_mode);
                memcpy(g->batch.uv_lod, r->pixel[23], sizeof bsize_info);
                can_append = 1;
            }
        }
        if (can_append) {
            if (kept) kept->used = g->sequence + 1;
            uint32_t idx = g->batch.count++;
            float fidx = is_lin ? (float)(idx * 7u) : (float)idx;
            GeVertex *dst = &g->batch.verts[idx * 3u];
            for (unsigned i = 0; i < 3; ++i) { dst[i] = vertices[i]; dst[i].fog = fidx; }
            float (*pl)[4] = &g->batch.planes[idx * bpvecs];
            memcpy(pl[0], r->pixel[19], 16);
            memcpy(pl[1], r->pixel[20], 16);
            memcpy(pl[2], r->pixel[21], 16);
            memcpy(pl[3], r->pixel[22], 16);
            if (is_lin) {
                pl[4][0] = r->pixel[27][0]; pl[4][1] = r->pixel[27][1]; pl[4][2] = r->pixel[27][2]; pl[4][3] = r->pixel[25][0];
                pl[5][0] = r->pixel[28][0]; pl[5][1] = r->pixel[28][1]; pl[5][2] = r->pixel[28][2]; pl[5][3] = r->pixel[25][1];
                pl[6][0] = r->pixel[25][2]; pl[6][1] = r->pixel[26][0]; pl[6][2] = r->pixel[26][1]; pl[6][3] = r->pixel[26][2];
            } else {
                memcpy(pl[4], r->pixel[27], 16);
                memcpy(pl[5], r->pixel[28], 16);
                memcpy(pl[6], r->pixel[25], 16);
                memcpy(pl[7], r->pixel[26], 16);
            }
            return 0;
        }
        }
    }
    if (g->batch.count) {
        int frc = flush_batch(g);
        if (frc) return frc;
    }
    /* Reserve vertices and (if needed) texture atomically AFTER any copy_aside
     * scene break so splitting the scene on arena overflow cannot invalidate
     * voff or leave the draw half-committed. */
    unsigned tex_width = textured ? r->texture_width : 8;
    unsigned tex_height = textured ? r->texture_height : 1;
    unsigned tex_narrow = textured && !r->source.address && tex_width < 8;
    uint32_t tex_size = (!kept && !r->source.address && (textured || advanced))
        ? (tex_narrow ? 8 : tex_width) * tex_height * 4u : 0;
    unsigned tex_known = !r->source.address && textured && r->texture == g->last_texture
        && r->texture_serial && r->texture_serial == g->last_serial && tex_size == g->texture_bytes;
    Sum sum = {.known = 0};
    unsigned tex_upload = tex_size && !tex_known && (!textured || tex_narrow || !uploaded(g, r, tex_size, &sum));
    uint32_t vbytes = (bytes + 15u) & ~15u;
    /* A draw's own indices lie behind its vertices. */
    uint32_t indices_at = vbytes;
    if (indices && !held_mesh) vbytes += (index_count*2u + 15u) & ~15u;
    /* And a mesh's uniforms behind those. */
    uint32_t uniforms_at = vbytes;
    if (mesh) vbytes += mesh->vectors*16u;
    uint32_t total = vbytes + (tex_upload ? ((tex_size + 15u) & ~15u) : 0);
    uint32_t voff = 0;
    {
        int a_rc = arena_alloc(g, total, 16, &voff);
        if (a_rc > 0) {
            int rc = begin(g, &r->target);
            if (rc) return rc;
            tex_upload = tex_size != 0;
            total = vbytes + (tex_upload ? ((tex_size + 15u) & ~15u) : 0);
            a_rc = arena_alloc(g, total, 16, &voff);
            if (a_rc != 0) return a_rc > 0 ? -6 : a_rc;
        } else if (a_rc < 0) return a_rc;
    }
    if (kept) kept->used = g->sequence + 1;
    if (held_mesh) held_mesh->used = g->sequence + 1;
    void *start = g->arena + voff;
    g->work.vertex_bytes += vbytes;
    if (tex_upload) g->work.texture_bytes += tex_size;
    /* A draw that samples the buffer it draws into reads the pixels the
     * backend has drawn, which are the target's own resolution rather than
     * the PSP's: the texture is that much bigger, and so is every size the
     * fragment program measures its texels with. Texture coordinates reach
     * it already divided by the texture's size, so they do not change. */
    unsigned feedback = r->source.address ? g->scale : 0;
    const void *order = g->arena, *stream = start;
    if (held_mesh) {
        stream = g->meshes.memory + held_mesh->at;
        order = (const uint8_t *)stream + ((mesh->bytes + 15u) & ~15u) + mesh->first*2u;
    } else memcpy(start, mesh ? (const void *)mesh->vertices : vertices, bytes);
    if (indices && !held_mesh) {
        order = (uint8_t *)start + indices_at;
        memcpy((uint8_t *)start + indices_at, indices, index_count*2u);
    }
    if ((advanced || planes) && r->shader != 3 && (r->texture_func&7) == 3)
        for (uint32_t i = 0; i < count; ++i) ((GeVertex *)start)[i].rgba = 0xffffffffu;
    unsigned vs = mesh ? MESH + mesh_vs : r->shader==3 || planes ? 3 : advanced ? 2 : textured;
    unsigned fragment = advanced ? 4+r->frame_read : r->frame_read ? 3 : !r->color_write ? 0 : textured ? 2 : 1;
    if (planes) fragment=6;
    unsigned fast_opaque = 0;
    Quick quick = {.linear = 0};
    /* Every draw of a quick frame has the depth GXM interpolates, so that they
     * agree on a surface drawn twice. */
    unsigned quick_fragment = 0;
    if (g->quick && r->shader==3) {
        if (quick_texture(vertices, count, r, &quick)) {
            unsigned sampled = quick.program;
            quick.sampling = quick.linear;
            if (sampled && kept && kept->size > kept_size(r) && r->pixel[23][2] < -1)
                kept_texels = g->kept.memory + kept->at + kept_size(r) + quick_levels(r, &quick)*(palette ? 1 : 4);
            if (quick_state(g, vertices, count, r, &quick)) {
                if (g->drawn) whole_colour(g->drawn, r, &quick);
                quick_short(vertices, count, r, start, &quick);
                quick_fragment = quick_program(g, &quick);
            } else if (read_state(r, &quick)) quick_fragment = quick_program(g, &quick);
            fragment = quick_fragment ? quick_fragment : ANY + sampled;
        } else {
            quick.linear = quick.height = quick.sampling = 0;
            fragment = r->pixel[23][1]<0 ? 10 : 7;
        }
    } else if (r->shader==3) {
        unsigned writes_depth = (fast_opaque_cached == 2u) ? fast_writes_depth : (unsigned)slopes(vertices, count, r);
        fast_opaque = fast_opaque_cached ? (fast_opaque_cached == 2u) : is_fast_opaque(vertices, count, r);
        if (fast_opaque) {
            if (writes_depth && !r->source.address && r->pixel[1][0] == 0.0f && r->pixel[1][3] == 1.0f
                && r->pixel[0][3] != 0.0f && r->pixel[23][0] == 1.0f && r->pixel[23][1] == 1.0f && r->pixel[23][3] == 0.0f) {
                fragment = 16;
            } else {
                fragment = writes_depth ? 15 : 14;
            }
        }
        else fragment=r->pixel[23][1]<0 ? 10+writes_depth : writes_depth ? 9 : 7;
    }
    if (depth_load) fragment=12;
    unsigned generic = r->shader==3;
    void *f = NULL;
    /* The GE's scissor, which it applies to every primitive: inclusive, in
     * PSP pixels, so each end scales with the target. */
    unsigned held = g->state.held;
    unsigned depth_func = r->depth_test ? depth[r->depth_func] : SCE_GXM_DEPTH_FUNC_ALWAYS;
    unsigned depth_write = r->depth_write ? SCE_GXM_DEPTH_WRITE_ENABLED : SCE_GXM_DEPTH_WRITE_DISABLED;
    if (!held || differ(g->state.scissor, r->scissor, sizeof g->state.scissor)) {
        /* A console clips whole tiles of 32 pixels and the fragment program
         * cuts the rest, so the end is given as its tile's last pixel. Vita3K
         * 4691 leaves out a tile whose first pixel is the end. */
        sceGxmSetRegionClip(ctx, SCE_GXM_REGION_CLIP_OUTSIDE, r->scissor[0]*g->scale, r->scissor[1]*g->scale,
            ((r->scissor[2]+1)*g->scale - 1) | 31, ((r->scissor[3]+1)*g->scale - 1) | 31);
        memcpy(g->state.scissor, r->scissor, sizeof g->state.scissor);
    }
    if (!held || g->state.depth_func != depth_func) {
        sceGxmSetFrontDepthFunc(ctx, depth_func);
        g->state.depth_func = depth_func;
    }
    if (!held || g->state.depth_write != depth_write) {
        sceGxmSetFrontDepthWriteEnable(ctx, depth_write);
        g->state.depth_write = depth_write;
    }
    if (!held || g->state.vs != vs) {
        sceGxmSetVertexProgram(ctx, mesh ? g->mesh.vs[mesh_vs] : g->vs[vs]);
        g->state.vs = vs;
        g->state.wvp_set = 0;
    }
    unsigned cull = mesh ? mesh->cull : 0;
    if (g->state.cull != cull) {
        sceGxmSetCullMode(ctx, cull == 1 ? SCE_GXM_CULL_CW : cull ? SCE_GXM_CULL_CCW : SCE_GXM_CULL_NONE);
        g->state.cull = cull;
    }
    if (!held || g->state.fragment != fragment) {
        sceGxmSetFragmentProgram(ctx, g->fs[fragment]);
        g->state.fragment = fragment;
        /* The uniforms reserved for a program go with it: a console refuses
         * the next draw that counts on them, which Vita3K does not. */
        g->state.pixels = 0;
        g->state.batch_uniforms = 0;
    }
    g->state.held = 1;
    if (fragment==6) {
        float origin[]={r->planes[3][0],r->planes[3][1],16.0f/g->scale,r->planes[3][3]};
        float fog[]={r->fog_color&255,(r->fog_color>>8)&255,(r->fog_color>>16)&255,0};
        int rc=uniforms(g,fragment,&f);
        g->state.pixels=0;
        if (!rc && !g->state.vertex_buffer) {
            rc=sceGxmSetVertexUniformBuffer(ctx,1,g->arena+INDEX_BYTES);
            if (!rc) g->state.vertex_buffer=1;
        }
        for (unsigned i=0;i<5 && !rc;i++)
            rc=sceGxmSetUniformDataF(f,g->planes[i],0,4,i==4?fog:i==3?origin:r->planes[i]);
        if (rc) return rc;
    }
    if (fragment==3 || fragment==5) {
        unsigned eq = r->equation >> 8, src = r->equation & 15, dst = (r->equation >> 4) & 15;
        float coeff[2][4] = {{0}};
        /* uSource/uDestination order: source RGB, source A, destination RGB, destination A. */
        coeff[0][src < 2 ? 2 : src < 4 ? 1 : 3] = src & 1 ? -1 : 1;
        coeff[1][dst < 2 ? 0 : dst < 4 ? 1 : 3] = dst & 1 ? -1 : 1;
        float factors[4] = {src&1, dst&1, eq==2 ? -1 : 1, eq==1 ? -1 : 1};
        if (src==10) { memset(coeff[0],0,sizeof(coeff[0])); factors[0]=r->fixed_a!=0; }
        if (dst==10) { memset(coeff[1],0,sizeof(coeff[1])); factors[1]=r->fixed_b!=0; }
        float minmax[4] = {eq>=3,eq==4,0,0};
        float path[4] = {!r->blend ? 2 : r->equation==0x32 ? 0 : 3,0,0,0};
        const float *dynamic[] = {coeff[0],coeff[1],factors,minmax,path};
        int rc = uniforms(g, fragment, &f);
        if (rc) return rc;
        g->state.pixels=0;
        for (unsigned i = 0; i < sizeof(blend_state)/sizeof(blend_state[0]); ++i) if (g->blend_params[advanced][i]) {
            const float *value = i>=4 && i<=8 ? dynamic[i-4] : i==12 ? r->write :
                i>=13 ? r->stencil[i-13] : blend_state[i].value;
            rc = sceGxmSetUniformDataF(f, g->blend_params[advanced][i], 0, 4, value);
            if (rc) return rc;
        }
    }
    if (textured || advanced) {
        unsigned width = tex_width, height = tex_height;
        /* Mip levels arrive stacked in one texture (ge.rs decode_levels),
         * so the height already covers them all. */
        /* A linear texture's rows are whole multiples of eight texels; the
         * GE's narrowest are one, two and four, so those are padded. A
         * stride would say their width as well, but the console refuses to
         * repeat a texture that has one. */
        unsigned narrow = tex_narrow;
        uint32_t size = tex_size;
        /* Deduplicate the immutable GXM upload, not the guest memory read.
         * Guest writes and CLUT reloads remain visible on the next draw. */
        uint32_t offset = (!feedback && tex_upload) ? (voff + vbytes) : g->texture_offset;
        if (!feedback && tex_upload) {
            if (textured) {
                if (narrow) for (unsigned y = 0; y < height; ++y)
                    memcpy(g->arena + offset + y*32, (const uint32_t *)r->texture + y*width, width*4);
                else memcpy(g->arena + offset,r->texture,size);
                g->texture_offset = offset;
                g->texture_bytes = size;
                g->texture_sum = sum;
            } else memset(g->arena + offset,255,size);
        }
        if (textured && !feedback && !kept) { g->last_texture = r->texture; g->last_serial = r->texture_serial; }
        const void *texels = kept ? kept_texels : g->arena + offset;
        unsigned shown = quick.height ? quick.height : height;
        if (quick.width) width = quick.width;
        unsigned bound = !feedback && held && g->state.texels == texels
            && g->state.texture_width == width && g->state.texture_height == shown
            && g->state.texture_wrap == r->texture_wrap && g->state.sampling == quick.sampling;
        SceGxmTexture t;
        int rc = 0;
        if (!bound) {
        if (feedback) {
            /* The pixels are read where they lie, at the row and column of
             * the buffer the texture starts at. */
            const Color *color = aside ? aside : surfaces_color(&g->surfaces, &r->source);
            if (!color) return -24;
            const uint32_t *drawn = sceGxmColorSurfaceGetData(&color->surface);
            uint32_t pitch = color->is.stride*g->scale;
            rc = sceGxmTextureInitLinearStrided(&t,
                (uint32_t *)drawn + (uint64_t)r->source_row*feedback*pitch + r->source_column*feedback,
                SCE_GXM_TEXTURE_FORMAT_U8U8U8U8_ABGR, width*feedback, height*feedback, pitch*4);
            SceGxmTextureFilter filter = quick.linear ? SCE_GXM_TEXTURE_FILTER_LINEAR : SCE_GXM_TEXTURE_FILTER_POINT;
            /* A strided texture takes its minifying filter from the
             * magnifying one: the bits that would hold it are part of its
             * stride. The program repeats these itself. */
            if (!rc) rc = sceGxmTextureSetMagFilter(&t, filter);
            if (!rc) rc = sceGxmTextureSetUAddrMode(&t, SCE_GXM_TEXTURE_ADDR_CLAMP);
            if (!rc) rc = sceGxmTextureSetVAddrMode(&t, SCE_GXM_TEXTURE_ADDR_CLAMP);
            /* (All of its rows, without a stride: quick_texture.) */
            if (!rc && quick.repeats && pitch == width*feedback)
                rc = texture_init(&t, (const uint32_t *)drawn + (uint64_t)r->source_row*feedback*pitch, NULL,
                    width*feedback, height*feedback, r->texture_wrap, quick.linear);
        } else {
            rc = texture_init(&t, texels, palette, width, shown, r->texture_wrap, quick.linear);
            if (!rc && quick.mips > 1) {
                rc = sceGxmTextureSetMipmapCount(&t, quick.mips);
                if (!rc) rc = sceGxmTextureSetMinFilter(&t, r->filter & 1 ? SCE_GXM_TEXTURE_FILTER_LINEAR : SCE_GXM_TEXTURE_FILTER_POINT);
                if (!rc) rc = sceGxmTextureSetMipFilter(&t, r->filter & 2 ? SCE_GXM_TEXTURE_MIP_FILTER_ENABLED : SCE_GXM_TEXTURE_MIP_FILTER_DISABLED);
                if (!rc) rc = sceGxmTextureSetLodBias(&t, quick.bias);
            }
        }
        if (!rc) rc = sceGxmSetFragmentTexture(ctx, 0, &t);
        if (!rc) {
            g->state.texels = feedback ? NULL : texels;
            g->state.texture_width = width;
            g->state.texture_height = shown;
            g->state.texture_wrap = r->texture_wrap;
            g->state.sampling = quick.sampling;
            }
        }
        static const float white[] = {1,1,1,1};
        /* The GE integer path's uniforms are the only ones its draws write,
         * and they are compared below: nothing is reserved for them here. */
        if (!rc && !f && !generic && !depth_load) {
            rc = uniforms(g, fragment, &f);
            g->state.pixels = 0;
        }
        if (advanced) {
            float fog[]={r->fog_color&255,(r->fog_color>>8)&255,(r->fog_color>>16)&255,r->texture_func&65536?2:1};
            float bilinear=(r->filter&1);
            float scaled=feedback?(float)feedback:1.0f;
            float size_info[]={width*scaled,height*scaled,bilinear?8.0f:0.0f,bilinear};
            if (!rc && !g->state.vertex_buffer) {
                rc=sceGxmSetVertexUniformBuffer(ctx,1,g->arena+INDEX_BYTES);
                if (!rc) g->state.vertex_buffer=1;
            }
            unsigned j=r->frame_read;
            if (!generic) {
                if (!rc) rc=sceGxmSetUniformDataF(f,g->fog_scale[j],0,4,fog);
                static const float fix[]={1,0,0,0};
                if (!rc) rc=sceGxmSetUniformDataF(f,g->fix[j],0,4,fix);
                if (!rc) rc=sceGxmSetUniformDataF(f,g->tex_size[j],0,4,size_info);
                if (!rc && j) rc=sceGxmSetUniformDataF(f,g->alpha,0,4,r->alpha);
            }
        } else if (!rc && !depth_load) rc = sceGxmSetUniformDataF(f, g->tint, 0, 4, white);
        if (rc) return rc;
    }
    int rc = 0;
    if (!g->state.wvp_set) {
        void *uniform;
        rc = sceGxmReserveVertexDefaultUniformBuffer(ctx, &uniform);
        const SceGxmProgramParameter *wvp = mesh ? g->mesh.wvp[(g->mesh.keys[mesh_vs] & ~(1u << 31)) >> 20] : g->wvp[vs];
        if (!rc) rc = sceGxmSetUniformDataF(uniform, wvp, 0, 16, projection);
        if (!rc) g->state.wvp_set = 1;
        if (rc) return rc;
    }
    if (mesh) {
        memcpy((uint8_t *)start + uniforms_at, mesh->uniforms, mesh->vectors*16u);
        rc = sceGxmSetVertexUniformBuffer(ctx, 0, (uint8_t *)start + uniforms_at);
        if (rc) return rc;
    }
    if (quick_fragment) {
        if (!g->state.pixels || differ(g->state.quick, quick.uniforms, sizeof quick.uniforms)) {
            const int16_t *slots = g->quick_slots[quick.program];
            rc = f ? 0 : uniforms(g, fragment, &f);
            if (rc) return rc;
            for (unsigned i = 0; i < QUICK_UNIFORMS; ++i)
                if (slots[i] >= 0) memcpy((float *)f + slots[i], quick.uniforms[i], 16);
            memcpy(g->state.quick, quick.uniforms, sizeof quick.uniforms);
            g->state.pixels = 1;
        }
    } else if (generic) {
        unsigned factor = feedback ? feedback : 1;
        float size_w = (feedback || (textured && r->texture_levels == 1) ? r->pixel[0][0] : textured ? r->texture_width : 8) * factor;
        float size_h = (feedback || (textured && r->texture_levels == 1) ? r->pixel[0][1] : textured ? r->texture_height : 1) * factor;
        if (fast_opaque) {
            float size_info[4] = {size_w, size_h, r->pixel[0][2], r->pixel[0][3]};
            int rc = f ? 0 : uniforms(g, fragment, &f);
            if (fragment == 16) {
                if (size_w != g->last_size_w || size_h != g->last_size_h) {
                    g->last_size_w = size_w; g->last_size_h = size_h;
                    g->inv_size_w = 1.0f / size_w; g->inv_size_h = 1.0f / size_h;
                }
                float u_tri[9][4];
                u_tri[0][0] = size_w; u_tri[0][1] = size_h; u_tri[0][2] = r->pixel[0][2]; u_tri[0][3] = r->pixel[0][3];
                u_tri[1][0] = g->inv_size_w; u_tri[1][1] = g->inv_size_h; u_tri[1][2] = r->pixel[1][2] * (1.0f / 256.0f); u_tri[1][3] = 0.0f;
                memcpy(u_tri[2], r->pixel[19], 16);
                memcpy(u_tri[3], r->pixel[20], 16);
                memcpy(u_tri[4], r->pixel[21], 16);
                memcpy(u_tri[5], r->pixel[22], 16);
                u_tri[6][0] = r->pixel[27][0]; u_tri[6][1] = r->pixel[27][1]; u_tri[6][2] = r->pixel[27][2]; u_tri[6][3] = r->pixel[25][0];
                u_tri[7][0] = r->pixel[28][0]; u_tri[7][1] = r->pixel[28][1]; u_tri[7][2] = r->pixel[28][2]; u_tri[7][3] = r->pixel[25][1];
                u_tri[8][0] = r->pixel[25][2]; u_tri[8][1] = r->pixel[26][0]; u_tri[8][2] = r->pixel[26][1]; u_tri[8][3] = r->pixel[26][2];
                if (!rc) memcpy((float *)f + g->fast_lin_slot, u_tri, sizeof u_tri);
            } else {
                unsigned wd = fragment == 15;
                unsigned n = wd ? 11u : 9u;
                for (unsigned i = 0; i < n && !rc; ++i)
                    memcpy((float *)f + g->fast_slots[wd][i], i == 0 ? size_info : r->pixel[fast_pixel_index[i]], 16);
            }
            if (rc) return rc;
            g->state.pixels = 0;
        } else {
            float pixel[PIXEL][4];
            memcpy(pixel,r->pixel,sizeof(r->pixel));
            /* The region clip works by tiles of 32 pixels; the rest of the
             * scissor is the fragment program's. */
            for (unsigned i=0;i<4;i++) pixel[33][i]=r->scissor[i];
            pixel[12][1]=1.0f/g->scale;
            /* pixel_f.cg DROP, and whether failing the stencil test changes nothing. */
            pixel[17][3]=r->depth_func==4 || r->depth_func==5;
            pixel[15][3]=pixel[18][0]==0;
            pixel[0][0]=size_w;
            pixel[0][1]=size_h;
            if (fragment==ANY+1) pixel[23][1]=quick.uniforms[0][1];
            /* A draw that wants exactly the uniforms the last one wanted keeps
             * them: reserving a buffer means filling all of it again. */
            if (!g->state.pixels || differ(g->state.pixel,pixel,sizeof(pixel))) {
                int rc=f?0:uniforms(g,fragment,&f);
                const int16_t *slots=g->pixel_slots[fragment>=ANY ? fragment-ANY+4 : fragment>=10 ? fragment-8 : fragment==9];
                for (unsigned i=0;i<PIXEL && !rc;i++)
                    if (slots[i]>=0) memcpy((float *)f+slots[i],pixel[i],16);
                if (rc) return rc;
                memcpy(g->state.pixel,pixel,sizeof(pixel));
                g->state.pixels=1;
            }
        }
    }
    rc = sceGxmSetVertexStream(ctx, 0, stream);
    if (rc) return rc;
    ++g->work.submits;
    ++g->ring.draws;
    return sceGxmDraw(ctx, SCE_GXM_PRIMITIVE_TRIANGLES, SCE_GXM_INDEX_FORMAT_U16, order, indices || held_mesh ? index_count : count);
}

/* Makes the draws that wait up to `until`, on whichever thread that is. */
static void make_draws(GeGxm *g, uint32_t until) {
    uint32_t at = g->queue.made, from = g->clock ? g->clock() : 0;
    Submission s = {.g = g};
    while (at != until) {
        Queued *q = (Queued *)(g->queue.memory + at % g->queue.size);
        if (q->count != NO_DRAW && !g->queue.error) {
            const GeVertex *vertices = (const GeVertex *)(q + 1);
            const uint16_t *indices = (const uint16_t *)(vertices + q->count);
            g->queue.held = q->held;
            g->queue.held_mesh = q->held_mesh;
            int rc = draw(&s, vertices, q->count, q->index_count ? indices : NULL, q->index_count, &q->raster);
            g->queue.held = NULL;
            g->queue.held_mesh = NULL;
            if (rc) __atomic_store_n(&g->queue.error, rc, __ATOMIC_RELEASE);
        }
        at += q->bytes;
        __atomic_store_n(&g->queue.made, at, __ATOMIC_SEQ_CST);
        if (__atomic_load_n(&g->queue.waiting, __ATOMIC_SEQ_CST) && (int32_t)(at - g->queue.wanted) >= 0
            && __atomic_exchange_n(&g->queue.waiting, 0, __ATOMIC_SEQ_CST)) sceKernelSignalSema(g->queue.done, 1);
    }
    if (g->clock) g->work.draw_us += g->clock() - from;
}
/* The thread that makes them on a core of its own. Going to sleep and waking
 * up cost more than a small draw, so it is told of several at a time. */
static int draw_thread(unsigned bytes, void *argument) {
    GeGxm *g = *(GeGxm **)argument;
    (void)bytes;
    for (;;) {
        uint32_t told = __atomic_load_n(&g->queue.told, __ATOMIC_SEQ_CST);
        if (told != g->queue.made) {
            /* (Nobody else is in the backend until `made` gets there.) */
            g->queue.beside = 1;
            make_draws(g, told);
            continue;
        }
        if (__atomic_load_n(&g->queue.quit, __ATOMIC_SEQ_CST)) return 0;
        GeAhead *ahead = __atomic_load_n(&g->queue.ahead, __ATOMIC_ACQUIRE);
        if (ahead && ge_ahead_work(ahead)) continue;
        __atomic_store_n(&g->queue.asleep, 1, __ATOMIC_SEQ_CST);
        if ((__atomic_load_n(&g->queue.told, __ATOMIC_SEQ_CST) != g->queue.made || __atomic_load_n(&g->queue.quit, __ATOMIC_SEQ_CST))
            && __atomic_exchange_n(&g->queue.asleep, 0, __ATOMIC_SEQ_CST)) continue;
        sceKernelWaitSema(g->queue.more, 1, NULL);
    }
}
static void tell(GeGxm *g) {
    __atomic_store_n(&g->queue.told, g->queue.put, __ATOMIC_SEQ_CST);
    if (__atomic_exchange_n(&g->queue.asleep, 0, __ATOMIC_SEQ_CST)) sceKernelSignalSema(g->queue.more, 1);
}
/* Has it look through memory while it waits for draws. */
void ge_gxm_ahead(GeGxm *g, Ge *ge, GeRead read, void *user) {
    if (!g || !ge || !read || !g->queue.thread) return;
    ahead_ends(g);
    __atomic_store_n(&g->queue.ahead, ge_ahead_begin(ge, read, user), __ATOMIC_RELEASE);
    tell(g);
}
/* What it reads may go after this. */
static void ahead_ends(GeGxm *g) {
    GeAhead *ahead = g->queue.ahead;
    if (!ahead) return;
    while (ge_ahead_end(ahead)) sceKernelDelayThread(50);
    uint32_t counts[2];
    ge_ahead_counts(ahead, counts);
    g->work.ahead_found = counts[0];
    g->work.ahead_missed = counts[1];
    __atomic_store_n(&g->queue.ahead, NULL, __ATOMIC_RELEASE);
}
/* Has every draw put before `until` made. */
static void draws_made(GeGxm *g, uint32_t until) {
    if (!g->queue.thread) { make_draws(g, g->queue.put); return; }
    if (g->queue.told != g->queue.put) tell(g);
    uint32_t from = g->clock ? g->clock() : 0;
    while ((int32_t)(__atomic_load_n(&g->queue.made, __ATOMIC_SEQ_CST) - until) < 0) {
        g->queue.wanted = until;
        __atomic_store_n(&g->queue.waiting, 1, __ATOMIC_SEQ_CST);
        if ((int32_t)(__atomic_load_n(&g->queue.made, __ATOMIC_SEQ_CST) - until) >= 0
            && __atomic_exchange_n(&g->queue.waiting, 0, __ATOMIC_SEQ_CST)) break;
        sceKernelWaitSema(g->queue.done, 1, NULL);
    }
    if (g->clock) g->work.behind_us += g->clock() - from;
}
/* Whatever looks at what has been drawn, or makes room among it, comes after
 * the draws that wait. The first of them that failed says so from here on,
 * until the frame ends. */
static int drain(GeGxm *g) {
    if (__atomic_load_n(&g->queue.made, __ATOMIC_ACQUIRE) != g->queue.put) draws_made(g, g->queue.put);
    g->queue.beside = 0;
    return __atomic_load_n(&g->queue.error, __ATOMIC_ACQUIRE);
}
/* The place of a mesh that has a name, where its bytes are put if they are not
 * there yet: NULL if it has to go the way of every other. Only what no draw of
 * this frame or the last one has used makes room, so none that waits is
 * touched. */
static GeHeld *keep_mesh(GeGxm *g, uint32_t serial, const uint8_t *vertices, uint32_t bytes, const uint16_t *indices, uint32_t index_count) {
    if (!serial || !g->meshes.room) return NULL;
    GeHeld *held = ge_room_find(g->meshes.room, serial);
    if (held) return held;
    uint32_t indices_at = (bytes + 15u) & ~15u, size = indices_at + index_count*2u;
    if (!vertices || !indices || size > g->meshes.bytes/8
        || ge_room_take(g->meshes.room, serial, size, __atomic_load_n(g->completion, __ATOMIC_ACQUIRE), &held)) return NULL;
    uint8_t *to = g->meshes.memory + held->at;
    memcpy(to, vertices, bytes);
    memcpy(to + indices_at, indices, index_count*2u);
    g->meshes.put += size;
    return held;
}
static int mesh_keep(void *p, uint32_t serial, const uint8_t *vertices, uint32_t bytes, const uint16_t *indices, uint32_t index_count) {
    return keep_mesh(((Submission *)p)->g, serial, vertices, bytes, indices, index_count) != NULL;
}
static int queued_draw(void *p, const GeVertex *vertices, uint32_t count, const uint16_t *indices, uint32_t index_count, const GeRaster *r) {
    GeGxm *g = ((Submission *)p)->g;
    const GeMesh *m = r->mesh;
    int error = __atomic_load_n(&g->queue.error, __ATOMIC_ACQUIRE);
    if (error) return error;
#ifdef GE_TEST_SERIALS
    /* For tests: every mesh is kept, under a digest of its bytes. */
    GeMesh named;
    if (m) {
        uint32_t sum[4], more[4];
        ge_digest((const uint32_t *)m->vertices, m->bytes/4, sum);
        ge_digest((const uint32_t *)indices, index_count/2, more);
        named = *m;
        named.serial = (sum[0] ^ sum[1]*3 ^ sum[2]*5 ^ sum[3]*7 ^ more[0]*11 ^ more[1]*13 ^ more[2]*17 ^ more[3]*19 ^ m->bytes << 8 ^ index_count) | 1;
        m = &named;
    }
#endif
    uint32_t put = g->meshes.put;
    GeHeld *held_mesh = m ? keep_mesh(g, m->serial, m->vertices, m->bytes, indices, index_count) : NULL;
    if (m && !held_mesh && (!m->vertices || !indices)) return -5;
    g->meshes.again += held_mesh && g->meshes.put == put;
    uint32_t vertex_bytes = count*sizeof *vertices, index_bytes = indices && !held_mesh ? (index_count*2u + 15u) & ~15u : 0;
    uint32_t uniform_bytes = m ? m->vectors*16u : 0, mesh_bytes = m && !held_mesh ? (m->bytes + 15u) & ~15u : 0;
    unsigned keeps = r->texture && r->texture_kept && g->kept.memory;
    Texture *held = keeps ? ge_room_find(g->kept.room, r->texture_serial) : NULL;
    /* Texels are the front end's, and only for now: those that nobody keeps go
     * along, as what is loaded from guest memory does many times a frame. A
     * texture to keep is put in its place while the front end waits, which
     * looks for others there. */
    uint32_t texel_bytes = r->texture && !keeps ? r->texture_width*r->texture_height*4u : 0;
    uint32_t bytes = (sizeof(Queued) + vertex_bytes + index_bytes + uniform_bytes + mesh_bytes + texel_bytes + 15u) & ~15u;
    if (!g->queue.memory || !g->quick || bytes > g->queue.size/2 || (keeps && !held) || (texel_bytes && r->palette)) {
        int rc = drain(g);
        if (rc) return rc;
        uint32_t from = g->clock ? g->clock() : 0;
        g->queue.held_mesh = held_mesh;
        rc = draw(p, vertices, count, indices, index_count, r);
        g->queue.held_mesh = NULL;
        if (g->clock) g->work.draw_us += g->clock() - from;
        return rc;
    }
    /* In one piece: what is left of the end stays empty if it is too short. */
    uint32_t at = g->queue.put % g->queue.size, left = g->queue.size - at, skip = left < bytes ? left : 0;
    if (g->queue.put + skip + bytes - __atomic_load_n(&g->queue.made, __ATOMIC_ACQUIRE) > g->queue.size) {
        /* Not only just enough, or the next draw waits again. */
        uint32_t room = g->queue.put + skip + bytes - g->queue.size, spare = g->queue.size/4;
        draws_made(g, (int32_t)(g->queue.put - room) < (int32_t)spare ? g->queue.put : room + spare);
    }
    if (skip) {
        Queued *none = (Queued *)(g->queue.memory + at);
        none->bytes = skip;
        none->count = NO_DRAW;
        g->queue.put += skip;
        at = 0;
    }
    Queued *q = (Queued *)(g->queue.memory + at);
    q->bytes = bytes;
    q->count = count;
    q->index_count = indices || held_mesh ? index_count : 0;
    q->held = held;
    q->held_mesh = held_mesh;
    q->raster = *r;
    uint8_t *to = (uint8_t *)(q + 1);
    memcpy(to, vertices, vertex_bytes);
    to += vertex_bytes;
    if (index_bytes) memcpy(to, indices, index_count*2u);
    to += index_bytes;
    if (m) {
        q->mesh = *m;
        q->raster.mesh = &q->mesh;
        q->mesh.uniforms = (const float (*)[4])to;
        memcpy(to, m->uniforms, uniform_bytes);
        to += uniform_bytes;
        q->mesh.vertices = held_mesh ? NULL : to;
        if (!held_mesh) memcpy(to, m->vertices, m->bytes);
        to += mesh_bytes;
    }
    if (texel_bytes) {
        q->raster.texture = to;
        memcpy(to, r->texture, texel_bytes);
    }
    g->queue.put += bytes;
    if (g->queue.thread && g->queue.put - g->queue.told >= TELL_BYTES) tell(g);
    return 0;
}
/* Without a thread, or before it is given up. */
static void draw_thread_ends(GeGxm *g) {
    if (!g->queue.thread) return;
    ahead_ends(g);
    drain(g);
    __atomic_store_n(&g->queue.quit, 1, __ATOMIC_SEQ_CST);
    tell(g);
    sceKernelWaitThreadEnd(g->queue.thread, NULL, NULL);
    sceKernelDeleteThread(g->queue.thread);
    sceKernelDeleteSema(g->queue.more);
    sceKernelDeleteSema(g->queue.done);
    g->queue.thread = 0;
    g->queue.quit = 0;
    g->queue.asleep = 0;
}
int ge_gxm_set_thread(GeGxm *g, int cores, int priority, uint32_t queue_bytes) {
    if (!g || g->open) return -1;
    draw_thread_ends(g);
    if (!priority) return 0;
    if (!g->queue.memory) return -1;
    drain(g);
    if (queue_bytes > g->queue.size && !(queue_bytes & (queue_bytes - 1))) {
        /* A shorter one will do if there is no room. */
        uint8_t *memory = malloc(queue_bytes);
        if (memory) {
            free(g->queue.memory);
            g->queue.memory = memory;
            g->queue.size = queue_bytes;
            g->queue.put = g->queue.told = g->queue.made = 0;
        }
    }
    g->queue.told = g->queue.put;
    g->queue.more = sceKernelCreateSema("GeGxmMore", 0, 0, 1, NULL);
    g->queue.done = sceKernelCreateSema("GeGxmDone", 0, 0, 1, NULL);
    int thread = sceKernelCreateThread("GeGxmDraw", draw_thread, priority, 64*1024, 0, cores, NULL);
    int rc = g->queue.more < 0 ? g->queue.more : g->queue.done < 0 ? g->queue.done : thread < 0 ? thread : sceKernelStartThread(thread, sizeof g, &g);
    if (rc >= 0) { g->queue.thread = thread; return 0; }
    if (thread >= 0) sceKernelDeleteThread(thread);
    if (g->queue.more >= 0) sceKernelDeleteSema(g->queue.more);
    if (g->queue.done >= 0) sceKernelDeleteSema(g->queue.done);
    return rc;
}

int ge_gxm_run(GeGxm *g, Ge *ge, uint32_t stall, uint32_t budget, GeRead read, void *user) {
    return ge_gxm_run_memory(g, ge, stall, budget, read, NULL, user);
}
int ge_gxm_run_memory(GeGxm *g, Ge *ge, uint32_t stall, uint32_t budget, GeRead read, GeWrite write, void *user) {
    if (!g || !read) return -1;
    Submission s = {g, read, write, user};
    return ge_run_buffers(ge, stall, budget, read_guest, write ? write_guest : NULL, write ? calls(g) : NULL, queued_draw, &s);
}
int ge_gxm_show(GeGxm *g, Ge *ge, uint32_t address, uint32_t stride, uint32_t format, GeRead read, GeWrite write, void *user) {
    if (!g || !read || !write) return -1;
    Submission s = {g, read, write, user};
    return ge_show(ge, address, stride, format, read_guest, write_guest, calls(g), queued_draw, &s);
}
int ge_gxm_sync(GeGxm *g, Ge *ge, uint32_t address, uint32_t bytes, int writing, GeRead read, GeWrite write, void *user) {
    if (!g || !read || !write) return -1;
    Submission s = {g, read, write, user};
    return ge_sync(ge, address, bytes, writing, read_guest, write_guest, calls(g), &s);
}
