/* SPDX-License-Identifier: GPL-3.0-or-later */
#include "surfaces.h"
#include <string.h>

/* Scenes a frame may draw into buffers of one size, the most GXM takes: the
 * next one waits for the GPU. */
enum { ALIGN = 4096, SCENES = 8 };

/* The lowest place with this much room between what is already held. When
 * `clear` is set, a surface also avoids overlapping any previously used slot
 * unless it matches that slot's exact offset, byte size, dimensions and kind:
 * Vita3K 4691 keeps earlier surfaces cached by address and aliases new ones
 * that overlap them. */
static int find(const Surfaces *s, uint32_t bytes, uint32_t width, uint32_t height, uint32_t kind, int clear, uint32_t *at) {
    uint32_t from = 0;
    for (int moved = 1; moved;) {
        moved = 0;
        for (unsigned i = 0; i <= COLORS + DEPTHS; ++i) {
            const Color *c = i < COLORS ? &s->colors[i] : &s->shade;
            const Depth *d = i < COLORS || i == COLORS + DEPTHS ? NULL : &s->depths[i - COLORS];
            uint32_t start = d ? d->at : c->at, size = d ? d->bytes : c->bytes;
            if (size && from < start + size && start < from + bytes) { from = start + size; moved = 1; }
        }
        for (unsigned i = 0; clear && i < PLACES; ++i) {
            uint32_t start = s->places[i].at, size = s->places[i].bytes, end = start + size;
            if (!size) continue;
            if (from == start && size == bytes && s->places[i].width == width
                && s->places[i].height == height && s->places[i].kind == kind) continue;
            if (from < end && start < from + bytes) { from = end; moved = 1; }
        }
    }
    if (bytes > s->bytes || from > s->bytes - bytes) return 0;
    *at = from;
    return 1;
}
/* Reuses an exact freed slot of the same kind and dimensions, or claims a
 * disjoint one. Falls back to ignoring history only when memory is full. */
static int place_surface(Surfaces *s, uint32_t bytes, uint32_t width, uint32_t height, uint32_t kind, uint32_t *at) {
    if (!find(s, bytes, width, height, kind, 1, at) && !find(s, bytes, width, height, kind, 0, at)) return 0;
    uint32_t end = *at + bytes;
    for (unsigned i = 0; i < PLACES; ++i) {
        if (s->places[i].bytes && s->places[i].at == *at && s->places[i].bytes == bytes
            && s->places[i].width == width && s->places[i].height == height && s->places[i].kind == kind)
            return 1;
    }
    unsigned slot = PLACES;
    for (unsigned i = 0; i < PLACES; ++i) {
        uint32_t start = s->places[i].at, size = s->places[i].bytes;
        if (size && *at < start + size && start < end) s->places[i].bytes = 0;
        if (!s->places[i].bytes && slot == PLACES) slot = i;
    }
    if (slot == PLACES) { slot = s->place; s->place = (s->place + 1) % PLACES; }
    s->places[slot].at = *at;
    s->places[slot].bytes = bytes;
    s->places[slot].width = width;
    s->places[slot].height = height;
    s->places[slot].kind = kind;
    return 1;
}

static int same(const GeSurface *a, const GeSurface *b) {
    return a->address == b->address && a->stride == b->stride && a->format == b->format;
}

Color *surfaces_color(Surfaces *s, const GeSurface *want) {
    for (unsigned i = 0; i < COLORS; ++i)
        if (s->colors[i].bytes && same(&s->colors[i].is, want)) return &s->colors[i];
    return NULL;
}

Color *surfaces_color_by_address(Surfaces *s, uint32_t address) {
    uint32_t norm = address & 0x001FFFFFu;
    Color *best = NULL;
    for (unsigned i = 0; i < COLORS; ++i) {
        if (!s->colors[i].bytes) continue;
        if ((s->colors[i].is.address & 0x001FFFFFu) == norm) {
            if (!best || s->colors[i].is.height > best->is.height) best = &s->colors[i];
        }
    }
    return best;
}

/* A depth surface at least as large as the buffer drawn into. */
static int fits(const Depth *d, const Surfaces *s, const GeSurface *want) {
    return d->width >= want->stride*s->scale && d->height >= want->height*s->scale;
}
static unsigned depth_index(const Surfaces *s, const GeSurface *want) {
    unsigned i = 0;
    while (i < DEPTHS && !(s->depths[i].bytes && s->depths[i].address == want->depth
                           && s->depths[i].stride == want->depth_stride && fits(&s->depths[i], s, want))) ++i;
    return i;
}
int surfaces_depth_fits(const Surfaces *s, const GeSurface *want) { return depth_index(s, want) < DEPTHS; }
Depth *surfaces_depth(Surfaces *s, const GeSurface *want) {
    unsigned i = depth_index(s, want);
    if (i == DEPTHS) return NULL;
    s->depths[i].wanted = ++s->clock;
    return &s->depths[i];
}

const Depth *surfaces_depth_at(const Surfaces *s, uint32_t address, uint32_t stride) {
    for (unsigned i = 0; i < DEPTHS; ++i) {
        const Depth *d = &s->depths[i];
        if (d->bytes && !((d->address ^ address) & 0x1ffff0) && d->stride == stride) return d;
    }
    return NULL;
}

int surfaces_forget_depth(Surfaces *s, const GeSurface *of) {
    Depth *oldest = NULL;
    for (unsigned i = 0; i < DEPTHS; ++i) {
        Depth *d = &s->depths[i];
        if (!d->bytes || (of && (d->address != of->depth || d->stride != of->depth_stride))) continue;
        if (!oldest || d->wanted < oldest->wanted) oldest = d;
    }
    if (!oldest) return 0;
    oldest->bytes = 0;
    return 1;
}

static int add_depth(Surfaces *s, const GeSurface *want) {
    Depth *free_one = NULL;
    for (unsigned i = 0; i < DEPTHS; ++i) {
        Depth *d = &s->depths[i];
        /* One that was too small gives way to a larger one. */
        if (d->bytes && d->address == want->depth && d->stride == want->depth_stride) d->bytes = 0;
        if (!d->bytes && !free_one) free_one = d;
    }
    if (!free_one) return 1;
    uint32_t width = want->stride > want->depth_stride ? want->stride : want->depth_stride;
    uint32_t height = want->height > 272 || want->stride < 480 ? want->height : 272;
    width = (width*s->scale + 31) & ~31u;
    height = (height*s->scale + 31) & ~31u;
    uint32_t bytes = (width*height*4 + ALIGN-1) & ~(ALIGN-1u), at;
    if (!place_surface(s, bytes, width, height, 1, &at)) return 1;
    /* Not DF32M: its mask bit would be loaded from whatever the memory holds,
     * and a console then rejects every fragment. No stencil: the GE's is the
     * colour's alpha, and GXM's would be moved with every scene for nothing. */
    int rc = sceGxmDepthStencilSurfaceInit(&free_one->surface, SCE_GXM_DEPTH_STENCIL_FORMAT_DF32,
        SCE_GXM_DEPTH_STENCIL_SURFACE_TILED, width, s->memory + at, NULL);
    if (rc) return rc;
    /* What a scene begins with that does not load it (begin). */
    sceGxmDepthStencilSurfaceSetBackgroundDepth(&free_one->surface, 0.0f);
    /* Depth has to survive a frame's being split into several scenes. */
    sceGxmDepthStencilSurfaceSetForceStoreMode(&free_one->surface, SCE_GXM_DEPTH_STENCIL_FORCE_STORE_ENABLED);
    free_one->address = want->depth; free_one->stride = want->depth_stride;
    free_one->width = width; free_one->height = height; free_one->rows = 0;
    free_one->at = at; free_one->bytes = bytes;
    free_one->fresh = 1;
    memset(free_one->written, 0, sizeof free_one->written);
    free_one->wanted = ++s->clock;
    return 0;
}

static int make_color(Surfaces *s, Color *c, const GeSurface *want) {
    uint32_t width = want->stride*s->scale, height = want->height*s->scale, at;
    uint32_t bytes = (width*height*4 + ALIGN-1) & ~(ALIGN-1u);
    if (!place_surface(s, bytes, width, height, 0, &at)) return 1;
    int rc = sceGxmColorSurfaceInit(&c->surface, SCE_GXM_COLOR_FORMAT_A8B8G8R8, SCE_GXM_COLOR_SURFACE_LINEAR,
        SCE_GXM_COLOR_SURFACE_SCALE_NONE, SCE_GXM_OUTPUT_REGISTER_SIZE_32BIT, width, height, width, s->memory + at);
    if (rc) return rc;
    c->is = *want; c->at = at; c->bytes = bytes;
    memset(c->same, 0, sizeof c->same);
    return 0;
}
static int add_color(Surfaces *s, const GeSurface *want) {
    for (unsigned i = 0; i < COLORS; ++i) if (!s->colors[i].bytes) return make_color(s, &s->colors[i], want);
    return 1;
}
Color *surfaces_shade(Surfaces *s, const GeSurface *want) {
    Color *c = &s->shade;
    if (c->bytes && c->is.stride == want->stride && c->is.height >= want->height) return c;
    c->bytes = 0;
    return make_color(s, c, want) ? NULL : c;
}

int surfaces_reserve_shade(Surfaces *s, const GeSurface *of) {
    return !surfaces_shade(s, of);
}

int surfaces_reserve(Surfaces *s, const GeSurface *want) {
    if (!want->stride || want->stride > 1024 || !want->height || want->height > 1024) return -45;
    for (;;) {
        Color *c = surfaces_color(s, want);
        if (c && c->is.height < want->height) { c->bytes = 0; c = NULL; }
        int rc = c ? 0 : add_color(s, want);
        if (!rc && surfaces_deep(want) && !surfaces_depth(s, want)) rc = add_depth(s, want);
        if (rc != 1) return rc;
        /* The copy can be made again. */
        if (s->shade.bytes) { s->shade.bytes = 0; continue; }
        /* The rest is up to the caller: a later frame may count on any
         * pixels and any depth, so they have to be kept. */
        return 1;
    }
}

void surfaces_forget(Surfaces *s, const GeSurface *what) {
    Color *c = surfaces_color(s, what);
    if (c) c->bytes = 0;
}
void surfaces_forget_all(Surfaces *s) {
    for (unsigned i = 0; i < COLORS; ++i) s->colors[i].bytes = 0;
    s->shade.bytes = 0;
    for (unsigned i = 0; i < DEPTHS; ++i) s->depths[i].bytes = 0;
}

int surfaces_shape_exists(const Surfaces *s, uint32_t width, uint32_t height) {
    for (unsigned i = 0; i < SHAPES; ++i) {
        if (!s->shapes[i].target) return 1;
        if (s->shapes[i].width == width && s->shapes[i].height == height) return 1;
    }
    return 0;
}

SceGxmRenderTarget *surfaces_shape(Surfaces *s, uint32_t width, uint32_t height) {
    Shape *oldest = &s->shapes[0];
    for (unsigned i = 0; i < SHAPES; ++i) {
        Shape *shape = &s->shapes[i];
        if (shape->target && shape->width == width && shape->height == height) {
            shape->wanted = ++s->clock;
            return shape->target;
        }
        if (oldest->target && (!shape->target || shape->wanted < oldest->wanted)) oldest = shape;
    }
    if (oldest->target) sceGxmDestroyRenderTarget(oldest->target);
    memset(oldest, 0, sizeof *oldest);
    SceGxmRenderTargetParams params = {.width = width, .height = height, .scenesPerFrame = SCENES, .driverMemBlock = -1,
        .multisampleMode = SCE_GXM_MULTISAMPLE_NONE};
    if (sceGxmCreateRenderTarget(&params, &oldest->target)) { oldest->target = NULL; return NULL; }
    oldest->width = width; oldest->height = height; oldest->wanted = ++s->clock;
    return oldest->target;
}

void surfaces_drop_shapes(Surfaces *s) {
    for (unsigned i = 0; i < SHAPES; ++i) if (s->shapes[i].target) sceGxmDestroyRenderTarget(s->shapes[i].target);
    memset(s->shapes, 0, sizeof s->shapes);
}

void surfaces_destroy(Surfaces *s) {
    surfaces_drop_shapes(s);
    memset(s, 0, sizeof *s);
}
