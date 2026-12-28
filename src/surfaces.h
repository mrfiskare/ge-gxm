/* SPDX-License-Identifier: GPL-3.0-or-later */
/* The GXM surfaces behind the buffers the GE draws into, and their memory. */
#ifndef SURFACES_H
#define SURFACES_H
#include "ge_gxm.h"

enum { COLORS = 32, DEPTHS = 16, SHAPES = 16, PLACES = 128 };
/* Pixels of one buffer, at the resolution drawn. */
typedef struct {
    GeSurface is;
    uint32_t at, bytes;
    /* Every pixel in this part has the alpha next to it: left, top, right and
     * bottom in PSP pixels. Nothing if it is empty. */
    float same[4], alpha;
    SceGxmColorSurface surface;
} Color;
/* Whether the buffer has a depth buffer behind it (GeSurface). */
static inline int surfaces_deep(const GeSurface *s) { return s->depth != GE_NO_DEPTH; }
/* A depth buffer, which the GE shares between every buffer that names its
 * address. */
typedef struct {
    uint32_t address, stride, width, height, at, bytes, wanted;
    /* How many of its rows a scene has covered. */
    uint32_t rows;
    /* Nothing has been drawn into it: its memory holds anything. */
    int fresh;
    /* All that was ever drawn into it lies in this part: left, top, right and
     * bottom in PSP pixels. Elsewhere it holds the 0 it began with. */
    float written[4];
    SceGxmDepthStencilSurface surface;
} Depth;
/* GXM's render targets say only how large a scene is, so buffers of one size
 * share one. */
typedef struct { uint32_t width, height, wanted; SceGxmRenderTarget *target; } Shape;
typedef struct {
    uint8_t *memory;
    uint32_t bytes, clock;
    unsigned scale;
    Color colors[COLORS];
    Depth depths[DEPTHS];
    /* What a draw that samples its own buffer reads: a copy of that buffer. */
    Color shade;
    Shape shapes[SHAPES];
    /* Where surfaces have begun, with their size, dimensions and kind
     * (0 colour, 1 depth), whether or not they are still held (find()). */
    struct { uint32_t at, bytes, width, height, kind; } places[PLACES];
    unsigned place;
} Surfaces;

/* Room for a buffer and its depth, if it has one: 0, 1 if there is none, or an error. */
int surfaces_reserve(Surfaces *, const GeSurface *);
void surfaces_forget(Surfaces *, const GeSurface *);
/* Gives up the depth behind this buffer, or with NULL the one wanted longest
 * ago: 1, or 0 if there is none. */
int surfaces_forget_depth(Surfaces *, const GeSurface *);
void surfaces_forget_all(Surfaces *);
void surfaces_destroy(Surfaces *);
Color *surfaces_color(Surfaces *, const GeSurface *);
Color *surfaces_color_by_address(Surfaces *, uint32_t address);
Depth *surfaces_depth(Surfaces *, const GeSurface *);
/* Whether there is one, without counting as a use of it. */
int surfaces_depth_fits(const Surfaces *, const GeSurface *want);
/* The depth buffer at this place in video memory, whichever of its mirrors
 * names it and however large it is. */
const Depth *surfaces_depth_at(const Surfaces *, uint32_t address, uint32_t stride);
/* Somewhere to copy this buffer to, or NULL if there is no room. */
Color *surfaces_shade(Surfaces *, const GeSurface *);
/* Makes that room: 0, or 1 if there is none. */
int surfaces_reserve_shade(Surfaces *, const GeSurface *);
SceGxmRenderTarget *surfaces_shape(Surfaces *, uint32_t width, uint32_t height);
/* Gives up every render target, none of which may be in use. */
void surfaces_drop_shapes(Surfaces *);
int surfaces_shape_exists(const Surfaces *, uint32_t width, uint32_t height);
#endif
