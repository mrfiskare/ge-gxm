/* SPDX-License-Identifier: GPL-3.0-or-later */
#ifndef GE_H
#define GE_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct Ge Ge;
/* `q` is the third texture coordinate a projective texgen gave the vertex,
   which u, v and w have already been divided by; it is 0 for every other
   draw, and the backend's programs do not read it. */
typedef struct { float x, y, z; uint32_t rgba; float u, v, w, fog, q; } GeVertex;
/* A buffer the GE draws into: its address and pixel format as the GE holds
 * them, the pixels one row is apart, and the size of the region drawn in, in
 * PSP pixels. `depth` is the depth buffer's address. */
typedef struct {
    uint32_t address;
    uint32_t stride;
    uint32_t format;
    uint32_t width;
    uint32_t height;
    uint32_t depth;
} GeSurface;
typedef struct {
    uint32_t clear, depth_test, depth_func, depth_write, color_write, blend;
    uint32_t texture_width, texture_height, texture_wrap, texture_levels;
    const uint8_t *texture;
    float stencil[2][4], write[4];
    uint32_t frame_read, equation;
    uint32_t filter, texture_func, fog_color, shader;
    float alpha[4];
    uint32_t fixed_a, fixed_b;
    float planes[4][4];
    /* The stencil operation for a fragment the depth test rejects, or zero:
     * the backend draws such a pass before this one, with the depth test
     * inverted and only stencil written. */
    uint32_t depth_fail;
    /* Counts decodes of the texture this draw samples, so a backend can tell
     * the same decoded texels from new ones at the same address. Every field
     * above `pixel` describes state a backend sets once per change; `pixel`
     * holds the per-primitive uniforms. */
    uint32_t texture_serial;
    /* The GE's scissor, inclusive, in PSP pixels: the backend clips every
     * draw to it. */
    uint32_t scissor[4];
    /* The buffer this draw draws into, as the GE holds it: where it starts,
     * how many pixels apart its rows lie, its pixel format (0 to 3), and how
     * many of its pixels the region covers. A draw into another buffer than
     * the one before it asks the caller for a scene on that buffer. */
    GeSurface target;
    /* When its address is set, the draw samples a buffer the list has drawn
     * into rather than `texture`, which is then null: that buffer, and the
     * row and column of it the texture starts at. Sampling the buffer being
     * drawn into needs the pixels drawn so far, which only the caller can
     * give. */
    GeSurface source;
    uint32_t source_row;
    uint32_t source_column;
    float pixel[25][4];
} GeRaster;
/* A draw is a triangle list. Vertex positions are in PSP pixels; Z is [0,1].
 * Callback storage expires on return. Return zero on success or a negative error. */
typedef int (*GeDraw)(void *, const GeVertex *, uint32_t, const GeRaster *);
typedef const uint8_t *(*GeRead)(void *, uint32_t address, uint32_t bytes);
typedef uint8_t *(*GeWrite)(void *, uint32_t address, uint32_t bytes);
/* Read returns NULL if the full range cannot be read. The returned bytes must
 * remain valid until the next callback. Serialize all access to a Ge instance. */
Ge *ge_create(void);
void ge_destroy(Ge *);
void ge_reset(Ge *);
int ge_start(Ge *, uint32_t pc);
/* 0 finished; 1 stalled; 2 budget exhausted. Negative results invalidate the
 * current list; failing submissions may have executed earlier draws. */
int ge_run(Ge *, uint32_t stall, uint32_t budget, GeRead, GeDraw, void *);
/* As ge_run, with optional writes to ordinary guest RAM for block transfers.
 * Read and write callbacks must expose a consistent, stable memory map during
 * a submission. Writable mappings need not be returned by read. */
int ge_run_memory(Ge *, uint32_t stall, uint32_t budget, GeRead, GeWrite, GeDraw, void *);
uint32_t ge_fault(const Ge *); /* failing command word or bad address */
uint32_t ge_stage(const Ge *); /* diagnostic stage, not an implementation status */
/* Whether submission accepts this command word: for replaying a recorded
 * list that may hold commands outside the documented paths. */
int ge_accepts(uint32_t command);

/* Hands back the pixels of a buffer the GE draws into and how many pixels
 * apart their rows lie, or NULL if it cannot. They are the caller's own
 * resolution, so a scale of two makes each PSP pixel four. With `begin`, the
 * caller ends the scene it has open, keeping what it holds, and begins one on
 * that buffer, so that drawing goes there; a null `want` asks for the frame's
 * own buffer. Without `begin` the scene is left alone and the buffer is only
 * located, which a draw sampling another buffer needs. The backend takes one
 * in ge_gxm_scene_source (ge_gxm.h). */
typedef const uint32_t *(*GeSceneSource)(void *, const GeSurface *want, int begin, uint32_t *pitch);
#ifdef __cplusplus
}
#endif
#endif
