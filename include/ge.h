/* SPDX-License-Identifier: GPL-3.0-or-later */
#ifndef GE_H
#define GE_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct Ge Ge;
typedef struct { float x, y, z; uint32_t rgba; float u, v, w, fog; } GeVertex;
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
    /* Non-zero when the draw samples the buffer it draws into: the value is
     * one more than the row of that buffer the texture starts at, and
     * `texture` is null. The backend samples the pixels it has drawn. */
    uint32_t feedback;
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

/* Makes the pixels drawn so far readable, for a draw that samples the buffer
 * it draws into, and hands back where they are and how many pixels apart
 * their rows lie; NULL if they cannot be had. They are the target's own
 * resolution. The backend takes one in ge_gxm_snapshot_source (ge_gxm.h). */
typedef const uint32_t *(*GeFrameSnapshot)(void *, uint32_t *pitch);
#ifdef __cplusplus
}
#endif
#endif
