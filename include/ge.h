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
    uint32_t texture_width, texture_height, texture_wrap;
    const uint8_t *texture;
    float stencil[2][4], write[4];
    uint32_t frame_read, equation;
    uint32_t filter, texture_func, fog_color, shader;
    float alpha[4];
    uint32_t fixed_a, fixed_b;
    float planes[4][4];
    float pixel[18][4];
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
#ifdef __cplusplus
}
#endif
#endif
