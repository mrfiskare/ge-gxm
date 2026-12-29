/* SPDX-License-Identifier: GPL-3.0-or-later */
#ifndef GE_H
#define GE_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct Ge Ge;
/* `q` is the third texture coordinate a projective texgen gave the vertex, by
   which the other two are divided per pixel; 1 for every other draw.
   `specular` is the second colour, added once the texture has been applied. */
typedef struct { float x, y, z, w, u, v; uint32_t rgba; float fog, q; uint32_t specular; } GeVertex;
/* A buffer the GE draws into: its address and pixel format as the GE holds
 * them, the pixels one row is apart, and the size of the region drawn in, in
 * PSP pixels. `depth` is the depth buffer's address and `depth_stride` the
 * pixels its rows are apart; `depth` is GE_NO_DEPTH for a buffer no draw has
 * used depth with. Two with the same address, stride and format are the same
 * buffer. */
#define GE_NO_DEPTH 0xffffffffu
typedef struct {
    uint32_t address;
    uint32_t stride;
    uint32_t format;
    uint32_t width;
    uint32_t height;
    uint32_t depth;
    uint32_t depth_stride;
} GeSurface;
/* Triangles whose vertices the backend's GPU moves, lights and textures
 * itself, with shaders/mesh.cg: `bytes` of them as the game has them, `stride`
 * apart, with each part at its offset (GE_NOWHERE for one the format has not).
 * `format` is the GE's VERTEX_TYPE. In through mode the position fields here
 * are unsigned shorts (the front end checks that signed X/Y are nonnegative).
 * `lights`, `bones` and `texgen` say which
 * variant of the program, which reads `vectors` of `uniforms`. `cull` leaves
 * out the triangles that run clockwise on the screen if 1, the others if 2. */
#define GE_NOWHERE 0xffffffffu
typedef struct {
    const uint8_t *vertices;
    uint32_t bytes, stride, format;
    uint32_t position, texcoord, color, normal, weights;
    uint32_t lights, bones, texgen, cull;
    const float (*uniforms)[4];
    uint32_t vectors;
    /* Names these bytes together with the indices the draw comes with, for the
     * backend to keep them; 0 for neither. Those of a mesh it still holds
     * (GeBuffers.mesh_held) need not be there: `vertices` and the indices may
     * be NULL then, but `bytes` and the number of indices are the same. */
    uint32_t serial;
    /* Of a mesh whose vertices are NULL: which of the indices it is held with
     * the draw begins at. Else 0. */
    uint32_t first;
} GeMesh;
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
     * the same decoded texels from new ones at the same address; 0 says
     * nothing about them. Every field
     * above `pixel` describes state a backend sets once per change; `pixel`
     * holds the per-primitive uniforms. */
    uint32_t texture_serial;
    /* The GE's scissor, inclusive, in PSP pixels: the backend clips every
     * draw to it. */
    uint32_t scissor[4];
    /* The buffer this draw draws into, as the GE holds it: where it starts,
     * how many pixels apart its rows lie, its pixel format (0 to 3), and how
     * many of its pixels the region covers. */
    GeSurface target;
    /* When its address is set, the draw samples a buffer the list has drawn
     * into rather than `texture`, which is then null: that buffer, and the
     * row and column of it the texture starts at. It may be the buffer being
     * drawn into. */
    GeSurface source;
    uint32_t source_row;
    uint32_t source_column;
    /* Which primitive this is part of, counted up by each PRIM, patch or
     * string of immediate vertices: never 0, which a draw that only brings a
     * buffer's pixels in from memory has. */
    uint32_t primitive;
    /* Nonzero TEXFLUSH generation when a self-sampled source buffer fits
     * within the GE's 8 KiB texture cache and stays cached across primitives
     * until TEXFLUSH (0xcb); 0 otherwise. */
    uint32_t texture_flush;
    /* Nonzero for a texture the backend is to keep under `texture_serial`,
     * which only a backend with GeBuffers.texture is asked. Once it says that
     * it holds one, `texture` only tells that there is a texture: its texels
     * are the backend's own. */
    uint32_t texture_kept;
    /* For a kept texture, the 256 ABGR8888 colours its texels are indices of,
     * one byte each; NULL for texels that are colours themselves. */
    const uint32_t *palette;
    /* The last eight are the planes of the triangle's depth and of its q, each
     * in whole steps and what is left of them, the size of every mip level,
     * and the triangle's three edges. */
    float pixel[33][4];
    /* Set only for ge_quick(GE_QUICK | GE_MESHES): the indices then name this
     * one's vertices, and those of the draw are two corners of the pixels that
     * it stays within, with a `q` of 0 as nobody knows its coordinates. */
    const GeMesh *mesh;
    /* Nonzero for a draw that samples another part of the buffer it draws
     * into than the one it covers. */
    uint32_t apart;
} GeRaster;
/* The most bytes of texels a kept texture has, its palette aside. */
enum { GE_KEPT_BYTES = 512*1024*4 };
/* A draw is a triangle list. Vertex positions are in PSP pixels; Z is the GE's
 * 16-bit depth over 65536.
 * Callback storage expires on return. Return zero on success or a negative error. */
/* Triangles, three vertices each. With `indices`, which only the quick mode
   gives, each three of those name one instead, and every vertex is used. */
typedef int (*GeDraw)(void *user, const GeVertex *vertices, uint32_t count, const uint16_t *indices, uint32_t index_count,
    const GeRaster *raster);
typedef const uint8_t *(*GeRead)(void *, uint32_t address, uint32_t bytes);
typedef uint8_t *(*GeWrite)(void *, uint32_t address, uint32_t bytes);
/* Read returns NULL if the full range cannot be read. The returned bytes must
 * remain valid until the next callback. Serialize all access to a Ge instance. */
Ge *ge_create(void);
void ge_destroy(Ge *);
void ge_reset(Ge *);
int ge_start(Ge *, uint32_t pc);
/* A name for what guest memory holds, any number but 0: under one name nothing
 * but the lists changes it, so textures need no second look in a later run.
 * With 0, as at first, anything may have changed from one run to the next. */
void ge_memory(Ge *, uint32_t name);
/* For such a caller whose memory did change, but for the textures in it. */
void ge_memory_changed(Ge *);
/* Lets another thread look through what the last frame read, to tell whether it
 * is the same in this one: most of what telling that costs is reading memory.
 * After ge_memory with a new name and before the frame's first list. `read` is
 * called on the other thread, for guest RAM only: NULL is always a good answer,
 * and what it gives stays as it is until the next call. The result is what the
 * next two take, NULL if there is no memory for it. (ge_gxm_ahead does all of
 * this.) */
typedef struct GeAhead GeAhead;
GeAhead *ge_ahead_begin(Ge *, GeRead read, void *user);
/* By the other thread: does a little, and returns 0 if there is no more. */
int ge_ahead_work(GeAhead *);
/* Before memory goes: lets nothing more begin, and returns 1 while the other
 * thread is still at something. ge_destroy frees it: no thread may work then. */
int ge_ahead_end(GeAhead *);
/* What the lists since ge_ahead_begin found done, and what not. */
void ge_ahead_counts(const GeAhead *, uint32_t out[2]);
/* Between lists: puts the registers and matrices aside, and back, as
 * sceGeSaveContext and sceGeRestoreContext or a list with a context of its own
 * do. `slot` is below GE_SAVED_STATES; one never saved holds a reset's state,
 * and ge_reset leaves them all. */
enum { GE_SAVED_STATES = 4 };
int ge_save_state(Ge *, uint32_t slot);
int ge_restore_state(Ge *, uint32_t slot);
/* 0 finished; 1 stalled; 2 budget exhausted; 3 paused at a FINISH, as a signal
 * in the list asked: calling again goes on after it. Negative results
 * invalidate the current list; failing submissions may have executed earlier
 * draws. Signals for a handler are passed over: the caller has none here. */
int ge_run(Ge *, uint32_t stall, uint32_t budget, GeRead, GeDraw, void *);
/* As ge_run, with optional writes to ordinary guest RAM for block transfers.
 * Read and write callbacks must expose a consistent, stable memory map during
 * a submission. Writable mappings need not be returned by read. */
int ge_run_memory(Ge *, uint32_t stall, uint32_t budget, GeRead, GeWrite, GeDraw, void *);

/* The backend's side of keeping video memory whole. The front end knows which
 * buffer, or guest memory, holds the newest bytes of each part of video memory
 * and has them moved when something else needs them (src/vram.rs). Without
 * these, what the GE draws never reaches guest memory.
 *
 * `reserve` is called before a buffer is first drawn into, and again when its
 * depth buffer changes: 0 when the backend has room for it, 1 when it has not
 * until another is forgotten, negative for an error. What the surface then
 * holds does not matter.
 * `store` gives rows of a buffer as it is now, one ABGR8888 value per PSP
 * pixel, with how many pixels apart the rows lie: valid until the next
 * callback. At most 512 rows are asked for.
 * `forget` says that a buffer's pixels are no longer needed.
 * `depth`, which may be NULL, gives the first rows of the depth buffer behind a
 * buffer in the same way, each value 0 to 65535, and returns how many rows it
 * has of those asked for. Without it, depth never reaches guest memory.
 * `texture`, which may be NULL, says whether the backend still holds the
 * texture it was given to keep under this serial number; it holds that one at
 * least until it is given another. Without it, no texture is kept.
 * `aside`, which may be NULL, makes room for a copy of a buffer that a draw
 * samples and draws into, and answers as `reserve` does: 1 asks for another
 * buffer to be given up first.
 * `forget_depth`, which may be NULL, gives up the depth behind a buffer once
 * guest memory has its values, or with NULL the one used longest ago: 1, 0 if
 * there was none, or an error. With it, neither `reserve` nor `aside` may give
 * up depth on its own: a later frame may still test against it.
 * `mesh_held`, which may be NULL, says the same of the mesh with this serial number;
 * it holds that one until the list's end.
 * With `recasts`, a buffer takes over what another one has of the same bytes of
 * video memory by a draw with `shader` 5: `source` is that buffer, and texture
 * coordinates are the target's own pixels. Each becomes what it is once the
 * source's pixels are stored in its format and read in the target's, at the
 * target's stride. Without it they are stored and drawn from guest memory. */
typedef struct {
    int (*reserve)(void *, const GeSurface *);
    int (*store)(void *, const GeSurface *, uint32_t row, uint32_t rows, const uint32_t **pixels, uint32_t *pitch);
    void (*forget)(void *, const GeSurface *);
    int (*depth)(void *, const GeSurface *, uint32_t rows, const uint32_t **values, uint32_t *pitch);
    int (*texture)(void *, uint32_t serial);
    int (*aside)(void *, const GeSurface *);
    int (*forget_depth)(void *, const GeSurface *);
    uint32_t recasts;
    /* May be NULL. Nonzero if the backend holds the mesh with this serial
     * number, for the draw that comes next at the least. */
    int (*mesh_held)(void *, uint32_t serial);
    /* NULL if that is. Has the backend keep a mesh with a serial number before
     * any draw: `bytes` of vertices and all of its indices. Nonzero
     * if it now holds it, as mesh_held says it. */
    int (*mesh_keep)(void *, uint32_t serial, const uint8_t *vertices, uint32_t bytes, const uint16_t *indices, uint32_t index_count);
} GeBuffers;
int ge_run_buffers(Ge *, uint32_t stall, uint32_t budget, GeRead, GeWrite, const GeBuffers *, GeDraw, void *);
/* Call before anything but the list touches video memory: the CPU, or a
 * display that scans it out. Afterwards guest memory holds these bytes as the
 * GE drew them; with `writing`, the caller may change them, and later draws
 * see the change. */
int ge_sync(Ge *, uint32_t address, uint32_t bytes, int writing, GeRead, GeWrite, const GeBuffers *, void *);
/* Between lists, before a display shows the picture at this address: has the
 * backend's buffer there hold the newest pixels, which a block transfer, the
 * CPU or another buffer in need of room may have left in guest memory. May
 * submit draws. `stride` and `format` as sceDisplaySetFrameBuf takes them. */
int ge_show(Ge *, uint32_t address, uint32_t stride, uint32_t format, GeRead, GeWrite, const GeBuffers *, GeDraw, void *);
/* What sceGeEdramSetAddrTranslation sets: 0 or 0x200 to 0x1000, 0x400 until
 * this is called. It decides how the mirrors at 0x04200000 and 0x04600000
 * shuffle video memory, for textures, transfers and ge_sync. The callbacks
 * are always given the plain address of the bytes themselves. */
int ge_address_translation(Ge *, uint32_t translation);
/* With `quick`, a draw at the display's resolution rather than the GE's: a
 * mesh comes whole, without the planes the GE walks its texture coordinates and
 * depths on (pixel[19..22] and pixel[25..28] are 0), where nothing else it
 * draws needs them. 0, as at first, is exact.
 * With GE_MESHES as well, a mesh whose every triangle is on the screen comes as
 * the game left it (`GeRaster.mesh`), many of the list's draws in one. */
#define GE_QUICK 1
#define GE_MESHES 2
/* With GE_MESHES: keep what the registers decide of a mesh's draw for the next
 * with the same, and name meshes seen before (GeMesh.serial). Neither changes a
 * picture. One of 64 finds is worked out as well and compared: a store that was
 * wrong once is not used again by this Ge. */
#define GE_STORE_STATES 4
#define GE_NAME_MESHES 8
void ge_quick(Ge *, int quick);
/* Since ge_create, for GE_STORE_STATES and then for GE_NAME_MESHES: draws that
 * looked for something, that found it, finds that were compared, and those that
 * were wrong, which should be none. */
typedef struct { uint32_t asked, found, checked, wrong; } GeStoreTally;
void ge_stores(const Ge *, GeStoreTally out[2]);
/* Why meshes were not found, since ge_create: none of this name, one whose
 * bytes have not been looked at yet, bytes that can't be read, other bytes than
 * before; how many could not be kept, being read from too many places or from
 * video memory; and how many were found, but not in the backend, or were partly
 * outside for the first time. */
typedef struct { uint32_t new_, waiting, unreadable, changed, nowhere, gone; } GeStoreMisses;
void ge_store_misses(const Ge *, GeStoreMisses *out);
/* Copy synchronized guest bytes through any VRAM mirror, wrapping within the
 * mirror. The output must not overlap memory returned by read. Call ge_sync
 * first so rendered pixels are visible; this function does not submit draws. */
int ge_vram_read(const Ge *, uint32_t address, uint8_t *dest, uint32_t bytes, GeRead read, void *user);
/* The sizes and last fields of what the two halves of the renderer hand each
 * other, as the front end was built with them. A backend compares them with its
 * own, GE_LAYOUT, and refuses to start if one differs. */
#define GE_LAYOUTS 7
void ge_layout(uint32_t out[GE_LAYOUTS]);
#define GE_LAYOUT {sizeof(GeVertex), sizeof(GeRaster), offsetof(GeRaster, mesh), sizeof(GeMesh), offsetof(GeMesh, first), \
    sizeof(GeBuffers), offsetof(GeBuffers, mesh_keep)}
/* Only in a build with the Cargo feature "profile": where ge_run_buffers spends
 * its time. With a clock, in any unit, each part's own time is added up,
 * without that of the parts it calls. Call `frame` after each frame that is
 * drawn; `take` gives the sums since the last one and begins anew. For one
 * thread at a time. The words are, times first: outside of ge_run_buffers,
 * walking the list, joining draws, reading indices, reading vertices, judging
 * meshes, their triangles, state, describing meshes, textures, video memory,
 * vertices on the CPU, the draw callback, this counting itself, and room
 * for a copy of a buffer that is drawn from itself. Then:
 * changes of part, list words, PRIMs, meshes, their triangles, PRIMs in them,
 * other draws, their vertices, calls of the draw callback; bytes of vertices,
 * those that the last frame or this one had at the same address already, those
 * one of the last two or this one had anywhere, those this one had anywhere;
 * the same four of indices and of list words; and states of meshes, those the
 * last two or this one had already, and those this one had; and meshes drawn
 * with a state prepared before; and kept textures looked through for changes,
 * and their bytes. */
#define GE_PROFILE 42
void ge_profile_clock(uint32_t (*clock)(void));
void ge_profile_frame(void);
void ge_profile_take(uint32_t out[GE_PROFILE]);
/* The kinds of draws whose vertices the CPU worked out, and none for an entry
 * whose first number is 0. Of each: what tells it apart, plus 1; its draws;
 * their vertices; calls of draw; the clock's sum of "vertices on the CPU". The
 * first number has the vertex format in bits 0 to 11 and the primitive in 12
 * to 14; then, a bit each: through mode, clear mode, a texture, a texture that
 * was drawn, vertices read at once, given as registers, lit, smooth, outside
 * the scissor, a linear filter, a texture over what it draws into, morphed, an
 * address that is no multiple of 4. The last entry takes all that find none. */
#define GE_PROFILE_KINDS 16
void ge_profile_kinds(uint32_t out[5 * GE_PROFILE_KINDS]);
/* Exclusive CPU fallback reasons for transformed textured triangle draws,
 * with the same draw, vertex and vertex-clock units as ge_profile_kinds.
 * Rows count CPU draw calls after joining, with mixed for one call joining
 * several reasons. This takes and resets the table. Row order is:
 * unclassified, meshes off, too few vertices, clear, format, morph, flat,
 * row spill, feedback, fog, transform, packing unavailable, unpacked part,
 * numeric bounds, clip W, near plane, far plane, side clip plane, screen, tall,
 * depth, mixed. */
#define GE_PROFILE_FALLBACKS 22
void ge_profile_fallbacks(uint32_t out[3 * GE_PROFILE_FALLBACKS]);
/* Fills 32768 words with the GE's reciprocals, for a backend that divides
 * texture coordinates the way it does (ge.rs). */
void ge_reciprocals(uint32_t *table);
uint32_t ge_fault(const Ge *); /* failing command word or bad address */
uint32_t ge_stage(const Ge *); /* diagnostic stage, not an implementation status */
/* Whether submission accepts this command word: for replaying a recorded
 * list that may hold commands outside the documented paths. */
int ge_accepts(uint32_t command);
#ifdef __cplusplus
}
#endif
#endif
