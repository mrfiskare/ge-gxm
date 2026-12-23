/* SPDX-License-Identifier: GPL-3.0-or-later */
#ifndef GE_ROOM_H
#define GE_ROOM_H
#include <stdint.h>
/* The front end's side of keeping textures or meshes in the backend's memory (room.rs):
 * which place each gets, and which make room. */
typedef struct GeRoom GeRoom;
/* A kept texture: where it lies, how much room it takes, the last scene that
 * samples it, which the backend sets, and the last frame that asked for it. */
typedef struct { uint32_t serial, at, size, used, frame; } GeHeld;
/* No texture takes more than `largest` bytes. With 0, for meshes, there is
 * never one to wait for: what finds no place gets -6. NULL without memory. */
GeRoom *ge_room_create(uint32_t bytes, uint32_t largest);
void ge_room_destroy(GeRoom *);
void ge_room_frame(GeRoom *);
/* Every scene is drawn, and the next has number 1 again. */
void ge_room_idle(GeRoom *);
/* The texture, which the frame then uses, or NULL. */
GeHeld *ge_room_find(GeRoom *, uint32_t serial);
/* A place for a texture that was not found. 0, or 1 if the scene that uses the
 * one in `held` has to be drawn first: ask again then. `done` is the last scene
 * drawn. Both stay where they are until the next call. */
int ge_room_take(GeRoom *, uint32_t serial, uint32_t size, uint32_t done, GeHeld **held);
/* Four sums over these words (kept.rs). */
void ge_digest(const uint32_t *words, uint32_t count, uint32_t sums[4]);
#endif
