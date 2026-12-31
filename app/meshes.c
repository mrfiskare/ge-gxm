/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Meshes that the GPU moves, lights and textures against the same ones as the
 * front end does it: every program of shaders/mesh.cg and every vertex format
 * by turns, with numbers from a fixed seed. In the second half each mesh comes
 * twice: first with flat shading, which only the front end does, and then only
 * where its depth is the same. */
#include "gpu.h"
#include "meshes.h"
#include <math.h>
#include <string.h>

enum { BASE = 0x08000000, LIST = 0, VERTICES = 0x8000, INDICES = 0x20000, TEXELS = 0x28000, BYTES = 0x30000,
    WIDTH = 480, HEIGHT = 272, KINDS = 72, MOST = 2*KINDS };
static union { uint32_t words[BYTES/4]; uint8_t bytes[BYTES]; } memory;
static uint32_t drawn[4*WIDTH*HEIGHT];
static uint32_t at, seed;

static uint32_t next(void) { seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5; return seed >> 4; }
static unsigned below(unsigned n) { return next() % n; }
static float between(float low, float high) { return low + (high - low)*(float)(next() & 0xffffff)/16777216.0f; }
static const uint8_t *guest(void *user, uint32_t address, uint32_t bytes) {
    uint32_t in_vram = address - 0x04000000;
    if (in_vram < 0x200000 && bytes <= 0x200000 - in_vram) return (uint8_t *)user + in_vram;
    address -= BASE;
    return address < BYTES && bytes <= BYTES - address ? memory.bytes + address : NULL;
}
static uint8_t *guest_write(void *user, uint32_t address, uint32_t bytes) { return (uint8_t *)guest(user, address, bytes); }
static void cmd(unsigned op, uint32_t data) { memory.words[at++] = op << 24 | (data & 0xffffff); }
static void number(unsigned op, float value) { uint32_t bits; memcpy(&bits, &value, 4); cmd(op, bits >> 8); }
static void turn(float *m, float x, float y) {
    float a = cosf(x), b = sinf(x), c = cosf(y), d = sinf(y);
    const float r[9] = {c, b*d, -a*d, 0, a, b, d, -b*c, a*c};
    memcpy(m, r, sizeof r);
}
static uint8_t *part(uint8_t *p, unsigned format, const float *values, unsigned count, float one) {
    for (unsigned i = 0; i < count; ++i) {
        if (format == 1) { int v = (int)lrintf(values[i]*127*one); *p++ = (uint8_t)v; }
        else if (format == 2) { int16_t v = (int16_t)lrintf(values[i]*32767*one); memcpy(p, &v, 2); p += 2; }
        else { memcpy(p, &values[i], 4); p += 4; }
    }
    return p;
}
static unsigned up(unsigned n, unsigned size) { return size ? (n + size - 1)/size*size : n; }

static void scene(unsigned number_of) {
    const unsigned n = number_of % KINDS, twice = number_of / KINDS;
    static const unsigned size[] = {0, 1, 2, 4};
    unsigned lights = n % 3, texgen = n/3 % 3, weights = n/9 % 3 == 0 ? 0 : n/9 % 3 == 1 ? 1 + below(4) : 5 + below(4);
    seed = (n + 1)*2654435761u;
    at = 0;
    for (unsigned i = 0; i < 64*64; ++i) memory.words[TEXELS/4 + i] = 0xff000000 | (i%64*4) | (i/64*4) << 8 | ((i/8 + i/512) & 1 ? 0xc00000 : 0x400000);
    cmd(0x9c, 0); cmd(0x9d, 0x40200); cmd(0xd2, 3); cmd(0x9e, 0x110000); cmd(0x9f, 0x40200);
    cmd(0x15, 0); cmd(0x16, 271 << 10 | 479); cmd(0xd4, 0); cmd(0xd5, 271 << 10 | 479); cmd(0xd6, 0); cmd(0xd7, 65535);
    number(0x42, 240); number(0x43, -136); number(0x44, -32767.5f); number(0x45, 2048); number(0x46, 2048); number(0x47, 32767.5f);
    cmd(0x4c, (2048 - 240)*16); cmd(0x4d, (2048 - 136)*16);
    /* Clear all of it. */
    static const int16_t corners[] = {0, 0, 0, 480, 272, 0};
    memcpy(memory.bytes + INDICES - 16, corners, sizeof corners);
    cmd(0xd3, 0x701); cmd(0x12, 1 << 23 | 2 << 7); cmd(0x10, 8 << 16); cmd(1, INDICES - 16); cmd(4, 6 << 16 | 2); cmd(0xd3, 0);
    cmd(0x23, 1); cmd(0xde, 6); cmd(0xe7, 0); cmd(0x1c, below(2)); cmd(0x50, 1);
    cmd(0x1d, below(2)); cmd(0x9b, below(2));
    cmd(0x1e, n % 7 != 0); cmd(0xa0, TEXELS); cmd(0xa8, 8 << 16 | 64); cmd(0xb8, 6 << 8 | 6); cmd(0xc2, 0); cmd(0xc3, 3); cmd(0xcb, 0);
    cmd(0xc6, below(2) ? 0x101 : 0); cmd(0xc7, below(2) ? 0x101 : 0); cmd(0xc9, below(5) | 0x100);
    number(0x48, between(.5f, 2)); number(0x49, between(.5f, 2)); number(0x4a, between(-.5f, .5f)); number(0x4b, between(-.5f, .5f));
    cmd(0x1f, below(3) == 0); number(0xcd, between(10, 14)); number(0xce, between(.05f, .2f)); cmd(0xcf, next());
    cmd(0x17, lights != 0);
    for (unsigned i = 0; i < 4; ++i) {
        cmd(0x18 + i, i < 1 + below(4));
        cmd(0x5f + i, (lights == 1 ? 0 : i ? below(3) : 1 + below(2)) << 8 | below(3));
        for (unsigned k = 0; k < 3; ++k) {
            number(0x63 + 3*i + k, between(-6, 6)); number(0x6f + 3*i + k, between(-1, 1));
            number(0x7b + 3*i + k, k ? between(0, .1f/k) : between(.3f, 1)); cmd(0x8f + 3*i + k, next());
        }
        number(0x87 + i, between(0, 4)); number(0x8b + i, between(-.5f, .5f));
    }
    number(0x5b, between(0, 16)); cmd(0x5e, below(2)); cmd(0x53, below(8));
    cmd(0x54, next() & 0x3f3f3f); cmd(0x55, next()); cmd(0x56, next()); cmd(0x57, next()); cmd(0x58, 255); cmd(0x5c, next()); cmd(0x5d, 255);
    cmd(0xc0, texgen | below(3) << 8); cmd(0xc1, below(4) | below(4) << 8);
    cmd(0x40, 0);
    for (unsigned i = 0; i < 12; ++i) number(0x41, i == 11 ? 1 : i % 3 == 2 ? 0 : between(-1, 1));
    static const float projection[16] = {1.2f, 0, 0, 0, 0, 2.1f, 0, 0, 0, 0, -1.1f, -1, 0, 0, -2.1f, 0};
    cmd(0x3e, 0); for (unsigned i = 0; i < 16; ++i) number(0x3f, projection[i]);
    float m[9];
    turn(m, between(-.2f, .2f), between(-.2f, .2f));
    cmd(0x3c, 0); for (unsigned i = 0; i < 9; ++i) number(0x3d, m[i]);
    number(0x3d, 0); number(0x3d, 0); number(0x3d, -10);
    for (unsigned b = 0; b < 8; ++b) {
        turn(m, between(-.4f, .4f), between(-.4f, .4f));
        cmd(0x2a, 12*b); for (unsigned i = 0; i < 9; ++i) number(0x2b, m[i]);
        for (unsigned i = 0; i < 3; ++i) number(0x2b, between(-.3f, .3f));
    }
    for (unsigned k = 0; k < 3; ++k) {
        turn(m, between(-3, 3), between(-3, 3));
        cmd(0x3a, 0); for (unsigned i = 0; i < 9; ++i) number(0x3b, 1.6f*m[i]);
        number(0x3b, between(-4, 4)); number(0x3b, between(-2, 2)); number(0x3b, between(-2, 2));
        unsigned texcoord = below(4), normal = lights || texgen ? 1 + below(3) : below(4), position = 1 + below(3), weight = weights ? 1 + below(3) : 0,
            index = below(3), color = below(2) ? 4 + below(4) : 0, colored = color == 7 ? 4 : color ? 2 : 0;
        cmd(0x12, texcoord | color << 2 | normal << 5 | position << 7 | weight << 9 | index << 11 | (weights ? weights - 1 : 0) << 14);
        /* A ball of 8 by 6 pieces. */
        uint8_t *p = memory.bytes + VERTICES + k*0x4000, *start = p;
        unsigned most = size[texcoord] > colored ? size[texcoord] : colored;
        if (size[normal] > most) most = size[normal];
        if (size[position] > most) most = size[position];
        if (size[weight] > most) most = size[weight];
        for (unsigned v = 0; v < 63; ++v) {
            float a = (float)(v%9)*.7853982f, b = (float)(v/9)*.5235988f, by[8];
            const float round[3] = {sinf(b)*cosf(a), cosf(b), sinf(b)*sinf(a)}, st[2] = {(float)(v%9)/8, (float)(v/9)/6};
            unsigned from = (unsigned)(p - start);
#define PART(s) p = start + from + up((unsigned)(p - start) - from, s)
            for (unsigned i = 0; i < weights; ++i) by[i] = (i == v % weights ? .6f : .4f/(weights > 1 ? weights - 1 : 1));
            if (weight) p = part(p, weight, by, weights, 1);
            PART(size[texcoord]); if (texcoord) p = part(p, texcoord, st, 2, 1);
            PART(colored); uint32_t c = next() | 0xff000000; memcpy(p, &c, colored); p += colored;
            PART(size[normal]); if (normal) p = part(p, normal, round, 3, 1);
            PART(size[position]); p = part(p, position, round, 3, 1);
            PART(most);
        }
        unsigned count = 0;
        uint8_t *order = memory.bytes + INDICES + k*0x1000;
        for (unsigned row = 0; row < 6; ++row) for (unsigned column = 0; column < 8; ++column) {
            const unsigned v = 9*row + column, quad[6] = {v, v + 1, v + 9, v + 9, v + 1, v + 10};
            for (unsigned i = 0; i < 6; ++i, ++count) {
                uint16_t name = (uint16_t)quad[i];
                if (index == 1) order[count] = (uint8_t)name; else memcpy(order + 2*count, &name, 2);
            }
        }
        cmd(0x10, 8 << 16);
        for (unsigned again = 0; again <= twice; ++again) {
            /* The addresses move on with every draw. */
            cmd(1, VERTICES + k*0x4000); if (index) cmd(2, INDICES + k*0x1000);
            if (twice) { cmd(0x50, again); cmd(0xde, again ? 2 : 6); }
            cmd(4, 3 << 16 | (index ? count : 63));
        }
    }
    cmd(0x0f, 0); cmd(0x0c, 0);
}

/* Write one triangle, then use EQUAL with the same and adjacent depths.
 * Reverse which path writes depth in the second row. The high bit of Z is
 * set: it is unsigned even though the GE interprets X/Y as signed. */
static unsigned check_through_depth(Ge *ge, uint8_t *vram, void (*record)(const char *, ...)) {
    at = 0;
    /* Fill a separate 8x8 color buffer, then bind it as a texture. */
    const uint16_t clear[2][3] = {{0, 0, 0}, {8, 8, 0}};
    memcpy(memory.bytes + TEXELS, clear, sizeof clear);
    const uint16_t display[2][3] = {{0, 0, 0}, {480, 272, 0}};
    memcpy(memory.bytes + TEXELS + 16, display, sizeof display);
    cmd(0x10, 8 << 16);
    /* gpu_render reads the first render target. Establish it before the
     * off-screen texture, just as a list that clears its screen first. */
    cmd(0x9c, 0); cmd(0x9d, 0x40200); cmd(0xd2, 3);
    cmd(0x15, 0); cmd(0x16, 271 << 10 | 479); cmd(0xd4, 0); cmd(0xd5, 271 << 10 | 479);
    cmd(0x55, 0); cmd(0xd3, 0x101); cmd(0x12, 0x800100); cmd(1, TEXELS + 16); cmd(4, 6 << 16 | 2); cmd(0xd3, 0);
    cmd(0x9c, 0x1a0000); cmd(0x9d, 0x40008); cmd(0xd2, 3);
    cmd(0x15, 0); cmd(0x16, 7 << 10 | 7); cmd(0xd4, 0); cmd(0xd5, 7 << 10 | 7);
    cmd(0x55, 0xffffff); cmd(0x58, 255);
    cmd(0xd3, 0x101); cmd(0x12, 0x800100); cmd(1, TEXELS); cmd(4, 6 << 16 | 2); cmd(0xd3, 0);
    cmd(0x9c, 0); cmd(0x9d, 0x40200); cmd(0xd2, 3); cmd(0x9e, 0x110000); cmd(0x9f, 0x40200);
    cmd(0x15, 0); cmd(0x16, 271 << 10 | 479); cmd(0xd4, 0); cmd(0xd5, 271 << 10 | 479);
    cmd(0x10, 8 << 16); cmd(0x23, 1); cmd(0x58, 255);
    cmd(0xa0, 0x1a0000); cmd(0xa8, 0x40008); cmd(0xb8, 3 << 8 | 3); cmd(0xc3, 3);
    cmd(0xc6, 0x101); cmd(0xc7, 0x101);
    for (unsigned row = 0; row < 2; ++row) for (unsigned col = 0; col < 3; ++col) {
        unsigned x = 16 + 32*col, y = 16 + 32*row;
        for (unsigned second = 0; second < 2; ++second) {
            unsigned mesh = row ^ second;
            uint16_t z = (uint16_t)(50001 + (second ? (int)col - 1 : 0));
            const uint16_t wide[3][5] = {{0, 0, x, y, z}, {4, 0, x+24, y, z}, {0, 4, x, y+24, z}};
            const uint16_t plain[3][3] = {{x,y,z}, {x+24,y,z}, {x,y+24,z}};
            unsigned address = VERTICES + (6*row + 2*col + second)*32;
            if (mesh) memcpy(memory.bytes + address, wide, sizeof wide);
            else memcpy(memory.bytes + address, plain, sizeof plain);
            cmd(0x55, second ? 0x00ff00 : 0x0000ff);
            cmd(0x1e, mesh); cmd(0x12, mesh ? 0x800102 : 0x800100);
            cmd(0xde, second ? 2 : 1); cmd(0xe7, second);
            cmd(1, address); cmd(4, 3 << 16 | 3);
        }
    }
    cmd(0x0f, 0); cmd(0x0c, 0);
    unsigned failed = 0;
    for (unsigned scale = 1; scale <= 2; ++scale) for (unsigned mode = 1; mode <= 3; mode += 2) {
        const uint32_t *pixels;
        uint32_t stride;
        gpu_reset(ge);
        memset(vram, 0, 0x200000);
        gpu_quick(mode);
        int rc = ge_start(ge, BASE);
        if (!rc) rc = gpu_render(ge, scale, guest, guest_write, vram, NULL, &pixels, &stride);
        unsigned wrong = 0;
        if (!rc) for (unsigned row = 0; row < 2; ++row) for (unsigned col = 0; col < 3; ++col) {
            unsigned x = (20 + 32*col)*scale, y = (20 + 32*row)*scale;
            wrong += (pixels[y*stride+x] & 0xffffff) != (col == 1 ? 0x00ff00 : 0x0000ff);
        }
        unsigned meshes = gpu_meshes();
        int bad = rc || wrong || meshes != (mode == 3 ? 6u : 0u);
        record("THROUGH_DEPTH scale=%u mode=%u rc=%d meshes=%u wrong=%u%s\n", scale, mode, rc, meshes, wrong, bad ? " BAD" : "");
        failed += bad;
    }
    gpu_quick(-1);
    return failed;
}

unsigned check_meshes(Ge *ge, uint8_t *vram, void (*record)(const char *, ...)) {
    unsigned failed = check_through_depth(ge, vram, record);
    for (unsigned scale = 1; scale <= 2; ++scale) for (unsigned n = 0; n < MOST; ++n) {
        int rc = 0;
        unsigned different = 0, most = 0, wide = 0, lit = 0, meshes = 0, held = 0;
        scene(n);
        /* With room for meshes once more, for those that stayed. (Only once:
         * Vita3K 4691 crashes after some 830 scenes, whatever they are.) */
        for (unsigned whole = 0; !rc && whole < (SUITE_MESHES && scale == 1 ? 3 : 2); ++whole) {
            const uint32_t *pixels;
            uint32_t stride;
            gpu_reset(ge);
            memset(vram, 0, 0x200000);
            gpu_quick(whole ? 3 : 1);
            rc = ge_start(ge, BASE);
            if (!rc) rc = gpu_render(ge, scale, guest, guest_write, vram, NULL, &pixels, &stride);
            if (whole) meshes = gpu_meshes();
            if (whole == 2) held = gpu_meshes_held();
            for (unsigned y = 0; !rc && y < HEIGHT*scale; ++y) for (unsigned x = 0; x < WIDTH*scale; ++x) {
                uint32_t p = pixels[y*stride + x], *was = &drawn[y*WIDTH*scale + x];
                if (!whole) { *was = p; lit += (p & 0xffffff) != 0; continue; }
                unsigned far = 0;
                for (unsigned c = 0; c < 24; c += 8) {
                    int d = (int)(p >> c & 255) - (int)(*was >> c & 255);
                    if (d < 0) d = -d;
                    if ((unsigned)d > far) far = (unsigned)d;
                }
                different += far != 0; wide += far > 4;
                if (far > most) most = far;
            }
        }
        gpu_quick(-1);
        /* A pixel here and there on an edge or a texel's seam may go either
         * way. */
        int bad = rc || meshes < 3 || 8*wide > lit || !lit;
        failed += bad;
        record("MESH %u scale=%u rc=%d meshes=%u held=%u drawn=%u different=%u wide=%u most=%u%s\n", n, scale, rc, meshes, held, lit, different, wide, most, bad ? " BAD" : "");
    }
    record("MESHES cases=%u failed=%u\n", 2*MOST, failed);
    return failed;
}
