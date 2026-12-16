/* SPDX-License-Identifier: GPL-3.0-or-later */
#include "gpu.h"
#include <psp2/ctrl.h>
#include <psp2/display.h>
#include <psp2/kernel/processmgr.h>
#include <psp2/io/fcntl.h>
#include <psp2/io/stat.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>

enum { RAM = 0x08000000, VERTICES = 2048, TRANSFER = 4096, TEXELS = 6144, CASES = 11, REPEAT = 4 };
static uint32_t ram[4096];
static uint32_t commands, cursor;
static unsigned mismatches;
static const char *names[] = {"clear", "rectangle", "depth less", "depth write disabled", "color mask", "scissor", "triangle", "transfer to vertices", "texture replace", "matrix transform", "alpha blend"};
#define BLUE 0x00a04418u
#define GREEN 0x0010c030u
#define RED 0x002040f0u
static const uint32_t tex_colors[] = { RED, GREEN, 0x00ff5030u, 0x0000f0f0u };

static void record(const char *format, ...) {
    char text[512];
    va_list args;
    va_start(args, format);
    int n = vsnprintf(text, sizeof(text), format, args);
    va_end(args);
    if (n > 0 && n < (int)sizeof(text)) {
        SceUID file = sceIoOpen("ux0:data/gegpu0001.log", SCE_O_WRONLY | SCE_O_CREAT | SCE_O_APPEND, 0666);
        if (file >= 0) { sceIoWrite(file, text, n); sceIoClose(file); }
    }
}

static void cmd(unsigned op, uint32_t bits) { ram[commands++] = op << 24 | bits; }
static void cmd_float(unsigned op, float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    cmd(op, bits >> 8);
}
static void vertex(unsigned x, unsigned y, unsigned z, uint32_t color) {
    ram[cursor++] = color;
    ram[cursor++] = x | y << 16;
    ram[cursor++] = z;
}
static void rect(unsigned x0, unsigned y0, unsigned x1, unsigned y1, unsigned z, uint32_t color) {
    vertex(x0, y0, z, color);
    vertex(x1, y1, z, color);
    cmd(0x04, 6 << 16 | 2);
}
static void vertex_float(float x, float y, float z, uint32_t color) {
    float position[] = {x, y, z};
    ram[cursor++] = color;
    memcpy(ram + cursor, position, sizeof(position));
    cursor += 3;
}

static void fixture(unsigned mode) {
    memset(ram, 0, sizeof(ram));
    commands = 0; cursor = VERTICES/4;
    cmd(0x10, 0x080000); cmd(0x01, VERTICES); cmd(0x12, 0x800000 | 0x100 | 0x1c);
    cmd(0x16, 271<<10 | 479); cmd(0x9c, 0); cmd(0x9d, 512); cmd(0xd2, 3); cmd(0xd4, 0); cmd(0xd5, 271<<10 | 479);
    cmd(0xe9, 255); cmd(0xd3, 0x501);
    rect(0, 0, 480, 272, 50000, BLUE);
    cmd(0xd3, 0);
    if (mode == 2 || mode == 3) { cmd(0x23, 1); cmd(0xde, 4); cmd(0xe7, mode == 3); }
    if (mode == 4) cmd(0xe8, 0xffffff);
    if (mode == 5) { cmd(0xd4, 65<<10 | 91); cmd(0xd5, 174<<10 | 257); }
    if (mode == 7) {
        /* Draw from the destination of a 32-bit RAM block transfer. Source
         * has the rectangle's vertices; destination starts as zeroes. */
        cmd(0xb2, 0x810); cmd(0xb3, 0x080008);
        cmd(0xb4, TRANSFER); cmd(0xb5, 0x080008);
        cmd(0xeb, 2); cmd(0xec, 0); cmd(0xee, 5); cmd(0xea, 1);
        cmd(0x01, TRANSFER);
    }
    if (mode && mode != 6 && mode < 8) rect(75, 43, 320, 220, 10000, GREEN);
    if (mode == 6) {
        cmd(0x12, 0x800000 | 0x180 | 0x1c); cmd(0x01, cursor*4);
        vertex_float(50.25f, 50.125f, 10000, RED);
        vertex_float(200.25f, 50.125f, 10000, RED);
        vertex_float(50.25f, 200.125f, 10000, GREEN);
        cmd(0x04, 3 << 16 | 3);
    }
    if (mode == 8) {
        for (unsigned y=0; y<8; ++y) for (unsigned x=0; x<8; ++x)
            ram[TEXELS/4 + y*8 + x] = 0xff000000 | tex_colors[(x>=4) + 2*(y>=4)];
        cmd(0x12, 0x800000 | 0x100 | 0x1c | 2); cmd(0x01, cursor*4);
        cmd(0xa0, TEXELS); cmd(0xa8, 0x080008); cmd(0xb8, 0x0303);
        cmd(0xc3, 3); cmd(0xc7, 0x101); cmd(0xc9, 0x103); cmd(0xcb, 0); cmd(0x1e, 1);
        ram[cursor++] = 0; vertex(64, 64, 10000, 0xffffffff);
        ram[cursor++] = 8 | 8<<16; vertex(320, 192, 10000, 0xffffffff);
        cmd(0x04, 6 << 16 | 2);
    }
    if (mode == 9) {
        static const float world[] = {1,0,0, 0,1,0, 0,0,1, .125f,-.0625f,0};
        static const float view[] = {1,0,0, 0,1,0, 0,0,1, 0,0,0};
        static const float proj[] = {.5f,0,0,0, 0,.5f,0,0, 0,0,1,0, 0,0,0,1};
        cmd(0x12, 0x180 | 0x1c); cmd(0x01, cursor*4);
        cmd(0x3a, 0); for (unsigned i=0; i<12; ++i) cmd_float(0x3b, world[i]);
        cmd(0x3c, 0); for (unsigned i=0; i<12; ++i) cmd_float(0x3d, view[i]);
        cmd(0x3e, 0); for (unsigned i=0; i<16; ++i) cmd_float(0x3f, proj[i]);
        cmd_float(0x42, 256); cmd_float(0x43, 256); cmd_float(0x44, 32767);
        cmd_float(0x45, 80.125f); cmd_float(0x46, 89.125f); cmd_float(0x47, 32768);
        vertex_float(0,0,0,RED); vertex_float(1,0,0,RED); vertex_float(0,1,0,GREEN);
        cmd(0x04, 3 << 16 | 3);
    }
    if (mode == 10) {
        cmd(0xdf, 0x32); cmd(0x21, 1);
        rect(75, 43, 320, 220, 10000, 0x7d000000 | GREEN);
        rect(200, 95, 460, 243, 25000, 0xb1000000 | RED);
    }
    if (mode == 2 || mode == 3) rect(200, 95, 460, 243, 25000, RED);
    cmd(0x0f, 0); cmd(0x0c, 0);
}

static const uint8_t *guest(void *p, uint32_t address, uint32_t size) {
    (void)p;
    if (address < RAM || address-RAM > sizeof(ram) || size > sizeof(ram)-(address-RAM)) return NULL;
    return (const uint8_t *)ram + (address-RAM);
}
static uint8_t *guest_write(void *p, uint32_t address, uint32_t size) {
    if (address < RAM + TRANSFER) return NULL;
    return (uint8_t *)guest(p, address, size);
}

static uint32_t blend_oracle(uint32_t src, uint32_t dst, unsigned alpha) {
    uint32_t out = 0;
    for (unsigned shift=0; shift<24; shift+=8) {
        unsigned s = (src >> shift) & 255, d = (dst >> shift) & 255;
        unsigned v = ((2*s+1)*(2*alpha+1) >> 10) + ((2*d+1)*(511-2*alpha) >> 10);
        out |= (v > 255 ? 255 : v) << shift;
    }
    return out;
}

static uint32_t expected(unsigned mode, unsigned px, unsigned py, unsigned scale) {
    unsigned x = px/scale, y = py/scale;
    if (mode == 6) {
        unsigned xs = px*16+8, ys = py*16+8;
        return xs >= 804*scale && ys >= 802*scale && xs+ys < 4006*scale ? GREEN : BLUE;
    }
    if (mode == 5 && x >= 91 && x <= 257 && y >= 65 && y <= 174) return GREEN;
    if (mode == 8 && x >= 64 && x < 320 && y >= 64 && y < 192)
        return tex_colors[(x>=192) + 2*(y>=128)];
    if (mode == 9) {
        unsigned xs = px*16+8, ys = py*16+8;
        return xs >= 1538*scale && ys >= 1298*scale && xs+ys < 4884*scale ? GREEN : BLUE;
    }
    unsigned green = x >= 75 && x < 320 && y >= 43 && y < 220;
    unsigned red = x >= 200 && x < 460 && y >= 95 && y < 243;
    if (mode == 10) {
        uint32_t pixel = green ? blend_oracle(GREEN, BLUE, 0x7d) : BLUE;
        return red ? blend_oracle(RED, pixel, 0xb1) : pixel;
    }
    if (mode == 3 && red) return RED;
    if (((mode >= 1 && mode <= 3) || mode == 7) && green) return GREEN;
    if (mode == 2 && red) return RED;
    return BLUE;
}

static int render(Ge *ge, unsigned mode, unsigned scale, unsigned repeats, const uint32_t **actual, uint32_t *stride) {
    fixture(mode);
    uint64_t start = sceKernelGetProcessTimeWide();
    int rc = 0;
    for (unsigned i = 0; i < repeats && !rc; ++i) {
        if (mode == 7) memset((uint8_t *)ram + TRANSFER, 0, 24);
        ge_reset(ge);
        rc = ge_start(ge, RAM);
        if (!rc) rc = gpu_render(ge, scale, guest, guest_write, NULL, actual, stride);
        if (!rc && mode == 7 && memcmp((const uint8_t *)ram + TRANSFER, (const uint8_t *)ram + 0x818, 24)) rc = -8;
    }
    unsigned elapsed = (unsigned)(sceKernelGetProcessTimeWide() - start);
    unsigned errors = 0, first = 0, first_ref = 0, first_x = 0, first_y = 0;
    if (!rc) for (unsigned y = 0; y < 272*scale; ++y) for (unsigned x = 0; x < 480*scale; ++x) {
        uint32_t pixel = (*actual)[y*(*stride)+x] & 0xffffff;
        uint32_t ref = expected(mode, x, y, scale);
        if (pixel != ref && !errors++) { first = pixel; first_ref = ref; first_x = x; first_y = y; }
    }
    record("CASE %u %s scale=%u pixels=%u mismatches=%u rc=%d fault=%08x first=%u,%u:%06x/%06x iterations=%u elapsed_us=%u\n",
            mode, names[mode], scale, rc ? 0 : 480*272*scale*scale, errors, rc, (unsigned)ge_fault(ge),
            first_x, first_y, (unsigned)first, (unsigned)first_ref, repeats, elapsed);
    mismatches = errors;
    return rc;
}

static int show(unsigned mode, unsigned s, unsigned view, const uint32_t *actual, unsigned stride) {
    uint32_t *dst = gpu_display_buffer();
    for (unsigned y=0; y<544; ++y) for (unsigned x=0; x<960; ++x) {
        uint32_t ref = expected(mode, x*s/2, y*s/2, s);
        uint32_t gpu = actual[(y*s/2)*stride + x*s/2] & 0xffffff;
        dst[y*960+x] = 0xff000000 | (view == 0 ? gpu : view == 1 ? ref : gpu ^ ref);
    }
    /* A narrow status strip outside the compared image: mode block, view, scale, result. */
    for (unsigned y=0; y<12; ++y) for (unsigned x=0; x<960; ++x) {
        unsigned block = x / 68;
        dst[y*960+x] = block < CASES ? (block == mode ? 0xffffffff : 0xff404040) :
            block == 11 ? (0xff606060u << view) | 0xff000000 :
            block == 12 ? (s == 2 ? 0xffffffff : 0xff404040) : (mismatches ? 0xff0000ff : 0xff00ff00);
    }
    return gpu_present();
}

static int run_all(Ge *ge, const uint32_t **pixels, uint32_t *stride) {
    unsigned failed = 0;
    for (unsigned s=1; s<=2; ++s) for (unsigned c=0; c<CASES; ++c) {
        int rc = render(ge, c, s, REPEAT, pixels, stride);
        failed += rc != 0 || mismatches != 0;
    }
    record("SUITE cases=%u failed=%u\n", 2*CASES, failed);
    return failed ? -7 : 0;
}

int main(void) {
    SceUID file = sceIoOpen("ux0:data/gegpu0001.log", SCE_O_WRONLY | SCE_O_CREAT | SCE_O_TRUNC, 0666);
    if (file >= 0) { sceIoWrite(file, "START\n", 6); sceIoClose(file); }
    Ge *ge = ge_create();
    int rc = ge ? gpu_init() : -1;
    record("INIT rc=%d\n", rc);
    if (rc) goto done;
    const uint32_t *pixels = NULL;
    uint32_t stride;
    unsigned mode=0, scale=2, view=0, last=0;
    int suite = run_all(ge, &pixels, &stride);
    rc = render(ge, mode, scale, 1, &pixels, &stride);
    if (!rc) rc = show(mode, scale, view, pixels, stride);
    if (!rc) record("PRESENTED\n");
    unsigned idle = 0;
    while (!rc) {
        if (!(idle++ & 15)) {
            SceIoStat stop;
            if (sceIoGetstat("ux0:data/gegpu0001.stop", &stop) == 0) break;
        }
        SceCtrlData input = {0};
        sceCtrlPeekBufferPositive(0, &input, 1);
        unsigned pressed = input.buttons & ~last;
        last = input.buttons;
        if (pressed & SCE_CTRL_START) break;
        if (pressed & SCE_CTRL_RIGHT) mode = (mode+1)%CASES;
        if (pressed & SCE_CTRL_LEFT) mode = (mode+CASES-1)%CASES;
        if (pressed & SCE_CTRL_TRIANGLE) scale = 3-scale;
        if (pressed & SCE_CTRL_SQUARE) view = (view+1)%3;
        if (pressed & SCE_CTRL_CIRCLE) suite = run_all(ge, &pixels, &stride);
        if (pressed & (SCE_CTRL_LEFT|SCE_CTRL_RIGHT|SCE_CTRL_TRIANGLE|SCE_CTRL_CROSS|SCE_CTRL_CIRCLE))
            rc = render(ge, mode, scale, 1, &pixels, &stride);
        if (!rc && pressed) rc = show(mode, scale, view, pixels, stride);
        if (!pressed) sceDisplayWaitVblankStart();
    }
    if (!rc) rc = suite;
done:
    record("STOP rc=%d\n", rc);
    ge_destroy(ge);
    int cleanup = gpu_shutdown();
    record("DONE rc=%d cleanup=%d\n", rc, cleanup);
    sceKernelExitProcess(rc || cleanup);
    return rc || cleanup;
}
