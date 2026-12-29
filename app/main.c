/* SPDX-License-Identifier: GPL-3.0-or-later */
#include "gpu.h"
#include "meshes.h"
#include <psp2/ctrl.h>
#include <psp2/display.h>
#include <psp2/kernel/processmgr.h>
#include <psp2/io/fcntl.h>
#include <psp2/io/stat.h>
#include <psp2/power.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>

enum { RAM = 0x08000000, VERTICES = 2048, TRANSFER = 4096, TEXELS = 6144, CLUT = 8192, EXTRA = 16384, REPEAT = 4 };
static uint32_t ram[16384];
static uint8_t probe_memory[JOB_MEMORY];
static unsigned probe_size;
/* Video memory, for a recorded job that holds the pixels a buffer had. */
enum { VRAM_BASE = 0x04000000 };
static uint8_t vram_memory[2*1024*1024];
static uint32_t commands, cursor;
static unsigned mismatches;
static const unsigned other_logic[]={0,2,3,4,5,7,8,9,10,11,13,14,15};
static const char *names[] = {"clear", "rectangle", "depth less", "depth write disabled", "color mask", "scissor", "triangle", "transfer to vertices", "texture replace", "matrix transform", "alpha blend",
    "bgr565", "abgr5551", "abgr4444", "swizzled 8888", "clut4", "clut8", "clut16", "clut32", "dxt1", "dxt3", "dxt5", "fixed mip 1",
    "stencil replace", "stencil mask", "stencil zero", "rgb mask", "blend min", "blend max", "blend subtract", "blend reverse",
    "triangle strip", "triangle fan", "bezier patch", "spline patch", "directional light", "bone translation",
    "alpha never", "alpha always", "alpha equal", "alpha different", "alpha less", "alpha lequal", "alpha greater", "alpha gequal",
    "color never", "color always", "color equal", "color different", "cull cw", "cull ccw",
    "signed dither", "logic xor", "logic and", "logic copy inverted",
    "stencil invert", "stencil increment", "stencil decrement", "stencil partial replace", "texture upload reuse",
    "rgb bit mask", "blend absdiff", "blend fixed rgb", "texture decal", "texture env blend", "texture add",
    "vertex morph", "texture cache flush",
    "stencil depth fail replace", "stencil depth fail increment", "stencil depth fail decrement", "stencil depth fail invert",
    "depth never", "depth equal", "depth different", "depth lequal", "depth greater", "depth gequal",
    "texture repeat", "texture clamp edge",
    "frame 565", "frame 5551", "frame 4444", "frame buffer texture", "texture four wide", "depth range", "immediate vertices", "textured alpha test", "second draw buffer", "textured colour test", "textured line", "textured point", "indexed patch", "skinned patch", "texture matrix uv", "shade mapped uv", "projective texture matrix",
    "logic clear", "logic and reverse", "logic copy", "logic and inverted", "logic noop", "logic or",
    "logic nor", "logic equiv", "logic inverted", "logic or reverse", "logic or inverted", "logic nand",
    "logic set", "mip interpolation", "fog half", "fog whole", "narrow texture repeat", "depth range in through mode",
    "second colour", "projective texture last texel", "draw buffer repeated", "carried texture coordinates", "clear by transformed vertices", "texture past 512 texels", "through mode patch", "scissored triangles", "bands loaded in turn", "triangles past every edge", "stencil in every format", "opaque at every mip level", "buffer shrunk onto itself", "buffer copied along itself", "filters of one level", "corner of a drawn buffer", "rows below the region", "depth in whole steps", "depth of dropped pixels", "chain after other buffers", "one depth at any distance", "mip levels of any size", "every mip level by itself", "mip level of a span cut short", "mip level of a strip one pixel tall", "point samples at a negative repeat seam", "fixed mip interpolation at equal widths", "depth from video memory", "self-sampled texture cache flush", "clamped doubled specular blend", "textured depth range", "mirrored depth texture self-aliasing", "self-sampled texture 8-row cache bands", "masked writes in framebuffer feedback",
    "batched triangles past 256 and state breaks", "batched per-triangle params and linear depth", "indexed u8 u16 strips fans and vertex reuse", "framebuffer feedback around batched draws", "arena wraparound under batching", "kept texture after a readback",
    "own buffer sampled with no room left", "alpha behind opaque draws", "own buffer read beside draws with depth", "depth cleared in part after another buffer"};
enum { CASES = sizeof(names)/sizeof(names[0]) };
#include "panel.h"
static int results[CASES][2], menu=1;
static unsigned duration;
static uint8_t export_bmp[960*544*3];
#define BLUE 0x00a04418u
#define GREEN 0x0010c030u
#define RED 0x002040f0u
static const uint32_t tex_colors[] = { RED, GREEN, 0x00ff5030u, 0x0000f0f0u };
static const uint32_t primary[] = {0xff0000ff,0xff00ff00,0xffff0000,0xffffffff};

static void texture_data(unsigned format) {
    static const uint16_t packed[][4] = {
        {31,0x7e0,0xf800,0xffff}, {0x801f,0x83e0,0xfc00,0xffff}, {0xf00f,0xf0f0,0xff00,0xffff},
    };
    static const uint16_t dxt[] = {0xf800,0x07e0,31,0xffff};
    uint8_t *p = (uint8_t *)ram + TEXELS;
    memcpy((uint8_t *)ram+CLUT, primary, sizeof(primary));
    for (unsigned y=0;y<8;++y) for (unsigned x=0;x<8;++x) {
        unsigned i = (x>=4) + 2*(y>=4), k = y*8+x;
        if (format<3) memcpy(p+k*2, &packed[format][i], 2);
        else if (format==3) memcpy(p+(x/4)*128+y*16+(x%4)*4, &primary[i], 4);
        else if (format==4) p[y*16+x/2] |= i << (4*(x&1));
        else if (format==5) p[y*16+x] = (i<<2) | 3;
        else if (format==6) p[k*2] = i;
        else if (format==7) p[k*4] = i;
        else {
            unsigned block = i*(format==8 ? 8 : 16);
            memcpy(p+block+4, &dxt[i], 2);
            if (format!=8) memset(p+block+8, 255, 8);
        }
    }
}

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
static void texture_rect(unsigned x0,unsigned y0,unsigned x1,unsigned y1) {
    ram[cursor++]=0; vertex(x0,y0,10000,0xffffffff);
    ram[cursor++]=8|(8<<16); vertex(x1,y1,10000,0xffffffff);
    cmd(0x04,6<<16|2);
}
static void vertex_float(float x, float y, float z, uint32_t color) {
    float position[] = {x, y, z};
    ram[cursor++] = color;
    memcpy(ram + cursor, position, sizeof(position));
    cursor += 3;
}

/* A vertex of a shade mapped quad: colour, normal, position. */
static void vertex_normal(float nx, float ny, float x, float y, uint32_t color) {
    float fields[] = {nx, ny, 0.0f, x, y, 0.0f};
    ram[cursor++] = color;
    memcpy(ram + cursor, fields, sizeof(fields));
    cursor += 6;
}

/* Fills a drawn buffer with another one, or with one color. */
static void fill_buffer(unsigned to, unsigned stride, unsigned width, unsigned height, uint32_t color,
        unsigned from, unsigned from_stride, unsigned from_width, unsigned from_height) {
    cmd(0x9c, to); cmd(0x9d, 0x040000 | stride); cmd(0xd5, (height-1)<<10 | (width-1)); cmd(0x16, (height-1)<<10 | (width-1));
    cmd(0x01, cursor*4); cmd(0x1e, from_stride != 0);
    if (!from_stride) { cmd(0x12, 0x800000 | 0x100 | 0x1c); cmd(0x01, cursor*4); rect(0, 0, width, height, 10000, color); return; }
    unsigned across = 0, down = 0;
    while (1u<<across < from_width) across++;
    while (1u<<down < from_height) down++;
    cmd(0x12, 0x800000 | 0x100 | 0x1c | 2);
    cmd(0xa0, from); cmd(0xa8, 0x040000 | from_stride); cmd(0xb8, down<<8 | across);
    cmd(0xc3, 3); cmd(0xc6, 0x101); cmd(0xc7, 0x101); cmd(0xc9, 0x103); cmd(0xcb, 0);
    ram[cursor++] = 0; vertex(0, 0, 10000, 0xffffffff);
    ram[cursor++] = from_height<<16 | from_width; vertex(width, height, 10000, 0xffffffff);
    cmd(0x04, 6 << 16 | 2);
}

/* Not a case: the list case 134 runs after. */
enum { BUFFERS_BEFORE = 1000 };

static void fixture(unsigned mode) {
    memset(ram, 0, sizeof(ram));
    memset(vram_memory, 0, sizeof(vram_memory));
    commands = 0; cursor = VERTICES/4;
    cmd(0x10, 0x080000); cmd(0x01, VERTICES); cmd(0x12, 0x800000 | 0x100 | 0x1c);
    cmd(0x16, 271<<10 | 479); cmd(0x9c, 0); cmd(0x9d, 512); cmd(0xd2, mode>=80 && mode<=82 ? mode-80 : 3); cmd(0xd4, 0); cmd(0xd5, 271<<10 | 479);
    cmd(0xd6,0); cmd(0xd7,65535);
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
    if (mode>=37 && mode<=48) {
        if (mode<=44) { cmd(0x22,1); cmd(0xdb,0xf08f00 | (mode-37)); }
        else { cmd(0x27,1); cmd(0xd8,mode-45); cmd(0xd9,0xdead30); cmd(0xda,0xff); }
        rect(75,43,320,220,10000,GREEN|0x81000000);
        rect(200,95,460,243,25000,RED|0x40000000);
    }
    if (mode==49 || mode==50) { cmd(0x1d,1); cmd(0x9b,mode-49); }
    if (mode == 6 || mode==49 || mode==50) {
        cmd(0x12, 0x800000 | 0x180 | 0x1c); cmd(0x01, cursor*4);
        vertex_float(50.25f, 50.125f, 10000, RED);
        vertex_float(200.25f, 50.125f, 10000, RED);
        vertex_float(50.25f, 200.125f, 10000, GREEN);
        cmd(0x04, 3 << 16 | 3);
    }
    /* Two mip levels of one colour each, mixed half and half by a constant
     * level of one half: the GE mixes the levels its bias falls between. */
    if (mode==110 || mode==141) {
        for (unsigned i=0;i<64;i++) ram[TEXELS/4+i]=0xff000000|0x80c0e0;
        for (unsigned i=0;i<256;i++) ram[TEXELS/4+128+i]=0xff000000|0x204060;
        cmd(0x12, 0x800000 | 0x100 | 0x1c | 2); cmd(0x01, cursor*4);
        cmd(0xc3,3); cmd(0xc7,0x101); cmd(0xc9,0x103);
        cmd(0xa0,TEXELS+512); cmd(0xa8,0x080010); cmd(0xb8,0x0404);
        cmd(0xa1,TEXELS); cmd(0xa9,0x080008); cmd(0xb9,0x0303);
        if (mode==141) {
            // Same width as level zero, half the height. The right half of
            // the far level contributes its own texels, not far[x/2].
            cmd(0xa9,0x080010); cmd(0xb9,0x0304);
            for (unsigned i=0;i<128;i++) ram[TEXELS/4+i]=0xff000000|(i%16<8 ? 0x80c0e0 : 0x204060);
        }
        cmd(0xc2,0x10000); cmd(0xc6,6); cmd(0xc8,0x080001);
        cmd(0xcb,0); cmd(0x1e,1);
        ram[cursor++]=0; vertex(64,64,10000,0xffffffff);
        ram[cursor++]=0x100010; vertex(320,192,10000,0xffffffff);
        cmd(0x04, 6 << 16 | 2);
    }
    if (mode == 8 || (mode >= 11 && mode <= 22) || mode==59) {
        for (unsigned y=0; y<8; ++y) for (unsigned x=0; x<8; ++x)
            ram[TEXELS/4 + y*8 + x] = 0xff000000 | tex_colors[(x>=4) + 2*(y>=4)];
        cmd(0x12, 0x800000 | 0x100 | 0x1c | 2); cmd(0x01, cursor*4);
        cmd(0xa0, TEXELS); cmd(0xa8, 0x080008); cmd(0xb8, 0x0303);
        cmd(0xc3, 3); cmd(0xc7, 0x101); cmd(0xc9, 0x103);
        if (mode>=11 && mode<=21) {
            unsigned format = mode-11;
            memset((uint8_t *)ram+TEXELS,0,256);
            texture_data(format);
            cmd(0xc3, format);
            if (format==3) cmd(0xc2,1);
            if (format>=4 && format<=7) {
                cmd(0xb0,CLUT); cmd(0xb1,0x080000); cmd(0xc5,format==5 ? 0x30b : 0xff03);
                cmd(0xc4,1);
                if (format<=5) cmd(0xa8,0x080000 | (format==4 ? 32 : 16));
            }
        }
        if (mode==22) {
            cmd(0xa0,TEXELS+512); cmd(0xa8,0x080010); cmd(0xb8,0x0404);
            cmd(0xa1,TEXELS); cmd(0xa9,0x080008); cmd(0xb9,0x0303);
            cmd(0xc2,0x10000); cmd(0xc6,4); cmd(0xc8,0x100001);
        }
        cmd(0xcb, 0); cmd(0x1e, 1);
        ram[cursor++] = 0; vertex(64, 64, 10000, 0xffffffff);
        ram[cursor++] = mode==22 ? 0x100010 : 0x80008; vertex(320, 192, 10000, 0xffffffff);
        cmd(0x04, 6 << 16 | 2);
        if (mode==59) {
            ram[cursor++] = 0; vertex(336, 64, 10000, 0xffffffff);
            ram[cursor++] = 0x80008; vertex(464, 192, 10000, 0xffffffff);
            cmd(0x04, 6 << 16 | 2);
        }
    }
    if (mode==67) {
        memset((uint8_t *)ram+TEXELS,0,256);
        for(unsigned i=0;i<64;i++){ ram[TEXELS/4+i]=0xffff0000; ram[TRANSFER/4+i]=0xff0000ff; }
        cmd(0x12,0x800000|0x100|0x1c|2); cmd(0x01,cursor*4);
        cmd(0xa0,TEXELS);cmd(0xa8,0x080008);cmd(0xb8,0x0303);cmd(0xc3,3);cmd(0xc7,0x101);cmd(0xc9,0x103);cmd(0x1e,1);
        texture_rect(64,64,192,128);
        cmd(0xb2,TRANSFER);cmd(0xb3,0x080008);cmd(0xb4,TEXELS);cmd(0xb5,0x080008);
        cmd(0xeb,0);cmd(0xec,0);cmd(0xee,7|(7<<10));cmd(0xea,1);
        texture_rect(224,64,352,128);
        cmd(0xcb,0);
        texture_rect(64,144,192,208);
    }
    if (mode==31 || mode==32) {
        vertex(75,43,0,GREEN); vertex(320,43,0,GREEN);
        vertex(mode==31?75:320,220,0,GREEN); vertex(mode==31?320:75,220,0,GREEN);
        cmd(4, ((mode==31?4:5)<<16)|4);
    }
    if (mode == 9 || (mode>=33 && mode<=36) || mode==66 || (mode>=92 && mode<=96) || mode==111 || mode==112 || mode==115 || mode==116 || mode==119 || mode==144) {
        static const float world[] = {1,0,0, 0,1,0, 0,0,1, .125f,-.0625f,0};
        static const float view[] = {1,0,0, 0,1,0, 0,0,1, 0,0,0};
        static const float proj[] = {.5f,0,0,0, 0,.5f,0,0, 0,0,1,0, 0,0,0,1};
        cmd(0x12, 0x180 | 0x1c); cmd(0x01, cursor*4);
        cmd(0x3a, 0); for (unsigned i=0; i<12; ++i) cmd_float(0x3b, world[i]);
        cmd(0x3c, 0); for (unsigned i=0; i<12; ++i) cmd_float(0x3d, view[i]);
        cmd(0x3e, 0); for (unsigned i=0; i<16; ++i) cmd_float(0x3f, proj[i]);
        cmd_float(0x42, 256); cmd_float(0x43, 256); cmd_float(0x44, 32767);
        cmd_float(0x45, 80.125f); cmd_float(0x46, 89.125f); cmd_float(0x47, 32768);
        if (mode==115 || mode==144) {
            /* Separate specular lighting: the highlight is a second colour,
             * which the GE adds once the texture has replaced the first
             * (ppsspp-ref Software/Rasterizer.cpp). The light, the normal
             * and the viewer are on one line, so it has its full strength.
             * Case 144 doubles it and multiplies against the destination:
             * the summed source must clamp to 255 before blending. */
            for (unsigned i=0; i<64; ++i) ram[TEXELS/4 + i] = 0xff0000ff;
            cmd(0xa0, TEXELS); cmd(0xa8, 0x080008); cmd(0xb8, 0x0303);
            cmd(0xc3, 3); cmd(0xc7, 0x101); cmd(0xc9, mode==144 ? 0x10103 : 0x103); cmd(0xcb, 0); cmd(0x1e, 1);
            if (mode==144) { cmd(0x21, 1); cmd(0xdf, 0x00a0); cmd(0xe0, 0); cmd(0xe1, 0); }
            cmd(0x12, 0x1fc); cmd(0x17, 1); cmd(0x18, 1); cmd(0x5e, 1); cmd(0x5f, 1);
            cmd_float(0x65, 1); cmd(0x91, 0xffffff); cmd(0x57, 0x00ff00); cmd_float(0x5b, 1);
            static const unsigned char corner[] = {0,0, 1,0, 0,1, 1,0, 1,1, 0,1};
            for (unsigned i=0;i<6;i++) {
                float fields[] = {0, 0, 1, corner[2*i], corner[2*i+1], 0};
                ram[cursor++] = 0xffffffff;
                memcpy(ram + cursor, fields, sizeof(fields));
                cursor += 6;
            }
            cmd(0x04, 3 << 16 | 6);
        } else if (mode==116) {
            /* Where the third coordinate a texture matrix gives is not
             * positive the GE samples the last texel (ppsspp-ref
             * Software/Rasterizer.cpp). Here it is minus one all over. */
            for (unsigned ty=0; ty<4; ++ty) for (unsigned tx=0; tx<4; ++tx)
                ram[TEXELS/4 + ty*4 + tx] = 0xff000000 | tex_colors[(tx>=2) + 2*(ty>=2)];
            cmd(0xa0, TEXELS); cmd(0xa8, 0x080004); cmd(0xb8, 0x0202);
            cmd(0xc3, 3); cmd(0xc7, 0x101); cmd(0xc9, 0x103); cmd(0xcb, 0); cmd(0x1e, 1);
            cmd(0xc0, 1);
            static const float tgen[] = {1,0,0, 0,1,0, 0,0,0, 0,0,-1};
            cmd(0x40, 0); for (unsigned i=0;i<12;i++) cmd_float(0x41, tgen[i]);
            static const unsigned char corner[] = {0,0, 1,0, 0,1, 1,0, 1,1, 0,1};
            for (unsigned i=0;i<6;i++) vertex_float(corner[2*i], corner[2*i+1], 0, 0xffffffff);
            cmd(0x04, 3 << 16 | 6);
        } else if (mode==119) {
            /* A clear whose vertices go through the matrices like any
             * other draw's. */
            static const unsigned char corner[] = {0,0, 1,0, 0,1, 1,0, 1,1, 0,1};
            cmd(0xd3, 0x501);
            for (unsigned i=0;i<6;i++) vertex_float(corner[2*i], corner[2*i+1], 0, GREEN);
            cmd(0x04, 3 << 16 | 6);
            cmd(0xd3, 0);
        } else if (mode==96) {
            /* A projective texture matrix: the GE divides the coordinates it
             * generates by the third one, per pixel, so u walks the texture
             * unevenly across an evenly spaced quad (ppsspp-ref
             * Rasterizer.cpp, where the numerator and the denominator share
             * the perspective weights). s is twice the model x, q is one
             * plus it, so u = 2x/(1+x), and t keeps v in the third row. */
            for (unsigned ty=0; ty<4; ++ty) for (unsigned tx=0; tx<4; ++tx)
                ram[TEXELS/4 + ty*4 + tx] = 0xff000000 | tex_colors[(tx>=2) + 2*(ty>=2)];
            cmd(0xa0, TEXELS); cmd(0xa8, 0x080004); cmd(0xb8, 0x0202);
            cmd(0xc3, 3); cmd(0xc7, 0x101); cmd(0xc9, 0x103); cmd(0xcb, 0); cmd(0x1e, 1);
            cmd(0xc0, 1);
            static const float tgen[] = {2,.625f,1, 0,0,0, 0,0,0, 0,.625f,1};
            cmd(0x40, 0); for (unsigned i=0;i<12;i++) cmd_float(0x41, tgen[i]);
            static const unsigned char corner[] = {0,0, 1,0, 0,1, 1,0, 1,1, 0,1};
            for (unsigned i=0;i<6;i++) vertex_float(corner[2*i], corner[2*i+1], 0, 0xffffffff);
            cmd(0x04, 3 << 16 | 6);
        } else if (mode==95) {
            /* Shade mapping: the GE takes one texture coordinate from each
             * of two lights, the cosine between the light and the vertex's
             * normal moved into 0..1, whether or not lighting is enabled
             * (ppsspp-ref Lighting::GenerateLightST). Four quads, each with
             * a normal of its own, so each lands in a block of the texture:
             * light 0 points along x and light 1 along y, so a normal of
             * (+-0.6, +-0.8) gives coordinates of 0.2 or 0.8 and 0.1 or
             * 0.9. */
            for (unsigned ty=0; ty<4; ++ty) for (unsigned tx=0; tx<4; ++tx)
                ram[TEXELS/4 + ty*4 + tx] = 0xff000000 | tex_colors[(tx>=2) + 2*(ty>=2)];
            cmd(0xa0, TEXELS); cmd(0xa8, 0x080004); cmd(0xb8, 0x0202);
            cmd(0xc3, 3); cmd(0xc7, 0x101); cmd(0xc9, 0x103); cmd(0xcb, 0); cmd(0x1e, 1);
            cmd(0x12, 0x1fc);
            cmd(0x5f, 0); cmd(0x60, 0);
            cmd_float(0x63, 1); cmd_float(0x67, 1);
            cmd(0xc0, 2); cmd(0xc1, 1 << 8);
            static const unsigned char corner[] = {0,0, 1,0, 0,1, 1,0, 1,1, 0,1};
            for (unsigned quad=0; quad<4; ++quad) {
                float nx = quad & 1 ? .6f : -.6f, ny = quad & 2 ? .8f : -.8f;
                float x0 = quad & 1 ? .75f : 0.0f, y0 = quad & 2 ? .75f : 0.0f;
                for (unsigned i=0;i<6;i++)
                    vertex_normal(nx, ny, x0 + .5f*corner[2*i], y0 + .5f*corner[2*i+1], 0xffffffff);
            }
            cmd(0x04, 3 << 16 | 24);
        } else if (mode==94) {
            /* Texture coordinates the GE generates from the vertex instead
             * of reading them: the texture matrix over the model position,
             * which maps the unit square the quad spans onto the whole
             * texture (ppsspp-ref TransformUnit.cpp GETexGen). The vertex
             * format carries no coordinates at all. */
            for (unsigned ty=0; ty<4; ++ty) for (unsigned tx=0; tx<4; ++tx)
                ram[TEXELS/4 + ty*4 + tx] = 0xff000000 | tex_colors[(tx>=2) + 2*(ty>=2)];
            cmd(0xa0, TEXELS); cmd(0xa8, 0x080004); cmd(0xb8, 0x0202);
            cmd(0xc3, 3); cmd(0xc7, 0x101); cmd(0xc9, 0x103); cmd(0xcb, 0); cmd(0x1e, 1);
            cmd(0xc0, 1);
            static const float tgen[] = {1,0,0, 0,1,0, 0,0,0, 0,0,1};
            cmd(0x40, 0); for (unsigned i=0;i<12;i++) cmd_float(0x41, tgen[i]);
            static const unsigned char corner[] = {0,0, 1,0, 0,1, 1,0, 1,1, 0,1};
            for (unsigned i=0;i<6;i++) vertex_float(corner[2*i], corner[2*i+1], 0, 0xffffffff);
            cmd(0x04, 3 << 16 | 6);
        } else if (mode==111 || mode==112) {
            /* Fog: the factor is (view z + FOG_END) * FOG_SCALE, cut to
             * eight bits per vertex, and the GE mixes the fog colour in by
             * it (ppsspp-ref TransformUnit.cpp GEFogFactor, DrawPixel.cpp,
             * which rounds the mix up). The quad sits at view z zero, so
             * the factor is the two registers alone: half of the way for one
             * case, past the end for the other, which leaves the fog colour
             * alone on the quad. */
            cmd(0x1f,1); cmd(0xcf,0x204060);
            cmd_float(0xcd,1); cmd_float(0xce,mode==111?.5f:0);
            static const unsigned char fogged[] = {0,0, 1,0, 0,1, 1,0, 1,1, 0,1};
            for (unsigned i=0;i<6;i++) vertex_float(fogged[2*i], fogged[2*i+1], 0, GREEN);
            cmd(0x04, 3 << 16 | 6);
        } else if (mode==33 || mode==34 || mode==92 || mode==93) {
            cmd(0x36,0x0808); cmd(0x37,0);
            /* The same patch as case 33, read through an index list that
             * reverses the order its control points are stored in, or
             * skinned at its control points by a bone that moves it. */
            if (mode==92) cmd(0x12, 0x180 | 0x1c | 0x1000);
            if (mode==93) {
                cmd(0x12, 0x180 | 0x1c | 0x600);
                cmd(0x2a,0); for (unsigned i=0;i<12;i++) cmd_float(0x2b,i==9?.5f:view[i]);
            }
            for (unsigned j=0;j<4;j++) for (unsigned i=0;i<4;i++) {
                if (mode==93) ram[cursor++]=0x3f800000;
                vertex_float((mode==92?3-i:i)*.5f,(mode==92?3-j:j)*.25f,0,GREEN);
            }
            if (mode==92) {
                unsigned at=cursor;
                for (unsigned k=0;k<16;k++) ((uint16_t *)(ram+at))[k]=(uint16_t)(15-k);
                cursor+=8;
                cmd(0x02, at*4);
            }
            cmd(mode==34?6:5,mode==34?0xf0404:0x404);
        } else {
            if (mode==35) {
                cmd(0x12,0x1fc); cmd(0x17,1); cmd(0x18,1); cmd(0x5f,0);
                cmd_float(0x65,1); cmd(0x90,0xffffff); cmd(0x56,GREEN);
            }
            if (mode==36) {
                cmd(0x12,0x79c); cmd(0x2a,0);
                for (unsigned i=0;i<12;i++) cmd_float(0x2b,i==9?.5f:view[i]);
            }
            if (mode==66) {
                cmd(0x12,0x4019c);
                cmd_float(0x2c,.5f); cmd_float(0x2d,.5f);
            }
            for (unsigned i=0;i<3;i++) {
                if (mode==36) ram[cursor++]=0x3f800000;
                if (mode==35) {
                    ram[cursor++]=RED; ram[cursor++]=0; ram[cursor++]=0; ram[cursor++]=0x3f800000;
                    ram[cursor++]=i==1?0x3f800000:0; ram[cursor++]=i==2?0x3f800000:0; ram[cursor++]=0;
                } else {
                    vertex_float(i==1,i==2,0,i==2?GREEN:RED);
                    if (mode==66) vertex_float((i==1)+1,i==2,0,i==2?RED:GREEN);
                }
            }
            cmd(0x04, 3 << 16 | 3);
        }
    }
    if (mode == 10) {
        cmd(0xdf, 0x32); cmd(0x21, 1);
        rect(75, 43, 320, 220, 10000, 0x7d000000 | GREEN);
        rect(200, 95, 460, 243, 25000, 0xb1000000 | RED);
    }
    if (mode>=23 && mode<=25) {
        cmd(0xe9,0); cmd(0xd3,0x201); rect(0,0,480,272,0,0x12000000); cmd(0xd3,0);
        cmd(0x24,1); cmd(0xdc,0xff3701); cmd(0xdd,(mode==25 ? 1 : 2)<<16);
        cmd(0xe8,0xffffff); rect(75,43,320,220,10000,RED);
        cmd(0xe8,0); cmd(0xdd,0); cmd(0xdc,mode==25 ? 0xff0002 : mode==24 ? 0xf03002 : 0xff3702);
        rect(0,0,480,272,0,GREEN);
    }
    if (mode>=26 && mode<=30) {
        static const unsigned eq[] = {0,3,4,1,2};
        if (mode==26) cmd(0xe8,0x00ff00);
        else { cmd(0xdf,eq[mode-26]<<8 | 0x32); cmd(0x21,1); }
        rect(75,43,320,220,10000,0x7d000000|GREEN);
    }
    if (mode==51) {
        for (unsigned row=0; row<4; ++row) cmd(0xe2+row,0xf871);
        cmd(0x20,1);
        rect(75,43,320,220,10000,GREEN);
    }
    if (mode>=52 && mode<=54) {
        static const unsigned op[]={6,1,12};
        cmd(0xe6,op[mode-52]); cmd(0x28,1);
        rect(75,43,320,220,10000,GREEN);
    }
    /* The thirteen logic operations the three cases above leave out, over
     * the same green on blue. */
    if (mode>=97 && mode<=109) {
        cmd(0xe6,other_logic[mode-97]); cmd(0x28,1);
        rect(75,43,320,220,10000,GREEN);
    }
    if (mode>=55 && mode<=58) {
        static const unsigned op[]={3,4,5,2};
        cmd(0xe9,0); cmd(0xd3,0x201); rect(0,0,480,272,0,0x12000000); cmd(0xd3,0);
        cmd(0x24,1); cmd(0xdc,0xff3701); cmd(0xdd,op[mode-55]<<16);
        cmd(0xe9,mode==58?0xf0:0); cmd(0xe8,0xffffff);
        rect(75,43,320,220,10000,RED);
    }
    if (mode>=80 && mode<=82) rect(75,43,320,220,10000,GREEN);
    if (mode>=68 && mode<=71) {
        /* The depth test rejects every fragment, so only the depth-fail
         * stencil operation runs: color must stay as the clear left it. */
        static const unsigned op[]={2,4,5,3};
        cmd(0xe9,0); cmd(0xd3,0x201); rect(0,0,480,272,0,0x12000000); cmd(0xd3,0);
        cmd(0x24,1); cmd(0xdc,0xff3701); cmd(0xdd,op[mode-68]<<8);
        cmd(0x23,1); cmd(0xde,4); cmd(0xe7,1);
        rect(75,43,320,220,60000,RED);
    }
    if (mode>=72 && mode<=77) {
        /* Three rectangles below, at and above the cleared depth, with depth
         * writes off so each is compared against the clear. */
        static const unsigned func[]={0,2,3,5,6,7};
        cmd(0x23,1); cmd(0xde,func[mode-72]); cmd(0xe7,1);
        rect(20,43,160,220,40000,GREEN);
        rect(170,43,310,220,50000,GREEN);
        rect(320,43,460,220,60000,GREEN);
    }
    if (mode==86) {
        /* Vertices given as registers rather than read from memory: three of
         * them, screen coordinates in 1/16 of a pixel biased by 0x8000, the
         * kind of primitive in the first command and the rest continuing it
         * (ppsspp-ref GPUCommon.cpp Execute_ImmVertexAlphaPrim). */
        cmd(0x12, 0x800000 | 0x100 | 0x1c);
        const unsigned xs[3] = {100, 380, 100}, ys[3] = {60, 60, 220};
        for (unsigned i = 0; i < 3; i++) {
            cmd(0xf0, 0x8000 + xs[i]*16); cmd(0xf1, 0x8000 + ys[i]*16);
            cmd(0xf2, 10000); cmd(0xf6, GREEN & 0xffffff);
            cmd(0xf7, (i ? 7u : 3u) << 8 | 255);
        }
    }
    if (mode==117) {
        /* A drawn buffer read as a texture that repeats twice each way. */
        cmd(0x9c, 0x88000);
        rect(0,0,64,64,10000,RED); rect(0,0,32,64,10000,GREEN);
        cmd(0x9c, 0);
        cmd(0x12, 0x800000 | 0x100 | 0x1c | 2); cmd(0x01, cursor*4);
        cmd(0xa0, 0x88000); cmd(0xa8, 0x040000 | 512); cmd(0xb8, 0x0606);
        cmd(0xc3, 3); cmd(0xc7, 0); cmd(0xc9, 0x103);
        cmd(0xcb, 0); cmd(0x1e, 1);
        ram[cursor++] = 0; vertex(64, 64, 10000, 0xffffffff);
        ram[cursor++] = 128<<16 | 128; vertex(320, 192, 10000, 0xffffffff);
        cmd(0x04, 6 << 16 | 2);
    }
    if (mode==118) {
        /* A format without texture coordinates takes the last ones any draw
         * read, here an untextured one's last vertex (ppsspp-ref
         * TransformUnit::ReadVertex). */
        for (unsigned y=0; y<8; ++y) for (unsigned x=0; x<8; ++x)
            ram[TEXELS/4 + y*8 + x] = 0xff000000 | tex_colors[(x>=4) + 2*(y>=4)];
        cmd(0xa0, TEXELS); cmd(0xa8, 0x080008); cmd(0xb8, 0x0303);
        cmd(0xc3, 3); cmd(0xc7, 0x101); cmd(0xc9, 0x103); cmd(0xcb, 0);
        cmd(0x12, 0x800000 | 0x100 | 0x1c | 2); cmd(0x01, cursor*4);
        ram[cursor++] = 1<<16 | 1; vertex(0, 0, 10000, BLUE);
        ram[cursor++] = 6<<16 | 1; vertex(8, 8, 10000, BLUE);
        cmd(0x04, 6 << 16 | 2);
        cmd(0x12, 0x800000 | 0x100 | 0x1c); cmd(0x01, cursor*4); cmd(0x1e, 1);
        rect(64, 64, 320, 192, 10000, 0xffffffff);
    }
    if (mode==120) {
        /* The GE addresses 512 texels along a side. A texture that says it
         * is 1024 tall starts over there (ppsspp-ref Sampler.cpp). Four bits
         * a texel and rows of sixteen bytes: the top half is one colour and
         * the bottom the other. */
        memset((uint8_t *)vram_memory + 0x100000, 0x00, 256*16);
        memset((uint8_t *)vram_memory + 0x101000, 0x11, 256*16);
        ram[CLUT/4] = 0xff000000 | RED; ram[CLUT/4+1] = 0xff000000 | GREEN;
        cmd(0xb0, CLUT); cmd(0xb1, 0x080000); cmd(0xc5, 0xff03); cmd(0xc4, 1);
        cmd(0x12, 0x800000 | 0x100 | 0x1c | 2); cmd(0x01, cursor*4);
        cmd(0xa0, 0x100000); cmd(0xa8, 0x040000 | 32); cmd(0xb8, 0x0a05);
        cmd(0xc3, 4); cmd(0xc7, 0); cmd(0xc9, 0x103);
        cmd(0xcb, 0); cmd(0x1e, 1);
        ram[cursor++] = 0; vertex(64, 8, 10000, 0xffffffff);
        ram[cursor++] = 1024<<16 | 32; vertex(320, 264, 10000, 0xffffffff);
        cmd(0x04, 6 << 16 | 2);
    }
    if (mode==121) {
        /* A patch of points on the screen: its vertices are on the screen
         * too, and take no matrix. */
        cmd(0x12, 0x800000 | 0x180 | 0x1c); cmd(0x01, cursor*4);
        cmd(0x36, 0x0808); cmd(0x37, 0);
        for (unsigned j=0;j<4;j++) for (unsigned i=0;i<4;i++) vertex_float(96+i*64, 81+j*32, 10000, GREEN);
        cmd(5, 0x404);
    }
    if (mode==122) {
        /* Triangles that leave the scissor on every side, plain and textured.
         * None of its edges lies on one of GXM's 32-pixel tiles. */
        cmd(0xd4, 65<<10 | 91); cmd(0xd5, 174<<10 | 257);
        for (unsigned i=0;i<64;i++) ram[TEXELS/4+i]=0xff000000|RED;
        cmd(0x12, 0x800000 | 0x100 | 0x1c | 2);
        cmd(0xa0, TEXELS); cmd(0xa8, 0x080008); cmd(0xb8, 0x0303);
        cmd(0xc3, 3); cmd(0xc7, 0x101); cmd(0xc9, 0x103); cmd(0xcb, 0);
        for (unsigned half=0; half<2; ++half) {
            static const uint8_t corner[6][2] = {{0,0}, {1,0}, {0,1}, {1,0}, {1,1}, {0,1}};
            cmd(0x1e, half); cmd(0x01, cursor*4);
            for (unsigned i=0;i<6;i++) {
                ram[cursor++] = 0;
                vertex(half ? 176+corner[i][0]*224 : corner[i][0]*176, 8+corner[i][1]*240, 10000, GREEN);
            }
            cmd(0x04, 3 << 16 | 6);
        }
    }
    if (mode==123) {
        /* Two bands of one buffer fetched from memory one after the other,
         * as many rows each: the second must not be given the first one's
         * pixels. Block transfers put them there, and a draw into each
         * band's first column is what fetches it. */
        for (unsigned i=0; i<64*64; ++i) {
            const uint32_t colors[2] = {GREEN, RED};
            memcpy(vram_memory + 0x1c0000 + i*4, &colors[i>=32*64], 4);
        }
        cmd(0xb2, 0x1c0000); cmd(0xb3, 0x040000 | 64);
        cmd(0xb4, 0x88000); cmd(0xb5, 0x040000 | 512);
        cmd(0xeb, 0); cmd(0xec, 0); cmd(0xee, 63<<10 | 63); cmd(0xea, 1);
        cmd(0x9c, 0x88000); rect(0,0,1,32,10000,GREEN); rect(0,32,1,64,10000,RED);
        cmd(0x9c, 0);
        cmd(0x12, 0x800000 | 0x100 | 0x1c | 2); cmd(0x01, cursor*4);
        cmd(0xa0, 0x88000); cmd(0xa8, 0x040000 | 512); cmd(0xb8, 0x0505);
        cmd(0xc3, 3); cmd(0xc7, 0x101); cmd(0xc9, 0x103);
        cmd(0xcb, 0); cmd(0x1e, 1);
        for (unsigned band=0; band<2; ++band) {
            cmd(0xa0, 0x88000 + band*32*2048); cmd(0x01, cursor*4);
            ram[cursor++] = 0; vertex(64, 64+band*64, 10000, 0xffffffff);
            ram[cursor++] = 32<<16 | 32; vertex(320, 128+band*64, 10000, 0xffffffff);
            cmd(0x04, 6 << 16 | 2);
        }
    }
    if (mode==124) {
        /* A fan that covers the whole buffer from far outside it, so that its
         * planes are steep at the buffer's own edges: the first row and
         * column are as much inside the scissor as any other. */
        static const float rim[9][2] = {{-731.3f,-412.7f}, {211.9f,-633.1f}, {1207.7f,-389.3f}, {1391.1f,127.9f},
            {1173.3f,811.7f}, {263.3f,927.1f}, {-689.9f,773.3f}, {-817.1f,141.7f}, {-731.3f,-412.7f}};
        cmd(0x12, 0x800000 | 0x180 | 0x1c); cmd(0x01, cursor*4);
        vertex_float(233.3f, 131.9f, 10000, GREEN);
        for (unsigned i=0;i<9;i++) vertex_float(rim[i][0], rim[i][1], 10000, GREEN);
        cmd(0x04, 5 << 16 | 10);
    }
    if (mode==125) {
        /* The stencil of each pixel format, seen through the alpha of a
         * texture: one count from nothing is the smallest step the format
         * has. 565 has none, which a test against 0 passes. Every format
         * holds this green exactly. */
        static const unsigned counted[4] = {0, 255, 17, 1};
        cmd(0xe9, 0);
        for (unsigned format=0; format<4; ++format) {
            cmd(0x9c, 0x88000); cmd(0xd2, format);
            cmd(0x12, 0x800000 | 0x100 | 0x1c); cmd(0x1e, 0); cmd(0x22, 0);
            cmd(0xd3, 0x301); rect(0,0,64,64,0,RED); cmd(0xd3, 0);
            cmd(0x24, 1); cmd(0xdc, 0xff0000 | (format ? 1 : 2)); cmd(0xdd, 0x040000);
            rect(0,0,64,64,10000,0x0000ff00);
            cmd(0x24, 0); cmd(0x9c, 0); cmd(0xd2, 3);
            cmd(0x12, 0x800000 | 0x100 | 0x1c | 2); cmd(0x01, cursor*4);
            cmd(0xa0, 0x88000); cmd(0xa8, 0x040000 | 512); cmd(0xb8, 0x0606);
            cmd(0xc3, format); cmd(0xc7, 0x101); cmd(0xc9, 0x103);
            cmd(0xcb, 0); cmd(0x1e, 1);
            cmd(0x22, 1); cmd(0xdb, 0xff0000 | counted[format]<<8 | (format ? 2 : 1));
            ram[cursor++] = 0; vertex(32+format*104, 64, 10000, 0xffffffff);
            ram[cursor++] = 64<<16 | 64; vertex(96+format*104, 128, 10000, 0xffffffff);
            cmd(0x04, 6 << 16 | 2);
        }
    }
    if (mode==126) {
        /* Three mip levels of one opaque colour on a floor that runs away
         * from the eye, so that every mix of two of them is drawn, and the
         * first alone, magnified, where it is nearest: each is that colour
         * still, as opaque as before (an alpha test asks). */
        static const float one[] = {1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
        static const float away[] = {1,0,0,0, 0,1,0,0, 0,0,0.5f,1, 0,0,0,0};
        static const float corner[6][3] = {{80,60,1}, {336,60,1}, {80,220,3}, {336,60,1}, {336,220,3}, {80,220,3}};
        for (unsigned i=0;i<64;i++) ram[TEXELS/4+i]=0xff000000|GREEN;
        cmd(0x3a, 0); for (unsigned i=0; i<12; ++i) cmd_float(0x3b, one[i + i/3]);
        cmd(0x3c, 0); for (unsigned i=0; i<12; ++i) cmd_float(0x3d, one[i + i/3]);
        cmd(0x3e, 0); for (unsigned i=0; i<16; ++i) cmd_float(0x3f, away[i]);
        cmd_float(0x42, 256); cmd_float(0x43, 256); cmd_float(0x44, 65280);
        cmd_float(0x45, 0); cmd_float(0x46, 0); cmd_float(0x47, 0);
        cmd_float(0x48, 1); cmd_float(0x49, 1); cmd_float(0x4a, 0); cmd_float(0x4b, 0);
        cmd(0x4c, 0); cmd(0x4d, 0); cmd(0x1c, 1);
        for (unsigned level=0; level<3; ++level) {
            cmd(0xa0+level, TEXELS); cmd(0xa8+level, 0x080008); cmd(0xb8+level, 0x0303 - level*0x0101);
        }
        cmd(0xc2, 0x020000); cmd(0xc3, 3); cmd(0xc6, 0x0107); cmd(0xc7, 0); cmd(0xc8, 0xf00002);
        cmd_float(0xd0, 1); cmd(0xc9, 0x103); cmd(0xcb, 0); cmd(0x1e, 1);
        cmd(0x22, 1); cmd(0xdb, 0xffff02);
        cmd(0x12, 0x180 | 0x1c | 3); cmd(0x01, cursor*4);
        for (unsigned i=0; i<6; ++i) {
            float w = corner[i][2], uv[2] = {(corner[i][0]-80)/256, (corner[i][1]-60)/160};
            memcpy(ram + cursor, uv, sizeof(uv)); cursor += 2;
            vertex_float(corner[i][0]/256*w, corner[i][1]/256*w, w, 0xffffffff);
        }
        cmd(0x04, 3 << 16 | 6);
    }
    if (mode==129) {
        /* Columns of red and green, halved by a texture that is nearest when
         * minified and linear when magnified, then doubled by one that is
         * the other way round: nearest both times. */
        for (unsigned i=0; i<64; ++i) ram[TEXELS/4+i] = 0xff000000 | (i&1 ? GREEN : RED);
        cmd(0xa0, TEXELS); cmd(0xa8, 0x080008); cmd(0xb8, 0x0303);
        cmd(0xc2, 0); cmd(0xc3, 3); cmd(0xc7, 0); cmd(0xc8, 0); cmd(0xc9, 0x103);
        cmd(0xcb, 0); cmd(0x1e, 1);
        for (unsigned i=0; i<2; ++i) {
            unsigned size = i ? 32 : 128;
            cmd(0xc6, i ? 0x0001 : 0x0100);
            cmd(0x12, 0x800000 | 0x100 | 0x1c | 2); cmd(0x01, cursor*4);
            ram[cursor++] = 0; vertex(i*64, 0, 10000, 0xffffffff);
            ram[cursor++] = size<<16 | size; vertex(i*64+64, 64, 10000, 0xffffffff);
            cmd(0x04, 6 << 16 | 2);
        }
    }
    if (mode==130) {
        /* A texture that is the corner of a larger drawn buffer, magnified
         * with linear filtering and clamped: the green ends at its edge and
         * nothing of the red beyond it is mixed in. */
        cmd(0x9c, 0x88000); rect(0,0,64,64,10000,RED); rect(0,0,32,32,10000,GREEN);
        cmd(0x9c, 0);
        cmd(0x12, 0x800000 | 0x100 | 0x1c | 2); cmd(0x01, cursor*4);
        cmd(0xa0, 0x88000); cmd(0xa8, 0x040000 | 512); cmd(0xb8, 0x0505);
        cmd(0xc3, 3); cmd(0xc6, 0x101); cmd(0xc7, 0x101); cmd(0xc9, 0x103);
        cmd(0xcb, 0); cmd(0x1e, 1);
        ram[cursor++] = 0; vertex(0, 0, 10000, 0xffffffff);
        ram[cursor++] = 32<<16 | 32; vertex(256, 256, 10000, 0xffffffff);
        cmd(0x04, 6 << 16 | 2);
    }
    if (mode==131) {
        /* Rows drawn below the region of the draw that samples them, which
         * is in the same buffer. */
        cmd(0x16, 295<<10 | 479); cmd(0xd5, 295<<10 | 479);
        rect(0,272,480,296,10000,GREEN);
        cmd(0x16, 271<<10 | 479); cmd(0xd5, 271<<10 | 479);
        cmd(0x12, 0x800000 | 0x100 | 0x1c | 2); cmd(0x01, cursor*4);
        cmd(0xa0, 0); cmd(0xa8, 0x040000 | 512); cmd(0xb8, 0x0909);
        cmd(0xc3, 3); cmd(0xc7, 0x101); cmd(0xc9, 0x103);
        cmd(0xcb, 0); cmd(0x1e, 1);
        ram[cursor++] = 272<<16; vertex(0, 0, 10000, 0xffffffff);
        ram[cursor++] = 296<<16 | 480; vertex(480, 24, 10000, 0xffffffff);
        cmd(0x04, 6 << 16 | 2);
    }
    if (mode==BUFFERS_BEFORE) {
        for (unsigned i=0; i<3; ++i) fill_buffer(0x88000 + i*0x4000, 64, 64, 64, RED, 0, 0, 0, 0);
        fill_buffer(0, 512, 256, 128, 0, 0x90000, 64, 64, 64);
    }
    if (mode==134) {
        /* A picture handed down and up again through smaller buffers, after a
         * list whose own buffers were of other sizes: whatever kept those must
         * not stand in for these. */
        rect(0, 0, 480, 272, 10000, GREEN);
        fill_buffer(0xcc000, 128, 128, 64, 0, 0, 512, 480, 272);
        for (unsigned i=0; i<3; ++i) {
            fill_buffer(0xd4000, 64, 64, 32, 0, 0xcc000, 128, 128, 64);
            fill_buffer(0xd6000, 64, 64, 32, 0, 0xd4000, 64, 64, 32);
            fill_buffer(0xcc000, 128, 128, 64, 0, 0xd6000, 64, 64, 32);
        }
        cmd(0x9c, 0); cmd(0x9d, 0x040000 | 512); cmd(0xd5, 271<<10 | 479); cmd(0x16, 271<<10 | 479);
        cmd(0x1e, 0); cmd(0x12, 0x800000 | 0x100 | 0x1c); cmd(0x01, cursor*4); rect(0, 0, 480, 272, 10000, BLUE);
        fill_buffer(0, 512, 256, 128, 0, 0xcc000, 128, 128, 64);
    }
    if (mode==139) {
        /* A whole texture in one pixel's height, as of a floor seen from its
         * edge: the level is the last. */
        for (unsigned level=0; level<4; ++level) {
            for (unsigned i=0; i<64; ++i) ram[TEXELS/4 + 64*level + i] = 0xff000000 | (level==3 ? GREEN : RED);
            cmd(0xa0+level, TEXELS + 256*level); cmd(0xa8+level, 0x080008); cmd(0xb8+level, 0x0303 - level*0x0101);
        }
        cmd(0xc2, 0x030000); cmd(0xc3, 3); cmd(0xc6, 4); cmd(0xc7, 0x101); cmd(0xc8, 0);
        cmd(0xc9, 0x103); cmd(0xcb, 0); cmd(0x1e, 1);
        cmd(0x12, 0x800000 | 0x100 | 0x1c | 2); cmd(0x01, cursor*4);
        for (unsigned i=0; i<16; ++i) {
            static const unsigned char corner[6][2] = {{0,0}, {1,0}, {0,1}, {1,0}, {1,1}, {0,1}};
            for (unsigned k=0; k<6; ++k) {
                ram[cursor++] = corner[k][1]*8 << 16 | corner[k][0]*8;
                vertex(corner[k][0]*256, 4*i+corner[k][1], 10000, 0xffffffff);
            }
        }
        cmd(0x04, 3 << 16 | 96);
    }
    if (mode==138) {
        /* Strips two pixels wide, the last two of each four: the pixel the GE
         * takes the four's mip level from, the second, is outside, where 1/w
         * would give level 3, and the first inside gives level 1. */
        static const float one[] = {1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
        static const float away[] = {1,0,0,0, 0,1,0,0, 0,0,0.5f,1, 0,0,0,0};
        static const unsigned char corner[6][2] = {{0,0}, {1,0}, {0,1}, {1,0}, {1,1}, {0,1}};
        cmd(0x3a, 0); for (unsigned i=0; i<12; ++i) cmd_float(0x3b, one[i + i/3]);
        cmd(0x3c, 0); for (unsigned i=0; i<12; ++i) cmd_float(0x3d, one[i + i/3]);
        cmd(0x3e, 0); for (unsigned i=0; i<16; ++i) cmd_float(0x3f, away[i]);
        cmd_float(0x42, 256); cmd_float(0x43, 256); cmd_float(0x44, 65280);
        cmd_float(0x45, 0); cmd_float(0x46, 0); cmd_float(0x47, 0);
        cmd_float(0x48, 1); cmd_float(0x49, 1); cmd_float(0x4a, 0); cmd_float(0x4b, 0);
        cmd(0x4c, 0); cmd(0x4d, 0); cmd(0x1c, 1);
        for (unsigned level=0; level<4; ++level) {
            for (unsigned i=0; i<64; ++i) ram[TEXELS/4 + 64*level + i] = 0xff000000 | (level==1 ? GREEN : RED);
            cmd(0xa0+level, TEXELS + 256*level); cmd(0xa8+level, 0x080008); cmd(0xb8+level, 0x0303 - level*0x0101);
        }
        cmd(0xc2, 0x030000); cmd(0xc3, 3); cmd(0xc6, 4); cmd(0xc7, 0); cmd(0xc8, 0xfb0002);
        cmd_float(0xd0, 1); cmd(0xc9, 0x103); cmd(0xcb, 0); cmd(0x1e, 1);
        cmd(0x12, 0x180 | 0x1c | 3); cmd(0x01, cursor*4);
        for (unsigned i=0; i<96; ++i) {
            const unsigned char *c = corner[i%6];
            float w = c[0] ? 1/1.3f : 1/0.5f;
            ram[cursor++] = 0; ram[cursor++] = 0;
            vertex_float((i/6*4+2+c[0]*2)/256.0f*w, c[1]*0.25f*w, w, 0xffffffff);
        }
        cmd(0x04, 3 << 16 | 96);
    }
    if (mode==137) {
        /* Five levels from 128x64 down, each RED on its left and GREEN on its
         * right, drawn one by one, the first magnified; and the last of four
         * levels that are all one row tall. */
        static const uint16_t sizes[5] = {0x0607, 0x0506, 0x0405, 0x0304, 0x0203};
        unsigned at = TEXELS;
        ram[CLUT/8*3] = 0xff000000|RED; ram[CLUT/8*3 + 1] = 0xff000000|GREEN;
        cmd(0xb0, CLUT + CLUT/2); cmd(0xb1, 0x080000); cmd(0xc5, 0x00ff03); cmd(0xc4, 1);
        for (unsigned level=0; level<5; ++level) {
            unsigned w = 1u << (sizes[level]&15), h = 1u << (sizes[level]>>8), stride = w<32 ? 16 : w/2;
            for (unsigned y=0; y<h; ++y) for (unsigned x=0; x<stride; ++x) ((uint8_t *)ram)[at + y*stride + x] = x < w/4 ? 0 : 0x11;
            cmd(0xa0+level, at); cmd(0xa8+level, 0x080000 | stride*2); cmd(0xb8+level, sizes[level]);
            at += h*stride;
        }
        cmd(0xc2, 0x040000); cmd(0xc3, 4); cmd(0xc6, 4); cmd(0xc7, 0); cmd_float(0xd0, 1);
        cmd(0xc9, 0x103); cmd(0xcb, 0); cmd(0x1e, 1); cmd(0x12, 0x800000 | 0x100 | 0x1c | 2);
        for (unsigned level=0; level<5; ++level) {
            /* A slope of 1 is level 1 already. The first is filtered too, in
             * a branch of the pixel program that gives every channel. */
            cmd(0xc8, ((level-1)*16 & 0xff) << 16 | 2); cmd(0xc6, level ? 4 : 0x104); cmd(0x01, cursor*4);
            ram[cursor++] = 0; vertex(0, level*32, 10000, 0xffffffff);
            ram[cursor++] = 64<<16 | 128; vertex(128, level*32+32, 10000, 0xffffffff);
            cmd(0x04, 6 << 16 | 2);
        }
        for (unsigned level=0; level<4; ++level) {
            for (unsigned i=0; i<8; ++i) ram[CLUT/8*3 + 16 + 8*level + i] = 0xff000000 | (level==3 ? GREEN : RED);
            cmd(0xa0+level, CLUT + CLUT/2 + 64 + 32*level); cmd(0xa8+level, 0x080008); cmd(0xb8+level, 3-level);
        }
        cmd(0xc2, 0x030000); cmd(0xc3, 3); cmd(0xcb, 0); cmd(0xc8, 32 << 16 | 2); cmd(0x01, cursor*4);
        ram[cursor++] = 0; vertex(128, 0, 10000, 0xffffffff);
        ram[cursor++] = 1<<16 | 8; vertex(160, 32, 10000, 0xffffffff);
        cmd(0x04, 6 << 16 | 2);
    }
    if (mode==136) {
        /* A level 1 as tall as level 0, and a level 2 half of that: the GE
         * takes each level's size from its own register. Level 0 has a
         * colour of its own, and the others change colour halfway down. */
        static const uint16_t sizes[3] = {0x0203, 0x0202, 0x0101};
        for (unsigned level=0; level<3; ++level) {
            unsigned rows = 1u << (sizes[level]>>8);
            for (unsigned i=0; i<8*rows; ++i) ram[TEXELS/4 + 32*level + i] = 0xff000000 | (!level ? 0x00f0f0 : i < 4*rows ? RED : GREEN);
            cmd(0xa0+level, TEXELS + 128*level); cmd(0xa8+level, 0x080008); cmd(0xb8+level, sizes[level]);
        }
        cmd(0xc2, 0x020000); cmd(0xc3, 3); cmd(0xc6, 4); cmd(0xc7, 0x101); cmd_float(0xd0, 1);
        cmd(0xc9, 0x103); cmd(0xcb, 0); cmd(0x1e, 1); cmd(0x12, 0x800000 | 0x100 | 0x1c | 2);
        for (unsigned level=1; level<3; ++level) {
            cmd(0xc8, (level-1)*16 << 16 | 2); cmd(0x01, cursor*4);
            ram[cursor++] = 0; vertex((level-1)*64, 0, 10000, 0xffffffff);
            ram[cursor++] = 4<<16 | 8; vertex(level*64, 64, 10000, 0xffffffff);
            cmd(0x04, 6 << 16 | 2);
        }
    }
    if (mode==142) {
        /* Draw depth values as 16-bit RGB5650 colour pixels: rows 0..63 hold
         * 0x8000 (z=32768) and rows 64..127 hold 0x1000 (z=4096). Under the
         * default translation (0x400), the 32-bit depth layout permutes only
         * bits inside 0x23e0, so each 64-row (0x10000-byte) half maps to
         * itself. A subsequent depth-tested draw at z=16000 (GREATER) must
         * keep BLUE on rows 0..63 and draw GREEN on rows 64..127. */
        cmd(0x9c, 0x160000); cmd(0x9d, 512); cmd(0xd2, 0);
        cmd(0x16, 127<<10 | 511); cmd(0xd5, 127<<10 | 511);
        rect(0, 0, 512, 64, 0, 0xff800000);
        rect(0, 64, 512, 128, 0, 0xff100000);
        cmd(0x9c, 0); cmd(0x9d, 512); cmd(0xd2, 3);
        cmd(0x16, 271<<10 | 479); cmd(0xd5, 271<<10 | 479);
        cmd(0x9e, 0x160000); cmd(0x9f, 512);
        cmd(0x23, 1); cmd(0xde, 6); cmd(0xe7, 1);
        rect(0, 0, 480, 128, 16000, GREEN);
    }
    if (mode==143) {
        /* 64x64 ABGR5551 = 8 KiB fits in the GE texture cache: two additive
         * self-sampling draws without TEXFLUSH both read the initial value
         * (33 -> 66 -> 99), while a draw after TEXFLUSH reads the flushed
         * value on the right half (99 -> 198). */
        cmd(0x9c, 0x160000); cmd(0x9d, 64); cmd(0xd2, 1);
        cmd(0x16, 63<<10 | 63); cmd(0xd5, 63<<10 | 63);
        rect(0, 0, 64, 64, 10000, 0xff212121u);
        cmd(0x12, 0x800000 | 0x100 | 0x1c | 2); cmd(0x01, cursor*4);
        cmd(0xa0, 0x160000); cmd(0xa8, 0x040000 | 64); cmd(0xb8, 0x0606);
        cmd(0xc3, 1); cmd(0xc6, 0); cmd(0xc7, 0x101); cmd(0xc9, 0x103);
        cmd(0xcb, 0); cmd(0x1e, 1);
        cmd(0xdf, 0x00aa); cmd(0xe0, 0xffffff); cmd(0xe1, 0xffffff); cmd(0x21, 1);
        uint32_t blur_v = cursor*4;
        ram[cursor++] = 0; vertex(0, 0, 10000, 0xffffffff);
        ram[cursor++] = 64<<16 | 64; vertex(64, 64, 10000, 0xffffffff);
        cmd(0x01, blur_v); cmd(0x04, 6 << 16 | 2);
        cmd(0x01, blur_v); cmd(0x04, 6 << 16 | 2);
        cmd(0xcb, 0);
        cmd(0x01, cursor*4);
        ram[cursor++] = 32; vertex(32, 0, 10000, 0xffffffff);
        ram[cursor++] = 64<<16 | 64; vertex(64, 64, 10000, 0xffffffff);
        cmd(0x04, 6 << 16 | 2);
        cmd(0x21, 0);
        cmd(0x9c, 0); cmd(0x9d, 512); cmd(0xd2, 3);
        cmd(0x16, 271<<10 | 479); cmd(0xd5, 271<<10 | 479);
        cmd(0xcb, 0);
        cmd(0x01, cursor*4);
        ram[cursor++] = 0; vertex(0, 0, 10000, 0xffffffff);
        ram[cursor++] = 64<<16 | 64; vertex(64, 64, 10000, 0xffffffff);
        cmd(0x04, 6 << 16 | 2);
    }
    if (mode==135) {
        /* Squares facing the viewer, drawn again where the depth is exactly
         * theirs, larger and with corners at other distances: they stay as
         * deep as they are, which times w and divided by it again only nearly
         * gives, where w is not a power of two. */
        static const float one[] = {1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
        static const float away[] = {1,0,0,0, 0,1,0,0, 0,0,0,1, 0,0,0,0};
        static const uint16_t depths[6] = {0, 1, 1000, 12345, 33333, 65535};
        static const uint8_t corner[6][3] = {{0,0,3}, {1,0,5}, {0,1,7}, {1,0,5}, {1,1,3}, {0,1,7}};
        cmd(0x3a, 0); for (unsigned i=0; i<12; ++i) cmd_float(0x3b, one[i + i/3]);
        cmd(0x3c, 0); for (unsigned i=0; i<12; ++i) cmd_float(0x3d, one[i + i/3]);
        cmd(0x3e, 0); for (unsigned i=0; i<16; ++i) cmd_float(0x3f, away[i]);
        cmd_float(0x42, 512); cmd_float(0x43, 512); cmd_float(0x44, 1);
        cmd_float(0x45, 0); cmd_float(0x46, 0); cmd(0x4c, 0); cmd(0x4d, 0);
        cmd(0xd6, 0); cmd(0xd7, 65535); cmd(0x23, 1); cmd(0xe7, 0); cmd(0x1e, 0); cmd(0x12, 0x180 | 0x1c);
        for (unsigned again=0; again<2; ++again) for (unsigned i=0; i<6; ++i) {
            cmd_float(0x47, depths[i]); cmd(0xde, again ? 2 : 1); cmd(0x01, cursor*4);
            for (unsigned k=0; k<6; ++k) {
                float w = again ? corner[k][2] : 1, more = again ? 8 : 0;
                vertex_float((8 + i*64 + (corner[k][0] ? 64 + more : -more))*w/512, (8 + (corner[k][1] ? 64 + more : -more))*w/512, w, again ? GREEN : RED);
            }
            cmd(0x04, 3 << 16 | 6);
        }
    }
    if (mode==133) {
        /* Slopes the alpha, color or stencil test drops, nearer than what is
         * there: no color, and no depth either, so that a square between the
         * two shows everywhere. */
        static const struct { uint8_t on; uint32_t test, value; } drops[3] = {{0x22, 0xdb, 0}, {0x27, 0xd8, 0}, {0x24, 0xdc, 0}};
        cmd(0x12, 0x800000 | 0x100 | 0x1c); cmd(0x1e, 0); cmd(0x23, 1); cmd(0xe7, 0);
        cmd(0xde, 1); cmd(0x01, cursor*4); rect(0, 0, 384, 64, 1000, RED);
        cmd(0xde, 7); cmd(0xe9, 0); cmd(0xdd, 0);
        for (unsigned i=0; i<6; ++i) {
            /* Greater or equal three times, then always. */
            cmd(0xde, i<3 ? 7 : 1);
            cmd(drops[i%3].on, 1); cmd(drops[i%3].test, drops[i%3].value); cmd(0x01, cursor*4);
            vertex(i*64, 0, 3000, RED); vertex(i*64+64, 0, 4000, RED);
            vertex(i*64, 64, 3500, RED); vertex(i*64+64, 64, 4500, RED);
            cmd(0x04, 4 << 16 | 4); cmd(drops[i%3].on, 0);
        }
        cmd(0xe9, 255); cmd(0xde, 7); cmd(0x01, cursor*4); rect(0, 0, 384, 64, 2000, GREEN);
    }
    if (mode==132) {
        /* A slope of one depth in four columns, and a square drawn only where
         * the depth is exactly one of them: the GE keeps depths whole, so
         * that is four columns and not a line between two. */
        cmd(0x23, 1); cmd(0xde, 1); cmd(0xe7, 0);
        cmd(0x12, 0x800000 | 0x100 | 0x1c); cmd(0x01, cursor*4); cmd(0x1e, 0);
        vertex(0, 0, 1000, RED); vertex(256, 0, 1064, RED);
        vertex(0, 64, 1000, RED); vertex(256, 64, 1064, RED);
        cmd(0x04, 4 << 16 | 4);
        cmd(0xde, 2); rect(0, 0, 256, 64, 1010, GREEN);
    }
    if (mode==127) {
        /* A buffer shrunk onto itself in one piece, 512 by 480 into 480 by
         * 272, as Crazy Taxi does: every texel read is the one from before
         * the draw, however far the draw has got. Squares of 64 and 60
         * pixels, so those that end up beside each other differ. */
        cmd(0x16, 479<<10 | 511); cmd(0xd5, 479<<10 | 511);
        for (unsigned i=0; i<64; ++i)
            rect(i%8*64, i/8*60, i%8*64+64, i/8*60+60, 10000, (i + i/8)&1 ? RED : GREEN);
        cmd(0x12, 0x800000 | 0x100 | 0x1c | 2); cmd(0x01, cursor*4);
        cmd(0xa0, 0); cmd(0xa8, 0x040000 | 512); cmd(0xb8, 0x0909);
        cmd(0xc3, 3); cmd(0xc7, 0x101); cmd(0xc9, 0x103);
        cmd(0xcb, 0); cmd(0x1e, 1);
        ram[cursor++] = 0; vertex(0, 0, 10000, 0xffffffff);
        ram[cursor++] = 480<<16 | 512; vertex(480, 272, 10000, 0xffffffff);
        cmd(0x04, 6 << 16 | 2);
    }
    if (mode==128) {
        /* A square copied from its place to the next one, again and again:
         * each copy samples what the one before it drew. Each primitive
         * begins with a piece that nothing has been drawn over. */
        rect(0,0,64,64,10000,GREEN);
        cmd(0x12, 0x800000 | 0x100 | 0x1c | 2); cmd(0x01, cursor*4);
        cmd(0xa0, 0); cmd(0xa8, 0x040000 | 512); cmd(0xb8, 0x0909);
        cmd(0xc3, 3); cmd(0xc7, 0x101); cmd(0xc9, 0x103);
        cmd(0xcb, 0); cmd(0x1e, 1);
        for (unsigned i=0; i<6; ++i) {
            ram[cursor++] = 240<<16 | i*64; vertex(i*64, 200, 10000, 0xffffffff);
            ram[cursor++] = 248<<16 | (i*64+8); vertex(i*64+8, 208, 10000, 0xffffffff);
            ram[cursor++] = i*64; vertex(i*64+64, 0, 10000, 0xffffffff);
            ram[cursor++] = 64<<16 | (i*64+64); vertex(i*64+128, 64, 10000, 0xffffffff);
            cmd(0x04, 6 << 16 | 4);
        }
    }
    if (mode==85) {
        /* A rectangle whose depth runs across it, with a depth range that
         * keeps its middle: the GE draws only the fragments inside the
         * range. Depth reaches 16320 at x=144 and 48960 at x=272, each a
         * whole pixel away from any pixel's centre. The range applies to
         * transformed vertices: these are, by matrices and a viewport that
         * leave them where they are. */
        static const float one[] = {1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
        cmd(0xd6, 16320); cmd(0xd7, 48960); cmd(0x1c, 1);
        cmd(0x3a, 0); for (unsigned i=0; i<12; ++i) cmd_float(0x3b, one[i + i/3]);
        cmd(0x3c, 0); for (unsigned i=0; i<12; ++i) cmd_float(0x3d, one[i + i/3]);
        cmd(0x3e, 0); for (unsigned i=0; i<16; ++i) cmd_float(0x3f, one[i]);
        cmd_float(0x42, 256); cmd_float(0x43, 256); cmd_float(0x44, 65280);
        cmd_float(0x45, 0); cmd_float(0x46, 0); cmd_float(0x47, 0);
        cmd(0x4c, 0); cmd(0x4d, 0);
        cmd(0x12, 0x180 | 0x1c); cmd(0x01, cursor*4);
        static const float corner[6][3] = {{80,60,0}, {336,60,1}, {80,220,0}, {336,60,1}, {336,220,1}, {80,220,0}};
        for (unsigned i=0; i<6; ++i) vertex_float(corner[i][0]/256, corner[i][1]/256, corner[i][2], GREEN);
        cmd(0x04, 3 << 16 | 6);
    }
    if (mode==114) {
        /* The same rectangle and range with its vertices in screen
         * coordinates, where the GE has no depth range and draws all of it:
         * a PSP shows displays drawn at depth 65535 while the range its 3D
         * scene set ends at 32767 (PPSSPP FuncId.cpp, applyDepthRange). */
        cmd(0xd6, 16320); cmd(0xd7, 48960);
        cmd(0x12, 0x800000 | 0x100 | 0x1c); cmd(0x01, cursor*4);
        vertex(80,60,0,GREEN); vertex(336,60,65280,GREEN); vertex(80,220,0,GREEN);
        vertex(336,60,65280,GREEN); vertex(336,220,65280,GREEN); vertex(80,220,0,GREEN);
        cmd(0x04, 3 << 16 | 6);
    }
    if (mode==145) {
        /* Perspective-projected textured quad crossed by MAXZ (57120): the
         * kept seam at u=0.5 lands at x=272 only when geometry is left uncut
         * and MINZ/MAXZ are tested per fragment. */
        for (unsigned y=0; y<4; ++y) for (unsigned x=0; x<4; ++x)
            ram[TEXELS/4 + y*4 + x] = 0xff000000 | (x<2 ? RED : GREEN);
        cmd(0xa0, TEXELS); cmd(0xa8, 0x080004); cmd(0xb8, 0x0202);
        cmd(0xc3, 3); cmd(0xc6, 0); cmd(0xc7, 0x101); cmd(0xc9, 0x103); cmd(0xcb, 0); cmd(0x1e, 1);
        cmd(0xd6, 0); cmd(0xd7, 57120); cmd(0x1c, 0);
        static const float id3[] = {1,0,0, 0,1,0, 0,0,1, 0,0,0};
        static const float proj[] = {3,0,0,2, 0,1,0,0, 0,0,1,0, 0,0,0,1};
        cmd(0x3a, 0); for (unsigned i=0; i<12; ++i) cmd_float(0x3b, id3[i]);
        cmd(0x3c, 0); for (unsigned i=0; i<12; ++i) cmd_float(0x3d, id3[i]);
        cmd(0x3e, 0); for (unsigned i=0; i<16; ++i) cmd_float(0x3f, proj[i]);
        cmd_float(0x42, 256); cmd_float(0x43, 160); cmd_float(0x44, 65280);
        cmd_float(0x45, 80); cmd_float(0x46, 60); cmd_float(0x47, 0);
        cmd(0x4c, 0); cmd(0x4d, 0);
        cmd(0x12, 0x180 | 0x1c | 3); cmd(0x01, cursor*4);
        static const float v[6][5] = {
            {0,0, 0,0,0}, {1,0, 1,0,3}, {0,1, 0,1,0},
            {1,0, 1,0,3}, {1,1, 1,3,3}, {0,1, 0,1,0},
        };
        for (unsigned i=0; i<6; ++i) {
            memcpy(ram + cursor, v[i], 2*sizeof(float)); cursor += 2;
            ram[cursor++] = 0xffffffffu;
            memcpy(ram + cursor, v[i] + 2, 3*sizeof(float)); cursor += 3;
        }
        cmd(0x04, 3 << 16 | 6);
    }
    if (mode==146) {
        /* 1:1 sprite drawing from the fourth VRAM mirror (0x04710000, 512x512
         * RGB565) into 0x04154000 (stride 256, 40x240 RGB565). Rows v=36..271
         * read green (0x07e0) from 0x04119000..0x04153fff. Rows v=272..275
         * (screen y=236..239) alias through Layout(0x400, true) onto rows
         * 16..23 of 0x04154000 just written by y=0..235, so columns
         * x=0..7 and x=16..31 turn green while x=8..15 and x=32..39 stay black. */
        for (unsigned i=0; i<0x44000/2; ++i) {
            vram_memory[0x110000 + i*2] = 0xe0;
            vram_memory[0x110000 + i*2 + 1] = 0x07;
        }
        cmd(0x9c, 0x154000); cmd(0x9d, 256); cmd(0xd2, 0);
        cmd(0x16, 239<<10 | 39); cmd(0xd5, 239<<10 | 39);
        cmd(0xa0, 0x710000); cmd(0xa8, 0x040000 | 512); cmd(0xb8, 0x0909);
        cmd(0xc3, 0); cmd(0xc6, 0); cmd(0xc7, 0x101); cmd(0xc9, 0x103);
        cmd(0xcb, 0); cmd(0x1e, 1);
        cmd(0x12, 0x800000 | 0x100 | 2); cmd(0x01, cursor*4);
        int16_t v[10] = {0, 36, 0, 0, 0, 40, 276, 40, 240, 0};
        memcpy(ram + cursor, v, sizeof(v)); cursor += 5;
        cmd(0x04, 6 << 16 | 2);
        cmd(0x9c, 0); cmd(0x9d, 512); cmd(0xd2, 3);
        cmd(0x16, 271<<10 | 479); cmd(0xd5, 271<<10 | 479);
        cmd(0xa0, 0x154000); cmd(0xa8, 0x040000 | 256); cmd(0xb8, 0x0807);
        cmd(0xc3, 0); cmd(0xc6, 0); cmd(0xc7, 0x101); cmd(0xc9, 0x103);
        cmd(0xcb, 0); cmd(0x1e, 1);
        cmd(0x12, 0x800000 | 0x100 | 2); cmd(0x01, cursor*4);
        int16_t b[10] = {0, 0, 0, 0, 0, 40, 240, 40, 240, 0};
        memcpy(ram + cursor, b, sizeof(b)); cursor += 5;
        cmd(0x04, 6 << 16 | 2);
    }
    if (mode==147) {
        /* 64x64 ABGR5551 = 8 KiB self-sampled after TEXFLUSH: a single +1y
         * additive sprite fills 8-row cache bands lazily, so band 1 (v=8..15)
         * sees row 8 written by band 0 (0 -> 66). A second draw without
         * TEXFLUSH reads that cached row 8 back into row 7 (132 -> 198). */
        cmd(0x9c, 0x160000); cmd(0x9d, 64); cmd(0xd2, 1);
        cmd(0x16, 63<<10 | 63); cmd(0xd5, 63<<10 | 63);
        rect(0, 0, 64, 8, 10000, 0xff424242u);
        rect(0, 8, 64, 16, 10000, 0xff000000u);
        cmd(0xa0, 0x160000); cmd(0xa8, 0x040000 | 64); cmd(0xb8, 0x0606);
        cmd(0xc3, 1); cmd(0xc6, 0); cmd(0xc7, 0x101); cmd(0xc9, 0x103);
        cmd(0xcb, 0); cmd(0x1e, 1);
        cmd(0xdf, 0x00aa); cmd(0xe0, 0xffffff); cmd(0xe1, 0xffffff); cmd(0x21, 1);
        cmd(0x12, 0x800000 | 0x100 | 2); cmd(0x01, cursor*4);
        int16_t s1[10] = {0, 0, 0, 1, 0, 64, 15, 64, 16, 0};
        memcpy(ram + cursor, s1, sizeof(s1)); cursor += 5;
        cmd(0x04, 6 << 16 | 2);
        cmd(0x01, cursor*4);
        int16_t s2[10] = {0, 8, 0, 7, 0, 64, 9, 64, 8, 0};
        memcpy(ram + cursor, s2, sizeof(s2)); cursor += 5;
        cmd(0x04, 6 << 16 | 2);
        cmd(0x21, 0);
        cmd(0x9c, 0); cmd(0x9d, 512); cmd(0xd2, 3);
        cmd(0x16, 271<<10 | 479); cmd(0xd5, 271<<10 | 479);
        cmd(0xcb, 0);
        cmd(0x12, 0x800000 | 0x100 | 2); cmd(0x01, cursor*4);
        int16_t b[10] = {0, 0, 0, 0, 0, 64, 16, 64, 16, 0};
        memcpy(ram + cursor, b, sizeof(b)); cursor += 5;
        cmd(0x04, 6 << 16 | 2);
    }
    if (mode==148) {
        /* First copy red into a disjoint strip. A masked RGB write then
         * changes the source to (127,255,0); the next copy must see that. */
        rect(0, 0, 32, 32, 10000, 0xff0000ffu);
        cmd(0xa0, 0); cmd(0xa8, 0x040000 | 512); cmd(0xb8, 0x0606);
        cmd(0xc3, 3); cmd(0xc6, 0); cmd(0xc7, 0x101); cmd(0xc9, 0x103);
        cmd(0xcb, 0);
        for (unsigned pass=0; pass<2; ++pass) {
            if (pass) {
                cmd(0x1e, 0); cmd(0xe8, 0x7f);
                cmd(0x12, 0x800000 | 0x100 | 0x1c); cmd(0x01, cursor*4);
                rect(0, 0, 32, 32, 10000, 0xff00ff00u);
                cmd(0xe8, 0);
            }
            cmd(0x1e, 1);
            cmd(0x12, 0x800000 | 0x100 | 2); cmd(0x01, cursor*4);
            int16_t v[10] = {0, 0, 64, 0, 0, 32, 32, 96, 32, 0};
            memcpy(ram + cursor, v, sizeof(v)); cursor += 5;
            cmd(0x04, 6 << 16 | 2);
        }
    }
    if (mode >= 149 && mode <= 153) {
        static const float id_m[] = {1,0,0, 0,1,0, 0,0,1, 0,0,0};
        static const float proj_256[] = {1.0f/256.0f,0,0,0, 0,1.0f/256.0f,0,0, 0,0,1,0, 0,0,0,1};
        cmd(0x3a, 0); for (unsigned i=0; i<12; ++i) cmd_float(0x3b, id_m[i]);
        cmd(0x3c, 0); for (unsigned i=0; i<12; ++i) cmd_float(0x3d, id_m[i]);
        cmd(0x3e, 0); for (unsigned i=0; i<16; ++i) cmd_float(0x3f, proj_256[i]);
        cmd_float(0x42, 256); cmd_float(0x43, 256); cmd_float(0x44, 32767);
        cmd_float(0x45, 256); cmd_float(0x46, 256); cmd_float(0x47, 32768);
        cmd(0x1c, 1); cmd(0x1d, 0); cmd(0x1f, 0); cmd(0x21, 0);
        cmd(0x23, 1); cmd(0xde, 4); cmd(0xe7, 0);
        /* Solid white 8x8 RGBA8888 texture at TEXELS, solid RED at TEXELS+256. */
        for (unsigned i=0; i<64; ++i) {
            ram[TEXELS/4 + i] = 0xffffffffu;
            ram[TEXELS/4 + 64 + i] = 0xff000000u | RED;
        }
        cmd(0xa0, TEXELS); cmd(0xa8, 0x080008); cmd(0xb8, 0x0303);
        cmd(0xc3, 3); cmd(0xc6, 0); cmd(0xc7, 0x101); cmd(0xc9, 0x100);
        cmd(0xcb, 0); cmd(0x1e, 1);
        cmd(0x12, 0x19f);
        cursor = EXTRA/4;
        #define EMIT_Q(x0, y0, x1, y1, zval, wsc, col) do { \
            float _xs[2] = { ((float)(x0) - 256.0f) * (wsc), ((float)(x1) - 256.0f) * (wsc) }; \
            float _ys[2] = { ((float)(y0) - 256.0f) * (wsc), ((float)(y1) - 256.0f) * (wsc) }; \
            static const unsigned char _ix[6] = { 0, 1, 0, 1, 1, 0 }; \
            static const unsigned char _iy[6] = { 0, 0, 1, 0, 1, 1 }; \
            for (unsigned _k = 0; _k < 6; ++_k) { \
                float _uv[2] = { (float)_ix[_k], (float)_iy[_k] }; \
                float _p[3] = { _xs[_ix[_k]], _ys[_iy[_k]], (zval) }; \
                memcpy(ram + cursor, _uv, sizeof(_uv)); cursor += 2; \
                ram[cursor++] = 0xff000000u | (col); \
                memcpy(ram + cursor, _p, sizeof(_p)); cursor += 3; \
            } \
        } while (0)
        if (mode == 149) {
            /* 18x8 = 144 quads = 288 triangles (> BATCH_MAX_TRIS = 256) in one PRIM. */
            unsigned start_v = cursor * 4;
            for (unsigned row=0; row<8; ++row) for (unsigned col=0; col<18; ++col) {
                uint32_t c = ((col + row) & 1) ? RED : GREEN;
                EMIT_Q(col*16, row*16, col*16+16, row*16+16, 0.0f, 1.0f, c);
            }
            cmd(0x01, start_v);
            cmd(0x04, 3 << 16 | (144 * 6));
            /* State break 1: aligned scissor [32,0]..[63,31]. */
            cmd(0xd4, 32); cmd(0xd5, (31<<10) | 63);
            unsigned sb1 = cursor * 4;
            EMIT_Q(0, 0, 64, 32, -0.5f, 1.0f, 0x00ff5030u);
            cmd(0x01, sb1); cmd(0x04, 3 << 16 | 6);
            cmd(0xd4, 0); cmd(0xd5, (271<<10) | 479);
            /* State break 2: depth test LESS ordering (closer wins, farther rejected). */
            unsigned sb2 = cursor * 4;
            EMIT_Q(64, 0, 96, 32, -0.5f, 1.0f, 0x0000f0f0u);
            EMIT_Q(64, 0, 96, 32, 0.25f, 1.0f, RED);
            cmd(0x01, sb2); cmd(0x04, 3 << 16 | 12);
            /* State break 3: texture swap to solid RED. */
            cmd(0xa0, TEXELS + 256); cmd(0xcb, 0);
            unsigned sb3 = cursor * 4;
            EMIT_Q(96, 0, 128, 32, -0.5f, 1.0f, 0x00ffffffu);
            cmd(0x01, sb3); cmd(0x04, 3 << 16 | 6);
            /* State break 4: blend enable (additive fixed 1 + 1) over clean BLUE at y=128..160. */
            cmd(0xa0, TEXELS); cmd(0xcb, 0);
            cmd(0x21, 1); cmd(0xdf, 0x00aa); cmd(0xe0, 0xffffff); cmd(0xe1, 0xffffff);
            unsigned sb4 = cursor * 4;
            EMIT_Q(128, 128, 160, 160, -0.5f, 1.0f, 0x000000ffu);
            cmd(0x01, sb4); cmd(0x04, 3 << 16 | 6);
            cmd(0x21, 0);
        } else if (mode == 150) {
            /* Differing perspective w, flat + sloped depth planes, point vs linear filter. */
            unsigned q0 = cursor * 4;
            EMIT_Q(0, 0, 64, 64, 0.0f, 1.0f, RED);
            cmd(0x01, q0); cmd(0x04, 3 << 16 | 6);
            /* Change projection w scale to 2.0 (exact power of two) -> w=2.0. */
            cmd(0x3e, 15); cmd_float(0x3f, 2.0f);
            unsigned q1 = cursor * 4;
            EMIT_Q(64, 0, 128, 64, -0.25f * 2.0f, 2.0f, RED);
            EMIT_Q(64, 0, 128, 64, 0.25f * 2.0f, 2.0f, GREEN); /* behind, must be rejected */
            cmd(0x01, q1); cmd(0x04, 3 << 16 | 12);
            /* Linear-filtered fs[16] path with w=2.0 + depth reject. */
            cmd(0xc6, 0x101);
            unsigned q2 = cursor * 4;
            EMIT_Q(128, 0, 192, 64, -0.25f * 2.0f, 2.0f, GREEN);
            EMIT_Q(128, 0, 192, 64, 0.25f * 2.0f, 2.0f, RED); /* behind, must be rejected */
            cmd(0x01, q2); cmd(0x04, 3 << 16 | 12);
            cmd(0x3e, 15); cmd_float(0x3f, 1.0f);
            /* Sloped depth plane on linear-filtered fs[16]: z goes from -0.5 to +0.5 across x=[192,256). */
            unsigned q3 = cursor * 4;
            float sl[4][2] = {{192,0},{256,0},{192,64},{256,64}};
            float slz[4] = {-0.5f, 0.5f, -0.5f, 0.5f};
            static const unsigned char sidx[6] = {0,1,2,1,3,2};
            for (unsigned k=0; k<6; ++k) {
                unsigned j = sidx[k];
                float uv[2] = {(float)(j&1),(float)(j>>1)};
                float p[3] = {sl[j][0]-256.0f, sl[j][1]-256.0f, slz[j]};
                memcpy(ram+cursor, uv, 8); cursor += 2;
                ram[cursor++] = 0xff000000u | GREEN;
                memcpy(ram+cursor, p, 12); cursor += 3;
            }
            cmd(0x01, q3); cmd(0x04, 3 << 16 | 6);
            /* Flat RED at z=0.0 wins where slope > 0.0 (x >= 224). */
            unsigned q4 = cursor * 4;
            EMIT_Q(192, 0, 256, 64, 0.0f, 1.0f, RED);
            cmd(0x01, q4); cmd(0x04, 3 << 16 | 6);
        } else if (mode == 151) {
            /* Indexed U8 triangles, U16 strip, U16 fan with shared vertices & flat shading. */
            cmd(0x1e, 0); cmd(0x50, 0);
            unsigned vbase = cursor * 4;
            static const uint16_t vx[12] = {0,64,0,64, 64,128,64,128, 128,192,128,192};
            static const uint16_t vy[12] = {0,0,64,64, 0,0,64,64, 0,0,64,64};
            static const uint32_t vc[12] = {RED,RED,GREEN,GREEN, RED,GREEN,RED,RED, GREEN,GREEN,RED,0x0000f0f0u};
            for (unsigned i=0; i<12; ++i) {
                ram[cursor++] = 0; ram[cursor++] = 0;
                ram[cursor++] = 0xff000000u | vc[i];
                float p[3] = {vx[i], vy[i], 10000.0f};
                memcpy(ram+cursor, p, 12); cursor += 3;
            }
            /* U8 indexed triangles: quad 0 -> flat GREEN (provoking=2). */
            unsigned i8 = cursor * 4;
            uint8_t idx8[6] = {0, 1, 2, 1, 3, 2};
            memcpy(ram + cursor, idx8, sizeof(idx8)); cursor += 2;
            cmd(0x12, 0x800000 | (1 << 11) | 0x19f);
            cmd(0x01, vbase); cmd(0x02, i8); cmd(0x04, 3 << 16 | 6);
            /* U16 indexed strip: quad 1 -> vertices 4,5,6,7 (flat provoking=6,7 -> RED). */
            unsigned i16s = cursor * 4;
            uint16_t idx16s[4] = {4, 5, 6, 7};
            memcpy(ram + cursor, idx16s, sizeof(idx16s)); cursor += 2;
            cmd(0x12, 0x800000 | (2 << 11) | 0x19f);
            cmd(0x01, vbase); cmd(0x02, i16s); cmd(0x04, 4 << 16 | 4);
            /* U16 indexed fan: quad 2 -> vertices 8,9,11,10 (tri 0 provoking=11 -> 0x0000f0f0, tri 1 provoking=10 -> RED). */
            unsigned i16f = cursor * 4;
            uint16_t idx16f[4] = {8, 9, 11, 10};
            memcpy(ram + cursor, idx16f, sizeof(idx16f)); cursor += 2;
            cmd(0x02, i16f); cmd(0x04, 5 << 16 | 4);
        } else if (mode == 152) {
            /* Batched fast-opaque GREEN -> feedback copy to [128,192) -> batched RED over [0,64). */
            unsigned b0 = cursor * 4;
            EMIT_Q(0, 0, 64, 64, 0.0f, 1.0f, GREEN);
            cmd(0x01, b0); cmd(0x04, 3 << 16 | 6);
            cmd(0xa0, 0); cmd(0xa8, 0x040000 | 512); cmd(0xb8, 0x0606);
            cmd(0xc3, 3); cmd(0xc6, 0); cmd(0xc7, 0x101); cmd(0xc9, 0x103); cmd(0xcb, 0);
            cmd(0x12, 0x800000 | 0x100 | 2);
            unsigned fb = cursor * 4;
            int16_t s[10] = {0, 0, 128, 0, 0, 64, 64, 192, 64, 0};
            memcpy(ram + cursor, s, sizeof(s)); cursor += 5;
            cmd(0x01, fb); cmd(0x04, 6 << 16 | 2);
            /* Second batched fast-opaque draw overwrites [0,64) with RED after feedback. */
            cmd(0xa0, TEXELS); cmd(0xa8, 0x080008); cmd(0xb8, 0x0303);
            cmd(0xc9, 0x100); cmd(0xcb, 0); cmd(0x12, 0x19f);
            unsigned b1 = cursor * 4;
            EMIT_Q(0, 0, 64, 64, -0.5f, 1.0f, RED);
            cmd(0x01, b1); cmd(0x04, 3 << 16 | 6);
        } else if (mode == 153) {
            /* 20 x 1 MiB (512x512 RGBA8888) fresh texture uploads > 16 MiB arena.
             * Only alpha of texel (0,0) toggles (0xff vs 0xfe), keeping RGB 0xffffff
             * everywhere while defeating arena memcmp deduplication. */
            memset(vram_memory + 0x100000, 255, 512 * 512 * 4);
            cmd(0xa0, 0x100000); cmd(0xa8, 0x040000 | 512); cmd(0xb8, 0x0909);
            cmd(0xc3, 3); cmd(0xc6, 0); cmd(0xc7, 0x101); cmd(0xc9, 0x100);
            /* Align 16-byte transfer source blocks for 0xfeffffff and 0xffffffff. */
            while (cursor & 3) cursor++;
            unsigned src_a = cursor * 4;
            for (unsigned k=0; k<4; ++k) ram[cursor++] = 0xfeffffffu;
            unsigned src_b = cursor * 4;
            for (unsigned k=0; k<4; ++k) ram[cursor++] = 0xffffffffu;
            cmd(0xb3, 0x080000 | 32);
            cmd(0xb4, 0x100000); cmd(0xb5, 0x040000 | 512);
            cmd(0xeb, 0); cmd(0xec, 0); cmd(0xee, 0);
            for (unsigned i=0; i<20; ++i) {
                cmd(0xb2, (i & 1) ? src_a : src_b);
                cmd(0xea, 1); /* 4 bpp 1x1 transfer into (0,0) of 0x0410_0000 */
                cmd(0xcb, 0);
                unsigned q = cursor * 4;
                EMIT_Q(i * 16, 0, i * 16 + 16, 16, 0.0f, 1.0f, (i & 1) ? RED : GREEN);
                cmd(0x01, q); cmd(0x04, 3 << 16 | 6);
            }
        }
        #undef EMIT_Q
    }
    if (mode==88) {
        /* A list that draws into a second buffer and then samples it from
         * the first: the GE holds both in memory, a backend holds each as
         * its own surface. The second is 128 pixels square with a region and
         * scissor of its own. */
        cmd(0x9c, 0x088000); cmd(0x9d, 128 | 0x040000);
        cmd(0x16, 127<<10 | 127); cmd(0xd5, 127<<10 | 127);
        rect(0, 0, 128, 128, 10000, RED);
        rect(16, 16, 80, 80, 10000, GREEN);
        cmd(0x9c, 0); cmd(0x9d, 512);
        cmd(0x16, 271<<10 | 479); cmd(0xd5, 271<<10 | 479);
        cmd(0x12, 0x800000 | 0x100 | 0x1c | 2); cmd(0x01, cursor*4);
        cmd(0xa0, 0x088000); cmd(0xa8, 128 | 0x040000); cmd(0xb8, 0x0707);
        cmd(0xc3, 3); cmd(0xc7, 0x101); cmd(0xc9, 0x103);
        cmd(0xcb, 0); cmd(0x1e, 1);
        ram[cursor++] = 0; vertex(160, 60, 10000, 0xffffffff);
        ram[cursor++] = 128<<16 | 128; vertex(288, 188, 10000, 0xffffffff);
        cmd(0x04, 6 << 16 | 2);
    }
    if (mode==154) {
        /* Drawn again without a reset after its pixels were read back, which
         * binds a texture of its own: the clear comes first, so this draw
         * has to bind the texture kept from the frame before again. */
        for (unsigned i=0;i<64;i++) ram[TEXELS/4+i]=0xff000000|GREEN;
        cmd(0x12, 0x800000 | 0x100 | 0x1c | 2); cmd(0x01, cursor*4);
        cmd(0xa0,TEXELS); cmd(0xa8,0x080008); cmd(0xb8,0x0303);
        cmd(0xc3,3); cmd(0xc7,0x101); cmd(0xc9,0x103);
        cmd(0xcb,0); cmd(0x1e,1);
        ram[cursor++]=0; vertex(64,64,10000,0xffffffff);
        ram[cursor++]=0x080008; vertex(320,192,10000,0xffffffff);
        cmd(0x04, 6 << 16 | 2);
    }
    if (mode==156) {
        /* Neither the opaque draws nor what is known of the buffer's alpha
         * may change it: the stencil test at the end looks at it. */
        cmd(0xe9,0); cmd(0xd3,0x301); rect(0,0,480,272,0,0x40000000 | (BLUE & 0xffffff)); cmd(0xd3,0);
        rect(0,0,256,128,10000,0xff000000 | RED);
        cmd(0xd3,0x201); rect(128,0,192,64,0,0x80000000); cmd(0xd3,0);
        rect(64,0,256,64,10000,0xff000000 | RED);
        cmd(0xe8,0xffffff); cmd(0x24,1); cmd(0xdc,0xff0001); cmd(0xdd,0x020000); rect(0,192,64,256,10000,RED);
        cmd(0xe8,0); cmd(0x24,0); rect(0,192,128,256,10000,0x40000000 | (RED & 0xffffff));
        cmd(0x24,1); cmd(0xdc,0xff4002); cmd(0xdd,0); rect(0,0,480,272,10000,GREEN);
        cmd(0x24,0);
    }
    if (mode==157) {
        /* With depth: a draw reads the part of its own buffer that ends where
         * the draw begins, the next one draws over what was read, and the
         * last one reads that again. */
        cmd(0x23, 1); cmd(0xde, 1); cmd(0xe7, 0); cmd(0x1e, 0);
        cmd(0x12, 0x800000 | 0x100 | 0x1c); cmd(0x01, cursor*4);
        rect(32, 16, 96, 48, 10000, GREEN);
        cmd(0xa0, 0); cmd(0xa8, 0x040000 | 512); cmd(0xb8, 0x0607);
        cmd(0xc3, 3); cmd(0xc6, 0); cmd(0xc7, 0x101); cmd(0xc9, 0x103);
        for (unsigned i=0; i<2; ++i) {
            cmd(0xcb, 0); cmd(0x1e, 1);
            cmd(0x12, 0x800000 | 0x100 | 0x1c | 2); cmd(0x01, cursor*4);
            ram[cursor++] = 0; vertex(128*(1-i), 64*i, 10000, 0xffffffff);
            ram[cursor++] = 64<<16 | 128; vertex(128*(1-i)+128, 64*i+64, 10000, 0xffffffff);
            cmd(0x04, 6 << 16 | 2);
            if (i) break;
            cmd(0x1e, 0); cmd(0x12, 0x800000 | 0x100 | 0x1c); cmd(0x01, cursor*4);
            rect(32, 16, 64, 48, 10000, RED);
        }
    }
    if (mode==158) {
        /* Back from another buffer, the first draw clears the depth of the
         * upper half alone: what the lower half held still counts. */
        cmd(0x1e, 0); cmd(0x23, 1); cmd(0xde, 1); cmd(0xe7, 0);
        cmd(0x12, 0x800000 | 0x100 | 0x1c); cmd(0x01, cursor*4);
        rect(0, 0, 240, 272, 30000, RED);
        cmd(0x9c, 0x88000); cmd(0x23, 0); rect(0, 0, 64, 64, 0, RED);
        cmd(0x9c, 0); cmd(0xd3, 0x401); rect(0, 0, 480, 136, 0, 0); cmd(0xd3, 0);
        cmd(0x23, 1); cmd(0xde, 7);
        rect(0, 0, 480, 272, 10000, GREEN);
    }
    if (mode==155) {
        /* 27 screen-wide buffers fill the memory for them at twice the PSP's
         * resolution. The last one is then sampled by a draw into itself,
         * which takes a copy of it: an older buffer has to make room. */
        cmd(0x1e, 0); cmd(0x12, 0x800000 | 0x100 | 0x1c); cmd(0x01, cursor*4);
        for (unsigned format=0; format<3; ++format) for (unsigned i=0; i<9; ++i) {
            cmd(0xd2, format); cmd(0x9c, 0x88000 + i*0x22000);
            rect(0, 0, 64, 64, 10000, format==2 && i==8 ? 0xff00ff00u : 0xff0000ffu);
        }
        cmd(0xa0, 0x88000 + 8*0x22000); cmd(0xa8, 0x040000 | 512); cmd(0xb8, 0x0607);
        cmd(0xc3, 2); cmd(0xc6, 0); cmd(0xc7, 0x101); cmd(0xc9, 0x103);
        cmd(0xcb, 0); cmd(0x1e, 1);
        cmd(0x12, 0x800000 | 0x100 | 0x1c | 2); cmd(0x01, cursor*4);
        ram[cursor++] = 0; vertex(64, 0, 10000, 0xffffffff);
        ram[cursor++] = 64<<16 | 64; vertex(128, 64, 10000, 0xffffffff);
        cmd(0x04, 6 << 16 | 2);
        /* The buffer shown had to make room too. Its pixels are in memory now,
         * and what is read back here is only what was drawn since. */
        cmd(0xd2, 3); cmd(0x9c, 0); cmd(0x1e, 0);
        cmd(0x12, 0x800000 | 0x100 | 0x1c); cmd(0x01, cursor*4);
        rect(0, 0, 480, 272, 10000, BLUE);
        cmd(0x1e, 1); cmd(0xcb, 0);
        cmd(0x12, 0x800000 | 0x100 | 0x1c | 2); cmd(0x01, cursor*4);
        ram[cursor++] = 0; vertex(0, 0, 10000, 0xffffffff);
        ram[cursor++] = 64<<16 | 128; vertex(128, 64, 10000, 0xffffffff);
        cmd(0x04, 6 << 16 | 2);
    }
    if (mode==90 || mode==91) {
        /* A line and a point take their texels from the coordinates their
         * vertices hold: a line walks them along it as it does the colour
         * (ppsspp-ref Rasterizer.cpp DrawLine), a point keeps the one it has
         * (DrawPoint). Each of the four blocks of the texture is 64 pixels
         * of the 256 the line crosses, so a texel boundary falls between two
         * pixel centres and nothing rounds either way. */
        for (unsigned y=0; y<4; ++y) for (unsigned x=0; x<4; ++x)
            ram[TEXELS/4 + y*4 + x] = 0xff000000 | tex_colors[(x>=2) + 2*(y>=2)];
        cmd(0x12, 0x800000 | 0x100 | 0x1c | 2); cmd(0x01, cursor*4);
        cmd(0xa0, TEXELS); cmd(0xa8, 0x080004); cmd(0xb8, 0x0202);
        cmd(0xc3, 3); cmd(0xc7, 0x101); cmd(0xc9, 0x103);
        cmd(0xcb, 0); cmd(0x1e, 1);
        if (mode==90) {
            for (unsigned row=0; row<2; ++row) {
                ram[cursor++] = (2*row)<<16 | 0; vertex(64, 100+40*row, 10000, 0xffffffff);
                ram[cursor++] = (2*row)<<16 | 4; vertex(320, 100+40*row, 10000, 0xffffffff);
                cmd(0x04, 1 << 16 | 2);
            }
        } else {
            for (unsigned i=0; i<4; ++i) {
                ram[cursor++] = (2*(i>=2))<<16 | (2*(i&1)); vertex(100+30*i, 150, 10000, 0xffffffff);
            }
            cmd(0x04, 0 << 16 | 4);
        }
    }
    if (mode==140) {
        /* -1/32 rounds to texel zero, but -1/16 belongs to texel -1.
         * The two edges of the texture have distinct colours. */
        for (unsigned y=0; y<8; ++y) for (unsigned x=0; x<8; ++x)
            ram[TEXELS/4+y*8+x] = 0xff000000 | (x==0 ? GREEN : RED);
        cmd(0x12, 0x800000 | 0x100 | 0x1c | 3); cmd(0x01, cursor*4);
        cmd(0xa0, TEXELS); cmd(0xa8, 0x080008); cmd(0xb8, 0x0303);
        cmd(0xc3, 3); cmd(0xc6, 0); cmd(0xc7, 0); cmd(0xc9, 0x103);
        cmd(0xcb, 0); cmd(0x1e, 1);
        for (unsigned i=0; i<2; ++i) {
            float uv[] = {i==0 ? -1.0f/32 : -1.0f/16, 0.0f};
            for (unsigned j=0; j<2; ++j) {
                memcpy(ram+cursor, uv, sizeof(uv)); cursor += 2;
                vertex(64+64*(i+j), 64+64*j, 10000, 0xffffffff);
            }
            cmd(4, 6<<16 | 2);
        }
    }
    if (mode==89) {
        /* The colour test against a texel colour: the GE tests the colour
         * the texture function left, not the primitive's (ppsspp-ref
         * DrawPixel.cpp, after Rasterizer.cpp applies the texture). The
         * texture replaces the colour, so each block is tested as itself,
         * and the two that match the reference under the mask are kept. */
        for (unsigned y=0; y<4; ++y) for (unsigned x=0; x<4; ++x)
            ram[TEXELS/4 + y*4 + x] = 0xff000000 | tex_colors[(x>=2) + 2*(y>=2)];
        cmd(0x12, 0x800000 | 0x100 | 0x1c | 2); cmd(0x01, cursor*4);
        cmd(0xa0, TEXELS); cmd(0xa8, 0x080004); cmd(0xb8, 0x0202);
        cmd(0xc3, 3); cmd(0xc7, 0x101); cmd(0xc9, 0x103);
        cmd(0xcb, 0); cmd(0x1e, 1);
        /* Keep the two blocks whose red matches the reference. */
        cmd(0x27, 1); cmd(0xd8, 2); cmd(0xd9, 0xf0); cmd(0xda, 0xff);
        ram[cursor++] = 0; vertex(64, 64, 10000, 0xffffffff);
        ram[cursor++] = 4<<16 | 4; vertex(320, 192, 10000, 0xffffffff);
        cmd(0x04, 6 << 16 | 2);
    }
    if (mode==87) {
        /* A texture whose texels differ in alpha, with the alpha test the
         * GE applies to each fragment after texturing (ppsspp-ref
         * DrawPixel.cpp): the texels it rejects leave the buffer alone. */
        for (unsigned y=0; y<4; ++y) for (unsigned x=0; x<4; ++x)
            ram[TEXELS/4 + y*4 + x] = (((x>=2) + 2*(y>=2)) & 1 ? 0x20000000u : 0xff000000u)
                | tex_colors[(x>=2) + 2*(y>=2)];
        cmd(0x12, 0x800000 | 0x100 | 0x1c | 2); cmd(0x01, cursor*4);
        cmd(0xa0, TEXELS); cmd(0xa8, 0x080004); cmd(0xb8, 0x0202);
        cmd(0xc3, 3); cmd(0xc7, 0x101); cmd(0xc9, 0x103);
        cmd(0xcb, 0); cmd(0x1e, 1);
        cmd(0x22, 1); cmd(0xdb, 0xff << 16 | 128 << 8 | 7);
        ram[cursor++] = 0; vertex(64, 64, 10000, 0xffffffff);
        ram[cursor++] = 4<<16 | 4; vertex(320, 192, 10000, 0xffffffff);
        cmd(0x04, 6 << 16 | 2);
    }
    if (mode==84 || mode==113) {
        /* The narrowest textures the GE draws: four texels across, whose
         * rows are not the eight a linear texture holds. The second case
         * repeats it twice each way. */
        unsigned reach = mode==84 ? 4 : 8;
        for (unsigned y=0; y<4; ++y) for (unsigned x=0; x<4; ++x)
            ram[TEXELS/4 + y*4 + x] = 0xff000000 | tex_colors[(x>=2) + 2*(y>=2)];
        cmd(0x12, 0x800000 | 0x100 | 0x1c | 2); cmd(0x01, cursor*4);
        cmd(0xa0, TEXELS); cmd(0xa8, 0x080004); cmd(0xb8, 0x0202);
        cmd(0xc3, 3); cmd(0xc7, mode==84 ? 0x101 : 0); cmd(0xc9, 0x103);
        cmd(0xcb, 0); cmd(0x1e, 1);
        ram[cursor++] = 0; vertex(64, 64, 10000, 0xffffffff);
        ram[cursor++] = reach<<16 | reach; vertex(320, 192, 10000, 0xffffffff);
        cmd(0x04, 6 << 16 | 2);
    }
    if (mode==83) {
        /* A texture that is the draw buffer: the sprite copies the rectangle
         * drawn above it, which only the pixels already drawn hold. */
        rect(32,16,96,48,10000,GREEN);
        cmd(0x12, 0x800000 | 0x100 | 0x1c | 2); cmd(0x01, cursor*4);
        cmd(0xa0, 0); cmd(0xa8, 0x040000 | 512); cmd(0xb8, 0x0607);
        cmd(0xc3, 3); cmd(0xc7, 0x101); cmd(0xc9, 0x103);
        cmd(0xcb, 0); cmd(0x1e, 1);
        ram[cursor++] = 0; vertex(200, 100, 10000, 0xffffffff);
        ram[cursor++] = 64<<16 | 128; vertex(328, 164, 10000, 0xffffffff);
        cmd(0x04, 6 << 16 | 2);
    }
    if (mode==78 || mode==79) {
        /* Texture coordinates that leave the texture twice over, repeated or
         * clamped at its edge. */
        for (unsigned y=0; y<8; ++y) for (unsigned x=0; x<8; ++x)
            ram[TEXELS/4 + y*8 + x] = 0xff000000 | tex_colors[(x>=4) + 2*(y>=4)];
        cmd(0x12, 0x800000 | 0x100 | 0x1c | 2); cmd(0x01, cursor*4);
        cmd(0xa0, TEXELS); cmd(0xa8, 0x080008); cmd(0xb8, 0x0303);
        cmd(0xc3, 3); cmd(0xc7, mode==78 ? 0 : 0x101); cmd(0xc9, 0x103);
        cmd(0xcb, 0); cmd(0x1e, 1);
        ram[cursor++] = 0; vertex(64, 64, 10000, 0xffffffff);
        ram[cursor++] = 0x100010; vertex(320, 192, 10000, 0xffffffff);
        cmd(0x04, 6 << 16 | 2);
    }
    if (mode>=60 && mode<=62) {
        if (mode==60) cmd(0xe8,0x55aa0f);
        else {
            cmd(0x21,1); cmd(0xdf,mode==61?0x532:0xaa);
            if (mode==62) { cmd(0xe0,0x3480cb); cmd(0xe1,0x9f7424); }
        }
        rect(75,43,320,220,10000,GREEN);
    }
    if (mode>=63 && mode<=65) {
        static const unsigned func[]={1,2,4};
        for (unsigned i=0;i<64;i++) ram[TEXELS/4+i]=0x80000000|BLUE;
        cmd(0x12,0x80011e); cmd(0x01,cursor*4);
        cmd(0xa0,TEXELS); cmd(0xa8,0x080008); cmd(0xb8,0x0303); cmd(0xc3,3);
        cmd(0xc7,0x101); cmd(0xc9,0x100|func[mode-63]); cmd(0xca,RED); cmd(0x1e,1);
        ram[cursor++]=0; vertex(75,43,10000,GREEN);
        ram[cursor++]=0x80008; vertex(320,220,10000,GREEN);
        cmd(4,0x60002);
    }
    if (mode == 2 || mode == 3) rect(200, 95, 460, 243, 25000, RED);
    cmd(0x0f, 0); cmd(0x0c, 0);
}

static const uint8_t *guest(void *p, uint32_t address, uint32_t size) {
    (void)p;
    /* Video memory answers to four mirrors of the same 2 MiB. */
    if ((address>>24)==4) {
        uint32_t offset=address&0x1fffffu;
        return size<=sizeof(vram_memory)-offset ? vram_memory+offset : NULL;
    }
    if (probe_size) {
        uint32_t offset=address-RAM;
        return offset<=probe_size && size<=probe_size-offset ? probe_memory+offset : NULL;
    }
    if (address < RAM || address-RAM > sizeof(ram) || size > sizeof(ram)-(address-RAM)) return NULL;
    return (const uint8_t *)ram + (address-RAM);
}

static uint8_t *guest_write(void *p, uint32_t address, uint32_t size);
/* A recorded frame (tools/ppplay.py): its header, and the video memory writes
 * that belong between its draws, read from the file as the list gets there. */
typedef struct { uint32_t magic, memory, rows, words, writes, blobs, address, display; } Recorded;
typedef struct { uint32_t at, to, size, pitch, rows, from; } Write;
#define TRANSLATION 0xfffffe00u
typedef struct { uint64_t first; unsigned size; uint8_t bytes[JOB_READ_PAGE]; } ReadPage;
static struct {
    SceUID file;
    SceOff table, blobs;
    uint32_t count, done, blob_bytes;
    uint64_t heartbeat;
    Write next;
    int loaded, error;
} feed;
static ReadPage table_page, blob_page;

/* A snapshot often writes a few bytes out of every row. Read whole file
 * pages once, separately for the write descriptors and their payloads, to
 * avoid seeking between the table and VRAM data for each piece. Only the
 * requested bytes are copied into VRAM, after its normal synchronization. */
static int feed_read(ReadPage *page, SceOff base, uint64_t limit, uint64_t at, void *out, unsigned size) {
    if (at > limit || size > limit-at) return -61;
    uint8_t *dest = out;
    while (size) {
        if (!page->size || at < page->first || at-page->first >= page->size) {
            uint64_t first = at & ~((uint64_t)JOB_READ_PAGE-1);
            unsigned count = limit-first < JOB_READ_PAGE ? (unsigned)(limit-first) : JOB_READ_PAGE;
            page->size = 0;
            if (sceIoLseek(feed.file, base+(SceOff)first, SCE_SEEK_SET) < 0 ||
                sceIoRead(feed.file, page->bytes, count) != (int)count) return -60;
            page->first = first;
            page->size = count;
        }
        unsigned offset = (unsigned)(at-page->first), part = page->size-offset;
        if (part > size) part = size;
        memcpy(dest, page->bytes+offset, part);
        dest += part;
        at += part;
        size -= part;
    }
    return 0;
}

static int feed_load(void) {
    feed.loaded = 0;
    if (feed.done == feed.count) return 0;
    feed.error = feed_read(&table_page, feed.table, (uint64_t)feed.count*sizeof(Write),
                           (uint64_t)feed.done*sizeof(Write), &feed.next, sizeof(Write));
    if (feed.error) return feed.error;
    feed.loaded = 1;
    return 0;
}
static Ge *feeds;
static int trace_frames;
static void frame_progress(const char *phase, uint32_t address, int rc) {
    record("TRACE %s at=%08x rc=%d\n", phase, (unsigned)address, rc);
}
static int feed_write(const Write *w) {
    /* No bytes: the address translation the GE has from here on. */
    if (!w->size && w->from == TRANSLATION) return ge_address_translation(feeds, w->to) ? -61 : 0;
    if (!w->rows || w->to > sizeof(vram_memory) ||
        (uint64_t)w->to + (uint64_t)(w->rows-1)*w->pitch + w->size > sizeof(vram_memory)) return -61;
    if (w->size) {
        /* What the GE drew beside the bytes written stays: rows with gaps
         * have the whole span written back at once. */
        int rc = w->rows > 1 && w->size != w->pitch ?
            gpu_sync(feeds, VRAM_BASE + w->to, (w->rows-1)*w->pitch + w->size, 0, guest, guest_write, NULL) : 0;
        for (unsigned y=0; y<w->rows && !rc; y++)
            rc = gpu_sync(feeds, VRAM_BASE + w->to + y*w->pitch, w->size, 1, guest, guest_write, NULL);
        if (rc) return rc;
    }
    if (w->from >= 0xffffff00u) {
        for (unsigned y=0; y<w->rows; y++) memset(vram_memory + w->to + y*w->pitch, (int)(w->from & 255), w->size);
        return 0;
    }
    if ((uint64_t)w->from + (uint64_t)(w->rows-1)*w->pitch + w->size > feed.blob_bytes) return -61;
    for (unsigned y=0; y<w->rows; y++) {
        int rc = feed_read(&blob_page, feed.blobs, feed.blob_bytes, w->from + (uint64_t)y*w->pitch,
                           vram_memory + w->to + y*w->pitch, w->size);
        if (rc) return rc;
    }
    return 0;
}
/* GpuJob.next: the first call has nothing due, each later one comes when the
 * list has reached the address the one before returned. */
static uint32_t feed_next(void *reached) {
    uint32_t *at = reached;
    while (!feed.error && feed.loaded && feed.next.at == *at) {
        if (trace_frames) frame_progress("write", RAM + *at, 0);
        feed.error = feed_write(&feed.next);
        feed.done++;
        /* Mark real progress through long but finite jobs. Keep normal log
         * traffic bounded and don't emit while a transfer or GPU call stalls. */
        if (!trace_frames && !feed.error && (feed.done & 15u) == 0) {
            uint64_t now = sceKernelGetProcessTimeWide();
            if (now - feed.heartbeat >= 2000000) {
                record("PROGRESS writes=%u/%u pc=%08x\n", (unsigned)feed.done, (unsigned)feed.count,
                        (unsigned)(RAM + *at));
                feed.heartbeat = now;
            }
        }
        if (!feed.error) feed_load();
    }
    *at = !feed.error && feed.loaded ? feed.next.at : ~0u;
    return *at == ~0u ? 0 : RAM + *at;
}

/* A pixel of video memory as the display shows it. */
static uint32_t shown_pixel(const Recorded *r, unsigned x, unsigned y) {
    unsigned stride = r->display & 0xffff, format = r->display >> 16, bytes = format == 3 ? 4 : 2;
    const uint8_t *p = vram_memory + ((r->address + (y*stride + x)*bytes) & 0x1fffffu & ~(bytes-1));
    if (format == 3) return p[0] | p[1]<<8 | p[2]<<16;
    unsigned v = p[0] | p[1]<<8, red, green, blue;
    if (format == 0) { red = v&31; green = v>>5&63; blue = v>>11&31; return (red<<3|red>>2) | (green<<2|green>>4)<<8 | (blue<<3|blue>>2)<<16; }
    if (format == 1) { red = v&31; green = v>>5&31; blue = v>>10&31; return (red<<3|red>>2) | (green<<3|green>>2)<<8 | (blue<<3|blue>>2)<<16; }
    return (v&15)*17 | (v>>4&15)*17<<8 | (v>>8&15)*17<<16;
}

/* Replays one recorded frame and leaves the file at the job after it. */
static int recorded_frame(Ge *ge, SceUID f, unsigned index, const Recorded *r) {
    static uint32_t line[480];
    SceOff start = sceIoLseek(f, 0, SCE_SEEK_CUR);
    /* Named before it runs, so that a crash says which one it was. */
    record("JOB %u\n", index);
    int rc = 0;
    if (r->memory > sizeof(probe_memory) || !r->memory || (r->memory & 3) || 4ull*r->words > r->memory || r->rows != 272) rc = -62;
    if (!rc && sceIoRead(f, probe_memory, r->memory) != (int)r->memory) rc = -60;
    probe_size = r->memory;
    memset(vram_memory, 0, sizeof(vram_memory));
    memset(&feed, 0, sizeof(feed));
    table_page.size = blob_page.size = 0;
    feed.file = f; feed.table = start + r->memory; feed.blobs = feed.table + (SceOff)r->writes*sizeof(Write);
    feed.count = r->writes; feed.blob_bytes = r->blobs;
    if (!rc) rc = feed_load();
    /* A recorded list holds whatever the game set, commands outside the
     * documented paths included. Drop those, and say which they were. */
    unsigned dropped = 0;
    uint32_t kinds[8] = {0};
    uint32_t *list = (uint32_t *)probe_memory;
    if (!rc) for (unsigned i=0; i<r->words; i++) if (!ge_accepts(list[i])) {
        kinds[list[i]>>29] |= 1u << (list[i]>>24 & 31);
        list[i] = 0; dropped++;
    }
    const uint32_t *pixels = NULL;
    uint32_t stride = 0, reached = ~0u;
    GpuJob job = {.next=feed_next, .user=&reached, .progress=trace_frames ? frame_progress : NULL};
    feeds = ge;
    gpu_reset(ge);
    if (!rc) rc = ge_start(ge, RAM);
    uint64_t began = sceKernelGetProcessTimeWide();
    feed.heartbeat = began;
    if (!rc) rc = gpu_render(ge, 1, guest, guest_write, NULL, &job, &pixels, &stride);
    unsigned elapsed = (unsigned)(sceKernelGetProcessTimeWide() - began);
    if (!rc) rc = feed.error;
    /* The display scans video memory out, like any other reader of it. */
    if (trace_frames) frame_progress("scanout", VRAM_BASE, rc);
    if (!rc) rc = gpu_sync(ge, VRAM_BASE, sizeof(vram_memory), 0, guest, guest_write, NULL);
    char names[160];
    unsigned n = 0;
    for (unsigned op=0; op<256 && n+4<sizeof(names); op++)
        if (kinds[op>>5] >> (op&31) & 1) n += snprintf(names+n, sizeof(names)-n, "%s%02x", n ? "," : "", op);
    if (!n) memcpy(names, "-", 2);
    int depth = 1;
    if (!rc) {
        uint32_t header[4] = {0x46584950, index, 272, 0};
        SceUID out = sceIoOpen("ux0:data/gegpu0001.pixels", SCE_O_WRONLY|SCE_O_CREAT|SCE_O_APPEND, 0666);
        if (out < 0 || sceIoWrite(out, header, sizeof(header)) != (int)sizeof(header)) rc = -63;
        for (unsigned y=0; y<272 && !rc; y++) {
            for (unsigned x=0; x<480; x++) line[x] = shown_pixel(r, x, y) | 0xff000000u;
            if (sceIoWrite(out, line, sizeof(line)) != (int)sizeof(line)) rc = -63;
        }
        /* Match the PSP recorder: read the final Z address/stride through
         * the mirror for the last depth-writing draw's colour format. A
         * backend surface alone may contain its private depth initialization,
         * or may have been evicted or overwritten by aliased colour/CPU data. */
        uint32_t address = 0, across = 0;
        unsigned format = 0, depth_format = 0, have_depth_format = 0;
        unsigned clear = 0, test = 0, no_write = 0;
        for (unsigned i=0; i<r->words; i++) {
            unsigned w = list[i];
            switch (w>>24) {
            case 0x9e: address = w & 0x1ffff0; break;
            case 0x9f: across = w & 0x7fc; break;
            case 0xd2: format = w & 3; break;
            case 0xd3: clear = w & 0xffff; break;
            case 0x23: test = w & 1; break;
            case 0xe7: no_write = w & 1; break;
            case 0x04: case 0x05: case 0x06:
                if (clear & 1 ? (clear & 0x400) != 0 : test && !no_write) {
                    depth_format = format;
                    have_depth_format = 1;
                }
                break;
            }
        }
        if (!rc && across) {
            static uint16_t values[512];
            uint32_t found[4] = {0x46504544, index, 272, sizeof(values)};
            unsigned count = across < 512 ? across : 512;
            uint32_t mirror = (have_depth_format ? depth_format : format)==3 ? 0x04600000 : 0x04200000;
            if (sceIoWrite(out, found, sizeof(found)) != (int)sizeof(found)) rc = -63;
            for (unsigned y=0; y<272 && !rc; y++) {
                uint32_t offset = (address + y*across*2) & 0x1fffff;
                memset(values + count, 0, (512-count)*sizeof(values[0]));
                depth = ge_vram_read(ge, mirror | offset, (uint8_t *)values, count*2, guest, NULL);
                if (depth || sceIoWrite(out, values, sizeof(values)) != (int)sizeof(values)) rc = -63;
            }
        }
        if (out >= 0) sceIoClose(out);
    }
    record("DUMP %u rc=%d fault=%08x stage=%u words=%u dropped=%u ops=%s elapsed_us=%u depth=%d\n",
        index, rc, (unsigned)ge_fault(ge), (unsigned)ge_stage(ge), (unsigned)r->words, dropped, names, elapsed, depth);
    sceIoLseek(f, feed.blobs + r->blobs, SCE_SEEK_SET);
    return rc;
}

static int external_probes(Ge *ge) {
    SceUID f=sceIoOpen("ux0:data/gegpu0001.probes",SCE_O_RDONLY,0);
    if (f<0) return 0;
    uint32_t header[8],table[256];
    for (unsigned i=0;i<256;i++) {
        unsigned v=i;
        for (int j=0;j<8;j++) v=(v>>1)^((v&1)?0xedb88320u:0);
        table[i]=v;
    }
    unsigned failed=0,count=0;
    for (;;) {
        int n=sceIoRead(f,header,4*sizeof(header[0]));
        if (!n) break;
        /* As in run_all: an idle console would stop the app partway. */
        sceKernelPowerTick(SCE_KERNEL_POWER_TICK_DEFAULT);
        if (n==4*(int)sizeof(header[0]) && header[0]==0x46504547) {
            if (sceIoRead(f,header+4,4*sizeof(header[0]))!=4*(int)sizeof(header[0])) { failed++; break; }
            Recorded r;
            memcpy(&r,header,sizeof(r));
            failed+=recorded_frame(ge,f,count++,&r)!=0;
            continue;
        }
        if (n!=4*(int)sizeof(header[0]) || header[0]!=0x31504547 || header[1]>sizeof(probe_memory) ||
            !header[1] || !header[2] || header[2]>272 ||
            sceIoRead(f,probe_memory,header[1])!=(int)header[1]) { failed++; break; }
        probe_size=header[1];
        gpu_reset(ge);
        int rc=ge_start(ge,RAM);
        const uint32_t *pixels=NULL;
        uint32_t stride=0,crc=~0u;
        if (!rc) rc=gpu_render(ge,1,guest,guest_write,NULL,NULL,&pixels,&stride);
        if (!rc) for (unsigned y=0;y<header[2];y++) {
            const uint8_t *src=(const uint8_t *)(pixels+y*stride);
            for (unsigned i=0;i<480*4;i++) crc=table[(crc^src[i])&255]^(crc>>8);
        }
        crc=~crc;
        record("PROBE %u rc=%d fault=%08x crc=%08x expected=%08x stage=%u\n",count,rc,(unsigned)ge_fault(ge),(unsigned)crc,(unsigned)header[3],(unsigned)ge_stage(ge));
        if (!rc && crc!=header[3] && pixels) {
            SceUID out=sceIoOpen("ux0:data/gegpu0001.pixels",SCE_O_WRONLY|SCE_O_CREAT|SCE_O_APPEND,0666);
            if (out>=0) {
                sceIoWrite(out,header,16);
                for (unsigned y=0;y<header[2];y++) sceIoWrite(out,pixels+y*stride,480*4);
                sceIoClose(out);
            }
        }
        count++;
        failed+=rc!=0 || crc!=header[3];
    }
    sceIoClose(f);
    probe_size=0;
    record("PROBES count=%u failed=%u\n",count,failed);
    return failed || !count ? -9 : 0;
}
static uint8_t *guest_write(void *p, uint32_t address, uint32_t size) {
    /* A recorded job owns all the memory it holds; a fixture keeps its list
     * and vertices out of reach of a transfer. */
    if (!probe_size && address >= RAM && address < RAM + TRANSFER) return NULL;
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

/* What a draw buffer of this format holds of a color, read back the way the
 * PSP expands it: each channel's top bits, repeated into the low ones. */
static uint32_t to_format(uint32_t color, unsigned format) {
    static const unsigned bits[][3] = {{5,6,5},{5,5,5},{4,4,4}};
    if (format > 2) return color;
    uint32_t out = 0;
    for (unsigned i = 0; i < 3; ++i) {
        unsigned b = bits[format][i], shift = 8-b;
        unsigned held = ((color>>(8*i)) & 255) >> shift;
        out |= ((held<<shift) | (held>>(2*b-8))) << (8*i);
    }
    return out;
}

/* The GE's sixteen logic operations over a source and a destination colour
 * (ppsspp-ref ge_constants.h GE_LOGIC_*). */
static uint32_t logic_colour(unsigned op, uint32_t s, uint32_t d) {
    uint32_t r;
    switch (op) {
    case 0: r=0; break;
    case 1: r=s&d; break;
    case 2: r=s&~d; break;
    case 3: r=s; break;
    case 4: r=~s&d; break;
    case 5: r=d; break;
    case 6: r=s^d; break;
    case 7: r=s|d; break;
    case 8: r=~(s|d); break;
    case 9: r=~(s^d); break;
    case 10: r=~d; break;
    case 11: r=s|~d; break;
    case 12: r=~s; break;
    case 13: r=~s|d; break;
    case 14: r=~(s&d); break;
    default: r=0xffffffu; break;
    }
    return r & 0xffffffu;
}

static uint32_t expected(unsigned mode, unsigned px, unsigned py, unsigned scale) {
    unsigned x = px/scale, y = py/scale;
    if (mode == 6 || mode==50) {
        unsigned xs = px*16+8, ys = py*16+8;
        return xs >= 804*scale && ys >= 802*scale && xs+ys < 4006*scale ? GREEN : BLUE;
    }
    if (mode == 5 && x >= 91 && x <= 257 && y >= 65 && y <= 174) return GREEN;
    if (mode>=11 && mode<=21 && x>=64 && x<320 && y>=64 && y<192)
        /* PSP DXT endpoints are left shifted, not bit replicated (PPSSPP
         * TextureDecoder.cpp, DXTDecoder::DecodeColors). */
        return primary[(x>=192) + 2*(y>=128)] & (mode>=19 ? 0xf8fcf8 : 0xffffff);
    if (mode==59 && x>=336 && x<464 && y>=64 && y<192)
        return tex_colors[(x>=400) + 2*(y>=128)];
    if (mode==110 && x>=64 && x<320 && y>=64 && y<192) return 0x5080a0;
    if (mode==141 && x>=64 && x<320 && y>=64 && y<192) return x<192 ? 0x5080a0 : 0x204060;
    if ((mode == 8 || mode == 22 || mode==59) && x >= 64 && x < 320 && y >= 64 && y < 192)
        return tex_colors[(x>=192) + 2*(y>=128)];
    if (mode==67) {
        if (x>=64&&x<192&&y>=64&&y<128) return 0x00ff0000;
        if (x>=224&&x<352&&y>=64&&y<128) return 0x00ff0000;
        if (x>=64&&x<192&&y>=144&&y<208) return 0x000000ff;
    }
    if (mode==96) {
        /* The same square as the plain texture matrix case, with u = 2x/(1+x)
         * over it: the texel boundary at one half sits at a third of the
         * way, 42.7 pixels in, and v stays at five eighths, in the third
         * row. */
        if (x < 96 || x >= 224 || y < 81 || y >= 209) return BLUE;
        float model = (((float)px + .5f)/(float)scale - 96.125f)/128.0f;
        return tex_colors[(2*model/(1+model) >= .5f) + 2];
    }
    if (mode==95) {
        /* Each quad covers 64 pixels from the corner of the unit square it
         * sits in, and shows the block of the texture its normal names. */
        unsigned col = x>=96 && x<160 ? 0 : x>=192 && x<256 ? 1 : 2;
        unsigned row = y>=81 && y<145 ? 0 : y>=177 && y<241 ? 1 : 2;
        return col<2 && row<2 ? tex_colors[col + 2*row] : BLUE;
    }
    if (mode==111 || mode==112) {
        if (x < 96 || x >= 224 || y < 81 || y >= 209) return BLUE;
        /* Half way: (colour*128 + fog*127 + 255) / 256 a channel. With no
         * scale the factor is zero, which leaves the fog colour. */
        return mode==111 ? 0x188048u : 0x204060u;
    }
    if (mode==94) {
        /* The unit square covers screen x 96.125 to 224.125 and y 81.125 to
         * 209.125, with a texel every 32 pixels. */
        if (x < 96 || x >= 224 || y < 81 || y >= 209) return BLUE;
        unsigned tx = (x - 96)/32, ty = (y - 81)/32;
        return tex_colors[(tx>=2) + 2*(ty>=2)];
    }
    if (mode==33 || mode==34 || mode==92) return x>=96 && x<288 && y>=81 && y<177 ? GREEN : BLUE;
    /* The same patch, moved 64 pixels right by the bone its control points
     * are weighted to. */
    if (mode==93) return x>=160 && x<352 && y>=81 && y<177 ? GREEN : BLUE;
    if (mode == 9 || mode==35 || mode==36 || mode==66) {
        unsigned xs = px*16+8, ys = py*16+8;
        if (mode==36 || mode==66) { if (x<64) return BLUE; xs-=1024*scale; }
        return xs >= 1538*scale && ys >= 1298*scale && xs+ys < 4884*scale ? (mode==66?0x188090:GREEN) : BLUE;
    }
    unsigned green = x >= 75 && x < 320 && y >= 43 && y < 220;
    unsigned red = x >= 200 && x < 460 && y >= 95 && y < 243;
    if (green && mode>=63 && mode<=65) {
        static const uint32_t color[]={0x588224,0x1a9e42,0xb0ff48};
        return color[mode-63];
    }
    if (green && mode==60) return (BLUE & 0x55aa0f)|(GREEN & 0xaa55f0);
    if (green && mode==61) return 0x907c18;
    if (green && mode==62) {
        uint32_t out=0;
        for (unsigned shift=0; shift<24; shift+=8) {
            unsigned s=(GREEN>>shift)&255,d=(BLUE>>shift)&255;
            unsigned a=(0x3480cb>>shift)&255,b=(0x9f7424>>shift)&255;
            unsigned v=((2*s+1)*(2*a+1)>>10)+((2*d+1)*(2*b+1)>>10);
            out |= (v>255?255:v)<<shift;
        }
        return out;
    }
    if (green && mode==51) {
        static const int d[]={1,7,-8,-1};
        return (uint32_t)((0x10+d[x&3])<<16 | (0xc0+d[x&3])<<8 | (0x30+d[x&3]));
    }
    if (green && mode==52) return GREEN^BLUE;
    if (green && mode==53) return GREEN&BLUE;
    if (green && mode==54) return GREEN^0xffffff;
    if (green && mode>=97 && mode<=109) return logic_colour(other_logic[mode-97],GREEN,BLUE);
    if (mode>=55 && mode<=58) {
        static const unsigned a[]={0xed,0x13,0x11,0x17};
        return BLUE | ((green ? a[mode-55] : 0x12u)<<24);
    }
    if (mode>=68 && mode<=71) {
        static const unsigned a[]={0x37,0x13,0x11,0xed};
        return BLUE | ((green ? a[mode-68] : 0x12u)<<24);
    }
    if (mode>=72 && mode<=77) {
        /* Which of the three depths each comparison keeps. */
        static const unsigned pass[]={0,2,5,3,4,6};
        unsigned area = x>=20 && x<160 ? 1 : x>=170 && x<310 ? 2 : x>=320 && x<460 ? 4 : 0;
        return y>=43 && y<220 && (pass[mode-72] & area) ? GREEN : BLUE;
    }
    if (mode==88) {
        /* The second buffer drawn one to one into the first: red with the
         * green rectangle its own draw left in it. */
        if (x < 160 || x >= 288 || y < 60 || y >= 188) return BLUE;
        unsigned tx = x - 160, ty = y - 60;
        return tx >= 16 && tx < 80 && ty >= 16 && ty < 80 ? GREEN : RED;
    }
    if (mode==90) {
        /* One pixel high each, at the rows the two lines drew, with the
         * texel the walk reached: each block is 64 of the 256 pixels. */
        if (x < 64 || x >= 320 || (y != 100 && y != 140)) return BLUE;
        return tex_colors[((x - 64)/64 >= 2) + 2*(y == 140)];
    }
    if (mode==91) {
        /* Four single pixels, each the texel its own coordinates name. */
        if (y != 150 || x < 100 || x > 190 || (x - 100)%30) return BLUE;
        unsigned i = (x - 100)/30;
        return tex_colors[(i&1) + 2*(i>=2)];
    }
    if (mode==89) {
        /* The same four blocks, with the two whose red is not the
         * reference rejected by the colour test. */
        if (x < 64 || x >= 320 || y < 64 || y >= 192) return BLUE;
        unsigned tx = (x - 64)*4/256, ty = (y - 64)*4/128, i = (tx>=2) + 2*(ty>=2);
        return (tex_colors[i] & 0xff) == 0xf0 ? tex_colors[i] : BLUE;
    }
    if (mode==87) {
        /* The same four blocks as the narrow texture case, but the two odd
         * ones are rejected by the alpha test and keep the clear colour. */
        if (x < 64 || x >= 320 || y < 64 || y >= 192) return BLUE;
        unsigned tx = (x - 64)*4/256, ty = (y - 64)*4/128, i = (tx>=2) + 2*(ty>=2);
        return i & 1 ? BLUE : tex_colors[i];
    }
    if (mode==86) {
        /* Twice each pixel centre, in target pixels: inside the triangle
         * (100,60)-(380,60)-(100,220) when it is right of x=100, below y=60
         * and inside the edge 4x+7y=1940 between the other two corners. */
        unsigned cx = 2*px+1, cy = 2*py+1;
        return cx >= 200*scale && cy >= 120*scale && 4*cx + 7*cy <= 3880*scale ? GREEN : BLUE;
    }
    if (mode==115 || mode==116 || mode==119 || mode==144) {
        /* The unit square as the matrices and viewport above place it. */
        unsigned inside = x>=96 && x<224 && y>=81 && y<209;
        return !inside ? BLUE : mode==115 ? 0x00ffff : mode==144 ? 0x004418 : mode==116 ? tex_colors[3] : GREEN;
    }
    if (mode==117) return x>=64 && x<320 && y>=64 && y<192 ? ((x-64)/2 & 63) < 32 ? GREEN : RED : BLUE;
    if (mode==118) return x>=64 && x<320 && y>=64 && y<192 ? tex_colors[2] : BLUE;
    if (mode==120) return x>=64 && x<320 && y>=8 && y<264 ? ((y-8)*4 & 511) < 256 ? RED : GREEN : BLUE;
    if (mode==121) return x>=96 && x<288 && y>=81 && y<177 ? GREEN : BLUE;
    if (mode==122) return x>=91 && x<=257 && y>=65 && y<=174 ? x<176 ? GREEN : RED : BLUE;
    if (mode==123) return x>=64 && x<320 && y>=64 && y<192 ? y<128 ? GREEN : RED : BLUE;
    if (mode==124) return GREEN;
    if (mode==125) return x>=32 && x<408 && (x-32)%104<64 && y>=64 && y<128 ? 0x0000ff00 : BLUE;
    if (mode==145) return y>=60 && y<220 && x>=80 && x<304 ? (x<272 ? RED : GREEN) : BLUE;
    if (mode==146) return x<40 && y<240 ? (y<236 || x<8 || (x>=16 && x<32) ? 0x0000ff00u : 0x00000000u) : BLUE;
    if (mode==147) return x<64 && y<16 ? (y==0 || y==8 || y==9 ? 0x00424242u : y<=6 ? 0x00848484u : y==7 ? 0x00c6c6c6u : 0x00000000u) : BLUE;
    if (mode==148) return (x<32 || (x>=64 && x<96)) && y<32 ? 0x0000ff7fu : BLUE;
    if (mode==149) {
        if (y<32 && x>=32 && x<64) return 0x00ff5030u;
        if (y<32 && x>=64 && x<96) return 0x0000f0f0u;
        if (y<32 && x>=96 && x<128) return RED;
        if (y>=128 && y<160 && x>=128 && x<160) return 0x00a044ffu;
        if (x<288 && y<128) return (((x/16) + (y/16)) & 1) ? RED : GREEN;
        return BLUE;
    }
    if (mode==150) {
        if (y<64 && x<128) return RED;
        if (y<64 && x>=128 && x<192) return GREEN;
        if (y<64 && x>=192 && x<256) return x<224 ? GREEN : RED;
        return BLUE;
    }
    if (mode==151) {
        if (y<64 && x<64) return GREEN;
        if (y<64 && x>=64 && x<128) return RED;
        if (y<64 && x>=128 && x<192) return (px - 128 * scale) >= py ? 0x0000f0f0u : RED;
        return BLUE;
    }
    if (mode==152) {
        if (y<64 && x<64) return RED;
        if (y<64 && x>=128 && x<192) return GREEN;
        return BLUE;
    }
    if (mode==153) {
        if (y<16 && x<320) return ((x/16) & 1) ? RED : GREEN;
        return BLUE;
    }
    if (mode==154) return x>=64 && x<320 && y>=64 && y<192 ? GREEN : BLUE;
    if (mode==156) return (x>=128 && x<192 && y<64) || (x<64 && y>=192 && y<256) ? RED : GREEN;
    if (mode==155) return x<128 && y<64 ? 0x0000ff00u : BLUE;
    if (mode==142) return y>=64 && y<128 ? GREEN : BLUE;
    if (mode==143) return x<64 && y<64 ? (x<32 ? 0x00636363u : 0x00c6c6c6u) : BLUE;
    if (mode==134) return x<256 && y<128 ? GREEN : BLUE;
    if (mode==140) return y>=64 && y<128 && x>=64 && x<192 ? (x<128 ? GREEN : RED) : BLUE;
    if (mode==139) return x<256 && y<64 && !(y&3) ? GREEN : BLUE;
    if (mode==138) return x<64 && y<64 && (x&3)>=2 ? GREEN : BLUE;
    if (mode==137) return x<128 && y<160 ? x<64 ? RED : GREEN : x<160 && y<32 ? GREEN : BLUE;
    if (mode==136) return x>=128 || y>=64 ? BLUE : y<32 ? RED : GREEN;
    if (mode==135) return x>=8 && x<392 && y>=8 && y<72 ? GREEN : BLUE;
    if (mode==133) return x<384 && y<64 ? GREEN : BLUE;
    if (mode==132) return x>=256 || y>=64 ? BLUE : x>=40 && x<44 ? GREEN : RED;
    if (mode==131) return y<24 ? GREEN : BLUE;
    if (mode==130) return x<256 && y<256 ? GREEN : BLUE;
    if (mode==129) return y>=64 || x>=128 ? BLUE : x<64 || x&2 ? GREEN : RED;
    if (mode==128) return x<448 && y<64 ? GREEN : BLUE;
    if (mode==127) return ((x*512+256)/480/64 + (y*480+240)/272/60)&1 ? RED : GREEN;
    if (mode==126) return x>=80 && x<336 && y>=60 && y<220 ? GREEN : BLUE;
    if (mode==114) return x>=80 && x<336 && y>=60 && y<220 ? GREEN : BLUE;
    if (mode==85) return x>=144 && x<272 && y>=60 && y<220 ? GREEN : BLUE;
    if (mode==113 && x>=64 && x<320 && y>=64 && y<192) {
        unsigned tx=(x-64)*8/256&3, ty=(y-64)*8/128&3;
        return tex_colors[(tx>=2) + 2*(ty>=2)];
    }
    if (mode==84 && x>=64 && x<320 && y>=64 && y<192) {
        unsigned tx=(x-64)*4/256, ty=(y-64)*4/128;
        return tex_colors[(tx>=2) + 2*(ty>=2)];
    }
    /* (The rest of the lower half has the first clear's depth, 50000.) */
    if (mode==158) return y < 136 ? GREEN : x < 240 ? RED : BLUE;
    if (mode==157) {
        /* Beside the first block what was read before it changed, below it
         * what was read after. */
        unsigned i = x%128, j = y%64;
        if (y >= 128 || x >= (y < 64 ? 256u : 128u) || i < 32 || i >= 96 || j < 16 || j >= 48) return BLUE;
        return x < 128 && i < 64 ? RED : GREEN;
    }
    if (mode==83) {
        unsigned i = x-200, j = y-100;
        if (x>=200 && x<328 && y>=100 && y<164)
            return i>=32 && i<96 && j>=16 && j<48 ? GREEN : BLUE;
        return x>=32 && x<96 && y>=16 && y<48 ? GREEN : BLUE;
    }
    if ((mode==78 || mode==79) && x>=64 && x<320 && y>=64 && y<192) {
        unsigned tx=(x-64)*16/256, ty=(y-64)*16/128;
        if (mode==78) { tx&=7; ty&=7; } else { tx=tx>7?7:tx; ty=ty>7?7:ty; }
        return tex_colors[(tx>=4) + 2*(ty>=4)];
    }
    if (mode>=37 && mode<=48) {
        /* Result bits for the two fixed incoming values. */
        static const uint8_t pass[]={0,3,1,2,2,3,0,1,0,3,1,2};
        unsigned flags=pass[mode-37];
        return red && (flags&2) ? RED : green && (flags&1) ? GREEN : BLUE;
    }
    if (mode>=80 && mode<=82) return to_format(green ? GREEN : BLUE, mode-80);
    if (mode==31 || mode==32) return green ? GREEN : BLUE;
    if (mode>=23 && mode<=25) {
        unsigned a = green ? (mode==25 ? 0 : 0x37) : 0x12;
        return (a<<24) | (green ? GREEN : BLUE);
    }
    if (green && mode==26) return (GREEN & 0xff00ff) | (BLUE & 0xff00);
    if (green && mode>=27 && mode<=30) {
        uint32_t out=0;
        for (unsigned shift=0;shift<24;shift+=8) {
            int a=(GREEN>>shift)&255,b=(BLUE>>shift)&255;
            int diff=((2*a+1)*251>>10)-((2*b+1)*261>>10);
            int v=mode==27 ? (a<b?a:b) : mode==28 ? (a>b?a:b) : mode==29 ? diff : -diff;
            if (v>0) out|=(uint32_t)v<<shift;
        }
        return out;
    }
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
        if (mode == 134) fixture(i+1 < repeats ? BUFFERS_BEFORE : mode);
        if (mode == 7) memset((uint8_t *)ram + TRANSFER, 0, 24);
        /* The list is built once and replayed: case 67's block transfer
         * overwrites the texels it starts from, so put them back. */
        if (mode == 67) for (unsigned j=0;j<64;j++) ram[TEXELS/4+j]=0xffff0000;
        /* Case 154 is about what one frame leaves for the next. */
        if (mode != 154 || !i) gpu_reset(ge);
        rc = ge_start(ge, RAM);
        /* Case 131's buffer grows after its first draw, which goes to memory
         * and stays there: the draw that samples the new rows needs no other. */
        gpu_shows = mode == 131;
        if (!rc) rc = gpu_render(ge, scale, guest, guest_write, NULL, NULL, actual, stride);
        gpu_shows = 0;
        if (!rc && mode == 7 && memcmp((const uint8_t *)ram + TRANSFER, (const uint8_t *)ram + 0x818, 24)) rc = -8;
    }
    unsigned elapsed = (unsigned)(sceKernelGetProcessTimeWide() - start);
    unsigned errors = 0, first = 0, first_ref = 0, first_x = 0, first_y = 0;
    if (!rc) for (unsigned y = 0; y < 272*scale; ++y) for (unsigned x = 0; x < 480*scale; ++x) {
        uint32_t pixel = (*actual)[y*(*stride)+x] & ((mode>=23 && mode<=25) || (mode>=55 && mode<=58) || (mode>=68 && mode<=71) ? 0xffffffffu : 0xffffffu);
        uint32_t ref = expected(mode, x, y, scale);
        if (pixel != ref && !errors++) { first = pixel; first_ref = ref; first_x = x; first_y = y; }
    }
    record("CASE %u %s scale=%u pixels=%u mismatches=%u rc=%d fault=%08x first=%u,%u:%06x/%06x iterations=%u elapsed_us=%u\n",
            mode, names[mode], scale, rc ? 0 : 480*272*scale*scale, errors, rc, (unsigned)ge_fault(ge),
            first_x, first_y, (unsigned)first, (unsigned)first_ref, repeats, elapsed);
    mismatches = errors;
    results[mode][scale-1] = rc || errors ? -1 : 1;
    duration = elapsed/repeats;
    return rc;
}

static int show(unsigned mode, unsigned s, unsigned view, const uint32_t *actual, unsigned stride) {
    uint32_t *dst = gpu_display_buffer();
    for (unsigned y=0; y<544; ++y) for (unsigned x=0; x<960; ++x) {
        uint32_t ref = expected(mode, x*s/2, y*s/2, s);
        uint32_t raw = actual[(y*s/2)*stride + x*s/2];
        uint32_t gpu = raw & 0xffffff;
        dst[y*960+x] = 0xff000000 | (view == 0 ? gpu : view == 1 ? ref : view==3 ? (raw>>24)*0x10101 : gpu ^ ref);
    }
    unsigned passed=0;
    for (unsigned i=0;i<CASES;i++) passed+=(results[i][0]>0)+(results[i][1]>0);
    panel(dst,mode,s,view,menu,duration,mismatches,passed,results);
    return gpu_present();
}

static void put32(uint8_t *p,uint32_t v) { p[0]=v;p[1]=v>>8;p[2]=v>>16;p[3]=v>>24; }
static int save_view(const char *kind,unsigned mode,unsigned scale,const uint32_t *pixels,uint32_t stride) {
    uint8_t header[54]={0};
    memcpy(header,"BM",2); put32(header+2,sizeof(header)+sizeof(export_bmp));
    put32(header+10,sizeof(header)); put32(header+14,40); put32(header+18,960);put32(header+22,544);
    header[26]=1;header[28]=24;put32(header+34,sizeof(export_bmp));
    for(unsigned y=0;y<544;y++) for(unsigned x=0;x<960;x++) {
        uint32_t ref=expected(mode,x*scale/2,y*scale/2,scale);
        uint32_t gpu=pixels[(y*scale/2)*stride+x*scale/2];
        uint32_t v=!strcmp(kind,"gpu")?gpu:!strcmp(kind,"ref")?ref:(gpu^ref);
        size_t at=((size_t)(543-y)*960+x)*3;
        export_bmp[at]=v;export_bmp[at+1]=v>>8;export_bmp[at+2]=v>>16;
    }
    char path[128];snprintf(path,sizeof(path),"ux0:data/gegpu0001-%02u-%ux-%s.bmp",mode+1,scale,kind);
    SceUID f=sceIoOpen(path,SCE_O_WRONLY|SCE_O_CREAT|SCE_O_TRUNC,0666);
    if(f<0)return f;
    int a=sceIoWrite(f,header,sizeof(header)),b=sceIoWrite(f,export_bmp,sizeof(export_bmp));
    sceIoClose(f);
    record("EXPORT path=%s bytes=%u rc=%d\n",path,(unsigned)(a+b),a==(int)sizeof(header)&&b==(int)sizeof(export_bmp)?0:-1);
    return a==(int)sizeof(header)&&b==(int)sizeof(export_bmp)?0:-1;
}
static int save_views(unsigned mode,unsigned scale,const uint32_t *pixels,uint32_t stride) {
    int rc=0;
    for(unsigned i=0;i<3;i++) {
        const char *names[] = {"gpu","ref","diff"};
        int r=save_view(names[i],mode,scale,pixels,stride);
        if(r && !rc)rc=r;
    }
    return rc;
}

static int run_all(Ge *ge, const uint32_t **pixels, uint32_t *stride) {
    unsigned failed = 0;
    for (unsigned s=1; s<=2; ++s) for (unsigned c=0; c<CASES; ++c) {
        /* The suite takes minutes without a button press. Without this an
         * idle console stopped it partway, about 12 seconds in. */
        sceKernelPowerTick(SCE_KERNEL_POWER_TICK_DEFAULT);
        int rc = render(ge, c, s, REPEAT, pixels, stride);
        failed += rc != 0 || mismatches != 0;
    }
    record("SUITE cases=%u failed=%u\n", 2*CASES, failed);
    return failed ? -7 : 0;
}

/* The clocks a game runs at in Adrenaline: an application by itself gets 333
 * and 111 MHz, so its times are longer than a game's. */
static void set_clocks(void) {
#ifdef GAME_CLOCKS
    scePowerSetArmClockFrequency(444);
    scePowerSetBusClockFrequency(222);
    scePowerSetGpuClockFrequency(222);
    scePowerSetGpuXbarClockFrequency(166);
#endif
    record("CLOCKS cpu=%d gpu=%d bus=%d xbar=%d\n", scePowerGetArmClockFrequency(), scePowerGetGpuClockFrequency(),
        scePowerGetBusClockFrequency(), scePowerGetGpuXbarClockFrequency());
}

int main(void) {
    SceUID file = sceIoOpen("ux0:data/gegpu0001.log", SCE_O_WRONLY | SCE_O_CREAT | SCE_O_TRUNC, 0666);
    if (file >= 0) { sceIoWrite(file, "START\n", 6); sceIoClose(file); }
    Ge *ge = ge_create();
    set_clocks();
    int rc = ge ? gpu_init() : -1;
    record("INIT rc=%d\n", rc);
    if (rc) goto done;
    const uint32_t *pixels = NULL;
    uint32_t stride;
    unsigned mode=0, scale=2, view=0, last=0;
    SceIoStat trace;
    trace_frames = sceIoGetstat("ux0:data/gegpu0001.trace", &trace) == 0;
    int probes = external_probes(ge);
    /* gegpu0001.quick: run the external probes only, for a fast loop. */
    SceIoStat quick;
#ifdef SUITE_PROFILE
    ge_profile_clock(sceKernelGetProcessTimeLow);
#endif
    int suite = sceIoGetstat("ux0:data/gegpu0001.quick", &quick) == 0 ?
        (record("SUITE skipped\n"), 0) : run_all(ge, &pixels, &stride);
#if defined(SUITE_QUICK) && SUITE_QUICK & 2
    if (check_meshes(ge, vram_memory, record) && !suite) suite = -8;
#endif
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
        unsigned previous=mode;
        if (pressed & (SCE_CTRL_RIGHT|SCE_CTRL_DOWN)) mode = (mode+1)%CASES;
        if (pressed & (SCE_CTRL_LEFT|SCE_CTRL_UP)) mode = (mode+CASES-1)%CASES;
        if (pressed & SCE_CTRL_LTRIGGER) mode=mode>=16?mode-16:CASES-1;
        if (pressed & SCE_CTRL_RTRIGGER) mode=mode+16<CASES?mode+16:0;
        if (pressed & SCE_CTRL_SELECT) menu=!menu;
        if (pressed & SCE_CTRL_TRIANGLE) scale = 3-scale;
        if (pressed & SCE_CTRL_SQUARE) view = (view+1)%4;
        if (pressed & SCE_CTRL_CIRCLE) suite = run_all(ge, &pixels, &stride);
        if ((pressed&SCE_CTRL_CROSS) && (input.buttons&SCE_CTRL_LTRIGGER)) rc=save_views(mode,scale,pixels,stride);
        else if (mode!=previous || (pressed & (SCE_CTRL_TRIANGLE|SCE_CTRL_CROSS|SCE_CTRL_CIRCLE)))
            rc = render(ge, mode, scale, 1, &pixels, &stride);
        if (!rc && pressed) rc = show(mode, scale, view, pixels, stride);
        if (!pressed) sceDisplayWaitVblankStart();
    }
    if (!rc) rc = probes ? probes : suite;
done:
    record("STOP rc=%d\n", rc);
#ifdef SUITE_PROFILE
    uint32_t profile[GE_PROFILE];
    ge_profile_take(profile);
    record("PROFILE");
    for (int i = 0; i < GE_PROFILE; i++) record(" %u", (unsigned)profile[i]);
    record("\n");
    uint32_t kinds[GE_PROFILE_KINDS][5];
    ge_profile_kinds(kinds[0]);
    for (int i = 0; i < GE_PROFILE_KINDS && kinds[i][0]; i++) record("KIND %#x %u %u %u %u\n", (unsigned)(kinds[i][0] - 1),
        (unsigned)kinds[i][1], (unsigned)kinds[i][2], (unsigned)kinds[i][3], (unsigned)kinds[i][4]);
#endif
    ge_destroy(ge);
    int cleanup = gpu_shutdown();
    record("DONE rc=%d cleanup=%d\n", rc, cleanup);
    sceKernelExitProcess(rc || cleanup);
    return rc || cleanup;
}
