/* SPDX-License-Identifier: GPL-3.0-or-later */
#include "ge_gxm.h"
#include "shader_bytes.h"
#include <stdlib.h>
#include <string.h>

enum { INDEX_COUNT = 192, INDEX_BYTES = INDEX_COUNT * sizeof(uint16_t) };
static const struct { const char *name; float value[4]; } blend_state[] = {
    {"uDither0", {0}}, {"uDither1", {0}}, {"uDither2", {0}}, {"uDither3", {0}},
    {"uSource", {0}}, {"uDestination", {0}}, {"uBlend", {0}}, {"uMinMax", {0}},
    {"uPath", {0}}, {"uStep", {1,1,1,1}}, {"uWiden", {1,1,1,1}}, {"uWidenLow", {0}},
    {"uWrite", {1,1,1,0}}, {"uStencilTest", {-1,256,1,0}}, {"uStencilWrite", {0}},
};
struct GeGxm {
    SceGxmContext *ctx;
    SceGxmShaderPatcher *patch;
    SceGxmShaderPatcherId ids[5];
    SceGxmVertexProgram *vs[2];
    SceGxmFragmentProgram *fs[4];
    const SceGxmProgramParameter *wvp[2], *tint;
    const SceGxmProgramParameter *blend_params[sizeof(blend_state)/sizeof(blend_state[0])];
    uint8_t *arena;
    uint32_t bytes, used, registered;
};

void ge_gxm_destroy(GeGxm *g) {
    if (!g) return;
    for (unsigned i = 0; i < 4; ++i)
        if (g->fs[i]) sceGxmShaderPatcherReleaseFragmentProgram(g->patch, g->fs[i]);
    for (unsigned i = 0; i < 2; ++i)
        if (g->vs[i]) sceGxmShaderPatcherReleaseVertexProgram(g->patch, g->vs[i]);
    while (g->registered) sceGxmShaderPatcherUnregisterProgram(g->patch, g->ids[--g->registered]);
    free(g);
}

int ge_gxm_create(GeGxm **out, SceGxmContext *context, SceGxmShaderPatcher *patch, void *arena, uint32_t bytes) {
    if (!out || !context || !patch || !arena || (uintptr_t)arena % 16 || bytes < 4096) return -1;
    *out = NULL;
    GeGxm *g = calloc(1, sizeof(*g));
    if (!g) return -1;
    g->ctx = context; g->patch = patch; g->arena = arena; g->bytes = bytes;
    const SceGxmProgram *vp = (const SceGxmProgram *)nativeres_color_v;
    const SceGxmProgram *fp = (const SceGxmProgram *)nativeres_color_f;
    const SceGxmProgram *programs[] = {vp, fp, (const SceGxmProgram *)nativeres_texture_v,
        (const SceGxmProgram *)nativeres_texture_tint_f, (const SceGxmProgram *)nativeres_color_read_f};
    int rc;
    for (unsigned i = 0; i < 5; ++i) {
        if ((rc = sceGxmProgramCheck(programs[i])) ||
            (rc = sceGxmShaderPatcherRegisterProgram(patch, programs[i], &g->ids[i]))) goto fail;
        ++g->registered;
    }
    SceGxmVertexStream stream = {.stride = sizeof(GeVertex), .indexSource = SCE_GXM_INDEX_SOURCE_INDEX_16BIT};
    for (unsigned i = 0; i < 2; ++i) {
        const SceGxmProgram *v = programs[2*i];
        const SceGxmProgramParameter *pos = sceGxmProgramFindParameterByName(v, "aPosition");
        const SceGxmProgramParameter *param = sceGxmProgramFindParameterByName(v, i ? "aTexcoord" : "aColor");
        g->wvp[i] = sceGxmProgramFindParameterByName(v, "wvp");
        if (!pos || !param || !g->wvp[i]) { rc = -5; goto fail; }
        SceGxmVertexAttribute attrs[] = {
            {.offset = 0, .format = SCE_GXM_ATTRIBUTE_FORMAT_F32, .componentCount = 3,
             .regIndex = sceGxmProgramParameterGetResourceIndex(pos)},
            {.offset = i ? 16 : 12, .format = i ? SCE_GXM_ATTRIBUTE_FORMAT_F32 : SCE_GXM_ATTRIBUTE_FORMAT_U8N,
             .componentCount = i ? 2 : 4, .regIndex = sceGxmProgramParameterGetResourceIndex(param)},
        };
        rc = sceGxmShaderPatcherCreateVertexProgram(patch, g->ids[2*i], attrs, 2, &stream, 1, &g->vs[i]);
        if (rc) goto fail;
    }
    g->tint = sceGxmProgramFindParameterByName(programs[3], "uTintColor");
    if (!g->tint) { rc = -5; goto fail; }
    for (unsigned i = 0; i < sizeof(blend_state)/sizeof(blend_state[0]); ++i)
        g->blend_params[i] = sceGxmProgramFindParameterByName(programs[4], blend_state[i].name);
    static const unsigned fragment_id[] = {1, 1, 3, 4};
    for (unsigned i = 0; i < 4; ++i) {
        SceGxmBlendInfo blend = {.colorMask = i ? SCE_GXM_COLOR_MASK_R | SCE_GXM_COLOR_MASK_G | SCE_GXM_COLOR_MASK_B : 0,
            .colorFunc = SCE_GXM_BLEND_FUNC_NONE, .alphaFunc = SCE_GXM_BLEND_FUNC_NONE};
        rc = sceGxmShaderPatcherCreateFragmentProgram(patch, g->ids[fragment_id[i]], SCE_GXM_OUTPUT_REGISTER_FORMAT_UCHAR4,
            SCE_GXM_MULTISAMPLE_NONE, &blend, programs[i == 2 ? 2 : 0], &g->fs[i]);
        if (rc) goto fail;
    }
    for (unsigned i = 0; i < INDEX_COUNT; ++i) ((uint16_t *)arena)[i] = i;
    ge_gxm_recycle(g);
    *out = g;
    return 0;
fail:
    ge_gxm_destroy(g);
    return rc;
}

void ge_gxm_recycle(GeGxm *g) { g->used = INDEX_BYTES; }

int ge_gxm_begin(GeGxm *g, unsigned s) {
    if (!g || (s != 1 && s != 2)) return -1;
    SceGxmContext *ctx = g->ctx;
    sceGxmSetViewport(ctx, 240*s, 240*s, 136*s, -136.0f*s, 0, 1);
    sceGxmSetCullMode(ctx, SCE_GXM_CULL_NONE);
    sceGxmSetRegionClip(ctx, SCE_GXM_REGION_CLIP_NONE, 0, 0, 480*s-1, 272*s-1);
    sceGxmSetTwoSidedEnable(ctx, SCE_GXM_TWO_SIDED_DISABLED);
    sceGxmSetFrontStencilFunc(ctx, SCE_GXM_STENCIL_FUNC_ALWAYS,
        SCE_GXM_STENCIL_OP_KEEP, SCE_GXM_STENCIL_OP_KEEP, SCE_GXM_STENCIL_OP_KEEP, 255, 0);
    return 0;
}

typedef struct { GeGxm *g; GeRead read; GeWrite write; void *user; } Submission;
static const uint8_t *read_guest(void *p, uint32_t addr, uint32_t bytes) {
    Submission *s = p;
    return s->read(s->user, addr, bytes);
}
static uint8_t *write_guest(void *p, uint32_t addr, uint32_t bytes) {
    Submission *s = p;
    return s->write(s->user, addr, bytes);
}
static int draw(void *p, const GeVertex *vertices, uint32_t count, const GeRaster *r) {
    Submission *s = p;
    GeGxm *g = s->g;
    SceGxmContext *ctx = g->ctx;
    static const SceGxmDepthFunc depth[] = {
        SCE_GXM_DEPTH_FUNC_NEVER, SCE_GXM_DEPTH_FUNC_ALWAYS, SCE_GXM_DEPTH_FUNC_EQUAL,
        SCE_GXM_DEPTH_FUNC_NOT_EQUAL, SCE_GXM_DEPTH_FUNC_LESS, SCE_GXM_DEPTH_FUNC_LESS_EQUAL,
        SCE_GXM_DEPTH_FUNC_GREATER, SCE_GXM_DEPTH_FUNC_GREATER_EQUAL,
    };
    static const float projection[] = {1.0f/240,0,0,0, 0,-1.0f/136,0,0, 0,0,1,0, -1,1,0,1};
    uint32_t bytes = count * sizeof(*vertices);
    if (count > INDEX_COUNT || bytes > g->bytes - g->used) return -6;
    void *start = g->arena + g->used;
    memcpy(start, vertices, bytes);
    g->used += bytes;
    sceGxmSetFrontDepthFunc(ctx, r->depth_test ? depth[r->depth_func] : SCE_GXM_DEPTH_FUNC_ALWAYS);
    sceGxmSetFrontDepthWriteEnable(ctx, r->depth_write ? SCE_GXM_DEPTH_WRITE_ENABLED : SCE_GXM_DEPTH_WRITE_DISABLED);
    unsigned textured = r->texture && r->color_write;
    sceGxmSetVertexProgram(ctx, g->vs[textured]);
    unsigned fragment = !r->color_write ? 0 : textured ? 2 : r->blend ? 3 : 1;
    sceGxmSetFragmentProgram(ctx, g->fs[fragment]);
    if (fragment == 3) {
        void *f;
        int rc = sceGxmReserveFragmentDefaultUniformBuffer(ctx, &f);
        if (rc) return rc;
        for (unsigned i = 0; i < sizeof(blend_state)/sizeof(blend_state[0]); ++i) if (g->blend_params[i]) {
            rc = sceGxmSetUniformDataF(f, g->blend_params[i], 0, 4, blend_state[i].value);
            if (rc) return rc;
        }
    }
    if (textured) {
        uint32_t offset = (g->used + 15u) & ~15u;
        uint32_t size = r->texture_width * r->texture_height * 4;
        if (offset > g->bytes || size > g->bytes - offset) return -6;
        void *texels = g->arena + offset;
        memcpy(texels, r->texture, size);
        g->used = offset + size;
        SceGxmTexture t;
        int rc = sceGxmTextureInitLinear(&t, texels, SCE_GXM_TEXTURE_FORMAT_U8U8U8U8_ABGR,
            r->texture_width, r->texture_height, 1);
        if (!rc) rc = sceGxmTextureSetMinFilter(&t, SCE_GXM_TEXTURE_FILTER_POINT);
        if (!rc) rc = sceGxmTextureSetMagFilter(&t, SCE_GXM_TEXTURE_FILTER_POINT);
        if (!rc) rc = sceGxmTextureSetUAddrMode(&t, r->texture_wrap & 1 ? SCE_GXM_TEXTURE_ADDR_CLAMP : SCE_GXM_TEXTURE_ADDR_REPEAT);
        if (!rc) rc = sceGxmTextureSetVAddrMode(&t, r->texture_wrap & 0x100 ? SCE_GXM_TEXTURE_ADDR_CLAMP : SCE_GXM_TEXTURE_ADDR_REPEAT);
        if (!rc) rc = sceGxmSetFragmentTexture(ctx, 0, &t);
        void *f;
        static const float white[] = {1,1,1,1};
        if (!rc) rc = sceGxmReserveFragmentDefaultUniformBuffer(ctx, &f);
        if (!rc) rc = sceGxmSetUniformDataF(f, g->tint, 0, 4, white);
        if (rc) return rc;
    }
    void *uniform;
    int rc = sceGxmReserveVertexDefaultUniformBuffer(ctx, &uniform);
    if (rc) return rc;
    rc = sceGxmSetUniformDataF(uniform, g->wvp[textured], 0, 16, projection);
    if (rc) return rc;
    rc = sceGxmSetVertexStream(ctx, 0, start);
    if (rc) return rc;
    return sceGxmDraw(ctx, SCE_GXM_PRIMITIVE_TRIANGLES, SCE_GXM_INDEX_FORMAT_U16, g->arena, count);
}

int ge_gxm_run(GeGxm *g, Ge *ge, uint32_t stall, uint32_t budget, GeRead read, void *user) {
    return ge_gxm_run_memory(g, ge, stall, budget, read, NULL, user);
}
int ge_gxm_run_memory(GeGxm *g, Ge *ge, uint32_t stall, uint32_t budget, GeRead read, GeWrite write, void *user) {
    if (!g || !read) return -1;
    Submission s = {g, read, write, user};
    return ge_run_memory(ge, stall, budget, read_guest, write ? write_guest : NULL, draw, &s);
}
