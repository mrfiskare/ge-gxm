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
    SceGxmShaderPatcherId ids[10];
    SceGxmVertexProgram *vs[3];
    SceGxmFragmentProgram *fs[8];
    const SceGxmProgramParameter *pixel_params[18];
    const SceGxmProgramParameter *planes[5];
    unsigned scale;
    const SceGxmProgramParameter *wvp[3], *tint, *fog_scale[2], *tex_size[2], *fix[2], *alpha;
    const SceGxmProgramParameter *blend_params[2][sizeof(blend_state)/sizeof(blend_state[0])];
    uint8_t *arena;
    uint32_t bytes, used, registered;
    uint32_t texture_offset, texture_bytes;
};

void ge_gxm_destroy(GeGxm *g) {
    if (!g) return;
    for (unsigned i = 0; i < 8; ++i)
        if (g->fs[i]) sceGxmShaderPatcherReleaseFragmentProgram(g->patch, g->fs[i]);
    for (unsigned i = 0; i < 3; ++i)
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
        (const SceGxmProgram *)nativeres_texture_tint_f, (const SceGxmProgram *)nativeres_color_read_f,
        (const SceGxmProgram *)nativeres_textured_v, (const SceGxmProgram *)nativeres_textured_fix_ge_f,
        (const SceGxmProgram *)nativeres_textured_read_nodepth_f,(const SceGxmProgram *)planes_f,(const SceGxmProgram *)pixel_f};
    int rc;
    for (unsigned i = 0; i < 10; ++i) {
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
    g->wvp[2] = sceGxmProgramFindParameterByName(programs[5], "wvp");
    g->alpha = sceGxmProgramFindParameterByName(programs[7], "uAlphaTest");
    if (!g->tint || !g->wvp[2] || !g->alpha) { rc=-5; goto fail; }
    for (unsigned i=0;i<2;i++) {
        g->fog_scale[i] = sceGxmProgramFindParameterByName(programs[6+i], "uFogAndScale");
        g->tex_size[i] = sceGxmProgramFindParameterByName(programs[6+i], "uTexSize");
        g->fix[i] = sceGxmProgramFindParameterByName(programs[6+i], "uBlendFix");
        if (!g->fog_scale[i] || !g->tex_size[i] || !g->fix[i]) { rc = -5; goto fail; }
    }
    const char *names[] = {"aPosition", "aTexcoord", "aColor", "aFog"};
    SceGxmVertexAttribute advanced[] = {
        {.offset=0,.format=SCE_GXM_ATTRIBUTE_FORMAT_F32,.componentCount=4},
        {.offset=16,.format=SCE_GXM_ATTRIBUTE_FORMAT_F32,.componentCount=2},
        {.offset=24,.format=SCE_GXM_ATTRIBUTE_FORMAT_U8N,.componentCount=4},
        {.offset=28,.format=SCE_GXM_ATTRIBUTE_FORMAT_F32,.componentCount=1},
    };
    for (unsigned i=0;i<4;i++) {
        const SceGxmProgramParameter *param=sceGxmProgramFindParameterByName(programs[5],names[i]);
        if (!param) { rc=-5; goto fail; }
        advanced[i].regIndex=sceGxmProgramParameterGetResourceIndex(param);
    }
    rc=sceGxmShaderPatcherCreateVertexProgram(patch,g->ids[5],advanced,4,&stream,1,&g->vs[2]);
    if (rc) goto fail;
    for (unsigned j=0;j<2;j++) for (unsigned i = 0; i < sizeof(blend_state)/sizeof(blend_state[0]); ++i)
        g->blend_params[j][i] = sceGxmProgramFindParameterByName(programs[j?7:4], blend_state[i].name);
    const char *plane_names[]={"base","dx","dy","origin","fogColor"};
    for (unsigned i=0;i<5;i++) {
        g->planes[i]=sceGxmProgramFindParameterByName(programs[8],plane_names[i]);
        if (!g->planes[i]) { rc=-5; goto fail; }
    }
    const char *pixel_names[]={"sizeInfo","texMode","env","fogColor","blendMode","fixA","fixB","writeMask",
        "d0","d1","d2","d3","state","test","stencil","alphaOp","colorRef","colorMask"};
    for (unsigned i=0;i<18;i++) {
        g->pixel_params[i]=sceGxmProgramFindParameterByName(programs[9],pixel_names[i]);
        if (!g->pixel_params[i]) { rc=-5; goto fail; }
    }
    static const unsigned fragment_id[] = {1, 1, 3, 4, 6, 7, 8, 9};
    for (unsigned i = 0; i < 8; ++i) {
        SceGxmBlendInfo blend = {.colorMask = i ? SCE_GXM_COLOR_MASK_R | SCE_GXM_COLOR_MASK_G | SCE_GXM_COLOR_MASK_B : 0,
            .colorFunc = SCE_GXM_BLEND_FUNC_NONE, .alphaFunc = SCE_GXM_BLEND_FUNC_NONE};
        if (i == 3 || i == 5 || i == 7) blend.colorMask |= SCE_GXM_COLOR_MASK_A;
        rc = sceGxmShaderPatcherCreateFragmentProgram(patch, g->ids[fragment_id[i]], SCE_GXM_OUTPUT_REGISTER_FORMAT_UCHAR4,
            SCE_GXM_MULTISAMPLE_NONE, &blend, programs[i==4 || i==5 ? 5 : i == 2 ? 2 : 0], &g->fs[i]);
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

void ge_gxm_recycle(GeGxm *g) {
    g->used = INDEX_BYTES;
    g->texture_bytes = 0;
}

int ge_gxm_begin(GeGxm *g, unsigned s) {
    if (!g || (s != 1 && s != 2)) return -1;
    g->scale=s;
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
    unsigned advanced=r->shader==1 || r->shader==3;
    if (advanced) {
        typedef struct { float x,y,z,w,u,v; uint32_t color; float fog; } Shaded;
        _Static_assert(sizeof(Shaded)==sizeof(GeVertex),"vertex stride");
        for (unsigned i=0;i<count;i++) {
            const GeVertex *v=vertices+i;
            uint32_t color=r->shader!=3 && (r->texture_func&7)==3 ? 0xffffffffu : v->rgba;
            ((Shaded *)start)[i]=(Shaded){v->x,v->y,v->z,v->w,v->u,v->v,color,v->fog};
        }
    } else memcpy(start, vertices, bytes);
    g->used += bytes;
    sceGxmSetFrontDepthFunc(ctx, r->depth_test ? depth[r->depth_func] : SCE_GXM_DEPTH_FUNC_ALWAYS);
    sceGxmSetFrontDepthWriteEnable(ctx, r->depth_write ? SCE_GXM_DEPTH_WRITE_ENABLED : SCE_GXM_DEPTH_WRITE_DISABLED);
    unsigned textured = r->texture && (r->color_write || advanced);
    unsigned vs=advanced?2:textured;
    sceGxmSetVertexProgram(ctx, g->vs[vs]);
    unsigned fragment = advanced ? 4+r->frame_read : r->frame_read ? 3 : !r->color_write ? 0 : textured ? 2 : 1;
    if (r->shader==2 && r->color_write) fragment=6;
    if (r->shader==3) fragment=7;
    sceGxmSetFragmentProgram(ctx, g->fs[fragment]);
    void *f=NULL;
    if (fragment==7) {
        float state[4], size[4];
        memcpy(state,r->pixel[12],sizeof(state));
        state[1]=1.0f/g->scale;
        memcpy(size,r->pixel[0],sizeof(size));
        size[0]=textured?r->texture_width:8;
        size[1]=textured?r->texture_height:1;
        int rc=sceGxmReserveFragmentDefaultUniformBuffer(ctx,&f);
        for (unsigned i=0;i<18 && !rc;i++)
            rc=sceGxmSetUniformDataF(f,g->pixel_params[i],0,4,i==12?state:i==0?size:r->pixel[i]);
        if (rc) return rc;
    }
    if (fragment==6) {
        float origin[]={r->planes[3][0],r->planes[3][1],16.0f/g->scale,r->planes[3][3]};
        float fog[]={r->fog_color&255,(r->fog_color>>8)&255,(r->fog_color>>16)&255,0};
        int rc=sceGxmReserveFragmentDefaultUniformBuffer(ctx,&f);
        for (unsigned i=0;i<5 && !rc;i++)
            rc=sceGxmSetUniformDataF(f,g->planes[i],0,4,i==4?fog:i==3?origin:r->planes[i]);
        if (rc) return rc;
    }
    if (fragment==3 || fragment==5) {
        unsigned eq = r->equation >> 8, src = r->equation & 15, dst = (r->equation >> 4) & 15;
        float coeff[2][4] = {{0}};
        /* uSource/uDestination order: source RGB, source A, destination RGB, destination A. */
        coeff[0][src < 2 ? 2 : src < 4 ? 1 : 3] = src & 1 ? -1 : 1;
        coeff[1][dst < 2 ? 0 : dst < 4 ? 1 : 3] = dst & 1 ? -1 : 1;
        float factors[4] = {src&1, dst&1, eq==2 ? -1 : 1, eq==1 ? -1 : 1};
        if (src==10) { memset(coeff[0],0,sizeof(coeff[0])); factors[0]=r->fixed_a!=0; }
        if (dst==10) { memset(coeff[1],0,sizeof(coeff[1])); factors[1]=r->fixed_b!=0; }
        float minmax[4] = {eq>=3,eq==4,0,0};
        float path[4] = {!r->blend ? 2 : r->equation==0x32 ? 0 : 3,0,0,0};
        const float *dynamic[] = {coeff[0],coeff[1],factors,minmax,path};
        int rc = sceGxmReserveFragmentDefaultUniformBuffer(ctx, &f);
        if (rc) return rc;
        for (unsigned i = 0; i < sizeof(blend_state)/sizeof(blend_state[0]); ++i) if (g->blend_params[advanced][i]) {
            const float *value = i>=4 && i<=8 ? dynamic[i-4] : i==12 ? r->write :
                i>=13 ? r->stencil[i-13] : blend_state[i].value;
            rc = sceGxmSetUniformDataF(f, g->blend_params[advanced][i], 0, 4, value);
            if (rc) return rc;
        }
    }
    if (textured || advanced) {
        unsigned width=textured?r->texture_width:8, height=textured?r->texture_height:1;
        uint32_t size = width * height * 4;
        /* Deduplicate the immutable GXM upload, not the guest memory read.
         * Guest writes and CLUT reloads remain visible on the next draw. */
        uint32_t offset = g->texture_offset;
        if (!textured || size != g->texture_bytes || memcmp(g->arena + offset,r->texture,size)!=0) {
            offset = (g->used + 15u) & ~15u;
            if (offset > g->bytes || size > g->bytes - offset) return -6;
            if (textured) {
                memcpy(g->arena + offset,r->texture,size);
                g->texture_offset = offset;
                g->texture_bytes = size;
            } else memset(g->arena + offset,255,size);
            g->used = offset + size;
        }
        void *texels = g->arena + offset;
        SceGxmTexture t;
        int rc = sceGxmTextureInitLinear(&t, texels, SCE_GXM_TEXTURE_FORMAT_U8U8U8U8_ABGR,
            width, height, 1);
        if (!rc) rc = sceGxmTextureSetMinFilter(&t, SCE_GXM_TEXTURE_FILTER_POINT);
        if (!rc) rc = sceGxmTextureSetMagFilter(&t, SCE_GXM_TEXTURE_FILTER_POINT);
        if (!rc) rc = sceGxmTextureSetUAddrMode(&t, r->texture_wrap & 1 ? SCE_GXM_TEXTURE_ADDR_CLAMP : SCE_GXM_TEXTURE_ADDR_REPEAT);
        if (!rc) rc = sceGxmTextureSetVAddrMode(&t, r->texture_wrap & 0x100 ? SCE_GXM_TEXTURE_ADDR_CLAMP : SCE_GXM_TEXTURE_ADDR_REPEAT);
        if (!rc) rc = sceGxmSetFragmentTexture(ctx, 0, &t);
        static const float white[] = {1,1,1,1};
        if (!rc && !f) rc = sceGxmReserveFragmentDefaultUniformBuffer(ctx, &f);
        if (advanced) {
            float fog[]={r->fog_color&255,(r->fog_color>>8)&255,(r->fog_color>>16)&255,r->texture_func&65536?2:1};
            float size_info[]={width,height,(r->filter&1)?8:0,r->filter&1};
            static const float limits[4]={0,0,480,272};
            if (g->bytes-g->used<16) return -6;
            memcpy(g->arena+g->used,limits,16);
            if (!rc) rc=sceGxmSetVertexUniformBuffer(ctx,1,g->arena+g->used);
            g->used+=16;
            unsigned j=r->frame_read;
            if (fragment!=7) {
                if (!rc) rc=sceGxmSetUniformDataF(f,g->fog_scale[j],0,4,fog);
                static const float fix[]={1,0,0,0};
                if (!rc) rc=sceGxmSetUniformDataF(f,g->fix[j],0,4,fix);
                if (!rc) rc=sceGxmSetUniformDataF(f,g->tex_size[j],0,4,size_info);
                if (!rc && j) rc=sceGxmSetUniformDataF(f,g->alpha,0,4,r->alpha);
            }
        } else if (!rc) rc = sceGxmSetUniformDataF(f, g->tint, 0, 4, white);
        if (rc) return rc;
    }
    void *uniform;
    int rc = sceGxmReserveVertexDefaultUniformBuffer(ctx, &uniform);
    if (rc) return rc;
    rc = sceGxmSetUniformDataF(uniform, g->wvp[vs], 0, 16, projection);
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
