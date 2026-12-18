/* SPDX-License-Identifier: GPL-3.0-or-later */
#include "ge_gxm.h"
#include "shader_bytes.h"
#include <stdlib.h>
#include <string.h>

enum { INDEX_COUNT = 192, INDEX_BYTES = INDEX_COUNT * sizeof(uint16_t), LIMIT_BYTES = 16 };
static const struct { const char *name; float value[4]; } blend_state[] = {
    {"uDither0", {0}}, {"uDither1", {0}}, {"uDither2", {0}}, {"uDither3", {0}},
    {"uSource", {0}}, {"uDestination", {0}}, {"uBlend", {0}}, {"uMinMax", {0}},
    {"uPath", {0}}, {"uStep", {1,1,1,1}}, {"uWiden", {1,1,1,1}}, {"uWidenLow", {0}},
    {"uWrite", {1,1,1,0}}, {"uStencilTest", {-1,256,1,0}}, {"uStencilWrite", {0}},
};
struct GeGxm {
    SceGxmContext *ctx;
    SceGxmShaderPatcher *patch;
    SceGxmShaderPatcherId ids[11];
    SceGxmVertexProgram *vs[4];
    SceGxmFragmentProgram *fs[8];
    const SceGxmProgramParameter *pixel_params[25];
    const SceGxmProgramParameter *planes[5];
    unsigned scale;
    const SceGxmProgramParameter *wvp[4], *tint, *fog_scale[2], *tex_size[2], *fix[2], *alpha;
    const SceGxmProgramParameter *blend_params[2][sizeof(blend_state)/sizeof(blend_state[0])];
    uint8_t *arena;
    uint32_t bytes, used, registered;
    uint32_t texture_offset, texture_bytes;
    /* Which decoded texture the arena copy above holds. */
    const uint8_t *last_texture;
    uint32_t last_serial;
    /* How the host gives a scene on a buffer the GE draws into, and finds
     * the pixels of one it has already drawn. */
    GeSceneSource scene;
    void *scene_user;
    /* The buffer the open scene draws into, zero before the first draw. */
    GeSurface target;
    /* What the context already holds, so a draw sets only what it changes.
     * `held` is 0 before the first draw of a scene: a scene starts with
     * nothing known, and a reserved uniform buffer has to be filled, so the
     * pixel uniforms are only skipped while the draws keep asking for the
     * same ones. */
    struct {
        unsigned held, pixels, vertex_buffer;
        /* The texture the context has bound, which a draw asking for the
         * same arena texels, size and wrapping keeps. A buffer read back as
         * a texture is never kept: it is bound to live pixels. */
        const void *texels;
        unsigned texture_width, texture_height, texture_wrap;
        uint32_t scissor[4];
        unsigned depth_func, depth_write, vs, fragment;
        float pixel[25][4];
    } state;
};

int ge_gxm_scene_source(GeGxm *g, GeSceneSource scene, void *user) {
    if (!g) return -1;
    g->scene = scene; g->scene_user = user;
    return 0;
}

void ge_gxm_destroy(GeGxm *g) {
    if (!g) return;
    for (unsigned i = 0; i < 8; ++i)
        if (g->fs[i]) sceGxmShaderPatcherReleaseFragmentProgram(g->patch, g->fs[i]);
    for (unsigned i = 0; i < sizeof(g->vs)/sizeof(g->vs[0]); ++i)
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
        (const SceGxmProgram *)nativeres_textured_read_nodepth_f,(const SceGxmProgram *)planes_f,(const SceGxmProgram *)pixel_f,
        (const SceGxmProgram *)pixel_v};
    int rc;
    for (unsigned i = 0; i < 11; ++i) {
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
    /* The GE integer path runs behind its own vertex program, which hands the
     * fragment the PSP pixel position as a varying (pixel_v.cg). */
    for (unsigned i=0;i<4;i++) {
        const SceGxmProgramParameter *param=sceGxmProgramFindParameterByName(programs[10],names[i]);
        if (!param) { rc=-5; goto fail; }
        advanced[i].regIndex=sceGxmProgramParameterGetResourceIndex(param);
    }
    g->wvp[3]=sceGxmProgramFindParameterByName(programs[10],"wvp");
    if (!g->wvp[3]) { rc=-5; goto fail; }
    rc=sceGxmShaderPatcherCreateVertexProgram(patch,g->ids[10],advanced,4,&stream,1,&g->vs[3]);
    if (rc) goto fail;
    for (unsigned j=0;j<2;j++) for (unsigned i = 0; i < sizeof(blend_state)/sizeof(blend_state[0]); ++i)
        g->blend_params[j][i] = sceGxmProgramFindParameterByName(programs[j?7:4], blend_state[i].name);
    const char *plane_names[]={"base","dx","dy","origin","fogColor"};
    for (unsigned i=0;i<5;i++) {
        g->planes[i]=sceGxmProgramFindParameterByName(programs[8],plane_names[i]);
        if (!g->planes[i]) { rc=-5; goto fail; }
    }
    const char *pixel_names[]={"sizeInfo","texMode","env","fogColor","blendMode","fixA","fixB","writeMask",
        "d0","d1","d2","d3","state","test","stencil","alphaOp","colorRef","colorMask","failOp",
        "uvS0","uvS1","uvT0","uvT1","uvLod","frame"};
    for (unsigned i=0;i<25;i++) {
        g->pixel_params[i]=sceGxmProgramFindParameterByName(programs[9],pixel_names[i]);
        if (!g->pixel_params[i]) { rc=-5; goto fail; }
    }
    static const unsigned fragment_id[] = {1, 1, 3, 4, 6, 7, 8, 9};
    for (unsigned i = 0; i < 8; ++i) {
        SceGxmBlendInfo blend = {.colorMask = i ? SCE_GXM_COLOR_MASK_R | SCE_GXM_COLOR_MASK_G | SCE_GXM_COLOR_MASK_B : 0,
            .colorFunc = SCE_GXM_BLEND_FUNC_NONE, .alphaFunc = SCE_GXM_BLEND_FUNC_NONE};
        if (i == 3 || i == 5 || i == 7) blend.colorMask |= SCE_GXM_COLOR_MASK_A;
        rc = sceGxmShaderPatcherCreateFragmentProgram(patch, g->ids[fragment_id[i]], SCE_GXM_OUTPUT_REGISTER_FORMAT_UCHAR4,
            SCE_GXM_MULTISAMPLE_NONE, &blend,
            /* Pair each fragment program with the vertex program it runs
             * behind: the varyings are matched against that one. */
            programs[i>=6 ? 10 : i==4 || i==5 ? 5 : i == 2 ? 2 : 0], &g->fs[i]);
        if (rc) goto fail;
    }
    for (unsigned i = 0; i < INDEX_COUNT; ++i) ((uint16_t *)arena)[i] = i;
    /* The textured vertex program's clip limits never change, so they live in
     * a fixed slot: a per-draw copy would make the emulator re-read the whole
     * mapped arena behind that buffer on every draw. */
    {
        static const float limits[4]={0,0,480,272};
        memcpy((char *)arena+INDEX_BYTES,limits,sizeof(limits));
    }
    ge_gxm_recycle(g);
    *out = g;
    return 0;
fail:
    ge_gxm_destroy(g);
    return rc;
}

void ge_gxm_recycle(GeGxm *g) {
    g->used = INDEX_BYTES + LIMIT_BYTES;
    g->texture_bytes = 0;
    g->state.held = 0;
    g->state.pixels = 0;
    g->state.vertex_buffer = 0;
    /* The frame starts with no buffer of its own, so its first draw asks the
     * host for the scene on whichever buffer it draws into. */
    memset(&g->target, 0, sizeof g->target);
}

int ge_gxm_begin(GeGxm *g, unsigned s) {
    if (!g || (s != 1 && s != 2)) return -1;
    g->scale=s;
    g->last_texture = NULL;
    /* A scene starts with nothing known of the context. */
    g->state.held = 0;
    g->state.pixels = 0;
    g->state.vertex_buffer = 0;
    SceGxmContext *ctx = g->ctx;
    /* A power-of-two viewport: screen = scale x (coordinate/256 - 1) + scale
     * is exact in float for every 1/16 subpixel the GE produces, so a pixel
     * centre never lands on the wrong side of an edge through rounding. */
    sceGxmSetViewport(ctx, 256*s, 256*s, 256*s, -256.0f*s, 0, 1);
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
    static const float projection[] = {1.0f/256,0,0,0, 0,-1.0f/256,0,0, 0,0,1,0, -1,1,0,1};
    /* The stencil operation for a depth-rejected fragment, which never
     * reaches the fragment program: draw it first with the depth comparison
     * inverted, writing neither color nor depth, so exactly the fragments the
     * pass below rejects get that operation and the ones it keeps do not. */
    if (r->depth_fail) {
        static const uint8_t opposite[] = {1,0,3,2,7,6,5,4};
        GeRaster first = *r;
        first.depth_fail = 0;
        first.depth_func = opposite[r->depth_func & 7];
        first.depth_write = 0;
        first.color_write = 0;
        for (unsigned i = 0; i < 3; ++i) { first.write[i] = 1.0f; first.pixel[7][i] = 255.0f; }
        first.pixel[15][0] = (float)r->depth_fail;
        int rc = draw(p, vertices, count, &first);
        if (rc) return rc;
    }
    /* The scene follows the buffer the draw draws into: a list that moves
     * between buffers has the host end the open scene, keeping what it
     * holds, and give one on the buffer this draw wants. */
    if (memcmp(&g->target, &r->target, sizeof g->target)) {
        uint32_t pitch = 0;
        if (!g->scene || !g->scene(g->scene_user, &r->target, 1, &pitch)) return -25;
        g->target = r->target;
        int began = ge_gxm_begin(g, g->scale);
        if (began) return began;
        /* The scene that ended has been waited for, so everything it drew
         * from is free: the next scene starts with the whole arena. */
        g->used = INDEX_BYTES + LIMIT_BYTES;
        g->texture_bytes = 0;
    }
    uint32_t bytes = count * sizeof(*vertices);
    if (count > INDEX_COUNT) return -47;
    unsigned advanced=r->shader==1 || r->shader==3;
    /* Both programs that evaluate the GE's planes need the pixel's position,
     * which only pixel_v.cg hands them. */
    unsigned planes=r->shader==2 && r->color_write;
    unsigned textured = (r->texture || r->source.address) && (r->color_write || advanced);
    /* The arena holds a scene's vertices and textures until it is rendered.
     * When it fills, the scene ends and another begins on the same buffer,
     * which keeps what it holds, and the arena starts again: everything the
     * ended scene drew from has been rendered, so none of it is needed. */
    uint32_t wanted = bytes + 16;
    if (!r->source.address && (textured || advanced))
        wanted += (textured ? (r->texture_width < 8 ? 8 : r->texture_width)*r->texture_height : 8) * 4;
    if (wanted > g->bytes - g->used) {
        uint32_t pitch = 0;
        if (!g->scene || !g->scene(g->scene_user, &g->target, 1, &pitch)) return -48;
        int began = ge_gxm_begin(g, g->scale);
        if (began) return began;
        g->used = INDEX_BYTES + LIMIT_BYTES;
        g->texture_bytes = 0;
        g->last_texture = NULL;
        if (wanted > g->bytes - g->used) return -6;
    }
    void *start = g->arena + g->used;
    /* A draw that samples the buffer it draws into reads the pixels the
     * backend has drawn, which are the target's own resolution rather than
     * the PSP's: the texture is that much bigger, and so is every size the
     * fragment program measures its texels with. Texture coordinates reach
     * it already divided by the texture's size, so they do not change. */
    unsigned feedback = r->source.address ? g->scale : 0;
    if (advanced || planes) {
        typedef struct { float x,y,z,w,u,v; uint32_t color; float fog, q; } Shaded;
        _Static_assert(sizeof(Shaded)==sizeof(GeVertex),"vertex stride");
        for (unsigned i=0;i<count;i++) {
            const GeVertex *v=vertices+i;
            uint32_t color=r->shader!=3 && (r->texture_func&7)==3 ? 0xffffffffu : v->rgba;
            ((Shaded *)start)[i]=(Shaded){v->x,v->y,v->z,v->w,v->u,v->v,color,v->fog,v->q};
        }
    } else memcpy(start, vertices, bytes);
    g->used += bytes;
    unsigned vs = r->shader==3 || planes ? 3 : advanced ? 2 : textured;
    unsigned fragment = advanced ? 4+r->frame_read : r->frame_read ? 3 : !r->color_write ? 0 : textured ? 2 : 1;
    if (planes) fragment=6;
    if (r->shader==3) fragment=7;
    void *f = NULL;
    /* The GE's scissor, which it applies to every primitive: inclusive, in
     * PSP pixels, so each end scales with the target. */
    unsigned held = g->state.held;
    unsigned depth_func = r->depth_test ? depth[r->depth_func] : SCE_GXM_DEPTH_FUNC_ALWAYS;
    unsigned depth_write = r->depth_write ? SCE_GXM_DEPTH_WRITE_ENABLED : SCE_GXM_DEPTH_WRITE_DISABLED;
    if (!held || memcmp(g->state.scissor, r->scissor, sizeof g->state.scissor)) {
        sceGxmSetRegionClip(ctx, SCE_GXM_REGION_CLIP_OUTSIDE, r->scissor[0]*g->scale, r->scissor[1]*g->scale,
            (r->scissor[2]+1)*g->scale - 1, (r->scissor[3]+1)*g->scale - 1);
        memcpy(g->state.scissor, r->scissor, sizeof g->state.scissor);
    }
    if (!held || g->state.depth_func != depth_func) {
        sceGxmSetFrontDepthFunc(ctx, depth_func);
        g->state.depth_func = depth_func;
    }
    if (!held || g->state.depth_write != depth_write) {
        sceGxmSetFrontDepthWriteEnable(ctx, depth_write);
        g->state.depth_write = depth_write;
    }
    if (!held || g->state.vs != vs) {
        sceGxmSetVertexProgram(ctx, g->vs[vs]);
        g->state.vs = vs;
    }
    if (!held || g->state.fragment != fragment) {
        sceGxmSetFragmentProgram(ctx, g->fs[fragment]);
        g->state.fragment = fragment;
    }
    g->state.held = 1;
    if (fragment==6) {
        float origin[]={r->planes[3][0],r->planes[3][1],16.0f/g->scale,r->planes[3][3]};
        float fog[]={r->fog_color&255,(r->fog_color>>8)&255,(r->fog_color>>16)&255,0};
        int rc=sceGxmReserveFragmentDefaultUniformBuffer(ctx,&f);
        g->state.pixels=0;
        if (!rc && !g->state.vertex_buffer) {
            rc=sceGxmSetVertexUniformBuffer(ctx,1,g->arena+INDEX_BYTES);
            if (!rc) g->state.vertex_buffer=1;
        }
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
        g->state.pixels=0;
        for (unsigned i = 0; i < sizeof(blend_state)/sizeof(blend_state[0]); ++i) if (g->blend_params[advanced][i]) {
            const float *value = i>=4 && i<=8 ? dynamic[i-4] : i==12 ? r->write :
                i>=13 ? r->stencil[i-13] : blend_state[i].value;
            rc = sceGxmSetUniformDataF(f, g->blend_params[advanced][i], 0, 4, value);
            if (rc) return rc;
        }
    }
    if (textured || advanced) {
        unsigned width=textured?r->texture_width:8, height=textured?r->texture_height:1;
        /* Mip levels arrive stacked in one texture (ge.rs decode_levels),
         * so the height already covers them all. */
        /* A linear texture's rows are whole multiples of eight texels; the
         * GE's narrowest are one, two and four, so those are padded. A
         * stride would say their width as well, but the console refuses to
         * repeat a texture that has one. */
        unsigned narrow = textured && !feedback && width < 8;
        uint32_t size = (narrow ? 8 : width) * height * 4;
        /* Deduplicate the immutable GXM upload, not the guest memory read.
         * Guest writes and CLUT reloads remain visible on the next draw. */
        uint32_t offset = g->texture_offset;
        /* The front end decodes a texture once per primitive run and counts
         * its decodes: the same address and count mean the arena already
         * holds exactly these texels, so a run compares them once instead of
         * once per primitive. */
        unsigned known = !r->source.address && textured && r->texture == g->last_texture
            && r->texture_serial == g->last_serial && size == g->texture_bytes;
        if (!feedback && !known && (!textured || narrow || size != g->texture_bytes || memcmp(g->arena + offset,r->texture,size)!=0)) {
            offset = (g->used + 15u) & ~15u;
            if (offset > g->bytes || size > g->bytes - offset) return -6;
            if (textured) {
                if (narrow) for (unsigned y = 0; y < height; ++y)
                    memcpy(g->arena + offset + y*32, (const uint32_t *)r->texture + y*width, width*4);
                else memcpy(g->arena + offset,r->texture,size);
                g->texture_offset = offset;
                g->texture_bytes = size;
            } else memset(g->arena + offset,255,size);
            g->used = offset + size;
        }
        if (textured && !feedback) { g->last_texture = r->texture; g->last_serial = r->texture_serial; }
        void *texels = g->arena + offset;
        unsigned bound = !feedback && held && g->state.texels == texels
            && g->state.texture_width == width && g->state.texture_height == height
            && g->state.texture_wrap == r->texture_wrap;
        SceGxmTexture t;
        int rc = 0;
        if (!bound) {
        if (feedback) {
            /* The pixels drawn are in a buffer the host holds: the one this
             * draw draws into, which it makes readable by ending the scene
             * and beginning another on it, or one the list drew earlier,
             * which it only locates. Either way they are read where they
             * lie, at the row of the buffer the texture starts at. */
            uint32_t pitch = 0;
            unsigned same = r->source.address == g->target.address;
            const uint32_t *drawn = g->scene ? g->scene(g->scene_user, &r->source, same, &pitch) : NULL;
            if (!drawn || !pitch) return -25;
            if (same) {
                int began = ge_gxm_begin(g, g->scale);
                if (began) return began;
            }
            rc = sceGxmTextureInitLinearStrided(&t,
                (uint32_t *)drawn + (uint64_t)r->source_row*feedback*pitch + r->source_column*feedback,
                SCE_GXM_TEXTURE_FORMAT_U8U8U8U8_ABGR, width*feedback, height*feedback, pitch*4);
        } else rc = sceGxmTextureInitLinear(&t, texels, SCE_GXM_TEXTURE_FORMAT_U8U8U8U8_ABGR,
            width, height, 1);
        /* The fragment program fetches its own texels, mip levels included. */
        /* A strided texture takes its minifying filter from the magnifying
         * one: the bits that would hold it are part of its stride. */
        if (!rc && !feedback) rc = sceGxmTextureSetMinFilter(&t, SCE_GXM_TEXTURE_FILTER_POINT);
        if (!rc) rc = sceGxmTextureSetMagFilter(&t, SCE_GXM_TEXTURE_FILTER_POINT);
        if (!rc) rc = sceGxmTextureSetUAddrMode(&t, r->texture_wrap & 1 ? SCE_GXM_TEXTURE_ADDR_CLAMP : SCE_GXM_TEXTURE_ADDR_REPEAT);
        if (!rc) rc = sceGxmTextureSetVAddrMode(&t, r->texture_wrap & 0x100 ? SCE_GXM_TEXTURE_ADDR_CLAMP : SCE_GXM_TEXTURE_ADDR_REPEAT);
        if (!rc) rc = sceGxmSetFragmentTexture(ctx, 0, &t);
        if (!rc) {
            g->state.texels = feedback ? NULL : texels;
            g->state.texture_width = width;
            g->state.texture_height = height;
            g->state.texture_wrap = r->texture_wrap;
            }
        }
        static const float white[] = {1,1,1,1};
        /* The GE integer path's uniforms are the only ones its draws write,
         * and they are compared below: nothing is reserved for them here. */
        if (!rc && !f && fragment != 7) {
            rc = sceGxmReserveFragmentDefaultUniformBuffer(ctx, &f);
            g->state.pixels = 0;
        }
        if (advanced) {
            float fog[]={r->fog_color&255,(r->fog_color>>8)&255,(r->fog_color>>16)&255,r->texture_func&65536?2:1};
            float bilinear=(r->filter&1);
            float scaled=feedback?(float)feedback:1.0f;
            float size_info[]={width*scaled,height*scaled,bilinear?8.0f:0.0f,bilinear};
            if (!rc && !g->state.vertex_buffer) {
                rc=sceGxmSetVertexUniformBuffer(ctx,1,g->arena+INDEX_BYTES);
                if (!rc) g->state.vertex_buffer=1;
            }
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
    if (!rc) rc = sceGxmSetUniformDataF(uniform, g->wvp[vs], 0, 16, projection);
    if (rc) return rc;
    if (fragment==7) {
        float pixel[25][4];
        memcpy(pixel,r->pixel,sizeof(pixel));
        pixel[12][1]=1.0f/g->scale;
        unsigned factor=feedback?feedback:1;
        pixel[0][0]=(textured?r->texture_width:8)*factor;
        pixel[0][1]=(textured?r->texture_height:1)*factor;
        /* A draw that wants exactly the uniforms the last one wanted keeps
         * them: reserving a buffer means filling all of it again. */
        if (!g->state.pixels || memcmp(g->state.pixel,pixel,sizeof(pixel))) {
            int rc=f?0:sceGxmReserveFragmentDefaultUniformBuffer(ctx,&f);
            for (unsigned i=0;i<25 && !rc;i++)
                rc=sceGxmSetUniformDataF(f,g->pixel_params[i],0,4,pixel[i]);
            if (rc) return rc;
            memcpy(g->state.pixel,pixel,sizeof(pixel));
            g->state.pixels=1;
        }
    }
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
