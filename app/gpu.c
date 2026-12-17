/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Lifecycle pattern based on VitaHomebrewLab's standalone GXM probe. */
#include "gpu.h"
#include <psp2/display.h>
#include <psp2/kernel/sysmem.h>
#include <psp2/io/fcntl.h>
#include <stdlib.h>
#include <string.h>

static SceGxmContext *ctx;
static SceGxmShaderPatcher *patch;
static GeGxm *backend;
static int initialized;
static struct {
    SceGxmRenderTarget *target;
    SceGxmColorSurface color;
    SceGxmDepthStencilSurface depth;
    SceGxmSyncObject *sync;
    uint32_t stride;
} targets[2];
static uint32_t *display[2];
static SceGxmSyncObject *display_sync[2];
static int display_result;
static int displayed;
static uint32_t *readback;
static const uint32_t *snapshot(void *, uint32_t *);
static unsigned back;
static volatile uint32_t *completion;
static uint32_t sequence;

static struct { SceUID id; void *p; int kind; } blocks[24];
static unsigned nblocks;
static int memory_error;
static void *alloc(const char *name, unsigned bytes, int kind, unsigned *offset) {
    if (memory_error || nblocks == sizeof(blocks)/sizeof(blocks[0])) { if (!memory_error) memory_error = -1; return NULL; }
    unsigned align = kind == 3 ? 256*1024 : 4096;
    bytes = (bytes + align - 1) & ~(align - 1);
    SceUID id = sceKernelAllocMemBlock(name, kind == 3 ? SCE_KERNEL_MEMBLOCK_TYPE_USER_CDRAM_RW :
        SCE_KERNEL_MEMBLOCK_TYPE_USER_RW_UNCACHE, bytes, NULL);
    if (id < 0) { memory_error = id; return NULL; }
    unsigned i = nblocks++;
    blocks[i].id = id; blocks[i].kind = -1;
    void *p;
    int rc = sceKernelGetMemBlockBase(id, &p);
    if (!rc) {
        blocks[i].p = p;
        memset(p, 0, bytes);
        if (kind == 0) rc = sceGxmMapMemory(p, bytes, SCE_GXM_MEMORY_ATTRIB_RW);
        if (kind == 1) rc = sceGxmMapVertexUsseMemory(p, bytes, offset);
        if (kind == 2) rc = sceGxmMapFragmentUsseMemory(p, bytes, offset);
        if (!rc) { blocks[i].kind = kind; return p; }
    }
    memory_error = rc;
    return NULL;
}
static void *patch_alloc(void *user, unsigned size) { (void)user; return malloc(size); }
static void patch_free(void *user, void *memory) { (void)user; free(memory); }
static void display_queue(const void *p) {
    SceDisplayFrameBuf fb = {.size=sizeof(fb), .base=*(void *const *)p, .pitch=960,
        .pixelformat=SCE_DISPLAY_PIXELFORMAT_A8B8G8R8, .width=960, .height=544};
    display_result = sceDisplaySetFrameBuf(&fb, SCE_DISPLAY_SETBUF_NEXTFRAME);
    if (!display_result) display_result = sceDisplayWaitVblankStart();
}
#define CALL(expr) do { int e = (expr); if (e) return e; } while (0)
int gpu_init(void) {
    SceGxmInitializeParams g = {.displayQueueMaxPendingCount=2, .displayQueueCallback=display_queue,
        .displayQueueCallbackDataSize=sizeof(void *), .parameterBufferSize=4*1024*1024};
    CALL(sceGxmInitialize(&g)); initialized = 1;
    SceGxmContextParams c = {
        .hostMemSize = SCE_GXM_MINIMUM_CONTEXT_HOST_MEM_SIZE,
        /* A scene holds every draw until it is flushed, so each draw's reserved
         * default uniform buffer has to survive until then.  The generic pixel
         * program uploads 25 vec4 per draw and a conformance scene issues
         * thousands of draws, which wraps the 64 KiB default ring and makes a
         * draw read another one's uniforms; give the rings room for the scene. */
        .vdmRingBufferMemSize = 32*SCE_GXM_DEFAULT_VDM_RING_BUFFER_SIZE,
        .vertexRingBufferMemSize = 32*SCE_GXM_DEFAULT_VERTEX_RING_BUFFER_SIZE,
        .fragmentRingBufferMemSize = 64*SCE_GXM_DEFAULT_FRAGMENT_RING_BUFFER_SIZE,
        .fragmentUsseRingBufferMemSize = 16*SCE_GXM_DEFAULT_FRAGMENT_USSE_RING_BUFFER_SIZE,
    };
    c.hostMem = alloc("ge-host", c.hostMemSize, -1, NULL);
    c.vdmRingBufferMem = alloc("ge-vdm", c.vdmRingBufferMemSize, 0, NULL);
    c.vertexRingBufferMem = alloc("ge-vertices", c.vertexRingBufferMemSize, 0, NULL);
    c.fragmentRingBufferMem = alloc("ge-fragments", c.fragmentRingBufferMemSize, 0, NULL);
    c.fragmentUsseRingBufferMem = alloc("ge-fragment-usse", c.fragmentUsseRingBufferMemSize, 2, &c.fragmentUsseRingBufferOffset);
    if (memory_error) return memory_error;
    CALL(sceGxmCreateContext(&c, &ctx));
    for (unsigned i = 0; i < 2; ++i) {
        unsigned w = 480*(i+1), h = 272*(i+1), stride = w;
        unsigned aligned_h = (h+31)&~31u;
        SceGxmRenderTargetParams rp = {.width=w, .height=h, .scenesPerFrame=1, .driverMemBlock=-1};
        CALL(sceGxmCreateRenderTarget(&rp, &targets[i].target));
        CALL(sceGxmSyncObjectCreate(&targets[i].sync));
        CALL(sceGxmSyncObjectCreate(&display_sync[i]));
        void *color = alloc("ge-color", stride*h*4, 0, NULL);
        void *depth = alloc("ge-depth", stride*aligned_h*4, 0, NULL);
        void *stencil = alloc("ge-stencil", stride*aligned_h, 0, NULL);
        display[i] = alloc("ge-display", 960*544*4, 3, NULL);
        if (memory_error) return memory_error;
        targets[i].stride = stride;
        CALL(sceGxmColorSurfaceInit(&targets[i].color, SCE_GXM_COLOR_FORMAT_A8B8G8R8, SCE_GXM_COLOR_SURFACE_LINEAR,
            SCE_GXM_COLOR_SURFACE_SCALE_NONE, SCE_GXM_OUTPUT_REGISTER_SIZE_32BIT, w, h, stride, color));
        CALL(sceGxmDepthStencilSurfaceInit(&targets[i].depth, SCE_GXM_DEPTH_STENCIL_FORMAT_DF32M_S8,
            SCE_GXM_DEPTH_STENCIL_SURFACE_TILED, stride, depth, stencil));
        sceGxmDepthStencilSurfaceSetBackgroundDepth(&targets[i].depth, 1.0f);
        sceGxmDepthStencilSurfaceSetBackgroundStencil(&targets[i].depth, 0);
        /* A draw that samples what has been drawn splits the frame into two
         * scenes, and depth has to survive the split. */
        sceGxmDepthStencilSurfaceSetForceLoadMode(&targets[i].depth, SCE_GXM_DEPTH_STENCIL_FORCE_LOAD_ENABLED);
        sceGxmDepthStencilSurfaceSetForceStoreMode(&targets[i].depth, SCE_GXM_DEPTH_STENCIL_FORCE_STORE_ENABLED);
    }
    SceGxmShaderPatcherParams pp = {.hostAllocCallback=patch_alloc, .hostFreeCallback=patch_free,
        .bufferMemSize=64*1024, .vertexUsseMemSize=64*1024, .fragmentUsseMemSize=64*1024};
    pp.bufferMem = alloc("ge-patch", pp.bufferMemSize, 0, NULL);
    pp.vertexUsseMem = alloc("ge-vusse", pp.vertexUsseMemSize, 1, &pp.vertexUsseOffset);
    pp.fragmentUsseMem = alloc("ge-fusse", pp.fragmentUsseMemSize, 2, &pp.fragmentUsseOffset);
    /* Per-frame scratch for vertices and decoded textures: a recorded game
     * frame (tools/ppplay.py) holds thousands of batches, so this is sized
     * for one of those rather than for the built-in fixtures. */
    unsigned arena_size = 16*1024*1024;
    void *arena = alloc("ge-upload", arena_size, 0, NULL);
    completion = alloc("ge-completion", 4096, 0, NULL);
    readback = alloc("ge-readback", 960*544*4, 0, NULL);
    if (memory_error) return memory_error;
    CALL(sceGxmShaderPatcherCreate(&pp, &patch));
    int rc = ge_gxm_create(&backend, ctx, patch, arena, arena_size);
    return rc ? rc : ge_gxm_snapshot_source(backend, snapshot, NULL);
}

/* The pixels drawn so far, for a draw that samples the buffer it draws into.
 * The scene has to end for the render to reach memory, so this ends it, takes
 * the pixels down to PSP resolution, and opens another scene on the same
 * target, which keeps what is there (the depth surface is forced to load and
 * store for exactly this). */
static unsigned scene_scale;
static const uint32_t *snapshot(void *user, uint32_t *pitch) {
    (void)user;
    unsigned i = scene_scale - 1;
    if (!scene_scale) return NULL;
    SceGxmNotification notify = {.address = completion, .value = ++sequence};
    int rc = sceGxmEndScene(ctx, NULL, &notify);
    if (!rc) rc = sceGxmNotificationWait(&notify);
    if (rc) return NULL;
    sceGxmFinish(ctx);
    /* The scene this opens is not displayed and nothing waits on it, so it
     * takes no sync object; the frame's own one belongs to the scene the
     * caller opened. */
    rc = sceGxmBeginScene(ctx, 0, targets[i].target, NULL, NULL, NULL,
        &targets[i].color, &targets[i].depth);
    if (!rc) rc = ge_gxm_begin(backend, scene_scale);
    *pitch = targets[i].stride;
    return rc ? NULL : sceGxmColorSurfaceGetData(&targets[i].color);
}

int gpu_render(Ge *ge, unsigned scale, GeRead read, GeWrite write, void *user, const uint32_t **pixels, uint32_t *stride) {
    if (scale != 1 && scale != 2) return -1;
    unsigned i = scale - 1;
    scene_scale = scale;
    ge_gxm_recycle(backend);
    CALL(sceGxmBeginScene(ctx, 0, targets[i].target, NULL, NULL, targets[i].sync, &targets[i].color, &targets[i].depth));
    int rc = ge_gxm_begin(backend, scale);
    if (!rc) rc = ge_gxm_run_memory(backend, ge, 0, 1u<<20, read, write, user);
    SceGxmNotification notify = {.address = completion, .value = ++sequence};
    int end = sceGxmEndScene(ctx, NULL, &notify);
    scene_scale = 0;
    if (!end) end = sceGxmNotificationWait(&notify);
    sceGxmFinish(ctx);
    *stride = targets[i].stride;
    if (rc || end) return rc ? rc : end;
    /* A render-to-linear transfer is also an explicit read barrier for
     * emulator surface caches that do not track the first CPU read. */
    CALL(sceGxmTransferCopy(480*scale, 272*scale, 0, 0, SCE_GXM_TRANSFER_COLORKEY_NONE,
        SCE_GXM_TRANSFER_FORMAT_U8U8U8U8_ABGR, SCE_GXM_TRANSFER_LINEAR,
        sceGxmColorSurfaceGetData(&targets[i].color), 0, 0, *stride*4,
        SCE_GXM_TRANSFER_FORMAT_U8U8U8U8_ABGR, SCE_GXM_TRANSFER_LINEAR, readback,
        0, 0, *stride*4, NULL, 0, NULL));
    CALL(sceGxmTransferFinish());
    *pixels = readback;
    return 0;
}

uint32_t *gpu_display_buffer(void) { return display[back]; }
int gpu_present(void) {
    CALL(sceGxmDisplayQueueAddEntry(display_sync[back^1], display_sync[back], &display[back]));
    displayed = 1;
    CALL(sceGxmDisplayQueueFinish());
    back ^= 1;
    return display_result;
}

#define CLEAN(expr) do { int e = (expr); if (e && !rc) rc=e; } while (0)
static void cleanup_mark(const char *text, unsigned n) {
    SceUID f = sceIoOpen("ux0:data/gegpu0001.log", SCE_O_WRONLY | SCE_O_APPEND, 0);
    if (f >= 0) { sceIoWrite(f, text, n); sceIoClose(f); }
}
#define MARK(t) cleanup_mark(t "\n", sizeof(t))
int gpu_shutdown(void) {
    int rc = 0;
    if (initialized) CLEAN(sceGxmDisplayQueueFinish());
    if (display[0]) CLEAN(sceDisplaySetFrameBuf(NULL, SCE_DISPLAY_SETBUF_IMMEDIATE));
    MARK("CLEAN context");
    if (ctx) { sceGxmFinish(ctx); CLEAN(sceGxmDestroyContext(ctx)); }
    MARK("CLEAN programs");
    ge_gxm_destroy(backend);
    if (patch) CLEAN(sceGxmShaderPatcherDestroy(patch));
    for (unsigned i = 0; i < 2; ++i) {
        if (display_sync[i]) CLEAN(sceGxmSyncObjectDestroy(display_sync[i]));
        if (targets[i].target) CLEAN(sceGxmDestroyRenderTarget(targets[i].target));
        if (targets[i].sync) CLEAN(sceGxmSyncObjectDestroy(targets[i].sync));
    }
    MARK("CLEAN memory");
    while (nblocks) {
        unsigned i = --nblocks;
        /* SceDisplay can retain its last scanout pointer until title exit.
         * In particular, Vita3K's SetFrameBuf(NULL) does not clear it. */
        if (displayed && blocks[i].kind == 3) continue;
        if (blocks[i].kind == 2) CLEAN(sceGxmUnmapFragmentUsseMemory(blocks[i].p));
        if (blocks[i].kind == 1) CLEAN(sceGxmUnmapVertexUsseMemory(blocks[i].p));
        if (blocks[i].kind == 0) CLEAN(sceGxmUnmapMemory(blocks[i].p));
        CLEAN(sceKernelFreeMemBlock(blocks[i].id));
    }
    MARK("CLEAN terminate");
    if (initialized) CLEAN(sceGxmTerminate());
    return rc;
}
