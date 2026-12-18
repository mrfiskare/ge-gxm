/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Lifecycle pattern based on VitaHomebrewLab's standalone GXM probe. */
#include "gpu.h"
#include <psp2/display.h>
#include <psp2/kernel/sysmem.h>
#include <psp2/io/fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Main memory the process has to share between the C heap and the blocks
 * gpu_init allocates: 240 MiB were free on a console after this program was
 * loaded. newlib takes 128 MiB of that for its heap unless told otherwise,
 * which leaves too little for the rings and the upload arena. Vita3K does not
 * enforce the budget, so the build checks it. */
#define MIB (1024u*1024u)
#define USER_BUDGET (240*MIB)
/* What the program's own data already took of that: the job memory, less the
 * 6 MiB it was when the figure above was read. */
#define JOB_GROWTH (JOB_MEMORY - 6*MIB)
#define HEAP_BYTES (64*MIB)
#define VDM_RING (32u*SCE_GXM_DEFAULT_VDM_RING_BUFFER_SIZE)
#define VERTEX_RING (32u*SCE_GXM_DEFAULT_VERTEX_RING_BUFFER_SIZE)
#define FRAGMENT_RING (64u*SCE_GXM_DEFAULT_FRAGMENT_RING_BUFFER_SIZE)
#define ARENA_BYTES (16*MIB)
/* The frame surfaces at both resolutions, the readback and the small blocks. */
#define OTHER_BYTES (16*MIB)
_Static_assert(HEAP_BYTES + VDM_RING + VERTEX_RING + FRAGMENT_RING + ARENA_BYTES + OTHER_BYTES + JOB_GROWTH <= USER_BUDGET,
    "the conformance app does not fit in a console's main memory");
unsigned int _newlib_heap_size_user = HEAP_BYTES;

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
/* Memory for the buffers a list draws into besides the frame's own. */
static uint8_t *pool;
static unsigned pool_size;
static const uint32_t *scene(void *, const GeSurface *, int, uint32_t *);
static unsigned back;
static volatile uint32_t *completion;
static uint32_t sequence;

static struct { SceUID id; void *p; int kind; } blocks[24];
static unsigned nblocks;
static int memory_error;
static void log_text(const char *text, unsigned n) {
    SceUID f = sceIoOpen("ux0:data/gegpu0001.log", SCE_O_WRONLY | SCE_O_APPEND, 0);
    if (f >= 0) { sceIoWrite(f, text, n); sceIoClose(f); }
}
/* Names the GXM step that refused, which a case's result code alone does not. */
static int step(const char *name, int rc) {
    if (!rc) return 0;
    char text[96];
    int n = snprintf(text, sizeof(text), "GXM %s rc=%08x\n", name, (unsigned)rc);
    if (n > 0 && n < (int)sizeof(text)) log_text(text, n);
    return rc;
}
/* What is left of the process's memory budget. Only a console enforces it. */
static void log_memory(const char *when) {
    SceKernelFreeMemorySizeInfo left = {.size = sizeof(left)};
    int rc = sceKernelGetFreeMemorySize(&left);
    char text[128];
    int n = snprintf(text, sizeof(text), "MEMORY %s rc=%d free_user=%d free_cdram=%d\n",
        when, rc, left.size_user, left.size_cdram);
    if (n > 0 && n < (int)sizeof(text)) log_text(text, n);
}
static void *alloc(const char *name, unsigned bytes, int kind, unsigned *offset) {
    if (memory_error || nblocks == sizeof(blocks)/sizeof(blocks[0])) { if (!memory_error) memory_error = -1; return NULL; }
    unsigned align = kind >= 3 ? 256*1024 : 4096;
    bytes = (bytes + align - 1) & ~(align - 1);
    SceUID id = sceKernelAllocMemBlock(name, kind >= 3 ? SCE_KERNEL_MEMBLOCK_TYPE_USER_CDRAM_RW :
        SCE_KERNEL_MEMBLOCK_TYPE_USER_RW_UNCACHE, bytes, NULL);
    if (id < 0) {
        char text[128];
        int n = snprintf(text, sizeof(text), "ALLOC %s bytes=%u rc=%d\n", name, bytes, id);
        if (n > 0 && n < (int)sizeof(text)) log_text(text, n);
        log_memory("at failure");
        memory_error = id;
        return NULL;
    }
    unsigned i = nblocks++;
    blocks[i].id = id; blocks[i].kind = -1;
    void *p;
    int rc = sceKernelGetMemBlockBase(id, &p);
    if (!rc) {
        blocks[i].p = p;
        memset(p, 0, bytes);
        if (kind == 0 || kind == 4) rc = sceGxmMapMemory(p, bytes, SCE_GXM_MEMORY_ATTRIB_RW);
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
    log_memory("at start");
    CALL(sceGxmInitialize(&g)); initialized = 1;
    SceGxmContextParams c = {
        .hostMemSize = SCE_GXM_MINIMUM_CONTEXT_HOST_MEM_SIZE,
        /* A scene holds every draw until it is flushed, so each draw's reserved
         * default uniform buffer has to survive until then.  The generic pixel
         * program uploads 25 vec4 per draw and a conformance scene issues
         * thousands of draws, which wraps the 64 KiB default ring and makes a
         * draw read another one's uniforms; give the rings room for the scene. */
        .vdmRingBufferMemSize = VDM_RING,
        .vertexRingBufferMemSize = VERTEX_RING,
        .fragmentRingBufferMemSize = FRAGMENT_RING,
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
        /* Not DF32M_S8: its mask bit would be loaded from this zeroed memory,
         * and a console then rejects every fragment. */
        CALL(sceGxmDepthStencilSurfaceInit(&targets[i].depth, SCE_GXM_DEPTH_STENCIL_FORMAT_DF32_S8,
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
    unsigned arena_size = ARENA_BYTES;
    void *arena = alloc("ge-upload", arena_size, 0, NULL);
    /* A scene's notification has to lie in the region GXM sets aside for them:
     * a console refuses to end the scene with any other address. */
    completion = sceGxmGetNotificationRegion();
    if (!completion) return -1;
    /* Room for the buffers a list draws into besides the frame's own: a slot
     * each for three of 512 by 272 at twice the resolution, with depth and
     * stencil. */
    pool_size = 18*1024*1024;
    pool = alloc("ge-buffers", pool_size, 4, NULL);
    readback = alloc("ge-readback", 960*544*4, 0, NULL);
    if (memory_error) return memory_error;
    log_memory("after allocation");
    CALL(sceGxmShaderPatcherCreate(&pp, &patch));
    int rc = ge_gxm_create(&backend, ctx, patch, arena, arena_size);
    return rc ? rc : ge_gxm_scene_source(backend, scene, NULL);
}

/* A buffer the GE draws into, held as a render target of its own. The first
 * one a frame asks for is the frame's own, which the caller has already
 * opened a scene on and which is the one shown; every other comes out of a
 * pool, each kept for as long as the address it holds is asked for again, so
 * a frame that draws into the same buffers as the last allocates nothing. */
static struct Buffer {
    uint32_t address, stride, height, pitch, format;
    /* Which part of the pool the buffer's pixels are in, and when a draw
     * last wanted it. */
    unsigned slot, wanted;
    SceGxmRenderTarget *target;
    SceGxmColorSurface color;
    SceGxmDepthStencilSurface depth;
} buffers[4];
/* How many of the buffers are held, which one the open scene draws into, and
 * whether the frame's own buffer has been bound yet this frame. The buffers a
 * list draws into besides that one outlive the frame, so a frame that draws
 * into the same ones allocates nothing. */
static unsigned buffer_count, open_buffer, buffer_clock;
/* How many buffers lost their slot, and with it their pixels, to another. */
static unsigned buffers_lost;
static int own_bound;
/* The resolution the held buffers were made for: they are surfaces of that
 * size, so a frame at another resolution starts again. */
static unsigned buffer_scale;
static unsigned scene_scale;

/* Each buffer besides the frame's own has a slot of the pool to itself, so a
 * slot can be given to another buffer when the list wants more of them than
 * there are slots: the one whose buffer was wanted longest ago. */
#define SLOTS (sizeof(buffers)/sizeof(buffers[0]) - 1)

/* The buffer a draw wants, made or remade if a slot can hold it. */
static struct Buffer *buffer_for(const GeSurface *want, unsigned scale) {
    for (unsigned i = 0; i < buffer_count; ++i)
        if (buffers[i].address == want->address && buffers[i].stride == want->stride &&
            buffers[i].height >= want->height) { buffers[i].format = want->format; buffers[i].wanted = ++buffer_clock; return &buffers[i]; }
    struct Buffer *b = NULL;
    if (buffer_count < sizeof(buffers)/sizeof(buffers[0])) b = &buffers[buffer_count];
    else {
        /* Every slot is taken; the open scene's own buffer stays. */
        for (unsigned i = 1; i < buffer_count; ++i)
            if (i != open_buffer-1 && (!b || buffers[i].wanted < b->wanted)) b = &buffers[i];
        if (!b) return NULL;
        if (b->target) sceGxmDestroyRenderTarget(b->target);
        buffers_lost++;
        unsigned slot = b->slot;
        memset(b, 0, sizeof *b);
        b->slot = slot;
    }
    unsigned w = want->width*scale, h = want->height*scale, stride = want->stride*scale;
    if (!w || !h || !stride) return NULL;
    if (!b->slot) b->slot = (unsigned)(b - buffers);
    unsigned room = pool_size/SLOTS;
    uint8_t *memory = pool ? pool + (b->slot - 1)*room : NULL;
    if (!memory || (uint64_t)stride*h*9 > room) return NULL;
    void *color = memory, *depth = memory + stride*h*4, *stencil = memory + stride*h*8;
    SceGxmRenderTargetParams rp = {.width=w, .height=h, .scenesPerFrame=1, .driverMemBlock=-1,
        .multisampleMode=SCE_GXM_MULTISAMPLE_NONE};
    if (sceGxmCreateRenderTarget(&rp, &b->target)) return NULL;
    if (sceGxmColorSurfaceInit(&b->color, SCE_GXM_COLOR_FORMAT_A8B8G8R8, SCE_GXM_COLOR_SURFACE_LINEAR,
        SCE_GXM_COLOR_SURFACE_SCALE_NONE, SCE_GXM_OUTPUT_REGISTER_SIZE_32BIT, w, h, stride, color)) return NULL;
    if (sceGxmDepthStencilSurfaceInit(&b->depth, SCE_GXM_DEPTH_STENCIL_FORMAT_DF32_S8,
        SCE_GXM_DEPTH_STENCIL_SURFACE_TILED, stride, depth, stencil)) return NULL;
    sceGxmDepthStencilSurfaceSetBackgroundDepth(&b->depth, 1.0f);
    sceGxmDepthStencilSurfaceSetBackgroundStencil(&b->depth, 0);
    sceGxmDepthStencilSurfaceSetForceLoadMode(&b->depth, SCE_GXM_DEPTH_STENCIL_FORCE_LOAD_ENABLED);
    sceGxmDepthStencilSurfaceSetForceStoreMode(&b->depth, SCE_GXM_DEPTH_STENCIL_FORCE_STORE_ENABLED);
    b->address = want->address; b->stride = want->stride; b->height = want->height; b->pitch = stride; b->format = want->format;
    b->wanted = ++buffer_clock;
    if (b == &buffers[buffer_count]) buffer_count++;
    return b;
}

/* The pixels of a buffer the GE draws into, and the scene that draws there.
 * A scene has to end for its render to reach memory, so a draw that samples
 * the buffer it draws into ends it and another is opened on the same target,
 * which keeps what is there (the depth surface is forced to load and store
 * for exactly this). */
static const uint32_t *scene(void *user, const GeSurface *want, int begin, uint32_t *pitch) {
    (void)user;
    if (!scene_scale || !want) return NULL;
    unsigned i = scene_scale - 1;
    if (!own_bound) {
        /* The frame's own buffer: the caller's scene is already open on it. */
        struct Buffer *b = &buffers[0];
        own_bound = 1;
        if (!buffer_count) buffer_count = 1;
        b->address = want->address; b->stride = want->stride; b->height = want->height; b->format = want->format;
        b->pitch = targets[i].stride; b->wanted = ++buffer_clock;
        b->target = targets[i].target; b->color = targets[i].color; b->depth = targets[i].depth;
        open_buffer = 1;
        *pitch = b->pitch;
        return sceGxmColorSurfaceGetData(&b->color);
    }
    struct Buffer *b = buffer_for(want, scene_scale);
    if (!b) return NULL;
    *pitch = b->pitch;
    const uint32_t *pixels = sceGxmColorSurfaceGetData(&b->color);
    if (!begin && b != &buffers[open_buffer-1]) return pixels;
    SceGxmNotification notify = {.address = completion, .value = ++sequence};
    int rc = step("end inner scene", sceGxmEndScene(ctx, NULL, &notify));
    if (!rc) rc = sceGxmNotificationWait(&notify);
    if (rc) return NULL;
    sceGxmFinish(ctx);
    /* The scene this opens is not displayed and nothing waits on it, so it
     * takes no sync object; the frame's own one belongs to the scene the
     * caller opened. */
    rc = step("begin inner scene", sceGxmBeginScene(ctx, 0, b->target, NULL, NULL, NULL, &b->color, &b->depth));
    if (rc) return NULL;
    open_buffer = (unsigned)(b - buffers) + 1;
    return pixels;
}

static void forget_buffers(void) {
    for (unsigned b = 1; b < buffer_count; ++b)
        if (buffers[b].target) sceGxmDestroyRenderTarget(buffers[b].target);
    memset(buffers, 0, sizeof buffers);
    buffer_count = 0;
}

static int copy_back(const SceGxmColorSurface *from, unsigned pitch, unsigned x, unsigned y, unsigned w, unsigned h) {
    /* A render-to-linear transfer is also an explicit read barrier for
     * emulator surface caches that do not track the first CPU read. */
    CALL(step("transfer", sceGxmTransferCopy(w, h, 0, 0, SCE_GXM_TRANSFER_COLORKEY_NONE,
        SCE_GXM_TRANSFER_FORMAT_U8U8U8U8_ABGR, SCE_GXM_TRANSFER_LINEAR,
        sceGxmColorSurfaceGetData(from), x, y, pitch*4,
        SCE_GXM_TRANSFER_FORMAT_U8U8U8U8_ABGR, SCE_GXM_TRANSFER_LINEAR, readback,
        0, 0, targets[scene_scale - 1].stride*4, NULL, 0, NULL)));
    return step("transfer finish", sceGxmTransferFinish());
}

/* The held buffer that has the row a display shows first, if any does. */
static const struct Buffer *shown(const GpuJob *job, unsigned *x, unsigned *y) {
    unsigned bytes = job->format == 3 ? 4 : 2;
    const struct Buffer *best = NULL;
    for (unsigned i = 0; i < buffer_count; ++i) {
        const struct Buffer *b = &buffers[i];
        uint32_t from = (job->address & 0x1fffffu) - (b->address & 0x1fffffu);
        if (b->stride != job->stride || b->format != job->format || (job->address & 0x1fffffu) < (b->address & 0x1fffffu)
            || from/(b->stride*bytes) >= b->height) continue;
        /* Of two, the one drawn into last. */
        if (best && best->wanted > b->wanted) continue;
        best = b; *y = from/(b->stride*bytes); *x = from%(b->stride*bytes)/bytes;
    }
    return best;
}

int gpu_render(Ge *ge, unsigned scale, GeRead read, GeWrite write, void *user, GpuJob *job, const uint32_t **pixels, uint32_t *stride) {
    if (scale != 1 && scale != 2) return -1;
    unsigned i = scale - 1;
    scene_scale = scale;
    own_bound = 0; open_buffer = 0;
    /* A recorded job starts with no buffers, whatever the last one drew. */
    if (buffer_scale != scale || job) forget_buffers();
    buffer_scale = scale;
    buffers_lost = 0;
    ge_gxm_recycle(backend);
    CALL(step("begin scene", sceGxmBeginScene(ctx, 0, targets[i].target, NULL, NULL, targets[i].sync, &targets[i].color, &targets[i].depth)));
    int rc = ge_gxm_begin(backend, scale);
    /* A job's list stops wherever the CPU wrote to memory between draws. */
    uint32_t stall = job ? job->next(job->user) : 0;
    if (!rc) do {
        rc = ge_gxm_run_memory(backend, ge, stall, 1u<<20, read, write, user);
        if (rc != 1 || !job) break;
        stall = job->next(job->user);
    } while (1);
    step("run", rc);
    /* What is shown is the frame's own buffer, so the list's last scene,
     * which may be on another, ends here and that one is opened again. */
    if (!rc && open_buffer > 1) {
        GeSurface own = {.address=buffers[0].address, .stride=buffers[0].stride,
            .width=buffers[0].stride, .height=buffers[0].height};
        uint32_t pitch = 0;
        if (!scene(NULL, &own, 1, &pitch)) rc = -25;
        else rc = ge_gxm_begin(backend, scale);
    }
    SceGxmNotification notify = {.address = completion, .value = ++sequence};
    int end = step("end scene", sceGxmEndScene(ctx, NULL, &notify));
    if (!end) end = sceGxmNotificationWait(&notify);
    sceGxmFinish(ctx);
    *stride = targets[i].stride;
    if (!rc) rc = end;
    if (!rc && !job) rc = copy_back(&targets[i].color, *stride, 0, 0, 480*scale, 272*scale);
    if (job) {
        job->lost = buffers_lost;
        job->rows = 0;
        unsigned x = 0, y = 0;
        const struct Buffer *b = rc ? NULL : shown(job, &x, &y);
        if (b) {
            /* The frame's own surface is only as large as the screen. */
            unsigned across = b == &buffers[0] ? 480 : b->stride, down = b == &buffers[0] ? 272 : b->height;
            if (down > b->height) down = b->height;
            if (x < across && y < down) {
                job->columns = across - x < 480 ? across - x : 480;
                job->rows = down - y < 272 ? down - y : 272;
                rc = copy_back(&b->color, b->pitch, x*scale, y*scale, job->columns*scale, job->rows*scale);
            }
        }
    }
    scene_scale = 0;
    if (rc) return rc;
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
#define MARK(t) log_text(t "\n", sizeof(t))
int gpu_shutdown(void) {
    int rc = 0;
    if (initialized) CLEAN(sceGxmDisplayQueueFinish());
    /* A console refuses an immediate change here, so wait for the next frame. */
    if (display[0]) {
        CLEAN(sceDisplaySetFrameBuf(NULL, SCE_DISPLAY_SETBUF_NEXTFRAME));
        CLEAN(sceDisplayWaitVblankStart());
    }
    MARK("CLEAN context");
    if (ctx) { sceGxmFinish(ctx); CLEAN(sceGxmDestroyContext(ctx)); }
    MARK("CLEAN programs");
    ge_gxm_destroy(backend);
    if (patch) CLEAN(sceGxmShaderPatcherDestroy(patch));
    for (unsigned i = 1; i < buffer_count; ++i)
        if (buffers[i].target) CLEAN(sceGxmDestroyRenderTarget(buffers[i].target));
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
        if (blocks[i].kind == 0 || blocks[i].kind == 4) CLEAN(sceGxmUnmapMemory(blocks[i].p));
        CLEAN(sceKernelFreeMemBlock(blocks[i].id));
    }
    MARK("CLEAN terminate");
    if (initialized) CLEAN(sceGxmTerminate());
    return rc;
}
