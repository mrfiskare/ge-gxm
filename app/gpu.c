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
#define JOB_GROWTH (JOB_MEMORY - 6*MIB + 2*JOB_READ_PAGE)
#define HEAP_BYTES (64*MIB)
#define VDM_RING (32u*SCE_GXM_DEFAULT_VDM_RING_BUFFER_SIZE)
#define VERTEX_RING (8u*SCE_GXM_DEFAULT_VERTEX_RING_BUFFER_SIZE)
#define FRAGMENT_RING (64u*SCE_GXM_DEFAULT_FRAGMENT_RING_BUFFER_SIZE)
#define ARENA_BYTES (16*MIB)
/* What the GPU keeps of a scene's vertices until it draws it, up to 88 bytes
 * for each: GXM's default. With less it draws large scenes in several parts. */
#define PARAMETER_BYTES (16*MIB)
/* Textures kept between draws, which the suite is to cover as well. */
#define TEXTURE_BYTES (8*MIB)
/* Pixels read back, and the small blocks. */
#define OTHER_BYTES (16*MIB)
/* Video memory for the buffers a list draws into. */
#define BUFFER_BYTES (64*MIB)
_Static_assert(HEAP_BYTES + VDM_RING + VERTEX_RING + FRAGMENT_RING + ARENA_BYTES + PARAMETER_BYTES + TEXTURE_BYTES + OTHER_BYTES + JOB_GROWTH <= USER_BUDGET,
    "the conformance app does not fit in a console's main memory");
unsigned int _newlib_heap_size_user = HEAP_BYTES;

static SceGxmContext *ctx;
static SceGxmShaderPatcher *patch;
static GeGxm *backend;
static int initialized;
static uint32_t *display[2];
static SceGxmSyncObject *display_sync[2];
static int display_result;
static int displayed;
static unsigned back;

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
        .displayQueueCallbackDataSize=sizeof(void *), .parameterBufferSize=PARAMETER_BYTES};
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
        CALL(sceGxmSyncObjectCreate(&display_sync[i]));
        display[i] = alloc("ge-display", 960*544*4, 3, NULL);
        if (memory_error) return memory_error;
    }
    SceGxmShaderPatcherParams pp = {.hostAllocCallback=patch_alloc, .hostFreeCallback=patch_free,
        .bufferMemSize=256*1024, .vertexUsseMemSize=1024*1024, .fragmentUsseMemSize=256*1024};
    pp.bufferMem = alloc("ge-patch", pp.bufferMemSize, 0, NULL);
    pp.vertexUsseMem = alloc("ge-vusse", pp.vertexUsseMemSize, 1, &pp.vertexUsseOffset);
    pp.fragmentUsseMem = alloc("ge-fusse", pp.fragmentUsseMemSize, 2, &pp.fragmentUsseOffset);
    /* Per-frame scratch for vertices and decoded textures: a recorded game
     * frame (tools/ppplay.py) holds thousands of batches, so this is sized
     * for one of those rather than for the built-in fixtures. */
    GeGxmMemory memory = {.arena_bytes = ARENA_BYTES, .buffer_bytes = BUFFER_BYTES,
        .texture_bytes = TEXTURE_BYTES, .fragment_ring = FRAGMENT_RING, .vdm_ring = VDM_RING, .mesh_bytes = SUITE_MESHES};
    memory.arena = alloc("ge-upload", memory.arena_bytes, 0, NULL);
    memory.buffers = alloc("ge-buffers", memory.buffer_bytes, 4, NULL);
    memory.textures = alloc("ge-textures", memory.texture_bytes, 0, NULL);
    if (SUITE_MESHES) memory.meshes = alloc("ge-meshes", memory.mesh_bytes, 0, NULL);
#ifndef SUITE_READS_BUFFERS
    memory.readback = alloc("ge-readback", GE_GXM_READBACK, 0, NULL);
#endif
    if (memory_error) return memory_error;
    log_memory("after allocation");
    CALL(sceGxmShaderPatcherCreate(&pp, &patch));
    return ge_gxm_create(&backend, ctx, patch, &memory);
}

#ifndef SUITE_QUICK
#define SUITE_QUICK 0
#endif
#ifndef SUITE_AHEAD
#define SUITE_AHEAD 1
#endif
/* The priority of the thread that makes quick mode's draws, 0 for none. */
#ifndef SUITE_THREAD
#define SUITE_THREAD 0
#endif
#ifndef SUITE_CORES
#define SUITE_CORES 0
#endif
/* GE_STORE_STATES and GE_NAME_MESHES. */
#ifndef SUITE_CACHES
#define SUITE_CACHES 0
#endif
static int quick = SUITE_QUICK, threaded;
void gpu_quick(int how) { quick = how < 0 ? SUITE_QUICK : how; }
unsigned gpu_meshes(void) {
    GeGxmWork work = {0};
    ge_gxm_work(backend, &work);
    return work.meshes;
}
unsigned gpu_meshes_held(void) {
    GeGxmWork work = {0};
    ge_gxm_work(backend, &work);
    return work.meshes_held;
}
int gpu_shows;
int gpu_render(Ge *ge, unsigned scale, GeRead read, GeWrite write, void *user, GpuJob *job, const uint32_t **pixels, uint32_t *stride) {
    void (*progress)(const char *, uint32_t, int) = job ? job->progress : NULL;
    if (progress) progress("begin", 0, 0);
    ge_quick(ge, quick & 2 ? quick | SUITE_CACHES : quick);
    ge_gxm_set_quick(backend, quick != 0);
    ge_gxm_set_ahead(backend, SUITE_AHEAD);
    if (SUITE_THREAD && quick && !threaded) {
        CALL(ge_gxm_set_thread(backend, SUITE_CORES, SUITE_THREAD, 256*1024));
        threaded = 1;
    }
    CALL(ge_gxm_begin(backend, scale));
    /* (Nothing but a job's lists changes memory while they run.) */
    if (threaded && !job) ge_gxm_ahead(backend, ge, read, user);
    /* A job's list stops wherever the CPU wrote to memory between draws. */
    uint32_t stall = job ? job->next(job->user) : 0;
    int rc;
    /* A list that never ends is given up after this many more commands, each
     * time it has gone nowhere else. */
    unsigned spent = 0;
    for (;;) {
        if (progress) progress("run", stall, 0);
        rc = ge_gxm_run_memory(backend, ge, stall, 1u<<20, read, write, user);
        if (progress) progress("run-return", stall, rc);
        if (rc <= 0) break;
        if (rc == 1 && job) { stall = job->next(job->user); spent = 0; }
        else if (rc == 1 || ++spent == 16) break;
    }
    step("run", rc);
    if (!rc && gpu_shows) rc = step("show", ge_gxm_show(backend, ge, 0x04000000, 512, 3, read, write, user));
    if (progress) progress("end-scene", 0, rc);
    int ended = step("end", ge_gxm_end(backend));
    if (!ended && quick) ended = step("quick program", ge_gxm_quick_error(backend));
    if (!rc) rc = ended;
    if (!rc && !job) rc = step("read back", ge_gxm_pixels(backend, 480*scale, 272*scale, pixels, stride));
    return rc;
}
int gpu_sync(Ge *ge, uint32_t address, uint32_t bytes, int writing, GeRead read, GeWrite write, void *user) {
    return ge_gxm_sync(backend, ge, address, bytes, writing, read, write, user);
}
int gpu_depth(uint32_t address, uint32_t stride, const uint32_t **values, uint32_t *pitch, unsigned *width, unsigned *height) {
    return ge_gxm_depth(backend, address, stride, values, pitch, width, height);
}
void gpu_reset(Ge *ge) {
    ge_reset(ge);
    ge_gxm_forget(backend);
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
    if (backend) CLEAN(ge_gxm_end(backend));
    MARK("CLEAN context");
    if (ctx) { sceGxmFinish(ctx); CLEAN(sceGxmDestroyContext(ctx)); }
    MARK("CLEAN programs");
    ge_gxm_destroy(backend);
    if (patch) CLEAN(sceGxmShaderPatcherDestroy(patch));
    for (unsigned i = 0; i < 2; ++i)
        if (display_sync[i]) CLEAN(sceGxmSyncObjectDestroy(display_sync[i]));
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
