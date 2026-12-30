// Native stereo by resubmission (MKW_VR_NS_RESUBMIT, default 1; vk_backend.c ns_second): each race frame's
// submissions are recorded once, for the left eye, and their command buffers go to the GPU a second time for the right
// eye. Recording them again cost the replay thread ~9-11 ms a frame (2 x ~3 500 draws, the race at ~42 fps against
// 60 for one eye, 05/12/2026). What differs between the eyes is the uniform blocks the camera patches rewrite
// (runtime/vr/vr_cam.c through vk_temporal.c): each first visit of a block while a submission is kept is noted in a
// journal (block, kind of patch, pass size, the rows the left eye's patch changed); at the frame's present the
// journal is played again with the right eye's camera on copies of the blocks as the game wrote them (the snapshot's
// take), and the rows either eye changed are copied into the snapshot arenas by a command buffer submitted ahead of
// the second run, behind a barrier on everything the left eye's run read.
// What else the second run needs: the command buffers begun for simultaneous use and not reused before it ends, the
// resources the first run's callbacks would free kept until then (vk_sync.c windows, vk_completion_add_free), and the
// GPU's writes into guest memory reported again at the second run's values (vk_ns_rewrites), as a second recording
// would have.
#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "host.h"
#include "vk.h"
#include "platform/platform.h"

struct VkNsCap {
    VkCommandBuffer *cbs;
    int ncbs;
    VkNsJ *j;
    int nj;
    uint64_t *wr;   // addr, size pairs (vk_exec_xfer.c note_gpu_write)
    int nwr;
    void **res;     // vk_exec_cb.c CbRes of the submission (their storage writes)
    int nres;
};

// The submission being kept: written by the recording threads under cl.
static PlatMutex cl = PLAT_MUTEX_INIT;
static volatile int journal_on;
static VkNsJ *cj;
static int cnj, ccj;
static uint64_t *cwr;
static int cnwr, ccwr;
static void **cres;
static int cnres, ccres;

static void *grow(void *p, int *cap, size_t elem, int need) {
    if (need <= *cap) return p;
    int n = *cap ? *cap : 64;
    while (n < need) n *= 2;
    void *q = realloc(p, elem * (size_t)n);
    if (!q) rt_fatal("vk_ns: out of memory");
    *cap = n;
    return q;
}

int vk_ns_resubmit_on(void) {
    static int on = -1;
    if (on < 0) on = rt_knob("VR_NS_RESUBMIT", "1");
    return on;
}

int vk_ns_journal_on(void) { return __atomic_load_n(&journal_on, __ATOMIC_ACQUIRE); }

void vk_ns_cap_begin(void) {
    plat_mutex_lock(&cl);
    cnj = cnwr = cnres = 0;
    plat_mutex_unlock(&cl);
    vk_sync_capture(1);
    __atomic_store_n(&journal_on, 1, __ATOMIC_RELEASE);
}

VkNsCap *vk_ns_cap_end(void) {
    __atomic_store_n(&journal_on, 0, __ATOMIC_RELEASE);
    vk_sync_capture(0);
    VkNsCap *c = calloc(1, sizeof *c);
    if (!c) rt_fatal("vk_ns: out of memory");
    c->ncbs = vk_sync_captured(&c->cbs);
    plat_mutex_lock(&cl);
    if (cnj && (c->j = malloc(sizeof *c->j * (size_t)cnj))) memcpy(c->j, cj, sizeof *c->j * (size_t)cnj), c->nj = cnj;
    if (cnwr && (c->wr = malloc(sizeof *c->wr * 2 * (size_t)cnwr))) memcpy(c->wr, cwr, sizeof *c->wr * 2 * (size_t)cnwr), c->nwr = cnwr;
    if (cnres && (c->res = malloc(sizeof *c->res * (size_t)cnres))) memcpy(c->res, cres, sizeof *c->res * (size_t)cnres), c->nres = cnres;
    cnj = cnwr = cnres = 0;
    plat_mutex_unlock(&cl);
    return c;
}

void vk_ns_cap_free(VkNsCap *c) {
    if (!c) return;
    free(c->cbs), free(c->j), free(c->wr), free(c->res), free(c);
}

int vk_ns_cap_cbs(const VkNsCap *c, const VkCommandBuffer **cbs) { return *cbs = c->cbs, c->ncbs; }
int vk_ns_cap_journal(const VkNsCap *c, const VkNsJ **j) { return *j = c->j, c->nj; }

void vk_ns_journal_add(const VkNsJ *e) {
    plat_mutex_lock(&cl);
    cj = grow(cj, &ccj, sizeof *cj, cnj + 1);
    cj[cnj++] = *e;
    plat_mutex_unlock(&cl);
}

void vk_ns_note_write(uint64_t addr, uint64_t size) {
    plat_mutex_lock(&cl);
    cwr = grow(cwr, &ccwr, sizeof *cwr * 2, cnwr + 1);
    cwr[2 * cnwr] = addr, cwr[2 * cnwr + 1] = size, cnwr++;
    plat_mutex_unlock(&cl);
}

void vk_ns_note_res(void *res) {
    plat_mutex_lock(&cl);
    cres = grow(cres, &ccres, sizeof *cres, cnres + 1);
    cres[cnres++] = res;
    plat_mutex_unlock(&cl);
}

// The GPU's writes into guest memory, reported again at the right eye's value: its run writes them again.
void vk_ns_rewrites(const VkNsCap *c, uint64_t fence) {
    for (int i = 0; i < c->nwr; i++) vk_exec_xfer_rewritten(fence, c->wr[2 * i], c->wr[2 * i + 1]);
    for (int i = 0; i < c->nres; i++) vk_exec_cb_rewritten(c->res[i], fence);
}

// ---- the right eye's rows: a host-visible staging buffer per frame (a ring of 3), copied into the arenas
typedef struct { VkBuffer buf; VmaAllocation alloc; uint8_t *map; uint64_t size, used, fence, want; } Stage;
typedef struct { VkBuffer dst; VkBufferCopy r; } Copy;
static Stage st[3];
static int st_cur = -1;
static Copy *cp;
static int ncp, ccp;
static VkCommandPool pool;
static struct { VkCommandBuffer cb; uint64_t fence; } pcb[4];
static uint64_t st_bytes, st_frames;

static uint64_t gpu_value(void) {
    uint64_t v = 0;
    vkGetSemaphoreCounterValue(vk_ctx()->device, vk_ctx()->timeline, &v);
    return v;
}

static int stage_make(Stage *s, uint64_t need) {
    VkCtx *c = vk_ctx();
    if (s->buf) vmaDestroyBuffer(c->vma, s->buf, s->alloc), s->buf = VK_NULL_HANDLE;
    s->size = need < (4u << 20) ? (4u << 20) : (need + (1u << 20) - 1) & ~(uint64_t)((1u << 20) - 1);
    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = s->size,
                             .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT};
    VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
                                  .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                                           VMA_ALLOCATION_CREATE_MAPPED_BIT};
    VmaAllocationInfo info;
    if (vmaCreateBuffer(c->vma, &bi, &ai, &s->buf, &s->alloc, &info) != VK_SUCCESS) {
        s->buf = VK_NULL_HANDLE, s->size = 0;
        return 0;
    }
    s->map = info.pMappedData;
    return 1;
}

// A frame's staging begins: the oldest of the ring, once the GPU is past its copies (made larger when a frame lacked
// room in it).
void vk_ns_stage_begin(void) {
    st_cur = (st_cur + 1) % 3;
    Stage *s = &st[st_cur];
    if (s->fence && s->fence > gpu_value()) vk_sync_fence_wait(s->fence, 2000000000ull);
    s->used = 0, s->fence = 0, ncp = 0;
    uint64_t want = s->want > (8u << 20) ? s->want : (8u << 20);
    if (s->size < want && !stage_make(s, want)) s->size = 0;
}

// len bytes for dst at off; 0 when the staging is full (those rows keep the left eye's values this frame).
int vk_ns_stage(VkBuffer dst, uint64_t off, const void *src, uint64_t len) {
    Stage *s = &st[st_cur];
    if (!s->buf || s->used + len > s->size) {
        uint64_t need = (s->used + len) * 3 / 2;
        for (int i = 0; i < 3; i++)
            if (st[i].want < need) st[i].want = need;
        static int said;
        if (!said++) rt_log("vk_ns: the right eye's rows outgrew the staging (%llu bytes): larger from the next frames",
                            (unsigned long long)s->size);
        return 0;
    }
    memcpy(s->map + s->used, src, len);
    cp = grow(cp, &ccp, sizeof *cp, ncp + 1);
    cp[ncp++] = (Copy){dst, {s->used, off, len}};
    s->used = (s->used + len + 15) & ~(uint64_t)15;
    st_bytes += len;
    return 1;
}

static int by_dst(const void *a, const void *b) {
    const Copy *x = a, *y = b;
    return (uintptr_t)x->dst < (uintptr_t)y->dst ? -1 : (uintptr_t)x->dst > (uintptr_t)y->dst;
}

// The copies of the frame, behind a barrier on everything before them in queue order (the left eye's run read the
// arenas) and ahead of the right eye's run. VK_NULL_HANDLE: no copies.
VkCommandBuffer vk_ns_stage_cb(void) {
    if (!ncp) return VK_NULL_HANDLE;
    VkCtx *c = vk_ctx();
    if (!pool) {
        VkCommandPoolCreateInfo pi = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                                      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
                                      .queueFamilyIndex = c->gfx_family};
        VkCommandBufferAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                                          .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
        if (vkCreateCommandPool(c->device, &pi, NULL, &pool) != VK_SUCCESS) rt_fatal("vk_ns: command pool");
        ai.commandPool = pool;
        for (int i = 0; i < 4; i++)
            if (vkAllocateCommandBuffers(c->device, &ai, &pcb[i].cb) != VK_SUCCESS) rt_fatal("vk_ns: command buffer");
    }
    uint64_t gpu = gpu_value();
    int k = -1;
    for (int i = 0; i < 4 && k < 0; i++)
        if (pcb[i].fence <= gpu) k = i;
    if (k < 0) {   // (4 frames in flight: wait for the oldest)
        k = 0;
        for (int i = 1; i < 4; i++)
            if (pcb[i].fence < pcb[k].fence) k = i;
        vk_sync_fence_wait(pcb[k].fence, 2000000000ull);
    }
    VkCommandBuffer cb = pcb[k].cb;
    pcb[k].fence = UINT64_MAX;   // vk_ns_stage_sent
    VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                   .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    vkBeginCommandBuffer(cb, &bi);
    VkMemoryBarrier2 mb = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                           .srcAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                           .dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT, .dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT};
    VkDependencyInfo di = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb};
    vkCmdPipelineBarrier2(cb, &di);
    qsort(cp, (size_t)ncp, sizeof *cp, by_dst);
    VkBufferCopy rs[256];
    for (int i = 0; i < ncp;) {
        int j = i, n = 0;
        while (j < ncp && cp[j].dst == cp[i].dst) {
            rs[n++] = cp[j++].r;
            if (n == 256 || j == ncp || cp[j].dst != cp[i].dst) vkCmdCopyBuffer(cb, st[st_cur].buf, cp[i].dst, (uint32_t)n, rs), n = 0;
        }
        i = j;
    }
    mb = (VkMemoryBarrier2){.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
                            .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT, .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                            .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT};
    vkCmdPipelineBarrier2(cb, &di);
    vkEndCommandBuffer(cb);
    st_frames++;
    if (st_frames % 600 == 0)
        rt_log("vk_ns: the right eye's rows: %.1f KiB a frame copied into the snapshots", st_bytes / 1024.0 / 600), st_bytes = 0;
    return cb;
}

// The value whose submission carried vk_ns_stage_cb's buffer (the staging and the buffer are free once it is done).
void vk_ns_stage_sent(uint64_t fence) {
    for (int i = 0; i < 4; i++)
        if (pcb[i].fence == UINT64_MAX) pcb[i].fence = fence;
    if (st_cur >= 0) st[st_cur].fence = fence;
}
