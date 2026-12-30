// SPDX-License-Identifier: GPL-3.0-or-later
// The game's pictures into OpenXR swapchains, on the "vk present" thread (gfx/nvn/host/gfx_present.c present_image):
// each stereo frame into its eye's swapchain, the others (menus, movies) into the virtual screen's. The copy is
// recorded in the present's own command buffer, after the desktop blit, so it reads the picture in queue order and
// adds no submission; the image is released once that buffer is submitted, and the XR thread's next xrEndFrame shows
// it. Like the Wii port's D3D12 path (openxr_d3d12.cpp: the eye copied on the device and queue OpenXR was given),
// nothing goes through the CPU.
//
// The swapchains take the picture's own size, so a copy (no scaling, no filtering) is enough. The picture holds
// sRGB-encoded bytes in a UNORM image (the desktop blit passes them to an sRGB-nonlinear swapchain unchanged): an
// _SRGB swapchain of the same layout gets those bytes copied as they are and the compositor decodes them. A picture
// in another format (HDR's RGB10A2 or RGBA16F) is blitted into the swapchain's format instead.
#include "vr_int.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "cfg.h"
#include "host.h"
#include "platform/platform.h"
#include "vk.h"

XrSpace vr_xr_app_space(void);

enum { SC_LEFT, SC_RIGHT, SC_SCREEN, SC_N };

typedef struct {
    XrSwapchain sc;
    VkImage img[8];
    void *tex[8];            // D3D11 sessions: the swapchain's textures
    uint32_t n, w, h;
    int64_t format;
    int released;            // an image was released at least once: a layer may show it
    VrFrameRec rec;          // what its last released image was drawn with
    uint64_t at_ns;          // when it was released
} Chain;

static struct {
    PlatMutex lock;          // the chains: held by the XR thread from vr_present_layers to vr_present_layers_done
    Chain ch[SC_N];
    int64_t *formats;
    uint32_t nformats;
    // the frame the present thread is on, and its pending copy
    uint64_t frame;
    int pending;             // a swapchain image is acquired for the current present
    int pending_sc;
    VrFrameRec pending_rec;
    uint64_t last_stereo_ns; // the last stereo picture: within a second, the layers are the eyes
    XrCompositionLayerProjection proj;
    XrCompositionLayerProjectionView views[2];
    XrCompositionLayerQuad quad;
    // the controller's pointer over the virtual screen: a dot where it meets it and a beam, both drawn with one small
    // white disc (D3D11 sessions)
    XrSwapchain dot;
    int dot_tried;
    XrCompositionLayerQuad ptr_q[2];
    volatile int screen_shown;   // the last frame's layer was the virtual screen
    int warned_fmt;
    // the queue of its own (vr_xr_dedicated): the copy is recorded there after the present's submission
    struct {
        int up;
        VkQueue q;
        VkCommandPool pool;
        VkCommandBuffer cb[4];
        VkFence fence[4];
        VkSemaphore tl;      // signalled by the present's submission (vr_present_signal)
        uint64_t value;      // the value the pending copy waits for
        unsigned slot, k;    // k: the pending copy's slot (its command buffer, fence and staging image)
        // The staging images: the present's command buffer (the game's queue, in order with the game's own work on the
        // picture) copies the picture into stage[k]; the session's queue copies stage[k] into the swapchain image. The
        // session's queue never touches the game's picture, which the next frame may already be drawing or moving to
        // another layout (vk: device fault "write invalid at 0" in a race with the picture read across queues).
        VkImage stage[4];
        VkDeviceMemory stage_mem[4];
        uint32_t stage_w, stage_h;
        VkFormat stage_fmt;
    } D;
    struct { VkImage src, dst; VkImageLayout layout; int x, y, w, h, copy; } job;   // the pending copy
    // D3D11 sessions (vr_d3d11.c): the pending picture's bridge slot and the shared fence's value
    int d3d_k;
    uint64_t d3d_val;
    // the in-game menu (F1) open: the window's picture with it goes to the virtual screen (vr_present_record_menu)
    int force_screen;
    int shot_burst;   // vr_present_shot: eye pictures still to save
    volatile uint64_t menu_ns;
    struct { VkImage img; VkDeviceMemory mem; uint32_t w, h; VkFormat f; } M;
} S;

static int ded_up(void) {
    if (S.D.up) return S.D.up > 0;
    S.D.up = -1;
    uint32_t fam, idx;
    VkDevice dev;
    vr_xr_queue_info(&fam, &idx, &dev);
    vkGetDeviceQueue(dev, fam, idx, &S.D.q);
    VkCommandPoolCreateInfo pi = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                                  .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, .queueFamilyIndex = fam};
    if (vkCreateCommandPool(dev, &pi, NULL, &S.D.pool) != VK_SUCCESS) return 0;
    VkCommandBufferAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = S.D.pool,
                                      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 4};
    if (vkAllocateCommandBuffers(dev, &ai, S.D.cb) != VK_SUCCESS) return 0;
    for (int i = 0; i < 4; i++) {
        VkFenceCreateInfo fi = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, .flags = VK_FENCE_CREATE_SIGNALED_BIT};
        if (vkCreateFence(dev, &fi, NULL, &S.D.fence[i]) != VK_SUCCESS) return 0;
    }
    VkSemaphoreTypeCreateInfo ti = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
                                    .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE};
    VkSemaphoreCreateInfo si = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, .pNext = &ti};
    if (vkCreateSemaphore(dev, &si, NULL, &S.D.tl) != VK_SUCCESS) return 0;
    S.D.up = 1;
    rt_log("vr: eye copies on the session's own queue");
    return 1;
}

// Under the present thread: the staging images for w x h of format f (again when either changed, once every copy
// that read the old ones has finished).
static int stage_ensure(uint32_t w, uint32_t h, VkFormat f) {
    if (S.D.stage[0] && S.D.stage_w == w && S.D.stage_h == h && S.D.stage_fmt == f) return 1;
    uint32_t fam, idx;
    VkDevice dev;
    vr_xr_queue_info(&fam, &idx, &dev);
    vkWaitForFences(dev, 4, S.D.fence, VK_TRUE, 2000000000ull);
    for (int i = 0; i < 4; i++) {
        if (S.D.stage[i]) vkDestroyImage(dev, S.D.stage[i], NULL), S.D.stage[i] = VK_NULL_HANDLE;
        if (S.D.stage_mem[i]) vkFreeMemory(dev, S.D.stage_mem[i], NULL), S.D.stage_mem[i] = VK_NULL_HANDLE;
    }
    const VkPhysicalDeviceMemoryProperties *mp = &vk_ctx()->mem_props;
    for (int i = 0; i < 4; i++) {
        VkImageCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D, .format = f,
                                .extent = {w, h, 1}, .mipLevels = 1, .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_1_BIT,
                                .tiling = VK_IMAGE_TILING_OPTIMAL,
                                .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                .sharingMode = VK_SHARING_MODE_EXCLUSIVE, .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED};
        if (vkCreateImage(dev, &ci, NULL, &S.D.stage[i]) != VK_SUCCESS) goto fail;
        VkMemoryRequirements mr;
        vkGetImageMemoryRequirements(dev, S.D.stage[i], &mr);
        uint32_t type = UINT32_MAX;
        for (uint32_t t = 0; t < mp->memoryTypeCount && type == UINT32_MAX; t++)
            if ((mr.memoryTypeBits >> t & 1) && (mp->memoryTypes[t].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
                type = t;
        if (type == UINT32_MAX) goto fail;
        VkMemoryAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr.size,
                                   .memoryTypeIndex = type};
        if (vkAllocateMemory(dev, &ai, NULL, &S.D.stage_mem[i]) != VK_SUCCESS) goto fail;
        if (vkBindImageMemory(dev, S.D.stage[i], S.D.stage_mem[i], 0) != VK_SUCCESS) goto fail;
    }
    S.D.stage_w = w, S.D.stage_h = h, S.D.stage_fmt = f;
    rt_log("vr: staging images %ux%u, format %d", w, h, (int)f);
    return 1;
fail:
    rt_log("vr: cannot make the staging images %ux%u", w, h);
    for (int i = 0; i < 4; i++) {
        if (S.D.stage[i]) vkDestroyImage(dev, S.D.stage[i], NULL), S.D.stage[i] = VK_NULL_HANDLE;
        if (S.D.stage_mem[i]) vkFreeMemory(dev, S.D.stage_mem[i], NULL), S.D.stage_mem[i] = VK_NULL_HANDLE;
    }
    S.D.stage_w = 0;
    return 0;
}

static void formats_load(void) {
    if (S.formats) return;
    uint32_t n = 0;
    vr_fn.EnumerateSwapchainFormats(vr_xr.session, 0, &n, NULL);
    S.formats = calloc(n ? n : 1, sizeof *S.formats);
    vr_fn.EnumerateSwapchainFormats(vr_xr.session, n, &n, S.formats);
    S.nformats = n;
}

static int fmt_ok(int64_t f) {
    for (uint32_t i = 0; i < S.nformats; i++)
        if (S.formats[i] == f) return 1;
    return 0;
}

// The swapchain format for a picture of format src, and whether a plain copy moves it (same texel layout).
static int64_t pick_format(VkFormat src, int *copy) {
    formats_load();
    if (vr_d3d_mode()) {   // DXGI: R8G8B8A8_UNORM_SRGB (29), the bridge's R8G8B8A8_UNORM bytes read as sRGB
        *copy = 1;
        if (fmt_ok(29)) return 29;
        if (!S.warned_fmt++) rt_log("vr: the runtime offers no DXGI R8G8B8A8_UNORM_SRGB swapchain; using R8G8B8A8_UNORM");
        return 28;
    }
    VkFormat same = src == VK_FORMAT_R8G8B8A8_UNORM ? VK_FORMAT_R8G8B8A8_SRGB
                    : src == VK_FORMAT_B8G8R8A8_UNORM ? VK_FORMAT_B8G8R8A8_SRGB
                                                      : src;
    if (fmt_ok(same)) return *copy = 1, same;
    if (fmt_ok(src)) return *copy = 1, src;
    static const VkFormat fallback[] = {VK_FORMAT_R8G8B8A8_SRGB, VK_FORMAT_B8G8R8A8_SRGB, VK_FORMAT_R16G16B16A16_SFLOAT,
                                        VK_FORMAT_R8G8B8A8_UNORM};
    for (unsigned i = 0; i < sizeof fallback / sizeof *fallback; i++)
        if (fmt_ok(fallback[i])) {
            if (!S.warned_fmt++)
                rt_log("vr: the picture's format %d has no matching swapchain format; blitting into %d (turn HDR off "
                       "for VR)", (int)src, (int)fallback[i]);
            return *copy = 0, fallback[i];
        }
    return *copy = 0, S.nformats ? S.formats[0] : VK_FORMAT_R8G8B8A8_SRGB;
}

// Every swapchain call that may touch the session's queue runs under its lock: a Vulkan runtime may submit there while
// it makes, lists or destroys images (VDXR: device faults "write invalid at 0" when the eyes' swapchains were made at
// the race's start while the XR thread was in xrEndFrame).
static void chain_destroy(Chain *c) {
    if (c->sc) {
        vr_xr_queue_lock();
        vr_fn.DestroySwapchain(c->sc);
        vr_xr_queue_unlock();
    }
    memset(c, 0, sizeof *c);
}

// Under S.lock: the chain made for w x h of format f (again when either changed).
static int chain_ensure(Chain *c, uint32_t w, uint32_t h, int64_t f) {
    if (c->sc && c->w == w && c->h == h && c->format == f) return 1;
    chain_destroy(c);
    XrSwapchainCreateInfo ci = {.type = XR_TYPE_SWAPCHAIN_CREATE_INFO,
                                .usageFlags = XR_SWAPCHAIN_USAGE_TRANSFER_DST_BIT | XR_SWAPCHAIN_USAGE_COLOR_ATTACHMENT_BIT |
                                              XR_SWAPCHAIN_USAGE_SAMPLED_BIT,
                                .format = f, .sampleCount = 1, .width = w, .height = h, .faceCount = 1, .arraySize = 1,
                                .mipCount = 1};
    vr_xr_queue_lock();
    XrResult r = vr_fn.CreateSwapchain(vr_xr.session, &ci, &c->sc);
    vr_xr_queue_unlock();
    if (XR_FAILED(r)) {
        rt_log("vr: xrCreateSwapchain %ux%u format %lld failed: %s", w, h, (long long)f, vr_xr_result(r));
        c->sc = XR_NULL_HANDLE;
        return 0;
    }
    uint32_t n = 0;
#ifdef _WIN32
    if (vr_d3d_mode()) {
        XrSwapchainImageD3D11KHR dm[8];
        for (int i = 0; i < 8; i++) dm[i] = (XrSwapchainImageD3D11KHR){.type = XR_TYPE_SWAPCHAIN_IMAGE_D3D11_KHR};
        vr_xr_queue_lock();
        r = vr_fn.EnumerateSwapchainImages(c->sc, 8, &n, (XrSwapchainImageBaseHeader *)dm);
        vr_xr_queue_unlock();
        for (uint32_t i = 0; XR_SUCCEEDED(r) && i < n; i++) c->tex[i] = dm[i].texture;
    } else
#endif
    {
        XrSwapchainImageVulkan2KHR im[8];
        for (int i = 0; i < 8; i++) im[i] = (XrSwapchainImageVulkan2KHR){.type = XR_TYPE_SWAPCHAIN_IMAGE_VULKAN2_KHR};
        vr_xr_queue_lock();
        r = vr_fn.EnumerateSwapchainImages(c->sc, 8, &n, (XrSwapchainImageBaseHeader *)im);
        vr_xr_queue_unlock();
        for (uint32_t i = 0; XR_SUCCEEDED(r) && i < n; i++) c->img[i] = im[i].image;
    }
    if (XR_FAILED(r) || !n) {
        rt_log("vr: xrEnumerateSwapchainImages failed: %s", vr_xr_result(r));
        chain_destroy(c);
        return 0;
    }
    c->n = n, c->w = w, c->h = h, c->format = f;
    rt_log("vr: swapchain %ux%u, format %lld, %u images", w, h, (long long)f, n);
    return 1;
}

static void barrier(VkCommandBuffer cb, VkImage img, VkImageLayout from, VkImageLayout to, VkPipelineStageFlags2 ss,
                    VkAccessFlags2 sa, VkPipelineStageFlags2 ds, VkAccessFlags2 da) {
    VkImageMemoryBarrier2 b = {.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2, .srcStageMask = ss, .srcAccessMask = sa,
                               .dstStageMask = ds, .dstAccessMask = da, .oldLayout = from, .newLayout = to,
                               .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                               .image = img, .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    VkDependencyInfo di = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &b};
    vkCmdPipelineBarrier2(cb, &di);
}

static void record_copy(VkCommandBuffer cb, VkImage src, VkImage dst, VkImageLayout layout, int x, int y, int w, int h,
                        int copy);

void vr_present_begin(uint64_t frame) {
    S.frame = frame;
}

static unsigned dbg_lost[6];
void vr_present_record(VkCommandBuffer cb, VkImage src, VkImageLayout layout, VkFormat fmt, int x, int y, int w, int h) {
    if (!vr_active() || !vr_xr.running || !src || w <= 0 || h <= 0 || S.pending) {
        dbg_lost[S.pending ? 0 : 1]++;
        return;
    }
    static int noimg = -1;   // MKW_VR_NOCOPY=3 (a test): no swapchain at all, the session runs with no layer
    if (noimg < 0) noimg = rt_knob("VR_NOCOPY", "0") == 3;
    if (noimg) return;
    VrFrameRec rec = {0};
    if (!vr_frame_take(S.frame, &rec) || S.force_screen) rec.stereo = 0;
    int sc = rec.stereo ? (rec.eye ? SC_RIGHT : SC_LEFT) : SC_SCREEN;
    static unsigned cnt[SC_N + 1], ncall;
    cnt[sc]++;
    if (++ncall % 300 == 0) {
        rt_log("vr: pictures over 300 presents: left %u, right %u, screen %u (lost: pending %u, inactive %u, no bridge slot %u left %u right, left without its right %u)",
               cnt[0], cnt[1], cnt[2], dbg_lost[0], dbg_lost[1], dbg_lost[2], dbg_lost[3], dbg_lost[4]);
        memset(dbg_lost, 0, sizeof dbg_lost);
        memset(cnt, 0, sizeof cnt);
    }
    int copy = 0;
    int64_t f = pick_format(fmt, &copy);
    plat_mutex_lock(&S.lock);
    Chain *c = &S.ch[sc];
    // the three chains together at the first picture of a size, not the eyes' at the race's start
    for (int i = 0; i < SC_N; i++)
        if (i != sc) chain_ensure(&S.ch[i], (uint32_t)w, (uint32_t)h, f);
    int ok = chain_ensure(c, (uint32_t)w, (uint32_t)h, f);
    XrSwapchain xs = c->sc;
    VkImage dst = VK_NULL_HANDLE;
    plat_mutex_unlock(&S.lock);
    if (!ok) return;
    if (vr_d3d_mode()) {   // into a bridge texture here; D3D11 copies it into the swapchain after the submission
        VkImage bi;
        int k = vr_d3d_slot((uint32_t)w, (uint32_t)h, &bi);
        if (k < 0) {
            dbg_lost[2 + (sc == SC_RIGHT)]++;
            return;
        }
        S.d3d_val = vr_d3d_record(cb, k, src, layout, fmt, x, y, w, h);
        S.d3d_k = k;
        S.pending = 1, S.pending_sc = sc, S.pending_rec = rec;
        return;
    }
    uint32_t idx = 0;
    XrSwapchainImageAcquireInfo ai = {.type = XR_TYPE_SWAPCHAIN_IMAGE_ACQUIRE_INFO};
    vr_xr_queue_lock();
    XrResult r = vr_fn.AcquireSwapchainImage(xs, &ai, &idx);
    vr_xr_queue_unlock();
    if (XR_FAILED(r)) {
        rt_log("vr: xrAcquireSwapchainImage failed: %s", vr_xr_result(r));
        return;
    }
    XrSwapchainImageWaitInfo wi = {.type = XR_TYPE_SWAPCHAIN_IMAGE_WAIT_INFO, .timeout = 100000000};   // 100 ms
    vr_xr_queue_lock();
    r = vr_fn.WaitSwapchainImage(xs, &wi);
    vr_xr_queue_unlock();
    if (r != XR_SUCCESS) {   // XR_TIMEOUT_EXPIRED too: the image must still be released (below, with nothing drawn)
        rt_log("vr: xrWaitSwapchainImage: %s", vr_xr_result(r));
        S.pending = 1, S.pending_sc = sc, S.pending_rec = rec;
        S.pending_rec.stereo = -1;   // released without a new picture
        return;
    }
    dst = c->img[idx];
    static int nowork = -1;   // MKW_VR_NOCOPY=2 (a test): images acquired and released, no GPU work of ours on them
    if (nowork < 0) nowork = rt_knob("VR_NOCOPY", "0") == 2;
    if (nowork) {
        S.pending = 1, S.pending_sc = sc, S.pending_rec = rec;
        return;
    }
    if (vr_xr_dedicated() && ded_up() && stage_ensure((uint32_t)w, (uint32_t)h, fmt)) {
        // the picture into a staging image here, in the game's queue order; stage -> swapchain on the session's queue
        // once the present is submitted (submit_dedicated)
        uint32_t fam, qi;
        VkDevice dev;
        vr_xr_queue_info(&fam, &qi, &dev);
        unsigned k = S.D.slot++ % 4;
        vkWaitForFences(dev, 1, &S.D.fence[k], VK_TRUE, 1000000000ull);   // the copy that last read stage[k]
        VkImage st = S.D.stage[k];
        barrier(cb, src, layout, layout, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
                VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
        barrier(cb, st, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0,
                VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
        VkImageCopy rg = {.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .srcOffset = {x, y, 0},
                          .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .extent = {(uint32_t)w, (uint32_t)h, 1}};
        vkCmdCopyImage(cb, src, layout, st, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &rg);
        barrier(cb, st, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                VK_ACCESS_2_MEMORY_READ_BIT);
        barrier(cb, src, layout, layout, VK_PIPELINE_STAGE_2_TRANSFER_BIT, 0, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0);
        S.D.k = k;
        S.job = (typeof(S.job)){st, dst, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, 0, 0, w, h, copy};
        S.D.value++;
        S.pending = 1, S.pending_sc = sc, S.pending_rec = rec;
        return;
    }
    record_copy(cb, src, dst, layout, x, y, w, h, copy);
    S.pending = 1, S.pending_sc = sc, S.pending_rec = rec;
}

static void record_copy(VkCommandBuffer cb, VkImage src, VkImage dst, VkImageLayout layout, int x, int y, int w, int h,
                        int copy) {
    // the picture: earlier writes visible to the copy (GENERAL images stay GENERAL, as the desktop blit leaves them)
    barrier(cb, src, layout, layout, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_MEMORY_READ_BIT,
            VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
    barrier(cb, dst, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0,
            VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
    static int nocopy = -1;   // MKW_VR_NOCOPY=1 (a test): the swapchain image gets the barriers and no picture
    if (nocopy < 0) nocopy = rt_knob("VR_NOCOPY", "0");
    if (nocopy) {
    } else if (copy) {
        VkImageCopy rg = {.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .srcOffset = {x, y, 0},
                          .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .extent = {(uint32_t)w, (uint32_t)h, 1}};
        vkCmdCopyImage(cb, src, layout, dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &rg);
    } else {
        VkImageBlit rg = {.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .srcOffsets = {{x, y, 0}, {x + w, y + h, 1}},
                          .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .dstOffsets = {{0, 0, 0}, {w, h, 1}}};
        vkCmdBlitImage(cb, src, layout, dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &rg, VK_FILTER_NEAREST);
    }
    // the compositor reads it as a colour attachment's image (the layout OpenXR's Vulkan binding hands images back in)
    barrier(cb, dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
            VK_ACCESS_2_MEMORY_READ_BIT);
    // later writes of the picture wait for this read
    barrier(cb, src, layout, layout, VK_PIPELINE_STAGE_2_TRANSFER_BIT, 0, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0);
}

int vr_present_signal(VkSemaphoreSubmitInfo *out) {
    if (S.pending && vr_d3d_mode()) {
        *out = (VkSemaphoreSubmitInfo){.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, .semaphore = vr_d3d_semaphore(),
                                       .value = S.d3d_val, .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT};
        return 1;
    }
    if (!S.pending || S.D.up <= 0 || !S.job.dst) return 0;
    *out = (VkSemaphoreSubmitInfo){.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, .semaphore = S.D.tl,
                                   .value = S.D.value, .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT};
    return 1;
}

// The pending copy on the session's own queue, after the present's submission signalled S.D.value.
static int submit_dedicated(void) {
    uint32_t fam, idx;
    VkDevice dev;
    vr_xr_queue_info(&fam, &idx, &dev);
    unsigned k = S.D.k;   // vr_present_record waited for its fence
    vkResetFences(dev, 1, &S.D.fence[k]);
    VkCommandBuffer cb = S.D.cb[k];
    vkResetCommandBuffer(cb, 0);
    VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                   .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    vkBeginCommandBuffer(cb, &bi);
    record_copy(cb, S.job.src, S.job.dst, S.job.layout, S.job.x, S.job.y, S.job.w, S.job.h, S.job.copy);
    vkEndCommandBuffer(cb);
    VkSemaphoreSubmitInfo wait = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, .semaphore = S.D.tl,
                                  .value = S.D.value, .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT};
    VkCommandBufferSubmitInfo cbi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .commandBuffer = cb};
    VkSubmitInfo2 si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2, .waitSemaphoreInfoCount = 1, .pWaitSemaphoreInfos = &wait,
                        .commandBufferInfoCount = 1, .pCommandBufferInfos = &cbi};
    vr_xr_queue_lock();
    VkResult r = vkQueueSubmit2(S.D.q, 1, &si, S.D.fence[k]);
    vr_xr_queue_unlock();
    if (r != VK_SUCCESS) rt_log("vr: eye copy submit failed (%d)", (int)r);
    return r == VK_SUCCESS;
}

// D3D11 sessions: a picture in a bridge slot, to go into its swapchain
typedef struct { int sc, k; uint64_t val; VrFrameRec rec; } D3dPic;

// The bridge slot into an acquired swapchain image, on D3D11's queue after the shared fence. Under S.lock.
static void d3d_deliver(const D3dPic *p) {
    Chain *c = &S.ch[p->sc];
    if (!c->sc) return;
    uint32_t idx = 0;
    XrSwapchainImageAcquireInfo ai = {.type = XR_TYPE_SWAPCHAIN_IMAGE_ACQUIRE_INFO};
    XrSwapchainImageWaitInfo wi = {.type = XR_TYPE_SWAPCHAIN_IMAGE_WAIT_INFO, .timeout = 100000000};   // 100 ms
    XrSwapchainImageReleaseInfo ri = {.type = XR_TYPE_SWAPCHAIN_IMAGE_RELEASE_INFO};
    vr_xr_queue_lock();
    XrResult r = vr_fn.AcquireSwapchainImage(c->sc, &ai, &idx);
    XrResult rw = XR_SUCCEEDED(r) ? vr_fn.WaitSwapchainImage(c->sc, &wi) : r;
    if (rw == XR_SUCCESS) vr_d3d_copy(c->tex[idx], p->k, p->val);
    // MKW_VR_SHOTS=<from>:<count> (a test, tools/vr_doubles.py): from the from-th stereo picture on, count of them
    // saved with the pose and field of view they were drawn for, to measure double vision without the player
    {
        static int from = -2, count, stride = 1;   // <from>:<count>[:<every how many>]
        static unsigned nst;
        if (from == -2) {
            const char *e = cfg_get("MKW_VR_SHOTS");
            from = e && sscanf(e, "%d:%d:%d", &from, &count, &stride) >= 2 ? from : -1;
            if (stride < 1) stride = 1;
            if (from >= 0) plat_file_mkdir_p("vrshots");
        }
        // vr_present_shot (both stick clicks in a race, vr_input.c): the next stereo frame's eyes, from the headset
        static unsigned burst_set, nlive;
        static int live_at = -1;   // MKW_VR_LIVE_SHOT=<stereo picture> (a test): as if both sticks were clicked then
        if (live_at < 0) live_at = cfg_get("MKW_VR_LIVE_SHOT") ? atoi(cfg_get("MKW_VR_LIVE_SHOT")) : 0;
        if (p->rec.stereo && live_at && ++nlive == (unsigned)live_at) vr_present_shot();
        int burst = 0;
        if (p->rec.stereo && rw == XR_SUCCESS && __atomic_load_n(&S.shot_burst, __ATOMIC_ACQUIRE) > 0) {
            if (__atomic_fetch_sub(&S.shot_burst, 1, __ATOMIC_ACQ_REL) == 4) burst_set++, plat_file_mkdir_p("vrshots");
            burst = 1;
            char path[64];
            snprintf(path, sizeof path, "vrshots/live%02u_%u_%c.png", burst_set, 4 - S.shot_burst, p->rec.eye ? 'R' : 'L');
            vr_d3d_capture(p->k, p->val, path);
            const VrFrameRec *q = &p->rec;
            rt_log("vr: a picture from the headset: %s (frame %llu, eye %d, head %.3f %.3f %.3f quat %.4f %.4f %.4f %.4f)", path,
                   (unsigned long long)(q->frame & ~VR_FRAME_EYE2), q->eye, q->pose.position.x, q->pose.position.y,
                   q->pose.position.z, q->pose.orientation.x, q->pose.orientation.y, q->pose.orientation.z,
                   q->pose.orientation.w);
        }
        if (!burst && from >= 0 && p->rec.stereo && rw == XR_SUCCESS) {
            unsigned i = nst++;
            extern void vr_cam_scan_arm(void);
            if (i + 3 == (unsigned)from) vr_cam_scan_arm();
            if (i >= (unsigned)from && i < (unsigned)(from + count * stride) && (i - from) % stride < 3) {   // (three: a whole frame of either eye order)
                char path[64];
                snprintf(path, sizeof path, "vrshots/s%04u_%c.png", i, p->rec.eye ? 'R' : 'L');
                vr_d3d_capture(p->k, p->val, path);
                const VrFrameRec *q = &p->rec;
                rt_log("vrshot %s frame %llu", path, (unsigned long long)(q->frame & ~VR_FRAME_EYE2));
                rt_log("vrshot %s eye %d pos %.5f %.5f %.5f quat %.6f %.6f %.6f %.6f fov %.6f %.6f %.6f %.6f", path, q->eye,
                       q->pose.position.x, q->pose.position.y, q->pose.position.z, q->pose.orientation.x,
                       q->pose.orientation.y, q->pose.orientation.z, q->pose.orientation.w, q->fov.angleLeft,
                       q->fov.angleRight, q->fov.angleUp, q->fov.angleDown);
                rt_log("vrshot %s view %.6f %.6f %.6f %.4f %.6f %.6f %.6f %.4f %.6f %.6f %.6f %.4f", path, q->view[0], q->view[1],
                       q->view[2], q->view[3], q->view[4], q->view[5], q->view[6], q->view[7], q->view[8], q->view[9],
                       q->view[10], q->view[11]);
            }
        }
    }
    XrResult rr = XR_SUCCEEDED(r) ? vr_fn.ReleaseSwapchainImage(c->sc, &ri) : r;
    vr_xr_queue_unlock();
    if (rw == XR_SUCCESS && XR_SUCCEEDED(rr)) {
        c->released = 1;
        c->rec = p->rec;
        c->at_ns = kern_now_ns();
        if (p->rec.stereo) S.last_stereo_ns = c->at_ns;
    } else {
        static int warned;
        if (warned++ < 10)
            rt_log("vr: swapchain image: acquire %s, wait %s, release %s", vr_xr_result(r), vr_xr_result(rw), vr_xr_result(rr));
    }
}

void vr_present_shot(void) { __atomic_store_n(&S.shot_burst, 4, __ATOMIC_RELEASE); }

// Native stereo: a frame's left eye waits for its right eye, and both go into their swapchains together, under S.lock
// (the XR thread holds it from vr_present_layers to xrEndFrame): released one at a time, the headset showed the eyes
// from two game frames at a quarter of its frames (the right eye's copy comes a little after the left's), the time
// between them doubling what moves again.
static D3dPic held_l;
static int held_on;
static void d3d_submitted(int ok) {
    if (!ok) return;
    D3dPic p = {S.pending_sc, S.d3d_k, S.d3d_val, S.pending_rec};
    int left = vr_native_stereo() && p.rec.stereo > 0 && p.rec.eye == 0 && p.sc == SC_LEFT;
    plat_mutex_lock(&S.lock);
    // A left eye followed by the next frame's left: its right eye never came (a drain in the frame left it one-eyed,
    // about one race frame in 60). Shown alone, the left eye ran a frame ahead of the right one: the left eye seemed
    // to jump. Dropped, both eyes keep the last pair a frame longer. MKW_VR_NS_LONE_LEFT=1 (a test): shown alone
    static int lone = -1;
    if (lone < 0) lone = rt_knob("VR_NS_LONE_LEFT", "0");
    if (held_on && left && !lone) dbg_lost[4]++, held_on = 0;
    if (held_on) d3d_deliver(&held_l), held_on = 0;   // with its right eye, or alone before a screen picture
    if (left) held_l = p, held_on = 1;
    else d3d_deliver(&p);
    plat_mutex_unlock(&S.lock);
}

void vr_present_submitted(int ok) {
    if (!S.pending) return;
    S.pending = 0;
    if (vr_d3d_mode()) {
        d3d_submitted(ok);
        return;
    }
    if (S.job.dst) {   // the dedicated queue: the copy, waiting for the present's signal (none when it failed)
        if (ok) ok = submit_dedicated();
        S.job.dst = VK_NULL_HANDLE;
    }
    plat_mutex_lock(&S.lock);
    Chain *c = &S.ch[S.pending_sc];
    XrSwapchainImageReleaseInfo ri = {.type = XR_TYPE_SWAPCHAIN_IMAGE_RELEASE_INFO};
    vr_xr_queue_lock();
    XrResult r = c->sc ? vr_fn.ReleaseSwapchainImage(c->sc, &ri) : XR_ERROR_HANDLE_INVALID;
    vr_xr_queue_unlock();
    if (XR_SUCCEEDED(r) && ok && S.pending_rec.stereo >= 0) {
        c->released = 1;
        c->rec = S.pending_rec;
        c->at_ns = kern_now_ns();
        if (S.pending_rec.stereo) S.last_stereo_ns = c->at_ns;
    } else if (XR_FAILED(r)) rt_log("vr: xrReleaseSwapchainImage failed: %s", vr_xr_result(r));
    plat_mutex_unlock(&S.lock);
}

// The in-game menu (F1, ui/menu) open: the present path's swapchain image (the picture with the menu drawn over it,
// TRANSFER_SRC_OPTIMAL) scaled from its rectangle x, y, w, h into an image of the picture's size and format (the chains
// keep their size), which goes to the virtual screen in place of this frame's eye; the layers show the screen while
// it lasts. Present thread, in place of vr_present_record.
void vr_present_record_menu(VkCommandBuffer cb, VkImage swap, int x, int y, int w, int h, VkFormat fmt, int pw, int ph) {
    if (!vr_active() || !vr_xr.running || !swap || w <= 0 || h <= 0 || pw <= 0 || ph <= 0 || S.pending) return;
    VkCtx *c = vk_ctx();
    if (!c) return;
    if (!S.M.img || S.M.w != (uint32_t)pw || S.M.h != (uint32_t)ph || S.M.f != fmt) {
        vkDeviceWaitIdle(c->device);   // rare: the menu's first frame, a new picture size
        if (S.M.img) vkDestroyImage(c->device, S.M.img, NULL), S.M.img = VK_NULL_HANDLE;
        if (S.M.mem) vkFreeMemory(c->device, S.M.mem, NULL), S.M.mem = VK_NULL_HANDLE;
        VkImageCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D, .format = fmt,
                                .extent = {(uint32_t)pw, (uint32_t)ph, 1}, .mipLevels = 1, .arrayLayers = 1,
                                .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
                                .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                .sharingMode = VK_SHARING_MODE_EXCLUSIVE, .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED};
        if (vkCreateImage(c->device, &ci, NULL, &S.M.img) != VK_SUCCESS) return;
        VkMemoryRequirements mr;
        vkGetImageMemoryRequirements(c->device, S.M.img, &mr);
        uint32_t type = UINT32_MAX;
        for (uint32_t t = 0; t < c->mem_props.memoryTypeCount && type == UINT32_MAX; t++)
            if ((mr.memoryTypeBits >> t & 1) && (c->mem_props.memoryTypes[t].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
                type = t;
        VkMemoryAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr.size, .memoryTypeIndex = type};
        if (type == UINT32_MAX || vkAllocateMemory(c->device, &ai, NULL, &S.M.mem) != VK_SUCCESS ||
            vkBindImageMemory(c->device, S.M.img, S.M.mem, 0) != VK_SUCCESS) {
            vkDestroyImage(c->device, S.M.img, NULL), S.M.img = VK_NULL_HANDLE;
            if (S.M.mem) vkFreeMemory(c->device, S.M.mem, NULL), S.M.mem = VK_NULL_HANDLE;
            rt_log("vr: the menu's picture %dx%d could not be made", pw, ph);
            return;
        }
        S.M.w = (uint32_t)pw, S.M.h = (uint32_t)ph, S.M.f = fmt;
        rt_log("vr: the in-game menu goes to the virtual screen (%dx%d)", pw, ph);
    }
    barrier(cb, S.M.img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0,
            VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
    VkImageBlit rg = {.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .srcOffsets = {{x, y, 0}, {x + w, y + h, 1}},
                      .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .dstOffsets = {{0, 0, 0}, {pw, ph, 1}}};
    vkCmdBlitImage(cb, swap, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, S.M.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &rg,
                   VK_FILTER_LINEAR);
    barrier(cb, S.M.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
            VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
    S.force_screen = 1;
    vr_present_record(cb, S.M.img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, fmt, 0, 0, pw, ph);
    S.force_screen = 0;
    S.menu_ns = kern_now_ns();
}

// Native stereo (vk_backend.c, MKW_VR_NATIVE_STEREO): the right eye's picture of a frame, drawn by the frame's second
// replay, goes to its swapchain alone: no desktop blit and no flip, a command buffer of its own on the game's queue
// (after the second replay's work in queue order). Present thread, after vr_present_begin.
void vr_present_eye_only(VkImage src, VkFormat fmt, int w, int h, const int crop[4]) {
    static VkCommandPool pool;
    static VkCommandBuffer cbs[4];
    static VkFence fences[4];
    static unsigned slot;
    static int up;
    VkCtx *c = vk_ctx();
    if (!c || !src || kern_now_ns() - S.menu_ns < 300000000ull) return;   // the menu on the screen: no eyes
    if (!up) {
        up = -1;
        VkCommandPoolCreateInfo pi = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                                      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, .queueFamilyIndex = c->gfx_family};
        VkCommandBufferAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                                          .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 4};
        if (vkCreateCommandPool(c->device, &pi, NULL, &pool) != VK_SUCCESS) return;
        ai.commandPool = pool;
        if (vkAllocateCommandBuffers(c->device, &ai, cbs) != VK_SUCCESS) return;
        for (int i = 0; i < 4; i++) {
            VkFenceCreateInfo fi = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, .flags = VK_FENCE_CREATE_SIGNALED_BIT};
            if (vkCreateFence(c->device, &fi, NULL, &fences[i]) != VK_SUCCESS) return;
        }
        up = 1;
    }
    if (up < 0) return;
    int x = 0, y = 0, cw = w, ch = h;
    if (crop && crop[2] > 0 && crop[3] > 0) x = crop[0], y = crop[1], cw = crop[2], ch = crop[3];
    if (x < 0) x = 0;
    if (y < 0) y = 0;
    if (x + cw > w) cw = w - x;
    if (y + ch > h) ch = h - y;
    unsigned k = slot++ % 4;
    vkWaitForFences(c->device, 1, &fences[k], VK_TRUE, 1000000000ull);
    vkResetFences(c->device, 1, &fences[k]);
    VkCommandBuffer cb = cbs[k];
    vkResetCommandBuffer(cb, 0);
    VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                   .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    vkBeginCommandBuffer(cb, &bi);
    vr_present_record(cb, src, VK_IMAGE_LAYOUT_GENERAL, fmt, x, y, cw, ch);
    vkEndCommandBuffer(cb);
    VkSemaphoreSubmitInfo sig;
    uint32_t nsig = (uint32_t)vr_present_signal(&sig);
    VkCommandBufferSubmitInfo cbi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .commandBuffer = cb};
    VkSubmitInfo2 si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2, .commandBufferInfoCount = 1, .pCommandBufferInfos = &cbi,
                        .signalSemaphoreInfoCount = nsig, .pSignalSemaphoreInfos = nsig ? &sig : NULL};
    vk_queue_lock();
    VkResult r = vkQueueSubmit2(c->gfx_queue, 1, &si, fences[k]);
    vk_queue_unlock();
    if (r != VK_SUCCESS) rt_log("vr: right eye copy submit failed (%d)", (int)r);
    vr_present_submitted(r == VK_SUCCESS);
}

// The virtual screen: the picture on a quad in front of the recentred head, at MKW_VR_SCREEN_DISTANCE, as wide as
// MKW_VR_SCREEN_WIDTH, its height by the picture's aspect (the Wii port's hud_virtual_screen / flat_screen).
static int screen_layer(const XrCompositionLayerBaseHeader **out) {
    Chain *c = &S.ch[SC_SCREEN];
    if (!c->sc || !c->released) return 0;
    float wm = vr_cfg.screen_width, hm = wm * (float)c->h / (float)c->w;
    S.quad = (XrCompositionLayerQuad){.type = XR_TYPE_COMPOSITION_LAYER_QUAD, .space = vr_xr_app_space(),
                                      .eyeVisibility = XR_EYE_VISIBILITY_BOTH,
                                      .subImage = {c->sc, {{0, 0}, {(int32_t)c->w, (int32_t)c->h}}, 0},
                                      .pose = {{0, 0, 0, 1}, {0, 0, -vr_cfg.screen_distance}}, .size = {wm, hm}};
    *out = (const XrCompositionLayerBaseHeader *)&S.quad;
    return 1;
}

int vr_present_screen_shown(void) { return S.screen_shown; }

void vr_present_screen_rect(float *distance, float *width, float *height) {
    const Chain *c = &S.ch[SC_SCREEN];
    *distance = vr_cfg.screen_distance, *width = vr_cfg.screen_width;
    *height = vr_cfg.screen_width * (c->w ? (float)c->h / (float)c->w : 9.0f / 16.0f);
}

// Under S.lock: the disc's swapchain, made and filled once (64x64, white, premultiplied alpha, soft edge).
static int dot_ensure(void) {
#ifdef _WIN32
    if (S.dot) return 1;
    if (S.dot_tried || !vr_d3d_mode()) return 0;
    S.dot_tried = 1;
    enum { N = 64 };
    int64_t f = fmt_ok(29) ? 29 : 28;   // DXGI R8G8B8A8_UNORM(_SRGB)
    XrSwapchainCreateInfo ci = {.type = XR_TYPE_SWAPCHAIN_CREATE_INFO,
                                .usageFlags = XR_SWAPCHAIN_USAGE_TRANSFER_DST_BIT | XR_SWAPCHAIN_USAGE_SAMPLED_BIT,
                                .format = f, .sampleCount = 1, .width = N, .height = N, .faceCount = 1, .arraySize = 1,
                                .mipCount = 1};
    XrSwapchainImageD3D11KHR dm[8];
    for (int i = 0; i < 8; i++) dm[i] = (XrSwapchainImageD3D11KHR){.type = XR_TYPE_SWAPCHAIN_IMAGE_D3D11_KHR};
    static uint8_t px[N * N * 4];
    for (int y = 0; y < N; y++)
        for (int x = 0; x < N; x++) {
            float dx = (x + 0.5f) / N * 2 - 1, dy = (y + 0.5f) / N * 2 - 1, r = sqrtf(dx * dx + dy * dy);
            float a = fminf(1, fmaxf(0, (1 - r) * 6));
            uint8_t v = (uint8_t)lrintf(255 * (f == 29 ? powf(a, 1 / 2.2f) : a));
            uint8_t *p = &px[(y * N + x) * 4];
            p[0] = p[1] = p[2] = v, p[3] = (uint8_t)lrintf(255 * a);
        }
    uint32_t n = 0, idx = 0;
    XrSwapchainImageAcquireInfo ai = {.type = XR_TYPE_SWAPCHAIN_IMAGE_ACQUIRE_INFO};
    XrSwapchainImageWaitInfo wi = {.type = XR_TYPE_SWAPCHAIN_IMAGE_WAIT_INFO, .timeout = 100000000};
    XrSwapchainImageReleaseInfo ri = {.type = XR_TYPE_SWAPCHAIN_IMAGE_RELEASE_INFO};
    vr_xr_queue_lock();
    XrResult r = vr_fn.CreateSwapchain(vr_xr.session, &ci, &S.dot);
    if (XR_SUCCEEDED(r)) r = vr_fn.EnumerateSwapchainImages(S.dot, 8, &n, (XrSwapchainImageBaseHeader *)dm);
    if (XR_SUCCEEDED(r)) r = vr_fn.AcquireSwapchainImage(S.dot, &ai, &idx);
    if (XR_SUCCEEDED(r)) r = vr_fn.WaitSwapchainImage(S.dot, &wi);
    if (XR_SUCCEEDED(r)) {
        vr_d3d_fill(dm[idx].texture, N, N, px);
        r = vr_fn.ReleaseSwapchainImage(S.dot, &ri);
    }
    if (XR_FAILED(r) && S.dot) vr_fn.DestroySwapchain(S.dot), S.dot = XR_NULL_HANDLE;
    vr_xr_queue_unlock();
    if (XR_FAILED(r)) return rt_log("vr: the pointer's swapchain failed: %s", vr_xr_result(r)), 0;
    return 1;
#else
    return 0;
#endif
}

// The rotation whose x, y and z axes are these (orthonormal) columns.
static XrQuaternionf quat_axes(const float x[3], const float y[3], const float z[3]) {
    float t = x[0] + y[1] + z[2], qw, qx, qy, qz;
    if (t > 0) {
        float s = sqrtf(t + 1) * 2;
        qw = s / 4, qx = (y[2] - z[1]) / s, qy = (z[0] - x[2]) / s, qz = (x[1] - y[0]) / s;
    } else if (x[0] > y[1] && x[0] > z[2]) {
        float s = sqrtf(1 + x[0] - y[1] - z[2]) * 2;
        qw = (y[2] - z[1]) / s, qx = s / 4, qy = (y[0] + x[1]) / s, qz = (z[0] + x[2]) / s;
    } else if (y[1] > z[2]) {
        float s = sqrtf(1 + y[1] - x[0] - z[2]) * 2;
        qw = (z[0] - x[2]) / s, qx = (y[0] + x[1]) / s, qy = s / 4, qz = (z[1] + y[2]) / s;
    } else {
        float s = sqrtf(1 + z[2] - x[0] - y[1]) * 2;
        qw = (x[1] - y[0]) / s, qx = (z[0] + x[2]) / s, qy = (z[1] + y[2]) / s, qz = s / 4;
    }
    return (XrQuaternionf){qx, qy, qz, qw};
}

// Under S.lock: the pointer's beam and dot, after the screen layer.
static int pointer_layers(const XrCompositionLayerBaseHeader **out) {
    float o[3], e[3];
    int hit, n = 0;
    if (!vr_cfg.pointer || !vr_input_pointer(o, e, &hit) || !dot_ensure()) return 0;
    const XrSwapchainSubImage sub = {S.dot, {{0, 0}, {64, 64}}, 0};
    float d[3] = {e[0] - o[0], e[1] - o[1], e[2] - o[2]}, len = sqrtf(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
    if (len > 1e-3f) {
        float x[3] = {d[0] / len, d[1] / len, d[2] / len}, c[3] = {(o[0] + e[0]) / 2, (o[1] + e[1]) / 2, (o[2] + e[2]) / 2};
        float v[3] = {-c[0], -c[1], -c[2]};   // toward the head, near the space's origin
        float vx = v[0] * x[0] + v[1] * x[1] + v[2] * x[2];
        float z[3] = {v[0] - vx * x[0], v[1] - vx * x[1], v[2] - vx * x[2]};
        float zl = sqrtf(z[0] * z[0] + z[1] * z[1] + z[2] * z[2]);
        if (zl > 1e-4f) {
            for (int k = 0; k < 3; k++) z[k] /= zl;
            float y[3] = {z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2], z[0] * x[1] - z[1] * x[0]};
            S.ptr_q[n] = (XrCompositionLayerQuad){
                .type = XR_TYPE_COMPOSITION_LAYER_QUAD, .layerFlags = XR_COMPOSITION_LAYER_BLEND_TEXTURE_SOURCE_ALPHA_BIT,
                .space = vr_xr_app_space(), .eyeVisibility = XR_EYE_VISIBILITY_BOTH, .subImage = sub,
                .pose = {quat_axes(x, y, z), {c[0], c[1], c[2]}}, .size = {len, 0.006f}};
            out[n] = (const XrCompositionLayerBaseHeader *)&S.ptr_q[n], n++;
        }
    }
    if (hit) {
        S.ptr_q[n] = (XrCompositionLayerQuad){
            .type = XR_TYPE_COMPOSITION_LAYER_QUAD, .layerFlags = XR_COMPOSITION_LAYER_BLEND_TEXTURE_SOURCE_ALPHA_BIT,
            .space = vr_xr_app_space(), .eyeVisibility = XR_EYE_VISIBILITY_BOTH, .subImage = sub,
            .pose = {{0, 0, 0, 1}, {e[0], e[1], e[2] + 0.003f}}, .size = {0.03f, 0.03f}};
        out[n] = (const XrCompositionLayerBaseHeader *)&S.ptr_q[n], n++;
    }
    return n;
}

int vr_present_layers(const XrCompositionLayerBaseHeader **layers, XrTime t) {
    (void)t;
    plat_mutex_lock(&S.lock);   // until vr_present_layers_done
    uint64_t now = kern_now_ns();
    Chain *l = &S.ch[SC_LEFT], *r = &S.ch[SC_RIGHT];
    int eyes = l->sc && r->sc && l->released && r->released && now - S.last_stereo_ns < 1000000000ull &&
               now - S.menu_ns > 300000000ull;   // the in-game menu open: the screen
    if (eyes) {
        for (int e = 0; e < 2; e++) {
            Chain *c = &S.ch[e];
            S.views[e] = (XrCompositionLayerProjectionView){.type = XR_TYPE_COMPOSITION_LAYER_PROJECTION_VIEW,
                                                            .pose = c->rec.pose, .fov = c->rec.fov,
                                                            .subImage = {c->sc, {{0, 0}, {(int32_t)c->w, (int32_t)c->h}}, 0}};
        }
        {   // which game frames the two eyes show at each headset frame (native stereo: the same one, but for the
            // right eye's copy coming a little after the left's)
            static unsigned n, same, one, more;
            uint64_t fl = l->rec.frame & ~VR_FRAME_EYE2, fr = r->rec.frame & ~VR_FRAME_EYE2;
            uint64_t d = fl > fr ? fl - fr : fr - fl;
            n++, same += d == 0, one += d == 1, more += d > 1;
            if (n == 600) {
                rt_log("vr: layers over 600 headset frames: both eyes from the same game frame %u, one apart %u, more %u", same, one, more);
                n = same = one = more = 0;
            }
        }
        S.proj = (XrCompositionLayerProjection){.type = XR_TYPE_COMPOSITION_LAYER_PROJECTION, .space = vr_xr_app_space(),
                                                .viewCount = 2, .views = S.views};
        layers[0] = (const XrCompositionLayerBaseHeader *)&S.proj;
        S.screen_shown = 0;
        return 1;
    }
    int n = screen_layer(&layers[0]);
    S.screen_shown = n;
    static unsigned diag;
    if (diag++ % 360 == 0) {   // the screen layer, and where the head is in its space (anchoring check)
        XrView v[2];
        rt_log("vr: layers: screen %d (eyes %d %d released %d %d, last stereo %.1f s ago)", n, !!l->sc, !!r->sc,
               l->released, r->released, (now - S.last_stereo_ns) / 1e9);
        if (n && vr_xr_locate_eyes(v))
            rt_log("vr: screen layer: quad at 0 0 %.2f in the app space %p; left eye at %.2f %.2f %.2f, q %.2f %.2f %.2f %.2f",
                   -vr_cfg.screen_distance, (void *)S.quad.space, v[0].pose.position.x, v[0].pose.position.y,
                   v[0].pose.position.z, v[0].pose.orientation.x, v[0].pose.orientation.y, v[0].pose.orientation.z,
                   v[0].pose.orientation.w);
    }
    if (n) n += pointer_layers(&layers[1]);
    return n;
}

void vr_present_layers_done(void);
void vr_present_layers_done(void) { plat_mutex_unlock(&S.lock); }

void vr_present_shutdown(void) {
    if (S.D.up > 0) {
        uint32_t fam, idx;
        VkDevice dev;
        vr_xr_queue_info(&fam, &idx, &dev);
        vkWaitForFences(dev, 4, S.D.fence, VK_TRUE, 2000000000ull);
        for (int i = 0; i < 4; i++) {
            if (S.D.stage[i]) vkDestroyImage(dev, S.D.stage[i], NULL), S.D.stage[i] = VK_NULL_HANDLE;
            if (S.D.stage_mem[i]) vkFreeMemory(dev, S.D.stage_mem[i], NULL), S.D.stage_mem[i] = VK_NULL_HANDLE;
        }
    }
    plat_mutex_lock(&S.lock);
    for (int i = 0; i < SC_N; i++) chain_destroy(&S.ch[i]);
    if (S.dot) {
        vr_xr_queue_lock();
        vr_fn.DestroySwapchain(S.dot);
        vr_xr_queue_unlock();
        S.dot = XR_NULL_HANDLE;
    }
    S.dot_tried = 0, S.screen_shown = 0;
    free(S.formats), S.formats = NULL, S.nformats = 0;
    plat_mutex_unlock(&S.lock);
}
