// SPDX-License-Identifier: GPL-3.0-or-later
// The headset session over Direct3D 11 (XR_KHR_D3D11_enable), the game on its own Vulkan device: MKW_VR_INTEROP=d3d11,
// the default on Windows.
//
// Virtual Desktop's OpenXR runtime (VDXR) works in D3D11 and reaches a Vulkan application through imported images and
// fences on the application's device. With MK World's device that path lost the device ("vk: device fault: write
// invalid at 0") a few seconds to a minute into every run, also with no copy of ours at all on its images (only
// xrAcquire/Wait/ReleaseSwapchainImage), and never with the session running without swapchains (tests MKW_VR_NOCOPY
// 1-3, 03/12/2026). So the runtime gets what it speaks natively, as the Wii port's own Windows path does (D3D12
// there): a D3D11 device of ours on the same adapter, and the game's device stays the one it makes without VR.
//
// The bridge: four D3D11 textures shared as NT handles, imported in Vulkan (VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D11_TEXTURE),
// and a shared D3D11 fence imported as a Vulkan timeline semaphore. The present's command buffer (the game's queue)
// copies the picture into bridge[k] and its submission signals the fence at v; then D3D11 waits for v on its GPU queue,
// copies bridge[k] into the acquired swapchain image and signals its own fence, which says when bridge[k] is free.
#ifdef _WIN32
#define COBJMACROS
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <d3d11_4.h>
#include <dxgi1_2.h>
#include <vulkan/vulkan.h>
#include <vulkan/vulkan_win32.h>
#include "vr_int.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "host.h"
#include "platform/platform.h"
#include "vk.h"

// the interface ids, here rather than from dxguid
static const GUID iid_IDXGIFactory1 = {0x770aae78, 0xf26f, 0x4dba, {0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87}};
static const GUID iid_IDXGIResource1 = {0x30961379, 0x4609, 0x4a41, {0x99, 0x8e, 0x54, 0xfe, 0x56, 0x7e, 0xe0, 0xc1}};
static const GUID iid_ID3D11Device5 = {0x8ffde202, 0xa0e7, 0x45df, {0x9e, 0x01, 0xe8, 0x37, 0x80, 0x1b, 0x5e, 0xa0}};
static const GUID iid_ID3D11DeviceContext4 = {0x917600da, 0xf58c, 0x4c33, {0x98, 0xd8, 0x3e, 0x15, 0xb3, 0x90, 0xfa, 0x24}};
static const GUID iid_ID3D11Fence = {0xaffde9d1, 0x1df7, 0x4bb7, {0x8a, 0x34, 0x0f, 0x46, 0x25, 0x1d, 0xab, 0x80}};
static const GUID iid_ID3D10Multithread = {0x9b7e4e00, 0x342c, 0x4106, {0xa1, 0x9f, 0x4f, 0x27, 0x04, 0xf6, 0x89, 0xf0}};

#define SLOTS 4

static struct {
    ID3D11Device *dev;
    ID3D11Device5 *dev5;
    ID3D11DeviceContext *ctx;
    ID3D11DeviceContext4 *ctx4;
    // the shared fence (Vulkan signals, D3D11 waits) and D3D11's own (it signals when a bridge texture was read)
    ID3D11Fence *shared, *done;
    HANDLE done_event;
    VkSemaphore sem;
    uint64_t value;   // the last value handed to the present's submission
    // the bridge
    uint32_t w, h;
    ID3D11Texture2D *tex[SLOTS];
    VkImage img[SLOTS];
    VkDeviceMemory mem[SLOTS];
    uint64_t slot_val[SLOTS];   // the done fence's value once D3D11 has read the slot
    unsigned next;
    VkDevice vkd;
    uint32_t family;
    PFN_vkGetMemoryWin32HandlePropertiesKHR GetMemoryWin32HandlePropertiesKHR;
    PFN_vkImportSemaphoreWin32HandleKHR ImportSemaphoreWin32HandleKHR;
} D;

void *vr_d3d_device(void) { return D.dev; }

int vr_d3d_create(const void *luid_) {
    const LUID *luid = luid_;
    HMODULE dxgi = LoadLibraryA("dxgi.dll"), d3d = LoadLibraryA("d3d11.dll");
    if (!dxgi || !d3d) return rt_log("vr: d3d11.dll or dxgi.dll missing"), 0;
    typedef HRESULT(WINAPI * PFN_CreateDXGIFactory1)(REFIID, void **);
    PFN_CreateDXGIFactory1 mk_factory = (PFN_CreateDXGIFactory1)(void *)GetProcAddress(dxgi, "CreateDXGIFactory1");
    PFN_D3D11_CREATE_DEVICE mk_dev = (PFN_D3D11_CREATE_DEVICE)(void *)GetProcAddress(d3d, "D3D11CreateDevice");
    IDXGIFactory1 *f = NULL;
    if (!mk_factory || !mk_dev || FAILED(mk_factory(&iid_IDXGIFactory1, (void **)&f))) return rt_log("vr: no DXGI factory"), 0;
    IDXGIAdapter1 *ad = NULL, *pick = NULL;
    for (UINT i = 0; IDXGIFactory1_EnumAdapters1(f, i, &ad) == S_OK; i++) {
        DXGI_ADAPTER_DESC1 d;
        IDXGIAdapter1_GetDesc1(ad, &d);
        if (!memcmp(&d.AdapterLuid, luid, sizeof *luid)) { pick = ad; break; }
        IDXGIAdapter1_Release(ad);
    }
    IDXGIFactory1_Release(f);
    if (!pick) return rt_log("vr: the headset's adapter is not among DXGI's"), 0;
    D3D_FEATURE_LEVEL lv[] = {D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0};
    HRESULT hr = mk_dev((IDXGIAdapter *)pick, D3D_DRIVER_TYPE_UNKNOWN, NULL, 0, lv, 2, D3D11_SDK_VERSION, &D.dev, NULL, &D.ctx);
    IDXGIAdapter1_Release(pick);
    if (FAILED(hr)) return rt_log("vr: D3D11CreateDevice failed (0x%08lx)", (unsigned long)hr), 0;
    if (FAILED(ID3D11Device_QueryInterface(D.dev, &iid_ID3D11Device5, (void **)&D.dev5)) ||
        FAILED(ID3D11DeviceContext_QueryInterface(D.ctx, &iid_ID3D11DeviceContext4, (void **)&D.ctx4)))
        return rt_log("vr: D3D11.4 (fences) unavailable"), 0;
    ID3D10Multithread *mt = NULL;   // the runtime uses the immediate context from the XR thread too
    if (SUCCEEDED(ID3D11Device_QueryInterface(D.dev, &iid_ID3D10Multithread, (void **)&mt))) {
        ID3D10Multithread_SetMultithreadProtected(mt, TRUE);
        ID3D10Multithread_Release(mt);
    }
    if (FAILED(ID3D11Device5_CreateFence(D.dev5, 0, D3D11_FENCE_FLAG_SHARED, &iid_ID3D11Fence, (void **)&D.shared)) ||
        FAILED(ID3D11Device5_CreateFence(D.dev5, 0, D3D11_FENCE_FLAG_NONE, &iid_ID3D11Fence, (void **)&D.done)))
        return rt_log("vr: D3D11 fences unavailable"), 0;
    D.done_event = CreateEventA(NULL, FALSE, FALSE, NULL);
    rt_log("vr: Direct3D 11 device for the headset made on the game's GPU");
    return 1;
}

// The game's Vulkan device is up: the shared fence as a timeline semaphore of it.
int vr_d3d_vulkan(VkDevice dev, uint32_t family) {
    D.vkd = dev, D.family = family;
    D.GetMemoryWin32HandlePropertiesKHR =
        (PFN_vkGetMemoryWin32HandlePropertiesKHR)vkGetDeviceProcAddr(dev, "vkGetMemoryWin32HandlePropertiesKHR");
    D.ImportSemaphoreWin32HandleKHR =
        (PFN_vkImportSemaphoreWin32HandleKHR)vkGetDeviceProcAddr(dev, "vkImportSemaphoreWin32HandleKHR");
    if (!D.GetMemoryWin32HandlePropertiesKHR || !D.ImportSemaphoreWin32HandleKHR)
        return rt_log("vr: the Vulkan device lacks the win32 external memory and semaphore functions"), 0;
    VkSemaphoreTypeCreateInfo ti = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO, .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE};
    VkSemaphoreCreateInfo si = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, .pNext = &ti};
    if (vkCreateSemaphore(dev, &si, NULL, &D.sem) != VK_SUCCESS) return rt_log("vr: timeline semaphore failed"), 0;
    HANDLE h = NULL;
    if (FAILED(ID3D11Fence_CreateSharedHandle(D.shared, NULL, GENERIC_ALL, NULL, &h)))
        return rt_log("vr: the D3D11 fence cannot be shared"), 0;
    VkImportSemaphoreWin32HandleInfoKHR ii = {.sType = VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_WIN32_HANDLE_INFO_KHR,
                                              .semaphore = D.sem, .handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_D3D12_FENCE_BIT,
                                              .handle = h};
    VkResult r = D.ImportSemaphoreWin32HandleKHR(dev, &ii);
    CloseHandle(h);
    if (r != VK_SUCCESS) return rt_log("vr: importing the D3D11 fence into Vulkan failed (%d)", (int)r), 0;
    rt_log("vr: the headset's pictures go through Direct3D 11 (shared textures and fence)");
    return 1;
}

static void bridge_free(void) {
    for (int i = 0; i < SLOTS; i++) {
        if (D.img[i]) vkDestroyImage(D.vkd, D.img[i], NULL), D.img[i] = VK_NULL_HANDLE;
        if (D.mem[i]) vkFreeMemory(D.vkd, D.mem[i], NULL), D.mem[i] = VK_NULL_HANDLE;
        if (D.tex[i]) ID3D11Texture2D_Release(D.tex[i]), D.tex[i] = NULL;
    }
    D.w = D.h = 0;
}

static int bridge_make(uint32_t w, uint32_t h) {
    const VkPhysicalDeviceMemoryProperties *mp = &vk_ctx()->mem_props;
    for (int i = 0; i < SLOTS; i++) {
        D3D11_TEXTURE2D_DESC td = {.Width = w, .Height = h, .MipLevels = 1, .ArraySize = 1,
                                   .Format = DXGI_FORMAT_R8G8B8A8_UNORM, .SampleDesc = {1, 0},
                                   .Usage = D3D11_USAGE_DEFAULT,
                                   .BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET,
                                   .MiscFlags = D3D11_RESOURCE_MISC_SHARED | D3D11_RESOURCE_MISC_SHARED_NTHANDLE};
        if (FAILED(ID3D11Device_CreateTexture2D(D.dev, &td, NULL, &D.tex[i]))) return rt_log("vr: bridge texture failed"), 0;
        IDXGIResource1 *res = NULL;
        HANDLE hd = NULL;
        if (FAILED(ID3D11Texture2D_QueryInterface(D.tex[i], &iid_IDXGIResource1, (void **)&res)) ||
            FAILED(IDXGIResource1_CreateSharedHandle(res, NULL, DXGI_SHARED_RESOURCE_READ | DXGI_SHARED_RESOURCE_WRITE, NULL, &hd))) {
            if (res) IDXGIResource1_Release(res);
            return rt_log("vr: bridge texture cannot be shared"), 0;
        }
        IDXGIResource1_Release(res);
        VkExternalMemoryImageCreateInfo ei = {.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
                                              .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D11_TEXTURE_BIT};
        VkImageCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .pNext = &ei, .imageType = VK_IMAGE_TYPE_2D,
                                .format = VK_FORMAT_R8G8B8A8_UNORM, .extent = {w, h, 1}, .mipLevels = 1, .arrayLayers = 1,
                                .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
                                .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                         VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                                .sharingMode = VK_SHARING_MODE_EXCLUSIVE, .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED};
        VkResult r = vkCreateImage(D.vkd, &ci, NULL, &D.img[i]);
        VkMemoryWin32HandlePropertiesKHR hp = {.sType = VK_STRUCTURE_TYPE_MEMORY_WIN32_HANDLE_PROPERTIES_KHR};
        if (r == VK_SUCCESS)
            r = D.GetMemoryWin32HandlePropertiesKHR(D.vkd, VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D11_TEXTURE_BIT, hd, &hp);
        if (r != VK_SUCCESS) {
            CloseHandle(hd);
            return rt_log("vr: bridge image import failed (%d)", (int)r), 0;
        }
        VkMemoryRequirements mr;
        vkGetImageMemoryRequirements(D.vkd, D.img[i], &mr);
        uint32_t bits = mr.memoryTypeBits & (hp.memoryTypeBits ? hp.memoryTypeBits : ~0u), type = UINT32_MAX;
        for (uint32_t t = 0; t < mp->memoryTypeCount && type == UINT32_MAX; t++)
            if ((bits >> t & 1) && (mp->memoryTypes[t].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) type = t;
        for (uint32_t t = 0; t < mp->memoryTypeCount && type == UINT32_MAX; t++)
            if (bits >> t & 1) type = t;
        VkMemoryDedicatedAllocateInfo da = {.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO, .image = D.img[i]};
        VkImportMemoryWin32HandleInfoKHR im = {.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_WIN32_HANDLE_INFO_KHR, .pNext = &da,
                                               .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D11_TEXTURE_BIT, .handle = hd};
        VkMemoryAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .pNext = &im, .allocationSize = mr.size,
                                   .memoryTypeIndex = type};
        r = type == UINT32_MAX ? VK_ERROR_FEATURE_NOT_PRESENT : vkAllocateMemory(D.vkd, &ai, NULL, &D.mem[i]);
        if (r == VK_SUCCESS) r = vkBindImageMemory(D.vkd, D.img[i], D.mem[i], 0);
        CloseHandle(hd);
        if (r != VK_SUCCESS) return rt_log("vr: bridge memory import failed (%d)", (int)r), 0;
        D.slot_val[i] = 0;
    }
    D.w = w, D.h = h;
    rt_log("vr: bridge textures %ux%u (D3D11 <- Vulkan)", w, h);
    return 1;
}

// The present thread, before recording: a free bridge slot for a w x h picture (-1 when there is none).
int vr_d3d_slot(uint32_t w, uint32_t h, VkImage *img) {
    if (!D.sem) return -1;
    if (D.w != w || D.h != h) {
        // every slot read before the bridge goes
        for (int i = 0; i < SLOTS; i++)
            if (D.slot_val[i] && ID3D11Fence_GetCompletedValue(D.done) < D.slot_val[i]) {
                ID3D11Fence_SetEventOnCompletion(D.done, D.slot_val[i], D.done_event);
                WaitForSingleObject(D.done_event, 1000);
            }
        if (D.w) vkDeviceWaitIdle(D.vkd);
        bridge_free();
        if (!bridge_make(w, h)) {
            bridge_free();
            return -1;
        }
    }
    unsigned k = D.next++ % SLOTS;
    if (D.slot_val[k] && ID3D11Fence_GetCompletedValue(D.done) < D.slot_val[k]) {
        ID3D11Fence_SetEventOnCompletion(D.done, D.slot_val[k], D.done_event);
        if (WaitForSingleObject(D.done_event, 100) != WAIT_OBJECT_0) return -1;   // D3D11 still on it: no picture this time
    }
    *img = D.img[k];
    return (int)k;
}

// Records the picture (src in layout, rectangle x y w h) into bridge slot k; returns the value the present's
// submission must signal on vr_d3d_semaphore().
uint64_t vr_d3d_record(VkCommandBuffer cb, int k, VkImage src, VkImageLayout layout, VkFormat fmt, int x, int y, int w, int h) {
    VkImage dst = D.img[k];
    VkImageMemoryBarrier2 b[2] = {
        {.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2, .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
         .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT, .dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
         .dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT, .oldLayout = layout, .newLayout = layout,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .image = src,
         .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
        // acquired from D3D11 (its last read was waited for on the CPU), contents dropped
        {.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2, .srcStageMask = VK_PIPELINE_STAGE_2_NONE, .srcAccessMask = 0,
         .dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT, .dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_EXTERNAL, .dstQueueFamilyIndex = D.family, .image = dst,
         .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}}};
    VkDependencyInfo di = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 2, .pImageMemoryBarriers = b};
    vkCmdPipelineBarrier2(cb, &di);
    if (fmt == VK_FORMAT_R8G8B8A8_UNORM || fmt == VK_FORMAT_R8G8B8A8_SRGB) {
        VkImageCopy rg = {.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .srcOffset = {x, y, 0},
                          .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .extent = {(uint32_t)w, (uint32_t)h, 1}};
        vkCmdCopyImage(cb, src, layout, dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &rg);
    } else {   // another layout (BGRA, HDR's formats): converted by a blit
        VkImageBlit rg = {.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .srcOffsets = {{x, y, 0}, {x + w, y + h, 1}},
                          .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .dstOffsets = {{0, 0, 0}, {w, h, 1}}};
        vkCmdBlitImage(cb, src, layout, dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &rg, VK_FILTER_NEAREST);
    }
    VkImageMemoryBarrier2 a[2] = {
        // released to D3D11
        {.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2, .srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
         .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT, .dstStageMask = VK_PIPELINE_STAGE_2_NONE, .dstAccessMask = 0,
         .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, .newLayout = VK_IMAGE_LAYOUT_GENERAL,
         .srcQueueFamilyIndex = D.family, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_EXTERNAL, .image = dst,
         .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
        // later writes of the picture wait for this read
        {.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2, .srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
         .srcAccessMask = 0, .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, .dstAccessMask = 0,
         .oldLayout = layout, .newLayout = layout, .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .image = src, .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}}};
    di.pImageMemoryBarriers = a;
    vkCmdPipelineBarrier2(cb, &di);
    return ++D.value;
}

VkSemaphore vr_d3d_semaphore(void) { return D.sem; }

// After the present's submission signalled `value`: D3D11 copies bridge slot k into the swapchain texture `dst` once
// the GPU got there. Under the XR queue lock (the runtime shares the immediate context with us).
void vr_d3d_copy(void *dst, int k, uint64_t value) {
    ID3D11DeviceContext4_Wait(D.ctx4, D.shared, value);
    ID3D11DeviceContext_CopyResource(D.ctx, (ID3D11Resource *)dst, (ID3D11Resource *)D.tex[k]);
    ID3D11DeviceContext4_Signal(D.ctx4, D.done, value);
    D.slot_val[k] = value;
    ID3D11DeviceContext_Flush(D.ctx);
}

// A texture of the session's (the pointer's swapchain image) filled with w x h RGBA8 pixels, once.
void vr_d3d_fill(void *texture, uint32_t w, uint32_t h, const void *rgba) {
    if (!D.ctx || !texture) return;
    ID3D11DeviceContext_UpdateSubresource(D.ctx, (ID3D11Resource *)texture, 0, NULL, rgba, w * 4, w * h * 4);
    ID3D11DeviceContext_Flush(D.ctx);
}

// MKW_VR_SHOTS (a test, vr_present.c): bridge slot k's picture, half size, as PNG. Waits for it on the GPU.
void vr_d3d_capture(int k, uint64_t value, const char *path) {
    if (!D.ctx || k < 0 || k >= SLOTS || !D.tex[k]) return;
    D3D11_TEXTURE2D_DESC td;
    ID3D11Texture2D_GetDesc(D.tex[k], &td);
    td.Usage = D3D11_USAGE_STAGING, td.BindFlags = 0, td.CPUAccessFlags = D3D11_CPU_ACCESS_READ, td.MiscFlags = 0;
    ID3D11Texture2D *st = NULL;
    if (FAILED(ID3D11Device_CreateTexture2D(D.dev, &td, NULL, &st))) return;
    ID3D11DeviceContext4_Wait(D.ctx4, D.shared, value);
    ID3D11DeviceContext_CopyResource(D.ctx, (ID3D11Resource *)st, (ID3D11Resource *)D.tex[k]);
    D3D11_MAPPED_SUBRESOURCE ms;
    if (SUCCEEDED(ID3D11DeviceContext_Map(D.ctx, (ID3D11Resource *)st, 0, D3D11_MAP_READ, 0, &ms))) {
        uint32_t ow = td.Width / 2, oh = td.Height / 2;
        uint8_t *out = malloc(4ull * ow * oh);
        if (out) {
            for (uint32_t y = 0; y < oh; y++)
                for (uint32_t x = 0; x < ow; x++) {
                    const uint8_t *a = (const uint8_t *)ms.pData + (size_t)(2 * y) * ms.RowPitch + 8ull * x;
                    const uint8_t *b = a + ms.RowPitch;
                    uint8_t *o = out + 4ull * (y * ow + x);
                    for (int c = 0; c < 3; c++) o[c] = (uint8_t)((a[c] + a[4 + c] + b[c] + b[4 + c] + 2) / 4);
                    o[3] = 255;
                }
            rt_write_png(path, out, ow, oh);
            free(out);
        }
        ID3D11DeviceContext_Unmap(D.ctx, (ID3D11Resource *)st, 0);
    }
    ID3D11Texture2D_Release(st);
}

void vr_d3d_shutdown(void) {
    if (D.vkd) vkDeviceWaitIdle(D.vkd);
    bridge_free();
    if (D.sem) vkDestroySemaphore(D.vkd, D.sem, NULL), D.sem = VK_NULL_HANDLE;
    if (D.done) ID3D11Fence_Release(D.done), D.done = NULL;
    if (D.shared) ID3D11Fence_Release(D.shared), D.shared = NULL;
    if (D.done_event) CloseHandle(D.done_event), D.done_event = NULL;
    if (D.ctx4) ID3D11DeviceContext4_Release(D.ctx4), D.ctx4 = NULL;
    if (D.dev5) ID3D11Device5_Release(D.dev5), D.dev5 = NULL;
    if (D.ctx) ID3D11DeviceContext_Release(D.ctx), D.ctx = NULL;
    if (D.dev) ID3D11Device_Release(D.dev), D.dev = NULL;
}
#endif
