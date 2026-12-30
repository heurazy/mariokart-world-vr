// SPDX-License-Identifier: GPL-3.0-or-later
// OpenXR for mkw-recomp: the loader (openxr_loader.dll / libopenxr_loader.so.1 beside the program or on the system,
// loaded at run time so a desktop player needs none), the instance and system, the Vulkan objects made through
// XR_KHR_vulkan_enable2, the session and the "vr xr" thread that paces the headset. The structure follows
// Wiicompiled VR PLUS's OpenXRRuntime (runtime/src/vr/openxr_runtime.cpp, GPL-3.0): one owner thread for the frame
// protocol, session state handled from the event queue, a failed start falling back to the desktop unless
// MKW_VR_REQUIRED says otherwise.
#include "vr_int.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "cfg.h"
#include "host.h"
#include "platform/platform.h"
#include "vk.h"

VrXrFns vr_fn;
VrXr vr_xr;
VrCfg vr_cfg;

static struct {
    void *lib;
    int wanted;               // -1 unread
    int failed;               // OpenXR did not come up: the desktop renderer runs
    int made_vk;              // the Vulkan instance and device were made through OpenXR
    XrSpace app, view;        // LOCAL (recentred) and VIEW
    PlatMutex space_lock;     // app is replaced at a recentre; xrLocateViews from other threads reads it shared
    VkInstance vki;
    VkPhysicalDevice vkp;
    VkDevice vkd;
    uint32_t family, qindex;
    PlatThread *thread;
    volatile int32_t stop;
    volatile int32_t recenter;
    char status[160];
    PFN_xrCreateInstance CreateInstance;
    PFN_xrDestroyInstance DestroyInstance;
    PFN_xrGetSystem GetSystem;
    PFN_xrGetInstanceProperties GetInstanceProperties;
    PFN_xrGetSystemProperties GetSystemProperties;
    PFN_xrEnumerateInstanceExtensionProperties EnumerateInstanceExtensionProperties;
    PFN_xrEnumerateViewConfigurationViews EnumerateViewConfigurationViews;
    PFN_xrCreateSession CreateSession;
    PFN_xrDestroySession DestroySession;
    PFN_xrBeginSession BeginSession;
    PFN_xrEndSession EndSession;
    PFN_xrRequestExitSession RequestExitSession;
    PFN_xrPollEvent PollEvent;
    PFN_xrCreateReferenceSpace CreateReferenceSpace;
    PFN_xrDestroySpace DestroySpace;
    PFN_xrWaitFrame WaitFrame;
    PFN_xrBeginFrame BeginFrame;
    PFN_xrEndFrame EndFrame;
    PFN_xrGetVulkanGraphicsRequirements2KHR GetVulkanGraphicsRequirements2KHR;
    PFN_xrCreateVulkanInstanceKHR CreateVulkanInstanceKHR;
    PFN_xrGetVulkanGraphicsDevice2KHR GetVulkanGraphicsDevice2KHR;
    PFN_xrCreateVulkanDeviceKHR CreateVulkanDeviceKHR;
    int has_refresh;   // XR_FB_display_refresh_rate enabled
    int d3d;           // the session is a D3D11 one (vr_d3d11.c); else Vulkan through XR_KHR_vulkan_enable2
#ifdef _WIN32
    LUID luid;         // the headset's adapter
    PFN_xrGetD3D11GraphicsRequirementsKHR GetD3D11GraphicsRequirementsKHR;
#endif
    PFN_xrEnumerateDisplayRefreshRatesFB EnumerateDisplayRefreshRatesFB;
    PFN_xrRequestDisplayRefreshRateFB RequestDisplayRefreshRateFB;
} X = {.wanted = -1};

const char *vr_status(void) { return X.status[0] ? X.status : (vr_wanted() ? "starting" : "off"); }

const char *vr_xr_result(XrResult r) {
    static _Thread_local char buf[XR_MAX_RESULT_STRING_SIZE];
    if (vr_fn.ResultToString && vr_xr.instance && vr_fn.ResultToString(vr_xr.instance, r, buf) == XR_SUCCESS) return buf;
    snprintf(buf, sizeof buf, "XrResult %d", (int)r);
    return buf;
}

static void set_status(const char *fmt, const char *detail) {
    snprintf(X.status, sizeof X.status, fmt, detail ? detail : "");
    rt_log("vr: %s", X.status);
}

static float cfg_f(const char *name, float lo, float hi) {
    double v = cfg_double(name);
    if (!(v >= lo && v <= hi)) {
        const CfgMeta *m = cfg_meta(name);
        v = m && m->def ? atof(m->def) : lo;
        rt_log("vr: %s out of %g..%g; using %g", name, lo, hi, v);
    }
    return (float)v;
}

static void read_cfg(void) {
    vr_cfg.stereo = strcmp(cfg_value("MKW_VR_MODE"), "screen") != 0;
    vr_cfg.units_per_meter = cfg_f("MKW_VR_WORLD_SCALE", 0.05f, 10000);
    vr_cfg.ipd_scale = cfg_f("MKW_VR_IPD_SCALE", 0, 1000) / 100.0f;
    vr_cfg.screen_distance = cfg_f("MKW_VR_SCREEN_DISTANCE", 0.3f, 50);
    vr_cfg.screen_width = cfg_f("MKW_VR_SCREEN_WIDTH", 0.2f, 100);
    vr_cfg.game_fov_deg = cfg_f("MKW_VR_GAME_FOV", 0, 170);
    vr_cfg.cull_margin_deg = cfg_f("MKW_VR_CULL_MARGIN", 0, 45);
    vr_cfg.follow_height = cfg_bool("MKW_VR_POSITION");
    vr_cfg.hud_distance = cfg_f("MKW_VR_HUD_DISTANCE", 0.3f, 20);
    vr_cfg.hud_width = cfg_f("MKW_VR_HUD_WIDTH", 0.2f, 20);
    vr_cfg.stereo_menus = cfg_bool("MKW_VR_STEREO_MENUS");
    vr_cfg.pointer = cfg_bool("MKW_VR_POINTER");
    vr_cfg.touch_w = (int)cfg_f("MKW_VR_TOUCH_WIDTH", 1, 8192);
    vr_cfg.touch_h = (int)cfg_f("MKW_VR_TOUCH_HEIGHT", 1, 8192);
    vr_cfg.controls = cfg_bool("MKW_VR_CONTROLS");
}

int vr_wanted(void) {
    if (X.wanted < 0) {
        X.wanted = cfg_bool("MKW_VR");
        if (X.wanted) read_cfg();
    }
    return X.wanted && !X.failed;
}

int vr_active(void) { return X.made_vk && vr_xr.session && !vr_xr.ended; }

// The session's queue: its own (index > 0, vk_device.c) under a lock of ours, or the game's under vk_queue_lock.
static PlatMutex xr_qlock = PLAT_MUTEX_INIT;
int vr_xr_dedicated(void) { return X.qindex != 0 && !X.d3d; }
int vr_d3d_mode(void) { return X.d3d; }
void vr_xr_queue_info(uint32_t *family, uint32_t *index, VkDevice *dev) { *family = X.family, *index = X.qindex, *dev = X.vkd; }
void vr_xr_queue_lock(void) {   // D3D11: our lock serialises the immediate context between the threads
    if (X.qindex || X.d3d) plat_mutex_lock(&xr_qlock);
    else vk_queue_lock();
}
void vr_xr_queue_unlock(void) {
    if (X.qindex || X.d3d) plat_mutex_unlock(&xr_qlock);
    else vk_queue_unlock();
}

#define LOAD(name) (vr_fn.GetInstanceProcAddr(vr_xr.instance, "xr" #name, (PFN_xrVoidFunction *)&X.name) == XR_SUCCESS)
#define LOADF(name) (vr_fn.GetInstanceProcAddr(vr_xr.instance, "xr" #name, (PFN_xrVoidFunction *)&vr_fn.name) == XR_SUCCESS)

static int fail(const char *what, XrResult r) {
    char d[200];
    snprintf(d, sizeof d, "%s failed: %s", what, vr_xr_result(r));
    set_status("OpenXR unavailable (%s); playing on the desktop", d);
    if (cfg_bool("MKW_VR_REQUIRED")) rt_fatal("vr: %s and MKW_VR_REQUIRED is set", d);
    X.failed = 1;
    return 0;
}

static int load_loader(void) {
#ifdef _WIN32
    static const char *const names[] = {"openxr_loader.dll", "openxr_loader-1_0.dll"};
#else
    static const char *const names[] = {"libopenxr_loader.so.1", "libopenxr_loader.so"};
#endif
    // beside mkw first (plat_lib_open looks a bare name up in System32 only), then the system's
    char dir[1024] = "";
    if (plat_exe_path(dir, sizeof dir)) {
        char *slash = strrchr(dir, '\\'), *s2 = strrchr(dir, '/');
        if (s2 > slash) slash = s2;
        if (slash) slash[1] = 0;
        else dir[0] = 0;
    } else dir[0] = 0;
    for (unsigned i = 0; i < sizeof names / sizeof *names && !X.lib && dir[0]; i++) {
        char full[1200];
        snprintf(full, sizeof full, "%s%s", dir, names[i]);
        X.lib = plat_lib_open(full);
    }
    for (unsigned i = 0; i < sizeof names / sizeof *names && !X.lib; i++) X.lib = plat_lib_open(names[i]);
    if (!X.lib) {
        set_status("no OpenXR loader (%s beside mkw); playing on the desktop", names[0]);
        X.failed = 1;
        return 0;
    }
    vr_fn.GetInstanceProcAddr = (PFN_xrGetInstanceProcAddr)plat_lib_sym(X.lib, "xrGetInstanceProcAddr");
    if (!vr_fn.GetInstanceProcAddr) {
        set_status("the OpenXR loader has no xrGetInstanceProcAddr; playing on the desktop", NULL);
        X.failed = 1;
        return 0;
    }
    return 1;
}

// The instance and the headset's system, once. 0: VR is off for this run.
static int xr_init(void) {
    static int done, ok;
    if (done) return ok;
    done = 1;
    if (!load_loader()) return 0;
    vr_xr.instance = XR_NULL_HANDLE;
    if (!LOAD(EnumerateInstanceExtensionProperties) || !LOAD(CreateInstance)) return fail("loading the loader's functions", XR_ERROR_FUNCTION_UNSUPPORTED);
    uint32_t n = 0;
    X.EnumerateInstanceExtensionProperties(NULL, 0, &n, NULL);
    XrExtensionProperties *ep = calloc(n ? n : 1, sizeof *ep);
    for (uint32_t i = 0; i < n; i++) ep[i].type = XR_TYPE_EXTENSION_PROPERTIES;
    X.EnumerateInstanceExtensionProperties(NULL, n, &n, ep);
    int has_vk2 = 0, has_d3d = 0;
    for (uint32_t i = 0; i < n; i++) {
        has_vk2 |= !strcmp(ep[i].extensionName, XR_KHR_VULKAN_ENABLE2_EXTENSION_NAME);
#ifdef _WIN32
        has_d3d |= !strcmp(ep[i].extensionName, XR_KHR_D3D11_ENABLE_EXTENSION_NAME);
#endif
        X.has_refresh |= !strcmp(ep[i].extensionName, XR_FB_DISPLAY_REFRESH_RATE_EXTENSION_NAME);
    }
    free(ep);
    // MKW_VR_INTEROP: d3d11 (the default where the runtime offers it: vr_d3d11.c says why) or vulkan
    X.d3d = has_d3d && strcmp(cfg_value("MKW_VR_INTEROP"), "vulkan") != 0;
    if (!X.d3d && !has_vk2)
        return fail("XR_KHR_vulkan_enable2 (the runtime offers no Vulkan binding)", XR_ERROR_EXTENSION_NOT_PRESENT);
    const char *ext[2];
    uint32_t next = 0;
#ifdef _WIN32
    ext[next++] = X.d3d ? XR_KHR_D3D11_ENABLE_EXTENSION_NAME : XR_KHR_VULKAN_ENABLE2_EXTENSION_NAME;
#else
    ext[next++] = XR_KHR_VULKAN_ENABLE2_EXTENSION_NAME;
#endif
    if (X.has_refresh) ext[next++] = XR_FB_DISPLAY_REFRESH_RATE_EXTENSION_NAME;
    XrInstanceCreateInfo ci = {.type = XR_TYPE_INSTANCE_CREATE_INFO, .enabledExtensionCount = next, .enabledExtensionNames = ext};
    snprintf(ci.applicationInfo.applicationName, sizeof ci.applicationInfo.applicationName, "MKW Recomp VR");
    snprintf(ci.applicationInfo.engineName, sizeof ci.applicationInfo.engineName, "mkw-recomp");
    ci.applicationInfo.applicationVersion = 1;
    ci.applicationInfo.apiVersion = XR_MAKE_VERSION(1, 0, 34);
    XrResult r = X.CreateInstance(&ci, &vr_xr.instance);
    if (XR_FAILED(r)) return fail("xrCreateInstance", r);
    if (!LOAD(DestroyInstance) || !LOAD(GetSystem) || !LOAD(GetInstanceProperties) || !LOAD(GetSystemProperties) ||
        !LOAD(EnumerateViewConfigurationViews) || !LOAD(CreateSession) || !LOAD(DestroySession) || !LOAD(BeginSession) ||
        !LOAD(EndSession) || !LOAD(RequestExitSession) || !LOAD(PollEvent) || !LOAD(CreateReferenceSpace) ||
        !LOAD(DestroySpace) || !LOAD(WaitFrame) || !LOAD(BeginFrame) || !LOAD(EndFrame) ||
        (!X.d3d && (!LOAD(GetVulkanGraphicsRequirements2KHR) || !LOAD(CreateVulkanInstanceKHR) ||
                    !LOAD(GetVulkanGraphicsDevice2KHR) || !LOAD(CreateVulkanDeviceKHR))) ||
#ifdef _WIN32
        (X.d3d && !LOAD(GetD3D11GraphicsRequirementsKHR)) ||
#endif
        !LOADF(EnumerateSwapchainFormats) || !LOADF(CreateSwapchain) ||
        !LOADF(DestroySwapchain) || !LOADF(EnumerateSwapchainImages) || !LOADF(AcquireSwapchainImage) ||
        !LOADF(WaitSwapchainImage) || !LOADF(ReleaseSwapchainImage) || !LOADF(LocateViews) || !LOADF(LocateSpace) ||
        !LOADF(ResultToString))
        return fail("loading OpenXR functions", XR_ERROR_FUNCTION_UNSUPPORTED);
    if (X.has_refresh && (!LOAD(EnumerateDisplayRefreshRatesFB) || !LOAD(RequestDisplayRefreshRateFB))) X.has_refresh = 0;
    XrInstanceProperties ip = {.type = XR_TYPE_INSTANCE_PROPERTIES};
    X.GetInstanceProperties(vr_xr.instance, &ip);
    XrSystemGetInfo sg = {.type = XR_TYPE_SYSTEM_GET_INFO, .formFactor = XR_FORM_FACTOR_HEAD_MOUNTED_DISPLAY};
    r = X.GetSystem(vr_xr.instance, &sg, &vr_xr.system);
    if (XR_FAILED(r)) return fail("xrGetSystem (is the headset connected?)", r);
    XrSystemProperties sp = {.type = XR_TYPE_SYSTEM_PROPERTIES};
    X.GetSystemProperties(vr_xr.instance, vr_xr.system, &sp);
    XrViewConfigurationView vv[2] = {{.type = XR_TYPE_VIEW_CONFIGURATION_VIEW}, {.type = XR_TYPE_VIEW_CONFIGURATION_VIEW}};
    uint32_t nv = 0;
    X.EnumerateViewConfigurationViews(vr_xr.instance, vr_xr.system, XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO, 2, &nv, vv);
    vr_xr.rec_w = vv[0].recommendedImageRectWidth, vr_xr.rec_h = vv[0].recommendedImageRectHeight;
    XrGraphicsRequirementsVulkan2KHR req = {.type = XR_TYPE_GRAPHICS_REQUIREMENTS_VULKAN2_KHR};
#ifdef _WIN32
    if (X.d3d) {
        XrGraphicsRequirementsD3D11KHR dr = {.type = XR_TYPE_GRAPHICS_REQUIREMENTS_D3D11_KHR};
        r = X.GetD3D11GraphicsRequirementsKHR(vr_xr.instance, vr_xr.system, &dr);
        if (XR_FAILED(r)) return fail("xrGetD3D11GraphicsRequirementsKHR", r);
        X.luid = dr.adapterLuid;
    } else
#endif
    {
        r = X.GetVulkanGraphicsRequirements2KHR(vr_xr.instance, vr_xr.system, &req);
        if (XR_FAILED(r)) return fail("xrGetVulkanGraphicsRequirements2KHR", r);
    }
    rt_log("vr: OpenXR runtime %s %u.%u.%u, system %s, eyes %ux%u recommended, Vulkan %u.%u..%u.%u", ip.runtimeName,
           XR_VERSION_MAJOR(ip.runtimeVersion), XR_VERSION_MINOR(ip.runtimeVersion), XR_VERSION_PATCH(ip.runtimeVersion),
           sp.systemName, vr_xr.rec_w, vr_xr.rec_h, XR_VERSION_MAJOR(req.minApiVersionSupported),
           XR_VERSION_MINOR(req.minApiVersionSupported), XR_VERSION_MAJOR(req.maxApiVersionSupported),
           XR_VERSION_MINOR(req.maxApiVersionSupported));
    rt_log("vr: the session's graphics: %s", X.d3d ? "Direct3D 11, the game's own Vulkan device (shared textures)"
                                                   : "Vulkan, the device made through OpenXR");
    rt_log("vr: mode %s, %.2f units per metre, IPD x%.2f, game FOV %.0f (0: the headset's, %.0f degrees of margin), virtual screen %.1f m wide at %.1f m, "
           "head position %s, controllers %s",
           vr_cfg.stereo ? "stereo" : "screen", vr_cfg.units_per_meter, vr_cfg.ipd_scale, vr_cfg.game_fov_deg,
           vr_cfg.cull_margin_deg, vr_cfg.screen_width, vr_cfg.screen_distance, vr_cfg.follow_height ? "on" : "off", vr_cfg.controls ? "on" : "off");
    ok = 1;
    return 1;
}

// As for the device (dev_create_hook below): the instance keeps the game's create info (its API version and pNext),
// with the runtime's extensions added.
static const VkInstanceCreateInfo *inst_game_ci;
static PFN_vkCreateInstance inst_real_create;
static VKAPI_ATTR VkResult VKAPI_CALL inst_create_hook(const VkInstanceCreateInfo *rt, const VkAllocationCallbacks *alloc,
                                                       VkInstance *out) {
    const VkInstanceCreateInfo *g = inst_game_ci;
    if (!g) return inst_real_create(rt, alloc, out);
    const char *names[256];
    uint32_t n = 0;
    for (uint32_t i = 0; i < g->enabledExtensionCount && n < 256; i++) names[n++] = g->ppEnabledExtensionNames[i];
    for (uint32_t i = 0; i < rt->enabledExtensionCount && n < 256; i++) {
        int have = 0;
        for (uint32_t k = 0; k < n; k++) have |= !strcmp(names[k], rt->ppEnabledExtensionNames[i]);
        if (!have) names[n++] = rt->ppEnabledExtensionNames[i];
    }
    uint32_t gv = g->pApplicationInfo ? g->pApplicationInfo->apiVersion : 0;
    uint32_t rv = rt->pApplicationInfo ? rt->pApplicationInfo->apiVersion : 0;
    rt_log("vr: the runtime's instance create info: API %u.%u (the game's %u.%u), %u extensions (the game's %u), %s pNext "
           "chain, %u layers", VK_API_VERSION_MAJOR(rv), VK_API_VERSION_MINOR(rv), VK_API_VERSION_MAJOR(gv),
           VK_API_VERSION_MINOR(gv), rt->enabledExtensionCount, g->enabledExtensionCount,
           rt->pNext == g->pNext ? "the game's" : "ANOTHER", rt->enabledLayerCount);
    VkInstanceCreateInfo ci = *g;
    ci.enabledExtensionCount = n, ci.ppEnabledExtensionNames = names;
    return inst_real_create(&ci, alloc, out);
}
static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL inst_gipa(VkInstance inst, const char *name) {
    if (!inst && !strcmp(name, "vkCreateInstance")) {
        inst_real_create = (PFN_vkCreateInstance)vkGetInstanceProcAddr(NULL, name);
        return (PFN_vkVoidFunction)inst_create_hook;
    }
    return vkGetInstanceProcAddr(inst, name);
}

VkResult vr_vk_create_instance(const VkInstanceCreateInfo *ci, VkInstance *out, int *used) {
    *used = 0;
    if (!vr_wanted() || !xr_init() || X.d3d) return VK_ERROR_INITIALIZATION_FAILED;   // D3D11: the game makes its own
    inst_game_ci = ci;
    XrVulkanInstanceCreateInfoKHR xi = {.type = XR_TYPE_VULKAN_INSTANCE_CREATE_INFO_KHR, .systemId = vr_xr.system,
                                        .pfnGetInstanceProcAddr = inst_gipa, .vulkanCreateInfo = ci};
    VkResult vr = VK_SUCCESS;
    XrResult r = X.CreateVulkanInstanceKHR(vr_xr.instance, &xi, out, &vr);
    inst_game_ci = NULL;
    if (XR_FAILED(r) || vr != VK_SUCCESS) {
        char d[96];
        snprintf(d, sizeof d, "xrCreateVulkanInstanceKHR (Vulkan %d)", (int)vr);
        fail(d, r);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    X.vki = *out;
    *used = 1;
    return VK_SUCCESS;
}

VkPhysicalDevice vr_vk_physical_device(VkInstance inst) {
#ifdef _WIN32
    if (X.d3d && vr_wanted()) {   // the Vulkan device on the headset's adapter: its LUID
        uint32_t n = 0;
        vkEnumeratePhysicalDevices(inst, &n, NULL);
        VkPhysicalDevice pds[16];
        if (n > 16) n = 16;
        vkEnumeratePhysicalDevices(inst, &n, pds);
        for (uint32_t i = 0; i < n; i++) {
            VkPhysicalDeviceIDProperties id = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
            VkPhysicalDeviceProperties2 p2 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &id};
            vkGetPhysicalDeviceProperties2(pds[i], &p2);
            if (id.deviceLUIDValid && !memcmp(id.deviceLUID, &X.luid, sizeof X.luid)) {
                X.vki = inst, X.vkp = pds[i];
                return pds[i];
            }
        }
        rt_log("vr: no Vulkan device has the headset adapter's LUID");
        return VK_NULL_HANDLE;
    }
#endif
    if (!X.vki || inst != X.vki) return VK_NULL_HANDLE;
    XrVulkanGraphicsDeviceGetInfoKHR gi = {.type = XR_TYPE_VULKAN_GRAPHICS_DEVICE_GET_INFO_KHR, .systemId = vr_xr.system,
                                           .vulkanInstance = inst};
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    XrResult r = X.GetVulkanGraphicsDevice2KHR(vr_xr.instance, &gi, &pd);
    if (XR_FAILED(r)) {
        rt_log("vr: xrGetVulkanGraphicsDevice2KHR failed: %s", vr_xr_result(r));
        return VK_NULL_HANDLE;
    }
    X.vkp = pd;
    return pd;
}

// The runtime makes the device through our vkGetInstanceProcAddr: its vkCreateDevice is ours, which keeps the game's
// own create info (its queues and its pNext chain of features: buffer device addresses, descriptor indexing...) and only
// adds the extensions the runtime asked for. A runtime that rebuilds the create info may drop the chain (VDXR: device
// faults "write invalid at 0" in VR only, the game's buffer device addresses without the feature on).
static const VkDeviceCreateInfo *dev_game_ci;
static PFN_vkCreateDevice dev_real_create;
static VKAPI_ATTR VkResult VKAPI_CALL dev_create_hook(VkPhysicalDevice pd, const VkDeviceCreateInfo *rt,
                                                     const VkAllocationCallbacks *alloc, VkDevice *out) {
    const VkDeviceCreateInfo *g = dev_game_ci;
    if (!g) return dev_real_create(pd, rt, alloc, out);
    const char *names[256];
    uint32_t n = 0;
    for (uint32_t i = 0; i < g->enabledExtensionCount && n < 256; i++) names[n++] = g->ppEnabledExtensionNames[i];
    for (uint32_t i = 0; i < rt->enabledExtensionCount && n < 256; i++) {
        int have = 0;
        for (uint32_t k = 0; k < n; k++) have |= !strcmp(names[k], rt->ppEnabledExtensionNames[i]);
        if (!have) {
            names[n++] = rt->ppEnabledExtensionNames[i];
            rt_log("vr: the runtime adds the device extension %s", rt->ppEnabledExtensionNames[i]);
        }
    }
    int same_chain = rt->pNext == g->pNext, same_feat = rt->pEnabledFeatures == g->pEnabledFeatures;
    rt_log("vr: the runtime's device create info: %u extensions (the game's %u), %s pNext chain, %s features, %u queue "
           "families", rt->enabledExtensionCount, g->enabledExtensionCount, same_chain ? "the game's" : "ANOTHER",
           same_feat ? "the game's" : "other", rt->queueCreateInfoCount);
    for (const VkBaseInStructure *p = rt->pNext; p; p = p->pNext) {
        int in_game = 0;
        for (const VkBaseInStructure *q = g->pNext; q; q = q->pNext) in_game |= q->sType == p->sType;
        rt_log("vr: the runtime's device chain: sType %d%s", (int)p->sType, in_game ? " (the game has one)" : " (NOT in the game's)");
        if (p->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES)
            rt_log("vr:   timelineSemaphore %u", ((const VkPhysicalDeviceTimelineSemaphoreFeatures *)p)->timelineSemaphore);
        if (p->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES)
            rt_log("vr:   1.2 timelineSemaphore %u", ((const VkPhysicalDeviceVulkan12Features *)p)->timelineSemaphore);
    }
    for (const VkBaseInStructure *q = g->pNext; q; q = q->pNext) {
        if (q->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES)
            rt_log("vr: the game's 1.2 features: timelineSemaphore %u", ((const VkPhysicalDeviceVulkan12Features *)q)->timelineSemaphore);
    }
    VkDeviceCreateInfo ci = *g;
    ci.enabledExtensionCount = n, ci.ppEnabledExtensionNames = names;
    return dev_real_create(pd, &ci, alloc, out);
}
static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL dev_gipa(VkInstance inst, const char *name) {
    if (!strcmp(name, "vkCreateDevice")) {
        dev_real_create = (PFN_vkCreateDevice)vkGetInstanceProcAddr(inst, name);
        return (PFN_vkVoidFunction)dev_create_hook;
    }
    return vkGetInstanceProcAddr(inst, name);
}

VkResult vr_vk_create_device(VkPhysicalDevice pd, const VkDeviceCreateInfo *ci, VkDevice *out) {
    if (!X.vki || !X.vkp || pd != X.vkp) return VK_ERROR_INITIALIZATION_FAILED;
#ifdef _WIN32
    if (X.d3d) {   // the game's own device, with the win32 external memory and semaphores for the bridge
        const char *names[256];
        uint32_t n = 0;
        for (uint32_t i = 0; i < ci->enabledExtensionCount && n < 250; i++) names[n++] = ci->ppEnabledExtensionNames[i];
        static const char *const add[] = {"VK_KHR_external_memory_win32",
                                          "VK_KHR_external_semaphore_win32"};
        for (unsigned a = 0; a < 2; a++) {
            int have = 0;
            for (uint32_t k = 0; k < n; k++) have |= !strcmp(names[k], add[a]);
            if (!have) names[n++] = add[a];
        }
        VkDeviceCreateInfo c2 = *ci;
        c2.enabledExtensionCount = n, c2.ppEnabledExtensionNames = names;
        VkResult r = vkCreateDevice(pd, &c2, NULL, out);
        if (r != VK_SUCCESS) {
            rt_log("vr: vkCreateDevice with the external memory extensions failed (%d)", (int)r);
            return r;
        }
        X.vkd = *out;
        X.made_vk = 1;
        return VK_SUCCESS;
    }
#endif
    dev_game_ci = ci;
    XrVulkanDeviceCreateInfoKHR di = {.type = XR_TYPE_VULKAN_DEVICE_CREATE_INFO_KHR, .systemId = vr_xr.system,
                                      .pfnGetInstanceProcAddr = dev_gipa, .vulkanPhysicalDevice = pd,
                                      .vulkanCreateInfo = ci};
    VkResult vr = VK_SUCCESS;
    XrResult r = X.CreateVulkanDeviceKHR(vr_xr.instance, &di, out, &vr);
    dev_game_ci = NULL;
    if (XR_FAILED(r) || vr != VK_SUCCESS) {
        rt_log("vr: xrCreateVulkanDeviceKHR failed: %s (Vulkan %d)", vr_xr_result(r), (int)vr);
        return vr != VK_SUCCESS ? vr : VK_ERROR_INITIALIZATION_FAILED;
    }
    X.vkd = *out;
    X.made_vk = 1;
    return VK_SUCCESS;
}

// ---- spaces

static const XrPosef k_identity = {{0, 0, 0, 1}, {0, 0, 0}};

static XrSpace make_space(XrReferenceSpaceType type, XrPosef pose) {
    XrReferenceSpaceCreateInfo ci = {.type = XR_TYPE_REFERENCE_SPACE_CREATE_INFO, .referenceSpaceType = type,
                                     .poseInReferenceSpace = pose};
    XrSpace s = XR_NULL_HANDLE;
    XrResult r = X.CreateReferenceSpace(vr_xr.session, &ci, &s);
    if (XR_FAILED(r)) rt_log("vr: xrCreateReferenceSpace(%d) failed: %s", (int)type, vr_xr_result(r));
    return s;
}

// Recentre: the application space becomes LOCAL moved to the head's position and its heading (yaw only), so the
// game camera looks where the player looks and the virtual screen is in front of them.
static void recenter(XrTime t) {
    XrSpace local = make_space(XR_REFERENCE_SPACE_TYPE_LOCAL, k_identity);
    if (!local) return;
    XrSpaceLocation loc = {.type = XR_TYPE_SPACE_LOCATION};
    XrPosef p = k_identity;
    if (XR_SUCCEEDED(vr_fn.LocateSpace(X.view, local, t, &loc)) &&
        (loc.locationFlags & XR_SPACE_LOCATION_ORIENTATION_VALID_BIT) &&
        (loc.locationFlags & XR_SPACE_LOCATION_POSITION_VALID_BIT)) {
        XrQuaternionf q = loc.pose.orientation;
        // yaw of the head: the forward vector (-z) rotated, projected on the floor
        float fx = -2 * (q.x * q.z + q.w * q.y), fz = -(1 - 2 * (q.x * q.x + q.y * q.y));
        float yaw = atan2f(-fx, -fz);
        p.orientation = (XrQuaternionf){0, sinf(yaw / 2), 0, cosf(yaw / 2)};
        p.position = loc.pose.position;
    }
    XrSpace app = make_space(XR_REFERENCE_SPACE_TYPE_LOCAL, p);
    X.DestroySpace(local);
    if (!app) return;
    plat_mutex_lock(&X.space_lock);
    XrSpace old = X.app;
    X.app = app;
    plat_mutex_unlock(&X.space_lock);
    if (old) X.DestroySpace(old);
    rt_log("vr: recentred at %.2f %.2f %.2f", p.position.x, p.position.y, p.position.z);
}

int vr_xr_locate_eyes(XrView out[2]) {
    if (!vr_xr.running || !X.app) return 0;
    // the picture drawn now shows about two headset frames from the last predicted display time: the replay of this
    // frame, its present and the compositor's frame
    XrTime t = vr_xr.predicted + 2 * (vr_xr.period ? vr_xr.period : 11111111);
    XrViewLocateInfo li = {.type = XR_TYPE_VIEW_LOCATE_INFO, .viewConfigurationType = XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO,
                           .displayTime = t};
    XrViewState vs = {.type = XR_TYPE_VIEW_STATE};
    out[0] = (XrView){.type = XR_TYPE_VIEW};
    out[1] = (XrView){.type = XR_TYPE_VIEW};
    uint32_t n = 0;
    plat_mutex_lock_shared(&X.space_lock);
    li.space = X.app;
    XrResult r = vr_fn.LocateViews(vr_xr.session, &li, &vs, 2, &n, out);
    plat_mutex_unlock_shared(&X.space_lock);
    int ok = XR_SUCCEEDED(r) && n == 2 && (vs.viewStateFlags & XR_VIEW_STATE_ORIENTATION_VALID_BIT);
    // MKW_VR_FAKE_YAW=<degrees>:<seconds> (a test): the head turned left and right that much over that period, about
    // its centre, so a test without anyone in the headset sees what turning the head does (tools/vr_doubles.py)
    static double amp = -1, per;
    static int pitch;
    if (amp < 0) {
        const char *e = cfg_get("MKW_VR_FAKE_YAW");
        if (!e || sscanf(e, "%lf:%lf", &amp, &per) != 2 || per < 0) amp = 0, per = 1;   // seconds 0: held at that angle
        pitch = e && strstr(e, ":x") != NULL;   // <degrees>:<seconds>:x turns it up and down instead
    }
    // MKW_VR_FAKE_HEAD=1 (a test): the head straight ahead at its place, whatever way the idle headset looks; =2 both
    // eyes at the head's centre too (no eye distance: turning the head is then a pure rotation of the one camera, and
    // anything in the picture that changes beyond that follows the head where it must not)
    static int level = -1;
    if (level < 0) level = cfg_get("MKW_VR_FAKE_HEAD") ? atoi(cfg_get("MKW_VR_FAKE_HEAD")) : 0;
    if (ok && level) {
        XrVector3f a = out[0].pose.position, b = out[1].pose.position;
        float dx = b.x - a.x, dy = b.y - a.y, dz = b.z - a.z, half = level == 2 ? 0 : sqrtf(dx * dx + dy * dy + dz * dz) / 2;
        for (int e = 0; e < 2; e++) {
            out[e].pose.orientation = (XrQuaternionf){0, 0, 0, 1};
            out[e].pose.position = (XrVector3f){(a.x + b.x) / 2 + (e ? half : -half), (a.y + b.y) / 2, (a.z + b.z) / 2};
        }
    }
    if (ok && amp != 0) {
        double a = amp * 3.14159265358979 / 180 * (per > 0 ? sin(2 * 3.14159265358979 * (double)t * 1e-9 / per) : 1);
        float s = (float)sin(a / 2), c = (float)cos(a / 2), ca = (float)cos(a), sa = (float)sin(a);
        float cx = (out[0].pose.position.x + out[1].pose.position.x) / 2, cz = (out[0].pose.position.z + out[1].pose.position.z) / 2;
        for (int e = 0; e < 2; e++) {
            XrQuaternionf q = out[e].pose.orientation;   // (0, s, 0, c) * q, or (s, 0, 0, c) * q
            if (pitch) {
                out[e].pose.orientation = (XrQuaternionf){c * q.x + s * q.w, c * q.y - s * q.z, c * q.z + s * q.y, c * q.w - s * q.x};
                continue;   // the eyes' positions left (FAKE_HEAD=2 puts them at the centre)
            }
            out[e].pose.orientation = (XrQuaternionf){c * q.x + s * q.z, c * q.y + s * q.w, c * q.z - s * q.x, c * q.w - s * q.y};
            float dx = out[e].pose.position.x - cx, dz = out[e].pose.position.z - cz;
            out[e].pose.position.x = cx + ca * dx + sa * dz, out[e].pose.position.z = cz - sa * dx + ca * dz;
        }
    }
    return ok;
}

XrSpace vr_xr_app_space(void);
XrSpace vr_xr_app_space(void) { return X.app; }

// ---- the session

// MKW_VR_REFRESH: the headset's refresh rate. Each eye gets a new picture every other game frame (60 fps: 30 a second),
// so a rate that is a multiple of 60 shows each picture for the same number of refreshes; 72 Hz alternates 2 and 3
// and the world judders. auto: 120 Hz when offered, else 60 Hz-multiples, else the runtime's own.
static void pick_refresh(void) {
    if (!X.has_refresh) {
        rt_log("vr: the runtime cannot change the refresh rate (no XR_FB_display_refresh_rate); set 120 Hz in its own settings");
        return;
    }
    float rates[32];
    uint32_t n = 0;
    if (XR_FAILED(X.EnumerateDisplayRefreshRatesFB(vr_xr.session, 32, &n, rates)) || !n) return;
    const char *want = cfg_value("MKW_VR_REFRESH");
    float pick = 0;
    if (want && strcmp(want, "auto")) {
        float w = (float)atof(want);
        for (uint32_t i = 0; i < n; i++)
            if (fabsf(rates[i] - w) < 1) pick = rates[i];
    } else {
        for (uint32_t i = 0; i < n; i++) {
            float m = fmodf(rates[i] + 0.5f, 60.0f);
            if (m < 1.5f && rates[i] > pick && rates[i] <= 121) pick = rates[i];   // 60 or 120
        }
    }
    char list[160] = "";
    for (uint32_t i = 0; i < n && strlen(list) < sizeof list - 8; i++)
        snprintf(list + strlen(list), sizeof list - strlen(list), "%s%.0f", i ? " " : "", rates[i]);
    if (!pick) {
        rt_log("vr: refresh rates offered: %s; kept the runtime's", list);
        return;
    }
    XrResult r = X.RequestDisplayRefreshRateFB(vr_xr.session, pick);
    rt_log("vr: refresh rates offered: %s; asked for %.0f Hz: %s", list, pick, XR_SUCCEEDED(r) ? "ok" : vr_xr_result(r));
}

static void handle_state(XrSessionState s) {
    static const char *const names[] = {"unknown", "idle", "ready", "synchronized", "visible", "focused", "stopping",
                                        "loss pending", "exiting"};
    rt_log("vr: session %s", (unsigned)s < 9 ? names[s] : "?");
    if (s == XR_SESSION_STATE_READY) {
        XrSessionBeginInfo bi = {.type = XR_TYPE_SESSION_BEGIN_INFO,
                                 .primaryViewConfigurationType = XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO};
        XrResult r = X.BeginSession(vr_xr.session, &bi);
        if (XR_SUCCEEDED(r)) {
            plat_xchg32(&vr_xr.running, 1);
            plat_xchg32(&X.recenter, 1);
            pick_refresh();
            set_status("running in the headset (%s)", vr_cfg.stereo ? "stereo" : "virtual screen");
        } else rt_log("vr: xrBeginSession failed: %s", vr_xr_result(r));
    } else if (s == XR_SESSION_STATE_STOPPING) {
        plat_xchg32(&vr_xr.running, 0);
        X.EndSession(vr_xr.session);
        set_status("headset session stopped%s", "");
    } else if (s == XR_SESSION_STATE_EXITING || s == XR_SESSION_STATE_LOSS_PENDING) {
        plat_xchg32(&vr_xr.running, 0);
        plat_xchg32(&vr_xr.ended, 1);
        set_status("the headset session ended; playing on the desktop%s", "");
    }
}

static void poll_events(void) {
    for (;;) {
        XrEventDataBuffer ev = {.type = XR_TYPE_EVENT_DATA_BUFFER};
        if (X.PollEvent(vr_xr.instance, &ev) != XR_SUCCESS) break;
        switch (ev.type) {
        case XR_TYPE_EVENT_DATA_SESSION_STATE_CHANGED:
            handle_state(((XrEventDataSessionStateChanged *)&ev)->state);
            break;
        case XR_TYPE_EVENT_DATA_REFERENCE_SPACE_CHANGE_PENDING:
            plat_xchg32(&X.recenter, 1);   // the runtime's own recentre (Oculus button held)
            break;
        case XR_TYPE_EVENT_DATA_INSTANCE_LOSS_PENDING:
            plat_xchg32(&vr_xr.running, 0);
            plat_xchg32(&vr_xr.ended, 1);
            set_status("the OpenXR runtime is going away; playing on the desktop%s", "");
            break;
        default:
            break;
        }
    }
}

static void xr_main(void *arg) {
    (void)arg;
    uint64_t frames = 0;
    while (!plat_cas32(&X.stop, 0, 0) && !vr_xr.ended) {
        poll_events();
        if (!vr_xr.running) {
            plat_sleep_ms(20);
            continue;
        }
        XrFrameState fs = {.type = XR_TYPE_FRAME_STATE};
        XrFrameWaitInfo wi = {.type = XR_TYPE_FRAME_WAIT_INFO};
        XrResult r = X.WaitFrame(vr_xr.session, &wi, &fs);
        if (XR_FAILED(r)) {
            rt_log("vr: xrWaitFrame failed: %s", vr_xr_result(r));
            plat_sleep_ms(20);
            continue;
        }
        vr_xr.predicted = fs.predictedDisplayTime, vr_xr.period = fs.predictedDisplayPeriod;
        if (plat_xchg32(&X.recenter, 0) || (vr_cfg.controls && vr_input_recenter_pressed()))
            recenter(fs.predictedDisplayTime);
        XrFrameBeginInfo bi = {.type = XR_TYPE_FRAME_BEGIN_INFO};
        r = X.BeginFrame(vr_xr.session, &bi);
        if (XR_FAILED(r)) {
            rt_log("vr: xrBeginFrame failed: %s", vr_xr_result(r));
            continue;
        }
        if (vr_cfg.controls) vr_input_sync(fs.predictedDisplayTime);
        const XrCompositionLayerBaseHeader *layers[8];
        XrFrameEndInfo ei = {.type = XR_TYPE_FRAME_END_INFO, .displayTime = fs.predictedDisplayTime,
                             .environmentBlendMode = XR_ENVIRONMENT_BLEND_MODE_OPAQUE, .layers = layers};
        // vr_present_layers holds its lock until vr_present_layers_done: the swapchains stay alive through xrEndFrame
        extern void vr_present_layers_done(void);
        if (fs.shouldRender) ei.layerCount = (uint32_t)vr_present_layers(layers, fs.predictedDisplayTime);
        vr_xr_queue_lock();
        r = X.EndFrame(vr_xr.session, &ei);
        vr_xr_queue_unlock();
        if (fs.shouldRender) vr_present_layers_done();
        if (XR_FAILED(r)) rt_log("vr: xrEndFrame failed: %s", vr_xr_result(r));
        static XrDuration last_period;
        if (++frames == 1 || (fs.predictedDisplayPeriod && llabs(fs.predictedDisplayPeriod - last_period) > 200000))
            rt_log("vr: %s, %.1f Hz", frames == 1 ? "first headset frame" : "headset refresh now",
                   fs.predictedDisplayPeriod ? 1e9 / fs.predictedDisplayPeriod : 0.0);
        if (fs.predictedDisplayPeriod) last_period = fs.predictedDisplayPeriod;
    }
    rt_log("vr: xr thread ends after %llu headset frames", (unsigned long long)frames);
}

void vr_vk_device_ready(VkInstance inst, VkPhysicalDevice pd, VkDevice dev, uint32_t family, uint32_t queue_index) {
    if (!X.made_vk || vr_xr.session) return;
    X.family = family, X.qindex = queue_index;
    rt_log("vr: the session's queue: %s", queue_index ? "its own in the graphics family" : "the game's (shared)");
    XrGraphicsBindingVulkan2KHR gb = {.type = XR_TYPE_GRAPHICS_BINDING_VULKAN2_KHR, .instance = inst, .physicalDevice = pd,
                                      .device = dev, .queueFamilyIndex = family, .queueIndex = queue_index};
    XrSessionCreateInfo si = {.type = XR_TYPE_SESSION_CREATE_INFO, .next = &gb, .systemId = vr_xr.system};
#ifdef _WIN32
    XrGraphicsBindingD3D11KHR db = {.type = XR_TYPE_GRAPHICS_BINDING_D3D11_KHR};
    if (X.d3d) {
        if (!vr_d3d_create(&X.luid) || !vr_d3d_vulkan(dev, family)) {
            fail("the Direct3D 11 bridge", XR_ERROR_GRAPHICS_DEVICE_INVALID);
            return;
        }
        db.device = (ID3D11Device *)vr_d3d_device();
        si.next = &db;
    }
#endif
    XrResult r = X.CreateSession(vr_xr.instance, &si, &vr_xr.session);
    if (XR_FAILED(r)) {
        vr_xr.session = XR_NULL_HANDLE;
        fail("xrCreateSession", r);
        return;
    }
    X.view = make_space(XR_REFERENCE_SPACE_TYPE_VIEW, k_identity);
    X.app = make_space(XR_REFERENCE_SPACE_TYPE_LOCAL, k_identity);
    if (vr_cfg.controls && !vr_input_setup()) {
        rt_log("vr: the VR controllers are not available; the gamepad and keyboard still play");
        vr_cfg.controls = 0;
    }
    X.thread = plat_thread_new(xr_main, NULL, "vr xr");
    if (!X.thread) rt_log("vr: cannot start the XR thread");
    set_status("session created, waiting for the headset%s", "");
}

void vr_vk_shutdown(void) {
    if (!vr_xr.session) return;
    plat_xchg32(&X.stop, 1);
    if (vr_xr.running) X.RequestExitSession(vr_xr.session);
    if (X.thread) plat_thread_join(X.thread), X.thread = NULL;
    vr_present_shutdown();
    if (X.app) X.DestroySpace(X.app), X.app = XR_NULL_HANDLE;
    if (X.view) X.DestroySpace(X.view), X.view = XR_NULL_HANDLE;
    X.DestroySession(vr_xr.session);
    vr_xr.session = XR_NULL_HANDLE;
#ifdef _WIN32
    if (X.d3d) vr_d3d_shutdown();
#endif
    plat_xchg32(&vr_xr.running, 0);
}
