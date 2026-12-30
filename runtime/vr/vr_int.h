// SPDX-License-Identifier: GPL-3.0-or-later
// Shared between vr_xr.c (OpenXR), vr_cam.c (the scene camera) and vr_present.c (the swapchains).
#pragma once
#include <stdint.h>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <d3d11.h>
#define XR_USE_GRAPHICS_API_D3D11
#endif
#include <vulkan/vulkan.h>
#define XR_USE_GRAPHICS_API_VULKAN
#include "openxr.h"
#include "openxr_platform.h"
#include "vr.h"

// What one game frame was drawn with: stereo frames carry the eye, the eye's pose in the application space and the
// field of view its projection was made from (the picture's own, wider than the eye's to keep its 16:9 shape).
typedef struct {
    uint64_t frame;
    int stereo, eye;
    XrPosef pose;
    XrFovf fov;
    float view[12];   // race frames: the game camera's view with the head in it (world to eye, rows), for tests
} VrFrameRec;

// ---- vr_xr.c
typedef struct {
    // the loader's entry points
    PFN_xrGetInstanceProcAddr GetInstanceProcAddr;
    PFN_xrEnumerateSwapchainFormats EnumerateSwapchainFormats;
    PFN_xrCreateSwapchain CreateSwapchain;
    PFN_xrDestroySwapchain DestroySwapchain;
    PFN_xrEnumerateSwapchainImages EnumerateSwapchainImages;
    PFN_xrAcquireSwapchainImage AcquireSwapchainImage;
    PFN_xrWaitSwapchainImage WaitSwapchainImage;
    PFN_xrReleaseSwapchainImage ReleaseSwapchainImage;
    PFN_xrLocateViews LocateViews;
    PFN_xrLocateSpace LocateSpace;
    PFN_xrResultToString ResultToString;
} VrXrFns;
extern VrXrFns vr_fn;

typedef struct {
    XrInstance instance;
    XrSystemId system;
    XrSession session;
    volatile int32_t running;     // between xrBeginSession and xrEndSession
    volatile int32_t ended;       // the session is gone for good (exit, loss): VR stays off until restart
    XrTime predicted;             // the last xrWaitFrame's predicted display time
    XrDuration period;            // and its display period
    uint32_t rec_w, rec_h;        // the runtime's recommended eye size
} VrXr;
extern VrXr vr_xr;

// The eyes' views for a picture about to be drawn: their poses in the application space at the display time the
// game frame will likely reach, and the runtime's fields of view. 0 when the session does not run.
int vr_xr_locate_eyes(XrView out[2]);
// Under the queue lock (vk_queue_lock): OpenXR Vulkan runtimes may submit on the session's queue.
void vr_xr_queue_lock(void);
void vr_xr_queue_unlock(void);
int vr_xr_dedicated(void);   // the session has a queue of its own
void vr_xr_queue_info(uint32_t *family, uint32_t *index, VkDevice *dev);
const char *vr_xr_result(XrResult r);
// The settings, read once at start (vr_xr.c read_cfg).
typedef struct {
    int stereo;                // MKW_VR_MODE stereo (1) or screen (0)
    float units_per_meter;     // MKW_VR_WORLD_SCALE: game units in one real metre
    float ipd_scale;           // MKW_VR_IPD_SCALE, percent / 100
    float screen_distance;     // MKW_VR_SCREEN_DISTANCE, metres
    float screen_width;        // MKW_VR_SCREEN_WIDTH, metres
    float game_fov_deg;        // MKW_VR_GAME_FOV: the race camera's vertical FOV for the game's own culling (0: fitted)
    float cull_margin_deg;     // MKW_VR_CULL_MARGIN: degrees on each side of the headset's view kept by that culling
    float hud_distance;        // MKW_VR_HUD_DISTANCE, metres: the race HUD's plane (vr_cam.c vr_ui_patch)
    float hud_width;           // MKW_VR_HUD_WIDTH, metres
    int stereo_menus;          // MKW_VR_STEREO_MENUS: menus with a 3D scene in stereo (else on the virtual screen)
    int pointer;               // MKW_VR_POINTER: the controllers' pointer on the menu screen (vr_input.c)
    int touch_w, touch_h;      // MKW_VR_TOUCH_WIDTH/HEIGHT: the game's touch coordinates
    int follow_height;         // MKW_VR_POSITION: the head's position moves the camera (1) or only its rotation (0)
    int controls;              // MKW_VR_CONTROLS: the VR controllers drive player 1
} VrCfg;
extern VrCfg vr_cfg;

// ---- vr_present.c (the present thread's side of the swapchains, read by the XR thread's frame loop)
// The layers for xrEndFrame at display time t; returns how many (0..2) were written to layers[].
int vr_present_layers(const XrCompositionLayerBaseHeader **layers, XrTime t);
void vr_present_shutdown(void);
// The last frame's record (vr_cam.c), taken by the present thread.
int vr_frame_take(uint64_t frame, VrFrameRec *out);

// ---- vr_d3d11.c (Windows): the session over Direct3D 11, the game's pictures through shared textures and a fence
int vr_d3d_mode(void);                          // vr_xr.c: the session is a D3D11 one
int vr_d3d_create(const void *luid);            // the D3D11 device on the adapter with this LUID
void *vr_d3d_device(void);                      // its ID3D11Device
int vr_d3d_vulkan(VkDevice dev, uint32_t family);   // the game's device is up: import the shared fence
int vr_d3d_slot(uint32_t w, uint32_t h, VkImage *img);   // a free bridge slot for the picture, -1 none
uint64_t vr_d3d_record(VkCommandBuffer cb, int k, VkImage src, VkImageLayout layout, VkFormat fmt, int x, int y, int w, int h);
VkSemaphore vr_d3d_semaphore(void);
void vr_d3d_copy(void *dst_texture, int k, uint64_t value);   // under vr_xr_queue_lock
void vr_d3d_shutdown(void);
void vr_d3d_capture(int k, uint64_t value, const char *path);   // MKW_VR_SHOTS: a bridge slot as PNG

// ---- vr_input.c
int vr_input_setup(void);   // before the session's action sets are attached: after xrCreateSession
void vr_input_sync(XrTime t);   // the XR thread, each frame while focused
int vr_input_recenter_pressed(void);   // a press of the recenter button since the last call
// The pointer for the layers (XR thread): its ray's origin and end in the application space, *hit when it ends on the
// menu screen. 0 when there is none to draw.
int vr_input_pointer(float origin[3], float end[3], int *hit);
int vr_input_hands(XrPosef pose[2], int ok[2], int held[2], float wheel[5]);   // the first-person hands (vr_input.c)
// ---- vr_present.c, for the pointer: the menu screen is what the headset shows; its quad (centre at -distance on z)
int vr_present_screen_shown(void);
void vr_present_screen_rect(float *distance, float *width, float *height);
void vr_d3d_fill(void *texture, uint32_t w, uint32_t h, const void *rgba);   // under vr_xr_queue_lock
// vr_body.c: the driver's body in first person (the arms on the hands, the head hidden)
int vr_body_frame(uint64_t arr, const float kart[12], const float eye_off[2], float eye[3], float wheel[4], float E12[12],
                  float Er12[12]);   // E12: the seat on the body drawn; Er12: the roll the horizon follows
void vr_body_finish(const double S[12], const float *rim);   // rim: the wheel drawn (vr_wheel_rim: c, n, r) or 0
void vr_body_reset(void);
uint64_t vr_body_find_fskl(uint64_t arr);             // the FSKL naming the bones at arr, or 0
void vr_body_wheel_tilt(float tilt);                  // the wheel drawn's tilt (vr_wheel.c), radians, top toward the driver
int vr_body_wheel_world(float out[3]);                // the driver's hands' wheel as it sat, in the world, this frame
int vr_wheel_probe(uint64_t arr);                     // the bones at arr are a kart's (vr_wheel.c)
void vr_wheel_frame(uint64_t kart, const float *wc, float angle);   // the kart's wheel turned (wc 0: none found)
void vr_wheel_lost(void);
int vr_wheel_rim(float c[3], float n[3], float *r);   // the rim found, in the world: centre, axis toward the driver, radius
void vr_body_log_skel(uint64_t arr);
int vr_body_probe(uint64_t arr, int *nbones, int *head);   // the search: a named skeleton with arms and a head
void vr_input_wheel_geom(float down, float fwd, float r);   // vr_input.c: the held wheel where the game's is
int vr_input_wheel_rim(const float c[3], const float n[3], float r);   // vr_input.c: the held wheel on the rim drawn (app space)
