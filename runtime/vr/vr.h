// SPDX-License-Identifier: GPL-3.0-or-later
// OpenXR VR for mkw-recomp: a port of Wiicompiled VR PLUS (heurazy/Wiicompiled_VR-PLUS, GPL-3.0) to Mario Kart World.
// The Wii port renders through Aurora/Dawn and the Wii game's GX camera; here the same features sit on mkw-recomp's
// own Vulkan back end and on the scene camera block of MK World's shaders (vertex c4, 0x980 bytes, vk_temporal.c).
//
// How the parts meet:
//  - vk_device.c creates the Vulkan instance and device through OpenXR (XR_KHR_vulkan_enable2) when MKW_VR is on,
//    then vr_vk_device_ready() starts the session and the "vr xr" thread, which paces the headset (xrWaitFrame,
//    xrBeginFrame, xrEndFrame) at its own refresh rate.
//  - Stereo is alternate-eye rendering: each game frame is drawn for one eye. While the replay records a frame, the
//    first draw that binds the scene camera calls vr_cam_patch(), which samples the head pose for that frame's eye and
//    rewrites the camera block in the frame's uniform snapshot (view, projection and their products), so the GPU draws
//    the game's world from the eye. The game's CPU-side culling still uses its own camera, widened by the race FOV
//    patch (patches.c host_camera_fov) so a turned head finds the world there.
//  - The present thread copies each game picture into that eye's OpenXR swapchain (vr_present_record), with the pose
//    it was drawn from; the compositor reprojects both eyes to the current head pose. Frames without a scene camera
//    (menus, movies) go to a virtual screen (a quad layer) instead.
//  - vr_input_merge() adds the VR controllers to player 1's pad (input.c poll_merged).
// Every entry is safe to call when VR is off: it does nothing.
#pragma once
#include <stdint.h>
#include <vulkan/vulkan.h>

#ifdef __cplusplus
extern "C" {
#endif

// MKW_VR (mkw.ini [vr] vr = 1): VR asked for. Read once.
int vr_wanted(void);
// 1 while an OpenXR session exists (the device was made through OpenXR and the session was created).
int vr_active(void);

// ---- Vulkan through OpenXR (gfx/vk/device/vk_device.c)
// The instance: through xrCreateVulkanInstanceKHR when VR is wanted and an OpenXR runtime answers. Returns
// VK_ERROR_INITIALIZATION_FAILED when VR is not used (the caller then makes the instance itself). *used says
// whether OpenXR made it.
VkResult vr_vk_create_instance(const VkInstanceCreateInfo *ci, VkInstance *out, int *used);
// The physical device the headset is on (xrGetVulkanGraphicsDevice2KHR), VK_NULL_HANDLE without VR.
VkPhysicalDevice vr_vk_physical_device(VkInstance inst);
// The device through xrCreateVulkanDeviceKHR; VK_ERROR_INITIALIZATION_FAILED when VR is not used.
VkResult vr_vk_create_device(VkPhysicalDevice pd, const VkDeviceCreateInfo *ci, VkDevice *out);
// The device is ready: the session is created on (family, queue_index) and the XR thread starts.
void vr_vk_device_ready(VkInstance inst, VkPhysicalDevice pd, VkDevice dev, uint32_t family, uint32_t queue_index);
// Before the device goes: the session and its swapchains end.
void vr_vk_shutdown(void);

// ---- the scene camera (gfx/vk/exec, replay thread and its chunk threads)
// A draw binds a uniform block of `size` bytes at guest address `addr` for its vertex stage c4, into a pass of
// pass_w x pass_h with a depth target (scene_pass). map: the snapshot bytes the GPU will read for it (write-combined,
// written once per submission), host: the snapshot's cached host copy (or NULL). Patches the block in place for
// the frame's eye. Thread-safe.
void vr_cam_patch(uint64_t addr, uint64_t size, uint32_t pass_w, uint32_t pass_h, uint8_t *map, uint8_t *host,
                  uint64_t snapshot_gen);
// The replay reached the frame's present (vk_backend.c present_image): what this frame was drawn with is sealed
// under `frame` for the present thread.
void vr_frame_seal(uint64_t frame);
// Native stereo (MKW_VR_NATIVE_STEREO, vk_backend.c): each race frame is replayed twice, the left eye and then the
// right. vr_native_stereo: on (VR running in stereo). vr_cam_pass: the replay thread, the
// eye the recordings that follow draw (0 the frame's first replay, 1 its second). vr_frame_seal_eye2: the second
// replay's record, under frame | VR_FRAME_EYE2 for the present thread.
#define VR_FRAME_EYE2 (1ull << 62)
int vr_native_stereo(void);
void vr_cam_pass(int eye);
void vr_frame_seal_eye2(uint64_t frame);
int vr_frame_was_stereo(uint64_t frame);   // the frame sealed was drawn for an eye (not the virtual screen)
// The race camera's vertical FOV for the game (patches.c host_camera_fov): the angle the game asked for, widened
// when VR culling wants it. Radians.
float vr_game_fov(float asked);
void vr_cam_cpu_view(float *view3x4, float *source3x4, float aspect);   // the race camera's view turned by the eye's pose (patches.c)
void vr_fp_scan(const uint64_t *x, const float *view3x4);   // MKW_VR_KARTSCAN diagnostic (vr_fp.c)
// First person (vr_fp.c): the kart's pose read at the race camera (x21: the camera set); a race on; first person on
// in it; the right stick's click; the seat's view for vr_cam_cpu_view
void vr_fp_kart(uint64_t x21);
int vr_fp_in_race(void);
int vr_fp_active(void);
void vr_fp_toggle(void);
int vr_fp_view(double V[16]);
// A draw outside the scene's passes binds a uniform block for its vertex stage: the 2D layouts' camera in it is placed
// on the HUD's plane for the frame's eye (race frames only). Same arguments as vr_cam_patch's.
void vr_ui_patch(uint64_t size, uint8_t *map, uint8_t *host, uint64_t snapshot_gen);
// The menu screen's touch (sdk/ov/ov_touch.c): 1 and the point in the game's touch coordinates while a controller's
// trigger touches the screen it points at.
int vr_touch_get(int *x, int *y);

// ---- present (gfx/nvn/host/gfx_present.c, "vk present" thread)
// The present thread starts frame `frame`'s picture (vk_backend.c present_main).
void vr_present_begin(uint64_t frame);
// Records into cb the copy of the picture (src, rectangle x, y, w, h) into its OpenXR swapchain image. src is in
// `layout` (GENERAL or TRANSFER_SRC_OPTIMAL) and stays so.
void vr_present_record(VkCommandBuffer cb, VkImage src, VkImageLayout layout, VkFormat fmt, int x, int y, int w, int h);
// With a queue of its own for OpenXR, the copy goes there after the present's submission: that submission also
// signals *out (a timeline value of VR's) when this returns 1.
int vr_present_signal(VkSemaphoreSubmitInfo *out);
// The command buffer above was submitted (under the queue lock or not): the swapchain image is released.
void vr_present_submitted(int ok);
// Native stereo: the right eye's picture (src in GENERAL, its crop or the whole w x h) into its swapchain alone, in a
// submission of its own on the game's queue (present thread, after vr_present_begin(frame | VR_FRAME_EYE2)).
int vr_input_pad(uint64_t *buttons, int32_t sl[2]);   // the in-game menu's pad: the controllers' buttons, left stick
void vr_present_shot(void);   // the next stereo frame's eyes saved in vrshots/live*.png
void vr_present_record_menu(VkCommandBuffer cb, VkImage swap, int x, int y, int w, int h, VkFormat fmt, int pw, int ph);
void vr_present_eye_only(VkImage src, VkFormat fmt, int w, int h, const int crop[4]);

// ---- input (input/input.c poll_merged, any thread)
void vr_input_merge(uint64_t *buttons, int32_t sl[2], int32_t sr[2]);
void vr_haptic_game(int side, float amp);   // the game's vibration of player 1's side (0 left, 1 right) to the controllers

// ---- status for the menu and logs
const char *vr_status(void);

#ifdef __cplusplus
}
#endif
