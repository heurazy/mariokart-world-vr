# runtime/vr

OpenXR VR for Mario Kart World: the port of [Wiicompiled VR PLUS](https://github.com/heurazy/Wiicompiled_VR-PLUS)
(GPL-3.0; Mario Kart Wii on WiiCompiled, Aurora and D3D12) onto mkw-recomp's own Vulkan back end. **Because of that
origin these files are GPL-3.0-or-later**, and so is a build that contains them: this is a personal fork, not a change
for upstream mkw-recomp (MIT, whose `AGENTS.md` refuses GPL code).

Off by default: `vr = 1` in `mkw.ini`'s `[vr]` section (or `MKW_VR=1`), an OpenXR runtime (SteamVR, Virtual Desktop's
VDXR, Oculus/Meta, WMR...) and `openxr_loader.dll` beside `mkw.exe` (Khronos's OpenXR SDK release, `x64/bin`). A start
that fails (no loader, no headset, a runtime without `XR_KHR_vulkan_enable2`) plays on the desktop, unless
`vr_required = 1`.

| File | What it is |
|---|---|
| `vr.h` | The entries the rest of the runtime calls, each a no-op without VR: Vulkan through OpenXR (`gfx/vk/device/vk_device.c`), the scene camera (`gfx/vk/exec/vk_temporal.c` `vk_tmp_draw`), the frame boundary (`gfx/vk/device/vk_backend.c`), the present (`gfx/nvn/host/gfx_present.c`), the input (`input/input.c` `poll_merged`) and the race FOV (`core/boot/patches.c` `host_camera_fov`) |
| `vr_int.h` | What the VR files share: the loader's functions, the session state, the settings, a frame's record (eye, pose, field of view) |
| `vr_xr.c` | The loader loaded at run time, the instance and headset, `xrCreateVulkanInstanceKHR` / `xrCreateVulkanDeviceKHR` / `xrGetVulkanGraphicsDevice2KHR`, the session on the game's graphics queue (OpenXR's queue use under `vk_queue_lock`), the recentred application space, and the `vr xr` thread: events, `xrWaitFrame` / `xrBeginFrame` / `xrEndFrame` at the headset's rate |
| `vr_cam.c` | Alternate-eye stereo: the first scene draw of a frame that binds the camera block (vertex c4, 0x980 bytes) picks the frame's eye (even frames left, odd right), samples its pose, and rewrites the block in that submission's uniform snapshot (`vk_usnap_bytes`): view, projection from the eye's field of view widened to the picture's 16:9, view-projection, inverse view, previous view-projection. Over the first 60 frames it learns which other rows hold matrices derived from those (inverse projection, inverse view-projection, the camera's position...) and rewrites them as well. `vr_frame_seal` hands the record to the present; `vr_game_fov` widens the race camera for the game's culling |
| `vr_d3d11.c` | The default session on Windows: a D3D11 device of ours on the headset's adapter (matched by LUID), four D3D11 textures shared with the game's Vulkan device and a shared D3D11 fence imported as a timeline semaphore; the present copies the picture into one, its submission signals the fence, D3D11 waits for it and copies the texture into the swapchain image |
| `vr_present.c` | Three swapchains (left eye, right eye, virtual screen) of the picture's size; the copy from the game's picture recorded into the present's command buffer, the image released after its submission; the layers for `xrEndFrame`: a projection layer with each eye's last picture and the pose it was drawn from, or, without a stereo picture for a second (menus, movies), a quad in front of the player |
| `vr_input.c` | OpenXR actions for Quest Touch, Index, Vive, WMR and the simple profile, synced by the XR thread, added to player 1's pad |

## Settings (`[vr]` in `mkw.ini`, read at start)

| Key | Default | Meaning |
|---|---|---|
| `vr` | `0` | VR on |
| `vr_required` | `0` | a failed VR start stops the game instead of playing on the desktop |
| `vr_mode` | `stereo` | `stereo`: the races in 3D around the player; `screen`: everything on the virtual screen |
| `vr_world_scale` | `1` | game units in one real metre (the eyes' distance and the head's movement in the world). MK World's unit is a metre: the race camera moves 25-45 units a second (`vr: game camera speed` in the log). Changed live with the right stick (below) and saved |
| `vr_interop` | `d3d11` | the session's graphics: `d3d11` (the game keeps its own Vulkan device; its pictures reach the runtime through shared D3D11 textures and a shared fence, `vr_d3d11.c`) or `vulkan` (the device made through `XR_KHR_vulkan_enable2`; with Virtual Desktop it lost the device within a minute) |
| `vr_refresh` | `auto` | the headset's refresh rate through `XR_FB_display_refresh_rate` where the runtime offers it; `auto`: 120 or 60 Hz, so each eye's picture (30 a second at 60 fps) stays up for an even number of refreshes. Virtual Desktop offers only its own rate: set 120 Hz in its streaming settings |
| `vr_ipd_scale` | `100` | the eyes' distance in percent (more: the world looks smaller) |
| `vr_position` | `1` | the head's position moves the camera (`0`: rotation only) |
| `vr_game_fov` | `0` | the race camera's vertical FOV for the game's own culling; `0` fits it to both eyes' views plus `vr_cull_margin` |
| `vr_cull_margin` | `3` | degrees kept on each side of the headset's view by the game's culling (the head turns between the camera and the display) |
| `vr_comfort` | `0` | `1`: the race camera's pitch and roll removed (level horizon, heading and position only follow the kart) |
| `vr_menu_comfort` | `1` | the same in the title and main menu only (their phases from core/diag/seqwatch.c, whose watch goes on in VR) |
| `vr_hud_distance` | `1.5` | metres to the plane the race HUD is drawn on (each eye's 2D camera aimed at it, so it is not doubled) |
| `vr_hud_width` | `1.5` | that plane's width in metres |
| `vr_stereo_menus` | `0` | `1`: menus with a 3D scene in stereo too; `0`: every frame without the race camera goes to the anchored virtual screen |
| `vr_pointer` | `1` | a controller's aim ray over the virtual screen; its trigger touches the game's touch screen there |
| `vr_touch_width`, `vr_touch_height` | `1920`, `1080` | the touch screen's coordinate space the pointer maps onto |
| `vr_screen_distance` | `2.0` | the virtual screen's distance, metres |
| `vr_screen_width` | `2.4` | its width, metres |
| `vr_controls` | `1` | the VR controllers play as player 1 |
| `vr_symmetric` | `1` | each eye's picture centred on the eye's axis, holding all of its view. MK World's screen-space passes rebuild view rays from depth with the half-angle tangents only (camera block row 17): with the headset's off-centre views the sky came out the same in both eyes and the shadows to opposite sides of the karts. `0`: the headset's own off-centre views (fewer wasted pixels, doubled sky and shadows) |

## Measuring double vision without the headset on

`MKW_VR_SHOTS=<from>:<count>` saves that many eye pictures (`vrshots/`, half size) from the from-th stereo picture on and
logs the view and field of view each was drawn with. `MKW_VR_FAKE_HEAD=1` puts the idle headset's head straight ahead
(the kart and its shadow in view), `MKW_VR_FAKE_YAW=<degrees>:<seconds>` turns it to and fro, `MKW_VR_CAMDUMP=<n>` logs
the scene camera block at the n-th main pass. `tools/vr_doubles.py` (numpy, pillow, opencv-python) then matches each
picture's features with the other eye's pictures before and after it and flags those beyond infinity or off in height,
in the sky and below (exit status 1 and `DOUBLE:` lines when found; `--out` marks them on the pictures):

    MKW_VR=1 MKW_QUICK_RACE=gp MKW_VR_SHOTS=1100:11 MKW_VR_FAKE_HEAD=1 MKW_VR_FAKE_YAW=25:3 timeout 75 ./mkw.exe --play > run.txt
    uv run --with numpy --with pillow --with opencv-python python tools/vr_doubles.py <game dir> --log run.txt --out shots

The countdown (`MKW_VR_SHOTS=560:9`) has the most near features. For what follows the head where it should not (the sky,
the shadows): `MKW_VR_FAKE_HEAD=2 MKW_VR_FAKE_YAW=<degrees>:0` holds the head turned; two runs, 0 and 40 degrees, give
the same scene seen turned, and one picture warped onto the other by the rotation should match. `MKW_VR_CAMSCAN=shot:<n>`
with `MKW_VR_BLOCKDUMP=1` writes every bound block of the frames just before the first picture to `camdump/` (raw floats,
by stage, slot, size and pass): search them for the game's projection numbers left unpatched.

The game's projection is not constant in a race: before the countdown its camera widens (P00 0.335 to 0.288) and shifts
down (P12 0 to -0.18). The blocks that rebuild view rays from depth hold it in several forms, each rewritten for the eye:
the inverse projection with its shift in another cell or inline (`centred_inv`), the 0x300 scene block's row 40 (shift
and tangents), the 0x300 screen-space frustum (corner rays), and the camera block copies' rows 16-17 (also when met after
the frame's seal). Left as the game's, the kart shadows were drawn larger and slid outward as the head turned.
`MKW_VR_FRUSTUM=0` leaves the last three as the game made them.

## Controls

| Controller | Switch | In the race |
|---|---|---|
| right trigger, A | A | accelerate, confirm |
| left trigger, B | B | brake / reverse, back |
| right grip | R | drift, hop |
| left grip | L | item |
| X / Y | X / Y | |
| left stick | left stick | steer, menus |
| right stick | right stick | camera |
| menu (left) | + | pause |
| left stick click | − | |
| right stick click | | let go: recentre the view; held with the right stick up/down: the world smaller/larger (`vr_world_scale`, saved when let go) |

## The Wii port's features and where they stand here

| Wiicompiled VR PLUS | Here |
|---|---|
| OpenXR session, D3D12 / Vulkan binding, desktop fallback, `required` | done (Vulkan, `vr_xr.c`) |
| Stereo race view with head tracking | done: alternate-eye through the scene camera (`vr_cam.c`); each eye at half the game's frame rate |
| Virtual screen for menus (`hud_virtual_screen`, `flat_screen`) | done (`vr_present.c`) |
| Controller profiles: Quest, Index, Vive, WMR | done (`vr_input.c`), Wii Remote mapping replaced by the Switch's |
| Recentre, world scale, IPD, screen size and distance | done (settings above) |
| Course object culling from the player's view | yes in races: the head turns the race camera itself (`vr_cam_cpu_view`, core/boot/patches.c host_camera_fov) and its FOV is fitted to the headset (`vr_cull_margin`); menus keep the GPU path |
| First-person cockpit camera, hiding the driver's head, character heights | to do: needs MK World's kart and driver objects found in the executable (`tools/analisis/bin`) |
| Hand steering (grab the wheel or handlebars), native wheel animation | to do: needs the controller poses (an action space per hand) and the kart's steering wheel bone |
| Character body IK | to do: needs the driver's skeleton in MK World's model format |
| HUD on the left hand, first-person HUD ahead of the seat | to do: needs the HUD drawn apart from the 3D picture (the layout pass, `patches.c` `host_ui_proj`) |
| VR pointer on the menus | written (`vr_input.c` aim poses, `vr_present.c` beam and dot layers, `sdk/ov/ov_touch.c` touch); to verify in the headset |
| Spatial VR settings menu, tutorials | to do: through the in-game menu's overlay (ImGui) drawn into a quad layer |
| Adaptive resolution, sharpening, refresh preference | partly: the game's own `MKW_RESOLUTION`, FSR and DLSS settings apply to each eye |
| USB wheels and pedals | already in mkw-recomp (`input/wheel.c`) |
| Retro Rewind / WheelWizard, Quest standalone APK | not applicable (Mario Kart Wii only; Android) |
