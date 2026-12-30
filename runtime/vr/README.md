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
| `vr_input.c` | OpenXR actions for Quest Touch, Index, Vive, WMR and the simple profile, synced by the XR thread, added to player 1's pad; the hands' grip poses and the steering wheel (first person) |
| `vr_fp.c` | First person: the player's kart's pose read at the race camera, the seat's view in place of the game's, the driver's skeleton found |
| `vr_body.c` | First person: the driver's body (the Wii port's character body IK): its skeleton named from its FSKL, the seat latched, the arms on the hands, the head hidden |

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
| `vr_menu_nav` | `1` | the pointer moves the menus' own cursor (D-pad presses towards it) and its trigger presses A: the menus take no touch (below) |
| `vr_touch_width`, `vr_touch_height` | `1920`, `1080` | the touch screen's coordinate space the pointer maps onto |
| `vr_screen_distance` | `2.0` | the virtual screen's distance, metres |
| `vr_screen_width` | `2.4` | its width, metres |
| `vr_controls` | `1` | the VR controllers play as player 1 |
| `vr_symmetric` | `1` | each eye's picture centred on the eye's axis, holding all of its view. MK World's screen-space passes rebuild view rays from depth with the half-angle tangents only (camera block row 17): with the headset's off-centre views the sky came out the same in both eyes and the shadows to opposite sides of the karts. `0`: the headset's own off-centre views (fewer wasted pixels, doubled sky and shadows) |

## The VR tab of the in-game menu

The menu (F1; in the headset the left controller's menu button held with a click of the left stick, the pad's Minus
and Plus) has a VR tab (`ui/menu/settings_tabs.cpp` `tab_vr`), saved in `mkw.ini` `[vr]` (`[display]` for the
resolution); all but the resolution apply at once (`vr_fp.c`, `vr_body.c`, `vr_input.c` and `vr_wheel.c` read them
again when `cfg_version` changes). A setting the environment fixes is greyed out (`Start-VR.bat` no longer sets
`MKW_RESOLUTION`):

| Row | Key | Values |
|---|---|---|
| Render resolution | `MKW_RESOLUTION` | 1080, 1440, 1800, 2160 (restart) |
| Race camera | `MKW_VR_CAMERA` | `first` (first person), `game` (behind the kart); the right stick's click still switches |
| First-person motion | `MKW_VR_FP_COMFORT` | `big` (strong stomach: the view rides on the kart drawn, its bounce, lean, drift's turn and roll on rails and walls, not the tricks' flips), `good` (half the turn and the bounce, eased over 0.25-0.4 s, the eyes' height over 0.12 s), `small` (sensitive stomach: the kart's pose alone, the horizon level, the eyes' height eased over 0.3 s). The body always sits on the kart drawn |
| Driver's body | `MKW_VR_BODY_VIEW` | `full`, `arms` (all but the arms to a point between the shoulders), `hands` (the arms each to its wrist too) |
| Hand size | `MKW_VR_BODY_HAND` | 0.3-1.2 (0.65) |
| Lean with the headset | `MKW_VR_BODY_LEAN` | on, off |
| Hands on the wheel | `MKW_VR_WHEEL_SNAP` | 0-1 (0.8) |
| Kart's wheel turns | `MKW_VR_WHEEL_TURN` | on, off |
| Controller vibration, grab pulse | `MKW_VR_RUMBLE`, `MKW_VR_GRAB_PULSE` | percent (100, 60) |

While the menu is open the window's picture with the menu over it goes to the virtual screen instead of the eyes
(`vr_present.c` `vr_present_record_menu`: scaled into an image of the picture's size, so the swapchains keep theirs),
and the controllers' buttons and left stick work it (`input.c` `input_pad_read`, `vr_input.c` `vr_input_pad`).

## Native stereo (both eyes every frame)

`MKW_VR_NATIVE_STEREO` (on by default): each race frame is drawn for both eyes instead of one eye a frame. With one
eye a frame the two eyes' pictures are 1/60 s apart, so the ground and the karts close to the player, which move
fastest across the view, came out doubled. The game's thread turns the race camera to the head's centre
(`vr_cam_cpu_view`: culling, shadows and level of detail are made once for both eyes); the replay thread records the
frame's submissions for the left eye as before, then at the frame's present records the same submissions again for
the right eye (`vk_backend.c` `ns_second`; `vr_cam_pass(1)` makes the camera patch turn the head centre's view to the
right eye) and presents that picture to the right eye's swapchain alone (`vr_present_eye_only`). The second replay's
timeline values are reserved right behind the present's own when the present is queued, so every submission still
signals the value it was queued with. Until the present the frame's handle copies and its texture releases are kept;
a drain inside the frame (the guest taking memory back) lets them go and that frame stays one-eyed. Loading and menu
pictures (the virtual screen) are drawn once. Costs a second recording on the replay thread (about 12 ms a race frame)
and twice the GPU work: a lower `MKW_RESOLUTION` (1440) keeps the frame rate. `0` goes back to one eye a frame.

What it took for the two replays to agree (`MKW_VR_NS_SAMEEYE=1`, a test, draws the second with the left eye's camera:
the two pictures must then be the same, mean difference 0.1-0.7 of 255 against 3.5-7 before these):
- the second replay records from the first one's uniform snapshot (`vk_usnap_capture_next`), not from guest memory
  12 ms later, where the game is already writing the next frame (karts displaced, the sky with another frame's camera);
- the game's GPU copies of the camera block reach guest memory again, so a later snapshot can hold a block already
  turned for an eye: `raw_view` puts every copy's view (and previous view) back to the head centre's before the turn
  (turned twice, one copy per pass sat half the eyes' distance further out: the karts smeared in the left eye);
- the two eyes' pictures go into their swapchains together (`vr_present.c` `d3d_submitted`): released one at a time,
  the headset showed them from two frames at a quarter of its frames;
- the blocks of the passes after the frame's seal that hold the head centre's view without the frame's main view
  claiming them (`vr_cam.c` `ns_turn`, found by the CPU's recent views) get the replayed eye's view, inverse view and
  position. The kart shadows are the deferred lighting's (full-screen passes, a 0x300 block: the inverse view at rows
  30-32, the camera's position at 33, and at rows 0-11 the three shadow cascades' matrices from view space, the
  light's times the inverse view). The pass rebuilds each pixel in the eye's view space and took it to the light with
  the head centre's: the shadows fell where the middle of the head saw them, at the same place in both pictures, seen
  far under the ground. The cascades are now multiplied by the view they were made with times the eye's inverse view
  (`MKW_VR_NS_CASCADES=0` leaves them, a test). Checked with `MKW_VR_IPD_SCALE=1000` (the eyes ten times apart): the
  antenna's shadow tip sits the same distance from the kart in both pictures, as with `MKW_VR_NATIVE_STEREO=0`.
`tools/vr_doubles.py --native` pairs each right picture with its own frame's left one (`vrshot ... frame N`).

### The right eye by resubmission (`MKW_VR_NS_RESUBMIT`, on by default)

Recording the frame a second time cost the replay thread ~12 ms a race frame (9.5 with the camera copies looked at once
per snapshot). Instead the left eye's command buffers are begun for simultaneous use and kept (`vk_sync.c` capture),
and only the camera rows differ for the right eye:
- while a frame's submissions are kept, each camera patch call that changed its block is noted (`vk_temporal.c`
  `vr_j_note`: block, kind, pass size and the rows the left eye's patch changed; ~45 blocks a submission out of
  ~16 500 calls, the rest are not noted);
- at the present the notes are played again with `vr_cam_pass(1)` on copies of the blocks taken from the left eye's
  uniform snapshot (`vk_tmp_vr_right`), and the rows either eye changed are staged (`vk_ns.c`, a ring of three host
  buffers) and copied into the snapshot arenas by a command buffer behind a full barrier, ahead of the kept buffers,
  which are then submitted again with the reserved timeline values (`vk_sync_resubmit`);
- what the left eye's completion would free (snapshot arenas, inline buffers, command buffer slots, mirrors) waits
  for the right eye's last value (`vk_ns_window_open/close`, `vk_completion_add_free`), and the GPU writes into guest
  memory are reported again at the right eye's values (`vk_exec_cb_rewritten`, `vk_exec_xfer_rewritten`).
The right eye now costs the replay ~1 ms a race frame (`vk: native stereo resubmission per frame: rows ..., left
picture's copy ..., submits ..., present ...`). `0`: the second recording as before.

### Frame rate in VR (05/12/2026, Ryzen 5 7500F, RTX 5070, 1440 lines an eye)

With both eyes drawn the race went from ~42 fps to 51 with the resubmission, then to 60 with these VR defaults:
- `MKW_EARLY_READ=3` on Windows in VR (`memory_early.c`): the early-read watches replace `MKW_SUBMIT_CATCHUP`, whose
  wait at every submit for its replay and GPU work held the race at ~49 fps; no early read of the race waited;
- `MKW_REPLAY_PAR_DRAWS=128` in VR (`vk_exec_par.c`): a VR draw costs ~6.4 us of recording against ~4.2 flat, and with
  384 two chunks of the main pass took 4-5 ms each while the other threads were done;
- `MKW_FPS=60` in VR when unset (`game.c`): auto's interval changes move the world by uneven steps (judder in the
  headset), and one slow frame mid-race held it at 15 fps for ~8 s;
- the effects' view blocks are looked at once per snapshot like the other camera copies (`vr_cam_patch_fx` returns 0
  to be looked at again).
The race then holds 55-60 fps in the PC's busy stretches (the start, with every kart in view) and 60 elsewhere; the
game waits for the replay's recording of the previous frame (`perf: blocking SyncWaits`). `MKW_VR_DRAW_TIME=1` logs the
VR checks' cost per 70 000 draws.

Resolution (each eye's picture is the game's screen: `MKW_RESOLUTION` lines, 16:9; the scene renders at those lines,
For3D being patched to lines / 0.65): race seconds without the headset, 1440 lines 55-60 fps (mean over the minute
57.2), 1800 45-60 (54.5, the start the slowest), 2160 43-53 (52.9). Start-VR.bat now asks for 1800 (3200 x 1800 an
eye, 1.56 times 1440's pixels); the Quest 3 recommends 2688 x 2880 an eye through Virtual Desktop.

Freezes: the present thread paced its desktop window (`wait_until` in `vk_backend.c` present_main) before posting the
headset's pictures, and the replay waits for the present thread, so a late frame held the next ones too (13-15 ms a
frame waited in the headset). In VR the desktop window is no longer paced (`MKW_VR_PRESENT_NOWAIT`, default 1): the
headset's runtime paces the game. A headset race minute went to 59.6 fps, 12 frames over 25 ms and none over 50.

## The menus by the pointer

MK World's menus take no touch: the main menu's buttons stayed put under touches at their places, docked and handheld
(`MKW_OPERATION_MODE=handheld`), though the game reads the touch screen. So the pointer moves the game's own cursor
(`vr_input.c` menu_nav): the game calls the button focus function (`version.c` ui_focus_fn, 1.8.0 main+0x7fd810) on
each button that takes the cursor, and the button holds its place at `ui_focus_rect` (1.8.0 +0x1cc: x, y twice, then
width and height twice), in the layout's units: 1920 x 1080 centred, y up, as the virtual screen's u, v map onto it.
The place is taken when the button gets the cursor (read later, the selected button has slid 25 units aside). While the
pointer is more than half the button's size away, the D-pad is pressed towards it, up or down first, one short press at
a time, counted in the game's frames where it reads its pad (held 2, the next 10 frames after the cursor moved: the
game takes no press during its cursor's move, so ~12 frames a button, the menu's own pace). A press that moves nothing
is tried twice more, then that way from that button counts as the menu's edge; the half size is at least half the
spacing met between the buttons (a list's 30-unit boxes are ~196 apart); a press that moves the cursor the other way (left of a row's 1J went round to its 3J) is undone at once.
Both are remembered for the button, so the pointer on a row's label leaves the cursor alone; a cursor back on a place
it took for this place of the pointer also ends the walk. The trigger presses A, at once when the cursor is there, else when the walk
ends. Without a known button (another version, a menu without that function) the trigger is A. Checked without the
headset (`MKW_VR_FAKE_POINTER=<u>:<v>:<s>[:f],...`, `MKW_UI_FOCUS=1` logs each button and its place): the main menu's
rows and their 1J/2J buttons, then Solo by its label.

(The screenshots of `MKW_SHOTS_FULL` at 2160 lines hold the 1440-line picture in their top left: positions read on them
are 4/3 of the layout's from its top left, not twice.)

## Measuring double vision without the headset on

In the headset, both stick clicks together in a race save the next 4 pictures of each eye to `vrshots/`
(`live<n>_<k>_L.png` / `_R.png`, the head's pose in the log): what the eyes were shown, to send along with a report.
`MKW_VR_LIVE_SHOT=<stereo picture>` does the same at that picture (a test).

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

## First person (the Wii port's cockpit)

In a race the camera sits in the driver's seat (`vr_fp.c`), on by default (`MKW_VR_CAMERA=game` starts with the game's
camera); the right stick's click switches between the two. The race camera's view is replaced where the game builds it
(`vr_cam_cpu_view`), so its culling, shadows and effects follow the seat: the kart's position and heading, a level
horizon (the kart's pitch and roll left out, as the Wii port's `level_horizon`; `MKW_VR_FP_TILT=1` follows them,
smoothed). The kart's pose: at `host_camera_fov` x21 (the camera set) +0x520 holds the player's kart, its pose at +0x260
(axes x left, y up, z forward, then the position; 1.8.0, `version.c` `kart_ptr`/`kart_pose`, found with
`MKW_VR_KARTSCAN=<frame>`). The menus' kart stands at the world's origin and keeps the game's camera.

**The driver's body** (`vr_body.c`, the Wii VR-PLUS port's character body IK in C). The driver's skeleton is an array
of 4x4 column-major bone matrices in the world (axes, then the position at floats 12-14) that the game makes again each
frame from its animation before the race camera and draws from after it (a bone moved there is drawn moved, and back the
next frame: 06/12/2026). No pointer path from the kart to it was found, so a thread searches the heap for it (0.2-8 s,
once per race, again when it leaves the kart; `vr: first person: the driver's skeleton ...` in the log): an array whose
root (bone 0) sits in the kart's seat on its middle line, named with both arms and a head, the head above the root: any
character (Mario 58 bones, Koopa 50). Before, a shape test made for the plumbers took a Mario beside the start line for
a Koopa player's driver. Lost for 3 s, its eyes go back to their fixed place. Its
names and parents come from the model's FSKL resource, which the skeleton object beside the array points at (bones of
0x58 bytes: the name, then index and parent at 0x20). MK World's skeletons are flat: arms, head, neck, spine and legs
all hang from `Skl_Root` (the plumbers: `Arm_1_L` > `Arm_2_L` > `Wrist_L` > fingers, `Head` > `Cap`, `Hair_*`,
`Mustache_*`). In first person, each frame:
- the body is latched in the kart's frame when found (once per driver: its usual pose over its first 2 s, the medoid
  of 30 samples by the head, the wrists and the feet, among the driving ones, the wrists below the head a wheel's
  width apart; the most upright pose before latched a trick's, the arms raised and the eyes 0.45 m high), so hits,
  tricks and the glider's pose do not move it, nor the eyes; a size change (mega, mini, lightning: the driver's root
  bone's scale) scales the body and the eyes at once;
- the eyes (the original's cockpit anchor): 0.08 m above and 0.12 m ahead of the head (`MKW_VR_FP_EYE=<up>:<forward>`),
  but kept 0.25-0.45 m above the game's wheel and 0.35-0.42 m (by its width) to 0.45 m behind it, so it is in reach where
  the player's hands hold it; at most 0.25 m behind the head's own eyes (`MKW_VR_FP_BACK`: MK World's drivers sit over
  their wheels, a Koopa's head right above it);
- on rails and walls the kart drawn rolls up to 75 degrees on the kart's pose (the model's base, bone 0, against it;
  the pose stays upright): the seat rolls with it about the base, the body and the camera with it (its roll only, past
  8 degrees, at most 200 degrees a second; a hit's spin or flip is not followed; `MKW_VR_FP_ROLL=0` keeps it upright);
- the seat rides on the body drawn: the driver's base (bone 0) moves on the kart's pose with the kart drawn (the
  suspension's bounce, its lean, a drift's turn; the body stayed on the pose and out of the kart drawn before,
  06/12/2026). The body, the eyes and the heading follow its place, and its turn up to 35 degrees, less to none at 60
  (a trick's spin or flip, a hit's), eased over 60 ms; the horizon only the roll above (`MKW_VR_FP_FOLLOW=0`: the roll
  only, as before);
- the legs keep their own movement relative to the latched hips, but not in the start's dash, tricks, hits and other
  actions (the original lets them move only in the driving animations; MK World's animation ids are not known, so the
  driver's own pose says it): a foot 0.15 m from where it sat, or the hips 0.30 m or 45 degrees from the seat (against
  the kart's frame or the model's base), holds them as they sat, a quarter second more after, eased over 0.15 s
  (`MKW_VR_BODY_LEGS_GATE=0` never holds them). Measured on Mario: driving moves the feet 0.07 m, drifts the hips 0.20 m
  and 25 degrees; tricks and hits 0.5-1 m and up to 130 degrees, the feet 0.5-0.7 m;
- the headset's lean bends the upper body (all but the hips, waist, lower spine and legs) about the lower spine
  (`Spine_1`), as the original's: the head's place from the recentred origin, 0.25 m at most each way, tilts it toward
  (0.8 x, 1, 0.8 z) in the seat's frame (`MKW_VR_BODY_LEAN=0` keeps it upright; `MKW_VR_FAKE_LEAN=<x>:<z>:<seconds>`,
  a test, sways it);
- the eyes' clearance (the original's): the upper body leans forward about the lower spine until the shoulders are
  0.55 of their width and 0.10 m ahead of the eyes, 22 degrees at most; when that is not enough (a bike's rider lies over
  the bars) or the eyes sit in the body (0.10 m behind the head's own), the upper torso but the arms shrinks to the lower
  spine (`MKW_VR_BODY_TORSO=auto|show|hide`);
- each arm reaches its hand's target with the original's two-bone IK (elbow pole out and down and to the side the
  driver's own elbow bends, the arm's length fitted to the reach between 0.25 and 3.5 times, the sleeve thinned to
  65 %); each segment turns with the arm's bend plane (not by the shortest arc, which flips near a half turn: the arms
  wrung like rags, 06/12/2026), and half the hand's turn about the forearm is the forearm's own; the hand follows the controller's turn from the
  player's grip on the wheel (the controller's turn while it holds the wheel near straight, followed over 1.5 s;
  before, a fist round a rim, the controller 70 degrees up): so held, it sits as the driver's own hand on the wheel, its fingers with it, at 0.65 of its size
  (`MKW_VR_BODY_HAND`);
- the target is the controller, one to one from the eyes (the original's `seat_from_grip`; with the head's position off,
  `MKW_VR_POSITION`, from the head): the character's hands are where the player's are, the controller's grip at the
  palm and the wrist behind it (the original's `WristForPalm`: the driver's hand as it sat, from its wrist to the rim
  drawn, 9 cm on Mario). The wheel the hands hold (`vr_input.c`) is the one drawn, each frame (`vr_wheel.c`'s rim:
  centre, tilt, radius; `vr: the wheel the hands hold` in the log), else the game's between the driver's hands as it
  sat, tilted; a grip takes hold within 13 cm of its rim and 20 cm along its axis, measured in its tilted plane (the
  wrists' midpoint before: 9 cm nearer than the rim drawn, upright), and the wheel turns with the hands. A hand not tracked goes in 0.12 s to the
  driver's own on the wheel. (Before, 06/12/2026: the hands were moved by the gap between the game's wheel and one 0.42 m
  ahead of the eyes, 0.2-0.3 m off the player's). A hand holding the wheel is pulled onto its rim (`MKW_VR_WHEEL_SNAP`
  of the way, 0.8; 0 one to one) where it took hold, round it by the wheel's angle (the player's hands' only: the kart's
  movements never turn it), turned as the driver's hand as it sat turned as much about the wheel's axis; without the
  kart's wheel found (bikes, other bodies) its tilt is `MKW_VR_WHEEL_TILT` (degrees, 35);
- the kart's own wheel turns with them (`vr_wheel.c`). The game never turns it: it is in the kart body's mesh, skinned
  to the body's root (the standard kart's shape `Body_Main`; no wheel bone in the kart's 33 or the driver's,
  `MKW_VR_SKELDIAG=1` lists the skeletons and shapes around the kart, 06/12/2026). Its vertices are turned in the
  model's vertex buffer in guest memory, which the graphics layer copies to the GPU when its pages are written: the
  kart's skeleton is found with the driver's (a Model bone and tires, its root at the kart), its model's first level of
  detail split into pieces by their triangles, the rim is the ring-like piece nearest the driver's hands (the standard
  kart: 0.15 m, tilted 33 degrees), the wheel every piece in its cylinder (10 pieces, 158 vertices: rim, spokes, hub),
  turned with their normals and tangents by the wheel's angle, straight in the game's camera and when let go. The
  buffer is the model's: another racer's kart of the same body turns its wheel too. Each write first checks the buffer
  still holds the last one (else the wheel is forgotten without writing); `MKW_VR_WHEEL_TURN=0` leaves it;
- the head and all under it (cap, hair, moustache) shrink to a point at the head, the neck to its own joint (a 0.0001
  scale, as the original's).
`MKW_VR_BODY=0` leaves the arms as the game animates them; `MKW_VR_HIDE_HEAD=0` leaves the driver alone. Without the
skeleton, or with `MKW_VR_FP_HEAD=<up>:<forward>` (metres from the kart's origin), the eyes at a fixed place (0.68,
0.12: Mario's eyes).

**The steering wheel** (the Wii port's `steering_wheel.h`, in C in `vr_input.c`): the game's own wheel once the driver's
body is found (above), else a wheel 0.30 m below and 0.42 m in front of the head at the last recentre, 0.18 m in radius
(`MKW_VR_WHEEL=<down>:<forward>:<radius>` fixes it; the view is
recentred on entering the seat, a right stick click held half a second recentres it). A grip closed near its rim takes
hold; the hands' turn about its centre turns it (two hands by the line between them, so moving both arms does not steer),
quietly when steady and quickly on a deliberate turn, back to the centre when let go. Its angle over 90 degrees (45 for
handlebars, `MKW_VR_HANDLEBARS=1`: grabbed near the bar's ends) is the left stick's x while it is held, so the game
steers the kart, and its wheel drawn turns with the hands (above). While seated the grips only hold the wheel, A hops
and drifts (R), Y uses the item (L), as in the Wii port. No hands are drawn over the picture: the driver's own are the
hands (above). `MKW_VR_FAKE_HANDS=<degrees>:<seconds>[:0]` (a test): both hands on the rim turning it to and fro
(06/12/2026: the kart steered, the driver's hands went round the rim in the eyes' shots), the controllers held as a fist
round a rim; `:0` the hands open, off the wheel, raised and moved out and in (the arms reached them).

**Vibrations**: the game's own (player 1's two sides, `sdk/ov/ov_input.c`: both bands' amplitudes together) on the
left and right controllers, lifted (^0.6) and scaled by `MKW_VR_RUMBLE` (percent, 100; 0 none), renewed every frame
for 60 ms while the game streams them; a pulse of `MKW_VR_GRAB_PULSE` (percent, 60) for 45 ms when a hand takes the
wheel. Tests without the headset on: `MKW_VR_RUMBLE=0 MKW_VR_GRAB_PULSE=0 MKW_VR_MENU_NAV=0` (a vibration wakes the
controllers on the desk, whose pointer then moves the menus' cursor).

## Controls

| Controller | Switch | In the race |
|---|---|---|
| right trigger, A | A | accelerate, confirm |
| left trigger, B | B | brake / reverse, back |
| right grip | R | drift, hop (first person: holds the wheel) |
| left grip | L | item (first person: holds the wheel) |
| A (first person) | R | hop, drift |
| X / Y | X / Y | Y: item (L) |
| left stick | left stick | steer, menus |
| right stick | right stick | camera |
| menu (left) | + | pause |
| left stick click | − | |
| both stick clicks (in a race) | | the eyes' next pictures saved to `vrshots/` (live pictures, to show what the headset showed) |
| right stick click | | in a race: first person or the game's camera; elsewhere, or held half a second: recentre the view; held with the right stick up/down: the world smaller/larger (`vr_world_scale`, saved when let go) |

## The Wii port's features and where they stand here

| Wiicompiled VR PLUS | Here |
|---|---|
| OpenXR session, D3D12 / Vulkan binding, desktop fallback, `required` | done (Vulkan, `vr_xr.c`) |
| Stereo race view with head tracking | done: both eyes every frame (native stereo, the frame replayed for the right eye), or alternate-eye with `MKW_VR_NATIVE_STEREO=0` |
| Virtual screen for menus (`hud_virtual_screen`, `flat_screen`) | done (`vr_present.c`) |
| Controller profiles: Quest, Index, Vive, WMR | done (`vr_input.c`), Wii Remote mapping replaced by the Switch's |
| Recentre, world scale, IPD, screen size and distance | done (settings above) |
| Course object culling from the player's view | yes in races: the head turns the race camera itself (`vr_cam_cpu_view`, core/boot/patches.c host_camera_fov) and its FOV is fitted to the headset (`vr_cull_margin`); menus keep the GPU path |
| First-person cockpit camera, hiding the driver's head, character heights | done (above): any skeleton with a `Head` bone; the eyes on the latched head |
| Hand steering (grab the wheel or handlebars), native wheel animation | done: the wheel steers through the stick, so the game animates its own wheel and the driver's hands; bikes are not told apart yet (`MKW_VR_HANDLEBARS`); no haptics |
| Character body IK | done (`vr_body.c`): latched seat, arm IK, hands on the controllers or the wheel, head hidden, headset lean, legs held in tricks; checked with fake hands and a fake lean on Mario; mega/mini scaling to verify in a race |
| HUD on the left hand, first-person HUD ahead of the seat | to do: needs the HUD drawn apart from the 3D picture (the layout pass, `patches.c` `host_ui_proj`) |
| VR pointer on the menus | written (`vr_input.c` aim poses and menu_nav, `vr_present.c` beam and dot layers); the cursor follows the pointer, checked with a fake pointer; to verify in the headset |
| Spatial VR settings menu, tutorials | the in-game menu (VR tab) on the virtual screen, worked with the controllers; tutorials to do |
| Adaptive resolution, sharpening, refresh preference | partly: the game's own `MKW_RESOLUTION`, FSR and DLSS settings apply to each eye |
| USB wheels and pedals | already in mkw-recomp (`input/wheel.c`) |
| Retro Rewind / WheelWizard, Quest standalone APK | not applicable (Mario Kart Wii only; Android) |
