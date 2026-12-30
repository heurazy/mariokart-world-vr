// SPDX-License-Identifier: GPL-3.0-or-later
// The VR controllers as player 1's pad, through OpenXR actions. The profiles are the Wii port's
// (openxr_controller_profiles.h: Quest Touch, Valve Index, HTC Vive, Windows Mixed Reality), its exact bindings
// remapped from the Wii Remote to the Switch's buttons and Mario Kart World's controls:
//
//   right trigger  A  (accelerate; confirm)       left trigger   B  (brake, reverse; back)
//   right grip     R  (drift, hop)                left grip      L  (item)
//   A / B          A / B                          X / Y          X / Y
//   left stick     left stick (steer, menus)      right stick    right stick (camera)
//   menu (left)    +  (pause)                     left stick click  -
//   right stick click: in a race, the camera (first person or the game's, vr_fp.c), as the Wii port's; elsewhere, or
//   held half a second, recentre the view
//
// First person in a race (the Wii port's cockpit controls, steering_wheel.h there): the grips take hold of a steering
// wheel in front of the player (handlebars on a bike, MKW_VR_HANDLEBARS), whose turn steers in place of the left stick
// while it is held; the grips then press nothing, A is the hop and drift (R) and Y the item (L), as in the Wii port.
//
// The XR thread syncs the actions once per headset frame (vr_input_sync); the game's input poll reads the latest
// state (vr_input_merge) and adds it to the gamepad's and keyboard's: buttons OR-ed, each stick the one pushed further.
#include "vr_int.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include "cfg.h"
#include "host.h"
#include "platform/platform.h"
#include "vr.h"
#include "nvn_api.h"

XrSpace vr_xr_app_space(void);

enum { A_LSTICK, A_RSTICK, A_LTRIG, A_RTRIG, A_LGRIP, A_RGRIP, A_BA, A_BB, A_BX, A_BY, A_MENU, A_LCLICK, A_RCLICK,
       A_LAIM, A_RAIM, A_LHAND, A_RHAND, A_LHAP, A_RHAP, A_N };
static const char *const act_name[A_N] = {"left_stick", "right_stick", "left_trigger", "right_trigger", "left_grip",
                                          "right_grip", "button_a", "button_b", "button_x", "button_y", "menu",
                                          "left_stick_click", "right_stick_click", "left_aim", "right_aim",
                                          "left_hand", "right_hand", "left_haptic", "right_haptic"};
static const XrActionType act_type[A_N] = {
    XR_ACTION_TYPE_VECTOR2F_INPUT, XR_ACTION_TYPE_VECTOR2F_INPUT, XR_ACTION_TYPE_FLOAT_INPUT, XR_ACTION_TYPE_FLOAT_INPUT,
    XR_ACTION_TYPE_FLOAT_INPUT,    XR_ACTION_TYPE_FLOAT_INPUT,    XR_ACTION_TYPE_BOOLEAN_INPUT, XR_ACTION_TYPE_BOOLEAN_INPUT,
    XR_ACTION_TYPE_BOOLEAN_INPUT,  XR_ACTION_TYPE_BOOLEAN_INPUT,  XR_ACTION_TYPE_BOOLEAN_INPUT, XR_ACTION_TYPE_BOOLEAN_INPUT,
    XR_ACTION_TYPE_BOOLEAN_INPUT,  XR_ACTION_TYPE_POSE_INPUT,     XR_ACTION_TYPE_POSE_INPUT,
    XR_ACTION_TYPE_POSE_INPUT,     XR_ACTION_TYPE_POSE_INPUT, XR_ACTION_TYPE_VIBRATION_OUTPUT,
    XR_ACTION_TYPE_VIBRATION_OUTPUT};
#define AIMS {A_LAIM, "/user/hand/left/input/aim/pose"}, {A_RAIM, "/user/hand/right/input/aim/pose"},              {A_LHAND, "/user/hand/left/input/grip/pose"}, {A_RHAND, "/user/hand/right/input/grip/pose"},             {A_LHAP, "/user/hand/left/output/haptic"}, {A_RHAP, "/user/hand/right/output/haptic"}

typedef struct { int action; const char *path; } Bind;

static const Bind touch[] = {
    {A_LSTICK, "/user/hand/left/input/thumbstick"},       {A_RSTICK, "/user/hand/right/input/thumbstick"},
    {A_LTRIG, "/user/hand/left/input/trigger/value"},     {A_RTRIG, "/user/hand/right/input/trigger/value"},
    {A_LGRIP, "/user/hand/left/input/squeeze/value"},     {A_RGRIP, "/user/hand/right/input/squeeze/value"},
    {A_BA, "/user/hand/right/input/a/click"},             {A_BB, "/user/hand/right/input/b/click"},
    {A_BX, "/user/hand/left/input/x/click"},              {A_BY, "/user/hand/left/input/y/click"},
    {A_MENU, "/user/hand/left/input/menu/click"},         {A_LCLICK, "/user/hand/left/input/thumbstick/click"},
    {A_RCLICK, "/user/hand/right/input/thumbstick/click"}, AIMS};
static const Bind index_[] = {
    {A_LSTICK, "/user/hand/left/input/thumbstick"},       {A_RSTICK, "/user/hand/right/input/thumbstick"},
    {A_LTRIG, "/user/hand/left/input/trigger/value"},     {A_RTRIG, "/user/hand/right/input/trigger/value"},
    {A_LGRIP, "/user/hand/left/input/squeeze/value"},     {A_RGRIP, "/user/hand/right/input/squeeze/value"},
    {A_BA, "/user/hand/right/input/a/click"},             {A_BB, "/user/hand/right/input/b/click"},
    {A_BX, "/user/hand/left/input/a/click"},              {A_BY, "/user/hand/left/input/b/click"},
    {A_LCLICK, "/user/hand/left/input/thumbstick/click"}, {A_RCLICK, "/user/hand/right/input/thumbstick/click"}, AIMS};
static const Bind vive[] = {
    {A_LSTICK, "/user/hand/left/input/trackpad"},         {A_RSTICK, "/user/hand/right/input/trackpad"},
    {A_LTRIG, "/user/hand/left/input/trigger/value"},     {A_RTRIG, "/user/hand/right/input/trigger/value"},
    {A_LGRIP, "/user/hand/left/input/squeeze/click"},     {A_RGRIP, "/user/hand/right/input/squeeze/click"},
    {A_BA, "/user/hand/right/input/trackpad/click"},      {A_BB, "/user/hand/right/input/menu/click"},
    {A_MENU, "/user/hand/left/input/menu/click"},         {A_LCLICK, "/user/hand/left/input/trackpad/click"}, AIMS};
static const Bind wmr[] = {
    {A_LSTICK, "/user/hand/left/input/thumbstick"},       {A_RSTICK, "/user/hand/right/input/thumbstick"},
    {A_LTRIG, "/user/hand/left/input/trigger/value"},     {A_RTRIG, "/user/hand/right/input/trigger/value"},
    {A_LGRIP, "/user/hand/left/input/squeeze/click"},     {A_RGRIP, "/user/hand/right/input/squeeze/click"},
    {A_BA, "/user/hand/right/input/trackpad/click"},      {A_BB, "/user/hand/right/input/menu/click"},
    {A_MENU, "/user/hand/left/input/menu/click"},         {A_LCLICK, "/user/hand/left/input/thumbstick/click"},
    {A_RCLICK, "/user/hand/right/input/thumbstick/click"}, AIMS};
static const Bind simple[] = {
    {A_RTRIG, "/user/hand/right/input/select/click"}, {A_LTRIG, "/user/hand/left/input/select/click"},
    {A_MENU, "/user/hand/left/input/menu/click"}, AIMS};

static struct {
    PFN_xrStringToPath StringToPath;
    PFN_xrCreateActionSet CreateActionSet;
    PFN_xrCreateAction CreateAction;
    PFN_xrSuggestInteractionProfileBindings SuggestInteractionProfileBindings;
    PFN_xrAttachSessionActionSets AttachSessionActionSets;
    PFN_xrSyncActions SyncActions;
    PFN_xrGetActionStateBoolean GetActionStateBoolean;
    PFN_xrGetActionStateFloat GetActionStateFloat;
    PFN_xrGetActionStateVector2f GetActionStateVector2f;
    PFN_xrCreateActionSpace CreateActionSpace;
    PFN_xrApplyHapticFeedback ApplyHapticFeedback;
    PFN_xrStopHapticFeedback StopHapticFeedback;
    XrActionSet set;
    XrSpace aim[2];             // the hands' aim poses
    XrSpace grip[2];            // the hands' grip poses (the steering wheel, the hands drawn)
    XrPosef hpose[2];           // their last poses in the app space, and which are known
    int hand_ok[2], wheel_held[2];
    int32_t wheel_x;            // the wheel's steering, as the left stick's x
    int wheel_on;               // the wheel is held: wheel_x steers
    int in_race, cockpit;       // a race's camera is on; first person in it (the cockpit controls)
    uint64_t wheel_t, rclick_t;
    // the pointer (the menu screen): the hand that points, its ray, where it meets the screen, the touch
    int hand, ptr_ok, ptr_hit, touch, trig_was[2], fire;   // fire: the trigger pulled on the screen, for menu_nav
    float org[3], end[3], tu, tv;
    XrAction act[A_N];
    PlatMutex lock;
    uint64_t buttons;
    int32_t sl[2], sr[2];
    int rclick_was, scaled, shot_was;    // the right stick's click held; the world scale changed while it was
    uint64_t scale_t;
    volatile int32_t recenter;
    // the vibrations: the game's (each side's amplitude and when it came), the grab's pulse, what plays
    float game_amp[2];
    uint64_t game_t[2], pulse_until[2], hap_t[2];
    float pulse_amp[2], hap_amp[2];
    int held_was[2];
} I;

#define LOADI(name) (vr_fn.GetInstanceProcAddr(vr_xr.instance, "xr" #name, (PFN_xrVoidFunction *)&I.name) == XR_SUCCESS)

static XrPath path(const char *s) {
    XrPath p = XR_NULL_PATH;
    I.StringToPath(vr_xr.instance, s, &p);
    return p;
}

static void suggest(const char *profile, const Bind *b, int n) {
    XrActionSuggestedBinding sb[A_N + 4];
    for (int i = 0; i < n; i++) sb[i] = (XrActionSuggestedBinding){I.act[b[i].action], path(b[i].path)};
    XrInteractionProfileSuggestedBinding s = {.type = XR_TYPE_INTERACTION_PROFILE_SUGGESTED_BINDING,
                                              .interactionProfile = path(profile), .countSuggestedBindings = (uint32_t)n,
                                              .suggestedBindings = sb};
    XrResult r = I.SuggestInteractionProfileBindings(vr_xr.instance, &s);
    if (XR_FAILED(r)) rt_log("vr: bindings for %s refused: %s", profile, vr_xr_result(r));
}

int vr_input_setup(void) {
    if (!LOADI(StringToPath) || !LOADI(CreateActionSet) || !LOADI(CreateAction) || !LOADI(SuggestInteractionProfileBindings) ||
        !LOADI(AttachSessionActionSets) || !LOADI(SyncActions) || !LOADI(GetActionStateBoolean) ||
        !LOADI(GetActionStateFloat) || !LOADI(GetActionStateVector2f) || !LOADI(CreateActionSpace))
        return 0;
    if (!LOADI(ApplyHapticFeedback) || !LOADI(StopHapticFeedback)) I.ApplyHapticFeedback = NULL;
    I.hand = 1;
    XrActionSetCreateInfo sci = {.type = XR_TYPE_ACTION_SET_CREATE_INFO, .priority = 0};
    strcpy(sci.actionSetName, "mario_kart");
    strcpy(sci.localizedActionSetName, "Mario Kart");
    XrResult r = I.CreateActionSet(vr_xr.instance, &sci, &I.set);
    if (XR_FAILED(r)) return rt_log("vr: xrCreateActionSet failed: %s", vr_xr_result(r)), 0;
    for (int a = 0; a < A_N; a++) {
        XrActionCreateInfo ci = {.type = XR_TYPE_ACTION_CREATE_INFO, .actionType = act_type[a]};
        strcpy(ci.actionName, act_name[a]);
        strcpy(ci.localizedActionName, act_name[a]);
        for (char *p = ci.localizedActionName; *p; p++)
            if (*p == '_') *p = ' ';
        r = I.CreateAction(I.set, &ci, &I.act[a]);
        if (XR_FAILED(r)) return rt_log("vr: xrCreateAction %s failed: %s", act_name[a], vr_xr_result(r)), 0;
    }
    suggest("/interaction_profiles/oculus/touch_controller", touch, sizeof touch / sizeof *touch);
    suggest("/interaction_profiles/valve/index_controller", index_, sizeof index_ / sizeof *index_);
    suggest("/interaction_profiles/htc/vive_controller", vive, sizeof vive / sizeof *vive);
    suggest("/interaction_profiles/microsoft/motion_controller", wmr, sizeof wmr / sizeof *wmr);
    suggest("/interaction_profiles/khr/simple_controller", simple, sizeof simple / sizeof *simple);
    XrSessionActionSetsAttachInfo at = {.type = XR_TYPE_SESSION_ACTION_SETS_ATTACH_INFO, .countActionSets = 1,
                                        .actionSets = &I.set};
    r = I.AttachSessionActionSets(vr_xr.session, &at);
    if (XR_FAILED(r)) return rt_log("vr: xrAttachSessionActionSets failed: %s", vr_xr_result(r)), 0;
    for (int h = 0; h < 2; h++) {
        XrActionSpaceCreateInfo si = {.type = XR_TYPE_ACTION_SPACE_CREATE_INFO, .action = I.act[h ? A_RAIM : A_LAIM],
                                      .poseInActionSpace = {{0, 0, 0, 1}, {0, 0, 0}}};
        if (XR_FAILED(I.CreateActionSpace(vr_xr.session, &si, &I.aim[h]))) I.aim[h] = XR_NULL_HANDLE;
        si.action = I.act[h ? A_RHAND : A_LHAND];
        if (XR_FAILED(I.CreateActionSpace(vr_xr.session, &si, &I.grip[h]))) I.grip[h] = XR_NULL_HANDLE;
    }
    rt_log("vr: VR controllers drive player 1 (Quest Touch, Index, Vive, WMR profiles)");
    return 1;
}

static int bval(int a) {
    XrActionStateGetInfo gi = {.type = XR_TYPE_ACTION_STATE_GET_INFO, .action = I.act[a]};
    XrActionStateBoolean s = {.type = XR_TYPE_ACTION_STATE_BOOLEAN};
    return XR_SUCCEEDED(I.GetActionStateBoolean(vr_xr.session, &gi, &s)) && s.isActive && s.currentState;
}
static float fval(int a) {
    XrActionStateGetInfo gi = {.type = XR_TYPE_ACTION_STATE_GET_INFO, .action = I.act[a]};
    XrActionStateFloat s = {.type = XR_TYPE_ACTION_STATE_FLOAT};
    return XR_SUCCEEDED(I.GetActionStateFloat(vr_xr.session, &gi, &s)) && s.isActive ? s.currentState : 0;
}
static void vval(int a, int32_t out[2]) {
    XrActionStateGetInfo gi = {.type = XR_TYPE_ACTION_STATE_GET_INFO, .action = I.act[a]};
    XrActionStateVector2f s = {.type = XR_TYPE_ACTION_STATE_VECTOR2F};
    out[0] = out[1] = 0;
    if (XR_FAILED(I.GetActionStateVector2f(vr_xr.session, &gi, &s)) || !s.isActive) return;
    float x = fmaxf(-1, fminf(1, s.currentState.x)), y = fmaxf(-1, fminf(1, s.currentState.y));
    out[0] = (int32_t)lrintf(x * 32767), out[1] = (int32_t)lrintf(y * 32767);   // up is +y, as the Switch's
}

// The menus by the pointer (MKW_VR_MENU_NAV, default on). The game's menus take no touch (05/12/2026: the main
// menu's buttons stayed put under touches at their places, in TV and handheld mode alike), so the pointer moves the
// game's own cursor: the button with the cursor and its place come from the game (seqwatch.c seqwatch_ui_focus, in the
// layout's 1920 x 1080 units, centred, y up), and while the pointer is away from it the D-pad is pressed towards the
// pointer, one press at a time, each waiting for the cursor to move: up or down first (lists), then left or right.
// The presses are counted in the game's frames, made where the game reads its pad (vr_input_merge): held 2 frames, let
// go 2, the next 10 frames after the cursor moved: the game takes no press during its cursor's move (one a frame after
// it was missed every time, the next taken ~12 frames on, 05/12/2026), which bounds a walk to ~5 buttons a second. "Away" is beyond half the button's size or half the spacing the walk met between its buttons
// that way, whichever is more (a list's items are drawn far apart from their 30-unit boxes). A press that moved nothing
// is tried twice more, then that way counts as the menu's edge from that button; a press that moved the cursor the
// other way (a row that wraps: left of the 1J button went to 3J, then 2J, 1J, 05/12/2026) is undone at once and
// remembered for that button and way, as the edges are, so the pointer beside a row (on its label) leaves the cursor alone. A cursor
// back on a button it already took for this place of the pointer also ends the walk until the pointer moves on. The
// trigger presses A: at once when the cursor is there, else when the walk ends.
#define NAV_PRESS 2        // frames a press is held, and the least it is let go before the next
#define NAV_WAIT 8         // frames for the cursor's move after a press
#define NAV_SETTLE 10      // frames after the cursor moved, before the next press: the game takes none sooner
#define NAV_TRIES 3
#define NAV_MOVE 48.0f     // layout units the pointer moves for a new walk
#define NAV_HIST 8
#define NAV_EDGES 64
static struct {
    int on;
    uint64_t serial, press_f, moved_f, a_until;
    int dir, waiting, ended, a_pending, undo, undoing, tries;
    float wx, wy;                    // where the pointer was when this walk began
    float fx, fy;                    // where the cursor was at the last press
    float sx, sy, bw, bh;            // the spacing met between buttons, for buttons of this size
    float hx[NAV_HIST], hy[NAV_HIST];   // the places of the buttons the walk went through
    int nh;
    struct { float x, y; int dir; } edge[NAV_EDGES];   // a button's place and a way that wraps
    int nedge;
} N = {.on = -1};

static int nav_edge(float x, float y, int dir) {
    for (int k = 0; k < N.nedge && k < NAV_EDGES; k++)
        if (N.edge[k].dir == dir && fabsf(N.edge[k].x - x) < 1 && fabsf(N.edge[k].y - y) < 1) return 1;
    return 0;
}
static void nav_edge_add(float x, float y, int dir) {
    if (nav_edge(x, y, dir)) return;
    int k = N.nedge++ % NAV_EDGES;
    N.edge[k].x = x, N.edge[k].y = y, N.edge[k].dir = dir;
}
static int nav_back(int dir) { return dir == 12 ? 14 : dir == 14 ? 12 : dir == 13 ? 15 : 13; }

// The D-pad bits to press now (Switch bits: Left 12, Up 13, Right 14, Down 15) and A, from the pointer at u, v on the
// menu screen (0..1 from the top left); fire: the trigger was pressed since the last call; now: the game's frame.
static uint64_t menu_nav(int hit, float u, float v, int fire, uint64_t now) {
    if (N.on < 0) N.on = rt_knob("VR_MENU_NAV", "1");
    if (!N.on) return 0;
    uint64_t out = 0;
    if (now < N.a_until) out |= 1u << 0;
    if (N.dir && now - N.press_f < NAV_PRESS) out |= 1ull << N.dir;   // the press being held
    float r[4];
    uint64_t serial;
    if (!hit || !seqwatch_ui_focus(r, &serial)) {
        N.waiting = N.undo = N.undoing = 0, N.a_pending = 0;
        if (fire) out |= 1u << 0, N.a_until = now + 3;   // no button known: the trigger is A
        return out;
    }
    if (r[2] != N.bw || r[3] != N.bh) N.bw = r[2], N.bh = r[3], N.sx = N.sy = 0;   // another kind of button
    float px = (u - 0.5f) * 1920, py = (0.5f - v) * 1080;
    if (fabsf(px - N.wx) > NAV_MOVE || fabsf(py - N.wy) > NAV_MOVE) N.wx = px, N.wy = py, N.ended = 0, N.nh = 0, N.tries = 0;
    if (serial != N.serial) {   // the cursor moved (or the game gave it to the same button again)
        N.serial = serial, N.moved_f = now, N.tries = 0;
        if (N.waiting && !N.undoing) {   // our press moved it: the other way is a wrap
            int d = N.dir;
            float mx = r[0] - N.fx, my = r[1] - N.fy;
            int wrap = (d == 12 && mx > 1) || (d == 14 && mx < -1) || (d == 13 && my < -1) || (d == 15 && my > 1);
            if (wrap) nav_edge_add(N.fx, N.fy, d), N.ended = 1, N.undo = nav_back(d);
            else if (d == 12 || d == 14) N.sx = fabsf(mx);
            else N.sy = fabsf(my);
        }
        N.waiting = N.undoing = 0;
        int last = N.nh && fabsf(N.hx[N.nh - 1] - r[0]) < 1 && fabsf(N.hy[N.nh - 1] - r[1]) < 1;
        for (int k = 0; k + 1 < N.nh && !last; k++)
            if (fabsf(N.hx[k] - r[0]) < 1 && fabsf(N.hy[k] - r[1]) < 1) N.ended = 1;   // back where it was: a loop
        if (!last) {
            if (N.nh < NAV_HIST) N.hx[N.nh] = r[0], N.hy[N.nh] = r[1], N.nh++;
            else N.ended = 1;
        }
    }
    if (N.waiting && now - N.press_f > NAV_WAIT) {   // nothing moved: again, then the walk ends here
        if (++N.tries >= NAV_TRIES) {   // the menu's edge (each press is taken once the cursor settled)
            if (!N.undoing) nav_edge_add(N.fx, N.fy, N.dir);
            N.ended = 1;
        }
        else if (N.undoing) N.undo = N.dir;   // the way back again
        N.waiting = N.undoing = 0;
    }
    int ready = !N.waiting && now - N.moved_f >= NAV_SETTLE && now - N.press_f >= 2 * NAV_PRESS;
    if (N.undo && ready) {   // back from a wrap, to the button the pointer is beside
        int d = N.undo;
        N.undo = 0, N.undoing = 1, N.waiting = 1, N.dir = d, N.press_f = now;
        if (!N.tries) N.fx = r[0], N.fy = r[1];
        return out | 1ull << d;
    }
    float dx = px - r[0], dy = py - r[1];
    float hy = fmaxf(r[3], N.sy) * 0.5f, hx = fmaxf(r[2], N.sx) * 0.5f;
    int dir = fabsf(dy) > hy ? (dy > 0 ? 13 : 15) : fabsf(dx) > hx ? (dx > 0 ? 14 : 12) : 0;
    if (dir && nav_edge(r[0], r[1], dir)) dir = 0;   // that way wraps from here
    int there = !dir || N.ended;
    if (fire) N.a_pending = 1;
    if (N.a_pending && there && ready && !N.undo) {
        N.a_pending = 0, N.a_until = now + 3, out |= 1u << 0;
        return out;
    }
    if (there || !ready) return out;
    if (N.nh == 0) N.hx[0] = r[0], N.hy[0] = r[1], N.nh = 1;
    N.dir = dir, N.press_f = now, N.waiting = 1, N.fx = r[0], N.fy = r[1];
    static int told;
    if (told++ < 40) rt_log("vr: menu pointer at %.0f %.0f, cursor at %.0f %.0f: %s", px, py, r[0], r[1],
                            dir == 13 ? "up" : dir == 15 ? "down" : dir == 14 ? "right" : "left");
    return out | 1ull << dir;
}

// The steering wheel (the Wii port's steering_wheel.h, SteeringWheel::Update, in C). The hands in a seated frame, the
// app space (the head at the last recentre, +x right, +y up, -z forward), metres; the wheel's centre below and in front
// of the head (MKW_VR_WHEEL=<down>:<forward>:<radius>, 0.30:0.42:0.18). A grip closed near the rim takes hold of it
// (handlebars: near either grip of the bar); while held, the hand's turn about the centre turns it, two hands by the
// angle of the line between them (moving both arms together does not steer). The wheel turns smoothly toward the hands
// (quiet when steady, quick on a deliberate turn) and back to the centre when let go; the steering is its angle over
// 90 degrees (a bike's bar 45), as the left stick's x. Fast jumps of tracking are ignored, a hand lost for a fifth of a
// second with its grip still closed keeps its hold.
typedef struct { float x, y, z, squeeze; int tracked; } WHand;
static struct {
    float angle, target, last[2], lost[2], last_pair, steering;
    int held[2], pressed[2], center[2], pair_valid, init;
    float down, fwd, radius;
    float c[3], e1[3], e2[3], n[3];   // the wheel's centre (app space), its plane (right, up) and axis (toward the player)
    int rim;    // the centre and plane from the rim drawn (vr_input_wheel_rim), not from down and fwd
    int bars;   // -1: from MKW_VR_HANDLEBARS auto (a kart), 0 wheel, 1 handlebars
    int given;  // MKW_VR_WHEEL gave the radius
} W;

static float clampf(float v, float a, float b) { return v < a ? a : v > b ? b : v; }
static float wrap_pi(float a) { return remainderf(a, 6.283185307f); }

static void wheel_init(void) {
    if (W.init) return;
    W.init = 1;
    W.down = 0.30f, W.fwd = 0.42f, W.radius = 0.18f;
    const char *e = cfg_get("MKW_VR_WHEEL");
    if (e && *e) W.given = sscanf(e, "%f:%f:%f", &W.down, &W.fwd, &W.radius) == 3;
    W.radius = clampf(W.radius, 0.06f, 0.6f);
    W.c[1] = -W.down, W.c[2] = -W.fwd, W.e1[0] = 1, W.e2[1] = 1, W.n[2] = 1;
    const char *b = cfg_get("MKW_VR_HANDLEBARS");
    W.bars = b && *b == '1';
}

// The game's own wheel (vr_body.c: between the driver's hands as it sat, below and ahead of the eyes, as wide as the
// hands' distance): the wheel the hands hold is there, so a hand on it is on the game's rim. MKW_VR_WHEEL keeps its own.
void vr_input_wheel_geom(float down, float fwd, float r) {
    wheel_init();
    if (W.given || !(r > 0.06f && r < 0.6f) || !(down > -0.3f && down < 1.2f) || !(fwd > 0.05f && fwd < 1.2f)) return;
    if (W.rim) return;   // the rim drawn rules
    W.down = down, W.fwd = fwd, W.radius = r;
    W.c[0] = 0, W.c[1] = -down, W.c[2] = -fwd;
    static int told;
    if (!told++) rt_log("vr: the wheel the hands hold: the game's, %.2f m below and %.2f m ahead of the eyes, radius %.2f m", down, fwd, r);
}

// The wheel drawn (vr_body.c, each frame from vr_wheel.c's rim, or the driver's hands' wheel tilted): its centre in the
// app space, its axis toward the player, its radius. A hand takes hold of it near its rim, measured in its own tilted
// plane. 0 when MKW_VR_WHEEL keeps its own.
int vr_input_wheel_rim(const float c[3], const float n[3], float r) {
    wheel_init();
    if (W.given || !(r > 0.05f && r < 0.6f) || !isfinite(c[0] + c[1] + c[2] + n[0] + n[1] + n[2])) return 0;
    float nl = sqrtf(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
    if (!(nl > 0.5f) || !(n[2] > 0.2f * nl)) return 0;   // toward the player, roughly
    float a[3] = {n[0] / nl, n[1] / nl, n[2] / nl};
    // its plane: right (x without its part along the axis), then up = axis x right
    float e1[3] = {1 - a[0] * a[0], -a[0] * a[1], -a[0] * a[2]}, l = sqrtf(e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2]);
    if (!(l > 0.3f)) return 0;
    plat_mutex_lock(&I.lock);
    for (int k = 0; k < 3; k++) W.e1[k] = e1[k] / l, W.n[k] = a[k], W.c[k] = c[k];
    W.e2[0] = a[1] * W.e1[2] - a[2] * W.e1[1], W.e2[1] = a[2] * W.e1[0] - a[0] * W.e1[2], W.e2[2] = a[0] * W.e1[1] - a[1] * W.e1[0];
    W.radius = r, W.down = -c[1], W.fwd = -c[2];
    int first = !W.rim;
    W.rim = 1;
    plat_mutex_unlock(&I.lock);
    if (first)
        rt_log("vr: the wheel the hands hold: the one drawn, its centre %.2f %.2f %.2f m from the eyes, radius %.2f m, tilted %.0f degrees",
               c[0], c[1], c[2], r, atan2f(-a[1], a[2]) * 57.2958f);
    return 1;
}

static void wheel_update(const WHand hands[2], int active, float dt) {
    wheel_init();
    dt = clampf(dt, 0, 0.05f);
    const int bars = W.bars;
    const float r = bars ? fmaxf(W.radius, 0.22f) : W.radius;
    const float max_angle = (bars ? 45.0f : 90.0f) * 0.01745329252f;
    const float reach = 0.35f, grace = 0.20f;
    int was_held = W.held[0] || W.held[1], valid[2] = {0, 0};
    float delta_sum = 0, weight_sum = 0;
    for (int h = 0; h < 2; h++) {
        const WHand *p = &hands[h];
        valid[h] = p->tracked && isfinite(p->x) && isfinite(p->y) && isfinite(p->z);
        int down = p->squeeze > (W.pressed[h] ? 0.15f : 0.55f);
        if (!valid[h]) {
            W.lost[h] += dt;
            if (down && active && W.held[h] && W.lost[h] < grace) W.center[h] = 1;
            else W.held[h] = 0, W.pressed[h] = down;
            continue;
        }
        W.lost[h] = 0;
        // in the wheel's plane: right, up, and along its axis
        float dx = p->x - W.c[0], dy = p->y - W.c[1], dz = p->z - W.c[2];
        float x = dx * W.e1[0] + dy * W.e1[1] + dz * W.e1[2], y = dx * W.e2[0] + dy * W.e2[1] + dz * W.e2[2];
        float z = dx * W.n[0] + dy * W.n[1] + dz * W.n[2];
        float radial = hypotf(x, y);
        float gx = r * cosf(W.angle), gy = -r * sinf(W.angle);
        // the rim drawn: within 13 cm of it (or inside it), 20 cm along its axis; the game's wheel guessed: wider
        int near_rim = fabsf(z) < (W.rim ? 0.20f : reach) &&
                       (bars ? fminf(hypotf(x - gx, y - gy), hypotf(x + gx, y + gy)) < fmaxf(0.22f, r * 0.55f)
                             : radial < (W.rim ? r + 0.13f : fmaxf(r + 0.16f, 0.32f)));
        float a = -atan2f(y, x);
        if (!active || !down) W.held[h] = 0;
        else if (!W.pressed[h] && near_rim) W.held[h] = 1, W.last[h] = a, W.center[h] = 0;
        if (W.held[h]) {
            // the angle is undefined at the hub: keep the hold and the steering, rebase on the way out
            if (radial < (W.center[h] ? 0.065f : 0.045f)) W.center[h] = 1;
            else {
                if (!W.center[h]) {
                    float w = clampf(radial / 0.18f, 0.15f, 1);
                    delta_sum += wrap_pi(a - W.last[h]) * w, weight_sum += w;
                }
                W.last[h] = a, W.center[h] = 0;
            }
        }
        W.pressed[h] = down;
    }
    float sx = hands[1].x - hands[0].x, sy = hands[1].y - hands[0].y;
    int pair = W.held[0] && W.held[1] && valid[0] && valid[1] && hypotf(sx, sy) > (W.pair_valid ? 0.10f : 0.14f);
    float pair_angle = pair ? -atan2f(sy, sx) : 0;
    float change = weight_sum > 0 ? delta_sum / weight_sum : 0;
    if (W.held[0] && W.held[1]) change = pair && W.pair_valid ? wrap_pi(pair_angle - W.last_pair) : 0;
    W.pair_valid = pair, W.last_pair = pair_angle;
    if (fabsf(change) > 0.25f + 8.0f * dt) change = 0;   // a jump of tracking, not a turn
    int held = W.held[0] || W.held[1];
    if (held && !was_held) W.target = W.angle;
    W.target = held ? W.target + change : 0;
    float err = W.target - W.angle;
    float resp = held ? clampf(18.0f + 80.0f * fabsf(err), 9, 90) : 12;
    W.angle += err * (1 - expf(-dt * resp));
    W.steering = active ? clampf(W.angle / max_angle, -1, 1) : 0;
    if (!active) W.angle = W.target = 0, W.pair_valid = 0;
}

// The game's vibration of a side (sdk/ov/ov_input.c, player 1: 0 left, 1 right), its bands' amplitudes together
void vr_haptic_game(int side, float amp) {
    if (side < 0 || side > 1 || !(amp >= 0)) return;
    plat_mutex_lock(&I.lock);
    I.game_amp[side] = amp, I.game_t[side] = plat_now_ns();
    plat_mutex_unlock(&I.lock);
}

// The controllers' vibrations, each headset frame: the game's (as long as it streams it, 150 ms after its last value),
// lifted (^0.6) and scaled (MKW_VR_RUMBLE, percent, 100; 0 none), and a short pulse when a hand takes the wheel
// (MKW_VR_GRAB_PULSE, percent, 60). Each is sent for 60 ms and renewed while it goes on; stopped when it ends.
static void haptics(void) {
    static int init;
    static unsigned ver;
    static float strength = 1, grab = 0.6f;
    if (!init || ver != cfg_version()) {   // again when the menu changed a setting
        init = 1, ver = cfg_version(), strength = 1, grab = 0.6f;
        const char *e = cfg_get("MKW_VR_RUMBLE"), *g = cfg_get("MKW_VR_GRAB_PULSE");
        if (e && *e) strength = clampf((float)atof(e) / 100, 0, 3);
        if (g && *g) grab = clampf((float)atof(g) / 100, 0, 1);
        rt_log("vr: the controllers vibrate: the game's at %.0f%%, a pulse of %.0f%% when a hand takes the wheel%s",
               strength * 100, grab * 100, I.ApplyHapticFeedback ? "" : " (the runtime has no haptics: none)");
    }
    if (!I.ApplyHapticFeedback) return;
    uint64_t now = plat_now_ns();
    for (int h = 0; h < 2; h++) {
        if (W.held[h] && !I.held_was[h]) I.pulse_until[h] = now + 45000000ull, I.pulse_amp[h] = grab;
        I.held_was[h] = W.held[h];
        plat_mutex_lock(&I.lock);
        float g = I.game_t[h] && now - I.game_t[h] < 150000000ull ? I.game_amp[h] : 0;
        plat_mutex_unlock(&I.lock);
        float a = g > 0.005f ? clampf(powf(clampf(g, 0, 1), 0.6f) * strength, 0, 1) : 0;
        if (now < I.pulse_until[h]) a = fmaxf(a, I.pulse_amp[h]);
        XrHapticActionInfo hi = {.type = XR_TYPE_HAPTIC_ACTION_INFO, .action = I.act[h ? A_RHAP : A_LHAP]};
        if (a > 0.01f) {
            if (fabsf(a - I.hap_amp[h]) < 0.02f && now - I.hap_t[h] < 30000000ull) continue;
            XrHapticVibration v = {.type = XR_TYPE_HAPTIC_VIBRATION, .duration = 60000000, .frequency = XR_FREQUENCY_UNSPECIFIED,
                                   .amplitude = a};
            XrResult r = I.ApplyHapticFeedback(vr_xr.session, &hi, (const XrHapticBaseHeader *)&v);
            static int told;
            if (!told++) rt_log("vr: first vibration on the %s controller, %.2f: %s", h ? "right" : "left", a, vr_xr_result(r));
            I.hap_amp[h] = a, I.hap_t[h] = now;
        } else if (I.hap_amp[h] > 0) {
            I.StopHapticFeedback(vr_xr.session, &hi);
            I.hap_amp[h] = 0;
        }
    }
}

void vr_input_sync(XrTime t) {
    (void)t;
    XrActiveActionSet as = {I.set, XR_NULL_PATH};
    XrActionsSyncInfo si = {.type = XR_TYPE_ACTIONS_SYNC_INFO, .countActiveActionSets = 1, .activeActionSets = &as};
    XrResult r = I.SyncActions(vr_xr.session, &si);
    if (r != XR_SUCCESS) {   // XR_SESSION_NOT_FOCUSED: the headset's own menu is up; the game gets nothing from VR
        plat_mutex_lock(&I.lock);
        I.buttons = 0, I.sl[0] = I.sl[1] = I.sr[0] = I.sr[1] = 0;
        I.ptr_ok = I.ptr_hit = I.touch = 0;
        plat_mutex_unlock(&I.lock);
        return;
    }
    // The pointer: on the menu screen, the hand whose trigger was pressed last points (the right one first); where its
    // aim ray meets the screen's quad, its trigger touches the game's touch screen there (sdk/ov/ov_touch.c), and does
    // not press A or B meanwhile.
    float trig[2] = {fval(A_LTRIG), fval(A_RTRIG)};
    int ptr_ok = 0, ptr_hit = 0;
    float org[3] = {0}, end[3] = {0}, tu = 0, tv = 0;
    if (vr_cfg.pointer && vr_present_screen_shown()) {
        for (int h = 0; h < 2; h++)
            if (trig[h] > 0.5f && I.trig_was[h] <= 0.5f) I.hand = h;
        XrSpaceLocation loc = {.type = XR_TYPE_SPACE_LOCATION};
        const XrSpaceLocationFlags need = XR_SPACE_LOCATION_POSITION_VALID_BIT | XR_SPACE_LOCATION_ORIENTATION_VALID_BIT;
        if (I.aim[I.hand] && XR_SUCCEEDED(vr_fn.LocateSpace(I.aim[I.hand], vr_xr_app_space(), t, &loc)) &&
            (loc.locationFlags & need) == need) {
            const XrQuaternionf q = loc.pose.orientation;
            // the aim's forward, -z, rotated by q
            float dir[3] = {-(2 * (q.x * q.z + q.y * q.w)), -(2 * (q.y * q.z - q.x * q.w)), -(1 - 2 * (q.x * q.x + q.y * q.y))};
            org[0] = loc.pose.position.x, org[1] = loc.pose.position.y, org[2] = loc.pose.position.z;
            float D, W, H, len = 2.0f;
            vr_present_screen_rect(&D, &W, &H);
            if (dir[2] < -1e-3f) {
                float s = (-D - org[2]) / dir[2];
                float x = org[0] + dir[0] * s, y = org[1] + dir[1] * s;
                if (s > 0 && fabsf(x) <= W / 2 && fabsf(y) <= H / 2) ptr_hit = 1, len = s, tu = x / W + 0.5f, tv = 0.5f - y / H;
            }
            for (int k = 0; k < 3; k++) end[k] = org[k] + dir[k] * len;
            ptr_ok = 1;
        }
    }
    {   // MKW_VR_FAKE_POINTER=<u>:<v>:<s>[:f],... (a test): from s seconds after the menu screen first showed, the pointer
        // at u, v (0..1 from the top left) on it; :f pulls the trigger 1.5 s later
        static int nfp = -1;
        static float fp[16][4];
        static uint64_t t0;
        if (nfp < 0) {
            nfp = 0;
            for (const char *e = cfg_get("MKW_VR_FAKE_POINTER"); e && *e && nfp < 16;) {
                char f = 0;
                int got = sscanf(e, "%f:%f:%f:%c", &fp[nfp][0], &fp[nfp][1], &fp[nfp][2], &f);
                if (got >= 3) fp[nfp][3] = f == 'f', nfp++;
                e = strchr(e, ',');
                if (e) e++;
            }
        }
        if (nfp && vr_present_screen_shown()) {
            uint64_t now = plat_now_ns();
            if (!t0) t0 = now;
            double s = (now - t0) / 1e9;
            int k = -1;
            for (int i = 0; i < nfp; i++)
                if (s >= fp[i][2]) k = i;
            if (k >= 0) {
                ptr_hit = 1, tu = fp[k][0], tv = fp[k][1];
                trig[I.hand] = fp[k][3] && s >= fp[k][2] + 1.5 && s < fp[k][2] + 1.6 ? 1.0f : 0.0f;
            }
        }
    }
    int fire = ptr_hit && trig[I.hand] > 0.5f && !I.trig_was[I.hand];
    I.trig_was[0] = trig[0] > 0.5f, I.trig_was[1] = trig[1] > 0.5f;
    int touch = ptr_hit && trig[I.hand] > 0.5f;
    if (ptr_hit) trig[I.hand] = 0;   // the trigger touches and selects (menu_nav); it does not press A or B itself

    // The hands (grip poses) and the steering wheel: first person in a race
    int in_race = vr_fp_in_race(), cockpit = vr_fp_active() && !ptr_hit;
    float grip[2] = {fval(A_LGRIP), fval(A_RGRIP)};
    WHand wh[2];
    XrPosef hp[2];
    int hok[2];
    for (int h = 0; h < 2; h++) {
        XrSpaceLocation loc = {.type = XR_TYPE_SPACE_LOCATION};
        const XrSpaceLocationFlags need = XR_SPACE_LOCATION_POSITION_VALID_BIT | XR_SPACE_LOCATION_ORIENTATION_VALID_BIT;
        hok[h] = I.grip[h] && XR_SUCCEEDED(vr_fn.LocateSpace(I.grip[h], vr_xr_app_space(), t, &loc)) &&
                 (loc.locationFlags & need) == need;
        hp[h] = hok[h] ? loc.pose : (XrPosef){{0, 0, 0, 1}, {0, 0, 0}};
        wh[h] = (WHand){hp[h].position.x, hp[h].position.y, hp[h].position.z, grip[h], hok[h]};
    }
    {   // MKW_VR_FAKE_HANDS=<degrees>:<seconds> (a test): both hands on the rim, gripping, the wheel turned to and fro
        // that far, one way and back in that time
        // (<degrees>:<seconds>:0: the hands open, off the wheel, raised 0.15 m and moved out and in)
        static float fa = -1, fs, fg;
        if (fa < 0) {
            const char *e = cfg_get("MKW_VR_FAKE_HANDS");
            fa = 0, fs = 4, fg = 1;
            if (e && *e) sscanf(e, "%f:%f:%f", &fa, &fs, &fg);
        }
        if (fa > 0 && cockpit) {
            wheel_init();
            float ang = fa * 0.01745329f * sinf((float)(plat_now_ns() / 1e9) * 6.2831853f / fs);
            for (int h = 0; h < 2; h++) {   // left hand at 9 o'clock, right at 3, turned clockwise by ang
                float a0 = h ? 0.0f : 3.14159265f, a1 = a0 - ang;
                float cx = W.radius * cosf(a1), cy = W.radius * sinf(a1);   // on the rim, in its plane
                wh[h] = (WHand){W.c[0] + W.e1[0] * cx + W.e2[0] * cy, W.c[1] + W.e1[1] * cx + W.e2[1] * cy,
                                W.c[2] + W.e1[2] * cx + W.e2[2] * cy, fg, 1};
                if (fg < 0.5f) wh[h].x *= 1.5f + 0.5f * sinf(ang), wh[h].y += 0.15f;
                grip[h] = fg, hok[h] = 1;
                // a fist round the rim: the tube 80 degrees up, rolled with the wheel
                float s1 = sinf(-ang / 2), c1 = cosf(-ang / 2), s2 = sinf(0.6981317f), c2 = cosf(0.6981317f);
                hp[h] = (XrPosef){{c1 * s2, s1 * s2, s1 * c2, c1 * c2}, {wh[h].x, wh[h].y, wh[h].z}};
            }
            static int told;
            if (told++ % 120 == 0) rt_log("vr: fake hands: wheel %.0f degrees, held %d %d, steering %.2f", ang * 57.3f,
                                          W.held[0], W.held[1], W.steering);
        }
    }
    {
        uint64_t tn = plat_now_ns();
        float dt = I.wheel_t ? (float)((tn - I.wheel_t) / 1e9) : 0;
        I.wheel_t = tn;
        wheel_update(wh, cockpit, dt);
        haptics();
        if (cockpit && !I.cockpit) plat_xchg32(&I.recenter, 1);   // into the seat: the head where the driver's is
    }
    int wheel_on = cockpit && (W.held[0] || W.held[1]);

    // Switch button bits (input.h): A=0 B=1 X=2 Y=3 StickL=4 StickR=5 L=6 R=7 ZL=8 ZR=9 Plus=10 Minus=11
    // In a race Y is the item (L), as the Wii port's; in first person the grips hold the wheel and A hops and drifts (R).
    uint64_t b = 0;
    if ((bval(A_BA) && !cockpit) || trig[1] > 0.5f) b |= 1u << 0;
    if (bval(A_BA) && cockpit) b |= 1u << 7;
    if (bval(A_BB) || trig[0] > 0.5f) b |= 1u << 1;
    if (bval(A_BX)) b |= 1u << 2;
    if (bval(A_BY)) b |= in_race ? 1u << 6 : 1u << 3;
    if (grip[0] > 0.5f && !cockpit) b |= 1u << 6;
    if (grip[1] > 0.5f && !cockpit) b |= 1u << 7;
    if (bval(A_MENU)) b |= 1u << 10;
    int rc = bval(A_RCLICK);
    // both stick clicks together in a race: the two eyes' pictures saved in vrshots (to show what is seen in the headset)
    if (rc && bval(A_LCLICK) && in_race) {
        if (!I.shot_was) vr_present_shot(), rt_log("vr: both stick clicks: the eyes' pictures go to vrshots");
        I.shot_was = 1;
    } else if (!rc) I.shot_was = 0;
    if (bval(A_LCLICK) && !I.shot_was) b |= 1u << 11;
    // The right stick's click: let go without moving the stick, the view is recentred; held with the right stick up or
    // down, the world grows or shrinks (MKW_VR_WORLD_SCALE, units per metre: up makes the world smaller around you,
    // a doubling per second at full tilt) and is saved in mkw.ini when let go.
    int32_t sl[2], sr[2];
    vval(A_LSTICK, sl);
    vval(A_RSTICK, sr);
    uint64_t now = plat_now_ns();
    if (rc && !I.rclick_was) I.rclick_t = now;
    if (rc) {
        float y = sr[1] / 32767.0f;
        if (I.rclick_was && fabsf(y) > 0.3f) {
            double dt = (now - I.scale_t) / 1e9;
            if (dt > 0.1) dt = 0.1;
            float u = vr_cfg.units_per_meter * (float)exp2((fabsf(y) - 0.3f) / 0.7f * (y > 0 ? 1 : -1) * dt);
            vr_cfg.units_per_meter = fminf(10000, fmaxf(0.05f, u));
            I.scaled = 1;
        }
        sr[0] = sr[1] = 0;   // the stick sets the scale, not the game's camera
    } else if (I.rclick_was) {
        if (I.shot_was) {
        } else if (!I.scaled) {
            // a click in a race: the camera; elsewhere, or held half a second: recentre
            if (in_race && now - I.rclick_t < 500000000ull) vr_fp_toggle();
            else plat_xchg32(&I.recenter, 1);
        } else {
            char v[32];
            snprintf(v, sizeof v, "%.3f", vr_cfg.units_per_meter);
            cfg_set("MKW_VR_WORLD_SCALE", v);
            cfg_save();
            rt_log("vr: world scale %s units per metre (saved in mkw.ini)", v);
        }
        I.scaled = 0;
    }
    I.scale_t = now;
    I.rclick_was = rc;
    plat_mutex_lock(&I.lock);
    I.ptr_ok = ptr_ok, I.ptr_hit = ptr_hit, I.touch = touch, I.tu = tu, I.tv = tv;
    I.fire |= fire;
    memcpy(I.org, org, sizeof org), memcpy(I.end, end, sizeof end);
    I.buttons = b;
    I.sl[0] = sl[0], I.sl[1] = sl[1], I.sr[0] = sr[0], I.sr[1] = sr[1];
    for (int h = 0; h < 2; h++) I.hpose[h] = hp[h], I.hand_ok[h] = hok[h], I.wheel_held[h] = cockpit && W.held[h];
    I.wheel_on = wheel_on, I.wheel_x = (int32_t)lrintf(W.steering * 32767);
    I.in_race = in_race, I.cockpit = cockpit;
    plat_mutex_unlock(&I.lock);
}

int vr_input_recenter_pressed(void) { return plat_xchg32(&I.recenter, 0); }

static void pick(int32_t *x, int32_t *y, int32_t vx, int32_t vy) {
    if ((int64_t)vx * vx + (int64_t)vy * vy > (int64_t)*x * *x + (int64_t)*y * *y) *x = vx, *y = vy;
}

// The in-game menu's pad (input/input.c input_pad_read): the controllers' buttons and left stick, nothing taken (the
// menus' cursor and its presses stay the game's). 0 when there are none.
int vr_input_pad(uint64_t *buttons, int32_t sl[2]) {
    if (!vr_active() || !vr_cfg.controls || !vr_xr.running) return 0;
    plat_mutex_lock(&I.lock);
    *buttons |= I.buttons;
    pick(&sl[0], &sl[1], I.sl[0], I.sl[1]);
    plat_mutex_unlock(&I.lock);
    return 1;
}

void vr_input_merge(uint64_t *buttons, int32_t sl[2], int32_t sr[2]) {
    if (!vr_active() || !vr_cfg.controls || !vr_xr.running) return;
    plat_mutex_lock(&I.lock);
    *buttons |= I.buttons;
    // the menus' cursor, at the game's own pace (its frames)
    *buttons |= menu_nav(I.ptr_hit, I.tu, I.tv, I.fire, __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED));
    I.fire = 0;
    pick(&sl[0], &sl[1], I.sl[0], I.sl[1]);
    if (I.wheel_on) sl[0] = I.wheel_x;   // the wheel held steers, the stick's y (aiming items) stays
    pick(&sr[0], &sr[1], I.sr[0], I.sr[1]);
    plat_mutex_unlock(&I.lock);
}

// The hands for vr_present.c: their grip poses in the app space, which are known, which hold the wheel; 0 outside the
// first-person seat.
int vr_input_hands(XrPosef pose[2], int ok[2], int held[2], float wheel[5]) {
    plat_mutex_lock(&I.lock);
    int on = I.cockpit;
    wheel_init();
    // the wheel: its centre (app space), radius, angle (radians, clockwise)
    wheel[0] = -W.down, wheel[1] = -W.fwd, wheel[2] = W.bars ? fmaxf(W.radius, 0.22f) : W.radius, wheel[3] = W.angle;
    wheel[4] = (float)W.bars;
    for (int h = 0; h < 2; h++) pose[h] = I.hpose[h], ok[h] = I.hand_ok[h], held[h] = I.wheel_held[h];
    plat_mutex_unlock(&I.lock);
    return on;
}

int vr_input_pointer(float origin[3], float end[3], int *hit) {
    plat_mutex_lock(&I.lock);
    int ok = I.ptr_ok;
    memcpy(origin, I.org, sizeof I.org), memcpy(end, I.end, sizeof I.end), *hit = I.ptr_hit;
    plat_mutex_unlock(&I.lock);
    return ok;
}

int vr_touch_get(int *x, int *y) {
    if (!vr_active() || !vr_cfg.controls || !vr_xr.running) return 0;
    plat_mutex_lock(&I.lock);
    int on = I.touch;
    float u = I.tu, v = I.tv;
    plat_mutex_unlock(&I.lock);
    if (!on) return 0;
    *x = (int)lrintf(fminf(1, fmaxf(0, u)) * (float)(vr_cfg.touch_w - 1));
    *y = (int)lrintf(fminf(1, fmaxf(0, v)) * (float)(vr_cfg.touch_h - 1));
    static int told;
    if (!told++) rt_log("vr: the pointer touches the screen at %d,%d (of %dx%d)", *x, *y, vr_cfg.touch_w, vr_cfg.touch_h);
    return 1;
}
