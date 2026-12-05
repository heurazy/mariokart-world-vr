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
//   right stick click: recentre the view (as the Wii port's right stick click changed the camera, the camera here is
//   the head's)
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

XrSpace vr_xr_app_space(void);

enum { A_LSTICK, A_RSTICK, A_LTRIG, A_RTRIG, A_LGRIP, A_RGRIP, A_BA, A_BB, A_BX, A_BY, A_MENU, A_LCLICK, A_RCLICK,
       A_LAIM, A_RAIM, A_N };
static const char *const act_name[A_N] = {"left_stick", "right_stick", "left_trigger", "right_trigger", "left_grip",
                                          "right_grip", "button_a", "button_b", "button_x", "button_y", "menu",
                                          "left_stick_click", "right_stick_click", "left_aim", "right_aim"};
static const XrActionType act_type[A_N] = {
    XR_ACTION_TYPE_VECTOR2F_INPUT, XR_ACTION_TYPE_VECTOR2F_INPUT, XR_ACTION_TYPE_FLOAT_INPUT, XR_ACTION_TYPE_FLOAT_INPUT,
    XR_ACTION_TYPE_FLOAT_INPUT,    XR_ACTION_TYPE_FLOAT_INPUT,    XR_ACTION_TYPE_BOOLEAN_INPUT, XR_ACTION_TYPE_BOOLEAN_INPUT,
    XR_ACTION_TYPE_BOOLEAN_INPUT,  XR_ACTION_TYPE_BOOLEAN_INPUT,  XR_ACTION_TYPE_BOOLEAN_INPUT, XR_ACTION_TYPE_BOOLEAN_INPUT,
    XR_ACTION_TYPE_BOOLEAN_INPUT,  XR_ACTION_TYPE_POSE_INPUT,     XR_ACTION_TYPE_POSE_INPUT};
#define AIMS {A_LAIM, "/user/hand/left/input/aim/pose"}, {A_RAIM, "/user/hand/right/input/aim/pose"}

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
    XrActionSet set;
    XrSpace aim[2];             // the hands' aim poses
    // the pointer (the menu screen): the hand that points, its ray, where it meets the screen, the touch
    int hand, ptr_ok, ptr_hit, touch, trig_was[2];
    float org[3], end[3], tu, tv;
    XrAction act[A_N];
    PlatMutex lock;
    uint64_t buttons;
    int32_t sl[2], sr[2];
    int rclick_was, scaled;     // the right stick's click held; the world scale changed while it was
    uint64_t scale_t;
    volatile int32_t recenter;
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
    I.trig_was[0] = trig[0] > 0.5f, I.trig_was[1] = trig[1] > 0.5f;
    int touch = ptr_hit && trig[I.hand] > 0.5f;
    if (ptr_hit) trig[I.hand] = 0;   // the trigger touches; it does not press A or B too
    // Switch button bits (input.h): A=0 B=1 X=2 Y=3 StickL=4 StickR=5 L=6 R=7 ZL=8 ZR=9 Plus=10 Minus=11
    uint64_t b = 0;
    if (bval(A_BA) || trig[1] > 0.5f) b |= 1u << 0;
    if (bval(A_BB) || trig[0] > 0.5f) b |= 1u << 1;
    if (bval(A_BX)) b |= 1u << 2;
    if (bval(A_BY)) b |= 1u << 3;
    if (fval(A_LGRIP) > 0.5f) b |= 1u << 6;
    if (fval(A_RGRIP) > 0.5f) b |= 1u << 7;
    if (bval(A_MENU)) b |= 1u << 10;
    if (bval(A_LCLICK)) b |= 1u << 11;
    // The right stick's click: let go without moving the stick, the view is recentred; held with the right stick up or
    // down, the world grows or shrinks (MKW_VR_WORLD_SCALE, units per metre: up makes the world smaller around you,
    // a doubling per second at full tilt) and is saved in mkw.ini when let go.
    int rc = bval(A_RCLICK);
    int32_t sl[2], sr[2];
    vval(A_LSTICK, sl);
    vval(A_RSTICK, sr);
    uint64_t now = plat_now_ns();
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
        if (!I.scaled) plat_xchg32(&I.recenter, 1);
        else {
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
    memcpy(I.org, org, sizeof org), memcpy(I.end, end, sizeof end);
    I.buttons = b;
    I.sl[0] = sl[0], I.sl[1] = sl[1], I.sr[0] = sr[0], I.sr[1] = sr[1];
    plat_mutex_unlock(&I.lock);
}

int vr_input_recenter_pressed(void) { return plat_xchg32(&I.recenter, 0); }

static void pick(int32_t *x, int32_t *y, int32_t vx, int32_t vy) {
    if ((int64_t)vx * vx + (int64_t)vy * vy > (int64_t)*x * *x + (int64_t)*y * *y) *x = vx, *y = vy;
}

void vr_input_merge(uint64_t *buttons, int32_t sl[2], int32_t sr[2]) {
    if (!vr_active() || !vr_cfg.controls || !vr_xr.running) return;
    plat_mutex_lock(&I.lock);
    *buttons |= I.buttons;
    pick(&sl[0], &sl[1], I.sl[0], I.sl[1]);
    pick(&sr[0], &sr[1], I.sr[0], I.sr[1]);
    plat_mutex_unlock(&I.lock);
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
