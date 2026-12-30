// SPDX-License-Identifier: GPL-3.0-or-later
// The driver's body in first person (the Wii VR-PLUS port's character body IK, src/vr/character_body_ik.inl and
// include/vr/body_ik.h there, in C). The driver's skeleton (vr_fp.c finds its bones' world matrices, 4x4 by columns,
// which the game makes again each frame from its animation and draws from after the race camera) is named by its
// model's FSKL resource: each bone's name and parent. MK World's skeletons are flat: the arms, the head, the neck,
// the spine and the legs all hang from Skl_Root (the plumbers: Arm_1_L > Arm_2_L > Wrist_L > the fingers, Head > Cap,
// Hair, Mustache). Each race frame in first person, at the race camera:
//  - the body is latched in the kart's frame once per driver, so hits, tricks and the glider's pose do not move it
//    (and the eyes, which sit on its head); a size change (mega, mini, lightning) scales it at once with the driver's
//    root; the legs keep their own movement relative to the latched hips, held as they sat in tricks and actions;
//  - the headset's lean bends the upper body about the lower spine;
//  - each arm reaches its hand's target with a two-bone IK, an elbow pole out and down, the arm's length fitted to
//    the reach, its sleeve thinned to 65 %; the hand turns with the controller from the player's grip on the wheel;
//  - the target: the controller, moved so that the steering wheel the hands hold (vr_input.c, in front of the head)
//    is the game's own (between the driver's hands as it sat); a hand holding the wheel, or not tracked, goes to
//    the game's own hand on it, which the game's steering animation turns;
//  - the head and all under it (cap, hair, moustache) shrink to a point at the head, the neck to its own joint.
// Settings: MKW_VR_BODY (1; 0 the arms as the game's), MKW_VR_BODY_HAND (hand size, 0.65), MKW_VR_BODY_LEAN (1),
// MKW_VR_BODY_LEGS_GATE (1).
#include "vr_int.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "cfg.h"
#include "host.h"
#include "nvn_api.h"
#include "platform/platform.h"

#define MAXB 256
typedef struct { float m[12]; } M34;   // rows: m[r*4+c], c = 3 the translation (the original's Mtx34)
typedef struct { float x, y, z; } V3;

static struct {
    uint64_t arr, fskl;   // the bones' world matrices, their resource
    int n, tried;
    int parent[MAXB];
    char name[MAXB][32];
    int head, neck, root, arm[2][3], leg[2];
    // the latched seat: each bone in the kart's frame, the driver's size then, the wheel between its hands
    int latched, latch_n;  // latch_n: frames looked at for the usual pose
    int latch_pick;        // the sample latched
    M34 seat[MAXB];
    float size0;
    V3 wheel_c;           // the game's wheel (the hands' midpoint), kart frame, at size0
    float wheel_r;        // half the hands' distance
    // this frame
    M34 nat[MAXB], B[MAXB];
    float size;
    float hold[2];        // 0 the controller, 1 the game's hand on the wheel
    uint64_t t_ns;
    int recheck;          // found again: the same skeleton keeps its seat
    int spine, ankle[2];  // the lean's pivot (Spine_1), the legs' ends
    char upper[MAXB];     // the bones the lean turns: all but the hips, the lower spine and the legs
    float legs;           // 1 the legs' own movement, 0 as they sat (tricks, boosts, other actions)
    uint64_t legs_hold_ns;
    float dev_max[3]; int dev_n, dev_gated;   // the gate's measures, logged each second
    uint64_t lean_t0, f_ns;
    float roll;           // the seat's roll on the kart's pose (rails, walls), radians
    int torso_hidden, torso_told;
    float eye_back;
    float wheel_w[3];     // the hands' wheel as it sat, in the world, this frame
    int wheel_ok;
    float dq[4];          // the seat's turn with the body drawn (beyond the roll), eased
    int dq_ok, dn;
    float d_max[2];       // its measures over a second: the place moved, the turn
    V3 ofs[2];            // the palm from the wrist (the wrist's frame, at size0): the hand as it sat on the rim drawn
    int ofs_ok;           // 1 measured, -1 not measurable
    V3 cam_d;             // the camera's (MKW_VR_FP_COMFORT good): the eyes' move with the body drawn, eased
    float cam_q[4], cam_roll;
    int cam_ok;
} R;
static struct { int init, on, lean, gate, roll, torso, follow, comfort, view; float hand, fake_lean[3], back, snap, tilt; } C;   // the settings
// the seat's samples (the driver's first seconds): each bone in the kart's frame, the size, the measures compared
#define LS 30
static struct { int n, rejected; float size[LS], f[LS][18]; M34 pose[LS][MAXB]; } L;
// the player's grip on the wheel (the controller's turn in the app space as it holds the wheel straight): the
// hand's turn is the controller's from it, so a hand on the wheel is the driver's hand as it sat on it
// and the hand on the wheel: where it took hold of the rim (its angle there, from the wheel's), how far it is pulled on
static struct { int init; float q[2][4]; float t[2]; int told[2]; float phi[2], s[2]; int was[2]; } G;

// ---- the original's Mtx34 helpers ----
static V3 v3(float x, float y, float z) { return (V3){x, y, z}; }
static V3 add(V3 a, V3 b) { return v3(a.x + b.x, a.y + b.y, a.z + b.z); }
static V3 sub(V3 a, V3 b) { return v3(a.x - b.x, a.y - b.y, a.z - b.z); }
static V3 mul(V3 a, float s) { return v3(a.x * s, a.y * s, a.z * s); }
static float dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static V3 cross(V3 a, V3 b) { return v3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x); }
static float len(V3 a) { return sqrtf(dot(a, a)); }
static int norm(V3 *a) {
    float l = len(*a);
    if (!(l > 1e-6f) || !isfinite(l)) return 0;
    *a = mul(*a, 1 / l);
    return 1;
}
static float clampf(float v, float a, float b) { return v < a ? a : v > b ? b : v; }
static V3 pos(const M34 *m) { return v3(m->m[3], m->m[7], m->m[11]); }
static V3 col(const M34 *m, int c) { return v3(m->m[c], m->m[4 + c], m->m[8 + c]); }
static const M34 ident = {{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0}};
static M34 compose(const M34 *a, const M34 *b) {
    M34 r;
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 4; j++)
            r.m[i * 4 + j] = a->m[i * 4] * b->m[j] + a->m[i * 4 + 1] * b->m[4 + j] + a->m[i * 4 + 2] * b->m[8 + j] +
                             (j == 3 ? a->m[i * 4 + 3] : 0);
    return r;
}
static int invert(const M34 *a, M34 *o) {
    const float *m = a->m;
    float c00 = m[5] * m[10] - m[6] * m[9], c01 = m[6] * m[8] - m[4] * m[10], c02 = m[4] * m[9] - m[5] * m[8];
    float d = m[0] * c00 + m[1] * c01 + m[2] * c02;
    if (!(fabsf(d) > 1e-12f) || !isfinite(d)) return 0;
    float id = 1 / d, *r = o->m;
    r[0] = c00 * id, r[1] = (m[2] * m[9] - m[1] * m[10]) * id, r[2] = (m[1] * m[6] - m[2] * m[5]) * id;
    r[4] = c01 * id, r[5] = (m[0] * m[10] - m[2] * m[8]) * id, r[6] = (m[2] * m[4] - m[0] * m[6]) * id;
    r[8] = c02 * id, r[9] = (m[1] * m[8] - m[0] * m[9]) * id, r[10] = (m[0] * m[5] - m[1] * m[4]) * id;
    for (int i = 0; i < 3; i++) r[i * 4 + 3] = -(r[i * 4] * m[3] + r[i * 4 + 1] * m[7] + r[i * 4 + 2] * m[11]);
    return 1;
}
static V3 xdir(const M34 *m, V3 v) {
    return v3(m->m[0] * v.x + m->m[1] * v.y + m->m[2] * v.z, m->m[4] * v.x + m->m[5] * v.y + m->m[6] * v.z,
              m->m[8] * v.x + m->m[9] * v.y + m->m[10] * v.z);
}
static V3 xpt(const M34 *m, V3 v) { return add(xdir(m, v), pos(m)); }
static void set_pos(M34 *m, V3 p) { m->m[3] = p.x, m->m[7] = p.y, m->m[11] = p.z; }
static M34 scale_about(V3 p, float s) {
    M34 r = {{s, 0, 0, p.x * (1 - s), 0, s, 0, p.y * (1 - s), 0, 0, s, p.z * (1 - s)}};
    return r;
}

// body_ik::Solve: analytic two-bone IK, a stable elbow pole, no bone stretched
typedef struct { V3 elbow, wrist; int ok; } Arm;
static Arm solve(V3 shoulder, V3 elbow, V3 wrist, V3 target, V3 pole) {
    Arm r = {0};
    float upper = len(sub(elbow, shoulder)), lower = len(sub(wrist, elbow));
    if (!(upper > 0.001f) || !(lower > 0.001f)) return r;
    V3 axis = sub(target, shoulder);
    float distance = len(axis);
    if (!isfinite(distance)) return r;
    if (!norm(&axis)) { axis = sub(wrist, shoulder); if (!norm(&axis)) return r; }
    float eps = fminf(upper, lower) * 0.001f;
    distance = clampf(distance, fabsf(upper - lower) + eps, upper + lower - eps);
    V3 bend = sub(pole, mul(axis, dot(pole, axis)));
    if (!norm(&bend)) {
        V3 e = sub(elbow, shoulder);
        bend = sub(e, mul(axis, dot(e, axis)));
        if (!norm(&bend)) {
            bend = cross(axis, v3(0, 1, 0));
            if (!norm(&bend)) { bend = cross(axis, v3(1, 0, 0)); norm(&bend); }
        }
    }
    float along = (upper * upper - lower * lower + distance * distance) / (2 * distance);
    float height = sqrtf(fmaxf(0, upper * upper - along * along));
    r.elbow = add(shoulder, add(mul(axis, along), mul(bend, height)));
    r.wrist = add(shoulder, mul(axis, distance));
    r.ok = 1;
    return r;
}
// body_ik::Align: the rotation about a joint that turns its old segment onto the new
static M34 align(V3 origin, V3 from, V3 to) {
    if (!norm(&from) || !norm(&to)) return ident;
    float c = clampf(dot(from, to), -1, 1);
    V3 axis = cross(from, to);
    float s = len(axis);
    if (s < 1e-5f) {
        if (c > 0) return ident;
        axis = cross(from, v3(0, 1, 0));
        if (!norm(&axis)) { axis = cross(from, v3(1, 0, 0)); norm(&axis); }
        s = 0;
    } else
        axis = mul(axis, 1 / s);
    float x = axis.x, y = axis.y, z = axis.z, k = 1 - c;
    M34 m = {{x * x * k + c, x * y * k - z * s, x * z * k + y * s, 0, y * x * k + z * s, y * y * k + c, y * z * k - x * s, 0,
              z * x * k - y * s, z * y * k + x * s, z * z * k + c, 0}};
    V3 r = xdir(&m, origin);
    set_pos(&m, sub(origin, r));
    return m;
}
static M34 rot_of(const float q[4]);
// the turn taking the direction d0 and the side b0 (made square to it) onto d1 and b1: a limb's bend plane kept, so
// it never rolls round its own length (the shortest arc flips near a half turn: the arms twisted like rags)
static M34 frame_rot(V3 d0, V3 b0, V3 d1, V3 b1) {
    if (!norm(&d0) || !norm(&d1)) return ident;
    b0 = sub(b0, mul(d0, dot(b0, d0))), b1 = sub(b1, mul(d1, dot(b1, d1)));
    if (!norm(&b0) || !norm(&b1)) {
        M34 a = align(v3(0, 0, 0), d0, d1);
        set_pos(&a, v3(0, 0, 0));
        return a;
    }
    V3 c0 = cross(d0, b0), c1 = cross(d1, b1);
    const V3 f0[3] = {d0, b0, c0}, f1[3] = {d1, b1, c1};
    M34 r = ident;
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) {
            float v = 0;
            for (int k = 0; k < 3; k++) v += (&f1[k].x)[i] * (&f0[k].x)[j];
            r.m[i * 4 + j] = v;
        }
    return r;
}
// body_ik::MapSegment: a skinned limb fitted to a new segment, its cross section scaled (not widened), turned by
// the given turn (its translation unused)
static M34 map_segment_by(V3 old_o, V3 new_o, V3 old_s, V3 new_s, const M34 *turn, float cross_scale) {
    float ol = len(old_s), nl = len(new_s);
    if (ol < 0.0001f || nl < 0.0001f) return ident;
    V3 a = mul(old_s, 1 / ol);
    float k = nl / ol - cross_scale, v[3] = {a.x, a.y, a.z};
    M34 st = ident;
    st.m[0] = st.m[5] = st.m[10] = cross_scale;
    for (int r = 0; r < 3; r++)
        for (int c = 0; c < 3; c++) st.m[r * 4 + c] += k * v[r] * v[c];
    set_pos(&st, sub(old_o, xdir(&st, old_o)));
    M34 al = *turn;
    set_pos(&al, sub(old_o, xdir(&al, old_o)));
    M34 res = compose(&al, &st);
    V3 d = sub(new_o, old_o);
    res.m[3] += d.x, res.m[7] += d.y, res.m[11] += d.z;
    return res;
}
// a turn by `ang` about the unit axis `ax` through p
static M34 turn_about(V3 p, V3 ax, float ang) {
    float h = sinf(ang / 2);
    const float q[4] = {ax.x * h, ax.y * h, ax.z * h, cosf(ang / 2)};
    M34 m = rot_of(q);
    set_pos(&m, sub(p, xdir(&m, p)));
    return m;
}
static M34 rot_t(const M34 *a) {   // the turn's transpose, no translation
    M34 r = ident;
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) r.m[i * 4 + j] = a->m[j * 4 + i];
    return r;
}

// body_ik::FitArmReach: short cartoon arms fitted to a human reach, bounded
static float fit_reach(float natural, float requested, float upm) {
    if (natural < 0.001f || upm <= 0) return 1;
    return clampf(fmaxf(0.30f * upm, requested * 1.04f) / natural, 0.25f, 3.5f);
}

// rotations as quaternions (x, y, z, w), for the hand's turn between the controller and the wheel
static void quat_of(const M34 *m, float q[4]) {   // m's columns unit
    float t = m->m[0] + m->m[5] + m->m[10];
    if (t > 0) {
        float s = sqrtf(t + 1) * 2;
        q[3] = 0.25f * s, q[0] = (m->m[9] - m->m[6]) / s, q[1] = (m->m[2] - m->m[8]) / s, q[2] = (m->m[4] - m->m[1]) / s;
    } else if (m->m[0] > m->m[5] && m->m[0] > m->m[10]) {
        float s = sqrtf(1 + m->m[0] - m->m[5] - m->m[10]) * 2;
        q[3] = (m->m[9] - m->m[6]) / s, q[0] = 0.25f * s, q[1] = (m->m[1] + m->m[4]) / s, q[2] = (m->m[2] + m->m[8]) / s;
    } else if (m->m[5] > m->m[10]) {
        float s = sqrtf(1 + m->m[5] - m->m[0] - m->m[10]) * 2;
        q[3] = (m->m[2] - m->m[8]) / s, q[0] = (m->m[1] + m->m[4]) / s, q[1] = 0.25f * s, q[2] = (m->m[6] + m->m[9]) / s;
    } else {
        float s = sqrtf(1 + m->m[10] - m->m[0] - m->m[5]) * 2;
        q[3] = (m->m[4] - m->m[1]) / s, q[0] = (m->m[2] + m->m[8]) / s, q[1] = (m->m[6] + m->m[9]) / s, q[2] = 0.25f * s;
    }
}
static M34 rot_of(const float q[4]) {
    float x = q[0], y = q[1], z = q[2], w = q[3];
    M34 m = {{1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 0, 2 * (x * y + z * w),
              1 - 2 * (x * x + z * z), 2 * (y * z - x * w), 0, 2 * (x * z - y * w), 2 * (y * z + x * w),
              1 - 2 * (x * x + y * y), 0}};
    return m;
}
static void slerp(const float a[4], const float b0[4], float t, float o[4]) {
    float b[4] = {b0[0], b0[1], b0[2], b0[3]}, d = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
    if (d < 0) d = -d, b[0] = -b[0], b[1] = -b[1], b[2] = -b[2], b[3] = -b[3];
    float ka = 1 - t, kb = t;
    if (d < 0.9995f) {
        float th = acosf(d), sn = sinf(th);
        ka = sinf((1 - t) * th) / sn, kb = sinf(t * th) / sn;
    }
    float l = 0;
    for (int i = 0; i < 4; i++) o[i] = a[i] * ka + b[i] * kb, l += o[i] * o[i];
    l = 1 / sqrtf(l);
    for (int i = 0; i < 4; i++) o[i] *= l;
}
static float det3(const M34 *m) { return dot(col(m, 0), cross(col(m, 1), col(m, 2))); }
static M34 flip0(M34 m) {   // its first axis turned around: a mirrored frame made a rotation, and back
    m.m[0] = -m.m[0], m.m[4] = -m.m[4], m.m[8] = -m.m[8];
    return m;
}
static M34 unit_axes(M34 m) {   // its columns made unit, the translation kept
    for (int c = 0; c < 3; c++) {
        float l = len(col(&m, c));
        if (l > 1e-6f)
            for (int r = 0; r < 3; r++) m.m[r * 4 + c] /= l;
    }
    return m;
}

// a to b by t: places and sizes straight, the turn along the shortest arc
static M34 blend_m(const M34 *a, const M34 *b, float t) {
    if (t <= 0) return *a;
    if (t >= 1) return *b;
    M34 ua = unit_axes(*a), ub = unit_axes(*b);
    int mir = det3(&ua) < 0;
    if (mir) ua = flip0(ua), ub = flip0(ub);
    float qa[4], qb[4], q[4];
    quat_of(&ua, qa), quat_of(&ub, qb), slerp(qa, qb, t, q);
    M34 r = rot_of(q);
    if (mir) r = flip0(r);
    for (int c = 0; c < 3; c++) {
        float l = len(col(a, c)) * (1 - t) + len(col(b, c)) * t;
        for (int k = 0; k < 3; k++) r.m[k * 4 + c] *= l;
    }
    set_pos(&r, add(mul(pos(a), 1 - t), mul(pos(b), t)));
    return r;
}

// ---- the skeleton's resource ----
static int rd_ok(uint64_t a, uint64_t n) { return a && mem_guest_readable(a, n); }
static uint64_t rd64(uint64_t a) { return *(const uint64_t *)(uintptr_t)a; }
static uint32_t rd32(uint64_t a) { return *(const uint32_t *)(uintptr_t)a; }
static uint16_t rd16(uint64_t a) { return *(const uint16_t *)(uintptr_t)a; }

static int fskl_min = 8;   // 1 for the diagnostic
static int fskl_ok(uint64_t p) {
    if (!rd_ok(p, 0x40) || rd32(p) != 0x4c4b5346u) return 0;   // "FSKL"
    int n = rd16(p + 0x38);
    return n >= fskl_min && n <= MAXB && rd_ok(rd64(p + 0x10), (uint64_t)n * 0x58);
}

// The FSKL near a pointer to the bones' array: the game's skeleton object holds both (0x2301a2570 in a test: the
// resource, flags, then the array).
static uint64_t find_fskl(uint64_t arr) {
    for (int64_t d = -0x8000; d <= 0x8000; d += 8) {
        uint64_t a = arr + (uint64_t)d;
        if (!rd_ok(a, 8) || rd64(a) != arr) continue;
        for (int k = -8; k <= 8; k++) {
            uint64_t q = a + (uint64_t)(k * 8);
            if (rd_ok(q, 8) && fskl_ok(rd64(q))) return rd64(q);
        }
    }
    return 0;
}

// For the skeleton's search (vr_fp.c, its own thread): the bones at arr named by an FSKL with both arms and a head
// (any character: the names, not the plumbers' order): its bone count and the head's index, else 0.
static int fskl_index(uint64_t f, const char *const *names) {
    int n = rd16(f + 0x38);
    uint64_t b = rd64(f + 0x10);
    for (; *names; names++)
        for (int i = 0; i < n; i++) {
            uint64_t s = rd64(b + (uint64_t)i * 0x58);
            if (!rd_ok(s, 2)) continue;
            size_t l = rd16(s), k = strlen(*names);
            if (l == k && rd_ok(s + 2, l) && !memcmp((const void *)(uintptr_t)(s + 2), *names, l)) return i;
        }
    return -1;
}
int vr_body_probe(uint64_t arr, int *nbones, int *head) {
    uint64_t f = find_fskl(arr);
    if (!f) return 0;
    static const char *const hd[] = {"Head", "head", "Face", "face", NULL}, *const a[6][3] = {
        {"Arm_1_L", "arm_l1", NULL}, {"Arm_2_L", "arm_l2", NULL}, {"Wrist_L", "wrist_l1", NULL},
        {"Arm_1_R", "arm_r1", NULL}, {"Arm_2_R", "arm_r2", NULL}, {"Wrist_R", "wrist_r1", NULL}};
    for (int k = 0; k < 6; k++)
        if (fskl_index(f, a[k]) < 0) return 0;
    int h = fskl_index(f, hd);
    if (h < 0) return 0;
    *nbones = rd16(f + 0x38), *head = h;
    return 1;
}

// a diagnostic: the names of a named skeleton at arr (each resource once)
void vr_body_log_skel(uint64_t arr) {
    fskl_min = 1;
    uint64_t f0 = find_fskl(arr);
    fskl_min = 8;
    if (!f0) return;
    static uint64_t seen[64];
    static int ns;
    uint64_t f = f0;
    for (int i = 0; i < ns; i++)
        if (seen[i] == f) return;
    if (ns >= 64) return;
    seen[ns++] = f;
    int n = rd16(f + 0x38);
    uint64_t b = rd64(f + 0x10);
    char line[1400];
    int o = snprintf(line, sizeof line, "vr: skel %llx at %llx, %d bones:", (unsigned long long)f, (unsigned long long)arr, n);
    for (int i = 0; i < n && i < 200 && o < 1350; i++) {
        uint64_t s = rd64(b + (uint64_t)i * 0x58);
        char nm[32] = "?";
        if (rd_ok(s, 2)) {
            int l = rd16(s);
            if (l > 31) l = 31;
            if (rd_ok(s + 2, (uint64_t)l)) memcpy(nm, (const void *)(uintptr_t)(s + 2), (size_t)l), nm[l] = 0;
        }
        o += snprintf(line + o, sizeof line - (size_t)o, " %d:%s<%d", i, nm, (int)(int16_t)rd16(b + (uint64_t)i * 0x58 + 0x22));
    }
    rt_log("%s", line);
    // its model (FMDL, pointing at it): the shapes' names and their fields
    uint64_t m = 0;
    for (int64_t d = -0x200000; d <= 0x200000 && !m; d += 8) {
        uint64_t q = f + (uint64_t)d;
        if (!rd_ok(q, 0x80) || rd32(q) != 0x4c444d46u) continue;   // "FMDL"
        for (int k = 1; k < 16; k++)
            if (rd64(q + (uint64_t)k * 8) == f) { m = q; break; }
    }
    if (!m) { rt_log("vr: skel %llx: no model found", (unsigned long long)f); return; }

    for (int k = 1; k < 16; k++) {
        uint64_t sa = rd64(m + (uint64_t)k * 8);
        if (!rd_ok(sa, 0x100) || rd32(sa) != 0x50485346u) continue;   // "FSHP"
        int stride = 0;
        for (int o = 0x10; o < 0x200; o += 4)
            if (rd_ok(sa + (uint64_t)o, 4) && rd32(sa + (uint64_t)o) == 0x50485346u) { stride = o; break; }
        rt_log("vr: model %llx: shapes at %llx, %d bytes each", (unsigned long long)m, (unsigned long long)sa, stride);
        for (int i = 0; i < 80 && stride; i++) {
            uint64_t e = sa + (uint64_t)i * (uint64_t)stride;
            if (!rd_ok(e, (uint64_t)stride) || rd32(e) != 0x50485346u) break;
            char nm[48] = "?";
            uint64_t sp = rd64(e + 8);
            if (rd_ok(sp, 2)) {
                int l = rd16(sp);
                if (l > 47) l = 47;
                if (rd_ok(sp + 2, (uint64_t)l)) memcpy(nm, (const void *)(uintptr_t)(sp + 2), (size_t)l), nm[l] = 0;
            }
            char hx[200];
            int o = 0;
            for (int b2 = 0x50; b2 < stride && b2 < 0x70; b2 += 2) o += snprintf(hx + o, sizeof hx - (size_t)o, " %04x", rd16(e + (uint64_t)b2));
            rt_log("vr: shape %d %s:%s", i, nm, hx);
        }
    }
}

static int find_bone(const char *const *names) {
    for (; *names; names++)
        for (int i = 0; i < R.n; i++)
            if (!strcmp(R.name[i], *names)) return i;
    return -1;
}
static int descends(int b, int a) {
    for (int k = 0; k < R.n && b >= 0; k++, b = R.parent[b])
        if (b == a) return 1;
    return 0;
}

// Names and parents from the FSKL's bones (0x58 bytes each: the name's u16 length and text, index and parent at
// 0x20/0x22); 0 when it is not one skeleton or not one with arms and a head.
static int read_rig(uint64_t arr) {
    uint64_t f = find_fskl(arr);
    if (!f) return 0;
    int n = rd16(f + 0x38);
    uint64_t b = rd64(f + 0x10);
    for (int i = 0; i < n; i++) {
        uint64_t e = b + (uint64_t)i * 0x58, s = rd64(e);
        if (rd16(e + 0x20) != i) return 0;
        int p = rd16(e + 0x22);
        R.parent[i] = p == 0xffff ? -1 : p;
        if (R.parent[i] >= i) return 0;   // parents first
        R.name[i][0] = 0;
        if (rd_ok(s, 2)) {
            int l = rd16(s);
            if (l > 31) l = 31;
            if (rd_ok(s + 2, (uint64_t)l)) memcpy(R.name[i], (const void *)(uintptr_t)(s + 2), (size_t)l), R.name[i][l] = 0;
        }
    }
    R.n = n, R.fskl = f;
    static const char *const head[] = {"Head", "head", "Face", "face", NULL}, *const neck[] = {"Neck", "neck", NULL},
                             *const root[] = {"Skl_Root", "Root", NULL},
                             *const a[2][3][3] = {{{"Arm_1_L", "arm_l1", NULL}, {"Arm_2_L", "arm_l2", NULL}, {"Wrist_L", "wrist_l1", NULL}},
                                                  {{"Arm_1_R", "arm_r1", NULL}, {"Arm_2_R", "arm_r2", NULL}, {"Wrist_R", "wrist_r1", NULL}}},
                             *const leg[2][3] = {{"Leg_1_L", "leg_l1", NULL}, {"Leg_1_R", "leg_r1", NULL}};
    R.head = find_bone(head), R.neck = find_bone(neck), R.root = find_bone(root);
    for (int h = 0; h < 2; h++) {
        for (int j = 0; j < 3; j++) R.arm[h][j] = find_bone(a[h][j]);
        R.leg[h] = find_bone(leg[h]);
    }
    static const char *const spine[] = {"Spine_1", "spin", "Spine", "Waist", NULL},
                             *const ank[2][4] = {{"Ankle_L", "ankle_l1", "Foot_L", NULL}, {"Ankle_R", "ankle_r1", "Foot_R", NULL}};
    R.spine = find_bone(spine);
    for (int h = 0; h < 2; h++) R.ankle[h] = find_bone(ank[h]);
    for (int i = 0; i < n; i++) {   // the upper body: not the root's chain, not the lower spine or waist, not the legs
        int low = 0;
        for (int k = i; k >= 0; k = R.parent[k])
            if (k == R.leg[0] || k == R.leg[1]) low = 1;
        R.upper[i] = !low && R.parent[i] >= 0 && i != R.spine && strncmp(R.name[i], "Waist", 5) &&
                     strncmp(R.name[i], "Hip", 3);
    }
    for (int i = 0; i < n; i++)   // the root's chain (Root, Skl_Root): ancestors of the head stay
        if (descends(R.head, i) && i != R.head) R.upper[i] = 0;
    for (int h = 0; h < 2; h++)
        if (R.arm[h][0] < 0 || R.arm[h][1] < 0 || R.arm[h][2] < 0 || !descends(R.arm[h][1], R.arm[h][0]) ||
            !descends(R.arm[h][2], R.arm[h][1]))
            return 0;
    return R.head >= 0 && R.root >= 0;
}

static void log_rig(void) {
    char line[512];
    int o = 0;
    for (int i = 0; i < R.n; i++) {
        o += snprintf(line + o, sizeof line - (size_t)o, "%d:%s<%d ", i, R.name[i], R.parent[i]);
        if (o > 400 || i == R.n - 1) rt_log("vr: body: %s", line), o = 0;
    }
}

static int rig(uint64_t arr) {
    if (R.arr == arr && R.n) {
        if (!R.recheck) return 1;
        R.recheck = 0;
        if (find_fskl(arr) == R.fskl) return 1;
        R.tried = 0;
    }
    if (R.tried && R.arr == arr) return 0;
    memset(&R, 0, sizeof R);
    L.n = L.rejected = 0;
    R.tried = 1, R.arr = arr;
    if (!read_rig(arr)) {
        R.n = 0;
        rt_log("vr: body: the skeleton's resource near %llx not found or without arms and head: no body",
               (unsigned long long)arr);
        return 0;
    }
    rt_log("vr: body: the driver's skeleton (FSKL %llx), %d bones: head %d, neck %d, arms %d-%d-%d and %d-%d-%d, legs %d %d",
           (unsigned long long)R.fskl, R.n, R.head, R.neck, R.arm[0][0], R.arm[0][1], R.arm[0][2], R.arm[1][0],
           R.arm[1][1], R.arm[1][2], R.leg[0], R.leg[1]);
    rt_log("vr: body: the lean's pivot %d, the feet %d %d", R.spine, R.ankle[0], R.ankle[1]);
    {
        char line[600];
        int o = snprintf(line, sizeof line, "the lean turns:");
        for (int i = 0; i < R.n && o < 560; i++)
            if (R.upper[i]) o += snprintf(line + o, sizeof line - (size_t)o, " %s", R.name[i]);
        rt_log("vr: body: %s", line);
    }
    log_rig();
    return 1;
}

// the game's bone (4x4 by columns, w row 0 0 0 1) as an M34, and back
static M34 bone_get(const float *b) {
    M34 m;
    for (int r = 0; r < 3; r++)
        for (int c = 0; c < 4; c++) m.m[r * 4 + c] = b[c * 4 + r];
    return m;
}
static void bone_put(float *b, const M34 *m) {
    for (int r = 0; r < 3; r++)
        for (int c = 0; c < 4; c++) b[c * 4 + r] = m->m[r * 4 + c];
}
static int m_ok(const M34 *m) {
    for (int k = 0; k < 12; k++)
        if (!(fabsf(m->m[k]) < 1e6f)) return 0;
    return 1;
}

// The kart's pose (vr_fp.c: axes x left, y up, z forward, unit, then its position) as an M34 kart-to-world.
static M34 kart_m(const float *k) {
    M34 K;
    for (int r = 0; r < 3; r++) K.m[r * 4] = k[r], K.m[r * 4 + 1] = k[3 + r], K.m[r * 4 + 2] = k[6 + r], K.m[r * 4 + 3] = k[9 + r];
    return K;
}

// Step 1, before the eyes are placed: the bones read, the seat latched (once per skeleton), the body put on it.
// eye_base (out): the latched head in the kart's frame at this frame's size; *size: the driver's size against the
// latch's. 0 when there is no body to pose (the head then hidden by vr_fp.c's own way).
int vr_body_frame(uint64_t arr, const float kart[12], const float eye_off[2], float eye[3], float wheel[4], float E12[12],
                  float Er12[12]) {
    static unsigned ver;
    if (ver != cfg_version()) ver = cfg_version(), C.init = 0;   // again when the menu changed a setting
    if (!C.init) {
        C.init = 1;
        C.on = rt_knob("VR_BODY", "1");
        const char *e = cfg_get("MKW_VR_BODY_HAND");
        C.hand = e && *e ? (float)atof(e) : 0.65f;
        if (!(C.hand > 0.05f && C.hand <= 2)) C.hand = 0.65f;
        C.lean = rt_knob("VR_BODY_LEAN", "1");
        C.gate = rt_knob("VR_BODY_LEGS_GATE", "1");
        C.roll = rt_knob("VR_FP_ROLL", "1");
        C.follow = rt_knob("VR_FP_FOLLOW", "1");
        const char *cf = cfg_get("MKW_VR_FP_COMFORT"), *bv = cfg_get("MKW_VR_BODY_VIEW");
        C.comfort = cf && !strcmp(cf, "good") ? 1 : cf && !strcmp(cf, "small") ? 2 : 0;
        C.view = bv && !strcmp(bv, "arms") ? 1 : bv && !strcmp(bv, "hands") ? 2 : 0;
        rt_log("vr: body: first-person comfort %s, the body shown %s", C.comfort == 1 ? "good (eased)" : C.comfort == 2 ? "small (the kart's pose only)" : "big (the kart drawn)",
               C.view == 1 ? "arms and hands" : C.view == 2 ? "hands only" : "whole");
        const char *bk = cfg_get("MKW_VR_FP_BACK");
        C.back = bk && *bk ? (float)atof(bk) : 0.25f;
        if (!(C.back >= 0 && C.back <= 1)) C.back = 0.25f;
        const char *sn = cfg_get("MKW_VR_WHEEL_SNAP");
        C.snap = sn && *sn ? (float)atof(sn) : 0.8f;
        if (!(C.snap >= 0 && C.snap <= 1)) C.snap = 0.8f;
        // the wheel drawn does not turn (in the kart body's mesh, no bone: 06/12/2026; the game's steering slides the
        // driver's hands on its rim); its tilt, the top toward the driver (degrees, 35; the game's hands gave
        // nothing steady)
        const char *tt = cfg_get("MKW_VR_WHEEL_TILT");
        C.tilt = (tt && *tt ? (float)atof(tt) : 35) * 0.01745329f;
        if (!(fabsf(C.tilt) <= 1.4f)) C.tilt = 35 * 0.01745329f;
        const char *t = cfg_get("MKW_VR_BODY_TORSO");
        C.torso = t && !strcmp(t, "show") ? 1 : t && !strcmp(t, "hide") ? 2 : 0;
        const char *f = cfg_get("MKW_VR_FAKE_LEAN");   // a test: <x>:<z>:<seconds>, metres, the head swayed so
        if (f && *f) sscanf(f, "%f:%f:%f", &C.fake_lean[0], &C.fake_lean[1], &C.fake_lean[2]);
    }
    if (!rig(arr)) return 0;
    const float *b = (const float *)(uintptr_t)arr;
    for (int i = 0; i < R.n; i++) {
        R.nat[i] = bone_get(b + i * 16);
        if (!m_ok(&R.nat[i])) return 0;
    }
    M34 K = kart_m(kart), Ki;
    if (!invert(&K, &Ki)) return 0;
    float size = len(col(&R.nat[R.root], 0));
    if (!(size > 1e-4f)) return 0;
    // the seat: the driver's usual pose over its first 2 s (the medoid of up to 30 samples by the head, the wrists
    // and the feet, one each 4 frames) among the driving ones (the wrists below the head, a wheel's width apart), so
    // a trick, a hop, a hit or the start's wave at the moment the skeleton is found does not stay (the most upright
    // pose before: a trick's, Mario's head 0.45 m up and the arms raised, 06/12/2026). Past 4 s with none, any pose.
    R.latch_n++;
    if (L.n < LS && (R.latch_n < 120 || !R.latched) && (R.latch_n & 3) == 1) {
        M34 *P = L.pose[L.n];
        for (int i = 0; i < R.n; i++) P[i] = compose(&Ki, &R.nat[i]);
        float is = 1 / size, *f = L.f[L.n];
        V3 h = mul(pos(&P[R.head]), is), wl = mul(pos(&P[R.arm[0][2]]), is), wr = mul(pos(&P[R.arm[1][2]]), is);
        V3 rt = mul(pos(&P[R.root]), is), mid = mul(add(wl, wr), 0.5f);
        float wr_r = len(sub(wl, wr)) * 0.5f;
        int good = h.y - mid.y > 0.04f && wr_r > 0.05f && wr_r < 0.45f && h.y - rt.y > 0.05f;
        if (good || R.latch_n > 240) {
            V3 fv[6] = {h, wl, wr, rt, rt, rt};
            for (int a = 0; a < 2; a++)
                if (R.ankle[a] >= 0) fv[4 + a] = mul(pos(&P[R.ankle[a]]), is);
            memcpy(f, fv, sizeof fv);
            L.size[L.n++] = size;
            int best = 0;
            float bs = 1e30f;
            for (int a = 0; a < L.n; a++) {
                float sum = 0;
                for (int b2 = 0; b2 < L.n; b2++) {
                    float d = 0;
                    for (int k = 0; k < 18; k++) d += (L.f[a][k] - L.f[b2][k]) * (L.f[a][k] - L.f[b2][k]);
                    sum += sqrtf(d);
                }
                if (sum < bs) bs = sum, best = a;
            }
            if (!R.latched || best != R.latch_pick) {
                int first = !R.latched;
                memcpy(R.seat, L.pose[best], sizeof(M34) * (size_t)R.n);
                R.size0 = L.size[best], R.latch_pick = best, R.ofs_ok = 0;
                V3 l = pos(&R.seat[R.arm[0][2]]), r = pos(&R.seat[R.arm[1][2]]);
                R.wheel_c = mul(add(l, r), 0.5f), R.wheel_r = len(sub(l, r)) * 0.5f;
                if (first) {
                    R.latched = 1, R.hold[0] = R.hold[1] = 1, R.legs = 1;
                    V3 hh = pos(&R.seat[R.head]);
                    rt_log("vr: body: the seat latched (size %.3f): head %.2f m up %.2f forward, the hands' wheel %.2f up %.2f forward, radius %.2f m (wrists' sides %+.0f %+.0f)",
                           size, hh.y, hh.z, R.wheel_c.y, R.wheel_c.z, R.wheel_r, det3(&R.seat[R.arm[0][2]]), det3(&R.seat[R.arm[1][2]]));
                }
            }
        } else L.rejected++;
        if (R.latched && (L.n == LS || R.latch_n >= 117)) {
            V3 hh = pos(&R.seat[R.head]);
            rt_log("vr: body: the seat settled on sample %d of %d (%d not driving): head %.2f m up %.2f forward, the hands' wheel %.2f up %.2f forward, radius %.2f m",
                   R.latch_pick, L.n, L.rejected, hh.y, hh.z, R.wheel_c.y, R.wheel_c.z, R.wheel_r);
            L.n = LS;   // done
        }
    }
    if (!R.latched) return 0;
    R.size = clampf(size / R.size0, 0.05f, 20);
    uint64_t now = plat_now_ns();
    float dt = R.f_ns ? fminf(0.1f, (float)((now - R.f_ns) / 1e9)) : 0;
    R.f_ns = now;
    // The kart drawn rolls on the kart's pose on rails and walls (the model's base, bone 0, up to 75 degrees on it,
    // 06/12/2026; the pose stays upright): the seat rolls with it, about the base, so the body stays in the kart drawn
    // and the camera with it. Its roll only (a spin or a flip of a hit is not followed), past 8 degrees (the small
    // leans of the turns are not), at most 200 degrees a second.
    {
        M34 b0 = compose(&Ki, &R.nat[0]);
        V3 u1 = col(&b0, 1), u0 = col(&R.seat[0], 1);
        float want = 0;
        if (C.roll && norm(&u1) && norm(&u0)) {
            float a = remainderf(atan2f(u1.x, u1.y) - atan2f(u0.x, u0.y), 6.2831853f), d = fabsf(a) * 57.2958f;
            want = a * clampf((d - 8) / 12, 0, 1);
        }
        float step = 3.5f * dt;
        R.roll += clampf(want - R.roll, -step, step);
        static int told;
        if (fabsf(R.roll) > 0.35f && told++ < 20)
            rt_log("vr: body: the kart drawn rolls %.0f degrees on its pose (a rail, a wall): the seat and the camera with it",
                   R.roll * 57.2958f);
    }
    // Er: that roll about the kart's forward axis through the base (the kart's frame, at this size): the horizon's
    M34 Er = ident;
    {
        float th = -R.roll, cs = cosf(th), sn = sinf(th);
        Er.m[0] = cs, Er.m[1] = -sn, Er.m[4] = sn, Er.m[5] = cs;
        V3 c = mul(pos(&R.seat[0]), R.size);
        set_pos(&Er, sub(c, xdir(&Er, c)));
    }
    // E: the seat on the body drawn. The driver's base (bone 0) moves on the kart's pose with the kart drawn: the
    // suspension's bounce, its lean and a drift's turn (the body stayed on the pose, out of the kart drawn, 06/12/2026).
    // Followed: its place; its roll (above, eased: the horizon's); its other turn up to 35 degrees, less to none at 60
    // (a trick's spin or flip, a hit's), eased over 60 ms. The eyes and the heading ride on it (vr_fp.c), the horizon
    // only on the roll. MKW_VR_FP_FOLLOW=0: the roll only.
    M34 E = Er;
    if (C.follow) {
        M34 A = compose(&Ki, &R.nat[0]), ua = unit_axes(A), u0 = unit_axes(R.seat[0]), u0t = rot_t(&u0), Ert = rot_t(&Er);
        set_pos(&ua, v3(0, 0, 0));
        M34 Rd = compose(&ua, &u0t), Q = compose(&Rd, &Ert);   // the base's turn since it sat; beyond the roll
        float q[4], qt[4];
        quat_of(&Q, q);
        if (q[3] < 0)
            for (int k = 0; k < 4; k++) q[k] = -q[k];
        float th = 2 * acosf(clampf(q[3], -1, 1)) * 57.2958f, w = clampf((60 - th) / 25, 0, 1);
        static const float qi[4] = {0, 0, 0, 1};
        slerp(qi, q, w, qt);
        if (!R.dq_ok) memcpy(R.dq, qt, sizeof qt), R.dq_ok = 1;
        else slerp(R.dq, qt, dt > 0 ? fminf(1, dt / 0.06f) : 1, R.dq);
        M34 Rw = rot_of(R.dq), Err = Er;
        set_pos(&Err, v3(0, 0, 0));
        E = compose(&Rw, &Err);
        V3 t = sub(pos(&A), xdir(&E, mul(pos(&R.seat[0]), R.size)));
        float tl = len(t), lim = 1.5f * R.size;
        if (tl > lim) t = mul(t, lim / tl);
        set_pos(&E, t);
        R.d_max[0] = fmaxf(R.d_max[0], tl / R.size), R.d_max[1] = fmaxf(R.d_max[1], th);
        if (++R.dn % 60 == 0) {
            static int told;
            if (told++ < 40)
                rt_log("vr: body: the seat on the body drawn over a second: moved %.3f, turned %.0f degrees at most (now %.0f, followed %.0f%%)",
                       R.d_max[0], R.d_max[1], th, w * 100);
            R.d_max[0] = R.d_max[1] = 0;
        }
    }
    // the latched body: the kart's frame, on the body drawn, scaled about its origin by the driver's size
    M34 Ks = compose(&K, &E);
    for (int r = 0; r < 3; r++)
        for (int c = 0; c < 3; c++) Ks.m[r * 4 + c] *= R.size;
    for (int i = 0; i < R.n; i++) R.B[i] = compose(&Ks, &R.seat[i]);
    {
        V3 ww = xpt(&Ks, R.wheel_c);
        R.wheel_w[0] = ww.x, R.wheel_w[1] = ww.y, R.wheel_w[2] = ww.z, R.wheel_ok = R.latch_n > 120;
    }
    // the legs: their own movement relative to the hips (Skl_Root), the hips where they sat. The original lets them
    // move only in the driving animations (drive, drift, steer, wait, reverse), not in tricks, the mini-turbo's bonus
    // or other actions; MK World's animation ids are not known here, so the driver's own pose says it: a foot 0.15 m
    // from where it sat (against the hips), or the hips 0.30 m or 45 degrees from the seat, hold the legs as they sat,
    // a quarter second more after, eased over 0.15 s (MKW_VR_BODY_LEGS_GATE=0: always their own movement). Measured
    // 06/12/2026 (Mario, a GP race): driving 0.07 m (feet), 0.08 m and 9 degrees (hips); drifts up to 0.20 m and 25
    // degrees (hips), the feet still; tricks and hits 0.4-0.8 m, 30-100 degrees, the feet 0.5-0.6 m.
    M34 ri;
    if (invert(&R.nat[R.root], &ri)) {
        // the hips as they are and as they sat, against the kart's frame and against the model's base (bone 0,
        // which leans with the kart drawn on rails and walls); the larger. On a rail or a wall the base and the hips
        // lean together and the feet stay: held or not, the legs look the same.
        M34 rel = compose(&R.B[R.root], &ri), si, b0i, s0i, rk = compose(&Ki, &R.nat[R.root]);
        float dr = len(sub(mul(pos(&rk), 1 / R.size), pos(&R.seat[R.root]))), du;
        V3 ua = col(&rk, 1), ub = col(&R.seat[R.root], 1);
        du = norm(&ua) && norm(&ub) ? acosf(clampf(dot(ua, ub), -1, 1)) * 57.2958f : 0;
        if (invert(&R.nat[0], &b0i) && invert(&R.seat[0], &s0i)) {
            M34 bk = compose(&b0i, &R.nat[R.root]), bs = compose(&s0i, &R.seat[R.root]);
            dr = fmaxf(dr, len(sub(pos(&bk), pos(&bs))) * R.size0);
            V3 ba = col(&bk, 1), bb = col(&bs, 1);
            if (norm(&ba) && norm(&bb)) du = fmaxf(du, acosf(clampf(dot(ba, bb), -1, 1)) * 57.2958f);
        }
        float dl = 0;
        if (invert(&R.seat[R.root], &si))
            for (int h = 0; h < 2; h++) {
                if (R.ankle[h] < 0) continue;
                V3 an = xpt(&ri, pos(&R.nat[R.ankle[h]])), as = xpt(&si, pos(&R.seat[R.ankle[h]]));
                dl = fmaxf(dl, len(sub(an, as)) * R.size0);
            }
        uint64_t now = plat_now_ns();
        static uint64_t last;
        float dt = last ? fminf(0.1f, (float)((now - last) / 1e9)) : 0;
        last = now;
        int bad = C.gate && (dl > 0.15f || dr > 0.30f || du > 45);
        if (bad) R.legs_hold_ns = now + 250000000ull;
        float want = now < R.legs_hold_ns ? 0.0f : 1.0f;
        R.legs += (want - R.legs) * (dt > 0 ? fminf(1, dt / 0.15f) : 1);
        R.dev_max[0] = fmaxf(R.dev_max[0], dr), R.dev_max[1] = fmaxf(R.dev_max[1], du), R.dev_max[2] = fmaxf(R.dev_max[2], dl);
        R.dev_gated += bad;
        if (++R.dev_n >= 60) {
            static int told;
            if (R.dev_gated && told++ < 100)
                rt_log("vr: body: legs gate over a second (frame %llu): hips moved %.2f m, turned %.0f deg, feet %.2f m at most; held %d frames",
                       (unsigned long long)__atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED), R.dev_max[0],
                       R.dev_max[1], R.dev_max[2], R.dev_gated);
            R.dev_n = R.dev_gated = 0, R.dev_max[0] = R.dev_max[1] = R.dev_max[2] = 0;
        }
        for (int i = 0; i < R.n; i++)
            if ((R.leg[0] >= 0 && descends(i, R.leg[0])) || (R.leg[1] >= 0 && descends(i, R.leg[1]))) {
                M34 own = compose(&rel, &R.nat[i]);
                R.B[i] = blend_m(&R.B[i], &own, R.legs);
            }
    }
    // The eyes (the original's cockpit anchor): on the latched head (eye_off up and forward of it), but kept behind
    // the game's controls by 0.35-0.42 m (by their width) and at most 0.45 m, 0.25-0.45 m above them: the wheel in
    // reach, where the player's hands hold it (EyeBehindControls, EyeAboveControls). Kart frame, not rolled, this size.
    V3 h = pos(&R.seat[R.head]), w = R.wheel_c;
    float clear = clampf(0.30f + R.wheel_r * 0.25f, 0.35f, 0.42f);
    V3 e = v3(h.x, clampf(h.y + eye_off[0], w.y + 0.25f, w.y + 0.45f), clampf(h.z + eye_off[1], w.z - 0.45f, w.z - clear));
    // MK World's characters sit over their wheels (a Koopa's head right above it: the rule above put the eyes 0.48 m
    // behind its own, over its belly): at most MKW_VR_FP_BACK (0.25 m) behind the head's own eyes, the wheel nearer
    e.z = fmaxf(e.z, h.z + eye_off[1] - C.back);
    R.eye_back = h.z + eye_off[1] - e.z;   // how far behind the head's own eyes (in the body)
    e = mul(e, R.size), w = mul(w, R.size);
    eye[0] = e.x, eye[1] = e.y, eye[2] = e.z;
    wheel[0] = w.x, wheel[1] = w.y, wheel[2] = w.z, wheel[3] = R.wheel_r * R.size;
    // The camera's seat (vr_fp.c: the eyes, the heading, the horizon), MKW_VR_FP_COMFORT; the body is always on the
    // kart drawn (above). big: the body's (the kart drawn's bounce, lean and drift's turn, its roll on rails and walls;
    // a trick's spin or flip left out). good: half the turn and the bounce, eased over a quarter second (the place) and
    // 0.35 s (the turn), the roll on rails and walls over 0.4 s. small: the kart's pose alone, the horizon level
    // (vr_fp.c eases the eyes' height too): the camera barely moves but with the kart.
    M34 Ec = E, Erc = Er;
    if (C.comfort == 2) Ec = ident, Erc = ident, R.cam_ok = 0;
    else if (C.comfort == 1) {
        V3 d = sub(xpt(&E, e), e);
        d.y *= 0.5f, d.x *= 0.5f;
        static const float qi[4] = {0, 0, 0, 1};
        float qt[4], k1 = dt > 0 ? fminf(1, dt / 0.25f) : 1, k2 = dt > 0 ? fminf(1, dt / 0.35f) : 1,
                     k3 = dt > 0 ? fminf(1, dt / 0.4f) : 1;
        slerp(qi, R.dq_ok ? R.dq : qi, 0.5f, qt);
        if (!R.cam_ok) R.cam_d = d, memcpy(R.cam_q, qt, sizeof qt), R.cam_roll = R.roll, R.cam_ok = 1;
        R.cam_d = add(R.cam_d, mul(sub(d, R.cam_d), k1));
        slerp(R.cam_q, qt, k2, R.cam_q);
        R.cam_roll += (R.roll - R.cam_roll) * k3;
        M34 Rr = ident;
        float cs = cosf(-R.cam_roll), sn = sinf(-R.cam_roll);
        Rr.m[0] = cs, Rr.m[1] = -sn, Rr.m[4] = sn, Rr.m[5] = cs;
        M34 Rq = rot_of(R.cam_q);
        Ec = compose(&Rq, &Rr);
        set_pos(&Ec, sub(add(e, R.cam_d), xdir(&Ec, e)));
        Erc = Rr;
    } else R.cam_ok = 0;
    memcpy(E12, Ec.m, sizeof Ec.m);
    memcpy(Er12, Erc.m, sizeof Erc.m);
    return 1;
}

// Step 2, with the seat's frame (seat-to-world: columns right, up, back, the eyes; game units): the arms to the
// hands, the head hidden, the bones written for this frame's drawing.
void vr_body_finish(const double S[12], const float *rim) {
    if (!R.latched || !R.n) return;
    uint64_t now = plat_now_ns();
    float dt = R.t_ns ? (float)((now - R.t_ns) / 1e9) : 0;
    if (dt > 0.1f) dt = 0.1f;
    R.t_ns = now;
    M34 Sm, Sr;
    for (int k = 0; k < 12; k++) Sm.m[k] = (float)S[k];
    Sr = Sm, set_pos(&Sr, v3(0, 0, 0));
    M34 Srt;   // its rotation's transpose
    for (int r = 0; r < 3; r++)
        for (int c = 0; c < 3; c++) Srt.m[r * 4 + c] = Sr.m[c * 4 + r];
    set_pos(&Srt, v3(0, 0, 0));
    float upm = vr_cfg.units_per_meter * R.size;
    XrPosef hp[2];
    int ok[2] = {0, 0}, held[2] = {0, 0};
    float wh[5];
    int cockpit = vr_input_hands(hp, ok, held, wh);
    // the grip's reference: before the wheel is held, a fist round a wheel's rim (the controller's tube up and
    // a little forward: turned 70 degrees up about its x); then, while it holds the wheel near straight, the
    // controller's own turn, followed over a second and a half
    if (!G.init) {
        G.init = 1;
        float a = 70 * 0.01745329f;
        for (int h = 0; h < 2; h++) G.q[h][0] = sinf(a / 2), G.q[h][1] = G.q[h][2] = 0, G.q[h][3] = cosf(a / 2);
    }
    for (int h = 0; h < 2; h++)
        if (cockpit && ok[h] && held[h] && fabsf(wh[3]) < 0.2f && dt > 0) {
            const float qq[4] = {hp[h].orientation.x, hp[h].orientation.y, hp[h].orientation.z, hp[h].orientation.w};
            float o[4];
            slerp(G.q[h], qq, fminf(1, dt / 1.5f), o);
            float n = sqrtf(o[0] * o[0] + o[1] * o[1] + o[2] * o[2] + o[3] * o[3]);
            if (n > 1e-6f)
                for (int k = 0; k < 4; k++) G.q[h][k] = o[k] / n;
            G.t[h] += dt;
            if (G.t[h] > 1.5f && !G.told[h]) {
                G.told[h] = 1;
                M34 g = rot_of(G.q[h]);
                rt_log("vr: body: the %s hand's grip on the wheel: the controller's -z (%.2f %.2f %.2f), +x (%.2f %.2f %.2f) at the wheel straight",
                       h ? "right" : "left", -g.m[2], -g.m[6], -g.m[10], g.m[0], g.m[4], g.m[8]);
            }
        }
    M34 Ks = R.B[R.root];   // any latched bone carries the kart's frame and size: rebuild it from the root
    {
        M34 si;
        if (invert(&R.seat[R.root], &si)) Ks = compose(&R.B[R.root], &si);
    }
    // the head in the app space (its origin: the eyes at the last recentre): the hands are where the player's are
    // from it, so with the head's position off (MKW_VR_POSITION, the eyes stay at the origin) from the head
    XrView ev[2];
    int head_ok = vr_xr_locate_eyes(ev);
    V3 head = head_ok ? v3((ev[0].pose.position.x + ev[1].pose.position.x) / 2, (ev[0].pose.position.y + ev[1].pose.position.y) / 2,
                           (ev[0].pose.position.z + ev[1].pose.position.z) / 2)
                      : v3(0, 0, 0);
    V3 eye_w = pos(&Sm);
    // The wheel the hands hold, in the seat's frame from the eyes (metres: right, up, back): the rim drawn
    // (vr_wheel.c), else the driver's hands' wheel as it sat, tilted C.tilt. vr_input.c takes hold of it there (the
    // hands' wheel before: the wrists' midpoint, 9 cm nearer than the rim drawn and upright, 06/12/2026).
    V3 wc = v3(0, wh[0], wh[1]), wn = v3(0, -sinf(C.tilt), cosf(C.tilt)), e1, e2;
    float wrad = wh[2];
    int real = 0;
    {
        M34 Si0;
        if (!vr_cfg.follow_height) wc = sub(wc, head);
        if (invert(&Sm, &Si0)) {
            V3 c, n = wn;
            float r;
            if (rim) {
                c = mul(xpt(&Si0, v3(rim[0], rim[1], rim[2])), 1 / upm), n = xdir(&Si0, v3(rim[3], rim[4], rim[5]));
                r = rim[6] / upm, real = norm(&n);
                if (real && n.z < 0) n = mul(n, -1);
            }
            if (!real) c = mul(xpt(&Si0, v3(R.wheel_w[0], R.wheel_w[1], R.wheel_w[2])), 1 / upm), r = R.wheel_r * R.size / upm;
            if (wh[4] > 0) r = fmaxf(r, 0.22f);
            V3 ca = vr_cfg.follow_height ? c : add(c, head);
            const float cf[3] = {ca.x, ca.y, ca.z}, nf[3] = {n.x, n.y, n.z};
            if (vr_input_wheel_rim(cf, nf, r)) wc = c, wn = n, wrad = r;
            else real = 0;
        }
        e1 = sub(v3(1, 0, 0), mul(wn, wn.x));
        if (!norm(&e1)) e1 = v3(1, 0, 0);
        e2 = cross(wn, e1);
    }
    M34 relr, ri;   // the game's own hands moved with the hips onto the latched seat
    if (!invert(&R.nat[R.root], &ri)) return;
    relr = compose(&R.B[R.root], &ri);
    // the palm from the wrist (the original's WristForPalm): the driver's hand as it sat, from its wrist to the rim
    // drawn nearest it, in the wrist's frame; the controller's grip and the rim are where the palm is, the wrist
    // behind it (the wrists on the rim before: the fists through it)
    if (!R.ofs_ok && real && rim) {
        M34 Ksi;
        R.ofs_ok = -1;
        if (invert(&Ks, &Ksi)) {
            V3 c = xpt(&Ksi, v3(rim[0], rim[1], rim[2])), n = xdir(&Ksi, v3(rim[3], rim[4], rim[5]));
            float r = rim[6] / R.size;
            if (norm(&n)) {
                R.ofs_ok = 1;
                for (int h = 0; h < 2; h++) {
                    M34 u = unit_axes(R.seat[R.arm[h][2]]);
                    V3 w = pos(&u), d = sub(w, c);
                    d = sub(d, mul(n, dot(d, n)));
                    if (!norm(&d)) { R.ofs_ok = -1; break; }
                    V3 o = sub(add(c, mul(d, r)), w);
                    R.ofs[h] = v3(dot(o, col(&u, 0)), dot(o, col(&u, 1)), dot(o, col(&u, 2)));
                    if (len(o) > 0.20f * R.size0) R.ofs_ok = -1;
                }
                rt_log("vr: body: the palms from the wrists on the rim drawn: %.3f %.3f (%s)", len(R.ofs[0]), len(R.ofs[1]),
                       R.ofs_ok > 0 ? "the wrists behind the rim" : "too far: none");
            }
        }
        if (R.ofs_ok < 0) R.ofs[0] = R.ofs[1] = v3(0, 0, 0);
    }
    // the eyes' clearance (the original's): the eyes sit behind the head, so the upper body leans forward about the
    // lower spine until the shoulders are ahead of them by 0.55 of their width and 0.10 m, at most 0.4 (22 degrees)
    M34 Si;
    if (R.spine >= 0 && invert(&Sm, &Si)) {
        V3 l = xpt(&Si, pos(&R.B[R.arm[0][0]])), r = xpt(&Si, pos(&R.B[R.arm[1][0]])), pv = xpt(&Si, pos(&R.B[R.spine]));
        float clear = fabsf(l.x - r.x) * 0.55f + 0.10f * upm, ahead = -(l.z + r.z) * 0.5f;   // the seat's z is back
        float back = fmaxf(0, clear - ahead), lean = clampf(back / fmaxf(-pv.y, 0.35f * upm), 0, 0.4f);
        if (lean > 0) {
            M34 bend = align(pos(&R.B[R.spine]), xdir(&Sr, v3(0, 1, 0)), xdir(&Sr, v3(0, 1, -lean)));
            for (int i = 0; i < R.n; i++)
                if (R.upper[i]) R.B[i] = compose(&bend, &R.B[i]);
        }
        // still not clear (a bike's rider lies over the bars, the eyes above its back): the upper torso (all the lean
        // turns but the arms) shrinks to the lower spine, the arms and hands stay (the original's hands-only view, for
        // the torso alone). MKW_VR_BODY_TORSO: auto, show, hide.
        l = xpt(&Si, pos(&R.B[R.arm[0][0]])), r = xpt(&Si, pos(&R.B[R.arm[1][0]]));
        float now_ahead = -(l.z + r.z) * 0.5f;
        // or the eyes sit in the body (more than 0.10 m behind the head's own: the torso between them and the wheel)
        int hide = C.torso == 2 || (C.torso == 0 && (R.eye_back > 0.10f || now_ahead < clear * (R.torso_hidden ? 0.95f : 0.8f)));
        if (hide) {
            M34 sh = scale_about(pos(&R.B[R.spine]), 0.0001f);
            for (int i = 0; i < R.n; i++)
                if (R.upper[i] && !descends(i, R.arm[0][0]) && !descends(i, R.arm[1][0])) R.B[i] = compose(&sh, &R.B[i]);
        }
        if (hide != R.torso_hidden || !R.torso_told) {
            R.torso_hidden = hide, R.torso_told = 1;
            rt_log("vr: body: the eyes %.2f m behind the head's, the shoulders %.2f m ahead of them (%.2f wanted), %.2f wide: the upper body leans %.0f degrees forward%s",
                   R.eye_back, now_ahead, clear, fabsf(l.x - r.x), atanf(lean) * 57.2958f, hide ? ", the torso hidden" : "");
        }
    }
    // the headset's lean bends the chest about the lower spine (the original's HMD lean): the head's place from the
    // recentred origin, sideways and forward, 0.25 m at most, turns the upper body toward (0.8 x, 1, 0.8 z) in the
    // seat's frame; the hips and legs stay
    if (C.lean && R.spine >= 0) {
        float x = head.x, z = head.z;
        int got = head_ok;
        if (C.fake_lean[2] > 0) {
            if (!R.lean_t0) R.lean_t0 = now;
            float ph = sinf((float)((now - R.lean_t0) / 1e9) * 6.2831853f / C.fake_lean[2]);
            x = C.fake_lean[0] * ph, z = C.fake_lean[1] * ph, got = 1;
        }
        if (got && (x != 0 || z != 0)) {
            x = clampf(x, -0.25f, 0.25f), z = clampf(z, -0.25f, 0.25f);
            M34 bend = align(pos(&R.B[R.spine]), xdir(&Sr, v3(0, 1, 0)), xdir(&Sr, v3(x * 0.8f, 1, z * 0.8f)));
            for (int i = 0; i < R.n; i++)
                if (R.upper[i]) R.B[i] = compose(&bend, &R.B[i]);
        }
    }
    // the hands taking hold of the wheel: where on its rim (the angle as vr_input.c measures it, from the wheel's)
    for (int h = 0; h < 2; h++) {
        int on = cockpit && ok[h] && held[h];
        if (on && !G.was[h]) {   // where on the rim, in its plane (as vr_input.c measures)
            V3 q = v3(hp[h].position.x, hp[h].position.y, hp[h].position.z);
            if (!vr_cfg.follow_height) q = sub(q, head);
            V3 d = sub(q, wc);
            G.phi[h] = -atan2f(dot(d, e2), dot(d, e1)) - wh[3];
        }
        G.was[h] = on;
        G.s[h] += ((float)on - G.s[h]) * (dt > 0 ? fminf(1, dt / 0.08f) : 1);
    }
    if (C.on) {
        for (int h = 0; h < 2; h++) {
            int sh = R.arm[h][0], el = R.arm[h][1], wr = R.arm[h][2];
            M34 nat_w = compose(&relr, &R.nat[wr]);   // the game's hand, on its wheel
            float want = cockpit && ok[h] ? 0.0f : 1.0f;   // a hand not tracked: the game's
            float k = dt > 0 ? fminf(1, dt / 0.12f) : 1;
            R.hold[h] += (want - R.hold[h]) * k;
            V3 target = pos(&nat_w);
            M34 rot = unit_axes(nat_w);
            if (R.hold[h] < 0.999f && cockpit && ok[h]) {
                // the controller, one to one from the eyes (the original's seat_from_grip): its place and its turn;
                // the wheel it holds is the game's (vr_input_wheel_geom), so on it the hand is on the game's rim
                V3 q = v3(hp[h].position.x, hp[h].position.y, hp[h].position.z);
                if (!vr_cfg.follow_height) q = sub(q, head);
                V3 t = add(eye_w, mul(xdir(&Sr, q), upm));
                const float qq[4] = {hp[h].orientation.x, hp[h].orientation.y, hp[h].orientation.z, hp[h].orientation.w};
                M34 rq = rot_of(qq), gi = rot_of(G.q[h]), wl;
                for (int r = 0; r < 3; r++)   // the reference's inverse: its transpose
                    for (int c = r + 1; c < 3; c++) {
                        float t0 = gi.m[r * 4 + c];
                        gi.m[r * 4 + c] = gi.m[c * 4 + r], gi.m[c * 4 + r] = t0;
                    }
                rq = compose(&rq, &gi);   // the controller's turn from its grip on the wheel straight
                M34 w = compose(&Sr, &rq);
                w = compose(&w, &Srt);   // that turn, in the world
                // gripping the wheel straight, the hand as it sat on the wheel, turned with the kart
                M34 seatw = compose(&Ks, &R.seat[wr]);
                seatw = unit_axes(seatw), set_pos(&seatw, v3(0, 0, 0));
                wl = compose(&w, &seatw);
                // holding the wheel: the hand pulled onto the rim drawn where it took hold, round it with the wheel's
                // angle (the player's hands', never the kart's: the drawn wheel does not turn), its turn the hand's as
                // it sat turned as much about the wheel's axis; MKW_VR_WHEEL_SNAP of the way (0.8; 0: one to one)
                float sk = G.s[h] * C.snap;
                if (sk > 0.001f) {
                    float A = G.phi[h] + wh[3];
                    V3 n = wn, rp = add(wc, add(mul(e1, wrad * cosf(A)), mul(e2, -wrad * sinf(A))));
                    V3 tr = add(eye_w, mul(xdir(&Sr, rp), upm));
                    float dl = A - (h ? 0.0f : 3.14159265f), hs = sinf(-dl / 2);
                    const float qa[4] = {n.x * hs, n.y * hs, n.z * hs, cosf(-dl / 2)};
                    M34 ra = rot_of(qa), rw = compose(&Sr, &ra);
                    rw = compose(&rw, &Srt);
                    M34 sw = compose(&rw, &seatw);
                    int m2 = det3(&seatw) < 0;
                    M34 x1 = m2 ? flip0(wl) : wl, x2 = m2 ? flip0(sw) : sw;
                    float q1[4], q2[4], q3[4];
                    quat_of(&x1, q1), quat_of(&x2, q2), slerp(q1, q2, sk, q3);
                    wl = rot_of(q3);
                    if (m2) wl = flip0(wl);
                    t = add(mul(t, 1 - sk), mul(tr, sk));
                }
                // the palm there, the wrist behind it (the hand at its drawn size)
                if (R.ofs_ok > 0) t = sub(t, mul(xdir(&wl, R.ofs[h]), R.size * C.hand));
                // a mirrored hand (the rig's one side): its first axis turned around for the quaternions, and back
                int mir = det3(&rot) < 0;
                M34 wa = mir ? flip0(wl) : wl, wc = mir ? flip0(rot) : rot;
                float a[4], c[4], o[4];
                quat_of(&wa, a), quat_of(&wc, c), slerp(a, c, R.hold[h], o);
                rot = rot_of(o);
                if (mir) rot = flip0(rot);
                target = add(mul(t, 1 - R.hold[h]), mul(target, R.hold[h]));
            }
            set_pos(&rot, v3(0, 0, 0));
            const M34 *S0 = &R.B[sh], *E0 = &R.B[el], *W0 = &R.B[wr];
            V3 sp = pos(S0), ep = pos(E0), wp = pos(W0);
            V3 upper = sub(ep, sp), lower = sub(wp, ep);
            float natural = len(upper) + len(lower);
            if (natural < 0.001f) continue;
            float fit = fit_reach(natural, len(sub(target, sp)), upm);
            V3 fe = add(sp, mul(upper, fit)), fw = add(fe, mul(lower, fit));
            // the elbow out and down, and as the driver's own bends (its side of the shoulder-wrist line)
            V3 pole = xdir(&Sr, v3(h == 0 ? -0.7f : 0.7f, -1.0f, 0.25f)), sw = sub(wp, sp);
            {
                V3 own = sub(upper, mul(sw, dot(upper, sw) / fmaxf(dot(sw, sw), 1e-12f)));
                if (len(own) > 0.15f * len(upper) && norm(&own) && norm(&pole)) pole = add(mul(own, 1.0f), mul(pole, 0.5f));
            }
            Arm s = solve(sp, fe, fw, target, pole);
            if (!s.ok) continue;
            // each segment turned with the arm's bend plane (its normal: upper x lower), not by the shortest arc
            V3 nu = sub(s.elbow, sp), nl = sub(s.wrist, s.elbow), b0 = cross(upper, lower), b1 = cross(nu, nl);
            if (len(b0) < 0.05f * len(upper) * len(lower)) b0 = cross(pole, sw);
            if (len(b1) < 0.02f * len(nu) * len(nl)) b1 = cross(pole, sub(s.wrist, sp));
            M34 fu = frame_rot(upper, b0, nu, b1), fl = frame_rot(lower, b0, nl, b1);
            M34 up = map_segment_by(sp, sp, upper, nu, &fu, 0.65f);
            M34 lo = map_segment_by(ep, s.elbow, lower, nl, &fl, 0.65f);
            // the hand's turn about the forearm, half of it the forearm's own (the radius rolls over the ulna): the
            // wrist does not wring round as a rag
            {
                V3 d1 = nl;
                M34 w0 = unit_axes(*W0), wcar, wct, dl;
                set_pos(&w0, v3(0, 0, 0));
                wcar = compose(&fl, &w0), wct = rot_t(&wcar), dl = compose(&rot, &wct);
                float q[4];
                if (norm(&d1)) {
                    quat_of(&dl, q);
                    float tw = 2 * atan2f(q[0] * d1.x + q[1] * d1.y + q[2] * d1.z, q[3]);
                    tw = remainderf(tw, 6.2831853f);
                    M34 T = turn_about(s.elbow, d1, tw * 0.5f);
                    lo = compose(&T, &lo);
                }
            }
            M34 hand = rot;   // the hand's turn, its bone's own scale, at the solved wrist
            for (int c = 0; c < 3; c++) {
                float l = len(col(W0, c));
                for (int r = 0; r < 3; r++) hand.m[r * 4 + c] *= l;
            }
            set_pos(&hand, s.wrist);
            M34 wi;
            if (!invert(W0, &wi)) continue;
            M34 ht = compose(&hand, &wi);
            for (int i = 0; i < R.n; i++) {
                if (descends(i, wr)) R.B[i] = compose(&ht, &R.B[i]);
                else if (descends(i, el)) R.B[i] = compose(&lo, &R.B[i]);
                else if (descends(i, sh)) R.B[i] = compose(&up, &R.B[i]);
            }
            // smaller cartoon hands, about the wrist
            M34 sm = scale_about(s.wrist, C.hand);
            for (int i = 0; i < R.n; i++)
                if (descends(i, wr)) R.B[i] = compose(&sm, &R.B[i]);
        }
    }
    // MKW_VR_BODY_VIEW: arms, all but the arms and hands (the torso, the legs, the head) to a point between the
    // shoulders, where it pinches out of the eyes' view (below them); hands, each arm to its wrist too (the skin
    // between two such points lies on a line: nothing drawn)
    if (C.view && C.on) {
        V3 mid = mul(add(pos(&R.B[R.arm[0][0]]), pos(&R.B[R.arm[1][0]])), 0.5f);
        M34 sm = scale_about(mid, 0.0001f);
        for (int i = 0; i < R.n; i++)
            if (!descends(i, R.arm[0][0]) && !descends(i, R.arm[1][0])) R.B[i] = compose(&sm, &R.B[i]);
        if (C.view == 2)
            for (int h = 0; h < 2; h++) {
                M34 sw = scale_about(pos(&R.B[R.arm[h][2]]), 0.0001f);
                for (int i = 0; i < R.n; i++)
                    if (descends(i, R.arm[h][0]) && !descends(i, R.arm[h][2])) R.B[i] = compose(&sw, &R.B[i]);
            }
    }
    // the head and all under it to a point at the head (a tiny scale, not zero: the normals stay defined), the
    // neck to its own joint
    M34 hide = scale_about(pos(&R.B[R.head]), 0.0001f);
    for (int i = 0; i < R.n; i++)
        if (descends(i, R.head)) R.B[i] = compose(&hide, &R.B[i]);
    if (R.neck >= 0) {
        M34 nh = scale_about(pos(&R.B[R.neck]), 0.0001f);
        for (int i = 0; i < R.n; i++)
            if (descends(i, R.neck)) R.B[i] = compose(&nh, &R.B[i]);
    }
    float *b = (float *)(uintptr_t)R.arr;
    for (int i = 0; i < R.n; i++)
        if (m_ok(&R.B[i])) bone_put(b + i * 16, &R.B[i]);
    static int told;
    if (!told++) rt_log("vr: body: posed (arms %s, hands %.2f)", C.on ? "on the hands" : "off", C.hand);
}

uint64_t vr_body_find_fskl(uint64_t arr) { return find_fskl(arr); }
void vr_body_wheel_tilt(float tilt) {
    const char *tt = cfg_get("MKW_VR_WHEEL_TILT");
    if (!(tt && *tt) && fabsf(tilt) < 1.4f) C.tilt = tilt;
}
int vr_body_wheel_world(float out[3]) {
    if (!R.latched || !R.n || !R.wheel_ok) return 0;
    memcpy(out, R.wheel_w, sizeof R.wheel_w);
    return 1;
}

// The skeleton lost from around the kart: when found again, the same one (its resource) keeps its seat.
void vr_body_reset(void) { R.recheck = 1; }
