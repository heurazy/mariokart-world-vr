// SPDX-License-Identifier: GPL-3.0-or-later
// First person (the Wii port's mkw_vr_first_person.cpp): the race camera moved onto the driver's seat. The race
// camera's view is replaced, where the game builds it (vr_cam.c vr_cam_cpu_view, before the head's pose is put on it),
// by one from the player's kart: the kart's position raised to the driver's eyes, its heading, and by default a level
// horizon (the kart's pitch and roll left out, as the Wii port's level_horizon: the player's own head looks up and
// down). The right stick's click switches between it and the game's camera (vr_input.c). Settings: MKW_VR_CAMERA
// (first|game), MKW_VR_FP_HEAD (up:forward, metres in the kart's frame), MKW_VR_FP_TILT (1: the kart's tilt too).
#include "vr_int.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "cfg.h"
#include "host.h"
#include "nvn_api.h"
#include "platform/platform.h"
#include "version.h"

static void hide_head(void);
static struct {
    int init, tilt;
    float up, fwd;              // the eyes from the kart's origin: metres up and forward in its frame
    volatile int32_t mode;      // 1 first person, 0 the game's camera
    float pose[12];             // the kart's last pose: axes x (left), y (up), z (forward), position
    volatile uint64_t seen_ns;  // when the kart's pose was last read at the race camera
    float sup[3];               // the smoothed up axis (tilt mode)
    int fixed;                  // MKW_VR_FP_HEAD given: the eyes there, not on the driver's head
    float eye_up, eye_fwd;      // the eyes from the driver's head bone (MKW_VR_FP_EYE)
    float eye[3];               // the eyes in the kart's frame (left, up, forward): the latched head's (vr_body.c)
    int eye_ok;
    float E[12];                // the seat on the kart drawn (its bounce, lean, drift, rails, walls), the kart's frame (vr_body.c)
    float Er[12];               // of that, the roll the horizon follows (rails, walls)
    unsigned cfg_ver;           // the settings read (the VR tab changes them live)
    int cam_set;                // MKW_VR_CAMERA as last read: 1 first, 0 game
    int comfort;                // MKW_VR_FP_COMFORT: 0 big, 1 good, 2 small
    double py;                  // good, small: the eyes' height, eased
    uint64_t py_ns;
} F;

// The VR tab's settings, again when one changed: the camera (only when its setting changed, so the stick's switch
// stays), the comfort
static void fp_settings(void) {
    if (F.cfg_ver == cfg_version()) return;
    F.cfg_ver = cfg_version();
    const char *m = cfg_get("MKW_VR_CAMERA"), *c = cfg_get("MKW_VR_FP_COMFORT");
    int first = !(m && !strcmp(m, "game"));
    if (first != F.cam_set) {
        F.cam_set = first, F.mode = first;
        rt_log("vr: camera: %s (MKW_VR_CAMERA)", first ? "first person" : "the game's");
    }
    F.comfort = c && !strcmp(c, "good") ? 1 : c && !strcmp(c, "small") ? 2 : 0;
}

static void fp_init(void) {
    if (F.init) return;
    F.init = 1;
    const char *m = cfg_get("MKW_VR_CAMERA");
    F.mode = F.cam_set = !(m && !strcmp(m, "game"));
    F.cfg_ver = cfg_version();
    const char *cf = cfg_get("MKW_VR_FP_COMFORT");
    F.comfort = cf && !strcmp(cf, "good") ? 1 : cf && !strcmp(cf, "small") ? 2 : 0;
    F.up = 0.68f, F.fwd = 0.12f;   // Mario's eyes (shots, 05/12/2026)
    const char *h = cfg_get("MKW_VR_FP_HEAD");
    if (h && *h) F.fixed = sscanf(h, "%f:%f", &F.up, &F.fwd) == 2;
    F.eye_up = 0.08f, F.eye_fwd = 0.12f;
    const char *ey = cfg_get("MKW_VR_FP_EYE");
    if (ey && *ey) sscanf(ey, "%f:%f", &F.eye_up, &F.eye_fwd);
    F.tilt = rt_knob("VR_FP_TILT", "0");
    F.sup[1] = 1;
    F.E[0] = F.E[5] = F.E[10] = 1;
    F.Er[0] = F.Er[5] = F.Er[10] = 1;
    rt_log("vr: first person %s (MKW_VR_CAMERA), eyes %.2f m up and %.2f m forward of the kart's origin%s",
           F.mode ? "on" : "off", F.up, F.fwd, F.tilt ? ", the kart's tilt followed" : ", level horizon");
}

// A pose: finite, three axes of one length (a scaled kart, mega or mini, too), made unit in o.
static int kart_pose(const float *m, float o[12]) {
    for (int k = 0; k < 12; k++)
        if (!(fabsf(m[k]) < 1e7f)) return 0;
    float l0 = 0;
    for (int a = 0; a < 3; a++) {
        const float *v = m + a * 3;
        float l = sqrtf(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        if (!(l > 0.05f && l < 20)) return 0;
        if (a && fabsf(l - l0) > 0.05f * l0) return 0;
        l0 = a ? l0 : l;
        for (int c = 0; c < 3; c++) o[a * 3 + c] = v[c] / l;
    }
    memcpy(o + 9, m + 9, 3 * sizeof(float));
    return 1;
}

// At the race camera (patches.c host_camera_fov, the game thread): the player's kart's pose, from the camera set x21.
void vr_fp_kart(uint64_t x21) {
    fp_init();
    fp_settings();
    const RtVersion *v = rt_version();
    if (!v->kart_ptr || !x21 || !mem_guest_readable(x21 + v->kart_ptr, 8)) return;
    uint64_t k = *(const uint64_t *)(uintptr_t)(x21 + v->kart_ptr);
    if (!k || (k & 3) || !mem_guest_readable(k + v->kart_pose, 48)) return;
    float m[12];
    if (!kart_pose((const float *)(uintptr_t)(k + v->kart_pose), m)) return;
    memcpy(F.pose, m, sizeof F.pose);
    F.seen_ns = plat_now_ns();
    // tilt mode: the kart's up, smoothed (bumps), once a frame
    for (int c = 0; c < 3; c++) F.sup[c] += (F.pose[3 + c] - F.sup[c]) * 0.25f;
    hide_head();
}

// The kart's pose was read within a quarter second and the eyes show the game: a race (its camera) is on.
int vr_fp_in_race(void) {
    uint64_t t = F.seen_ns;   // and not the menus' kart (on the virtual screen)
    return t && plat_now_ns() - t < 250000000ull && !vr_present_screen_shown();
}
int vr_fp_active(void) { return F.mode && vr_fp_in_race(); }
void vr_fp_toggle(void) {
    fp_init();
    F.mode = !F.mode;
    rt_log("vr: camera: %s", F.mode ? "first person" : "the game's");
}

// The seat's frame, seat-to-world rows (columns right, up, back, then the eyes' place): the eyes on the driver's
// latched head (vr_body.c: each character's own, its size at once; MKW_VR_FP_HEAD in its place), the kart's heading,
// a level horizon (or the kart's smoothed tilt). 0 when there is none (the kart straight up or down).
static int seat(double S[12]) {
    const float *X = F.pose, *Y = F.pose + 3, *Z = F.pose + 6, *P = F.pose + 9;
    double up[3], fw[3], rt[3], bk[3], p[3];
    float e[3] = {0, F.up, F.fwd};
    if (!F.fixed && F.eye_ok) e[0] = F.eye[0], e[1] = F.eye[1], e[2] = F.eye[2];
    const float *E = F.E, *Er = F.Er;
    if (F.eye_ok) {   // on the kart drawn: its bounce, its lean and turn against the kart's pose
        float r[3];
        for (int k = 0; k < 3; k++) r[k] = E[k * 4] * e[0] + E[k * 4 + 1] * e[1] + E[k * 4 + 2] * e[2] + E[k * 4 + 3];
        memcpy(e, r, sizeof r);
    }
    for (int c = 0; c < 3; c++) p[c] = P[c] + X[c] * e[0] + Y[c] * e[1] + Z[c] * e[2];
    // MKW_VR_FP_COMFORT good, small: the eyes' height eased (a hop, a bump, a landing) over 0.12 or 0.3 s, at most
    // 0.6 m off
    if (F.comfort && F.eye_ok) {
        uint64_t now = plat_now_ns();
        double dt = F.py_ns && now - F.py_ns < 200000000ull ? (double)(now - F.py_ns) / 1e9 : -1;
        F.py_ns = now;
        if (dt < 0 || fabs(p[1] - F.py) > 0.6) F.py = p[1];
        else F.py += (p[1] - F.py) * fmin(1, dt / (F.comfort == 2 ? 0.3 : 0.12));
        p[1] = F.py;
    } else F.py_ns = 0;
    if (F.tilt) {
        double l = sqrt(F.sup[0] * F.sup[0] + F.sup[1] * F.sup[1] + F.sup[2] * F.sup[2]);
        if (l < 1e-3) return 0;
        for (int c = 0; c < 3; c++) up[c] = F.sup[c] / l;
    } else
        up[0] = 0, up[1] = 1, up[2] = 0;
    double zf[3] = {Z[0], Z[1], Z[2]};
    if (F.eye_ok) {   // the horizon rolled as the kart drawn on rails and walls: up in the kart's frame, turned by Er, back
        double v[3], w[3];
        for (int a = 0; a < 3; a++) v[a] = F.pose[a * 3] * up[0] + F.pose[a * 3 + 1] * up[1] + F.pose[a * 3 + 2] * up[2];
        for (int k = 0; k < 3; k++) w[k] = Er[k * 4] * v[0] + Er[k * 4 + 1] * v[1] + Er[k * 4 + 2] * v[2];
        for (int c = 0; c < 3; c++) up[c] = X[c] * w[0] + Y[c] * w[1] + Z[c] * w[2];
        // ahead: the kart drawn's (a drift turns it against the kart's pose), level
        for (int c = 0; c < 3; c++) zf[c] = X[c] * E[2] + Y[c] * E[6] + Z[c] * E[10];
    }
    double d = zf[0] * up[0] + zf[1] * up[1] + zf[2] * up[2];
    for (int c = 0; c < 3; c++) fw[c] = zf[c] - d * up[c];
    double l = sqrt(fw[0] * fw[0] + fw[1] * fw[1] + fw[2] * fw[2]);
    if (l < 1e-3) return 0;
    for (int c = 0; c < 3; c++) fw[c] /= l, bk[c] = -fw[c];
    // right = up x back (x = y cross z)
    rt[0] = up[1] * bk[2] - up[2] * bk[1], rt[1] = up[2] * bk[0] - up[0] * bk[2], rt[2] = up[0] * bk[1] - up[1] * bk[0];
    for (int r = 0; r < 3; r++) S[r * 4] = rt[r], S[r * 4 + 1] = up[r], S[r * 4 + 2] = bk[r], S[r * 4 + 3] = p[r];
    return 1;
}

// In vr_cam_cpu_view (under its lock): the seat's view in place of the game's, 4x4 rows (right, up, back with the
// translation in w, as the game's). 0 when first person is off or no kart pose came with this camera.
int vr_fp_view(double V[16]) {
    fp_init();
    if (!F.mode || !F.seen_ns || plat_now_ns() - F.seen_ns > 100000000ull) return 0;
    const float *P = F.pose + 9;
    if (fabsf(P[0]) + fabsf(P[1]) + fabsf(P[2]) < 1) return 0;   // the menus' kart, at the world's origin
    double S[12];
    if (!seat(S)) return 0;
    for (int r = 0; r < 3; r++) {   // the inverse: the axes as rows, the place through them
        for (int c = 0; c < 3; c++) V[r * 4 + c] = S[c * 4 + r];
        V[r * 4 + 3] = -(S[r] * S[3] + S[4 + r] * S[7] + S[8 + r] * S[11]);
    }
    V[12] = V[13] = V[14] = 0, V[15] = 1;
    return 1;
}

// MKW_VR_KARTSCAN=<call>: a diagnostic. At that race camera call and 30 later, every pose-like matrix near the camera
// in the memory the camera hook's registers point at (and one pointer further) goes to kartscan_<n>.txt.
static int ortho_rows(const float *f, int s0, int s1, int s2, int stride) {   // three axes, each 3 floats, unit, orthogonal
    const float *a = f + s0, *b = f + s1, *c = f + s2;
    for (int k = 0; k < 3; k++)
        if (!(fabsf(a[k * stride]) <= 1.01f && fabsf(b[k * stride]) <= 1.01f && fabsf(c[k * stride]) <= 1.01f)) return 0;
#define D3(x, y) (x[0] * y[0] + x[stride] * y[stride] + x[2 * stride] * y[2 * stride])
    if (fabsf(D3(a, a) - 1) > 0.02f || fabsf(D3(b, b) - 1) > 0.02f || fabsf(D3(c, c) - 1) > 0.02f) return 0;
    if (fabsf(D3(a, b)) > 0.02f || fabsf(D3(a, c)) > 0.02f || fabsf(D3(b, c)) > 0.02f) return 0;
#undef D3
    // not the identity (many of those)
    return !(fabsf(a[0] - 1) < 1e-4f && fabsf(b[stride] - 1) < 1e-4f);
}

static void scan_region(FILE *o, const char *name, uint64_t base, uint64_t size, const float cp[3]) {
    if (!base || !mem_guest_readable(base, size)) return;
    const float *f = (const float *)(uintptr_t)base;
    for (uint64_t i = 0; i + 16 <= size / 4; i++) {
        const float *m = f + i;
        int kinds[3][4] = {
            {0, 4, 8, 3},    // 3x4 rows: rotation rows 0,4,8 (stride 1), translation 3,7,11
            {0, 3, 6, 9},    // 4 rows of 3: axes 0,3,6, translation 9
            {0, 4, 8, 12},   // 4x4 column-major: axes 0,4,8, translation 12
        };
        for (int k = 0; k < 3; k++) {
            float t[3];
            if (k == 0) {
                // rows of a 3x4: columns are the axes in the transpose; rows orthonormal either way
                if (!ortho_rows(m, 0, 4, 8, 1)) continue;
                t[0] = m[3], t[1] = m[7], t[2] = m[11];
            } else {
                if (!ortho_rows(m, kinds[k][0], kinds[k][1], kinds[k][2], 1)) continue;
                t[0] = m[kinds[k][3]], t[1] = m[kinds[k][3] + 1], t[2] = m[kinds[k][3] + 2];
            }
            float dx = t[0] - cp[0], dy = t[1] - cp[1], dz = t[2] - cp[2], d = sqrtf(dx * dx + dy * dy + dz * dz);
            if (!(d > 0.3f && d < 30)) continue;
            fprintf(o, "%s +0x%llx kind %d dist %.2f t %.3f %.3f %.3f |", name, (unsigned long long)(i * 4), k, d, t[0], t[1], t[2]);
            for (int j = 0; j < 16; j++) fprintf(o, " %.4f", m[j]);
            fprintf(o, "\n");
        }
    }
}

void vr_fp_scan(const uint64_t *x, const float *view) {
    static int at = -2;
    static int done;
    if (at == -2) {
        const char *e = cfg_get("MKW_VR_KARTSCAN");
        at = e && *e ? atoi(e) : -1;
    }
    if (at < 0) return;
    uint64_t calls = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED);   // the game's frame
    if (done >= 2 || calls < (uint64_t)at + (done ? 30 : 0)) return;
    done++;
    // the camera's position: -R^T t, the view's rows right, up, back with the translation in w
    float cp[3];
    for (int c = 0; c < 3; c++) cp[c] = -(view[c] * view[3] + view[4 + c] * view[7] + view[8 + c] * view[11]);
    char fn[64];
    snprintf(fn, sizeof fn, "kartscan_%llu.txt", (unsigned long long)calls);
    FILE *o = fopen(fn, "w");
    if (!o) return;
    fprintf(o, "camera %.3f %.3f %.3f view", cp[0], cp[1], cp[2]);
    for (int j = 0; j < 12; j++) fprintf(o, " %.4f", view[j]);
    fprintf(o, "\n");
    for (int r = 0; r < 31; r++) {
        char nm[64];
        snprintf(nm, sizeof nm, "x%d", r);
        uint64_t p = x[r];
        if (!p || !mem_guest_readable(p, 0x40)) continue;
        uint64_t sz = 0x2000;
        while (sz > 0x40 && !mem_guest_readable(p, sz)) sz /= 2;
        scan_region(o, nm, p, sz, cp);
        for (uint64_t off = 0; off < sz; off += 8) {
            uint64_t q = *(const uint64_t *)(uintptr_t)(p + off);
            if (!q || (q & 3) || !mem_guest_readable(q, 0x40)) continue;
            uint64_t qs = 0x1000;
            while (qs > 0x40 && !mem_guest_readable(q, qs)) qs /= 2;
            snprintf(nm, sizeof nm, "x%d+0x%llx->", r, (unsigned long long)off);
            scan_region(o, nm, q, qs, cp);
        }
    }
    fclose(o);
    rt_log("vr: kart scan %s written (camera at %.2f %.2f %.2f)", fn, cp[0], cp[1], cp[2]);
}

// The driver's skeleton (MKW_VR_HIDE_HEAD, on by default), for its body (vr_body.c: the seat, the arms, the head
// hidden) and the eyes on its head. It is an array of 4x4 column-major bone matrices in the world (axes, then the
// position at 12-14, the w column 0 0 0), which the game makes again each frame before the race camera and draws from
// after it. A thread searches the heap for it (0.2-8 s), once per race and again when it leaves the kart: an array whose
// root (bone 0) sits in the kart's seat on its middle line (another racer is never inside the kart; 06/12/2026 a Mario
// beside the start line was taken for a Koopa player's by the plumbers-only shape test before), named by an FSKL
// (vr_body.c) with both arms and a head, the head above the root. Lost for 3 s, its eyes are dropped too.
static struct {
    int on, n, head;             // the skeleton found: its bones, its head's index
    uint64_t lost_ns;            // when it was lost (its eyes kept 3 s, for the same one found again)
    volatile uint64_t arr;       // the bones found (0 none)
    volatile uint64_t kart;      // the kart's own skeleton (its wheel, vr_wheel.c), found with the driver's
    volatile int32_t busy;       // a search is running
    uint64_t last_try_ns;
    float pose[12];              // the kart's pose the search looks around
    uint64_t found_n, lost_n;
} H;

static int bone_ok(const float *m) {
    if (!(fabsf(m[3]) < 1e-5f && fabsf(m[7]) < 1e-5f && fabsf(m[11]) < 1e-5f)) return 0;
    for (int k = 0; k < 15; k++)
        if (!(fabsf(m[k]) < 1e6f)) return 0;
    return 1;
}
// a bone's place in the kart's frame: x left, y up, z forward
static void kart_local(const float *pose, const float *t, float o[3]) {
    float d[3] = {t[0] - pose[9], t[1] - pose[10], t[2] - pose[11]};
    for (int a = 0; a < 3; a++) o[a] = d[0] * pose[a * 3] + d[1] * pose[a * 3 + 1] + d[2] * pose[a * 3 + 2];
}
// The array at a: its root near the kart's seat, bone 32 the head on the middle line, 33 above it.
static uint64_t why[6];   // the search's rejections: unreadable, not bones, root, head, top
static int skeleton_at(uint64_t a, const float *pose, int full) {
    const float *b = (const float *)(uintptr_t)a;
    if (!full) {   // once found: the root near the kart, the head above it (the driver leans in turns, tricks)
        if (!mem_guest_readable(a, (uint64_t)H.n * 0x40)) return 0;
        float r[3], h[3];
        kart_local(pose, b + 12, r);
        kart_local(pose, b + H.head * 16 + 12, h);
        float d = sqrtf(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]), u = h[1] - r[1];
        float e = sqrtf((h[0] - r[0]) * (h[0] - r[0]) + u * u + (h[2] - r[2]) * (h[2] - r[2]));
        return d < 2.0f && e > 0.2f && e < 3.0f;
    }
    // the search: the root (bone 0) in the kart's seat, on its middle line (another racer is never inside the
    // kart), bones, then named (arms and a head), the head above the root on the middle line
    if (!mem_guest_readable(a, 16 * 0x40)) return why[0]++, 0;
    for (int i = 0; i < 16; i++)
        if (!bone_ok(b + i * 16)) return why[1]++, 0;
    float r[3], h[3];
    kart_local(pose, b + 12, r);
    if (!(fabsf(r[0]) < 0.15f && r[1] > -0.3f && r[1] < 1.5f && fabsf(r[2]) < 0.8f)) return why[2]++, 0;
    int n = 0, hi = -1;
    if (!vr_body_probe(a, &n, &hi) || !mem_guest_readable(a, (uint64_t)n * 0x40)) return why[3]++, 0;
    for (int i = 0; i < n; i++)
        if (!bone_ok(b + i * 16)) return why[1]++, 0;
    kart_local(pose, b + hi * 16 + 12, h);
    if (!(fabsf(h[0]) < 0.2f && h[1] - r[1] > 0.2f && h[1] - r[1] < 2.5f && fabsf(h[2] - r[2]) < 0.8f)) return why[4]++, 0;
    H.n = n, H.head = hi;
    return 1;
}

// the kart's skeleton still there: its root near the kart
static int kart_ok(uint64_t k) {
    if (!mem_guest_readable(k, 0x40)) return 0;
    const float *b = (const float *)(uintptr_t)k;
    float r[3];
    if (!bone_ok(b)) return 0;
    kart_local(F.pose, b + 12, r);
    return r[0] * r[0] + r[1] * r[1] + r[2] * r[2] < 4;
}

static void hide_search(void *arg) {
    (void)arg;
    uint64_t t0 = plat_now_ns(), found = 0, cands = 0, chunks = 0, kart = 0, found_ns = 0;
    const float *P = H.pose + 9;
    const RtGuestLayout *L = mem_layout();
    const char *dg = cfg_get("MKW_VR_SKELDIAG");
    int diag_all = dg && *dg == '1';
    for (uint64_t a = L->heap.base; a < L->heap.base + L->heap.size &&
         (!found || diag_all || (!kart && plat_now_ns() - found_ns < 1500000000ull)); a += 0x10000) {
        if (!mem_guest_heap_readable(a, 0x10000)) continue;
        chunks++;
        // the kart as it is now (it moves ~0.5 m a frame, the search takes a fraction of a second): the bones in
        // memory are the latest frame's
        if (F.seen_ns) memcpy(H.pose, F.pose, sizeof H.pose);
        const float *f = (const float *)(uintptr_t)a;
        // the root's position, 16-byte aligned arrays: the bone's floats 12-14 at a 16-byte boundary
        for (int i = 12; i + 4 <= 0x4000; i += 4) {
            if (!(fabsf(f[i] - P[0]) < 1.0f && fabsf(f[i + 2] - P[2]) < 1.0f && fabsf(f[i + 1] - P[1]) < 1.5f)) continue;
            uint64_t s = a + (uint64_t)(i - 12) * 4;
            cands++;
            // MKW_VR_SKELDIAG=1 (a diagnostic): every named skeleton around the kart, its bones and its model's shapes
            // (06/12/2026: the kart's body and the driver only; the steering wheel is in the body's mesh, no bone)
            if (diag_all && bone_ok(f + i - 12)) vr_body_log_skel(s);
            // the kart's skeleton: its root at the kart's origin, bones, named (a Model bone, tires: vr_wheel.c)
            if (!kart && bone_ok(f + i - 12)) {
                float r[3];
                kart_local(H.pose, f + i, r);
                if (fabsf(r[0]) < 0.15f && fabsf(r[1]) < 0.8f && fabsf(r[2]) < 0.8f && mem_guest_readable(s, 16 * 0x40)) {
                    int okb = 1;
                    for (int k = 0; k < 16 && okb; k++) okb = bone_ok(f + i - 12 + k * 16);
                    if (okb && vr_wheel_probe(s)) kart = s;
                }
            }
            if (!found && skeleton_at(s, H.pose, 1)) found = s, found_ns = plat_now_ns();
            if (found && kart && !diag_all) break;
        }
    }
    H.arr = found;
    H.kart = kart;
    rt_log("vr: first person: the kart's skeleton %s", kart ? "found (its wheel turns with the hands)" : "not found");
    rt_log("vr: first person: skeleton search (%llu chunks) at %.2f %.2f %.2f: rejected %llu unreadable, %llu not bones, %llu not in the seat, %llu not named, %llu head",
           (unsigned long long)chunks, P[0], P[1], P[2], (unsigned long long)why[0], (unsigned long long)why[1], (unsigned long long)why[2],
           (unsigned long long)why[3], (unsigned long long)why[4]);
    memset(why, 0, sizeof why);
    rt_log("vr: first person: the driver's skeleton %s (%llu places looked at, %.2f s)",
           found ? "found, its head hidden" : "not found, its head stays", (unsigned long long)cands,
           (plat_now_ns() - t0) / 1e9);
    __atomic_store_n(&H.busy, 0, __ATOMIC_RELEASE);
}

static void hide_head(void) {
    if (!H.on) {
        H.on = rt_knob("VR_HIDE_HEAD", "1") ? 1 : -1;
    }
    if (H.on < 0 || !F.mode || __atomic_load_n(&H.busy, __ATOMIC_ACQUIRE)) {
        if (!__atomic_load_n(&H.busy, __ATOMIC_ACQUIRE)) vr_wheel_frame(H.kart, NULL, 0);   // the game's camera: straight
        return;
    }
    if (H.kart && !kart_ok(H.kart)) H.kart = 0, vr_wheel_lost();
    uint64_t a = H.arr;
    if (a && !skeleton_at(a, F.pose, 0)) {   // gone (a new race, the driver's model moved): look again
        H.arr = a = 0;
        H.lost_n++, H.lost_ns = plat_now_ns();
        vr_body_reset();   // the same driver found again keeps its seat (and the eyes theirs meanwhile)
    }
    if (!a && F.eye_ok && H.lost_ns && plat_now_ns() - H.lost_ns > 3000000000ull) {
        // lost for good (another race, another driver): the eyes back to their fixed place until one is found
        F.eye_ok = 0, H.lost_ns = 0;
        memset(F.E, 0, sizeof F.E), F.E[0] = F.E[5] = F.E[10] = 1;
        memset(F.Er, 0, sizeof F.Er), F.Er[0] = F.Er[5] = F.Er[10] = 1;
        rt_log("vr: first person: the driver's skeleton lost: the eyes at their fixed place");
    }
    if (!a) {
        // a race's kart only: the title's and the menus' stand at the world's origin, on the virtual screen
        const float *P = F.pose + 9;
        if (vr_present_screen_shown() || fabsf(P[0]) + fabsf(P[1]) + fabsf(P[2]) < 1) return;
        uint64_t now = plat_now_ns();
        if (now - H.last_try_ns < 5000000000ull) return;
        H.last_try_ns = now;
        memcpy(H.pose, F.pose, sizeof H.pose);
        __atomic_store_n(&H.busy, 1, __ATOMIC_RELEASE);
        if (!plat_thread_spawn(hide_search, NULL, "vr head", 0)) __atomic_store_n(&H.busy, 0, __ATOMIC_RELEASE);
        return;
    }
    // the driver's body (vr_body.c): the seat latched, the eyes on its head, the arms on the hands, the head hidden
    const float off[2] = {F.eye_up, F.eye_fwd};
    float wheel[4];
    if (vr_body_frame(a, F.pose, off, F.eye, wheel, F.E, F.Er)) {
        if (!F.eye_ok++)
            rt_log("vr: first person: the eyes on the driver's head, %.2f m up and %.2f m forward of the kart's origin",
                   F.eye[1], F.eye[2]);
        // the wheel the hands hold: the game's, from the eyes as they are
        float eu = F.fixed ? F.up : F.eye[1], ef = F.fixed ? F.fwd : F.eye[2];
        vr_input_wheel_geom(eu - wheel[1], wheel[2] - ef, wheel[3]);
        double S[12];
        float rim[7];   // the wheel drawn (vr_wheel.c): the hands take hold of it there
        int rk = vr_wheel_rim(rim, rim + 3, rim + 6);
        if (seat(S)) vr_body_finish(S, rk ? rim : NULL);
        // the kart's own wheel (vr_wheel.c) turned by the wheel's angle the hands hold (straight when nobody does)
        float wc[3], wh[5];
        XrPosef hp[2];
        int hok[2], hheld[2];
        int ck = vr_input_hands(hp, hok, hheld, wh);
        vr_wheel_frame(H.kart, vr_body_wheel_world(wc) ? wc : NULL, ck ? wh[3] : 0);
        return;
    }
}
