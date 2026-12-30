// SPDX-License-Identifier: GPL-3.0-or-later
// The scene camera for the headset: alternate-eye rendering through MK World's scene camera block.
//
// The block (vertex c4, 0x980 bytes, 16-byte rows; gfx/vk/exec/vk_temporal.c reads it for DLSS) holds, row-major for
// column vectors: the view rows 0-2 (right, up, back with the translation in w; the camera looks down -z), the
// view-projection rows 3-6, the projection rows 7-10, the inverse view rows 11-13, near and far in row 14, and the
// previous frame's view rows 21-23, view-projection rows 24-27 and projection rows 28-31 (checked while learning: the
// previous projection times the previous view must give the previous view-projection). The other rows are found at run time (find_slots below): every 4-row
// or 3-row window that equals, within 1e-3, a matrix made from the known ones (inverse projection, inverse
// view-projection, previous view, the camera's position...) over the first frames is rewritten too, so the lighting
// and the screen-space passes see the same eye.
//
// Each game frame is drawn for one eye (even frames the left, odd the right), the Wii port's "frame interpolation off"
// path turned around: there the replay drew both eyes in one frame; here the GPU work of a frame is the game's own and
// is not replayed twice. The compositor shows each eye's latest picture reprojected to the head, so each eye updates at
// half the game's rate.
//
// The eye's transform E is the inverse of its pose in the recentred application space (vr_xr.c recenter), whose
// origin is the head at rest: the game camera sits there. V' = E * V, P' from the picture's field of view with the
// game's own depth rows, VP' = P' * V'; the previous view-projection gets the same eye (P' E P^-1 VPprev), so the
// motion the game's effects see is the game camera's alone, not the jump between eyes.
#include "vr_int.h"
#include <math.h>
#include <string.h>
#include <stdio.h>
#include <stdlib.h>
#include "cfg.h"
#include "host.h"
#include "platform/platform.h"

#define ROWS (0x980 / 16)
#define MAX_SLOTS 24
#define LEARN_FRAMES 60

typedef enum { K_V3, K_VP, K_P, K_IV3, K_IVP, K_IP, K_PVP, K_IPVP, K_POS, K_PV3, K_PP, K_KINDS } Kind;
static const char *const kind_name[K_KINDS] = {"view", "view-projection", "projection", "inverse view",
                                               "inverse view-projection", "inverse projection",
                                               "previous view-projection", "inverse previous view-projection",
                                               "camera position", "previous view", "previous projection"};
static const int kind_rows[K_KINDS] = {3, 4, 4, 3, 4, 4, 4, 4, 1, 3, 4};

typedef struct { int row; Kind kind; int transposed; } Slot;
// The matrices of one block, by kind, from its known rows.
typedef struct { double m[K_KINDS][16]; int ok[K_KINDS]; } Mats;

static struct {
    PlatMutex lock;
    // the frame being recorded
    uint64_t seq;               // frames sealed so far
    int have;                   // the eye of this frame was chosen
    VrFrameRec cur;
    double E[16];               // its eye transform (4x4 row-major)
    double Pn[16];              // its projection
    // which copies of the block were rewritten in this frame: the snapshot serial and the bytes
    // the copies of the block seen in this frame (rewritten or left as they are): the snapshot serial and the bytes
    // an open-addressed set, its entries valid for the frame `gen` only (no clearing at each frame)
    struct { uint64_t serial; uint8_t *map; uint64_t gen; } done[4096];
    int ndone;
    uint64_t gen;
    // the game's own matrices of the main view: its view in this frame, its projection in the last
    double main_V[12], main_P[16];
    int main_V_ok, main_P_ok;
    // the game's own projection: the main block's when it is not an eye's (the game rewrites the block's projection
    // only when its field of view changes, so the block often still holds the eye's of an earlier frame); the eyes'
    // fields of view lately drawn, to tell them apart
    double game_P[16];
    int game_P_ok;
    XrFovf eye_fov[2];
    int eye_fov_ok[2];
    uint64_t n_main, n_other, n_left;
    uint64_t calls, reads, wc_reads, full;   // vr_cam_patch calls; blocks read (from the write-combined arena); done list full   // copies rewritten as the main view, as another pass of it, left alone
    // sealed frames for the present thread
    VrFrameRec ring[16];
    // slots learnt over the first frames
    int learn_frames;
    unsigned hits[ROWS][K_KINDS][2];
    Slot slots[MAX_SLOTS];
    int nslots, frozen;
    // the main view's size: the largest scene pass of recent frames (reflections and the like draw smaller)
    uint32_t main_area, area_this, area_last;
    uint64_t patched, missed;
    int cpu_frame;              // this frame's eye came with the race camera's view (vr_cam_cpu_view): a race frame
    int flat;                   // this frame is not drawn in stereo (a menu: the virtual screen)
    double orig_V[12];          // with cpu_frame: the game's own view, before the head (copies made before the hook)
    int orig_ok;
    // the lighting's blocks (0x1000, MKW_VR_CAMSCAN: rows 26 and 43 the camera's position, 33-36 the inverse
    // projection), which do not start with the view: the game's inverse projection and position, and the eye's
    double lit_ip_game[16], lit_ip_eye[16], lit_pre[3], lit_eye[3];
    float lit_key[4], lit_p00, lit_p11;
    int lit_ok, lit_pos_ok, lit_key_ok;
    uint64_t lit_patched;
    Mats main_new;              // the main view's matrices as rewritten for this frame's eye (MKW_VR_CAMSCAN)
    int main_new_ok;
    // rows 21-23 and 28-31 are the previous view and projection (prev_hits of the learning frames agreed)
    unsigned prev_hits;
    int prev_ok;
    // the game camera's speed (MKW_VR_WORLD_SCALE): its position in the main view of each frame
    double pos[3], last_pos[3];
    int pos_set, last_set;
    double dist, moving_s;
    uint64_t speed_t0, last_t;
    float max_speed;
} C;

// The effects' view (nn::vfx2's ViewParam, 0x250 bytes, its own copy of the camera bound as another uniform block:
// core/boot/patches.c host_fx_view): particles, smoke, sparks and the screen effects draw with it, not with the scene
// camera block, so they stayed where the game camera looked, the same in both eyes. Its rows are learnt as the
// scene block's are, against the main view's matrices of the same frame (its projection may keep its own depth rows).
#define FX_ROWS (0x250 / 16)
static struct {
    int learn, frozen, p_row;    // frames learnt; the layout fixed; the row of its projection (-1 none)
    unsigned hits[FX_ROWS][K_KINDS][2], p_hits[FX_ROWS], samples;
    Slot slots[MAX_SLOTS];
    int nslots, relearnt;
    uint64_t patched, other;
} F = {.p_row = -1};

// MKW_VR_CAMSCAN's reference camera (vr_cam_scan below)
static struct { uint64_t frames, ref_frame; double V[12], P[16]; int ok; } S;

// ---- small matrix helpers (row-major 4x4, column vectors)

static void mul4(const double a[16], const double b[16], double o[16]) {
    double t[16];
    for (int r = 0; r < 4; r++)
        for (int c = 0; c < 4; c++) t[r * 4 + c] = a[r * 4] * b[c] + a[r * 4 + 1] * b[4 + c] + a[r * 4 + 2] * b[8 + c] + a[r * 4 + 3] * b[12 + c];
    memcpy(o, t, sizeof t);
}

static int inv4(const double m[16], double o[16]) {
    double inv[16];
    inv[0] = m[5] * m[10] * m[15] - m[5] * m[11] * m[14] - m[9] * m[6] * m[15] + m[9] * m[7] * m[14] + m[13] * m[6] * m[11] - m[13] * m[7] * m[10];
    inv[4] = -m[4] * m[10] * m[15] + m[4] * m[11] * m[14] + m[8] * m[6] * m[15] - m[8] * m[7] * m[14] - m[12] * m[6] * m[11] + m[12] * m[7] * m[10];
    inv[8] = m[4] * m[9] * m[15] - m[4] * m[11] * m[13] - m[8] * m[5] * m[15] + m[8] * m[7] * m[13] + m[12] * m[5] * m[11] - m[12] * m[7] * m[9];
    inv[12] = -m[4] * m[9] * m[14] + m[4] * m[10] * m[13] + m[8] * m[5] * m[14] - m[8] * m[6] * m[13] - m[12] * m[5] * m[10] + m[12] * m[6] * m[9];
    inv[1] = -m[1] * m[10] * m[15] + m[1] * m[11] * m[14] + m[9] * m[2] * m[15] - m[9] * m[3] * m[14] - m[13] * m[2] * m[11] + m[13] * m[3] * m[10];
    inv[5] = m[0] * m[10] * m[15] - m[0] * m[11] * m[14] - m[8] * m[2] * m[15] + m[8] * m[3] * m[14] + m[12] * m[2] * m[11] - m[12] * m[3] * m[10];
    inv[9] = -m[0] * m[9] * m[15] + m[0] * m[11] * m[13] + m[8] * m[1] * m[15] - m[8] * m[3] * m[13] - m[12] * m[1] * m[11] + m[12] * m[3] * m[9];
    inv[13] = m[0] * m[9] * m[14] - m[0] * m[10] * m[13] - m[8] * m[1] * m[14] + m[8] * m[2] * m[13] + m[12] * m[1] * m[10] - m[12] * m[2] * m[9];
    inv[2] = m[1] * m[6] * m[15] - m[1] * m[7] * m[14] - m[5] * m[2] * m[15] + m[5] * m[3] * m[14] + m[13] * m[2] * m[7] - m[13] * m[3] * m[6];
    inv[6] = -m[0] * m[6] * m[15] + m[0] * m[7] * m[14] + m[4] * m[2] * m[15] - m[4] * m[3] * m[14] - m[12] * m[2] * m[7] + m[12] * m[3] * m[6];
    inv[10] = m[0] * m[5] * m[15] - m[0] * m[7] * m[13] - m[4] * m[1] * m[15] + m[4] * m[3] * m[13] + m[12] * m[1] * m[7] - m[12] * m[3] * m[5];
    inv[14] = -m[0] * m[5] * m[14] + m[0] * m[6] * m[13] + m[4] * m[1] * m[14] - m[4] * m[2] * m[13] - m[12] * m[1] * m[6] + m[12] * m[2] * m[5];
    inv[3] = -m[1] * m[6] * m[11] + m[1] * m[7] * m[10] + m[5] * m[2] * m[11] - m[5] * m[3] * m[10] - m[9] * m[2] * m[7] + m[9] * m[3] * m[6];
    inv[7] = m[0] * m[6] * m[11] - m[0] * m[7] * m[10] - m[4] * m[2] * m[11] + m[4] * m[3] * m[10] + m[8] * m[2] * m[7] - m[8] * m[3] * m[6];
    inv[11] = -m[0] * m[5] * m[11] + m[0] * m[7] * m[9] + m[4] * m[1] * m[11] - m[4] * m[3] * m[9] - m[8] * m[1] * m[7] + m[8] * m[3] * m[5];
    inv[15] = m[0] * m[5] * m[10] - m[0] * m[6] * m[9] - m[4] * m[1] * m[10] + m[4] * m[2] * m[9] + m[8] * m[1] * m[6] - m[8] * m[2] * m[5];
    double det = m[0] * inv[0] + m[1] * inv[4] + m[2] * inv[8] + m[3] * inv[12];
    if (fabs(det) < 1e-20) return 0;
    for (int i = 0; i < 16; i++) o[i] = inv[i] / det;
    return 1;
}

static void rows_of(const float *b, int row, int n, double m[16]) {   // n rows from the block, the rest identity
    for (int r = 0; r < 4; r++)
        for (int k = 0; k < 4; k++) m[r * 4 + k] = r < n ? b[(row + r) * 4 + k] : (r == k);
}

// The eye's pose in the application space as a camera-to-world transform, in game units.
static void pose_matrix(const XrPosef *p, double scale, double m[16]) {
    double x = p->orientation.x, y = p->orientation.y, z = p->orientation.z, w = p->orientation.w;
    double r[9] = {1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                   2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                   2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)};
    double t[3] = {p->position.x * scale, p->position.y * scale, p->position.z * scale};
    for (int i = 0; i < 3; i++) {
        for (int k = 0; k < 3; k++) m[i * 4 + k] = r[i * 3 + k];
        m[i * 4 + 3] = t[i];
    }
    m[12] = m[13] = m[14] = 0, m[15] = 1;
}

// The picture's field of view around the eye's: the eye's vertical extent, the horizontal widened (or narrowed) to the
// picture's aspect around the eye's horizontal centre, so the game's 2D keeps its shape. Tangents.
// MKW_VR_SYMMETRIC (default on): centred on the eye's axis, holding all of the eye's view. MK World's screen-space
// passes rebuild view rays from the depth with the half-angle tangents alone (block row 17), as if the projection were
// centred: the sky's rays and the screen-space shadows then come out shifted per eye by the off-centre part of the
// headset's fields of view (measured with tools/vr_doubles.py: the sky the same in both eyes, 242 px apart from the
// scenery). A centred picture costs a margin of pixels the lens does not show; the compositor gets this field of view.
static int vr_symmetric(void) {
    static int sym = -1;
    if (sym < 0) sym = rt_knob("VR_SYMMETRIC", "1");
    return sym;
}

static XrFovf picture_fov(XrFovf eye, float aspect) {
    double l = tan(eye.angleLeft), r = tan(eye.angleRight), d = tan(eye.angleDown), u = tan(eye.angleUp);
    if (vr_symmetric()) {
        double hv = fmax(u, -d), hh = fmax(r, -l);
        if (hh > hv * aspect) hv = hh / aspect;
        return (XrFovf){.angleLeft = (float)-atan(hv * aspect), .angleRight = (float)atan(hv * aspect),
                        .angleUp = (float)atan(hv), .angleDown = (float)-atan(hv)};
    }
    double c = (l + r) / 2, half = (u - d) * aspect / 2;
    return (XrFovf){.angleLeft = (float)atan(c - half), .angleRight = (float)atan(c + half), .angleUp = (float)atan(u),
                    .angleDown = (float)atan(d)};
}

// P' from the field of view with the game's depth rows (2 and 3) and its handedness of x and y.
static void projection(const double P[16], XrFovf f, double out[16]) {
    double l = tan(f.angleLeft), r = tan(f.angleRight), d = tan(f.angleDown), u = tan(f.angleUp);
    memcpy(out, P, 16 * sizeof *out);
    double sx = P[0] < 0 ? -1 : 1, sy = P[5] < 0 ? -1 : 1;
    out[0] = sx * 2 / (r - l), out[1] = 0, out[2] = sx * (r + l) / (r - l), out[3] = 0;
    out[4] = 0, out[5] = sy * 2 / (u - d), out[6] = sy * (u + d) / (u - d), out[7] = 0;
}

// The game's projection: its own as last seen (C.game_P), else the main block's.
#define GAME_P (C.game_P_ok ? C.game_P : C.main_P)

// Whether a projection is one an eye's was made into (projection(), with either eye's field of view).
static int is_eye_proj(const double P[16]) {
    for (int e = 0; e < 2; e++) {
        if (!C.eye_fov_ok[e]) continue;
        double Pe[16];
        projection(P, C.eye_fov[e], Pe);
        if (fabs(Pe[0] - P[0]) <= 1e-4 * fabs(P[0]) && fabs(Pe[5] - P[5]) <= 1e-4 * fabs(P[5]) &&
            fabs(Pe[2] - P[2]) <= 1e-4 && fabs(Pe[6] - P[6]) <= 1e-4)
            return 1;
    }
    return 0;
}

static int near_eq(const float *b, int row, int n, const double m[16], int transposed) {
    double mag = 0;
    for (int r = 0; r < n; r++)
        for (int k = 0; k < 4; k++) mag = fmax(mag, fabs(m[r * 4 + k]));
    if (mag < 1e-6) return 0;
    for (int r = 0; r < n; r++)
        for (int k = 0; k < 4; k++) {
            double want = transposed ? m[k * 4 + r] : m[r * 4 + k];
            if (fabs(b[(row + r) * 4 + k] - want) > 1e-3 * fmax(1.0, fabs(want))) return 0;
        }
    return 1;
}


static void mats_of(const float *b, Mats *o) {
    double V[16], P[16], PVP[16];
    rows_of(b, 0, 3, V);
    rows_of(b, 7, 4, P);
    rows_of(b, 24, 4, PVP);
    memset(o->ok, 0, sizeof o->ok);
    memcpy(o->m[K_V3], V, sizeof V), o->ok[K_V3] = 1;
    memcpy(o->m[K_P], P, sizeof P), o->ok[K_P] = 1;
    mul4(P, V, o->m[K_VP]), o->ok[K_VP] = 1;
    o->ok[K_IV3] = inv4(V, o->m[K_IV3]);
    o->ok[K_IP] = inv4(P, o->m[K_IP]);
    o->ok[K_IVP] = inv4(o->m[K_VP], o->m[K_IVP]);
    memcpy(o->m[K_PVP], PVP, sizeof PVP), o->ok[K_PVP] = 1;
    o->ok[K_IPVP] = inv4(PVP, o->m[K_IPVP]);
    rows_of(b, 21, 3, o->m[K_PV3]), o->ok[K_PV3] = 1;
    rows_of(b, 28, 4, o->m[K_PP]), o->ok[K_PP] = 1;
    // the position as a row: x y z of the inverse view's translation
    memset(o->m[K_POS], 0, sizeof o->m[K_POS]);
    if (o->ok[K_IV3]) o->m[K_POS][0] = o->m[K_IV3][3], o->m[K_POS][1] = o->m[K_IV3][7], o->m[K_POS][2] = o->m[K_IV3][11];
    o->ok[K_POS] = o->ok[K_IV3];
}

// The matrices of a camera from its view (3 rows) and projection, by kind (no previous frame's).
static void mats_from(const double V[16], const double P[16], Mats *o) {
    memset(o->ok, 0, sizeof o->ok);
    memcpy(o->m[K_V3], V, 16 * sizeof(double)), o->ok[K_V3] = 1;
    memcpy(o->m[K_P], P, 16 * sizeof(double)), o->ok[K_P] = 1;
    mul4(P, V, o->m[K_VP]), o->ok[K_VP] = 1;
    o->ok[K_IV3] = inv4(V, o->m[K_IV3]);
    o->ok[K_IP] = inv4(P, o->m[K_IP]);
    o->ok[K_IVP] = inv4(o->m[K_VP], o->m[K_IVP]);
    memset(o->m[K_POS], 0, sizeof o->m[K_POS]);
    if (o->ok[K_IV3]) o->m[K_POS][0] = o->m[K_IV3][3], o->m[K_POS][1] = o->m[K_IV3][7], o->m[K_POS][2] = o->m[K_IV3][11];
    o->ok[K_POS] = o->ok[K_IV3];
}

static int pos_eq(const float *b, int row, const double *p) {
    double mag = fabs(p[0]) + fabs(p[1]) + fabs(p[2]);
    if (mag < 1e-3) return 0;
    for (int k = 0; k < 3; k++)
        if (fabs(b[row * 4 + k] - p[k]) > 1e-3 * fmax(1.0, fabs(p[k]))) return 0;
    return 1;
}

static void learn(const float *b) {
    Mats M;
    mats_of(b, &M);
    double pvp[16];
    mul4(M.m[K_PP], M.m[K_PV3], pvp);
    if (near_eq(b, 24, 4, pvp, 0)) C.prev_hits++;
    for (int row = 0; row < ROWS; row++)
        for (int k = 0; k < K_KINDS; k++) {
            if (!M.ok[k] || k == K_PV3 || k == K_PP || row + kind_rows[k] > ROWS) continue;
            if (k == K_POS) {
                if (pos_eq(b, row, M.m[k])) C.hits[row][k][0]++;
                continue;
            }
            for (int t = 0; t < 2; t++)
                if (near_eq(b, row, kind_rows[k], M.m[k], t)) C.hits[row][k][t]++;
        }
    if (++C.learn_frames < LEARN_FRAMES) return;
    // the windows that matched in nine frames of ten; the known rows always
    static const Slot known[] = {{0, K_V3, 0}, {3, K_VP, 0}, {7, K_P, 0}, {11, K_IV3, 0}, {24, K_PVP, 0}};
    C.nslots = 0;
    for (unsigned i = 0; i < sizeof known / sizeof *known; i++) C.slots[C.nslots++] = known[i];
    C.prev_ok = C.prev_hits * 10 >= (unsigned)LEARN_FRAMES * 9;
    if (C.prev_ok) C.slots[C.nslots++] = (Slot){21, K_PV3, 0}, C.slots[C.nslots++] = (Slot){28, K_PP, 0};
    rt_log("vr: camera block rows 21-23 and 28-31 %s the previous view and projection (%u of %d frames)",
           C.prev_ok ? "hold" : "do not hold", C.prev_hits, LEARN_FRAMES);
    for (int row = 0; row < ROWS; row++)
        for (int k = 0; k < K_KINDS; k++)
            for (int t = 0; t < 2; t++) {
                if (C.hits[row][k][t] * 10 < (unsigned)LEARN_FRAMES * 9) continue;
                int dup = 0;
                for (int s = 0; s < C.nslots; s++) {
                    int lo = C.slots[s].row, hi = lo + kind_rows[C.slots[s].kind];
                    if (row < hi && row + kind_rows[k] > lo) dup = 1;   // overlaps a slot already taken
                }
                if (dup || C.nslots == MAX_SLOTS) continue;
                C.slots[C.nslots++] = (Slot){row, (Kind)k, t};
                rt_log("vr: camera block row %d holds the %s%s", row, kind_name[k], t ? " (transposed)" : "");
            }
    C.frozen = 1;
    // near and far (row 14) and the camera's height over the origin, for MKW_VR_WORLD_SCALE: a near plane of about
    // 0.1 m says how many units a metre is
    rt_log("vr: camera block: %d slots rewritten per eye; near %.3f far %.1f units (world scale %.2f units per metre)",
           C.nslots, b[14 * 4], b[14 * 4 + 1], vr_cfg.units_per_meter);
}

// The new matrix of a slot's kind for the eye.
static void eye_mats(const float *b, const double Pn[16], Mats *o) {
    Mats g;
    mats_of(b, &g);
    double Vn[16], Ip[16];
    mul4(C.E, g.m[K_V3], Vn);
    memset(o->ok, 0, sizeof o->ok);
    memcpy(o->m[K_V3], Vn, sizeof Vn), o->ok[K_V3] = 1;
    memcpy(o->m[K_P], Pn, 16 * sizeof(double)), o->ok[K_P] = 1;
    mul4(Pn, Vn, o->m[K_VP]), o->ok[K_VP] = 1;
    o->ok[K_IV3] = inv4(Vn, o->m[K_IV3]);
    o->ok[K_IP] = inv4(Pn, o->m[K_IP]);
    o->ok[K_IVP] = inv4(o->m[K_VP], o->m[K_IVP]);
    if (1) {   // the previous frame's matrices from this eye: the motion is the game camera's alone
        double t[16];
        mul4(C.E, g.m[K_PV3], o->m[K_PV3]), o->ok[K_PV3] = 1;
        memcpy(o->m[K_PP], Pn, 16 * sizeof(double)), o->ok[K_PP] = 1;
        mul4(Pn, o->m[K_PV3], t);
        memcpy(o->m[K_PVP], t, sizeof t), o->ok[K_PVP] = 1;
        o->ok[K_IPVP] = inv4(o->m[K_PVP], o->m[K_IPVP]);
    } else if (g.ok[K_IP]) {   // P' E P^-1 VPprev: the game camera's own motion, seen from this eye
        memcpy(Ip, g.m[K_IP], sizeof Ip);
        double t[16];
        mul4(Ip, g.m[K_PVP], t);
        mul4(C.E, t, t);
        mul4(Pn, t, o->m[K_PVP]), o->ok[K_PVP] = 1;
        o->ok[K_IPVP] = inv4(o->m[K_PVP], o->m[K_IPVP]);
    }
    memset(o->m[K_POS], 0, sizeof o->m[K_POS]);
    if (o->ok[K_IV3]) o->m[K_POS][0] = o->m[K_IV3][3], o->m[K_POS][1] = o->m[K_IV3][7], o->m[K_POS][2] = o->m[K_IV3][11];
    o->ok[K_POS] = o->ok[K_IV3];
}

static void write_slot(float *b, const Slot *s, const Mats *m) {
    if (!m->ok[s->kind]) return;
    const double *x = m->m[s->kind];
    if (s->kind == K_POS) {
        for (int k = 0; k < 3; k++) b[s->row * 4 + k] = (float)x[k];
        return;
    }
    for (int r = 0; r < kind_rows[s->kind]; r++)
        for (int k = 0; k < 4; k++) b[(s->row + r) * 4 + k] = (float)(s->transposed ? x[k * 4 + r] : x[r * 4 + k]);
}

// The whole block for the eye, its layout as dumped in a race (MKW_VR_CAMSCAN, 03/12/2026): view 0-2, view-projection
// 3-6, projection 7-10, inverse view 11-13; row 14 near, far, 1/far, (far-near)/far; row 15 aspect; row 16 far-near,
// .., .., P00; row 17 1/P00 and 1/P11 (the half-angle tangents), the vertical field of view in radians, P11; row 18-19
// the target sizes; the previous frame's view 21-23, view-projection 24-27, projection 28-31 and inverse view 32-34.
// Rows 16-17 are what the screen-space passes (shadows, lighting) rebuild positions from depth with: left as the game's
// they placed the shadows for the game camera's field of view, not the eye's. rows: as many as the copy holds.
// The game's projection or its inverse elsewhere in a camera block (the sky's rays: MKW_VR_CAMSCAN found the inverse
// projection at row 33 of the scene camera block, used with the eye's inverse view): the eye's. P the game's.
static int proj_xyw_eq(const float *b, int row, const double P[16]);
static int write_win(float *b, int row, int n, const double *m, int t);
static int npend;
static void pend_flush(void);
static void ep_publish(void);
static void block_proj_fix(float *b, int rows, const double P[16], const double Pn[16]) {
    double ip[16], ipn[16];
    int inv = inv4(P, ip) && inv4(Pn, ipn);
    for (int r = 12; r + 4 <= rows; r++) {
        if (r == 21 || r == 24 || r == 28) continue;   // the previous matrices (write_camera)
        if (inv && near_eq(b, r, 4, ip, 0)) write_win(b, r, 4, ipn, 0), r += 3;
        else if (inv && near_eq(b, r, 4, ip, 1)) write_win(b, r, 4, ipn, 1), r += 3;
        else if (proj_xyw_eq(b, r, P)) write_win(b, r, 4, Pn, 0), r += 3;
    }
}

static void write_camera(float *b, int rows, const Mats *m, XrFovf fov) {
    static const Slot known[] = {{0, K_V3, 0}, {3, K_VP, 0}, {7, K_P, 0}, {11, K_IV3, 0},
                                 {21, K_PV3, 0}, {24, K_PVP, 0}, {28, K_PP, 0}};
    for (unsigned s = 0; s < sizeof known / sizeof *known; s++)
        if (known[s].row + kind_rows[known[s].kind] <= rows) write_slot(b, &known[s], m);
    const double *Pn = m->m[K_P];
    if (rows > 17 && Pn[0] != 0 && Pn[5] != 0) {
        b[16 * 4 + 3] = (float)Pn[0];
        b[17 * 4 + 0] = (float)(1 / Pn[0]), b[17 * 4 + 1] = (float)(1 / Pn[5]);
        b[17 * 4 + 2] = fov.angleUp - fov.angleDown, b[17 * 4 + 3] = (float)Pn[5];
    }
    double iv[16];
    if (rows > 34 && m->ok[K_PV3] && inv4(m->m[K_PV3], iv))
        for (int r = 0; r < 3; r++)
            for (int k = 0; k < 4; k++) b[(32 + r) * 4 + k] = (float)iv[r * 4 + k];
}

// The frame's eye, once: its pose now (predicted), its transform and projection.
// The eye's transform (the inverse of its pose, in game units) for eye 0/1 of the located views.
static int eye_transform(const XrView v[2], int eye, double E[16]) {
    // The eye = the head's centre (the eyes' midpoint; the origin when the head's position is off: rotation only)
    // plus its own offset from that centre, scaled by MKW_VR_IPD_SCALE.
    // eye -1: the head's centre itself (native stereo's camera; the left eye's orientation)
    XrPosef pose = v[eye < 0 ? 0 : eye].pose;
    const XrVector3f *a = &v[0].pose.position, *bb = &v[1].pose.position;
    XrVector3f mid = {(a->x + bb->x) / 2, (a->y + bb->y) / 2, (a->z + bb->z) / 2};
    const XrVector3f *e = eye < 0 ? &mid : &v[eye].pose.position;
    float c[3] = {(a->x + bb->x) / 2, (a->y + bb->y) / 2, (a->z + bb->z) / 2};
    float base[3] = {0, 0, 0};
    if (vr_cfg.follow_height) base[0] = c[0], base[1] = c[1], base[2] = c[2];
    pose.position.x = base[0] + (e->x - c[0]) * vr_cfg.ipd_scale;
    pose.position.y = base[1] + (e->y - c[1]) * vr_cfg.ipd_scale;
    pose.position.z = base[2] + (e->z - c[2]) * vr_cfg.ipd_scale;
    double T[16];
    pose_matrix(&pose, vr_cfg.units_per_meter, T);
    return inv4(T, E);
}

// The head on the game's own camera (HookshotVR's way, vr/camera/view_host.c there): the race camera's view is turned
// by the eye's pose where the game builds it (core/boot/patches.c host_camera_fov: the camera entry's 3x4 view, before
// its projection, frustum and caches), so all that the game derives from it follows the head: the shadow cascades,
// the effects' views, culling, level of detail. Rewritten on the GPU, those stayed where the game camera looked. Each
// view made here is kept with its eye; the GPU side (choose_eye) knows its frame by the view in the camera block and
// then only gives the eye's projection. Other cameras (the menus) keep the GPU path.
#define CPU_RING 8
static struct {
    // Vo: the game's own view. Native stereo: V is the head centre's, recs the eyes' records and rel the eyes' views
    // from the head centre's (eye_transform(eye) * eye_transform(centre)^-1), for the GPU patch of each replay
    struct { float V[12], Vo[12], IV0[4]; VrFrameRec rec, recs[2]; double rel[2][16]; int native; uint64_t at; } ring[CPU_RING];
    uint64_t n, matched, missed, last_ns, menu;
    int on, source;
    float last_w[12], last_o[12];   // the view last written into the player camera, and the game's it replaced
    int last_ok;
    float cull_fov;   // the race camera's vertical FOV that holds both eyes' views and the margin (radians; 0 not yet)
    float ipd;        // metres between the eyes
} K = {.on = -1};

// Native stereo (vk_backend.c): the eye of the replay now recording, and the second replays' sealed records.
static volatile int pass_eye;
static VrFrameRec ring2[16];
int vr_native_stereo(void) {
    static int on = -1;
    if (on < 0) on = rt_knob("VR_NATIVE_STEREO", "1");
    return on && vr_active() && vr_cfg.stereo;
}
void vr_cam_pass(int eye) { pass_eye = eye; }

// The game's culling (and its shadow cascades, level of detail) uses the race camera's symmetric frustum; the headset's
// picture is each eye's field of view (picture_fov, off centre). With the head on the game camera (vr_cam_cpu_view) the
// frustum only has to hold both eyes' pictures, widened by MKW_VR_CULL_MARGIN on each side: the game culls a frame with
// the pose sampled when it built the camera, and the compositor shows it turned to a newer one (HookshotVR widens its
// planes by 10 degrees for the same reason, vr/camera/culling_host.c there). The game's projection is shifted
// vertically (row 8's z, -0.18 at 110 degrees): its frustum reaches (1 + P12) T up and (1 - P12) T down, T the tangent of
// the half angle. One FOV for both eyes, so the cascades do not change from frame to frame. Under C.lock.
static void cull_fit(const XrView v[2], float aspect) {
    double m = vr_cfg.cull_margin_deg * 3.14159265358979 / 180, T = 0;
    {
        const XrVector3f *a = &v[0].pose.position, *b = &v[1].pose.position;
        float dx = a->x - b->x, dy = a->y - b->y, dz = a->z - b->z, d = sqrtf(dx * dx + dy * dy + dz * dz);
        K.ipd = d > 0.04f && d < 0.09f ? d : 0.063f;
    }
    double p12 = C.main_P_ok ? GAME_P[6] : 0;
    if (!(fabs(p12) < 0.8)) p12 = 0;
    for (int e = 0; e < 2; e++) {
        XrFovf f = picture_fov(v[e].fov, aspect);
        double u = tan(fmin(f.angleUp + m, 1.5)), d = -tan(fmax(f.angleDown - m, -1.5));
        double r = tan(fmin(f.angleRight + m, 1.5)), l = -tan(fmax(f.angleLeft - m, -1.5));
        T = fmax(T, fmax(u / (1 + p12), d / (1 - p12)));
        T = fmax(T, fmax(r, l) / aspect);
    }
    float fov = (float)(2 * atan(T));
    if (fabsf(fov - K.cull_fov) > 0.0175f)
        rt_log("vr: the game's culling FOV %.1f degrees (both eyes' views, %.0f degrees of margin, vertical shift %.3f)",
               fov * 57.2958f, vr_cfg.cull_margin_deg, p12);
    K.cull_fov = fov;
}

// Comfort (MKW_VR_COMFORT=1 everywhere, off by default; MKW_VR_MENU_COMFORT, on by default: in the title and main
// menu only, whose camera swings around the kart): the race camera's pitch and roll taken out, so the horizon stays level and
// only the kart camera's heading and position reach the head; the player's own head looks up and down. Like the Wii
// port's first-person seat (mkw_vr_first_person.h: the kart's yaw only). The view's rows are right, up, back (world
// y up) with the translation in w: the camera's position is kept, its back row flattened onto the ground.
static void level_view(double *V) {
    static int on = -1, menu = -1;
    if (on < 0) on = rt_knob("VR_COMFORT", "0"), menu = rt_knob("VR_MENU_COMFORT", "1");
    if (!on && !(menu && seqwatch_main_menu() == 1)) return;
    double p[3];   // the camera's position: -R^T t
    for (int c = 0; c < 3; c++) p[c] = -(V[c] * V[3] + V[4 + c] * V[7] + V[8 + c] * V[11]);
    double bx = V[8], bz = V[10], l = sqrt(bx * bx + bz * bz);
    if (l < 1e-4) return;   // looking straight up or down: keep it
    bx /= l, bz /= l;
    const double R[9] = {bz, 0, -bx, 0, 1, 0, bx, 0, bz};
    for (int r = 0; r < 3; r++) {
        for (int c = 0; c < 3; c++) V[r * 4 + c] = R[r * 3 + c];
        V[r * 4 + 3] = -(R[r * 3] * p[0] + R[r * 3 + 1] * p[1] + R[r * 3 + 2] * p[2]);
    }
}

void vr_cam_cpu_view(float *m, float *src, float aspect) {
    if (K.on < 0) K.on = rt_knob("VR_CPU_CAMERA", "1"), K.source = rt_knob("VR_CAM_SOURCE", "1");
    if (!K.on || !vr_active() || !vr_cfg.stereo || !vr_xr.running) return;
    // the title and main menu: on the virtual screen, the game's own camera (MKW_VR_STEREO_MENUS: in stereo)
    if (!vr_cfg.stereo_menus && seqwatch_main_menu() == 1) {
        K.menu++;
        return;
    }
    static int nopatch = -1;
    if (nopatch < 0) nopatch = rt_knob("VR_NOPATCH", "0");
    if (nopatch) return;
    XrView v[2];
    if (!vr_xr_locate_eyes(v)) return;
    plat_mutex_lock(&C.lock);
    cull_fit(v, aspect > 0.1f && aspect < 10 ? aspect : 16.0f / 9);
    int nat = vr_native_stereo();
    int eye = nat ? 0 : (int)(K.n & 1);
    double E[16], V[16], Vn[16];
    if (!eye_transform(v, nat ? -1 : eye, E)) goto out;
    // The game's view: the entry's, copied from the player camera's (src). When the game left the one written there
    // last frame (it did not compute it again), the game's own is the one that one replaced, not a turned one turned
    // again.
    float o[12];
    memcpy(o, m, sizeof o);
    if (K.last_ok) {
        int same = 1;
        for (int k = 0; k < 12 && same; k++) same = o[k] == K.last_w[k];
        if (same) memcpy(o, K.last_o, sizeof o);
    }
    for (int k = 0; k < 16; k++) V[k] = k < 12 ? o[k] : (k == 15);
    if (!vr_fp_view(V)) level_view(V);   // first person: the driver's seat in place of the game's camera
    mul4(E, V, Vn);
    {
        int i = (int)(K.n % CPU_RING);
        memcpy(K.ring[i].Vo, o, sizeof o);
        for (int k = 0; k < 12; k++) m[k] = (float)Vn[k], K.ring[i].V[k] = m[k];
        // the player camera's own view too (HookshotVR: the view at its source), for what reads it after this point:
        // the effects, the sky, the streaming of the world around the camera
        if (K.source && src) memcpy(src, m, 12 * sizeof(float));
        memcpy(K.last_w, m, sizeof K.last_w), memcpy(K.last_o, o, sizeof o), K.last_ok = 1;
        XrFovf f = picture_fov(v[eye].fov, aspect > 0.1f && aspect < 10 ? aspect : 16.0f / 9);
        K.ring[i].rec = (VrFrameRec){.stereo = 1, .eye = eye, .pose = v[eye].pose, .fov = f};
        memcpy(K.ring[i].rec.view, m, sizeof K.ring[i].rec.view);
        K.ring[i].native = 0;
        double T[16];
        if (nat && inv4(E, T)) {   // each eye's view from the head centre's, and its record
            int ok = 1;
            for (int e = 0; e < 2 && ok; e++) {
                double Ee[16], Ve[16];
                if (!(ok = eye_transform(v, e, Ee))) break;
                mul4(Ee, T, K.ring[i].rel[e]);
                mul4(Ee, V, Ve);
                XrFovf fe = picture_fov(v[e].fov, aspect > 0.1f && aspect < 10 ? aspect : 16.0f / 9);
                K.ring[i].recs[e] = (VrFrameRec){.stereo = 1, .eye = e, .pose = v[e].pose, .fov = fe};
                for (int k = 0; k < 12; k++) K.ring[i].recs[e].view[k] = (float)Ve[k];
            }
            double IV[16];
            if (ok && inv4(Vn, IV)) {
                for (int k = 0; k < 4; k++) K.ring[i].IV0[k] = (float)IV[k];
                K.ring[i].native = 1, K.ring[i].rec = K.ring[i].recs[0];
            }
        }
        K.ring[i].at = ++K.n;
        K.last_ns = plat_now_ns();
    }
out:
    plat_mutex_unlock(&C.lock);
}

// Under C.lock: the CPU view this block was drawn with (its rows 0-2), or -1.
static int cpu_view_of(const float *b) {
    // The closest of the recent views, not the newest within the tolerance: the CPU makes the next frame's view (the
    // other eye's) before the replay draws this one, and the two eyes' views differ by the IPD in their translation
    // (0.06 units against a tolerance of 3 at 3000 units from the origin). Taking the newest gave each picture the
    // other eye's record: the stereo reversed (tools/vr_doubles.py: every near feature beyond infinity) and each eye's
    // picture shown at the other eye's pose.
    if (!K.on || !K.n || plat_now_ns() - K.last_ns > 200000000ull) return -1;
    int best = -1;
    double best_err = 1e-3;
    for (uint64_t back = 0; back < CPU_RING && back < K.n; back++) {
        int i = (int)((K.n - 1 - back) % CPU_RING);
        double err = 0;
        for (int k = 0; k < 12 && err <= best_err; k++)
            err = fmax(err, fabs(b[k] - K.ring[i].V[k]) / fmax(1.0, fabs(K.ring[i].V[k])));
        if (err <= best_err) best = i, best_err = err;
    }
    return best;
}

// Native stereo: a block's view rows (at `row`) back to the head centre's view they were made from, when they are close
// to a native CPU view without being it. The game's GPU copies of the camera block reach guest memory again (written
// back), so a later submission's snapshot can hold a block already turned for an eye; turned again, its view sat half
// the eyes' distance further out (one copy of the camera block per pass drawn from a third place, the karts smeared in
// the left eye). In the alternate-eye mode the turn on the GPU is the identity and this changes nothing.
static void raw_view(float *b, int row) {
    int ci = cpu_view_of(b + row * 4);
    if (ci >= 0 && K.ring[ci].native)
        for (int k = 0; k < 12; k++) b[row * 4 + k] = K.ring[ci].V[k];
}

// The frame's eye, once: its pose now (predicted), its transform and projection.
static int choose_eye(const float *b) {
    double P[16];
    rows_of(b, 7, 4, P);
    if (K.on > 0 && !vr_cfg.stereo_menus && seqwatch_main_menu() == 1) {   // the title and main menu: flat
        C.flat = 1;
        return 0;
    }
    int ci = cpu_view_of(b);
    if (ci >= 0) {   // the head is in the game's camera already: the eye's projection only
        K.matched++;
        for (int k = 0; k < 12; k++) C.orig_V[k] = K.ring[ci].Vo[k];
        C.orig_ok = 1;
        int pe = pass_eye;
        if (K.ring[ci].native && (pe == 0 || pe == 1)) {   // native stereo: the head centre's view, turned to this eye
            static int same = -1;   // MKW_VR_NS_SAMEEYE=1 (a test): the second replay drawn with the left eye's camera
            if (same < 0) same = rt_knob("VR_NS_SAMEEYE", "0");
            memcpy(C.E, K.ring[ci].rel[same ? 0 : pe], sizeof C.E);
            C.cur = K.ring[ci].recs[pe];
            if (same) C.cur.fov = K.ring[ci].recs[0].fov;
        } else {
            for (int k = 0; k < 16; k++) C.E[k] = (k % 5 == 0);
            C.cur = K.ring[ci].rec;
        }
        projection(P, C.cur.fov, C.Pn);
        C.have = 1, C.cpu_frame = 1;
        return 1;
    }
    if (K.n) K.missed++;
    // not the race camera's view: a menu's 3D scene (the main menu, the course select) goes to the virtual screen,
    // anchored in the room, with the menu's 2D on it, unless MKW_VR_STEREO_MENUS (or the CPU camera is off)
    if (K.on > 0 && !vr_cfg.stereo_menus) {
        C.flat = 1;
        return 0;
    }
    XrView v[2];
    if (!vr_xr_locate_eyes(v)) return 0;
    int eye = (int)(C.seq & 1);
    if (!eye_transform(v, eye, C.E)) return 0;
    float aspect = P[0] != 0 ? (float)fabs(P[5] / P[0]) : 16.0f / 9;
    XrFovf f = picture_fov(v[eye].fov, aspect);
    projection(P, f, C.Pn);
    // the record the compositor gets: the pose as tracked (the IPD scale and the position option change only what the
    // game draws; the layer must say where the eye really was, or the picture swims)
    C.cur = (VrFrameRec){.stereo = 1, .eye = eye, .pose = v[eye].pose, .fov = f};
    C.have = 1;
    return 1;
}

void vr_cam_patch(uint64_t addr, uint64_t size, uint32_t pass_w, uint32_t pass_h, uint8_t *map, uint8_t *host,
                  uint64_t serial) {
    (void)addr;
    if (size != 0x980) return;
    uint32_t area = pass_w * pass_h;
    plat_mutex_lock(&C.lock);
    if (area > C.area_this) C.area_this = area;
    // the main view: the largest scene pass of this or the last frame. Smaller passes (the effects' and particles'
    // reduced-size targets, reflections) are rewritten too when they draw the same camera: below
    uint32_t main_area = C.area_last > C.area_this ? C.area_last : C.area_this;
    int is_main = area >= main_area;
    C.calls++;
    {   // each copy read once a frame, whatever comes of it
        uint64_t h = ((uint64_t)(uintptr_t)map >> 4) * 0x9E3779B97F4A7C15ull ^ serial * 0xC2B2AE3D27D4EB4Full;
        unsigned i = (unsigned)(h >> 52) & 4095, probes = 0;
        for (; probes < 64; probes++, i = (i + 1) & 4095) {
            if (C.done[i].gen != C.gen + 1) break;   // free in this frame
            if (C.done[i].serial == serial && C.done[i].map == map) goto out;
        }
        if (probes == 64) C.full++;
        else C.done[i].serial = serial, C.done[i].map = map, C.done[i].gen = C.gen + 1, C.ndone++;
    }
    static int nopatch = -1;   // MKW_VR_NOPATCH=1 (a test): the camera is left as the game made it
    if (nopatch < 0) nopatch = rt_knob("VR_NOPATCH", "0");
    int patching = vr_cfg.stereo && vr_xr.running && !nopatch;
    // once a frame at most (the arena is write-combined: reading it at every draw cost 150 ms a frame)
    if (!patching && (C.pos_set || !is_main)) goto out;
    float b[ROWS * 4];
    // the original bytes: the host copy when there is one (the arena is write-combined, slow to read). Another pass's
    // copy: its view and projection rows first (11 rows), the rest only when it is the main camera's
    const uint8_t *from = host ? host : map;
    if (is_main) memcpy(b, from, sizeof b);
    else memcpy(b, from, 11 * 16);
    C.reads++, C.wc_reads += !host;
    if (!C.pos_set && is_main) {   // the game camera's position, for the speed log (vr_frame_seal)
        double V[16], IV[16];
        rows_of(b, 0, 3, V);
        if (inv4(V, IV)) C.pos[0] = IV[3], C.pos[1] = IV[7], C.pos[2] = IV[11], C.pos_set = 1;
        else C.pos_set = 2;   // tried
    }
    if (!patching || C.flat) goto out;
    raw_view(b, 0);
    double P[16];
    rows_of(b, 7, 4, P);
    if (!is_main) {
        // another pass of the main camera: the same view as the main view's in this frame, or (before the main pass
        // came) the same perspective projection as its last one. Shadows (orthographic), cube faces (90 degrees) and
        // the HUD's 3D (another field of view) keep their own cameras.
        int same = 0;
        if (C.main_V_ok) {
            same = 1;
            for (int k = 0; k < 12 && same; k++) same = fabs(b[k] - C.main_V[k]) <= 1e-3 * fmax(1.0, fabs(C.main_V[k]));
        }
        if (!same && C.main_P_ok && P[14] != 0 && P[15] == 0)
            for (int i = 0; i < 2 && !same; i++) {
                const double *Q = i ? GAME_P : C.main_P;
                same = fabs(P[0] - Q[0]) <= 1e-3 * fabs(Q[0]) && fabs(P[5] - Q[5]) <= 1e-3 * fabs(Q[5]);
            }
        if (!same) {
            C.n_left++;
            goto out;
        }
        C.n_other++;
        memcpy(b + 11 * 4, from + 11 * 16, sizeof b - 11 * 16);
    } else {
        for (int k = 0; k < 12; k++) C.main_V[k] = b[k];
        memcpy(C.main_P, P, sizeof P);
        C.main_V_ok = C.main_P_ok = 1;

        C.n_main++;
        if (!C.frozen) learn(b);
        extern int vr_cam_scan_on(void);
        static int dumped;   // MKW_VR_CAMSCAN: the game's block, once
        static int dump_at = -1;   // MKW_VR_CAMDUMP=N: the same, at the Nth main block, with no scan
        if (dump_at < 0) dump_at = cfg_get("MKW_VR_CAMDUMP") ? atoi(cfg_get("MKW_VR_CAMDUMP")) : 0;
        if (!dumped && (vr_cam_scan_on() || (dump_at > 0 && C.n_main >= (uint64_t)dump_at))) {
            dumped = 1;
            for (int r = 0; r < 40; r++)
                rt_log("vr: camscan camera row %2d: %12.5f %12.5f %12.5f %12.5f", r, b[r * 4], b[r * 4 + 1], b[r * 4 + 2], b[r * 4 + 3]);
        }
    }
    raw_view(b, 21);   // the previous view: the last frame's head centre
    if (!C.have && !choose_eye(b)) goto out;
    C.eye_fov[C.cur.eye & 1] = C.cur.fov, C.eye_fov_ok[C.cur.eye & 1] = 1;
    if (is_main && !is_eye_proj(P)) {
        if (!C.game_P_ok || fabs(C.game_P[0] - P[0]) > 1e-4 * fabs(P[0]) || fabs(C.game_P[6] - P[6]) > 1e-4)
            rt_log("vr: the game's projection %.5f %.5f %.5f %.5f (x, y scale and shift)", P[0], P[5], P[2], P[6]);
        memcpy(C.game_P, P, sizeof C.game_P), C.game_P_ok = 1;
    }
    double Pn[16];
    projection(P, C.cur.fov, Pn);   // the eye's field of view with this pass's own depth rows
    Mats m;
    eye_mats(b, Pn, &m);
    if (is_main) {
        C.main_new = m, C.main_new_ok = 1;
        double V[16];
        Mats g;
        for (int k = 0; k < 16; k++) V[k] = k < 12 ? C.main_V[k] : (k == 15);
        mats_from(V, GAME_P, &g);
        C.lit_ok = g.ok[K_IP] && m.ok[K_IP];
        if (C.lit_ok) {
            memcpy(C.lit_ip_game, g.m[K_IP], sizeof C.lit_ip_game), memcpy(C.lit_ip_eye, m.m[K_IP], sizeof C.lit_ip_eye);
            for (int k = 0; k < 4; k++) C.lit_key[k] = (float)g.m[K_IP][k];
            C.lit_p00 = (float)GAME_P[0], C.lit_p11 = (float)GAME_P[5];
            __atomic_store_n(&C.lit_key_ok, 1, __ATOMIC_RELEASE);
        }
        C.lit_pos_ok = 0;
        if (C.orig_ok && m.ok[K_POS]) {   // the game camera's position (before the head) and the eye's
            Mats o;
            for (int k = 0; k < 12; k++) V[k] = C.orig_V[k];
            mats_from(V, P, &o);
            if (o.ok[K_POS]) {
                for (int k = 0; k < 3; k++) C.lit_pre[k] = o.m[K_POS][k], C.lit_eye[k] = m.m[K_POS][k];
                C.lit_pos_ok = 1;
            }
        }
    }
    write_camera(b, ROWS, &m, C.cur.fov);
    block_proj_fix(b, ROWS, P, Pn);
    if (is_main) ep_publish();
    if (is_main && npend) pend_flush();
    memcpy(map, b, sizeof b);
    if (host) memcpy(host, b, sizeof b);
    C.patched++;
out:
    plat_mutex_unlock(&C.lock);
}

// A 4-row window whose x, y and w rows are the projection's (its depth row its own): the effects' projection.
static int proj_xyw_eq(const float *b, int row, const double P[16]) {
    static const int rr[3] = {0, 1, 3};
    for (int i = 0; i < 3; i++)
        for (int k = 0; k < 4; k++) {
            double want = P[rr[i] * 4 + k];
            if (fabs(b[(row + rr[i]) * 4 + k] - want) > 1e-3 * fmax(1.0, fabs(want))) return 0;
        }
    return fabs(b[(row + 2) * 4 + 2]) > 1e-9 || fabs(b[(row + 2) * 4 + 3]) > 1e-9;
}

static void fx_learn(const float *b) {
    double V[16], P[16];
    // race frames: the effects' view is made from the game's own view, before the head went in (vr_cam_cpu_view)
    for (int k = 0; k < 16; k++) V[k] = k < 12 ? (C.orig_ok ? C.orig_V[k] : C.main_V[k]) : (k == 15);
    memcpy(P, GAME_P, sizeof P);
    int prow = -1;
    for (int r = 0; r + 4 <= FX_ROWS && prow < 0; r++)
        if (proj_xyw_eq(b, r, GAME_P)) prow = r;
    if (prow >= 0) {
        F.p_hits[prow]++;
        rows_of(b, prow, 4, P);   // its own depth rows
    }
    Mats M;
    mats_from(V, P, &M);
    F.samples++;
    for (int row = 0; row < FX_ROWS; row++)
        for (int k = 0; k < K_KINDS; k++) {
            if (!M.ok[k] || k == K_PVP || k == K_IPVP || k == K_PV3 || k == K_PP || row + kind_rows[k] > FX_ROWS) continue;
            if (k == K_POS) {
                if (pos_eq(b, row, M.m[k])) F.hits[row][k][0]++;
                continue;
            }
            for (int t = 0; t < 2; t++)
                if (near_eq(b, row, kind_rows[k], M.m[k], t)) F.hits[row][k][t]++;
        }
    if (++F.learn < LEARN_FRAMES) return;
    unsigned need = F.samples / 2 + 1;   // (other views share the size: the HUD's effects)
    for (int r = 0; r < FX_ROWS; r++)
        if (F.p_hits[r] >= need) F.p_row = r;
    F.nslots = 0;
    // the 4-row matrices first, then the 3-row ones and positions, none overlapping
    static const int order[] = {K_VP, K_IVP, K_P, K_IP, K_V3, K_IV3, K_POS};
    for (unsigned oi = 0; oi < sizeof order / sizeof *order; oi++) {
        int k = order[oi];
        for (int row = 0; row < FX_ROWS; row++)
            for (int t = 0; t < 2; t++) {
                unsigned h = F.hits[row][k][t];
                if (k == K_P && row == F.p_row) h = need;   // its own depth rows: matched by x, y and w
                if (h < need) continue;
                int dup = 0;
                for (int s2 = 0; s2 < F.nslots; s2++) {
                    int lo = F.slots[s2].row, hi = lo + kind_rows[F.slots[s2].kind];
                    if (row < hi && row + kind_rows[k] > lo) dup = 1;
                }
                if (dup || F.nslots == MAX_SLOTS) continue;
                F.slots[F.nslots++] = (Slot){row, (Kind)k, t};
                rt_log("vr: effects view row %d holds the %s%s", row, kind_name[k], t ? " (transposed)" : "");
            }
    }
    // a view or view-projection is what tells the main camera's copies from the others': without one nothing is
    // rewritten (each copy counted as another camera's, under the camera's lock), so it is learnt again, as with none
    int checkable = 0;
    for (int s2 = 0; s2 < F.nslots; s2++) checkable |= F.slots[s2].kind == K_V3 || F.slots[s2].kind == K_VP;
    if (!checkable) F.nslots = 0;
    F.frozen = 1;
    rt_log("vr: effects view: %d slots rewritten per eye (projection at row %d), learnt from %u copies", F.nslots,
           F.p_row, F.samples);
}

// Returns 0 when the block is to be looked at again at its next binding (the frame's main view not met yet, or the
// slots still being learnt), else 1: the replay looks at a block once per snapshot (vk_temporal.c vr_copy_memo).
int vr_cam_patch_fx(uint64_t size, uint32_t pass_w, uint32_t pass_h, uint8_t *map, uint8_t *host, uint64_t serial);
int vr_cam_patch_fx(uint64_t size, uint32_t pass_w, uint32_t pass_h, uint8_t *map, uint8_t *host, uint64_t serial) {
    (void)pass_w, (void)pass_h;
    if (size < 0x250 || size > 0x300 || !vr_cfg.stereo || !vr_xr.running) return 0;
    // learnt again and still nothing to rewrite: the generic copies (vr_cam_patch_any) take these views
    if (__atomic_load_n(&F.frozen, __ATOMIC_RELAXED) && !F.nslots && F.relearnt) return 1;
    int ret = 1;
    plat_mutex_lock(&C.lock);
    if (!C.main_V_ok || !C.main_P_ok || !C.have) { ret = 0; goto out; }   // the main view comes first in a frame
    {
        uint64_t h = ((uint64_t)(uintptr_t)map >> 4) * 0x9E3779B97F4A7C15ull ^ serial * 0xC2B2AE3D27D4EB4Full ^ 0x5bd1e995;
        unsigned i = (unsigned)(h >> 52) & 4095, probes = 0;
        for (; probes < 64; probes++, i = (i + 1) & 4095) {
            if (C.done[i].gen != C.gen + 1) break;
            if (C.done[i].serial == serial && C.done[i].map == map) goto out;
        }
        if (probes < 64) C.done[i].serial = serial, C.done[i].map = map, C.done[i].gen = C.gen + 1, C.ndone++;
    }
    float b[FX_ROWS * 4];
    memcpy(b, host ? host : map, sizeof b);
    if (F.frozen && !F.nslots && C.orig_ok && !F.relearnt) {   // learnt from views it could not match: again
        F.relearnt = 1, F.frozen = 0, F.learn = 0, F.samples = 0, F.p_row = -1;
        memset(F.hits, 0, sizeof F.hits), memset(F.p_hits, 0, sizeof F.p_hits);
    }
    if (!F.frozen) {
        fx_learn(b);
        ret = 0;
        goto out;
    }
    // its own projection (depth rows) and the check that it is the main view's camera: its view or view-projection
    double V[16], P[16];
    for (int k = 0; k < 16; k++) V[k] = k < 12 ? C.main_V[k] : (k == 15);
    memcpy(P, GAME_P, sizeof P);
    if (F.p_row >= 0) {
        if (!proj_xyw_eq(b, F.p_row, GAME_P)) { F.other++; goto out; }
        rows_of(b, F.p_row, 4, P);
    }
    Mats g;
    mats_from(V, P, &g);
    int checked = 0, same = 1;
    for (int s2 = 0; s2 < F.nslots && same; s2++) {
        const Slot *sl = &F.slots[s2];
        if (sl->kind != K_V3 && sl->kind != K_VP) continue;
        checked = 1;
        same = near_eq(b, sl->row, kind_rows[sl->kind], g.m[sl->kind], sl->transposed);
    }
    int pre = 0;
    if ((!checked || !same) && C.orig_ok) {   // made from the game's own view, before the head (race frames)
        for (int k = 0; k < 12; k++) V[k] = C.orig_V[k];
        mats_from(V, P, &g);
        same = 1;
        for (int s2 = 0; s2 < F.nslots && same; s2++) {
            const Slot *sl = &F.slots[s2];
            if (sl->kind != K_V3 && sl->kind != K_VP) continue;
            same = near_eq(b, sl->row, kind_rows[sl->kind], g.m[sl->kind], sl->transposed);
        }
        pre = same;
    }
    if (!checked || !same) { F.other++; goto out; }
    double Vn[16], Pn[16];
    if (pre)
        for (int k = 0; k < 16; k++) Vn[k] = k < 12 ? C.main_V[k] : (k == 15);
    else mul4(C.E, V, Vn);
    projection(P, C.cur.fov, Pn);
    Mats m;
    mats_from(Vn, Pn, &m);
    for (int s2 = 0; s2 < F.nslots; s2++) write_slot(b, &F.slots[s2], &m);
    memcpy(map, b, sizeof b);
    if (host) memcpy(host, b, sizeof b);
    F.patched++;
out:
    plat_mutex_unlock(&C.lock);
    return ret;
}

// Other copies of the camera: the lighting, shadow and screen-space passes (compute dispatches, fragment stages) bind
// blocks of their own that start with the main view's rows (MKW_VR_CAMSCAN found a 0x100 copy at a compute binding
// and copies at fragment bindings, never rewritten, so the shadows were drawn for the game camera, not the eye).
// Any bound block whose first three rows are this frame's view is searched, and each window that holds one of the
// view's matrices (as they are, or transposed; a projection with its own depth rows too) gets the eye's.
static struct {
    struct { uint64_t serial; uint8_t *map; uint64_t gen; } done[16384];
    uint64_t patched, windows, full;
    int logged;
} G;

static int write_win(float *b, int row, int n, const double *m, int t) {
    for (int r = 0; r < n; r++)
        for (int k = 0; k < 4; k++) b[(row + r) * 4 + k] = (float)(t ? m[k * 4 + r] : m[r * 4 + k]);
    return n;
}

// The game's projection (x, y and w rows; its own depth rows) or its inverse in a block that does not start with the
// view: the sky's and the lighting's passes (MKW_VR_CAMSCAN: a 0x80 block's row 4, a 0x100 block's row 10, the
// 0x1000 lighting blocks' rows 33-36 inverse). Lock-free: whether any row may hold one (C.lit_*: the game's, kept
// across frames, as its field of view changes rarely).
// The rows that held one, by block size: every row is searched over the first race frames, then only these.
#define PJ_LEARN 240
#define PJ_MAX 64
static struct { uint32_t size; uint16_t row; int16_t off; int8_t off_sign, kind; } pj[PJ_MAX];   // off: a shift's cell, or -1

// The inverse projection without its shift, which is kept in another cell (the 0x1000 lighting blocks' rows 33-34, the
// shift in row 62's w): x and y rows (1 / P00, 0, 0, 0), (0, 1 / P11, 0, 0). The sky's and the lights' rays are made
// from these with the game's field of view: left so, they turned with the head at the wrong rate (the sky drawn 15%
// too small, and moved 0.18 of the half height) and the shadows slid as the head turned.
// Its shape, whatever the field of view (the game's changes as the camera zooms, at the start and with speed, and the
// blocks need not agree with the main block's to the last digit): the four rows (a, 0, 0, 0), (0, c, 0, 0),
// (0, 0, 0, -1), (0, 0, z, w), a / c the picture's aspect.
static int centred_shape(const float *w, float p00, float p11) {
    if (p00 == 0 || p11 == 0 || !(w[0] > 0.05f && w[5] > 0.05f && w[0] < 50 && w[5] < 50)) return 0;
    static const int zero[] = {1, 2, 4, 6, 8, 9, 10, 12, 13};   // (3 and 7: the shift, when the block keeps it inline)
    for (int i = 0; i < 9; i++)
        if (fabsf(w[zero[i]]) > 1e-5f) return 0;
    if (fabsf(w[3]) > 2 || fabsf(w[7]) > 2) return 0;
    float aspect = p11 / p00;
    return fabsf(w[11] + 1) < 1e-3f && fabsf(w[0] / w[5] - aspect) <= 2e-3f * aspect;
}

static int centred_inv(const float *w, float p00, float p11) {
    if (p00 == 0 || p11 == 0) return 0;
    float a = 1 / p00, c = 1 / p11;
    // w[3], w[7]: the shift, 0 or kept inline (P02 / P00, P12 / P11)
    return fabsf(w[0] - a) <= 1e-3f * fabsf(a) && fabsf(w[1]) < 1e-5f && fabsf(w[2]) < 1e-5f && fabsf(w[3]) < 2 &&
           fabsf(w[4]) < 1e-5f && fabsf(w[5] - c) <= 1e-3f * fabsf(c) && fabsf(w[6]) < 1e-5f && fabsf(w[7]) < 2 &&
           ((fabsf(w[3]) < 1e-5f && fabsf(w[7]) < 1e-5f) ||   // with a shift: the whole inverse's shape too
            (fabsf(w[11] + 1) < 1e-3f && fabsf(w[8]) < 1e-5f && fabsf(w[9]) < 1e-5f && fabsf(w[10]) < 1e-5f));
}
static volatile int npj;

static int proj_cand(const float *w) {
    return centred_inv(w, C.lit_p00, C.lit_p11) || (fabsf(w[0] - C.lit_p00) <= 1e-3f * fabsf(C.lit_p00) && fabsf(w[1]) < 1e-4f && fabsf(w[3]) < 1e-4f) ||
           (fabsf(w[0] - C.lit_key[0]) <= 1e-3f * fmaxf(1.0f, fabsf(C.lit_key[0])) &&
            fabsf(w[1] - C.lit_key[1]) <= 1e-3f * fmaxf(1.0f, fabsf(C.lit_key[1])));
}

static int proj_rows(uint64_t size, const float *b) {
    if (!__atomic_load_n(&C.lit_key_ok, __ATOMIC_ACQUIRE)) return 0;
    int rows = (int)((size > 0x1000 ? 0x1000 : size) / 16);
    if (K.matched > PJ_LEARN) {
        int n = __atomic_load_n(&npj, __ATOMIC_ACQUIRE);
        for (int i = 0; i < n; i++)
            if (pj[i].size == (uint32_t)size && pj[i].row + 4 <= rows &&
                (proj_cand(b + pj[i].row * 4) || (pj[i].kind >= 2 && centred_shape(b + pj[i].row * 4, C.lit_p00, C.lit_p11))))
                return 1;
        return 0;
    }
    for (int r = 0; r + 4 <= rows; r++) {
        const float *w = b + r * 4;
        if (centred_inv(w, C.lit_p00, C.lit_p11)) return 1;
        if (fabsf(w[0] - C.lit_p00) <= 1e-3f * fabsf(C.lit_p00) && fabsf(w[1]) < 1e-4f && fabsf(w[3]) < 1e-4f) return 1;
        if (fabsf(w[0] - C.lit_key[0]) <= 1e-3f * fmaxf(1.0f, fabsf(C.lit_key[0])) &&
            fabsf(w[1] - C.lit_key[1]) <= 1e-3f * fmaxf(1.0f, fabsf(C.lit_key[1])))
            return 1;
    }
    return 0;
}

// Under the eye of this frame: those windows the eye's. 0 when the eye is not chosen yet (the block is tried again).
// This frame's eye for the projection patches without C.lock (thousands of blocks a frame on the replay's threads):
// written under C.lock with a sequence count (odd while it changes), read as a copy when the count held.
typedef struct { XrFovf fov; double P[16], ipg[16], ipe[16]; int lit; } EyePub;
static struct { volatile uint64_t seq; uint64_t gen; int have, last_ok; EyePub e; } EP;

static void ep_publish(void) {   // under C.lock
    __atomic_add_fetch(&EP.seq, 1, __ATOMIC_ACQ_REL);
    EP.gen = C.gen, EP.have = C.have && C.cpu_frame;
    EP.e.fov = C.cur.fov, EP.e.lit = C.lit_ok;
    if (EP.have && C.lit_ok && vr_symmetric()) EP.last_ok = 1;
    memcpy(EP.e.P, GAME_P, sizeof EP.e.P), memcpy(EP.e.ipg, C.lit_ip_game, sizeof EP.e.ipg);
    memcpy(EP.e.ipe, C.lit_ip_eye, sizeof EP.e.ipe);
    __atomic_add_fetch(&EP.seq, 1, __ATOMIC_ACQ_REL);
}

// The eye last published with its lighting matrices, whatever its frame (a copy while the count held).
static int ep_read_last(EyePub *out) {
    uint64_t s1 = __atomic_load_n(&EP.seq, __ATOMIC_ACQUIRE);
    if (s1 & 1) return 0;
    *out = EP.e;
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    return __atomic_load_n(&EP.seq, __ATOMIC_ACQUIRE) == s1;
}

static int ep_read(EyePub *out) {
    uint64_t s1 = __atomic_load_n(&EP.seq, __ATOMIC_ACQUIRE);
    if (s1 & 1) return 0;
    int ok = EP.have && EP.gen == __atomic_load_n(&C.gen, __ATOMIC_ACQUIRE);
    *out = EP.e;
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    return ok && __atomic_load_n(&EP.seq, __ATOMIC_ACQUIRE) == s1;
}

// Blocks met before this frame's eye was chosen (the sky's small pass comes before the scene camera): patched then.
#define PJ_PENDING 512
static struct { uint8_t *map, *host; uint64_t size, gen; } pend[PJ_PENDING];
static int npend;

static int patch_proj_locked(uint64_t size, uint8_t *map, uint8_t *host);

static int patch_proj_with(uint64_t size, uint8_t *map, uint8_t *host, const EyePub *e, int learning);

static int patch_proj(uint64_t size, uint8_t *map, uint8_t *host) {
    EyePub e;
    if (K.matched > PJ_LEARN && ep_read(&e) && e.lit) return patch_proj_with(size, map, host, &e, 0);
    // after the race's first frames, the last frame's eye: these windows take only its field of view, the same for both
    // eyes with the centred pictures (MKW_VR_SYMMETRIC), and the main view of this frame may come after them or not at
    // all before the replay draws them (the seal clears it): waiting left them the game's, one block in nine
    if (K.matched > PJ_LEARN && EP.last_ok && ep_read_last(&e) && e.lit) return patch_proj_with(size, map, host, &e, 0);
    plat_mutex_lock(&C.lock);
    int done = 1;
    if (!C.have || !C.cpu_frame) {
        if (npend < PJ_PENDING) pend[npend++] = (typeof(pend[0])){map, host, size, C.gen};
    } else done = patch_proj_locked(size, map, host);
    plat_mutex_unlock(&C.lock);
    return done;
}

// Under C.lock, once the eye is chosen: the blocks that waited for it in this frame.
static void pend_flush(void) {
    int n = npend;
    npend = 0;
    for (int i = 0; i < n; i++)
        if (pend[i].gen == C.gen && !patch_proj_locked(pend[i].size, pend[i].map, pend[i].host) && npend < PJ_PENDING)
            pend[npend++] = pend[i];   // its inverse projection waits for the main view
}

static int patch_proj_with(uint64_t size, uint8_t *map, uint8_t *host, const EyePub *e, int learning) {
    int done = 1;
    {
        int rows = (int)((size > 0x1000 ? 0x1000 : size) / 16), changed = 0;
        float *b = (float *)host;
        int learnt = !learning, n = __atomic_load_n(&npj, __ATOMIC_ACQUIRE), li = 0;
        for (int r = 0; r + 4 <= rows; r++) {
            if (learnt) {   // only the learnt rows of this size
                while (li < n && pj[li].size != (uint32_t)size) li++;
                if (li >= n) break;
                r = pj[li++].row;
                if (r + 4 > rows) continue;
            }
            int hit = proj_xyw_eq(b, r, e->P) ? 1 : near_eq(b, r, 4, e->ipg, 0) ? 2
                    : centred_inv(b + r * 4, (float)e->P[0], (float)e->P[5]) ? 3 : 0;
            int off = -1, off_sign = 0;
            if (learnt && !hit && pj[li - 1].kind >= 2 && centred_shape(b + r * 4, (float)e->P[0], (float)e->P[5])) hit = 3;
            if (learnt && hit == 3) off = pj[li - 1].off, off_sign = pj[li - 1].off_sign;
            if (hit && learning) {   // learnt: this size and row
                int n = npj, have = 0;
                for (int i = 0; i < n && !have; i++)
                    if (pj[i].size == (uint32_t)size && pj[i].row == r) have = 1, off = pj[i].off, off_sign = pj[i].off_sign;
                if (!have && n < PJ_MAX) {
                    if (hit == 3 && fabs(e->P[6]) > 1e-3) {   // the shift: the one cell of the block that holds -P12 (or P12)
                        int nf = 0, at = -1, sg = 0;
                        for (int k = 0; k < rows * 4; k++)
                            for (int s = -1; s <= 1; s += 2)
                                if (fabs(b[k] - s * e->P[6]) <= 1e-3) nf++, at = k, sg = s;
                        if (nf == 1) off = at, off_sign = sg;
                        rt_log("vr: the game's shift %.5f in blocks of 0x%llx bytes: %d cells (row %d %c, %.5f)", e->P[6],
                               (unsigned long long)size, nf, at / 4, "xyzw"[at < 0 ? 0 : at % 4], at < 0 ? 0.0 : b[at]);
                    }
                    pj[n].size = (uint32_t)size, pj[n].row = (uint16_t)r, pj[n].off = (int16_t)off, pj[n].off_sign = (int8_t)off_sign, pj[n].kind = (int8_t)hit;
                    __atomic_store_n(&npj, n + 1, __ATOMIC_RELEASE);
                    rt_log("vr: the game's %s in blocks of 0x%llx bytes at row %d",
                           hit == 1 ? "projection" : hit == 2 ? "inverse projection" : "inverse projection without its shift",
                           (unsigned long long)size, r);
                }
            }
            if (hit == 1) {   // the projection, its own depth rows
                double Po[16], Pn[16];
                rows_of(b, r, 4, Po);
                projection(Po, e->fov, Pn);
                write_win(b, r, 4, Pn, 0);
                memcpy(map + r * 16, b + r * 4, 64);   // only the window: the arena is write-combined
                changed++, r += 3;
            } else if (hit == 2) {   // its inverse: the eye's, once the main view came
                if (!e->lit) {
                    done = 0;
                    continue;
                }
                write_win(b, r, 4, e->ipe, 0);
                memcpy(map + r * 16, b + r * 4, 64);
                changed++, r += 3;
            } else if (hit == 3) {   // the eye's field of view; its shift (0 for a centred eye) in its own cell
                double Pn[16];
                projection(e->P, e->fov, Pn);
                b[r * 4] = (float)(1 / Pn[0]), b[r * 4 + 5] = (float)(1 / Pn[5]);
                // a shift kept inline (the camera's move before the countdown shifts the game's by -0.18): the eye's
                if (fabsf(b[r * 4 + 3]) > 1e-5f) b[r * 4 + 3] = (float)(Pn[2] / Pn[0]);
                if (fabsf(b[r * 4 + 7]) > 1e-5f) b[r * 4 + 7] = (float)(Pn[6] / Pn[5]);
                memcpy(map + r * 16, b + r * 4, 32);
                if (off >= 0 && off < rows * 4) {
                    b[off] = fabs(e->P[6]) > 1e-6 ? (float)(b[off] * Pn[6] / e->P[6]) : (float)(off_sign * Pn[6]);
                    memcpy(map + (off & ~3) * 4, b + (off & ~3), 16);
                }
                changed++, r += 1;
            }
        }
        if (changed) {
            if (!__atomic_fetch_add(&C.lit_patched, 1, __ATOMIC_RELAXED))
                rt_log("vr: a block with the game's projection (0x%llx bytes, %d windows): the eye's", (unsigned long long)size, changed);
        }
    }
    return done;
}

static int patch_proj_locked(uint64_t size, uint8_t *map, uint8_t *host) {
    EyePub e = {.fov = C.cur.fov, .lit = C.lit_ok};
    memcpy(e.P, GAME_P, sizeof e.P), memcpy(e.ipg, C.lit_ip_game, sizeof e.ipg), memcpy(e.ipe, C.lit_ip_eye, sizeof e.ipe);
    return patch_proj_with(size, map, host, &e, K.matched <= PJ_LEARN);
}

int vr_cam_patch_any(uint64_t size, uint8_t *map, uint8_t *host, uint64_t serial);
// A screen-space pass's frustum (a compute pass at a quarter of the picture, 0x300 bytes, MKW_VR_CAMSCAN with the
// pictures, 05/12/2026): row 3 the half-angle tangents and the vertical FOV, rows 18-21 the near corners' rays and 22-25
// the far ones (the game's vertical shift in them: -0.18 after the start's animation), row 26 the pixel-to-ray scale and
// offset, row 27 the aspect and P00, P11. Its rows 10-17 (projection and inverse) are rewritten with the others, but
// these were the game camera's: the pass rebuilt positions from the eye's depth with the game's rays, so the karts'
// shadows sat off by an amount that changed with where the head looked. Told by its own numbers agreeing (row 27 the
// inverse of row 3's tangents), so with no frame's camera; the eye's field of view (the last published) for them.
static int frustum_block(uint64_t size, uint8_t *map, uint8_t *host) {
    if (size != 0x300) return 0;
    float tmp[0x300 / 4], *b = (float *)host;
    if (!b) {   // no host copy yet (the first submission of a block): from the mapping, first its 4th row only
        memcpy(tmp + 12, map + 48, 16);
        if (!(tmp[12] > 0.2f && tmp[12] < 20 && tmp[13] > 0.1f && tmp[13] < 20) || fabsf(tmp[15] - 1) > 1e-6f) return 0;
        memcpy(tmp, map, sizeof tmp);
        b = tmp;
    }
    float a = b[12], t = b[13];
    if (!(a > 0.2f && a < 20 && t > 0.1f && t < 20) || fabsf(b[15] - 1) > 1e-6f) return 0;
    if (fabsf(b[109] * a - 1) > 1e-3f || fabsf(b[110] * t - 1) > 1e-3f || fabsf(b[108] - t / a) > 1e-3f) return 0;
    if (fabsf(fabsf(b[18 * 4]) - a) > 1e-3f * a || fabsf(b[18 * 4 + 2] + 1) > 1e-4f) return 0;   // a corner's ray
    EyePub e;
    if (!EP.last_ok || !ep_read_last(&e)) return 0;
    double l = tan(e.fov.angleLeft), r = tan(e.fov.angleRight), d = tan(e.fov.angleDown), u = tan(e.fov.angleUp);
    double ea = (r - l) / 2, et = (u - d) / 2;
    if (fabs(ea - a) < 1e-4 * a && fabs(et - t) < 1e-4 * t) return 0;   // the eye's already
    b[12] = (float)ea, b[13] = (float)et, b[14] = (float)(e.fov.angleUp - e.fov.angleDown);
    for (int k = 0; k < 8; k++) {   // the corners: their side's tangent, near (z -1) and far (z -far)
        float *w = b + (18 + k) * 4, z = -w[2];
        if (!(z > 0)) continue;
        w[0] = (float)((w[0] < 0 ? l : r) * z), w[1] = (float)((w[1] < 0 ? d : u) * z);
    }
    b[26 * 4] = (float)(b[26 * 4] / a * ea), b[26 * 4 + 1] = (float)(b[26 * 4 + 1] / t * et);
    b[26 * 4 + 2] = (float)(b[26 * 4 + 2] / a * ea), b[26 * 4 + 3] = (float)(b[26 * 4 + 3] / t * et);
    b[108] = (float)(et / ea), b[109] = (float)(1 / ea), b[110] = (float)(1 / et);
    memcpy(map + 3 * 16, b + 3 * 4, 16);
    memcpy(map + 18 * 16, b + 18 * 4, 10 * 16);
    static int told;
    if (!told++) rt_log("vr: a screen-space pass's frustum (0x300 bytes, tangents %.4f %.4f): the eye's (%.4f %.4f)", a, t, ea, et);
    return 1;
}

// A copy of the scene camera block met when this frame's view is no longer known (the lighting's replay after the
// seal: its projection rows are patched as a projection only): rows 16-17 (P00; 1/P00, 1/P11, the field of view, P11)
// are what the screen-space passes rebuild positions from depth with, the shadows' lookup among them. Left as the
// game's (its wider field of view) the kart shadows drifted outward with the head turned: the eye's. Known by their
// own numbers: the tangents the inverses of P00 and P11, row 15's aspect their ratio.
static int cam_params_block(uint64_t size, uint8_t *map, uint8_t *host) {
    if (size < 18 * 16) return 0;
    float q[12];   // rows 15-17
    memcpy(q, (host ? host : map) + 15 * 16, sizeof q);
    float asp = q[2], p00 = q[7], *t = q + 8;
    if (!(p00 > 0.05f && p00 < 5) || fabsf(t[0] * p00 - 1) > 1e-3f || fabsf(asp * q[3] - 1) > 1e-3f ||
        fabsf(t[3] - p00 * asp) > 1e-3f * t[3] || fabsf(t[1] * t[3] - 1) > 1e-3f)
        return 0;
    double gp00 = GAME_P[0], gp11 = GAME_P[5];   // (read without the lock: a stale value only misses a frame)
    if (fabs(p00 - gp00) > 1e-3 * gp00 || fabs(t[3] - gp11) > 1e-3 * gp11) return 0;   // the game camera's, not a probe's
    EyePub e;
    if (!EP.last_ok || !ep_read_last(&e)) return 0;
    double l = tan(e.fov.angleLeft), r = tan(e.fov.angleRight), d = tan(e.fov.angleDown), u = tan(e.fov.angleUp);
    double ea = (r - l) / 2, et = (u - d) / 2;
    float row16w = (float)(1 / ea), row17[4] = {(float)ea, (float)et, e.fov.angleUp - e.fov.angleDown, (float)(1 / et)};
    for (int k = 0; k < 2; k++) {
        uint8_t *m = k ? map : host;
        if (m) memcpy(m + 16 * 16 + 12, &row16w, 4), memcpy(m + 17 * 16, row17, 16);
    }
    static int told;
    if (!told++) rt_log("vr: a camera copy's depth rebuild (rows 16-17, tangents %.4f %.4f): the eye's (%.4f %.4f)", t[0], t[1], ea, et);
    return 1;
}

// The scene passes' 0x300 block: row 40 the game's shift and half-angle tangents (P02 / P00, P12 / P11, 1 / P00,
// 1 / P11), what their shaders rebuild view rays from the screen with. The eye's.
static int scene_tan_row(uint64_t size, uint8_t *map, uint8_t *host) {
    if (size != 0x300) return 0;
    float w[4];
    memcpy(w, (host ? host : map) + 40 * 16, sizeof w);
    double g0 = GAME_P[0], g5 = GAME_P[5], g2 = GAME_P[2], g6 = GAME_P[6];   // (without the lock: a frame late at worst)
    if (g0 == 0 || g5 == 0 || fabs(w[2] - 1 / g0) > 1e-3 / g0 || fabs(w[3] - 1 / g5) > 1e-3 / g5 ||
        fabs(w[0] - g2 / g0) > 1e-3 || fabs(w[1] - g6 / g5) > 1e-3)
        return 0;
    EyePub e;
    if (!EP.last_ok || !ep_read_last(&e)) return 0;
    double P[16] = {g0, 0, g2, 0, 0, g5, g6, 0}, Pn[16];
    projection(P, e.fov, Pn);
    float n[4] = {(float)(Pn[2] / Pn[0]), (float)(Pn[6] / Pn[5]), (float)(1 / Pn[0]), (float)(1 / Pn[5])};
    for (int k = 0; k < 2; k++) {
        uint8_t *m = k ? map : host;
        if (m) memcpy(m + 40 * 16, n, sizeof n);
    }
    static int told;
    if (!told++) rt_log("vr: the scene passes' rays (0x300 bytes, row 40: %.4f %.4f %.4f %.4f): the eye's (%.4f %.4f %.4f %.4f)",
                        w[0], w[1], w[2], w[3], n[0], n[1], n[2], n[3]);
    return 1;
}

// Native stereo: a block holding the head centre's view or starting with its inverse that the frame's main view did not
// claim. The screen-space shadows' compute pass (a quarter of the picture, 0x300 bytes: the view at rows 4 and 28, its
// inverse at 7), the deferred lighting's full-screen passes (another 0x300 block: the inverse view at rows 30-32, the
// camera's position at 33, the shadow cascades from view space at rows 0-11, ns_turn) and the lighting's 0x1000 blocks
// (the inverse view at row 0, the camera's position at rows 26 and 43) run after the frame's seal, when its view is no
// longer known, and the 0x300 blocks do not start with the view: their views stayed the head centre's in both eyes, so
// each picture's shadows were cast from the middle of the head, at the same place on the screen in both, seen far under
// the ground (MKW_VR_IPD_SCALE=1000: the kart moved between the eyes, its shadow did not; the kart's own shadow is the
// deferred lighting's cascades, 06/12/2026). Found by the CPU's recent views instead (K.ring, which keep each eye's
// turn from the centre): their view, inverse view and position the replayed eye's.
static int ns_row(uint64_t size) { return size == 0x300 ? 4 : 0; }   // the row the view starts (or its inverse)
// (the translation within the eyes' distance of the centre's: the game's GPU copies of the camera block come back to
// guest memory already turned for the eye drawn, so a later snapshot holds the left eye's view, which the right eye's
// run then kept)
static int ns_ring_of(const float *r0, int *inv) {
    float eye = K.ipd * vr_cfg.ipd_scale * vr_cfg.units_per_meter * 1.5f;
    for (int back = 0; back < CPU_RING; back++) {
        int i = (int)((K.n + CPU_RING - 1 - back) % CPU_RING);
        if (!K.ring[i].native) continue;
        for (int w = 0; w < 2; w++) {
            const float *q = w ? K.ring[i].IV0 : K.ring[i].V;
            int same = 1;
            for (int k = 0; k < 3 && same; k++) same = fabsf(r0[k] - q[k]) <= 1e-4f;
            if (same) same = fabsf(r0[3] - q[3]) <= 1e-4f * fmaxf(1.0f, fabsf(q[3])) + eye;
            if (same) return *inv = w, i;
        }
    }
    return -1;
}
static void ns_turn(uint64_t size, uint8_t *map, uint8_t *host, int ci, int inv, int at) {
    static float b[0x1000 / 4];
    uint64_t n = (size > sizeof b ? sizeof b : size) & ~(uint64_t)15;
    int rows = (int)(n / 16), pe = pass_eye;
    if (pe != 0 && pe != 1) return;
    plat_mutex_lock(&C.lock);
    memcpy(b, host ? host : map, n);
    float r0[4];
    memcpy(r0, b + at * 4, sizeof r0);
    int inv2, c2 = ns_ring_of(r0, &inv2);   // again under the lock (the ring moves on)
    if (c2 != ci || inv2 != inv) goto out;
    {
        double V[16], Vn[16], Pn[16];
        for (int k = 0; k < 16; k++) V[k] = k < 12 ? K.ring[ci].V[k] : (k == 15);
        mul4(K.ring[ci].rel[pe], V, Vn);
        projection(GAME_P, K.ring[ci].recs[pe].fov, Pn);
        Mats g, m;
        mats_from(V, GAME_P, &g);
        mats_from(Vn, Pn, &m);
        static const int kinds[] = {K_V3, K_IV3, K_VP, K_IVP};
        int changed = 0;
        float iv_in[12];   // (the lighting block's inverse view as it came: the cascades below were made with it)
        if (at == 30) memcpy(iv_in, b + 30 * 4, sizeof iv_in);
        for (int row = 0; row < rows; row++) {
            int adv = 0;
            for (unsigned ki = 0; ki < sizeof kinds / sizeof *kinds && !adv; ki++) {
                int k = kinds[ki], nr = kind_rows[k];
                if (row + nr > rows || !g.ok[k] || !m.ok[k]) continue;
                for (int t = 0; t < 2 && !adv; t++)
                    if (near_eq(b, row, nr, g.m[k], t)) adv = write_win(b, row, nr, m.m[k], t);
            }
            if (!adv && g.ok[K_POS] && m.ok[K_POS] && pos_eq(b, row, g.m[K_POS]))   // the camera's position
                for (int k = 0; k < 3; k++) b[row * 4 + k] = (float)m.m[K_POS][k], adv = 1;
            if (adv) changed++, row += adv - 1;
        }
        if (at == 30 && changed) {
            // the deferred lighting's block (0x300: the inverse view at rows 30-32, the camera's position at 33): its
            // rows 0-11 are the three shadow cascades' matrices from view space (the light's times the inverse view
            // the block came with: the head centre's). The pass rebuilds each pixel's position in the eye's view space
            // (its rays, row 40), so with the centre's those shadows fell where the head centre saw them, in both
            // pictures (no depth between the eyes: far under the ground). The eye's: X V_in V_e^-1, V_in the view the
            // block came with (the centre's, or an eye's already: the same block is seen again, and the game's GPU
            // copies come back turned), so that a second pass changes nothing. Known by their last rows: the same
            // unit direction of view space (the light-space perspective's, near the view's -z).
            double IVin[16], Vin[16], IVe[16], F[16];
            for (int k = 0; k < 16; k++) IVin[k] = k < 12 ? iv_in[k] : (k == 15);
            int ok = inv4(IVin, Vin) && inv4(Vn, IVe);
            if (ok) mul4(Vin, IVe, F);
            for (int c = 0; c < 3 && ok; c++) {
                const float *w0 = b + 3 * 4, *w = b + (c * 4 + 3) * 4;
                double nn = (double)w[0] * w[0] + (double)w[1] * w[1] + (double)w[2] * w[2];
                if (fabs(nn - 1) > 1e-3 || w[2] > -0.5f || fabsf(w[0] - w0[0]) > 1e-5f || fabsf(w[1] - w0[1]) > 1e-5f ||
                    fabsf(w[2] - w0[2]) > 1e-5f)
                    ok = 0;
            }
            static int casc_on = -1;   // MKW_VR_NS_CASCADES=0 (a test): those left as the centre's
            if (casc_on < 0) casc_on = rt_knob("VR_NS_CASCADES", "1");
            if (ok && casc_on) {
                for (int c = 0; c < 3; c++) {
                    double X[16], Y[16];
                    for (int k = 0; k < 16; k++) X[k] = b[c * 16 + k];
                    mul4(X, F, Y);
                    for (int k = 0; k < 16; k++) b[c * 16 + k] = (float)Y[k];
                }
                static int told;
                if (!told++) rt_log("vr: the deferred lighting's shadow cascades (0x300 bytes, rows 0-11, from view space) turned for each eye");
            }
        }
        if (!changed) goto out;
        memcpy(map, b, n);
        if (host) memcpy(host, b, n);
        static unsigned count[3][2];   // (0x300, 0x1000, the others) x eye: the first of each, then every 3000
        int cls = size == 0x300 ? 0 : size == 0x1000 ? 1 : 2;
        if (count[cls][pe]++ % 3000 == 0)
            rt_log("vr: a block with the head centre's view (0x%llx bytes, %s at row %d): %d matrices rewritten for eye %d (%u)",
                   (unsigned long long)size, inv ? "its inverse" : "the view", at, changed, pe, count[cls][pe]);
    }
out:
    plat_mutex_unlock(&C.lock);
}

// The camera's generation: what vr_cam_patch_any decided for a block holds while it and the snapshot's stay the same.
uint64_t vr_cam_gen(void) { return __atomic_load_n(&C.gen, __ATOMIC_RELAXED); }

// 0 when the block is to be looked at again later (a projection not learnt yet), else 1.

int vr_cam_patch_any(uint64_t size, uint8_t *map, uint8_t *host, uint64_t serial) {
    if (size < 48 || !vr_cfg.stereo || !vr_xr.running) return 1;
    // without the lock first: each copy once a frame on this thread, and its first row against the view's (the
    // replay's threads bind thousands of blocks a frame; the lock at each one cost 20 ms a frame)
    {
        static _Thread_local struct { uint8_t *map; uint64_t serial, gen; } seen[2048];
        uint64_t gen = __atomic_load_n(&C.gen, __ATOMIC_RELAXED);
        unsigned i = (unsigned)((((uint64_t)(uintptr_t)map >> 4) ^ serial * 0x9E3779B97F4A7C15ull) >> 53) & 2047;
        if (seen[i].map == map && seen[i].serial == serial && seen[i].gen == gen) return 1;
        seen[i].map = map, seen[i].serial = serial, seen[i].gen = gen;
        // before this frame's main view (the replay of the lighting can come after the seal cleared it): no copy of
        // the view can be told, but the projections can (they need the eyes' field of view only)
        int mv = __atomic_load_n(&C.main_V_ok, __ATOMIC_RELAXED);
        float r0[4];
        memcpy(r0, host ? host : map, sizeof r0);
        // a camera copy's depth-rebuild rows, whether a copy of the view or not (MKW_VR_FRUSTUM=0 leaves them too)
        static int cp_on = -1;
        if (cp_on < 0) cp_on = rt_knob("VR_FRUSTUM", "1");
        if (cp_on && !__atomic_load_n(&C.flat, __ATOMIC_RELAXED)) cam_params_block(size, map, host), scene_tan_row(size, map, host);
        int a = mv, o = mv && __atomic_load_n(&C.orig_ok, __ATOMIC_RELAXED);
        for (int k = 0; k < 4; k++) {   // (a view without its translation too: the sky's)
            double wa = k == 3 && r0[3] == 0 ? 0 : C.main_V[k], wo = k == 3 && r0[3] == 0 ? 0 : C.orig_V[k];
            if (fabs(r0[k] - wa) > 1e-3 * fmax(1.0, fabs(wa))) a = 0;
            if (fabs(r0[k] - wo) > 1e-3 * fmax(1.0, fabs(wo))) o = 0;
        }
        if (!a && !o && vr_native_stereo() && !__atomic_load_n(&C.flat, __ATOMIC_RELAXED)) {
            static int ns_on = -1;   // MKW_VR_NS_LIGHTING=0 (a test): those left as the head centre's
            if (ns_on < 0) ns_on = rt_knob("VR_NS_LIGHTING", "1");
            float rv[4];
            int at = ns_row(size);
            if (at) memcpy(rv, (host ? host : map) + at * 16, sizeof rv);
            int inv, ci = ns_on ? ns_ring_of(at ? rv : r0, &inv) : -1;
            if (ci < 0 && ns_on && size == 0x300) {   // the deferred lighting's block: its inverse view at row 30
                at = 30;
                memcpy(rv, (host ? host : map) + at * 16, sizeof rv);
                ci = ns_ring_of(rv, &inv);
            }
            if (ci >= 0) ns_turn(size, map, host, ci, inv, at);
        }
        if (!a && !o) {
            // not a copy of the view: its projection or inverse projection elsewhere in it (the sky, the lighting's
            // screen-space passes), from the host copy only (cheap)
            static int lit_on = -1;   // MKW_VR_LIGHTING=0: those left as the game made them
            if (lit_on < 0) lit_on = rt_knob("VR_LIGHTING", "1");
            if (!lit_on || __atomic_load_n(&C.flat, __ATOMIC_RELAXED) || seqwatch_main_menu() == 1) return 1;
            static int fr_on = -1;   // MKW_VR_FRUSTUM=0: the screen-space passes' frustum left as the game made it
            if (fr_on < 0) fr_on = rt_knob("VR_FRUSTUM", "1");
            if (fr_on) frustum_block(size, map, host);   // (from the mapping too: no host copy on a first submission)
            if (!host) return 1;
            if (proj_rows(size, (const float *)host) && !patch_proj(size, map, host)) return seen[i].gen = 0, 0;   // again later
            return 1;
        }
    }
    plat_mutex_lock(&C.lock);
    if (!C.main_V_ok || !C.main_P_ok || !C.have) goto out;
    {
        uint64_t h = ((uint64_t)(uintptr_t)map >> 4) * 0x9E3779B97F4A7C15ull ^ serial * 0xC2B2AE3D27D4EB4Full ^ 0x27d4eb2f;
        unsigned i = (unsigned)(h >> 50) & 16383, probes = 0;
        for (; probes < 64; probes++, i = (i + 1) & 16383) {
            if (G.done[i].gen != C.gen + 1) break;
            if (G.done[i].serial == serial && G.done[i].map == map) goto out;
        }
        if (probes == 64) { G.full++; goto out; }
        G.done[i].serial = serial, G.done[i].map = map, G.done[i].gen = C.gen + 1;
    }
    const uint8_t *from = host ? host : map;
    float head[12];
    memcpy(head, from, sizeof head);
    // the main view's copy, or (race frames) one of the game's own view, made before the head went in (vr_cam_cpu_view)
    // rot: a view without its translation (the sky's): the same with the translations left out
    int pre = 0, rot = head[3] == 0 && head[7] == 0 && head[11] == 0;
    double mv[12], ov[12];
    for (int k = 0; k < 12; k++)
        mv[k] = rot && k % 4 == 3 ? 0 : C.main_V[k], ov[k] = rot && k % 4 == 3 ? 0 : C.orig_V[k];
    for (int k = 0; k < 12; k++)
        if (fabs(head[k] - mv[k]) > 1e-3 * fmax(1.0, fabs(mv[k]))) pre = 1;
    if (pre) {
        if (!C.orig_ok) goto out;
        for (int k = 0; k < 12; k++)
            if (fabs(head[k] - ov[k]) > 1e-3 * fmax(1.0, fabs(ov[k]))) goto out;
    }
    if (rot && !pre && !C.orig_ok) goto out;   // outside race frames: as before (the full view only)
    {
        static float b[0x1000 / 4];
        uint64_t n = size > sizeof b ? sizeof b : size;
        n &= ~(uint64_t)15;
        int rows = (int)(n / 16);
        memcpy(b, from, n);
        if (!rot && rows >= 11 && near_eq(b, 7, 4, C.main_P, 0)) {   // a copy of the scene camera block (or its first rows)
            // the turned view in its rows 0-2 (eye_mats turns those by C.E, the identity in alternate-eye race frames);
            // a copy of the view itself: the main view's exact rows too (it may have been turned for an eye already)
            for (int k = 0; k < 12; k++) b[k] = (float)C.main_V[k];
            if (rows >= 24) raw_view(b, 21);
            double Pn[16];
            projection(C.main_P, C.cur.fov, Pn);
            Mats m;
            eye_mats(b, Pn, &m);
            write_camera(b, rows, &m, C.cur.fov);
            block_proj_fix(b, rows, C.main_P, Pn);
            memcpy(map, b, n);
            if (host) memcpy(host, b, n);
            G.patched++, G.windows += 4;
            if (G.logged < 8) {
                G.logged++;
                rt_log("vr: another copy of the scene camera block (0x%llx bytes) rewritten for the eye", (unsigned long long)size);
            }
            goto out;
        }
        double V[16], Vn[16];
        for (int k = 0; k < 16; k++) V[k] = k < 12 ? (pre ? ov[k] : mv[k]) : (k == 15);
        if (pre || rot)
            for (int k = 0; k < 16; k++) Vn[k] = k < 12 ? mv[k] : (k == 15);
        else mul4(C.E, V, Vn);
        // the game's projection, and one with this block's own depth rows when it has one
        double Po[16];
        int own = 0;
        for (int r = 0; r + 4 <= rows && !own; r++)
            if (proj_xyw_eq(b, r, GAME_P) && !near_eq(b, r, 4, GAME_P, 0)) rows_of(b, r, 4, Po), own = 1;
        Mats g[2], m[2];
        int nm = 1 + own;
        for (int i = 0; i < nm; i++) {
            const double *P = i ? Po : GAME_P;
            double Pn[16];
            projection(P, C.cur.fov, Pn);
            mats_from(V, P, &g[i]);
            mats_from(Vn, Pn, &m[i]);
        }
        static const int kinds[] = {K_VP, K_IVP, K_P, K_IP, K_V3, K_IV3};
        int changed = 0;
        for (int row = 0; row < rows; row++) {
            int adv = 0;
            for (int i = 0; i < nm && !adv; i++)
                for (unsigned ki = 0; ki < sizeof kinds / sizeof *kinds && !adv; ki++) {
                    int k = kinds[ki], nr = kind_rows[k];
                    if (row + nr > rows || !g[i].ok[k] || !m[i].ok[k]) continue;
                    for (int t = 0; t < 2 && !adv; t++)
                        if (near_eq(b, row, nr, g[i].m[k], t)) adv = write_win(b, row, nr, m[i].m[k], t);
                }
            if (adv) changed++, row += adv - 1;
        }
        if (!changed) goto out;
        memcpy(map, b, n);
        if (host) memcpy(host, b, n);
        G.patched++, G.windows += changed;
        if (G.logged < 8) {
            G.logged++;
            rt_log("vr: another copy of the camera (0x%llx bytes%s): %d matrices rewritten for the eye",
                   (unsigned long long)size, own ? ", its own depth rows" : "", changed);
        }
    }
out:
    plat_mutex_unlock(&C.lock);
    return 1;
}

// The race HUD on a plane in front of the head. The game draws its 2D (nn::ui2d layouts) with a perspective camera of
// its own over a 1920x1080 canvas (MKW_VR_UISCAN: vertex stage block 0, rows 0-3: 1.358 0 0 0 / 0 2.414 0 0 /
// 0 0 -1.0002 1301.94 / 0 0 -1 1303.68), the same in both eyes' pictures: with the eyes' fields of view off centre
// and mirrored, the HUD came out at two places, seen double. Here its x and y rows get the map from the canvas to the
// plane MKW_VR_HUD_WIDTH wide (16:9) at MKW_VR_HUD_DISTANCE, seen from this frame's eye: for a canvas point x (NDC),
// the plane's X = x W/2, its tangent from the eye (X - e)/D, e the eye's offset (half the IPD), and the eye picture's
// NDC 2 (t - (r + l)/2)/(r - l): an affine map, x' = A x + B w in clip space. Race frames only (the menus are on the
// virtual screen, which shows the game's own picture).
// Some layouts (the coin count, the lap: white text in the corners) come with their canvas offset in the x and y
// rows' w (1.0864 0 0 1087.75 / 0 -1.93137 0 -1210.97): the map to the plane is linear, those too.
static int ui_cam_rows(const float *m) {
    return fabsf(m[1]) < 1e-4f && fabsf(m[2]) < 1e-4f && fabsf(m[3]) < 1e4f && fabsf(m[4]) < 1e-4f &&
           fabsf(m[6]) < 1e-4f && fabsf(m[7]) < 1e4f && fabsf(m[8]) < 1e-4f && fabsf(m[9]) < 1e-4f &&
           fabsf(m[12]) < 1e-4f && fabsf(m[13]) < 1e-4f && fabsf(m[14] + 1) < 1e-3f && m[15] > 100 && m[15] < 10000 &&
           fabsf(m[0]) > 0.05f && fabsf(m[5]) > 0.05f;
}

void vr_ui_patch(uint64_t size, uint8_t *map, uint8_t *host, uint64_t serial) {
    if (size < 64 || !vr_cfg.stereo || !vr_xr.running) return;
    if (!__atomic_load_n(&C.cpu_frame, __ATOMIC_RELAXED)) return;
    {   // each copy once a frame on this thread
        static _Thread_local struct { uint8_t *map; uint64_t serial, gen; } seen[1024];
        uint64_t gen = __atomic_load_n(&C.gen, __ATOMIC_RELAXED);
        unsigned i = (unsigned)((((uint64_t)(uintptr_t)map >> 4) ^ serial * 0x9E3779B97F4A7C15ull) >> 54) & 1023;
        if (seen[i].map == map && seen[i].serial == serial && seen[i].gen == gen) return;
        seen[i].map = map, seen[i].serial = serial, seen[i].gen = gen;
    }
    float m[16];
    memcpy(m, host ? host : map, sizeof m);
    if (!ui_cam_rows(m)) return;
    plat_mutex_lock(&C.lock);
    memcpy(m, host ? host : map, sizeof m);   // again under the lock: another thread may have placed it
    if (C.cpu_frame && C.have && ui_cam_rows(m)) {
        // The plane is anchored in the room (the recentred application space, which moves with the kart camera, not
        // with the head): its centre at (0, 0, -D), W x H. A canvas point's clip (cx, cy, cz, cw) gives the plane's
        // point (sx W/2 cx, sy H/2 cy, -D cw, cw) in homogeneous form, which the eye's view and projection take to the
        // eye's clip: all linear, so the 2D camera's rows become T m, T = Peye Veye N.
        XrFovf f = C.cur.fov;
        double l = tan(f.angleLeft), r = tan(f.angleRight), d = tan(f.angleDown), u = tan(f.angleUp);
        double D = vr_cfg.hud_distance, W = vr_cfg.hud_width, H = W * fabs(m[0] / m[5]);
        // the clip space's own signs (the main 2D camera's): a layout's camera may flip its canvas (y down), not the screen
        double sx = 1, sy = 1;
        XrQuaternionf q = C.cur.pose.orientation;
        XrVector3f pp = C.cur.pose.position;
        double R[9] = {1 - 2 * (q.y * q.y + q.z * q.z), 2 * (q.x * q.y - q.z * q.w),     2 * (q.x * q.z + q.y * q.w),
                       2 * (q.x * q.y + q.z * q.w),     1 - 2 * (q.x * q.x + q.z * q.z), 2 * (q.y * q.z - q.x * q.w),
                       2 * (q.x * q.z - q.y * q.w),     2 * (q.y * q.z + q.x * q.w),     1 - 2 * (q.x * q.x + q.y * q.y)};
        double V[16] = {0}, N[16] = {0}, Pe[16] = {0}, PV[16], T[16];
        for (int i = 0; i < 3; i++) {   // the eye's view: R^T, -R^T p
            for (int j = 0; j < 3; j++) V[i * 4 + j] = R[j * 3 + i];
            V[i * 4 + 3] = -(R[0 * 3 + i] * pp.x + R[1 * 3 + i] * pp.y + R[2 * 3 + i] * pp.z);
        }
        V[15] = 1;
        N[0] = sx * W / 2, N[5] = sy * H / 2, N[11] = -D, N[15] = 1;   // (cx, cy, cz, cw) -> the plane's point
        Pe[0] = sx * 2 / (r - l), Pe[2] = sx * (r + l) / (r - l);
        Pe[5] = sy * 2 / (u - d), Pe[6] = sy * (u + d) / (u - d);
        Pe[10] = -0.5, Pe[14] = -1;   // depth: half way (the 2D draws without a depth test), w: -z
        mul4(Pe, V, PV);
        mul4(PV, N, T);
        double mm[16], out[16];
        for (int k = 0; k < 16; k++) mm[k] = m[k];
        mul4(T, mm, out);
        for (int k = 0; k < 16; k++) m[k] = (float)out[k];
        memcpy(map, m, sizeof m);
        if (host) memcpy(host, m, sizeof m);
        static int told;
        if (!told++) rt_log("vr: the 2D (HUD, menus) on a plane %.2f m wide at %.2f m, anchored in the room", W, D);
    }
    plat_mutex_unlock(&C.lock);
}

// The game camera's speed in units a second, logged every 5 s while it moves: with a kart's speed in metres a second
// it gives MKW_VR_WORLD_SCALE (vr_input.c also lets the player change it live). Under C.lock.
static void speed_step(void) {
    uint64_t now = plat_now_ns();
    if (C.pos_set == 1 && C.last_set && C.last_t) {
        double dt = (now - C.last_t) / 1e9;
        double dx = C.pos[0] - C.last_pos[0], dy = C.pos[1] - C.last_pos[1], dz = C.pos[2] - C.last_pos[2];
        double d = sqrt(dx * dx + dy * dy + dz * dz);
        if (dt > 0 && dt < 0.2) {
            double v = d / dt;
            // a jump (a cut, a respawn) is not motion; standing still is not counted
            if (v > 0.5 && v < 1e6) {
                C.dist += d, C.moving_s += dt;
                if (v > C.max_speed) C.max_speed = (float)v;
            }
        }
    }
    if (C.pos_set == 1) memcpy(C.last_pos, C.pos, sizeof C.pos), C.last_set = 1, C.last_t = now;
    C.pos_set = 0;
    if (!C.speed_t0) C.speed_t0 = now;
    if (now - C.speed_t0 >= 5000000000ull) {
        if (C.moving_s > 1)
            rt_log("vr: game camera speed %.1f units/s (max %.1f) over %.1f s moving: %.1f m/s at %.2f units per metre",
                   C.dist / C.moving_s, C.max_speed, C.moving_s, C.dist / C.moving_s / vr_cfg.units_per_meter,
                   vr_cfg.units_per_meter);
        C.dist = C.moving_s = 0, C.max_speed = 0, C.speed_t0 = now;
    }
}

static void seal(uint64_t frame, int eye2);
void vr_frame_seal(uint64_t frame) { seal(frame, 0); }
void vr_frame_seal_eye2(uint64_t frame) { seal(frame, 1); }

static void seal(uint64_t frame, int eye2) {
    if (!eye2) __atomic_add_fetch(&S.frames, 1, __ATOMIC_RELAXED);
    if (!vr_active()) return;
    plat_mutex_lock(&C.lock);
    VrFrameRec r = C.have ? C.cur : (VrFrameRec){0};
    r.frame = frame;
    if (eye2) {   // the second replay of a frame: its record, and the frame's state cleared again
        r.frame = frame | VR_FRAME_EYE2;
        ring2[frame % 16] = r;
        C.have = 0, C.ndone = 0, C.gen++, C.main_V_ok = 0, C.main_new_ok = 0;
        C.flat = C.cpu_frame = C.orig_ok = C.lit_ok = C.lit_pos_ok = 0;
        ep_publish();
        plat_mutex_unlock(&C.lock);
        return;
    }
    C.ring[frame % 16] = r;
    C.seq += C.have;   // the eye alternates over the frames that were drawn in stereo
    C.have = 0;
    C.ndone = 0;
    C.gen++;
    C.main_V_ok = 0;
    C.main_new_ok = 0;
    C.flat = C.cpu_frame = C.orig_ok = C.lit_ok = C.lit_pos_ok = 0;
    ep_publish();
    C.area_last = C.area_this, C.area_this = 0;
    speed_step();
    static uint64_t n;
    if (++n % 300 == 0) {
        rt_log("vr: cam stats over 300 frames: %llu calls, %llu blocks read (%llu from the arena), %llu calls with the list full, ndone now %d; "
               "head in the game camera %llu (not %llu, menu %llu); copies %llu, lighting %llu, effects %llu (other %llu)",
               (unsigned long long)C.calls, (unsigned long long)C.reads, (unsigned long long)C.wc_reads,
               (unsigned long long)C.full, C.ndone, (unsigned long long)K.matched, (unsigned long long)K.missed,
               (unsigned long long)K.menu, (unsigned long long)G.patched, (unsigned long long)C.lit_patched, (unsigned long long)F.patched,
               (unsigned long long)F.other);
        C.calls = C.reads = C.wc_reads = C.full = 0;
    }
    if (n % 3600 == 0)
        rt_log("vr: %llu camera blocks rewritten (%llu main view, %llu other passes of it; %llu other cameras left), "
               "%llu missed (not in the snapshot); head in the game camera %llu frames (%llu not); effects views %llu rewritten, %llu of other cameras; other copies %llu (%llu matrices, %llu full)", (unsigned long long)C.patched,
               (unsigned long long)C.n_main, (unsigned long long)C.n_other, (unsigned long long)C.n_left,
               (unsigned long long)C.missed, (unsigned long long)K.matched, (unsigned long long)K.missed,
               (unsigned long long)F.patched, (unsigned long long)F.other,
               (unsigned long long)G.patched, (unsigned long long)G.windows, (unsigned long long)G.full);
    plat_mutex_unlock(&C.lock);
}

int vr_frame_was_stereo(uint64_t frame) {
    VrFrameRec r;
    return vr_frame_take(frame, &r) && r.stereo > 0;
}

int vr_frame_take(uint64_t frame, VrFrameRec *out) {
    plat_mutex_lock(&C.lock);
    const VrFrameRec *r = frame & VR_FRAME_EYE2 ? &ring2[frame % 16] : &C.ring[frame % 16];
    int ok = r->frame == frame;
    if (ok) *out = *r;
    plat_mutex_unlock(&C.lock);
    return ok;
}

// MKW_VR_CAMSCAN=N (a diagnosis): over frames N to N+5 every uniform block bound to any stage of any draw or dispatch
// is searched for the main view's matrices, the game's own (orig) and as rewritten for the eye (eye); each place found
// is logged once. Says which passes read the camera from somewhere this file does not rewrite (shadows, lighting).
// It works on the desktop too: the reference is the first perspective 16:9 scene camera block of each frame.
// MKW_VR_CAMSCAN=shot[:<frames>]: the scan from a few frames before MKW_VR_SHOTS's first picture (vr_present.c),
// so the blocks dumped are those of the pictures measured
static volatile uint64_t scan_until;
static int scan_by_shot = -1, scan_len = 20;
void vr_cam_scan_arm(void);
void vr_cam_scan_arm(void) {
    if (scan_by_shot == 1 && !scan_until) {
        scan_until = __atomic_load_n(&S.frames, __ATOMIC_RELAXED) + (uint64_t)scan_len;
        rt_log("vr: camscan armed by the pictures for %d frames", scan_len);
    }
}

int vr_cam_scan_on(void);
int vr_cam_scan_on(void) {
    static int at = -1, len = 20;   // <first frame>[:<frames>]
    if (at < 0) {
        const char *e = cfg_get("MKW_VR_CAMSCAN");
        at = e ? atoi(e) : 0;
        if (e && strchr(e, ':')) len = atoi(strchr(e, ':') + 1);
        scan_by_shot = e && !strncmp(e, "shot", 4), scan_len = len;
    }
    if (scan_by_shot == 1) return scan_until && __atomic_load_n(&S.frames, __ATOMIC_RELAXED) < scan_until;
    // in the headset: counted in sealed frames since the head first went on the game camera (vr_cam_cpu_view)
    static uint64_t base;
    uint64_t f = __atomic_load_n(&S.frames, __ATOMIC_RELAXED);
    if (vr_xr.running) {
        if (!K.n) return 0;
        if (!base) base = f ? f : 1, rt_log("vr: camscan counts frames from %llu (the head on the game camera)", (unsigned long long)f);
        f -= base;
    }
    int on = at > 0 && f >= (uint64_t)at && f < (uint64_t)at + (uint64_t)len;
    static int was;
    if (on != was) was = on, rt_log("vr: camscan %s at frame %llu", on ? "on" : "off", (unsigned long long)f);
    return on;
}
void vr_cam_scan_ref(const float *b);
void vr_cam_scan_ref(const float *b) {
    plat_mutex_lock(&C.lock);
    if (S.ref_frame != S.frames + 1) {
        double P[16];
        rows_of(b, 7, 4, P);
        int persp = P[14] != 0 && P[15] == 0 && P[0] != 0 && fabs(P[5] / P[0]) > 1.5 && fabs(P[5] / P[0]) < 2.0;
        if (persp && (!S.ok || fabs(P[0] - S.P[0]) <= 1e-3 * fabs(S.P[0]) || S.ref_frame + 2 < S.frames + 1)) {
            for (int k = 0; k < 12; k++) S.V[k] = b[k];
            memcpy(S.P, P, sizeof P);
            S.ok = 1, S.ref_frame = S.frames + 1;
        }
    }
    plat_mutex_unlock(&C.lock);
}
void vr_cam_scan(int stage, int slot, const float *b, uint64_t size, uint32_t w, uint32_t h, int scene, int snap);
void vr_cam_scan(int stage, int slot, const float *b, uint64_t size, uint32_t w, uint32_t h, int scene, int snap) {
    plat_mutex_lock(&C.lock);
    static uint64_t seen[512];
    static int nseen, nlog;
    int vr = vr_xr.running && C.main_V_ok && C.main_P_ok;   // in the headset: the game's own camera of this frame
    Mats M[4];
    int have[4] = {0, C.main_new_ok, vr && C.orig_ok, vr};
    {
        double V[16];
        for (int k = 0; k < 16; k++) V[k] = k < 12 ? (vr ? C.main_V[k] : S.V[k]) : (k == 15);
        mats_from(V, vr ? C.main_P : S.P, &M[0]);
        have[0] = 1;
        if (C.main_new_ok) M[1] = C.main_new;
        if (have[2]) {   // race frames: the game's own view, before the head (copies made before vr_cam_cpu_view)
            for (int k = 0; k < 12; k++) V[k] = C.orig_V[k];
            mats_from(V, C.main_P, &M[2]);
        }
        if (have[3]) {   // the view without its translation (a sky's), with the game's projection
            for (int k = 0; k < 12; k++) V[k] = k % 4 == 3 ? 0 : C.main_V[k];
            mats_from(V, C.main_P, &M[3]);
        }
    }
    {   // MKW_VR_BLOCKDUMP=1 with the scan: each block once a frame (by stage, slot, size, pass) as raw floats in
        // camdump/, and the frame's views (the game's before the head, and turned) in camdump/views.txt
        static int dump = -1;
        if (dump < 0) dump = rt_knob("VR_BLOCKDUMP", "0");
        static uint64_t dumped[8192], dframe = ~0ull;
        static int nd;
        if (dump && vr_xr.running && K.n) {   // the CPU's recent views, each with its pre-head view: the replay runs
            // grouped by the scene camera drawn (a new group when the full-size pass's camera block changes): the
            // analysis finds that view's pre-head view in the ring by its rows
            static uint64_t grp;
            static float lastV[12];
            if (stage == 0 && slot == 1 && size == 0x980 && w >= 1920) {
                int hit = 0;
                for (int i = 0; i < CPU_RING && !hit; i++)
                    if (K.ring[i].at && !memcmp(b, K.ring[i].V, sizeof K.ring[i].V)) grp = K.ring[i].at, hit = 1;
                if (!hit && memcmp(b, lastV, sizeof lastV)) grp = (grp | 1ull << 20) + 1;   // a view the CPU did not make
                memcpy(lastV, b, sizeof lastV);
            }
            if (!grp) goto nodump;
            uint64_t f = grp;
            if (f != dframe) {
                dframe = f, nd = 0;
                plat_file_mkdir_p("camdump");
                FILE *vf = fopen("camdump/views.txt", "a");
                if (vf) {
                    for (int i = 0; i < CPU_RING; i++) {
                        fprintf(vf, "%llu ring %llu eye %d orig", (unsigned long long)f, (unsigned long long)K.ring[i].at, K.ring[i].rec.eye);
                        for (int k = 0; k < 12; k++) fprintf(vf, " %.7g", K.ring[i].Vo[k]);
                        fprintf(vf, " turned");
                        for (int k = 0; k < 12; k++) fprintf(vf, " %.7g", K.ring[i].V[k]);
                        fputc('\n', vf);
                    }
                    fclose(vf);
                }
            }
            // by its place and its contents (the per-object blocks of a pass differ by their numbers only)
            uint64_t ch = 1469598103934665603ull;
            for (uint64_t k = 0; k < (size > 4096 ? 4096 : size); k++) ch = (ch ^ ((const uint8_t *)b)[k]) * 1099511628211ull;
            uint64_t key = (((uint64_t)stage << 56) ^ ((uint64_t)slot << 48) ^ (size << 32) ^ ((uint64_t)w << 16) ^ h) * 31 ^ ch;
            int dup = w <= 128 && h <= 128;   // the reflection probes' faces and mips: world-aligned, and many
            for (int i = 0; i < nd && !dup; i++) dup = dumped[i] == key;
            if (!dup && nd < 8192) {
                dumped[nd++] = key;
                char path[112];
                snprintf(path, sizeof path, "camdump/f%05llu_s%d_u%d_%llx_%ux%u_%04d.bin", (unsigned long long)f, stage, slot,
                         (unsigned long long)size, w, h, nd);
                FILE *bf = fopen(path, "wb");
                if (bf) fwrite(b, 1, size > 4096 ? 4096 : size, bf), fclose(bf);
            }
        }
    nodump:;
    }
    if ((!S.ok && !vr) || nlog >= 400) goto out;
    int rows = (int)(size / 16);
    if (rows > 256) rows = 256;
    for (int which = 0; which < 4; which++) {
        if (!have[which]) continue;
        static const int kinds[] = {K_V3, K_VP, K_P, K_IV3, K_IVP, K_IP, K_POS};
        for (unsigned ki = 0; ki < sizeof kinds / sizeof *kinds; ki++) {
            int k = kinds[ki];
            if (!M[which].ok[k]) continue;
            if (vr && (which == 1 || k == K_POS)) continue;   // in the headset: only what is left of the game's camera
            for (int row = 0; row + kind_rows[k] <= rows; row++)
                for (int t = 0; t < (k == K_POS ? 1 : 2); t++) {
                    int hit = k == K_POS ? pos_eq(b, row, M[which].m[k]) : near_eq(b, row, kind_rows[k], M[which].m[k], t);
                    if (!hit) continue;
                    uint64_t key = ((uint64_t)stage << 56) ^ ((uint64_t)slot << 48) ^ (size << 32) ^ ((uint64_t)k << 24) ^
                                   ((uint64_t)row << 12) ^ ((uint64_t)t << 10) ^ ((uint64_t)which << 6) ^ ((uint64_t)scene << 8) ^
                                   ((uint64_t)w * 2654435761u ^ h);
                    int dup = 0;
                    for (int i = 0; i < nseen && !dup; i++) dup = seen[i] == key;
                    if (dup) continue;
                    if (nseen < 512) seen[nseen++] = key;
                    nlog++;
                    rt_log("vr: camscan stage %d ubo %d size 0x%llx row %d: %s %s%s; pass %ux%u%s%s", stage, slot,
                           (unsigned long long)size, row, which == 3 ? "rotation-only" : which == 2 ? "pre-head" : which ? "eye" : "orig", kind_name[k], t ? " (transposed)" : "",
                           w, h, scene ? " (scene)" : "", snap ? "" : " guest memory");
                }
        }
    }
out:
    plat_mutex_unlock(&C.lock);
}

// MKW_VR_UISCAN=N (a diagnosis): over frames N to N+3, every uniform block of the draws holding a 4-row window whose
// last row is (0, 0, -1, d), d 100..10000: the 2D layouts' perspective camera (1920x1080 canvas at 45 degrees, d 1303.68)
int vr_ui_scan_on(void);
int vr_ui_scan_on(void) {
    static int at = -1;
    if (at < 0) at = cfg_get("MKW_VR_UISCAN") ? atoi(cfg_get("MKW_VR_UISCAN")) : 0;
    uint64_t f = __atomic_load_n(&S.frames, __ATOMIC_RELAXED);
    return at > 0 && f >= (uint64_t)at && f < (uint64_t)at + 4;
}
void vr_ui_scan(int stage, int slot, const float *b, uint64_t size, uint32_t w, uint32_t h, int scene, uint64_t draw);
void vr_ui_scan(int stage, int slot, const float *b, uint64_t size, uint32_t w, uint32_t h, int scene, uint64_t draw) {
    static int nlog;
    static uint64_t seen[256];
    static int nseen;
    int nf = (int)(size / 4);
    for (int i = 0; i < nf; i++) {
        if (!(b[i] > 1303.0f && b[i] < 1304.5f)) continue;   // the 2D camera's distance (1303.68)
        uint64_t key = ((uint64_t)stage << 56) ^ ((uint64_t)slot << 48) ^ (size << 32) ^ ((uint64_t)i << 16) ^ (uint64_t)scene;
        int dup = 0;
        for (int k = 0; k < nseen && !dup; k++) dup = seen[k] == key;
        if (dup || nlog >= 120) continue;
        if (nseen < 256) seen[nseen++] = key;
        nlog++;
        int r0 = (i / 4 - 3) < 0 ? 0 : i / 4 - 3;
        const float *m = b + r0 * 4;
        int nr = (int)(size / 16) - r0 < 5 ? (int)(size / 16) - r0 : 5;
        char line[640];
        int o = 0;
        for (int k = 0; k < nr * 4; k++) o += snprintf(line + o, sizeof line - o, "%g%s", m[k], k % 4 == 3 ? " / " : " ");
        rt_log("vr: uiscan frame %llu draw %llu stage %d ubo %d size 0x%llx float %d pass %ux%u%s: rows %d..: %s",
               (unsigned long long)S.frames, (unsigned long long)draw, stage, slot, (unsigned long long)size, i, w, h,
               scene ? " (scene)" : "", r0, line);
    }
}

void vr_cam_missed(void);
void vr_cam_missed(void) { __atomic_add_fetch(&C.missed, 1, __ATOMIC_RELAXED); }

float vr_game_fov(float asked) {
    if (!vr_active() || !vr_cfg.stereo) return asked;
    if (!vr_cfg.stereo_menus && seqwatch_main_menu() == 1) return asked;   // the menu's picture: the virtual screen
    float want = vr_cfg.game_fov_deg * 3.14159265f / 180;
    if (vr_cfg.game_fov_deg <= 0) {   // fitted to the headset (cull_fit; 110 degrees until the first view)
        static int nopatch = -1;
        if (nopatch < 0) nopatch = rt_knob("VR_NOPATCH", "0");
        int cpu = K.on > 0 && !nopatch;
        want = cpu && K.cull_fov > 0 ? K.cull_fov : 110 * 3.14159265f / 180;
    }
    return want > asked ? want : asked;
}
