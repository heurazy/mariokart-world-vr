// SPDX-License-Identifier: GPL-3.0-or-later
// The kart's steering wheel turned with the player's hands in first person. MK World's wheel is no part of its own:
// it is in the kart body's mesh, skinned to the body's root like the rest (06/12/2026, the standard kart: shape
// Body_Main, 11476 vertices of 36 bytes, the wheel 10 pieces of its first level of detail: a 78-vertex rim 0.34 m
// across, three spokes twice, the hub and its cap; the 33 bones have none for it), and the game never turns it (its
// steering slides the driver's hands on the rim). So its vertices are turned in the model's own vertex buffer, in guest
// memory, which the graphics layer copies to the GPU when its pages are written (vk_mem_mirror.c: write-watched pools).
// The buffer is the model's, shared by every kart of that body: another racer's wheel of the same body turns too.
//
// Found once per kart skeleton (vr_fp.c finds it with the driver's, an FSKL with a Model bone and tires whose root is
// at the kart): its model (the FMDL that points at the FSKL), each shape's first mesh (level of detail 0), its triangles
// joined into pieces; the rim is the ring-like piece (the vertices about as far from their centre, in a plane) nearest
// the driver's hands' wheel (vr_body.c, mapped into the model by the kart's root bone), 0.08-0.30 m in radius; the
// wheel is every piece inside its cylinder (within its radius and 3 cm, 7 cm along its axis). Each frame the vertices
// (positions, and normals and tangents in 10-10-10-2) go to the original turned about the rim's axis by the wheel's
// angle (vr_input.c, the player's hands; 0 when nobody holds it), written only when it changed. Before each write the
// buffer must still hold what was written last: otherwise (the model freed or loaded again) the wheel is forgotten
// without a write. Back to the original when the kart is lost or another is found. MKW_VR_WHEEL_TURN=0: none.
#include "vr_int.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "cfg.h"
#include "host.h"
#include "platform/platform.h"

#define MAXV 4096
typedef struct { float x, y, z; } P3;

static struct {
    int init, off;
    uint64_t kart, fskl;        // the kart skeleton the wheel is of, its resource
    uint64_t tried_kart, tried_ns;
    int n;                      // the wheel's vertices (0: none found)
    uint64_t pos[MAXV];         // their position's address (3 floats)
    uint64_t nrm[MAXV], tan[MAXV];   // their normal's and tangent's (a 10-10-10-2 word), or 0
    P3 p0[MAXV];                // the originals
    uint32_t n0[MAXV], t0[MAXV];
    P3 last[MAXV];              // what is in the buffer now
    P3 c, axis;                 // the rim's centre and axis (toward the driver), model space
    float r;                    // its radius
    float angle;                // the angle written
    uint64_t writes;
} WH;

static int rd_ok(uint64_t a, uint64_t n) { return a && mem_guest_readable(a, n); }
static uint64_t rd64(uint64_t a) { return *(const uint64_t *)(uintptr_t)a; }
static uint32_t rd32(uint64_t a) { return *(const uint32_t *)(uintptr_t)a; }
static uint16_t rd16(uint64_t a) { return *(const uint16_t *)(uintptr_t)a; }
static P3 p3(float x, float y, float z) { return (P3){x, y, z}; }
static P3 psub(P3 a, P3 b) { return p3(a.x - b.x, a.y - b.y, a.z - b.z); }
static float pdot(P3 a, P3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static float plen(P3 a) { return sqrtf(pdot(a, a)); }

// the bone names of an FSKL: is one named exactly so, or containing so
static int fskl_has(uint64_t f, const char *nm, int part) {
    int n = rd16(f + 0x38);
    uint64_t b = rd64(f + 0x10);
    size_t k = strlen(nm);
    for (int i = 0; i < n; i++) {
        uint64_t s = rd64(b + (uint64_t)i * 0x58);
        if (!rd_ok(s, 2)) continue;
        size_t l = rd16(s);
        if (l > 64 || !rd_ok(s + 2, l)) continue;
        const char *t = (const char *)(uintptr_t)(s + 2);
        if (!part && l == k && !memcmp(t, nm, k)) return 1;
        if (part)
            for (size_t j = 0; j + k <= l; j++)
                if (!memcmp(t + j, nm, k)) return 1;
    }
    return 0;
}

// For the skeleton search (vr_fp.c, its own thread): the bones at arr are a kart's (a Model bone and tires)
int vr_wheel_probe(uint64_t arr) {
    uint64_t f = vr_body_find_fskl(arr);
    return f && fskl_has(f, "Model", 0) && fskl_has(f, "Tire", 1);
}

// 10-10-10-2 signed normalized: the three, and back with the fourth kept
static P3 dec1010(uint32_t v) {
    int x = (int32_t)(v << 22) >> 22, y = (int32_t)(v << 12) >> 22, z = (int32_t)(v << 2) >> 22;
    return p3(fmaxf(x / 511.0f, -1), fmaxf(y / 511.0f, -1), fmaxf(z / 511.0f, -1));
}
static uint32_t enc1010(P3 p, uint32_t keep) {
    int x = (int)lrintf(fminf(1, fmaxf(-1, p.x)) * 511), y = (int)lrintf(fminf(1, fmaxf(-1, p.y)) * 511),
        z = (int)lrintf(fminf(1, fmaxf(-1, p.z)) * 511);
    return (keep & 0xc0000000u) | ((uint32_t)z & 0x3ff) << 20 | ((uint32_t)y & 0x3ff) << 10 | ((uint32_t)x & 0x3ff);
}

// the smallest eigenvector of a symmetric 3x3 (Jacobi)
static P3 smallest_axis(double a[3][3]) {
    double v[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    for (int it = 0; it < 30; it++) {
        int p = 0, q = 1;
        if (fabs(a[0][2]) > fabs(a[p][q])) p = 0, q = 2;
        if (fabs(a[1][2]) > fabs(a[p][q])) p = 1, q = 2;
        if (fabs(a[p][q]) < 1e-12) break;
        double th = 0.5 * atan2(2 * a[p][q], a[q][q] - a[p][p]), c = cos(th), s = sin(th);
        for (int k = 0; k < 3; k++) {
            double akp = a[k][p], akq = a[k][q];
            a[k][p] = c * akp - s * akq, a[k][q] = s * akp + c * akq;
        }
        for (int k = 0; k < 3; k++) {
            double apk = a[p][k], aqk = a[q][k];
            a[p][k] = c * apk - s * aqk, a[q][k] = s * apk + c * aqk;
        }
        for (int k = 0; k < 3; k++) {
            double vkp = v[k][p], vkq = v[k][q];
            v[k][p] = c * vkp - s * vkq, v[k][q] = s * vkp + c * vkq;
        }
    }
    int m = 0;
    for (int k = 1; k < 3; k++)
        if (a[k][k] < a[m][m]) m = k;
    return p3((float)v[0][m], (float)v[1][m], (float)v[2][m]);
}

typedef struct {
    uint64_t vb, nb, tb;        // the position's, normal's and tangent's address of vertex 0 (0: none)
    uint32_t stride, nv;
    int *root;                  // each vertex's piece (-1: not in the first mesh)
} Shape;

static int find_root(int *par, int x) {
    while (par[x] != x) par[x] = par[par[x]], x = par[x];
    return x;
}

// One shape's first mesh: its vertices' layout and pieces. 0 when it is not one this handles.
static int shape_open(uint64_t e, Shape *S) {
    memset(S, 0, sizeof *S);
    uint64_t vx = rd64(e + 0x10), me = rd64(e + 0x18);
    if (!rd_ok(vx, 0x60) || rd32(vx) != 0x58545646u || !rd_ok(me, 0x38)) return 0;   // "FVTX"
    uint64_t pool_rec = rd64(vx + 0x18);
    if (!rd_ok(pool_rec, 0x10)) return 0;
    uint64_t pool = rd64(pool_rec + 8), sa = rd64(vx + 0x38), at = rd64(vx + 8);
    int na = *(const uint8_t *)(uintptr_t)(vx + 0x4c);
    if (!rd_ok(sa, 4) || !rd_ok(at, (uint64_t)na * 0x10)) return 0;
    S->stride = rd32(sa), S->nv = rd32(vx + 0x50);
    uint64_t base = pool + rd32(vx + 0x48);
    for (int k = 0; k < na; k++) {
        uint64_t ae = at + (uint64_t)k * 0x10, np = rd64(ae);
        if (!rd_ok(np, 5) || rd16(np) != 3 || *(const uint8_t *)(uintptr_t)(ae + 14)) continue;   // buffer 0 only
        const char *nm = (const char *)(uintptr_t)(np + 2);
        uint32_t fmt = rd32(ae + 8), off = rd16(ae + 12);
        if (!memcmp(nm, "_p0", 3) && fmt == 0x1805) S->vb = base + off;          // 32-32-32 float
        if (!memcmp(nm, "_n0", 3) && fmt == 0x0e02) S->nb = base + off;          // 10-10-10-2 snorm
        if (!memcmp(nm, "_t0", 3) && fmt == 0x0e02) S->tb = base + off;
    }
    if (!S->vb || S->stride < 12 || S->stride > 256 || !S->nv || S->nv > 200000 ||
        !rd_ok(base, (uint64_t)S->nv * S->stride))
        return 0;
    uint32_t fo = rd32(me + 0x20), fmt = rd32(me + 0x28), ni = rd32(me + 0x2c), fv = rd32(me + 0x30);
    uint64_t ib = pool + fo;
    if (rd32(me + 0x24) != 3 || (fmt != 1 && fmt != 2) || !ni || ni > 3000000 || !rd_ok(ib, (uint64_t)ni * (fmt == 2 ? 4 : 2)))
        return 0;   // triangles of 16- or 32-bit indices
    int *par = malloc(sizeof(int) * S->nv);
    S->root = malloc(sizeof(int) * S->nv);
    if (!par || !S->root) return free(par), free(S->root), S->root = NULL, 0;
    for (uint32_t v = 0; v < S->nv; v++) par[v] = (int)v, S->root[v] = -1;
    for (uint32_t t = 0; t + 2 < ni; t += 3) {
        uint32_t id[3];
        for (int c = 0; c < 3; c++) id[c] = fv + (fmt == 2 ? rd32(ib + (uint64_t)(t + c) * 4) : rd16(ib + (uint64_t)(t + c) * 2));
        if (id[0] >= S->nv || id[1] >= S->nv || id[2] >= S->nv) continue;
        int r0 = find_root(par, (int)id[0]);
        par[find_root(par, (int)id[1])] = r0, par[find_root(par, (int)id[2])] = r0;
        S->root[id[0]] = S->root[id[1]] = S->root[id[2]] = 0;   // in the mesh
    }
    for (uint32_t v = 0; v < S->nv; v++)
        if (S->root[v] == 0) S->root[v] = find_root(par, (int)v);
    free(par);
    return 1;
}
static P3 vpos(const Shape *S, uint32_t v) {
    const float *p = (const float *)(uintptr_t)(S->vb + (uint64_t)v * S->stride);
    return p3(p[0], p[1], p[2]);
}

// The rim among a shape's pieces: ring-like, 0.08-0.30 m, its centre nearest `hc` (model space)
typedef struct { int ok; P3 c, n; float r, dist; } Rim;
static Rim rim_of(const Shape *S, P3 hc) {
    Rim best = {0};
    int *seen = calloc(S->nv, sizeof(int));
    if (!seen) return best;
    for (uint32_t v = 0; v < S->nv; v++) {
        int r = S->root[v];
        if (r < 0 || seen[r]) continue;
        seen[r] = 1;
        double sx = 0, sy = 0, sz = 0;
        int cnt = 0;
        for (uint32_t u = 0; u < S->nv; u++)
            if (S->root[u] == r) {
                P3 p = vpos(S, u);
                sx += p.x, sy += p.y, sz += p.z, cnt++;
            }
        if (cnt < 24) continue;
        P3 c = p3((float)(sx / cnt), (float)(sy / cnt), (float)(sz / cnt));
        if (plen(psub(c, hc)) > 0.35f) continue;
        double cov[3][3] = {{0}}, mr = 0, mr2 = 0;
        for (uint32_t u = 0; u < S->nv; u++)
            if (S->root[u] == r) {
                P3 d = psub(vpos(S, u), c);
                double q[3] = {d.x, d.y, d.z}, l = plen(d);
                mr += l, mr2 += l * l;
                for (int i = 0; i < 3; i++)
                    for (int j = 0; j < 3; j++) cov[i][j] += q[i] * q[j];
            }
        mr /= cnt, mr2 /= cnt;
        double sd = sqrt(fmax(0, mr2 - mr * mr));
        if (mr < 0.08 || mr > 0.30 || sd > 0.25 * mr) continue;
        double tr = cov[0][0] + cov[1][1] + cov[2][2];
        P3 n = smallest_axis(cov);
        // flat: the spread along the axis small against the ring's
        double along = 0;
        for (uint32_t u = 0; u < S->nv; u++)
            if (S->root[u] == r) {
                float a = pdot(psub(vpos(S, u), c), n);
                along += a * a;
            }
        if (along > 0.08 * tr) continue;
        float dist = plen(psub(c, hc));
        if (!best.ok || dist < best.dist) best = (Rim){1, c, n, (float)mr, dist};
    }
    free(seen);
    return best;
}

static uint64_t find_fmdl(uint64_t f) {
    for (int64_t d = -0x200000; d <= 0x200000; d += 8) {
        uint64_t q = f + (uint64_t)d;
        if (!rd_ok(q, 0x80) || rd32(q) != 0x4c444d46u) continue;   // "FMDL"
        for (int k = 1; k < 16; k++)
            if (rd64(q + (uint64_t)k * 8) == f) return q;
    }
    return 0;
}

// the kart's root bone (4x4 by columns) inverted: the world into the model
static int root_inv(uint64_t kart, float inv[12]) {
    if (!rd_ok(kart, 0x40)) return 0;
    const float *b = (const float *)(uintptr_t)kart;
    float m[3][4];
    for (int r = 0; r < 3; r++)
        for (int c = 0; c < 4; c++) m[r][c] = b[c * 4 + r];
    float det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
                m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    if (!(fabsf(det) > 1e-9f)) return 0;
    float id = 1 / det, R[3][3];
    R[0][0] = (m[1][1] * m[2][2] - m[1][2] * m[2][1]) * id, R[0][1] = (m[0][2] * m[2][1] - m[0][1] * m[2][2]) * id;
    R[0][2] = (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * id, R[1][0] = (m[1][2] * m[2][0] - m[1][0] * m[2][2]) * id;
    R[1][1] = (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * id, R[1][2] = (m[0][2] * m[1][0] - m[0][0] * m[1][2]) * id;
    R[2][0] = (m[1][0] * m[2][1] - m[1][1] * m[2][0]) * id, R[2][1] = (m[0][1] * m[2][0] - m[0][0] * m[2][1]) * id;
    R[2][2] = (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * id;
    for (int r = 0; r < 3; r++) {
        for (int c = 0; c < 3; c++) inv[r * 4 + c] = R[r][c];
        inv[r * 4 + 3] = -(R[r][0] * m[0][3] + R[r][1] * m[1][3] + R[r][2] * m[2][3]);
    }
    return 1;
}

// the vertices written last still there (the model not freed or loaded again)
static int intact(void) {
    for (int i = 0; i < WH.n; i++) {
        if (!rd_ok(WH.pos[i], 12)) return 0;
        const float *p = (const float *)(uintptr_t)WH.pos[i];
        if (p[0] != WH.last[i].x || p[1] != WH.last[i].y || p[2] != WH.last[i].z) return 0;
    }
    return 1;
}

static void put(float ang) {
    // about the axis (toward the driver) by -ang: the wheel turns clockwise as the driver sees it for a positive angle
    float c = cosf(-ang), s = sinf(-ang), x = WH.axis.x, y = WH.axis.y, z = WH.axis.z;
    float M[9] = {c + x * x * (1 - c), x * y * (1 - c) - z * s, x * z * (1 - c) + y * s,
                  y * x * (1 - c) + z * s, c + y * y * (1 - c), y * z * (1 - c) - x * s,
                  z * x * (1 - c) - y * s, z * y * (1 - c) + x * s, c + z * z * (1 - c)};
    int zero = ang == 0;
#define ROT(v) p3(M[0] * (v).x + M[1] * (v).y + M[2] * (v).z, M[3] * (v).x + M[4] * (v).y + M[5] * (v).z, \
                  M[6] * (v).x + M[7] * (v).y + M[8] * (v).z)
    for (int i = 0; i < WH.n; i++) {
        P3 p = WH.p0[i];
        if (!zero) {
            P3 d = ROT(psub(p, WH.c));
            p = p3(WH.c.x + d.x, WH.c.y + d.y, WH.c.z + d.z);
        }
        float *q = (float *)(uintptr_t)WH.pos[i];
        q[0] = p.x, q[1] = p.y, q[2] = p.z;
        WH.last[i] = p3(q[0], q[1], q[2]);
        if (WH.nrm[i]) {
            P3 n = dec1010(WH.n0[i]);
            *(uint32_t *)(uintptr_t)WH.nrm[i] = zero ? WH.n0[i] : enc1010(ROT(n), WH.n0[i]);
        }
        if (WH.tan[i]) {
            P3 t = dec1010(WH.t0[i]);
            *(uint32_t *)(uintptr_t)WH.tan[i] = zero ? WH.t0[i] : enc1010(ROT(t), WH.t0[i]);
        }
    }
#undef ROT
    WH.angle = ang, WH.writes++;
}

static void drop(const char *why) {
    if (WH.n && intact() && WH.angle != 0) put(0);
    if (WH.n) rt_log("vr: wheel: %s (%llu writes)", why, (unsigned long long)WH.writes);
    WH.n = 0, WH.kart = 0, WH.fskl = 0, WH.angle = 0, WH.writes = 0;
}

static void find(uint64_t kart, const float wc[3]) {
    uint64_t f = vr_body_find_fskl(kart), m = f ? find_fmdl(f) : 0;
    float inv[12];
    if (!m || !root_inv(kart, inv)) {
        rt_log("vr: wheel: the kart's model not found (skeleton %llx): the wheel stays", (unsigned long long)kart);
        return;
    }
    P3 hc = p3(inv[0] * wc[0] + inv[1] * wc[1] + inv[2] * wc[2] + inv[3], inv[4] * wc[0] + inv[5] * wc[1] + inv[6] * wc[2] + inv[7],
                 inv[8] * wc[0] + inv[9] * wc[1] + inv[10] * wc[2] + inv[11]);
    // the shapes: the FMDL's array of FSHP (96 bytes each)
    uint64_t sa = 0;
    for (int k = 1; k < 16 && !sa; k++) {
        uint64_t q = rd64(m + (uint64_t)k * 8);
        if (rd_ok(q, 0x60) && rd32(q) == 0x50485346u) sa = q;
    }
    int ns = 0;
    while (ns < 64 && rd_ok(sa + (uint64_t)ns * 0x60, 0x60) && rd32(sa + (uint64_t)ns * 0x60) == 0x50485346u) ns++;
    Rim best = {0};
    int bs = -1;
    for (int i = 0; i < ns; i++) {
        Shape S;
        if (!shape_open(sa + (uint64_t)i * 0x60, &S)) continue;
        Rim r = rim_of(&S, hc);
        if (r.ok && (!best.ok || r.dist < best.dist)) best = r, bs = i;
        free(S.root);
    }
    if (!best.ok) {
        rt_log("vr: wheel: no rim hc the hands' (%.2f %.2f %.2f in the model) in the kart's %d shapes: the wheel stays",
               hc.x, hc.y, hc.z, ns);
        return;
    }
    // toward the driver: from the rim's centre to the hands' side (the driver behind it, the model's -z)
    if (best.n.z > 0) best.n = p3(-best.n.x, -best.n.y, -best.n.z);
    // every piece of every shape inside the rim's cylinder
    int n = 0, pieces = 0;
    for (int i = 0; i < ns && n < MAXV; i++) {
        Shape S;
        if (!shape_open(sa + (uint64_t)i * 0x60, &S)) continue;
        char *done = calloc(S.nv, 1), *in = calloc(S.nv, 1);
        for (uint32_t v = 0; v < S.nv && done && in; v++) {
            int r = S.root[v];
            if (r < 0 || done[r]) continue;
            done[r] = 1;
            int ok = 1, cnt = 0;
            for (uint32_t u = 0; u < S.nv && ok; u++)
                if (S.root[u] == r) {
                    P3 d = psub(vpos(&S, u), best.c);
                    float a = pdot(d, best.n), rad = plen(p3(d.x - a * best.n.x, d.y - a * best.n.y, d.z - a * best.n.z));
                    ok = fabsf(a) < 0.07f && rad < best.r + 0.03f, cnt++;
                }
            if (!ok || n + cnt > MAXV) continue;
            in[r] = 1, pieces++;
            for (uint32_t u = 0; u < S.nv; u++)
                if (S.root[u] == r) {
                    uint64_t a = (uint64_t)u * S.stride;
                    WH.pos[n] = S.vb + a, WH.p0[n] = WH.last[n] = vpos(&S, u);
                    WH.nrm[n] = S.nb ? S.nb + a : 0, WH.tan[n] = S.tb ? S.tb + a : 0;
                    WH.n0[n] = S.nb ? rd32(S.nb + a) : 0, WH.t0[n] = S.tb ? rd32(S.tb + a) : 0;
                    n++;
                }
        }
        free(done), free(in), free(S.root);
    }
    WH.n = n, WH.c = best.c, WH.axis = best.n, WH.r = best.r, WH.kart = kart, WH.fskl = f, WH.angle = 0, WH.writes = 0;
    float tilt = atan2f(best.n.y, -best.n.z);
    vr_body_wheel_tilt(tilt);
    rt_log("vr: wheel: the rim in shape %d, %.2f m in radius at %.3f %.3f %.3f (the hands' %.3f %.3f %.3f), axis %.2f %.2f "
           "%.2f (tilted %.0f degrees): %d pieces, %d vertices turned with the hands",
           bs, best.r, best.c.x, best.c.y, best.c.z, hc.x, hc.y, hc.z, best.n.x, best.n.y, best.n.z, tilt * 57.2958f,
           pieces, n);
}

// Each race frame in first person, after the body (vr_fp.c): the kart skeleton (0: none), the hands' wheel in the
// world (the driver's as it sat), the wheel's angle (radians, clockwise as the driver sees it)
void vr_wheel_frame(uint64_t kart, const float wc[3], float angle) {
    static unsigned ver;
    if (!WH.init || ver != cfg_version()) {   // again when the menu changed a setting
        ver = cfg_version();
        int off = !rt_knob("VR_WHEEL_TURN", "1");
        if (off && !WH.off && WH.n) drop("turned off");
        WH.init = 1, WH.off = off;
    }
    if (WH.off) return;
    if (WH.n && kart != WH.kart) drop(kart ? "another kart" : "the kart lost");
    if (!kart) return;
    if (!WH.n) {
        if (!wc) return;   // the hands' wheel not known yet
        uint64_t now = plat_now_ns();
        if (kart == WH.tried_kart && now - WH.tried_ns < 10000000000ull) return;   // tried: again in 10 s
        WH.tried_kart = kart, WH.tried_ns = now;
        find(kart, wc);
        if (!WH.n) return;
    }
    if (!isfinite(angle)) angle = 0;
    if (fabsf(angle - WH.angle) < 0.003f && !(angle == 0 && WH.angle != 0)) return;
    if (!intact()) {
        rt_log("vr: wheel: the kart's vertices changed under it (the model freed or loaded again): forgotten");
        WH.n = 0, WH.kart = 0, WH.tried_kart = kart, WH.tried_ns = plat_now_ns();
        return;
    }
    if (fabsf(angle) < 0.003f) angle = 0;
    put(angle);
}

void vr_wheel_lost(void) {
    if (WH.n) drop("the kart lost");
}

// The rim found, in the world this frame (by the kart's root bone, as the vertices are drawn): its centre, its axis
// (toward the driver, unit) and its radius. 0 when none.
int vr_wheel_rim(float c[3], float n[3], float *r) {
    if (WH.off || !WH.n || !WH.kart || !rd_ok(WH.kart, 0x40)) return 0;
    const float *b = (const float *)(uintptr_t)WH.kart;   // 4x4 by columns
    const float p[3] = {WH.c.x, WH.c.y, WH.c.z}, a[3] = {WH.axis.x, WH.axis.y, WH.axis.z};
    float l = 0, s = 0;
    for (int i = 0; i < 3; i++) {
        c[i] = b[i] * p[0] + b[4 + i] * p[1] + b[8 + i] * p[2] + b[12 + i];
        n[i] = b[i] * a[0] + b[4 + i] * a[1] + b[8 + i] * a[2];
        l += n[i] * n[i], s += b[i] * b[i];
    }
    l = sqrtf(l), s = sqrtf(s);
    if (!(l > 1e-6f) || !(s > 1e-6f) || !isfinite(c[0] + c[1] + c[2])) return 0;
    for (int i = 0; i < 3; i++) n[i] /= l;
    *r = WH.r * s;
    return 1;
}
