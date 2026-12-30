# SPDX-License-Identifier: GPL-3.0-or-later
"""Measure VR double vision from MKW_VR_SHOTS captures, without anyone in the headset.

The game saves eye pictures (vrshots/sNNNN_L.png / _R.png, half size; alternate-eye rendering: one eye a frame) and
logs, for each, the field of view it was drawn with and the game camera's view (world to eye, rows). For each right-eye
picture, the left-eye pictures just before and after are brought to its orientation (a reprojection at infinity by the
rotation between the views and the two fields of view), and image features are matched between them. The left eye's
position of a feature at the right picture's time is the mean of its two positions (the game's motion between frames
cancels to first order). Between two correct eyes a feature then:

  - sits at the same height in both (no vertical disparity),
  - is no further right in the right eye than in the left (x_right - x_left <= 0: in front of infinity, never beyond),
  - in the sky and distant scenery, sits at the same place (no disparity).

A feature that breaks this is drawn for the wrong eye somewhere: a shadow cast to opposite sides of its kart in the two
eyes, a sky drawn with one eye's camera in both, an effect left with the game camera. The report counts them per pair,
in the upper band (sky) and below; pictures with --out mark them (red: beyond infinity, yellow: vertical).

  uv run --with numpy --with pillow --with opencv-python python tools/vr_doubles.py <game dir> [--log LOG] [--out DIR] [--native]

Useful with MKW_VR_FAKE_HEAD=1 (the idle headset's head straight ahead, so the kart and its shadow are in view) and
MKW_VR_FAKE_YAW=<degrees>:<seconds> (the head turned to and fro). Example, from the game directory:

  MKW_VR=1 MKW_QUICK_RACE=gp MKW_VR_SHOTS=1500:9 MKW_VR_FAKE_HEAD=1 timeout 70 ./mkw.exe --play > run.txt
"""
import argparse
import math
import os
import re
import sys

import cv2
import numpy as np


def parse(log):
    shots = {}
    pat_e = re.compile(r"vrshot (\S+) eye (\d) pos (\S+) (\S+) (\S+) quat (\S+) (\S+) (\S+) (\S+) fov (\S+) (\S+) (\S+) (\S+)")
    pat_v = re.compile(r"vrshot (\S+) view((?: \S+){12})")
    pat_f = re.compile(r"vrshot (\S+) frame (\d+)")
    with open(log, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = pat_e.search(line)
            if m:
                d = shots.setdefault(m.group(1), {})
                d["eye"] = int(m.group(2))
                d["fov"] = [float(x) for x in m.group(10, 11, 12, 13)]   # left, right, up, down (radians)
                continue
            m = pat_f.search(line)
            if m:
                shots.setdefault(m.group(1), {})["frame"] = int(m.group(2))
                continue
            m = pat_v.search(line)
            if m:
                v = np.array([float(x) for x in m.group(2).split()]).reshape(3, 4)
                shots.setdefault(m.group(1), {})["view"] = v
    return [(p, d) for p, d in sorted(shots.items()) if "fov" in d and "view" in d]


def rot_of(v):
    r = v[:, :3].copy()
    for i in range(3):
        r[i] /= np.linalg.norm(r[i])
    return r   # world to eye


def K(fov, w, h):
    """Tangent-plane point (tx, ty, 1) to pixel (x right, y down)."""
    l, r, u, d = (math.tan(a) for a in fov)
    return np.array([[w / (r - l), 0, -l * w / (r - l)], [0, -h / (u - d), u * h / (u - d)], [0, 0, 1]])


def h_inf(da, db, w, h):
    """Pixel of picture a to pixel of picture b for a direction at infinity."""
    F = np.diag([1.0, 1.0, -1.0])   # the camera looks down -z
    return K(db["fov"], w, h) @ F @ rot_of(db["view"]) @ rot_of(da["view"]).T @ F @ np.linalg.inv(K(da["fov"], w, h))


SIFT = cv2.SIFT_create(6000)


def features(img):
    return SIFT.detectAndCompute(img, None)


def match(fa, fb):
    ka, da = fa
    kb, db = fb
    if da is None or db is None or len(da) < 2 or len(db) < 2:
        return {}
    out = {}
    for m, n in cv2.BFMatcher().knnMatch(da, db, k=2):
        if m.distance < 0.7 * n.distance:
            out[m.queryIdx] = kb[m.trainIdx].pt
    return out


def measure(game, shots, i, outdir, band=0.3, tol=2.5, native=None):
    """Picture i against the other eye's pictures i-1 and i+1; disparities as right minus left. native: both eyes are
    drawn from each frame (MKW_VR_NATIVE_STEREO): the index of the left picture of the right one's own frame, alone."""
    (pr, dr), (p0, d0), (p1, d1) = shots[i], shots[i - 1], shots[i + 1 if i + 1 < len(shots) else i - 1]
    if native is not None:
        (p0, d0) = (p1, d1) = shots[native]
    R = cv2.imread(os.path.join(game, pr), cv2.IMREAD_GRAYSCALE)
    L0 = cv2.imread(os.path.join(game, p0), cv2.IMREAD_GRAYSCALE)
    L1 = cv2.imread(os.path.join(game, p1), cv2.IMREAD_GRAYSCALE)
    h, w = R.shape
    fr = features(R)
    m0, m1 = match(fr, features(L0)), match(fr, features(L1))
    # each left position brought to the right picture's orientation (at infinity: rotation only)
    H0, H1 = h_inf(d0, dr, w, h), h_inf(d1, dr, w, h)
    pts, dis = [], []
    for k in set(m0) & set(m1):
        a = cv2.perspectiveTransform(np.float32([[m0[k]]]), H0)[0, 0]
        b = cv2.perspectiveTransform(np.float32([[m1[k]]]), H1)[0, 0]
        if np.hypot(*(a - b)) > 12:   # moved too much between the two left pictures to interpolate
            continue
        xr, yr = fr[0][k].pt
        pts.append((xr, yr))
        sign = 1 if dr["eye"] == 1 else -1
        dis.append((sign * (xr - (a[0] + b[0]) / 2), sign * (yr - (a[1] + b[1]) / 2)))
    pts, dis = np.array(pts).reshape(-1, 2), np.array(dis).reshape(-1, 2)
    up = pts[:, 1] < h * band
    beyond = dis[:, 0] > tol
    vert = np.abs(dis[:, 1]) > tol
    strong = (dis[:, 0] > 3 * tol) | (np.abs(dis[:, 1]) > 3 * tol)   # well past a matching error
    # a thing drawn for the wrong eye moves all its features alike; a feature matched to a look-alike elsewhere (the
    # item boxes, a fence) does not: count only those with a neighbour (within 100 px) off by the same (within 6 px)
    idx = np.flatnonzero(strong)
    coh = np.zeros(len(pts), bool)
    for j in idx:
        near = idx[(idx != j) & (np.hypot(*(pts[idx] - pts[j]).T) < 100) & (np.hypot(*(dis[idx] - dis[j]).T) < 6)]
        coh[j] = len(near) > 0
    strong = coh
    res = {"n": len(pts), "up": int(up.sum()), "low": int((~up).sum()),
           "beyond_up": int((beyond & up).sum()), "beyond_low": int((beyond & ~up).sum()),
           "vert_up": int((vert & up).sum()), "vert_low": int((vert & ~up).sum()),
           "strong_up": int((strong & up).sum()), "strong_low": int((strong & ~up).sum()),
           "sky_dx": float(np.median(dis[up, 0])) if up.any() else float("nan"),
           "sky_dy": float(np.median(dis[up, 1])) if up.any() else float("nan")}
    if outdir:
        img = cv2.cvtColor(R, cv2.COLOR_GRAY2BGR)
        for (x, y), (dx, dy), bad_x, bad_y in zip(pts, dis, beyond, vert):
            col = (0, 0, 255) if bad_x else (0, 255, 255) if bad_y else (0, 200, 0)
            sg = 1 if dr["eye"] == 1 else -1
            cv2.line(img, (int(x), int(y)), (int(x - sg * dx), int(y - sg * dy)), col, 1)
            cv2.circle(img, (int(x), int(y)), 4 if (bad_x or bad_y) else 2, col, -1)
        cv2.imwrite(os.path.join(outdir, os.path.basename(pr).replace(".png", "_doubles.png")), img)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("game")
    ap.add_argument("--log", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--tol", type=float, default=2.5, help="pixels (half size pictures) of disparity error allowed")
    ap.add_argument("--native", action="store_true", help="native stereo captures: each right picture with the left one of its frame")
    a = ap.parse_args()
    log = a.log or os.path.join(a.game, "logs", "mkw.log")
    shots = parse(log)
    if a.out:
        os.makedirs(a.out, exist_ok=True)
    rows = []
    for i in range(0 if a.native else 1, len(shots) - (0 if a.native else 1)):
        e = shots[i][1]["eye"]
        same = None
        if a.native:   # the left picture of the same frame (logged with the frame's number)
            fr = shots[i][1].get("frame")
            same = next((j for j in (i - 1, i + 1) if 0 <= j < len(shots) and shots[j][1]["eye"] == 0 and
                         fr is not None and shots[j][1].get("frame") == fr), None)
            if e != 1 or same is None:
                continue
        elif shots[i - 1][1]["eye"] == e or shots[i + 1][1]["eye"] == e:
            continue
        r = measure(a.game, shots, i, a.out, tol=a.tol, native=same)
        rows.append(r)
        print(f"{os.path.basename(shots[i][0])}: {r['n']:4d} features | sky {r['up']:4d}: beyond infinity "
              f"{r['beyond_up']:3d}, vertical {r['vert_up']:3d}, disparity {r['sky_dx']:+6.1f} {r['sky_dy']:+6.1f} px "
              f"| below {r['low']:4d}: beyond infinity {r['beyond_low']:3d}, vertical {r['vert_low']:3d} "
              f"| far off: sky {r['strong_up']}, below {r['strong_low']}")
    if not rows:
        sys.exit(f"vr_doubles: no picture between two of the other eye in {log}")
    tot = lambda k: sum(r[k] for r in rows)
    n_up, n_low = max(tot("up"), 1), max(tot("low"), 1)
    bad_up = (tot("beyond_up") + tot("vert_up")) / n_up
    bad_low = (tot("beyond_low") + tot("vert_low")) / n_low
    sky = np.nanmedian([abs(r["sky_dx"]) for r in rows] + [abs(r["sky_dy"]) for r in rows])
    print(f"\n{len(rows)} pictures: sky {100 * bad_up:.1f}% of features wrong, median disparity {sky:.1f} px; "
          f"below {100 * bad_low:.1f}% wrong")
    ok = True
    if sky > 3 or bad_up > 0.1 or tot("strong_up") / len(rows) >= 3:
        print("DOUBLE: the sky / far scenery is not drawn for each eye's own view")
        ok = False
    strong_low = tot("strong_low") / len(rows)
    print(f"features far off (over {3 * a.tol:.0f} px) below the horizon: {strong_low:.1f} a picture")
    if bad_low > 0.1 or strong_low >= 2:
        print("DOUBLE: scenery, shadows or effects below the horizon disagree between the eyes")
        ok = False
    if ok:
        print("OK: no double vision found")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
