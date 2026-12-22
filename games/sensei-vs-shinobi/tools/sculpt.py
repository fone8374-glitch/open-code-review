# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 alibaba/open-code-review Contributors
"""Sculpts the two fighters as signed distance fields and writes ../models.js.

Every garment is its own field, so seams between cloth, leather and skin stay crisp.
Characters face +Z in an A-pose, stand on y=0 and are about one unit tall.

    pip install numpy scipy scikit-image fast-simplification
    python3 sculpt.py [--draft]
"""
import base64
import json
import os
import sys
from multiprocessing import Pool

import fast_simplification
import numpy as np
from skimage.measure import marching_cubes

DRAFT = "--draft" in sys.argv
BONES = ["hips", "chest", "head", "dlR", "uaR", "elR", "laR", "dlL", "uaL", "elL", "laL",
         "thR", "knR", "shR", "ftR", "thL", "knL", "shL", "ftL", "tie"]
B = {b: i for i, b in enumerate(BONES)}


# ---------- distance field toolkit ----------
def v3(*a):
    return np.array(a, dtype=np.float32)


def length(q):
    return np.sqrt((q * q).sum(-1))


def ss(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b + (a - b) * h - k * h * (1 - h)


def smax(a, b, k):
    return -smin(-a, -b, k)


def union(k, *ds):
    d = ds[0]
    for e in ds[1:]:
        d = smin(d, e, k)
    return d


def cone(p, a, b, ra, rb):
    a, b = v3(*a), v3(*b)
    ab = b - a
    t = np.clip(((p - a) @ ab) / (ab @ ab), 0, 1)
    return length(p - (a + t[:, None] * ab)) - (ra + (rb - ra) * t)


def chain(p, pts, k=0.004):
    """Tapered tube through (x, y, z, radius) points."""
    d = None
    for q, r in zip(pts[:-1], pts[1:]):
        e = cone(p, q[:3], r[:3], q[3], r[3])
        d = e if d is None else smin(d, e, k)
    return d


def ell(p, c, r, rot=None):
    q = p - v3(*c)
    if rot is not None:
        q = q @ rot
    r = v3(*r)
    k0, k1 = length(q / r), length(q / (r * r))
    return k0 * (k0 - 1) / (k1 + 1e-9)


def box(p, c, h, r=0.004, rot=None):
    q = p - v3(*c)
    if rot is not None:
        q = q @ rot
    q = np.abs(q) - (v3(*h) - r)
    return length(np.maximum(q, 0)) + np.minimum(q.max(-1), 0) - r


def ball(p, c, r):
    return length(p - v3(*c)) - r


def frame(d, up):
    """Rotation whose columns are (side, along, normal) for a limb direction."""
    d = v3(*d) / np.linalg.norm(d)
    n = v3(*up) - d * (v3(*up) @ d)
    n /= np.linalg.norm(n)
    return np.stack([np.cross(d, n), d, n], 1)


def rx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], np.float32)


def ry(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], np.float32)


def rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], np.float32)


def mirror(p):
    q = p.copy()
    q[:, 0] = np.abs(q[:, 0])
    return q


def jag(t, n, seed=0):
    """Ragged torn-edge profile in [-1, 1] along a periodic coordinate."""
    x = t * n + seed
    saw = np.abs((x % 1) * 2 - 1) * 2 - 1
    x2 = t * n * 2.7 + seed * 3.1
    return 0.65 * saw + 0.35 * (np.abs((x2 % 1) * 2 - 1) * 2 - 1)


def along(p, a, b):
    a, b = v3(*a), v3(*b)
    d = (b - a) / np.linalg.norm(b - a)
    return (p - a) @ d, np.linalg.norm(b - a)


def around(p, a, b, ref=(0, 0, 1)):
    f = frame(v3(*b) - v3(*a), ref)
    q = (p - v3(*a)) @ f
    return np.arctan2(q[:, 0], q[:, 2])


def fist(p, wrist, elbow, s, side, up):
    """A closed fist continuing the forearm; `up` is the back-of-hand normal."""
    d = v3(*wrist) - v3(*elbow)
    f = frame(d, up)
    q = (p - v3(*wrist)) @ f / s
    w, u, v = q[:, 0] * side, q[:, 1], q[:, 2]
    q = np.stack([w, u, v], -1)
    out = union(0.012, cone(q, (0, -0.02, 0), (0, 0.012, 0), 0.021, 0.021), box(q, (0, 0.034, 0), (0.025, 0.026, 0.0135), 0.010))
    for i, wi in enumerate((-0.0186, -0.0063, 0.0060, 0.0178)):
        ln = (0.0, 0.0025, 0.001, -0.004)[i]
        f1 = cone(q, (wi, 0.052 + ln, 0.006), (wi, 0.066 + ln, -0.010), 0.0072, 0.0070)
        f2 = cone(q, (wi, 0.066 + ln, -0.010), (wi, 0.046, -0.0255), 0.0070, 0.0066)
        f3 = cone(q, (wi, 0.046, -0.0255), (wi, 0.032, -0.0185), 0.0066, 0.0060)
        fg = union(0.0035, f1, f2, f3, ball(q, (wi, 0.055 + ln, 0.0078), 0.0074))
        out = smin(out, fg, 0.0022)
    th = chain(q, [(-0.022, 0.010, -0.006, 0.0095), (-0.026, 0.034, -0.020, 0.0085), (-0.012, 0.048, -0.0315, 0.0076), (0.001, 0.050, -0.0325, 0.0066)])
    return smin(out, th, 0.004) * s


# ---------- skinning ----------
def bern(k):
    return (1 - k) ** 2, 2 * k * (1 - k), k * k


def skin(p, J, rigid=None):
    w = np.zeros((len(p), len(BONES)))
    if rigid:
        w[:, B[rigid]] = 1
        return w
    ch = ss(J["hips"][1] + 0.02, J["chest"][1] + 0.05, p[:, 1])
    w[:, 0], w[:, 1] = 1 - ch, ch
    hd = ss(J["head"][1] - 0.012, J["head"][1] + 0.022, p[:, 1] + (p[:, 2] < 0) * 0.0)
    for s, t in ((-1, "R"), (1, "L")):
        S, E, W = (v3(*J[k + t]) for k in ("ua", "la", "wr"))
        d = (E - S) / np.linalg.norm(E - S)
        nrm = d + v3(s * 0.9, 0.15, 0)
        nrm /= np.linalg.norm(nrm)
        # only cloth close to the limb follows it; flanks and hips stay with the torso
        r = J["armr"][0]
        reach = np.minimum(cone(p, S, E, 0, 0), cone(p, E, W + (W - E) * 0.6, 0, 0))
        m = ss(-0.042, 0.036, (p - S) @ nrm) * (1 - ss(r, r * 1.3, reach)) * (p[:, 0] * s > 0)
        a, b, c = bern(m)
        e = ss(-0.034, 0.034, (p - E) @ ((d + (W - E) / np.linalg.norm(W - E)) / 2))
        x, y, z = bern(e)
        w *= a[:, None]
        w[:, B["dl" + t]] += b
        w[:, B["ua" + t]] += c * x
        w[:, B["el" + t]] += c * y
        w[:, B["la" + t]] += c * z
    w *= (1 - hd)[:, None]
    w[:, 2] += hd
    for s, t in ((-1, "R"), (1, "L")):
        H, K, A = (v3(*J[k + t]) for k in ("th", "sh", "ft"))
        m = (1 - ss(H[1] - 0.075, H[1] + 0.028, p[:, 1])) * ss(-0.012, 0.012, p[:, 0] * s) * (np.abs(p[:, 0]) < 0.2)
        k = 1 - ss(-0.038, 0.038, p[:, 1] - K[1])
        x, y, z = bern(k)
        a = 1 - ss(A[1] - 0.012, A[1] + 0.022, p[:, 1])
        w *= (1 - m)[:, None]
        w[:, B["th" + t]] += m * x * (1 - a)
        w[:, B["kn" + t]] += m * y * (1 - a)
        w[:, B["sh" + t]] += m * z * (1 - a)
        w[:, B["ft" + t]] += m * a
    return w


# ---------- meshing ----------
def hexc(h):
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], float)


class Garment:
    def __init__(self, name, fn, lo, hi, color, tris, spec=0.0, res=0.0036, rigid=None, group="body", smooth=None, over=True):
        self.__dict__.update(locals())


def surface(fn, lo, hi, res):
    lo, hi = np.array(lo, float), np.array(hi, float)
    n = np.maximum(np.ceil((hi - lo) / res).astype(int) + 1, 4)
    ax = [np.linspace(lo[i], lo[i] + res * (n[i] - 1), n[i], dtype=np.float32) for i in range(3)]
    # coarse pass first: only cells near the surface get the full-resolution field
    st = 4
    cx = [a[::st] for a in ax]
    G = np.stack(np.meshgrid(*cx, indexing="ij"), -1).reshape(-1, 3)
    near = (np.abs(evaluate(fn, G)) < res * st * 2.4).reshape([len(c) for c in cx])
    vol = np.full(n, 1.0, np.float32)
    mask = np.zeros(n, bool)
    for i, j, k in np.argwhere(near):
        mask[max(0, i * st - st):i * st + st + 1, max(0, j * st - st):j * st + st + 1, max(0, k * st - st):k * st + st + 1] = True
    # far cells only need the right sign
    far = np.sign(evaluate(fn, G)).reshape([len(c) for c in cx])
    full = np.repeat(np.repeat(np.repeat(far, st, 0), st, 1), st, 2)[:n[0], :n[1], :n[2]]
    vol[...] = full
    ii = np.argwhere(mask)
    pts = np.stack([ax[0][ii[:, 0]], ax[1][ii[:, 1]], ax[2][ii[:, 2]]], -1)
    vol[mask] = evaluate(fn, pts)
    v, f, _, _ = marching_cubes(vol, 0.0, spacing=(res,) * 3)
    return v + lo, f.astype(np.int64)


def evaluate(fn, p, n=400000):
    p = p.astype(np.float32)
    return np.concatenate([fn(p[i:i + n]) for i in range(0, len(p), n)]) if len(p) else np.zeros(0)


def gradient(fn, p, e=0.0016):
    g = np.stack([evaluate(fn, p + d) - evaluate(fn, p - d) for d in np.eye(3) * e], -1)
    return g / (np.linalg.norm(g, axis=1)[:, None] + 1e-9)


def build(job):
    who, idx = job
    ch = CHARS[who]()
    g = ch["garments"][idx]
    res = g.res * (1.7 if DRAFT else 1)
    v, f = surface(g.fn, g.lo, g.hi, res)
    if len(f) > g.tris:
        v, f = fast_simplification.simplify(v.astype(np.float32), f.astype(np.int32), target_reduction=1 - g.tris / len(f), agg=3)
    v = v.astype(float)
    n = gradient(g.fn, v)
    # drop what other garments cover; it would only poke through when limbs bend
    hide = np.zeros(len(v), bool)
    occ = np.zeros(len(v))
    others = [o for o in ch["garments"] if o.group == "body"]
    for h, k in ((0.008, 0.36), (0.02, 0.26), (0.045, 0.18), (0.085, 0.10)):
        q = v + n * h
        d = np.full(len(v), 1.0)
        for o in others:
            near = np.all((q > np.array(o.lo) - 0.02) & (q < np.array(o.hi) + 0.02), axis=1)
            if near.any():
                d[near] = np.minimum(d[near], evaluate(o.fn, q[near]))
        occ += k * np.clip((h - d) / h, 0, 1.4)
    if g.group == "body":
        for o in others:
            if o.name == g.name:
                continue
            near = np.all((v > np.array(o.lo)) & (v < np.array(o.hi)), axis=1)
            if near.any():
                hide[near] |= evaluate(o.fn, v[near]) < -0.0055
    keep = ~hide[f].all(1)
    f = f[keep]
    u, inv = np.unique(f, return_inverse=True)
    v, n, occ, f = v[u], n[u], occ[u], inv.reshape(-1, 3)
    if g.smooth is not None:
        c, amt = g.smooth
        e = v - np.array(c)
        e /= np.linalg.norm(e, axis=1)[:, None]
        n = n * (1 - amt) + e * amt
        n /= np.linalg.norm(n, axis=1)[:, None]
    col = g.color(v, n) if callable(g.color) else np.tile(hexc(g.color), (len(v), 1))
    ao = np.clip(1 - occ, 0.12, 1)
    w = skin(v, ch["joints"], g.rigid if isinstance(g.rigid, str) else None)
    if callable(g.rigid):
        w = g.rigid(v, w)
    return dict(name=g.name, group=g.group, over=g.over, v=v, n=n, f=f, c=col, ao=ao, spec=np.full(len(v), g.spec), w=w)


def pack(a):
    return base64.b64encode(a.tobytes()).decode()


def assemble(ch, parts):
    out = {"scale": ch["scale"], "height": ch["height"], "joints": {k: [round(float(x), 4) for x in p] for k, p in ch["joints"].items()}, "head": ch["head"], "groups": {}}
    for grp in ("body", "extra"):
        ps = [p for p in parts if p["group"] == grp]
        if not ps:
            continue
        off = np.cumsum([0] + [len(p["v"]) for p in ps])
        v = np.vstack([p["v"] for p in ps])
        n = np.vstack([p["n"] for p in ps])
        w = np.vstack([p["w"] for p in ps])
        f = np.vstack([p["f"] + o for p, o in zip(ps, off)])
        top = np.argsort(-w, axis=1)[:, :4]
        tw = np.take_along_axis(w, top, 1)
        tw /= tw.sum(1)[:, None]
        q = np.round(tw * 255).astype(int)
        q[:, 0] += 255 - q.sum(1)
        c = np.vstack([p["c"] for p in ps])
        m = np.stack([np.concatenate([p["ao"] for p in ps]), np.concatenate([p["spec"] for p in ps])], -1)
        assert len(v) < 65536
        out["groups"][grp] = dict(pos=pack(np.round(v * 30000).astype("<i2")), nor=pack(np.round(n * 127).astype("i1")), col=pack(np.clip(np.round(c), 0, 255).astype("u1")),
                                  mat=pack(np.round(m * 255).astype("u1")), si=pack(top.astype("u1")), sw=pack(q.astype("u1")), idx=pack(f.astype("<u2")))
        if grp == "body":
            ov = np.concatenate([np.full(len(p["f"]), p["over"]) for p in ps])
            hd = np.concatenate([np.full(len(p["f"]), p["name"] == "head") for p in ps])
            fn = n[f].mean(1)
            sel = ov & (fn[:, 2] > np.where(hd, 0.02, 0.12))
            of, oh = f[sel], hd[sel]
            key = of.ravel().astype(np.int64) * 2 + np.repeat(oh, 3)
            u, inv = np.unique(key, return_inverse=True)
            vi, h = u // 2, (u % 2).astype(bool)
            hx, hy, hs = ch["head"]
            uu = np.where(h, (v[vi, 0] - hx) / hs * 0.5 + 0.25, (v[vi, 0] + 0.5) * 0.5 + 0.5)
            vv = np.where(h, (v[vi, 1] - hy) / hs + 0.5, v[vi, 1] / 1.04)
            out["overlay"] = dict(vi=pack(vi.astype("<u2")), uv=pack(np.round(np.clip(np.stack([uu, vv], -1), 0, 1) * 65535).astype("<u2")), idx=pack(inv.reshape(-1, 3).astype("<u2")))
        print("  ", grp, len(v), "verts", len(f), "tris")
    return out


# ---------- the Sensei: a mountain of a teacher in a worn-out three-piece ----------
def sensei():
    J = dict(hips=(0, .505, -.004), chest=(0, .590, -.004), head=(0, .852, -.008),
             uaR=(-.152, .784, -.008), laR=(-.248, .656, -.016), wrR=(-.330, .546, .004),
             uaL=(.152, .784, -.008), laL=(.248, .656, -.016), wrL=(.330, .546, .004),
             thR=(-.064, .490, 0), shR=(-.084, .275, .006), ftR=(-.096, .055, -.014),
             thL=(.064, .490, 0), shL=(.084, .275, .006), ftL=(.096, .055, -.014), tie=(0, .792, .075), armr=(.064, 0, 0))
    S, E, W = J["uaL"], J["laL"], J["wrL"]
    K, A = J["shL"], J["ftL"]

    def trunk(p):
        q = mirror(p)
        d = union(.045, ell(p, (0, .748, -.012), (.132, .088, .080)), ell(p, (0, .640, .004), (.102, .100, .074)), ell(p, (0, .535, .000), (.094, .062, .070)))
        d = smin(d, ell(q, (.100, .712, -.024), (.050, .090, .056), rz(-.22)), .035)
        d = smin(d, ell(q, (.056, .752, .044), (.066, .046, .042), ry(.28)), .022)
        d = smin(d, cone(q, (0, .848, -.022), (.128, .802, -.018), .040, .034), .030)
        return d

    def arm(p, grow=0.0):
        q = mirror(p)
        d = union(.022, ball(q, (S[0] + .010, S[1] - .002, S[2]), .059 + grow), cone(q, S, E, .050 + grow, .040 + grow))
        d = smin(d, ell(q, (.206, .722, .016), (.030, .056, .030), rz(.66)), .022) - 0
        d = smin(d, ell(q, (.212, .712, -.036), (.030, .058, .028), rz(.66)), .024)
        return d

    def fore(p):
        q = mirror(p)
        d = union(.020, cone(q, E, W, .040, .0262), ell(q, (.270, .628, -.004), (.040, .056, .036), rz(.64)), ell(q, (.262, .626, -.026), (.027, .050, .025), rz(.64)))
        return smin(d, ball(q, (E[0] + .002, E[1], E[2] - .010), .036), .012)

    def shirt(p):
        q = mirror(p)
        t, L = along(q, S, E)
        a = around(q, S, E)
        side = np.where(p[:, 0] > 0, 1.0, 2.3)
        ar = arm(p, .004)
        crease = .0030 * np.sin(t * 150 + a * 2 + side) * np.exp(-((t - .125) / .035) ** 2) + .0022 * np.sin(a * 5 + t * 60 + side * 2) * np.exp(-((t - .06) / .05) ** 2)
        ar = ar - crease
        cut = t - (L * np.where(p[:, 0] > 0, .80, .60) + .020 * jag(a / (2 * np.pi), 7, side))
        ar = smax(ar, cut, .0025)
        tr = np.minimum(trunk(p), smax(waist(p), p[:, 1] - .56, .02)) - .003 - .0026 * np.sin(p[:, 1] * 165 + np.sin(p[:, 0] * 26) * 2.2) * np.exp(-((p[:, 1] - .555) / .035) ** 2)
        d = smin(tr, ar, .016)
        # open collar and a rip across the left shoulder
        vee = np.maximum(np.abs(p[:, 0]) - (p[:, 1] - .752) * .52, -(p[:, 2] - .0))
        d = smax(d, -vee, .003)
        rp = ell(p, (.176, .792, .052), (.034, .009 + 0 * 1, .06), rz(-.7)) + .004 * jag(p[:, 0] * 14 + p[:, 1] * 9, 3)
        d = smax(d, -rp, .002)
        rp2 = ell(p, (-.150, .770, .070), (.026, .007, .05), rz(.9)) + .003 * jag(p[:, 0] * 16 + p[:, 1] * 9, 3)
        d = smax(d, -rp2, .002)
        return smax(d, .520 - p[:, 1], .004)

    def collar(p):
        r = np.hypot(p[:, 0], (p[:, 2] + .012) * .96)
        a = np.abs(np.arctan2(p[:, 0], p[:, 2] + .012))
        y = p[:, 1] - .016 * np.cos(a) * -1
        rad = .0545 + (.872 - y) * .42
        lo = .846 - .046 * np.exp(-((a - .56) / .30) ** 2)
        d = np.abs(r - rad) - .0030
        d = smax(d, y - .876, .003)
        d = smax(d, lo - y, .003)
        return smax(d, (.27 + (y - .84) * 1.5 - a) * .05, .003) * .8

    def vest(p):
        q = mirror(p)
        d = smin(trunk(p), smax(waist(p) + .004, p[:, 1] - .575, .02), .02) - .0085 - .0016 * np.sin(p[:, 1] * 120 + p[:, 0] * 40) * np.exp(-((p[:, 1] - .59) / .03) ** 2)
        w = (p[:, 1] - .640) * .60
        d = smax(d, -np.maximum(q[:, 0] - w, -p[:, 2]), .003)
        hole = cone(q, (.166, .800, -.010), (.255, .700, -.010), .072, .080)
        d = smax(d, -hole, .004)
        d = smax(d, p[:, 1] - (.822 - .30 * np.maximum(q[:, 0] - .07, 0)), .004)
        hem = np.where(p[:, 2] > 0, .552 - .036 * np.exp(-((q[:, 0] - .036) / .024) ** 2), .546)
        d = smax(d, hem - p[:, 1], .003)
        seam = np.maximum(np.abs(p[:, 0] - .006) - .0016, -p[:, 2])
        return smax(d, -np.maximum(seam, -(d + .004)), .0015)

    def lapel(p):
        q = mirror(p)
        w = (q[:, 1] - .640) * .60
        band = np.abs(q[:, 0] - w - .011) - .0125 * ss(.640, .70, q[:, 1]) - .002
        d = np.abs(trunk(p) - .0115) - .0032
        d = smax(d, band * .85, .002)
        d = smax(d, .640 - p[:, 1], .003)
        d = smax(d, p[:, 1] - .800, .003)
        return np.maximum(d, -p[:, 2] + .01)

    zs = {}

    def front(x, y):
        k = (x, y)
        if k not in zs:
            z = np.linspace(.16, 0, 400, dtype=np.float32)
            d = trunk(np.stack([np.full(400, x), np.full(400, y), z], -1).astype(np.float32)) - .0085
            zs[k] = float(z[np.argmax(d < 0)])
        return zs[k]

    def buttons(p):
        d = None
        for i, y in enumerate((.624, .594, .564)):
            e = ell(p, (.0, y, front(0, y) + .001), (.0065, .0065, .0035))
            d = e if d is None else np.minimum(d, e)
        return d

    def tie(p):
        knot = box(p, (.004, .790, front(.0, .775) - .012), (.0155, .015, .011), .006, rx(.35))
        knot = smax(knot, np.abs(p[:, 0] - .004) - (.012 + (p[:, 1] - .776) * .22), .003)
        pts = [(.004, .782), (.006, .745), (.010, .70), (.017, .655), (.026, .612), (.034, .585)]
        d = None
        for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
            z0, z1 = front(0, y0) + .006, front(0, y1) + .006
            mid = v3((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2)
            dr = v3(x1 - x0, y1 - y0, z1 - z0)
            f = frame(dr, (0, 0, 1))
            q = (p - mid) @ f
            ln = np.linalg.norm(dr) / 2
            hw = np.interp(p[:, 1], [.585, .612, .70, .782], [.0235, .0250, .0175, .0100])
            e = np.maximum(np.maximum(np.abs(q[:, 0]) - hw, np.abs(q[:, 1]) - ln - .004), np.abs(q[:, 2]) - .0034)
            d = e if d is None else smin(d, e, .003)
        x = p[:, 0] - (.017 + (.655 - p[:, 1]) * .24)
        d = smax(d, .566 + np.abs(x) * .95 - p[:, 1] + .004 * jag(p[:, 0] * 30, 2), .002)
        return np.minimum(knot, d * .9)

    def neckloop(p):
        a = np.arctan2(p[:, 0], p[:, 2] + .012)
        r = np.hypot(p[:, 0], p[:, 2] + .012)
        d = np.hypot(r - .066 - .004 * np.cos(a), (p[:, 1] - (.834 - .030 * np.cos(a))) * .55) - .0055
        return smax(d, .802 - p[:, 1], .002)

    def leg(p):
        q = mirror(p)
        d = union(.030, cone(q, (.058, .505, -.004), K, .068, .049), ell(q, (.080, .400, .022), (.050, .095, .044), rz(-.08)), cone(q, K, (A[0], .075, A[2] + .004), .046, .040))
        d = smin(d, ell(q, (.090, .215, -.022), (.034, .070, .032)), .024)
        return d

    def waist(p):
        q = mirror(p)
        d = union(.030, ell(p, (0, .520, -.004), (.100, .060, .076)), cone(q, (.058, .505, -.004), K, .068, .049))
        return smax(d, -trunk(p) - .5, .01)

    def trousers(p):
        q = mirror(p)
        sd = np.where(p[:, 0] > 0, 0.0, 1.7)
        a = np.arctan2(q[:, 0] - .088, q[:, 2])
        y = p[:, 1]
        d = smin(leg(p), ell(p, (0, .520, -.004), (.098, .052, .074)), .030)
        d = smin(d, ell(q, (.046, .492, -.048), (.044, .048, .036)), .026)
        fold = .0034 * np.sin(y * 150 + a * 1.6 + sd) * np.exp(-((y - .275) / .035) ** 2) + .0048 * np.sin(y * 175 + a * 1.2 + sd) * np.exp(-((y - .085) / .028) ** 2) + .0028 * np.sin(y * 70 + q[:, 0] * 60 + sd) * np.exp(-((y - .455) / .035) ** 2)
        d = d - fold - .002
        crease = np.exp(-(((q[:, 0] - (.064 + (.49 - y) * .078)) / .0045) ** 2)) * (q[:, 2] > 0) * ss(.44, .40, y) * ss(.05, .1, y)
        d = d - .0030 * crease
        rip = ell(p, (-.088, .285, .062), (.027, .011, .05), rz(.16)) + .0045 * jag(p[:, 0] * 22, 3, .4)
        d = smax(d, -rip, .0022)
        rip = ell(p, (.078, .365, .080), (.022, .007, .05), rz(-.3)) + .004 * jag(p[:, 0] * 24, 3, .1)
        d = smax(d, -rip, .0022)
        fray = .040 + .006 * jag(a / (2 * np.pi), 9, sd)
        return smax(smax(d, fray - y, .003), y - .528, .003)

    def underskin(p):
        d = np.minimum(trunk(p), np.minimum(arm(p), fore(p)))
        d = np.minimum(d, smax(leg(p) + .003, p[:, 1] - .46, .003))
        return smin(d, cone(p, (0, .800, -.014), (0, .872, -.012), .046, .043), .014)

    def hands(p):
        out = None
        for s in (1, -1):
            e = fist(p, (W[0] * s, W[1], W[2]), (E[0] * s, E[1], E[2]), 1.22, s, (s * .55, .15, .82))
            out = e if out is None else np.minimum(out, e)
        return out

    def armskin(p):
        return smin(underskin(p), hands(p), .012)

    def wraps(p):
        out = None
        for s in (1, -1):
            f = frame(v3(s * (W[0] - E[0]), W[1] - E[1], W[2] - E[2]), (s * .55, .15, .82))
            q = (p - v3(s * W[0], W[1], W[2])) @ f / 1.22
            u = q[:, 1]
            d = hands(p) - .0032 - .0011 * np.sin((u + q[:, 0] * .35) * 520)
            d = smax(d, u * 1.22 - .049, .002)
            d = smax(d, -.026 - u * 1.22, .002)
            d = np.where(p[:, 0] * s > 0, d, 1.0)
            out = d if out is None else np.minimum(out, d)
        return out

    def head(p):
        q = mirror(p)
        d = union(.018, ell(p, (0, .9440, -.011), (.0505, .0520, .0640)), box(p, (0, .9120, .013), (.0400, .0420, .0400), .024))
        d = smin(d, box(p, (0, .8780, .021), (.0330, .0180, .0330), .013), .012)
        d = smin(d, box(p, (0, .8625, .0445), (.0165, .0095, .0125), .0075), .010)
        d = smin(d, cone(q, (.0375, .8930, -.006), (.0330, .8740, .010), .0110, .0100), .010)
        d = smin(d, cone(q, (.0330, .8740, .010), (.0140, .8610, .0440), .0095, .0085), .010)
        d = smin(d, ell(q, (.0310, .9070, .0370), (.0145, .0075, .0140), rz(-.38)), .008)
        d = smin(d, cone(q, (.004, .9335, .0505), (.0290, .9355, .0410), .0078, .0070), .009)
        d = smax(d, -ell(q, (.0205, .9180, .0640), (.0145, .0075, .0110)), .008)
        d = smax(d, -ell(q, (.0390, .8880, .0420), (.0100, .0150, .0130), rz(.3)), .012)
        nose = union(.006, cone(p, (0, .9270, .0560), (0, .9035, .0700), .0050, .0072), ell(p, (0, .9005, .0690), (.0088, .0068, .0080)), ell(q, (.0088, .9000, .0610), (.0056, .0054, .0066)))
        d = smin(d, nose, .0065)
        ear = ell(q, (.0560, .9130, -.006), (.0060, .0185, .0115), rx(-.18))
        ear = smax(ear, -ell(q, (.0620, .9140, -.003), (.0045, .0120, .0065), rx(-.18)), .003)
        d = smin(d, ear, .005)
        d = smin(d, ell(p, (0, .8790, .0535), (.0150, .0042, .0060)), .007)
        nk = union(.012, cone(p, (0, .800, -.014), (0, .885, -.014), .046, .043), cone(q, (.012, .806, .024), (.034, .878, -.012), .009, .010), cone(q, (.0, .846, -.022), (.110, .800, -.020), .036, .026))
        nk = smin(nk, ball(p, (0, .842, .030), .0075), .008)
        d = smin(d, nk, .012)
        return smax(d, .790 - p[:, 1], .003)

    def hair(p):
        q = mirror(p)
        cap = ell(p, (0, .9460, -.014), (.0555, .0570, .0690))
        face = smin(ell(p, (0, .9000, .0720), (.0540, .0670, .0640)), ell(q, (.0480, .9060, .0340), (.0240, .0480, .0340)), .010)
        peak = ell(p, (0, .9690, .0480), (.0100, .0090, .0140))
        d = smin(smax(cap, -face, .004), peak, .006)
        d = smax(d, -ell(q, (.0580, .9120, -.004), (.0140, .0230, .0150)), .004)
        d = smax(d, .8960 - p[:, 1] + .30 * np.maximum(p[:, 2] + .03, 0), .004)
        d = smin(d, box(q, (.0505, .9160, .0100), (.0030, .0190, .0050), .0025, rx(.10)), .003)
        # one swept-back mass, combed with grooves that run front to back
        top = union(.016, ell(p, (0, .9860, .0180), (.0440, .0290, .0400), rx(-.30)), ell(p, (0, .9880, -.0250), (.0480, .0250, .0480), rx(.16)))
        d = smin(d, smax(top, -face, .004), .010)
        phi = np.arctan2(p[:, 0], p[:, 1] - .925) + .10 * np.sin(p[:, 2] * 60)
        comb = np.abs(np.sin(phi * 6.0 + .5)) ** .7
        d = d + .0034 * (1 - comb) * ss(.905, .935, p[:, 1])
        for x, y, z, r, sx, up in ((-.026, 1.000, .000, .0125, -.5, .012), (.000, 1.006, .004, .0135, .1, .016), (.024, 1.001, -.002, .0125, .5, .012), (-.040, .980, -.020, .0110, -.7, .006), (.040, .980, -.022, .0110, .7, .006), (-.012, .996, -.030, .0120, -.2, .010), (.014, .996, -.032, .0120, .3, .010), (-.030, .965, -.045, .0105, -.5, -.002), (.030, .965, -.045, .0105, .5, -.002)):
            d = smin(d, chain(p, [(x, y - .010, z, r), (x + sx * .006, y + up * .4, z - .030, r * .8), (x + sx * .014, y + up, z - .058, .0010)], .004), .0050)
        for x in (-.030, -.011, .009, .029):
            d = smin(d, chain(p, [(x, .945, -.068, .0110), (x * 1.08, .915, -.0745, .0088), (x * 1.18, .890, -.0800, .0010)], .004), .004)
        return d

    def haircol(v, n):
        g = np.exp(-(((v[:, 1] - .925) / .026) ** 2)) * ss(.040, .054, np.abs(v[:, 0])) * ss(-.06, -.01, v[:, 2])
        st = .5 + .5 * np.sin(v[:, 1] * 900 + v[:, 2] * 260)
        g = np.clip(g * (.55 + .5 * st), 0, .9)[:, None]
        return hexc("#2b2430") * (1 - g) + hexc("#9a96a2") * g

    def glasses(p):
        q = mirror(p)
        c = v3(.0205, .9160, .0655)
        r = q - c
        r = r @ ry(.30)
        k = np.abs(r[:, :2]) - np.array([.0150, .0098], np.float32)
        bx = length(np.maximum(k, 0)) + np.minimum(k.max(-1), 0) - .0030
        rim = np.hypot(bx, r[:, 2]) - .00165
        bridge = chain(p, [(-.0052, .9200, .0705, .0015), (0, .9215, .0735, .0015), (.0052, .9200, .0705, .0015)])
        arm_ = cone(q, (.0385, .9200, .0590), (.0580, .9200, -.0050), .0016, .0016)
        return np.minimum(np.minimum(rim, bridge), arm_)

    def belt(p):
        d = waist(p) - .0070
        return smax(d, np.abs(p[:, 1] - .5230) - .0115, .003)

    def buckle(p):
        z = .0835
        d = box(p, (0, .5230, z), (.0190, .0140, .0050), .003)
        return smax(d, -box(p, (0, .5230, z + .004), (.0120, .0075, .0060), .002), .001)

    def shoes(p):
        q = mirror(p)
        r = ry(-.16)
        c = v3(.098, 0, .0)
        q = (q - c) @ r.T / .88
        up = union(.016, ell(q, (0, .024, .038), (.0330, .0250, .0560)), ell(q, (0, .034, -.018), (.0300, .0330, .0360)), cone(q, (0, .045, -.012), (0, .072, -.012), .0290, .0300))
        up = smin(up, ell(q, (0, .018, .070), (.0300, .0165, .0300)), .012)
        return smax(up, .007 - q[:, 1], .003) * .88

    def soles(p):
        q = mirror(p)
        q = (q - v3(.098, 0, 0)) @ ry(-.16).T / .88
        k = np.stack([q[:, 0] / (.0350 - .010 * ss(.02, -.02, q[:, 2]) * ss(-.05, -.01, q[:, 2])), (q[:, 2] - .022) / .0820], -1)
        d = (np.sqrt((np.abs(k) ** 2.6).sum(-1)) - 1) * .026
        heel = np.where(q[:, 2] < -.012, 0, .003)
        return smax(d, np.abs(q[:, 1] - .006 - heel / 2) - (.0062 - heel / 2), .002) * .88

    def watch(p):
        t = v3(.316, .565, .002)
        f = frame(v3(W[0] - E[0], W[1] - E[1], W[2] - E[2]), (.55, .15, .82))
        q = (p - t) @ f
        band = np.maximum(np.abs(np.hypot(q[:, 0], q[:, 2]) - .0305) - .0022, np.abs(q[:, 1]) - .0070)
        dial = np.maximum(np.hypot(q[:, 0], q[:, 1]) - .0135, np.abs(q[:, 2] - .0330) - .0042)
        return np.minimum(band, dial)

    def dirt(base, lo="#8d8276", amt=.55):
        def f(v, n):
            g = np.exp(-((v[:, 1] - .53) / .05) ** 2) * .5 + .5 * np.clip(np.sin(v[:, 0] * 61 + 1.3) * np.sin(v[:, 1] * 47 + .4) * np.sin(v[:, 2] * 53) - .35, 0, 1) * 2
            g = np.clip(g * amt, 0, .75)[:, None]
            return hexc(base) * (1 - g) + hexc(lo) * g
        return f

    def swing(v, w):
        t = ss(.775, .70, v[:, 1])
        w = np.zeros_like(w)
        w[:, B["chest"]], w[:, B["tie"]] = 1 - t, t
        return w

    SK = "#e2a47c"
    T_ = (-.17, .49, -.12), (.17, .86, .13)
    g = [
        Garment("head", head, (-.13, .785, -.09), (.13, 1.01, .09), SK, 7600, .10, .0022, smooth=((0, .915, -.02), .34)),
        Garment("arms", armskin, (-.42, .05, -.12), (.42, .86, .13), SK, 6400, .14, .0030),
        Garment("hair", hair, (-.08, .87, -.115), (.08, 1.05, .075), haircol, 6200, .30, .0022, rigid="head", over=False),
        Garment("shirt", shirt, (-.28, .49, -.12), (.28, .87, .12), dirt("#ebe5dc"), 6800, .02, .0030),
        Garment("collar", collar, (-.10, .77, -.10), (.10, .90, .09), "#f4efe6", 1500, .02, .0020, rigid="chest"),
        Garment("vest", vest, *T_, dirt("#84492f", "#5b3426", .5), 4200, .05, .0028),
        Garment("lapel", lapel, *T_, "#643221", 1700, .05, .0024),
        Garment("buttons", buttons, (-.02, .50, .04), (.02, .65, .13), "#d7b25a", 500, .9, .0014),
        Garment("tie", tie, (-.04, .55, .02), (.08, .82, .13), "#c4232d", 1700, .22, .0022, rigid=swing),
        Garment("neckloop", neckloop, (-.09, .79, -.10), (.09, .88, .08), "#a81c26", 700, .2, .0022, rigid="chest"),
        Garment("trousers", trousers, (-.17, .03, -.11), (.17, .55, .11), dirt("#3b4058", "#6b655f", .35), 5200, .03, .0032),
        Garment("belt", belt, (-.15, .50, -.10), (.15, .55, .11), "#2c1a18", 1000, .4, .0026, rigid="hips"),
        Garment("buckle", buckle, (-.03, .50, .06), (.03, .55, .095), "#e2bd62", 400, 1.0, .0014, rigid="hips"),
        Garment("wraps", wraps, (-.42, .43, -.07), (.42, .60, .08), "#efe7d6", 3000, 0, .0021),
        Garment("watch", watch, (.26, .52, -.05), (.37, .61, .06), "#c9a24b", 700, .9, .0017, rigid="laL"),
        Garment("shoes", shoes, (-.16, -.005, -.08), (.16, .085, .13), "#4a2a1c", 2400, .75, .0026),
        Garment("soles", soles, (-.16, -.005, -.08), (.16, .02, .13), "#1b1418", 900, .1, .0024),
        Garment("glasses", glasses, (-.065, .895, -.02), (.065, .94, .085), "#23202c", 1700, .9, .0010, rigid="head", group="extra", over=False),
    ]
    return dict(joints=J, garments=g, scale=3.42, height=1.0, head=[0, .916, .19])


# ---------- the Shinobi: lean, layered and armed to the teeth ----------
def shinobi():
    J = dict(hips=(0, .520, -.004), chest=(0, .600, -.004), head=(0, .862, -.006),
             uaR=(-.106, .800, -.008), laR=(-.190, .672, -.016), wrR=(-.266, .558, .002),
             uaL=(.106, .800, -.008), laL=(.190, .672, -.016), wrL=(.266, .558, .002),
             thR=(-.050, .505, 0), shR=(-.068, .282, .010), ftR=(-.078, .052, -.012),
             thL=(.050, .505, 0), shL=(.068, .282, .010), ftL=(.078, .052, -.012), tie=(0, .56, .06), armr=(.052, 0, 0))
    S, E, W = J["uaL"], J["laL"], J["wrL"]
    K, A = J["shL"], J["ftL"]

    def trunk(p):
        q = mirror(p)
        d = union(.034, ell(p, (0, .764, -.008), (.092, .078, .060)), ell(p, (0, .668, .000), (.066, .085, .050)), ell(p, (0, .552, -.002), (.072, .052, .055)))
        d = smin(d, ell(q, (.042, .772, .032), (.046, .034, .030), ry(.3)), .018)
        d = smin(d, ell(q, (.070, .735, -.018), (.032, .072, .040), rz(-.2)), .026)
        return smin(d, cone(q, (0, .858, -.016), (.090, .812, -.012), .028, .024), .022)

    def limb(p, g=0.0):
        q = mirror(p)
        d = union(.016, ball(q, (S[0] + .004, S[1], S[2]), .040 + g), cone(q, S, E, .034 + g, .0275 + g), ell(q, (.152, .738, .008), (.021, .046, .021), rz(.62)))
        fo = union(.014, cone(q, E, W, .0280 + g, .0190 + g), ell(q, (.210, .645, -.008), (.026, .046, .025), rz(.62)))
        return smin(d, fo, .012)

    def suit(p):
        q = mirror(p)
        t, L = along(q, S, E)
        a = around(q, S, E)
        cr = .0022 * np.sin(t * 170 + a * 2) * np.exp(-((t - L) / .03) ** 2)
        d = smin(trunk(p), limb(p, .002) - cr, .014)
        return smax(d, cone(q, W, (W[0] + .03, W[1] - .04, W[2]), .05, .05) * -1 - .0, .002) if False else d

    def leg(p):
        q = mirror(p)
        d = union(.024, cone(q, (.046, .515, -.002), K, .052, .036), ell(q, (.062, .415, .016), (.037, .085, .034), rz(-.07)), cone(q, K, (A[0], .07, A[2]), .034, .0265))
        return smin(d, ell(q, (.073, .215, -.018), (.026, .064, .026)), .018)

    def edge(y):
        return smin((y - .690) * .62, .046 + (y - .770) * .10, .012)

    def gi(p):
        q = mirror(p)
        y = p[:, 1]
        fold = .0024 * np.sin(y * 150 + p[:, 0] * 50) * np.exp(-((y - .60) / .03) ** 2) + .0020 * np.sin((y - p[:, 0] * .9) * 120) * np.exp(-((y - .70) / .06) ** 2) * (p[:, 2] > 0)
        d = trunk(p) - .0085 - fold
        # wrap-over front, left side on top
        d = np.where(p[:, 2] > 0, d - .0035 * ss(-.001, .001, edge(y) - p[:, 0]), d)
        vee = np.maximum(np.abs(p[:, 0]) - (y - .762) * .50, -p[:, 2])
        d = smax(d, -vee, .003)
        hole = cone(q, (.128, .815, -.010), (.20, .70, -.010), .046, .056)
        d = smax(d, -hole, .004)
        flare = ell(p, (0, .500, -.002), (.096, .088, .078)) - .005 * np.sin(np.arctan2(p[:, 0], p[:, 2]) * 9)
        d = smin(d, flare, .020)
        slit = np.maximum(np.abs(np.abs(p[:, 0]) - .074) - .004 - (.50 - y) * .22, y - .500)
        d = smax(d, -slit, .003)
        return smax(d, .432 + .012 * np.cos(p[:, 0] * 40) - y, .004)

    def trim(p):
        y = p[:, 1]
        base = np.abs(trunk(p) - .0135) - .0042
        a = np.abs(p[:, 0] - edge(y)) * .85 - .0085
        a = np.maximum(a, .640 - y)
        b = np.abs(p[:, 0] + edge(y) + .001) * .85 - .0085
        b = np.maximum(b, .722 - y)
        d = smax(base, np.minimum(a, b), .003)
        d = np.maximum(d, -p[:, 2] - .0)
        nape = np.maximum(np.maximum(np.maximum(base, np.abs(y - .838) - .010), p[:, 2] - .004), np.abs(p[:, 0]) - .060)
        return np.maximum(np.minimum(d, nape), y - .850)

    def sash(p):
        d = trunk(p) - .0170 - .0016 * np.sin(p[:, 1] * 330 + p[:, 0] * 14)
        d = smax(d, np.abs(p[:, 1] - .585 - p[:, 0] * .06) - .0205, .005)
        knot = union(.006, ell(p, (.040, .582, .074), (.016, .013, .013), rz(.4)), ell(p, (.024, .592, .076), (.014, .009, .010), rz(-.3)), ell(p, (.058, .574, .068), (.013, .009, .010), rz(-.5)))
        return smin(d, knot, .004)

    def tails(p):
        out = None
        for x0, x1, y1, tw in ((.034, .026, .400, .2), (.048, .062, .425, -.25)):
            pts = [(x0, .575, .082), ((x0 + x1) / 2, .52, .090), (x1, .46, .086), (x1 + .004, y1, .090)]
            for a, b in zip(pts[:-1], pts[1:]):
                f = frame(v3(*b) - v3(*a), (tw, 0, 1))
                q = (p - (v3(*a) + v3(*b)) / 2) @ f
                L2 = np.linalg.norm(v3(*b) - v3(*a)) / 2
                e = np.maximum(np.maximum(np.abs(q[:, 0]) - .0115 - (.575 - p[:, 1]) * .030, np.abs(q[:, 1]) - L2 - .003), np.abs(q[:, 2]) - .0030)
                out = e if out is None else smin(out, e, .003)
        return out * .9

    def trousers(p):
        q = mirror(p)
        y = p[:, 1]
        a = np.arctan2(q[:, 0] - .070, q[:, 2])
        d = smin(leg(p), ell(p, (0, .520, -.004), (.078, .050, .060)), .026)
        puff = union(.03, ell(q, (.060, .350, .004), (.047, .090, .047)), ell(q, (.068, .245, -.002), (.0435, .052, .0445)))
        d = smin(d - .004, puff, .030)
        fold = .0050 * np.sin(a * 5 + y * 22) * np.exp(-((y - .235) / .045) ** 2) + .0030 * np.sin(y * 120 + a * 2) * np.exp(-((y - .30) / .04) ** 2)
        d = d - fold
        return smax(smax(d, .198 - y, .012), y - .570, .004)

    def shins(p):
        q = mirror(p)
        d = leg(p) - .0055 - .0016 * np.sin((p[:, 1] + q[:, 0] * .25) * 480)
        return smax(smax(d, .050 - p[:, 1], .003), p[:, 1] - .222, .004)

    def guard(p):
        q = mirror(p)
        y = p[:, 1]
        a = np.arctan2(q[:, 0] - .072, q[:, 2] - .0)
        d = np.abs(leg(p) - .0145) - .0042
        d = smax(d, (np.abs(a) - .95) * .035, .003)
        d = smax(d, y - (.250 - .028 * np.abs(a) ** 1.5), .003)
        d = smax(d, (.092 + .014 * np.abs(a)) - y, .003)
        return smax(d, -(np.abs(np.abs(y - .165) - .030) - .0012), .0015)

    def boots(p):
        q = (mirror(p) - v3(.080, 0, 0)) @ ry(-.14).T
        d = union(.014, ell(q, (0, .022, .032), (.0250, .0200, .0480)), ell(q, (0, .030, -.016), (.0235, .0290, .0300)), cone(q, (0, .04, -.012), (0, .085, -.012), .0245, .0280))
        toe = np.maximum(np.abs(q[:, 0] + .008) - .0014, .044 - q[:, 2])
        d = smax(d, -toe, .003)
        return smax(d, .001 - q[:, 1], .002)

    def soles(p):
        q = (mirror(p) - v3(.080, 0, 0)) @ ry(-.14).T
        k = np.stack([q[:, 0] / .0262, (q[:, 2] - .014) / .0640], -1)
        return smax((np.sqrt((np.abs(k) ** 2.5).sum(-1)) - 1) * .020, np.abs(q[:, 1] - .0045) - .0055, .002)

    def hands(p):
        out = None
        for s in (1, -1):
            e = fist(p, (W[0] * s, W[1], W[2]), (E[0] * s, E[1], E[2]), .98, s, (s * .55, .15, .82))
            out = e if out is None else np.minimum(out, e)
        return out

    def gloves(p):
        q = mirror(p)
        t, L = along(q, E, W)
        return smax(hands(p) - .0024, t - L - .050, .002)

    def bracers(p):
        q = mirror(p)
        t, L = along(q, E, W)
        a = around(q, E, W, (.55, .15, .82))
        d = limb(p) - .0062
        d = smax(d, .026 + .012 * np.cos(a) - t, .003)
        d = smax(d, t - L - .004, .003)
        return smax(d, -(np.abs(((t * 100) % 2.2) - 1.1) * .01 - .0009), .0012)

    def plates(p):
        q = mirror(p)
        t, L = along(q, E, W)
        a = around(q, E, W, (.55, .15, .82))
        d = np.abs(limb(p) - .0125) - .0034
        d = smax(d, (np.abs(a) - .85) * .026, .003)
        d = smax(d, .012 + .02 * a * a - t, .003)
        return smax(d, t - L * .86, .003)

    def pads(p):
        q = mirror(p)
        out = None
        for i in range(3):
            c = v3(.120 + .020 * i, .826 - .021 * i, -.008)
            r = (q - c) @ rz(.62 + .16 * i)
            e = np.abs(ell(r, (0, -.020, 0), (.040 + .003 * i, .030, .052 + .002 * i))) - .0034
            e = smax(e, -(r[:, 1] + .010), .003)
            e = smax(e, np.abs(r[:, 0]) - .036, .003)
            out = e if out is None else np.minimum(out, e)
        return out

    def straps(p):
        d = trunk(p) - .0165
        band = np.abs(p[:, 0] * .78 + (p[:, 1] - .725) * .62) - .0105
        d = smax(d, band, .003)
        return smax(d, .600 - p[:, 1], .003)

    def pouches(p):
        d = None
        for x, y, z, r in ((-.030, .748, .066, .67), (.012, .698, .066, .67)):
            e = box(p, (x, y, z), (.0165, .0120, .0095), .004, rz(-r))
            e = np.minimum(e, box(p, (x + .003, y + .004, z + .008), (.0170, .0060, .0040), .002, rz(-r)))
            d = e if d is None else np.minimum(d, e)
        return np.minimum(d, box(p, (-.066, .560, .040), (.018, .022, .014), .006, ry(-.8)))

    def head(p):
        q = mirror(p)
        d = union(.022, ell(p, (0, .944, -.008), (.0480, .0520, .0590)), box(p, (0, .908, .012), (.0350, .040, .036), .024), ell(p, (0, .872, .034), (.0180, .0150, .0170)))
        d = smin(d, ell(q, (.0270, .9100, .0360), (.0130, .0080, .0115)), .010)
        d = smin(d, cone(p, (-.022, .9340, .0440), (.022, .9340, .0440), .0070, .0070), .012)
        d = smax(d, -ell(q, (.0180, .9200, .0580), (.0125, .0070, .0095)), .008)
        d = smin(d, cone(p, (0, .9250, .0500), (0, .9040, .0610), .0040, .0055), .006)
        return smin(d, cone(p, (0, .82, -.012), (0, .885, -.010), .033, .030), .012)

    def opening(p):
        return np.maximum(box(p, (0, .9215, .07), (.0425, .0150, .06), .012), -p[:, 2])

    def hood(p):
        d = union(.018, ell(p, (0, .9480, -.014), (.0585, .0590, .0720)), ell(p, (0, .9050, -.002), (.0500, .0560, .0570)))
        d = smin(d, chain(p, [(0, .985, -.045, .030), (0, .968, -.085, .018), (0, .940, -.105, .006)], .01), .020)
        rim = np.exp(-((opening(p) - .003) / .005) ** 2)
        d = d - .0028 * rim - .0016 * np.sin(p[:, 1] * 190 + np.abs(p[:, 0]) * 90) * np.exp(-((p[:, 1] - .885) / .03) ** 2)
        neck = union(.014, cone(p, (0, .835, -.012), (0, .885, -.008), .050, .046), ell(p, (0, .838, -.004), (.066, .024, .056)))
        neck = neck - .0026 * np.sin(p[:, 1] * 260 + np.sin(np.arctan2(p[:, 0], p[:, 2]) * 2) * 1.6)
        d = smin(d, neck, .012)
        return smax(smax(d, -opening(p), .003), .815 - p[:, 1], .004)

    def mask(p):
        d = union(.016, ell(p, (0, .8900, .022), (.0410, .0330, .0420)), cone(p, (0, .9050, .0560), (0, .8880, .0600), .0070, .0100), ell(p, (0, .8680, .032), (.0260, .0180, .0240)))
        d = d - .0062 - .0012 * np.sin(p[:, 1] * 330 + p[:, 0] * 60)
        top = .9095 - .16 * np.abs(p[:, 0])
        return smax(smax(d, p[:, 1] - top, .003), -p[:, 2] - .002, .003)

    def band(p):
        d = union(.018, ell(p, (0, .9480, -.014), (.0585, .0590, .0720)), ell(p, (0, .9050, -.002), (.0500, .0560, .0570))) - .0042
        t = p[:, 1] - (.9520 - .05 * (p[:, 2] < 0) * np.abs(p[:, 2]))
        d = smax(d, np.abs(t) - .0125, .003)
        knot = union(.005, ell(p, (.010, .9480, -.090), (.014, .010, .009)), ell(p, (-.010, .9480, -.090), (.014, .010, .009)))
        return smin(d, knot, .004)

    def plate(p):
        c = (p - v3(0, .9520, 0))
        r = np.hypot(c[:, 0] * .92, c[:, 2] + .014)
        d = np.maximum(np.abs(r - .0800) - .0034, np.maximum(np.abs(c[:, 0]) - .0290, np.abs(c[:, 1]) - .0110))
        d = np.maximum(d, -p[:, 2])
        em = np.minimum(np.abs(np.hypot(c[:, 0], c[:, 1]) - .0062) - .0010, np.maximum(np.abs(c[:, 0]) - .0009, np.abs(c[:, 1]) - .0062))
        d = np.maximum(d, -np.maximum(em, .0815 - r))
        riv = np.minimum(length(np.stack([np.abs(c[:, 0]) - .0235, c[:, 1], c[:, 2] - .0640], -1)) - .0030, 1)
        return np.minimum(d, riv)

    def cloth(a, b):
        def f(v, n):
            t = np.clip((v[:, 1] - .2) / .7, 0, 1)[:, None]
            return hexc(a) * (1 - t) + hexc(b) * t
        return f

    def dangling(v, w):
        t = ss(.575, .47, v[:, 1])
        w = np.zeros_like(w)
        w[:, B["hips"]], w[:, B["tie"]] = 1 - t, t
        return w

    T_ = (-.15, .43, -.11), (.15, .87, .12)
    RED, NAVY, INK, STEEL = "#c9232e", "#35407a", "#20233c", "#9fb0cc"
    g = [
        Garment("head", head, (-.07, .81, -.08), (.07, 1.01, .08), "#e8b48c", 3600, .10, .0022, smooth=((0, .915, -.02), .4)),
        Garment("suit", suit, (-.32, .50, -.09), (.32, .87, .09), INK, 5200, .12, .0028),
        Garment("fingers", hands, (-.34, .47, -.06), (.34, .59, .07), "#e2ab84", 3800, .1, .0021),
        Garment("gloves", gloves, (-.34, .47, -.06), (.34, .60, .07), "#2a2d4a", 2200, .2, .0021),
        Garment("gi", gi, *T_, cloth(NAVY, NAVY), 5000, .05, .0028),
        Garment("trim", trim, *T_, "#e9e2d4", 1600, .05, .0024),
        Garment("sash", sash, (-.12, .54, -.10), (.12, .63, .11), RED, 2200, .15, .0024),
        Garment("tails", tails, (-.02, .38, .05), (.10, .60, .11), RED, 1000, .15, .0022, rigid=dangling),
        Garment("trousers", trousers, (-.14, .17, -.09), (.14, .58, .09), cloth("#232747", "#2a2f58"), 4200, .04, .0030),
        Garment("shins", shins, (-.13, .03, -.07), (.13, .24, .06), "#d8cdb8", 2600, .02, .0024),
        Garment("guard", guard, (-.14, .08, -.05), (.14, .27, .09), STEEL, 1700, .95, .0023),
        Garment("boots", boots, (-.13, -.005, -.06), (.13, .10, .10), "#23253d", 2200, .2, .0024),
        Garment("soles", soles, (-.13, -.005, -.07), (.13, .02, .11), "#14131f", 700, .1, .0024),
        Garment("bracers", bracers, (-.30, .53, -.06), (.30, .69, .05), "#4b2a2c", 2200, .35, .0022),
        Garment("plates", plates, (-.31, .54, -.05), (.31, .70, .07), STEEL, 1500, .95, .0021),
        Garment("pads", pads, (-.22, .74, -.08), (.22, .87, .07), "#8e2130", 3000, .75, .0022, rigid=lambda v, w: pads_weight(v)),
        Garment("straps", straps, (-.12, .58, -.10), (.12, .87, .10), "#6a4025", 1400, .3, .0024),
        Garment("pouches", pouches, (-.10, .52, .01), (.06, .78, .10), "#7d4d2c", 1100, .3, .0022),
        Garment("hood", hood, (-.08, .80, -.13), (.08, 1.02, .08), cloth("#2a3060", NAVY), 5200, .05, .0024, over=False),
        Garment("mask", mask, (-.06, .84, -.01), (.06, .92, .09), INK, 1500, .08, .0022, rigid="head"),
        Garment("band", band, (-.08, .92, -.12), (.08, .98, .075), RED, 1700, .15, .0022, rigid="head", over=False),
        Garment("plate", plate, (-.04, .93, .02), (.04, .97, .078), "#c8d3e6", 1100, 1.0, .0011, rigid="head", over=False),
    ]
    return dict(joints=J, garments=g, scale=2.86, height=1.0, head=[0, .916, .17])


def pads_weight(v):
    w = np.zeros((len(v), len(BONES)))
    r = v[:, 0] < 0
    w[r, B["dlR"]] = 1
    w[~r, B["dlL"]] = 1
    return w


CHARS = {"sensei": sensei, "shinobi": shinobi}


def main():
    who = [a for a in sys.argv[1:] if a in CHARS] or list(CHARS)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models.js")
    data = {}
    if os.path.exists(out):
        with open(out) as fh:
            data = json.loads(fh.read().split("SVS_MODELS = ", 1)[1].rstrip().rstrip(";"))
    jobs = [(w, i) for w in who for i in range(len(CHARS[w]()["garments"]))]
    with Pool(os.cpu_count()) as pool:
        parts = pool.map(build, jobs, chunksize=1)
    for w in who:
        print(w)
        data[w] = assemble(CHARS[w](), [p for p, j in zip(parts, jobs) if j[0] == w])
    with open(out, "w") as fh:
        fh.write("// SPDX-License-Identifier: Apache-2.0\n// Copyright 2026 alibaba/open-code-review Contributors\n\n")
        fh.write("// Generated by tools/sculpt.py; do not edit.\nwindow.SVS_MODELS = " + json.dumps(data, separators=(",", ":")) + ";\n")
    print(os.path.getsize(out) // 1024, "KB")


if __name__ == "__main__":
    main()
