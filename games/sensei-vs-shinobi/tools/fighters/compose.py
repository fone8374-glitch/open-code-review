# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 alibaba/open-code-review Contributors
"""Turns the baked maps into the game's textures (face hair, wounds by damage stage) and packs the meshes."""

import sys, json, base64, io, os

sys.path.insert(0, ".")
import numpy as np
from PIL import Image, ImageFilter
from parts import TG, F0, BONES, PARENT, A

who = sys.argv[1]
D = "out/%s/" % who
ld = lambda n: np.load(D + n + ".npy").astype(np.float32)
col = np.clip(ld("color"), 0, 1)
S = col.shape[0]
pos = ld("pos")
part = np.load(D + "part.npy")
al = ld("alpha")
M = np.load(D + "mesh.npz")
parts = {int(k): v for k, v in json.loads(str(M["parts"])).items()}
ids = {v: k for k, v in parts.items()}
heads = dict(zip(BONES, M["heads"]))
tails = json.loads(str(M["tails"]))
eye = np.array(tails["eyeL"])
P = np.stack([pos[..., 0], pos[..., 2], -pos[..., 1]], -1) * 10
up = lambda a: np.asarray(Image.fromarray(a).resize((S, S), Image.BILINEAR))
ao = up(ld("ao")[..., 0])
rough = up(ld("rough")[..., 0])
inside = np.abs(pos).sum(-1) > 1e-4
rng = np.random.default_rng(7)


def is_(*n):
    return np.isin(part, [ids[k] for k in n if k in ids])


def noise3(p, scale, seed=0, octv=4):
    """Value noise on 3D positions, so patterns do not break at texture seams."""
    r = np.random.default_rng(seed)
    T = r.random((64, 64, 64)).astype(np.float32)
    out = np.zeros(p.shape[:-1], np.float32)
    amp = 0.5
    tot = 0
    for _ in range(octv):
        q = p * scale
        i = np.floor(q).astype(int)
        f = q - i
        f = f * f * (3 - 2 * f)
        i &= 63
        j = (i + 1) & 63
        g = lambda a, b, c: T[a[..., 0], b[..., 1], c[..., 2]]
        x0 = g(i, i, i) * (1 - f[..., 0]) + g(j, i, i) * f[..., 0]
        x1 = g(i, j, i) * (1 - f[..., 0]) + g(j, j, i) * f[..., 0]
        x2 = g(i, i, j) * (1 - f[..., 0]) + g(j, i, j) * f[..., 0]
        x3 = g(i, j, j) * (1 - f[..., 0]) + g(j, j, j) * f[..., 0]
        out += amp * ((x0 * (1 - f[..., 1]) + x1 * f[..., 1]) * (1 - f[..., 2]) + (x2 * (1 - f[..., 1]) + x3 * f[..., 1]) * f[..., 2])
        tot += amp
        amp *= 0.5
        scale *= 2.03
    return out / tot


ss = lambda a, b, x: np.clip((x - a) / (b - a), 0, 1) ** 2 * (3 - 2 * np.clip((x - a) / (b - a), 0, 1))
skin = is_("skin", "face", "arms", "handL", "handR")


def lay(img, mask, c, k=1.0):
    m = np.clip(mask * k, 0, 1)[..., None]
    return img * (1 - m) + np.asarray(c, np.float32) * m


hy = P[..., 1] - eye[1]
hx = np.abs(P[..., 0])
hz = P[..., 2]
# eyebrows painted from the CC0 brow cards onto the skin below them
import bpy
from mathutils.bvhtree import BVHTree
from mathutils import Vector

bw = np.load(D + "brow.npz")
bi = np.asarray(Image.open(os.path.join(A, "textures", str(bw["img"]))).convert("RGBA"), np.float32) / 255
tri = []
tuv = []
for q, u in zip(bw["f"], bw["uv"]):
    tri += [[q[0], q[1], q[2]], [q[0], q[2], q[3]]]
    tuv += [u[[0, 1, 2]], u[[0, 2, 3]]]
bv = BVHTree.FromPolygons([Vector(v) for v in bw["v"]], [[int(x) for x in t] for t in tri])
br = np.zeros((S, S), np.float32)
ys, xs = np.nonzero(is_("skin", "face") & (np.abs(hy) < 0.8) & (hx < 0.9) & (hz > 0.7))
for y, x in zip(ys, xs):
    h = bv.find_nearest(Vector(pos[y, x]), 0.02)
    if h[0] is None:
        continue
    t = [bw["v"][k] for k in tri[h[2]]]
    a, b, c = t
    v0 = b - a
    v1 = c - a
    v2 = np.array(h[0]) - a
    d00 = v0 @ v0
    d01 = v0 @ v1
    d11 = v1 @ v1
    d20 = v2 @ v0
    d21 = v2 @ v1
    dn = d00 * d11 - d01 * d01 + 1e-12
    w1 = (d11 * d20 - d01 * d21) / dn
    w2 = (d00 * d21 - d01 * d20) / dn
    uv = (1 - w1 - w2) * tuv[h[2]][0] + w1 * tuv[h[2]][1] + w2 * tuv[h[2]][2]
    br[y, x] = bi[int(np.clip((1 - uv[1]) * bi.shape[0], 0, bi.shape[0] - 1)), int(np.clip(uv[0] * bi.shape[1], 0, bi.shape[1] - 1)), 3]
print(who, "brow texels", (br > 0.3).sum())
col = lay(col, ss(0.28, 0.72, br), (0.055, 0.048, 0.045) if who == "sensei" else (0.04, 0.036, 0.036), 0.96)
hair = noise3(P * [1, 0.35, 1], 26, 3, 3)
if who == "sensei":
    sk = is_("skin")
    front = ss(0.35, 1.0, hz)
    # greying short beard: moustache, chin and jaw line
    jaw = ss(-0.72, -0.98, hy) * ss(-2.15, -1.75, hy) * sk
    must = ss(0.42, 0.30, hx) * ss(-0.80, -0.86, hy) * ss(-1.04, -0.98, hy) * ss(1.2, 1.4, hz)
    goat = ss(0.42, 0.26, hx) * ss(-1.20, -1.30, hy) * ss(0.75, 1.0, hz)
    side = ss(0.45, 0.72, hx) * ss(-0.35, -0.75, hy) * ss(-0.35, 0.0, hz) * ss(-2.1, -1.6, hy)
    mouth = ss(0.40, 0.30, hx) * ss(-1.22, -1.18, hy) * ss(-1.0, -1.04, hy)
    beard = np.clip(np.maximum(np.maximum(must, goat), side * 0.9), 0, 1) * (1 - mouth) * sk
    tex = ss(0.34, 0.60, hair)
    grey = ss(0.40, 0.66, noise3(P * [1, 0.3, 1], 34, 5, 2))[..., None]
    bc = np.array([0.085, 0.075, 0.068]) * (1 - grey) + np.array([0.30, 0.285, 0.27]) * grey
    m = (beard * (0.62 + 0.34 * tex))[..., None]
    col = col * (1 - m) + bc * m
    stub = np.clip(jaw * ss(-0.5, 0.2, hz), 0, 1) * 0.34 * (1 - mouth) * sk * (0.7 + 0.6 * tex)
    col = lay(col, stub, (0.20, 0.165, 0.145))
    # scalp under the slicked hair and a grey temple
    sc_ = sk * ss(0.95, 1.15, hy + 0.55 * ss(0.2, -0.6, hz) + 0.35 * ss(0.75, 0.95, hx) * ss(0.4, -0.2, hz))
    col = lay(col, sc_, (0.14, 0.13, 0.125), 0.9)
    h = is_("hair_short04")
    gt = (ss(0.45, 0.8, hx) * ss(1.5, 0.2, hy) * 0.8 + 0.12)[..., None] * h[..., None]
    col = col * (1 - gt) + np.clip(col * 2.0 + 0.20, 0, 1) * gt
    col[h] *= 1.0
    old = [([(0.62, -0.25, 1.2), (0.70, -0.62, 1.12), (0.66, -0.95, 1.05)], 0.035)]
    for pts, w in old:
        pass
else:
    pass


def poly(pts, rel=None):
    """Distance of every texel to a polyline drawn on the body (dm); rel offsets it from a joint."""
    pts = np.array(pts, float) + (0 if rel is None else np.array(rel))
    d = np.full((S, S), 9.0, np.float32)
    for a, b in zip(pts[:-1], pts[1:]):
        ab = b - a
        t = np.clip(((P - a) @ ab) / (ab @ ab), 0, 1)
        d = np.minimum(d, np.linalg.norm(P - (a + t[..., None] * ab), axis=-1))
    return d


n1 = noise3(P, 7, 11)
n2 = noise3(P, 24, 12)
dmg = col.copy()
TH = np.ones((S, S), np.float32)
cover = np.zeros((S, S), np.float32)


def put(mask, c, th, k=1.0):
    global dmg, TH, cover
    m = np.clip(mask * k, 0, 1) * inside
    dmg = lay(dmg, m, c)
    hit = m > 0.02
    TH = np.where(hit & ((cover < 0.02) | (TH > th)), np.minimum(TH, th), TH)
    cover = np.maximum(cover, m)


BL = (0.33, 0.012, 0.010)
BD = (0.17, 0.008, 0.008)
FL = (0.55, 0.10, 0.08)


def cut_(pts, w, th, rel=None, on=None, drip=0):
    on = skin if on is None else on
    d = poly(pts, rel) + (n2 - 0.5) * w * 1.3
    put(ss(w * 3.4, w * 0.9, d) * on * 0.55, (0.55, 0.16, 0.13), th)
    put(ss(w * 1.35, w * 0.7, d) * on, BL, th)
    put(ss(w * 0.6, w * 0.2, d) * on, BD, th)
    if drip:
        e = np.array(pts[-1], float) + (0 if rel is None else np.array(rel))
        dx = np.hypot(P[..., 0] - e[0] - (n1 - 0.5) * 0.10, (P[..., 2] - e[2]) * 0.25)
        put(
            ss(w * 1.1, w * 0.5, dx)
            * ss(e[1] - drip, e[1] - drip + 0.05, P[..., 1])
            * (P[..., 1] < e[1] + 0.02)
            * on
            * (np.abs(P[..., 2] - e[2]) < 0.7),
            BL,
            th,
            0.92,
        )


def bruise(c, r, th, rel=None, k=0.72):
    c = np.array(c, float) + (0 if rel is None else np.array(rel))
    d = np.linalg.norm((P - c) / np.broadcast_to(r, 3), axis=-1) + (n1 - 0.5) * 0.7
    put(ss(1.1, 0.2, d) * skin, (0.30, 0.12, 0.20), th, k)
    put(ss(1.35, 0.9, d) * ss(0.55, 0.95, d) * skin, (0.42, 0.34, 0.16), th, 0.35)


def tear(pts, w, th, rel=None, on=None, under=(0.60, 0.42, 0.33), blood=True):
    on = ~skin if on is None else on
    d = poly(pts, rel) + (n1 - 0.5) * w * 1.0 + (n2 - 0.5) * w * 0.8
    put(ss(w * 1.9, w * 1.05, d) * on, dmg.mean((0, 1)) * 0 + (0.05, 0.04, 0.04), th, 0.75)
    put(ss(w * 1.05, w * 0.85, d) * on, under, th)
    if blood:
        put(ss(w * 0.38, w * 0.14, d) * on, BL, th)
        put(ss(w * 3.2, w * 0.6, d + (n2 - 0.5) * w * 2) * on, BD, th, 0.42)


def dirt(c, r, th, k=0.6, color=(0.17, 0.13, 0.095)):
    d = np.linalg.norm((P - np.array(c, float)) / np.broadcast_to(r, 3), axis=-1) + (n1 - 0.5) * 1.6 + (n2 - 0.5) * 0.5
    put(ss(1.0, 0.35, d) * (~is_("eyes_low-poly")), color, th, k)


E = eye * [0, 1, 0]
J = heads
mid = lambda a, b, t: np.array(J[a]) * (1 - t) + np.array(J[b]) * t
if who == "sensei":
    cut_([(0.50, -0.42, 1.25), (0.78, -0.66, 1.02)], 0.030, 0.20, E)
    bruise((-0.36, -0.16, 1.35), (0.30, 0.17, 0.35), 0.20, E)
    tear([(1.0, 4.9, 1.2), (1.5, 4.4, 1.1)], 0.11, 0.20, on=is_("shirt"))
    cut_([(-0.62, 0.62, 1.25), (-0.40, 0.40, 1.45), (-0.34, 0.30, 1.5)], 0.032, 0.45, E, drip=0.95)
    bruise((0.62, -0.85, 1.0), (0.32, 0.34, 0.4), 0.45, E)
    for k in (0.35, 0.5, 0.62):
        q = mid("farmL", "handL", k)
        cut_([(q[0] - 0.2, q[1] + 0.2, q[2] + 0.45), (q[0] + 0.22, q[1] + 0.02, q[2] + 0.4)], 0.030, 0.45)
    tear([(-1.4, 4.3, 1.6), (-0.5, 3.2, 1.9)], 0.10, 0.45, on=is_("vest"), under=(0.78, 0.74, 0.68))
    dirt((1.2, 1.9, 1.2), (1.0, 1.2, 1.2), 0.45, 0.5)
    dirt((-1.6, -3.2, 0.9), (0.7, 0.9, 0.9), 0.45)
    cut_([(-0.05, -0.98, 1.6), (0.10, -1.05, 1.6)], 0.028, 0.70, E, drip=0.55)
    bruise((0.36, -0.12, 1.35), (0.32, 0.20, 0.35), 0.70, E, 0.85)
    cut_([(0.05, 0.10, 1.6), (-0.20, -0.20, 1.65)], 0.026, 0.70, E)
    tear([(-1.75, -3.7, 0.9), (-1.35, -4.1, 1.0)], 0.17, 0.70, on=is_("trousers"))
    tear([(1.2, 3.9, 1.6), (0.2, 2.6, 1.9), (-0.4, 2.1, 1.9)], 0.11, 0.70, on=is_("vest", "shirt"), under=(0.62, 0.44, 0.35))
    q = mid("uarmR", "farmR", 0.9)
    bruise(q + [0, 0.1, 0.4], (0.4, 0.5, 0.6), 0.70)
    cut_([(0.55, 0.80, 1.15), (0.30, 0.55, 1.45), (0.22, 0.42, 1.5)], 0.034, 0.95, E, drip=1.1)
    cut_([(-0.75, -0.35, 1.1), (-0.50, -0.85, 1.25)], 0.032, 0.95, E, drip=0.3)
    bruise((-0.5, -1.2, 1.2), (0.4, 0.3, 0.5), 0.95, E)
    dirt((0, 3.5, 1.5), (1.9, 1.8, 1.4), 0.95, 0.55)
    dirt((1.4, -4, 1), (1.0, 2.4, 1.4), 0.95, 0.6)
    dirt((0, 5.2, -1.3), (1.9, 1.4, 1.0), 0.95, 0.5)
    tear([(1.55, -2.4, 1.1), (1.1, -3.0, 1.2)], 0.15, 0.95, on=is_("trousers"))
    for k in (0.3, 0.45, 0.66):
        q = mid("farmR", "handR", k)
        cut_([(q[0] - 0.25, q[1] + 0.1, q[2] + 0.45), (q[0] + 0.2, q[1] + 0.25, q[2] + 0.35)], 0.032, 0.95)
else:
    cut_([(0.30, 0.36, 1.4), (0.44, 0.10, 1.3), (0.48, -0.05, 1.25)], 0.030, 0.20, E)
    tear([(-1.2, 4.6, 1.2), (-0.75, 4.0, 1.4)], 0.11, 0.20, on=is_("gi"))
    dirt((-1.5, -3.2, 0.8), (0.8, 0.9, 0.9), 0.20)
    tear([(0.55, 3.5, 1.6), (1.05, 2.6, 1.4)], 0.12, 0.45, on=is_("gi"))
    cut_([(-0.42, 0.30, 1.35), (-0.30, 0.16, 1.45)], 0.028, 0.45, E, drip=0.3)
    q = mid("thighL", "shinL", 0.55)
    tear([(q[0] - 0.35, q[1] + 0.3, q[2] + 0.9), (q[0] + 0.25, q[1] - 0.2, q[2] + 0.9)], 0.14, 0.45, on=is_("trousers"))
    dirt((1.2, 3.8, 1.0), (0.9, 1.3, 1.2), 0.45, 0.5)
    tear([(-1.0, 3.4, 1.5), (0.1, 2.3, 1.6), (0.9, 1.9, 1.5)], 0.12, 0.70, on=is_("gi"))
    bruise((-0.42, -0.08, 1.3), (0.28, 0.16, 0.3), 0.70, E)
    tear([(-0.3, -0.55, 1.6), (-0.62, -0.85, 1.4)], 0.07, 0.70, E, on=is_("hood"))
    q = mid("uarmL", "farmL", 0.6)
    tear([(q[0] - 0.3, q[1] + 0.3, q[2] + 0.7), (q[0] + 0.3, q[1] - 0.1, q[2] + 0.7)], 0.12, 0.70, on=is_("gi"))
    dirt((0, -1, 1.2), (1.8, 1.3, 1.4), 0.70, 0.5)
    tear([(-1.45, -1.6, 1.0), (-1.0, -2.3, 1.2)], 0.16, 0.95, on=is_("trousers"))
    tear([(1.4, 5.0, 1.0), (0.8, 4.2, 1.4)], 0.12, 0.95, on=is_("gi"))
    tear([(0.45, 0.62, 1.3), (0.72, 0.95, 1.0)], 0.07, 0.95, E, on=is_("hood"))
    dirt((0, 3.4, 1.4), (1.7, 1.9, 1.4), 0.95, 0.5)
    dirt((0, 3.4, -1.4), (1.7, 1.9, 1.4), 0.95, 0.55)
    dirt((0, -5.5, 0.5), (2.4, 1.6, 1.4), 0.95, 0.6)
A_ = (0.52 + 0.48 * np.clip(ao * 1.12, 0, 1))[..., None]
A_ = np.where((skin | is_("eyes_low-poly"))[..., None], 0.45 + 0.55 * A_, A_)
col *= A_
dmg *= A_


# bleed colours over the seams for the smaller mip levels
def bleed(img, ok, n=6):
    img = img.copy()
    ok = ok.copy()
    for _ in range(n):
        s = np.zeros_like(img)
        c = np.zeros(ok.shape, np.float32)
        for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            q = np.roll(ok, (a, b), (0, 1))
            s += np.roll(img, (a, b), (0, 1)) * q[..., None]
            c += q
        new = (~ok) & (c > 0)
        img[new] = s[new] / c[new][..., None]
        ok |= new
    img[~ok] = img[ok].mean(0)
    return img


good = (col.sum(-1) > 1e-4) | inside
col = bleed(col, good)
dmg = bleed(dmg, good)
nm = ld("normal")
nm[~good] = (0.5, 0.5, 1)


def enc(a, size, q, mode="RGB", alpha=None):
    im = Image.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8), "RGB").resize((size, size), Image.LANCZOS)
    if alpha is not None:
        im.putalpha(Image.fromarray((np.clip(alpha, 0, 1) * 255).astype(np.uint8)).resize((size, size), Image.BILINEAR))
    b = io.BytesIO()
    im.save(b, "WEBP", quality=q, method=6, exact=True)
    im.save(D + "%s.png" % mode)
    return "data:image/webp;base64," + base64.b64encode(b.getvalue()).decode()


al = np.where(good, al, 1)
tex = {
    "map": enc(col, 2048, 86, "albedo", al if (al[good] < 0.5).any() else None),
    "normal": enc(nm, 1024, 88, "normal"),
    "hurt": enc(dmg, 1024, 84, "hurt"),
    "aux": enc(np.stack([rough, TH * (cover > 0.02) + (cover <= 0.02), np.where(is_("skin"), 1, 0)], -1), 1024, 90, "aux"),
}
# mesh
T = M["T"]
lv = M["lv"]
uv = M["uv"]
N = M["N"]
key = np.round(np.concatenate([lv[:, None], uv * 8192, N * 24], 1)).astype(np.int64)
u, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
inv = inv.ravel()
v = lv[first]
idx = inv[T]
bad = (idx[:, 0] == idx[:, 1]) | (idx[:, 1] == idx[:, 2]) | (idx[:, 0] == idx[:, 2])
idx = idx[~bad]
Pv = M["P"][v].copy()
W = M["W"][v].copy()
for s in "LR":
    a, e = J["uarm" + s], J["farm" + s]
    ax = (e - a) / np.linalg.norm(e - a)
    c = J["bic" + s] + np.array([0, 0, 0.32])
    d = Pv - c
    al_ = d @ ax
    r = np.linalg.norm(d - al_[:, None] * ax, axis=1)
    g = np.exp(-((al_ / 0.75) ** 2) - (r / 0.55) ** 2) * 0.85
    k = W[:, BONES.index("uarm" + s)] * g
    W[:, BONES.index("bic" + s)] = k
    W[:, BONES.index("uarm" + s)] -= k
o = np.argsort(-W, 1)[:, :4]
w = np.take_along_axis(W, o, 1)
w /= w.sum(1, keepdims=True)
wq = np.round(w * 255).astype(int)
wq[:, 0] += 255 - wq.sum(1)
b64 = lambda a: base64.b64encode(a.tobytes()).decode()
from stray import fix

print("strays", fix(Pv, idx))
X = "expression/units/"
mix = {
    "rage": {
        "eyebrows-left-down": 1,
        "eyebrows-right-down": 1,
        "nose-left-elevation": 0.7,
        "nose-right-elevation": 0.7,
        "mouth-upward-retraction": 0.7,
        "mouth-open": 0.45,
        "eye-left-slit": 0.35,
        "eye-right-slit": 0.35,
    },
    "pain": {
        "eye-left-closure": 0.9,
        "eye-right-closure": 0.9,
        "eyebrows-left-down": 0.8,
        "eyebrows-right-down": 0.8,
        "mouth-retraction": 0.9,
        "mouth-open": 0.22,
        "nose-compression": 0.5,
        "mouth-upward-retraction": 0.5,
    },
    "ko": {
        "eye-left-closure": 1,
        "eye-right-closure": 1,
        "eyebrows-left-inner-up": 0.7,
        "eyebrows-right-inner-up": 0.7,
        "mouth-open": 0.55,
    },
    "grin": {
        "mouth-corner-puller": 0.9,
        "mouth-part-later": 0.35,
        "eye-left-slit": 0.4,
        "eye-right-slit": 0.4,
        "eyebrows-left-extern-up": 0.8,
    },
    "blink": {"eye-left-closure": 1, "eye-right-closure": 1},
}
sv = M["skinv"][v]
REF = M["REF"][v]
RW = M["RW"][v]
mor = {}
for n, mx in mix.items():
    d = np.zeros_like(M["body"])
    for k, a in mx.items():
        for r, s in (("caucasian", 0.5), ("asian", 0.5)):
            i, dd = TG.get(X + r + "/" + k)
            np.add.at(d, i, dd * a * s)
    q = (d[REF] * RW[..., None]).sum(1) * sv[:, None]
    i = np.nonzero(np.abs(q).max(1) > 0.004)[0]
    mor[n] = [b64(i.astype(np.uint16)), b64(np.round(q[i] * 8000).astype(np.int16))]
Q = 2800
out = {
    "n": len(v),
    "t": len(idx),
    "q": Q,
    "pos": b64(np.round(Pv * Q).astype(np.int16)),
    "nor": b64(np.round(N[first] * 127).astype(np.int8)),
    "uv": b64(np.round(np.clip(uv[first], 0, 1) * 65535).astype(np.uint16)),
    "idx": b64(idx.astype(np.uint16)),
    "ji": b64(o.astype(np.uint8)),
    "jw": b64(np.clip(wq, 0, 255).astype(np.uint8)),
    "morph": mor,
    "bones": [[b, PARENT[b], *np.round(J[b], 4).tolist()] for b in BONES],
    "tails": {k: np.round(x, 4).tolist() for k, x in tails.items()},
    "tex": tex,
}
json.dump(out, open(D + "fighter.json", "w"))
print(
    who, "verts", len(v), "tris", len(idx), "KB", os.path.getsize(D + "fighter.json") // 1024, {k: len(x) // 1024 for k, x in tex.items()}
)
