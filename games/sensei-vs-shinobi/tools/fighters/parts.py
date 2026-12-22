# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 alibaba/open-code-review Contributors
import numpy as np, os
from human import *
from PIL import Image

BASE = pack("base.pack")
TG = Targets()
F0 = BASE["faceVerts"].reshape(-1, 4).astype(np.int64)
FUV0 = BASE["faceUVs"].reshape(-1, 4).astype(np.int64)
UV0 = BASE["uvs"].reshape(-1, 2)
M = "macrodetails/"
BONES = [
    "hips",
    "spine",
    "chest",
    "neck",
    "head",
    "jaw",
    "clavL",
    "uarmL",
    "farmL",
    "ftwL",
    "handL",
    "thighL",
    "shinL",
    "footL",
    "toesL",
    "clavR",
    "uarmR",
    "farmR",
    "ftwR",
    "handR",
    "thighR",
    "shinR",
    "footR",
    "toesR",
    "bicL",
    "bicR",
]
PARENT = {"hips": None, "spine": "hips", "chest": "spine", "neck": "chest", "head": "neck", "jaw": "head"}
for s in "LR":
    PARENT.update(
        {
            "clav" + s: "chest",
            "uarm" + s: "clav" + s,
            "farm" + s: "uarm" + s,
            "ftw" + s: "farm" + s,
            "hand" + s: "ftw" + s,
            "thigh" + s: "hips",
            "shin" + s: "thigh" + s,
            "foot" + s: "shin" + s,
            "toes" + s: "foot" + s,
            "bic" + s: "uarm" + s,
        }
    )


def bone_of(n):
    b, _, s = n.partition(".")
    if b in ("root", "pelvis", "spine05"):
        return "hips"
    if b in ("spine04", "spine03"):
        return "spine"
    if b in ("spine02", "spine01", "breast"):
        return "chest"
    if b.startswith("neck"):
        return "neck"
    if b in ("clavicle", "shoulder01"):
        return "clav" + s
    if b.startswith("upperarm"):
        return "uarm" + s
    if b == "lowerarm01":
        return "farm" + s
    if b == "lowerarm02":
        return "ftw" + s
    if b.startswith(("wrist", "metacarpal", "finger")):
        return "hand" + s
    if b.startswith("upperleg"):
        return "thigh" + s
    if b.startswith("lowerleg"):
        return "shin" + s
    if b == "foot":
        return "foot" + s
    if b.startswith("toe"):
        return "toes" + s
    return "head"


BN = [b["name"] for b in BASE["meta"]["bones"]]


def weights_full():
    n = BASE["meta"]["vertexCount"]
    off = BASE["wOff"]
    W = np.zeros((n, len(BN)), np.float32)
    vi = np.repeat(np.arange(n), np.diff(off))
    W[vi, BASE["wBone"]] = BASE["wVal"]
    return W


WF = weights_full()
WB = np.zeros((len(WF), len(BONES)), np.float32)
for i, n in enumerate(BN):
    WB[:, BONES.index(bone_of(n))] += WF[:, i]
WB /= np.maximum(WB.sum(1, keepdims=True), 1e-6)
JV = BASE["meta"]["joints"]


def rot(axis, a):
    x, y, z = np.asarray(axis, float) / np.linalg.norm(axis)
    c, s = np.cos(a), np.sin(a)
    C = 1 - c
    return np.array(
        [
            [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
            [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
            [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
        ]
    )


class Fig:
    def __init__(s, shape):
        v = BASE["positions"].reshape(-1, 3).astype(float)
        for k, w in shape.items():
            if abs(w) > 1e-4:
                i, d = TG.get(k)
                np.add.at(v, i, d * w)
        s.v = v

    def j(s, n):
        return s.v[JV[n]].mean(0)

    def fit(s, name, v=None):
        v = s.v if v is None else v
        p = pack("proxies/%s.pack" % name)
        sc = np.array([abs(v[a][x] - v[b][x]) / d for x, (a, b, d) in enumerate(p["meta"]["scale"])])
        r = p["refs"].reshape(-1, 3)
        w = p["weights"].reshape(-1, 3)
        o = p["offsets"].reshape(-1, 3)
        return Part(name, (v[r] * w[..., None]).sum(1) + o * sc, *faces_of(p), refs=r, rw=w), p

    def fist(s, side, curl=(1.55, 1.75, 1.15), thumb=None):
        """Curls the fingers of the bind mesh into a fist around a grip."""
        ch = {}
        for f in range(1, 6):
            for k in range(1, 4):
                ch[(f, k)] = [s.j("finger%d-%d.%s____head" % (f, k, side)), s.j("finger%d-%d.%s____tail" % (f, k, side))]
        kn = ch[(5, 1)][0] - ch[(2, 1)][0]
        kn /= np.linalg.norm(kn)
        fd = ch[(3, 1)][1] - ch[(3, 1)][0]
        pn = np.cross(kn, fd)
        pn /= np.linalg.norm(pn)
        if pn @ np.array([-0.4 if side == "L" else 0.4, -1, 0]) < 0:
            pn = -pn
        out = s.v.copy()
        acc = np.zeros_like(out)
        wt = np.zeros(len(out))
        cur = {}
        for f in (2, 3, 4, 5, 1):
            T = np.eye(4)
            Rs = thumb_wrap(ch, cur, pn, kn) if f == 1 and thumb is None else None
            for k in range(1, 4):
                h, t = ch[(f, k)]
                d = t - h
                d /= np.linalg.norm(d)
                if f == 1:
                    ax = np.cross(d, pn * 0.7 + kn * 0.7)
                    a = thumb[k - 1] if thumb else 0
                else:
                    ax = np.cross(d, pn)
                    a = curl[k - 1] * (1 - 0.04 * (f - 2))
                R = np.eye(4)
                R[:3, :3] = Rs[k - 1] if Rs is not None and f == 1 else rot(ax, a)
                C = np.eye(4)
                C[:3, 3] = h
                D = np.eye(4)
                D[:3, 3] = -h
                T = T @ C @ R @ D
                cur[(f, k)] = (T[:3, :3] @ h + T[:3, 3], T[:3, :3] @ t + T[:3, 3])
                w = WF[:, BN.index("finger%d-%d.%s" % (f, k, side))]
                q = out0(s.v, T)
                acc += q * w[:, None]
                wt += w
        s.v = acc + s.v * (1 - wt)[:, None]


def thumb_wrap(ch, cur, pn, kn):
    """Finds thumb joint rotations that lay it across the curled index and middle fingers."""
    a = (cur[(2, 2)][0] + cur[(2, 2)][1]) / 2
    b = (cur[(3, 2)][0] + cur[(3, 2)][1]) / 2
    back = (cur[(2, 1)][0] + cur[(2, 1)][1]) / 2
    out = a - (cur[(2, 1)][0] + cur[(2, 3)][1]) / 2
    out /= np.linalg.norm(out)
    goal = [a + out * 0.20 - (b - a) * 0.35, b + out * 0.19]
    bones = [ch[(1, k)] for k in (1, 2, 3)]
    dirs = [t - h for h, t in bones]
    hinge = np.cross(dirs[1], pn * 0.3 + kn)
    hinge /= np.linalg.norm(hinge)

    def run(x):
        v = x[:3] + 1e-6
        n = np.linalg.norm(v)
        R1 = rot(v / n, n)
        Rs = [R1, rot(hinge, x[3]), rot(hinge, x[4])]
        T = np.eye(4)
        pts = []
        for (h, t), R in zip(bones, Rs):
            C = np.eye(4)
            C[:3, :3] = R
            C[:3, 3] = h - R @ h
            T = T @ C
            pts.append(T[:3, :3] @ t + T[:3, 3])
        return Rs, pts

    def cost(x):
        _, p = run(x)
        return (
            ((p[1] - goal[0]) ** 2).sum()
            + 1.6 * ((p[2] - goal[1]) ** 2).sum()
            + 0.010 * (x[:3] ** 2).sum()
            + 0.006 * ((x[3] - 0.35) ** 2 + (x[4] - 0.6) ** 2)
            + 0.2 * (min(0, x[3]) ** 2 + min(0, x[4]) ** 2 + max(0, x[4] - 1.2) ** 2 + max(0, x[3] - 1.0) ** 2)
        )

    r = np.random.default_rng(3)
    x = np.array([0.02, 0.02, 0.02, 0.3, 0.5])
    c = cost(x)
    st = 0.5
    for i in range(6000):
        y = x + r.normal(0, st, 5)
        d = cost(y)
        if d < c:
            x, c = y, d
        st = max(0.01, st * 0.9992)
    print("thumb", x.round(2), "cost %.4f" % c)
    return run(x)[0]


def out0(v, T):
    return v @ T[:3, :3].T + T[:3, 3]


def faces_of(p):
    n = p["faceSizes"].astype(int)
    o = np.concatenate([[0], np.cumsum(n)])
    fv = p["faceVerts"].astype(int)
    fu = p["faceUVs"].astype(int)
    uv = p["uvs"].reshape(-1, 2)
    return [fv[o[i] : o[i + 1]].tolist() for i in range(len(n))], [uv[fu[o[i] : o[i + 1]]] for i in range(len(n))]


class Part:
    """verts (dm, y up), polygon faces with per-corner uv, references into the body for weights and morphs."""

    def __init__(s, name, v, f, uv, refs=None, rw=None):
        s.name, s.v, s.f, s.uv, s.refs, s.rw = name, v, f, uv, refs, rw

    def copy(s, name):
        return Part(name, s.v.copy(), [list(x) for x in s.f], [x.copy() for x in s.uv], s.refs, s.rw)

    def keep(s, mask):
        f = [x for x, m in zip(s.f, mask) if m]
        uv = [x for x, m in zip(s.uv, mask) if m]
        u = np.unique(np.concatenate(f))
        mp = -np.ones(len(s.v), int)
        mp[u] = np.arange(len(u))
        s.v = s.v[u]
        s.f = [mp[x].tolist() for x in f]
        s.uv = uv
        s.refs = s.refs[u]
        s.rw = s.rw[u]
        return s

    def fc(s):
        return np.array([s.v[x].mean(0) for x in s.f])

    def uc(s):
        return np.array([x.mean(0) for x in s.uv])

    def normals(s):
        n = np.zeros_like(s.v)
        for x in s.f:
            a, b, c = s.v[x[0]], s.v[x[1]], s.v[x[2]]
            k = np.cross(b - a, c - a)
            if len(x) > 3:
                k = k + np.cross(c - a, s.v[x[3]] - a)
            n[x] += k
        return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)

    def weights(s):
        return (WB[s.refs] * s.rw[..., None]).sum(1)


def body_part(fig, mask, name="skin"):
    f = F0[mask]
    return Part(
        name,
        fig.v.copy(),
        f.tolist(),
        [UV0[x] for x in FUV0[mask]],
        np.repeat(np.arange(len(fig.v))[:, None], 3, 1),
        np.tile([1.0, 0, 0], (len(fig.v), 1)),
    ).keep(np.ones(len(f), bool))


def skin_faces():
    return (F0 < 13380).all(1)


def limit(W, k=4):
    i = np.argsort(-W, 1)[:, :k]
    w = np.take_along_axis(W, i, 1)
    w /= np.maximum(w.sum(1, keepdims=True), 1e-6)
    return i, w
