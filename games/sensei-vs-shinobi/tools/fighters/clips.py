# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 alibaba/open-code-review Contributors
"""Fighter motion: CMU mocap clips retargeted to the game skeleton, plus hand-keyed moves with real shoulder and elbow planes."""

import sys, json, base64, math

sys.path.insert(0, ".")
import numpy as np
from mocap import Clip

M = np.load("out/sensei/mesh.npz")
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
H = dict(zip(BONES, M["heads"]))
TA = {k: np.array(v) for k, v in json.loads(str(M["tails"])).items()}
KEEP = [b for b in BONES if b not in ("jaw", "bicL", "bicR")]
PAR = {"hips": None, "spine": "hips", "chest": "spine", "neck": "chest", "head": "neck"}
for s in "LR":
    PAR.update(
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
        }
    )
unit = lambda v: np.asarray(v, float) / np.linalg.norm(v)


def between(a, b):
    a, b = unit(a), unit(b)
    c = np.cross(a, b)
    d = a @ b
    K = np.array([[0, -c[2], c[1]], [c[2], 0, -c[0]], [-c[1], c[0], 0]])
    return np.eye(3) + K + K @ K / (1 + d)


def ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def euler(x, y, z):
    cx, sx, cy, sy, cz, sz = [f(math.radians(a)) for a in (x, y, z) for f in (math.cos, math.sin)]
    return (
        np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
        @ np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
        @ np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    )


def m2q(R):
    R = np.asarray(R)
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1) * 2
        q = [(R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, 0.25 * s]
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = math.sqrt(max(1e-9, R[i, i] - R[j, j] - R[k, k] + 1)) * 2
        q = [0, 0, 0, (R[k, j] - R[j, k]) / s]
        q[i] = 0.25 * s
        q[j] = (R[j, i] + R[i, j]) / s
        q[k] = (R[k, i] + R[i, k]) / s
    return np.array(q) / np.linalg.norm(q)


def q2m(q):
    x, y, z, w = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


NEXT = {}
for s in "LR":
    NEXT.update(
        {
            "uarm" + s: H["farm" + s],
            "farm" + s: H["hand" + s],
            "ftw" + s: H["hand" + s],
            "thigh" + s: H["shin" + s],
            "shin" + s: H["foot" + s],
        }
    )
bind = {b: unit(NEXT[b] - H[b]) for b in NEXT}
LEG = np.linalg.norm(H["shinL"] - H["thighL"]) + np.linalg.norm(H["footL"] - H["shinL"])
STAND = H["hips"][1] - H["footL"][1]
SRC = {"hips": "root", "spine": "lowerback", "chest": "thorax", "neck": "lowerneck", "head": "head"}
for s, c in (("L", "l"), ("R", "r")):
    SRC.update(
        {
            "clav" + s: c + "clavicle",
            "uarm" + s: c + "humerus",
            "farm" + s: c + "radius",
            "ftw" + s: c + "radius",
            "hand" + s: c + "wrist",
            "thigh" + s: c + "femur",
            "shin" + s: c + "tibia",
            "foot" + s: c + "foot",
            "toes" + s: c + "toes",
        }
    )


def pack_clip(name, loc, pos, fps, marks, loop=False):
    q = np.array([[m2q(L[b]) for b in KEEP] for L in loc])
    for i in range(1, len(q)):
        q[i] *= np.where((q[i] * q[i - 1]).sum(-1) < 0, -1, 1)[:, None]
    pos = np.array(pos)
    OUT[name] = {
        "n": len(q),
        "fps": fps,
        "loop": loop,
        "marks": marks,
        "q": base64.b64encode(np.round(q * 32767).astype(np.int16).tobytes()).decode(),
        "p": base64.b64encode(np.round(pos * 1000).clip(-32767, 32767).astype(np.int16).tobytes()).decode(),
    }
    print(
        name,
        len(q),
        "frames",
        "dz %.1f dx %.1f y %.1f..%.1f" % (pos[-1, 2] - pos[0, 2], pos[-1, 0] - pos[0, 0], pos[:, 1].min(), pos[:, 1].max()),
        marks,
    )
    RAW[name] = (loc, pos)


OUT = {}
RAW = {}


def mocap(name, src, a, b, fps=30, marks={}, fwd=None, mirror=False, loop=False, detrend=False, yaw=None):
    c = Clip(src)
    fr = np.arange(a, b + 1e-6, 60 / fps).astype(int)
    fr = fr[fr < c.n]
    leg = np.linalg.norm(c.rest_t[c.id["ltibia"]]) + np.linalg.norm(c.rest_t[c.id["lfoot"]])
    k = LEG / leg
    # heading: where the striking hand goes at contact, or the way the chest faces
    if yaw is None:
        if fwd:
            f, h = fwd
            d = c.pos(h)[f] - c.pos("root")[f]
            yaw = math.atan2(d[0], d[2])
        elif fwd is False:
            d = c.pos("root")[fr[-1]] - c.pos("root")[fr[0]]
            yaw = math.atan2(d[0], d[2])
        else:
            R = c.rot("root")[fr[0]]
            yaw = math.atan2(R[0, 2], R[2, 2])
    Y = ry(-yaw)
    AL = {}
    for g in NEXT:
        ch = {"uarm": "radius", "farm": "wrist", "ftw": "wrist", "thigh": "tibia", "shin": "foot"}[g[:-1]]
        AL[g] = between(bind[g], c.rest_t[c.id[("l" if g[-1] == "L" else "r") + ch]])
    loc = []
    pos = []
    p0 = c.pos("root")[fr[0]]
    foot = min(c.pos("lfoot")[:, 1].min(), c.pos("rfoot")[:, 1].min())
    for f in fr:
        W = {}
        for b in KEEP:
            W[b] = Y @ c.rot(SRC[b])[f] @ AL.get(b, np.eye(3))
        # half of the wrist roll travels down the forearm
        for s in "LR":
            q0, q1 = m2q(W["farm" + s]), m2q(Y @ c.rot(("l" if s == "L" else "r") + "wrist")[f] @ AL["farm" + s])
            q1 = q1 if q0 @ q1 > 0 else -q1
            W["hand" + s] = q2m(q1)
            W["ftw" + s] = q2m(unit(q0 + q1))
        loc.append({b: (W[PAR[b]].T @ W[b] if PAR[b] else W[b]) for b in KEEP})
        p = Y @ (c.pos("root")[f] - p0 * [1, 0, 1]) * k
        pos.append([p[0], p[1] - foot * k, p[2]])
    pos = np.array(pos)
    if loop:  # blend the seam of the cycle
        n = len(loc)
        m = max(2, n // 6)
        per = pos[-1] - pos[0]
        for i in range(m):
            t = (1 - i / m) * 0.5
            j = n - 1
            for b in KEEP:
                q0, q1 = m2q(loc[i][b]), m2q(loc[-1][b])
                q1 = q1 if q0 @ q1 > 0 else -q1
                loc[i][b] = q2m(unit(q0 * (1 - t) + q1 * t))
    if mirror:
        S = np.diag([-1, 1, 1])
        sw = lambda b: b[:-1] + ("R" if b[-1] == "L" else "L") if b[-1] in "LR" else b
        loc = [{b: S @ L[sw(b)] @ S for b in KEEP} for L in loc]
        pos = pos * [-1, 1, 1]
    pack_clip(name, loc, pos, fps, {k_: round((v - a) / 60, 3) for k_, v in marks.items()}, loop)
    return c


# ---- hand-keyed motion: body frame x = own left, y up, z forward
def frame(d, ax):
    d = unit(d)
    ax = unit(ax - d * (ax @ d))
    return np.stack([d, ax, np.cross(d, ax)], 1)


def solve(k):
    """One keyframe to local rotations: spine as eulers, arms as directions, legs by foot targets."""
    W = {}
    W["hips"] = euler(*k["hips"])
    W["spine"] = W["hips"] @ euler(*(np.array(k["spine"]) * 0.5))
    W["chest"] = W["spine"] @ euler(*(np.array(k["spine"]) * 0.5))
    W["neck"] = W["chest"] @ euler(*(np.array(k["head"]) * 0.4))
    W["head"] = W["chest"] @ euler(*k["head"])
    for s, sg in (("L", 1), ("R", -1)):
        sh = k.get("sh" + s, (0, 0))
        W["clav" + s] = W["chest"] @ euler(0, sg * sh[1] * -1, sg * sh[0])
        u = unit(k["u" + s])
        f = unit(k["f" + s])
        b0, b1 = bind["uarm" + s], bind["farm" + s]
        # arm directions are given relative to the chest, elbows hinge in the plane both segments share
        ax0 = np.cross(b0, np.array([0, 0, 1.0]))
        ax = np.cross(u, f)
        ax = ax if np.linalg.norm(ax) > 0.05 else np.cross(u, np.array([0, 0.3, 1.0]))
        Ru = W["chest"] @ frame(u, ax) @ frame(b0, ax0).T
        Rf = W["chest"] @ frame(f, ax) @ frame(b1, ax0).T
        W["uarm" + s] = Ru
        W["farm" + s] = Rf
        w = k.get("w" + s, (0, 0, 0))
        tw = euler(0, 0, 0)
        roll = math.radians(k.get("roll" + s, 0))
        a = f
        K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
        Rr = np.eye(3) + math.sin(roll) * K + (1 - math.cos(roll)) * K @ K
        Kh = np.eye(3) + math.sin(roll / 2) * K + (1 - math.cos(roll / 2)) * K @ K
        C = W["chest"]
        W["ftw" + s] = C @ Kh @ C.T @ Rf
        W["hand" + s] = C @ Rr @ C.T @ Rf @ euler(*w)
        hp = np.array(k["pos"]) + W["hips"] @ (H["thigh" + s] - H["hips"])
        ft = np.array(k["foot" + s], float)
        L1 = np.linalg.norm(H["shin" + s] - H["thigh" + s])
        L2 = np.linalg.norm(H["foot" + s] - H["shin" + s])
        d = ft - hp
        D = min(np.linalg.norm(d), (L1 + L2) * 0.998)
        d = unit(d)
        ca = np.clip((L1 * L1 + D * D - L2 * L2) / (2 * L1 * D), -1, 1)
        fy = math.radians(k.get("fy" + s, sg * 12))
        pole = np.array([math.sin(fy), 0.12, math.cos(fy)])
        pl = unit(pole - d * (pole @ d))
        kn = hp + d * L1 * ca + pl * L1 * math.sqrt(1 - ca * ca)
        an = hp + d * D
        lax = np.cross(pl, d)
        W["thigh" + s] = frame(kn - hp, lax) @ frame(bind["thigh" + s], np.cross(np.array([0, 0, 1.0]), bind["thigh" + s])).T
        W["shin" + s] = frame(an - kn, lax) @ frame(bind["shin" + s], np.cross(np.array([0, 0, 1.0]), bind["shin" + s])).T
        W["foot" + s] = ry(fy) @ euler(k.get("fp" + s, 0), 0, 0)
        W["toes" + s] = ry(fy) @ euler(min(0, k.get("fp" + s, 0)) * 0, 0, 0) if k.get("fp" + s, 0) > 8 else W["foot" + s]
    return {b: (W[PAR[b]].T @ W[b] if PAR[b] else W[b]) for b in KEEP}


ANK = H["footL"][1] - (M["P"][:, 1].min())
LAG = {
    "neck": 0.05,
    "head": 0.07,
    "farmL": 0.045,
    "farmR": 0.045,
    "ftwL": 0.06,
    "ftwR": 0.06,
    "handL": 0.08,
    "handR": 0.08,
    "clavL": -0.02,
    "clavR": -0.02,
}


def keyed(name, keys, fps=30, marks={}, loop=False):
    """Interpolates solved keys with smooth tangents; outer joints trail the ones that drive them."""
    base = dict(
        pos=(0, STAND + ANK - 0.12, 0),
        hips=(0, 0, 0),
        spine=(0, 0, 0),
        head=(0, 0, 0),
        uL=(0.55, -1, 0.05),
        fL=(0.2, -1, 0.35),
        uR=(-0.55, -1, 0.05),
        fR=(-0.2, -1, 0.35),
        footL=(1.35, ANK, 0.5),
        footR=(-1.35, ANK, -0.5),
    )
    cur = dict(base)
    K = []
    for t, d in keys:
        cur = {**cur, **d}
        K.append((t, dict(cur)))
    T = np.array([t for t, _ in K])
    S = [solve(k) for _, k in K]
    Q = {b: np.array([m2q(s[b]) for s in S]) for b in KEEP}
    P = np.array([k["pos"] for _, k in K], float)
    for b in KEEP:
        for i in range(1, len(T)):
            if Q[b][i] @ Q[b][i - 1] < 0:
                Q[b][i] *= -1

    def tang(X):
        m = np.zeros_like(X)
        m[1:-1] = (
            (X[2:] - X[1:-1]) / (T[2:] - T[1:-1])[:, None] * (T[1:-1] - T[:-2])[:, None]
            + (X[1:-1] - X[:-2]) / (T[1:-1] - T[:-2])[:, None] * (T[2:] - T[1:-1])[:, None]
        ) / (T[2:] - T[:-2])[:, None]
        m[1:-1] *= np.where(((X[2:] - X[1:-1]) * (X[1:-1] - X[:-2])) <= 0, 0.0, 1)
        return m

    def at(X, m, t):
        t = min(max(t, T[0]), T[-1])
        i = min(np.searchsorted(T, t, "right") - 1, len(T) - 2)
        h = T[i + 1] - T[i]
        u = (t - T[i]) / h
        return (
            (2 * u**3 - 3 * u * u + 1) * X[i]
            + (u**3 - 2 * u * u + u) * h * m[i]
            + (-2 * u**3 + 3 * u * u) * X[i + 1]
            + (u**3 - u * u) * h * m[i + 1]
        )

    G = {b: tang(Q[b]) for b in KEEP}
    mp = tang(P)
    n = int(round(T[-1] * fps)) + 1
    loc = [{b: q2m(unit(at(Q[b], G[b], i / fps - LAG.get(b, 0) * (1 if 0 < i < n - 1 else 1)))) for b in KEEP} for i in range(n)]
    pos = [at(P, mp, i / fps) - [0, 0, 0] for i in range(n)]
    pack_clip(name, loc, pos, fps, marks, loop)


# ---- contact with the ground, measured on the skinned mesh
SK = (M["P"], M["W"].argsort(1)[:, ::-1][:, :4])
SK = SK + (np.take_along_axis(M["W"], SK[1], 1),)
SUB = np.nonzero(M["P"][:, 1] < -6.6)[0]
ALL = np.arange(0, len(M["P"]), 5)
ALL = ALL[np.abs(M["P"][ALL, 2]) < 3.3]


def low(loc, pos, sub):
    W = {}
    X = {}
    for b in KEEP:
        p = PAR[b]
        W[b] = W[p] @ loc[b] if p else loc[b]
        X[b] = X[p] + W[p] @ (H[b] - H[p]) if p else np.array(pos)
    W["jaw"], X["jaw"] = W["head"], X["head"] + W["head"] @ (H["jaw"] - H["head"])
    for s in "LR":
        W["bic" + s], X["bic" + s] = W["uarm" + s], X["uarm" + s] + W["uarm" + s] @ (H["bic" + s] - H["uarm" + s])
    R = np.stack([W[b] for b in BONES])
    O = np.stack([X[b] - W[b] @ H[b] for b in BONES])
    P, J, w = SK[0][sub], SK[1][sub], SK[2][sub]
    w = w / w.sum(1, keepdims=True)
    return (np.einsum("nkij,nj->nki", R[J], P)[..., 1] * w + O[J][..., 1] * w).sum(1).min()


def ground(name, mode="feet"):
    """feet: one sole always touches; body: nothing sinks, whatever part is lowest rests on the ground; air: constant offset."""
    loc, pos = RAW[name]
    L = np.array([low(l, p, SUB if mode == "feet" else ALL) for l, p in zip(loc, pos)])
    if mode == "air":
        L[:] = L.min()
    elif len(L) > 4:
        k = np.array([1, 2, 3, 2, 1.0]) / 9
        L = np.minimum(np.convolve(np.pad(L, 2, "edge"), k, "valid"), L + 0.12)
    pos = pos.copy()
    pos[:, 1] -= L
    o = OUT[name]
    o["p"] = base64.b64encode(np.round(pos * 1000).clip(-32767, 32767).astype(np.int16).tobytes()).decode()
    RAW[name] = (loc, pos)
    return L.min(), L.max()


S0 = STAND + ANK
STANCE = dict(
    pos=(0, S0 - 0.55, 0),
    hips=(3, -14, 0),
    spine=(9, -8, 0),
    head=(-9, 16, 0),
    shL=(4, 2),
    shR=(4, 2),
    uL=(0.72, -0.95, 0.12),
    fL=(-0.05, -0.2, 1),
    uR=(-0.72, -0.95, 0.1),
    fR=(0.1, -0.1, 1),
    rollL=0,
    rollR=0,
    wL=(0, 0, 0),
    wR=(0, 0, 0),
    footL=(1.35, ANK, 1.5),
    footR=(-1.45, ANK, -1.35),
    fyL=8,
    fyR=-38,
    fpL=0,
    fpR=0,
)


def plus(d, **k):
    return {**d, **k}


def authored():
    b = STANCE
    keyed(
        "idle",
        [
            (0, b),
            (
                0.55,
                dict(pos=(0.05, S0 - 0.62, 0), spine=(10.5, -8, 0), shL=(7, 2), shR=(7, 2), uL=(0.76, -0.93, 0.1), uR=(-0.76, -0.93, 0.08)),
            ),
            (
                1.35,
                dict(
                    pos=(0.22, S0 - 0.5, 0.05),
                    spine=(6.5, -7, 1),
                    head=(-8, 15, -1),
                    shL=(1, 0),
                    shR=(1, 0),
                    uL=(0.68, -0.97, 0.14),
                    uR=(-0.68, -0.97, 0.12),
                ),
            ),
            (2.4, b),
        ],
        24,
        loop=True,
    )
    # double biceps: sink and gather, sweep the arms out wide, fold the elbows, squeeze, breathe, squeeze again
    keyed(
        "flex",
        [
            (0, b),
            (
                0.34,
                dict(
                    pos=(0, S0 - 1.0, 0.1),
                    hips=(10, -6, 0),
                    spine=(26, -3, 0),
                    head=(6, 4, 0),
                    shL=(-3, 14),
                    shR=(-3, 14),
                    uL=(0.42, -1, 0.42),
                    fL=(-0.75, -0.75, 0.75),
                    uR=(-0.42, -1, 0.42),
                    fR=(0.75, -0.75, 0.75),
                    rollL=-25,
                    rollR=25,
                ),
            ),
            (
                0.68,
                dict(
                    pos=(0, S0 - 0.42, 0.05),
                    hips=(-2, 0, 0),
                    spine=(-6, 0, 0),
                    head=(-3, 0, 0),
                    shL=(4, -8),
                    shR=(4, -8),
                    uL=(1, -0.42, 0.12),
                    fL=(1, -0.12, 0.22),
                    uR=(-1, -0.42, 0.12),
                    fR=(-1, -0.12, 0.22),
                    rollL=10,
                    rollR=-10,
                ),
            ),
            (
                0.98,
                dict(
                    pos=(0, S0 - 0.24, 0),
                    spine=(-11, 0, 0),
                    head=(-2, 0, 0),
                    shL=(14, -8),
                    shR=(14, -8),
                    uL=(1, 0.10, 0.06),
                    fL=(0.62, 1, 0.12),
                    uR=(-1, 0.10, 0.06),
                    fR=(-0.62, 1, 0.12),
                    rollL=45,
                    rollR=-45,
                ),
            ),
            (
                1.24,
                dict(
                    pos=(0, S0 - 0.2, 0),
                    spine=(-13, 0, 0),
                    head=(1, 0, 0),
                    shL=(17, -8),
                    shR=(17, -8),
                    uL=(1, 0.34, 0.08),
                    fL=(-0.55, 1, 0.06),
                    uR=(-1, 0.34, 0.08),
                    fR=(0.55, 1, 0.06),
                    rollL=70,
                    rollR=-70,
                    wL=(0, 0, 18),
                    wR=(0, 0, -18),
                ),
            ),
            (
                1.42,
                dict(
                    pos=(0, S0 - 0.34, 0),
                    spine=(-9, 0, 0),
                    head=(5, 0, 0),
                    shL=(14, -3),
                    shR=(14, -3),
                    uL=(1, 0.30, 0.16),
                    fL=(-0.92, 1, 0.08),
                    uR=(-1, 0.30, 0.16),
                    fR=(0.92, 1, 0.08),
                    wL=(0, 0, 34),
                    wR=(0, 0, -34),
                ),
            ),
            (
                1.95,
                dict(
                    pos=(0, S0 - 0.27, 0),
                    spine=(-11, 2, 0),
                    head=(3, 4, 0),
                    shL=(15, -5),
                    shR=(15, -5),
                    uL=(1, 0.33, 0.13),
                    fL=(-0.78, 1, 0.08),
                    uR=(-1, 0.33, 0.13),
                    fR=(0.78, 1, 0.08),
                ),
            ),
            (
                2.30,
                dict(
                    pos=(0.22, S0 - 0.42, 0),
                    hips=(0, 8, 0),
                    spine=(-7, 16, -4),
                    head=(4, 26, 0),
                    shL=(17, -2),
                    shR=(12, -6),
                    uL=(1, 0.42, 0.20),
                    fL=(-1.05, 1, 0.06),
                    uR=(-1, 0.16, 0.08),
                    fR=(0.66, 1, 0.12),
                    wL=(0, 0, 42),
                    wR=(0, 0, -26),
                ),
            ),
            (
                2.85,
                dict(pos=(0.2, S0 - 0.37, 0), hips=(0, 8, 0), spine=(-9, 15, -4), head=(3, 27, 0), uL=(1, 0.43, 0.18), fL=(-0.98, 1, 0.06)),
            ),
            (
                3.25,
                dict(
                    pos=(0, S0 - 0.3, 0),
                    hips=(0, 0, 0),
                    spine=(-2, 0, 0),
                    head=(0, 0, 0),
                    shL=(8, -2),
                    shR=(8, -2),
                    uL=(1, -0.25, 0.2),
                    fL=(0.55, 0.55, 0.6),
                    uR=(-1, -0.25, 0.2),
                    fR=(-0.55, 0.55, 0.6),
                    rollL=35,
                    rollR=-35,
                    wL=(0, 0, 5),
                    wR=(0, 0, -5),
                ),
            ),
            (3.75, b),
        ],
        30,
    )
    # heavy hit to the chest: folds, reels a step back, then sets the feet again
    keyed(
        "stagger",
        [
            (0, b),
            (
                0.09,
                dict(
                    pos=(0, S0 - 0.7, -0.55),
                    hips=(16, -4, 0),
                    spine=(30, 10, 4),
                    head=(16, -6, 8),
                    shL=(8, 10),
                    shR=(8, 10),
                    uL=(0.7, -0.7, 0.75),
                    fL=(0.2, -0.2, 1),
                    uR=(-0.7, -0.7, 0.75),
                    fR=(-0.2, -0.2, 1),
                ),
            ),
            (
                0.24,
                dict(
                    pos=(-0.1, S0 - 0.75, -1.7),
                    hips=(-10, -18, 0),
                    spine=(-16, -14, -6),
                    head=(-24, -10, -8),
                    shL=(6, -8),
                    shR=(6, -8),
                    uL=(1, -0.25, 0.45),
                    fL=(0.7, 0.2, 0.8),
                    uR=(-1, -0.35, 0.2),
                    fR=(-0.8, 0.3, 0.6),
                    footL=(1.5, ANK + 0.5, 1.1),
                    footR=(-1.6, ANK, -1.7),
                    fpL=-14,
                ),
            ),
            (
                0.44,
                dict(
                    pos=(-0.1, S0 - 1.25, -2.6),
                    hips=(4, -22, 0),
                    spine=(12, -14, -5),
                    head=(4, 4, -4),
                    uL=(0.95, -0.6, 0.5),
                    fL=(0.3, -0.3, 1),
                    uR=(-1, -0.5, -0.1),
                    fR=(-0.6, -0.1, 0.8),
                    footL=(1.5, ANK, -0.2),
                    footR=(-1.8, ANK, -3.7),
                    fpL=0,
                ),
            ),
            (
                0.80,
                dict(
                    pos=(0, S0 - 1.0, -2.3),
                    hips=(8, -16, 0),
                    spine=(20, -8, 0),
                    head=(4, 10, 0),
                    shL=(4, 6),
                    shR=(4, 6),
                    uL=(0.55, -1, 0.35),
                    fL=(-0.55, -0.1, 0.8),
                    uR=(-0.8, -0.9, 0.05),
                    fR=(-0.1, -0.45, 1),
                    footL=(1.4, ANK, -0.2),
                    footR=(-1.6, ANK, -3.4),
                ),
            ),
            (1.3, plus(b, pos=(0, S0 - 0.55, -1.6), footL=(1.35, ANK, -0.1), footR=(-1.45, ANK, -2.95))),
        ],
        30,
    )
    # finisher: coil, spring, then both fists down on landing
    keyed(
        "leap",
        [
            (0, b),
            (
                0.30,
                dict(
                    pos=(0, S0 - 2.5, 0.1),
                    hips=(24, -8, 0),
                    spine=(34, 0, 0),
                    head=(-30, 4, 0),
                    uL=(0.55, -0.6, -0.9),
                    fL=(0.25, -0.9, -0.2),
                    uR=(-0.55, -0.6, -0.9),
                    fR=(-0.25, -0.9, -0.2),
                ),
            ),
            (0.40, dict(pos=(0, S0 - 2.55, 0.1))),
            (
                0.56,
                dict(
                    pos=(0, S0 + 0.15, 0.4),
                    hips=(0, -4, 0),
                    spine=(-8, 0, 0),
                    head=(-18, 0, 0),
                    uL=(0.5, 1, 0.5),
                    fL=(0.05, 1, 0.2),
                    uR=(-0.5, 1, 0.5),
                    fR=(-0.05, 1, 0.2),
                    footL=(1.1, ANK + 0.55, 0.4),
                    footR=(-1.1, ANK + 0.6, -0.5),
                    fpL=40,
                    fpR=42,
                ),
            ),
            (
                0.85,
                dict(
                    pos=(0, S0 + 0.6, 0.4),
                    hips=(14, 0, 0),
                    spine=(4, 0, 0),
                    footL=(1.0, ANK + 2.6, -0.6),
                    footR=(-1.0, ANK + 3.4, -1.5),
                    fpL=45,
                    fpR=50,
                ),
            ),
        ],
        30,
    )
    # beaten: knees give way, sways, then drops forward
    keyed(
        "collapse",
        [
            (0, b),
            (
                0.22,
                dict(
                    pos=(0, S0 - 0.8, -0.7),
                    hips=(-8, -8, 0),
                    spine=(-20, 0, 5),
                    head=(-22, 0, 6),
                    uL=(0.9, -0.3, 0.5),
                    fL=(0.6, 0.1, 0.8),
                    uR=(-0.9, -0.3, 0.5),
                    fR=(-0.6, 0.1, 0.8),
                ),
            ),
            (
                0.75,
                dict(
                    pos=(0, S0 - 3.6, 0.4),
                    hips=(4, -6, 0),
                    spine=(8, 0, -3),
                    head=(22, 0, -6),
                    uL=(0.6, -1, 0.1),
                    fL=(0.2, -1, 0.35),
                    uR=(-0.6, -1, 0.1),
                    fR=(-0.2, -1, 0.3),
                    footL=(1.3, ANK + 0.2, -2.6),
                    footR=(-1.4, ANK + 0.3, -3.4),
                    fpL=55,
                    fpR=60,
                ),
            ),
            (0.98, dict(pos=(0, S0 - 4.3, 0.6), spine=(16, 0, -4), head=(30, 0, -8))),
            (1.6, dict(pos=(-0.1, S0 - 4.25, 0.55), spine=(6, 4, -7), head=(20, 6, -14))),
            (
                2.05,
                dict(
                    pos=(0.3, S0 - 6.0, 2.2),
                    hips=(58, -8, 0),
                    spine=(18, 0, 0),
                    head=(-10, 20, 0),
                    uL=(0.7, -0.1, 1),
                    fL=(0.1, 0.6, 0.9),
                    uR=(-0.8, -0.3, 0.8),
                    fR=(-0.2, 0.5, 0.9),
                    footL=(1.4, ANK + 0.3, -4.4),
                    footR=(-1.5, ANK + 0.3, -5.0),
                    fpL=80,
                    fpR=80,
                ),
            ),
            (
                2.25,
                dict(
                    pos=(0.3, S0 - 8.0, 3.0),
                    hips=(86, -8, 0),
                    spine=(6, 0, 0),
                    head=(-14, 55, 0),
                    uL=(1, 0.35, 0.3),
                    fL=(0.45, 1, 0.1),
                    uR=(-1, 0.1, 0.25),
                    fR=(-0.55, 1, 0.1),
                    footL=(1.7, ANK + 0.2, -5.3),
                    footR=(-1.7, ANK + 0.2, -5.6),
                    fpL=88,
                    fpR=88,
                ),
            ),
            (2.9, dict()),
        ],
        30,
        {"knees": 0.85, "floor": 2.2},
    )


def cycle(src, a, b, name, n0=0, **k):
    """Cuts one full stride between two left heel strikes."""
    c = Clip(src)
    f, r = c.pos("lfoot"), c.pos("root")
    d = r[b] - r[a]
    d[1] = 0
    d /= np.linalg.norm(d)
    s = (f - r) @ d
    pk = [i for i in range(a + 6, b - 6) if s[i] == s[i - 6 : i + 7].max()]
    mocap(name, src, pk[n0], pk[n0 + 1], 30, fwd=False, loop=True, **k)
    return pk


if __name__ == "__main__":
    mocap("cross", "02_05", 52, 124, 30, {"hit": 86}, fwd=(88, "rhand"))
    mocap("gut", "02_05", 572, 640, 30, {"hit": 601}, fwd=(604, "rhand"))
    mocap("chop", "79_01", 262, 400, 30, {"hit": 346}, fwd=(348, "rhand"))
    mocap("throw", "113_24", 140, 206, 30, {"hit": 183}, fwd=(186, "rhand"))
    mocap("swing", "124_07", 490, 580, 30, {"hit": 518}, fwd=(520, "lhand"), mirror=True)
    mocap("fall", "90_18", 36, 104, 30, {"hit": 62})
    mocap("getup", "140_08", 168, 404, 24)
    mocap("run", "09_01", 8, 52, 30, fwd=False, loop=True)
    print(cycle("82_09", 380, 600, "walk", 0))
    authored()
    for n, m in dict(
        cross="feet",
        gut="feet",
        chop="feet",
        throw="feet",
        swing="feet",
        fall="body",
        getup="body",
        run="air",
        walk="feet",
        idle="feet",
        flex="feet",
        stagger="feet",
        leap="none",
        collapse="body",
    ).items():
        if m != "none":
            print(n, "ground %.2f %.2f" % ground(n, m), end=" | ")
    json.dump(OUT, open("out/clips.json", "w"))
    print(sum(len(v["q"]) + len(v["p"]) for v in OUT.values()) // 1024, "KB")
