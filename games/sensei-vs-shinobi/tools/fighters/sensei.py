# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 alibaba/open-code-review Contributors
import sys

sys.path.insert(0, ".")
from kit import *
from sensei_shape import shape
from parts import WB
from figure import reset, studio, shot
import os

SK = "skin_%s.jpg" % os.environ.get("SK", "old_asian_male")


def mats():
    m = {}
    s = Mat("skin", 0.52)
    m["skin"] = s.color(s.tex(SK).outputs[0]).m
    s.nmap(bump=s.noise(900, 3), bk=0.12, dist=0.0006)
    s = Mat("shirt", 0.82)
    t = s.tex("outfit_male_casualsuit01.jpg").outputs[0]
    bw = s.n("RGBToBW")
    s.l(t, bw.inputs[0])
    lin = s.ramp(
        bw.outputs[0], [(0, (0.30, 0.28, 0.25)), (0.055, (0.66, 0.62, 0.55)), (0.10, (0.80, 0.77, 0.70)), (0.2, (0.88, 0.86, 0.8))]
    )
    dirt = s.ramp(s.noise(9, 8, 0.7), [(0.42, (1, 1, 1)), (0.68, (0.62, 0.53, 0.42))])
    s.color(s.mix(lin, dirt, 0.75, "MULTIPLY")).nmap("outfit_male_casualsuit01_normal.jpg", 1.3, cloth_bump(s, 1500), 0.12, 0.0004)
    m["shirt"] = s.m
    s = Mat("trousers", 0.86)
    t = s.tex("outfit_male_casualsuit01.jpg").outputs[0]
    bw = s.n("RGBToBW")
    s.l(t, bw.inputs[0])
    c = s.ramp(bw.outputs[0], [(0, (0.008, 0.008, 0.01)), (0.05, (0.028, 0.03, 0.038)), (0.3, (0.095, 0.1, 0.12))])
    dust = s.ramp(s.noise(7, 8, 0.75), [(0.5, (0, 0, 0)), (0.75, (0.09, 0.075, 0.055))])
    s.color(s.mix(c, dust, 0.8, "ADD")).nmap("outfit_male_casualsuit01_normal.jpg", 1.2, cloth_bump(s, 1400), 0.15, 0.0005)
    m["trousers"] = s.m
    s = Mat("vest", 0.8)
    c = s.ramp(s.noise(420, 2), [(0.3, (0.020, 0.026, 0.044)), (0.7, (0.045, 0.055, 0.085))])
    w = s.ramp(s.noise(8, 8, 0.75), [(0.5, (0, 0, 0)), (0.78, (0.075, 0.07, 0.065))])
    s.color(s.mix(c, w, 0.8, "ADD")).nmap(bump=s.noise(14, 5), bk=0.5, dist=0.012)
    m["vest"] = s.m
    s = Mat("tie", 0.5)
    g = s.n("TexWave")
    g.inputs["Scale"].default_value = 26
    r = s.n("Mapping")
    r.inputs["Rotation"].default_value = (0, 0.75, 0)
    s.l(s.pos(), r.inputs[0])
    s.l(r.outputs[0], g.inputs[0])
    s.color(s.ramp(g.outputs[1], [(0.62, (0.16, 0.012, 0.018)), (0.7, (0.42, 0.28, 0.10)), (0.8, (0.16, 0.012, 0.018))]))
    m["tie"] = s.m
    s = Mat("leather", 0.38)
    s.color(s.ramp(s.noise(30, 6), [(0.35, (0.012, 0.010, 0.009)), (0.75, (0.04, 0.03, 0.024))]))
    m["leather"] = s.m
    s = Mat("metal", 0.28)
    s.color((0.62, 0.5, 0.26))
    m["metal"] = s.m
    s = Mat("button", 0.4)
    s.color((0.05, 0.045, 0.05))
    m["button"] = s.m
    s = Mat("eye", 0.12)
    s.color(s.tex("eyes_darkbrown.png").outputs[0])
    m["eye"] = s.m
    s = Mat("hair", 0.5)
    t = s.tex("hair_short04.png")
    g = s.ramp(s.noise(11, 5), [(0.45, (1, 1, 1)), (0.7, (2.4, 2.4, 2.5))])
    s.color(s.mix(t.outputs[0], g, 0.8, "MULTIPLY")).alpha(t.outputs[1])
    m["hair"] = s.m
    return m


def suit_split(p):
    u = p.uc()
    y = 1 - u[:, 1]
    x = u[:, 0]
    shoes = ((x < 0.31) & (y < 0.3)) | ((x > 0.71) & (y < 0.2))
    tr = (x > 0.355) & (x < 0.715)
    return shoes, tr, ~(shoes | tr)


def tie(fig, shirt, m):
    """A loosened tie: knot below the open collar, blade over the shirt, loop rising under the collar."""
    bv = BVHTree.FromPolygons([Vector(x) for x in b3(shirt.v)], shirt.f)

    def front(x, y):
        h = bv.ray_cast(Vector(b3([x, y, 5])[0]), Vector((0, 1, 0)))
        return y3(np.array(h[0]))[0][2] if h[0] else -9

    skv = BVHTree.FromPolygons([Vector(x) for x in b3(fig.v)], F0[skin_faces()].tolist())

    def skin(x, y):
        h = skv.ray_cast(Vector(b3([x, y, 5])[0]), Vector((0, 1, 0)))
        return y3(np.array(h[0]))[0][2] if h[0] else -9

    ky = next(y for y in np.linspace(TOP - 0.7, TOP - 2.4, 60) if front(0, y) > -5 and front(-0.1, y) > -5 and front(0.1, y) > -5) - 0.12
    W = shirt.weights()
    V = []
    F = []

    def strip(rows, close=False):
        n = len(rows[0])
        o = len(V)
        V.extend([p for r in rows for p in r])
        for i in range(len(rows) - 1):
            for k in range(n - 1):
                F.append([o + i * n + k, o + i * n + n + k, o + i * n + n + k + 1, o + i * n + k + 1])

    ys = np.linspace(ky - 0.12, 1.35, 12)
    rows = []
    for i, y in enumerate(ys):
        t = i / 11
        h = 0.15 + 0.24 * t
        sk = 0.10 * math.sin(t * 2.2)
        z = max(front(k + sk, y) for k in (-h, -h / 2, 0, h / 2, h))
        rows.append([[k * h + sk, y, z + dz] for k, dz in ((-1, 0.05), (-0.5, 0.10), (0, 0.12), (0.5, 0.10), (1, 0.05))])
    strip(rows)
    kz = max(max(front(x, ky), skin(x, ky)) for x in (-0.12, 0, 0.12))
    strip(
        [
            [[k * w, ky + dy, kz + d + c] for k, c in ((-1, -0.1), (-0.6, 0.08), (0, 0.14), (0.6, 0.08), (1, -0.1))]
            for dy, w, d in ((0.42, 0.12, 0.02), (0.34, 0.31, 0.12), (0.05, 0.29, 0.16), (-0.22, 0.19, 0.13), (-0.30, 0.10, 0.06))
        ]
    )
    for sg in (1, -1):
        rows = []
        for t in np.linspace(0, 1, 8):
            x = sg * (0.08 + 0.78 * t)
            y = ky + 0.14 + (TOP - 0.12 - ky) * t**0.8
            z = skin(x, y)
            z = z if z > -5 else rows[-1][0][2]
            z += 0.10 + 0.10 * (1 - t)
            rows.append([[x - sg * 0.10, y + 0.05, z], [x + sg * 0.07, y - 0.10, z + 0.01]])
        strip(rows if sg < 0 else [r[::-1] for r in rows])
    V = np.array(V)
    d = ((V[:, None] - shirt.v[None]) ** 2).sum(-1).argmin(1)
    return obj(Part("tie", V, F, [np.zeros((4, 2))] * len(F)), m, W[d])


TOP = 5.02
DBG = 0
BROW = []


def ball(c, r, m, like, seg=8, flat=(1, 1, 1)):
    b = bmesh.new()
    bmesh.ops.create_uvsphere(b, u_segments=seg, v_segments=max(4, seg // 2 + 1), radius=1)
    V = np.array([v.co[:] for v in b.verts])
    F = [[v.index for v in f.verts] for f in b.faces]
    b.free()
    V = V * np.array(flat) * r + np.array(c)
    k = ((like.v - np.array(c)) ** 2).sum(1).argmin()
    W = np.repeat(like.weights()[k][None], len(V), 0)
    return obj(Part("ball", V, F, [np.zeros((len(f), 2)) for f in F]), m, W)


def skirt(o, belt):
    b = bm(o)
    low = [
        e
        for e in b.edges
        if e.is_boundary and max(v.co.z for v in e.verts) * 10 < belt + 0.35 and abs(e.verts[0].co.z - e.verts[1].co.z) < 0.03
    ]
    for dy, out in ((-0.022, 0.004), (-0.03, 0.002)):
        r = bmesh.ops.extrude_edge_only(b, edges=low)
        vs = [g for g in r["geom"] if isinstance(g, bmesh.types.BMVert)]
        for v in vs:
            d = Vector((v.co.x, v.co.y, 0)).normalized()
            v.co += d * out
            v.co.z += dy - (0.030 * max(0, 1 - abs(abs(v.co.x) - 0.035) / 0.05) if v.co.y < 0 and dy < -0.025 else 0)
        low = [g for g in r["geom"] if isinstance(g, bmesh.types.BMEdge) and g.is_boundary]
    done(o, b)


def brawn(f):
    """Thickens the arms around their bones: they carry the silhouette when the sensei poses."""
    v = f.v.copy()
    I = BONES.index
    for s in "LR":
        for a, b, ks, g in (
            ("upperarm01.%s____head", "lowerarm01.%s____head", ("uarm", "bic"), lambda t: 0.17 * np.exp(-(((t - 0.55) / 0.34) ** 2))),
            ("lowerarm01.%s____head", "wrist.%s____head", ("farm", "ftw"), lambda t: 0.05 + 0.19 * np.exp(-(((t - 0.26) / 0.30) ** 2))),
        ):
            p, q = f.j(a % s), f.j(b % s)
            L = np.linalg.norm(q - p)
            d = (q - p) / L
            w = sum(WB[:, I(k + s)] for k in ks)
            r = v - p
            al = r @ d
            ra = r - al[:, None] * d
            v += ra * (w * g(al / L))[:, None]
    f.v = v


def build(preview=False):
    global TOP
    m = mats()
    f = Fig(shape())
    brawn(f)
    f.fist("L")
    f.fist("R")
    O = []
    p, _ = f.fit("outfit_male_casualsuit01")
    sh, tr, st = suit_split(p)
    shirt = p.copy("shirt").keep(st)
    tro = p.copy("trousers").keep(tr)
    shoes, _ = f.fit("shoes_shoes04")
    TOP = f.j("neck01____head")[1] + 0.12
    so = obj(shirt, m["shirt"])
    # sleeves rolled above the elbow so that the arms read
    for s in "LR":
        a = f.j("upperarm01.%s____head" % s)
        e = f.j("lowerarm01.%s____head" % s)
        d = (e - a) / np.linalg.norm(e - a)
        sg = 1 if s == "L" else -1
        c = a + (e - a) * 0.70
        far = lambda q, sg=sg: q[0] * sg > 1.9
        cut(so, c - d * 0.42, d, only_if=far)
        cut(so, c, d, True, far)
        cuff = dup(so, "cuff" + s)
        drop(cuff, lambda q: not (q[0] * sg > 1.9 and (q - (c - d * 0.42)) @ d > 0))
        smooth(cuff, 2)
        inflate(cuff, 0.16)
        mod(cuff, "SOLIDIFY", thickness=0.012, offset=-1, use_rim_only=True)
        O.append(cuff)
    # waistcoat cut from the shirt itself, so it follows the same body
    v = dup(so, "vest")
    setmat(v, m["vest"])
    belt = f.j("spine05____head")[1]
    ax = abs(f.j("upperarm01.L____head")[0])
    print("belt", belt, "shoulder x", ax, "top", TOP)
    for sg in (1, -1):
        cut(v, [sg * (ax - 0.62), 3.9, 0], [sg * 1, 0.10, 0], True)
    vy = 2.7
    K = 0.245
    for sg in (1, -1):
        cut(v, [0, vy, 0], [-sg * 1, K, 0], None, lambda q: q[2] > 0.35)
    drop(v, lambda q: q[2] > 0.35 and (q[1] - vy) * K > abs(q[0]))
    drop(v, lambda q: q[1] > TOP - 0.02 or (abs(q[0]) < 0.6 and q[1] > TOP - 0.16 and q[2] < 0.35))
    belt = arr(v)[:, 1].min()
    skirt(v, belt)
    under = dup(v, "cover")
    smooth(v, 6, 0.5)
    inflate(v, 0.15)
    mod(v, "SOLIDIFY", thickness=0.010, offset=-1, use_rim_only=True)
    O.append(v)
    # drop what the waistcoat hides
    cv = bvh(under)
    under0 = dup(under, "u0")
    bpy.data.objects.remove(under)

    def hidden(q):
        h = cv.find_nearest(Vector(b3(q)[0]))
        return (
            h[3] is not None
            and h[3] < 0.0004
            and q[1] < TOP - 0.5
            and abs(q[0]) < ax - 0.75
            and (q[2] < 0.35 or abs(q[0]) > K * max(0, q[1] - vy) + 0.3)
            and q[1] > belt + 0.35
        )

    if DBG:
        print(
            "vest",
            arr(under0).min(0),
            arr(under0).max(0),
            tris(under0),
            [cv.ray_cast(Vector(b3([x, 2.0, 5])[0]), Vector((0, 1, 0)))[0] for x in (-1, -0.5, -0.1, 0, 0.02, 0.1, 0.5, 1)],
        )
    drop(so, hidden)
    O.append(so)
    O.append(obj(tro, m["trousers"]))
    sho = obj(shoes, m["leather"])
    O.append(sho)
    O.append(tie(f, shirt, m["tie"]))
    # skin: only what shows
    sk = body_part(f, skin_faces())
    W = sk.weights()
    cen = sk.fc()
    wf = np.array([W[x].mean(0) for x in sk.f])
    I = BONES.index
    arms = sum(wf[:, I(b + s)] for b in ("farm", "ftw", "hand") for s in "LR")
    up = np.zeros(len(cen), bool)
    for s in "LR":
        a = f.j("upperarm01.%s____head" % s)
        e = f.j("lowerarm01.%s____head" % s)
        d = (e - a) / np.linalg.norm(e - a)
        up |= (wf[:, I("uarm" + s)] > 0.5) & (((cen - a) @ d) > np.linalg.norm(e - a) * 0.5)
    keep = (arms > 0.5) | up | (cen[:, 1] > TOP - 1.5) & (np.abs(cen[:, 0]) < 0.95) & ((cen[:, 2] > 0.2) | (cen[:, 1] > TOP - 0.5))
    sk.keep(keep)
    so2 = obj(sk, m["skin"])
    O.append(so2)
    for n, mm in (("hair_short04", "hair"), ("eyes_low-poly", "eye")):
        q, _ = f.fit(n)
        O.append(obj(q, m[mm]))
    for y in (2.45, 2.1, 1.75, 1.4):
        ev = cv.ray_cast(Vector(b3([0.02, y, 5])[0]), Vector((0, 1, 0)))[0]
        O.append(ball([0.02, y, y3(np.array(ev))[0][2] + 0.2], 0.07, m["button"], shirt, 8, (1, 1, 0.5)))
    q, _ = f.fit("eyebrows_eyebrow003")
    BROW.append((q, "eyebrows_eyebrow003.png"))
    return f, O, m
