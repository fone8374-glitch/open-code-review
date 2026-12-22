# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 alibaba/open-code-review Contributors
import sys

sys.path.insert(0, ".")
from kit import *
from shinobi_shape import shape
from figure import reset, studio, shot
from sensei import ball


def mats():
    m = {}
    s = Mat("skin", 0.5)
    m["skin"] = s.color(s.tex("skin_young_asian_male.jpg").outputs[0]).nmap(bump=s.noise(900, 3), bk=0.12, dist=0.0006).m

    def cloth(name, dark, lite, wear, scale=1300, img=None):
        s = Mat(name, 0.88)
        c = s.ramp(s.noise(60, 8, 0.7), [(0.35, dark), (0.7, lite)])
        d = s.ramp(s.noise(9, 8, 0.75), [(0.5, (0, 0, 0)), (0.8, wear)])
        c = s.mix(c, d, 0.8, "ADD")
        s.nmap(img, 1.3, cloth_bump(s, scale), 0.2, 0.0006) if img else s.nmap(None, 1, cloth_bump(s, scale), 0.2, 0.0006)
        return s, c

    s, c = cloth("gi", (0.010, 0.012, 0.020), (0.026, 0.030, 0.046), (0.05, 0.046, 0.042), 1300, "outfit_mindfront_kimono_normal.jpg")
    t = s.tex("outfit_mindfront_kimono.jpg").outputs[0]
    sp = s.n("SeparateColor")
    s.l(t, sp.inputs[0])
    k = s.ramp(sp.outputs[2], [(0.24, (0, 0, 0)), (0.34, (1, 1, 1))])
    s.color(s.mix(c, s.mix((0.21, 0.012, 0.014), (0.10, 0.008, 0.010), s.noise(40, 6)), k))
    m["gi"] = s.m
    s, c = cloth(
        "trousers", (0.008, 0.009, 0.014), (0.022, 0.025, 0.036), (0.055, 0.05, 0.045), 1300, "outfit_male_casualsuit01_normal.jpg"
    )
    m["trousers"] = s.color(c).m
    s, c = cloth("sash", (0.16, 0.008, 0.010), (0.30, 0.020, 0.020), (0.05, 0.02, 0.015), 900)
    m["sash"] = s.color(c).m
    s, c = cloth("hood", (0.009, 0.010, 0.017), (0.022, 0.025, 0.038), (0.035, 0.03, 0.028), 1500)
    m["hood"] = s.color(c).nmap(None, 1, s.noise(22, 5), 0.45, 0.010).m
    s = Mat("wrap", 0.9)
    w = s.n("TexWave")
    w.bands_direction = "Z"
    w.wave_profile = "SAW"
    w.inputs["Scale"].default_value = 9
    w.inputs["Distortion"].default_value = 1.6
    w.inputs["Detail Scale"].default_value = 1.2
    s.l(s.pos(), w.inputs[0])
    s.color(
        s.mix(
            s.ramp(w.outputs[1], [(0, (0.05, 0.045, 0.04)), (0.15, (0.20, 0.185, 0.16)), (1, (0.27, 0.25, 0.22))]),
            s.ramp(s.noise(12, 8, 0.75), [(0.42, (1, 1, 1)), (0.7, (0.45, 0.38, 0.32))]),
            0.8,
            "MULTIPLY",
        )
    ).nmap(None, 1, w.outputs[1], 0.9, 0.006)
    m["wrap"] = s.m
    s = Mat("leather", 0.45)
    s.color(s.ramp(s.noise(30, 7), [(0.35, (0.022, 0.014, 0.010)), (0.75, (0.075, 0.045, 0.028))])).nmap(
        bump=s.noise(160, 4), bk=0.3, dist=0.001
    )
    m["leather"] = s.m
    s = Mat("tabi", 0.85)
    s.color(s.ramp(s.noise(50, 5), [(0.3, (0.008, 0.008, 0.011)), (0.7, (0.022, 0.022, 0.028))]))
    m["tabi"] = s.m
    s = Mat("steel", 0.32)
    s.b.inputs["Metallic"].default_value = 0.0
    n = s.noise(26, 9, 0.75)
    s.color(s.ramp(n, [(0.3, (0.10, 0.11, 0.125)), (0.55, (0.24, 0.26, 0.28)), (0.75, (0.36, 0.38, 0.40))])).rough(
        s.ramp(n, [(0.3, (0.6, 0.6, 0.6)), (0.7, (0.25, 0.25, 0.25))])
    )
    m["steel"] = s.m
    s = Mat("lacquer", 0.25)
    s.color(s.ramp(s.noise(34, 8, 0.8), [(0.4, (0.012, 0.012, 0.016)), (0.72, (0.03, 0.03, 0.036)), (0.8, (0.15, 0.13, 0.11))]))
    m["lacquer"] = s.m
    s = Mat("mail", 0.45)
    v = s.n("TexVoronoi")
    v.inputs["Scale"].default_value = 170
    s.l(s.pos(), v.inputs[0])
    s.color(s.ramp(v.outputs[0], [(0.2, (0.16, 0.165, 0.18)), (0.45, (0.02, 0.02, 0.024))])).nmap(bump=v.outputs[0], bk=0.8, dist=0.003)
    m["mail"] = s.m
    s = Mat("eye", 0.12)
    m["eye"] = s.color(s.tex("eyes_darkbrown.png").outputs[0]).m
    s = Mat("brow", 0.7)
    t = s.tex("eyebrows_eyebrow002.png")
    m["brow"] = s.color((0.012, 0.010, 0.010)).alpha(t.outputs[1]).m
    return m


def shell(fig, name, mat, mask, off, sm=0, thick=0):
    p = body_part(fig, mask, name)
    o = obj(p, mat)
    if sm:
        smooth(o, sm)
    inflate(o, off)
    if thick:
        mod(o, "SOLIDIFY", thickness=thick * 0.1, offset=-1, use_rim_only=True)
    return o


def plate(name, mat, bone, c, u, v, n, w, h, bend=0.35, seg=(6, 3), th=0.05, taper=0.85):
    """A curved armour plate: centre c, width axis u, height axis v, outward n (body space, dm)."""
    c, u, v, n = [np.array(x, float) for x in (c, u, v, n)]
    V = []
    F = []
    a, b = seg
    for j in range(b + 1):
        for i in range(a + 1):
            s = i / a * 2 - 1
            t = j / b * 2 - 1
            k = w * (1 - (1 - taper) * (t * 0.5 + 0.5))
            V.append(c + u * s * k + v * t * h - n * bend * (s * s) * w - n * 0.10 * t * t)
    for j in range(b):
        for i in range(a):
            q = j * (a + 1) + i
            F.append([q, q + 1, q + a + 2, q + a + 1])
    V = np.array(V)
    if np.cross(V[1] - V[0], V[a + 1] - V[0]) @ n < 0:
        F = [f[::-1] for f in F]
    W = np.zeros((len(V), len(BONES)))
    for k, x in bone.items():
        W[:, BONES.index(k)] = x
    o = obj(Part(name, V, F, [np.zeros((4, 2))] * len(F)), mat, W)
    mod(o, "SOLIDIFY", thickness=th * 0.1, offset=1)
    return o


BROW = []


def build():
    m = mats()
    f = Fig(shape())
    f.fist("L")
    f.fist("R")
    O = []
    I = BONES.index
    J = lambda n: f.j(n + "____head")
    k, p = f.fit("outfit_mindfront_kimono")
    u = k.uc()
    c = components(p)
    fc = np.array([c[x[0]] for x in k.f])
    ids, ct = np.unique(fc, return_counts=True)
    main = ids[ct.argmax()]
    gi = obj(k.copy("gi").keep(fc == main), m["gi"])
    sash = obj(k.copy("sash").keep(fc != main), m["sash"])
    inflate(sash, 0.09)
    O += [gi, sash]
    cut(gi, [0, -1.15, 0], [0, -1, 0], True)
    for s in "LR":
        e = J("lowerarm01." + s)
        w = J("wrist." + s)
        d = (w - e) / np.linalg.norm(w - e)
        sg = 1 if s == "L" else -1
        cut(gi, e + (w - e) * 0.30, d, True, lambda q, sg=sg: q[0] * sg > 1.8)
    # take the wide kimono in: sleeves towards the arm, jacket towards the body
    W = vw(gi)
    arm = {s: sum(W[:, I(n + s)] for n in ("uarm", "farm", "ftw")) for s in "LR"}
    co = arr(gi)
    body = BVHTree.FromPolygons([Vector(v) for v in b3(f.v)], F0[skin_faces()].tolist())
    for i, c0 in enumerate(co):
        loc, no, _, dist = body.find_nearest(Vector(b3(c0)[0]))
        loc = y3(np.array(loc))[0]
        d = c0 - loc
        L = np.linalg.norm(d)
        arm_ = max(arm["L"][i], arm["R"][i])
        tgt = 0.16 + max(0, L - 0.16) * (0.10 if arm_ > 0.35 or (abs(c0[0]) > 1.3 and c0[1] > 0.5) else 0.42)
        if c0[1] < 0.3 and arm_ < 0.35:
            continue
        co[i] = loc + d / max(L, 1e-6) * min(L, tgt)
    put(gi, co)
    smooth(gi, 2, 0.4)
    mod(gi, "SOLIDIFY", thickness=0.008, offset=-1, use_rim_only=True)
    q, _ = f.fit("outfit_male_casualsuit01")
    y = 1 - q.uc()[:, 1]
    x = q.uc()[:, 0]
    tr = obj(q.copy("trousers").keep((x > 0.355) & (x < 0.715)), m["trousers"])
    O.append(tr)
    kn = J("lowerleg01.L")[1]
    cut(tr, [0, kn - 0.75, 0], [0, -1, 0], True)
    cut(tr, [0, -0.6, 0], [0, 1, 0], True)
    inflate(tr, lambda P: np.interp(P[:, 1], [kn - 0.8, kn - 0.2, kn + 1, 0], [0.02, 0.16, 0.14, 0]))
    wf = np.array([WB[x].mean(0) for x in F0])
    cen = np.array([f.v[x].mean(0) for x in F0])
    sk = skin_faces()
    g = lambda *b: sum(wf[:, I(n)] for n in b)
    leg = sk & (g("shinL", "shinR", "footL", "footR") > 0.5) & (cen[:, 1] < kn - 0.55) & (cen[:, 1] > J("foot.L")[1] + 0.18)
    O.append(shell(f, "wrap", m["wrap"], leg, 0.09, 2))
    foot = sk & (g("footL", "footR", "toesL", "toesR", "shinL", "shinR") > 0.5) & (cen[:, 1] <= J("foot.L")[1] + 0.30)
    q, _ = f.fit("shoes_shoes02")
    O.append(obj(q, m["tabi"]))
    for s in "LR":
        e = J("lowerarm01." + s)
        w = J("wrist." + s)
        d = (w - e) / np.linalg.norm(w - e)
        t = (cen - e) @ d / np.linalg.norm(w - e)
        fa = g("farm" + s, "ftw" + s, "hand" + s) > 0.5
        O.append(shell(f, "sleeve" + s, m["wrap"], sk & fa & (t > 0.16) & (t < 1.02), 0.03, 1))
        O.append(shell(f, "bracer" + s, m["leather"], sk & fa & (t > 0.36) & (t < 0.92), 0.12, 2, 0.05))
        up = np.array([0, 1.0, 0])
        out = up - d * (up @ d)
        out /= np.linalg.norm(out)
        bk = np.cross(d, out)
        O.append(
            plate(
                "kote" + s,
                m["steel"],
                {"farm" + s: 0.45, "ftw" + s: 0.55},
                e + (w - e) * 0.63 + out * 0.60,
                bk,
                d,
                out,
                0.33,
                0.62,
                0.55,
                (6, 4),
                0.05,
                0.8,
            )
        )
        O.append(shell(f, "hand" + s, m["skin"], sk & (g("hand" + s) > 0.45), 0))
        a = J("upperarm01." + s)
        e2 = J("lowerarm01." + s)
        ad = (e2 - a) / np.linalg.norm(e2 - a)
        out = up - ad * (up @ ad) + np.array([0.25 if s == "L" else -0.25, 0, 0])
        out /= np.linalg.norm(out)
        bk = np.cross(ad, out)
        for i, tt in enumerate((0.02, 0.20, 0.38)):
            O.append(
                plate(
                    "sode%s%d" % (s, i),
                    m["lacquer"],
                    {"uarm" + s: 0.55 + 0.2 * i, "clav" + s: 0.45 - 0.2 * i},
                    a + (e2 - a) * tt + out * (0.86 - 0.09 * i),
                    bk,
                    ad,
                    out,
                    0.70 - 0.07 * i,
                    0.30,
                    0.50,
                    (6, 2),
                    0.06,
                )
            )
    chest = (
        sk
        & (g("chest", "neck") > 0.5)
        & (cen[:, 2] > 0.25)
        & (np.abs(cen[:, 0]) < 0.85)
        & (cen[:, 1] > J("spine02")[1] - 1.1)
        & (np.abs(cen[:, 0]) < 0.21 * (cen[:, 1] - J("spine02")[1] + 0.9) + 0.10)
    )
    O.append(shell(f, "mail", m["mail"], chest, 0.01, 1))
    # hood and mask from the head itself, leaving the eyes open
    ey = f.j("eye.L____head")
    inner = BVHTree.FromPolygons([Vector(v) for v in b3(f.v)], F0[sk & (g("head", "neck", "chest") > 0.5)].tolist())
    nk = J("neck01")[1]
    C = np.array([0, ey[1] + 0.15, 0.42])
    nt = 44
    dirs = []
    rows = [(C, ph) for ph in np.linspace(0.06, 1.75, 18)] + [
        (np.array([0, y, 0.30 - 0.10 * (C[1] - y) / 2]), 1.5708) for y in np.linspace(ey[1] - 0.45, nk - 0.15, 9)
    ]
    R = np.zeros((len(rows), nt))
    D = np.zeros((len(rows), nt, 3))
    CC = np.array([r[0] for r in rows])
    for i, (c0, ph) in enumerate(rows):
        for k in range(nt):
            th = k / nt * 2 * math.pi
            d = np.array([math.sin(ph) * math.sin(th), math.cos(ph), math.sin(ph) * math.cos(th)])
            D[i, k] = d
            hit = inner.ray_cast(Vector(b3(c0 + d * 4)[0]), Vector(b3(-d)[0]))[0]
            R[i, k] = np.linalg.norm(y3(np.array(hit))[0] - c0) if hit else (R[i - 1, k] if i else 1)
    ear = np.abs(np.sin(np.arange(nt) / nt * 2 * math.pi)) > 0.93
    raw = R.copy()
    for i in range(len(rows)):
        for k in np.nonzero(ear)[0]:
            R[i, k] = min(R[i, k], np.median(R[i]) * 1.02)
    S = R.copy()
    for _ in range(5):
        S = 0.5 * S + 0.125 * (np.roll(S, 1, 1) + np.roll(S, -1, 1) + np.vstack([S[:1], S[:-1]]) + np.vstack([S[1:], S[-1:]]))
    S = np.maximum(S, np.where(ear, 0, raw)) + 0.13
    S[-5:] += np.linspace(0, 0.16, 5)[:, None]
    for _ in range(2):
        S = 0.6 * S + 0.1 * (np.roll(S, 1, 1) + np.roll(S, -1, 1) + np.vstack([S[:1], S[:-1]]) + np.vstack([S[1:], S[-1:]]))
    V = (CC[:, None] + D * S[..., None]).reshape(-1, 3)
    F = [
        [i * nt + k, i * nt + (k + 1) % nt, (i + 1) * nt + (k + 1) % nt, (i + 1) * nt + k][::-1]
        for i in range(len(rows) - 1)
        for k in range(nt)
    ] + [list(range(nt))]
    W = np.zeros((len(V), len(BONES)))
    t = np.clip((V[:, 1] - nk) / (ey[1] - 0.75 - nk), 0, 1)
    W[:, I("head")] = t
    W[:, I("neck")] = 1 - t
    ho = obj(Part("hood", V, F, [np.zeros((len(x), 2)) for x in F]), m["hood"], W)
    fr = lambda q: q[2] > 0.3 and abs(q[0]) < 1.2 and ey[1] - 1 < q[1] < ey[1] + 1
    for sg in (1, -1):
        cut(ho, [0, ey[1] + 0.20, 0], [sg * 0.10, 1, 0], None, fr)
        cut(ho, [0, ey[1] - 0.12, 0], [sg * 0.22, 1, 0], None, fr)
        cut(ho, [sg * 0.74, 0, 0], [1, 0, 0], None, fr)
    drop(ho, lambda q: q[2] > 0.6 and abs(q[0]) < 0.74 and ey[1] - 0.12 - 0.22 * abs(q[0]) < q[1] < ey[1] + 0.20 - 0.10 * abs(q[0]))
    mod(ho, "SOLIDIFY", thickness=0.010, offset=-1, use_rim_only=True)
    O.append(ho)
    face = sk & (g("head") > 0.5) & (cen[:, 2] > 0.35) & (np.abs(cen[:, 1] - ey[1]) < 0.62)
    O.append(shell(f, "face", m["skin"], face, 0))
    hb = bvh(ho)
    hz = lambda x, y: y3(np.array(hb.ray_cast(Vector(b3([x, y, 5])[0]), Vector((0, 1, 0)))[0]))[0][2]
    V = np.array([[x, y, hz(x, y) + 0.06] for y in (ey[1] + 0.30, ey[1] + 0.48, ey[1] + 0.66) for x in np.linspace(-0.62, 0.62, 9)])
    F = [[j * 9 + i, j * 9 + i + 1, j * 9 + i + 10, j * 9 + i + 9] for j in range(2) for i in range(8)]
    W = np.zeros((27, len(BONES)))
    W[:, I("head")] = 1
    bp = obj(Part("brow", V, F, [np.zeros((4, 2))] * 16), m["steel"], W)
    mod(bp, "SOLIDIFY", thickness=0.005, offset=1)
    O.append(bp)
    q, _ = f.fit("eyes_low-poly")
    O.append(obj(q, m["eye"]))
    q, _ = f.fit("eyebrows_eyebrow002")
    BROW.append((q, "eyebrows_eyebrow002.png"))
    # leather strap for the scabbard, laid over the jacket
    gb = bvh(gi)
    V = []
    F = []
    n = 26
    for i in range(n):
        a = i / n * 2 * math.pi
        base = J("spine02")
        y = base[1] + 0.2 + 1.25 * math.cos(a) * (1)
        x = 1.02 * math.cos(a)
        z = math.sin(a)
        o0 = Vector(b3([x, y, z * 4])[0])
        hit = gb.ray_cast(o0, Vector((0, 1 if z > 0 else -1, 0)))[0]
        pz = y3(np.array(hit))[0][2] if hit else z * 0.5
        for dd in (-1, 1):
            V.append([x + dd * 0.10, y - dd * 0.09, pz + (0.06 if z > 0 else -0.06)])
    for i in range(n):
        a, b2 = i * 2, ((i + 1) % n) * 2
        F.append([a, b2, b2 + 1, a + 1])
    return f, O, m
