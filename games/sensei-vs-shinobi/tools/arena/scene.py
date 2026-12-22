# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 alibaba/open-code-review Contributors
"""Renders the autumn courtyard below Mount Fuji into flat layers the game can draw almost for free."""

import bpy, bmesh, sys, os, math, time
import numpy as np
from mathutils import Vector, Matrix, noise as mn

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", "arena")
os.makedirs(OUT, exist_ok=True)
T0 = time.time()


def log(*a):
    print("[%.0fs]" % (time.time() - T0), *a, flush=True)


# world units are the game's; game (x, y up, z to camera) is blender (x, -z, y)
rng = np.random.default_rng(11)
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.engine = "CYCLES"
sc.cycles.device = "CPU"
sc.render.threads_mode = "AUTO"
sc.view_settings.view_transform = "AgX"
sc.view_settings.look = os.environ.get("LOOK", "AgX - Punchy")
sc.view_settings.exposure = float(os.environ.get("EXPO", "0"))
SUN = Vector((-0.62, -0.55, 0.62)).normalized()  # from the left, in front of the fighters
COL = {}


def coll(n):
    if n not in COL:
        c = bpy.data.collections.new(n)
        sc.collection.children.link(c)
        COL[n] = c
    return COL[n]


# ---------- materials ----------
class M:
    def __init__(s, name, rough=0.8, spec=0.35):
        s.m = bpy.data.materials.new(name)
        s.m.use_nodes = True
        s.t = s.m.node_tree
        s.b = s.t.nodes["Principled BSDF"]
        s.b.inputs["Roughness"].default_value = rough
        s.b.inputs["Specular IOR Level"].default_value = spec

    def n(s, k, **kw):
        x = s.t.nodes.new("ShaderNode" + k)
        for a, v in kw.items():
            if a in x.inputs:
                x.inputs[a].default_value = v
            else:
                setattr(x, a, v)
        return x

    def l(s, a, b):
        s.t.links.new(a, b)
        return s

    def pos(s):
        return s.n("NewGeometry").outputs["Position"]

    def noise(s, scale, detail=6, rough=0.55, vec=None, stretch=None):
        x = s.n("TexNoise", Scale=scale, Detail=detail, Roughness=rough)
        v = vec or s.pos()
        if stretch:
            mp = s.n("Mapping")
            mp.inputs["Scale"].default_value = stretch
            s.l(v, mp.inputs[0])
            v = mp.outputs[0]
        s.l(v, x.inputs["Vector"])
        return x.outputs["Fac"]

    def ramp(s, fac, stops):
        r = s.n("ValToRGB")
        e = r.color_ramp.elements
        while len(e) < len(stops):
            e.new(0.5)
        for x, (p, c) in zip(e, stops):
            x.position = p
            x.color = (*c, 1) if len(c) == 3 else c
        s.l(fac, r.inputs[0])
        return r.outputs[0]

    def mix(s, a, b, f=0.5, mode="MIX"):
        x = s.n("Mix", data_type="RGBA", blend_type=mode)
        for i, v in ((6, a), (7, b)):
            if hasattr(v, "links") or isinstance(v, bpy.types.NodeSocket):
                s.l(v, x.inputs[i])
            else:
                x.inputs[i].default_value = (*v, 1)
        if isinstance(f, bpy.types.NodeSocket):
            s.l(f, x.inputs[0])
        else:
            x.inputs[0].default_value = f
        return x.outputs[2]

    def math(s, op, a, b=None):
        x = s.n("Math", operation=op)
        for i, v in ((0, a), (1, b)):
            if v is None:
                continue
            if isinstance(v, bpy.types.NodeSocket):
                s.l(v, x.inputs[i])
            else:
                x.inputs[i].default_value = v
        return x.outputs[0]

    def color(s, c):
        if isinstance(c, bpy.types.NodeSocket):
            s.l(c, s.b.inputs["Base Color"])
        else:
            s.b.inputs["Base Color"].default_value = (*c, 1)
        return s

    def bump(s, h, k=0.4, dist=0.05):
        x = s.n("Bump")
        x.inputs["Strength"].default_value = k
        x.inputs["Distance"].default_value = dist
        s.l(h, x.inputs["Height"])
        s.l(x.outputs[0], s.b.inputs["Normal"])
        return s

    def haze(s, near, far, k=0.8, col=(0.62, 0.70, 0.82)):
        """Aerial perspective without rendering a volume."""
        cam = s.n("CameraData")
        f = s.n("MapRange", clamp=True)
        s.l(cam.outputs["View Distance"], f.inputs[0])
        f.inputs[1].default_value = near
        f.inputs[2].default_value = far
        f.inputs[3].default_value = 0
        f.inputs[4].default_value = k
        em = s.n("Emission")
        em.inputs[0].default_value = (*col, 1)
        em.inputs[1].default_value = float(os.environ.get("HAZE", ".75"))
        mx = s.n("MixShader")
        s.l(f.outputs[0], mx.inputs[0])
        s.l(s.b.outputs[0], mx.inputs[1])
        s.l(em.outputs[0], mx.inputs[2])
        s.l(mx.outputs[0], next(n for n in s.t.nodes if n.type == "OUTPUT_MATERIAL").inputs[0])
        return s


def mesh(name, V, F, mat, col, smooth=False):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(map(float, v)) for v in V], [], [tuple(int(i) for i in f) for f in F])
    me.update()
    o = bpy.data.objects.new(name, me)
    me.materials.append(mat)
    coll(col).objects.link(o)
    if smooth:
        me.shade_smooth()
    return o


class Build:
    """Collects boxes, tubes and lofts into one mesh per material."""

    def __init__(s):
        s.V = []
        s.F = []

    def add(s, V, F):
        o = len(s.V)
        s.V += [tuple(v) for v in V]
        s.F += [tuple(i + o for i in f) for f in F]
        return s

    def box(s, c, d, rz=0, taper=1, rx=0):
        V = []
        cz, sz = math.cos(rz), math.sin(rz)
        cx, sx = math.cos(rx), math.sin(rx)
        for z in (-1, 1):
            k = taper if z > 0 else 1
            for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                p = [x * d[0] / 2 * k, y * d[1] / 2 * k, z * d[2] / 2]
                p = [p[0], p[1] * cx - p[2] * sx, p[1] * sx + p[2] * cx]
                V.append((c[0] + p[0] * cz - p[1] * sz, c[1] + p[0] * sz + p[1] * cz, c[2] + p[2]))
        return s.add(V, [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)])

    def tube(s, pts, rad, n=10, cap=True):
        pts = [Vector(p) for p in pts]
        V = []
        F = []
        for i, p in enumerate(pts):
            d = (pts[min(len(pts) - 1, i + 1)] - pts[max(0, i - 1)]).normalized()
            a = d.cross(Vector((0, 0, 1)) if abs(d.z) < 0.9 else Vector((1, 0, 0))).normalized()
            b = d.cross(a)
            r = rad[i] if hasattr(rad, "__len__") else rad
            for k in range(n):
                t = k * 2 * math.pi / n
                V.append(p + a * math.cos(t) * r + b * math.sin(t) * r)
        for i in range(len(pts) - 1):
            for k in range(n):
                F.append((i * n + k, i * n + (k + 1) % n, (i + 1) * n + (k + 1) % n, (i + 1) * n + k))
        if cap:
            F += [tuple(range(n))[::-1], tuple(range((len(pts) - 1) * n, len(pts) * n))]
        return s.add(V, F)

    def lathe(s, c, prof, n=8, rot=0):
        V = [
            (c[0] + math.cos(rot + k * 2 * math.pi / n) * r, c[1] + math.sin(rot + k * 2 * math.pi / n) * r, c[2] + z)
            for r, z in prof
            for k in range(n)
        ]
        F = [(i * n + k, i * n + (k + 1) % n, (i + 1) * n + (k + 1) % n, (i + 1) * n + k) for i in range(len(prof) - 1) for k in range(n)]
        return s.add(V, F + [tuple(range((len(prof) - 1) * n, len(prof) * n))])

    def roof(s, c, ro, ri, h, up, th=0.12, n=9):
        """Four concave slopes with corners that sweep upward."""
        g = lambda u, v: (lambda e, r: (u * r, r, (1 - e) ** 1.7 * -h + abs(u) ** 3 * up * e**2 * 1.0))(v, ri + (ro - ri) * v)
        for q in range(4):
            a = q * math.pi / 2
            ca, sa = math.cos(a), math.sin(a)
            V = []
            F = []
            for lay in (0, -th):
                for i in range(n + 1):
                    for j in range(n + 1):
                        u = i / n * 2 - 1
                        v = j / n
                        r = ri + (ro - ri) * v
                        z = h * (1 - v) ** 1.6 + up * abs(u) ** 3 * v**2 + lay
                        x, y = u * r, -r
                        V.append((c[0] + x * ca - y * sa, c[1] + x * sa + y * ca, c[2] + z))
            m = (n + 1) ** 2
            for i in range(n):
                for j in range(n):
                    k = i * (n + 1) + j
                    F.append((k, k + 1, k + n + 2, k + n + 1))
                    F.append((m + k, m + k + n + 1, m + k + n + 2, m + k + 1))
            for i in range(n):
                k = i * (n + 1) + n
                F.append((k, m + k, m + k + n + 1, k + n + 1))
            s.add(V, F)
        return s

    def out(s, name, mat, col, smooth=False):
        return mesh(name, s.V, s.F, mat, col, smooth)


# ---------- sky ----------
def world():
    w = bpy.data.worlds.new("w")
    sc.world = w
    w.use_nodes = True
    t = w.node_tree
    bg = t.nodes["Background"]
    N = t.nodes.new
    co = N("ShaderNodeTexCoord")
    sep = N("ShaderNodeSeparateXYZ")
    t.links.new(co.outputs["Generated"], sep.inputs[0])
    r = N("ShaderNodeValToRGB")
    e = r.color_ramp.elements
    st = [
        (0, (0.70, 0.66, 0.60)),
        (0.03, (0.86, 0.76, 0.66)),
        (0.12, (0.60, 0.68, 0.80)),
        (0.35, (0.20, 0.36, 0.66)),
        (1, (0.06, 0.14, 0.36)),
    ]
    while len(e) < len(st):
        e.new(0.5)
    for x, (p, c) in zip(e, st):
        x.position = p
        x.color = (*c, 1)
    t.links.new(sep.outputs[2], r.inputs[0])
    # wispy cirrus: noise stretched along the wind on a flat cloud plane
    dv = N("ShaderNodeVectorMath")
    dv.operation = "DIVIDE"
    cz = N("ShaderNodeMath")
    cz.operation = "ADD"
    cz.inputs[1].default_value = 0.10
    t.links.new(sep.outputs[2], cz.inputs[0])
    cmb = N("ShaderNodeCombineXYZ")
    for i in range(3):
        t.links.new(cz.outputs[0], cmb.inputs[i])
    t.links.new(co.outputs["Generated"], dv.inputs[0])
    t.links.new(cmb.outputs[0], dv.inputs[1])

    def cloud(scale, st, lo, hi, seed, det=8):
        mp = N("ShaderNodeMapping")
        mp.inputs["Scale"].default_value = st
        mp.inputs["Location"].default_value = (seed, seed * 0.7, 0)
        mp.inputs["Rotation"].default_value = (0, 0, 0.25)
        t.links.new(dv.outputs[0], mp.inputs[0])
        n = N("ShaderNodeTexNoise")
        n.inputs["Scale"].default_value = scale
        n.inputs["Detail"].default_value = det
        n.inputs["Roughness"].default_value = 0.62
        n.inputs["Distortion"].default_value = 0.5
        t.links.new(mp.outputs[0], n.inputs["Vector"])
        m = N("ShaderNodeMapRange")
        m.interpolation_type = "SMOOTHSTEP"
        m.inputs[1].default_value = lo
        m.inputs[2].default_value = hi
        t.links.new(n.outputs[0], m.inputs[0])
        return m.outputs[0]

    a = cloud(1.0, (0.35, 1.3, 1), 0.50, 0.78, 3.1)
    b = cloud(0.55, (0.6, 1.1, 1), 0.52, 0.74, 8.4)
    mxf = N("ShaderNodeMath")
    mxf.operation = "MAXIMUM"
    mxf.use_clamp = True
    t.links.new(a, mxf.inputs[0])
    t.links.new(b, mxf.inputs[1])
    fade = N("ShaderNodeMapRange")
    fade.inputs[1].default_value = 0.02
    fade.inputs[2].default_value = 0.16
    t.links.new(sep.outputs[2], fade.inputs[0])
    mu = N("ShaderNodeMath")
    mu.operation = "MULTIPLY"
    t.links.new(mxf.outputs[0], mu.inputs[0])
    t.links.new(fade.outputs[0], mu.inputs[1])
    mx = N("ShaderNodeMix")
    mx.data_type = "RGBA"
    t.links.new(mu.outputs[0], mx.inputs[0])
    t.links.new(r.outputs[0], mx.inputs[6])
    mx.inputs[7].default_value = (1.0, 0.93, 0.86, 1)
    t.links.new(mx.outputs[2], bg.inputs[0])
    bg.inputs[1].default_value = 0.95
    l = bpy.data.lights.new("sun", "SUN")
    l.energy = 5.4
    l.color = (1, 0.80, 0.56)
    l.angle = 0.012
    o = bpy.data.objects.new("sun", l)
    sc.collection.objects.link(o)
    o.rotation_euler = SUN.to_track_quat("Z", "Y").to_euler()


# ---------- far land ----------
def grid(nx, ny, f, name, mat, col):
    V = [f(i / nx, j / ny) for j in range(ny + 1) for i in range(nx + 1)]
    F = [(j * (nx + 1) + i, j * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i) for j in range(ny) for i in range(nx)]
    return mesh(name, V, F, mat, col, True)


def fuji():
    m = M("fuji", 0.9, 0.1)
    g = m.n("NewGeometry")
    sp = m.n("SeparateXYZ")
    m.l(g.outputs["Position"], sp.inputs[0])
    z = sp.outputs[2]
    warp = m.noise(0.10, 8, 0.65)
    streak = m.noise(0.35, 6, 0.6, stretch=(1, 1, 0.12))
    line = m.math("ADD", m.math("MULTIPLY", warp, 34), m.math("MULTIPLY", streak, 30))
    f = m.math("DIVIDE", m.math("SUBTRACT", m.math("ADD", z, line), 84), 6)
    rock = m.ramp(m.noise(0.22, 8, 0.7), [(0.3, (0.085, 0.075, 0.085)), (0.7, (0.20, 0.15, 0.14))])
    low = m.ramp(m.noise(0.4, 6), [(0.35, (0.035, 0.055, 0.03)), (0.7, (0.13, 0.09, 0.04))])
    zz = m.math("DIVIDE", m.math("SUBTRACT", m.math("ADD", z, m.math("MULTIPLY", warp, 16)), 20), 10)
    base = m.mix(low, rock, m.math("MINIMUM", m.math("MAXIMUM", zz, 0), 1))
    m.color(m.mix(base, (0.93, 0.95, 1.0), m.math("MINIMUM", m.math("MAXIMUM", f, 0), 1))).haze(120, 560, 0.46, (0.50, 0.63, 0.88))
    cx, cy, H, R = 30.0, 440.0, 98.0, 270.0

    def f_(u, v):
        x = (u - 0.5) * 2 * R * 1.15
        y = (v - 0.5) * 2 * R * 0.8
        r = math.hypot(x, y)
        a = math.atan2(y, x)
        gul = abs(mn.noise(Vector((math.cos(a) * 9, math.sin(a) * 9, r * 0.006)))) + 0.5 * abs(
            mn.noise(Vector((math.cos(a) * 23, math.sin(a) * 23, r * 0.02 + 5)))
        )
        t = max(0, 1 - r / R)
        h = H * (math.exp(-r / 78) * 1.12 - math.exp(-R / 78) * 1.12)
        h = min(h, H * 0.885 + 1.4 * mn.noise(Vector((x * 0.16, y * 0.16, 0))))
        k = min(1, r / 26) * t
        h -= gul * 9 * k * max(0, h / H) ** 0.4 * 1.1
        h += 2.2 * mn.fractal(Vector((x * 0.05, y * 0.05, 3)), 1, 2, 5) * k
        return (cx + x, cy + y, h - 3)

    grid(420, 260, f_, "fuji", m.m, "far")


def hills():
    for k, (y0, H, seed, hz, a, b, x0) in enumerate(
        ((255, 19, 3, 0.50, 0.55, 0.35, 0), (190, 10.5, 9, 0.34, 0.75, 0.5, 20), (150, 6.5, 21, 0.22, 1, 0.6, -40))
    ):
        m = M("hill%d" % k, 0.95, 0.05)
        n = m.noise(0.55 + k * 0.15, 8, 0.75)
        base = m.ramp(
            n,
            [
                (0.30, (0.030, 0.050, 0.022)),
                (0.45, (0.085, 0.095, 0.030)),
                (0.54, (0.34, 0.15, 0.030)),
                (0.63, (0.42, 0.075, 0.020)),
                (0.75, (0.52, 0.26, 0.05)),
            ],
        )
        sh = m.ramp(m.noise(1.6, 5, 0.8), [(0.35, (0.35, 0.35, 0.4)), (0.62, (1, 1, 1))])
        m.color(m.mix(base, sh, 0.85, "MULTIPLY")).bump(m.noise(1.3, 6, 0.8), 1, 0.9).haze(70, 420, hz + 0.16, (0.58, 0.68, 0.86))

        def f_(u, v, y0=y0, H=H, seed=seed, x0=x0):
            x = (u - 0.5) * 760
            r = mn.fractal(Vector((x * 0.010, seed, 0)), 1, 2, 5)
            d = math.sin(math.pi * min(1, v * 1.02))
            gap = 1 - 0.72 * math.exp(-(((x - 26) / (70 + 30 * (seed == 21))) ** 2))
            return (
                x,
                y0 + (v - 0.5) * 90,
                max(-2, (H * (0.62 + 0.75 * r) * gap) * d**0.8 + 1.4 * mn.fractal(Vector((x * 0.06, v * 6, seed)), 1, 2, 4) * d - 1.6),
            )

        grid(420, 26, f_, "hill%d" % k, m.m, "far")


def lake():
    m = M("lake", 0.06, 0.5)
    m.color((0.012, 0.035, 0.050))
    g = m.noise(1.1, 5, 0.6, stretch=(0.35, 1.6, 1))
    m.bump(g, 0.16, 0.10)
    m.b.inputs["IOR"].default_value = 1.33
    m.haze(60, 420, 0.45, (0.62, 0.72, 0.86))
    mesh("lake", [(-600, 13.5, -1.55), (600, 13.5, -1.55), (600, 700, -1.55), (-600, 700, -1.55)], [(0, 1, 2, 3)], m.m, "far")


# ---------- timber, stone, foliage ----------
def mats():
    m = {}
    s = M("stone", 0.9, 0.2)
    a = s.noise(5, 8, 0.7)
    s.color(
        s.mix(
            s.ramp(a, [(0.3, (0.16, 0.155, 0.15)), (0.7, (0.42, 0.405, 0.38))]),
            s.ramp(s.noise(1.7, 6), [(0.5, (1, 1, 1)), (0.72, (0.45, 0.52, 0.30))]),
            0.8,
            "MULTIPLY",
        )
    ).bump(s.noise(16, 8, 0.7), 0.7, 0.03)
    m["stone"] = s.m
    s = M("red", 0.45, 0.4)
    g = s.noise(2.2, 6, 0.6, stretch=(1, 1, 0.25))
    s.color(s.mix((0.52, 0.055, 0.022), (0.24, 0.03, 0.016), s.ramp(g, [(0.45, (0, 0, 0)), (0.75, (0.8, 0.8, 0.8))]))).bump(
        s.noise(30, 4, 0.6, stretch=(4, 4, 0.3)), 0.25, 0.01
    )
    m["red"] = s.m
    s = M("dark", 0.6, 0.3)
    s.color(s.ramp(s.noise(9, 5, 0.6, stretch=(1, 1, 0.2)), [(0.3, (0.030, 0.022, 0.018)), (0.7, (0.085, 0.058, 0.040))])).bump(
        s.noise(26, 4, 0.6, stretch=(3, 3, 0.3)), 0.4, 0.015
    )
    m["dark"] = s.m
    s = M("tile", 0.5, 0.5)
    w = s.n("TexWave", Scale=3.2)
    s.l(s.pos(), w.inputs[0])
    s.color(s.ramp(s.noise(3, 6), [(0.3, (0.050, 0.056, 0.066)), (0.7, (0.125, 0.13, 0.14))])).bump(w.outputs[1], 0.5, 0.05)
    m["tile"] = s.m
    s = M("plaster", 0.9, 0.1)
    s.color(s.ramp(s.noise(1.6, 6), [(0.3, (0.60, 0.54, 0.45)), (0.7, (0.80, 0.75, 0.66))]))
    m["plaster"] = s.m
    s = M("bark", 0.95, 0.1)
    s.color(s.ramp(s.noise(7, 8, 0.7, stretch=(1, 1, 0.3)), [(0.3, (0.030, 0.022, 0.018)), (0.7, (0.13, 0.095, 0.070))])).bump(
        s.noise(14, 8, 0.7, stretch=(1, 1, 0.3)), 1, 0.05
    )
    m["bark"] = s.m
    s = M("lit", 0.5)
    s.color((0.9, 0.75, 0.5))
    s.b.inputs["Emission Color"].default_value = (1, 0.55, 0.2, 1)
    s.b.inputs["Emission Strength"].default_value = 2.2
    m["lit"] = s.m
    s = M("paper", 0.8, 0.1)
    s.color((0.70, 0.055, 0.035))
    s.b.inputs["Emission Color"].default_value = (1, 0.10, 0.04, 1)
    s.b.inputs["Emission Strength"].default_value = 0.55
    m["paper"] = s.m
    s = M("rope", 0.95, 0.05)
    s.color((0.62, 0.50, 0.30))
    m["rope"] = s.m
    s = M("white", 0.9, 0.1)
    s.color((0.85, 0.84, 0.8))
    m["white"] = s.m
    for n, st in (
        ("leafR", [(0, (0.42, 0.020, 0.012)), (0.35, (0.60, 0.050, 0.016)), (0.7, (0.72, 0.16, 0.022)), (1, (0.80, 0.33, 0.040))]),
        ("leafO", [(0, (0.62, 0.13, 0.020)), (0.4, (0.78, 0.28, 0.030)), (0.75, (0.85, 0.45, 0.060)), (1, (0.55, 0.42, 0.07))]),
        ("pine", [(0, (0.012, 0.030, 0.012)), (0.6, (0.030, 0.070, 0.022)), (1, (0.075, 0.11, 0.035))]),
    ):
        s = M(n, 0.55, 0.3)
        oi = s.n("ObjectInfo")
        at = s.n("Attribute")
        at.attribute_name = "tint"
        c = s.ramp(at.outputs[2], st)
        s.color(c)
        tr = s.n("BsdfTranslucent")
        s.l(c, tr.inputs[0])
        mx = s.n("MixShader")
        mx.inputs[0].default_value = 0.45 if n != "pine" else 0.2
        s.l(s.b.outputs[0], mx.inputs[1])
        s.l(tr.outputs[0], mx.inputs[2])
        s.l(mx.outputs[0], next(x for x in s.t.nodes if x.type == "OUTPUT_MATERIAL").inputs[0])
        m[n] = s.m
    return m


def leafshape():
    """A five-lobed momiji leaf, lightly cupped."""
    pts = []
    L = [(-126, 0.55), (-70, 0.85), (0, 1.0), (70, 0.85), (126, 0.55)]
    for i, (a, r) in enumerate(L):
        t = math.radians(a)
        pts.append((math.sin(t) * r, math.cos(t) * r))
        if i < 4:
            b = math.radians((a + L[i + 1][0]) / 2)
            pts.append((math.sin(b) * 0.30, math.cos(b) * 0.30))
    pts.append((0, -0.16))
    V = [(0, 0, 0.0)] + [(x, y, -0.16 * (x * x + y * y)) for x, y in pts]
    n = len(pts)
    return np.array(V), [(0, i + 1, (i + 1) % n + 1) for i in range(n)]


LV, LF = leafshape()


def leaves(name, P, D, size, mat, col, r):
    """One mesh of many leaves: centres P with outward directions D."""
    n = len(P)
    LFa = np.array(LF)
    a = r.random((n, 3)) * 2 * math.pi
    tl = 0.75
    up = D * 0.55 + np.array([0, 0, 0.75]) + r.normal(0, tl, (n, 3))
    up /= np.linalg.norm(up, axis=1)[:, None]
    x = np.cross(up, r.normal(0, 1, (n, 3)))
    x /= np.linalg.norm(x, axis=1)[:, None]
    y = np.cross(up, x)
    s = size * (0.65 + 0.7 * r.random(n))[:, None, None]
    V = P[:, None] + s * (LV[None, :, 0:1] * x[:, None] + LV[None, :, 1:2] * y[:, None] + LV[None, :, 2:3] * up[:, None])
    F = (LFa[None] + (np.arange(n) * len(LV))[:, None, None]).reshape(-1, 3)
    V = V.reshape(-1, 3)
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(V))
    me.vertices.foreach_set("co", V.astype(np.float32).ravel())
    me.loops.add(len(F) * 3)
    me.loops.foreach_set("vertex_index", F.astype(np.int32).ravel())
    me.polygons.add(len(F))
    me.polygons.foreach_set("loop_start", (np.arange(len(F)) * 3).astype(np.int32))
    me.update(calc_edges=True)
    me.materials.append(mat)
    tint = np.clip(0.5 + 0.30 * np.array([mn.noise(Vector(p * 0.9)) for p in P]) * 2 + r.normal(0, 0.17, n), 0, 1)
    at = me.attributes.new("tint", "FLOAT", "POINT")
    at.data.foreach_set("value", np.repeat(tint, len(LV)).astype(np.float32))
    o = bpy.data.objects.new(name, me)
    coll(col).objects.link(o)
    return o


def tree(base, h, seed, mt, leaf, col, dens=1.0, size=0.13, spread=1.0, lean=0.0, pads=False):
    r = np.random.default_rng(seed)
    B = Build()
    tips = []

    def grow(p, d, ln, rad, lv):
        pts = [Vector(p)]
        dd = Vector(d).normalized()
        n = 5
        for i in range(n):
            dd = (dd + Vector(r.normal(0, 0.17 + 0.05 * lv, 3)) + Vector((0, 0, 0.05 if lv < 2 else -0.02))).normalized()
            pts.append(pts[-1] + dd * ln / n)
        B.tube(pts, [rad * (1 - 0.55 * i / n) for i in range(n + 1)], max(4, 10 - lv * 2), False)
        if lv >= 2:
            tips.extend([(q, lv) for q in pts[2:]])
        if lv == 4 or ln < 0.25:
            return
        k = 3 if lv < 2 else int(r.integers(2, 4))
        for i in range(k):
            t = pts[-1] if i == 0 else pts[int(r.integers(2, n + 1))]
            ax = Vector(r.normal(0, 1, 3))
            ax = (ax - dd * ax.dot(dd)).normalized()
            c = (dd * (0.75 if lv < 1 else 0.62) + ax * (0.75 * spread) + Vector((0, 0, 0.12 if lv < 2 else -0.03))).normalized()
            grow(t, c, ln * float(r.uniform(0.62, 0.82)), rad * 0.52, lv + 1)

    grow(base, (lean, 0, 1), h * 0.36, h * 0.030, 0)
    B.out("trunk", mt["bark"], col, True)
    T = np.array([list(q) for q, _ in tips])
    n = int(len(T) * 42 * dens)
    i = r.integers(0, len(T), n)
    sg = h * 0.050
    off = r.normal(0, 1, (n, 3)) * np.array([sg * 1.25, sg * 1.25, sg * 0.55])
    P = T[i] + off
    c = T.mean(0)
    D = P - c
    D /= np.linalg.norm(D, axis=1)[:, None]
    leaves("leaves", P, D, size, mt[leaf], col, r)
    return T


def bush(c, d, seed, mt, leaf, col, n=2600, size=0.10):
    r = np.random.default_rng(seed)
    u = r.normal(0, 1, (n, 3))
    u /= np.linalg.norm(u, axis=1)[:, None]
    u[:, 2] = np.abs(u[:, 2])
    k = 0.82 + 0.18 * r.random(n) + np.array([0.16 * mn.noise(Vector(v * 2.2 + seed)) for v in u])
    leaves("bush", np.array(c) + u * k[:, None] * np.array(d), u, size, mt[leaf], col, r)


def torii(c, h, w, mt, col):
    x, y, z = c
    R = Build()
    K = Build()
    r = 0.055 * h
    inn = 0.02 * h
    for s in (1, -1):
        R.tube([(x + s * (w / 2 + inn), y, z + 0.06 * h), (x + s * w / 2, y, z + h * 0.86)], [r, r * 0.86], 20)
        K.lathe((x + s * (w / 2 + inn), y, z - 0.6), [(r * 1.7, 0), (r * 1.7, 0.6 + 0.05 * h), (r * 1.25, 0.6 + 0.085 * h)], 20)

    def beam(z0, L, hh, dep, sw, B, n=22):
        V = []
        F = []
        for i in range(n + 1):
            u = i / n * 2 - 1
            zz = z0 + sw * abs(u) ** 2.6
            fl = 1 + 0.05 * abs(u) ** 4
            V += [
                (x + u * L / 2, y - dep / 2, zz),
                (x + u * L / 2, y + dep / 2, zz),
                (x + u * L / 2 * fl, y + dep / 2, zz + hh),
                (x + u * L / 2 * fl, y - dep / 2, zz + hh),
            ]
        for i in range(n):
            for k in range(4):
                F.append((i * 4 + k, i * 4 + (k + 1) % 4, i * 4 + 4 + (k + 1) % 4, i * 4 + 4 + k))
        B.add(V, F + [(0, 3, 2, 1), (n * 4, n * 4 + 1, n * 4 + 2, n * 4 + 3)])

    beam(z + h * 0.86, w * 1.42, h * 0.055, r * 1.7, h * 0.040, R)
    beam(z + h * 0.915, w * 1.52, h * 0.055, r * 2.3, h * 0.045, K)
    beam(z + h * 0.66, w * 1.22, h * 0.055, r * 1.1, 0, R)
    R.box((x, y, z + h * 0.785), (w * 0.085, r * 1.0, h * 0.15))
    K.box((x, y - r * 0.62, z + h * 0.79), (w * 0.075, 0.05, h * 0.11))
    R.out("torii", mt["red"], col, True)
    K.out("toriiK", mt["dark"], col)
    ob = COL[col].objects["torii"] if "torii" in COL[col].objects else None
    P = Build()
    ry = y - r * 1.05
    pts = [(x + u * w * 0.47, ry, z + h * (0.60 - 0.055 * (1 - u * u))) for u in np.linspace(-1, 1, 25)]
    P.tube(pts, [h * 0.010 + h * 0.013 * (1 - abs(u)) for u in np.linspace(-1, 1, 25)], 10)
    P.out("rope", mt["rope"], col, True)
    W_ = Build()
    for u in (-0.6, -0.2, 0.2, 0.6):
        px = x + u * w * 0.47
        pz = z + h * (0.60 - 0.055 * (1 - u * u)) - 0.02 * h
        for k in range(3):
            W_.box((px + (0.012 if k % 2 else -0.012) * h, ry - 0.02, pz - k * 0.030 * h), (0.030 * h, 0.01, 0.034 * h), 0, 1)
    W_.out("shide", mt["white"], col)


def pagoda(c, s, mt, col):
    x, y, z = c
    R = Build()
    W_ = Build()
    K = Build()
    L = Build()
    zz = z
    K.box((x, y, zz + 0.35 * s), (5.6 * s, 5.6 * s, 0.7 * s))
    zz += 0.7 * s
    for i in range(5):
        w = (3.9 - 0.42 * i) * s
        hh = (1.75 - 0.10 * i) * s
        W_.box((x, y, zz + hh / 2), (w * 0.96, w * 0.96, hh))
        for u in (-1, -0.34, 0.34, 1):
            for q in range(4):
                a = q * math.pi / 2
                px, py = u * w / 2, -w / 2
                R.box(
                    (x + px * math.cos(a) - py * math.sin(a), y + px * math.sin(a) + py * math.cos(a), zz + hh / 2),
                    (0.17 * s, 0.17 * s, hh),
                )
        for zk in (0.05, 0.52, 0.97):
            R.box((x, y, zz + hh * zk), (w * 1.03, w * 1.03, 0.12 * s))
        for q in range(4):
            a = q * math.pi / 2
            K.box(
                (x + (w / 2) * math.sin(a), y - (w / 2) * math.cos(a), zz + hh * 0.30),
                (0.62 * w / 3.0, 0.06, hh * 0.46) if q % 2 == 0 else (0.06, 0.62 * w / 3.0, hh * 0.46),
            )
        R.box((x, y, zz + 0.10 * s), (w * 1.42, w * 1.42, 0.09 * s))
        for q in range(4):
            a = q * math.pi / 2
            for u in np.linspace(-1, 1, 9):
                px, py = u * w * 0.69, -w * 0.69
                R.box(
                    (x + px * math.cos(a) - py * math.sin(a), y + px * math.sin(a) + py * math.cos(a), zz + 0.33 * s),
                    (0.05 * s, 0.05 * s, 0.4 * s),
                )
            px, py = 0, -w * 0.69
            R.box(
                (x - py * math.sin(a), y + py * math.cos(a), zz + 0.53 * s),
                (w * 1.40, 0.06 * s, 0.06 * s) if q % 2 == 0 else (0.06 * s, w * 1.40, 0.06 * s),
            )
        zz += hh
        K.roof((x, y, zz + 0.02 * s), w * 0.98, w * 0.40, 0.62 * s, 0.30 * s, 0.10 * s) if False else None
        ROOF.roof((x, y, zz), w * 1.02, w * 0.36, 0.75 * s, 0.34 * s, 0.12 * s)
        for q in range(4):
            a = q * math.pi / 2
            for u in np.linspace(-0.96, 0.96, 13):
                px, py = u * w * 0.82, -w * 0.82
                R.box(
                    (x + px * math.cos(a) - py * math.sin(a), y + px * math.sin(a) + py * math.cos(a), zz + 0.02 * s),
                    (0.07 * s, 0.5 * s, 0.07 * s),
                    a,
                )
        zz += 0.62 * s
    G = Build()
    G.tube([(x, y, zz), (x, y, zz + 3.6 * s)], [0.09 * s, 0.04 * s], 8)
    for k in range(9):
        G.lathe(
            (x, y, zz + 0.7 * s + k * 0.27 * s),
            [(0.10 * s, 0), ((0.40 - 0.025 * k) * s, 0.03 * s), ((0.40 - 0.025 * k) * s, 0.09 * s), (0.08 * s, 0.12 * s)],
            14,
        )
    R.out("pagR", mt["red"], col)
    W_.out("pagW", mt["plaster"], col)
    K.out("pagK", mt["dark"], col)
    G.out("pagG", mt["dark"], col)
    return zz


ROOF = Build()


def lantern(c, s, mt, col):
    B = Build()
    x, y, z = c
    L = Build()
    B.lathe(
        c,
        [
            (0.62 * s, 0),
            (0.62 * s, 0.16 * s),
            (0.48 * s, 0.26 * s),
            (0.24 * s, 0.36 * s),
            (0.17 * s, 0.5 * s),
            (0.15 * s, 1.15 * s),
            (0.22 * s, 1.28 * s),
            (0.50 * s, 1.44 * s),
            (0.52 * s, 1.56 * s),
            (0.33 * s, 1.60 * s),
        ],
        12,
    )
    for k in range(6):
        a = k * math.pi / 3
        B.box((x + math.cos(a) * 0.29 * s, y + math.sin(a) * 0.29 * s, z + 1.80 * s), (0.09 * s, 0.09 * s, 0.42 * s), a)
    L.lathe((x, y, z + 1.6 * s), [(0.24 * s, 0), (0.24 * s, 0.4 * s)], 6)
    V = []
    n = 6
    pr = [(0.86, 2.02, 0.16), (0.62, 2.16, 0.03), (0.30, 2.38, 0), (0.10, 2.52, 0)]
    B.lathe(
        (x, y, z),
        [
            (0.34 * s, 1.98 * s),
            (0.84 * s, 2.0 * s),
            (0.88 * s, 2.09 * s),
            (0.60 * s, 2.19 * s),
            (0.30 * s, 2.40 * s),
            (0.11 * s, 2.50 * s),
            (0.16 * s, 2.58 * s),
            (0.17 * s, 2.68 * s),
            (0.02 * s, 2.86 * s),
        ],
        6,
    )
    o = B.out("lantern", mt["stone"], col)
    md = o.modifiers.new("b", "BEVEL")
    md.width = 0.02 * s
    md.segments = 2
    L.out("light", mt["lit"], col)


def fence(y, x0, x1, mt, col, gap=None):
    P = Build()
    C = Build()
    S = Build()
    n = int((x1 - x0) / 1.7)
    S.box(((x0 + x1) / 2, y, 0.16), (x1 - x0, 0.62, 0.34))
    for i in range(n + 1):
        x = x0 + (x1 - x0) * i / n
        P.box((x, y, 0.82), (0.22, 0.22, 1.16))
        C.box((x, y, 1.46), (0.30, 0.30, 0.14), 0, 0.5)
    for z, h in ((1.18, 0.13), (0.66, 0.10)):
        P.box(((x0 + x1) / 2, y, z), (x1 - x0, 0.12, h))
    P.out("fence", mt["red"], col)
    C.out("caps", mt["dark"], col)
    o = S.out("kerb", mt["stone"], col)


def paving(mt):
    """Courtyard of worn slabs: each one tilted and toned a little differently, mossy joints, drifts of leaves."""
    s = M("slab", 0.82, 0.3)
    at = s.n("Attribute")
    at.attribute_name = "tint"
    tone = s.ramp(at.outputs[2], [(0, (0.17, 0.150, 0.130)), (0.5, (0.265, 0.235, 0.20)), (1, (0.36, 0.32, 0.27))])
    s.color(
        s.mix(
            s.mix(tone, s.ramp(s.noise(2.6, 8, 0.72), [(0.32, (0.55, 0.54, 0.52)), (0.62, (1.1, 1.08, 1.05))]), 0.85, "MULTIPLY"),
            s.ramp(s.noise(0.55, 7, 0.7), [(0.45, (1, 1, 1)), (0.70, (0.62, 0.66, 0.48))]),
            0.7,
            "MULTIPLY",
        )
    ).bump(s.noise(9, 9, 0.72), 0.55, 0.03)
    j = M("joint", 1, 0.05)
    j.color(j.ramp(j.noise(3, 6), [(0.35, (0.045, 0.040, 0.032)), (0.65, (0.075, 0.085, 0.035))]))
    mesh("bed", [(-16, -9, -0.045), (16, -9, -0.045), (16, 9.7, -0.045), (-16, 9.7, -0.045)], [(0, 1, 2, 3)], j.m, "court")
    r = np.random.default_rng(4)
    V = []
    F = []
    tint = []
    y = -8.6
    row = 0
    while y < 9.6:
        h = r.uniform(0.95, 1.35)
        x = -16 + r.uniform(-1, 0)
        while x < 16:
            w = r.uniform(1.1, 2.3)
            g = 0.014
            o = len(V)
            c = (x + w / 2, y + h / 2)
            n = 4
            a, b, dz = r.normal(0, 0.003, 3)
            jt = r.normal(0, 0.006, (4, 2))
            q = [(x + g, y + g), (x + w - g, y + g), (x + w - g, y + h - g), (x + g, y + h - g)]
            for (px, py), (jx, jy) in zip(q, jt):
                V.append((px + jx, py + jy, -0.05))
            for k_, z_ in ((1, -0.012), (0.972, 0)):
                for (px, py), (jx, jy) in zip(q, jt):
                    dx, dy = px + jx - c[0], py + jy - c[1]
                    V.append((c[0] + dx * k_, c[1] + dy * k_, z_ + a * dx + b * dy + dz * 0.6))
            for lv in (0, 4):
                for k in range(4):
                    F.append((o + lv + k, o + lv + (k + 1) % 4, o + lv + 4 + (k + 1) % 4, o + lv + 4 + k))
            F.append((o + 8, o + 9, o + 10, o + 11))
            tint += [r.random()] * 12
            x += w
        y += h
    ob = mesh("slabs", V, F, s.m, "court")
    at = ob.data.attributes.new("tint", "FLOAT", "POINT")
    at.data.foreach_set("value", np.array(tint, np.float32))
    # fallen leaves gather along the kerb and under the maples
    n = 2600
    P = np.stack([r.uniform(-15, 15, n), r.uniform(-8, 9.4, n), np.full(n, 0.012)], 1)
    d = np.array([mn.noise(Vector((p[0] * 0.35, p[1] * 0.35, 7))) for p in P])
    keep = r.random(n) < np.clip(
        0.10 + 0.55 * np.exp(-(9.4 - P[:, 1]) / 1.6) + 0.40 * np.exp(-(14 - np.abs(P[:, 0])) / 3.5) + 0.55 * np.maximum(0, d) ** 1.2, 0, 1
    )
    P = P[keep]
    for lf, m_ in (("leafR", P[::3]), ("leafR", P[1::3]), ("leafO", P[2::3])):
        o = leaves("fallen", m_, np.tile([0, 0, 4.0], (len(m_), 1)), 0.105, mt[lf], "litter", np.random.default_rng(len(m_)))
    return ob


# ---------- cameras and passes ----------
CAM = Vector((0, -9.9, 2.25))


def camera(kind="PERSP"):
    c = sc.camera.data if sc.camera else None
    if not sc.camera:
        d = bpy.data.cameras.new("c")
        o = bpy.data.objects.new("c", d)
        sc.collection.objects.link(o)
        sc.camera = o
        c = d
    c.clip_end = 2000
    c.clip_start = 0.05
    c.type = kind
    return sc.camera, c


def look(o, pos, tgt):
    o.location = pos
    o.rotation_euler = (Vector(tgt) - Vector(pos)).to_track_quat("-Z", "Y").to_euler()


def show(vis, holdout=(), shadow_only=()):
    """Visible collections render; the others still light, shade and reflect when named in shadow_only."""
    for n, c in COL.items():
        for o in c.objects:
            o.hide_render = not (n in vis or n in holdout or n in shadow_only)
            o.is_holdout = n in holdout
            o.visible_camera = n in vis or n in holdout


def render(path, w, h, spp, film=False):
    sc.render.film_transparent = film
    sc.render.resolution_x, sc.render.resolution_y = w, h
    sc.render.resolution_percentage = 100
    sc.cycles.samples = spp
    sc.cycles.use_denoising = True
    sc.cycles.max_bounces = 5
    sc.cycles.transparent_max_bounces = 8
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGBA" if film else "RGB"
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)
    log("rendered", os.path.basename(path), w, h)


def build():
    world()
    mt = mats()
    fuji()
    hills()
    lake()
    log("land")
    torii((-3.6, 16.5, -1.5), 8.2, 6.6, mt, "torii")
    pagoda((25, 58, -1.0), 1.55, mt, "pagoda")
    ROOF.out("roofs", mt["tile"], "pagoda", True)
    s = M("isle", 0.95, 0.1)
    s.color(s.ramp(s.noise(1.2, 6), [(0.35, (0.05, 0.06, 0.025)), (0.7, (0.16, 0.10, 0.04))]))
    mesh(
        "isle",
        *(
            lambda n: (
                [(25 + math.cos(k * 2 * math.pi / n) * 17, 60 + math.sin(k * 2 * math.pi / n) * 11, -1.7) for k in range(n)]
                + [(25 + math.cos(k * 2 * math.pi / n) * 12, 60 + math.sin(k * 2 * math.pi / n) * 7, -0.9) for k in range(n)],
                [(k, (k + 1) % n, n + (k + 1) % n, n + k) for k in range(n)] + [tuple(range(n, 2 * n))],
            )
        )(40),
        s.m,
        "pagoda",
        True,
    )
    for i, (x, y, h, lf) in enumerate(
        (
            (15, 53, 7, "leafR"),
            (19, 51.5, 5.5, "leafO"),
            (32, 53, 7.5, "leafO"),
            (36.5, 57, 8, "leafR"),
            (11.5, 58, 5.5, "pine"),
            (29, 50.8, 4.6, "leafR"),
            (40, 60, 7, "pine"),
        )
    ):
        tree((x, y, -1.1), h, 40 + i, mt, lf, "pagoda", 0.55, 0.28, 1.05)
    log("structures")
    fence(9.85, -17, 17, mt, "near")
    for x in (-6.3, 6.6):
        lantern((x, 7.9, 0), 1.05, mt, "near")
    for i, (x, y, h, lf, d, le) in enumerate(
        (
            (-10.6, 6.6, 8.6, "leafR", 1.0, 0.18),
            (10.9, 6.2, 9.0, "leafR", 1.0, -0.20),
            (-14.6, 10.8, 8.2, "leafO", 0.8, 0.1),
            (14.8, 11.0, 8.0, "leafO", 0.8, -0.1),
        )
    ):
        tree((x, y, 0), h, 70 + i, mt, lf, "near", d, 0.15, 1.12, le)
    for i, (x, y, d, lf) in enumerate(
        (
            (-9.2, 8.6, (1.5, 0.9, 1.15), "pine"),
            (-12.2, 7.6, (1.5, 1, 1.3), "leafO"),
            (9.6, 8.7, (1.6, 0.9, 1.1), "pine"),
            (12.6, 7.9, (1.5, 1, 1.35), "leafO"),
        )
    ):
        bush((x, y, 0.1), d, 90 + i, mt, lf, "near", 3400, 0.085)
    log("trees")
    paving(mt)
    log("built")


if __name__ == "__main__":
    what = sys.argv[1]
    q = float(sys.argv[2]) if len(sys.argv) > 2 else 1
    spp = int(sys.argv[3]) if len(sys.argv) > 3 else 24
    build()
    o, c = camera()
    if what == "preview":
        c.sensor_fit = "VERTICAL"
        c.angle_y = math.radians(34)
        look(o, CAM, (0, 0, 2.55))
        render(OUT + "/preview.png", int(1280 * q), int(720 * q), spp)

    def card(name, x0, x1, z0, z1, d, wpx, vis, extra):
        """Renders what the game camera sees through a rectangle standing at depth d."""
        D = d + 9.9
        w, h = x1 - x0, z1 - z0
        c.type = "PERSP"
        c.sensor_fit = "HORIZONTAL"
        c.angle_x = 2 * math.atan(w / 2 / D)
        c.shift_x = (x0 + x1) / 2 / w
        c.shift_y = ((z0 + z1) / 2 - CAM.z) / w
        look(o, CAM, CAM + Vector((0, 1, 0)))
        show(vis, (), extra)
        render(OUT + "/%s.png" % name, int(wpx * q), int(wpx * q * h / w), spp, True)

    ALL = set(COL)
    if what == "near":
        card("near", -19, 19, -0.25, 11, 9, 3072, {"near"}, ALL)
    if what == "torii":
        card("torii", -9.2, 2.0, -1.6, 7.7, 16.5, 1024, {"torii"}, {"far", "pagoda"})
    if what == "far":
        c.type = "PANO"
        k = c if hasattr(c, "panorama_type") else c.cycles
        k.panorama_type = "EQUIRECTANGULAR"
        k.latitude_min, k.latitude_max, k.longitude_min, k.longitude_max = (
            math.radians(-12),
            math.radians(30),
            math.radians(-64),
            math.radians(64),
        )
        look(o, CAM, CAM + Vector((0, 1, 0)))
        show({"far", "pagoda"}, (), {"torii"})
        render(OUT + "/far.png", int(3584 * q), int(3584 * q * 42 / 128), spp)
    if what == "ground":
        c.type = "ORTHO"
        c.sensor_fit = "HORIZONTAL"
        c.ortho_scale = 26
        o.location = (0, 3.3, 40)
        o.rotation_euler = (0, 0, 0)
        show({"court", "litter"}, (), {"near", "torii", "far"})
        render(OUT + "/ground.png", int(3072 * q), int(1536 * q), spp)
