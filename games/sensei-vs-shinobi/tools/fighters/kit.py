# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 alibaba/open-code-review Contributors
"""Blender side of the fighter pipeline: skinned parts, tailoring cuts, materials, atlas baking and export."""

import bpy, bmesh, math, os
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from parts import *


def b3(v):
    v = np.atleast_2d(v)
    return np.stack([v[:, 0], -v[:, 2], v[:, 1]], 1) * 0.1


def y3(v):
    v = np.atleast_2d(v)
    return np.stack([v[:, 0], v[:, 2], -v[:, 1]], 1) * 10


def obj(part, mat, W=None):
    me = bpy.data.meshes.new(part.name)
    me.from_pydata(b3(part.v).tolist(), [], part.f)
    me.update()
    u = me.uv_layers.new(name="src")
    u.data.foreach_set("uv", np.concatenate(part.uv).astype(np.float32).ravel())
    o = bpy.data.objects.new(part.name, me)
    bpy.context.scene.collection.objects.link(o)
    me.materials.append(mat)
    me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool))
    W = part.weights() if W is None else W
    for i, n in enumerate(BONES):
        g = o.vertex_groups.new(name=n)
        idx = np.nonzero(W[:, i] > 0.004)[0]
        for k in idx:
            g.add([int(k)], float(W[k, i]), "REPLACE")
    return o


def only(o):
    for x in bpy.context.selected_objects:
        x.select_set(False)
    o.select_set(True)
    bpy.context.view_layer.objects.active = o


def mod(o, kind, **kw):
    only(o)
    m = o.modifiers.new(kind, kind)
    for k, v in kw.items():
        setattr(m, k, v)
    bpy.ops.object.modifier_apply(modifier=m.name)


def bm(o):
    b = bmesh.new()
    b.from_mesh(o.data)
    return b


def done(o, b):
    b.to_mesh(o.data)
    b.free()
    o.data.update()


def cut(o, co, no, drop=None, only_if=None):
    """Bisects by a plane given in body space (dm, y up); optionally drops faces on its positive side."""
    b = bm(o)
    c = Vector(b3(co)[0])
    n = Vector(b3(no)[0]).normalized()
    fs = [f for f in b.faces if only_if is None or only_if(y3(np.array(f.calc_center_median()))[0])]
    g = set(fs) | {e for f in fs for e in f.edges} | {v for f in fs for v in f.verts}
    bmesh.ops.bisect_plane(b, geom=list(g), plane_co=c, plane_no=n, dist=1e-5)
    if drop:
        k = [
            f
            for f in b.faces
            if (only_if is None or only_if(y3(np.array(f.calc_center_median()))[0])) and (f.calc_center_median() - c).dot(n) > 1e-6
        ]
        bmesh.ops.delete(b, geom=k, context="FACES")
    done(o, b)


def vw(o):
    W = np.zeros((len(o.data.vertices), len(BONES)), np.float32)
    nm = [BONES.index(g.name) for g in o.vertex_groups]
    for v in o.data.vertices:
        for g in v.groups:
            W[v.index, nm[g.group]] = g.weight
    return W


def put(o, co):
    o.data.vertices.foreach_set("co", b3(co).astype(np.float32).ravel())
    o.data.update()


def drop(o, test):
    b = bm(o)
    bmesh.ops.delete(b, geom=[f for f in b.faces if test(y3(np.array(f.calc_center_median()))[0])], context="FACES")
    done(o, b)


def inflate(o, d):
    me = o.data
    n = len(me.vertices)
    co = np.empty(n * 3, np.float32)
    no = np.empty(n * 3, np.float32)
    me.vertices.foreach_get("co", co)
    me.vertices.foreach_get("normal", no)
    if callable(d):
        d = np.repeat(d(y3(co.reshape(-1, 3))), 3)
    me.vertices.foreach_set("co", co + no * d * 0.1)
    me.update()


def smooth(o, n=3, f=0.5):
    b = bm(o)
    [
        bmesh.ops.smooth_vert(
            b, verts=[v for v in b.verts if not v.is_boundary], factor=f, use_axis_x=True, use_axis_y=True, use_axis_z=True
        )
        for _ in range(n)
    ]
    done(o, b)


def bvh(o):
    return BVHTree.FromPolygons([v.co.copy() for v in o.data.vertices], [list(p.vertices) for p in o.data.polygons])


def dup(o, name):
    q = o.copy()
    q.data = o.data.copy()
    q.name = name
    bpy.context.scene.collection.objects.link(q)
    return q


def setmat(o, m):
    o.data.materials.clear()
    o.data.materials.append(m)


def tris(o):
    o.data.calc_loop_triangles()
    return len(o.data.loop_triangles)


def slim(o, n):
    t = tris(o)
    if t > n:
        mod(o, "DECIMATE", ratio=n / t, use_collapse_triangulate=True)


def arr(o):
    me = o.data
    v = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", v)
    return y3(v.reshape(-1, 3))


# ---- materials: every one ends in Base Color / Roughness / Normal so that it can be baked
class Mat:
    def __init__(s, name, rough=0.75):
        s.m = bpy.data.materials.new(name)
        s.m.use_nodes = True
        s.t = s.m.node_tree
        s.b = s.t.nodes["Principled BSDF"]
        s.b.inputs["Roughness"].default_value = rough
        s.b.inputs["Specular IOR Level"].default_value = 0.35

    def n(s, kind, **kw):
        x = s.t.nodes.new("ShaderNode" + kind)
        for k, v in kw.items():
            if k.startswith("i_"):
                x.inputs[k[2:].replace("_", " ")].default_value = v
            else:
                setattr(x, k, v)
        return x

    def l(s, a, b):
        s.t.links.new(a, b)

    def uv(s):
        x = s.n("UVMap")
        x.uv_map = "src"
        return x.outputs[0]

    def tex(s, fn, data=False):
        p = fn if os.path.isabs(fn) else os.path.join(A, "textures", fn)
        im = bpy.data.images.load(p, check_existing=True)
        if data:
            im.colorspace_settings.name = "Non-Color"
        x = s.n("TexImage")
        x.image = im
        s.l(s.uv(), x.inputs["Vector"])
        return x

    def pos(s):
        return s.n("TexCoord").outputs["Object"]

    def noise(s, scale, detail=6, rough=0.6, vec=None):
        x = s.n("TexNoise")
        x.inputs["Scale"].default_value = scale
        x.inputs["Detail"].default_value = detail
        x.inputs["Roughness"].default_value = rough
        s.l(vec or s.pos(), x.inputs["Vector"])
        return x.outputs[0]

    def ramp(s, fac, stops):
        x = s.n("ValToRGB")
        e = x.color_ramp.elements
        while len(e) < len(stops):
            e.new(0.5)
        for q, (p, c) in zip(e, stops):
            q.position = p
            q.color = (*c, 1) if len(c) == 3 else c
        s.l(fac, x.inputs[0])
        return x.outputs[0]

    def mix(s, a, b, f, mode="MIX"):
        x = s.n("Mix", data_type="RGBA", blend_type=mode, clamp_result=True)
        for sock, val in ((x.inputs[0], f), (x.inputs[6], a), (x.inputs[7], b)):
            if hasattr(val, "links"):
                s.l(val, sock)
            else:
                sock.default_value = (*val, 1) if isinstance(val, tuple) else val
        return x.outputs[2]

    def math(s, op, a, b=0.0):
        x = s.n("Math", operation=op)
        for sock, val in zip(x.inputs, (a, b)):
            if hasattr(val, "links"):
                s.l(val, sock)
            else:
                sock.default_value = val
        return x.outputs[0]

    def color(s, c):
        s.l(c, s.b.inputs["Base Color"]) if hasattr(c, "links") else setattr(s.b.inputs["Base Color"], "default_value", (*c, 1))
        return s

    def rough(s, c):
        s.l(c, s.b.inputs["Roughness"])
        return s

    def alpha(s, c):
        s.l(c, s.b.inputs["Alpha"])
        return s

    def nmap(s, fn=None, k=1.0, bump=None, bk=0.3, dist=0.002):
        out = None
        if fn:
            x = s.n("NormalMap")
            x.uv_map = "src"
            x.inputs[0].default_value = k
            s.l(s.tex(fn, True).outputs[0], x.inputs[1])
            out = x.outputs[0]
        if bump is not None:
            x = s.n("Bump")
            x.inputs["Strength"].default_value = bk
            x.inputs["Distance"].default_value = dist
            s.l(bump, x.inputs["Height"])
            if out:
                s.l(out, x.inputs["Normal"])
            out = x.outputs[0]
        s.l(out, s.b.inputs["Normal"])
        return s


def cloth_bump(m, scale=900):
    w = m.n("TexWave")
    w.inputs["Scale"].default_value = scale / 6
    m.l(m.pos(), w.inputs["Vector"])
    return w.outputs[1]
