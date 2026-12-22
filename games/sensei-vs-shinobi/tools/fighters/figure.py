# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 alibaba/open-code-review Contributors
import bpy, os, math
import numpy as np
from human import *

BASE = pack("base.pack")
TG = Targets()
F0 = BASE["faceVerts"].reshape(-1, 4).astype(np.int64)
FUV0 = BASE["faceUVs"].reshape(-1, 4).astype(np.int64)
UV0 = BASE["uvs"].reshape(-1, 2)


class Figure:
    """A shaped body; garments are bound to its vertices so they follow the shape."""

    def __init__(self, shape, post=()):
        v = BASE["positions"].reshape(-1, 3).astype(np.float64)
        for k, w in shape.items():
            if abs(w) < 1e-4:
                continue
            i, d = TG.get(k)
            np.add.at(v, i, d * w)
        self.v = v

    def joint(self, n):
        return self.v[BASE["meta"]["joints"][n]].mean(0)

    def fit(self, path, v=None):
        v = self.v if v is None else v
        p = pack(path) if isinstance(path, str) else path
        s = np.array([abs(v[a][ax] - v[b][ax]) / d for ax, (a, b, d) in enumerate(p["meta"]["scale"])])
        r = p["refs"].reshape(-1, 3)
        w = p["weights"].reshape(-1, 3)
        o = p["offsets"].reshape(-1, 3)
        return (v[r] * w[..., None]).sum(1) + o * s, p


def faces_of(p):
    n = p["faceSizes"].astype(np.int64)
    off = np.concatenate([[0], np.cumsum(n)]).astype(np.int64)
    fv = p["faceVerts"]
    fu = p["faceUVs"]
    return [fv[off[i] : off[i + 1]].tolist() for i in range(len(n))], np.concatenate([fu[off[i] : off[i + 1]] for i in range(len(n))])


def mesh(name, verts, faces, loop_uv=None, mat=None, smooth=True):
    """verts in decimetres, y up -> Blender metres, z up."""
    me = bpy.data.meshes.new(name)
    V = np.stack([verts[:, 0], -verts[:, 2], verts[:, 1]], 1) * 0.1
    me.from_pydata(V.tolist(), [], faces)
    me.update()
    if loop_uv is not None:
        u = me.uv_layers.new(name="UV")
        u.data.foreach_set("uv", np.asarray(loop_uv, np.float32).ravel())
    if smooth:
        me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool))
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    if mat:
        me.materials.append(mat)
    return o


def image(fn, data=False):
    im = bpy.data.images.load(os.path.join(A, "textures", fn), check_existing=True)
    if data:
        im.colorspace_settings.name = "Non-Color"
    return im


def material(name, m=None, tex=None, normal=None, rough=0.7, color=None, alpha=False, sss=0, metal=0):
    if m:
        tex, normal, rough, alpha, metal = (
            m.get("diffuse"),
            m.get("normal"),
            m.get("roughness", 0.7),
            m.get("alpha") == "mask",
            m.get("metalness", 0),
        )
    mt = bpy.data.materials.new(name)
    mt.use_nodes = True
    nt = mt.node_tree
    b = nt.nodes["Principled BSDF"]
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    if color:
        b.inputs["Base Color"].default_value = (*color, 1)
    if tex:
        t = nt.nodes.new("ShaderNodeTexImage")
        t.image = image(tex)
        nt.links.new(t.outputs["Color"], b.inputs["Base Color"])
        if alpha:
            nt.links.new(t.outputs["Alpha"], b.inputs["Alpha"])
    if normal:
        t = nt.nodes.new("ShaderNodeTexImage")
        t.image = image(normal, True)
        n = nt.nodes.new("ShaderNodeNormalMap")
        nt.links.new(t.outputs["Color"], n.inputs["Color"])
        nt.links.new(n.outputs["Normal"], b.inputs["Normal"])
    if sss:
        b.inputs["Subsurface Weight"].default_value = sss
        b.inputs["Subsurface Radius"].default_value = (0.01, 0.004, 0.002)
    return mt


def add_proxy(fig, path, name=None, v=None, dx=0, **kw):
    pos, p = fig.fit(path, v)
    f, lu = faces_of(p)
    uv = p["uvs"].reshape(-1, 2)
    m = kw.pop("mat", None) or material(p["meta"]["id"], p["meta"]["material"])
    o = mesh(name or p["meta"]["id"], pos, f, uv[lu], m)
    o.location.x = dx
    return o, p, pos


def add_body(fig, skin, hide=(), dx=0, v=None):
    keep = np.ones(len(F0), bool)
    if len(hide):
        h = np.zeros(len(fig.v), bool)
        h[np.asarray(hide, int)] = True
        keep = ~h[F0].all(1)
    o = mesh(
        "body", (fig.v if v is None else v)[:], F0[keep].tolist(), UV0[FUV0[keep].ravel()], material("skin", tex=skin, rough=0.5, sss=0.15)
    )
    o.location.x = dx
    return o


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.world = bpy.data.worlds.new("w")
    sc.world.use_nodes = True
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.use_denoising = True
    sc.view_settings.view_transform = "AgX"
    return sc


def studio(sc, target=(0, 0, 1), dist=6, res=(1600, 800), lens=50, spp=24, yaw=0, height=None, strength=1.0):
    sc.world.node_tree.nodes["Background"].inputs[0].default_value = (0.32, 0.34, 0.42, 1)
    sc.world.node_tree.nodes["Background"].inputs[1].default_value = 0.7

    def light(name, loc, power, size, col):
        l = bpy.data.lights.new(name, "AREA")
        l.energy = power * strength
        l.size = size
        l.color = col
        o = bpy.data.objects.new(name, l)
        sc.collection.objects.link(o)
        o.location = loc
        d = np.array(target) - np.array(loc)
        o.rotation_euler = __import__("mathutils").Vector(d).to_track_quat("-Z", "Y").to_euler()

    light("key", (target[0] - 3, target[1] - 4, target[2] + 3), 420, 1.6, (1, 0.93, 0.84))
    light("rim", (target[0] + 3, target[1] + 3, target[2] + 2.5), 520, 1.2, (1, 0.78, 0.6))
    light("fill", (target[0] + 4, target[1] - 3, target[2] + 0.5), 90, 3, (0.7, 0.8, 1))
    c = bpy.data.cameras.new("cam")
    c.lens = lens
    o = bpy.data.objects.new("cam", c)
    sc.collection.objects.link(o)
    sc.camera = o
    a = math.radians(yaw)
    h = target[2] + 0.05 * dist if height is None else height
    o.location = (target[0] + math.sin(a) * dist, target[1] - math.cos(a) * dist, h)
    from mathutils import Vector

    o.rotation_euler = (Vector(target) - o.location).to_track_quat("-Z", "Y").to_euler()
    sc.render.resolution_x, sc.render.resolution_y = res
    sc.cycles.samples = spp


def shot(sc, path):
    sc.render.filepath = os.path.abspath(path)
    sc.render.image_settings.file_format = "PNG"
    bpy.ops.render.render(write_still=True)
