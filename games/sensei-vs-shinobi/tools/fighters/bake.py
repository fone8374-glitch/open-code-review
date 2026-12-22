# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 alibaba/open-code-review Contributors
import sys, time, json

sys.path.insert(0, ".")
from kit import *
from figure import reset

who = sys.argv[1]
SIZE = int(sys.argv[2]) if len(sys.argv) > 2 else 2048
T0 = time.time()


def log(*a):
    print("[%s %.0fs]" % (who, time.time() - T0), *a, flush=True)


sc = reset()
sc.cycles.samples = 1
if who == "sensei":
    import sensei as S

    B = {"vest": 2100, "shirt": 1900, "trousers": 2400, "shoes_shoes04": 800, "cuffL": 240, "cuffR": 240, "hair_short04": 1050}
    f, O, m = S.build()
    FACE = 4200
else:
    import shinobi as S

    B = {
        "gi": 2600,
        "sash": 700,
        "trousers": 1100,
        "wrap": 600,
        "shoes_shoes02": 700,
        "hood": 1500,
        "bracerL": 200,
        "bracerR": 200,
        "sleeveL": 160,
        "sleeveR": 160,
        "mail": 260,
        "handL": 900,
        "handR": 900,
        "face": 1800,
        "koteL": 90,
        "koteR": 90,
    }
    f, O, m = S.build()
    FACE = 0
HASUV = ("skin", "shirt", "trousers", "shoes", "cuff", "vest", "hair", "eyes", "gi", "sash", "face", "hand")
for o in O:
    if o.name == "skin":
        # hands and arms are cut to a budget of their own so that the face keeps its loops
        hd = dup(o, "arms")
        W = vw(o)
        lim = 0.5
        hi = W[:, BONES.index("head")] + W[:, BONES.index("neck")]
        for q, want in ((o, True), (hd, False)):
            b = bm(q)
            bmesh.ops.delete(b, geom=[x for x in b.faces if (np.mean([hi[v.index] for v in x.verts]) > 0.3) != want], context="FACES")
            done(q, b)
        slim(hd, 2400)
        slim(o, FACE)
        O.append(hd)
        break
part_id = {}
for o in O:
    slim(o, B.get(o.name, 10**9))
    if o.data.polygons and tris(o):
        pass
    u = o.data.uv_layers.new(name="atlas")
    src = o.data.uv_layers["src"]
    a = np.empty(len(o.data.loops) * 2, np.float32)
    src.data.foreach_get("uv", a)
    u.data.foreach_set("uv", a)
    if not o.name.startswith(HASUV):
        only(o)
        o.data.uv_layers.active = u
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.smart_project(angle_limit=1.15, island_margin=0.0)
        bpy.ops.object.mode_set(mode="OBJECT")
    at = o.data.attributes.new("part", "INT", "FACE")
    pid = len(part_id)
    part_id[pid] = o.name
    at.data.foreach_set("value", np.full(len(o.data.polygons), pid, np.int32))
    o.data.set_sharp_from_angle(angle=1.0)
log("tris", {o.name: tris(o) for o in O}, sum(tris(o) for o in O))
for x in bpy.context.selected_objects:
    x.select_set(False)
for o in O:
    o.select_set(True)
bpy.context.view_layer.objects.active = O[0]
bpy.ops.object.join()
L = O[0]
me = L.data
me.uv_layers.active = me.uv_layers["atlas"]
me.uv_layers["atlas"].active_render = False
bpy.ops.object.mode_set(mode="EDIT")
bpy.ops.mesh.select_all(action="SELECT")
bpy.ops.uv.select_all(action="SELECT")
bpy.ops.uv.average_islands_scale()
bpy.ops.object.mode_set(mode="OBJECT")
# faces the camera looks at most get more texels
pid = np.empty(len(me.polygons), np.int32)
me.attributes["part"].data.foreach_get("value", pid)
uvl = me.uv_layers["atlas"]
a = np.empty(len(me.loops) * 2, np.float32)
uvl.data.foreach_get("uv", a)
a = a.reshape(-1, 2)
lp = np.repeat(pid, [p.loop_total for p in me.polygons])
gain = {
    "skin": 2.0,
    "face": 2.6,
    "eyes_low-poly": 2.2,
    "hair_short04": 1.0,
    "arms": 1.1,
    "shoes_shoes04": 0.7,
    "shoes_shoes02": 0.7,
    "trousers": 0.9,
}
for k, n in part_id.items():
    a[lp == k] *= gain.get(n, 1.0)
uvl.data.foreach_set("uv", a.ravel())
bpy.ops.object.mode_set(mode="EDIT")
bpy.ops.mesh.select_all(action="SELECT")
bpy.ops.uv.select_all(action="SELECT")
bpy.ops.uv.pack_islands(margin=0.0025, rotate=True, shape_method="CONCAVE" if len(me.polygons) < 20000 else "AABB")
bpy.ops.object.mode_set(mode="OBJECT")
log("packed")
os.makedirs("out/" + who, exist_ok=True)


def target(name, size, flt=False, col=False):
    im = bpy.data.images.new(name, size, size, alpha=False, float_buffer=flt)
    im.colorspace_settings.name = "sRGB" if col else "Non-Color"
    for mt in me.materials:
        nt = mt.node_tree
        n = nt.nodes.get("BAKE") or nt.nodes.new("ShaderNodeTexImage")
        n.name = "BAKE"
        n.image = im
        nt.nodes.active = n
    return im


def grab(im):
    x = np.empty(im.size[0] * im.size[1] * 4, np.float32)
    im.pixels.foreach_get(x)
    return x.reshape(im.size[1], im.size[0], 4)[::-1, :, :3].copy()


def bake(kind, size, spp=1, flt=False, col=False, **kw):
    sc.cycles.samples = spp
    sc.cycles.use_denoising = False
    im = target(kind, size, flt, col)
    only(L)
    sc.render.bake.margin = int(size / 170)
    sc.render.bake.use_clear = True
    bpy.ops.object.bake(type=kind, uv_layer="atlas", **kw)
    r = grab(im)
    log(kind, r.min(0).min(0).round(2), r.max(0).max(0).round(2))
    return r


sc.render.bake.target = "IMAGE_TEXTURES"
np.save("out/%s/color.npy" % who, bake("DIFFUSE", SIZE, 1, col=True, pass_filter={"COLOR"}).astype(np.float16))
np.save("out/%s/normal.npy" % who, bake("NORMAL", SIZE, 2, flt=True).astype(np.float16))
np.save("out/%s/rough.npy" % who, bake("ROUGHNESS", SIZE // 2, 1).astype(np.float16))
np.save("out/%s/pos.npy" % who, bake("POSITION", SIZE, 1, flt=True))
np.save("out/%s/ao.npy" % who, bake("AO", SIZE // 2, 40).astype(np.float16))
# alpha and part index through emission
for mt in me.materials:
    nt = mt.node_tree
    b = nt.nodes["Principled BSDF"]
    ln = b.inputs["Alpha"].links
    em = nt.nodes.new("ShaderNodeEmission")
    out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
    if ln:
        nt.links.new(ln[0].from_socket, em.inputs[0])
    nt.links.new(em.outputs[0], out.inputs[0])
np.save("out/%s/alpha.npy" % who, bake("EMIT", SIZE, 1)[..., 0].astype(np.float16))
for mt in me.materials:
    nt = mt.node_tree
    em = next(n for n in nt.nodes if n.type == "EMISSION")
    at = nt.nodes.new("ShaderNodeAttribute")
    at.attribute_name = "part"
    mu = nt.nodes.new("ShaderNodeMath")
    mu.operation = "MULTIPLY"
    mu.inputs[1].default_value = 1 / 64
    nt.links.new(at.outputs[2], mu.inputs[0])
    nt.links.new(mu.outputs[0], em.inputs[0])
np.save("out/%s/part.npy" % who, np.round(bake("EMIT", SIZE, 1, flt=True)[..., 0] * 64).astype(np.int8))
# mesh data
me.calc_loop_triangles()
T = np.array([t.loops[:] for t in me.loop_triangles])
lv = np.empty(len(me.loops), np.int32)
me.loops.foreach_get("vertex_index", lv)
cn = np.array([c.vector[:] for c in me.corner_normals])
uv = np.empty(len(me.loops) * 2, np.float32)
me.uv_layers["atlas"].data.foreach_get("uv", uv)
uv = uv.reshape(-1, 2)
tp = np.array([pid[t.polygon_index] for t in me.loop_triangles])
W = vw(L)
P = arr(L)
N = np.stack([cn[:, 0], cn[:, 2], -cn[:, 1]], 1)
bod = BVHTree.FromPolygons([Vector(v) for v in b3(f.v)], F0[skin_faces()].tolist())
FS = F0[skin_faces()]
REF = np.zeros((len(P), 4), int)
RW = np.zeros((len(P), 4))
skinv = np.zeros(len(P), bool)
names = [k for k, n in part_id.items() if n in ("skin", "face")]
for t, k in zip(T, tp):
    if k in names:
        skinv[lv[t]] = True
from mathutils.interpolate import poly_3d_calc

for i in np.nonzero(skinv)[0]:
    loc, no, fi, d = bod.find_nearest(Vector(b3(P[i])[0]))
    q = FS[fi]
    w = poly_3d_calc([Vector(v) for v in b3(f.v[q])], loc)
    REF[i] = q
    RW[i] = w
J = {"hips": "root____head"}
jn = lambda n: f.j(n).tolist()
HE = {
    "hips": f.j("spine05____head"),
    "spine": f.j("spine04____head"),
    "chest": f.j("spine02____head"),
    "neck": f.j("neck01____head"),
    "head": f.j("head____head"),
    "jaw": f.j("jaw____head"),
}
for s in "LR":
    HE.update(
        {
            k + s: f.j(v % s)
            for k, v in {
                "clav": "clavicle.%s____head",
                "uarm": "upperarm01.%s____head",
                "farm": "lowerarm01.%s____head",
                "ftw": "lowerarm02.%s____head",
                "hand": "wrist.%s____head",
                "thigh": "upperleg01.%s____head",
                "shin": "lowerleg01.%s____head",
                "foot": "foot.%s____head",
                "toes": "toe2-1.%s____head",
            }.items()
        }
    )
    HE["bic" + s] = HE["uarm" + s] * 0.45 + HE["farm" + s] * 0.55
TA = {"head": f.j("head____tail")}
for s in "LR":
    TA["hand" + s] = f.j("finger3-1.%s____head" % s)
    TA["toes" + s] = f.j("toe2-1.%s____tail" % s)
    TA["eye" + s] = f.j("eye.%s____head" % s)
np.savez_compressed(
    "out/%s/mesh.npz" % who,
    T=T,
    lv=lv,
    N=N,
    uv=uv,
    tp=tp,
    W=W,
    P=P,
    REF=REF,
    RW=RW,
    skinv=skinv,
    body=f.v,
    heads=np.array([HE[b] for b in BONES]),
    tails=json.dumps({k: v.tolist() for k, v in TA.items()}),
    parts=json.dumps(part_id),
)
q, fn = S.BROW[0]
np.savez_compressed("out/%s/brow.npz" % who, v=b3(q.v), f=np.array(q.f), uv=np.array(q.uv), img=fn)
log("done", len(P), len(T))
