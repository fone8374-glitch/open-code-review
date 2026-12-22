# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 alibaba/open-code-review Contributors
"""MakeHuman-derived CC0 data (ara3d-data npm package): loading, shaping and garment fitting."""

import gzip, json, os
import numpy as np

A = os.environ.get("SVS_HUMAN_DATA", "data/ara3d-data/assets")


def pack(path):
    d = gzip.decompress(open(os.path.join(A, path), "rb").read())
    n = int.from_bytes(d[4:8], "little")
    h = json.loads(d[8 : 8 + n])
    base = 8 + n
    out = {"meta": h["meta"]}
    for a in h["arrays"]:
        t = np.dtype(a["type"].replace("Array", "").lower().replace("uint8clamped", "uint8"))
        out[a["name"]] = np.frombuffer(d, t, a["length"], base + a["offset"]).copy()
    return out


class Targets:
    def __init__(self):
        self.cache = {}

    def get(self, name):
        if name in self.cache:
            return self.cache[name]
        f = "web/targets/expression-units.pack" if name.startswith("expression/") else "web/targets/" + name.replace("/", "_") + ".pack"
        p = pack(f)
        for k, (o, n, s) in p["meta"]["targets"].items():
            sl = slice(o, o + n)
            idx = np.cumsum(p["idx"][sl].astype(np.int64))
            d = (
                np.stack(
                    [(p[c + "lo"][sl].astype(np.uint16) | (p[c + "hi"][sl].astype(np.uint16) << 8)).astype(np.int16) for c in "xyz"], 1
                )
                .astype(np.int64)
                .cumsum(0)
                .astype(np.int16)
                * s
            )
            self.cache[k] = (idx, d)
        return self.cache[name]


def components(p):
    """Labels every vertex of a packed mesh with the connected piece it belongs to."""
    parent = np.arange(p["meta"]["vertexCount"])
    verts = p["faceVerts"].astype(int)
    ends = np.cumsum(p["faceSizes"].astype(int))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for face in np.split(verts, ends[:-1]):
        root = find(face[0])
        for k in face[1:]:
            parent[find(k)] = root
    return np.array([find(i) for i in range(len(parent))])
