# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 alibaba/open-code-review Contributors
"""Reads the bare CMU skeleton clips (GLB) into per-frame joint matrices."""

import json, os, struct, numpy as np

MD = os.environ.get("SVS_MOCAP_DATA", "data/mocap") + "/"
CT = {5126: np.float32, 5123: np.uint16, 5122: np.int16, 5121: np.uint8, 5125: np.uint32, 5120: np.int8}
NC = {"SCALAR": 1, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def q2m(q):
    x, y, z, w = np.moveaxis(q, -1, 0)
    return np.stack(
        [
            np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
            np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
            np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
        ],
        -2,
    )


class Clip:
    def __init__(s, name):
        b = open(MD + name + ".glb", "rb").read()
        n = struct.unpack("<I", b[12:16])[0]
        g = json.loads(b[20 : 20 + n])
        bin_ = b[28 + n :]

        def acc(i):
            a = g["accessors"][i]
            v = g["bufferViews"][a["bufferView"]]
            d = (
                np.frombuffer(bin_, CT[a["componentType"]], a["count"] * NC[a["type"]], v.get("byteOffset", 0) + a.get("byteOffset", 0))
                .reshape(a["count"], -1)
                .astype(np.float64)
            )
            if a.get("normalized"):
                d = d / np.iinfo(CT[a["componentType"]]).max
            return d

        N = g["nodes"]
        s.names = [x.get("name") for x in N]
        par = [-1] * len(N)
        for i, x in enumerate(N):
            for c in x.get("children", []):
                par[c] = i
        s.par = par
        an = g["animations"][0]
        T = max(acc(a["input"])[-1, 0] for a in an["samplers"])
        s.n = int(round(T * 60)) + 1
        t = np.arange(s.n) / 60
        tr = [np.tile(np.array(x.get("translation", [0, 0, 0]), float), (s.n, 1)) for x in N]
        ro = [np.tile(np.array(x.get("rotation", [0, 0, 0, 1]), float), (s.n, 1)) for x in N]
        s.rest_t = [np.array(x.get("translation", [0, 0, 0]), float) for x in N]
        s.rest_r = [np.array(x.get("rotation", [0, 0, 0, 1]), float) for x in N]
        s.scale = [x.get("scale") for x in N]
        for c in an["channels"]:
            sm = an["samplers"][c["sampler"]]
            ti = acc(sm["input"])[:, 0]
            v = acc(sm["output"])
            k = c["target"]["node"]
            p = c["target"]["path"]
            if p == "rotation":
                for i in range(1, len(v)):
                    if v[i] @ v[i - 1] < 0:
                        v[i] *= -1
            w = np.stack([np.interp(t, ti, v[:, j]) for j in range(v.shape[1])], 1)
            if p == "rotation":
                ro[k] = w / np.linalg.norm(w, axis=1, keepdims=True)
            elif p == "translation":
                tr[k] = w
        s.R = [None] * len(N)
        s.P = [None] * len(N)
        s.L = ro
        s.Tr = tr
        order = []

        def vis(i):
            order.append(i)
            [vis(c) for c in N[i].get("children", [])]

        for i in range(len(N)):
            if par[i] < 0:
                vis(i)
        for i in order:
            m = q2m(ro[i])
            if par[i] < 0:
                s.R[i] = m
                s.P[i] = tr[i]
            else:
                s.R[i] = s.R[par[i]] @ m
                s.P[i] = s.P[par[i]] + np.einsum("nij,nj->ni", s.R[par[i]], tr[i])
        s.id = {n: i for i, n in enumerate(s.names)}

    def pos(s, n):
        return s.P[s.id[n]]

    def rot(s, n):
        return s.R[s.id[n]]
