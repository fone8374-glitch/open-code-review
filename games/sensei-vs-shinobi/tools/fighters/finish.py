# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 alibaba/open-code-review Contributors
"""Last touches on the packed fighters: the tie blade meets its knot, the ears stay under the hood."""

import json, base64, io
import numpy as np
from PIL import Image

smooth = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
for who in ("sensei", "shinobi"):
    d = json.load(open("out/%s/fighter.json" % who))
    P = (np.frombuffer(base64.b64decode(d["pos"]), np.int16).reshape(-1, 3) / d["q"]).copy()
    uv = np.frombuffer(base64.b64decode(d["uv"]), np.uint16).reshape(-1, 2) / 65535
    im = np.asarray(Image.open(io.BytesIO(base64.b64decode(d["tex"]["map"].split(",")[1]))).convert("RGB")).astype(int)
    n = im.shape[0]
    c = im[np.clip(((1 - uv[:, 1]) * n).astype(int), 0, n - 1), np.clip((uv[:, 0] * n).astype(int), 0, n - 1)]
    x, y, z = P.T
    if who == "sensei":
        m = (c[:, 0] > 90) & (c[:, 1] < 70) & (np.abs(x) < 0.32) & (z > 0.9) & (y > 4.7) & (y < 5.36)
        t = smooth(4.7, 5.15, y) * m
        P[:, 1] += 0.5 * t
        P[:, 2] += (1.10 - z) * t * (y > 4.95)
    else:
        m = (c[:, 0] > 150) & (c[:, 1] > 100) & (y > 6) & (y < 8.4) & (np.abs(x) > 0.55) & (z < 0.62)
        P[m, 0] *= 0.8
    print(who, int(m.sum()))
    d["pos"] = base64.b64encode(np.round(P * d["q"]).astype(np.int16).tobytes()).decode()
    json.dump(d, open("out/%s/final.json" % who, "w"))
