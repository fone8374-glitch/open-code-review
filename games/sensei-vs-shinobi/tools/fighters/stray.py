# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 alibaba/open-code-review Contributors
import json, base64, sys
import numpy as np


def fix(P, idx, lim=3.3):
    """Pull vertices that decimation flung behind the body back onto their neighbours."""
    bad = np.abs(P[:, 2]) > lim
    E = np.concatenate([idx[:, [0, 1]], idx[:, [1, 2]], idx[:, [2, 0]]])
    E = np.concatenate([E, E[:, ::-1]])
    n = int(bad.sum())
    while bad.any():
        m = bad[E[:, 0]] & ~bad[E[:, 1]]
        s = np.zeros_like(P)
        c = np.zeros(len(P))
        np.add.at(s, E[m, 0], P[E[m, 1]])
        np.add.at(c, E[m, 0], 1)
        g = c > 0
        if not g.any():
            break
        P[g] = s[g] / c[g][:, None]
        bad &= ~g
    return n
