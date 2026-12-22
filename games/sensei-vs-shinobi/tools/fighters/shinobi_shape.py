# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 alibaba/open-code-review Contributors
import sys

sys.path.insert(0, ".")
from kit import *
from figure import reset, studio, shot


def shape():
    s = {
        M + "asian-male-young": 0.8,
        M + "caucasian-male-young": 0.2,
        M + "universal-male-young-maxmuscle-averageweight": 0.35,
        M + "universal-male-young-averagemuscle-averageweight": 0.25,
        M + "universal-male-young-averagemuscle-minweight": 0.4,
        M + "proportions/male-young-maxmuscle-averageweight-idealproportions": 0.7,
    }
    s.update({"torso/torso-vshape-incr": 0.3, "eyebrows/eyebrows-angle-down": 0.5, "eyebrows/eyebrows-trans-down": 0.2})
    return s
