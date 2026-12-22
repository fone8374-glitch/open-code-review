# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 alibaba/open-code-review Contributors
import sys

sys.path.insert(0, ".")
from parts import *
from figure import mesh, material, reset, studio, shot, image
import bpy


def shape():
    s = {
        M + "caucasian-male-young": 0.3,
        M + "caucasian-male-old": 0.35,
        M + "asian-male-young": 0.15,
        M + "asian-male-old": 0.2,
        M + "universal-male-young-maxmuscle-averageweight": 0.75,
        M + "universal-male-old-maxmuscle-averageweight": 0.15,
        M + "universal-male-young-maxmuscle-maxweight": 0.1,
        M + "proportions/male-young-maxmuscle-averageweight-idealproportions": 0.9,
    }
    for k, w in {
        "torso/torso-vshape-incr": 0.55,
        "torso/torso-muscle-pectoral-incr": 0.8,
        "torso/torso-muscle-dorsi-incr": 0.7,
        "torso/torso-scale-horiz-incr": 0.35,
        "stomach/stomach-tone-incr": 0.7,
        "neck/neck-scale-horiz-incr": 0.45,
        "neck/neck-scale-depth-incr": 0.4,
        "hip/hip-scale-horiz-decr": 0.2,
    }.items():
        s[k] = w
    for k, w in {
        "head/head-square": 0.35,
        "head/head-rectangular": 0.25,
        "head/head-age-incr": 0.35,
        "chin/chin-width-incr": 0.55,
        "chin/chin-bones-incr": 0.5,
        "chin/chin-prominent-incr": 0.35,
        "chin/chin-cleft-incr": 0.3,
        "eyebrows/eyebrows-trans-forward": 0.6,
        "eyebrows/eyebrows-angle-down": 0.45,
        "eyebrows/eyebrows-trans-down": 0.35,
        "nose/nose-hump-incr": 0.35,
        "nose/nose-scale-horiz-incr": 0.3,
        "mouth/mouth-angles-down": 0.35,
        "mouth/mouth-laugh-lines-in": 0.5,
        "forehead/forehead-nubian-decr": 0.2,
        "cheek/l-cheek-bones-incr": 0.5,
        "cheek/r-cheek-bones-incr": 0.5,
        "cheek/l-cheek-volume-decr": 0.35,
        "cheek/r-cheek-volume-decr": 0.35,
    }.items():
        s[k] = w
    for side in "lr":
        for k, w in {
            "upperarm-muscle-incr": 0.9,
            "upperarm-shoulder-muscle-incr": 0.25,
            "lowerarm-muscle-incr": 0.7,
            "upperleg-muscle-incr": 0.5,
            "lowerleg-muscle-incr": 0.4,
            "hand-scale-incr": 0.3,
            "upperarm-scale-depth-incr": 0.25,
        }.items():
            s["armslegs/%s-%s" % (side, k)] = w
    return s
