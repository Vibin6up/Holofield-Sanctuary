# SPDX-License-Identifier: Apache-2.0
"""Callithrix jacchus. Profile coordinates in mm at Momo scale."""

from scripts.hero_surface import Surface, blend, clamp, digits, eyes, facial_offsets, TAU
from rigs.skeleton_schema import MARMOSET_BONES
from mathutils import Vector
from math import sin, cos, sqrt
from random import Random


def opening(rows, j, i, width, height):
    n = len(rows[0])
    indices = (
        [(j, i + k) for k in range(width)]
        + [(j + k, i + width) for k in range(height)]
        + [(j + height, i + width - k) for k in range(width)]
        + [(j + height - k, i) for k in range(height)]
    )
    return [rows[y][x % n] for y, x in indices]


def attach(m, hole, ring, mat):
    opts = [a[i:] + a[:i] for a in (ring, ring[::-1]) for i in range(len(ring))]
    m.join(
        hole,
        min(opts, key=lambda r: sum((m.v[a] - m.v[b]).length_squared for a, b in zip(hole, r))),
        mat,
    )


def build(arm, var, paint):
    rng = Random(31)
    mat = paint.mat
    idx = ["momo", "pip", "kiki", "luna"].index(var.name)
    paint.belly = [(0.38, 0.29, 0.22), (0.43, 0.42, 0.39), (0.59, 0.41, 0.23), (0.35, 0.27, 0.22)][idx]
    paint.light = var.tail_band_light
    paint.star = [0.078, 0.042, 0.059, 0.051][idx]
    tone = [(0.21, 0.14, 0.095), (0.155, 0.173, 0.19), (0.33, 0.19, 0.069), (0.12, 0.071, 0.047)][idx]
    coat = mat("mantle", tone, "coat", 1024)
    limb = mat("agouti", tuple(0.55 * v + 0.043 for v in tone), "agouti", 512)
    rings = mat("bands", var.tail_band_dark, "tail", 1024)
    ivory = mat("fans", var.tuft_rgb, "fur", 512)
    smoke = mat("mask", [0.084, 0.063, 0.05], "face", 512)
    silver = mat(
        "cheek",
        [(0.22, 0.16, 0.11), (0.33, 0.31, 0.28), (0.41, 0.27, 0.13), (0.30, 0.18, 0.13)][idx],
        "fur",
    )
    skin = mat("skin", [0.158, 0.084, 0.057], "skin")
    muzzle = mat("muzzle", [0.31, 0.165, 0.119], "skin")
    nose = mat("nose", [0.086, 0.037, 0.029], "skin", rough=0.4)
    line = mat("rim", [0.014, 0.007, 0.004])
    m = Surface()
    spec = [
        (119, 1, 14, 17, "pelvis"),
        (130, 0, 33, 31, "pelvis"),
        (144, 0, 42, 38, "pelvis"),
        (161, 0, 44, 39, "pelvis"),
        (179, 0, 42, 38, blend("pelvis", "spine_01", 0.5)),
        (195, 3, 40, 39, "spine_01"),
        (219, 4, 38, 37, blend("spine_01", "spine_02", 0.5)),
        (242, 6, 39, 38, "spine_02"),
        (262, 8, 42, 39, blend("spine_02", "chest", 0.5)),
        (274, 10, 50, 43, "chest"),
        (292, 12, 52, 44, "chest"),
        (305, 14, 47, 42, blend("chest", "neck", 0.25)),
        (316, 17, 42, 39, "neck"),
        (335, 21, 38, 35, blend("neck", "head", 0.5)),
        (348, 24, 26, 23, "head"),
    ]
    holes = {k: [3, 4, 11, 12] for k in (1, 2, 9, 10)}
    for k in (1, 2):
        holes[k] += [15, 0]
    body = m.loft([((0, y, z), r, h, w) for z, y, r, h, w in spec], 16, coat, holes=holes)
    tail = [b for b in MARMOSET_BONES if b.name.startswith("tail_")]
    rows = []
    for k, b in enumerate(tail):
        for j in range(5):
            t = j / 5
            r = 15 - (k + t) * 0.88
            w = (
                blend(tail[k - 1].name, b.name, 0.5 + t)
                if k and t < 0.5
                else blend(b.name, tail[min(k + 1, 6)].name, max(0, t - 0.5))
            )
            if k == 6:
                w = b.name
            rows.append((Vector(b.head).lerp(Vector(b.tail), t) * 1000, r, r, w))
    rows.extend([((0, -360, 136), 7, 7, "tail_07"), ((0, -365, 137), 3, 3, "tail_07")])
    tr = m.loft(rows, 8, rings, None, (False, True))
    attach(m, opening(body, 1, 15, 2, 2), tr[0], limb)
    h = Surface()
    profile = [
        (328, 27, 21, 21),
        (336, 33, 32, 31),
        (343, 36, 39, 37),
        (349, 37, 43, 41),
        (355, 36, 47, 43),
        (361, 34, 49, 42),
        (366, 32, 49, 41),
        (371, 31, 48, 42),
        (376, 30, 47, 42),
        (381, 30, 46, 43),
        (386, 30, 45, 44),
        (391, 29, 44, 43),
        (397, 28, 43, 40),
        (403, 27, 40, 37),
        (409, 26, 35, 33),
        (414, 25, 28, 27),
        (418, 24, 18, 18),
        (420, 24, 8, 8),
    ]
    face = h.loft(
        [((0, y, z), r, d, "head") for z, y, r, d in profile],
        32,
        smoke,
        holes={k: [12, 13, 14, 15, 16, 17, 18, 19] for k in range(6, 10)},
    )
    # Two adjacent four-cell socket patches meet at the nasal bridge.
    for i, p in enumerate(h.v):
        if p.z < 351 and p.y > 40:
            h.w[i] = blend("head", "jaw", clamp((351 - p.z) / 8) * clamp((p.y - 40) / 20))
    for s, side in [(-1, "L"), (1, "R")]:
        upper = "upperarm_" + side
        fore = "forearm_" + side
        hand = "hand_" + side
        thigh = "thigh_" + side
        shin = "shin_" + side
        foot = "foot_" + side
        root = 4 if s < 0 else 12

        def branch(data, j, material):
            r = m.loft(
                [((x * s, y, z), a, b, w) for x, y, z, a, b, w in data], 8, material, None, (False, True)
            )
            attach(m, opening(body, j, root - 1, 2, 2), r[0], material)

        branch(
            [
                (46, 13, 289, 19, 19, blend("clavicle_" + side, upper, 0.48)),
                (53, 14, 284, 20, 20, upper),
                (64, 17, 270, 18, 18, upper),
                (76, 21, 251, 14, 15, blend(upper, fore, 0.14)),
                (82, 22, 242, 14, 14, blend(upper, fore, 0.5)),
                (86, 28, 234, 14, 14, blend(upper, fore, 0.86)),
                (91, 39, 221, 15, 14, fore),
                (96, 50, 202, 11, 11, fore),
                (98, 56, 194, 10, 9, blend(fore, hand, 0.5)),
                (102, 65, 183, 12, 7, hand),
                (104, 73, 174, 11, 6, hand),
            ],
            9,
            limb,
        )
        branch(
            [
                (36, 3, 143, 21, 22, blend("pelvis", thigh, 0.64)),
                (40, 7, 132, 24, 25, thigh),
                (43, 14, 109, 22, 22, thigh),
                (44, 20, 93, 17, 18, blend(thigh, shin, 0.14)),
                (44, 22, 84, 16, 16, blend(thigh, shin, 0.5)),
                (43, 17, 75, 16, 16, blend(thigh, shin, 0.86)),
                (42, 7, 56, 18, 17, shin),
                (40, -3, 29, 12, 12, shin),
                (40, -6, 16, 11, 11, blend(shin, foot, 0.65)),
                (40, 0, 10, 12, 9, foot),
                (41, 15, 8, 13, 8, foot),
                (42, 36, 7, 13, 6, foot),
            ],
            1,
            limb,
        )
        digits(m, s, side, skin, nose)
        digits(m, s, side, skin, nose, foot=True)
        hole = opening(face, 6, 12 if s < 0 else 16, 4, 4)
        last = None
        for j, (rx, rz, d) in enumerate(
            [(13, 10, 0), (10.2, 7.9, 0), (9, 6.4, 0), (8.6, 5.35, -0.35), (8.4, 5.15, -2.3)]
        ):
            loop = []
            for k in range(16):
                t = TAU * k / 16
                x = rx * cos(t)
                z = rz * sin(t) + s * 0.073 * x
                y = 68 + sqrt(max(0, 9.5**2 - x * x - z * z)) + [1, 2, 1, 0.75, 0][j] + d
                loop.append(h.point((18 * s + x, y, 376 + z), "head", "lid"))
            if last is None:
                attach(h, hole, loop, skin)
            else:
                h.join(last, loop, line if j > 2 else skin)
            last = loop
        ear = "ear_" + side
        tuft = "tuft_" + side
        h.spindle((42 * s, 26, 353), (51 * s, 23, 397), 10, 10, skin, ear, 12)
        length = [1, 0.95, 1.03, 0.84][idx]
        for j in range(40):
            a = rng.uniform(-1.13, 1.28)
            r = rng.uniform(22, 34) * length
            start = (s * rng.uniform(39, 47), rng.uniform(21, 35), rng.uniform(368, 383))
            end = (s * (46 + r * cos(a)), rng.uniform(14, 42), 378 + r * sin(a) + idx % 3 * 2)
            h.spindle(
                start,
                end,
                rng.uniform(4, 7),
                rng.uniform(4, 7),
                ivory,
                blend(ear, tuft, 0.74),
                5,
                "lock",
            )
        for j in range(10):
            z = rng.uniform(349, 371)
            h.spindle(
                (s * 26, 61, z),
                (s * rng.uniform(40, 50), rng.uniform(36, 50), z - rng.uniform(6, 19)),
                5,
                5,
                silver,
                "head",
                5,
                "lock",
            )
        h.spindle((s * 6, 75, 386), (s * 32, 64, 385), 2.6, 2.8, silver, "head", 8, "brow")
        h.spindle((s * 1, 85, 362), (s * 6.6, 84, 360), 1.45, 1.6, line, "head", 8)
    h.loft(
        [
            ((0, y, z), a, b, w)
            for z, y, a, b, w in [
                (341, 68, 8, 7, "jaw"),
                (346, 71, 15, 10, "jaw"),
                (349, 72, 17, 11, "jaw"),
                (351, 72, 18, 10, blend("jaw", "head", 0.5)),
                (353, 71, 19, 12, "head"),
                (357, 70, 18, 13, "head"),
                (362, 69, 13, 12, "head"),
                (369, 65, 6, 10, "head"),
            ]
        ],
        20,
        muzzle,
    )
    h.loft(
        [((0, 81, z), a, b, "head") for z, a, b in [(357, 2, 2), (360, 7, 4), (363, 8, 4), (365, 4, 2)]],
        14,
        nose,
    )
    h.loft(
        [
            (
                (x, 82.6 - 0.019 * x * x, 351 + 0.005 * x * x),
                0.69 - 0.033 * abs(x),
                0.68 - 0.03 * abs(x),
                blend("jaw", "head", 0.5),
            )
            for x in range(-14, 15, 2)
        ],
        6,
        line,
        None,
    )
    # Fine tapered flyaways break the silhouette of each broad clump.
    for s in (-1, 1):
        side = "L" if s < 0 else "R"
        for j in range(185):
            a = rng.uniform(-1.08, 1.16)
            r = rng.uniform(24, 37) * length
            z = rng.uniform(369, 387)
            y = rng.uniform(26, 42)
            p = Vector((s * 46, y, z))
            q = Vector((s * (46 + r * cos(a)), y + rng.uniform(-8, 5), z + r * sin(a) - 6))
            w = blend("ear_" + side, "tuft_" + side, 0.74)
            tangent = Vector((-s * sin(a), 0, cos(a))) * rng.uniform(0.45, 1.75)
            mid = p.lerp(q, 0.54) + Vector((s * 6, 2, 8))
            pts = [
                h.point(v, w, "lock")
                for v in (p - tangent, p + tangent, mid + tangent * 0.6, mid - tangent * 0.6, q)
            ]
            h.face(pts[:4], ivory)
            h.face([pts[3], pts[2], pts[4]], ivory)
        for j in range(84):
            z = rng.uniform(344, 370)
            x = rng.uniform(23, 45)
            p = Vector((x * s, 35 + 41 * sqrt(1 - (x / 49) ** 2), z))
            q = p + Vector((s * rng.uniform(3, 10), -6, -rng.uniform(4, 11)))
            h.face(
                [h.point(v, "head", "lock") for v in (p, p + Vector((0, 0, 0.9)), q)],
                silver if j % 3 else smoke,
            )
    # Layered guard hairs falling over the collar and chest.
    for j in range(650):
        a = rng.uniform(0, TAU)
        z = rng.uniform(280, 348)
        r = 37 + 13 * clamp((339 - z) / 50)
        p = Vector(((r - 6) * sin(a), 15 + (r - 11) * cos(a), z))
        tangent = Vector((cos(a), -sin(a), 0)) * rng.uniform(0.38, 1.7)
        out = Vector((sin(a), cos(a), 0))
        q = (
            p
            + out * rng.uniform(9, 16)
            + tangent * rng.uniform(-6, 6)
            + Vector((0, 0, -rng.uniform(12, 32)))
        )
        w = blend("chest", "neck", clamp((z - 288) / 40))
        mid = p.lerp(q, 0.54) + out * 3
        pts = [
            m.point(v, w)
            for v in (p - tangent, p + tangent, mid + tangent * 0.53, mid - tangent * 0.53, q)
        ]
        tint = rng.choice([limb, limb, silver, limb, limb])
        m.face(pts[:4], tint)
        m.face([pts[3], pts[2], pts[4]], tint)
    for j in range(310):
        a = rng.uniform(0, TAU)
        z = rng.uniform(332, 356)
        r = 36 + (z - 332) * 0.37
        p = Vector(((r - 4) * sin(a), 32 + (r - 10) * cos(a), z))
        out = Vector((sin(a), cos(a), 0))
        q = p + out * rng.uniform(6, 12) + Vector((0, -4, -rng.uniform(6, 20)))
        h.face(
            [h.point(v, "head", "lock") for v in (p, p + Vector((cos(a), -sin(a), 0)) * 1.3, q)],
            limb if j % 4 else silver,
        )
    for j in range(350):
        z = rng.uniform(152, 278)
        a = rng.uniform(0, TAU)
        r = 40 + 3 * cos((z - 155) * 0.048)
        p = Vector(((r - 4) * sin(a), 6 + (r - 6) * cos(a), z))
        out = Vector((sin(a), cos(a), 0))
        q = p + out * rng.uniform(6, 10) + Vector((0, 0, -rng.uniform(9, 23)))
        w = (
            blend("spine_01", "spine_02", (z - 200) / 45)
            if z > 180
            else blend("pelvis", "spine_01", (z - 160) / 30)
        )
        if z > 240:
            w = blend("spine_02", "chest", (z - 240) / 38)
        m.face(
            [m.point(v, w) for v in (p, p + Vector((cos(a), -sin(a), 0)) * 1.3, q)],
            limb if j % 3 else silver,
        )
    m.finish("Marmoset_" + var.name + "_Body", arm, var.scale)
    h.finish("head_mesh", arm, var.scale, lambda p, t: facial_offsets(p, t, False))
    eyes(arm, MARMOSET_BONES, var.scale, paint, tuple(v * 0.54 for v in var.iris_rgb))
