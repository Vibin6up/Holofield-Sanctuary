# SPDX-License-Identifier: Apache-2.0
"""Callithrix jacchus. Profile coordinates in mm at Momo scale."""

from scripts.hero_surface import Surface, blend, clamp, digits, eyes, facial_offsets, TAU
from rigs.skeleton_schema import MARMOSET_BONES
from mathutils import Vector
from math import sin, cos, sqrt, exp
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


def tuft_texture(paint, color):
    """A tapered comb of sub-millimetre hairs, with uneven tips and dark roots."""
    import bpy
    import numpy as np

    mat = paint.mat("fans", color, rough=0.78)
    mat.surface_render_method = "DITHERED"
    rng = np.random.default_rng(713)
    y, x = np.mgrid[:512, :512].astype("f") / 512
    strand = ((x + 0.004 * np.sin(y * 15 + x * 17) + 0.01 * np.sin(5 * y)) * 97).clip(0, 96.99)
    i = strand.astype(int)
    opacity = np.clip((rng.uniform(0.71, 1.15, 97)[i] - y) * 11, 0, 1)
    opacity *= np.clip(14 * x * (1 - x), 0, 1) * np.clip(1.4 - 2.75 * abs(strand - i - 0.5), 0, 1)
    rgba = np.ones((512, 512, 4), dtype="f")
    rgba[:, :, :3] = np.asarray(color) * ((0.29 + 0.56 * y) * rng.uniform(0.67, 1.24, 97)[i])[:, :, None]
    rgba[:, :, 3] = opacity
    im = bpy.data.images.new(mat.name, 512, 512, alpha=True)
    im.pixels.foreach_set(rgba.ravel())
    im.filepath_raw = str(paint.path / (mat.name + ".png"))
    im.file_format = "PNG"
    im.save()
    tree = mat.node_tree
    tex = tree.nodes.new("ShaderNodeTexImage")
    tex.image = im
    bsdf = tree.nodes.get("Principled BSDF")
    tree.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    tree.links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
    return mat


def build(arm, var, paint):
    mat = paint.mat
    idx = ["momo", "pip", "kiki", "luna"].index(var.name)
    rng = Random(31 + idx)
    paint.belly = [(0.38, 0.29, 0.22), (0.43, 0.42, 0.39), (0.426, 0.31, 0.198), (0.35, 0.27, 0.22)][idx]
    paint.light = var.tail_band_light
    paint.star = [0.057, 0.032, 0.046, 0.035][idx]
    tone = [(0.21, 0.14, 0.095), (0.155, 0.173, 0.19), (0.33, 0.19, 0.069), (0.12, 0.071, 0.047)][idx]
    coat = mat("mantle", tone, "coat", 1024)
    limb = mat("agouti", tuple(0.55 * v + 0.043 for v in tone), "agouti", 512)
    rings = mat("bands", var.tail_band_dark, "tail", 512)
    ivory = tuft_texture(paint, var.tuft_rgb)
    smoke = mat(
        "mask",
        [(0.064, 0.043, 0.029), (0.060, 0.056, 0.052), (0.174, 0.093, 0.038), (0.112, 0.062, 0.035)][
            idx
        ],
        "face",
        512,
    )
    silver = mat(
        "cheek",
        [(0.148, 0.107, 0.064), (0.24, 0.221, 0.196), (0.209, 0.127, 0.071), (0.336, 0.239, 0.163)][idx],
        "fur",
    )
    skin = mat("skin", [0.158, 0.084, 0.057], "skin")
    muzzle = mat("muzzle", [0.135, 0.056, 0.038], "skin", rough=0.51)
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

    # Vary chest breadth, waist and rump without moving the bind pivots.
    def shape(z):
        return (
            [8, 5, 7, 9][idx] * exp(-(((z - 286) / 39) ** 2))
            + [4, 1, 3, 5][idx] * exp(-(((z - 150) / 32) ** 2))
            + [2, -1, 1, 4][idx] * exp(-(((z - 209) / 45) ** 2))
        )

    spec = [(z, y, r + shape(z), d + 0.68 * shape(z), w) for z, y, r, d, w in spec]
    holes = {k: [3, 4, 11, 12] for k in (1, 2, 9, 10)}
    for k in (1, 2):
        holes[k] += [15, 0]
    body = m.loft([((0, y, z), r, h, w) for z, y, r, h, w in spec], 16, coat, holes=holes)
    tail = [b for b in MARMOSET_BONES if b.name.startswith("tail_")]
    rows = []
    for k, b in enumerate(tail):
        for j in range(4):
            t = j / 4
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
    # Short, tapered terminal arc. Most of the curl is skeletal.
    for i, (p0, r, d, w) in enumerate(rows):
        v = i / (len(rows) - 1)
        off = Vector(([3, -8, 2, 6][idx] * sin(1.7 * v) * v, 0, [6, 1, 11, 8][idx] * v**5))
        rows[i] = (Vector(p0) + off, r + 0.8 * sin(v * 3), d, w)
    tr = m.loft(rows, 12, rings, None, (False, True))
    # Bridge the octagonal rump opening to twelve tail samples.
    from math import atan2

    origin = Vector(rows[0][0])

    def ordered(loop):
        return sorted(loop, key=lambda i: atan2(m.v[i].z - origin.z, m.v[i].x))

    a, b = ordered(opening(body, 1, 15, 2, 2)), ordered(tr[0])
    i = j = 0
    while i < len(a) or j < len(b):
        if (i + 1) * len(b) < (j + 1) * len(a):
            m.face([a[i % 8], a[(i + 1) % 8], b[j % 12]], limb)
            i += 1
        else:
            m.face([b[j % 12], b[(j + 1) % 12], a[i % 8]], limb)
            j += 1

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

    def sculpt(k, angle, q):
        cheek = exp(-(((q.z - 353) / 16) ** 2))
        q.x *= (
            1
            + cheek * [0.037, -0.035, 0.018, 0.125][idx]
            + [0, -0.052, 0.018, 0.044][idx] * exp(-(((q.z - 396) / 16) ** 2))
        )
        # Continuous facial planes under the nostrils and beneath the lips.
        if q.y > 50 and k < 7:
            q.y += [5.8, 6.6, 5.2, 2.9][idx] * exp(-((q.x / 19) ** 2)) * cheek
            q.y += 1.4 * exp(-(((abs(q.x) - 24) / 11) ** 2)) * cheek
        return q

    face = h.loft(
        [((0, y, z), r, d, "head") for z, y, r, d in profile],
        32,
        smoke,
        warp=sculpt,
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
                (49, 13, 289, 22, 22, blend("clavicle_" + side, upper, 0.48)),
                (57, 14, 284, 23, 22, upper),
                (66, 17, 270, 20, 20, upper),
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
                (36, 3, 143, 24, 25, blend("pelvis", thigh, 0.64)),
                (40, 7, 132, 27, 28, thigh),
                (43, 13, 109, 24, 25, thigh),
                (44, 18, 96, 20, 20, blend(thigh, shin, 0.22)),
                (44, 19, 84, 18, 18, blend(thigh, shin, 0.5)),
                (43, 15, 72, 17, 18, blend(thigh, shin, 0.78)),
                (42, 7, 56, 18, 17, shin),
                (40, -2, 32, 13, 13, shin),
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
        patch_start = len(h.faces)
        patch_uv = len(h.uv)
        uv = {face[k][j]: (j / 32, k / 17) for j in range(12, 21) for k in range(6, 11)}
        last = None
        for j, (rx, rz, d) in enumerate(
            [(13, 10, 0), (10.5, 7.7, 0), (9.35, 6.35, 0), (8.9, 5.6, -0.12), (8.5, 5.2, -1.6)]
        ):
            loop = []
            for k in range(16):
                t = TAU * k / 16
                x = rx * cos(t)
                z = rz * sin(t) * (1 - 0.065 * max(0, sin(t))) + s * 0.052 * x
                y = 68 + sqrt(max(0, 9.5**2 - x * x - z * z)) + [0.75, 2.0, 1.58, 1.06, 0][j] + d
                loop.append(h.point((18 * s + x, y, 376 + z), "head", "lid"))
            if last is None:
                attach(h, hole, loop, smoke)
            else:
                h.join(last, loop, line if j > 2 else smoke)
            last = loop
        # Project the socket interior into the same UV island as the cranium.
        for polygon in h.faces[patch_start:]:
            for i in polygon:
                v = h.v[i]
                h.uv[patch_uv] = uv.get(i, (0.5 + v.x / 265, 0.47 + (v.z - 376) / 85))
                patch_uv += 1
        ear = "ear_" + side
        tuft = "tuft_" + side
        h.spindle((42 * s, 23, 354), (48 * s, 24, 394), 8, 9, smoke, ear, 10, "lock")
        length = [1, 0.94, 1.03, 0.79][idx]
        # Quadratic locks with independently weighted roots and tips.
        for j in range(158):
            a = rng.uniform(-1.09, 1.18)
            reach = length * rng.uniform(24, 38)
            p = Vector((s * rng.uniform(37, 45), rng.uniform(18, 38), rng.uniform(365, 386)))
            q = Vector(
                (
                    s * (45 + reach * cos(a)),
                    p.y + rng.uniform(-12, 6),
                    374 + reach * sin(a) - [9, 7, 13, 5][idx],
                )
            )
            arc = Vector((s * rng.uniform(3, 9), rng.uniform(-1, 6), rng.uniform(5, 12)))
            tangent = Vector((-s * sin(a), rng.uniform(-0.55, 0.55), cos(a)))
            thickness = rng.uniform(2.8, 6.5) if j < 68 else rng.uniform(0.35, 1.3)
            last = None
            for t, f in ((0, 0.78), (0.25, 1), (0.5, 0.94), (0.75, 0.65), (1, 0.19)):
                center = p.lerp(q, t) + arc * (4 * t * (1 - t))
                w = blend(ear, tuft, 0.14 + 0.84 * t)
                ring = [h.point(center + tangent * (sgn * f * thickness), w, "lock") for sgn in (-1, 1)]
                if last:
                    h.face([*last, *ring[::-1]], ivory, [(0, t - 0.25), (1, t - 0.25), (1, t), (0, t)])
                last = ring
        # Feathered temple and cheek patches flow back from the mask.
        for j in range(207):
            z = rng.uniform(343, 395)
            x = rng.uniform(29 if z > 365 else 21, 43)
            y = 32 + 41 * sqrt(max(0, 1 - (x / 48) ** 2))
            root = Vector((x * s, y - 1, z))
            q = root + Vector((s * rng.uniform(5, 11), -rng.uniform(4, 11), -rng.uniform(4, 14)))
            h.face(
                [
                    h.point(v, "head", "lock")
                    for v in (root, root + Vector((0, 0, rng.uniform(0.35, 2))), q)
                ],
                silver if j % 6 == 0 else smoke,
            )
        for j in range(29):
            x = rng.uniform(6, 26)
            p = Vector((x * s, 30 + 44 * sqrt(1 - (x / 45) ** 2) + 1.0, 386.5 + rng.uniform(-0.6, 1.6)))
            h.face(
                [
                    h.point(v, "head", "brow")
                    for v in (p, p + Vector((0, 0, 0.54)), p + Vector((4 * s, -x * 0.12, -0.65)))
                ],
                smoke if j % 5 else silver,
            )
    # Short, tangential cheek guard hairs bridge the mask and temples.
    for side in (-1, 1):
        for j in range(330):
            k = rng.choice([2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])
            col = 16 + side * rng.choice(([2, 3, 4, 5, 6, 7] if k < 6 or k >= 10 else [4, 5, 6, 7]))
            root = h.v[face[k][col]].lerp(h.v[face[k][col + side]], rng.random())
            root = root.lerp(h.v[face[k + 1][col]], rng.random())
            q = root + Vector((side * rng.uniform(2, 6), rng.uniform(-3, 1), -rng.uniform(2, 7)))
            h.face(
                [
                    h.point(v, "head", "lock")
                    for v in (root, root + Vector((0, 0, rng.uniform(0.15, 0.51))), q)
                ],
                smoke if j % 8 else silver,
            )

    # Fit lip rolls and oral fissure to the sculpted cheek surface.
    def front(x, k):
        row = [h.v[i] for i in face[k][16:21]]
        for a, b in zip(row, row[1:]):
            if b.x >= abs(x):
                return a.y + (b.y - a.y) * (abs(x) - a.x) / (b.x - a.x)
        raise ValueError(x)

    # Shared vermilion edges avoid crossing tubes at the corners.
    previous = None
    for x in range(-15, 16):
        f = 1 - (x / 15.1) ** 2
        strip = []
        for dz, depth in [
            (-2.2, -0.24),
            (-1.1, 0.85),
            (-0.39, 0.63),
            (0.38, 0.62),
            (1.23, 0.94),
            (2, -0.35),
        ]:
            z = 351 + 0.003 * x * x + dz * f
            y = front(x, 3) + (front(x, 4) - front(x, 3)) * ((z - 349) / 6)
            strip.append(h.point((x, y + depth * f + 0.23, z), blend("head", "jaw", 0.5 - dz * 0.21)))
        if previous:
            for i in range(5):
                h.face(
                    [previous[i], previous[i + 1], strip[i + 1], strip[i]], line if i == 2 else muzzle
                )
        previous = strip
    base = front(0, 5)
    h.loft(
        [
            ((0, base + 0.08, z), a, b, "head")
            for z, a, b in [(357.6, 2, 1), (359.8, 6, 3.4), (362, 7.5, 3.55), (364, 4, 1.5)]
        ],
        16,
        nose,
    )
    for s in (-1, 1):
        h.spindle((s * 1.9, base + 3.25, 360), (s * 5.8, base + 2.8, 361.8), 0.88, 1, line, "head", 6)
    # Fair the surface through the shoulder girdle, hips and knee curves.
    # Avoid transmitting skin influences across the tail and paw boundaries.
    adj = [set() for _ in m.v]
    for face_ids in m.faces:
        for k, i in enumerate(face_ids):
            adj[i].update([face_ids[k - 1], face_ids[(k + 1) % len(face_ids)]])
    for _ in range(3):
        changed = {}
        for i, v in enumerate(m.v):
            if not adj[i] or v.y < -31 or v.z < 66 or (v.z < 206 and abs(v.x) > 81):
                continue
            if v.z > 255 or 70 < v.z < 160:
                changed[i] = v.lerp(sum((m.v[j] for j in adj[i]), Vector()) / len(adj[i]), 0.22)
        for i, v in changed.items():
            m.v[i] = v
    # Distribute neck flexion over the upper mantle. The back of the skull
    # pulls more on the nape than the lower surface of the chin.
    for row in body[9:]:
        for i in row:
            v = m.v[i]
            if 273 < v.z < 334:
                weight = clamp((v.z - 277) / 52)
                m.w[i] = blend("chest", "neck", weight * weight * (3 - 2 * weight))
    # Layered guard hairs falling over the collar and chest.
    for j in range(590):
        a = rng.uniform(0, TAU)
        z = rng.uniform(280, 348)
        r = 37 + 13 * clamp((339 - z) / 50) + shape(z)
        p = Vector(((r - 6) * sin(a), 15 + (r - 11) * cos(a), z))
        tangent = Vector((cos(a), -sin(a), 0)) * rng.uniform(0.18, 0.61)
        out = Vector((sin(a), cos(a), 0))
        q = (
            p
            + out * rng.uniform(9, 16)
            + tangent * rng.uniform(-2, 2)
            + Vector((0, 0, -rng.uniform(8, 18 if idx == 3 else 25)))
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
    for j in range(680):
        a = rng.uniform(0, TAU)
        z = rng.uniform(326, 363)
        r = 36 + (z - 332) * 0.37
        p = Vector(((r - 4) * sin(a), 32 + (r - 10) * cos(a), z))
        out = Vector((sin(a), cos(a), 0))
        q = p + out * rng.uniform(6, 12) + Vector((0, -4, -rng.uniform(6, 18)))
        h.face(
            [h.point(v, "head", "lock") for v in (p, p + Vector((cos(a), -sin(a), 0)) * 1.3, q)],
            limb if j % 4 else silver,
        )
    for j in range(690):
        z = rng.uniform(152, 278)
        a = rng.uniform(0, TAU)
        r = 40 + 3 * cos((z - 155) * 0.048) + shape(z)
        p = Vector(((r - 4) * sin(a), 6 + (r - 6) * cos(a), z))
        out = Vector((sin(a), cos(a), 0))
        q = p + out * rng.uniform(6, 10) + Vector((0, 0, -rng.uniform(6, 16)))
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
    # Guard hairs on upper limbs and the root break the coat boundary.
    for j in range(684):
        s = rng.choice([-1, 1])
        a = rng.uniform(0, TAU)
        if j < 492:
            t = rng.random()
            x = 52 + 28 * t
            y = 13 + 8 * t
            z = 290 - 41 * t
            n = Vector((s * 0.76 * sin(a), cos(a), 0.57 * sin(a)))
            p = Vector((s * x, y, z)) + n * (21 - 6 * t)
            q = p + n * rng.uniform(2, 5) + Vector((s * 6, 1, -rng.uniform(6, 15)))
            side = "_R" if s == 1 else "_L"
            w = blend("clavicle" + side, "upperarm" + side, 0.55 + t)
        else:
            p = Vector((17 * sin(a), rng.uniform(-39, -27), 140 + 17 * cos(a)))
            q = p + Vector((3 * sin(a), -rng.uniform(8, 22), -4 + 3 * cos(a)))
            w = blend("pelvis", "tail_01", 0.64)
        m.face([m.point(v, w) for v in (p, p + Vector((1, -0.6, 0.75)), q)], limb if j % 4 else silver)
    m.finish("Marmoset_" + var.name + "_Body", arm, var.scale)
    h.finish("head_mesh", arm, var.scale, lambda p, t: facial_offsets(p, t, False))
    eyes(
        arm,
        MARMOSET_BONES,
        var.scale,
        paint,
        tuple(v * [0.35, 0.35, 0.61, 0.67][idx] for v in var.iris_rgb),
    )
