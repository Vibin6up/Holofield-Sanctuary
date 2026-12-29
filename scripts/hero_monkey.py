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


def tuft_texture(paint, color, name="fans"):
    """A tapered comb of sub-millimetre hairs, with uneven tips and dark roots."""
    import bpy
    import numpy as np

    mat = paint.mat(name, color, rough=0.78)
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
    if name != "fans":
        # Agouti guard hairs have a pale subterminal band and a dark point.
        # Vary the length, location of the band, and pigment per follicle.
        strand = (x + 0.013 * np.sin(8 * y + 13 * x) + 0.014 * np.sin(y * 5 + x * 6)) * 21
        i = np.floor(strand).astype(int)
        t = y / rng.uniform(0.53, 1.03, 97)[i]
        band = np.exp(-(((t - rng.uniform(0.48, 0.83, 97)[i]) / 0.17) ** 2))
        pigment = rng.uniform(0.17, 1.8, 97)[i] * (0.51 + 0.44 * t + 1.28 * band)
        rgba[:, :, :3] = np.sqrt(pigment[:, :, None] * color) * 0.58
        rgba[:, :, 3] = (
            np.sin(x * 3.14159) ** 0.68
            * np.clip((1 - t) * 4, 0, 1)
            * np.clip(1.18 - 3.3 * abs(strand - i - 0.5) - 0.3 * t, 0, 1)
        )
    im = bpy.data.images.new(mat.name, 512, 512, alpha=True)
    im.pixels.foreach_set(rgba.ravel())
    im.filepath_raw = str(paint.path / (mat.name + ".png"))
    im.file_format = "PNG"
    im.save()
    tree = mat.node_tree
    tex = tree.nodes.new("ShaderNodeTexImage")
    tex.image = im
    bsdf = tree.nodes.get("Principled BSDF")
    bsdf.inputs["Specular IOR Level"].default_value = 0.105
    tree.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    tree.links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
    return mat


def build(arm, var, paint):
    mat = paint.mat
    idx = ["momo", "pip", "kiki", "luna"].index(var.name)
    rng = Random(31 + idx)
    paint.belly = [(0.38, 0.29, 0.22), (0.43, 0.42, 0.39), (0.426, 0.31, 0.198), (0.35, 0.27, 0.22)][idx]
    paint.light = tuple(0.71 * v + 0.103 for v in var.tail_band_light)
    paint.star = [0.047, 0.035, 0.041, 0.043][idx]
    tone = [(0.193, 0.142, 0.114), (0.155, 0.173, 0.19), (0.242, 0.169, 0.099), (0.144, 0.094, 0.071)][
        idx
    ]
    coat = mat("mantle", tone, "coat", 1024)
    limb = mat("agouti", tuple(0.69 * v + 0.022 for v in tone), "agouti", 512)
    rings = mat("bands", var.tail_band_dark, "tail", 512)
    ivory = tuft_texture(paint, var.tuft_rgb)
    smoke = mat(
        "mask",
        [(0.080, 0.055, 0.039), (0.060, 0.056, 0.052), (0.109, 0.061, 0.032), (0.109, 0.082, 0.063)][
            idx
        ],
        "face",
        512,
    )
    charcoal = tuft_texture(
        paint,
        tuple(
            0.98 * c
            for c in smoke.node_tree.nodes.get("Principled BSDF").inputs["Base Color"].default_value[:3]
        ),
        "ruff",
    )
    silver = tuft_texture(paint, tuple(0.52 * c + 0.028 for c in tone), "guard")
    buff = tuft_texture(paint, tuple(0.50 * c for c in paint.belly), "whisker")
    skin = mat("skin", [0.158, 0.084, 0.057], "skin")
    muzzle = mat("muzzle", [0.132, 0.078, 0.062], "skin", rough=0.51)
    nose = mat("nose", [0.155, 0.094, 0.083], "skin", rough=0.4)
    line = mat("rim", [0.006, 0.002, 0.001])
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
        (305, 14, 47, 41, blend("chest", "neck", 0.25)),
        (316, 17, 43, 38, "neck"),
        (335, 21, 39, 32, blend("neck", "head", 0.5)),
        (355, 24, 23, 20, "head"),
    ]

    # Vary chest breadth, waist and rump without moving the bind pivots.
    def shape(z):
        return (
            [8, 5, 7, 9][idx] * exp(-(((z - 286) / 39) ** 2))
            + [4, 1, 3, 5][idx] * exp(-(((z - 150) / 32) ** 2))
            + [2, -1, 1, 4][idx] * exp(-(((z - 209) / 45) ** 2))
        )

    spec = [(z, y, r + shape(z) + 6, d + 0.68 * shape(z) + 10, w) for z, y, r, d, w in spec]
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
        (343, 37, 39, 40),
        (349, 37, 43, 41),
        (355, 37, 47, 44),
        (361, 34, 49, 45),
        (366, 32, 49, 43),
        (371, 31, 48, 42),
        (376, 30, 47, 42),
        (381, 30, 46, 43),
        (386, 30, 45, 44),
        (391, 29, 44, 43),
        (397, 28, 44, 42),
        (402, 27, 42, 39),
        (406, 26, 37, 35),
        (412, 25, 31, 30),
        (415, 24, 21, 22),
        (416, 24, 9, 9),
    ]

    def sculpt(k, angle, q):
        cheek = exp(-(((q.z - 353) / 16) ** 2))
        q.x *= (
            1
            + cheek * [0.037, -0.035, 0.018, 0.153][idx]
            + [0, -0.052, 0.018, 0.044][idx] * exp(-(((q.z - 396) / 16) ** 2))
        )
        # Continuous facial planes under the nostrils and beneath the lips.
        if q.y > 50 and k < 7:
            q.y += [5.8, 6.6, 5.2, 2.9][idx] * exp(-((q.x / 19) ** 2)) * cheek
            q.y += 1.4 * exp(-(((abs(q.x) - 24) / 11) ** 2)) * cheek
        if q.y > 48:
            # Canine fossae, curved supraorbital shelf and a slight bridge.
            q.y += 3.9 * exp(-(((abs(q.x) - 17) / 16) ** 2) - ((q.z - 388) / 5) ** 2)
            q.y += 2.2 * exp(-((q.x / 10) ** 2) - ((q.z - 370) / 10) ** 2)
            q.y -= 2 * exp(-(((abs(q.x) - 20) / 9) ** 2) - ((q.z - 357) / 6) ** 2)
        q.z += [0, -3, 2, -1][idx] * clamp((q.z - 391) / 18)
        return q

    face = h.loft(
        [((0, y, z), r, d, "head") for z, y, r, d in profile],
        32,
        smoke,
        warp=sculpt,
        holes={k: [12, 13, 14, 15, 16, 17, 18, 19] for k in range(6, 10)},
    )

    # Use the same falloff for the chin and its guard hairs. Static
    # chin hair would cross the oral cavity when the mandible opens.
    def chin_weight(p):
        return blend(
            "head",
            "jaw",
            clamp((351 - p.z) / 8) * clamp((p.y - 40) / 20) * (0.47 + 0.51 * clamp((p.z - 332) / 15)),
        )

    for i, p in enumerate(h.v):
        if p.z < 351 and p.y > 40:
            h.w[i] = chin_weight(p)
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
            # Interpolate a small patch at each limb base instead of
            # squeezing a whole limb texture into the join.
            start = len(m.uv)
            attach(m, opening(body, j, root - 1, 2, 2), r[0], material)
            for i in range(start, len(m.uv)):
                u, v = m.uv[i]
                m.uv[i] = (u * 0.27, v * 0.11)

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
            [(13, 10, 0), (10.5, 7.7, 0), (9.5, 6.45, 0), (8.88, 5.91, -0.12), (8.45, 5.58, -1.6)]
        ):
            loop = []
            for k in range(16):
                t = TAU * k / 16
                x = rx * cos(t)
                z = (
                    rz
                    * sin(t)
                    * (1 - 0.19 * (x / rx) ** 2)
                    * (1 - [0.02, -0.07, 0.07, -0.03][idx] * max(0, sin(t)))
                    + s * 0.088 * x
                )
                if z > 0:
                    z *= 1 - [0.025, 0.055, 0.075, 0.095, 0.11][j]
                    z -= 0.26 * sin(t) ** 3
                y = 68 + sqrt(max(0, 9.5**2 - x * x - z * z)) + [0.81, 1.94, 1.55, 1.05, 0][j] + d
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
        length = [1, 0.97, 1.03, 0.91][idx]
        # Quadratic locks with independently weighted roots and tips.
        for j in range(113):
            a = rng.uniform(-1.22, 1.19)
            reach = length * rng.uniform(23, 38)
            p = Vector((s * rng.uniform(37, 45), rng.uniform(11, 38), rng.uniform(365, 386)))
            q = Vector(
                (
                    s * (43 + reach * cos(a)),
                    p.y + rng.uniform(-38, 7),
                    374 + reach * sin(a) - [9, 7, 13, 5][idx],
                )
            )
            arc = Vector((s * rng.uniform(1, 6), rng.uniform(-1, 6), rng.uniform(3, 10)))
            tangent = Vector((-s * sin(a), rng.uniform(-1.35, 1.35), cos(a)))
            thickness = rng.uniform(3.6, 7.7) if j < 76 else rng.uniform(0.35, 1.3)
            last = None
            for t, f in ((0, 0.78), (0.25, 1), (0.5, 0.94), (0.75, 0.65), (1, 0.19)):
                center = p.lerp(q, t) + arc * (4 * t * (1 - t))
                w = blend(ear, tuft, 0.14 + 0.84 * t)
                ring = [h.point(center + tangent * (sgn * f * thickness), w, "lock") for sgn in (-1, 1)]
                if last:
                    h.face([*last, *ring[::-1]], ivory, [(0, t - 0.25), (1, t - 0.25), (1, t), (0, t)])
                last = ring

    def lock(surf, root, normal, flow, width, material, weights):
        # Two segments lift the fibres away from the skin then drape the tips.
        tangent = normal.cross(flow).normalized() * width
        prev = None
        for t, f, lift in (
            (0, 0.86, -1.4),
            (0.5, 0.79, 0.083 * flow.length),
            (1, 0.32, 0.225 * flow.length),
        ):
            c = root + flow * t + normal * lift
            row = [surf.point(c + tangent * f * k, weights, "lock") for k in (-1, 1)]
            if prev:
                surf.face([*prev, *row[::-1]], material, [(0, t - 0.5), (1, t - 0.5), (1, t), (0, t)])
            prev = row

    # Root each lock on the actual interpolated skull, clear of the eyes.
    for j in range(450):
        k = rng.randrange(1, 17)
        col = rng.randrange(32)
        if abs(col + 0.5 - 16) < (4 if 5 <= k <= 10 else 2.2 if 3 <= k < 5 else 1.5 if k < 13 else 0):
            continue
        t = rng.random()

        def sample(row):
            return h.v[face[row][col]].lerp(h.v[face[row][(col + 1) % 32]], t)

        root = sample(k).lerp(sample(k + 1), rng.random())
        normal = (root - Vector((0, 31, 372))).normalized()
        direction = Vector((root.x * 0.018, -1, -0.92 if k < 12 else 0.18))
        flow = (direction - normal * direction.dot(normal)).normalized() * rng.uniform(8, 19)
        lock(
            h,
            root,
            normal,
            flow,
            rng.uniform(2, 5),
            buff if k < 4 and j % 2 == 0 else charcoal,
            chin_weight(root),
        )

    # Tapered stray hairs along the jaw, brows and crown.
    for j in range(354):
        a = rng.uniform(-1.48, 1.48)
        k = rng.choice([1, 2, 3, 4, 11, 12, 13, 14, 15, 16])
        if k in (3, 4) and abs(a) < 0.40:
            continue
        z, y, r, d = profile[k]
        root = Vector((sin(a) * r, y + d * cos(a), z))
        root = sculpt(k, a, root)
        n = Vector((sin(a), cos(a), 0.7 if k > 10 else -0.3)).normalized()
        tangent = Vector((cos(a), -sin(a), 0))
        flow = tangent * rng.uniform(2, 7) * (1 if a > 0 else -1) + Vector(
            (0, -1, rng.uniform(2, 7) if k > 10 else -rng.uniform(3, 9))
        )
        h.face(
            [
                h.point(pt, chin_weight(root), "lock")
                for pt in (root - n, root - n + tangent * 0.45, root + flow + n * 1.7)
            ],
            smoke,
        )
    for j in range(81):
        k = rng.choice([0, 1, 2])
        col = rng.randrange(13, 19)
        root = h.v[face[k][col]].lerp(h.v[face[k][col + 1]], rng.random())
        lock(
            h,
            root,
            Vector((0, 0.82, -0.57)),
            Vector((root.x * 0.28, 1.5, -rng.uniform(4.1, 12.6))),
            rng.uniform(0.65, 1.55),
            buff if j % 4 == 0 else charcoal,
            chin_weight(root),
        )
    # Sparse pale muzzle hairs, fanning out along the cheek plane.
    for j in range(96):
        s = rng.choice([-1, 1])
        k = rng.choice([2, 3, 4, 5])
        col = rng.choice([17, 18])
        p = h.v[face[k][col]].lerp(h.v[face[k][col + 1]], rng.random())
        p.x *= s
        p.z += rng.uniform(-1.9, 1.9)
        d = Vector((s * rng.uniform(3, 9), rng.uniform(-1, 2), rng.uniform(-4, 1)))
        h.face([h.point(v, chin_weight(p), "lock") for v in (p, p + Vector((0, 0, 0.27)), p + d)], skin)

    # Fit lip rolls and oral fissure to the sculpted cheek surface.
    def front(x, k):
        row = [h.v[i] for i in face[k][16:21]]
        for a, b in zip(row, row[1:]):
            if b.x >= abs(x):
                return a.y + (b.y - a.y) * (abs(x) - a.x) / (b.x - a.x)
        raise ValueError(x)

    muzzle.node_tree.nodes.get("Principled BSDF").inputs["Specular IOR Level"].default_value = 0.16
    # The inner lips part with the jaw but meet at the commissures.
    # Keep the dark recessed lining separate from the glossy outer rim.
    lining = mat("oral", (0.006, 0.001, 0.001), rough=0.94)
    tongue = mat("tongue", (0.073, 0.014, 0.016), rough=0.69)
    for material in (lining, tongue):
        material.node_tree.nodes.get("Principled BSDF").inputs[
            "Specular IOR Level"
        ].default_value = 0.055
    # Height, projection and jaw influence at the center of each band.
    bands = [
        (-3.55, -3.95, 0.98),
        (-1.15, 0.65, 0.97),
        (-0.52, 0.73, 0.96),
        (-0.36, -0.18, 0.9),
        (-0.21, -0.65, 0.765),
        (0, -0.66, 0.47),
        (0.32, -0.4, 0.085),
        (0.45, 0.34, 0.035),
        (1.12, 0.65, 0.025),
        (2.45, -1.1, 0.015),
    ]
    previous = None
    for j in range(-8, 9):
        x = 15 * sin(j * TAU / 32)
        f = 1 - (x / 15.08) ** 2
        strip = []
        for dz, depth, weight in bands:
            z = 351 + 0.004 * x * x - 0.23 * exp(-((x / 3.8) ** 2)) + dz * f
            y = front(x, 3) + (front(x, 4) - front(x, 3)) * ((z - 349) / 6)
            jaw = 0.215 + (weight - 0.215) * f**0.58
            strip.append(h.point((x, y + depth * f + 0.21, z), blend("head", "jaw", jaw)))
        if previous:
            for i in range(len(strip) - 1):
                material = tongue if i == 3 and -3 < j <= 3 else lining if 2 <= i <= 6 else muzzle
                h.face([previous[i], previous[i + 1], strip[i + 1], strip[i]], material)
        previous = strip
    # Let the chin follow the lower lip. Recess the cheek surface so it
    # cannot come through the lining when the mandible rotates.
    for k in (3, 4):
        for i in face[k][14:19]:
            q = h.v[i]
            center = clamp(1 - (q.x / 16.5) ** 2)
            q.y -= (3.45 if k == 3 else 1.9) * center
            if k == 3:
                h.w[i] = blend("head", "jaw", 0.25 + 0.72 * center)
    base = front(0, 5)
    h.loft(
        [
            ((0, base - 0.25, z), a, b, "head")
            for z, a, b in [(357.6, 2.1, 1), (359.8, 7, 3.4), (362, 8.4, 3.55), (366, 5, 1.5)]
        ],
        16,
        nose,
    )
    for s in (-1, 1):
        h.spindle(
            (s * 1.3, base + 4.05, 359.8), (s * 6, base + 3.68, 362.4), 1.29, 1.38, line, "head", 6
        )
    # Flatten the heel and ball at the sole plane in the canonical rest pose.
    for i, v in enumerate(m.v):
        if any(k.startswith("foot_") for k in m.w[i]) and v.y < 38 and v.z < 4:
            v.z = max(0, v.z - 1.65)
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
            if v.y < 2:
                dorsal = clamp((2 - v.y) / 31)
                v.y -= dorsal * 6 * exp(-(((v.z - 326) / 24) ** 2))
                if v.z < 341:
                    weight = clamp((v.z - 283) / 62)
                    m.w[i] = blend("chest", "neck", weight)
    # Dark gorget, grizzled saddle, pale flecking on forelimbs and haunches.
    for j in range(709):
        k = rng.randrange(2, 14) if j < 604 else rng.randrange(10, 14)
        a = rng.uniform(0, TAU)
        u = a * 16 / TAU

        def interp(row):
            ring = body[row]
            return m.v[ring[int(u)]].lerp(m.v[ring[(int(u) + 1) % 16]], u % 1)

        root = interp(k).lerp(interp(k + 1), rng.random())
        n = Vector((-sin(a), -cos(a), 0))
        d = Vector((cos(a), -sin(a), 0)) * rng.uniform(-7, 7)
        flow = d + Vector((0, 0, -rng.uniform(10, 32)))
        material = charcoal if k >= 10 or (k >= 8 and j % 3) else silver if j % 4 else buff
        if k >= 10:
            w = blend("chest", "neck", (root.z - 277) / 52)
        elif k >= 7:
            w = blend("spine_02", "chest", (root.z - 238) / 40)
        elif k >= 5:
            w = blend("spine_01", "spine_02", (root.z - 195) / 46)
        else:
            w = blend("pelvis", "spine_01", (root.z - 160) / 35)
        width = rng.uniform(2.1, 6.2)
        if n.y > 0.34:
            # A finer, flatter lay on the chest with staggered tips.
            width *= 0.61
            flow *= 0.76 + 0.19 * sin(a * 31 + root.z)
            if k < 9:
                material = buff if j % 2 else silver
        lock(m, root, n, flow, width, material, w)
    for j in range(286):
        s = rng.choice([-1, 1])
        side = "_R" if s > 0 else "_L"
        a = rng.uniform(0, TAU)
        t = rng.random()
        if j < 156:
            n = Vector((s * 0.76 * sin(a), cos(a), 0.57 * sin(a)))
            root = Vector((s * (52 + 28 * t), 13 + 8 * t, 290 - 41 * t)) + n * (22 - 6 * t)
            flow = Vector((s * 7, 1, -rng.uniform(10, 19)))
            w = blend("clavicle" + side, "upperarm" + side, 0.55 + t)
        elif j < 240:
            n = Vector((s * sin(a), cos(a), 0))
            root = Vector((s * (39 + 5 * t), 7 + 12 * t, 134 - 40 * t)) + n * (26 - 5 * t)
            flow = Vector((s * 3, 3, -rng.uniform(10, 20)))
            w = blend("pelvis", "thigh" + side, 0.71 + t)
        else:
            n = Vector((sin(a), 0, cos(a)))
            root = Vector((0, -35, 140)) + n * 17
            flow = Vector((0, -23, -5))
            w = blend("pelvis", "tail_01", 0.74)
        lock(
            m,
            root,
            n,
            flow,
            rng.uniform(3, 6),
            charcoal if j < 156 and t < 0.39 or j % 4 == 0 else silver,
            w,
        )
    # Break the top edge of the arm with fine mantle hair.
    for side in (-1, 1):
        for _ in range(21):
            a = rng.uniform(-1.28, 1.28)
            n = Vector((side * cos(a), sin(a), 0.27)).normalized()
            root = Vector((side * 44, 12, 293)) + n * 18
            lock(
                m,
                root,
                n,
                Vector((side * 11, rng.uniform(-4, 4), -rng.uniform(10, 23))),
                4.6,
                charcoal,
                blend("chest", "upperarm_" + ("L" if side < 0 else "R"), 0.49),
            )
    m.finish("Marmoset_" + var.name + "_Body", arm, var.scale)
    h.finish("head_mesh", arm, var.scale, lambda p, t: facial_offsets(p, t, False))
    eyes(
        arm,
        MARMOSET_BONES,
        var.scale,
        paint,
        tuple(
            (0.78 * v + 0.22 * warm) * [0.32, 0.295, 0.59, 0.52][idx]
            for v, warm in zip(var.iris_rgb, (0.62, 0.295, 0.10))
        ),
    )
