# SPDX-License-Identifier: Apache-2.0
"""Callithrix jacchus. Profile coordinates in mm at Momo scale."""

from scripts.hero_fur import tuft_texture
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
    ordered = min(opts, key=lambda r: sum((m.v[a] - m.v[b]).length_squared for a, b in zip(hole, r)))
    m.join(hole, ordered, mat)
    return ordered


def build(arm, var, paint):
    mat = paint.mat
    idx = ["momo", "pip", "kiki", "luna"].index(var.name)
    rng = Random(31 + idx)
    paint.belly = [(0.38, 0.29, 0.22), (0.43, 0.42, 0.39), (0.426, 0.31, 0.198), (0.35, 0.27, 0.22)][idx]
    paint.light = tuple(0.425 * v + 0.128 for v in var.tail_band_light)
    paint.star = [0.047, 0.035, 0.041, 0.043][idx]
    tone = [(0.193, 0.142, 0.114), (0.169, 0.17, 0.174), (0.242, 0.169, 0.099), (0.144, 0.094, 0.071)][
        idx
    ]
    coat = mat("mantle", tone, "coat", 1024)
    limb = mat("agouti", tuple(0.69 * v + 0.022 for v in tone), "agouti", 512)
    rings = mat("bands", tuple(0.76 * c + 0.043 for c in var.tail_band_dark), "tail", 512)
    ivory = tuft_texture(paint, var.tuft_rgb)
    smoke = mat(
        "mask",
        [(0.080, 0.055, 0.039), (0.073, 0.062, 0.054), (0.109, 0.061, 0.032), (0.109, 0.082, 0.063)][
            idx
        ],
        "face",
        1024,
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
    muzzle = mat("muzzle", [0.178, 0.112, 0.093], "skin", rough=0.51)
    nose = mat("nose", [0.155, 0.10, 0.092], "skin", rough=0.4)
    nose.node_tree.nodes.get("Principled BSDF").inputs["Specular IOR Level"].default_value = 0.27
    nose.node_tree.nodes.get("Principled BSDF").inputs["IOR"].default_value = 1.41
    line = mat("rim", [0.009, 0.005, 0.003], rough=0.54)
    waterline = mat("waterline", [0.096, 0.054, 0.038], rough=0.32)
    for material in (line, waterline):
        bs = material.node_tree.nodes.get("Principled BSDF")
        bs.inputs["IOR"].default_value = 1.27
        bs.inputs["Specular IOR Level"].default_value = 0.12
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
    # Maintain shoulder and pelvic sockets. Draw in the lumbar waist and nape.
    spec = [
        (
            z,
            y,
            r * (1 - 0.134 * exp(-(((z - 214) / 48) ** 2)) - 0.18 * clamp((z - 292) / 40)),
            d * (1 - 0.119 * exp(-(((z - 214) / 45) ** 2)) - 0.152 * clamp((z - 286) / 46)),
            w,
        )
        for z, y, r, d, w in spec
    ]
    holes = {k: [3, 4, 11, 12] for k in (1, 2, 9, 10)}
    for k in (1, 2):
        holes[k] += [15, 0]
    body = m.loft([((0, y, z), r, h, w) for z, y, r, h, w in spec], 16, coat, holes=holes)
    tail = [b for b in MARMOSET_BONES if b.name.startswith("tail_")]
    rows = []
    for k, b in enumerate(tail):
        for j in range(4):
            t = j / 4
            r = 14.45 - (k + t) * 1.04
            w = (
                blend(tail[k - 1].name, b.name, 0.5 + t)
                if k and t < 0.5
                else blend(b.name, tail[min(k + 1, 6)].name, max(0, t - 0.5))
            )
            if k == 6:
                w = b.name
            rows.append((Vector(b.head).lerp(Vector(b.tail), t) * 1000, r, r, w))
    rows.extend(
        [
            ((0, -360, 136), 7.5, 7.5, "tail_07"),
            ((0, -377, 140), 6.3, 6.3, "tail_07"),
            ((0, -395, 144), 2.6, 2.6, "tail_07"),
        ]
    )
    # Taper the distal brush past the final joint without moving the chain.
    for i, (p0, r, d, w) in enumerate(rows):
        v = i / (len(rows) - 1)
        off = Vector(
            (
                [3, -8, 2, 6][idx] * sin(1.7 * v) * v + 5 * sin(v * 8) * v**3,
                0,
                [13, 8, 17, 12][idx] * v**5,
            )
        )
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
        (328, 28, 17, 26),
        (336, 36, 25, 35),
        (343, 38, 32, 40),
        (349, 37, 39, 42),
        (355, 37, 44, 44),
        (361, 34, 46, 45),
        (366, 32, 47, 43),
        (371, 31, 47, 42),
        (376, 30, 47, 42),
        (381, 30, 46, 43),
        (386, 30, 45, 44),
        (391, 29, 43, 43),
        (397, 28, 40, 40),
        (402, 27, 36.5, 36.6),
        (406.5, 26, 32.1, 33),
        (411, 25, 26, 27),
        (414.6, 24, 18, 19),
        (416.7, 24, 8, 8),
    ]

    # Flatten the crown above the fixed eyes and keep a shorter lower jaw.
    profile = [
        (z - 0.29 * max(0, z - 386) + 0.24 * max(0, 347 - z), y - 2 * clamp((z - 386) / 22), r, d)
        for z, y, r, d in profile
    ]

    def sculpt(k, angle, q):
        cheek = exp(-(((q.z - 353) / 16) ** 2))
        q.x *= (
            1
            + cheek * [-0.026, -0.042, 0.006, 0.032][idx]
            + [0, -0.052, 0.018, 0.044][idx] * exp(-(((q.z - 396) / 16) ** 2))
        )
        # Preserve the 36 mm eye baseline. Narrow the lateral vault at the ears,
        # compress the occiput and project the muzzle beyond the brow plane.
        q.x *= 1 - 0.165 * (1 - 0.76 * clamp((q.y - 43) / 24) * clamp((q.z - 358) / 10))
        q.y += 0.22 * max(0, 32 - q.y)
        if q.y > 46:
            q.y += 3.35 * exp(-((q.x / 16) ** 2) - ((q.z - 356) / 10) ** 2)
        # Continuous facial planes under the nostrils and beneath the lips.
        if q.y > 50 and k < 7:
            q.y += [5.8, 6.6, 5.2, 2.9][idx] * exp(-((q.x / 19) ** 2)) * cheek
            q.y += 1.4 * exp(-(((abs(q.x) - 24) / 11) ** 2)) * cheek
        if q.y > 48:
            # Carry the convex lower lid into the cheek instead of throwing
            # an angular shadow across a recessed strip below the eye.
            q.y += 4.25 * exp(-(((abs(q.x) - 18) / 12) ** 2) - ((q.z - 366) / 5.8) ** 2)
            # Canine fossae, curved supraorbital shelf and a slight bridge.
            q.y += 3.9 * exp(-(((abs(q.x) - 17) / 16) ** 2) - ((q.z - 388) / 5) ** 2)
            q.y += 2.2 * exp(-((q.x / 10) ** 2) - ((q.z - 370) / 10) ** 2)
            q.y -= 2 * exp(-(((abs(q.x) - 20) / 9) ** 2) - ((q.z - 357) / 6) ** 2)
        q.z += [0, -3, 2, -1][idx] * clamp((q.z - 391) / 12)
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
            clamp((351 - p.z) / 8) * clamp((p.y - 36) / 18) * (0.94 + 0.05 * clamp((p.z - 332) / 15)),
        )

    for i, p in enumerate(h.v):
        if p.z < 351 and p.y > 36:
            h.w[i] = chin_weight(p)
    limbs = []
    shoulder = set()
    for s, side in [(-1, "L"), (1, "R")]:
        upper = "upperarm_" + side
        fore = "forearm_" + side
        hand = "hand_" + side
        thigh = "thigh_" + side
        shin = "shin_" + side
        foot = "foot_" + side
        root = 4 if s < 0 else 12

        def branch(data, j, material):
            shaft = len(m.uv)
            r = m.loft(
                [((x * s, y, z), a, b, w) for x, y, z, a, b, w in data], 8, material, None, (False, True)
            )
            # Fair each longitudinal line through the palm and ankle. With a
            # tight turn at the heel the inner rings would otherwise double back.
            for _ in range(3):
                updated = {}
                for k in range(1, len(r) - 1):
                    if j == 1 and k >= len(r) - 3:
                        continue
                    gain = 0.35 if k < len(r) - 7 else 0.49
                    for i, ix in enumerate(r[k]):
                        v = m.v[ix]
                        if j == 1 and v.z < 4:
                            continue
                        updated[ix] = v.lerp((m.v[r[k - 1][i]] + m.v[r[k + 1][i]]) * 0.5, gain)
                for ix, v in updated.items():
                    m.v[ix] = v
            limbs.append(r)
            # Interpolate a small patch at each limb base instead of
            # squeezing a whole limb texture into the join.
            start = len(m.uv)
            socket = opening(body, j, root - 1, 2, 2)
            joined = attach(m, socket, r[0], material)
            # Morph the first limb section out of the shoulder or hip opening.
            # Spread rotation onto the socket to prevent an abrupt radial fold.
            for base, ix in zip(socket, joined):
                next_ix = r[1][r[0].index(ix)]
                line = m.v[base].lerp(m.v[next_ix], 0.55)
                line.x += s * 2.0
                m.v[ix] = m.v[ix].lerp(line, 0.77)
                if j == 1:
                    m.w[base] = blend("pelvis", thigh, 0.24)
                    m.w[ix] = blend("pelvis", thigh, 0.59)
                else:
                    shoulder.update([base, ix, next_ix])
                    m.w[base] = {"chest": 0.55, "clavicle_" + side: 0.35, upper: 0.10}
                    m.w[ix] = {"chest": 0.24, "clavicle_" + side: 0.41, upper: 0.35}
                    m.w[next_ix] = blend("clavicle_" + side, upper, 0.72)
            # Share the sleeve UVs with the bridge. Exclude the distal cap.
            step = 1 / len(r)
            for i in range(shaft, start - len(r[-1])):
                u, v = m.uv[i]
                m.uv[i] = (u, step + v * (1 - step))
            for k, ix in enumerate(joined):
                i = r[0].index(ix)
                jx = r[0].index(joined[(k + 1) % 8])
                u, v = (8 if i == 0 and jx == 7 else i) / 8, (8 if jx == 0 and i == 7 else jx) / 8
                m.uv[start + 4 * k : start + 4 * k + 4] = [(u, 0), (v, 0), (v, step), (u, step)]

        branch(
            [
                (49, 13, 289, 22, 22, blend("clavicle_" + side, upper, 0.48)),
                (57, 14, 284, 23, 22, upper),
                (66, 17, 270, 20, 20, upper),
                (75, 20, 253, 15.8, 16, blend(upper, fore, 0.12)),
                (79, 21, 247, 15, 15.4, blend(upper, fore, 0.31)),
                (82, 22, 242, 14.9, 15.3, blend(upper, fore, 0.5)),
                (84, 24, 238, 14.8, 15.2, blend(upper, fore, 0.68)),
                (86, 28, 234, 15, 15.3, blend(upper, fore, 0.83)),
                (91, 39, 221, 15, 14, fore),
                (94, 46, 210, 12.6, 12.7, fore),
                (96, 51, 201, 10.5, 10.3, blend(fore, hand, 0.16)),
                (98, 56, 194, 10, 9, blend(fore, hand, 0.5)),
                (100, 60, 189, 10.6, 8.1, blend(fore, hand, 0.79)),
                (102, 65, 183, 12.2, 7.25, hand),
                (104, 72, 175, 11.8, 6.1, hand),
                (105, 75, 172, 9.7, 4, blend(hand, "fingers_" + side, 0.27)),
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
                (44, 19, 90, 19.3, 19.5, blend(thigh, shin, 0.35)),
                (44, 19, 84, 18.6, 19, blend(thigh, shin, 0.5)),
                (43, 15, 72, 17, 18, blend(thigh, shin, 0.78)),
                (42, 7, 56, 16.9, 16.5, shin),
                (41, 1, 42, 14.6, 14.2, shin),
                (40, -3, 30, 12.2, 12.5, blend(shin, foot, 0.06)),
                (40, -5.5, 22, 11.4, 11.6, blend(shin, foot, 0.31)),
                (40, -5.8, 16, 11.2, 11.35, blend(shin, foot, 0.58)),
                (40, -4, 12.6, 11.5, 10.8, blend(shin, foot, 0.84)),
                (40, 0, 10, 12, 9, foot),
                (41, 15, 8, 13, 8, foot),
                (42, 33, 7, 13, 6, foot),
                (42, 38, 7, 10.8, 4.5, blend(foot, "toes_" + side, 0.21)),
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
        # Blend the lower orbital fat pad into the tear trough. Follow the
        # eyeball at the waterline, then tuck the inner edge behind the globe.
        for j, (rx, rz) in enumerate(
            ((13.25, 8.65), (10.65, 6.96), (9.21, 5.68), (8.79, 5.29), (8.28, 4.96))
        ):
            loop = []
            steps = 16 if j == 0 else 32
            for k in range(steps):
                t = TAU * k / steps
                x = rx * cos(t)
                upper = max(0, sin(t))
                z = (
                    rz
                    * sin(t)
                    * (1 - 0.245 * cos(t) ** 2)
                    * (1 - [0.07, 0.01, 0.09, 0.055][idx] * upper)
                    + s * 0.073 * x
                )
                # Almond-shaped opening with a fuller inner upper lid and a
                # shallower outer corner. The rim rests partly over the iris.
                if j:
                    z += (
                        0.10 * max(0, -sin(t))
                        - 0.49 * upper
                        - 0.66 * s * cos(t) * upper
                        - 0.43 * s * cos(t) ** 3
                    ) * min(1, j / 2)
                r2 = x * x + z * z
                # Avoid an abrupt cusp in the socket just beyond the cornea.
                depth = 9.5**2 - r2
                sphere = 68 + sqrt(0.5 * (depth + sqrt(depth**2 + 26)))
                rim = 72.3 - 0.163 * s * x + 0.35 * upper
                if j == 0:
                    y = max(rim - 0.21 + 0.54 * upper, sphere + 1.26 + 1.16 * upper)
                elif j == 1:
                    y = max(sphere + 1.46 + 0.19 * upper, rim + 0.53)
                else:
                    y = sphere + (1.32 if j == 2 else 0.55 if j == 3 else -1.35)
                if j < 2:
                    y += (2.45 if j == 0 else 0.97) * max(0, -sin(t)) ** 1.7
                loop.append(h.point((s * 18 + x, y, 376 + z), "head", "lid"))
            if last is None:
                # Corner-to-diagonal alignment keeps the bridge symmetric.
                for k in range(16):
                    next_k = (k + 1) % 16
                    h.face([hole[k], hole[next_k], loop[(next_k + 10) % 16], loop[(k + 10) % 16]], smoke)
            elif j == 1:
                for k in range(16):
                    a, b = last[k], last[(k + 1) % 16]
                    c, d, e = loop[2 * k], loop[2 * k + 1], loop[(2 * k + 2) % 32]
                    h.face([a, b, d], smoke)
                    h.face([b, e, d], smoke)
                    h.face([a, d, c], smoke)
            else:
                if j == 3:
                    for k in range(steps):
                        r = (k + 1) % steps
                        h.face([last[k], last[r], loop[r], loop[k]], waterline if 17 <= k < 29 else line)
                else:
                    h.join(last, loop, line if j == 4 else smoke)
            last = loop
        # Project the socket interior into the same UV island as the cranium.
        for polygon in h.faces[patch_start:]:
            for i in polygon:
                v = h.v[i]
                h.uv[patch_uv] = uv.get(i, (0.5 + v.x / 276, 0.47 + (v.z - 376) / 85))
                patch_uv += 1
        ear = "ear_" + side
        tuft = "tuft_" + side
        h.spindle((34 * s, 23, 363), (37 * s, 24, 387), 6, 7, smoke, ear, 10, "lock")
        length = [1, 0.97, 1.03, 0.91][idx]
        # Five-segment tufts. A shared flow at the root opens into a spray
        # of differently bowed, twisted and feathered ends behind each ear.
        for j in range(79):
            a = rng.uniform(-1.22, 1.00)
            reach = length * rng.uniform(24, 39)
            start = Vector(
                (s * rng.uniform(28, 36), rng.uniform(16, 36), 377 + 9 * sin(a) + rng.uniform(-6, 6))
            )
            end = Vector(
                (
                    s * (40 + reach * cos(a)),
                    start.y + rng.uniform(-25, 7),
                    375 + 0.96 * reach * sin(a) + [0, 2, -1, 2][idx],
                )
            )
            arc = Vector((s * rng.uniform(2, 6), rng.uniform(-5, 5), rng.uniform(2.1, 5.4)))
            tangent = Vector((-s * sin(a), rng.uniform(-0.92, 0.92), cos(a))).normalized()
            width = rng.uniform(2.85, 5.87) if j < 67 else rng.uniform(0.8, 2.3)
            twist = rng.uniform(-0.91, 0.91)
            last = None
            for step, f in enumerate((0.38, 0.73, 1, 0.94, 0.81, 0.5)):
                t = step / 5
                center = start.lerp(end, t) + arc * (4 * t * (1 - t))
                span = (tangent + Vector((s * 0.3, 1, 0.28)) * twist * (t - 0.5)).normalized()
                w = blend(ear, tuft, 0.14 + 0.84 * t)
                ring = [h.point(center + span * (k * f * width), w, "lock") for k in (-1, 1)]
                for ix in ring:
                    h.groom_normals[ix] = (
                        Vector((s * 0.41, 0.85, sin(a) * 0.51)).normalized(),
                        0.68 - 0.31 * t,
                    )
                if last:
                    h.face([*last, *ring[::-1]], ivory, [(0, t - 0.2), (1, t - 0.2), (1, t), (0, t)])
                last = ring

    def lock(surf, root, normal, flow, width, material, weights):
        # Two segments lift the fibres away from the skin then drape the tips.
        tangent = normal.cross(flow).normalized() * width
        prev = None
        for t, f, lift in (
            (0, 0.86, -0.42),
            (0.5, 0.86, 0.091 * flow.length),
            (1, 0.84, 0.152 * flow.length),
        ):
            c = root + flow * t + normal * lift
            row = [surf.point(c + tangent * f * k, weights, "lock") for k in (-1, 1)]
            for ix in row:
                surf.groom_normals[ix] = (normal.normalized(), 0.85 - 0.36 * t)
            if prev:
                # Stagger the streaks and tips without changing the groom seed.
                a, b = (0, 1) if row[0] % 5 < 3 else (1, 0)
                length = 0.89 + 0.11 * sin(root.x * 17 + root.z) ** 2
                surf.face(
                    [*prev, *row[::-1]],
                    material,
                    [(a, (t - 0.5) * length), (b, (t - 0.5) * length), (b, t * length), (a, t * length)],
                )
            prev = row

    # Interpolate the actual head profile so that fine roots stay attached.
    # Preserve a clear cornea and a bare area along the oral fissure.
    def scalp(row, col, u, v):
        def edge(k):
            return h.v[face[k][col]].lerp(h.v[face[k][(col + 1) % 32]], u)

        return edge(row).lerp(edge(row + 1), v)

    for j in range(449):
        while True:
            k = rng.randrange(1, 17)
            col = rng.randrange(32) if j < 223 else rng.randrange(9, 23)
            mid = abs(col + 0.5 - 16)
            if mid >= (4 if 5 <= k <= 10 else 2 if 2 <= k <= 4 else 1 if k in (11, 12) else 0):
                break
        root = scalp(k, col, rng.random(), rng.random())
        normal = (root - Vector((0, 30, 372))).normalized()
        s = 1 if root.x > 0 else -1
        if k >= 11:
            direction = Vector((s * rng.uniform(0.12, 0.89), -1, 0.57 if k < 14 else 0.12))
        else:
            direction = Vector((s * 0.66, -0.82, -rng.uniform(0.58, 1.4)))
        flow = (direction - normal * direction.dot(normal)).normalized() * rng.uniform(5.1, 10.6)
        if k < 6:
            flow *= 0.61
            root -= normal * 0.64
        lock(
            h,
            root,
            normal,
            flow,
            rng.uniform(1.7, 3.7),
            buff if k < 3 and j % 3 == 0 else charcoal,
            chin_weight(root),
        )

    # Follow the convex scalp above the blaze instead of crossing it
    # with pale, flat cards. Alternate short wisps at the crown silhouette.
    for j in range(28):
        k = 12 + j % 4
        p = scalp(k, 11 + (j * 3) % 10, 0.5 + 0.48 * sin(1.74 * j), 0.49 + 0.46 * cos(3.1 * j))
        n = (p - Vector((0, 28, 360))).normalized()
        flow = Vector((0.45 * sin(j * 4), -1, 0.44))
        flow = (flow - n * n.dot(flow)).normalized() * (7 + 1.8 * cos(j * 7))
        lock(h, p, n, flow, 2.75, charcoal if j % 3 else buff, "head")

    # Short, swept whisker pads curve into the malar coat. At the chin,
    # the jaw weights travel with each ribbon all the way to its tip.
    for j in range(136):
        s = 1 if j % 2 else -1
        k = rng.choice([0, 1, 2, 4, 5])
        col = rng.randrange(16 if k < 2 else 17, 20)
        # Keep short cheek hairs on the outside of the lip corners. A lock
        # rooted just beneath the oral lining can emerge when the jaw opens.
        if k in (2, 4) and col == 17:
            col = 18
        p = scalp(k, col, rng.random(), rng.random() * 0.86)
        p.x *= s
        n = (p - Vector((0, 36, 368))).normalized()
        d = Vector((s * rng.uniform(0.35, 1), 0, -rng.uniform(0.13, 0.69) if k >= 2 else -1))
        flow = (d - n * d.dot(n)).normalized() * rng.uniform(4.2, 8.2)
        lock(h, p, n, flow, rng.uniform(1.4, 2.65), buff if j % 3 else charcoal, chin_weight(p))

    # Taper the longer sensory whiskers down to a single point.
    for s in (-1, 1):
        for j in range(12):
            p = scalp(rng.choice((4, 5)), 17, rng.uniform(0.25, 1), rng.random() * 0.53)
            p.x *= s
            q = p + Vector((s * rng.uniform(9, 20), rng.uniform(1, 6), rng.uniform(-6, 1)))
            mid = p.lerp(q, 0.48) + Vector((0, 0.6, 0.88))
            width = Vector((0, 0, rng.uniform(0.10, 0.164)))
            ids = [h.point(v, "head", "lock") for v in (p, p + width, mid, mid + 0.65 * width, q)]
            for corners in ((0, 1, 3, 2), (2, 3, 4)):
                h.face([ids[i] for i in corners], muzzle)

    # Fit lip rolls and oral fissure to the sculpted cheek surface.
    def front(x, k):
        row = [h.v[i] for i in face[k][16:21]]
        for a, b in zip(row, row[1:]):
            if b.x >= abs(x):
                return a.y + (b.y - a.y) * (abs(x) - a.x) / (b.x - a.x)
        raise ValueError(x)

    muzzle.node_tree.nodes.get("Principled BSDF").inputs["Specular IOR Level"].default_value = 0.095
    # The inner lips part with the jaw but meet at the commissures.
    # Keep the dark recessed lining separate from the glossy outer rim.
    lining = mat("oral", (0.175, 0.069, 0.066), "oral", rough=0.79)
    tongue = mat("tongue", (0.382, 0.205, 0.19), "tongue", rough=0.58)
    # A narrow strip behind the upper lip follows the palate. It is
    # almost fully occluded when the jaw closes.
    from scripts.hero_surface import bitmap
    import numpy as np

    enamel = mat("enamel", (0.088, 0.066, 0.043), rough=0.52)
    # Blend the four upper incisor edges into the recessed lip shadow.
    v, u = np.mgrid[:128, :128].astype("f") / 127
    edge = np.clip(np.sin(np.pi * u), 0, 1) ** 0.68
    gaps = np.exp(-((np.sin(4 * np.pi * u) / 0.23) ** 2))
    relief = (0.27 + 0.73 * edge) * (0.98 - 0.58 * v**2) * (0.95 - 0.61 * gaps)
    tex = enamel.node_tree.nodes.new("ShaderNodeTexImage")
    tex.image = bitmap(paint.path / (enamel.name + ".png"), relief[:, :, None] * (0.388, 0.328, 0.253))
    tex.extension = "EXTEND"
    enamel.node_tree.links.new(
        tex.outputs["Color"], enamel.node_tree.nodes.get("Principled BSDF").inputs["Base Color"]
    )
    for material in (lining, tongue, enamel):
        material.node_tree.nodes.get("Principled BSDF").inputs[
            "Specular IOR Level"
        ].default_value = 0.055
    # The outer bands return inside the muzzle, even in profile.
    # Height, projection and jaw influence at the center of each band.
    bands = [
        (-3.95, -6.4, 0.98),
        (-0.87, 0.14, 0.975),
        (-0.52, 0.21, 0.956),
        (-0.39, -0.38, 0.917),
        (-0.31, -0.36, 0.877),
        (-0.26, -0.45, 0.792),
        (-0.20, -0.89, 0.645),
        (0, -1.47, 0.47),
        (0.24, -0.58, 0.165),
        (0.32, -0.4, 0.085),
        (0.45, 0.34, 0.035),
        (0.84, 0.12, 0.025),
        (3.62, -5.32, 0.015),
    ]
    previous = None
    half_width = (13.64, 13.48, 13.86, 13.34)[idx]
    for j in range(-11, 12):
        x = half_width * sin(j * TAU / 44)
        lateral = abs(x) / half_width
        f = 1 - 0.988 * lateral**2
        strip = []
        for dz, depth, weight in bands:
            z = 351 - 0.0067 * x * x - 0.18 * exp(-((x / 3.6) ** 2)) + dz * f
            z += 0.18 * sin(x * 0.36 + idx) * f
            if -0.4 < dz < -0.19:
                # Convex tongue roll, central sulcus and rounded sides.
                u = abs(x - 0.73) / 7.1
                depth += (0.46 - 0.38 * u**2 - 0.13 * exp(-((x / 1.6) ** 2))) * (
                    1 if -0.36 < dz < -0.21 else 0.19
                )
                weight += 0.13 * min(1, u**3) * (0.917 - weight) / 0.272
            y = front(x, 3) + (front(x, 4) - front(x, 3)) * ((z - 349) / 6)
            if dz == 0.24:
                weight -= 0.044 * min(1, abs(x / 5) ** 3) + 0.012 * cos(1.93 * x)
            # The corners stay near the maxilla. Let the mandible carry the
            # centre of the lower lip down, with an earlier taper at the sides.
            arch = 0.263 + 0.099 * lateral**2 + 0.023 * x / half_width
            draw = (1 - 0.997 * lateral**2.82) ** 0.86
            jaw = arch + (weight - arch) * draw
            jaw += (0.094 + 0.025 * exp(-((x / 3.15) ** 2))) * draw * (1 - weight)
            jaw -= 0.099 * draw * weight
            depth += 0.18 * (1 - lateral) * (1 - weight)
            strip.append(h.point((x, y + depth * f + 0.15, z), blend("head", "jaw", jaw)))
        if previous:
            for i in range(len(strip) - 1):
                material = (
                    tongue
                    if 3 <= i <= 5 and -5 < j <= 5
                    else enamel
                    if i == 8 and -3 < j <= 3
                    else lining
                    if 2 <= i <= 9
                    else muzzle
                )
                if material == enamel:
                    u, v, du, dv = (j + 2) / 6, 0, 1 / 6, 1
                elif material == tongue:
                    u, v, du, dv = (j + 4) / 10, (i - 3) / 3, 0.1, 1 / 3
                else:
                    u, v, du, dv = (j + 10) / 22, i / 12, 1 / 22, 1 / 12
                h.face(
                    [previous[i], previous[i + 1], strip[i + 1], strip[i]],
                    material,
                    [(u, v), (u, v + dv), (u + du, v + dv), (u + du, v)],
                )
        previous = strip
    # Let the chin follow the lower lip. Recess the cheek surface so it
    # cannot come through the lining when the mandible rotates.
    for k in (3, 4):
        for i in face[k][14:19]:
            q = h.v[i]
            center = clamp(1 - (q.x / 16.8) ** 2)
            q.y -= (4.53 if k == 3 else 2.43) * center
            if k == 3:
                h.w[i] = blend("head", "jaw", 0.26 + 0.60 * center**1.35)
    base = front(0, 5) - 1.48
    h.loft(
        [
            ((0, base - 0.25, z), a, b, "head")
            for z, a, b in [
                (356.9, 2.3, 1.37),
                (358.9, 5.3, 3.15),
                (360.2, 7.7, 3.62),
                (362, 8.0, 3.52),
                (363.9, 6.62, 2.36),
                (366.7, 4, 1.2),
            ]
        ],
        18,
        nose,
        warp=lambda k, a, q: q
        + Vector(
            (
                0,
                -0.62 * exp(-(((abs(q.x) - 4.3) / 1.35) ** 2)) * clamp((q.y - base) / 2),
                0.37 * cos(2 * a) if k == 4 else 0.0,
            )
        ),
    )
    nares = mat("nares", (0.004, 0.002, 0.001), rough=0.97)
    for s in (-1, 1):
        h.spindle(
            (s * 1.3, base + 3.03, 359.8), (s * 6, base + 2.77, 362.4), 1.04, 1.03, nares, "head", 9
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
            if i in shoulder:
                continue
            if 273 < v.z < 334:
                weight = clamp((v.z - 277) / 52)
                m.w[i] = blend("chest", "neck", weight * weight * (3 - 2 * weight))
            if v.y < 2:
                dorsal = clamp((2 - v.y) / 31)
                v.y -= dorsal * 6 * exp(-(((v.z - 326) / 24) ** 2))
                if v.z < 341:
                    weight = clamp((v.z - 283) / 62)
                    m.w[i] = blend("chest", "neck", weight)
    # Smooth the transition from the moving upper arm to the nape. At the
    # edge of the shoulder, the two sections otherwise move in opposite arcs.
    for _ in range(3):
        update = {}
        for i in shoulder:
            around = [m.w[j] for j in adj[i]]
            keys = set(m.w[i]).union(*around)
            weights = {
                b: 0.45 * m.w[i].get(b, 0) + 0.55 * sum(q.get(b, 0) for q in around) / len(around)
                for b in sorted(keys)
            }
            update[i] = weights
        for i, weights in update.items():
            m.w[i] = weights
    # Dark gorget, grizzled saddle, pale flecking on forelimbs and haunches.
    for j in range(443):
        k = rng.randrange(2, 14) if j < 317 else rng.randrange(8, 13)
        a = rng.uniform(0, TAU) if j < 317 else TAU * 0.5 + rng.uniform(-1.35, 1.35)
        u = a * 16 / TAU

        def interp(row):
            ring = body[row]
            return m.v[ring[int(u)]].lerp(m.v[ring[(int(u) + 1) % 16]], u % 1)

        root = interp(k).lerp(interp(k + 1), rng.random())
        n = Vector((-sin(a), -cos(a), 0))
        d = Vector((cos(a), -sin(a), 0)) * rng.uniform(-7, 7)
        flow = d + Vector((0, 0, -rng.uniform(8, 19)))
        material = charcoal if k >= 10 or (k >= 8 and j % 3) else silver if j % 4 else buff
        if k >= 10:
            w = blend("chest", "neck", (root.z - 277) / 52)
        elif k >= 7:
            w = blend("spine_02", "chest", (root.z - 238) / 40)
        elif k >= 5:
            w = blend("spine_01", "spine_02", (root.z - 195) / 46)
        else:
            w = blend("pelvis", "spine_01", (root.z - 160) / 35)
        width = rng.uniform(3.7, 6.65)
        if n.y > 0.34:
            # A finer, flatter lay on the chest with staggered tips.
            spread = (1 if n.x > 0 else -1) * rng.uniform(0.13, 0.76)
            flow = Vector((spread, -spread * n.x / max(0.45, n.y), -1)).normalized() * rng.uniform(
                10, 20
            )
            # Follow the contour of the sternum down from the neck.
            slope = (interp(k + 1) - interp(k)).normalized()
            flow -= n * (slope.dot(n) * abs(flow.z) / max(0.5, slope.z))
            if k < 10 or j % 3 == 0:
                material = buff if j % 2 else silver
        if 9 <= k <= 11 and abs(n.x) > 0.68:
            w = m.w[body[k][round(u) % 16]]
        lock(m, root, n, flow, width, material, w)
    for j in range(256):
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
            rng.uniform(4, 7),
            charcoal if j < 156 and t < 0.39 or j % 4 == 0 else silver,
            w,
        )
    # Comb the deltoid from the actual rings, anchoring the ends to the
    # skin on both sides of the flexion crease rather than a fixed cylinder.
    for arm_rings in limbs[::2]:
        for j in range(21):
            col = (j * 3) % 8
            fraction = rng.random()
            previous = None
            for k in range(3):
                ring = arm_rings[k]
                a, b = ring[col], ring[(col + 1) % 8]
                p = m.v[a].lerp(m.v[b], fraction)
                n = (p - sum((m.v[i] for i in ring), Vector()) / 8).normalized()
                width = (m.v[b] - m.v[a]).normalized() * (5.6 - k * 0.7)
                c = p + n * (0.05, 1.7, 2.6)[k]
                pair = [m.point(c + width * s, m.w[ix]) for s, ix in ((-1, a), (1, b))]
                for ix in pair:
                    m.groom_normals[ix] = (n, 0.9)
                if previous:
                    m.face(
                        [*previous, *pair[::-1]],
                        silver if j % 3 else charcoal,
                        [(0, (k - 1) * 0.5), (1, (k - 1) * 0.5), (1, k * 0.5), (0, k * 0.5)],
                    )
                previous = pair
    # Narrow hairs break the cylindrical outline without washing out the rings.
    for j in range(110):
        k = rng.randrange(2, 30)
        col = (j * 5 + k) % 12
        root = m.v[tr[k][col]]
        n = (root - Vector(rows[k][0])).normalized()
        flow = (Vector(rows[k + 1][0]) - Vector(rows[k][0])).normalized() * rng.uniform(10, 18)
        lock(m, root, n, flow, 4.65, silver if j % 2 else charcoal, m.w[tr[k][col]])
    # Lay short wisps along the actual joint contours. Follow the ring weights
    # independently at each end so the hair follows flexion through the elbow.
    for rings_of_limb in limbs:
        for j in range(28):
            # End the groom before the bare palm and load-bearing heel.
            k = (j * 5 + j // 7) % 9
            col = (j * 3 + j // 8) % 8
            ids = []
            for step, width in ((0, 3.2), (1, 2.45)):
                ring = rings_of_limb[k + step]
                ix = ring[col]
                p = m.v[ix]
                n = (p - sum((m.v[v] for v in ring), Vector()) / 8).normalized()
                edge = (m.v[ring[(col + 1) % 8]] - m.v[ring[col - 1]]).normalized()
                for sign in (-1, 1):
                    point = p + n * (2.35 if step else -0.32) + edge * (sign * width + 1.9 * sin(j * 8))
                    i = m.point(point, m.w[ix])
                    m.groom_normals[i] = (n, 0.86)
                    ids.append(i)
            m.face(
                [ids[0], ids[1], ids[3], ids[2]],
                silver if j % 3 else charcoal,
                [(0, 0), (1, 0), (1, 0.97), (0, 0.97)],
            )
    m.finish("Marmoset_" + var.name + "_Body", arm, var.scale)
    h.finish("head_mesh", arm, var.scale, lambda p, t: facial_offsets(p, t, False))
    eyes(
        arm,
        MARMOSET_BONES,
        var.scale,
        paint,
        tuple(
            (0.28 * v + 0.72 * warm) * [0.48, 0.435, 0.51, 0.469][idx]
            for v, warm in zip(var.iris_rgb, (0.62, 0.295, 0.10))
        ),
    )
