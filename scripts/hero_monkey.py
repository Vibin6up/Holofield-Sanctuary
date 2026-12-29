# SPDX-License-Identifier: Apache-2.0
"""Callithrix jacchus. Profile coordinates in mm at Momo scale."""

from scripts.hero_fur import tuft_texture
from scripts.hero_surface import EXPRESSIONS, Surface, blend, clamp, digits, eyes, facial_offsets, TAU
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


def expression_offsets(p, tag, weights):
    """Marmoset-specific cues, in mm. The eyeballs and jaw controls stay live."""
    offsets = facial_offsets(p, tag, False)
    x, y, z = p
    side = -1 if x < 0 else 1
    u, v = abs(x) - 18, z - 376
    for i, name in enumerate(EXPRESSIONS):
        dx, dy, dz = offsets[i]
        if name == "scared":
            # An intake of breath. Carry the tongue, lip rolls and chin hairs
            # with the mandible, tapering the stretch towards the cheeks.
            jaw = weights.get("jaw", 0)
            # Keep the shared corners anchored while the lower lip parts.
            jaw *= 1 - 0.65 * clamp((abs(x) - 4) / 7) * exp(-(((z - 351) / 6) ** 2))
            dz -= 5.6 * jaw
            dy -= 0.84 * jaw
            if tag != "lock":
                tension = exp(-(((abs(x) - 12) / 8) ** 2) - ((z - 351) / 6) ** 2) * clamp((y - 54) / 15)
                dx += side * 0.60 * tension
                dz -= 2.56 * tension
        if tag == "lid":
            # Keep the canthi nearly pinned. The raised upper lid exposes
            # more iris without enlarging or rotating the eye itself.
            arc = exp(-((u / 8.8) ** 4) - (v / 9.8) ** 4)
            if name == "scared":
                dz = (3.06 if v > 0 else -1.88) * clamp(abs(v) / 3.8) * arc
                dy = -v * dz / 7.4
            elif name in ("mad", "sad") and v > 0:
                # Opposite slopes at the inside corner replace a drawn brow.
                slope = 1.16 * (u / 7.4 - 0.36) if name == "mad" else -1.27 * (u / 7.4 + 0.16)
                lift = slope * arc * clamp(v / 3)
                dz += lift
                dy -= v * lift / 7.4
        offsets[i] = (dx, dy, dz)
    return offsets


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
    nose.node_tree.nodes.get("Principled BSDF").inputs["Specular IOR Level"].default_value = 0.084
    nose.node_tree.nodes.get("Principled BSDF").inputs["IOR"].default_value = 1.18
    line = mat("rim", [0.072, 0.039, 0.027], rough=0.54)
    waterline = mat("waterline", [0.093, 0.053, 0.047], rough=0.32)
    for material in (line, waterline):
        bs = material.node_tree.nodes.get("Principled BSDF")
        bs.inputs["IOR"].default_value = 1.27
        bs.inputs["Specular IOR Level"].default_value = 0.12
    claw = mat("claw", [0.031, 0.017, 0.012], rough=0.76)
    claw.node_tree.nodes.get("Principled BSDF").inputs["Specular IOR Level"].default_value = 0.12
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
            r
            * (
                1
                - 0.166 * exp(-(((z - 214) / 48) ** 2))
                - 0.12 * exp(-(((z - 287) / 26) ** 2))
                - 0.26 * clamp((z - 305) / 27)
            ),
            d
            * (
                1
                - 0.164 * exp(-(((z - 214) / 45) ** 2))
                - 0.115 * exp(-(((z - 292) / 25) ** 2))
                - 0.14 * clamp((z - 305) / 29)
            ),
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
        rows[i] = (Vector(p0) + off, r + 0.56 * sin(v * 3), d + 0.45 * sin(v * 5), w)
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
        (336, 36, 26.5, 36.2),
        (343, 38, 34.5, 39.6),
        (349, 37, 40.0, 42),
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
        (z - 0.35 * max(0, z - 386) + 0.347 * max(0, 347 - z), y - 2 * clamp((z - 386) / 22), r, d)
        for z, y, r, d in profile
    ]

    def sculpt(k, angle, q):
        cheek = exp(-(((q.z - 353) / 16) ** 2))
        q.x *= (
            1
            + cheek * [-0.089, -0.145, -0.062, -0.112][idx]
            + [0, -0.052, 0.018, 0.044][idx] * exp(-(((q.z - 396) / 16) ** 2))
        )
        # Preserve the 36 mm eye baseline. Narrow the lateral vault at the ears,
        # compress the occiput and project the muzzle beyond the brow plane.
        q.x *= 1 - 0.189 * (1 - 0.76 * clamp((q.y - 43) / 24) * clamp((q.z - 358) / 10))
        # Taper the mandible independently of the zygomatic arch.
        under = clamp((366 - q.z) / 25)
        q.x *= 1 - [0.117, 0.144, 0.164, 0.202][idx] * under * (0.52 + 0.48 * clamp((q.y - 20) / 30))
        q.y += 0.265 * max(0, 32 - q.y)
        if q.y > 46:
            q.y += 4.27 * exp(-((q.x / 16) ** 2) - ((q.z - 356) / 10) ** 2)
        # Continuous facial planes under the nostrils and beneath the lips.
        if q.y > 50 and k < 7:
            q.y += [5.7, 6.9, 5.05, 3.82][idx] * exp(-((q.x / 19) ** 2)) * cheek
            q.y += 1.4 * exp(-(((abs(q.x) - 24) / 11) ** 2)) * cheek
        if q.y > 48:
            # Carry the convex lower lid into the cheek instead of throwing
            # an angular shadow across a recessed strip below the eye.
            q.y += 3.99 * exp(-(((abs(q.x) - 18) / 12) ** 2) - ((q.z - 366) / 5.8) ** 2)
            # Canine fossae, curved supraorbital shelf and a slight bridge.
            q.y += [2.15, 2.37, 2.65, 1.92][idx] * exp(
                -(((abs(q.x) - 17) / 16) ** 2) - ((q.z - 388) / 5) ** 2
            )
            q.y += 4.04 * exp(-((q.x / 10) ** 2) - ((q.z - 374) / 11) ** 2)
            q.y -= 0.43 * exp(-(((abs(q.x) - 20) / 9) ** 2) - ((q.z - 357) / 6) ** 2)
        # Fill out the infraorbital plane between the low rim and the malar
        # crest. Keep the cheek below the tear duct smooth in raking light.
        if 4 <= k <= 7 and q.y > 48:
            q.y += [0.74, 3.47, 4.61, 3.18][k - 4] * exp(-(((abs(q.x) - 25) / 6.7) ** 2))
        if k == 6 and q.y > 60:
            q.y += 0.94 * exp(-(((abs(q.x) - 16) / 9) ** 2))
        if k == 5:
            q.y += 1.48 * exp(-(((abs(q.x) - 19) / 8) ** 2))
        # Sweep the vault back from the supraorbital ridge while leaving
        # the fixed orbital margins and the jaw hinge in their bind frame.
        crown = clamp((q.z - 386) / 19)
        temple = clamp((abs(q.x) - 24) / 13)
        q.x *= 1 - 0.092 * crown - 0.045 * temple * exp(-(((q.z - 379) / 14) ** 2))
        q.y -= crown * (3.6 + 2.1 * clamp((q.y - 25) / 34))
        q.z -= crown * (4.1 + 0.064 * (q.y - 26))
        q.z += [0, -1.4, 1.2, -0.62][idx] * crown
        return q

    face = h.loft(
        [((0, y, z), r, d, "head") for z, y, r, d in profile],
        32,
        smoke,
        warp=sculpt,
        holes={
            3: list(range(13, 19)),
            4: [15, 16],
            5: [15, 16],
            **{k: list(range(12, 20)) for k in range(6, 10)},
        },
    )

    # Interpolate the two hard edges of the chin with support loops. Use
    # the existing UV bands and retain the face landmarks for animation.
    for k in (1, 2):
        middle = []
        for i in range(32):
            a, b, c, d = [h.v[face[r][i]] for r in (k - 1, k, k + 1, k + 2)]
            p = (b + c) * 0.5625 - (a + d) * 0.0625
            middle.append(h.point(p, "head"))
        for i in range(32):
            j = (i + 1) % 32
            slot = 32 * k + i
            assert h.faces[slot][0] == face[k][i]
            h.faces[slot] = (face[k][i], face[k][j], middle[j], middle[i])
            h.uv[slot * 4 + 2 : slot * 4 + 4] = [
                ((i + 1) / 32, (k + 0.5) / 17),
                (i / 32, (k + 0.5) / 17),
            ]
        h.join(middle, face[k + 1], smoke, (k + 0.5) / 17, (k + 1) / 17)

    # Use the same falloff for the chin and its guard hairs. Static
    # chin hair would cross the oral cavity when the mandible opens.
    def chin_weight(p):
        return blend(
            "head",
            "jaw",
            clamp((355 - p.z) / 12) * clamp((p.y - 32) / 21) * (0.86 + 0.12 * clamp((p.z - 332) / 15)),
        )

    for i, p in enumerate(h.v):
        if p.z < 355 and p.y > 32:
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
                    if j == 1 and k >= len(r) - 2:
                        continue
                    gain = 0.35 if k < len(r) - 7 else 0.57
                    for i, ix in enumerate(r[k]):
                        v = m.v[ix]
                        if j == 1 and v.z < 4:
                            continue
                        updated[ix] = v.lerp((m.v[r[k - 1][i]] + m.v[r[k + 1][i]]) * 0.5, gain)
                for ix, v in updated.items():
                    m.v[ix] = v
            # Soften the octagonal palm section where the wrist flexes.
            if j == 9:
                for k in range(9, 14):
                    for ix in r[k]:
                        v = m.v[ix]
                        v.x += s * 0.68 * sin((k - 8) * 0.74)
                        v.y += 1.24 * sin((k - 8) * 0.75)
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
                (91, 39, 221, 14.4, 13.7, fore),
                (94, 46, 210, 11.7, 11.3, fore),
                (96, 51, 201, 9.82, 9.8, blend(fore, hand, 0.16)),
                (97, 53, 197, 9.05, 9.1, blend(fore, hand, 0.34)),
                (98, 56, 194, 8.85, 8.15, blend(fore, hand, 0.5)),
                (100, 60, 189, 10.01, 7.68, blend(fore, hand, 0.79)),
                (102, 65, 183, 11.3, 7.1, hand),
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
                (40, -5.9, 18.8, 11.1, 11.4, blend(shin, foot, 0.46)),
                (40, -5.25, 16, 11.0, 10.94, blend(shin, foot, 0.58)),
                (40, -3.65, 12.6, 11.15, 10.3, blend(shin, foot, 0.84)),
                (40, 0, 10, 12, 9, foot),
                (40.5, 6, 8.65, 12.6, 8.7, foot),
                (41, 15, 8, 13, 8, foot),
                (42, 33, 7, 13, 6, foot),
                (42, 38, 7, 10.8, 4.5, blend(foot, "toes_" + side, 0.21)),
            ],
            1,
            limb,
        )
        digits(m, s, side, skin, claw)
        digits(m, s, side, skin, claw, foot=True)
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
                    * (1 - 0.144 * cos(t) ** 2)
                    * (1 - [0.084, -0.024, 0.125, 0.005][idx] * upper)
                    + s * [0.068, 0.101, 0.049, 0.12][idx] * x
                )
                # Almond-shaped opening with a fuller inner upper lid and a
                # shallower outer corner. The rim rests partly over the iris.
                if j:
                    z += (
                        (0.32 + 0.26 * s * cos(t)) * max(0, -sin(t))
                        - (0.63 + s * [0.135, -0.06, -0.14, 0.102][idx]) * upper
                        - 0.51 * s * cos(t) * upper
                        - 0.22 * s * cos(t) ** 3
                    ) * min(1, j / 2)
                r2 = x * x + z * z
                # Avoid an abrupt cusp in the socket just beyond the cornea.
                depth = 9.5**2 - r2
                sphere = 68 + sqrt(0.5 * (depth + sqrt(depth**2 + 26)))
                rim = 72.68 - 0.178 * s * x + 0.31 * upper
                if j == 0:
                    # Follow the bridge without a step between the brows.
                    y = max(rim - 0.41, sphere + 1.48 + 0.61 * upper)
                    y += 0.98 * exp(-(((s * x + 11) / 4) ** 2)) * (1 - 0.46 * upper)
                    # Fair the supraorbital arc into the bridge. The transition
                    # to the globe otherwise leaves a crease in raking light.
                    arc = 74.83 - 0.127 * s * x - 0.015 * x * x
                    y += max(0, arc - y) * clamp(upper * 2.3)
                elif j == 1:
                    y = max(sphere + 1.46 + 0.19 * upper, rim + 0.53)
                else:
                    y = sphere + (0.74 if j == 2 else 0.27 if j == 3 else -1.35)
                if j < 2:
                    y += (3.78 if j == 0 else 1.22) * max(0, -sin(t)) ** 1.7
                if j < 2:
                    # Roll the inner canthus into the bridge and lower lid.
                    inner = exp(-(((s * x + 7.4) / 4.68) ** 2) - ((z + 4.65) / 3.7) ** 2)
                    y += (2.17 if j == 0 else 1.48) * inner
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
                        h.face([last[k], last[r], loop[r], loop[k]], waterline if 16 <= k < 32 else line)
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
        h.spindle((33 * s, 23, 364), (35 * s, 24, 386), 5, 6, smoke, ear, 10, "lock")
        length = [1.04, 0.99, 1.055, 0.96][idx]
        # Five-segment tufts. A shared flow at the root opens into a spray
        # of differently bowed, twisted and feathered ends behind each ear.
        for j in range(53):
            # Interleave three depths independently of the fan angle.
            # The front veil turns around the pinna, the rear sprays back.
            layer = (j % 3) - 1
            a = -1.23 + 2.43 * (((j * 23) % 53) + rng.random()) / 53
            reach = length * rng.uniform(29, 43.2) * (1 - 0.105 * abs(layer))
            start = Vector(
                (
                    s * rng.uniform(30, 34),
                    rng.uniform(18, 32) + layer * 3,
                    376 + 8.4 * sin(a) + rng.uniform(-3, 3),
                )
            )
            end = Vector(
                (
                    s * (40 + reach * cos(a)),
                    start.y + rng.uniform(-14, 4) + 15.8 * layer + 5 * cos(a),
                    374 + 1.013 * reach * sin(a) + [1, 3, -0.5, 2][idx],
                )
            )
            arc = Vector(
                (s * rng.uniform(1, 4), rng.uniform(-5, 4) + 4.7 * layer, rng.uniform(2.1, 7.8))
            )
            tangent = Vector((-s * sin(a), rng.uniform(-0.94, 0.94) + layer * 0.42, cos(a))).normalized()
            width = rng.uniform(4.05, 7.45) if j < 46 else rng.uniform(1.2, 2.8)
            twist = rng.uniform(-0.91, 0.91)
            last = None
            for step, f in enumerate((0.29, 0.81, 1, 0.96, 0.76, 0.29)):
                t = step / 5
                center = start.lerp(end, t) + arc * (4 * t * (1 - t))
                span = (tangent + Vector((s * 0.3, 1, 0.28)) * twist * (t - 0.5)).normalized()
                w = blend(ear, tuft, 0.14 + 0.84 * t)
                ring = [h.point(center + span * (k * f * width), w, "lock") for k in (-1, 1)]
                for ix in ring:
                    h.groom_normals[ix] = (
                        Vector((s * 0.65, 0.47 + 0.76 * layer, sin(a) * 0.68)).normalized(),
                        0.84 - 0.27 * t,
                    )
                if last:
                    h.face([*last, *ring[::-1]], ivory, [(0, t - 0.2), (1, t - 0.2), (1, t), (0, t)])
                last = ring

    def lock(surf, root, normal, flow, width, material, weights):
        # Two segments lift the fibres away from the skin then drape the tips.
        tangent = normal.cross(flow).normalized() * width
        prev = None
        for t, f, lift in (
            (0, 0.57, -0.36),
            (0.5, 1.0, 0.082 * flow.length),
            (1, 0.63, 0.137 * flow.length),
        ):
            c = root + flow * t + normal * lift
            row = [surf.point(c + tangent * f * k, weights, "lock") for k in (-1, 1)]
            for ix in row:
                surf.groom_normals[ix] = (normal.normalized(), 0.96 - 0.17 * t)
            if prev:
                # Stagger the streaks and tips without changing the groom seed.
                a, b = (0, 1) if row[0] % 5 < 3 else (1, 0)
                length = 0.98 + 0.02 * sin(root.x * 17 + root.z) ** 2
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

    for j in range(335):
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
            direction = Vector((s * rng.uniform(0.12, 0.89), -1, 0.72 if k < 14 else 0.23))
        else:
            direction = Vector((s * 0.66, -0.82, -rng.uniform(0.58, 1.4)))
        flow = (direction - normal * direction.dot(normal)).normalized() * rng.uniform(5.1, 10.6)
        if k < 6:
            flow *= 0.74
            root -= normal * 0.22
        lock(
            h,
            root,
            normal,
            flow,
            rng.uniform(1.31, 2.45),
            buff if k < 3 and j % 3 == 0 else charcoal,
            chin_weight(root),
        )

    # Ragged cheek fringe from the jaw angle up to the zygoma.
    for j in range(46):
        k = 1 + j % 6
        p = scalp(k, rng.randrange(21, 25), rng.random(), rng.random())
        s = 1 if (j // 6) % 2 else -1
        p.x *= s
        n = (p - Vector((0, 33, 371))).normalized()
        flow = Vector((s * 0.33, -rng.uniform(0.2, 0.8), -1))
        flow = (flow - n * n.dot(flow)).normalized() * rng.uniform(5.6, 9.5)
        lock(h, p, n, flow, rng.uniform(0.92, 1.66), charcoal if j % 4 else silver, chin_weight(p))

    # Follow the convex scalp above the blaze instead of crossing it
    # with pale, flat cards. Alternate short wisps at the crown silhouette.
    for j in range(28):
        k = 12 + j % 4
        p = scalp(k, 11 + (j * 3) % 10, 0.5 + 0.48 * sin(1.74 * j), 0.49 + 0.46 * cos(3.1 * j))
        n = (p - Vector((0, 28, 360))).normalized()
        flow = Vector((0.45 * sin(j * 4), -1, 0.44))
        flow = (flow - n * n.dot(flow)).normalized() * (7 + 1.8 * cos(j * 7))
        lock(h, p, n, flow, 2.02, charcoal if j % 3 else buff, "head")

    # Short, swept whisker pads curve into the malar coat. At the chin,
    # the jaw weights travel with each ribbon all the way to its tip.
    for j in range(56):
        s = 1 if j % 2 else -1
        k = rng.choice([0, 1, 2, 4])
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
        lock(
            h,
            p - n * 0.88,
            n,
            flow * 0.73,
            rng.uniform(0.85, 1.47),
            buff if j % 5 == 0 else charcoal,
            chin_weight(p),
        )

    # Taper the longer sensory whiskers down to a single point.
    for s in (-1, 1):
        for j in range(12):
            p = scalp(4, 17, rng.uniform(0.25, 1), rng.random() * 0.53)
            p.x *= s
            p.y -= 0.65
            q = p + Vector((s * rng.uniform(7, 17), rng.uniform(0.8, 3.2), rng.uniform(-4.1, 1.3)))
            width = Vector((0, 0, rng.uniform(0.046, 0.098)))
            # Thin the whisker fan without disturbing the subsequent seeded groom.
            if j % 3 == 2:
                continue
            ids = []
            for t in (0, 1 / 3, 2 / 3):
                center = p.lerp(q, t) + Vector((0, 1.55, 1.94)) * (t * (1 - t))
                ids.extend(h.point(v, "head", "lock") for v in (center, center + width * (1 - t)))
            ids.append(h.point(q, "head", "lock"))
            for corners in ((0, 1, 3, 2), (2, 3, 5, 4), (4, 5, 6)):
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
    tongue = mat("tongue", (0.364, 0.187, 0.172), "tongue", rough=0.58)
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
    # The outer bands turn into the facial skin on either side of the lip.
    # Height, projection and jaw influence at the center of each band.
    bands = [
        (-1.07, -0.32, 0.98),
        (-0.79, 0.09, 0.975),
        (-0.52, 0.13, 0.956),
        (-0.39, -0.38, 0.917),
        (-0.31, -0.36, 0.877),
        (-0.26, -0.45, 0.792),
        (-0.20, -1.18, 0.645),
        (0, -2.74, 0.47),
        (0.24, -1.35, 0.165),
        (0.32, -0.4, 0.085),
        (0.45, 0.19, 0.035),
        (0.78, 0.10, 0.025),
        (1.47, -0.27, 0.015),
    ]
    previous = None
    lips = []
    half_width = (12.56, 11.86, 13.21, 12.08)[idx]
    for j in range(-11, 12):
        x = half_width * sin(j * TAU / 44)
        lateral = abs(x) / half_width
        f = 1 - lateral**2.48
        strip = []
        for dz, depth, weight in bands:
            z = (
                351
                - [0.0049, 0.0021, 0.0037, 0.0014][idx] * x * x
                - 0.18 * exp(-((x / 3.6) ** 2))
                + dz * f
            )
            z += 0.29 * sin(x * 0.36 + idx) * f + 0.23 * exp(-(((abs(x) - 4.1) / 2.9) ** 2)) * f
            if -0.4 < dz < -0.19:
                # Convex tongue roll, central sulcus and rounded sides.
                u = abs(x - 0.73) / 7.1
                depth += (0.64 - 0.58 * u**2 - 0.19 * exp(-((x / 1.6) ** 2))) * (
                    1 if -0.36 < dz < -0.21 else 0.19
                )
                weight += 0.13 * min(1, u**3) * (0.917 - weight) / 0.272
            y = front(x, 3) + (front(x, 4) - front(x, 3)) * ((z - 349) / 6)
            if dz == 0.24:
                weight -= 0.035 * min(1, abs(x / 6) ** 3) + 0.021 * cos(1.93 * x)
            # The corners stay near the maxilla. Let the mandible carry the
            # centre of the lower lip down, with an earlier taper at the sides.
            arch = 0.217 + 0.091 * lateral**2 + 0.033 * x / half_width
            draw = (1 - 0.997 * lateral ** (2.25, 2.04, 2.56, 2.11)[idx]) ** (0.89, 0.95, 0.78, 0.84)[
                idx
            ]
            jaw = arch + (weight - arch) * draw
            jaw += (0.108 + 0.027 * exp(-((x / 3.15) ** 2))) * draw * (1 - weight)
            jaw -= [0.149, 0.157, 0.133, 0.097][idx] * draw * weight
            depth += 0.24 * (1 - lateral) * (1 - weight) - 0.46 * lateral**2
            if abs(j) == 11 and strip:
                strip.append(strip[0])
            else:
                strip.append(h.point((x, y + depth * f + 0.15, z), blend("head", "jaw", jaw)))
        lips.append(strip)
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
                corners = dict(
                    zip(
                        (previous[i], previous[i + 1], strip[i + 1], strip[i]),
                        ((u, v), (u, v + dv), (u + du, v + dv), (u + du, v)),
                    )
                )
                h.face(list(corners), material, list(corners.values()))
        previous = strip

    # Join both lip rolls to the cheek and chin. Each corner terminates at
    # a common vertex, so the jaw never exposes a gap at the commissure.
    for i in face[3][13:20]:
        v = h.v[i]
        mid = clamp(1 - (v.x / 15.0) ** 2)
        v.y -= 0.46 * mid
        v.z -= 0.78 * mid
        h.w[i] = blend("head", "jaw", 0.31 + 0.49 * mid)
    for k, band in ((3, 0), (4, -1)):
        border = face[k][13:20]
        edge = [strip[band] for strip in lips]
        uv = {ix: ((j + 13) / 32, k / 17) for j, ix in enumerate(border)}
        for ix in edge:
            v = h.v[ix]
            uv[ix] = (0.5 + v.x / 201, (3 + (v.z - 349) / 6) / 17)

        def stitch(*ids):
            h.face(ids, smoke, [uv[i] for i in ids])

        # Each interval spans the closest available column of facial skin.
        cuts = (0, 4, 9, 13, 18, 22)
        for col in range(6):
            stitch(border[col], border[col + 1], edge[cuts[col]])
            if col < 5:
                for i in range(cuts[col], cuts[col + 1]):
                    stitch(edge[i], edge[i + 1], border[col + 1])
    for col, corner in ((13, lips[0][0]), (19, lips[-1][0])):
        h.face(
            (face[3][col], face[4][col], corner),
            smoke,
            [(col / 32, 3 / 17), (col / 32, 4 / 17), (0.5 + h.v[corner].x / 201, 3.3 / 17)],
        )
    # Continuous nasal pad. Stitch to the muzzle and lower orbital bridge.
    # One shared coordinate system drives the recessed alae and skin texture.
    from scripts.hero_surface import nasal_relief

    patch = {}
    half = [7.21, 6.85, 7.06, 6.99][idx]
    for j in range(11):
        z = 356.2 + j * 0.844
        k = 4 if z < 361 else 5
        for i in range(17):
            x = half * (i / 8 - 1) * (1 - 0.34 * ((j - 5) / 5) ** 2)
            y = front(x, k) + (front(x, k + 1) - front(x, k)) * (
                (z - (355 if k == 4 else 361)) / (6 if k == 4 else 5)
            )
            pad, slit, crease = nasal_relief(abs(i / 8 - 1), j / 10, exp)
            # Round off the abrupt change of slope at the tip.
            if j > 2:
                y -= 0.71 * exp(-(((z - 361) / 1.17) ** 2))
            y += (2.38 * pad - 1.31 * slit - 0.45 * crease) * (1 - (i / 8 - 1) ** 8)
            patch[i, j] = h.point((x, y, z), "head")
    coords = {v: (i / 16, j / 10) for (i, j), v in patch.items()}

    def nasal_face(*indices):
        if len(indices) == 3:
            h.face(
                indices,
                smoke,
                [(0.5 + h.v[i].x / 257, (4 + (h.v[i].z - 355) / 5.5) / 17) for i in indices],
            )
        else:
            h.face(indices, nose, [coords[i] for i in indices])

    for j in range(10):
        for i in range(16):
            nasal_face(patch[i, j], patch[i + 1, j], patch[i + 1, j + 1], patch[i, j + 1])
    for k in (4, 6):
        edge = [patch[i, 0 if k == 4 else 10] for i in range(17)]
        outside = face[k][15:18]
        for i in range(16):
            nasal_face(edge[i], edge[i + 1], outside[(i + 4) // 8])
        for i in (0, 1):
            nasal_face(outside[i], outside[i + 1], edge[4 + 8 * i])
    for col in (15, 17):
        edge = [patch[0 if col == 15 else 16, j] for j in range(11)]
        outside = [face[k][col] for k in (4, 5, 6)]
        for i in range(10):
            nasal_face(edge[i], edge[i + 1], outside[(i + 2) // 5])
        for i in (0, 1):
            nasal_face(outside[i], outside[i + 1], edge[3 + 5 * i])
    # Round the unloaded sides of each heel without moving sole contacts.
    for leg in limbs[1::2]:
        for ring in leg[9:15]:
            points = [m.v[ix].copy() for ix in ring]
            for j, ix in enumerate(ring):
                a, b = points[j - 1], points[(j + 1) % len(ring)]
                v = m.v[ix]
                v += (0.5 * (a + b) - v) * (0.18 * clamp((v.z - 4) / 7))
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
                v.y -= dorsal * 3.4 * exp(-(((v.z - 326) / 24) ** 2))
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

    def veil(base, tip, span, normal, material, start_weight, end_weight):
        """A short, lifted spray with independent skinning at both ends."""
        ids = []
        for center, w, breadth in ((base, start_weight, 1.0), (tip, end_weight, 0.68)):
            for sign in (-1, 1):
                i = m.point(center + span * (sign * breadth), w, "lock")
                m.groom_normals[i] = (normal, 0.9)
                ids.append(i)
        m.face((ids[0], ids[1], ids[3], ids[2]), material, [(0, 0), (1, 0), (1, 1), (0, 1)])

    # Short undercoat and guard strands use the same four triangles as a
    # single bent ribbon. Stagger the layers to break up the outer contour.
    hair_rng = Random(896 + idx)
    # Dark gorget, grizzled saddle, pale flecking on forelimbs and haunches.
    for j in range(357):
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
        width = rng.uniform(3.6, 5.15)
        if n.y > 0.34:
            # A finer, flatter lay on the chest with staggered tips.
            spread = (1 if n.x > 0 else -1) * rng.uniform(0.13, 0.76)
            flow = Vector((spread, -spread * n.x / max(0.45, n.y), -1)).normalized() * rng.uniform(8, 15)
            # Follow the contour of the sternum down from the neck.
            slope = (interp(k + 1) - interp(k)).normalized()
            flow -= n * (slope.dot(n) * abs(flow.z) / max(0.5, slope.z))
            if k < 12 or j % 5:
                material = buff if j % 2 else silver
        if 9 <= k <= 11 and abs(n.x) > 0.68:
            w = m.w[body[k][round(u) % 16]]
        # Keep the rotating front collar clear of stacked cards.
        if k >= 10 and (n.y > 0 or abs(n.x) > 0.85):
            continue
        axis = (interp(k + 1) - interp(k)).normalized()
        n = (n - axis * n.dot(axis)).normalized()
        flow = (flow - n * flow.dot(n)).normalized() * flow.length
        tangent = n.cross(flow).normalized()
        roll = hair_rng.uniform(-0.33, 0.33)
        outer = (tangent + n * roll).normalized()
        length = hair_rng.uniform(0.77, 1.2)
        veil(root - n * 0.32, root + flow * 0.9 + n * 3.2, tangent * width * 1.36, n, material, w, w)
        base = root + tangent * hair_rng.uniform(-3.2, 3.2)
        tip = (
            base + flow * length + n * hair_rng.uniform(4.8, 8.6) + tangent * hair_rng.uniform(-2.6, 2.6)
        )
        veil(base - n * 0.22, tip, outer * width * 1.18, n, silver if j % 4 else buff, w, w)

    # Fine secondary tufts. Taper each to a single point to avoid
    # rectangular overlaps where a highlight grazes the shoulder or cheek.
    def wisp(surface, p, q, n, span, weight, tip_weight, material):
        a = surface.point(p - span, weight, "lock")
        b = surface.point(p + span, weight, "lock")
        c = surface.point(q, tip_weight, "lock")
        for i in (a, b, c):
            surface.groom_normals[i] = (n, 0.88)
        surface.face([a, b, c], material, [(0, 0), (1, 0), (0.5, 0.98)])

    # Fan from the nape to the deltoid. Match the individual skin ring
    # weights at either end. Stagger the lengths and the depth of the tips.
    for j in range(206):
        u = (j * 0.61803399 % 1) * 16
        col = int(u)
        k = 11 + j % 3
        ix, other = body[k][col], body[k][(col + 1) % 16]
        index = ix if u % 1 < 0.5 else other
        p = m.v[ix].lerp(m.v[other], u % 1)
        n = (p - Vector((0, spec[k][1], p.z))).normalized()
        edge = (m.v[other] - m.v[ix]).normalized()
        next_index = body[k - 1][body[k].index(index)]
        flow = m.v[next_index] - m.v[index]
        end = (
            p
            + flow * rng.uniform(0.45, 0.87)
            + n * rng.uniform(2.26, 6.31)
            + edge * rng.uniform(-3.8, 3.8)
        )
        wisp(
            m,
            p - n * 0.21,
            end,
            n,
            edge * rng.uniform(1.2, 2.85),
            m.w[index],
            m.w[next_index],
            silver if j % 4 else buff,
        )

    for j in range(168):
        k = 1 + j % 9
        col = 20 + int(7 * (j * 0.61803399 % 1))
        p = scalp(k, col, rng.random(), rng.random())
        side = 1 if j % 2 else -1
        p.x *= side
        n = (p - Vector((0, 30, 374))).normalized()
        direction = Vector((side * rng.uniform(0.12, 0.53), -rng.uniform(0.15, 0.9), -1))
        edge = n.cross(direction).normalized()
        end = p + direction * rng.uniform(2.18, 5.37) + n * rng.uniform(0.10, 1.61)
        w = chin_weight(p)
        wisp(
            h, p - n * 0.32, end, n, edge * rng.uniform(0.92, 1.73), w, w, charcoal if j % 3 else silver
        )

    # Break up the short mantle at the sleeve boundary. The socket
    # perimeter turns with the torso and the tips follow the first arm loop.
    for side_index, arm_rings in enumerate(limbs[::2]):
        socket = opening(body, 9, (3, 11)[side_index], 2, 2)
        for j in range(56):
            a, b = socket[j % 8], socket[(j + 1) % 8]
            p = m.v[a].lerp(m.v[b], rng.random())
            distal = min(arm_rings[1], key=lambda i: (m.v[i] - p).length_squared)
            n = (m.v[distal] - sum((m.v[i] for i in arm_rings[1]), Vector()) / 8).normalized()
            q = p.lerp(m.v[distal], rng.uniform(0.38, 0.81)) + n * rng.uniform(1.4, 3.2)
            span = n.cross(q - p).normalized() * rng.uniform(1.18, 2.5)
            wisp(m, p - n * 0.2, q, n, span, m.w[a], m.w[distal], silver if j % 3 else buff)

    # Guard hairs follow the bind geometry through all four limb bends.
    # At each station, interpolate the cuticle position and joint weights
    # from the same pair of surface vertices.
    for rings_of_limb in limbs:
        for j in range(61):
            col = (3 * j + j // 8) % 8
            f = rng.random()
            start = rng.randrange(0, 9)
            prev = None
            for step in range(3):
                row = rings_of_limb[start + step]
                a, b = row[col], row[(col + 1) % 8]
                p = m.v[a].lerp(m.v[b], f)
                n = (p - sum((m.v[i] for i in row), Vector()) / 8).normalized()
                span = (m.v[b] - m.v[a]).normalized() * (2.67, 3.15, 2.23)[step]
                weights = {
                    key: m.w[a].get(key, 0) * (1 - f) + m.w[b].get(key, 0) * f
                    for key in sorted(set(m.w[a]) | set(m.w[b]))
                }
                pair = [m.point(p + n * (-0.39, 1.15, 2.57)[step] + span * k, weights) for k in (-1, 1)]
                for i in pair:
                    m.groom_normals[i] = (n, 0.92)
                if prev:
                    m.face(
                        [*prev, *pair[::-1]],
                        silver if j % 4 else charcoal,
                        [(0, (step - 1) / 2), (1, (step - 1) / 2), (1, step / 2), (0, step / 2)],
                    )
                prev = pair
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
                width = (m.v[b] - m.v[a]).normalized() * (2.38 - k * 0.31)
                c = p + n * (-0.34, 1.11, 1.94)[k]
                pair = [m.point(c + width * s, m.w[ix]) for s, ix in ((-1, a), (1, b))]
                for ix in pair:
                    m.groom_normals[ix] = (n, 0.9)
                if previous:
                    m.face(
                        [*previous, *pair[::-1]],
                        silver if j % 3 else buff,
                        [(0, (k - 1) * 0.5), (1, (k - 1) * 0.5), (1, k * 0.5), (0, k * 0.5)],
                    )
                previous = pair
    # Spiral the brush around the actual tail rings. Tips follow the
    # next ring through bends. Dither elevation independently of banding.
    for j in range(220):
        k = 1 + j % 29
        u = 12 * ((j * 0.618033989 + hair_rng.uniform(-0.013, 0.013)) % 1)
        col = int(u)

        def on_ring(i):
            return m.v[tr[i][col]].lerp(m.v[tr[i][(col + 1) % 12]], u - col)

        p = on_ring(k)
        q = on_ring(k + 1)
        n = (p - Vector(rows[k][0])).normalized()
        width_axis = (m.v[tr[k][(col + 1) % 12]] - m.v[tr[k][col]]).normalized()
        taper = 1 - 0.45 * clamp((k - 24) / 5)
        spread = width_axis * hair_rng.uniform(4.5, 6.4) * taper
        end = p + (q - p) * hair_rng.uniform(0.88, 1.34) + n * hair_rng.uniform(4.6, 7.9) * taper
        end += width_axis * hair_rng.uniform(-1.65, 1.65)
        pale = sin(TAU * 10.5 * (k + 0.52) / 30 + 0.34 * sin(17 * k / 30 + paint.star * 71)) > 0
        veil(
            p - n * 0.35,
            end,
            spread,
            n,
            buff if pale else charcoal,
            m.w[tr[k][col]],
            m.w[tr[k + 1][col]],
        )
    # Lay short wisps along the actual joint contours. Follow the ring weights
    # independently at each end so the hair follows flexion through the elbow.
    for rings_of_limb in limbs:
        for j in range(69):
            # End the groom before the bare palm and load-bearing heel.
            k = (j * 5 + j // 7) % 10
            col = (j * 3 + j // 8) % 8
            ids = []
            for step, width in ((0, 3.2), (1, 2.45)):
                ring = rings_of_limb[k + step]
                ix = ring[col]
                p = m.v[ix]
                n = (p - sum((m.v[v] for v in ring), Vector()) / 8).normalized()
                edge = (m.v[ring[(col + 1) % 8]] - m.v[ring[col - 1]]).normalized()
                lift = rng.uniform(2.68, 4.58) if step else -0.32
                for sign in (-1, 1):
                    point = p + n * lift + edge * (sign * width + 1.9 * sin(j * 8))
                    i = m.point(point, m.w[ix])
                    m.groom_normals[i] = (n, 0.86)
                    ids.append(i)
            m.face(
                [ids[0], ids[1], ids[3], ids[2]],
                silver if j % 3 else charcoal,
                [(0, 0), (1, 0), (1, 0.97), (0, 0.97)],
            )
    # Sparse, irregular flyaways along the quarter and elbow profiles.
    for rings_of_limb in limbs:
        for j in range(60):
            k = rng.randrange(10)
            col = j % 8
            ring = rings_of_limb[k]
            a, b = ring[col], ring[(col + 1) % 8]
            p = m.v[a].lerp(m.v[b], rng.random())
            n = (p - sum((m.v[i] for i in ring), Vector()) / 8).normalized()
            edge = (m.v[b] - m.v[a]).normalized()
            distal = rings_of_limb[k + 1][col]
            end = p + (m.v[distal] - m.v[a]) * rng.uniform(0.67, 1.23) + n * rng.uniform(2.74, 5.24)
            wisp(m, p - n * 0.37, end, n, edge * rng.uniform(1.4, 2.71), m.w[a], m.w[distal], silver)
    from scripts.hero_relief import bake

    torso = m.finish("Marmoset_" + var.name + "_Body", arm, var.scale)
    deltas = [expression_offsets(p, t, w) for p, t, w in zip(h.v, h.tags, h.w)]
    head = h.finish("head_mesh", arm, var.scale, deltas)
    bake(torso, var.scale, idx)
    bake(head, var.scale, idx)
    eyes(
        arm,
        MARMOSET_BONES,
        var.scale,
        paint,
        tuple(
            (0.28 * v + 0.72 * warm) * [0.499, 0.434, 0.565, 0.463][idx]
            for v, warm in zip(var.iris_rgb, (0.57, 0.312, 0.148))
        ),
    )
