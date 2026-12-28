# SPDX-License-Identifier: Apache-2.0
"""Caregiver. Read CC0 anatomy data only, no MakeHuman add-on dependency."""

import hashlib
import bpy
from zipfile import ZipFile
from math import sin, cos, exp, sqrt, pi

from mathutils import Vector
from scripts.hero_surface import Surface, blend, clamp, eyes, facial_offsets, digits
from rigs.skeleton_schema import CAREGIVER_BONES
import numpy as np
import gzip
from pathlib import Path

ASSETS = {
    "mh-system.zip": "b542127a8e25547c7c29c19f2d1d2adb9a664c80396ecd694095dbc8028a0107",
    "skins01_cc0.zip": "7495ab99287053bd19ff1636114e64b608994d9f7437fea6cc75ea387f96dba9",
    "base.obj": "8e761e6624b8f54536409135d1636da63b32486a90d4897f84e121d144f6fb4c",
    "african-female-young.target.gz": "1147ae55ecb0f66bade3f45176b3af187e265878322db172ad1090e9f3108e84",
    "asian-female-young.target.gz": "ee17da733288434e5b6fa120497f1fa6e72bf7faad5d694b0431d7275139170d",
    "caucasian-female-young.target.gz": "e9d6212373ac5f1e2c596fa145e363385f4d169c3c6c88ede3bab93b681af041",
}


def anatomy(path):
    for file, expected in ASSETS.items():
        with (path / file).open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != expected:
            raise ValueError(file)
    lines = (path / "base.obj").read_text().splitlines()
    verts = np.array([s.split()[1:4] for s in lines if s.startswith("v ")], float)
    for target in [path / k for k in ASSETS if k.endswith(".gz")]:
        delta = np.loadtxt(gzip.open(target))
        verts[delta[:, 0].astype(int)] += delta[:, 1:] / 3
    uv = np.array([s.split()[1:3] for s in lines if s.startswith("vt ")], float)
    body_uv = []
    groups = {}
    for s in lines:
        if s.startswith("g "):
            faces = groups.setdefault(s[2:].strip(), [])
        if s.startswith("f "):
            if faces is groups.get("body"):
                body_uv.append(uv[[int(i.split("/")[1]) - 1 for i in s.split()[1:]]])
            faces.append([int(i.split("/")[0]) - 1 for i in s.split()[1:]])
    return verts[:, [0, 2, 1]], groups, body_uv


def portrait(h, paint):
    complexion = paint.mat("complexion", (0.49, 0.268, 0.174), "skin", 1024, 0.56)

    path = Path(__file__).resolve().parents[1] / "assets/downloaded/hero"
    verts, groups, uv = anatomy(path)
    mask = np.zeros((2048, 2048), dtype=bool)
    center = verts[np.unique(groups["joint-l-eye"])].mean(0)
    coords = (verts - [0, center[1], center[2]]) * [34 / center[0], 99, 98] + [0, 104, 1662]
    mapping = {}
    for face, texcoord in zip(groups["body"], uv, strict=True):
        pts = coords[face]
        if pts[:, 2].min() < 1542 or abs(pts[:, 0]).max() > 109:
            continue
        lo = np.maximum(0, (texcoord.min(axis=0) * 2048).astype(int) - 8)
        hi = (texcoord.max(axis=0) * 2048).astype(int) + 9
        mask[lo[1] : hi[1], lo[0] : hi[0]] = True
        for i in face:
            if i in mapping:
                continue
            x, y, z = coords[i]
            # Relaxed mouth corners and open resting lids.
            front = clamp((y - 96) / 18)
            a = abs(x)
            z += (
                front
                * 1.95
                * min(a / 24, 1) ** 2
                * exp(-((max(0, a - 24) / 16) ** 2) - ((z - 1602) / 14) ** 2)
            )
            z += front * 2.05 * exp(-(((a - 34) / 14) ** 4) - ((z - 1667) / 6) ** 2)
            cap = clamp((z - 1688) / 34)
            x *= 1 - 0.12 * cap
            y += (24 - y) * 0.12 * cap
            jaw = clamp((1602 - z) / 7) * clamp((y - 42) / 67)
            if z < 1580:
                f = clamp((1580 - z) / 21) * clamp((95 - y) / 20)
                x *= 1 - 0.38 * f
                y = y * (1 - 0.54 * f) + 4 * f
            w = blend("head", "jaw", jaw) if jaw else blend("neck", "head", (z - 1543) / 39)
            mapping[i] = h.point((x, y, z), w, "face")
        h.face(
            [mapping[i] for i in face],
            complexion,
            texcoord.tolist(),
        )

    # Use only the CC0 PNG. Mask away unrelated atlas regions.
    with ZipFile(path / "skins01_cc0.zip") as archive:
        png = archive.read(
            "skins/toigo_light_skin_female_freckles/young_lightskinned_female_diffuse_freckles.png"
        )
    if (
        hashlib.sha256(png).hexdigest()
        != "8d8b7dac34f97ebdd8605b51d527ac6863685054b33e1004b3e309599542beaf"
    ):
        raise ValueError("Unexpected skin asset")
    source = paint.path / "face_src.png"
    source.write_bytes(png)
    im = bpy.data.images.load(str(source))
    pixels = np.empty(2048 * 2048 * 4, dtype=np.float32)
    im.pixels.foreach_get(pixels)
    pixels = pixels.reshape(2048, 2048, 4)
    pixels[:, :, :3] *= [0.55, 0.44, 0.405]
    pixels[~mask] = [0.4, 0.22, 0.12, 1]
    from scripts.hero_surface import bitmap

    atlas = bitmap(paint.path / "caregiver_portrait.png", pixels[:, :, :3])
    shader = complexion.node_tree.nodes.get("Principled BSDF")
    shader.inputs["Base Color"].links[0].from_node.image = atlas

    from scripts.hero_groom import accessory

    accessory(h, paint, coords, path, "ponytail01")
    accessory(h, paint, coords, path, "eyebrow001")
    for s in (-1, 1):
        # Sparse, tapered upper lashes follow the same expression field as the lids.
        rim = paint.mat("lashes", (0.048, 0.019, 0.009))
        for k in range(32):
            x = 23 + 0.72 * k
            z = 1664 + 4.1 * sin(k * pi / 32)
            y = 104 + sqrt(max(0, 14.5**2 - (34 - x) ** 2 - (z - 1662) ** 2))
            p = Vector((x * s, y + 1, z))
            h.face(
                [
                    h.point(q, "head", "lid")
                    for q in (p, p + Vector((0.72 * s, 0, 0)), p + Vector((1.5 * s, 2.5, 1.1)))
                ],
                rim,
            )


def build(arm, var, paint):
    m = Surface()
    h = Surface()
    mat = paint.mat
    skin = mat("skin", (0.49, 0.268, 0.174), "skin", 1024, 0.5)
    nail = mat("nails", (0.58, 0.31, 0.21))
    cloth = mat("field", (0.033, 0.112, 0.074), "cloth", 1024)
    fold = mat("trim", (0.057, 0.164, 0.11), "cloth", 512)
    dark = mat("canvas", (0.044, 0.055, 0.063), "cloth", 512)
    leather = mat("leather", (0.105, 0.045, 0.022), "skin", 512)
    sole = mat("tread", (0.018, 0.014, 0.011))
    brass = mat("snap", (0.36, 0.22, 0.08), rough=0.31)
    portrait(h, paint)

    def trunk(z):
        if z < 1060:
            return blend("pelvis", "spine_01", (z - 1010) / 90)
        if z < 1200:
            return blend("spine_01", "spine_02", (z - 1100) / 100)
        if z < 1330:
            return blend("spine_02", "chest", (z - 1220) / 110)
        return blend("chest", "upper_chest", (z - 1340) / 95)

    def wrinkle(k, t, q):
        return q + Vector((sin(t), cos(t), 0.5)) * (
            3.4 * sin(t * 7 + k * 0.67) + 2.3 * cos(3 * t - k * 1.7)
        )

    def torso(rows, material, n=28):
        m.loft([((0, y, z), r, d, trunk(z)) for z, y, r, d in rows], n, material, warp=wrinkle)

    # Continuous trouser seat with two leg outlets and a shared inseam.
    seat = m.loft(
        [
            ((0, y, z), r, d, trunk(z))
            for z, y, r, d in [
                (868, -4, 193, 124),
                (928, -9, 192, 129),
                (984, -7, 181, 115),
                (1042, 0, 160, 103),
            ]
        ],
        24,
        dark,
        caps=(False, True),
    )
    seam = (
        [seat[0][0]]
        + [m.point((0, y, z), "pelvis") for y, z in [(-73, 833), (-6, 822), (66, 833)]]
        + [seat[0][12]]
    )
    torso([(1008, 0, 173, 117), (1013, 0, 175, 119), (1047, 0, 168, 116)], leather)
    torso(
        [
            (1046, 0, 164, 111),
            (1062, 1, 177, 128),
            (1086, 2, 186, 132),
            (1100, 2, 180, 122),
            (1120, 3, 183, 126),
            (1160, 2, 163, 114),
            (1217, 4, 166, 116),
            (1280, 11, 181, 133),
            (1325, 12, 186, 144),
            (1365, 10, 191, 139),
            (1416, 4, 203, 113),
            (1450, 2, 208, 98),
            (1470, 0, 195, 86),
            (1491, 0, 147, 71),
            (1509, 0, 86, 63),
            (1518, 0, 62, 54),
        ],
        cloth,
    )
    m.loft(
        [
            ((0, y, z), r, d, blend("upper_chest", "neck", (z - 1490) / 38))
            for z, y, r, d in [
                (1484, 3, 76, 69),
                (1510, 5, 58, 56),
                (1552, 12, 53, 54),
                (1581, 16, 47, 46),
            ]
        ],
        22,
        skin,
    )
    torso([(1486, 5, 88, 80), (1492, 5, 91, 82), (1533, 6, 73, 67), (1536, 6, 70, 64)], fold)
    # Press studs, center seam and two flap pockets on the field shirt.
    placket = [
        (1048, 121),
        (1080, 140),
        (1116, 134),
        (1160, 122),
        (1217, 126),
        (1280, 151),
        (1325, 163),
        (1365, 156),
        (1416, 125),
        (1450, 108),
        (1480, 90),
    ]
    m.loft([((0, y, z), 10, 4, trunk(z)) for z, y in placket], 8, fold)
    for z, y in placket[1::2] + [(1029, 118)]:
        m.loft(
            [((0, y + d, z), r, r, trunk(z)) for d, r in [(2, 5), (6, 6), (8, 4)]], 10, brass, (0, 1, 0)
        )
    for s, side in [(-1, "L"), (1, "R")]:

        def b(n):
            return n + "_" + side

        def piece(rows, material, n=12, warp=None, capped=True):
            return m.loft(
                [((s * x, y, z), r, d, w) for x, y, z, r, d, w in rows],
                n,
                material,
                warp=warp,
                caps=(True, capped),
            )

        for offset in (0, 1):
            rows = (
                [(1308, 146, 37), (1325, 152, 48), (1371, 143, 48), (1383, 137, 47)]
                if not offset
                else [(1352, 156, 23), (1368, 153, 51), (1384, 143, 51)]
            )
            piece(
                [(85, y, z, r, 8, trunk(z)) for z, y, r in rows],
                fold if offset else cloth,
                10,
                lambda k, t, q: Vector((q.x, q.y - 0.37 * (s * q.x - 85), q.z)),
            )
        piece(
            [
                (48, 122, 1421, 5, 4, "upper_chest"),
                (56, 114, 1462, 35, 9, "upper_chest"),
                (53, 82, 1495, 43, 8, "upper_chest"),
                (42, 56, 1532, 27, 8, "upper_chest"),
            ],
            fold,
        )
        m.loft(
            [((s * 85, 162 + d, 1363), r, r, trunk(1363)) for d, r in [(0, 5), (4, 5), (6, 3)]],
            10,
            brass,
            (0, 1, 0),
        )
        upper, fore = b("upperarm"), b("forearm")
        piece(
            [
                (172, 3, 1475, 31, 45, blend(b("clavicle"), upper, 0.22)),
                (184, 4, 1461, 53, 73, blend(b("clavicle"), upper, 0.52)),
                (196, 5, 1437, 67, 80, upper),
                (218, 6, 1394, 68, 75, upper),
                (232, 8, 1350, 68, 72, upper),
                (246, 11, 1310, 65, 67, upper),
                (251, 10, 1297, 69, 70, upper),
                (252, 11, 1286, 62, 66, upper),
                (257, 12, 1275, 67, 69, upper),
                (261, 14, 1240, 59, 63, upper),
            ],
            cloth,
            16,
            wrinkle,
        )
        piece(
            [
                (251, 11, 1290, 69, 71, upper),
                (254, 11, 1282, 72, 74, upper),
                (265, 12, 1239, 67, 68, upper),
                (266, 11, 1232, 63, 64, upper),
            ],
            fold,
            16,
            wrinkle,
        )
        sleeve = piece(
            [
                (256, 10, 1260, 50, 50, upper),
                (272, 10, 1202, 41, 43, blend(upper, fore, 0.2)),
                (280, 10, 1180, 39, 41, blend(upper, fore, 0.5)),
                (286, 12, 1155, 44, 44, blend(upper, fore, 0.86)),
                (295, 18, 1120, 45, 47, fore),
                (315, 33, 1041, 35, 34, fore),
                (333, 45, 980, 26, 26, fore),
            ],
            skin,
            16,
            capped=False,
        )
        digits(m, s, side, skin, nail, True, forearm=sleeve[-1])
        thigh, shin, foot = b("thigh"), b("shin"), b("foot")
        leg = m.loft(
            [
                ((s * x, y, z), r, d, w)
                for x, y, z, r, d, w in [
                    (100, 4, 814, 98, 110, blend("pelvis", thigh, 0.88)),
                    (105, 9, 753, 90, 98, thigh),
                    (108, 10, 606, 74, 81, thigh),
                    (110, 16, 541, 70, 77, blend(thigh, shin, 0.16)),
                    (110, 16, 513, 76, 81, blend(thigh, shin, 0.42)),
                    (110, 10, 484, 71, 71, blend(thigh, shin, 0.66)),
                    (110, 8, 461, 75, 76, blend(thigh, shin, 0.87)),
                    (110, 0, 415, 70, 73, shin),
                    (110, -5, 351, 76, 80, shin),
                    (110, -3, 241, 63, 65, shin),
                    (110, 0, 213, 72, 73, shin),
                    (110, 1, 193, 62, 63, shin),
                    (110, 0, 156, 59, 60, shin),
                ]
            ],
            16,
            dark,
            caps=(False, True),
            warp=wrinkle,
        )
        from scripts.hero_monkey import attach

        outlet = seat[0][:13] + seam[-2:0:-1] if s < 0 else seat[0][12:] + seam[:4]
        attach(m, outlet, leg[0], dark)
        piece(
            [
                (110, 69, 0, 65, 144, foot),
                (110, 70, 9, 69, 149, foot),
                (110, 70, 28, 69, 149, foot),
                (110, 70, 33, 66, 146, foot),
            ],
            sole,
            20,
        )
        piece(
            [
                (110, 70, 28, 66, 145, foot),
                (110, 70, 49, 67, 145, foot),
                (110, 70, 67, 65, 143, foot),
                (110, 58, 84, 63, 128, foot),
                (110, 23, 107, 61, 90, blend(foot, shin, 0.36)),
                (110, 4, 143, 60, 68, shin),
                (110, 0, 177, 65, 69, shin),
                (110, 0, 192, 68, 73, shin),
            ],
            leather,
            20,
        )
        for i in range(5):
            for d in (-1, 1):
                m.spindle(
                    (s * 110 - 33, 128 - 14 * i, 98 + 16 * i),
                    (s * 110 + 33, 128 - 14 * i, 98 + 16 * i + d * 13),
                    3,
                    3,
                    sole,
                    blend(foot, shin, i / 4),
                    5,
                    tip=0.65,
                )
    m.finish("Caregiver_Body", arm, 1)
    h.finish("head_mesh", arm, 1, lambda p, t: facial_offsets(p, t, True), True)
    eyes(arm, CAREGIVER_BONES, 1, paint, (0.31, 0.143, 0.045), True)
