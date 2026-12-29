# SPDX-License-Identifier: Apache-2.0
"""Caregiver. Read CC0 anatomy data only, no MakeHuman add-on dependency."""

import hashlib
import bpy
from zipfile import ZipFile
from math import sin, cos, exp, sqrt, pi, atan2

from mathutils import Vector
from scripts.hero_surface import Surface, blend, clamp, eyes, facial_offsets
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


def grasp_offsets(sign, a, b, c, centers):
    """Piecewise curl around MCP, PIP and DIP landmarks in the rolled wrist frame.

    Four samples preserve volume through flexion. The common finger bone
    still moves the group. These independent body targets articulate the tips.
    """
    from mathutils import Quaternion

    zero = [Vector() for _ in range(8)]
    if a < -10 or c > -60:
        return zero

    # Match to a digit by distance to its measured joint chain.
    def distance(chain):
        scores = []
        for p, q in zip(chain, chain[1:]):
            d = q - p
            r = Vector((a, b, c)) - p
            scores.append((r - d * clamp(r.dot(d) / d.length_squared)).length)
        return min(scores)

    chain = min(centers, key=distance)
    if chain is centers[0]:
        return zero
    roll = 1.36
    palm = Vector((-sin(roll), cos(roll), 0))
    across = Vector((cos(roll), sin(roll), 0))
    down = Vector((0, 0, -1))

    def local(x, y, z):
        return across * (-x + 0.09 * max(0, -z - 76)) + palm * y + Vector((-0.205 * z, -0.115 * z, z))

    original = local(a, b, c)
    # Transform each phalanx about its proximal joint, distal first.
    pivots = [local(*p) for p in chain]
    angles = []
    for j, (p, q) in enumerate(zip(pivots, pivots[1:])):
        d = (q - p).normalized()
        angles.append([1.05, 2.36, 3.25][j] - atan2(d.dot(palm), d.dot(down)))
    for k in range(4):
        pos = original.copy()
        for j in (2, 1, 0):
            angle = angles[j] - (angles[j - 1] if j else 0)
            f = clamp((chain[j].z - c + 6) / 12)
            rot = Quaternion(down.cross(palm), angle * (k + 1) / 4)
            pos = pos.lerp(pivots[j] + rot @ (pos - pivots[j]), f)
        # Tuck the outer fingertips toward the middle digit as the grip closes.
        spread = (chain[0].x - 13) * 0.48 * clamp((-c + chain[0].z) / 42)
        d = pos - original + across * spread * ((k + 1) / 4)
        zero[(0 if sign < 0 else 4) + k] = Vector((sign * d.x, d.y, d.z))
    return zero


def forearms(body, verts, groups, uv, material, mask, nail):
    """Refit the CC0 hands in a wrist frame. Collapse each arm before skinning."""

    def marker(name):
        return verts[np.unique(groups["joint-l-" + name])].mean(0)

    def unit(v):
        return v / np.linalg.norm(v)

    wrist = marker("hand")
    z = unit(wrist - marker("finger-3-1"))
    y = unit(np.cross(marker("finger-5-1") - marker("finger-2-1"), -z))
    x = unit(np.cross(y, z))
    points = (verts - wrist) @ np.array([x, -y, z]).T * 92
    centers = [
        [Vector((marker(f"finger-{i}-{j}") - wrist) @ np.array([x, -y, z]).T * 92) for j in (1, 2, 3, 4)]
        for i in (2, 3, 4, 5)
    ]
    selected = []
    tex = []
    for face, coords in zip(groups["body"], uv, strict=True):
        if (
            verts[face, 0].min() < 2.05
            or points[face, 2].min() > 290
            or np.abs(points[face, 1]).max() > 95
            or points[face, 2].min() < -180
        ):
            continue
        selected.append(face)
        tex.extend(coords)
        include(mask, coords)
    indices, local = np.unique(selected, return_inverse=True)
    mesh = bpy.data.meshes.new("Forearm source")
    mesh.from_pydata(points[indices].tolist(), [], local.reshape(-1, 4).tolist())
    mesh.uv_layers.new().data.foreach_set("uv", np.asarray(tex, dtype="f").ravel())
    source = bpy.data.objects.new("Hand fit", mesh)
    bpy.context.collection.objects.link(source)
    mod = source.modifiers.new("Retain knuckles", "DECIMATE")
    mod.ratio = min(1, 1820 / (2 * len(selected)))
    mod.use_collapse_triangulate = True
    tmp = source.evaluated_get(bpy.context.evaluated_depsgraph_get())
    simplified = tmp.data
    for s, side in [(-1, "_L"), (1, "_R")]:
        hand = "hand" + side
        mapping = []
        for v in simplified.vertices:
            a, b, c = v.co
            # Wrist to elbow is 240 mm in the canonical rig.
            t = clamp(c / 192.24)
            up = max(0, c - 192.24)
            # Rotate the upper arm around the source elbow into our sleeve.
            # A smooth transition keeps the elbow round instead of shearing it.
            u = clamp((c - 146 - 0.35 * (a + 22.83)) / 73)
            angle = 0.58 * u * u * (3 - 2 * u)
            radial = (a + 22.83 * t) * cos(angle) + (c - 192.24) * sin(angle)
            height = -(a + 22.83 * t) * sin(angle) + (c - 192.24) * cos(angle)
            # The source is the left arm. In our +Y-forward bind space its
            # lateral coordinate must be reflected for the right arm, then
            # the two completed fits are mirrored about the sagittal plane.
            # Distribute the roll up the forearm instead of twisting the wrist.
            reach = max(0, -c)
            lateral = -radial
            palm = b - 7.62 * t - 0.03 * up
            Z = 940 + c + 47.76 * t + height - (c - 192.24)
            # Keep the hand in the native relaxed shape. The index and
            # middle digits diverge from their metacarpal heads, not the wrist.
            if a < -43:
                # Add volume to the thumb pad and reduce the shear at the tip.
                pad = clamp((-a - 43) / 8) * clamp((reach - 54) / 11)
                lateral += pad * (lateral - 54) * 0.15
                palm += pad * (0.14 * (b - 43) - 0.32 * (reach - 58))
            if reach > 76:
                lateral += 0.09 * (reach - 76) if a > 0 else 0
            if reach > 85 and -39 < a < -11:
                palm -= 0.35 * (reach - 85)
            roll = 1.36 * (1 - clamp(c / 180))
            X = (
                340
                + 0.205 * reach
                - 60 * t
                - 0.36 * max(0, height)
                + lateral * cos(roll)
                - palm * sin(roll)
            )
            Y = 50 + 0.115 * reach - 40 * t + lateral * sin(roll) + palm * cos(roll)
            # Pull hidden upper arm into the cuff to prevent poke-through.
            if Z > 1145:
                cover = clamp((Z - 1150) / 94)
                axis = (180 + 0.36 * (1450 - Z)) * 0.965
                reach = max(1, sqrt((X - axis) ** 2 + (Y - 10) ** 2))
                factor = min(1, (42 - 11 * cover) / reach)
                X = axis + (X - axis) * factor
                Y = 10 + (Y - 10) * factor
            if c > -13:
                w = (
                    blend(hand, "forearm" + side, (c + 13) / 32)
                    if c < 100
                    else blend("forearm" + side, "upperarm" + side, (c - 162) / 58)
                )
            else:
                thumb = clamp((-a - 22) / 15) * clamp((b - 4) / 13) if c > -76 or a < -40 else 0
                if c < -76 and a > -40:
                    thumb = 0
                if thumb:
                    curl = clamp((-c - 51) / 20)
                    w = {
                        hand: 1 - thumb,
                        "thumb" + side: thumb * (1 - curl),
                        "thumb_tip" + side: thumb * curl,
                    }
                elif a < -10 and c < -58:
                    f = clamp((-c - 76) / 22)
                    curl = clamp((-c - 105) / 21)
                    w = {hand: 1 - f, "index" + side: f * (1 - curl), "index_tip" + side: f * curl}
                else:
                    w = blend(hand, "fingers" + side, (-c - 72) / 34)
            mapping.append(body.point((s * X, Y, Z), w, grasp_offsets(s, a, b, c, centers)))
        # Relax stretched webbing without changing the finger centerline.
        edge_indices = np.array([e.vertices[:] for e in simplified.edges])
        rest = np.array([body.v[i][:] for i in mapping])
        i0, i1 = edge_indices.T
        lengths = np.linalg.norm(rest[i0] - rest[i1], axis=1)
        for step in range(4):
            key = step if s < 0 else step + 4
            target = rest + np.array([body.tags[i][key][:] for i in mapping])
            # Ease the ridge at the outer knuckles in the grip samples.
            distal = (rest[:, 2] < 849) & (np.linalg.norm(target - rest, axis=1) > 5)
            for _ in range(2):
                avg = np.zeros_like(target)
                np.add.at(avg, i0, target[i1])
                np.add.at(avg, i1, target[i0])
                avg /= np.bincount(edge_indices.ravel(), minlength=len(avg))[:, None]
                target[distal] += 0.14 * (avg - target)[distal]
            for _ in range(20):
                delta = target[i0] - target[i1]
                actual = np.linalg.norm(delta, axis=1)
                correction = (
                    delta
                    * (1 - np.clip(actual, 0.63 * lengths, 1.46 * lengths) / np.maximum(actual, 1e-9))[
                        :, None
                    ]
                )
                np.add.at(target, i0, -0.22 * correction)
                np.add.at(target, i1, 0.22 * correction)
            for i, d in zip(mapping, target - rest):
                body.tags[i][key] = Vector(d)
        # Smooth only the fitted elbow, preserving anatomical hand detail.
        edges = [set() for i in mapping]
        for edge in simplified.edges:
            a, b = edge.vertices
            edges[a].add(mapping[b])
            edges[b].add(mapping[a])
        # Smooth abrupt transitions in the webbing while keeping tip weights exact.
        for _ in range(5):
            changes = {}
            for i, adj in zip(mapping, edges):
                if not adj or not 819 < body.v[i].z < 896:
                    continue
                weights = {}
                for j in adj:
                    for key, value in body.w[j].items():
                        weights[key] = weights.get(key, 0) + 0.45 * value / len(adj)
                for key, value in body.w[i].items():
                    weights[key] = weights.get(key, 0) + 0.55 * value
                changes[i] = weights
            for i, w in changes.items():
                body.w[i] = w
        for step in range(3):
            adjusted = {}
            for i, adj in zip(mapping, edges):
                v = body.v[i]
                if 1120 < v.z < 1275 and adj:
                    adjusted[i] = v.lerp(sum((body.v[j] for j in adj), Vector()) / len(adj), 0.34)
            for i, v in adjusted.items():
                body.v[i] = v
        for face in simplified.polygons:
            body.face(
                [mapping[i] for i in face.vertices],
                material,
                [tuple(simplified.uv_layers.active.data[i].uv) for i in face.loop_indices],
            )
        # Drape small nail plates on the fitted distal phalanges. Sampling
        # barycentric weights keeps the keratin attached through grip morphs.
        from mathutils.bvhtree import BVHTree
        from mathutils.geometry import barycentric_transform

        surface = BVHTree.FromPolygons(
            [v.co for v in simplified.vertices],
            [f.vertices[:] for f in simplified.polygons],
            all_triangles=True,
        )
        thumb = [
            Vector((marker(f"finger-1-{j}") - wrist) @ np.array([x, -y, z]).T * 92) for j in (1, 2, 3, 4)
        ]
        for digit, chain in enumerate([thumb, *centers]):
            axis = (chain[-1] - chain[-2]).normalized()
            out = Vector((-1, -0.32, 0) if not digit else (0, -1, 0))
            across = axis.cross(out).normalized()
            out = across.cross(axis)
            tip = chain[-1].lerp(chain[-2], 0.39)
            width = [4.05, 3.5, 3.65, 3.4, 2.92][digit]
            rows = []
            for length, f in ((-1, 0.57), (-0.56, 1), (0.58, 0.97), (1, 0.68)):
                row = []
                for off in (-1, 0, 1):
                    p = tip + axis * (length * width * 1.33) + across * (width * off * f)
                    hit, _, poly, _ = surface.ray_cast(p + out * 11, -out, 18)
                    if hit is None:
                        break
                    ids = simplified.polygons[poly].vertices
                    weights = barycentric_transform(
                        hit,
                        *(simplified.vertices[i].co for i in ids),
                        Vector((1, 0, 0)),
                        Vector((0, 1, 0)),
                        Vector((0, 0, 1)),
                    )
                    refs = [mapping[i] for i in ids]

                    def interpolate(values):
                        return sum((a * v for a, v in zip(weights, values)), Vector())

                    center = interpolate([body.v[i] for i in refs])
                    normal = (
                        (body.v[refs[1]] - body.v[refs[0]])
                        .cross(body.v[refs[2]] - body.v[refs[0]])
                        .normalized()
                    )
                    if (
                        normal.dot(
                            Vector(
                                (
                                    s * (-cos(1.36) * out.x - sin(1.36) * out.y),
                                    -sin(1.36) * out.x + cos(1.36) * out.y,
                                    out.z,
                                )
                            )
                        )
                        < 0
                    ):
                        normal.negate()
                    w = {}
                    for a, i in zip(weights, refs):
                        for bone, value in body.w[i].items():
                            w[bone] = w.get(bone, 0) + a * value
                    tags = [interpolate([body.tags[i][k] for i in refs]) for k in range(8)]
                    row.append(body.point(center + normal * (0.24 + 0.49 * (1 - abs(off))), w, tags))
                rows.append(row)
            # Fit the rigid rotation of the plate to each moving patch.
            # Single-sample normal offsets otherwise stretch in a closed grip.
            ids = [i for row in rows for i in row]
            assert len(ids) == 12
            plate = np.array([body.v[i][:] for i in ids])
            for k in range(8):
                moves = np.array([body.tags[i][k][:] for i in ids])
                if not np.any(moves):
                    continue
                target = plate + moves
                relative = plate - plate.mean(0)
                u, _, vt = np.linalg.svd(relative.T @ (target - target.mean(0)))
                u[:, -1] *= np.linalg.det(u @ vt)
                for i, off in zip(ids, relative @ u @ vt + target.mean(0) - plate):
                    body.tags[i][k] = Vector(off)
            for before, after in zip(rows, rows[1:]):
                for i in range(min(len(before), len(after)) - 1):
                    body.face([before[i], before[i + 1], after[i + 1], after[i]], nail)
    bpy.data.objects.remove(source, do_unlink=True)
    bpy.data.meshes.remove(mesh)


def include(mask, texcoord):
    lo = np.maximum(0, (texcoord.min(axis=0) * 2048).astype(int) - 8)
    hi = (texcoord.max(axis=0) * 2048).astype(int) + 9
    mask[lo[1] : hi[1], lo[0] : hi[0]] = True


def portrait(h, body, paint):
    complexion = paint.mat("complexion", (0.49, 0.268, 0.174), "skin", 1024, 0.56)

    path = Path(__file__).resolve().parents[1] / "assets/downloaded/hero"
    verts, groups, uv = anatomy(path)
    mask = np.zeros((2048, 2048), dtype=bool)
    forearms(
        body, verts, groups, uv, complexion, mask, paint.mat("nail", (0.253, 0.126, 0.092), rough=0.39)
    )
    center = verts[np.unique(groups["joint-l-eye"])].mean(0)
    coords = (verts - [0, center[1], center[2]]) * [34 / center[0], 99, 98] + [0, 104, 1662]
    mapping = {}
    for face, texcoord in zip(groups["body"], uv, strict=True):
        pts = coords[face]
        if pts[:, 2].min() < 1486 or abs(pts[:, 0]).max() > 109:
            continue
        include(mask, texcoord)
        for i in face:
            if i in mapping:
                continue
            x, y, z = coords[i]
            # Relaxed mouth corners and open resting lids.
            front = clamp((y - 96) / 18)
            a = abs(x)
            z += (
                front
                * 1.36
                * sin(pi / 2 * min(a / 26, 1)) ** 2
                * exp(-((max(0, a - 24) / 16) ** 2) - ((z - 1602) / 14) ** 2)
            )
            z += front * 1.8 * exp(-(((a - 34) / 14) ** 4) - ((z - 1667) / 6) ** 2)
            cap = clamp((z - 1688) / 34)
            x *= 1 - 0.12 * cap
            y += (24 - y) * 0.12 * cap
            jaw = clamp((1602 - z) / 7) * clamp((y - 42) / 67)
            # Continue the atlas and the native jaw-to-nape topology into the shirt.
            f = clamp((1575 - z) / 67)
            x *= 1 - 0.15 * f
            y -= f * 8
            tuck = clamp((1528 - z) / 29)
            x *= 1 - 0.38 * tuck
            y *= 1 - 0.38 * tuck
            z += 1.55 * front * exp(-((a / 6) ** 2) - ((z - 1602) / 6) ** 2)
            w = (
                blend("head", "jaw", jaw)
                if jaw
                else (
                    blend("upper_chest", "neck", (z - 1490) / 44)
                    if z < 1534
                    else blend("neck", "head", (z - 1534) / 58)
                )
            )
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

    from scripts.hero_groom import accessory, feather

    start = len(h.faces)

    accessory(h, paint, coords, path, "ponytail01")
    feather(h, paint, start)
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
    cloth = mat("field", (0.153, 0.235, 0.56), "cloth", 1024)
    fold = mat("trim", (0.105, 0.16, 0.357), "cloth", 512)
    dark = mat("canvas", (0.083, 0.096, 0.125), "cloth", 512)
    leather = mat("leather", (0.105, 0.045, 0.022), "skin", 512)
    sole = mat("tread", (0.018, 0.014, 0.011))
    brass = mat("snap", (0.36, 0.22, 0.08), rough=0.31)
    portrait(h, m, paint)

    garment_start = len(m.v)
    trouser_rows = []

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
            3.4 * sin(t * 7 + k * 0.67)
            + 2.5 * cos(3 * t - k * 1.7)
            + 6.5 * sin(k * 2.8 + 2 * t) * max(0, -cos(t)) * exp(-(((q.z - 489) / 52) ** 2))
            + 5.8 * cos(k * 2.9 + 3 * t) * exp(-(((q.z - 206) / 46) ** 2))
            + 5.1 * cos(k * 2.3 + t * 6) * exp(-(((q.z - 1340) / 110) ** 2))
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
            (1504, 0, 79, 57),
            (1508, 0, 58, 44),
        ],
        cloth,
    )
    # The stand drops at the throat and stays higher at the nape.
    m.loft(
        [
            ((0, 3, z), r, d, "upper_chest")
            for z, r, d in [(1480, 91, 82), (1493, 94, 83), (1529, 80, 73), (1532, 78, 71)]
        ],
        24,
        fold,
        warp=lambda k, t, p: p - Vector((0, 0, 14 * max(0, cos(t)) ** 4)),
    )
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
    m.loft([((0, y, z), 10, 2, trunk(z)) for z, y in placket], 8, fold)
    m.loft(
        [((0, y, 1028), r, d, "pelvis") for y, r, d in [(116, 25, 14), (123, 26, 14), (124, 20, 9)]],
        8,
        brass,
        (0, 1, 0),
    )
    for z, y in placket[1::2]:
        m.loft(
            [((0, y + d, z), r, r, trunk(z)) for d, r in [(0, 5), (3, 5), (5, 4)]], 10, brass, (0, 1, 0)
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
                [(1302, 139, 30), (1313, 144, 44), (1350, 148, 45), (1380, 136, 45)]
                if not offset
                else [(1351, 152, 12), (1363, 150, 47), (1382, 139, 47)]
            )
            piece(
                [(85, y, z, r, 2.5, trunk(z)) for z, y, r in rows],
                fold if offset else cloth,
                10,
                lambda k, t, q: Vector(
                    (q.x, q.y - 0.422 * (s * q.x - 85) - 0.0024 * (s * q.x - 85) ** 2, q.z)
                ),
            )
        piece(
            [
                (71, 109, 1431, 4, 2, "upper_chest"),
                (57, 99, 1456, 23, 3, "upper_chest"),
                (52, 79, 1489, 33, 3, "upper_chest"),
                (42, 68, 1521, 27, 2, "upper_chest"),
            ],
            fold,
            warp=lambda k, t, p: Vector((p.x, p.y - 0.36 * (abs(p.x) - 53), p.z)),
        )
        # Belt keepers and a reinforced hem on each folded sleeve.
        piece(
            [
                (94, 101, 1004, 9, 3, "pelvis"),
                (94, 104, 1026, 9, 4, "pelvis"),
                (94, 99, 1050, 9, 3, "pelvis"),
            ],
            dark,
            6,
            warp=lambda k, t, p: Vector((p.x, p.y - 0.44 * (abs(p.x) - 94), p.z)),
        )
        m.loft(
            [((s * 85, 153 + d, 1366), r, r, trunk(1363)) for d, r in [(0, 5), (4, 5), (6, 3)]],
            10,
            brass,
            (0, 1, 0),
        )
        upper = b("upperarm")
        piece(
            [
                (159, 3, 1473, 24, 34, blend(b("clavicle"), upper, 0.22)),
                (173, 4, 1460, 49, 64, blend(b("clavicle"), upper, 0.52)),
                (186, 5, 1434, 65, 78, blend(b("clavicle"), upper, 0.76)),
                (207, 6, 1417, 67, 78, upper),
                (218, 6, 1394, 68, 75, upper),
                (232, 8, 1350, 68, 72, upper),
                (246, 11, 1310, 65, 67, upper),
                (251, 10, 1297, 69, 70, upper),
                (252, 11, 1286, 62, 66, upper),
                (257, 12, 1275, 63, 65, upper),
                (261, 14, 1250, 55, 56, upper),
            ],
            cloth,
            16,
            wrinkle,
        )
        piece(
            [
                (256, 11, 1271, 67, 68, upper),
                (258, 11, 1266, 70, 71, upper),
                (265, 12, 1239, 67, 68, upper),
                (266, 11, 1232, 63, 64, upper),
            ],
            fold,
            16,
            wrinkle,
        )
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
                    (110, 1, 196, 58, 59, shin),
                    (110, 0, 161, 46, 47, shin),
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
        trouser_rows.extend(leg)
        boot_start = len(m.v)
        piece(
            [
                (110, 69, 0, 65, 144, foot),
                (110, 70, 9, 69, 149, foot),
                (110, 70, 28, 69, 149, foot),
                (110, 70, 33, 66, 146, foot),
            ],
            sole,
            18,
        )
        piece(
            [
                (110, 70, 28, 66, 145, foot),
                (110, 70, 49, 67, 145, foot),
                (110, 70, 67, 65, 142, foot),
                (110, 58, 84, 63, 128, foot),
                (110, 23, 107, 61, 90, blend(foot, shin, 0.36)),
                (110, 4, 143, 60, 68, shin),
                (110, 0, 177, 69, 73, shin),
                (110, 0, 194, 71, 75, shin),
            ],
            leather,
            18,
        )
        for j in range(boot_start, len(m.v)):
            v = m.v[j]
            v.x = s * 110 + (v.x - s * 110) * 0.89
            v.y = 14 + (v.y - 14) * 0.91
            if v.z < 100:
                v.z *= 0.88
            if v.y > 104 and v.z <= 85:
                m.w[j] = blend(foot, b("toes"), (v.y - 104) / 67)
        for i in range(5):
            for d in (-1, 1):
                # Flat woven laces lie close to the curved vamp.
                prev = None
                for t in (-1, 0, 1):
                    z = 100 + i * 15 + d * 6 * t
                    y = 125 - 1.36 * (z - 100) + 0.006 * (z - 100) ** 2 - 10 * t * t
                    row = [
                        m.point((s * 110 + 29 * t, y, z + o), blend(foot, shin, i / 4)) for o in (-2, 2)
                    ]
                    if prev:
                        m.face([*prev, *row[::-1]], sole)
                    prev = row
    # A closer-cut field shirt and trousers. Keep the sleeve centerlines over
    # the shoulder pivots and preserve cuff clearance around the forearm.
    for vertex_id, (v, w) in enumerate(zip(m.v, m.w)):
        x, y, z = v
        s = 1 if x > 0 else -1
        if (
            vertex_id >= garment_start
            and any(key.startswith(("upperarm", "clavicle")) for key in w)
            and z > 1215
        ):
            center = 180 + 0.36 * (1450 - z)
            v.x = s * (center * 0.965 + (abs(x) - center) * 0.66)
            v.y *= 0.69
        elif any(key.startswith(("pelvis", "spine", "chest", "upper_chest")) for key in w):
            f = clamp((1520 - z) / 105)
            v.x *= 1 - 0.16 * f
            v.y *= 1 - 0.155 * f
        elif any(key.startswith(("thigh", "shin")) for key in w):
            f = clamp((z - 180) / 230)
            v.x = s * (110 + (abs(x) - 110) * (1 - 0.14 * f) - 12 * clamp((z - 520) / 300))
            v.y *= 1 - 0.14 * f
    # Spread load from the raised arm into the shoulder instead of a hard hinge.
    for j in range(garment_start, len(m.v)):
        x, y, z = m.v[j]
        side = "_L" if x < 0 else "_R"
        if "upperarm" + side in m.w[j] and z > 1380:
            w = clamp(0.45 + (abs(x) - 177) / 130 + (1440 - z) / 125)
            m.w[j] = blend("clavicle" + side, "upperarm" + side, w)
    # Ease the sleeve cap into the shoulder and remove sharp circumferential ridges.
    neighbor = {}
    for poly in m.faces:
        for j, i in enumerate(poly):
            if i >= garment_start and any(k.startswith(("upperarm", "clavicle")) for k in m.w[i]):
                neighbor.setdefault(i, set()).update([poly[j - 1], poly[(j + 1) % len(poly)]])
    for _ in range(2):
        smooth = {i: sum((m.v[j] for j in adj), Vector()) / len(adj) for i, adj in neighbor.items()}
        for i, target in smooth.items():
            if m.v[i].z > 1300:
                m.v[i] = m.v[i].lerp(target, 0.42)
    # Diagonal compression folds bunch above the belt, cuffs and knees.
    for v in m.v[garment_start:]:
        x, y, z = v
        if abs(x) < 170 and 1055 < z < 1260:
            v.y += sin(z * 0.143 + x * 0.041 + sin(x * 0.052)) * 5.4 * exp(-(((z - 1108) / 62) ** 2))
        if 186 < z < 765:
            v.y += (
                sin(z * 0.132 + x * 0.037)
                * 3.5
                * (exp(-(((z - 492) / 71) ** 2)) + exp(-(((z - 232) / 55) ** 2)))
            )
    # Diffuse sharp ridges around knee and ankle folds without smoothing
    # across the waist or the top edge of the boots.
    for face in m.faces:
        if not all(193 < m.v[i].z < 628 for i in face):
            continue
        for j, i in enumerate(face):
            neighbor.setdefault(i, set()).update([face[j - 1], face[(j + 1) % len(face)]])
    for _ in range(2):
        updates = {}
        for i, adj in neighbor.items():
            v = m.v[i]
            if 200 < v.z < 569:
                target = sum((m.v[j] for j in adj), Vector()) / len(adj)
                target.z = v.z
                updates[i] = v.lerp(target, 0.25)
        for i, v in updates.items():
            m.v[i] = v
    # The shoulders compress into the cap of each sleeve.
    for j in neighbor:
        v = m.v[j]
        if v.z > 1412:
            v.z += 10 * exp(-(((v.z - 1452) / 31) ** 2))
        if 1200 < v.z < 1296:
            v.z += 0.14 * (abs(v.x) - 255)
    # A shared cloth projection avoids resetting weave density at the leg outlets.
    corner = 0
    for face, material in zip(m.faces, m.ids):
        if m.mats[material] == dark:
            for j, i in enumerate(face):
                x, y, z = m.v[i]
                m.uv[corner + j] = ((x + 0.37 * y) / 430, z / 430)
        corner += len(face)

    # Tailor the completed garments together so the belt, placket and
    # fasteners follow the waist. Stop below the bust and above the hips.
    def ease(t):
        t = clamp(t)
        return t * t * (3 - 2 * t)

    for i in range(garment_start, len(m.v)):
        v = m.v[i]
        if 928 < v.z < 1270 and any(key.startswith(("pelvis", "spine")) for key in m.w[i]):
            amount = ease((v.z - 928) / 175) * ease((1270 - v.z) / 110)
            v.x *= 1 - 0.06 * amount
            v.y *= 1 - 0.04 * amount

        # Shape the shirt front, pockets and placket as one draped surface.
        # Leave the sleeves, back, collar and fitted waist in their original positions.
        if (
            1230 < v.z < 1430
            and v.y > 0
            and any(key in ("spine_02", "chest", "upper_chest") for key in m.w[i])
        ):
            height = ease((v.z - 1230) / 100) * ease((1430 - v.z) / 95)
            front = height * ease(v.y / 80)
            fullness = exp(-(((abs(v.x) - 69) / 54) ** 2))
            # Ease the center fold below the pocket flaps so the button
            # strip bends gradually across the widest part of the shirt.
            relief = exp(-((v.x / 30) ** 2) - ((v.z - 1325) / 28) ** 2)
            v.y += front * (11 + 15 * fullness - 3.6 * relief)
            v.x *= 1 + 0.046 * height * ease(v.y / 36)

    # Narrow each leg around its own centerline, fading out at seat and boot.
    for row in trouser_rows:
        center = sum((m.v[i] for i in row), Vector()) / len(row)
        amount = ease((center.z - 215) / 125) * ease((820 - center.z) / 90)
        for i in row:
            v = m.v[i]
            v.x += (center.x - v.x) * 0.025 * amount
            v.y += (center.y - v.y) * 0.025 * amount

    m.finish(
        "Caregiver_Body",
        arm,
        1,
        lambda p, t: t or [(0, 0, 0)] * 8,
        targets=[f"grip_{side}_{step}" for side in ("L", "R") for step in (25, 50, 75, 100)],
    )
    h.finish("head_mesh", arm, 1, lambda p, t: facial_offsets(p, t, True), True)
    eyes(arm, CAREGIVER_BONES, 1, paint, (0.31, 0.143, 0.045), True)
