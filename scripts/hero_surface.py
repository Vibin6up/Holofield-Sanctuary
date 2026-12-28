# SPDX-License-Identifier: Apache-2.0
"""Deterministic ring surfaces, skin data and baked bitmap materials. Units here are mm."""

from math import pi, sin, cos, sqrt, exp
import bpy
import bmesh
import numpy as np
from mathutils import Vector

TAU = 2 * pi
EXPRESSIONS = ("happy", "sad", "scared", "mad", "loving")


def clamp(x):
    return min(1.0, max(0.0, x))


def blend(a, b, t):
    return {a: 1 - clamp(t), b: clamp(t)}


def bitmap(path, rgb, raw=False):
    h, w = rgb.shape[:2]
    im = bpy.data.images.new(path.stem, w, h, alpha=False)
    if raw:
        im.colorspace_settings.name = "Non-Color"
    rgba = np.ones((h, w, 4), np.float32)
    rgba[:, :, :3] = np.clip(rgb, 0, 1)
    im.pixels.foreach_set(rgba.ravel())
    im.filepath_raw = str(path)
    im.file_format = "PNG"
    im.save()
    return im


class Paint:
    def __init__(self, path, name):
        self.path = path
        self.name = name
        self.cache = {}
        self.maps = {}

    def mat(self, key, color, kind="", size=256, rough=0.61):
        if key in self.cache:
            return self.cache[key]
        mat = bpy.data.materials.new(self.name + "_" + key)
        self.cache[key] = mat
        mat.use_nodes = True
        tree = mat.node_tree
        shader = tree.nodes.get("Principled BSDF")
        shader.inputs["Base Color"].default_value = (*color, 1)
        shader.inputs["Roughness"].default_value = rough
        if not kind:
            return mat

        def connect(img, socket, x, y):
            node = tree.nodes.new("ShaderNodeTexImage")
            node.image = img
            node.location = (x, y)
            tree.links.new(node.outputs[0], socket)

        y, x = np.mgrid[:size, :size].astype("f") / size
        rng = np.random.default_rng(321)
        noise = rng.standard_normal(x.shape, dtype="f")
        if kind == "eye":
            # Equatorial +Y meridian, circular iris in the frontal projection.
            u = (x - 0.5) * TAU
            v = (y - 0.5) * pi
            r = np.hypot(np.sin(u) * np.cos(v), np.sin(v))
            a = np.arctan2(np.sin(v), np.sin(u) * np.cos(v))
            if self.name == "caregiver":
                r = r * 1.55
            dark = np.array([0.003, 0.002, 0.002])
            strands = (
                0.78 + 0.19 * np.sin(78 * a + 9 * r) + 0.11 * np.sin(137 * a - 17 * r) + 0.08 * noise
            )
            iris = strands[:, :, None] * color
            iris *= np.clip((0.75 - r) * 17, 0.07, 1)[:, :, None]
            iris[r < 0.38] = dark
            rgb = np.where(((r < 0.755) & (abs(u) < 1.57))[:, :, None], iris, [0.72, 0.65, 0.55])
            if self.name == "caregiver":
                rgb += (0.46 * np.exp(-((u - 0.124) ** 2 + (v - 0.14) ** 2) / 0.0032))[:, :, None]
            shader.inputs["Coat Weight"].default_value = 1
            shader.inputs["Coat Roughness"].default_value = 0.045
        else:
            if kind == "skin":
                field = noise * 0.062
            elif kind == "cloth":
                field = noise * 0.115 + 0.082 * np.sin(x * TAU * size / 4) * np.sin(y * TAU * size / 4)
            else:
                # Anisotropic multi-scale streaks, broken along the hair shaft.
                field = np.zeros_like(x)
                for count, length, gain in [
                    (size, 55, 0.32),
                    (size // 3, 31, 0.14),
                    (size // 10, 18, 0.08),
                ]:
                    grid = rng.standard_normal((length, count), dtype="f")
                    s = (
                        x + 0.009 * np.sin(12 * y + np.sin(18 * x) * 2) + 0.003 * np.sin(29 * y + 17 * x)
                    ) * count
                    t = y * length + 0.7 * np.sin(52 * x)
                    i, j = np.floor(s).astype(int), np.floor(t).astype(int)
                    for dx in (0, 1):
                        for dy in (0, 1):
                            field += (
                                gain
                                * grid[(j + dy) % length, (i + dx) % count]
                                * (1 - abs(s - i - dx))
                                * (1 - abs(t - j - dy))
                            )
                field += 0.096 * noise
                if kind in ("coat", "agouti"):
                    # Mottled dark tips over a warm undercoat.
                    islands = np.sin(72 * x + 3 * np.cos(y * 19)) + np.sin(53 * y + np.sin(43 * x) * 3)
                    field += 0.13 * islands + 0.15 * np.sin(129 * y + islands * 3 + field * 8)
                shader.inputs["Sheen Weight"].default_value = 0.16
            rgb = (1 + field[:, :, None]) * color
            if kind == "coat":
                belly = np.exp(-(((x - 0.5) / 0.172) ** 4)) * np.clip((y - 0.06) * 10, 0, 1)
                rgb *= 1 + (0.22 * np.sin(46 * y + 2 * np.sin(12 * x)) * (1 - belly))[:, :, None]
                rgb = rgb * (1 - belly[:, :, None]) + self.belly * ((1 + field) * belly)[:, :, None]
            if kind == "tail":
                f = np.clip(
                    6 * np.sin(10.5 * TAU * y + 0.12 * np.sin(13 * x) + field * 0.65) + 0.5, 0, 1
                )[:, :, None]
                rgb = rgb * (1 - f) + self.light * f * (1 + field[:, :, None])
            if kind == "face":
                # Dark mask, pale central forehead star and silver temples.
                blaze = np.clip(
                    (
                        self.star * (1 - ((y - 0.72) * 7) ** 2)
                        + field * 0.026
                        - abs(x - 0.5 + 0.01 * np.sin(41 * y))
                    )
                    * 44,
                    0,
                    1,
                )
                mask = np.clip((0.19 - np.hypot(x - 0.5, (y - 0.48) * 0.45) + field * 0.016) * 30, 0, 1)
                rgb = rgb * (1 - mask[:, :, None]) + np.array([0.16, 0.085, 0.057]) * mask[:, :, None]
                rgb = rgb * (1 - blaze[:, :, None]) + (0.84 * (1 + field) * blaze)[:, :, None]
            group = (
                kind if kind in ("skin", "cloth") else "hair",
                size,
            )
            if group not in self.maps:
                dy, dx = np.gradient(field)
                n = np.stack((-dx, -dy, np.ones_like(x)), axis=2)
                n = 0.5 + 0.5 * n / np.linalg.norm(n, axis=2, keepdims=True)
                prefix = self.name + "_" + group[0] + str(size)
                self.maps[group] = (
                    bitmap(self.path / (prefix + "_n.png"), n, True),
                    bitmap(
                        self.path / (prefix + "_r.png"),
                        np.repeat((rough - 0.24 * field)[:, :, None], 3, axis=2),
                        True,
                    ),
                )
            normal, roughness = self.maps[group]
            nm = tree.nodes.new("ShaderNodeNormalMap")
            nm.location = (-530, -420)
            tree.links.new(nm.outputs[0], shader.inputs["Normal"])
            connect(normal, nm.inputs["Color"], -880, -420)
            connect(roughness, shader.inputs["Roughness"], -550, 0)
        connect(bitmap(self.path / (mat.name + ".png"), rgb), shader.inputs["Base Color"], -550, 360)
        return mat


class Surface:
    def __init__(self):
        self.v, self.w, self.faces, self.uv, self.mats, self.ids = [], [], [], [], [], []
        self.tags = []

    def point(self, p, w, tag=""):
        self.v.append(Vector(p))
        self.w.append({w: 1} if isinstance(w, str) else w)
        self.tags.append(tag)
        return len(self.v) - 1

    def face(self, ids, mat, uv=None):
        if mat not in self.mats:
            self.mats.append(mat)
        self.ids.append(self.mats.index(mat))
        self.faces.append(ids)
        self.uv.extend(
            uv
            or [
                (0.5 + 0.48 * cos(TAU * i / len(ids)), 0.5 + 0.48 * sin(TAU * i / len(ids)))
                for i in range(len(ids))
            ]
        )

    def join(self, a, b, mat, v0=0, v1=1, skip=()):
        assert len(a) == len(b)
        n = len(a)
        for i in range(n):
            if i in skip:
                continue
            j = (i + 1) % n
            u = i / n
            t = (i + 1) / n
            self.face((a[i], a[j], b[j], b[i]), mat, [(u, v0), (t, v0), (t, v1), (u, v1)])

    def loft(self, rows, n, mat, axis=(0, 0, 1), caps=(True, True), tag="", holes=None, warp=None):
        # rows contain center, two radii, and sparse bone weights
        rings = []
        for k, (p, r, h, w) in enumerate(rows):
            z = Vector(
                axis
                if axis
                else Vector(rows[min(k + 1, len(rows) - 1)][0]) - Vector(rows[max(k - 1, 0)][0])
            ).normalized()
            ref = Vector((1, 0, 0)) if abs(z.x) < 0.95 else Vector((0, 1, 0))
            b = z.cross(ref).normalized()
            a = b.cross(z)
            ring = []
            for i in range(n):
                th = TAU * (i / n - 0.5)
                q = Vector(p) + a * (r * sin(th)) + b * (h * cos(th))
                if warp:
                    q = warp(k, th, q)
                ring.append(self.point(q, w, tag))
            if k:
                self.join(
                    rings[-1],
                    ring,
                    mat,
                    (k - 1) / (len(rows) - 1),
                    k / (len(rows) - 1),
                    (holes or {}).get(k - 1, ()),
                )
            rings.append(ring)
        for cap, ring in zip(caps, (rings[0], rings[-1])):
            if cap:
                self.face(ring, mat)
        return rings

    def spindle(self, p, q, r, h, mat, w, n=8, tag="", tip=0.07):
        a, b = Vector(p), Vector(q)
        return self.loft(
            [(a.lerp(b, t), r * f, h * f, w) for t, f in [(0, 0.45), (0.33, 1), (0.68, 0.76), (1, tip)]],
            n,
            mat,
            None,
            tag=tag,
        )

    def finish(self, name, arm, scale, express=None, hidden=False):
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata([p * (scale * 0.001) for p in self.v], [], self.faces)
        ob = bpy.data.objects.new(name, mesh)
        bpy.context.collection.objects.link(ob)
        for m in self.mats:
            mesh.materials.append(m)
        mesh.polygons.foreach_set("material_index", np.array(self.ids, dtype=np.int32))
        mesh.uv_layers.new(name="UVMap").data.foreach_set("uv", np.asarray(self.uv, dtype="f").ravel())
        groups = {b.name: ob.vertex_groups.new(name=b.name) for b in arm.data.bones}
        for i, w in enumerate(self.w):
            pairs = sorted(((v, k) for k, v in w.items() if v > 0), reverse=True)[:4]
            assert pairs
            for value, key in pairs:
                groups[key].add([i], value / sum(v for v, _ in pairs), "REPLACE")
        bm = bmesh.new()
        bm.from_mesh(mesh)
        bm.verts.ensure_lookup_table()
        for i, v in enumerate(bm.verts):
            v.index = i
        if express:
            deltas = [express(p, t) for p, t in zip(self.v, self.tags)]
            layer = bm.verts.layers.int.new("source_index")
            for i, v in enumerate(bm.verts):
                v[layer] = i
        bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        bmesh.ops.triangulate(bm, faces=list(bm.faces), quad_method="BEAUTY")
        bm.to_mesh(mesh)
        bm.free()
        for f in mesh.polygons:
            f.use_smooth = True
        if express:
            idx = [x.value for x in mesh.attributes["source_index"].data]
            mesh.attributes.remove(mesh.attributes["source_index"])
            ob.shape_key_add(name="Basis")
            for j, label in enumerate(EXPRESSIONS):
                key = ob.shape_key_add(name="expr_" + label, from_mix=False)
                for i, v in enumerate(key.data):
                    v.co += Vector(deltas[idx[i]][j]) * (scale * 0.001)
        ob.parent = arm
        ob.parent_type = "OBJECT"
        ob.modifiers.new("Skin", "ARMATURE").object = arm
        if hidden:
            ob["firstPersonHidden"] = True
        mesh.update()
        print(name, len(mesh.polygons), "tris", flush=True)
        return ob


def eyes(arm, bones, scale, paint, color, human=False):
    mat = paint.mat("iris", color, "eye", 512, 0.055)
    for b in bones:
        if not b.name.startswith("eye_"):
            continue
        surf = Surface()
        center = Vector(b.head) * 1000
        r = b.radius * 1000
        rows = []
        for i in range(15):
            th = (i - 7) * pi / 15
            rows.append((center + Vector((0, 0, r * sin(th))), r * cos(th), r * cos(th), b.name))
        surf.loft(rows, 24, mat)
        surf.finish(b.name + "_mesh", arm, scale, hidden=human)


def facial_offsets(p, tag, human):
    # Five independent, additive local deformations in bind space.
    x, y, z = p
    side = -1 if x < 0 else 1
    a = abs(x)
    ex, ey, ez = (34, 104, 1662) if human else (18, 68, 376)
    lip = 1602 if human else 351
    unit = 2.0 if human else 1.0
    u = (a - ex) / unit
    v = (z - ez) / unit
    front = clamp((y - ey + 12 * unit) / (10 * unit))
    brow = exp(-((u / 12) ** 2) - ((v - 10) / 5) ** 2) * front
    lid = exp(-((u / 9) ** 4) - (v / 6.5) ** 4) * front
    cheek = exp(-(((u - 2) / 10) ** 2) - ((v + 11) / 7) ** 2) * front
    corner = exp(-(((a / unit - 11) / 7.2) ** 2) - ((z - lip) / (6.7 * unit)) ** 2) * front
    if tag == "brow":
        brow, lid = 1, 0
    if tag == "lock":
        return [(0, 0, 0)] * 5
    out = []
    for smile, squint, raise_brow, tilt in [
        (3, 0.23, 1, 0),
        (-2.6, 0.12, 0.9, -2),
        (-0.6, -0.32, 3.6, 0),
        (-1, 0.26, -2, 2),
        (1.8, 0.42, 0.55, -0.5),
    ]:
        if human:
            if smile > 0:
                squint = 0
                raise_brow = 0.12
            elif smile < 0 and squint > 0:
                squint *= 0.6
            corner = (
                min(a / 24, 1) ** 1.85
                * exp(-((max(0, a - 24) / 15) ** 2) - ((z - lip) / 15) ** 2)
                * front
            )
        dz = (
            smile * corner
            + max(0, smile) * 0.45 * cheek
            + brow * (raise_brow + tilt * u / 8)
            - v * squint * lid
        )
        if human and smile > 0:
            dz += smile * (0.18 * lid * clamp((-v + 0.2) / 2) + 0.09 * corner * side)
        dx = side * unit * (abs(smile) * 0.52 * corner)
        dy = unit * (0.3 * cheek * smile + 0.75 * lid * squint)
        if tag == "lid" or (human and abs(u) < 7.5 and abs(v) < 4.5 and front > 0.9):
            # Move the lid on the globe, preserving the recess of its inner edge.
            radius = 14.5 if human else 9.5

            def sphere(t):
                return sqrt(max(0, radius**2 - (a - ex) ** 2 - t * t))

            if not human and tag == "lid" and y >= ey:
                # The outer lid ring descends into the upper globe during a frown.
                # Preserve the globe clearance even where the neutral surface is tangent.
                dy = max(dy, sphere(z - ez + dz) + 1.15 - (y - ey))
            elif y > ey + 2:
                dy = max(dy, sphere(z - ez + unit * dz) - sphere(z - ez) + 0.15)
        if not human and tag in ("", "brow") and y > ey - 2 and abs(u) < 11 and abs(v) < 13:
            dy = max(dy, sqrt(max(0, 10.65**2 - u * u - (v + dz) ** 2)) - (y - ey))
        out.append((dx, dy, unit * dz))
    return out


def digits(m, s, side, skin, nail, human=False, foot=False, forearm=None):
    def bone(n):
        return n + "_" + side

    if human:
        palm = bone("hand")
        wrist = m.loft(
            [
                ((s * x, y, z), r, h, w)
                for x, y, z, r, h, w in [
                    (338, 49, 954, 24, 23, blend(bone("forearm"), palm, 0.32)),
                    (341, 51, 930, 24, 21, palm),
                    (348, 59, 902, 36, 21, palm),
                    (357, 68, 868, 39, 16, palm),
                    (358, 70, 855, 33, 12, palm),
                ]
            ],
            16,
            skin,
            caps=(False, True),
        )
        m.join(forearm, wrist[0], skin)
    for i in range(5):
        if human:
            x = 318 + 16 * i
            start = (s * x, 70, 865)
            mid = (s * (x + 14), 82, 825 + (i - 2) ** 2 * 4)
            end = (s * (x + 18), 132, 793 + (i - 2) ** 2 * 8)
            a = b = bone("fingers")
            radius = 8.75 - i * 0.31
            if i == 0:
                start, mid, end = (s * 342, 61, 906), (s * 313, 91, 878), (s * 310, 116, 856)
                a, b = bone("thumb"), bone("thumb_tip")
                radius = 12
            if i == 1:
                a, b = bone("index"), bone("index_tip")
                mid, end = (s * 350, 100, 820), (s * 357, 120, 780)
        else:
            a = b = bone("thumb" if i == 0 else "fingers")
            palm = bone("hand")
            radius = 2.45 if not i else 2.1
            x = 94 + 4.6 * i
            start, mid, end = (
                (s * x, 69, 178),
                (s * (x + 2), 82, 166),
                (s * (x + 4), 91 - 1.6 * i, 155 + 1.6 * (i - 2) ** 2),
            )
            if i == 0:
                start, mid, end = (s * 98, 65, 182), (s * 89, 76, 176), (s * 84, 82, 171)
            if foot:
                a = b = bone("toes")
                palm = bone("foot")
                x = 31 + 5 * i
                start, mid, end = (
                    (s * x, 29, 10),
                    (s * x, 45, 7),
                    (s * (x + 1), 60 - 2 * (i - 2) ** 2, 4),
                )
                if i == 0:
                    mid, end = (s * 25, 36, 8), (s * 20, 43, 5)
        p, q, r = map(Vector, (start, mid, end))
        bend = Vector((0, -8, 1)) if human and i > 1 else Vector((0, 0, 0))
        m.loft(
            [
                (p, radius * (1.36 if human and not i else 1.15), radius, blend(palm, a, 0.24)),
                (p.lerp(q, 0.36), radius, radius, a),
                (q, radius * 0.94, radius * 0.96, blend(a, b, 0.5) if a != b else a),
                (q.lerp(r, 0.58) + bend, radius * 0.83, radius * 0.84, b),
                (r, radius * 0.52, radius * 0.6, b),
            ],
            10 if human else 6,
            skin,
            None,
        )
        if not human and not (foot and not i):
            m.spindle(
                q.lerp(r, 0.72),
                r + (r - q).normalized() * 3 + Vector((0, 0, -0.8)),
                1.35,
                1.2,
                nail,
                b,
                5,
            )
        elif human:
            m.spindle(
                q.lerp(r, 0.56) + bend + Vector((0, -radius * 0.79, 0)),
                r + Vector((0, -radius * 0.54, 0)),
                radius * 0.7,
                1,
                nail,
                b,
                8,
                tip=0.5,
            )
