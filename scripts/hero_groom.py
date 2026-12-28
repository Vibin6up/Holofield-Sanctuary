# SPDX-License-Identifier: Apache-2.0
"""Fit CC0 MakeHuman hm08 hair cards using the authored barycentric maps."""

import bpy
import numpy as np
from zipfile import ZipFile


def accessory(surface, paint, coords, path, name):
    brow = name.startswith("eyebrow")
    folder = "eyebrows" if brow else "hair"
    key = f"{folder}/{name}/{name}"
    with ZipFile(path / "mh-system.zip") as z:
        lines = z.read(key + ".obj").decode().splitlines()
        params = z.read(key + ".mhclo").decode().splitlines()
        bitmap = paint.path / ("caregiver_" + name + ".png")
        bitmap.write_bytes(z.read(key + (".png" if brow else "_diffuse.png")))
    uv = [tuple(map(float, s.split()[1:3])) for s in lines if s.startswith("vt ")]
    material = paint.mat(name, (0.05, 0.03, 0.02), rough=0.73)
    material.surface_render_method = "DITHERED"
    tree = material.node_tree
    tex = tree.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(str(bitmap))
    # Chestnut tint and gentle microcontrast. Preserve the original card alpha.
    if not brow:
        image = tex.image
        rgba = np.empty(image.size[0] * image.size[1] * 4, np.float32)
        image.pixels.foreach_get(rgba)
        rgb = rgba.reshape(-1, 4)[:, :3]
        rgb[:] = np.clip(rgb**1.11 * [0.88, 0.87, 0.86], 0, 1)
        image.pixels.foreach_set(rgba)
        image.save()
    tex.location = (-600, 300)
    bsdf = tree.nodes.get("Principled BSDF")
    bsdf.inputs["Specular IOR Level"].default_value = 0.26
    tree.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    tree.links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
    scales = np.zeros(3)
    points = []
    count = sum(s.startswith("v ") for s in lines)
    for line in params:
        fields = line.split()
        if not fields:
            continue
        if fields[0] in ("x_scale", "y_scale", "z_scale"):
            i = "xzy".index(fields[0][0])
            scales[i] = abs(coords[int(fields[1]), i] - coords[int(fields[2]), i]) / float(fields[3])
        if len(fields) == 9 and fields[0].isdigit():
            base = coords[np.array(fields[:3], int)]
            offset = np.array(fields[6:], float)[[0, 2, 1]]
            p = np.array(fields[3:6], float) @ base + offset * scales
            if brow:
                p[1] += 1
            points.append(surface.point(p, "head", "brow" if brow else "lock"))
            if len(points) == count:
                break
    assert len(points) == sum(s.startswith("v ") for s in lines), (name, len(points))
    for line in lines:
        if line.startswith("f "):
            corners = [pair.split("/") for pair in line.split()[1:]]
            surface.face(
                [points[int(pair[0]) - 1] for pair in corners],
                material,
                [uv[int(pair[1]) - 1] for pair in corners],
            )


def feather(surface, paint, first):
    """Lay tapered flyaways over the sampled crown, flowing toward the tie."""
    from random import Random
    from mathutils.bvhtree import BVHTree
    from mathutils import Vector

    rng = Random(601)
    tree = BVHTree.FromPolygons(surface.v, surface.faces[first:])
    colors = [
        paint.mat("strand" + str(i), rgb, rough=0.74)
        for i, rgb in enumerate([(0.033, 0.018, 0.011), (0.059, 0.026, 0.012), (0.087, 0.042, 0.025)])
    ]
    center = Vector((0, 19, 1658))
    for i in range(146):
        s = rng.choice([-1, 1])
        radial = Vector(
            (s * rng.uniform(0.15, 1.2), rng.uniform(0.22, 1), rng.uniform(0.24, 1.43))
        ).normalized()
        point, normal, _, _ = tree.ray_cast(center + radial * 160, -radial, 104)
        if point is None:
            continue
        direction = Vector((s * 0.25, -1, 0.24))
        tangent = (direction - radial * direction.dot(radial)).normalized()
        width = radial.cross(tangent) * rng.uniform(0.07, 0.18)
        length = rng.uniform(9, 24)
        mid = point + radial * rng.uniform(0.25, 0.9)
        p = point - tangent * (0.37 * length) - radial * 0.4
        q = point + tangent * (0.63 * length) - radial * 0.6
        ids = [
            surface.point(v, "head", "lock")
            for v in (p - width, p + width, mid + width * 0.6, mid - width * 0.6, q)
        ]
        mat = rng.choice(colors)
        surface.face(ids[:4], mat)
        surface.face([ids[3], ids[2], ids[4]], mat)
