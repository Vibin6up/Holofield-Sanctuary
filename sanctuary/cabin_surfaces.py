# SPDX-License-Identifier: Apache-2.0
"""Board-aligned UVs and laid sisal geometry for the Sanctuary stage."""

from __future__ import annotations

import math
from random import Random

from pxr import Gf, Sdf, UsdGeom, UsdShade


# Long seams measured in the CC0 plank_flooring_02 2K maps. The last
# board crosses the tile boundary. Repeat wrapping joins its two halves.
_SEAMS = (
    43,
    160,
    280,
    401,
    522,
    645,
    765,
    886,
    1006,
    1125,
    1248,
    1370,
    1487,
    1610,
    1729,
    1848,
    1969,
    2048 + 43,
)


def board_faces(center, size, seed):
    """Yield flush top quads with one shared UV layout for all four maps."""
    cx, cy, cz = center
    sx, sy, sz = size
    along_y = sy >= sx
    width, length = sorted((sx, sy))
    lanes = max(1, round(width / 0.14))
    rng = Random(seed)
    strips = list(range(len(_SEAMS) - 1))
    rng.shuffle(strips)

    def point(x, y):
        dx, dy = x - width / 2, y - length / 2
        if not along_y:
            dx, dy = dy, -dx
        return Gf.Vec3f(cx + dx, cy + dy, cz + sz / 2)

    for lane in range(lanes):
        left, right = (lane * width / lanes, (lane + 1) * width / lanes)
        # Stagger butt joints; never leave a sliver against the wall.
        y0 = 0.0
        phase = (lane * 0.381966 + rng.uniform(-0.06, 0.06)) % 1.0
        cut = 0
        while y0 < length:
            span = 0.60 + 1.48 * phase if cut == 0 else rng.uniform(1.48, 2.22)
            y1 = length if length - y0 < 2.32 else y0 + span
            strip = strips[(lane + 7 * cut) % len(strips)]
            u0, u1 = (_SEAMS[i] / 2048 for i in (strip, strip + 1))
            # There are four rows of dark fasteners in the scan. Break their
            # phase across adjacent boards as well as between successive cuts.
            # Keep both saw cuts away from the dark marks around V = n/4.
            # Choose among the safe phases so adjacent boards seldom align.
            rate = rng.uniform(0.37, 0.438)
            if rng.getrandbits(1):
                u0, u1 = u1, u0
                rate = -rate
            advance = (y1 - y0) * rate
            start = rng.random()
            for _ in range(32):
                if all(0.032 < t % 0.25 < 0.212 for t in (start, start + advance)):
                    break
                start = rng.random()
            v0, v1 = start, start + advance
            yield (
                (point(left, y0), point(right, y0), point(right, y1), point(left, y1)),
                ((u0, v0), (u1, v0), (u1, v1), (u0, v1)),
            )
            y0 = y1
            cut += 1


def sisal_rope(stage, path, centers, radius, mat, *, sides=18, tucked=False):
    """Smooth three-lobed tube. A full turn of the strand field spans 3.6 diameters."""
    points, normals, indices, uv = [], [], [], []
    lengths = [0.0]
    for a, b in zip(centers, centers[1:]):
        lengths.append(lengths[-1] + (b - a).GetLength())
    axis = None
    for row, center in enumerate(centers):
        tangent = (centers[min(row + 1, len(centers) - 1)] - centers[max(0, row - 1)]).GetNormalized()
        # Project the previous frame onto the next cross section. This also
        # keeps the seam continuous around the tight turns of the stopper.
        if axis is None:
            axis = Gf.Vec3f(1, 0, 0) if abs(tangent[0]) < 0.9 else Gf.Vec3f(0, 1, 0)
        axis = (axis - tangent * (axis * tangent)).GetNormalized()
        other = tangent ^ axis
        v = lengths[row] / (7.2 * radius)
        for k in range(sides):
            angle = math.tau * k / sides
            radial = axis * math.cos(angle) + other * math.sin(angle)
            phase = 3 * (angle - math.tau * v)
            r = radius * (0.75 + 0.25 * (0.5 + 0.5 * math.cos(phase)) ** 0.58)
            if tucked:
                # Bury a tapered end in the standing part without folding
                # the inner surface back on itself around the return bend.
                inset = min(row, len(centers) - 1 - row)
                r *= min(1, 0.15 + inset / 11)
            points.append(center + radial * r)
            if row:
                a = (row - 1) * sides + k
                b = (row - 1) * sides + (k + 1) % sides
                indices.extend((a, b, b + sides, a + sides))
                u0, u1 = k / sides, (k + 1) / sides
                last_v = lengths[row - 1] / (7.2 * radius)
                uv.extend(((u0, last_v), (u1, last_v), (u1, v), (u0, v)))

    for row in range(len(centers)):
        for k in range(sides):
            across = points[row * sides + (k + 1) % sides] - points[row * sides + (k - 1) % sides]
            along = (
                points[min(row + 1, len(centers) - 1) * sides + k] - points[max(row - 1, 0) * sides + k]
            )
            normals.append((across ^ along).GetNormalized())

    counts = [4] * (len(indices) // 4)
    if not tucked:
        # Split the rim normals from the flat cut ends.
        for row, neighbor in ((0, 1), (len(centers) - 1, len(centers) - 2)):
            normal = (centers[row] - centers[neighbor]).GetNormalized()
            counts.append(sides)
            for k in range(sides):
                j = k if row else sides - 1 - k
                indices.append(len(points))
                points.append(points[row * sides + j])
                normals.append(normal)
                a = math.tau * j / sides
                uv.append((0.5 + 0.15 * math.cos(a), 0.5 + 0.13 * math.sin(a)))

    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexCountsAttr(counts)
    mesh.CreateFaceVertexIndicesAttr(indices)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateNormalsAttr(normals)
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying
    )
    st.Set(uv)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
    return mesh


def stopper(stage, path, center, angle, mat):
    """Two wrapped turns with both ends tucked into the hanging line."""
    centers = []
    for i in range(65):
        t = i / 64
        a = angle + math.tau * 2.25 * t
        blend = min(1, 6 * t, 6 * (1 - t))
        r = 0.014 + 0.021 * blend * blend * (3 - 2 * blend)
        z = 0.073 * (0.5 - t) + 0.004 * math.cos(a - angle)
        centers.append(Gf.Vec3f(*center) + Gf.Vec3f(r * math.cos(a), r * math.sin(a), z))
    return sisal_rope(stage, path, centers, 0.0178, mat, tucked=True)
