# SPDX-License-Identifier: Apache-2.0
"""Offline sculpt and bake. All dimensions are millimetres in the unscaled bind pose.

The dense surface lives in small triangular patches. The parent triangle and
barycentric coordinates give the exact correspondence to the export surface.
No temporary objects, modifiers or new material slots enter either export.
"""

import numpy as np


def unit(a):
    return a / np.maximum(1e-9, np.linalg.norm(a, axis=-1, keepdims=True))


def dot(a, b):
    return np.sum(a * b, axis=-1)


def relief(region, p, uv, variant):
    """Signed displacements of the smooth reference surface, before fibre relief."""
    x, y, z = p.transpose(2, 0, 1)
    u, v = uv.transpose(2, 0, 1)
    a = np.abs(x)

    def ridge(q):
        return np.exp(-q * q)

    if region == "mask":
        # Wrap the folds around the orbit. Terminate the lower crease at the
        # tear duct and blend the cheek pads into the sides of the muzzle.
        along = (a - 18) / 10.5
        up = (z - 376 - 0.075 * (a - 18)) / 6.55
        d = np.hypot(along, up)
        side = np.clip((y - 42) / 18, 0, 1)
        lid = 0.38 * ridge((d - 1.04) / 0.20) - 0.19 * ridge((d - 1.29) / 0.104)
        lid *= ridge(along / 1.1) * (0.85 + 0.13 * np.sin(x * 0.53 + variant))
        brow = 0.74 * ridge((a - 17) / 10) * ridge((z - 387 + 0.012 * (a - 17) ** 2) / 3.3)
        cheek = 0.85 * ridge((a - 22) / 8.5) * ridge((z - 363.5) / 5.8)
        pad = 0.63 * ridge((a - 8.1) / 4.8) * ridge((z - 357) / 3.39)
        fold = -0.23 * ridge((a - 11.3 + 0.59 * (z - 355)) / 1.25) * ridge((z - 355) / 4.9)
        chin = 0.63 * ridge(x / 10.2) * ridge((z - 345) / 3.12)
        philtrum = -0.18 * ridge(x / 0.96) * ridge((z - 355.5) / 2.35)
        return side * (lid + brow + cheek + pad + fold + chin + philtrum)
    if region == "mantle":
        sternum = -0.64 * ridge(x / 4.65) * ridge((z - 261) / 33)
        pec = 1.36 * ridge((a - 24) / 17) * ridge((z - 271 + 0.31 * a) / 14)
        neck = 0.78 * ridge((a - 14 - 0.44 * (315 - z)) / 5.8) * ridge((z - 307) / 21)
        ribs = 0.29 * np.sin((z - 0.24 * a) * 0.68) * ridge((z - 238) / 24)
        back = 1.83 * ridge((a - 18) / 13) * ridge((z - 287 - 0.34 * a) / 18) - 0.62 * ridge(x / 7)
        front = np.clip((y + 9) / 28, 0, 1)
        return front * (sternum + pec + neck + ribs) + (1 - front) * back
    if region == "agouti":
        # Limbs share an island, so favour relief defined along their axes.
        phase = u * np.pi * 2
        belly = 0.68 * np.cos(phase * 2 - 2.9 * v) * ridge((v - 0.21) / 0.135)
        tendon = 0.41 * np.cos(phase * 3 + v * 5) * ridge((v - 0.58) / 0.123)
        return belly + tendon + 0.28 * ridge((v - 0.72) / 0.046)
    if region == "skin":
        # Knuckles, pads and distal flexion creases on the digits.
        t = 2 * np.pi * u
        return (
            0.139 * ridge((v - 0.50) / 0.068)
            + 0.091 * ridge((v - 0.83) / 0.054)
            - 0.049 * ridge((v - 0.61 - 0.009 * np.cos(t)) / 0.017)
            + 0.103 * ridge((v - 0.88) / 0.079) * np.cos(t)
        )
    if region == "tongue":
        return 0.029 * ridge((u - 0.5) / 0.32) - 0.038 * ridge((u - 0.5) / 0.045)
    raise ValueError(region)


def patches(p, normals, uv, region, variant, steps):
    """Phong subdivision plus anatomical displacement and local tangent residuals."""
    t, s = np.mgrid[: steps + 1, : steps + 1].astype("f") / steps
    # Continue across the diagonal for centred derivative stencils.
    w = np.stack([1 - s - t, s, t], axis=-1).reshape(-1, 3)
    flat = w @ p
    n = unit(w @ normals)
    # Project the barycentric point onto each vertex tangent plane.
    smooth = flat.copy()
    for k in range(3):
        nk = normals[:, k : k + 1]
        smooth -= 0.78 * w[None, :, k : k + 1] * dot(flat - p[:, k : k + 1], nk)[:, :, None] * nk
    elevation = relief(region, smooth, w @ uv, variant)
    dense = smooth + elevation[:, :, None] * n
    shape = (len(p), steps + 1, steps + 1, 3)
    dt, ds = np.gradient(dense.reshape(shape), axis=(1, 2))
    high = unit(np.cross(ds, dt).reshape(flat.shape))
    # Transfer the sculpt delta relative to the same curved patch. This avoids
    # baking the discontinuity between two independently projected facets.
    dt, ds = np.gradient(smooth.reshape(shape), axis=(1, 2))
    base = unit(np.cross(ds, dt).reshape(flat.shape))
    # Resolve in the exporter's tangent frame, including mirrored UV islands.
    uv1, uv2 = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
    det = uv1[:, 0] * uv2[:, 1] - uv1[:, 1] * uv2[:, 0]
    sign = np.sign(det)[:, None, None]
    tu = ((p[:, 1] - p[:, 0]) * uv2[:, 1:2] - (p[:, 2] - p[:, 0]) * uv1[:, 1:2])[:, None, :] * sign
    tu = unit(tu - dot(tu, n)[:, :, None] * n)
    tv = np.cross(n, tu) * sign
    aligned = np.clip((dot(high, n) - 0.42) * 2.7, 0, 1)
    # Limit divergence near tight bends and tiny triangles of the oral lining.
    xy = np.stack((dot(high - base, tu), dot(high - base, tv)), axis=-1) * aligned[:, :, None]
    return np.concatenate((xy, elevation[:, :, None]), axis=2).reshape(shape)


def rasterize(positions, normals, uv, region, variant, size):
    """Sample the dense triangular mesh on the original UV atlas."""
    steps = 24 if region in ("mask", "mantle") else 12
    layer = np.zeros((size, size, 3), "f")
    count = np.zeros((size, size), "f")
    for start in range(0, len(uv), 48):
        batch = slice(start, start + 48)
        samples = patches(positions[batch], normals[batch], uv[batch], region, variant, steps)
        for tri, grid in zip(uv[batch] * size - 0.5, samples):
            x0, y0 = np.maximum(0, np.ceil(tri.min(axis=0)).astype(int))
            x1, y1 = np.minimum(size, np.floor(tri.max(axis=0)).astype(int) + 1)
            if x0 >= x1 or y0 >= y1:
                continue
            (a, b), (c, d) = tri[1:] - tri[0]
            det = a * d - b * c
            if abs(det) < 1e-5:
                continue
            y, x = np.ogrid[y0:y1, x0:x1]
            dx, dy = x - tri[0, 0], y - tri[0, 1]
            s, t = (dx * d - dy * c) / det, (dy * a - dx * b) / det
            iy, ix = np.nonzero((s >= 0) & (t >= 0) & (s + t <= 1))
            r = s[iy, ix] * steps
            q = t[iy, ix] * steps
            i, j = np.minimum(r.astype(int), steps - 1), np.minimum(q.astype(int), steps - 1)
            f, g = (r - i)[:, None], (q - j)[:, None]
            # Interpolate within one of the two subtriangles of each cell.
            upper = np.maximum(f + g - 1, 0)
            value = (
                grid[j, i] * (1 - f - g + upper)
                + grid[j, i + 1] * (f - upper)
                + grid[j + 1, i] * (g - upper)
                + grid[j + 1, i + 1] * upper
            )
            layer[iy + y0, ix + x0] += value
            count[iy + y0, ix + x0] += 1
    layer /= np.maximum(count, 1)[:, :, None]
    # Low-pass only the sculpt, leaving the individual hair ridges intact.
    for radius in (1, 2, 3):
        for axis in (0, 1):
            layer = (
                np.roll(layer, radius, axis=axis) + 2 * layer + np.roll(layer, -radius, axis=axis)
            ) * 0.25
    print(
        "Sculpt",
        region,
        len(uv) * steps**2,
        "high triangles",
        np.count_nonzero(count),
        "texels",
        "rms",
        round(float(np.sqrt(np.mean(layer[:, :, :2] ** 2))), 5),
        flush=True,
    )
    return layer


def bake(ob, scale, variant):
    """Transfer surface normals and cavity tint to existing portable PBR images."""
    mesh = ob.data
    mesh.update()
    xyz = np.array([v.co[:] for v in mesh.vertices], "f") * (1000 / scale)
    normals = np.array([v.normal[:] for v in mesh.vertices], "f")
    loops = mesh.uv_layers.active.data
    for index, mat in enumerate(mesh.materials):
        region = mat.name.rsplit("_", 1)[-1]
        if region not in ("mask", "mantle", "agouti", "skin", "tongue"):
            continue
        polys = [f for f in mesh.polygons if f.material_index == index]
        indices = np.array([f.vertices[:] for f in polys])
        uv = np.array([[loops[i].uv[:] for i in f.loop_indices] for f in polys], "f")
        # End caps reuse the central texture and have no unique chart.
        # Omit those triangles and the secondary pinna from the relief pass.
        span = np.ptp(uv, axis=1)
        keep = (span[:, 0] < 0.21) & (span[:, 1] < 0.32)
        if region == "mask":
            keep &= span[:, 1] < 0.18
        if region == "tongue":
            keep[:] = True
        indices, uv = indices[keep], uv[keep]
        maps = [n.image for n in mat.node_tree.nodes if n.type == "TEX_IMAGE"]
        normal = next(m for m in maps if m.name.endswith("_n"))
        color = next(m for m in maps if m.name == mat.name)
        size = normal.size[0]
        layer = rasterize(xyz[indices], normals[indices], uv, region, variant, size)
        buf = np.empty((size, size, 4), "f")
        normal.pixels.foreach_get(buf.ravel())
        n = buf[:, :, :3] * 2 - 1
        n[:, :, :2] += np.clip(layer[:, :, :2], -0.39, 0.39) * 0.81
        buf[:, :, :3] = unit(n) * 0.5 + 0.5
        normal.pixels.foreach_set(buf.ravel())
        normal.save()
        color.pixels.foreach_get(buf.ravel())
        # Small-scale cavity attenuation. Never paint in a fixed illumination.
        z = layer[:, :, 2]
        radius = max(2, size // 72)
        mean = sum(np.roll(z, d, axis=k) for k in (0, 1) for d in (-radius, radius)) * 0.25
        buf[:, :, :3] *= 1 - np.clip((mean - z) * 0.28, 0, 0.14)[:, :, None]
        color.pixels.foreach_set(buf.ravel())
        color.save()
