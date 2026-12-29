# SPDX-License-Identifier: Apache-2.0
"""Shared strand fields for opaque underfur and translucent outer locks."""

import bpy
import numpy as np


def underfur(x, kind, seed):
    """Bake two layers of curved guard hairs at twice the output resolution.

    Keep the tallest visible fibre per subpixel. Shaft height drives a normal
    map independently of the light and dark subterminal colour bands.
    """
    size = len(x)
    n = 2 * size
    rng = np.random.default_rng(seed)
    height = np.zeros(n * n, "f")
    pigment = np.zeros_like(height)
    relief = np.zeros_like(height)
    for layer in range(2):
        count = size * size // (6 if layer == 0 else 13)
        u, v, stretch, kink, tilt, tip, melanin, root = rng.random((8, count), dtype="f")
        angle = np.pi * 2 * (u - 0.5)
        if kind == "tail":
            dx = 0.024 * np.sin(angle * 5)
            dy = 1
            length = 0.014 + 0.032 * stretch
        elif kind == "face":
            # Fan from the brow, arch over the cheeks and sweep down the jaw.
            brow = np.exp(-(((v - 0.558) / 0.095) ** 2))
            cheek = np.exp(-(((v - 0.32) / 0.116) ** 2))
            dx = (
                np.tanh(16 * angle) * np.exp(-((angle / 1.44) ** 2)) * (0.7 + 0.66 * brow + 0.58 * cheek)
            )
            dy = np.tanh(11 * (v - 0.506)) - 0.4 * np.abs(np.sin(angle)) + 0.58 * cheek
            length = 0.011 + 0.027 * stretch
        elif kind == "agouti":
            dx = 0.13 * np.sin(3 * angle - 12 * v)
            dy = 1
            length = 0.011 + 0.03 * stretch
        else:
            # Sweeping lateral chest tracts. Disturb the flow near the scapula.
            dx = (0.22 + 0.44 * np.exp(-(((v - 0.73) / 0.17) ** 2))) * np.sin(2 * angle)
            dy = -1
            length = 0.01 + 0.035 * stretch
        dx += (
            0.14 * np.sin(10 * angle + 33 * v)
            + 0.095 * np.sin(19 * angle - 25 * v)
            + 0.46 * (tilt - 0.5)
        )
        dy = dy + 0.15 * np.cos(4 * angle - 28 * v)
        span = n * length * (0.76 + 0.57 * layer) / np.maximum(0.31, np.hypot(dx, dy))
        bend = 0.66 * (kink - 0.5)
        top = 0.1 + root * 0.59 + layer * 0.43
        tone = (melanin**2.6 - 0.29) * 1.05
        steps = n // 20
        for t in np.linspace(0, 1, steps, dtype="f"):
            s = bend * t * (1 - t)
            px = u * n + span * (t * dx - s * dy)
            py = v * n + span * (t * dy + s * dx)
            i, j = np.floor(px).astype(int), np.floor(py).astype(int)
            ix = j.clip(0, n - 1) * n + i % n
            edge = np.abs((px - i - 0.5) * dy - (py - j - 0.5) * dx)
            profile = np.clip(1 - edge * (0.72 + 2.75 * t**4), 0, 1)
            depth = (top * (0.44 + 0.56 * np.sin(np.pi * t * 0.85)) * profile).astype(height.dtype)
            # Resolve crossing hairs before writing pigment, including repeated pixel indices.
            valid = (j >= 0) & (j < n)
            np.maximum.at(height, ix[valid], depth[valid])
            visible = valid & (depth > 0) & (depth == height[ix])
            idx = ix[visible]
            band = np.maximum(0, 1 - abs(t - 0.47 - 0.32 * tip[visible]) * 5.2)
            gain = min(1, t * 8, (1 - t) * 5)
            pigment[idx] = gain * (tone[visible] + 0.57 * band - 0.114) * profile[visible]
            relief[idx] = gain * profile[visible] * (0.5 + 0.5 * top[visible])

    def resolve(a):
        return a.reshape(size, 2, size, 2).mean(axis=(1, 3))

    relief = resolve(relief)
    strand = np.tanh(2.85 * resolve(pigment))
    if strand.std() < 0.08 or relief.std() < 0.04:
        raise ValueError(f"Missing fibre detail in {kind} bake")
    return strand, relief - relief.mean()


def tuft_texture(paint, color, name="fans"):
    """Comb independent strands into soft-edged RGBA ribbons with staggered tips."""
    mat = paint.mat(name, color, rough=0.89)
    mat.surface_render_method = "DITHERED"
    rng = np.random.default_rng(713)
    y, x = np.mgrid[:512, :512].astype("f") / 511
    fan = name == "fans"
    rgb = np.zeros_like(x)
    opacity = np.zeros_like(x)
    for n in (51, 31) if fan else (35, 26):
        # A shorter second veil fills the roots but leaves gaps between tips.
        s = (
            x * n
            + 0.16 * np.sin(y * 7 + 8 * x + n)
            + 0.11 * np.sin(y * 13 - 11 * x)
            + 0.20 * np.sin(y * 4 + x * 27)
        )
        i = np.floor(s).astype(int) % n
        t = y / rng.uniform(0.55, 1.015, n)[i]
        dist = abs(s - np.floor(s) - 0.5 + rng.uniform(-0.14, 0.14, n)[i])
        width = rng.uniform(0.26, 0.49, n)[i] * np.clip(1.36 - 1.1 * t, 0.06, 1)
        a = np.clip(1.35 - dist / width * 1.24, 0, 1) * np.clip((1 - t) * 11, 0, 1)
        tint = rng.uniform(0.69, 1.11, n)[i]
        if fan:
            tint *= 0.47 + 0.53 * np.minimum(1, 1.93 * y)
        else:
            band = np.exp(-(((t - rng.uniform(0.48, 0.84, n)[i]) / 0.146) ** 2))
            tint *= rng.uniform(0.6, 1.19, n)[i] * (0.72 + 0.31 * t + 0.48 * band)
        rgb = np.where(a > opacity, tint, rgb)
        opacity = np.maximum(a, opacity)
    fade = np.sin(np.pi * x).clip(0, 1) ** 1.55 * np.clip(
        y * (5 if fan else 2.66) + 0.12 * np.sin(42 * x), 0, 1
    )
    rgba = np.empty((512, 512, 4), "f")
    # Fill transparent texels with shaft color to protect filtered edges.
    base = np.asarray(color) if fan else np.sqrt(color) * (0.79 if name == "ruff" else 0.85)
    rgba[:, :, :3] = base * np.where(opacity > 0, rgb, 0.86)[:, :, None]
    rgba[:, :, 3] = fade * opacity * (0.77 if fan else 0.47)
    im = bpy.data.images.new(mat.name, 512, 512, alpha=True)
    im.pixels.foreach_set(rgba.ravel())
    im.filepath_raw = str(paint.path / (mat.name + ".png"))
    im.file_format = "PNG"
    im.save()
    tree = mat.node_tree
    tex = tree.nodes.new("ShaderNodeTexImage")
    tex.image = im
    bsdf = tree.nodes.get("Principled BSDF")
    bsdf.inputs["Specular IOR Level"].default_value = 0.085
    tree.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    tree.links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
    return mat
