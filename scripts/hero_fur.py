# SPDX-License-Identifier: Apache-2.0
"""Shared strand fields for opaque underfur and translucent outer locks."""

import bpy
import numpy as np


def underfur(x, y, kind, rng):
    """Deposit tapered hairs following a local flow, with scattered subterminal rings.

    Accumulate pigment and relief in UV space. Each follicle has an independent
    length, curvature and band position. Wrap the seam at the back of the torso.
    """
    size = len(x)
    field = np.zeros_like(x)
    count = size * size // 10
    u, v, length, bend, tilt, tip, pigment = rng.random((7, count), dtype="f")
    angle = np.pi * 2 * (u - 0.5)
    if kind == "tail":
        dx = 0.035 * np.sin(angle * 4)
        dy = 1
        length = 0.022 + 0.039 * length
    elif kind == "face":
        # Radiate outwards from the bridge, comb over the crown and down at the jaw.
        brow = np.exp(-(((v - 0.59) / 0.13) ** 2))
        side = np.tanh(20 * angle)
        dx = side * np.exp(-((angle / 1.48) ** 2)) * (0.62 + 0.48 * brow)
        dy = np.tanh(10 * (v - 0.515)) - 0.6 * np.abs(np.sin(angle))
        length = 0.012 + 0.035 * length
    else:
        # Split at the sternum, splay across the shoulders, then fall along the flank.
        dx = (0.34 + 0.65 * np.exp(-(((v - 0.72) / 0.18) ** 2))) * np.sin(2 * angle)
        dy = -1
        length = 0.015 + 0.041 * length
    dx += 0.16 * np.sin(11 * angle + 23 * v) + 0.29 * (tilt - 0.5)
    dy = dy + 0.17 * np.cos(5 * angle - 30 * v)
    span = size * length / np.maximum(0.28, np.hypot(dx, dy))
    bend = 0.34 * (bend - 0.5)
    tone = (pigment**3 - 0.27) * 0.82
    steps = size // 16
    for t in np.linspace(0, 1, steps, dtype="f"):
        s = bend * t * (1 - t)
        i = (size * u + span * (t * dx - s * dy)).astype(int) % size
        j = (size * v + span * (t * dy + s * dx)).astype(int)
        # Fade at root and point, resolving pale tips into broken streaks.
        gain = np.minimum(1, np.minimum(t * 6, (1 - t) * 4))
        band = np.maximum(0, 1 - abs(t - 0.54 - 0.3 * tip) * 6)
        stroke = gain * (tone + (0.31 * band - 0.071))
        valid = (j >= 0) & (j < size)
        np.add.at(field, (j[valid], i[valid]), stroke[valid])
    return np.tanh(field * (11 / np.sqrt(steps)))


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
            + 0.22 * np.sin(y * 7 + 8 * x + n)
            + 0.19 * np.sin(y * 13 - 11 * x)
            + 0.20 * np.sin(y * 4 + x * 27)
        )
        i = np.floor(s).astype(int) % n
        t = y / rng.uniform(0.55, 1.015, n)[i]
        dist = abs(s - np.floor(s) - 0.5 + rng.uniform(-0.14, 0.14, n)[i])
        width = rng.uniform(0.26, 0.49, n)[i] * np.clip(1.36 - 1.1 * t, 0.06, 1)
        a = np.clip(1.35 - dist / width * 1.24, 0, 1) * np.clip((1 - t) * 11, 0, 1)
        tint = rng.uniform(0.69, 1.11, n)[i]
        if fan:
            tint *= 0.66 + 0.34 * np.minimum(1, 1.7 * y)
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
    rgba[:, :, 3] = fade * opacity * (0.86 if fan else 0.49)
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
