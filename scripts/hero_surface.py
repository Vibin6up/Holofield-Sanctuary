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


def nasal_relief(u, v, exponential):
    """Paired curved nares on the nasal pad, in normalized coordinates."""
    pad = exponential(-((u / 0.84) ** 4) - ((v - 0.50 - 0.115 * u) / 0.387) ** 4)
    d = (u - 0.43) / 0.306
    slit = exponential(-(d**4) - ((v - 0.492 - 0.118 * d + 0.043 * d * d) / 0.1) ** 2)
    crease = exponential(-((u / 0.076) ** 2) - ((v - 0.16) / 0.29) ** 2)
    return pad, slit, crease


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
            if self.name == "caregiver":
                # Equatorial +Y meridian, circular iris in the frontal projection.
                u = (x - 0.5) * TAU
                v = (y - 0.5) * pi
                r = np.hypot(np.sin(u) * np.cos(v), np.sin(v))
                a = np.arctan2(np.sin(v), np.sin(u) * np.cos(v))
                r *= 1.59
                dark = np.array([0.003, 0.002, 0.002])
                strands = (
                    0.78 + 0.19 * np.sin(78 * a + 9 * r) + 0.11 * np.sin(137 * a - 17 * r) + 0.08 * noise
                )
                iris = strands[:, :, None] * color
                iris *= np.clip((0.75 - r) * 17, 0.07, 1)[:, :, None]
                iris[r < 0.36] = dark
                rgb = np.where(
                    ((r < 0.755) & (abs(u) < 1.57))[:, :, None],
                    iris,
                    [0.51, 0.465, 0.4],
                )
                rgb += (0.13 * np.exp(-((u - 0.124) ** 2 + (v - 0.14) ** 2) / 0.0032))[:, :, None]
                shader.inputs["Coat Weight"].default_value = 1
                shader.inputs["Coat Roughness"].default_value = 0.045
            else:
                # Orthographic corneal UVs. Feather the pupil and limbus, retaining
                # a narrow amber collarette and broken, branching stromal fibres.
                xx, zz = 2 * x - 1, 2 * y - 1
                r = np.hypot(xx, zz)
                a = np.arctan2(zz, xx)
                jitter = np.sin(19 * a + 2 * r) + 0.56 * np.sin(47 * a - 3 * r)
                rim = r + 0.009 * jitter
                fibers = (
                    0.82
                    + 0.13 * np.sin(108 * a + 11 * r + jitter)
                    + 0.10 * np.sin(163 * a - 17 * r)
                    + 0.055 * noise
                )
                stroma = fibers * (0.61 + 0.51 * np.exp(-(((rim - 0.51) / 0.15) ** 2)))
                stroma += 0.19 * np.exp(-(((rim - 0.428 - 0.008 * np.cos(24 * a)) / 0.033) ** 2))
                stroma *= np.clip((0.717 - rim) * 10, 0.12, 1)
                # Gradual pigment falloff, no painted catchlight or fixed gaze.
                stroma *= np.clip(1 - 0.54 * zz + 0.09 * np.sin(5 * a), 0.68, 1.32)
                # Irregular pigment crypts, projected radially from the pupil.
                knots = np.zeros_like(r)
                for _ in range(60):
                    azimuth, length, value = rng.uniform((0, 0.018, -0.4), (TAU, 0.075, 0.27))
                    at = rng.uniform(0.405, 0.68)
                    knots += value * np.exp(
                        -(((r - at) / length) ** 2)
                        - ((np.sin(a - azimuth) + 0.016 * jitter) / 0.053) ** 2
                    )
                stroma *= 1.02 + 0.96 * knots
                pupil = np.clip((r - 0.294 + 0.003 * noise + 0.004 * jitter) * 48, 0, 1)
                iris = stroma[:, :, None] * color * [0.91, 1.10, 1.30] * pupil[:, :, None] + [
                    0.004,
                    0.002,
                    0.0015,
                ]
                edge = np.clip((r - 0.686) * 8, 0, 1)[:, :, None]
                rgb = iris * (1 - edge) + edge * [0.21, 0.127, 0.09]
                shader.inputs["IOR"].default_value = 1.216
                # Keep the additional coat subtle. A full second reflection
                # obscures the iris when glTF drops the coat IOR.
                shader.inputs["Coat Weight"].default_value = 0.032
                shader.inputs["Coat IOR"].default_value = 1.11
                shader.inputs["Coat Roughness"].default_value = 0.155
                shader.inputs["Specular IOR Level"].default_value = 0.19
        else:
            if kind == "skin":
                field = noise * 0.044
            elif kind in ("tongue", "oral"):
                field = noise * 0.042
            elif kind == "cloth":
                rough = 0.82
                shader.inputs["Specular IOR Level"].default_value = 0.21

                field = noise * 0.070 + 0.048 * np.sin(x * TAU * size / 4) * np.sin(y * TAU * size / 4)
                # Faint double-needle topstitching along the panel edges.
                hem = np.minimum(y, 1 - y)
                field += 0.10 * (np.cos(118 * TAU * x) > 0.05) * np.exp(-(((hem - 0.024) / 0.004) ** 2))
                field -= 0.085 * np.exp(-(((hem - 0.015) / 0.009) ** 2))
                fold = np.sin(13 * x + 7 * y) + 0.33 * np.cos(21 * x - 6 * y)
                if key == "canvas":
                    field = noise * 0.061 + 0.024 * fold
                elif key == "field":
                    field += 0.018 * np.sin(49 * y + 3 * fold) + 0.026 * fold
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

            if kind in ("face", "coat", "agouti", "tail"):
                shader.inputs["Specular IOR Level"].default_value = 0.14
                rough = 0.78
                field += 0.12 * noise
                if kind == "agouti":
                    field *= 0.68
                from scripts.hero_fur import underfur

                strand, fibres = underfur(
                    x, kind, 417 + ("momo", "pip", "kiki", "luna").index(self.name) * 101
                )
                field = 0.26 * field + (0.44 if kind == "coat" else 0.56) * strand
                # Bare eyelids and mobile muzzle carry fine pores, with a gradual
                # transition from the surrounding strands to the bare skin.
                if kind == "face":
                    center = abs(x - 0.5)
                    lid = np.hypot((center - 0.066) * 3.22, y - 0.47)
                    mouth = np.hypot(center * 1.6, (y - 0.24) * 0.81)
                    skin_mix = 1 - np.clip(np.minimum((lid - 0.088) * 25, (mouth - 0.056) * 23), 0, 1)
                    field = field * (1 - 0.8 * skin_mix) + 0.064 * skin_mix * noise
                    fibres *= 1 - 0.88 * skin_mix
                shader.inputs["IOR"].default_value = 1.33
            rgb = (1 + field[:, :, None]) * color
            if key == "nose" and self.name != "caregiver":
                pad, slit, crease = nasal_relief(abs(2 * x - 1), y, np.exp)
                # Soft edges and scattered pores across the transition to fine hair.
                pores = 0.083 * noise + 0.055 * np.sin(185 * x + 2 * np.cos(y * 77)) * np.sin(y * 123)
                field = pores - 0.16 * slit + 0.022
                tone = (
                    (1 + pores)
                    * (1 - 0.38 * pad - 0.21 * crease)
                    * (1 - 0.91 * np.clip(1.95 * slit, 0, 1))
                )
                # Sample the same face pigment on the stitched perimeter.
                # This leaves a rounded transition, even in profile.
                u = 2 * x - 1
                px = (
                    {"momo": 7.21, "pip": 6.85, "kiki": 7.06, "luna": 6.99}[self.name]
                    * u
                    * (1 - 0.34 * (2 * y - 1) ** 2)
                )
                py = 356.2 + 8.44 * y
                mask = self.mask_pixels
                ix = ((0.5 + px / 257) * len(mask)).astype(int)
                iy = (((py - 355) / 5.5 + 4) / 17 * len(mask)).astype(int)
                blend = np.clip((1 - ((u / 1.055) ** 2 + ((y - 0.52) / 0.51) ** 2)) * 1.96, 0, 1)[
                    :, :, None
                ]
                rgb = tone[:, :, None] * [0.234, 0.18, 0.16] * blend + mask[iy, ix] * (1 - blend)
            if key == "muzzle" and self.name != "caregiver":
                crease = np.sin(230 * x + np.cos(y * 17) + 0.28 * noise)
                rgb *= (0.66 + 1.27 * abs(y - 0.5) + 0.14 * crease + 0.12 * noise)[:, :, None]
            if kind == "oral":
                # Mucosal ridges run around the lateral margins.
                furrow = np.exp(-(((abs(x - 0.5) - 0.265 + 0.025 * np.sin(y * 12)) / 0.046) ** 2))
                rgb *= (0.89 + 0.13 * np.sin(x * 76 + 3 * np.sin(y * 7)) * furrow + 0.17 * furrow)[
                    :, :, None
                ]
                # Soft bounced light near the lower lip, occlusion at the palate.
                well = np.exp(-(((x - 0.49) / 0.27) ** 2) - ((y - 0.56) / 0.19) ** 2)
                rgb *= (0.79 - 0.53 * well + 0.07 * np.cos(x * 22 + y * 5))[:, :, None]
            if kind == "tongue":
                fade = np.clip(1 - (2 * x - 1) ** 4 - 0.85 * (2 * y - 1) ** 4, 0, 1)
                slope = (0.26 + 0.62 * np.sin(np.pi * y)) * (
                    1 - 0.29 * np.exp(-(((x - 0.5) / 0.058) ** 2))
                )
                rgb *= (0.18 + fade * slope * (1 + 0.056 * noise + 0.024 * np.sin(x * 134 + y * 14)))[
                    :, :, None
                ]
            if kind == "coat":
                belly = np.exp(-(((x - 0.5) / 0.172) ** 4)) * np.clip((y - 0.06) * 10, 0, 1)
                rgb *= 1 + (0.09 * np.sin(46 * y + 2 * np.sin(12 * x)) * (1 - belly))[:, :, None]
                rgb = rgb * (1 - belly[:, :, None]) + self.belly * ((1 + field) * belly)[:, :, None]
                band = 0.5 + 0.5 * np.sin(
                    76 * y
                    + 1.3 * np.sin(18 * x)
                    + field * 4.1
                    + np.sin(77 * x)
                    + 0.48 * np.sin(214 * x + 9 * y)
                )
                # Dorsal ticking fades toward the belly where the coat lies flat.
                rgb *= (0.65 + 0.47 * band * (1 - belly) + 0.24 * belly)[:, :, None]
                ruff = np.clip((y - 0.47 + field * 0.13) * 3.9, 0, 1)
                rgb = rgb * (1 - 0.28 * ruff[:, :, None])
            if kind in ("agouti", "coat"):
                silver = np.clip((field - 0.13) * 1.9, 0, 1)
                if kind == "coat":
                    silver *= 1 - 0.58 * ruff
                rgb = rgb * 0.82 + silver[:, :, None] * [0.124, 0.109, 0.094]
                if kind == "agouti":
                    # Feather the dark upper sleeve into the chest and rump.
                    fade = np.clip((y + 0.125 * field) * 2.4, 0, 1)
                    rgb = rgb * (0.955 + 0.026 * fade[:, :, None]) + np.array(color) * 0.15
                    rgb *= 1 - 0.35 * np.clip((y - 0.76) * 4, 0, 1)[:, :, None]
            if kind in ("coat", "agouti"):
                # Match the two texture islands across each octagonal socket.
                # Break the blend boundary up with individual fibres.
                if kind == "coat":
                    self.socket_rgb = np.asarray(color) * 0.715 + 0.026
                    du = np.maximum(0, abs(abs(x - 0.5) - 0.25) - 1 / 16)
                    dv = np.maximum(0, np.minimum(abs(y - 10 / 14), abs(y - 2 / 14)) - 1 / 14)
                    border = np.hypot(du * 13, dv * 9)
                else:
                    border = y * 6.5
                weight = np.exp(-((border * (1.22 + 0.4 * strand)) ** 2))[:, :, None]
                match = self.socket_rgb * (1 + 0.68 * field[:, :, None])
                rgb = rgb * (1 - weight) + match * weight
            if kind == "tail":
                f = np.clip(
                    1.12
                    * np.sin(
                        10.5 * TAU * y
                        + 0.34 * np.sin(17 * y + self.star * 71)
                        + 0.24 * np.sin(13 * x)
                        + field * 1.18
                        + 0.34 * strand
                    )
                    + 0.5,
                    0,
                    1,
                )[:, :, None]
                f *= np.clip((y - 0.03) * 9, 0, 1)[:, :, None]
                rgb = rgb * (1 - f) + self.light * f * (1 + 0.69 * field[:, :, None])
                rgb += (0.018 * strand + 0.012)[:, :, None]
            if kind == "face":
                # Radial charcoal eye patches, pale forehead plume, warm bare muzzle.
                dx = x - 0.5
                u = np.abs(dx)
                fuzz = field * 0.022 + 0.016 * strand + 0.005 * np.sin(65 * x + 4 * np.sin(11 * y))
                lean = {"momo": 0.057, "pip": -0.135, "kiki": 0.176, "luna": -0.044}[self.name]
                sw = 0.005 * np.sin(23 * y + self.star * 50) + lean * (y - 0.68)
                star = np.clip(
                    (
                        1.09
                        * self.star
                        * (1 - ((y - 0.675) * (10.5 + lean * 9.5)) ** 2 + 0.13 * np.sin(71 * y + 13 * x))
                        + fuzz
                        - np.abs(dx + sw)
                    )
                    * 24,
                    0,
                    1,
                )
                orbit = np.exp(-(((u - 0.064) / 0.069) ** 2) - ((y - 0.475) / 0.158) ** 2)
                temple = np.exp(-(((u - 0.184) / 0.077) ** 2) - ((y - 0.38) / 0.32) ** 2)
                rgb *= (1 - 0.43 * orbit + (1.12 if self.name == "luna" else 0.59) * temple)[:, :, None]
                skin = np.clip((0.090 - np.hypot(dx, (y - 0.235) * 0.59) + fuzz * 0.42) * 29, 0, 1)
                rgb = (
                    rgb * (1 - skin[:, :, None])
                    + np.array([0.17, 0.124, 0.111])
                    * ((1 + 0.41 * field + 0.058 * noise) * skin)[:, :, None]
                )
                # Bare skin and fine creases under the orbit soften the dark mask.
                trough = np.hypot((u - 0.066) * 3.15, (y - 0.47))
                margin = np.exp(-(((trough - 0.093) / 0.044) ** 2))
                creases = 0.014 * np.cos(trough * 316 + noise * 0.34)
                rgb += (margin * (0.066 + creases + 0.012 * noise))[:, :, None] * [1, 0.76, 0.63]
                brow = np.exp(-(((u - 0.065) / 0.055) ** 2) - ((y - 0.568) / 0.05) ** 2)
                chin = np.exp(-((u / 0.07) ** 2) - ((y - 0.14) / 0.056) ** 2)
                rgb += (
                    (
                        ({"luna": 0.155, "pip": 0.09, "momo": 0.103, "kiki": 0.157}[self.name]) * brow
                        + 0.147 * chin
                    )
                    * (1 + field)
                )[:, :, None] * [1, 0.75, 0.52]
                # A short, upswept fur mask picks out the cheekbones.
                malar = np.exp(
                    -(((u - 0.116) / 0.058) ** 2) - ((y - 0.314 - 0.49 * (u - 0.10)) / 0.094) ** 2
                )
                whisker = np.exp(-(((u - 0.069) / 0.032) ** 2) - ((y - 0.257) / 0.072) ** 2)
                rgb += ((0.047 * malar + 0.051 * whisker) * (1 + 0.85 * strand + field))[:, :, None] * [
                    1,
                    0.79,
                    0.61,
                ]
                # Soft pale malar streaks sweep up toward the ear, interrupted by
                # short dark hairs. The dark border follows the mobile eye pad.
                sweep = 0.304 + 0.37 * (u - 0.075) + 0.014 * np.sin(22 * x + self.star * 90)
                edging = np.exp(
                    -(((y - sweep + 0.011 * strand) / 0.038) ** 2) - ((u - 0.131) / 0.047) ** 2
                )
                rgb += (edging * (0.058 + 0.044 * strand))[:, :, None] * [1.0, 0.87, 0.72]
                rgb *= (1 - 0.16 * np.exp(-(((trough - 0.137) / 0.058) ** 2)))[:, :, None]
                rgb = rgb * (1 - star[:, :, None]) + (0.49 * (1 + field * 0.74) * star)[:, :, None]
            if kind in ("face", "agouti", "coat"):
                # The saved albedo PNGs encode sRGB. Keep low-value underfur
                # above black in open shade without clipping the white blaze.
                rgb = np.maximum(rgb, 0) ** (0.765 if kind == "face" else 0.89)
                rgb += (0.026 + 0.012 * strand)[:, :, None]
                if kind != "face":
                    # Warm terminal ticking among the cooler guard hairs.
                    rgb += np.maximum(0, strand)[:, :, None] * [0.042, 0.025, 0.009]
            if kind == "face":
                self.mask_pixels = rgb
            if kind in ("face", "coat", "agouti", "tail"):
                # Tangent slopes come from the raised shafts rather than
                # strong pigment transitions where one guard hair crosses another.
                relief = 1.77 * fibres + field * 0.1
            else:
                relief = field
            group = (kind, size, rough)
            if group not in self.maps:
                dy, dx = np.gradient(
                    relief
                    * (0.41 if kind in ("face", "coat", "agouti") else 0.43 if kind == "tail" else 1)
                )
                n = np.stack((-dx, -dy, np.ones_like(x)), axis=2)
                n = 0.5 + 0.5 * n / np.linalg.norm(n, axis=2, keepdims=True)
                prefix = f"{self.name}_{kind}{size}_{round(rough * 100)}"
                self.maps[group] = (
                    bitmap(self.path / (prefix + "_n.png"), n, True),
                    bitmap(
                        self.path / (prefix + "_r.png"),
                        np.repeat(
                            (
                                rough
                                - (0.085 if kind in ("coat", "agouti", "tail", "face") else 0.24) * field
                            )[:, :, None],
                            3,
                            axis=2,
                        ),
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
        self.groom_normals = {}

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

    def finish(self, name, arm, scale, express=None, hidden=False, targets=None):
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
            # A head can supply precomputed offsets when the pose also uses skin weights.
            deltas = [express(p, t) for p, t in zip(self.v, self.tags)] if callable(express) else express
        if express or self.groom_normals:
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
        if express or self.groom_normals:
            idx = [x.value for x in mesh.attributes["source_index"].data]
            mesh.attributes.remove(mesh.attributes["source_index"])
        if self.groom_normals:
            # Copy the underlying hair-bed normal toward the roots of each
            # card. Keep the sense of the computed two-sided mesh normal.
            mesh.update()
            normals = []
            for v, original in zip(mesh.vertices, idx):
                normal = v.normal
                root = self.groom_normals.get(original)
                if root is not None:
                    outward, amount = root
                    normal = normal.lerp(
                        outward if outward.dot(normal) > 0 else -outward, amount
                    ).normalized()
                normals.append(normal[:])
            mesh.normals_split_custom_set_from_vertices(normals)
        if express:
            ob.shape_key_add(name="Basis")
            triangles = np.array([f.vertices[:] for f in mesh.polygons])
            base = np.array([v.co[:] for v in mesh.vertices])
            names = targets or ["expr_" + label for label in EXPRESSIONS]
            for j, label in enumerate(names):
                key = ob.shape_key_add(name=label, from_mix=False)
                offset = np.array([deltas[k][j] for k in idx]) * (scale * 0.001)
                if targets is None:
                    relax_morph(base, offset, triangles)
                key.data.foreach_set("co", (base + offset).astype("f").ravel())
        ob.parent = arm
        ob.parent_type = "OBJECT"
        ob.modifiers.new("Skin", "ARMATURE").object = arm
        if hidden:
            ob["firstPersonHidden"] = True
        mesh.update()
        print(name, len(mesh.polygons), "tris", flush=True)
        return ob


def relax_morph(base, offset, faces):
    """Smooth only local creases. Keep the projected area positive along a linear morph.

    A triangle's oriented area along the original normal is quadratic in weight.
    Include its interior minimum to catch folds hidden between the endpoints.
    """

    def cross(v):
        a, b, c = v[faces].transpose(1, 0, 2)
        return np.cross(b - a, c - a)

    n = cross(base)

    def dot(a, b):
        return np.sum(a * b, axis=1)

    area = dot(n, n)
    for _ in range(48):
        a = dot(n, cross(offset))
        end = dot(n, cross(base + offset))
        b = end - area - a
        t = np.clip(-0.5 * b / np.maximum(a, 1e-32), 0, 1)
        bad = faces[np.minimum(end, area + t * (b + t * a)) < 0.14 * area]
        if not len(bad):
            return
        # Dampen relative motion, preserving the group's common translation.
        ids = np.unique(bad)
        neighbors = faces[np.isin(faces, ids).any(axis=1)]
        for i in ids:
            adjacent = np.unique(neighbors[(neighbors == i).any(axis=1)])
            offset[i] = 0.55 * offset[i] + 0.45 * offset[adjacent].mean(axis=0)
    raise ValueError("expression surface has unresolved fold")


def eyes(arm, bones, scale, paint, color, human=False):
    mat = paint.mat("iris", color, "eye", 512, 0.055 if human else 0.177)
    for b in bones:
        if not b.name.startswith("eye_"):
            continue
        surf = Surface()
        center = Vector(b.head) * 1000
        r = b.radius * 1000
        if human:
            rows = []
            for i in range(13):
                th = (i - 6) * pi / 13
                rows.append((center + Vector((0, 0, r * sin(th))), r * cos(th), r * cos(th), b.name))
            surf.loft(rows, 20, mat)
        else:
            # Concentrate samples around +Y. Rear rings are hidden even at the
            # gaze limits. Use an independent island there to avoid iris bleed.
            apex = surf.point(center + Vector((0, r, 0)), b.name)
            back = surf.point(center - Vector((0, r, 0)), b.name)
            uv = {apex: (0.5, 0.5), back: (0.5, 0.5)}

            def patch(ids, rear=False):
                surf.face(
                    ids,
                    mat,
                    [(0.94 + 0.08 * (uv[i][0] - 0.5), 0.94 + 0.08 * (uv[i][1] - 0.5)) for i in ids]
                    if rear
                    else [uv[i] for i in ids],
                )

            n = 20
            previous = None
            for theta in (0.18, 0.36, 0.54, 0.72, 0.90, 1.12, 1.42, 1.88, 2.51):
                ring = []
                for j in range(n):
                    a = j * TAU / n
                    x, z = sin(theta) * cos(a), sin(theta) * sin(a)
                    i = surf.point(center + r * Vector((x, cos(theta), z)), b.name)
                    uv[i] = (0.5 + 0.5 * x, 0.5 + 0.5 * z)
                    ring.append(i)
                for j in range(n):
                    if previous is None:
                        patch([apex, ring[j], ring[j - 1]])
                    else:
                        patch([previous[j - 1], previous[j], ring[j], ring[j - 1]], theta > 1.5)
                previous = ring
            for j in range(n):
                patch([back, ring[j - 1], ring[j]], True)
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
    if tag == "brow" and not human:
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
                squint = 0.085 if smile > 2 else 0.035
                raise_brow = 0.30 if smile > 2 else 0.08
            elif smile < 0 and squint > 0:
                squint *= 0.6
            corner = (
                sin(pi * min(a / 27, 1) / 2) ** 2
                * exp(-((max(0, a - 24) / 15) ** 2) - ((z - lip) / 15) ** 2)
                * front
            )
        elif smile > 0:
            if smile > 2:
                squint = 0.12
            else:
                smile, squint, tilt = 1.68, 0.49, -0.13
        dz = (
            smile * corner
            + max(0, smile) * (0.62 if smile > 2 and human else 0.33) * cheek
            + brow * (raise_brow + tilt * u / 8)
            - v * squint * lid
        )
        if not human and smile > 2:
            # Raise the cheeks on a smile and keep the affectionate squint softer.
            dz += 0.68 * cheek + 0.52 * corner
        if human and smile > 0:
            dz += smile * (0.18 * lid * clamp((-v + 0.2) / 2) + 0.09 * corner * side)
        dx = side * unit * (abs(smile) * 0.52 * corner)
        dy = unit * (0.3 * cheek * smile + 0.75 * lid * squint)
        if not human and raise_brow < 0:
            # The supraorbital fold rolls forward as it lowers.
            dy += 2.15 * brow
        if not human and tag == "lid":
            # All five rings share a smooth radial field. Move along the sphere
            # tangent without collapsing the recess into the anterior ring.
            squeeze = squint * (0.76 if squint > 0 else 0.59)
            dz = -v * squeeze * exp(-((u / 9.6) ** 4) - (v / 8.4) ** 4) + 0.24 * brow * raise_brow
            dy = -v * dz / 6.9 + 0.71 * brow * max(0, -raise_brow)
            dx = 0
        elif human and abs(u) < 7.5 and abs(v) < 4.5 and front > 0.9:
            # Move the lid on the globe, preserving the recess of its inner edge.
            radius = 14.5 if human else 9.5

            def sphere(t):
                return sqrt(max(0, radius**2 - (a - ex) ** 2 - t * t))

            if y > ey + 2:
                dy = max(dy, sphere(z - ez + unit * dz) - sphere(z - ez))
        out.append((dx, dy, unit * dz))
    return out


def digits(m, s, side, skin, nail, foot=False):
    def bone(n):
        return n + "_" + side

    palm = bone("foot" if foot else "hand")
    for i in range(5):
        bone_name = bone("toes" if foot else "fingers" if i else "thumb")
        radius = 2.8 if i == 0 else 2.45 - 0.10 * abs(i - 2)
        if foot:
            x = 30 + 5.0 * i
            p = (s * (x + 0.9), 25, 8.35)
            q = (s * x, 44, 7.2)
            r = (s * (x + 1), 60 - 2.3 * (i - 2) ** 2, 3.25)
            if i == 0:
                p, q, r = (s * 33, 19, 10), (s * 24, 31, 8), (s * 21, 39, 4.3)
        else:
            x = 92 + 4.8 * i
            p = (s * x, 67, 179 + 0.55 * (i - 2) ** 2)
            q = (s * (x + 2), 82 - 0.7 * (i - 2) ** 2, 169 + 1.2 * (i - 2) ** 2)
            r = (s * (x + 3), 78.5 - 1.1 * (i - 2) ** 2, 154 + 1.55 * (i - 2) ** 2)
            if i == 0:
                p, q, r = (s * 99, 64, 184), (s * 90, 62, 176), (s * 88, 54, 166)
        p, q, r = map(Vector, (p, q, r))
        curl = (0.0, -1.24, 1.11, 1.76, -1.26)[i]
        # The claw contact points are shared with the action library.
        # Arc the phalanges without translating the loaded distal joints.
        bend = Vector(
            (s * (i - 2) * 0.44 if i else 0, 0.84 * curl if foot else 1.14 * curl, 0.74 * curl)
        )
        m.loft(
            [
                (p, radius * 1.33, radius * 1.39, palm),
                (
                    p.lerp(q, 0.46) + bend * 0.24,
                    radius * 1.04,
                    radius * 1.13,
                    blend(palm, bone_name, 0.57),
                ),
                (q.lerp(p, 0.21) + bend * 0.68, radius * 1.02, radius * 1.04, bone_name),
                (q.lerp(p, 0.065) + bend * 0.84, radius * 0.99, radius * 1.05, bone_name),
                (
                    q.lerp(r, 0.415)
                    + bend * 0.44
                    + Vector((0, 1.36 + curl * 0.18 if not foot else 0.77, 1.32 + curl * 0.18)),
                    radius * 0.84,
                    radius * 0.88,
                    bone_name,
                ),
                (
                    q.lerp(r, 0.74) + Vector((0, 0.78 if not foot else 0.52, 0.73)),
                    radius * 0.78,
                    radius * 0.81,
                    bone_name,
                ),
                (r, radius * 0.6, radius * 0.72, bone_name),
            ],
            6,
            skin,
            None,
        )
        if not foot or i:
            m.spindle(
                q.lerp(r, 0.77),
                r + (r - q).normalized() * 2.6 + Vector((0, -0.5, -1)),
                0.88,
                0.81,
                nail,
                bone_name,
                4,
            )
