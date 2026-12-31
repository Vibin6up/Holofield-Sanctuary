#!/usr/bin/env python3
"""Deterministic procedural PBR texture baker for Holofield-Sanctuary (Wave A / v0.4.0).

Pure Python + NumPy + Pillow — zero external dependencies or new licenses.
Synthesizes cached composite maps under `assets/generated/textures/` directly
from the already-downloaded CC0 Poly Haven & ambientCG maps on disk:
  - `terrain_composite_{diff,rough,nor}.jpg` (2048x2048): blends Ground037
    woodland loam, higher-frequency darkened forest_floor leaf litter around
    trees, Moss002 along stream banks & shady foundation edges, macro value
    noise breakup, and soft contact-AO darkening under cabin/porch/fence/trees.
  - `bark_moss_{diff,rough,nor}.jpg` (1024x1024): seamless vertical fractal
    blend of Moss002 at trunk base (v in [0, 0.24]) into bark_brown_01 above.
  - `hearth_flame.png` (256x256 RGBA): organic licking flame tongue card
    (white-gold core -> amber-orange -> feathered crimson tips -> alpha 0).
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
DL_DIR = REPO_ROOT / "assets" / "downloaded"
TEX_OUT_DIR = REPO_ROOT / "assets" / "generated" / "textures"

TREE_CENTERS = ((1.3, 3.3), (-0.4, -4.1), (5.2, -2.7))


def _stream_x_arr(y: np.ndarray) -> np.ndarray:
    return 3.6 + 0.55 * np.sin(0.45 * y)


def _tile_image(path: Path, size: int, repeat: int, *, mode: str = "RGB") -> np.ndarray:
    """Load a seamless texture, tile it `repeat x repeat`, and resize to `size x size`."""
    img = Image.open(path).convert(mode)
    tile_sz = max(64, size // max(1, repeat))
    small = img.resize((tile_sz, tile_sz), Image.Resampling.BILINEAR)
    arr = np.asarray(small, dtype=np.float32) / 255.0
    tiled = np.tile(arr, (repeat, repeat, 1)) if arr.ndim == 3 else np.tile(arr, (repeat, repeat))
    if tiled.shape[0] != size or tiled.shape[1] != size:
        out_img = Image.fromarray(np.clip(tiled * 255.0, 0, 255).astype(np.uint8), mode=mode)
        out_img = out_img.resize((size, size), Image.Resampling.BILINEAR)
        tiled = np.asarray(out_img, dtype=np.float32) / 255.0
    return tiled


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _value_noise(h: int, w: int, freq: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    grid = rng.uniform(0.0, 1.0, (freq, freq)).astype(np.float32)
    img = Image.fromarray((grid * 255.0).astype(np.uint8), mode="L")
    img = img.resize((w, h), Image.Resampling.BICUBIC)
    return np.asarray(img, dtype=np.float32) / 255.0


def _fbm(h: int, w: int, octaves: tuple[tuple[int, float], ...], seed: int) -> np.ndarray:
    acc = np.zeros((h, w), dtype=np.float32)
    norm = 0.0
    for idx, (freq, weight) in enumerate(octaves):
        acc += weight * _value_noise(h, w, freq, seed + idx * 31)
        norm += weight
    return acc / max(norm, 1e-6)


def _save_rgb(arr: np.ndarray, path: Path, quality: int = 92) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    u8 = np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8)
    Image.fromarray(u8, mode="RGB").save(path, quality=quality)
    return path


def _save_gray(arr: np.ndarray, path: Path, quality: int = 90) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    u8 = np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8)
    Image.fromarray(u8, mode="L").save(path, quality=quality)
    return path


def _blend_normal(n0: np.ndarray, n1: np.ndarray, mask: np.ndarray) -> np.ndarray:
    m = mask[..., None]
    v0 = n0 * 2.0 - 1.0
    v1 = n1 * 2.0 - 1.0
    v = v0 * (1.0 - m) + v1 * m
    mag = np.linalg.norm(v, axis=-1, keepdims=True)
    v = v / np.maximum(mag, 1e-6)
    return v * 0.5 + 0.5


def bake_terrain_composite(
    dl_dir: Path = DL_DIR,
    out_dir: Path = TEX_OUT_DIR,
    *,
    size: int = 4096,
    force: bool = False,
) -> dict[str, Path]:
    """Composite 4K multi-zone woodland terrain PBR maps matching UV [0..1] over [-7.5, +7.5]."""
    out = {
        "diff": out_dir / "terrain_composite_diff.jpg",
        "rough": out_dir / "terrain_composite_rough.jpg",
        "nor": out_dir / "terrain_composite_nor.jpg",
    }
    if not force and all(p.exists() and p.stat().st_size > 10_000 for p in out.values()):
        return out

    tex = dl_dir / "textures"
    g_diff = _tile_image(tex / "Ground037" / "Ground037_2K-JPG_Color.jpg", size, 8)
    g_rough = _tile_image(tex / "Ground037" / "Ground037_2K-JPG_Roughness.jpg", size, 8, mode="L")
    g_nor = _tile_image(tex / "Ground037" / "Ground037_2K-JPG_NormalGL.jpg", size, 8)

    f_diff = _tile_image(tex / "forest_floor" / "forest_floor_diff_2k.jpg", size, 9) * np.array([0.70, 0.62, 0.52], dtype=np.float32)
    f_rough = _tile_image(tex / "forest_floor" / "forest_floor_rough_2k.jpg", size, 9, mode="L")
    f_nor = _tile_image(tex / "forest_floor" / "forest_floor_nor_gl_2k.jpg", size, 9)

    m_diff = _tile_image(tex / "Moss002" / "Moss002_2K-JPG_Color.jpg", size, 9) * np.array([0.54, 0.62, 0.44], dtype=np.float32)
    m_rough = _tile_image(tex / "Moss002" / "Moss002_2K-JPG_Roughness.jpg", size, 9, mode="L")
    m_nor = _tile_image(tex / "Moss002" / "Moss002_2K-JPG_NormalGL.jpg", size, 9)

    # World coordinates corresponding to image pixels (row 0 = v=1 = y=+7.5 in USD/PIL top-down)
    xs = np.linspace(-7.5, 7.5, size, dtype=np.float32)[None, :]
    ys = np.linspace(7.5, -7.5, size, dtype=np.float32)[:, None]

    noise_macro = _fbm(size, size, ((6, 0.50), (14, 0.30), (30, 0.20)), seed=101)
    noise_micro = _fbm(size, size, ((10, 0.55), (24, 0.45)), seed=202)

    # Rich dark forest-humus leaf-litter mask around trees, edges & organic patches
    tree_dist = np.full((size, size), 99.0, dtype=np.float32)
    for tx, ty in TREE_CENTERS:
        d = np.hypot(xs - tx, ys - ty)
        tree_dist = np.minimum(tree_dist, d)
    near_tree = 1.0 - _smoothstep(1.0, 3.9, tree_dist + (noise_macro - 0.5) * 1.4)
    edge_dist = np.maximum(np.abs(xs), np.abs(ys))
    near_edge = _smoothstep(3.8, 7.0, edge_dist + (noise_macro - 0.5) * 1.2)
    leaf_mask = np.clip(0.32 + 0.30 * noise_macro + 0.62 * np.maximum(near_tree, 0.65 * near_edge), 0.18, 0.90)

    # Worn earthy woodland footpath from PorchStep (-0.25, -1.1) -> SteppingStones (3.4, 0.15)
    t_path = np.clip((xs - (-0.25)) / (3.40 - (-0.25)), 0.0, 1.0)
    y_path = -1.10 + t_path * 1.25 + 0.32 * np.sin(t_path * math.pi)
    d_path = np.abs(ys - y_path) + (noise_micro - 0.5) * 0.22
    path_mask = (1.0 - _smoothstep(0.28, 0.72, d_path)) * _smoothstep(-0.5, -0.05, xs) * (1.0 - _smoothstep(3.1, 3.9, xs))

    # Muted moss mask strictly along damp stream banks & shady north cabin eaves
    ds_stream = np.abs(xs - _stream_x_arr(ys))
    stream_moss = 1.0 - _smoothstep(0.75, 1.75, ds_stream + (noise_micro - 0.5) * 0.60)
    north_cabin = (
        np.exp(-((ys - 2.65) ** 2) / 0.85)
        * _smoothstep(-6.0, -5.0, xs)
        * (1.0 - _smoothstep(-1.5, -0.5, xs))
    )
    moss_mask = np.clip(np.maximum(stream_moss * 0.72, north_cabin * 0.65) + 0.20 * (1.0 - _smoothstep(0.25, 0.95, tree_dist)), 0.0, 0.82) * (1.0 - 0.85 * path_mask)

    # Composite layers: Ground037 -> dark loam leaf litter -> muted bank moss -> worn soil path
    diff = g_diff * (1.0 - leaf_mask[..., None]) + f_diff * leaf_mask[..., None]
    rough = g_rough * (1.0 - leaf_mask) + f_rough * leaf_mask
    nor = _blend_normal(g_nor, f_nor, leaf_mask)

    diff = diff * (1.0 - moss_mask[..., None]) + m_diff * moss_mask[..., None]
    rough = rough * (1.0 - moss_mask) + m_rough * moss_mask
    nor = _blend_normal(nor, m_nor, moss_mask)

    dirt_col = np.array([0.28, 0.21, 0.14], dtype=np.float32) * (0.85 + 0.30 * noise_micro[..., None])
    diff = diff * (1.0 - 0.62 * path_mask[..., None]) + dirt_col * (0.62 * path_mask[..., None])
    rough = rough * (1.0 - 0.45 * path_mask) + 0.86 * (0.45 * path_mask)

    # Dark muddy wet apron right at water edge
    mud_mask = 1.0 - _smoothstep(0.68, 1.24, ds_stream + (noise_micro - 0.5) * 0.24)
    diff *= (1.0 - 0.56 * mud_mask[..., None])
    rough = rough * (1.0 - 0.68 * mud_mask)

    # Macro tonal break-up (+/- 16%) to kill repetition
    macro_mod = 0.84 + 0.32 * noise_macro
    diff *= macro_mod[..., None]

    # Soft contact-AO darkening under cabin, porch, perimeter fence & tree trunks
    dx_cab = np.maximum(0.0, np.maximum(-5.60 - xs, xs - (-1.40)))
    dy_cab = np.maximum(0.0, np.maximum(-2.60 - ys, ys - 2.60))
    ao_cab = 0.52 + 0.48 * _smoothstep(0.0, 0.62, np.hypot(dx_cab, dy_cab))

    dx_p = np.maximum(0.0, np.maximum(-1.55 - xs, xs - (-0.36)))
    dy_p = np.maximum(0.0, np.maximum(-2.15 - ys, ys - 0.95))
    ao_porch = 0.62 + 0.38 * _smoothstep(0.0, 0.34, np.hypot(dx_p, dy_p))

    ao_fence = 0.58 + 0.42 * (1.0 - _smoothstep(6.65, 7.38, edge_dist))
    ao_tree = 0.48 + 0.52 * _smoothstep(0.18, 0.86, tree_dist)

    ao = np.minimum(np.minimum(ao_cab, ao_porch), np.minimum(ao_fence, ao_tree))
    diff *= ao[..., None]

    # Kill chartreuse yellow-green cast -> rich natural woodland brown/olive earth!
    diff *= np.array([0.86, 0.72, 0.60], dtype=np.float32)

    _save_rgb(diff, out["diff"], quality=90)
    _save_gray(np.clip(rough, 0.18, 0.98), out["rough"], quality=88)
    _save_rgb(nor, out["nor"], quality=88)
    return out


def bake_bark_moss_blend(
    dl_dir: Path = DL_DIR,
    out_dir: Path = TEX_OUT_DIR,
    *,
    size: int = 2048,
    force: bool = False,
) -> dict[str, Path]:
    """Composite 2K vertical bark with subtle crevice-only dark olive moss at base (v < 0.16)."""
    out = {
        "diff": out_dir / "bark_moss_diff.jpg",
        "rough": out_dir / "bark_moss_rough.jpg",
        "nor": out_dir / "bark_moss_nor.jpg",
    }
    if not force and all(p.exists() and p.stat().st_size > 10_000 for p in out.values()):
        return out

    tex = dl_dir / "textures"
    b_diff = _tile_image(tex / "bark_brown_01" / "bark_brown_01_diff_2k.jpg", size, 2) * np.array([0.84, 0.78, 0.72], dtype=np.float32)
    b_rough = _tile_image(tex / "bark_brown_01" / "bark_brown_01_rough_2k.jpg", size, 2, mode="L")
    b_nor = _tile_image(tex / "bark_brown_01" / "bark_brown_01_nor_gl_2k.jpg", size, 2)

    m_diff = _tile_image(tex / "Moss002" / "Moss002_2K-JPG_Color.jpg", size, 3) * np.array([0.42, 0.46, 0.30], dtype=np.float32)
    m_rough = _tile_image(tex / "Moss002" / "Moss002_2K-JPG_Roughness.jpg", size, 3, mode="L")
    m_nor = _tile_image(tex / "Moss002" / "Moss002_2K-JPG_NormalGL.jpg", size, 3)

    # Row 0 is top (v=1), row size-1 is bottom (v=0) in PIL/USD
    vs = np.linspace(1.0, 0.0, size, dtype=np.float32)[:, None]
    n = _fbm(size, size, ((8, 0.5), (18, 0.3), (36, 0.2)), seed=303)
    # Crevice mask from dark bark furrows so moss grows ONLY in crevices, never a dipped sock!
    b_lum = 0.299 * b_diff[..., 0] + 0.587 * b_diff[..., 1] + 0.114 * b_diff[..., 2]
    crevice = 1.0 - _smoothstep(0.08, 0.28, b_lum)
    base_zone = 1.0 - _smoothstep(0.04, 0.16, vs + (n - 0.5) * 0.12)
    moss_mask = np.clip(base_zone * (0.30 + 0.70 * crevice), 0.0, 0.68)
    root_ao = 0.58 + 0.42 * _smoothstep(0.0, 0.11, vs)

    diff = (b_diff * (1.0 - moss_mask[..., None]) + m_diff * moss_mask[..., None]) * root_ao[..., None]
    rough = b_rough * (1.0 - moss_mask) + m_rough * moss_mask
    nor = _blend_normal(b_nor, m_nor, moss_mask)

    _save_rgb(diff, out["diff"], quality=90)
    _save_gray(np.clip(rough, 0.28, 0.98), out["rough"], quality=88)
    _save_rgb(nor, out["nor"], quality=88)
    return out


def bake_hearth_flame_card(
    out_dir: Path = TEX_OUT_DIR,
    *,
    size: int = 256,
    force: bool = False,
) -> Path:
    """Generate a feathered 256x256 RGBA licking flame tongue card for hearth fire."""
    out_path = out_dir / "hearth_flame.png"
    if not force and out_path.exists() and out_path.stat().st_size > 2_000:
        return out_path

    u = np.linspace(-1.0, 1.0, size, dtype=np.float32)[None, :]
    # v=0 at bottom of flame, v=1 at tip
    v = np.linspace(1.0, 0.0, size, dtype=np.float32)[:, None]

    n = _fbm(size, size, ((5, 0.55), (11, 0.30), (23, 0.15)), seed=404)
    # Sideways licking sway increasing with height
    sway = 0.16 * (v ** 1.3) * np.sin(5.2 * v + 1.8 * n)
    uu = u - sway
    # Teardrop width envelope (full at v=0.22, tapers organically to point at v=0.92)
    env = np.maximum(0.0, np.sin(np.pi * np.clip(v / 0.95, 0.0, 1.0))) ** 0.72 * (1.0 - 0.55 * (v ** 1.6))
    half_w = np.maximum(0.01, 0.52 * env + 0.16 * (n - 0.5) * v)
    dist = np.abs(uu) / half_w
    density = np.clip(1.0 - dist ** 2.2, 0.0, 1.0)
    # Soft bottom & top fade
    v_fade = _smoothstep(0.0, 0.12, v) * (1.0 - _smoothstep(0.55, 0.98, v + (n - 0.5) * 0.24))
    alpha = np.clip((density ** 1.25) * v_fade * 0.95, 0.0, 0.92)

    # Color gradient: white-gold core -> rich amber-orange -> deep crimson wisps
    heat = np.clip(alpha * (1.05 - 0.82 * v) + 0.10 * (1.0 - dist), 0.0, 1.0)
    r = np.clip(0.88 + 0.30 * heat, 0.0, 1.0)
    g = np.clip(0.12 + 0.86 * (heat ** 1.65), 0.0, 1.0)
    b = np.clip(0.02 + 0.52 * (heat ** 4.0), 0.0, 1.0)

    rgba = np.stack([r, g, b, alpha], axis=-1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(rgba * 255.0, 0, 255).astype(np.uint8), mode="RGBA").save(out_path)
    return out_path


def bake_water_ripples_normal(
    out_dir: Path = TEX_OUT_DIR,
    *,
    size: int = 512,
    force: bool = False,
) -> Path:
    """Bake a seamlessly tileable 512x512 directional capillary wave normal map."""
    out_path = out_dir / "water_ripples_nor.jpg"
    if not force and out_path.exists() and out_path.stat().st_size > 4_000:
        return out_path

    u = np.linspace(0.0, 2.0 * math.pi, size, endpoint=False, dtype=np.float32)[None, :]
    v = np.linspace(0.0, 2.0 * math.pi, size, endpoint=False, dtype=np.float32)[:, None]

    harmonics = (
        (1, 2, 0.34, 0.4),
        (2, -3, 0.28, 1.3),
        (3, 4, 0.22, 2.7),
        (4, -5, 0.16, 0.9),
        (6, 7, 0.11, 3.8),
        (8, -9, 0.08, 5.1),
    )
    h = np.zeros((size, size), dtype=np.float32)
    for kx, ky, amp, ph in harmonics:
        # Slight downstream bias along v
        h += amp * np.sin(kx * u + ky * v + ph)
        h += 0.35 * amp * np.cos(-kx * u + (ky + 1) * v - 0.5 * ph)

    # Periodic central-difference gradients (readable ~12-22 deg woodland brook slopes)
    scale = (size / (2.0 * math.pi)) * 0.055
    gx = (np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)) * 0.5 * scale
    gy = (np.roll(h, -1, axis=0) - np.roll(h, 1, axis=0)) * 0.5 * scale

    nx = -gx
    ny = -gy
    nz = np.ones_like(h)
    norm = np.sqrt(nx * nx + ny * ny + nz * nz)
    nor = np.stack([nx / norm, ny / norm, nz / norm], axis=-1) * 0.5 + 0.5
    return _save_rgb(nor, out_path, quality=92)


def bake_hearth_rug(
    out_dir: Path = TEX_OUT_DIR,
    *,
    size: int = 512,
    force: bool = False,
) -> dict[str, Path]:
    """Bake aged woven botanical hearth rug with matching normal & roughness maps."""
    out = {
        "diff": out_dir / "hearth_rug_diff.jpg",
        "nor": out_dir / "hearth_rug_nor.jpg",
        "rough": out_dir / "hearth_rug_rough.jpg",
    }
    if not force and all(p.exists() and p.stat().st_size > 4_000 for p in out.values()):
        return out

    u = np.linspace(0.0, 1.0, size, dtype=np.float32)[None, :]
    v = np.linspace(0.0, 1.0, size, dtype=np.float32)[:, None]

    edge_d = np.minimum(np.minimum(u, 1.0 - u), np.minimum(v, 1.0 - v))
    du = np.abs(u - 0.5)
    dv = np.abs(v - 0.5)
    diamond = du / 0.24 + dv / 0.26

    # Desaturated aged botanical dyes (25% softer than raw primaries!)
    col_terracotta = np.array([0.41, 0.21, 0.14], dtype=np.float32)
    col_moss = np.array([0.18, 0.24, 0.16], dtype=np.float32)
    col_ochre = np.array([0.52, 0.39, 0.21], dtype=np.float32)
    col_cream = np.array([0.64, 0.59, 0.50], dtype=np.float32)

    img = np.broadcast_to(col_terracotta, (size, size, 3)).copy()
    mask_moss = (edge_d >= 0.055) & (edge_d < 0.115)
    mask_ochre_outer = (edge_d >= 0.115) & (edge_d < 0.145)
    mask_cream = (edge_d >= 0.145) & (edge_d < 0.185)
    mask_inner_field = edge_d >= 0.185
    img[mask_moss] = col_moss
    img[mask_ochre_outer] = col_ochre
    img[mask_cream] = col_cream
    img[mask_inner_field] = col_terracotta * 0.88

    zz = np.sin((u + v) * 90.0) * np.sin((u - v) * 90.0)
    img[mask_cream & (zz > 0.55)] = col_moss * 1.06

    img[(diamond < 1.05) & (diamond >= 0.86)] = col_cream
    img[(diamond < 0.86) & (diamond >= 0.56)] = col_moss
    img[diamond < 0.56] = col_ochre
    img[diamond < 0.28] = col_cream

    warp = np.sin(u * 240.0 * math.pi)
    weft = np.sin(v * 140.0 * math.pi)
    h_weave = 0.5 + 0.26 * (warp * weft) + 0.14 * _fbm(size, size, ((10, 0.55), (26, 0.45)), seed=515)
    noise = _fbm(size, size, ((8, 0.55), (20, 0.45)), seed=515)
    wear = 0.90 + 0.18 * noise
    img *= ((0.88 + 0.18 * h_weave) * wear)[..., None]

    fringe = 0.56 + 0.44 * _smoothstep(0.0, 0.035, edge_d)
    img *= fringe[..., None]

    gx = (np.roll(h_weave, -1, axis=1) - np.roll(h_weave, 1, axis=1)) * 3.8
    gy = (np.roll(h_weave, -1, axis=0) - np.roll(h_weave, 1, axis=0)) * 3.8
    nz = np.ones_like(gx)
    inv_n = 1.0 / np.sqrt(gx * gx + gy * gy + nz * nz)
    nor = np.stack([-gx * inv_n, -gy * inv_n, nz * inv_n], axis=-1) * 0.5 + 0.5
    rough = np.clip(0.84 + 0.12 * (1.0 - h_weave), 0.72, 0.98)

    _save_rgb(img, out["diff"], quality=92)
    _save_rgb(nor, out["nor"], quality=90)
    _save_gray(rough, out["rough"], quality=88)
    return out


def bake_firebox_soot(
    out_dir: Path = TEX_OUT_DIR,
    *,
    size: int = 512,
    force: bool = False,
) -> Path:
    """Dark soot-streaked firebrick liner for cabin hearth interior."""
    out_path = out_dir / "firebox_soot_diff.jpg"
    if not force and out_path.exists() and out_path.stat().st_size > 3_000:
        return out_path
    u = np.linspace(0.0, 1.0, size, dtype=np.float32)[None, :]
    v = np.linspace(1.0, 0.0, size, dtype=np.float32)[:, None]
    n = _fbm(size, size, ((6, 0.5), (14, 0.3), (32, 0.2)), seed=808)
    rows = 8.0
    cols = 4.0
    row_i = np.floor(v * rows)
    off = 0.5 * (row_i % 2)
    bv = np.mod(v * rows, 1.0)
    bu = np.mod(u * cols + off, 1.0)
    mortar = (bv < 0.08) | (bu < 0.05)
    brick_col = np.array([0.22, 0.14, 0.11], dtype=np.float32) * (0.78 + 0.44 * n[..., None])
    img = np.where(mortar[..., None], np.array([0.08, 0.07, 0.07], dtype=np.float32), brick_col)
    soot = np.clip(0.35 + 0.55 * v + 0.20 * (n - 0.5), 0.15, 0.88)
    img *= (1.0 - 0.72 * soot[..., None])
    return _save_rgb(img, out_path, quality=90)


def bake_polypore_fungi(
    out_dir: Path = TEX_OUT_DIR,
    *,
    size: int = 256,
    force: bool = False,
) -> Path:
    """Concentric cream-and-chestnut woodland bracket-fungus texture."""
    out_path = out_dir / "polypore_fungi_diff.jpg"
    if not force and out_path.exists() and out_path.stat().st_size > 2_000:
        return out_path
    u = np.linspace(-1.0, 1.0, size, dtype=np.float32)[None, :]
    v = np.linspace(0.0, 1.0, size, dtype=np.float32)[:, None]
    r = np.hypot(u, v)
    n = _fbm(size, size, ((6, 0.6), (16, 0.4)), seed=909)
    ring = 0.5 + 0.5 * np.sin((r * 22.0 + n * 2.2))
    dark = np.array([0.24, 0.14, 0.08], dtype=np.float32)
    cream = np.array([0.66, 0.56, 0.40], dtype=np.float32)
    img = dark * (1.0 - ring[..., None]) + cream * ring[..., None]
    img *= (0.78 + 0.24 * _smoothstep(0.05, 0.85, r))[..., None]
    return _save_rgb(img, out_path, quality=90)


def bake_cushion_linen(
    out_dir: Path = TEX_OUT_DIR,
    *,
    size: int = 256,
    force: bool = False,
) -> dict[str, Path]:
    """Soft woven oatmeal linen maps for the SleepingBasket cushion."""
    out = {
        "diff": out_dir / "cushion_linen_diff.jpg",
        "nor": out_dir / "cushion_linen_nor.jpg",
        "rough": out_dir / "cushion_linen_rough.jpg",
    }
    if not force and all(p.exists() and p.stat().st_size > 2_000 for p in out.values()):
        return out
    u = np.linspace(0.0, 1.0, size, dtype=np.float32)[None, :]
    v = np.linspace(0.0, 1.0, size, dtype=np.float32)[:, None]
    n = _fbm(size, size, ((6, 0.6), (16, 0.4)), seed=1212)
    weave = 0.5 + 0.25 * (np.sin(u * 120.0 * math.pi) + np.sin(v * 120.0 * math.pi))
    base = np.array([0.66, 0.58, 0.46], dtype=np.float32)
    diff = base * (0.86 + 0.18 * weave + 0.10 * (n - 0.5))[..., None]
    gx = (np.roll(weave, -1, axis=1) - np.roll(weave, 1, axis=1)) * 2.4
    gy = (np.roll(weave, -1, axis=0) - np.roll(weave, 1, axis=0)) * 2.4
    nz = np.ones_like(gx)
    inv_n = 1.0 / np.sqrt(gx * gx + gy * gy + nz * nz)
    nor = np.stack([-gx * inv_n, -gy * inv_n, nz * inv_n], axis=-1) * 0.5 + 0.5
    rough = np.clip(0.86 + 0.08 * (1.0 - weave), 0.78, 0.98)
    _save_rgb(diff, out["diff"], quality=90)
    _save_rgb(nor, out["nor"], quality=88)
    _save_gray(rough, out["rough"], quality=88)
    return out


def bake_butterfly_wing(
    out_dir: Path = TEX_OUT_DIR,
    *,
    size: int = 256,
    force: bool = False,
) -> Path:
    """Bake a 256x256 RGBA Morpho-blue & amber-gold swallowtail wing (hinged at u=0)."""
    out_path = out_dir / "butterfly_wing.png"
    if not force and out_path.exists() and out_path.stat().st_size > 1_500:
        return out_path

    # u=0 at thorax hinge, u=1 at wingtip; v=0 bottom, v=1 top
    u = np.linspace(0.0, 1.0, size, dtype=np.float32)[None, :]
    v = np.linspace(1.0, 0.0, size, dtype=np.float32)[:, None]

    # Forewing upper lobe + hindwing lower lobe contour
    df_u = (u - 0.52) / 0.45
    df_v = (v - 0.68) / 0.28
    # Sweep forewing tip upward-outward
    fore = np.hypot(df_u - 0.22 * (v - 0.55), df_v)

    dh_u = (u - 0.36) / 0.33
    dh_v = (v - 0.30) / 0.24
    hind = np.hypot(dh_u, dh_v)

    d_wing = np.minimum(fore, hind)
    # Feather edge smoothly
    alpha = 1.0 - _smoothstep(0.88, 1.02, d_wing)
    # Pinch cleanly near hinge (u -> 0)
    alpha *= _smoothstep(0.0, 0.04, u)

    # Dark velvet border with luminous Morpho cyan-blue inner field
    inner_mask = 1.0 - _smoothstep(0.58, 0.78, d_wing)
    blue_core = np.stack([
        0.08 + 0.14 * (1.0 - d_wing),
        0.48 + 0.38 * (1.0 - 0.5 * d_wing),
        0.88 + 0.12 * (1.0 - d_wing),
    ], axis=-1)
    velvet = np.array([0.06, 0.05, 0.08], dtype=np.float32)

    # Subtle dark radiating wing veins
    ang = np.arctan2(v - 0.50, u + 0.04)
    vein = np.exp(-((np.sin(ang * 7.5)) ** 2) / 0.012) * _smoothstep(0.08, 0.35, u)

    rgb = velvet * (1.0 - inner_mask[..., None]) + blue_core * inner_mask[..., None]
    rgb *= (1.0 - 0.45 * vein[..., None])

    # Amber-gold margin spots inside the dark border
    border_band = (d_wing >= 0.72) & (d_wing <= 0.86)
    spot_wave = np.sin(ang * 10.0)
    gold_spots = border_band & (spot_wave > 0.72)
    rgb[gold_spots] = np.array([0.96, 0.76, 0.22], dtype=np.float32)

    rgba = np.concatenate([np.clip(rgb, 0.0, 1.0), np.clip(alpha, 0.0, 1.0)[..., None]], axis=-1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(rgba * 255.0, 0, 255).astype(np.uint8), mode="RGBA").save(out_path)
    return out_path


def bake_water_foam_rgba(
    out_dir: Path = TEX_OUT_DIR,
    *,
    size: int = 256,
    force: bool = False,
) -> Path:
    """Bake a 256x256 RGBA lacy feathered foam-bubble texture fading cleanly to alpha=0 at edges."""
    out_path = out_dir / "water_foam_rgba.png"
    if not force and out_path.exists() and out_path.stat().st_size > 1_500:
        return out_path

    u = np.linspace(0.0, 1.0, size, dtype=np.float32)[None, :]
    v = np.linspace(0.0, 1.0, size, dtype=np.float32)[:, None]

    n1 = _fbm(size, size, ((6, 0.45), (14, 0.35), (28, 0.20)), seed=612)
    n2 = _fbm(size, size, ((10, 0.50), (22, 0.30), (44, 0.20)), seed=733)
    # Soft lacy bubble web (no solid uniform white patch!)
    lace = _smoothstep(0.46, 0.72, n1) * (1.0 - 0.65 * _smoothstep(0.55, 0.78, n2))
    # Smooth radial/edge fade strictly to 0 at u=0,1 and v=0,1
    edge_u = _smoothstep(0.0, 0.24, u) * _smoothstep(0.0, 0.24, 1.0 - u)
    edge_v = _smoothstep(0.0, 0.22, v) * _smoothstep(0.0, 0.22, 1.0 - v)
    # Stretch gently downstream so it reads as delicate translucent riffle streaks
    ell = np.exp(-(((u - 0.5) / 0.34) ** 2 + ((v - 0.48) / 0.36) ** 2))
    alpha = np.clip(lace * edge_u * edge_v * (0.40 + 0.60 * ell) * 0.55, 0.0, 0.34)

    # Restrained off-white RGB so SunLight=4200 never blows it out to neon white
    rgb = np.zeros((size, size, 3), dtype=np.float32)
    rgb[..., 0] = 0.62
    rgb[..., 1] = 0.66
    rgb[..., 2] = 0.66
    rgba = np.concatenate([rgb, alpha[..., None]], axis=-1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(rgba * 255.0, 0, 255).astype(np.uint8), mode="RGBA").save(out_path)
    return out_path


def bake_sisal(out_dir: Path, *, force: bool = False) -> dict[str, Path]:
    """Periodic three-strand sisal, one circumference by 3.6 diameters."""
    paths = {key: out_dir / f"sisal_v1_{key}.png" for key in ("diff", "nor", "rough", "ao")}
    if not force and all(p.is_file() for p in paths.values()):
        return paths

    # File rows run downward while USD texture V increases upward.
    h, w = 1024, 512
    y, x = np.mgrid[:h, :w].astype(np.float32)
    u, v = (x + 0.5) / w, 1 - (y + 0.5) / h
    rng = np.random.default_rng(347)

    def noise(x, y, nx, ny):
        """Interpolated periodic noise in the moving frame of the yarn."""
        grid = rng.normal(size=(ny, nx)).astype(np.float32)
        x, y = x * nx, y * ny
        ix, iy = np.floor(x).astype(int), np.floor(y).astype(int)
        dx, dy = (x - ix).astype(np.float32), (y - iy).astype(np.float32)
        lo = grid[iy % ny, ix % nx] * (1 - dx) + grid[iy % ny, (ix + 1) % nx] * dx
        hi = grid[(iy + 1) % ny, ix % nx] * (1 - dx) + grid[(iy + 1) % ny, (ix + 1) % nx] * dx
        return lo * (1 - dy) + hi * dy

    strand = u - v + 0.003 * noise(u - v, v, 9, 7)
    phase = np.cos(6 * np.pi * strand)
    groove = ((1 - phase) * 0.5) ** 4
    # The component yarns are countertwisted relative to the lay.
    yarn = strand + 0.014 * np.sin(6 * np.pi * strand) + v / 3
    # Each vertical tile shifts the fibre coordinates by 2/3 of a turn.
    # Sample a three-period field so every octave joins at the UV seam.
    yarn += 0.003 * noise(3 * yarn, v, 7, 13) + 0.002 * noise(3 * yarn, v, 21, 41)
    ridges = (0.5 + 0.5 * np.cos(2 * np.pi * 30 * yarn)) ** 3
    flax = noise(3 * yarn, v, 70, 23)
    flecks = noise(3 * yarn, v, 118, 101)
    tone = noise(strand, v, 14, 6)
    fibers = 0.113 * flax + 0.069 * flecks + 0.049 * tone - 0.145 * ridges
    tint = 1.02 - 0.31 * groove + fibers
    rgb = tint[..., None] * np.array([0.78, 0.644, 0.451], dtype=np.float32)
    rgb += np.maximum(0, flax - 1)[:, :, None] * [0.008, 0.018, 0.034]

    # Scale derivatives by the physical texel aspect. Keep the deep channel
    # narrow; the larger twist is already present in the rope silhouette.
    height = -0.006 * groove - 0.0015 * ridges + 0.00065 * flax + 0.00018 * flecks
    du = (np.roll(height, -1, 1) - np.roll(height, 1, 1)) * (w / 2)
    dv = (np.roll(height, 1, 0) - np.roll(height, -1, 0)) * (h * np.pi / 7.2)
    n = np.stack((-du, -dv, np.ones_like(du)), axis=-1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    maps = {
        "diff": rgb,
        "nor": n * 0.5 + 0.5,
        "ao": 1 - 0.2 * groove - 0.06 * ridges,
        "rough": 0.81 + 0.09 * groove - 0.035 * flax + 0.024 * flecks,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, values in maps.items():
        Image.fromarray(np.rint(values.clip(0, 1) * 255).astype(np.uint8)).save(paths[name])
    return paths


def bake_all(dl_dir: Path = DL_DIR, out_dir: Path = TEX_OUT_DIR, *, force: bool = False) -> dict[str, Path]:
    res: dict[str, Path] = {}
    res.update({f"sisal_{k}": v for k, v in bake_sisal(out_dir, force=force).items()})
    terr = bake_terrain_composite(dl_dir, out_dir, force=force)
    bark = bake_bark_moss_blend(dl_dir, out_dir, force=force)
    flame = bake_hearth_flame_card(out_dir, force=force)
    water_nor = bake_water_ripples_normal(out_dir, force=force)
    water_foam = bake_water_foam_rgba(out_dir, force=force)
    rug = bake_hearth_rug(out_dir, force=force)
    wing_rgba = bake_butterfly_wing(out_dir, force=force)
    soot = bake_firebox_soot(out_dir, force=force)
    fungi = bake_polypore_fungi(out_dir, force=force)
    linen = bake_cushion_linen(out_dir, force=force)
    res["terrain_diff"] = terr["diff"]
    res["terrain_rough"] = terr["rough"]
    res["terrain_nor"] = terr["nor"]
    res["bark_moss_diff"] = bark["diff"]
    res["bark_moss_rough"] = bark["rough"]
    res["bark_moss_nor"] = bark["nor"]
    res["hearth_flame"] = flame
    res["water_ripples_nor"] = water_nor
    res["water_foam_rgba"] = water_foam
    res["hearth_rug_diff"] = rug["diff"]
    res["hearth_rug_nor"] = rug["nor"]
    res["hearth_rug_rough"] = rug["rough"]
    res["butterfly_wing"] = wing_rgba
    res["firebox_soot_diff"] = soot
    res["polypore_fungi_diff"] = fungi
    res["cushion_linen_diff"] = linen["diff"]
    res["cushion_linen_nor"] = linen["nor"]
    res["cushion_linen_rough"] = linen["rough"]
    return res


if __name__ == "__main__":
    paths = bake_all(force=True)
    for k, p in paths.items():
        print(f"[procedural_textures] {k}: {p} ({p.stat().st_size} B)")
