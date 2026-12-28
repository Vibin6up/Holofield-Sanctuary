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
    size: int = 2048,
    force: bool = False,
) -> dict[str, Path]:
    """Composite 2K multi-zone woodland terrain PBR maps matching UV [0..1] over [-7.5, +7.5]."""
    out = {
        "diff": out_dir / "terrain_composite_diff.jpg",
        "rough": out_dir / "terrain_composite_rough.jpg",
        "nor": out_dir / "terrain_composite_nor.jpg",
    }
    if not force and all(p.exists() and p.stat().st_size > 10_000 for p in out.values()):
        return out

    tex = dl_dir / "textures"
    g_diff = _tile_image(tex / "Ground037" / "Ground037_2K-JPG_Color.jpg", size, 9)
    g_rough = _tile_image(tex / "Ground037" / "Ground037_2K-JPG_Roughness.jpg", size, 9, mode="L")
    g_nor = _tile_image(tex / "Ground037" / "Ground037_2K-JPG_NormalGL.jpg", size, 9)

    f_diff = _tile_image(tex / "forest_floor" / "forest_floor_diff_2k.jpg", size, 10) * np.array([0.72, 0.70, 0.65], dtype=np.float32)
    f_rough = _tile_image(tex / "forest_floor" / "forest_floor_rough_2k.jpg", size, 10, mode="L")
    f_nor = _tile_image(tex / "forest_floor" / "forest_floor_nor_gl_2k.jpg", size, 10)

    m_diff = _tile_image(tex / "Moss002" / "Moss002_2K-JPG_Color.jpg", size, 10) * np.array([0.78, 0.86, 0.72], dtype=np.float32)
    m_rough = _tile_image(tex / "Moss002" / "Moss002_2K-JPG_Roughness.jpg", size, 10, mode="L")
    m_nor = _tile_image(tex / "Moss002" / "Moss002_2K-JPG_NormalGL.jpg", size, 10)

    # World coordinates corresponding to image pixels (row 0 = v=1 = y=+7.5 in USD/PIL top-down)
    xs = np.linspace(-7.5, 7.5, size, dtype=np.float32)[None, :]
    ys = np.linspace(7.5, -7.5, size, dtype=np.float32)[:, None]

    noise_macro = _fbm(size, size, ((6, 0.50), (14, 0.30), (30, 0.20)), seed=101)
    noise_micro = _fbm(size, size, ((10, 0.55), (24, 0.45)), seed=202)

    # Leaf-litter mask around tree bases & organic outer patches
    tree_dist = np.full((size, size), 99.0, dtype=np.float32)
    for tx, ty in TREE_CENTERS:
        d = np.hypot(xs - tx, ys - ty)
        tree_dist = np.minimum(tree_dist, d)
    near_tree = 1.0 - _smoothstep(1.2, 3.8, tree_dist + (noise_macro - 0.5) * 1.4)
    edge_dist = np.maximum(np.abs(xs), np.abs(ys))
    near_edge = _smoothstep(4.5, 7.2, edge_dist + (noise_macro - 0.5) * 1.1)
    leaf_mask = np.clip(0.20 * noise_macro + 0.78 * np.maximum(near_tree, 0.55 * near_edge), 0.0, 0.85)

    # Moss mask along stream banks & shady north cabin eaves
    ds_stream = np.abs(xs - _stream_x_arr(ys))
    stream_moss = 1.0 - _smoothstep(0.65, 1.85, ds_stream + (noise_micro - 0.5) * 0.65)
    north_cabin = (
        np.exp(-((ys - 2.65) ** 2) / 0.9)
        * _smoothstep(-6.0, -5.0, xs)
        * (1.0 - _smoothstep(-1.5, -0.5, xs))
    )
    moss_mask = np.clip(np.maximum(stream_moss * 0.85, north_cabin * 0.75) + 0.28 * (1.0 - _smoothstep(0.25, 1.05, tree_dist)), 0.0, 0.92)

    # Composite layers: Ground037 base -> leaf litter -> stream/root moss
    diff = g_diff * (1.0 - leaf_mask[..., None]) + f_diff * leaf_mask[..., None]
    rough = g_rough * (1.0 - leaf_mask) + f_rough * leaf_mask
    nor = _blend_normal(g_nor, f_nor, leaf_mask)

    diff = diff * (1.0 - moss_mask[..., None]) + m_diff * moss_mask[..., None]
    rough = rough * (1.0 - moss_mask) + m_rough * moss_mask
    nor = _blend_normal(nor, m_nor, moss_mask)

    # Dark muddy bank right at water edge (gradually glistening into wet soil)
    mud_mask = 1.0 - _smoothstep(0.62, 1.18, ds_stream + (noise_micro - 0.5) * 0.25)
    diff *= (1.0 - 0.50 * mud_mask[..., None])
    rough = rough * (1.0 - 0.65 * mud_mask)

    # Macro tonal break-up (+/- 14%) to kill all repetition
    macro_mod = 0.86 + 0.28 * noise_macro
    diff *= macro_mod[..., None]

    # Soft contact-AO darkening under cabin, porch, perimeter fence & tree trunks
    dx_cab = np.maximum(0.0, np.maximum(-5.60 - xs, xs - (-1.40)))
    dy_cab = np.maximum(0.0, np.maximum(-2.60 - ys, ys - 2.60))
    d_cab = np.hypot(dx_cab, dy_cab)
    ao_cab = 0.56 + 0.44 * _smoothstep(0.0, 0.58, d_cab)

    dx_p = np.maximum(0.0, np.maximum(-1.55 - xs, xs - (-0.36)))
    dy_p = np.maximum(0.0, np.maximum(-2.15 - ys, ys - 0.95))
    ao_porch = 0.66 + 0.34 * _smoothstep(0.0, 0.32, np.hypot(dx_p, dy_p))

    ao_fence = 0.62 + 0.38 * (1.0 - _smoothstep(6.75, 7.38, edge_dist))
    ao_tree = 0.52 + 0.48 * _smoothstep(0.18, 0.82, tree_dist)

    ao = np.minimum(np.minimum(ao_cab, ao_porch), np.minimum(ao_fence, ao_tree))
    diff *= ao[..., None]

    # Subtle rich humus darkening (no washed-out beige parking lot!)
    diff *= np.array([0.82, 0.84, 0.78], dtype=np.float32)

    _save_rgb(diff, out["diff"])
    _save_gray(np.clip(rough, 0.15, 0.98), out["rough"])
    _save_rgb(nor, out["nor"])
    return out


def bake_bark_moss_blend(
    dl_dir: Path = DL_DIR,
    out_dir: Path = TEX_OUT_DIR,
    *,
    size: int = 1024,
    force: bool = False,
) -> dict[str, Path]:
    """Composite 1K seamless vertical bark-to-moss texture (moss at trunk base v in [0, 0.24])."""
    out = {
        "diff": out_dir / "bark_moss_diff.jpg",
        "rough": out_dir / "bark_moss_rough.jpg",
        "nor": out_dir / "bark_moss_nor.jpg",
    }
    if not force and all(p.exists() and p.stat().st_size > 10_000 for p in out.values()):
        return out

    tex = dl_dir / "textures"
    b_diff = _tile_image(tex / "bark_brown_01" / "bark_brown_01_diff_2k.jpg", size, 2) * np.array([0.88, 0.84, 0.80], dtype=np.float32)
    b_rough = _tile_image(tex / "bark_brown_01" / "bark_brown_01_rough_2k.jpg", size, 2, mode="L")
    b_nor = _tile_image(tex / "bark_brown_01" / "bark_brown_01_nor_gl_2k.jpg", size, 2)

    m_diff = _tile_image(tex / "Moss002" / "Moss002_2K-JPG_Color.jpg", size, 3) * np.array([0.66, 0.76, 0.56], dtype=np.float32)
    m_rough = _tile_image(tex / "Moss002" / "Moss002_2K-JPG_Roughness.jpg", size, 3, mode="L")
    m_nor = _tile_image(tex / "Moss002" / "Moss002_2K-JPG_NormalGL.jpg", size, 3)

    # Row 0 is top (v=1), row size-1 is bottom (v=0) in PIL/USD
    vs = np.linspace(1.0, 0.0, size, dtype=np.float32)[:, None]
    n = _fbm(size, size, ((8, 0.5), (18, 0.3), (36, 0.2)), seed=303)
    moss_mask = 1.0 - _smoothstep(0.10, 0.34, vs + (n - 0.5) * 0.22)
    # Darken root contact slightly at very bottom v < 0.08
    root_ao = 0.62 + 0.38 * _smoothstep(0.0, 0.14, vs)

    diff = (b_diff * (1.0 - moss_mask[..., None]) + m_diff * moss_mask[..., None]) * root_ao[..., None]
    rough = b_rough * (1.0 - moss_mask) + m_rough * moss_mask
    nor = _blend_normal(b_nor, m_nor, moss_mask)

    _save_rgb(diff, out["diff"])
    _save_gray(np.clip(rough, 0.25, 0.98), out["rough"])
    _save_rgb(nor, out["nor"])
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
    v_fade = _smoothstep(0.0, 0.10, v) * (1.0 - _smoothstep(0.62, 0.98, v + (n - 0.5) * 0.22))
    alpha = np.clip(density * v_fade * 1.15, 0.0, 1.0)

    # Color gradient: white-gold core -> rich amber-orange -> deep crimson tips
    heat = np.clip(alpha * (1.15 - 0.78 * v) + 0.12 * (1.0 - dist), 0.0, 1.0)
    r = np.clip(0.85 + 0.45 * heat, 0.0, 1.0)
    g = np.clip(0.14 + 0.90 * (heat ** 1.45), 0.0, 1.0)
    b = np.clip(0.02 + 0.68 * (heat ** 3.6), 0.0, 1.0)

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
) -> Path:
    """Bake a warm woven botanical hearth rug with concentric borders & diamond medallion."""
    out_path = out_dir / "hearth_rug_diff.jpg"
    if not force and out_path.exists() and out_path.stat().st_size > 4_000:
        return out_path

    u = np.linspace(0.0, 1.0, size, dtype=np.float32)[None, :]
    v = np.linspace(0.0, 1.0, size, dtype=np.float32)[:, None]

    # Distance to nearest edge for crisp concentric rug borders
    edge_d = np.minimum(np.minimum(u, 1.0 - u), np.minimum(v, 1.0 - v))
    du = np.abs(u - 0.5)
    dv = np.abs(v - 0.5)
    diamond = du / 0.24 + dv / 0.26

    col_terracotta = np.array([0.54, 0.24, 0.14], dtype=np.float32)
    col_moss = np.array([0.20, 0.30, 0.18], dtype=np.float32)
    col_ochre = np.array([0.68, 0.48, 0.20], dtype=np.float32)
    col_cream = np.array([0.78, 0.72, 0.60], dtype=np.float32)

    img = np.broadcast_to(col_terracotta, (size, size, 3)).copy()

    # Concentric border bands
    mask_moss = (edge_d >= 0.055) & (edge_d < 0.115)
    mask_ochre_outer = (edge_d >= 0.115) & (edge_d < 0.145)
    mask_cream = (edge_d >= 0.145) & (edge_d < 0.185)
    mask_inner_field = edge_d >= 0.185

    img[mask_moss] = col_moss
    img[mask_ochre_outer] = col_ochre
    img[mask_cream] = col_cream
    # Subtle inner field darker warm terracotta
    img[mask_inner_field] = col_terracotta * 0.88

    # Subtle geometric zig-zag dots inside cream band
    zz = np.sin((u + v) * 90.0) * np.sin((u - v) * 90.0)
    dot_mask = mask_cream & (zz > 0.55)
    img[dot_mask] = col_moss * 1.08

    # Central diamond medallion motif
    m_med_outer = (diamond < 1.05) & (diamond >= 0.86)
    m_med_mid = (diamond < 0.86) & (diamond >= 0.56)
    m_med_core = diamond < 0.56
    m_med_star = (diamond < 0.28)
    img[m_med_outer] = col_cream
    img[m_med_mid] = col_moss
    img[m_med_core] = col_ochre
    img[m_med_star] = col_cream

    # Fine woven warp/weft thread grain + subtle organic noise
    weave = 0.90 + 0.10 * (np.sin(u * 180.0 * math.pi) * np.sin(v * 180.0 * math.pi))
    noise = _fbm(size, size, ((8, 0.55), (20, 0.45)), seed=515)
    img *= (weave * (0.93 + 0.14 * noise))[..., None]

    # Soft fringe darkening along the outer 3% edge
    fringe = 0.58 + 0.42 * _smoothstep(0.0, 0.035, edge_d)
    img *= fringe[..., None]
    return _save_rgb(img, out_path, quality=92)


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
    # Stretch gently downstream so it reads as riffle streaks behind stones
    ell = np.exp(-(((u - 0.5) / 0.34) ** 2 + ((v - 0.48) / 0.36) ** 2))
    alpha = np.clip(lace * edge_u * edge_v * (0.45 + 0.55 * ell) * 1.15, 0.0, 0.78)

    # Restrained off-white RGB so SunLight=4200 never blows it out to neon white
    rgb = np.zeros((size, size, 3), dtype=np.float32)
    rgb[..., 0] = 0.62
    rgb[..., 1] = 0.66
    rgb[..., 2] = 0.66
    rgba = np.concatenate([rgb, alpha[..., None]], axis=-1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(rgba * 255.0, 0, 255).astype(np.uint8), mode="RGBA").save(out_path)
    return out_path


def bake_all(dl_dir: Path = DL_DIR, out_dir: Path = TEX_OUT_DIR, *, force: bool = False) -> dict[str, Path]:
    res: dict[str, Path] = {}
    terr = bake_terrain_composite(dl_dir, out_dir, force=force)
    bark = bake_bark_moss_blend(dl_dir, out_dir, force=force)
    flame = bake_hearth_flame_card(out_dir, force=force)
    water_nor = bake_water_ripples_normal(out_dir, force=force)
    water_foam = bake_water_foam_rgba(out_dir, force=force)
    rug_diff = bake_hearth_rug(out_dir, force=force)
    wing_rgba = bake_butterfly_wing(out_dir, force=force)
    res["terrain_diff"] = terr["diff"]
    res["terrain_rough"] = terr["rough"]
    res["terrain_nor"] = terr["nor"]
    res["bark_moss_diff"] = bark["diff"]
    res["bark_moss_rough"] = bark["rough"]
    res["bark_moss_nor"] = bark["nor"]
    res["hearth_flame"] = flame
    res["water_ripples_nor"] = water_nor
    res["water_foam_rgba"] = water_foam
    res["hearth_rug_diff"] = rug_diff
    res["butterfly_wing"] = wing_rgba
    return res


if __name__ == "__main__":
    paths = bake_all(force=True)
    for k, p in paths.items():
        print(f"[procedural_textures] {k}: {p} ({p.stat().st_size} B)")
