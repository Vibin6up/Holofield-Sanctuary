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

    # Dark muddy bank right at water edge
    mud_mask = 1.0 - _smoothstep(0.55, 1.05, ds_stream)
    diff *= (1.0 - 0.34 * mud_mask[..., None])
    rough = rough * (1.0 - 0.45 * mud_mask)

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


def bake_all(dl_dir: Path = DL_DIR, out_dir: Path = TEX_OUT_DIR, *, force: bool = False) -> dict[str, Path]:
    res: dict[str, Path] = {}
    terr = bake_terrain_composite(dl_dir, out_dir, force=force)
    bark = bake_bark_moss_blend(dl_dir, out_dir, force=force)
    flame = bake_hearth_flame_card(out_dir, force=force)
    res["terrain_diff"] = terr["diff"]
    res["terrain_rough"] = terr["rough"]
    res["terrain_nor"] = terr["nor"]
    res["bark_moss_diff"] = bark["diff"]
    res["bark_moss_rough"] = bark["rough"]
    res["bark_moss_nor"] = bark["nor"]
    res["hearth_flame"] = flame
    return res


if __name__ == "__main__":
    paths = bake_all(force=True)
    for k, p in paths.items():
        print(f"[procedural_textures] {k}: {p} ({p.stat().st_size} B)")
