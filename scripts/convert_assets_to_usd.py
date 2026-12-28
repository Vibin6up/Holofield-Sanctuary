#!/usr/bin/env python3
"""Headless Blender 4.2 LTS converter: CC0 Poly Haven glTF models -> native OpenUSD (.usdc).

Converts downloaded fruit/nature models under `assets/downloaded/models/<id>/`
into `assets/generated/props/<id>.usdc` with PreviewSurface PBR materials and
textures packed/referenced cleanly for Isaac Sim 5.1 / OpenUSD instancing.

Usage:
    blender --background --python scripts/convert_assets_to_usd.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import bpy

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = REPO_ROOT / "assets" / "downloaded" / "models"
OUT_DIR = REPO_ROOT / "assets" / "generated" / "props"

PROP_IDS = (
    "food_apple_01",
    "bananas",
    "food_pears_asian_01",
    "tree_stump_01",
    "shrub_01",
    "rock_moss_set_01",
    "fern_02",
    "grass_medium_01",
    "dry_branches_medium_01",
    "wicker_basket_01",
    "wooden_lantern_01",
    "wooden_bucket_01",
)


def find_gltf(model_dir: Path) -> Path:
    candidates = sorted(list(model_dir.glob("*.gltf")) + list(model_dir.glob("*.glb")))
    if not candidates:
        raise FileNotFoundError(f"No .gltf/.glb found in {model_dir}")
    return candidates[0]


def convert_one(asset_id: str) -> Path:
    src = find_gltf(MODELS_DIR / asset_id)
    dst = OUT_DIR / f"{asset_id}.usdc"
    dst.parent.mkdir(parents=True, exist_ok=True)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(src))

    # Apply transforms cleanly so bounding boxes & sockets are consistent in Z-up meters
    bpy.ops.object.select_all(action="DESELECT")
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    for obj in meshes:
        obj.select_set(True)
    if meshes:
        bpy.context.view_layer.objects.active = meshes[0]
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    props = set(bpy.ops.wm.usd_export.get_rna_type().properties.keys())
    kwargs = {
        "filepath": str(dst),
        "export_materials": True,
        "export_textures": True,
        "export_uvmaps": True,
        "export_normals": True,
        "generate_preview_surface": True,
        "overwrite_textures": True,
    }
    filtered = {k: v for k, v in kwargs.items() if k in props}
    bpy.ops.wm.usd_export(**filtered)
    print(f"[convert_usd] {asset_id}: {src.name} -> {dst.name} ({dst.stat().st_size} B, {len(meshes)} mesh(es))")
    return dst


def main() -> int:
    for aid in PROP_IDS:
        convert_one(aid)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
