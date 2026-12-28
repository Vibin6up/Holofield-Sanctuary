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
    "shrub_02",
    "shrub_04",
    "pachira_aquatica_01",
)

CANOPY_EXPORTS = (
    ("shrub_02", "canopy_bough_a.usdc", 1.85, True),
    ("pachira_aquatica_01", "canopy_bough_b.usdc", 1.75, True),
    ("shrub_04", "shrub_single_04.usdc", 1.15, False),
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


def export_centered_canopy_bough(
    asset_id: str,
    out_name: str,
    target_diameter: float,
    *,
    center_z: bool = True,
) -> Path:
    """Extract the densest single leafy variant cluster, center, scale & export to .usdc."""
    from mathutils import Vector

    src = find_gltf(MODELS_DIR / asset_id)
    dst = OUT_DIR / out_name
    dst.parent.mkdir(parents=True, exist_ok=True)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(src))

    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if not meshes:
        raise RuntimeError(f"No mesh objects in {src}")

    def _bbox_world(objs):
        mins = [float("inf")] * 3
        maxs = [float("-inf")] * 3
        for obj in objs:
            for corner in obj.bound_box:
                wc = obj.matrix_world @ Vector(corner)
                for k in range(3):
                    mins[k] = min(mins[k], wc[k])
                    maxs[k] = max(maxs[k], wc[k])
        return Vector(mins), Vector(maxs)

    bpy.context.view_layer.update()
    stats = []
    for obj in meshes:
        bmin, bmax = _bbox_world([obj])
        ctr = 0.5 * (bmin + bmax)
        stats.append((len(obj.data.vertices), obj, ctr, bmin, bmax))
    stats.sort(key=lambda t: t[0], reverse=True)
    anchor_v, anchor_obj, anchor_ctr, _, _ = stats[0]

    kept = []
    removed = []
    for vcnt, obj, ctr, _, _ in stats:
        if (ctr.xy - anchor_ctr.xy).length <= 0.90:
            kept.append(obj)
        else:
            removed.append(obj)
    for obj in removed:
        bpy.data.objects.remove(obj, do_unlink=True)

    # Ensure alpha-cutout foliage materials stay double-sided on USD export
    for mat in bpy.data.materials:
        mat.use_backface_culling = False

    bpy.ops.object.select_all(action="DESELECT")
    for obj in kept:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = kept[0]
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    bmin, bmax = _bbox_world(kept)
    span_xy = max(bmax.x - bmin.x, bmax.y - bmin.y, 1e-4)
    scale = float(target_diameter) / span_xy
    cx = 0.5 * (bmin.x + bmax.x)
    cy = 0.5 * (bmin.y + bmax.y)
    cz = 0.5 * (bmin.z + bmax.z) if center_z else bmin.z
    shift = Vector((-cx, -cy, -cz))

    for obj in kept:
        obj.location = (obj.location + shift) * scale
        obj.scale = obj.scale * scale
    bpy.context.view_layer.update()
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    fmin, fmax = _bbox_world(kept)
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
    bpy.ops.wm.usd_export(**{k: v for k, v in kwargs.items() if k in props})
    print(
        f"[convert_bough] {asset_id} -> {out_name}: kept={[o.name for o in kept]} "
        f"removed={len(removed)} anchor_verts={anchor_v} "
        f"bbox=({fmin.x:.2f},{fmin.y:.2f},{fmin.z:.2f})..({fmax.x:.2f},{fmax.y:.2f},{fmax.z:.2f}) "
        f"({dst.stat().st_size} B)"
    )
    return dst


def main() -> int:
    for aid in PROP_IDS:
        convert_one(aid)
    for aid, out_name, diam, cz in CANOPY_EXPORTS:
        export_centered_canopy_bough(aid, out_name, diam, center_z=cz)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
