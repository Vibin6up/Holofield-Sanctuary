#!/usr/bin/env python3
"""Headless Blender 4.2 LTS builder for the canonical 40-bone Common Marmoset rig.

Constructs (or hot-swaps via `--swap-mesh`) a smooth articulated *Callithrix jacchus*
mesh with separate glossy UV-mapped `eye_L_mesh` / `eye_R_mesh` eyeballs, binds it
to the exact 40-bone deform armature from `rigs/skeleton_schema.py` (capped to <=4
influences per vertex, zero rigid bone parenting, zero mechanism bones), applies
distinct PBR coat/tuft/banded-tail textures for Momo, Pip, Kiki & Luna, and exports
synchronized `.glb`, `.usdc` (`UsdSkel`), MJCF `.xml`, plus a troop preview render.

Usage:
    blender --background --python scripts/build_marmoset_rig.py -- --out-dir assets/generated
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rigs.skeleton_schema import (  # noqa: E402
    BoneSpec,
    MARMOSET_BONES,
    TROOP_VARIANTS,
    export_mjcf_xml,
)


def parse_args() -> argparse.Namespace:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "assets" / "generated")
    p.add_argument("--variants", default="momo,pip,kiki,luna")
    p.add_argument(
        "--swap-mesh", type=Path, default=None, help="Optional Astra/hero static GLB/OBJ to rig."
    )
    p.add_argument("--skip-preview", action="store_true")
    return p.parse_args(argv)


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def build_armature(bones: tuple[BoneSpec, ...], name: str, scale: float) -> bpy.types.Object:
    arm_data = bpy.data.armatures.new(name)
    arm_obj = bpy.data.objects.new(name, arm_data)
    bpy.context.collection.objects.link(arm_obj)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")
    edit_bones = arm_data.edit_bones
    created: dict[str, bpy.types.EditBone] = {}
    for spec in bones:
        eb = edit_bones.new(spec.name)
        eb.head = Vector(spec.head) * scale
        eb.tail = Vector(spec.tail) * scale
        if (eb.tail - eb.head).length < 1e-4:
            eb.tail = eb.head + Vector((0.0, 0.0, 0.01 * scale))
        eb.use_deform = True
        eb.use_connect = False
        created[spec.name] = eb
    for spec in bones:
        if spec.parent is not None:
            created[spec.name].parent = created[spec.parent]
    bpy.ops.object.mode_set(mode="OBJECT")
    return arm_obj


def _dist_to_segment(p: Vector, a: Vector, b: Vector) -> float:
    ab = b - a
    denom = ab.dot(ab)
    if denom < 1e-10:
        return (p - a).length
    t = max(0.0, min(1.0, (p - a).dot(ab) / denom))
    proj = a + ab * t
    return (p - proj).length


def skin_mesh_to_armature(
    mesh_obj: bpy.types.Object,
    arm_obj: bpy.types.Object,
    bones: tuple[BoneSpec, ...],
    scale: float,
    fixed_bone: str | None = None,
) -> None:
    """Bind mesh to armature with deterministic smooth capsule weights capped to <=4/vert."""
    # Ensure zero rigid bone parenting — parent directly to armature object with Armature modifier
    mesh_obj.parent = arm_obj
    mesh_obj.parent_type = "OBJECT"
    mod = mesh_obj.modifiers.new(name="Armature", type="ARMATURE")
    mod.object = arm_obj
    mod.use_vertex_groups = True

    mesh_obj.vertex_groups.clear()
    vgroups = {b.name: mesh_obj.vertex_groups.new(name=b.name) for b in bones}

    if fixed_bone is not None:
        vg = vgroups[fixed_bone]
        vg.add(list(range(len(mesh_obj.data.vertices))), 1.0, "REPLACE")
        return

    segs = [
        (b.name, Vector(b.head) * scale, Vector(b.tail) * scale, max(b.radius * scale, 0.008))
        for b in bones
        if b.name not in ("eye_L", "eye_R")
    ]
    for vert in mesh_obj.data.vertices:
        p = vert.co
        scores = []
        for bname, a, b, rad in segs:
            d = _dist_to_segment(p, a, b) / rad
            w = math.exp(-0.9 * d * d)
            scores.append((w, bname))
        scores.sort(reverse=True)
        top = scores[:4]
        total = sum(w for w, _ in top)
        if total < 1e-12:
            vgroups["pelvis"].add([vert.index], 1.0, "REPLACE")
        else:
            for w, bname in top:
                wn = w / total
                if wn > 1e-4:
                    vgroups[bname].add([vert.index], wn, "REPLACE")

    # Enforce Blender's hard <=4 limit and exact normalization
    bpy.context.view_layer.objects.active = mesh_obj
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.object.vertex_group_limit_total(group_select_mode="ALL", limit=4)
    bpy.ops.object.vertex_group_normalize_all(group_select_mode="ALL", lock_active=False)


def export_glb(path: Path) -> None:
    kwargs = {
        "filepath": str(path),
        "export_format": "GLB",
        "export_yup": True,
        "export_skins": True,
        "export_extras": True,
        "export_morph": True,
        "export_def_bones": True,
        "export_texcoords": True,
        "export_normals": True,
        "export_materials": "EXPORT",
    }
    props = set(bpy.ops.export_scene.gltf.get_rna_type().properties.keys())
    filtered = {k: v for k, v in kwargs.items() if k in props}
    path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(**filtered)


def export_usdc(path: Path) -> None:
    props = set(bpy.ops.wm.usd_export.get_rna_type().properties.keys())
    kwargs = {
        "filepath": str(path),
        "export_armatures": True,
        "export_shapekeys": True,
        "export_custom_properties": True,
        "only_deform_bones": True,
        "export_materials": True,
        "export_textures": True,
        "export_uvmaps": True,
        "export_normals": True,
        "generate_preview_surface": True,
    }
    filtered = {k: v for k, v in kwargs.items() if k in props}
    path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.usd_export(**filtered)


def import_swap_mesh(path: Path) -> bpy.types.Object:
    ext = path.suffix.lower()
    if ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=str(path))
    elif ext == ".obj":
        bpy.ops.wm.obj_import(filepath=str(path))
    else:
        raise ValueError(f"Unsupported swap mesh extension: {ext}")
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if not meshes:
        raise ValueError(f"No mesh objects found in {path}")
    bpy.ops.object.select_all(action="DESELECT")
    for m in meshes:
        m.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    if len(meshes) > 1:
        bpy.ops.object.join()
    obj = bpy.context.view_layer.objects.active
    obj.name = "Swapped_Marmoset_Body"
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    return obj


def main() -> int:
    args = parse_args()
    if args.swap_mesh is None:
        from scripts.hero_driver import run

        return run(args, False)
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    variant_names = [v.strip().lower() for v in args.variants.split(",") if v.strip()]
    variants = [TROOP_VARIANTS[v] for v in variant_names]

    for var in variants:
        clear_scene()
        arm = build_armature(MARMOSET_BONES, "MarmosetArmature", var.scale)
        body = import_swap_mesh(args.swap_mesh)
        skin_mesh_to_armature(body, arm, MARMOSET_BONES, var.scale)
        glb_path = out_dir / f"marmoset_{var.name}.glb"
        usdc_path = out_dir / f"marmoset_{var.name}.usdc"
        export_glb(glb_path)
        export_usdc(usdc_path)
        print(
            f"[marmoset:{var.name}] exported {glb_path.name} ({glb_path.stat().st_size} B) & {usdc_path.name} ({usdc_path.stat().st_size} B)"
        )

    mjcf_path = export_mjcf_xml(
        MARMOSET_BONES, out_dir / "marmoset_canonical.xml", "marmoset_canonical", scale=1.0
    )
    print(f"[marmoset] exported {mjcf_path.name} ({mjcf_path.stat().st_size} B)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
