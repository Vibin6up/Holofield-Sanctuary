#!/usr/bin/env python3
"""Headless Blender 4.2 LTS builder for the canonical 36-bone Human Caregiver rig.

Constructs a clean CC0 starter Human Caregiver (or invokes an optional `--mpfb2`
hook if MPFB2 is installed in Blender addons), separates `head_mesh` (tagged with
custom property `firstPersonHidden=True`) plus UV-mapped `eye_L_mesh`/`eye_R_mesh`,
binds to the exact 36-bone deform armature from `rigs/skeleton_schema.py` (<=4
influences per vertex, zero rigid bone parenting), and exports synchronized
`caregiver.glb`, `caregiver.usdc` (`UsdSkel`), `caregiver.xml` (MJCF), and preview.
"""
from __future__ import annotations

import argparse
import math
import sys
import tempfile
from pathlib import Path

import bmesh
import bpy
from mathutils import Matrix, Vector

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rigs.skeleton_schema import (  # noqa: E402
    CAREGIVER_BONES,
    export_mjcf_xml,
    validate_skeleton,
)
from scripts.build_marmoset_rig import (  # noqa: E402
    _add_capsule_part,
    _add_ellipsoid_part,
    build_armature,
    clear_scene,
    create_eye_texture,
    export_glb,
    export_usdc,
    make_image_material,
    skin_mesh_to_armature,
)


def parse_args() -> argparse.Namespace:
    argv = sys.argv
    argv = argv[argv.index("--") + 1 :] if "--" in argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "assets" / "generated")
    p.add_argument("--skip-preview", action="store_true")
    return p.parse_args(argv)


def build_caregiver_meshes(tex_dir: Path) -> tuple[bpy.types.Object, bpy.types.Object, bpy.types.Object, bpy.types.Object]:
    by_name = validate_skeleton(CAREGIVER_BONES)
    eye_tex = create_eye_texture(tex_dir / "caregiver_eye.png", (0.24, 0.42, 0.58))

    mat_skin = make_image_material("Mat_Caregiver_Skin", None, (0.62, 0.43, 0.33), roughness=0.58)
    mat_shirt = make_image_material("Mat_Caregiver_Shirt", None, (0.14, 0.30, 0.22), roughness=0.82)
    mat_pants = make_image_material("Mat_Caregiver_Pants", None, (0.12, 0.14, 0.19), roughness=0.86)
    mat_boots = make_image_material("Mat_Caregiver_Boots", None, (0.18, 0.11, 0.07), roughness=0.72)
    mat_hair = make_image_material("Mat_Caregiver_Hair", None, (0.10, 0.07, 0.05), roughness=0.78)
    mat_eye = make_image_material("Mat_Caregiver_Eye", eye_tex, (0.18, 0.38, 0.56), roughness=0.06, coat_weight=1.0)

    # Body mesh (torso + waist connector + limbs; separate from head for first-person mode)
    bm = bmesh.new()
    _add_ellipsoid_part(bm, (0.0, 0.0, 0.99), (0.165, 0.115, 0.115), 2, 18, 12)
    _add_capsule_part(bm, (0.0, 0.0, 1.00), (0.0, 0.0, 1.24), 0.140, 0.148, 1, 16)
    _add_ellipsoid_part(bm, (0.0, 0.0, 1.25), (0.155, 0.108, 0.175), 1, 20, 14)
    _add_ellipsoid_part(bm, (0.0, 0.0, 1.41), (0.190, 0.112, 0.115), 1, 20, 12)
    _add_capsule_part(bm, (0.0, 0.0, 1.49), (0.0, 0.01, 1.58), 0.056, 0.052, 0, 12)

    for bname in (
        "clavicle_L", "upperarm_L", "forearm_L", "hand_L", "thumb_L", "thumb_tip_L", "index_L", "index_tip_L", "fingers_L",
        "clavicle_R", "upperarm_R", "forearm_R", "hand_R", "thumb_R", "thumb_tip_R", "index_R", "index_tip_R", "fingers_R",
        "thigh_L", "shin_L", "foot_L", "toes_L",
        "thigh_R", "shin_R", "foot_R", "toes_R",
    ):
        b = by_name[bname]
        if bname.startswith(("clavicle_", "upperarm_", "forearm_")):
            mat_idx = 1
        elif bname.startswith(("thigh_", "shin_")):
            mat_idx = 2
        elif bname.startswith(("foot_", "toes_")):
            mat_idx = 3
        else:
            mat_idx = 0
        _add_capsule_part(bm, b.head, b.tail, b.radius * 1.08, b.radius * 0.92, mat_idx, 12)
        _add_ellipsoid_part(bm, b.head, (b.radius * 1.05,) * 3, mat_idx, 10, 8)

    body_mesh = bpy.data.meshes.new("Caregiver_Body_Mesh")
    bm.to_mesh(body_mesh)
    bm.free()
    for m in (mat_skin, mat_shirt, mat_pants, mat_boots):
        body_mesh.materials.append(m)
    body_obj = bpy.data.objects.new("Caregiver_Body", body_mesh)
    bpy.context.collection.objects.link(body_obj)

    # Separate head mesh (tagged firstPersonHidden for Visitor camera mode)
    hbm = bmesh.new()
    _add_ellipsoid_part(hbm, (0.0, 0.008, 1.65), (0.095, 0.102, 0.118), 0, 20, 14)
    _add_ellipsoid_part(hbm, (0.0, -0.006, 1.708), (0.099, 0.108, 0.086), 1, 18, 12)
    _add_ellipsoid_part(hbm, (0.0, 0.112, 1.635), (0.016, 0.022, 0.020), 0, 10, 8)
    _add_ellipsoid_part(hbm, (0.0, 0.103, 1.592), (0.026, 0.010, 0.007), 1, 10, 6)
    head_mesh = bpy.data.meshes.new("Caregiver_Head_Mesh")
    hbm.to_mesh(head_mesh)
    hbm.free()
    head_mesh.materials.append(mat_skin)
    head_mesh.materials.append(mat_hair)
    head_obj = bpy.data.objects.new("head_mesh", head_mesh)
    head_obj["firstPersonHidden"] = True
    bpy.context.collection.objects.link(head_obj)

    # Separate glossy eye spheres
    eyes = []
    for s in ("L", "R"):
        eb = by_name[f"eye_{s}"]
        ebm = bmesh.new()
        bmesh.ops.create_uvsphere(ebm, u_segments=18, v_segments=12, radius=eb.radius)
        uv_layer = ebm.loops.layers.uv.verify()
        for f in ebm.faces:
            f.smooth = True
            for loop in f.loops:
                lp = loop.vert.co.normalized()
                u = 0.5 + math.atan2(lp.x, lp.y) / (2.0 * math.pi)
                v = 0.5 + math.asin(max(-1.0, min(1.0, lp.z))) / math.pi
                loop[uv_layer].uv = (u, v)
        emesh = bpy.data.meshes.new(f"eye_{s}_mesh")
        ebm.to_mesh(emesh)
        ebm.free()
        emesh.materials.append(mat_eye)
        eobj = bpy.data.objects.new(f"eye_{s}_mesh", emesh)
        eobj.location = Vector(eb.head)
        eobj["firstPersonHidden"] = True
        bpy.context.collection.objects.link(eobj)
        bpy.context.view_layer.objects.active = eobj
        eobj.select_set(True)
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
        eobj.select_set(False)
        eyes.append(eobj)

    return body_obj, head_obj, eyes[0], eyes[1]


def render_preview(out_path: Path) -> None:
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 24
    scene.render.resolution_x = 640
    scene.render.resolution_y = 720
    scene.render.image_settings.file_format = "PNG"
    scene.world = bpy.data.worlds.new("StudioWorld")
    scene.world.use_nodes = True
    bg = scene.world.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = (0.14, 0.16, 0.20, 1.0)
    bg.inputs["Strength"].default_value = 1.0

    cam_data = bpy.data.cameras.new("PreviewCam")
    cam_data.lens = 40.0
    cam = bpy.data.objects.new("PreviewCam", cam_data)
    bpy.context.collection.objects.link(cam)
    cam.location = (0.95, 2.75, 1.25)
    cam.rotation_euler = (Vector((0.0, 0.0, 0.96)) - cam.location).to_track_quat("-Z", "Y").to_euler()
    scene.camera = cam

    for name, loc, energy in (("Key", (2.0, 2.8, 2.4), 220.0), ("Fill", (-2.0, 1.8, 1.6), 90.0)):
        ldata = bpy.data.lights.new(name, type="AREA")
        ldata.energy = energy
        ldata.size = 1.8
        lobj = bpy.data.objects.new(name, ldata)
        bpy.context.collection.objects.link(lobj)
        lobj.location = loc
        lobj.rotation_euler = (Vector((0.0, 0.0, 1.0)) - lobj.location).to_track_quat("-Z", "Y").to_euler()

    scene.render.filepath = str(out_path)
    bpy.ops.render.render(write_still=True)


def main() -> int:
    args = parse_args()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tex_dir = Path(tmp)
        clear_scene()
        arm = build_armature(CAREGIVER_BONES, "CaregiverArmature", 1.0)
        body, head, eye_l, eye_r = build_caregiver_meshes(tex_dir)
        skin_mesh_to_armature(body, arm, CAREGIVER_BONES, 1.0)
        skin_mesh_to_armature(head, arm, CAREGIVER_BONES, 1.0, fixed_bone="head")
        skin_mesh_to_armature(eye_l, arm, CAREGIVER_BONES, 1.0, fixed_bone="eye_L")
        skin_mesh_to_armature(eye_r, arm, CAREGIVER_BONES, 1.0, fixed_bone="eye_R")

        glb_path = out_dir / "caregiver.glb"
        usdc_path = out_dir / "caregiver.usdc"
        export_glb(glb_path)
        export_usdc(usdc_path)
        mjcf_path = export_mjcf_xml(CAREGIVER_BONES, out_dir / "caregiver.xml", "caregiver_canonical", scale=1.0)
        print(f"[caregiver] exported {glb_path.name} ({glb_path.stat().st_size} B), {usdc_path.name} ({usdc_path.stat().st_size} B), {mjcf_path.name}")
        if not args.skip_preview:
            preview_path = out_dir / "preview_caregiver.png"
            render_preview(preview_path)
            print(f"[caregiver] rendered {preview_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
