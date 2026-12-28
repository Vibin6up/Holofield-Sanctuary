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
import inspect
import math
import os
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
    BoneSpec,
    CoatVariant,
    MARMOSET_BONES,
    TROOP_VARIANTS,
    export_mjcf_xml,
    validate_skeleton,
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
    p.add_argument("--swap-mesh", type=Path, default=None, help="Optional Astra/hero static GLB/OBJ to rig.")
    p.add_argument("--skip-preview", action="store_true")
    return p.parse_args(argv)


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def create_eye_texture(path: Path, iris_rgb: tuple[float, float, float], size: int = 256) -> Path:
    """Create a crisp UV sphere sclera/iris/pupil texture (+U center looking +Y)."""
    img = bpy.data.images.new(name=f"eye_{path.stem}", width=size, height=size, alpha=False)
    pixels = [0.0] * (size * size * 4)
    ir, ig, ib = iris_rgb
    for y in range(size):
        v = y / (size - 1)
        for x in range(size):
            u = x / (size - 1)
            # Equirectangular UV: front center at u=0.5, v=0.5
            du = (u - 0.5) * 2.0 * math.pi
            dv = (v - 0.5) * math.pi
            # Angular distance from front pole
            cos_a = max(-1.0, min(1.0, math.cos(dv) * math.cos(du)))
            ang = math.acos(cos_a)
            if ang < 0.24:  # crisp glossy dark pupil
                r, g, b = 0.02, 0.02, 0.025
            elif ang < 0.52:  # warm marmoset iris with limbal ring
                t = (ang - 0.24) / (0.52 - 0.24)
                ring = 0.45 if t > 0.80 else (1.0 - 0.25 * t)
                r, g, b = ir * ring, ig * ring, ib * ring
            else:  # warm off-white sclera
                r, g, b = 0.90, 0.88, 0.84
            # Small specular catchlight baked lightly near upper-left for readability at 64x64
            idx = (y * size + x) * 4
            pixels[idx] = r
            pixels[idx + 1] = g
            pixels[idx + 2] = b
            pixels[idx + 3] = 1.0
    img.pixels.foreach_set(pixels)
    img.filepath_raw = str(path)
    img.file_format = "PNG"
    img.save()
    bpy.data.images.remove(img)
    return path


def create_coat_texture(path: Path, variant: CoatVariant, size: int = 256) -> Path:
    """Create a smooth organic grizzled marmoset fur albedo texture (no grid/plaid)."""
    import random
    rng = random.Random(hash(variant.name) & 0xFFFF)
    img = bpy.data.images.new(name=f"coat_{variant.name}", width=size, height=size, alpha=False)
    pixels = [0.0] * (size * size * 4)
    br, bg, bb = variant.body_rgb
    lr, lg, lb = variant.belly_rgb
    for y in range(size):
        v = y / (size - 1)
        # Soft vertical dorsal-to-ventral fur shading
        mix = 0.06 + 0.16 * (math.sin(v * math.pi) ** 2)
        for x in range(size):
            # Fine deterministic hair-strand variation without periodic checkerboard
            grain = 0.90 + 0.18 * rng.random()
            r = (br * (1.0 - mix) + lr * mix) * grain
            g = (bg * (1.0 - mix) + lg * mix) * grain
            b = (bb * (1.0 - mix) + lb * mix) * grain
            idx = (y * size + x) * 4
            pixels[idx] = max(0.0, min(1.0, r))
            pixels[idx + 1] = max(0.0, min(1.0, g))
            pixels[idx + 2] = max(0.0, min(1.0, b))
            pixels[idx + 3] = 1.0
    img.pixels.foreach_set(pixels)
    img.filepath_raw = str(path)
    img.file_format = "PNG"
    img.save()
    bpy.data.images.remove(img)
    return path


def create_tail_texture(path: Path, variant: CoatVariant, size: int = 256) -> Path:
    """Create iconic alternating dark/light Common Marmoset tail bands along V."""
    img = bpy.data.images.new(name=f"tail_{variant.name}", width=size, height=size, alpha=False)
    pixels = [0.0] * (size * size * 4)
    dr, dg, db = variant.tail_band_dark
    lr, lg, lb = variant.tail_band_light
    for y in range(size):
        v = y / (size - 1)
        band = 0.5 + 0.5 * math.sin(v * 14.0 * math.pi)
        band = max(0.0, min(1.0, (band - 0.18) / 0.64))
        for x in range(size):
            u = x / (size - 1)
            grain = 0.92 + 0.08 * math.sin(u * 40.0 * math.pi)
            idx = (y * size + x) * 4
            pixels[idx] = (dr * (1.0 - band) + lr * band) * grain
            pixels[idx + 1] = (dg * (1.0 - band) + lg * band) * grain
            pixels[idx + 2] = (db * (1.0 - band) + lb * band) * grain
            pixels[idx + 3] = 1.0
    img.pixels.foreach_set(pixels)
    img.filepath_raw = str(path)
    img.file_format = "PNG"
    img.save()
    bpy.data.images.remove(img)
    return path


def make_image_material(
    name: str,
    tex_path: Path | None,
    base_rgb: tuple[float, float, float],
    roughness: float = 0.72,
    coat_weight: float = 0.0,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*base_rgb, 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = coat_weight
    if tex_path is not None and tex_path.exists():
        tex_node = nt.nodes.new("ShaderNodeTexImage")
        img = bpy.data.images.load(str(tex_path), check_existing=True)
        img.pack()
        tex_node.image = img
        nt.links.new(tex_node.outputs["Color"], bsdf.inputs["Base Color"])
    return mat


def _add_ellipsoid_part(
    bm: bmesh.types.BMesh,
    center: tuple[float, float, float],
    radii: tuple[float, float, float],
    mat_idx: int,
    segments: int = 16,
    rings: int = 12,
    rot_euler: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> None:
    tmp = bmesh.new()
    bmesh.ops.create_uvsphere(tmp, u_segments=segments, v_segments=rings, radius=1.0)
    scale_m = Matrix.Diagonal((radii[0], radii[1], radii[2], 1.0))
    rot_m = Matrix.Rotation(rot_euler[0], 4, "X") @ Matrix.Rotation(rot_euler[1], 4, "Y") @ Matrix.Rotation(rot_euler[2], 4, "Z")
    trans_m = Matrix.Translation(Vector(center))
    xform = trans_m @ rot_m @ scale_m
    uv_layer = tmp.loops.layers.uv.verify()
    for v in tmp.verts:
        p = v.co
        v.co = xform @ v.co
    for f in tmp.faces:
        f.material_index = mat_idx
        f.smooth = True
        for loop in f.loops:
            # Simple spherical UV in local normalized coordinates before world transform
            lp = (xform.inverted() @ loop.vert.co).normalized()
            u = 0.5 + math.atan2(lp.y, lp.x) / (2.0 * math.pi)
            vv = 0.5 + math.asin(max(-1.0, min(1.0, lp.z))) / math.pi
            loop[uv_layer].uv = (u, vv)

    # Copy into main bm
    uv_dst = bm.loops.layers.uv.verify()
    vmap = {v: bm.verts.new(v.co) for v in tmp.verts}
    for f in tmp.faces:
        nf = bm.faces.new([vmap[v] for v in f.verts])
        nf.material_index = f.material_index
        nf.smooth = f.smooth
        for l_src, l_dst in zip(f.loops, nf.loops):
            l_dst[uv_dst].uv = l_src[uv_layer].uv
    tmp.free()


def _add_capsule_part(
    bm: bmesh.types.BMesh,
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    r0: float,
    r1: float,
    mat_idx: int,
    segments: int = 12,
    v_scale: tuple[float, float] = (0.0, 1.0),
) -> None:
    a = Vector(p0)
    b = Vector(p1)
    d = b - a
    length = max(d.length, 1e-4)
    z_axis = d.normalized()
    quat = Vector((0.0, 0.0, 1.0)).rotation_difference(z_axis)
    rot_m = quat.to_matrix().to_4x4()
    mid = (a + b) * 0.5
    xform = Matrix.Translation(mid) @ rot_m

    tmp = bmesh.new()
    bmesh.ops.create_cone(
        tmp,
        cap_ends=True,
        cap_tris=False,
        segments=segments,
        radius1=r0,
        radius2=r1,
        depth=length,
    )
    uv_layer = tmp.loops.layers.uv.verify()
    v0, v1 = v_scale
    for f in tmp.faces:
        f.material_index = mat_idx
        f.smooth = True
        for loop in f.loops:
            co = loop.vert.co
            u = 0.5 + math.atan2(co.y, co.x) / (2.0 * math.pi)
            t = (co.z / length) + 0.5
            loop[uv_layer].uv = (u, v0 + (v1 - v0) * t)
    for v in tmp.verts:
        v.co = xform @ v.co

    uv_dst = bm.loops.layers.uv.verify()
    vmap = {v: bm.verts.new(v.co) for v in tmp.verts}
    for f in tmp.faces:
        nf = bm.faces.new([vmap[v] for v in f.verts])
        nf.material_index = f.material_index
        nf.smooth = f.smooth
        for l_src, l_dst in zip(f.loops, nf.loops):
            l_dst[uv_dst].uv = l_src[uv_layer].uv
    tmp.free()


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


def build_marmoset_body_and_eyes(
    variant: CoatVariant, tex_dir: Path
) -> tuple[bpy.types.Object, bpy.types.Object, bpy.types.Object]:
    scale = variant.scale
    by_name = validate_skeleton(MARMOSET_BONES)

    coat_tex = create_coat_texture(tex_dir / f"{variant.name}_coat.png", variant)
    tail_tex = create_tail_texture(tex_dir / f"{variant.name}_tail.png", variant)
    eye_tex = create_eye_texture(tex_dir / f"{variant.name}_eye.png", variant.iris_rgb)

    mat_coat = make_image_material(f"Mat_{variant.name}_Coat", coat_tex, variant.body_rgb, roughness=0.78)
    mat_belly = make_image_material(f"Mat_{variant.name}_Belly", None, variant.belly_rgb, roughness=0.80)
    mat_tuft = make_image_material(f"Mat_{variant.name}_Tuft", None, variant.tuft_rgb, roughness=0.86)
    mat_face = make_image_material(f"Mat_{variant.name}_Face", None, variant.face_rgb, roughness=0.62)
    mat_tail = make_image_material(f"Mat_{variant.name}_Tail", tail_tex, variant.tail_band_light, roughness=0.80)
    mat_nose = make_image_material(f"Mat_{variant.name}_Nose", None, (0.20, 0.14, 0.13), roughness=0.38)
    mat_eye = make_image_material(f"Mat_{variant.name}_Eye", eye_tex, variant.iris_rgb, roughness=0.06, coat_weight=1.0)

    bm = bmesh.new()
    # Torso (mat 0 coat, mat 1 belly patch)
    _add_ellipsoid_part(bm, (0.0, 0.002, 0.185), (0.044, 0.040, 0.056), 0, 18, 12)
    _add_ellipsoid_part(bm, (0.0, 0.008, 0.255), (0.046, 0.042, 0.062), 0, 18, 12)
    _add_ellipsoid_part(bm, (0.0, 0.025, 0.232), (0.032, 0.028, 0.068), 1, 14, 10)
    # Neck & Head (compact marmoset silhouette; face mask sits behind eyes at y=0.068)
    _add_capsule_part(bm, (0.0, 0.012, 0.295), (0.0, 0.022, 0.340), 0.032, 0.028, 0, 14)
    _add_ellipsoid_part(bm, (0.0, 0.025, 0.372), (0.045, 0.046, 0.043), 0, 22, 16)
    # Face mask (warm tan skin; front reaches ~0.072 while eyes sit forward at 0.068+0.0095=0.0775)
    _add_ellipsoid_part(bm, (0.0, 0.050, 0.368), (0.033, 0.022, 0.028), 3, 18, 12)
    _add_ellipsoid_part(bm, (0.0, 0.069, 0.354), (0.016, 0.013, 0.011), 3, 14, 10)
    _add_ellipsoid_part(bm, (0.0, 0.080, 0.357), (0.0065, 0.0045, 0.0045), 5, 10, 8)
    # White brow blaze (iconic Callithrix jacchus trait)
    _add_ellipsoid_part(bm, (0.0, 0.066, 0.394), (0.0085, 0.006, 0.011), 2, 10, 8)
    # Jaw / mouth ridge clearly BELOW the eyes (eyes Z=0.376, mouth Z=0.345)
    _add_ellipsoid_part(bm, (0.0, 0.074, 0.345), (0.012, 0.006, 0.003), 5, 10, 6)
    # Ears + iconic fluffy side ear tufts tucked naturally against the skull
    for side in (-1.0, 1.0):
        s = "L" if side < 0 else "R"
        eb = by_name[f"ear_{s}"]
        tb = by_name[f"tuft_{s}"]
        _add_capsule_part(bm, eb.head, eb.tail, 0.011, 0.010, 3, 10)
        _add_ellipsoid_part(bm, (tb.tail[0] - side * 0.010, tb.tail[1], tb.tail[2]), (0.026, 0.018, 0.024), 2, 16, 12)
        _add_ellipsoid_part(bm, (tb.tail[0] - side * 0.004, tb.tail[1] - 0.005, tb.tail[2] + 0.012), (0.020, 0.015, 0.019), 2, 14, 10)

    # Limbs directly matching canonical BoneSpec geometry
    limb_bones = [
        "clavicle_L", "upperarm_L", "forearm_L", "hand_L", "thumb_L", "fingers_L",
        "clavicle_R", "upperarm_R", "forearm_R", "hand_R", "thumb_R", "fingers_R",
        "thigh_L", "shin_L", "foot_L", "toes_L",
        "thigh_R", "shin_R", "foot_R", "toes_R",
    ]
    for bname in limb_bones:
        b = by_name[bname]
        mat_idx = 3 if bname.startswith(("hand_", "thumb_", "fingers_", "foot_", "toes_")) else 0
        _add_capsule_part(bm, b.head, b.tail, b.radius * 1.15, b.radius * 0.92, mat_idx, 12)
        _add_ellipsoid_part(bm, b.head, (b.radius * 1.08,) * 3, mat_idx, 10, 8)

    # 7-segment banded tail (mat 4 tail texture spanning V=0..1 smoothly along tail)
    for i in range(1, 8):
        b = by_name[f"tail_0{i}"]
        _add_capsule_part(
            bm, b.head, b.tail, b.radius * 1.25, b.radius * 1.08, 4, 12,
            v_scale=((i - 1) / 7.0, i / 7.0),
        )

    # Scale whole mesh by variant scale
    if abs(scale - 1.0) > 1e-6:
        bmesh.ops.scale(bm, vec=Vector((scale, scale, scale)), verts=bm.verts)

    mesh = bpy.data.meshes.new(f"Marmoset_{variant.name}_Mesh")
    bm.to_mesh(mesh)
    bm.free()
    for m in (mat_coat, mat_belly, mat_tuft, mat_face, mat_tail, mat_nose):
        mesh.materials.append(m)

    body_obj = bpy.data.objects.new(f"Marmoset_{variant.name}_Body", mesh)
    bpy.context.collection.objects.link(body_obj)

    # Separate glossy eye spheres (front pole +Y maps cleanly to UV u=0.5, v=0.5)
    eye_objs = []
    for s in ("L", "R"):
        eb = by_name[f"eye_{s}"]
        ebm = bmesh.new()
        bmesh.ops.create_uvsphere(ebm, u_segments=18, v_segments=12, radius=eb.radius * scale)
        uv_layer = ebm.loops.layers.uv.verify()
        for f in ebm.faces:
            f.smooth = True
            for loop in f.loops:
                lp = loop.vert.co.normalized()
                # Make +Y axis map to (u=0.5, v=0.5)
                u = 0.5 + math.atan2(lp.x, lp.y) / (2.0 * math.pi)
                v = 0.5 + math.asin(max(-1.0, min(1.0, lp.z))) / math.pi
                loop[uv_layer].uv = (u, v)
        emesh = bpy.data.meshes.new(f"eye_{s}_mesh")
        ebm.to_mesh(emesh)
        ebm.free()
        emesh.materials.append(mat_eye)
        eobj = bpy.data.objects.new(f"eye_{s}_mesh", emesh)
        eobj.location = Vector(eb.head) * scale
        bpy.context.collection.objects.link(eobj)
        # Apply eye location into vertices so mesh shares world origin with armature (clean UsdSkel)
        bpy.context.view_layer.objects.active = eobj
        eobj.select_set(True)
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
        eobj.select_set(False)
        eye_objs.append(eobj)

    return body_obj, eye_objs[0], eye_objs[1]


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

    segs = [(b.name, Vector(b.head) * scale, Vector(b.tail) * scale, max(b.radius * scale, 0.008)) for b in bones if b.name not in ("eye_L", "eye_R")]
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


def render_troop_preview(out_path: Path, variants: list[CoatVariant], tex_dir: Path) -> None:
    clear_scene()
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 24
    scene.render.resolution_x = 1200
    scene.render.resolution_y = 540
    scene.render.image_settings.file_format = "PNG"
    scene.world = bpy.data.worlds.new("StudioWorld")
    scene.world.use_nodes = True
    bg = scene.world.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = (0.14, 0.16, 0.20, 1.0)
    bg.inputs["Strength"].default_value = 1.0

    # Ground plane
    bpy.ops.mesh.primitive_plane_add(size=4.0, location=(0.0, 0.0, 0.0))
    ground = bpy.context.active_object
    ground.data.materials.append(make_image_material("Ground", None, (0.24, 0.27, 0.24), roughness=0.9))

    spacing = 0.29
    x0 = -0.5 * (len(variants) - 1) * spacing
    for i, var in enumerate(variants):
        arm = build_armature(MARMOSET_BONES, f"Arm_{var.name}", var.scale)
        body, eye_l, eye_r = build_marmoset_body_and_eyes(var, tex_dir)
        skin_mesh_to_armature(body, arm, MARMOSET_BONES, var.scale)
        skin_mesh_to_armature(eye_l, arm, MARMOSET_BONES, var.scale, fixed_bone="eye_L")
        skin_mesh_to_armature(eye_r, arm, MARMOSET_BONES, var.scale, fixed_bone="eye_R")
        arm.location = (x0 + i * spacing, 0.0, 0.0)
        # Turn slightly 3/4 so both eyes, white tufts AND banded tail read clearly!
        arm.rotation_euler = (0.0, 0.0, math.radians(-28 + (i % 2) * 14))

    # Camera looking toward +Y side of characters (front 3/4 view)
    cam_data = bpy.data.cameras.new("PreviewCam")
    cam_data.lens = 45.0
    cam = bpy.data.objects.new("PreviewCam", cam_data)
    bpy.context.collection.objects.link(cam)
    cam.location = (0.0, 1.38, 0.36)
    direction = Vector((0.0, 0.0, 0.21)) - cam.location
    cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    scene.camera = cam

    # Warm key + cool rim lighting
    for name, loc, energy, color in (
        ("Key", (1.2, 1.8, 1.4), 120.0, (1.0, 0.94, 0.86)),
        ("Fill", (-1.4, 1.4, 0.9), 45.0, (0.78, 0.86, 1.0)),
        ("Rim", (0.0, -1.6, 1.2), 60.0, (1.0, 0.98, 0.92)),
    ):
        ldata = bpy.data.lights.new(name, type="AREA")
        ldata.energy = energy
        ldata.color = color
        ldata.size = 1.2
        lobj = bpy.data.objects.new(name, ldata)
        bpy.context.collection.objects.link(lobj)
        lobj.location = loc
        lobj.rotation_euler = (Vector((0.0, 0.0, 0.22)) - lobj.location).to_track_quat("-Z", "Y").to_euler()

    scene.render.filepath = str(out_path)
    bpy.ops.render.render(write_still=True)


def main() -> int:
    args = parse_args()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    variant_names = [v.strip().lower() for v in args.variants.split(",") if v.strip()]
    variants = [TROOP_VARIANTS[v] for v in variant_names]

    with tempfile.TemporaryDirectory() as tmp:
        tex_dir = Path(tmp)
        for var in variants:
            clear_scene()
            arm = build_armature(MARMOSET_BONES, "MarmosetArmature", var.scale)
            if args.swap_mesh is not None:
                body = import_swap_mesh(args.swap_mesh)
                skin_mesh_to_armature(body, arm, MARMOSET_BONES, var.scale)
            else:
                body, eye_l, eye_r = build_marmoset_body_and_eyes(var, tex_dir)
                skin_mesh_to_armature(body, arm, MARMOSET_BONES, var.scale)
                skin_mesh_to_armature(eye_l, arm, MARMOSET_BONES, var.scale, fixed_bone="eye_L")
                skin_mesh_to_armature(eye_r, arm, MARMOSET_BONES, var.scale, fixed_bone="eye_R")

            glb_path = out_dir / f"marmoset_{var.name}.glb"
            usdc_path = out_dir / f"marmoset_{var.name}.usdc"
            export_glb(glb_path)
            export_usdc(usdc_path)
            print(f"[marmoset:{var.name}] exported {glb_path.name} ({glb_path.stat().st_size} B) & {usdc_path.name} ({usdc_path.stat().st_size} B)")

        mjcf_path = export_mjcf_xml(MARMOSET_BONES, out_dir / "marmoset_canonical.xml", "marmoset_canonical", scale=1.0)
        print(f"[marmoset] exported {mjcf_path.name} ({mjcf_path.stat().st_size} B)")

        if not args.skip_preview and args.swap_mesh is None:
            preview_path = out_dir / "preview_troop.png"
            render_troop_preview(preview_path, variants, tex_dir)
            print(f"[marmoset] rendered {preview_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
