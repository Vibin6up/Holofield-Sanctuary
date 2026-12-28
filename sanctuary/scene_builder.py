#!/usr/bin/env python3
"""OpenUSD `15m × 15m` indoor/outdoor primate Sanctuary builder (Stage S3).

Pure `pxr.Usd` — runs identically in `.venv-sanctuary` and `.venv-isaac`.
References CC0/MIT-0/Public Domain textures, HDRIs, NASA moon/stars, converted
Poly Haven `.usdc` props, and the canonical rigged troop (`Momo, Pip, Kiki, Luna`)
+ `Caregiver` `.usdc` files cleanly by path (so Astra's hero upgrades hot-swap
automatically without changing this builder).

Usage:
    .venv-sanctuary/bin/python sanctuary/scene_builder.py --out assets/generated/sanctuary_world.usdc
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Iterable, Sequence

from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, Vt

REPO_ROOT = Path(__file__).resolve().parent.parent
DL_DIR = REPO_ROOT / "assets" / "downloaded"
GEN_DIR = REPO_ROOT / "assets" / "generated"
PROPS_DIR = GEN_DIR / "props"


def _stream_x(y: float) -> float:
    return 3.6 + 0.55 * math.sin(0.45 * y)


def _terrain_height(x: float, y: float) -> float:
    # Keep cabin interior pad flat (z=0.0)
    if -5.8 <= x <= -0.3 and -2.8 <= y <= 2.8:
        return 0.0
    # Slight recessed channel along the meandering stream
    ds = abs(x - _stream_x(y))
    stream_cut = -0.18 * math.exp(-(ds * ds) / 0.34)
    # Gentle natural woodland undulation outside cabin pad
    fade = max(0.0, min(1.0, (math.hypot(x + 3.0, y) - 3.0) / 2.2))
    undul = fade * (0.06 * math.sin(0.55 * x) * math.cos(0.48 * y) + 0.03 * math.sin(0.9 * (x - y)))
    return stream_cut + undul


def create_pbr_material(
    stage: Usd.Stage,
    mat_path: str,
    *,
    albedo_path: Path | None = None,
    rough_path: Path | None = None,
    normal_path: Path | None = None,
    base_color: tuple[float, float, float] = (0.5, 0.5, 0.5),
    roughness: float = 0.78,
    metallic: float = 0.0,
    opacity: float = 1.0,
    ior: float = 1.5,
    emissive: tuple[float, float, float] | None = None,
    uv_scale: tuple[float, float] = (1.0, 1.0),
    outdoor_wettable: bool = False,
) -> UsdShade.Material:
    mat = UsdShade.Material.Define(stage, mat_path)
    pbr = UsdShade.Shader.Define(stage, f"{mat_path}/PreviewSurface")
    pbr.CreateIdAttr("UsdPreviewSurface")
    pbr.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    pbr.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metallic))
    pbr.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(float(opacity))
    pbr.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(float(ior))
    pbr.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*base_color))
    if emissive is not None:
        pbr.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*emissive))

    st_reader = UsdShade.Shader.Define(stage, f"{mat_path}/PrimvarReader_st")
    st_reader.CreateIdAttr("UsdPrimvarReader_float2")
    st_reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    uv_out = st_reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)

    if uv_scale != (1.0, 1.0):
        xform = UsdShade.Shader.Define(stage, f"{mat_path}/TexTransform")
        xform.CreateIdAttr("UsdTransform2d")
        xform.CreateInput("in", Sdf.ValueTypeNames.Float2).ConnectToSource(uv_out)
        xform.CreateInput("scale", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(*uv_scale))
        uv_out = xform.CreateOutput("result", Sdf.ValueTypeNames.Float2)

    def _wire_tex(name: str, tex_path: Path, colorspace: str) -> UsdShade.Shader:
        tex = UsdShade.Shader.Define(stage, f"{mat_path}/{name}")
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(tex_path))
        tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set(colorspace)
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(uv_out)
        return tex

    if albedo_path is not None and albedo_path.exists():
        tex = _wire_tex("AlbedoTex", albedo_path, "sRGB")
        tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(1.0, 1.0, 1.0, 1.0))
        pbr.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
            tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        )
    if rough_path is not None and rough_path.exists():
        tex = _wire_tex("RoughTex", rough_path, "raw")
        tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(1.0, 1.0, 1.0, 1.0))
        pbr.CreateInput("roughness", Sdf.ValueTypeNames.Float).ConnectToSource(
            tex.CreateOutput("r", Sdf.ValueTypeNames.Float)
        )
    if normal_path is not None and normal_path.exists():
        tex = _wire_tex("NormalTex", normal_path, "raw")
        tex.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1.0, -1.0, -1.0, 0.0))
        tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2.0, 2.0, 2.0, 1.0))
        pbr.CreateInput("normal", Sdf.ValueTypeNames.Normal3f).ConnectToSource(
            tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        )

    mat.CreateSurfaceOutput().ConnectToSource(pbr.CreateOutput("surface", Sdf.ValueTypeNames.Token))
    if outdoor_wettable:
        mat.GetPrim().CreateAttribute("holofield:wettable", Sdf.ValueTypeNames.Bool).Set(True)
    return mat


def _bind_mat(prim: Usd.Prim, mat: UsdShade.Material) -> None:
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)


def _add_box_mesh(
    stage: Usd.Stage,
    path: str,
    center: tuple[float, float, float],
    size: tuple[float, float, float],
    mat: UsdShade.Material | None = None,
    *,
    collide: bool = True,
    uv_per_meter: float = 0.5,
) -> UsdGeom.Mesh:
    """Create a UV-mapped box Mesh (so PreviewSurface textures tile properly in RTX)."""
    cx, cy, cz = center
    hx, hy, hz = size[0] * 0.5, size[1] * 0.5, size[2] * 0.5
    corners = [
        (cx - hx, cy - hy, cz - hz),
        (cx + hx, cy - hy, cz - hz),
        (cx + hx, cy + hy, cz - hz),
        (cx - hx, cy + hy, cz - hz),
        (cx - hx, cy - hy, cz + hz),
        (cx + hx, cy - hy, cz + hz),
        (cx + hx, cy + hy, cz + hz),
        (cx - hx, cy + hy, cz + hz),
    ]
    faces = [
        (0, 3, 2, 1, size[0], size[1]),  # bottom
        (4, 5, 6, 7, size[0], size[1]),  # top
        (0, 1, 5, 4, size[0], size[2]),  # south (-Y)
        (2, 3, 7, 6, size[0], size[2]),  # north (+Y)
        (1, 2, 6, 5, size[1], size[2]),  # east (+X)
        (3, 0, 4, 7, size[1], size[2]),  # west (-X)
    ]
    pts: list[Gf.Vec3f] = []
    counts: list[int] = []
    indices: list[int] = []
    uvs: list[Gf.Vec2f] = []
    for a, b, c, d, su, sv in faces:
        base = len(pts)
        for v_idx in (a, b, c, d):
            pts.append(Gf.Vec3f(*corners[v_idx]))
        counts.append(4)
        indices.extend([base, base + 1, base + 2, base + 3])
        uvs.extend([
            Gf.Vec2f(0.0, 0.0),
            Gf.Vec2f(su * uv_per_meter, 0.0),
            Gf.Vec2f(su * uv_per_meter, sv * uv_per_meter),
            Gf.Vec2f(0.0, sv * uv_per_meter),
        ])

    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(pts)
    mesh.CreateFaceVertexCountsAttr(counts)
    mesh.CreateFaceVertexIndicesAttr(indices)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
    pv.Set(uvs)
    if mat is not None:
        _bind_mat(mesh.GetPrim(), mat)
    if collide:
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    return mesh


def _add_tapered_limb(
    stage: Usd.Stage,
    path: str,
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    r0: float,
    r1: float,
    mat: UsdShade.Material,
    *,
    sides: int = 12,
    collider_path: str | None = None,
) -> UsdGeom.Mesh:
    a = Gf.Vec3f(*p0)
    b = Gf.Vec3f(*p1)
    axis = b - a
    length = max(float(axis.GetLength()), 1e-4)
    z = axis / length
    ref = Gf.Vec3f(0.0, 0.0, 1.0) if abs(z[2]) < 0.92 else Gf.Vec3f(1.0, 0.0, 0.0)
    u = (ref ^ z).GetNormalized()
    v = (z ^ u).GetNormalized()

    pts: list[Gf.Vec3f] = []
    counts: list[int] = []
    indices: list[int] = []
    uvs: list[Gf.Vec2f] = []
    for k in range(sides):
        ang = 2.0 * math.pi * k / sides
        d = u * math.cos(ang) + v * math.sin(ang)
        pts.append(a + d * r0)
    for k in range(sides):
        ang = 2.0 * math.pi * k / sides
        d = u * math.cos(ang) + v * math.sin(ang)
        pts.append(b + d * r1)
    for k in range(sides):
        kn = (k + 1) % sides
        counts.append(4)
        indices.extend([k, kn, sides + kn, sides + k])
        u0 = k / sides
        u1 = (k + 1) / sides
        uvs.extend([
            Gf.Vec2f(u0, 0.0),
            Gf.Vec2f(u1, 0.0),
            Gf.Vec2f(u1, length),
            Gf.Vec2f(u0, length),
        ])

    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(pts)
    mesh.CreateFaceVertexCountsAttr(counts)
    mesh.CreateFaceVertexIndicesAttr(indices)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
    pv.Set(uvs)
    _bind_mat(mesh.GetPrim(), mat)

    if collider_path is not None:
        cap = UsdGeom.Capsule.Define(stage, collider_path)
        cap.CreateRadiusAttr(0.5 * (r0 + r1))
        cap.CreateHeightAttr(length)
        cap.CreateAxisAttr(UsdGeom.Tokens.z)
        cap.CreatePurposeAttr(UsdGeom.Tokens.guide)
        mid = (a + b) * 0.5
        rot = Gf.Rotation(Gf.Vec3d(0, 0, 1), Gf.Vec3d(float(z[0]), float(z[1]), float(z[2])))
        xf = UsdGeom.Xformable(cap.GetPrim())
        xf.AddTranslateOp().Set(Gf.Vec3d(float(mid[0]), float(mid[1]), float(mid[2])))
        xf.AddOrientOp().Set(Gf.Quatf(float(rot.GetQuat().GetReal()), *(float(c) for c in rot.GetQuat().GetImaginary())))
        UsdPhysics.CollisionAPI.Apply(cap.GetPrim())
    return mesh


def _build_terrain(stage: Usd.Stage, mat: UsdShade.Material) -> None:
    n = 36
    span = 15.0
    half = span * 0.5
    pts: list[Gf.Vec3f] = []
    uvs: list[Gf.Vec2f] = []
    for iy in range(n + 1):
        y = -half + span * (iy / n)
        for ix in range(n + 1):
            x = -half + span * (ix / n)
            pts.append(Gf.Vec3f(x, y, _terrain_height(x, y)))
            uvs.append(Gf.Vec2f(ix / n * 5.0, iy / n * 5.0))
    counts: list[int] = []
    indices: list[int] = []
    stride = n + 1
    for iy in range(n):
        for ix in range(n):
            a = iy * stride + ix
            b = a + 1
            c = a + stride + 1
            d = a + stride
            counts.append(4)
            indices.extend([a, b, c, d])
    mesh = UsdGeom.Mesh.Define(stage, "/World/Environment/Terrain")
    mesh.CreatePointsAttr(pts)
    mesh.CreateFaceVertexCountsAttr(counts)
    mesh.CreateFaceVertexIndicesAttr(indices)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    pv.Set(uvs)
    _bind_mat(mesh.GetPrim(), mat)
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())


def _build_stream(stage: Usd.Stage, bed_mat: UsdShade.Material, water_mat: UsdShade.Material) -> None:
    UsdGeom.Xform.Define(stage, "/World/Environment/Stream")
    segs = 32
    y0, y1 = -7.3, 7.3
    for name, w_half, z_off, mat in (("StreamBed", 0.90, -0.17, bed_mat), ("WaterSurface", 0.72, -0.04, water_mat)):
        pts: list[Gf.Vec3f] = []
        uvs: list[Gf.Vec2f] = []
        counts: list[int] = []
        indices: list[int] = []
        for i in range(segs + 1):
            t = i / segs
            y = y0 + (y1 - y0) * t
            sx = _stream_x(y)
            pts.append(Gf.Vec3f(sx - w_half, y, z_off))
            pts.append(Gf.Vec3f(sx + w_half, y, z_off))
            uvs.append(Gf.Vec2f(0.0, t * 7.0))
            uvs.append(Gf.Vec2f(1.0, t * 7.0))
        for i in range(segs):
            a = 2 * i
            counts.append(4)
            indices.extend([a, a + 1, a + 3, a + 2])
        mesh = UsdGeom.Mesh.Define(stage, f"/World/Environment/Stream/{name}")
        mesh.CreatePointsAttr(pts)
        mesh.CreateFaceVertexCountsAttr(counts)
        mesh.CreateFaceVertexIndicesAttr(indices)
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
        pv.Set(uvs)
        _bind_mat(mesh.GetPrim(), mat)
        if name == "WaterSurface":
            mesh.GetPrim().CreateAttribute("holofield:waterZone", Sdf.ValueTypeNames.Bool).Set(True)


def _build_cabin(
    stage: Usd.Stage,
    wood_mat: UsdShade.Material,
    wood_out_mat: UsdShade.Material,
    stone_mat: UsdShade.Material,
    glass_mat: UsdShade.Material,
    fire_mat: UsdShade.Material,
    roof_mat: UsdShade.Material,
) -> None:
    UsdGeom.Xform.Define(stage, "/World/Cabin")
    # Floor & front porch
    _add_box_mesh(stage, "/World/Cabin/Floor", (-3.5, 0.0, 0.02), (4.2, 5.2, 0.04), wood_mat, uv_per_meter=0.75)
    _add_box_mesh(stage, "/World/Cabin/Porch", (-0.95, 0.0, 0.015), (1.1, 2.4, 0.03), wood_out_mat, uv_per_meter=0.75)

    t = 0.18
    wh = 2.60
    # Solid west, south, north walls
    _add_box_mesh(stage, "/World/Cabin/WallWest", (-5.5, 0.0, wh * 0.5), (t, 5.0, wh), wood_out_mat)
    _add_box_mesh(stage, "/World/Cabin/WallSouth", (-3.5, -2.5, wh * 0.5), (4.0, t, wh), wood_out_mat)
    _add_box_mesh(stage, "/World/Cabin/WallNorth", (-3.5, 2.5, wh * 0.5), (4.0, t, wh), wood_out_mat)

    # East wall (x = -1.5) framed cleanly around Pet Door (y in [-0.30, 0.30], z in [0.04, 0.66])
    # and Glass Window (y in [0.85, 1.95], z in [0.78, 1.82])
    _add_box_mesh(stage, "/World/Cabin/WallEast_South", (-1.5, -1.40, wh * 0.5), (t, 2.20, wh), wood_out_mat)
    _add_box_mesh(stage, "/World/Cabin/WallEast_DoorHeader", (-1.5, 0.0, 1.63), (t, 0.60, 1.94), wood_out_mat)
    _add_box_mesh(stage, "/World/Cabin/WallEast_Mid", (-1.5, 0.575, wh * 0.5), (t, 0.55, wh), wood_out_mat)
    _add_box_mesh(stage, "/World/Cabin/WallEast_WinSill", (-1.5, 1.40, 0.39), (t, 1.10, 0.78), wood_out_mat)
    _add_box_mesh(stage, "/World/Cabin/WallEast_WinHeader", (-1.5, 1.40, 2.21), (t, 1.10, 0.78), wood_out_mat)
    _add_box_mesh(stage, "/World/Cabin/WallEast_North", (-1.5, 2.225, wh * 0.5), (t, 0.55, wh), wood_out_mat)

    # Transmissive cabin window pane
    _add_box_mesh(stage, "/World/Cabin/WindowGlass", (-1.5, 1.40, 1.30), (0.02, 1.08, 1.02), glass_mat, collide=False)

    # Hinged Pet-Flap Door (dynamic rigid body hung on top Y-axis RevoluteJoint at z=0.64)
    flap = _add_box_mesh(stage, "/World/Cabin/PetDoorFlap", (-1.5, 0.0, 0.35), (0.035, 0.56, 0.58), wood_mat, collide=True)
    UsdPhysics.RigidBodyAPI.Apply(flap.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(flap.GetPrim()).CreateApproximationAttr("boundingCube")
    mass_api = UsdPhysics.MassAPI.Apply(flap.GetPrim())
    mass_api.CreateMassAttr(0.6)

    hinge = UsdPhysics.RevoluteJoint.Define(stage, "/World/Cabin/PetDoorHinge")
    hinge.CreateBody0Rel().SetTargets([Sdf.Path("/World/Cabin/WallEast_DoorHeader")])
    hinge.CreateBody1Rel().SetTargets([Sdf.Path("/World/Cabin/PetDoorFlap")])
    hinge.CreateAxisAttr(UsdGeom.Tokens.y)
    # Vertices are in world coords with identity local xforms, so anchor both at (-1.5, 0.0, 0.64)
    hinge.CreateLocalPos0Attr(Gf.Vec3f(-1.5, 0.0, 0.64))
    hinge.CreateLocalPos1Attr(Gf.Vec3f(-1.5, 0.0, 0.64))
    hinge.CreateLowerLimitAttr(-75.0)
    hinge.CreateUpperLimitAttr(75.0)
    drive = UsdPhysics.DriveAPI.Apply(hinge.GetPrim(), "angular")
    drive.CreateTypeAttr("force")
    drive.CreateStiffnessAttr(1.5)
    drive.CreateDampingAttr(0.35)
    drive.CreateTargetPositionAttr(0.0)

    # Overhanging Pitched Roof Occluder (exact geometry consumed by Warp raycast!)
    rpts = [
        Gf.Vec3f(-5.95, -2.95, 2.52),
        Gf.Vec3f(-3.50, -2.95, 3.60),
        Gf.Vec3f(-1.05, -2.95, 2.52),
        Gf.Vec3f(-5.95, 2.95, 2.52),
        Gf.Vec3f(-3.50, 2.95, 3.60),
        Gf.Vec3f(-1.05, 2.95, 2.52),
    ]
    roof = UsdGeom.Mesh.Define(stage, "/World/Cabin/RoofOccluder")
    roof.CreatePointsAttr(rpts)
    roof.CreateFaceVertexCountsAttr([4, 4])
    roof.CreateFaceVertexIndicesAttr([0, 1, 4, 3, 1, 2, 5, 4])
    roof.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    pv = UsdGeom.PrimvarsAPI(roof).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    pv.Set([Gf.Vec2f(0, 0), Gf.Vec2f(2, 0), Gf.Vec2f(4, 0), Gf.Vec2f(0, 4), Gf.Vec2f(2, 4), Gf.Vec2f(4, 4)])
    _bind_mat(roof.GetPrim(), roof_mat)
    UsdPhysics.CollisionAPI.Apply(roof.GetPrim())

    # Gable triangles
    for side, yv in (("South", -2.5), ("North", 2.5)):
        g = UsdGeom.Mesh.Define(stage, f"/World/Cabin/Gable_{side}")
        g.CreatePointsAttr([Gf.Vec3f(-5.5, yv, 2.55), Gf.Vec3f(-1.5, yv, 2.55), Gf.Vec3f(-3.5, yv, 3.56)])
        g.CreateFaceVertexCountsAttr([3])
        g.CreateFaceVertexIndicesAttr([0, 1, 2])
        _bind_mat(g.GetPrim(), wood_out_mat)

    # Permanent Low Warm Hearth (stone firebox + chimney + glowing logs/flames + SphereLight)
    UsdGeom.Xform.Define(stage, "/World/Cabin/Hearth")
    _add_box_mesh(stage, "/World/Cabin/Hearth/Base", (-4.90, 0.0, 0.09), (0.95, 1.35, 0.14), stone_mat)
    _add_box_mesh(stage, "/World/Cabin/Hearth/Back", (-5.28, 0.0, 0.68), (0.28, 1.28, 1.15), stone_mat)
    _add_box_mesh(stage, "/World/Cabin/Hearth/SideS", (-4.86, -0.54, 0.56), (0.72, 0.22, 0.92), stone_mat)
    _add_box_mesh(stage, "/World/Cabin/Hearth/SideN", (-4.86, 0.54, 0.56), (0.72, 0.22, 0.92), stone_mat)
    _add_box_mesh(stage, "/World/Cabin/Hearth/Mantel", (-4.92, 0.0, 1.12), (0.86, 1.42, 0.18), stone_mat)
    _add_box_mesh(stage, "/World/Cabin/Hearth/Chimney", (-5.12, 0.0, 2.75), (0.68, 0.82, 3.10), stone_mat)

    # Crossed dark char logs + multi-tongue warm flames (cozier than single cone)
    log_mat = create_pbr_material(stage, "/World/Looks/CharLog", base_color=(0.08, 0.05, 0.03), roughness=0.96, emissive=(0.18, 0.04, 0.01))
    for i, (ly, lrot, lpitch) in enumerate(((-0.08, 22.0, 14.0), (0.08, -28.0, 16.0), (0.0, 68.0, 10.0))):
        log = UsdGeom.Cylinder.Define(stage, f"/World/Cabin/Hearth/Log_{i}")
        log.CreateHeightAttr(0.56)
        log.CreateRadiusAttr(0.055)
        log.CreateAxisAttr(UsdGeom.Tokens.x)
        lxf = UsdGeom.Xformable(log.GetPrim())
        lxf.AddTranslateOp().Set(Gf.Vec3d(-4.85, ly, 0.21 + i * 0.02))
        lxf.AddRotateZOp().Set(lrot)
        lxf.AddRotateYOp().Set(lpitch)
        _bind_mat(log.GetPrim(), log_mat)

    flame_specs = (
        ("FireCore_C", (-4.85, 0.00, 0.42), 0.14, 0.34, 0.0),
        ("FireCore_S", (-4.82, -0.10, 0.36), 0.10, 0.25, -14.0),
        ("FireCore_N", (-4.83, 0.11, 0.38), 0.11, 0.28, 12.0),
        ("FireCore_B", (-4.91, 0.02, 0.40), 0.11, 0.31, 6.0),
    )
    for fname, fpos, frad, fht, ftilt in flame_specs:
        fl = UsdGeom.Cone.Define(stage, f"/World/Cabin/Hearth/{fname}")
        fl.CreateHeightAttr(fht)
        fl.CreateRadiusAttr(frad)
        fl.CreateAxisAttr(UsdGeom.Tokens.z)
        fxf = UsdGeom.Xformable(fl.GetPrim())
        fxf.AddTranslateOp().Set(Gf.Vec3d(*fpos))
        fxf.AddRotateXOp().Set(ftilt)
        _bind_mat(fl.GetPrim(), fire_mat)

    light = UsdLux.SphereLight.Define(stage, "/World/Cabin/Hearth/HearthLight")
    light.CreateRadiusAttr(0.22)
    light.CreateColorAttr(Gf.Vec3f(1.0, 0.56, 0.20))
    light.CreateIntensityAttr(28000.0)
    light.CreateEnableColorTemperatureAttr(True)
    light.CreateColorTemperatureAttr(2000.0)
    lxf = UsdGeom.Xformable(light.GetPrim())
    lxf.AddTranslateOp().Set(Gf.Vec3d(-4.68, 0.0, 0.54))


def _build_fence(stage: Usd.Stage, wood_mat: UsdShade.Material) -> None:
    UsdGeom.Xform.Define(stage, "/World/Environment/Fence")
    h = 1.35
    for name, c, sz in (
        ("Fence_North", (0.0, 7.35, h * 0.5), (14.8, 0.14, h)),
        ("Fence_South", (0.0, -7.35, h * 0.5), (14.8, 0.14, h)),
        ("Fence_East", (7.35, 0.0, h * 0.5), (0.14, 14.8, h)),
        ("Fence_West", (-7.35, 0.0, h * 0.5), (0.14, 14.8, h)),
    ):
        _add_box_mesh(stage, f"/World/Environment/Fence/{name}", c, sz, wood_mat, uv_per_meter=0.6)


def _build_trees_and_props(
    stage: Usd.Stage,
    bark_mat: UsdShade.Material,
    moss_mat: UsdShade.Material,
    leaf_mat: UsdShade.Material,
) -> None:
    UsdGeom.Xform.Define(stage, "/World/Trees")
    tree_specs = [
        (1.3, 3.3, 1.00),
        (-0.4, -4.1, 0.92),
        (5.2, -2.7, 0.88),
    ]
    for i, (tx, ty, sc) in enumerate(tree_specs):
        tz = _terrain_height(tx, ty) - 0.05
        tpath = f"/World/Trees/Tree_{i}"
        UsdGeom.Xform.Define(stage, tpath)
        _add_tapered_limb(
            stage,
            f"{tpath}/Trunk",
            (tx, ty, tz),
            (tx + 0.12 * sc, ty - 0.08 * sc, tz + 3.2 * sc),
            0.28 * sc,
            0.16 * sc,
            bark_mat,
            collider_path=f"{tpath}/Trunk_Collider",
        )
        # Mossy collar near base
        _add_tapered_limb(
            stage,
            f"{tpath}/MossCollar",
            (tx, ty, tz),
            (tx + 0.03 * sc, ty, tz + 0.65 * sc),
            0.30 * sc,
            0.26 * sc,
            moss_mat,
        )
        # 3 forked climbable branches with explicit Capsule colliders
        branch_offsets = [
            ((0.05, 0.0, 1.85), (1.35, 0.65, 2.75), 0.12, 0.07),
            ((0.08, -0.04, 2.15), (-1.15, 0.92, 3.05), 0.11, 0.065),
            ((0.10, -0.06, 2.45), (0.35, -1.28, 3.35), 0.10, 0.06),
        ]
        for j, (s_off, e_off, r0, r1) in enumerate(branch_offsets):
            p0 = (tx + s_off[0] * sc, ty + s_off[1] * sc, tz + s_off[2] * sc)
            p1 = (tx + e_off[0] * sc, ty + e_off[1] * sc, tz + e_off[2] * sc)
            _add_tapered_limb(
                stage,
                f"{tpath}/Branch_{j}",
                p0,
                p1,
                r0 * sc,
                r1 * sc,
                bark_mat,
                collider_path=f"{tpath}/Branch_{j}_Collider",
            )
            canopy = UsdGeom.Sphere.Define(stage, f"{tpath}/Canopy_{j}")
            canopy.CreateRadiusAttr(0.95 * sc)
            cxf = UsdGeom.Xformable(canopy.GetPrim())
            cxf.AddTranslateOp().Set(Gf.Vec3d(p1[0], p1[1], p1[2] + 0.45 * sc))
            _bind_mat(canopy.GetPrim(), leaf_mat)
        # Top crown foliage
        crown = UsdGeom.Sphere.Define(stage, f"{tpath}/Canopy_Crown")
        crown.CreateRadiusAttr(1.25 * sc)
        UsdGeom.Xformable(crown.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(tx + 0.12 * sc, ty - 0.08 * sc, tz + 3.65 * sc))
        _bind_mat(crown.GetPrim(), leaf_mat)

    # Converted CC0 props (stump, shrubs, mossy boulders)
    UsdGeom.Xform.Define(stage, "/World/Props")
    prop_placements = [
        ("Stump_0", "tree_stump_01.usdc", (0.55, 2.05, _terrain_height(0.55, 2.05)), 1.0, 20.0),
        ("Shrub_0", "shrub_01.usdc", (1.65, 1.55, _terrain_height(1.65, 1.55)), 1.15, 0.0),
        ("Shrub_1", "shrub_01.usdc", (-0.85, -2.95, _terrain_height(-0.85, -2.95)), 1.05, 65.0),
        ("Shrub_2", "shrub_01.usdc", (5.55, 2.25, _terrain_height(5.55, 2.25)), 1.10, 140.0),
        ("Rocks_0", "rock_moss_set_01.usdc", (4.55, -1.95, _terrain_height(4.55, -1.95)), 0.55, 15.0),
        ("Rocks_1", "rock_moss_set_01.usdc", (4.85, 3.85, _terrain_height(4.85, 3.85)), 0.65, 110.0),
    ]
    for name, fname, pos, sc, yaw in prop_placements:
        src = PROPS_DIR / fname
        if not src.exists():
            continue
        p = UsdGeom.Xform.Define(stage, f"/World/Props/{name}")
        p.GetPrim().GetReferences().AddReference(str(src))
        xf = UsdGeom.Xformable(p.GetPrim())
        xf.AddTranslateOp().Set(Gf.Vec3d(*pos))
        xf.AddRotateZOp().Set(float(yaw))
        xf.AddScaleOp().Set(Gf.Vec3f(sc, sc, sc))


def _build_harvestable_fruits(stage: Usd.Stage) -> None:
    UsdGeom.Xform.Define(stage, "/World/Fruits")
    fruit_specs = [
        ("Apple_0", "apple", "food_apple_01.usdc", (1.55, 0.45, 0.55), 1.65),
        ("Apple_1", "apple", "food_apple_01.usdc", (1.82, 0.68, 0.48), 1.65),
        ("Apple_2", "apple", "food_apple_01.usdc", (0.72, 1.32, 0.46), 1.65),
        ("Banana_0", "banana", "bananas.usdc", (-0.78, -2.85, 0.55), 1.15),
        ("Banana_1", "banana", "bananas.usdc", (-0.98, -3.05, 0.48), 1.15),
        ("Banana_2", "banana", "bananas.usdc", (1.42, 3.12, 1.85), 1.15),
        ("Pear_0", "pear", "food_pears_asian_01.usdc", (5.42, 2.15, 0.55), 1.65),
        ("Pear_1", "pear", "food_pears_asian_01.usdc", (5.68, 2.38, 0.50), 1.65),
        ("Pear_2", "pear", "food_pears_asian_01.usdc", (-0.25, 0.72, 0.14), 1.65),
    ]
    for name, kind, fname, pos, sc in fruit_specs:
        src = PROPS_DIR / fname
        p = UsdGeom.Xform.Define(stage, f"/World/Fruits/{name}")
        if src.exists():
            p.GetPrim().GetReferences().AddReference(str(src))
        xf = UsdGeom.Xformable(p.GetPrim())
        xf.AddTranslateOp().Set(Gf.Vec3d(*pos))
        xf.AddScaleOp().Set(Gf.Vec3f(sc, sc, sc))
        prim = p.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(prim)
        UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(0.12)
        UsdPhysics.CollisionAPI.Apply(prim)
        UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
        prim.CreateAttribute("holofield:fruitKind", Sdf.ValueTypeNames.String).Set(kind)
        prim.CreateAttribute("holofield:socketPos", Sdf.ValueTypeNames.Float3).Set(Gf.Vec3f(*pos))
        prim.CreateAttribute("holofield:regrowSec", Sdf.ValueTypeNames.Float).Set(45.0)


def _build_sky(stage: Usd.Stage) -> None:
    UsdGeom.Xform.Define(stage, "/World/Sky")
    sun = UsdLux.DistantLight.Define(stage, "/World/Sky/SunLight")
    sun.CreateIntensityAttr(3500.0)
    sun.CreateAngleAttr(0.53)
    sun.CreateColorAttr(Gf.Vec3f(1.0, 0.96, 0.88))
    sxf = UsdGeom.Xformable(sun.GetPrim())
    sxf.AddRotateXOp().Set(48.0)
    sxf.AddRotateZOp().Set(35.0)

    moon = UsdLux.DistantLight.Define(stage, "/World/Sky/MoonLight")
    moon.CreateIntensityAttr(180.0)
    moon.CreateAngleAttr(0.52)
    moon.CreateColorAttr(Gf.Vec3f(0.68, 0.78, 1.0))
    mxf = UsdGeom.Xformable(moon.GetPrim())
    mxf.AddRotateXOp().Set(-48.0)
    mxf.AddRotateZOp().Set(215.0)

    dome = UsdLux.DomeLight.Define(stage, "/World/Sky/SkyDome")
    day_hdri = DL_DIR / "hdris" / "epping_forest_01" / "epping_forest_01_2k.hdr"
    if day_hdri.exists():
        dome.CreateTextureFileAttr(str(day_hdri))
    dome.CreateIntensityAttr(900.0)
    UsdGeom.Xformable(dome.GetPrim()).AddRotateXOp().Set(90.0)

    # Visible Moon orb textured with NASA LROC 2K map
    moon_tex = DL_DIR / "celestial" / "nasa_moon_lroc_2k" / "lroc_color_2k.jpg"
    moon_mat = create_pbr_material(
        stage,
        "/World/Looks/MoonMat",
        albedo_path=moon_tex if moon_tex.exists() else None,
        base_color=(0.88, 0.89, 0.92),
        roughness=0.95,
        emissive=(0.45, 0.48, 0.56),
    )
    orb = UsdGeom.Sphere.Define(stage, "/World/Sky/MoonOrb")
    orb.CreateRadiusAttr(1.6)
    UsdGeom.Xformable(orb.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(-14.0, 18.0, 16.0))
    _bind_mat(orb.GetPrim(), moon_mat)


def _look_at_quat(cam_pos: Gf.Vec3d, target: Gf.Vec3d) -> Gf.Quatf:
    """Return USD camera orientation quaternion looking from cam_pos toward target (Z-up)."""
    fwd = (target - cam_pos).GetNormalized()
    up_ref = Gf.Vec3d(0.0, 0.0, 1.0)
    right = (fwd ^ up_ref).GetNormalized()
    up = (right ^ fwd).GetNormalized()
    # USD uses row-vector multiplication (v_local * M = v_world), so rows are local axes in world space:
    # local +X = right, local +Y = up, local +Z = -fwd (camera looks down -Z).
    m = Gf.Matrix4d(
        right[0], right[1], right[2], 0.0,
        up[0], up[1], up[2], 0.0,
        -fwd[0], -fwd[1], -fwd[2], 0.0,
        0.0, 0.0, 0.0, 1.0,
    )
    q = m.ExtractRotationQuat()
    return Gf.Quatf(float(q.GetReal()), *(float(c) for c in q.GetImaginary()))


def _build_troop_and_cameras(stage: Usd.Stage) -> None:
    UsdGeom.Xform.Define(stage, "/World/Troop")
    # Placed in natural social courtyard/porch positions facing toward courtyard center
    troop_placements = [
        ("momo", (-0.85, 0.25, 0.03), -85.0),
        ("pip", (0.45, -0.35, _terrain_height(0.45, -0.35)), 15.0),
        ("kiki", (1.25, 0.85, _terrain_height(1.25, 0.85)), 155.0),
        ("luna", (-2.65, -0.25, 0.04), 100.0),  # cozy inside cabin near hearth!
    ]
    for name, pos, yaw_deg in troop_placements:
        src = GEN_DIR / f"marmoset_{name}.usdc"
        root = UsdGeom.Xform.Define(stage, f"/World/Troop/{name}")
        if src.exists():
            root.GetPrim().GetReferences().AddReference(str(src))
        xf = UsdGeom.Xformable(root.GetPrim())
        xf.AddTranslateOp().Set(Gf.Vec3d(*pos))
        xf.AddRotateZOp().Set(float(yaw_deg))

        # Stereo eye cameras (aligned with canonical eye_L/eye_R facing +Y local!)
        for side, ex in (("L", -0.018), ("R", 0.018)):
            cam = UsdGeom.Camera.Define(stage, f"/World/Troop/{name}/eye_{side}_cam")
            cam.CreateFocalLengthAttr(14.0)
            cam.CreateHorizontalApertureAttr(20.955)
            cam.CreateVerticalApertureAttr(20.955)
            cam.CreateClippingRangeAttr(Gf.Vec2f(0.05, 80.0))
            cxf = UsdGeom.Xformable(cam.GetPrim())
            cxf.AddTranslateOp().Set(Gf.Vec3d(ex, 0.088, 0.376))
            # Camera local -Z points along character +Y
            cxf.AddOrientOp().Set(_look_at_quat(Gf.Vec3d(ex, 0.088, 0.376), Gf.Vec3d(ex, 1.088, 0.356)))

    # Human Caregiver standing on courtyard edge facing cabin/troop
    care_src = GEN_DIR / "caregiver.usdc"
    care = UsdGeom.Xform.Define(stage, "/World/Troop/caregiver")
    if care_src.exists():
        care.GetPrim().GetReferences().AddReference(str(care_src))
    cxf = UsdGeom.Xformable(care.GetPrim())
    cxf.AddTranslateOp().Set(Gf.Vec3d(2.35, -1.95, _terrain_height(2.35, -1.95)))
    cxf.AddRotateZOp().Set(132.0)

    # Spectator / Visitor camera & Cabin Interior Hearth camera
    UsdGeom.Xform.Define(stage, "/World/Cameras")
    for cname, pos, tgt, fl in (
        ("VisitorCam", Gf.Vec3d(3.25, -3.35, 2.20), Gf.Vec3d(-0.95, 0.35, 0.80), 22.0),
        ("CabinHearthCam", Gf.Vec3d(-1.95, 1.55, 1.35), Gf.Vec3d(-4.75, -0.05, 0.45), 22.0),
    ):
        cam = UsdGeom.Camera.Define(stage, f"/World/Cameras/{cname}")
        cam.CreateFocalLengthAttr(fl)
        cam.CreateHorizontalApertureAttr(36.0)
        cam.CreateVerticalApertureAttr(20.25)
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.1, 120.0))
        xf = UsdGeom.Xformable(cam.GetPrim())
        xf.AddTranslateOp().Set(pos)
        xf.AddOrientOp().Set(_look_at_quat(pos, tgt))


def build_sanctuary_stage(out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateNew(str(out_path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())

    phys_scene = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    phys_scene.CreateGravityDirectionAttr(Gf.Vec3f(0.0, 0.0, -1.0))
    phys_scene.CreateGravityMagnitudeAttr(9.81)

    tex = DL_DIR / "textures"
    UsdGeom.Scope.Define(stage, "/World/Looks")
    mat_forest = create_pbr_material(
        stage, "/World/Looks/ForestFloor",
        albedo_path=tex / "forest_floor" / "forest_floor_diff_2k.jpg",
        rough_path=tex / "forest_floor" / "forest_floor_rough_2k.jpg",
        normal_path=tex / "forest_floor" / "forest_floor_nor_gl_2k.jpg",
        base_color=(0.24, 0.30, 0.16), roughness=0.90, outdoor_wettable=True,
    )
    mat_wood_in = create_pbr_material(
        stage, "/World/Looks/CabinWoodIndoor",
        albedo_path=tex / "plank_flooring_02" / "plank_flooring_02_diff_2k.jpg",
        rough_path=tex / "plank_flooring_02" / "plank_flooring_02_rough_2k.jpg",
        normal_path=tex / "plank_flooring_02" / "plank_flooring_02_nor_gl_2k.jpg",
        base_color=(0.45, 0.30, 0.17), roughness=0.68, outdoor_wettable=False,
    )
    mat_wood_out = create_pbr_material(
        stage, "/World/Looks/CabinWoodOutdoor",
        albedo_path=tex / "plank_flooring_02" / "plank_flooring_02_diff_2k.jpg",
        rough_path=tex / "plank_flooring_02" / "plank_flooring_02_rough_2k.jpg",
        normal_path=tex / "plank_flooring_02" / "plank_flooring_02_nor_gl_2k.jpg",
        base_color=(0.38, 0.24, 0.13), roughness=0.78, outdoor_wettable=True,
    )
    mat_stone = create_pbr_material(
        stage, "/World/Looks/HearthStone",
        albedo_path=tex / "mossy_stone_wall" / "mossy_stone_wall_diff_2k.jpg",
        rough_path=tex / "mossy_stone_wall" / "mossy_stone_wall_rough_2k.jpg",
        normal_path=tex / "mossy_stone_wall" / "mossy_stone_wall_nor_gl_2k.jpg",
        base_color=(0.34, 0.33, 0.31), roughness=0.86, outdoor_wettable=False,
    )
    mat_bark = create_pbr_material(
        stage, "/World/Looks/TreeBark",
        albedo_path=tex / "bark_brown_01" / "bark_brown_01_diff_2k.jpg",
        rough_path=tex / "bark_brown_01" / "bark_brown_01_rough_2k.jpg",
        normal_path=tex / "bark_brown_01" / "bark_brown_01_nor_gl_2k.jpg",
        base_color=(0.28, 0.20, 0.13), roughness=0.92, outdoor_wettable=True,
    )
    mat_moss = create_pbr_material(
        stage, "/World/Looks/TreeMoss",
        albedo_path=tex / "Moss002" / "Moss002_2K-JPG_Color.jpg",
        rough_path=tex / "Moss002" / "Moss002_2K-JPG_Roughness.jpg",
        normal_path=tex / "Moss002" / "Moss002_2K-JPG_NormalGL.jpg",
        base_color=(0.18, 0.34, 0.12), roughness=0.95, outdoor_wettable=True,
    )
    mat_pebbles = create_pbr_material(
        stage, "/World/Looks/StreamPebbles",
        albedo_path=tex / "river_small_rocks" / "river_small_rocks_diff_2k.jpg",
        rough_path=tex / "river_small_rocks" / "river_small_rocks_rough_2k.jpg",
        normal_path=tex / "river_small_rocks" / "river_small_rocks_nor_gl_2k.jpg",
        base_color=(0.30, 0.30, 0.28), roughness=0.42, outdoor_wettable=True,
    )
    mat_roof = create_pbr_material(
        stage, "/World/Looks/CabinRoof",
        albedo_path=tex / "Rock030" / "Rock030_2K-JPG_Color.jpg",
        rough_path=tex / "Rock030" / "Rock030_2K-JPG_Roughness.jpg",
        normal_path=tex / "Rock030" / "Rock030_2K-JPG_NormalGL.jpg",
        base_color=(0.22, 0.20, 0.18), roughness=0.82, outdoor_wettable=True,
    )
    mat_water = create_pbr_material(
        stage, "/World/Looks/StreamWater", base_color=(0.06, 0.22, 0.28), roughness=0.04, opacity=0.60, ior=1.333
    )
    mat_glass = create_pbr_material(
        stage, "/World/Looks/CabinGlass", base_color=(0.82, 0.90, 0.95), roughness=0.04, opacity=0.22, ior=1.50
    )
    mat_fire = create_pbr_material(
        stage, "/World/Looks/HearthFire", base_color=(1.0, 0.48, 0.10), roughness=0.40, emissive=(6.5, 2.2, 0.35)
    )
    mat_leaf = create_pbr_material(
        stage, "/World/Looks/TreeCanopy", base_color=(0.14, 0.29, 0.10), roughness=0.72, outdoor_wettable=True
    )

    UsdGeom.Xform.Define(stage, "/World/Environment")
    _build_terrain(stage, mat_forest)
    _build_stream(stage, mat_pebbles, mat_water)
    _build_fence(stage, mat_wood_out)
    _build_cabin(stage, mat_wood_in, mat_wood_out, mat_stone, mat_glass, mat_fire, mat_roof)
    _build_trees_and_props(stage, mat_bark, mat_moss, mat_leaf)
    _build_harvestable_fruits(stage)
    _build_sky(stage)
    _build_troop_and_cameras(stage)

    stage.GetRootLayer().Save()
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=GEN_DIR / "sanctuary_world.usdc")
    args = parser.parse_args()
    out = build_sanctuary_stage(args.out)
    print(f"[scene_builder] wrote {out} ({out.stat().st_size} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
