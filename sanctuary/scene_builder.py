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
    ao_path: Path | None = None,
    base_color: tuple[float, float, float] = (0.5, 0.5, 0.5),
    roughness: float = 0.78,
    metallic: float = 0.0,
    clearcoat: float = 0.0,
    clearcoat_roughness: float = 0.04,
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
    pbr.CreateInput("clearcoat", Sdf.ValueTypeNames.Float).Set(float(clearcoat))
    pbr.CreateInput("clearcoatRoughness", Sdf.ValueTypeNames.Float).Set(float(clearcoat_roughness))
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
        xform.CreateInput("translation", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(0.0, 0.0))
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
    if ao_path is not None and ao_path.exists():
        tex = _wire_tex("AOTex", ao_path, "raw")
        tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(1.0, 1.0, 1.0, 1.0))
        pbr.CreateInput("occlusion", Sdf.ValueTypeNames.Float).ConnectToSource(
            tex.CreateOutput("r", Sdf.ValueTypeNames.Float)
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
    uv_offset: tuple[float, float] = (0.0, 0.0),
    uv_rotate_90: bool = False,
    uv_flip_u: bool = False,
    uv_flip_v: bool = False,
    jitter_seed: int | None = None,
) -> UsdGeom.Mesh:
    """Create a UV-mapped box Mesh with optional deterministic per-face UV variation."""
    import hashlib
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
    for f_idx, (a, b, c, d, su, sv) in enumerate(faces):
        base = len(pts)
        for v_idx in (a, b, c, d):
            pts.append(Gf.Vec3f(*corners[v_idx]))
        counts.append(4)
        indices.extend([base, base + 1, base + 2, base + 3])

        du, dv = uv_offset
        fu, fv = uv_flip_u, uv_flip_v
        scale_j = 1.0
        if jitter_seed is not None:
            digest = hashlib.blake2b(f"{path}:{jitter_seed}:{f_idx}".encode(), digest_size=8).digest()
            du += digest[0] / 255.0
            dv += digest[1] / 255.0
            fu = fu ^ bool(digest[2] & 1)
            fv = fv ^ bool(digest[3] & 1)
            scale_j = 0.88 + 0.24 * (digest[4] / 255.0)

        u_span = su * uv_per_meter * scale_j
        v_span = sv * uv_per_meter * scale_j
        quad = [(0.0, 0.0), (u_span, 0.0), (u_span, v_span), (0.0, v_span)]
        for u, v in quad:
            if fu:
                u = u_span - u
            if fv:
                v = v_span - v
            if uv_rotate_90:
                u, v = v, u
            uvs.append(Gf.Vec2f(u + du, v + dv))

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


def _add_window_assembly(
    stage: Usd.Stage,
    *,
    prefix: str,
    glass_path: str,
    axis: str,
    wall_coord: float,
    u_center: float,
    u_width: float,
    z_center: float,
    z_height: float,
    trim_mat: UsdShade.Material,
    glass_mat: UsdShade.Material,
    wall_thickness: float = 0.18,
    n_vert_mullions: int = 1,
    horiz_mullion_z: float | None = None,
) -> None:
    """Build outer trim (exterior+interior), mullions, and non-shadow-casting glass pane.

    `axis="x"` means the wall normal is along X (East/West wall; span runs along Y).
    `axis="y"` means the wall normal is along Y (South/North wall; span runs along X).
    """
    frame_depth = wall_thickness + 0.08
    frame_t = 0.08
    mull_depth = 0.06
    mull_t = 0.045
    hw = u_width * 0.5
    hh = z_height * 0.5
    z_mull = z_center if horiz_mullion_z is None else horiz_mullion_z

    def _box(name: str, c_n: float, c_u: float, c_z: float, s_n: float, s_u: float, s_z: float, mat: UsdShade.Material, *, is_glass: bool = False) -> UsdGeom.Mesh:
        if axis == "x":
            center, size = (c_n, c_u, c_z), (s_n, s_u, s_z)
        else:
            center, size = (c_u, c_n, c_z), (s_u, s_n, s_z)
        path = glass_path if is_glass else f"/World/Cabin/{prefix}_{name}"
        mesh = _add_box_mesh(
            stage, path, center, size, mat,
            uv_per_meter=0.6, collide=False,
            jitter_seed=None if is_glass else (hash(path) & 0xFFFF),
        )
        if is_glass:
            mesh.GetPrim().CreateAttribute("primvars:doNotCastShadows", Sdf.ValueTypeNames.Bool).Set(True)
        return mesh

    # Outer frame (wraps both exterior and interior faces of the wall)
    _box("Trim_B", wall_coord, u_center, z_center - hh - frame_t * 0.25, frame_depth, u_width + 2.0 * frame_t, frame_t, trim_mat)
    _box("Trim_T", wall_coord, u_center, z_center + hh + frame_t * 0.25, frame_depth, u_width + 2.0 * frame_t, frame_t, trim_mat)
    _box("Trim_L", wall_coord, u_center - hw - frame_t * 0.25, z_center, frame_depth, frame_t, z_height + frame_t, trim_mat)
    _box("Trim_R", wall_coord, u_center + hw + frame_t * 0.25, z_center, frame_depth, frame_t, z_height + frame_t, trim_mat)

    # Interior mullions
    if n_vert_mullions == 1:
        _box("Mull_V", wall_coord, u_center, z_center, mull_depth, mull_t, z_height, trim_mat)
    else:
        for idx in range(n_vert_mullions):
            mu = u_center - hw + u_width * (idx + 1) / (n_vert_mullions + 1)
            _box(f"Mull_V{idx}", wall_coord, mu, z_center, mull_depth, mull_t, z_height, trim_mat)
    _box("Mull_H", wall_coord, u_center, z_mull, mull_depth, u_width, mull_t, trim_mat)

    # Non-shadow-casting transmissive glass pane
    _box("Glass", wall_coord, u_center, z_center, 0.02, u_width - 0.02, z_height - 0.02, glass_mat, is_glass=True)


def _build_cabin(
    stage: Usd.Stage,
    wood_floor_mat: UsdShade.Material,
    wood_siding_mat: UsdShade.Material,
    wood_trim_mat: UsdShade.Material,
    stone_mat: UsdShade.Material,
    glass_mat: UsdShade.Material,
    fire_mat: UsdShade.Material,
    roof_mat: UsdShade.Material,
    brass_mat: UsdShade.Material,
) -> None:
    UsdGeom.Xform.Define(stage, "/World/Cabin")
    # Staggered cabin interior floor bands (organic knot spread under firelight)
    n_floor = 4
    fx_w = 4.2 / n_floor
    for i in range(n_floor):
        cx = -5.6 + (i + 0.5) * fx_w
        _add_box_mesh(
            stage, f"/World/Cabin/Floor_{i}", (cx, 0.0, 0.02), (fx_w, 5.2, 0.04),
            wood_floor_mat, uv_per_meter=0.38, jitter_seed=10 + i,
        )
    # Expanded staggered planked porch spanning both Human Door and Pet Door (y in [-2.10, +0.90])
    n_porch = 8
    py_w = 3.0 / n_porch
    for i in range(n_porch):
        cy = -2.10 + (i + 0.5) * py_w
        _add_box_mesh(
            stage, f"/World/Cabin/Porch_{i}", (-0.95, cy, 0.015), (1.12, py_w - 0.008, 0.03),
            wood_trim_mat, uv_per_meter=0.45, uv_rotate_90=(i % 2 == 0), jitter_seed=40 + i,
        )

    t = 0.18
    wh = 2.60

    # West wall (x = -5.5) with two symmetric windows flanking the stone hearth (y in [-0.71, +0.71])
    _add_box_mesh(stage, "/World/Cabin/WallWest_SouthCorner", (-5.5, -2.275, wh * 0.5), (t, 0.45, wh), wood_siding_mat, uv_per_meter=0.36, uv_rotate_90=True, jitter_seed=101)
    _add_box_mesh(stage, "/World/Cabin/WallWest_WinS_Sill", (-5.5, -1.60, 0.425), (t, 0.90, 0.85), wood_siding_mat, uv_per_meter=0.36, uv_rotate_90=True, jitter_seed=102)
    _add_box_mesh(stage, "/World/Cabin/WallWest_WinS_Header", (-5.5, -1.60, 2.275), (t, 0.90, 0.65), wood_siding_mat, uv_per_meter=0.36, uv_rotate_90=True, jitter_seed=103)
    _add_box_mesh(stage, "/World/Cabin/WallWest_Center", (-5.5, 0.0, wh * 0.5), (t, 2.30, wh), wood_siding_mat, uv_per_meter=0.36, uv_rotate_90=True, jitter_seed=104)
    _add_box_mesh(stage, "/World/Cabin/WallWest_WinN_Sill", (-5.5, 1.60, 0.425), (t, 0.90, 0.85), wood_siding_mat, uv_per_meter=0.36, uv_rotate_90=True, jitter_seed=105)
    _add_box_mesh(stage, "/World/Cabin/WallWest_WinN_Header", (-5.5, 1.60, 2.275), (t, 0.90, 0.65), wood_siding_mat, uv_per_meter=0.36, uv_rotate_90=True, jitter_seed=106)
    _add_box_mesh(stage, "/World/Cabin/WallWest_NorthCorner", (-5.5, 2.275, wh * 0.5), (t, 0.45, wh), wood_siding_mat, uv_per_meter=0.36, uv_rotate_90=True, jitter_seed=107)
    _add_window_assembly(
        stage, prefix="WinWestS", glass_path="/World/Cabin/WindowWest_S_Glass",
        axis="x", wall_coord=-5.5, u_center=-1.60, u_width=0.90, z_center=1.40, z_height=1.10,
        trim_mat=wood_trim_mat, glass_mat=glass_mat, wall_thickness=t, n_vert_mullions=1,
    )
    _add_window_assembly(
        stage, prefix="WinWestN", glass_path="/World/Cabin/WindowWest_N_Glass",
        axis="x", wall_coord=-5.5, u_center=1.60, u_width=0.90, z_center=1.40, z_height=1.10,
        trim_mat=wood_trim_mat, glass_mat=glass_mat, wall_thickness=t, n_vert_mullions=1,
    )

    # South wall (y = -2.5) with wide sunlit picture window (x in [-4.45, -2.55], z in [0.78, 1.98])
    _add_box_mesh(stage, "/World/Cabin/WallSouth_West", (-4.975, -2.5, wh * 0.5), (1.05, t, wh), wood_siding_mat, uv_per_meter=0.36, uv_rotate_90=True, jitter_seed=110)
    _add_box_mesh(stage, "/World/Cabin/WallSouth_WinSill", (-3.50, -2.5, 0.39), (1.90, t, 0.78), wood_siding_mat, uv_per_meter=0.36, uv_rotate_90=True, jitter_seed=111)
    _add_box_mesh(stage, "/World/Cabin/WallSouth_WinHeader", (-3.50, -2.5, 2.29), (1.90, t, 0.62), wood_siding_mat, uv_per_meter=0.36, uv_rotate_90=True, jitter_seed=112)
    _add_box_mesh(stage, "/World/Cabin/WallSouth_East", (-2.025, -2.5, wh * 0.5), (1.05, t, wh), wood_siding_mat, uv_per_meter=0.36, uv_rotate_90=True, jitter_seed=113)
    _add_window_assembly(
        stage, prefix="WinSouth", glass_path="/World/Cabin/WindowSouth_Glass",
        axis="y", wall_coord=-2.5, u_center=-3.50, u_width=1.90, z_center=1.38, z_height=1.20,
        trim_mat=wood_trim_mat, glass_mat=glass_mat, wall_thickness=t, n_vert_mullions=2, horiz_mullion_z=1.50,
    )

    # North wall (y = +2.5) with matching wide sunlit window (x in [-4.45, -2.55], z in [0.78, 1.98])
    _add_box_mesh(stage, "/World/Cabin/WallNorth_West", (-4.975, 2.5, wh * 0.5), (1.05, t, wh), wood_siding_mat, uv_per_meter=0.36, uv_rotate_90=True, jitter_seed=120)
    _add_box_mesh(stage, "/World/Cabin/WallNorth_WinSill", (-3.50, 2.5, 0.39), (1.90, t, 0.78), wood_siding_mat, uv_per_meter=0.36, uv_rotate_90=True, jitter_seed=121)
    _add_box_mesh(stage, "/World/Cabin/WallNorth_WinHeader", (-3.50, 2.5, 2.29), (1.90, t, 0.62), wood_siding_mat, uv_per_meter=0.36, uv_rotate_90=True, jitter_seed=122)
    _add_box_mesh(stage, "/World/Cabin/WallNorth_East", (-2.025, 2.5, wh * 0.5), (1.05, t, wh), wood_siding_mat, uv_per_meter=0.36, uv_rotate_90=True, jitter_seed=123)
    _add_window_assembly(
        stage, prefix="WinNorth", glass_path="/World/Cabin/WindowNorth_Glass",
        axis="y", wall_coord=2.5, u_center=-3.50, u_width=1.90, z_center=1.38, z_height=1.20,
        trim_mat=wood_trim_mat, glass_mat=glass_mat, wall_thickness=t, n_vert_mullions=2, horiz_mullion_z=1.50,
    )

    # East wall (x = -1.5) framed cleanly around:
    #   Human Door (y in [-1.72, -0.82], z in [0.04, 2.12])
    #   Pet Door   (y in [-0.30, +0.30], z in [0.04, 0.66])
    #   East Win   (y in [+0.85, +1.95], z in [0.78, 1.98])
    _add_box_mesh(stage, "/World/Cabin/WallEast_South", (-1.5, -2.11, wh * 0.5), (t, 0.78, wh), wood_siding_mat, uv_per_meter=0.36, uv_rotate_90=True, jitter_seed=201)
    _add_box_mesh(stage, "/World/Cabin/WallEast_HumanDoorHeader", (-1.5, -1.27, 2.36), (t, 0.90, 0.48), wood_siding_mat, uv_per_meter=0.36, uv_rotate_90=True, jitter_seed=207)
    _add_box_mesh(stage, "/World/Cabin/WallEast_BetweenDoors", (-1.5, -0.56, wh * 0.5), (t, 0.52, wh), wood_siding_mat, uv_per_meter=0.36, uv_rotate_90=True, jitter_seed=208)
    _add_box_mesh(stage, "/World/Cabin/WallEast_DoorHeader", (-1.5, 0.0, 1.63), (t, 0.60, 1.94), wood_siding_mat, uv_per_meter=0.36, uv_rotate_90=True, jitter_seed=202)
    _add_box_mesh(stage, "/World/Cabin/WallEast_Mid", (-1.5, 0.575, wh * 0.5), (t, 0.55, wh), wood_siding_mat, uv_per_meter=0.36, uv_rotate_90=True, jitter_seed=203)
    _add_box_mesh(stage, "/World/Cabin/WallEast_WinSill", (-1.5, 1.40, 0.39), (t, 1.10, 0.78), wood_siding_mat, uv_per_meter=0.36, uv_rotate_90=True, jitter_seed=204)
    _add_box_mesh(stage, "/World/Cabin/WallEast_WinHeader", (-1.5, 1.40, 2.29), (t, 1.10, 0.62), wood_siding_mat, uv_per_meter=0.36, uv_rotate_90=True, jitter_seed=205)
    _add_box_mesh(stage, "/World/Cabin/WallEast_North", (-1.5, 2.225, wh * 0.5), (t, 0.55, wh), wood_siding_mat, uv_per_meter=0.36, uv_rotate_90=True, jitter_seed=206)

    # Dark timber corner posts, top fascia beams & split bottom east base-beam (clear of both doors)
    for i, (px, py) in enumerate(((-5.5, -2.5), (-5.5, 2.5), (-1.5, -2.5), (-1.5, 2.5))):
        _add_box_mesh(stage, f"/World/Cabin/CornerPost_{i}", (px, py, wh * 0.5), (0.24, 0.24, wh + 0.04), wood_trim_mat, uv_per_meter=0.5, jitter_seed=300 + i)
    for b_idx, (by, blen) in enumerate(((-2.15, 0.86), (-0.56, 0.52), (1.44, 2.28))):
        _add_box_mesh(stage, f"/World/Cabin/BeamEast_0_{b_idx}", (-1.42, by, 0.08), (0.08, blen, 0.14), wood_trim_mat, uv_per_meter=0.45, uv_rotate_90=True, collide=False, jitter_seed=310 + b_idx)
    _add_box_mesh(stage, "/World/Cabin/BeamEast_1", (-1.42, 0.0, 2.54), (0.08, 5.16, 0.14), wood_trim_mat, uv_per_meter=0.45, uv_rotate_90=True, collide=False, jitter_seed=315)
    for i, zbeam in enumerate((0.08, 2.54)):
        _add_box_mesh(stage, f"/World/Cabin/BeamSouth_{i}", (-3.5, -2.58, zbeam), (4.16, 0.08, 0.14), wood_trim_mat, uv_per_meter=0.45, uv_rotate_90=True, collide=False, jitter_seed=320 + i)

    # East window (taller 1.10 x 1.20 m) keeping canonical /World/Cabin/WindowGlass path
    _add_window_assembly(
        stage, prefix="Win", glass_path="/World/Cabin/WindowGlass",
        axis="x", wall_coord=-1.5, u_center=1.40, u_width=1.10, z_center=1.38, z_height=1.20,
        trim_mat=wood_trim_mat, glass_mat=glass_mat, wall_thickness=t, n_vert_mullions=1,
    )

    # Human door outer trim & threshold sill
    for dname, dc, ds, col in (
        ("HumanDoorTrim_T", (-1.50, -1.27, 2.14), (0.26, 1.02, 0.09), False),
        ("HumanDoorTrim_S", (-1.50, -1.75, 1.08), (0.26, 0.09, 2.12), False),
        ("HumanDoorTrim_N", (-1.50, -0.79, 1.08), (0.26, 0.09, 2.12), False),
        ("HumanDoorSill", (-1.50, -1.27, 0.03), (0.26, 0.94, 0.04), True),
    ):
        _add_box_mesh(stage, f"/World/Cabin/{dname}", dc, ds, wood_trim_mat, uv_per_meter=0.6, collide=col, jitter_seed=hash(dname) & 0xFFFF)

    # Hinged Half-Lite Cottage Human Door (rigid body leaf pivoted around Z at (-1.50, -1.70, 0.04))
    hleaf = UsdGeom.Xform.Define(stage, "/World/Cabin/HumanDoorLeaf")
    UsdGeom.Xformable(hleaf.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(-1.50, -1.70, 0.04))
    UsdPhysics.RigidBodyAPI.Apply(hleaf.GetPrim())
    UsdPhysics.MassAPI.Apply(hleaf.GetPrim()).CreateMassAttr(18.0)

    leaf_col = _add_box_mesh(
        stage, "/World/Cabin/HumanDoorLeaf/Collider", (0.0, 0.43, 1.02), (0.06, 0.86, 2.04),
        None, collide=True,
    )
    leaf_col.CreatePurposeAttr(UsdGeom.Tokens.guide)
    UsdPhysics.MeshCollisionAPI.Apply(leaf_col.GetPrim()).CreateApproximationAttr("boundingCube")

    # Wood stiles, rails & warm recessed lower panel (local coordinates)
    for lname, lc, ls, lmat in (
        ("PanelLower", (0.0, 0.43, 0.48), (0.045, 0.70, 0.82), wood_floor_mat),
        ("Stile_S", (0.0, 0.055, 1.02), (0.06, 0.11, 2.04), wood_trim_mat),
        ("Stile_N", (0.0, 0.805, 1.02), (0.06, 0.11, 2.04), wood_trim_mat),
        ("Rail_Bottom", (0.0, 0.43, 0.07), (0.06, 0.86, 0.14), wood_trim_mat),
        ("Rail_Mid", (0.0, 0.43, 0.96), (0.06, 0.86, 0.14), wood_trim_mat),
        ("Rail_Top", (0.0, 0.43, 1.98), (0.06, 0.86, 0.12), wood_trim_mat),
        ("DoorMullion_V", (0.0, 0.43, 1.475), (0.045, 0.035, 0.89), wood_trim_mat),
        ("DoorMullion_H", (0.0, 0.43, 1.475), (0.045, 0.64, 0.035), wood_trim_mat),
    ):
        _add_box_mesh(
            stage, f"/World/Cabin/HumanDoorLeaf/{lname}", lc, ls, lmat,
            uv_per_meter=0.75, collide=False, jitter_seed=hash(lname) & 0xFFFF,
        )
    door_glass = _add_box_mesh(
        stage, "/World/Cabin/HumanDoorLeaf/DoorGlass", (0.0, 0.43, 1.475), (0.015, 0.64, 0.89),
        glass_mat, collide=False,
    )
    door_glass.GetPrim().CreateAttribute("primvars:doNotCastShadows", Sdf.ValueTypeNames.Bool).Set(True)

    # Brass backplates & doorknobs (exterior +X and interior -X)
    for side_tag, sx_sign in (("Ext", 1.0), ("Int", -1.0)):
        _add_box_mesh(
            stage, f"/World/Cabin/HumanDoorLeaf/KnobPlate_{side_tag}",
            (sx_sign * 0.035, 0.76, 0.96), (0.012, 0.055, 0.16),
            brass_mat, collide=False,
        )
        knob = UsdGeom.Sphere.Define(stage, f"/World/Cabin/HumanDoorLeaf/Knob_{side_tag}")
        knob.CreateRadiusAttr(0.032)
        UsdGeom.Xformable(knob.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(sx_sign * 0.065, 0.76, 0.96))
        _bind_mat(knob.GetPrim(), brass_mat)

    # Z-axis RevoluteJoint hinge for the human door
    h_hinge = UsdPhysics.RevoluteJoint.Define(stage, "/World/Cabin/HumanDoorHinge")
    h_hinge.CreateBody0Rel().SetTargets([Sdf.Path("/World/Cabin/WallEast_South")])
    h_hinge.CreateBody1Rel().SetTargets([Sdf.Path("/World/Cabin/HumanDoorLeaf")])
    h_hinge.CreateAxisAttr(UsdGeom.Tokens.z)
    h_hinge.CreateLocalPos0Attr(Gf.Vec3f(-1.50, -1.70, 1.06))
    h_hinge.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 1.02))
    h_hinge.CreateLowerLimitAttr(-90.0)
    h_hinge.CreateUpperLimitAttr(90.0)
    h_drive = UsdPhysics.DriveAPI.Apply(h_hinge.GetPrim(), "angular")
    h_drive.CreateTypeAttr("force")
    h_drive.CreateStiffnessAttr(4.0)
    h_drive.CreateDampingAttr(1.2)
    h_drive.CreateTargetPositionAttr(0.0)

    # Pet-door frame
    for dname, dc, ds in (
        ("DoorTrim_T", (-1.40, 0.0, 0.68), (0.08, 0.74, 0.07)),
        ("DoorTrim_S", (-1.40, -0.33, 0.35), (0.08, 0.07, 0.66)),
        ("DoorTrim_N", (-1.40, 0.33, 0.35), (0.08, 0.07, 0.66)),
    ):
        _add_box_mesh(stage, f"/World/Cabin/{dname}", dc, ds, wood_trim_mat, uv_per_meter=0.6, collide=False, jitter_seed=hash(dname) & 0xFFFF)

    # Hinged Pet-Flap Door (dynamic rigid body hung on top Y-axis RevoluteJoint at z=0.64)
    flap = _add_box_mesh(stage, "/World/Cabin/PetDoorFlap", (-1.5, 0.0, 0.35), (0.035, 0.56, 0.58), wood_trim_mat, collide=True, uv_per_meter=0.75, jitter_seed=404)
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
        _bind_mat(g.GetPrim(), wood_siding_mat)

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
    light.CreateTreatAsPointAttr(True)
    light.CreateColorAttr(Gf.Vec3f(1.0, 0.56, 0.20))
    light.CreateIntensityAttr(26000.0)
    light.CreateSpecularAttr(0.45)
    light.CreateEnableColorTemperatureAttr(True)
    light.CreateColorTemperatureAttr(2000.0)
    light.GetPrim().CreateAttribute("visibleInPrimaryRay", Sdf.ValueTypeNames.Bool).Set(False)
    lxf = UsdGeom.Xformable(light.GetPrim())
    lxf.AddTranslateOp().Set(Gf.Vec3d(-4.72, 0.0, 0.48))

    # Glowing airborne hearth embers inside firebox
    ember_mat = create_pbr_material(stage, "/World/Looks/HearthEmber", base_color=(1.0, 0.35, 0.05), roughness=0.4, emissive=(10.0, 2.8, 0.2))
    for ei, (ex, ey, ez) in enumerate(((-4.78, -0.14, 0.58), (-4.88, 0.16, 0.72), (-4.80, 0.05, 0.84), (-4.92, -0.06, 0.66))):
        em = UsdGeom.Sphere.Define(stage, f"/World/Cabin/Hearth/Ember_{ei}")
        em.CreateRadiusAttr(0.016)
        UsdGeom.Xformable(em.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(ex, ey, ez))
        _bind_mat(em.GetPrim(), ember_mat)

    # Cozy interior sleeping nest basket near hearth + window lookout perch & ramp
    basket_src = PROPS_DIR / "wicker_basket_01.usdc"
    if basket_src.exists():
        bk = UsdGeom.Xform.Define(stage, "/World/Cabin/SleepingBasket")
        bk.GetPrim().GetReferences().AddReference(str(basket_src))
        bxf = UsdGeom.Xformable(bk.GetPrim())
        bxf.AddTranslateOp().Set(Gf.Vec3d(-4.05, 0.95, 0.04))
        bxf.AddRotateZOp().Set(24.0)
        bxf.AddScaleOp().Set(Gf.Vec3f(1.25, 1.25, 1.15))

    _add_box_mesh(stage, "/World/Cabin/WindowPerch", (-1.78, 1.40, 0.72), (0.42, 1.18, 0.05), wood_floor_mat, uv_per_meter=0.7, jitter_seed=601)
    _add_box_mesh(stage, "/World/Cabin/PerchBracket_S", (-1.72, 0.92, 0.56), (0.30, 0.06, 0.28), wood_trim_mat, uv_per_meter=0.7, jitter_seed=602)
    _add_box_mesh(stage, "/World/Cabin/PerchBracket_N", (-1.72, 1.88, 0.56), (0.30, 0.06, 0.28), wood_trim_mat, uv_per_meter=0.7, jitter_seed=603)

    # Sunny south window interior lookout perch
    _add_box_mesh(stage, "/World/Cabin/SouthWindowPerch", (-3.50, -2.20, 0.72), (1.96, 0.36, 0.05), wood_floor_mat, uv_per_meter=0.7, jitter_seed=604)
    _add_box_mesh(stage, "/World/Cabin/SouthPerchBracket_W", (-4.18, -2.24, 0.56), (0.06, 0.28, 0.28), wood_trim_mat, uv_per_meter=0.7, jitter_seed=605)
    _add_box_mesh(stage, "/World/Cabin/SouthPerchBracket_E", (-2.82, -2.24, 0.56), (0.06, 0.28, 0.28), wood_trim_mat, uv_per_meter=0.7, jitter_seed=606)

    # Porch Lantern mounted between Human Door and Pet Door (glows warmly at dusk/night)
    UsdGeom.Xform.Define(stage, "/World/Cabin/PorchLantern")
    l_src = PROPS_DIR / "wooden_lantern_01.usdc"
    if l_src.exists():
        lm = UsdGeom.Xform.Define(stage, "/World/Cabin/PorchLantern/Model")
        lm.GetPrim().GetReferences().AddReference(str(l_src))
        lmxf = UsdGeom.Xformable(lm.GetPrim())
        lmxf.AddTranslateOp().Set(Gf.Vec3d(-1.26, -0.56, 1.32))
        lmxf.AddRotateZOp().Set(20.0)
        lmxf.AddScaleOp().Set(Gf.Vec3f(1.15, 1.15, 1.15))
    ll = UsdLux.SphereLight.Define(stage, "/World/Cabin/PorchLantern/LanternLight")
    ll.CreateRadiusAttr(0.08)
    ll.CreateColorAttr(Gf.Vec3f(1.0, 0.68, 0.30))
    ll.CreateIntensityAttr(400.0)
    ll.CreateEnableColorTemperatureAttr(True)
    ll.CreateColorTemperatureAttr(2200.0)
    UsdGeom.Xformable(ll.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(-1.08, -0.56, 1.44))

    # Daytime natural-light sky-bounce RectLights tucked above window lintels (z=2.46)
    UsdGeom.Xform.Define(stage, "/World/Cabin/DaylightFill")
    fill_specs = (
        ("SouthFill", Gf.Vec3d(-3.50, -1.95, 2.46), Gf.Vec3d(-3.50, 0.20, 0.20), 1.75, 0.80, 4200.0),
        ("NorthFill", Gf.Vec3d(-3.50, 1.95, 2.46), Gf.Vec3d(-3.50, -0.20, 0.20), 1.75, 0.80, 3200.0),
        ("EastFill", Gf.Vec3d(-1.95, 1.25, 2.46), Gf.Vec3d(-3.80, 0.20, 0.20), 1.00, 0.80, 3000.0),
    )
    for fname, fpos, ftgt, fw, fh, fint in fill_specs:
        rl = UsdLux.RectLight.Define(stage, f"/World/Cabin/DaylightFill/{fname}")
        rl.CreateWidthAttr(fw)
        rl.CreateHeightAttr(fh)
        rl.CreateIntensityAttr(fint)
        rl.CreateSpecularAttr(0.0)
        rl.CreateColorAttr(Gf.Vec3f(1.0, 0.97, 0.90))
        rl.GetPrim().CreateAttribute("visibleInPrimaryRay", Sdf.ValueTypeNames.Bool).Set(False)
        rxf = UsdGeom.Xformable(rl.GetPrim())
        rxf.AddTranslateOp().Set(fpos)
        rxf.AddOrientOp().Set(_look_at_quat(fpos, ftgt))


def _build_fence(stage: Usd.Stage, fence_mat: UsdShade.Material, post_mat: UsdShade.Material) -> None:
    """Staggered weathered-wood perimeter fence with dark timber posts every ~1.85 m."""
    UsdGeom.Xform.Define(stage, "/World/Environment/Fence")
    h = 1.35
    span = 14.8
    n_bays = 8
    bay_len = span / n_bays
    sides = (
        ("North", (0.0, 7.35), True),
        ("South", (0.0, -7.35), True),
        ("East", (7.35, 0.0), False),
        ("West", (-7.35, 0.0), False),
    )
    for sname, (ox, oy), along_x in sides:
        # Timber fence posts at each bay junction
        for p_i in range(n_bays + 1):
            offset = -span * 0.5 + p_i * bay_len
            px, py = (offset, oy) if along_x else (ox, offset)
            _add_box_mesh(
                stage,
                f"/World/Environment/Fence/Post_{sname}_{p_i}",
                (px, py, (h + 0.10) * 0.5),
                (0.18, 0.18, h + 0.10),
                post_mat,
                uv_per_meter=0.55,
                jitter_seed=500 + p_i * 7,
            )
        # Top & bottom horizontal rails + staggered weathered infill panels
        for b_i in range(n_bays):
            mid = -span * 0.5 + (b_i + 0.5) * bay_len
            cx, cy = (mid, oy) if along_x else (ox, mid)
            psize = (bay_len - 0.14, 0.09, h - 0.08) if along_x else (0.09, bay_len - 0.14, h - 0.08)
            _add_box_mesh(
                stage,
                f"/World/Environment/Fence/Panel_{sname}_{b_i}",
                (cx, cy, h * 0.5),
                psize,
                fence_mat,
                uv_per_meter=0.44,
                uv_rotate_90=(b_i % 2 == 1),
                jitter_seed=700 + b_i * 13 + (hash(sname) & 0xFF),
            )
            rsize = (bay_len - 0.06, 0.15, 0.09) if along_x else (0.15, bay_len - 0.06, 0.09)
            _add_box_mesh(
                stage,
                f"/World/Environment/Fence/RailTop_{sname}_{b_i}",
                (cx, cy, h - 0.05),
                rsize,
                post_mat,
                uv_per_meter=0.5,
                uv_rotate_90=True,
                collide=False,
                jitter_seed=900 + b_i * 11,
            )


def _build_trees_and_props(
    stage: Usd.Stage,
    bark_mat: UsdShade.Material,
    moss_mat: UsdShade.Material,
    gum_mat: UsdShade.Material,
) -> None:
    UsdGeom.Xform.Define(stage, "/World/Trees")
    bough_a = PROPS_DIR / "canopy_bough_a.usdc"
    bough_b = PROPS_DIR / "canopy_bough_b.usdc"
    bush_04 = PROPS_DIR / "shrub_single_04.usdc"

    tree_specs = [
        (1.3, 3.3, 1.00),
        (-0.4, -4.1, 0.92),
        (5.2, -2.7, 0.88),
    ]
    for i, (tx, ty, sc) in enumerate(tree_specs):
        tz = _terrain_height(tx, ty) - 0.05
        tpath = f"/World/Trees/Tree_{i}"
        UsdGeom.Xform.Define(stage, tpath)
        r0_t = 0.28 * sc
        r1_t = 0.16 * sc
        h_t = 3.2 * sc
        _add_tapered_limb(
            stage,
            f"{tpath}/Trunk",
            (tx, ty, tz),
            (tx + 0.12 * sc, ty - 0.08 * sc, tz + h_t),
            r0_t,
            r1_t,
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

        # 3 translucent amber bark gum exudate patches per tree (9 total; marmosets are gummivores!)
        for g_idx, (gh_frac, az_deg) in enumerate(((0.62, -140.0), (1.08, -70.0), (1.52, 20.0))):
            gh = gh_frac * sc
            frac = min(1.0, max(0.0, gh / h_t))
            cx_g = tx + 0.12 * sc * frac
            cy_g = ty - 0.08 * sc * frac
            cz_g = tz + gh
            r_h = r0_t + (r1_t - r0_t) * frac
            az = math.radians(az_deg + i * 32.0)
            gx = cx_g + math.cos(az) * (r_h - 0.004)
            gy = cy_g + math.sin(az) * (r_h - 0.004)
            gp = UsdGeom.Xform.Define(stage, f"{tpath}/GumPatch_{g_idx}")
            gprim = gp.GetPrim()
            gprim.CreateAttribute("holofield:gumPatch", Sdf.ValueTypeNames.Bool).Set(True)
            gprim.CreateAttribute("holofield:gumPos", Sdf.ValueTypeNames.Float3).Set(Gf.Vec3f(gx, gy, cz_g))
            gxf = UsdGeom.Xformable(gprim)
            gxf.AddTranslateOp().Set(Gf.Vec3d(gx, gy, cz_g))
            gxf.AddRotateZOp().Set(math.degrees(az))
            for b_i, (boff, bscale) in enumerate((
                ((0.0, 0.0, 0.0), (0.022, 0.034, 0.052)),
                ((0.004, 0.026, -0.044), (0.014, 0.018, 0.032)),
                ((0.002, -0.024, 0.030), (0.013, 0.019, 0.026)),
            )):
                bead = UsdGeom.Sphere.Define(stage, f"{tpath}/GumPatch_{g_idx}/Bead_{b_i}")
                bead.CreateRadiusAttr(1.0)
                bxf = UsdGeom.Xformable(bead.GetPrim())
                bxf.AddTranslateOp().Set(Gf.Vec3d(*boff))
                bxf.AddScaleOp().Set(Gf.Vec3f(*bscale))
                _bind_mat(bead.GetPrim(), gum_mat)

        # 3 forked climbable branches with explicit Capsule colliders + instanced CC0 leafy boughs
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
            # Layered instanced foliage boughs at each branch tip (zero sphere blobs!)
            for bi, (src_p, off, yaw_d, tilt_x, tilt_y, bsc) in enumerate((
                (bough_a, (0.04 * sc, 0.04 * sc, 0.14 * sc), (i * 97 + j * 131) % 360, 10.0 * (1 if j % 2 == 0 else -1), 8.0, 1.42 * sc),
                (bough_b, (-0.12 * sc, -0.08 * sc, 0.24 * sc), (i * 63 + j * 119 + 45) % 360, 72.0, -10.0, 0.72 * sc),
            )):
                if not src_p.exists():
                    continue
                bp = UsdGeom.Xform.Define(stage, f"{tpath}/CanopyBough_{j}_{bi}")
                bprim = bp.GetPrim()
                bprim.GetReferences().AddReference(str(src_p))
                bprim.SetInstanceable(True)
                bxf = UsdGeom.Xformable(bprim)
                bxf.AddTranslateOp().Set(Gf.Vec3d(p1[0] + off[0], p1[1] + off[1], p1[2] + off[2]))
                bxf.AddRotateZOp().Set(float(yaw_d))
                bxf.AddRotateXOp().Set(float(tilt_x))
                bxf.AddRotateYOp().Set(float(tilt_y))
                bxf.AddScaleOp().Set(Gf.Vec3f(bsc, bsc, bsc))

        # 3 layered instanced crown foliage boughs per tree
        for ci, (src_p, off, yaw_d, tilt_x, bsc) in enumerate((
            (bough_a, (0.0, 0.0, 3.10 * sc), (i * 75) % 360, 8.0, 1.55 * sc),
            (bough_b, (0.28 * sc, 0.16 * sc, 3.30 * sc), (i * 75 + 120) % 360, 68.0, 0.78 * sc),
            (bough_a, (-0.26 * sc, -0.18 * sc, 3.40 * sc), (i * 75 + 240) % 360, -12.0, 1.40 * sc),
        )):
            if not src_p.exists():
                continue
            cp = UsdGeom.Xform.Define(stage, f"{tpath}/CanopyCrown_{ci}")
            cprim = cp.GetPrim()
            cprim.GetReferences().AddReference(str(src_p))
            cprim.SetInstanceable(True)
            cxf = UsdGeom.Xformable(cprim)
            cxf.AddTranslateOp().Set(Gf.Vec3d(tx + 0.12 * sc + off[0], ty - 0.08 * sc + off[1], tz + off[2]))
            cxf.AddRotateZOp().Set(float(yaw_d))
            cxf.AddRotateXOp().Set(float(tilt_x))
            cxf.AddScaleOp().Set(Gf.Vec3f(bsc, bsc, bsc))

    # Converted CC0 props (stump, shrubs, mossy boulders)
    UsdGeom.Xform.Define(stage, "/World/Props")
    prop_placements = [
        ("Stump_0", "tree_stump_01.usdc", (0.55, 2.05, _terrain_height(0.55, 2.05)), 1.0, 20.0),
        ("Shrub_0", "shrub_01.usdc", (1.65, 1.55, _terrain_height(1.65, 1.55)), 1.15, 0.0),
        ("Shrub_1", "shrub_01.usdc", (-0.85, -2.95, _terrain_height(-0.85, -2.95)), 1.05, 65.0),
        ("Shrub_2", "shrub_01.usdc", (5.55, 2.25, _terrain_height(5.55, 2.25)), 1.10, 140.0),
        ("Rocks_0", "rock_moss_set_01.usdc", (4.55, -1.95, _terrain_height(4.55, -1.95)), 0.55, 15.0),
        ("Rocks_1", "rock_moss_set_01.usdc", (4.85, 3.85, _terrain_height(4.85, 3.85)), 0.65, 110.0),
        ("Bucket_0", "wooden_bucket_01.usdc", (-0.65, -1.96, 0.03), 1.0, 35.0),
        ("Branch_0", "dry_branches_medium_01.usdc", (2.15, -2.55, _terrain_height(2.15, -2.55)), 1.15, 22.0),
        ("Branch_1", "dry_branches_medium_01.usdc", (-2.15, 3.45, _terrain_height(-2.15, 3.45)), 1.05, 118.0),
        ("Branch_2", "dry_branches_medium_01.usdc", (4.75, 0.85, _terrain_height(4.75, 0.85)), 0.95, 210.0),
        # Lush woodland ferns around cabin, trees & stream
        ("Fern_0", "fern_02.usdc", (-1.10, -2.72, _terrain_height(-1.10, -2.72)), 1.2, 15.0),
        ("Fern_1", "fern_02.usdc", (0.75, 2.75, _terrain_height(0.75, 2.75)), 1.1, 80.0),
        ("Fern_2", "fern_02.usdc", (2.25, 2.15, _terrain_height(2.25, 2.15)), 1.25, 145.0),
        ("Fern_3", "fern_02.usdc", (-0.25, -3.35, _terrain_height(-0.25, -3.35)), 1.15, 210.0),
        ("Fern_4", "fern_02.usdc", (2.95, 0.65, _terrain_height(2.95, 0.65)), 1.05, 55.0),
        ("Fern_5", "fern_02.usdc", (2.85, -1.65, _terrain_height(2.85, -1.65)), 1.2, 190.0),
        ("Fern_6", "fern_02.usdc", (-1.05, 2.78, _terrain_height(-1.05, 2.78)), 1.15, 295.0),
        ("Fern_7", "fern_02.usdc", (4.95, 2.15, _terrain_height(4.95, 2.15)), 1.25, 120.0),
        # Grass tufts breaking up terrain horizon
        ("Grass_0", "grass_medium_01.usdc", (-0.35, 1.85, _terrain_height(-0.35, 1.85)), 1.2, 10.0),
        ("Grass_1", "grass_medium_01.usdc", (1.85, -0.65, _terrain_height(1.85, -0.65)), 1.1, 45.0),
        ("Grass_2", "grass_medium_01.usdc", (2.45, 1.35, _terrain_height(2.45, 1.35)), 1.25, 95.0),
        ("Grass_3", "grass_medium_01.usdc", (-2.65, -2.95, _terrain_height(-2.65, -2.95)), 1.15, 130.0),
        ("Grass_4", "grass_medium_01.usdc", (-4.15, -3.10, _terrain_height(-4.15, -3.10)), 1.2, 200.0),
        ("Grass_5", "grass_medium_01.usdc", (0.85, -2.25, _terrain_height(0.85, -2.25)), 1.15, 260.0),
        ("Grass_6", "grass_medium_01.usdc", (3.15, 2.95, _terrain_height(3.15, 2.95)), 1.2, 310.0),
        ("Grass_7", "grass_medium_01.usdc", (4.65, -0.35, _terrain_height(4.65, -0.35)), 1.15, 70.0),
        ("Grass_8", "grass_medium_01.usdc", (-1.85, 3.05, _terrain_height(-1.85, 3.05)), 1.25, 165.0),
        ("Grass_9", "grass_medium_01.usdc", (1.15, 3.95, _terrain_height(1.15, 3.95)), 1.2, 225.0),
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

    # 3 instanced lush tropical understory bushes near stream edge & fence corners
    if bush_04.exists():
        for b_idx, (bx, by, bsc, byaw) in enumerate((
            (2.65, 2.55, 1.15, 25.0),
            (4.85, -0.95, 1.10, 140.0),
            (-2.55, 3.35, 1.20, 75.0),
        )):
            bp = UsdGeom.Xform.Define(stage, f"/World/Props/TropBush_{b_idx}")
            bprim = bp.GetPrim()
            bprim.GetReferences().AddReference(str(bush_04))
            bprim.SetInstanceable(True)
            bxf = UsdGeom.Xformable(bprim)
            bxf.AddTranslateOp().Set(Gf.Vec3d(bx, by, _terrain_height(bx, by)))
            bxf.AddRotateZOp().Set(float(byaw))
            bxf.AddScaleOp().Set(Gf.Vec3f(bsc, bsc, bsc))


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
    sun.CreateAngleAttr(1.6)  # soft natural ray-traced shadow penumbra
    sun.CreateColorAttr(Gf.Vec3f(1.0, 0.96, 0.88))
    sxf = UsdGeom.Xformable(sun.GetPrim())
    sxf.AddRotateXOp().Set(48.0)
    sxf.AddRotateZOp().Set(35.0)

    moon = UsdLux.DistantLight.Define(stage, "/World/Sky/MoonLight")
    moon.CreateIntensityAttr(180.0)
    moon.CreateAngleAttr(1.2)
    moon.CreateColorAttr(Gf.Vec3f(0.68, 0.78, 1.0))
    mxf = UsdGeom.Xformable(moon.GetPrim())
    mxf.AddRotateXOp().Set(-48.0)
    mxf.AddRotateZOp().Set(215.0)

    # Roof-occluded 3D precipitation point cloud (rain/snow, hidden when clear)
    precip_mat = create_pbr_material(
        stage, "/World/Looks/PrecipMat",
        base_color=(0.82, 0.88, 0.96), roughness=0.15, opacity=0.65, emissive=(0.35, 0.42, 0.55),
    )
    pp = UsdGeom.Points.Define(stage, "/World/Sky/PrecipPoints")
    pp.CreatePointsAttr([])
    pp.CreateWidthsAttr([])
    _bind_mat(pp.GetPrim(), precip_mat)
    UsdGeom.Imageable(pp.GetPrim()).MakeInvisible()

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

        # Stereo eye cameras (aligned with canonical eye_L/eye_R facing +Y local, ~100 deg H-FOV!)
        for side, ex in (("L", -0.018), ("R", 0.018)):
            cam = UsdGeom.Camera.Define(stage, f"/World/Troop/{name}/eye_{side}_cam")
            cam.CreateFocalLengthAttr(8.8)
            cam.CreateHorizontalApertureAttr(20.955)
            cam.CreateVerticalApertureAttr(20.955)
            cam.CreateFStopAttr(0.0)
            cam.CreateClippingRangeAttr(Gf.Vec2f(0.04, 80.0))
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
        ao_path=tex / "forest_floor" / "forest_floor_ao_2k.jpg",
        base_color=(0.24, 0.30, 0.16), roughness=0.90, outdoor_wettable=True,
    )
    mat_wood_in = create_pbr_material(
        stage, "/World/Looks/CabinWoodIndoor",
        albedo_path=tex / "plank_flooring_02" / "plank_flooring_02_diff_2k.jpg",
        rough_path=tex / "plank_flooring_02" / "plank_flooring_02_rough_2k.jpg",
        normal_path=tex / "plank_flooring_02" / "plank_flooring_02_nor_gl_2k.jpg",
        ao_path=tex / "plank_flooring_02" / "plank_flooring_02_ao_2k.jpg",
        base_color=(0.45, 0.30, 0.17), roughness=0.68, outdoor_wettable=False,
    )
    mat_wood_siding = create_pbr_material(
        stage, "/World/Looks/CabinWoodSiding",
        albedo_path=tex / "weathered_brown_planks" / "weathered_brown_planks_diff_2k.jpg",
        rough_path=tex / "weathered_brown_planks" / "weathered_brown_planks_rough_2k.jpg",
        normal_path=tex / "weathered_brown_planks" / "weathered_brown_planks_nor_gl_2k.jpg",
        ao_path=tex / "weathered_brown_planks" / "weathered_brown_planks_ao_2k.jpg",
        base_color=(0.36, 0.23, 0.14), roughness=0.82, outdoor_wettable=True,
    )
    mat_wood_trim = create_pbr_material(
        stage, "/World/Looks/CabinWoodTrim",
        albedo_path=tex / "dark_wooden_planks" / "dark_wooden_planks_diff_2k.jpg",
        rough_path=tex / "dark_wooden_planks" / "dark_wooden_planks_rough_2k.jpg",
        normal_path=tex / "dark_wooden_planks" / "dark_wooden_planks_nor_gl_2k.jpg",
        ao_path=tex / "dark_wooden_planks" / "dark_wooden_planks_ao_2k.jpg",
        base_color=(0.24, 0.15, 0.09), roughness=0.78, outdoor_wettable=True,
    )
    mat_fence = create_pbr_material(
        stage, "/World/Looks/PerimeterFenceWood",
        albedo_path=tex / "wood_planks_grey" / "wood_planks_grey_diff_2k.jpg",
        rough_path=tex / "wood_planks_grey" / "wood_planks_grey_rough_2k.jpg",
        normal_path=tex / "wood_planks_grey" / "wood_planks_grey_nor_gl_2k.jpg",
        ao_path=tex / "wood_planks_grey" / "wood_planks_grey_ao_2k.jpg",
        base_color=(0.38, 0.35, 0.31), roughness=0.88, outdoor_wettable=True,
    )
    mat_stone = create_pbr_material(
        stage, "/World/Looks/HearthStone",
        albedo_path=tex / "mossy_stone_wall" / "mossy_stone_wall_diff_2k.jpg",
        rough_path=tex / "mossy_stone_wall" / "mossy_stone_wall_rough_2k.jpg",
        normal_path=tex / "mossy_stone_wall" / "mossy_stone_wall_nor_gl_2k.jpg",
        ao_path=tex / "mossy_stone_wall" / "mossy_stone_wall_ao_2k.jpg",
        base_color=(0.34, 0.33, 0.31), roughness=0.86, outdoor_wettable=False,
    )
    mat_bark = create_pbr_material(
        stage, "/World/Looks/TreeBark",
        albedo_path=tex / "bark_brown_01" / "bark_brown_01_diff_2k.jpg",
        rough_path=tex / "bark_brown_01" / "bark_brown_01_rough_2k.jpg",
        normal_path=tex / "bark_brown_01" / "bark_brown_01_nor_gl_2k.jpg",
        ao_path=tex / "bark_brown_01" / "bark_brown_01_ao_2k.jpg",
        base_color=(0.28, 0.20, 0.13), roughness=0.92, outdoor_wettable=True,
    )
    mat_moss = create_pbr_material(
        stage, "/World/Looks/TreeMoss",
        albedo_path=tex / "Moss002" / "Moss002_2K-JPG_Color.jpg",
        rough_path=tex / "Moss002" / "Moss002_2K-JPG_Roughness.jpg",
        normal_path=tex / "Moss002" / "Moss002_2K-JPG_NormalGL.jpg",
        ao_path=tex / "Moss002" / "Moss002_2K-JPG_AmbientOcclusion.jpg",
        base_color=(0.18, 0.34, 0.12), roughness=0.95, outdoor_wettable=True,
    )
    mat_pebbles = create_pbr_material(
        stage, "/World/Looks/StreamPebbles",
        albedo_path=tex / "river_small_rocks" / "river_small_rocks_diff_2k.jpg",
        rough_path=tex / "river_small_rocks" / "river_small_rocks_rough_2k.jpg",
        normal_path=tex / "river_small_rocks" / "river_small_rocks_nor_gl_2k.jpg",
        ao_path=tex / "river_small_rocks" / "river_small_rocks_ao_2k.jpg",
        base_color=(0.30, 0.30, 0.28), roughness=0.42, outdoor_wettable=True,
    )
    mat_roof = create_pbr_material(
        stage, "/World/Looks/CabinRoof",
        albedo_path=tex / "roof_slates_02" / "roof_slates_02_diff_2k.jpg",
        rough_path=tex / "roof_slates_02" / "roof_slates_02_rough_2k.jpg",
        normal_path=tex / "roof_slates_02" / "roof_slates_02_nor_gl_2k.jpg",
        ao_path=tex / "roof_slates_02" / "roof_slates_02_ao_2k.jpg",
        base_color=(0.18, 0.19, 0.21), roughness=0.72, outdoor_wettable=True,
    )
    mat_water = create_pbr_material(
        stage, "/World/Looks/StreamWater",
        normal_path=tex / "Rock030" / "Rock030_2K-JPG_NormalGL.jpg",
        base_color=(0.05, 0.24, 0.30), roughness=0.03, clearcoat=1.0, clearcoat_roughness=0.02,
        opacity=0.52, ior=1.333, uv_scale=(4.5, 14.0),
    )
    mat_glass = create_pbr_material(
        stage, "/World/Looks/CabinGlass",
        base_color=(0.82, 0.90, 0.95), roughness=0.03, clearcoat=1.0, clearcoat_roughness=0.02,
        opacity=0.12, ior=1.52,
    )
    mat_brass = create_pbr_material(
        stage, "/World/Looks/BrassHardware",
        base_color=(0.82, 0.66, 0.28), roughness=0.22, metallic=0.90,
    )
    mat_fire = create_pbr_material(
        stage, "/World/Looks/HearthFire", base_color=(1.0, 0.48, 0.10), roughness=0.40, emissive=(6.5, 2.2, 0.35)
    )
    mat_leaf = create_pbr_material(
        stage, "/World/Looks/TreeCanopy",
        albedo_path=tex / "Moss002" / "Moss002_2K-JPG_Color.jpg",
        rough_path=tex / "Moss002" / "Moss002_2K-JPG_Roughness.jpg",
        normal_path=tex / "Moss002" / "Moss002_2K-JPG_NormalGL.jpg",
        ao_path=tex / "Moss002" / "Moss002_2K-JPG_AmbientOcclusion.jpg",
        base_color=(0.14, 0.29, 0.10), roughness=0.82, uv_scale=(3.5, 3.5), outdoor_wettable=True,
    )

    mat_gum = create_pbr_material(
        stage, "/World/Looks/AmberTreeGum",
        base_color=(0.76, 0.36, 0.05), roughness=0.08, clearcoat=1.0, clearcoat_roughness=0.03,
        opacity=0.72, ior=1.54,
    )

    UsdGeom.Xform.Define(stage, "/World/Environment")
    _build_terrain(stage, mat_forest)
    _build_stream(stage, mat_pebbles, mat_water)
    _build_fence(stage, mat_fence, mat_wood_trim)
    _build_cabin(stage, mat_wood_in, mat_wood_siding, mat_wood_trim, mat_stone, mat_glass, mat_fire, mat_roof, mat_brass)
    _build_trees_and_props(stage, mat_bark, mat_moss, mat_gum)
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
