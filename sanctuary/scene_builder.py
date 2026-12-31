#!/usr/bin/env python3
"""OpenUSD `15m x 15m` indoor/outdoor primate Sanctuary builder (Wave A / v0.4.0).

Pure `pxr.Usd` — runs identically in `.venv-sanctuary` and `.venv-isaac`.
References CC0/MIT-0/Public Domain textures, HDRIs, NASA moon/stars, procedural
composite maps (`sanctuary/procedural_textures.py`), split hardware-instanced
Poly Haven `.usdc` props, and the canonical rigged troop (`Momo, Pip, Kiki, Luna`)
+ `Caregiver` `.usdc` files cleanly by path (so Astra's hero upgrades hot-swap
automatically without changing this builder).

Usage:
    .venv-sanctuary/bin/python sanctuary/scene_builder.py --out assets/generated/sanctuary_world.usdc
"""
from __future__ import annotations

import argparse
import hashlib
import math
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

from sanctuary.cabin_surfaces import board_faces, sisal_rope, stopper
from sanctuary.procedural_textures import bake_all

REPO_ROOT = Path(__file__).resolve().parent.parent
DL_DIR = REPO_ROOT / "assets" / "downloaded"
GEN_DIR = REPO_ROOT / "assets" / "generated"
PROPS_DIR = GEN_DIR / "props"
GEN_TEX_DIR = GEN_DIR / "textures"

# 4 cozy individual wicker sleeping beds (one per marmoset: Momo, Pip, Kiki, Luna).
# Preserves original /World/Cabin/SleepingBasket + NestCushion at index 0.
CABIN_SLEEPING_BEDS: tuple[tuple[str, str, float, float, float, tuple[float, float, float]], ...] = (
    ("SleepingBasket",   "NestCushion",   -4.05,  0.95,  24.0, (0.66, 0.58, 0.46)),  # oatmeal linen (original)
    ("SleepingBasket_1", "NestCushion_1", -3.55,  1.28, -14.0, (0.70, 0.63, 0.52)),  # warm cream linen
    ("SleepingBasket_2", "NestCushion_2", -4.05, -1.12, -28.0, (0.60, 0.58, 0.47)),  # soft sage-oat linen
    ("SleepingBasket_3", "NestCushion_3", -3.45, -1.22,  16.0, (0.68, 0.56, 0.43)),  # warm sand linen
)


def _stream_x(y: float) -> float:
    return 3.6 + 0.55 * math.sin(0.45 * y)


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - edge0) / max(edge1 - edge0, 1e-6)))
    return t * t * (3.0 - 2.0 * t)


def _terrain_height(x: float, y: float) -> float:
    # C1 smoothstep blend around flat cabin+porch pad ([-5.7, -0.3] x [-2.7, 2.7])
    dx_pad = max(0.0, max(-5.7 - x, x - (-0.3)))
    dy_pad = max(0.0, max(-2.7 - y, y - 2.7))
    pad_mask = _smoothstep(0.0, 0.65, math.hypot(dx_pad, dy_pad))

    # Deepened channel along the meandering stream so StreamBed pebbles are 100% unburied!
    ds = abs(x - _stream_x(y))
    stream_cut = -0.34 * math.exp(-(ds * ds) / 0.52)
    bank_mask = _smoothstep(0.65, 1.55, ds)

    # Gentle natural woodland undulation outside cabin pad & stream banks
    undul = pad_mask * bank_mask * (
        0.055 * math.sin(0.52 * x) * math.cos(0.46 * y)
        + 0.028 * math.sin(0.88 * (x - y))
    )
    return pad_mask * stream_cut + undul


def create_pbr_material(
    stage: Usd.Stage,
    mat_path: str,
    *,
    albedo_path: Path | None = None,
    rough_path: Path | None = None,
    normal_path: Path | None = None,
    ao_path: Path | None = None,
    opacity_path: Path | None = None,
    opacity_threshold: float | None = None,
    base_color: tuple[float, float, float] = (0.5, 0.5, 0.5),
    albedo_scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
    roughness: float = 0.78,
    rough_scale: float = 1.0,
    rough_bias: float = 0.0,
    metallic: float = 0.0,
    clearcoat: float = 0.0,
    clearcoat_roughness: float = 0.04,
    opacity: float = 1.0,
    ior: float = 1.5,
    emissive: tuple[float, float, float] | None = None,
    uv_scale: tuple[float, float] = (1.0, 1.0),
    outdoor_wettable: bool = False,
    wrap_mode: str = "repeat",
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
    if opacity_threshold is not None:
        pbr.CreateInput("opacityThreshold", Sdf.ValueTypeNames.Float).Set(float(opacity_threshold))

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
        tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set(wrap_mode)
        tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set(wrap_mode)
        tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set(colorspace)
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(uv_out)
        return tex

    if albedo_path is not None and albedo_path.exists():
        tex = _wire_tex("AlbedoTex", albedo_path, "sRGB")
        tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(
            Gf.Vec4f(albedo_scale[0], albedo_scale[1], albedo_scale[2], 1.0)
        )
        pbr.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
            tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        )
        if opacity_path == albedo_path:
            pbr.CreateInput("opacity", Sdf.ValueTypeNames.Float).ConnectToSource(
                tex.CreateOutput("a", Sdf.ValueTypeNames.Float)
            )
    if opacity_path is not None and opacity_path.exists() and opacity_path != albedo_path:
        otex = _wire_tex("OpacityTex", opacity_path, "raw")
        pbr.CreateInput("opacity", Sdf.ValueTypeNames.Float).ConnectToSource(
            otex.CreateOutput("a", Sdf.ValueTypeNames.Float)
        )
    if rough_path is not None and rough_path.exists():
        tex = _wire_tex("RoughTex", rough_path, "raw")
        tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(
            Gf.Vec4f(rough_scale, rough_scale, rough_scale, 1.0)
        )
        if rough_bias != 0.0:
            tex.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(
                Gf.Vec4f(rough_bias, rough_bias, rough_bias, 0.0)
            )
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
        mat.GetPrim().CreateAttribute("holofield:baseAlbedoScale", Sdf.ValueTypeNames.Float3).Set(
            Gf.Vec3f(*albedo_scale)
        )
        mat.GetPrim().CreateAttribute("holofield:baseRoughScale", Sdf.ValueTypeNames.Float).Set(
            float(rough_scale)
        )
    return mat


def _bind_mat(prim: Usd.Prim, mat: UsdShade.Material) -> None:
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)


def _no_shadow(prim: Usd.Prim) -> None:
    prim.CreateAttribute("primvars:doNotCastShadows", Sdf.ValueTypeNames.Bool).Set(True)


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
    board_seed: int | None = None,
    world_uv: bool = False,
    no_shadow: bool = False,
) -> UsdGeom.Mesh:
    """Create a UV-mapped box Mesh with continuous `world_uv` or per-face variation."""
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
        (0, 3, 2, 1, size[0], size[1], "z"),  # bottom
        (4, 5, 6, 7, size[0], size[1], "z"),  # top
        (0, 1, 5, 4, size[0], size[2], "y"),  # south (-Y)
        (2, 3, 7, 6, size[0], size[2], "y"),  # north (+Y)
        (1, 2, 6, 5, size[1], size[2], "x"),  # east (+X)
        (3, 0, 4, 7, size[1], size[2], "x"),  # west (-X)
    ]
    pts: list[Gf.Vec3f] = []
    counts: list[int] = []
    indices: list[int] = []
    uvs: list[Gf.Vec2f] = []
    for f_idx, (a, b, c, d, su, sv, norm_ax) in enumerate(faces):
        if f_idx == 1 and board_seed is not None:
            for quad, texcoords in board_faces(center, size, board_seed):
                counts.append(4)
                indices.extend(range(len(pts), len(pts) + 4))
                pts.extend(quad)
                uvs.extend(Gf.Vec2f(*st) for st in texcoords)
            continue
        base = len(pts)
        f_verts = [corners[v_idx] for v_idx in (a, b, c, d)]
        for v in f_verts:
            pts.append(Gf.Vec3f(*v))
        counts.append(4)
        indices.extend([base, base + 1, base + 2, base + 3])

        if world_uv:
            for vx, vy, vz in f_verts:
                if norm_ax == "x":
                    u, v = vy * uv_per_meter, vz * uv_per_meter
                elif norm_ax == "y":
                    u, v = vx * uv_per_meter, vz * uv_per_meter
                else:
                    u, v = vx * uv_per_meter, vy * uv_per_meter
                if uv_rotate_90:
                    u, v = v, u
                uvs.append(Gf.Vec2f(u + uv_offset[0], v + uv_offset[1]))
            continue

        du, dv = uv_offset
        fu, fv = uv_flip_u, uv_flip_v
        scale_j = 1.0
        if jitter_seed is not None:
            digest = hashlib.blake2b(f"{path}:{jitter_seed}:{f_idx}".encode(), digest_size=8).digest()
            du += digest[0] / 255.0
            dv += digest[1] / 255.0
            fu = fu ^ bool(digest[2] & 1)
            fv = fv ^ bool(digest[3] & 1)
            scale_j = 0.90 + 0.20 * (digest[4] / 255.0)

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
    if no_shadow:
        _no_shadow(mesh.GetPrim())
    return mesh


def _add_prism_gable(
    stage: Usd.Stage,
    path: str,
    y_center: float,
    thickness: float,
    x0: float,
    x1: float,
    z_base: float,
    z_peak: float,
    mat: UsdShade.Material,
    *,
    uv_per_meter: float = 0.36,
) -> UsdGeom.Mesh:
    """Solid thick triangular gable prism with continuous world-space UVs."""
    xm = 0.5 * (x0 + x1)
    hy = thickness * 0.5
    p = [
        (x0, y_center - hy, z_base),
        (x1, y_center - hy, z_base),
        (xm, y_center - hy, z_peak),
        (x0, y_center + hy, z_base),
        (x1, y_center + hy, z_base),
        (xm, y_center + hy, z_peak),
    ]
    tris_quads = [
        (0, 1, 2),       # south face
        (4, 3, 5),       # north face
        (0, 2, 5, 3),    # west slope
        (1, 4, 5, 2),    # east slope
        (0, 3, 4, 1),    # bottom
    ]
    pts: list[Gf.Vec3f] = []
    counts: list[int] = []
    indices: list[int] = []
    uvs: list[Gf.Vec2f] = []
    for f in tris_quads:
        base = len(pts)
        counts.append(len(f))
        for k, vi in enumerate(f):
            vx, vy, vz = p[vi]
            pts.append(Gf.Vec3f(vx, vy, vz))
            indices.append(base + k)
            uvs.append(Gf.Vec2f(vx * uv_per_meter, vz * uv_per_meter))
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(pts)
    mesh.CreateFaceVertexCountsAttr(counts)
    mesh.CreateFaceVertexIndicesAttr(indices)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
    pv.Set(uvs)
    _bind_mat(mesh.GetPrim(), mat)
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
    segs: int = 4,
    bow: tuple[float, float, float] = (0.0, 0.0, 0.08),
    collider_path: str | None = None,
) -> UsdGeom.Mesh:
    """Slightly bowed multi-segment tapered branch mesh + optional Capsule collider."""
    a = Gf.Vec3f(*p0)
    b = Gf.Vec3f(*p1)
    axis = b - a
    length = max(float(axis.GetLength()), 1e-4)
    z = axis / length
    ref = Gf.Vec3f(0.0, 0.0, 1.0) if abs(z[2]) < 0.92 else Gf.Vec3f(1.0, 0.0, 0.0)
    u = (ref ^ z).GetNormalized()
    v = (z ^ u).GetNormalized()
    bow_v = Gf.Vec3f(*bow)

    pts: list[Gf.Vec3f] = []
    for s in range(segs + 1):
        t = s / segs
        ctr = a + axis * t + bow_v * (math.sin(math.pi * t) * length * 0.25)
        r = r0 + (r1 - r0) * t
        # Subtle collar flare at base of limb (t=0)
        if s == 0:
            r *= 1.18
        for k in range(sides):
            ang = 2.0 * math.pi * k / sides
            d = u * math.cos(ang) + v * math.sin(ang)
            pts.append(ctr + d * r)

    counts: list[int] = []
    indices: list[int] = []
    uvs: list[Gf.Vec2f] = []
    for s in range(segs):
        v0 = (s / segs) * length * 0.85
        v1 = ((s + 1) / segs) * length * 0.85
        row0 = s * sides
        row1 = (s + 1) * sides
        for k in range(sides):
            kn = (k + 1) % sides
            counts.append(4)
            indices.extend([row0 + k, row0 + kn, row1 + kn, row1 + k])
            u0 = k / sides
            u1 = (k + 1) / sides
            uvs.extend([Gf.Vec2f(u0, v0), Gf.Vec2f(u1, v0), Gf.Vec2f(u1, v1), Gf.Vec2f(u0, v1)])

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


def _add_uv_log_mesh(
    stage: Usd.Stage,
    path: str,
    length: float,
    radius: float,
    mat: UsdShade.Material,
    *,
    sides: int = 10,
) -> UsdGeom.Mesh:
    """UV-mapped horizontal X-axis faceted log with bark side UVs & end-grain caps."""
    half = length * 0.5
    pts: list[Gf.Vec3f] = []
    counts: list[int] = []
    indices: list[int] = []
    uvs: list[Gf.Vec2f] = []
    for k in range(sides):
        ang = 2.0 * math.pi * k / sides
        r = radius * (0.94 + 0.09 * math.cos(3.0 * ang))
        y, z = math.cos(ang) * r, math.sin(ang) * r
        pts.append(Gf.Vec3f(-half, y, z))
    for k in range(sides):
        ang = 2.0 * math.pi * k / sides
        r = radius * (0.94 + 0.09 * math.cos(3.0 * ang))
        y, z = math.cos(ang) * r, math.sin(ang) * r
        pts.append(Gf.Vec3f(half, y, z))
    for k in range(sides):
        kn = (k + 1) % sides
        counts.append(4)
        indices.extend([k, kn, sides + kn, sides + k])
        u0, u1 = (k / sides) * 1.4, ((k + 1) / sides) * 1.4
        uvs.extend([Gf.Vec2f(u0, 0.0), Gf.Vec2f(u1, 0.0), Gf.Vec2f(u1, 1.0), Gf.Vec2f(u0, 1.0)])
    # End caps
    c0, c1 = len(pts), len(pts) + 1
    pts.append(Gf.Vec3f(-half, 0.0, 0.0))
    pts.append(Gf.Vec3f(half, 0.0, 0.0))
    for k in range(sides):
        kn = (k + 1) % sides
        counts.append(3)
        indices.extend([c0, kn, k])
        uvs.extend([Gf.Vec2f(0.5, 0.5), Gf.Vec2f(0.8, 0.5), Gf.Vec2f(0.5, 0.8)])
        counts.append(3)
        indices.extend([c1, sides + k, sides + kn])
        uvs.extend([Gf.Vec2f(0.5, 0.5), Gf.Vec2f(0.8, 0.5), Gf.Vec2f(0.5, 0.8)])
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(pts)
    mesh.CreateFaceVertexCountsAttr(counts)
    mesh.CreateFaceVertexIndicesAttr(indices)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
    pv.Set(uvs)
    _bind_mat(mesh.GetPrim(), mat)
    return mesh


def _add_polypore_mesh(
    stage: Usd.Stage,
    path: str,
    sx: float,
    sy: float,
    sz: float,
    mat: UsdShade.Material,
) -> UsdGeom.Mesh:
    """Sculpted tiered half-moon bracket-fungus mesh with radial ring UVs."""
    n_ang = 10
    pts: list[Gf.Vec3f] = []
    counts: list[int] = []
    indices: list[int] = []
    uvs: list[Gf.Vec2f] = []
    # Top & bottom rim rings + inner hub (half-fan extending along +Y)
    top_hub, bot_hub = 0, 1
    pts.append(Gf.Vec3f(0.0, 0.0, sz * 0.55))
    pts.append(Gf.Vec3f(0.0, 0.0, -sz * 0.35))
    for k in range(n_ang + 1):
        ang = -0.5 * math.pi + math.pi * (k / n_ang)
        wave = 1.0 + 0.08 * math.sin(k * 1.9)
        x = math.sin(ang) * sx * wave
        y = math.cos(ang) * sy * wave
        pts.append(Gf.Vec3f(x, y, sz * 0.18 * math.cos(ang)))
        pts.append(Gf.Vec3f(x * 0.92, y * 0.92, -sz * 0.42))
    for k in range(n_ang):
        t0, b0 = 2 + k * 2, 3 + k * 2
        t1, b1 = 2 + (k + 1) * 2, 3 + (k + 1) * 2
        u0 = 0.5 + 0.48 * math.sin(-0.5 * math.pi + math.pi * (k / n_ang))
        v0 = 0.92 * math.cos(-0.5 * math.pi + math.pi * (k / n_ang))
        u1 = 0.5 + 0.48 * math.sin(-0.5 * math.pi + math.pi * ((k + 1) / n_ang))
        v1 = 0.92 * math.cos(-0.5 * math.pi + math.pi * ((k + 1) / n_ang))
        counts.extend([3, 3, 4])
        indices.extend([top_hub, t0, t1, bot_hub, b1, b0, t0, b0, b1, t1])
        uvs.extend([
            Gf.Vec2f(0.5, 0.02), Gf.Vec2f(u0, v0), Gf.Vec2f(u1, v1),
            Gf.Vec2f(0.5, 0.02), Gf.Vec2f(u1, v1), Gf.Vec2f(u0, v0),
            Gf.Vec2f(u0, v0), Gf.Vec2f(u0, v0 * 0.9), Gf.Vec2f(u1, v1 * 0.9), Gf.Vec2f(u1, v1),
        ])
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(pts)
    mesh.CreateFaceVertexCountsAttr(counts)
    mesh.CreateFaceVertexIndicesAttr(indices)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
    pv.Set(uvs)
    _bind_mat(mesh.GetPrim(), mat)
    return mesh


def _add_rounded_cushion_mesh(
    stage: Usd.Stage,
    path: str,
    rx: float,
    ry: float,
    rz: float,
    mat: UsdShade.Material,
) -> UsdGeom.Mesh:
    """Slightly indented UV-mapped rounded linen cushion fitting cleanly inside SleepingBasket."""
    nu, nv = 12, 8
    pts: list[Gf.Vec3f] = []
    uvs: list[Gf.Vec2f] = []
    for iv in range(nv + 1):
        phi = -0.5 * math.pi + math.pi * (iv / nv)
        cp, sp = math.cos(phi), math.sin(phi)
        for iu in range(nu + 1):
            th = 2.0 * math.pi * (iu / nu)
            # Rounded pillow profile with gentle central nest depression on top!
            rr = cp ** 0.78
            x = rx * rr * math.cos(th)
            y = ry * rr * math.sin(th)
            z = rz * math.copysign(abs(sp) ** 0.72, sp)
            if sp > 0.2:
                z -= rz * 0.28 * (1.0 - cp * cp)
            pts.append(Gf.Vec3f(x, y, z))
            uvs.append(Gf.Vec2f(iu / nu, iv / nv))
    counts: list[int] = []
    indices: list[int] = []
    st = nu + 1
    for iv in range(nv):
        for iu in range(nu):
            a = iv * st + iu
            counts.append(4)
            indices.extend([a, a + 1, a + st + 1, a + st])
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(pts)
    mesh.CreateFaceVertexCountsAttr(counts)
    mesh.CreateFaceVertexIndicesAttr(indices)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    pv.Set(uvs)
    _bind_mat(mesh.GetPrim(), mat)
    return mesh


def _add_organic_trunk_mesh(
    stage: Usd.Stage,
    path: str,
    tx: float,
    ty: float,
    tz: float,
    sc: float,
    r0: float,
    r1: float,
    height: float,
    mat: UsdShade.Material,
    *,
    seed: int = 0,
    sides: int = 24,
    rings: int = 16,
    collider_path: str | None = None,
) -> UsdGeom.Mesh:
    """Organic 24x16 spline trunk with deep bark ridges, 5-lobe buttress flare & seamless UV."""
    pts: list[Gf.Vec3f] = []
    phase = seed * 1.37
    for ir in range(rings + 1):
        t = ir / rings
        # Sink ring 0 slightly into soil for rock-solid grounding
        z = tz - 0.12 + (height + 0.12) * t
        lean_x = 0.12 * sc * t + 0.045 * sc * math.sin(math.pi * t * 1.35 + phase)
        lean_y = -0.08 * sc * t + 0.038 * sc * math.cos(math.pi * t * 1.15 + phase)
        base_r = r0 * (1.0 - t) + r1 * t
        # Root buttress flare near ground (t < 0.28)
        flare_env = math.exp(-(t * t) / 0.036)
        for k in range(sides):
            ang = 2.0 * math.pi * k / sides
            buttress = 1.0 + flare_env * (0.48 + 0.30 * math.cos(5.0 * ang + phase))
            furrow = 1.0 + 0.065 * math.sin(9.0 * ang + 3.8 * t + phase)
            rr = base_r * buttress * furrow
            pts.append(Gf.Vec3f(tx + lean_x + math.cos(ang) * rr, ty + lean_y + math.sin(ang) * rr, z))

    counts: list[int] = []
    indices: list[int] = []
    uvs: list[Gf.Vec2f] = []
    for ir in range(rings):
        v0 = (ir / rings) * 1.8
        v1 = ((ir + 1) / rings) * 1.8
        row0 = ir * sides
        row1 = (ir + 1) * sides
        for k in range(sides):
            kn = (k + 1) % sides
            counts.append(4)
            indices.extend([row0 + k, row0 + kn, row1 + kn, row1 + k])
            u0 = k / sides * 2.2
            u1 = (k + 1) / sides * 2.2
            uvs.extend([Gf.Vec2f(u0, v0), Gf.Vec2f(u1, v0), Gf.Vec2f(u1, v1), Gf.Vec2f(u0, v1)])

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
        cap.CreateRadiusAttr(0.52 * (r0 + r1))
        cap.CreateHeightAttr(height)
        cap.CreateAxisAttr(UsdGeom.Tokens.z)
        cap.CreatePurposeAttr(UsdGeom.Tokens.guide)
        xf = UsdGeom.Xformable(cap.GetPrim())
        xf.AddTranslateOp().Set(Gf.Vec3d(tx + 0.06 * sc, ty - 0.04 * sc, tz + 0.5 * height))
        UsdPhysics.CollisionAPI.Apply(cap.GetPrim())
    return mesh


def _build_terrain(stage: Usd.Stage, mat: UsdShade.Material) -> None:
    n = 96
    span = 15.0
    half = span * 0.5
    eps = 0.06
    pts: list[Gf.Vec3f] = []
    uvs: list[Gf.Vec2f] = []
    normals: list[Gf.Vec3f] = []
    for iy in range(n + 1):
        y = -half + span * (iy / n)
        for ix in range(n + 1):
            x = -half + span * (ix / n)
            z = _terrain_height(x, y)
            pts.append(Gf.Vec3f(x, y, z))
            uvs.append(Gf.Vec2f(ix / n, iy / n))
            dzdx = (_terrain_height(x + eps, y) - _terrain_height(x - eps, y)) / (2.0 * eps)
            dzdy = (_terrain_height(x, y + eps) - _terrain_height(x, y - eps)) / (2.0 * eps)
            nrm = Gf.Vec3f(-dzdx, -dzdy, 1.0).GetNormalized()
            normals.append(nrm)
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
    mesh.CreateNormalsAttr(normals)
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    pv.Set(uvs)
    _bind_mat(mesh.GetPrim(), mat)
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())


def _build_outer_horizon(stage: Usd.Stage, ground_mat: UsdShade.Material, bark_mat: UsdShade.Material) -> None:
    """Rolling outer woodland terrain berm + 32 instanced perimeter trees (kills HDRI cliff seam!)."""
    UsdGeom.Xform.Define(stage, "/World/Environment/Horizon")
    n_ang = 36
    radii = (7.15, 10.5, 15.5, 22.0, 31.0, 42.0, 56.0)
    pts: list[Gf.Vec3f] = []
    uvs: list[Gf.Vec2f] = []
    for ir, r in enumerate(radii):
        t = ir / (len(radii) - 1)
        for ia in range(n_ang):
            ang = 2.0 * math.pi * ia / n_ang
            # Square-ish inner rim tucked under the 15x15m fence edge
            if ir == 0:
                ca, sa = math.cos(ang), math.sin(ang)
                scale_sq = 1.0 / max(abs(ca), abs(sa), 1e-4)
                x = ca * 7.25 * min(scale_sq, 1.414)
                y = sa * 7.25 * min(scale_sq, 1.414)
                z = -0.10
            else:
                x = math.cos(ang) * r
                y = math.sin(ang) * r
                ridge = 1.0 + 0.28 * math.sin(3.0 * ang + 0.8) + 0.18 * math.cos(5.0 * ang - 0.5)
                # Lower gentle outer berm (2.2 m instead of 6.2 m) kills the white fogged wall!
                z = (t ** 1.35) * 2.2 * ridge - 0.10
            pts.append(Gf.Vec3f(x, y, z))
            uvs.append(Gf.Vec2f(x * 0.16, y * 0.16))
    counts: list[int] = []
    indices: list[int] = []
    for ir in range(len(radii) - 1):
        for ia in range(n_ang):
            ian = (ia + 1) % n_ang
            a = ir * n_ang + ia
            b = ir * n_ang + ian
            c = (ir + 1) * n_ang + ian
            d = (ir + 1) * n_ang + ia
            counts.append(4)
            indices.extend([a, b, c, d])
    skirt = UsdGeom.Mesh.Define(stage, "/World/Environment/Horizon/OuterTerrain")
    skirt.CreatePointsAttr(pts)
    skirt.CreateFaceVertexCountsAttr(counts)
    skirt.CreateFaceVertexIndicesAttr(indices)
    skirt.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    pv = UsdGeom.PrimvarsAPI(skirt).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    pv.Set(uvs)
    _bind_mat(skirt.GetPrim(), ground_mat)

    # 60 instanced multi-tiered perimeter woodland trees + hedgerows (closes every horizon gap!)
    bough_a = PROPS_DIR / "canopy_bough_a.usdc"
    bough_b = PROPS_DIR / "canopy_bough_b.usdc"
    bush_04 = PROPS_DIR / "shrub_single_04.usdc"
    for k in range(60):
        ang = 2.0 * math.pi * k / 60.0 + (0.04 if k % 2 else -0.04)
        dist = 8.8 + (k % 4) * 2.8 + 1.1 * math.sin(k * 2.1)
        px = math.cos(ang) * dist
        py = math.sin(ang) * dist
        t_hill = max(0.0, min(1.0, (dist - 7.2) / 48.0))
        pz = (t_hill ** 1.35) * 1.8 - 0.18
        h_tr = 5.4 + (k % 4) * 1.35
        r_tr = 0.20 + (k % 3) * 0.05
        tp = f"/World/Environment/Horizon/PerimTree_{k}"
        UsdGeom.Xform.Define(stage, tp)
        _add_tapered_limb(
            stage, f"{tp}/Trunk", (px, py, pz), (px, py, pz + h_tr * 0.72),
            r_tr, r_tr * 0.45, bark_mat, sides=8, segs=2, bow=(0.05, -0.04, 0.03),
        )
        for ci, (src_p, z_off, yaw_d, tilt_x, bsc) in enumerate((
            (bough_a, h_tr * 0.56, (k * 67) % 360, 8.0, 2.55 + (k % 2) * 0.45),
            (bough_b, h_tr * 0.68, (k * 67 + 140) % 360, 62.0, 1.65 + (k % 3) * 0.25),
            (bough_a, h_tr * 0.34, (k * 67 + 230) % 360, -10.0, 2.35),
        )):
            if not src_p.exists():
                continue
            cp = UsdGeom.Xform.Define(stage, f"{tp}/Crown_{ci}")
            cprim = cp.GetPrim()
            cprim.GetReferences().AddReference(str(src_p))
            cprim.SetInstanceable(True)
            cxf = UsdGeom.Xformable(cprim)
            cxf.AddTranslateOp().Set(Gf.Vec3d(px, py, pz + z_off))
            cxf.AddRotateZOp().Set(float(yaw_d))
            cxf.AddRotateXOp().Set(float(tilt_x))
            cxf.AddScaleOp().Set(Gf.Vec3f(bsc, bsc, bsc))

        # Dense continuous hedgerow right behind the fence gaps
        if bush_04.exists() and (k % 2 == 0 or k < 24):
            hd = 7.95 + (k % 3) * 0.38
            hx, hy = math.cos(ang) * hd, math.sin(ang) * hd
            hp = UsdGeom.Xform.Define(stage, f"/World/Environment/Horizon/Hedge_{k}")
            hprim = hp.GetPrim()
            hprim.GetReferences().AddReference(str(bush_04))
            hprim.SetInstanceable(True)
            hxf = UsdGeom.Xformable(hprim)
            hxf.AddTranslateOp().Set(Gf.Vec3d(hx, hy, -0.05))
            hxf.AddRotateZOp().Set(math.degrees(ang) + 90.0)
            hxf.AddScaleOp().Set(Gf.Vec3f(2.6, 2.4, 3.0))


def _add_catenary_tube(
    stage: Usd.Stage,
    path: str,
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    sag: float,
    radius: float,
    mat: UsdShade.Material,
    *,
    segs: int = 12,
    sides: int = 6,
    sisal: bool = False,
) -> UsdGeom.Mesh:
    """Smooth drooping catenary rope/liana tube mesh with cylindrical UVs (no collider)."""
    a = Gf.Vec3f(*p0)
    b = Gf.Vec3f(*p1)
    chord = b - a
    length = max(float(chord.GetLength()), 1e-4)

    if sisal:
        # About six samples per strand crest along the run.
        segs = math.ceil(math.hypot(length, 4 * sag) / (0.36 * radius))
    centers: list[Gf.Vec3f] = []
    for s in range(segs + 1):
        t = s / segs
        drop = 4.0 * t * (1.0 - t) * sag
        centers.append(a + chord * t + Gf.Vec3f(0.0, 0.0, -drop))

    if sisal:
        return sisal_rope(stage, path, centers, radius, mat)

    pts: list[Gf.Vec3f] = []
    for s in range(segs + 1):
        if s == 0:
            tang = (centers[1] - centers[0]).GetNormalized()
        elif s == segs:
            tang = (centers[segs] - centers[segs - 1]).GetNormalized()
        else:
            tang = (centers[s + 1] - centers[s - 1]).GetNormalized()
        ref = Gf.Vec3f(0.0, 0.0, 1.0) if abs(tang[2]) < 0.92 else Gf.Vec3f(1.0, 0.0, 0.0)
        u = (ref ^ tang).GetNormalized()
        v = (tang ^ u).GetNormalized()
        ctr = centers[s]
        for k in range(sides):
            ang = 2.0 * math.pi * k / sides
            pts.append(ctr + (u * math.cos(ang) + v * math.sin(ang)) * radius)

    counts: list[int] = []
    indices: list[int] = []
    uvs: list[Gf.Vec2f] = []
    for s in range(segs):
        v0 = (s / segs) * length * 2.5
        v1 = ((s + 1) / segs) * length * 2.5
        row0 = s * sides
        row1 = (s + 1) * sides
        for k in range(sides):
            kn = (k + 1) % sides
            counts.append(4)
            indices.extend([row0 + k, row0 + kn, row1 + kn, row1 + k])
            u0 = k / sides
            u1 = (k + 1) / sides
            uvs.extend([Gf.Vec2f(u0, v0), Gf.Vec2f(u1, v0), Gf.Vec2f(u1, v1), Gf.Vec2f(u0, v1)])

    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(pts)
    mesh.CreateFaceVertexCountsAttr(counts)
    mesh.CreateFaceVertexIndicesAttr(indices)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
    pv.Set(uvs)
    _bind_mat(mesh.GetPrim(), mat)
    return mesh


def _add_rug_box(
    stage: Usd.Stage,
    path: str,
    center: tuple[float, float, float],
    size: tuple[float, float, float],
    mat: UsdShade.Material,
) -> UsdGeom.Mesh:
    """Thin flat rectangular rug box with exact 1:1 [0..1]x[0..1] UV mapping on the top face."""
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
        (4, 5, 6, 7),  # top (exact 0..1 border UV)
        (0, 3, 2, 1),  # bottom
        (0, 1, 5, 4),  # south
        (2, 3, 7, 6),  # north
        (1, 2, 6, 5),  # east
        (3, 0, 4, 7),  # west
    ]
    pts: list[Gf.Vec3f] = []
    counts: list[int] = []
    indices: list[int] = []
    uvs: list[Gf.Vec2f] = []
    for f_idx, f in enumerate(faces):
        base = len(pts)
        for vi in f:
            pts.append(Gf.Vec3f(*corners[vi]))
        counts.append(4)
        indices.extend([base, base + 1, base + 2, base + 3])
        if f_idx == 0:
            uvs.extend([Gf.Vec2f(0.0, 0.0), Gf.Vec2f(1.0, 0.0), Gf.Vec2f(1.0, 1.0), Gf.Vec2f(0.0, 1.0)])
        else:
            uvs.extend([Gf.Vec2f(0.0, 0.0), Gf.Vec2f(1.0, 0.0), Gf.Vec2f(1.0, 0.02), Gf.Vec2f(0.0, 0.02)])
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(pts)
    mesh.CreateFaceVertexCountsAttr(counts)
    mesh.CreateFaceVertexIndicesAttr(indices)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
    pv.Set(uvs)
    _bind_mat(mesh.GetPrim(), mat)
    return mesh


def create_water_mdl_material(
    stage: Usd.Stage,
    mat_path: str,
    normal_path: Path,
) -> UsdShade.Material:
    """Native Isaac Sim 6.3 `OmniGlass.mdl` dielectric water shader + portable fallback."""
    mat = UsdShade.Material.Define(stage, mat_path)

    # 1) Isaac Sim 6.3 RTX MDL shader (OmniGlass.mdl in kit/mdl/core/Base)
    sh = UsdShade.Shader.Define(stage, f"{mat_path}/Shader")
    sh.GetImplementationSourceAttr().Set(UsdShade.Tokens.sourceAsset)
    sh.SetSourceAsset(Sdf.AssetPath("OmniGlass.mdl"), "mdl")
    sh.SetSourceAssetSubIdentifier("OmniGlass", "mdl")

    sh.CreateInput("glass_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.86, 0.94, 0.92))
    sh.CreateInput("reflection_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(1.0, 1.0, 1.0))
    sh.CreateInput("frosting_roughness", Sdf.ValueTypeNames.Float).Set(0.004)
    sh.CreateInput("glass_ior", Sdf.ValueTypeNames.Float).Set(1.333)
    sh.CreateInput("thin_walled", Sdf.ValueTypeNames.Bool).Set(True)
    sh.CreateInput("depth", Sdf.ValueTypeNames.Float).Set(0.45)
    sh.CreateInput("enable_opacity", Sdf.ValueTypeNames.Bool).Set(False)
    sh.CreateInput("normal_map_texture", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(normal_path)))
    sh.CreateInput("normal_map_strength", Sdf.ValueTypeNames.Float).Set(0.30)
    sh.CreateInput("geometry_normal_roughness_strength", Sdf.ValueTypeNames.Float).Set(0.0)
    sh.CreateInput("flip_tangent_u", Sdf.ValueTypeNames.Bool).Set(False)
    sh.CreateInput("flip_tangent_v", Sdf.ValueTypeNames.Bool).Set(False)
    sh.CreateInput("texture_scale", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(1.0, 1.0))
    sh.CreateInput("texture_translate", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(0.0, 0.0))

    mdl_out = sh.CreateOutput("out", Sdf.ValueTypeNames.Token)
    mdl_out.SetRenderType("material")
    mat.CreateSurfaceOutput("mdl").ConnectToSource(mdl_out)
    mat.CreateVolumeOutput("mdl").ConnectToSource(mdl_out)
    mat.CreateDisplacementOutput("mdl").ConnectToSource(mdl_out)

    # 2) Lightweight portable UsdPreviewSurface fallback (keeps non-MDL viewers clean)
    pbr = UsdShade.Shader.Define(stage, f"{mat_path}/PreviewSurface")
    pbr.CreateIdAttr("UsdPreviewSurface")
    pbr.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.01, 0.03, 0.03))
    pbr.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.015)
    pbr.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(0.04)
    pbr.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(1.333)
    mat.CreateSurfaceOutput().ConnectToSource(pbr.CreateOutput("surface", Sdf.ValueTypeNames.Token))
    return mat


def _add_river_cobble_mesh(
    stage: Usd.Stage,
    path: str,
    center: tuple[float, float, float],
    rx: float,
    ry: float,
    z_bot: float,
    z_top: float,
    yaw_deg: float,
    mat: UsdShade.Material,
    seed: int = 0,
) -> UsdGeom.Mesh:
    """Faceted organic river cobble Mesh seated firmly onto StreamBed (zero PhysX scale warnings!)."""
    n_ang = 12
    n_rings = 5
    yaw = math.radians(yaw_deg)
    cy, sy = math.cos(yaw), math.sin(yaw)
    cx, cy_w = center[0], center[1]

    pts: list[Gf.Vec3f] = []
    uvs: list[Gf.Vec2f] = []
    for ir in range(n_rings + 1):
        v = ir / n_rings
        # Flat bottom seated at z_bot, steep submerged flank, softly flattened walkable crown at z_top
        if ir == 0:
            r_scale = 0.72
            z = z_bot
        elif ir == n_rings:
            r_scale = 0.02
            z = z_top
        else:
            t = v
            r_scale = math.sin(math.pi * (0.28 + 0.72 * (1.0 - t)))
            r_scale = max(0.28, r_scale) if t < 0.85 else 0.58 * (1.0 - (t - 0.85) / 0.15)
            z = z_bot + (z_top - z_bot) * (1.0 - (1.0 - t) ** 1.65)
        for ia in range(n_ang):
            ang = 2.0 * math.pi * ia / n_ang
            wob = 1.0 + 0.14 * math.sin(3.0 * ang + seed * 1.7) + 0.08 * math.cos(5.0 * ang - seed * 2.3)
            lx = math.cos(ang) * rx * r_scale * wob
            ly = math.sin(ang) * ry * r_scale * wob
            wx = cx + lx * cy - ly * sy
            wy = cy_w + lx * sy + ly * cy
            pts.append(Gf.Vec3f(wx, wy, z))
            uvs.append(Gf.Vec2f(0.5 + 0.5 * (lx / max(rx, 1e-4)), 0.5 + 0.5 * (ly / max(ry, 1e-4))))

    counts: list[int] = []
    indices: list[int] = []
    for ir in range(n_rings):
        r0 = ir * n_ang
        r1 = (ir + 1) * n_ang
        for ia in range(n_ang):
            ian = (ia + 1) % n_ang
            counts.append(4)
            indices.extend([r0 + ia, r0 + ian, r1 + ian, r1 + ia])
    # Cap bottom ring
    counts.append(n_ang)
    indices.extend(list(range(n_ang - 1, -1, -1)))

    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(pts)
    mesh.CreateFaceVertexCountsAttr(counts)
    mesh.CreateFaceVertexIndicesAttr(indices)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    pv.Set(uvs)
    _bind_mat(mesh.GetPrim(), mat)
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
    return mesh


def _build_stream(
    stage: Usd.Stage,
    bed_mat: UsdShade.Material,
    water_mat: UsdShade.Material,
    foam_mat: UsdShade.Material,
    stone_mat: UsdShade.Material,
) -> None:
    """Watertight 6-vert U-shaped unburied pebble stream, OmniGlass tessellated waves & lacy wakes."""
    UsdGeom.Xform.Define(stage, "/World/Environment/Stream")
    segs = 56
    y0, y1 = -7.38, 7.38

    # 6-vertex U-shaped cross-section: outer rim tucked under Terrain, inner 4 verts strictly ABOVE Terrain!
    lat_offsets = (-0.98, -0.74, -0.44, 0.44, 0.74, 0.98)
    target_z = (-0.095, -0.090, -0.20, -0.20, -0.090, -0.095)
    u_coords = (0.0, 0.22, 0.42, 0.58, 0.78, 1.0)
    n_prof = len(lat_offsets)

    bed_pts: list[Gf.Vec3f] = []
    bed_uvs: list[Gf.Vec2f] = []
    bed_counts: list[int] = []
    bed_indices: list[int] = []
    for i in range(segs + 1):
        t = i / segs
        y = y0 + (y1 - y0) * t
        sx = _stream_x(y)
        for j, (dx, zt, uc) in enumerate(zip(lat_offsets, target_z, u_coords)):
            x = sx + dx
            if j in (0, n_prof - 1):
                z = min(_terrain_height(x, y) - 0.010, zt)
            else:
                z = zt + 0.010 * math.sin(1.9 * y + j * 1.1)
            bed_pts.append(Gf.Vec3f(x, y, z))
            bed_uvs.append(Gf.Vec2f(uc * 2.2, t * 8.0))
    for i in range(segs):
        r0 = i * n_prof
        r1 = (i + 1) * n_prof
        for j in range(n_prof - 1):
            bed_counts.append(4)
            bed_indices.extend([r0 + j, r0 + j + 1, r1 + j + 1, r1 + j])

    bed = UsdGeom.Mesh.Define(stage, "/World/Environment/Stream/StreamBed")
    bed.CreatePointsAttr(bed_pts)
    bed.CreateNormalsAttr([Gf.Vec3f(0.0, 0.0, 1.0)] * len(bed_pts))
    bed.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    bed.CreateFaceVertexCountsAttr(bed_counts)
    bed.CreateFaceVertexIndicesAttr(bed_indices)
    bed.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    bpv = UsdGeom.PrimvarsAPI(bed).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    bpv.Set(bed_uvs)
    _bind_mat(bed.GetPrim(), bed_mat)

    # Tessellated 96x10 animated wave WaterSurface (1,067 verts, w_half=1.12 tucks cleanly under both banks!)
    segs_y = 96
    segs_x = 10
    w_half = 1.12
    w_pts: list[Gf.Vec3f] = []
    w_nrms: list[Gf.Vec3f] = []
    w_uvs: list[Gf.Vec2f] = []
    w_counts: list[int] = []
    w_indices: list[int] = []
    for iy in range(segs_y + 1):
        ty = iy / segs_y
        y = y0 + (y1 - y0) * ty
        sx = _stream_x(y)
        for ix in range(segs_x + 1):
            tx = ix / segs_x
            dx = -w_half + 2.0 * w_half * tx
            w_pts.append(Gf.Vec3f(sx + dx, y, -0.045))
            w_nrms.append(Gf.Vec3f(0.0, 0.0, 1.0))
            # World-proportional square UVs (~1.1m x 1.25m per tile, zero stretching!)
            w_uvs.append(Gf.Vec2f((dx / 1.52) * 1.4, (y - y0) / 1.25))
    stride_x = segs_x + 1
    for iy in range(segs_y):
        for ix in range(segs_x):
            a = iy * stride_x + ix
            w_counts.append(4)
            w_indices.extend([a, a + 1, a + stride_x + 1, a + stride_x])

    water = UsdGeom.Mesh.Define(stage, "/World/Environment/Stream/WaterSurface")
    water.CreatePointsAttr(w_pts)
    water.CreateNormalsAttr(w_nrms)
    water.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    water.CreateFaceVertexCountsAttr(w_counts)
    water.CreateFaceVertexIndicesAttr(w_indices)
    water.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    wpv = UsdGeom.PrimvarsAPI(water).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    wpv.Set(w_uvs)
    _bind_mat(water.GetPrim(), water_mat)
    _no_shadow(water.GetPrim())
    water.GetPrim().CreateAttribute("holofield:waterZone", Sdf.ValueTypeNames.Bool).Set(True)

    # 4 faceted organic river-cobble stepping stones seated firmly down onto StreamBed (z_bot=-0.22!)
    stone_specs = (
        (-0.25, -0.18, 0.21, 0.17, 18.0),
        (0.18, 0.16, 0.19, 0.22, -24.0),
        (0.60, -0.14, 0.22, 0.18, 35.0),
        (1.02, 0.15, 0.20, 0.17, -12.0),
    )
    for si, (sy, lat_off, rx, ry, yaw) in enumerate(stone_specs):
        _add_river_cobble_mesh(
            stage,
            f"/World/Environment/Stream/SteppingStone_{si}",
            (_stream_x(sy) + lat_off, sy, 0.0),
            rx, ry, -0.22, 0.015, yaw, stone_mat, seed=si,
        )

    # Localized broken lacy riffle/wake foam patches (NO painted full-length bank stripes!)
    def _build_foam_patches(prim_path: str, patches: list[tuple[float, float, float, float]]) -> None:
        fp: list[Gf.Vec3f] = []
        fuv: list[Gf.Vec2f] = []
        fc: list[int] = []
        fi: list[int] = []
        for cx, cy, hw, hl in patches:
            base = len(fp)
            fp.extend([
                Gf.Vec3f(cx - hw, cy - hl, -0.040),
                Gf.Vec3f(cx + hw, cy - hl, -0.040),
                Gf.Vec3f(cx + hw, cy + hl, -0.040),
                Gf.Vec3f(cx - hw, cy + hl, -0.040),
            ])
            fuv.extend([Gf.Vec2f(0.0, 0.0), Gf.Vec2f(1.0, 0.0), Gf.Vec2f(1.0, 1.0), Gf.Vec2f(0.0, 1.0)])
            fc.append(4)
            fi.extend([base, base + 1, base + 2, base + 3])
        fm = UsdGeom.Mesh.Define(stage, prim_path)
        fm.CreatePointsAttr(fp)
        fm.CreateFaceVertexCountsAttr(fc)
        fm.CreateFaceVertexIndicesAttr(fi)
        fm.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        fpv = UsdGeom.PrimvarsAPI(fm).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
        fpv.Set(fuv)
        _bind_mat(fm.GetPrim(), foam_mat)
        _no_shadow(fm.GetPrim())

    # Downstream wake eddies behind stepping stones + riffle edges beside boulders
    stone_wakes = [
        (_stream_x(sy) + lat_off, sy - 0.16, rx * 1.15, 0.30)
        for sy, lat_off, rx, _ry, _yaw in stone_specs
    ]
    bank_eddies = [
        (_stream_x(ry) + (-0.54 if idx % 2 == 0 else 0.54), ry, 0.22, 0.38)
        for idx, ry in enumerate((-2.05, -0.95, 0.45, 1.75, 2.95))
    ]
    _build_foam_patches("/World/Environment/Stream/ShoreFoam_L", stone_wakes)
    _build_foam_patches("/World/Environment/Stream/ShoreFoam_R", bank_eddies)

    # Hardware-instanced wet river cobbles & submerged pebbles (150 stones, zero colliders!)
    cob_protos = [PROPS_DIR / f"moss_rock_{i}.usdc" for i in range(2) if (PROPS_DIR / f"moss_rock_{i}.usdc").exists()]
    if cob_protos:
        import random
        rng_c = random.Random(202607)
        pi_c = UsdGeom.PointInstancer.Define(stage, "/World/Environment/Stream/RiverCobbles")
        p_paths = []
        for idx_p, cp in enumerate(cob_protos):
            pp = f"/World/Environment/Stream/RiverCobbles/Proto_{idx_p}"
            px_ = UsdGeom.Xform.Define(stage, pp)
            px_.GetPrim().GetReferences().AddReference(str(cp))
            p_paths.append(Sdf.Path(pp))
        pi_c.CreatePrototypesRel().SetTargets(p_paths)
        c_pos, c_ori, c_sc, c_idx = [], [], [], []
        for k in range(150):
            cy = rng_c.uniform(-6.8, 6.8)
            lat = rng_c.uniform(-0.88, 0.88)
            cx = _stream_x(cy) + lat
            cz = _terrain_height(cx, cy) - 0.025
            sc = rng_c.uniform(0.08, 0.24) if abs(lat) < 0.55 else rng_c.uniform(0.12, 0.30)
            yaw = rng_c.uniform(0.0, 2.0 * math.pi)
            c_pos.append(Gf.Vec3f(cx, cy, cz))
            c_ori.append(Gf.Quath(math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)))
            c_sc.append(Gf.Vec3f(sc, sc * rng_c.uniform(0.8, 1.25), sc * rng_c.uniform(0.45, 0.72)))
            c_idx.append(k % len(p_paths))
        pi_c.CreatePositionsAttr(c_pos)
        pi_c.CreateOrientationsAttr(c_ori)
        pi_c.CreateScalesAttr(c_sc)
        pi_c.CreateProtoIndicesAttr(c_idx)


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
    trim_out_mat: UsdShade.Material,
    trim_in_mat: UsdShade.Material,
    glass_mat: UsdShade.Material,
    wall_thickness: float = 0.18,
    n_vert_mullions: int = 1,
    horiz_mullion_z: float | None = None,
    ext_sign: float = 1.0,
) -> None:
    """Layered cottage window: exterior sill, interior stool/apron, outer trim, sash & clear glass."""
    frame_depth = wall_thickness + 0.08
    frame_t = 0.08
    mull_depth = 0.055
    mull_t = 0.042
    hw = u_width * 0.5
    hh = z_height * 0.5
    z_mull = z_center if horiz_mullion_z is None else horiz_mullion_z

    def _box(
        name: str, c_n: float, c_u: float, c_z: float,
        s_n: float, s_u: float, s_z: float, mat: UsdShade.Material,
        *, is_glass: bool = False,
    ) -> UsdGeom.Mesh:
        if axis == "x":
            center, size = (c_n, c_u, c_z), (s_n, s_u, s_z)
        else:
            center, size = (c_u, c_n, c_z), (s_u, s_n, s_z)
        path = glass_path if is_glass else f"/World/Cabin/{prefix}_{name}"
        mesh = _add_box_mesh(
            stage, path, center, size, mat,
            uv_per_meter=0.65, collide=False, world_uv=not is_glass, no_shadow=is_glass,
        )
        return mesh

    # Outer frame split between exterior & interior trim materials (keeps interior dry!)
    _box("TrimOut_T", wall_coord + ext_sign * 0.04, u_center, z_center + hh + frame_t * 0.25, frame_depth * 0.55, u_width + 2.0 * frame_t, frame_t, trim_out_mat)
    _box("TrimOut_L", wall_coord + ext_sign * 0.04, u_center - hw - frame_t * 0.25, z_center, frame_depth * 0.55, frame_t, z_height + frame_t, trim_out_mat)
    _box("TrimOut_R", wall_coord + ext_sign * 0.04, u_center + hw + frame_t * 0.25, z_center, frame_depth * 0.55, frame_t, z_height + frame_t, trim_out_mat)
    # Projecting exterior windowsill/drip nose
    _box("ExtSill", wall_coord + ext_sign * 0.075, u_center, z_center - hh - 0.025, 0.14, u_width + 0.22, 0.065, trim_out_mat)

    # Interior casing, wider stool & apron
    _box("TrimIn_T", wall_coord - ext_sign * 0.045, u_center, z_center + hh + frame_t * 0.25, 0.13, u_width + 2.0 * frame_t, frame_t, trim_in_mat)
    _box("TrimIn_L", wall_coord - ext_sign * 0.045, u_center - hw - frame_t * 0.25, z_center, 0.13, frame_t, z_height + frame_t, trim_in_mat)
    _box("TrimIn_R", wall_coord - ext_sign * 0.045, u_center + hw + frame_t * 0.25, z_center, 0.13, frame_t, z_height + frame_t, trim_in_mat)
    _box("IntStool", wall_coord - ext_sign * 0.075, u_center, z_center - hh - 0.02, 0.15, u_width + 0.24, 0.045, trim_in_mat)

    # Recessed inner sash mullions
    if n_vert_mullions == 1:
        _box("Mull_V", wall_coord, u_center, z_center, mull_depth, mull_t, z_height, trim_in_mat)
    else:
        for idx in range(n_vert_mullions):
            mu = u_center - hw + u_width * (idx + 1) / (n_vert_mullions + 1)
            _box(f"Mull_V{idx}", wall_coord, mu, z_center, mull_depth, mull_t, z_height, trim_in_mat)
    _box("Mull_H", wall_coord, u_center, z_mull, mull_depth, u_width, mull_t, trim_in_mat)

    # Non-shadow-casting crystal-clear glass pane
    _box("Glass", wall_coord, u_center, z_center, 0.02, u_width - 0.02, z_height - 0.02, glass_mat, is_glass=True)


def _build_cabin(
    stage: Usd.Stage,
    wood_floor_mat: UsdShade.Material,
    wood_siding_mat: UsdShade.Material,
    wood_wall_in_mat: UsdShade.Material,
    wood_trim_out_mat: UsdShade.Material,
    wood_trim_in_mat: UsdShade.Material,
    stone_mat: UsdShade.Material,
    plinth_stone_mat: UsdShade.Material,
    firebrick_mat: UsdShade.Material,
    walnut_mat: UsdShade.Material,
    glass_mat: UsdShade.Material,
    flame_mat: UsdShade.Material,
    char_log_mat: UsdShade.Material,
    coal_mat: UsdShade.Material,
    iron_mat: UsdShade.Material,
    terracotta_mat: UsdShade.Material,
    roof_mat: UsdShade.Material,
    brass_mat: UsdShade.Material,
    rug_mat: UsdShade.Material,
    fleece_mat: UsdShade.Material,
    rope_mat: UsdShade.Material,
    smoke_mat: UsdShade.Material,
    branch_bark_mat: UsdShade.Material,
) -> None:
    UsdGeom.Xform.Define(stage, "/World/Cabin")

    # One level collision surface, with separate texture coordinates per board.
    _add_box_mesh(
        stage, "/World/Cabin/Floor", (-3.50, 0.0, 0.02), (4.20, 5.20, 0.04),
        wood_floor_mat, uv_per_meter=0.42, world_uv=True, board_seed=617,
    )

    # Raised planked porch (z_top = 0.08), rim joist, 3 stone piers, step riser & 2 porch posts
    n_porch = 8
    py_w = 3.0 / n_porch
    for i in range(n_porch):
        cy = -2.10 + (i + 0.5) * py_w
        _add_box_mesh(
            stage, f"/World/Cabin/Porch_{i}", (-0.95, cy, 0.065), (1.12, py_w - 0.008, 0.03),
            wood_trim_out_mat, uv_per_meter=0.45, uv_rotate_90=False, uv_offset=(i * 0.13, i * 0.07),
        )
    # Rim joist skirt + front step riser + corner stone piers
    _add_box_mesh(stage, "/World/Cabin/PorchRim_E", (-0.41, -0.60, 0.032), (0.06, 3.02, 0.064), wood_trim_out_mat, uv_per_meter=0.5, world_uv=True)
    _add_box_mesh(stage, "/World/Cabin/PorchRim_S", (-0.95, -2.10, 0.032), (1.12, 0.06, 0.064), wood_trim_out_mat, uv_per_meter=0.5, world_uv=True)
    _add_box_mesh(stage, "/World/Cabin/PorchRim_N", (-0.95, 0.90, 0.032), (1.12, 0.06, 0.064), wood_trim_out_mat, uv_per_meter=0.5, world_uv=True)
    _add_box_mesh(stage, "/World/Cabin/PorchStep", (-0.28, -0.60, 0.022), (0.24, 2.86, 0.044), wood_trim_out_mat, uv_per_meter=0.5, world_uv=True)
    for pi, py in enumerate((-2.02, -0.60, 0.82)):
        _add_box_mesh(stage, f"/World/Cabin/PorchPier_{pi}", (-0.46, py, 0.025), (0.18, 0.18, 0.055), plinth_stone_mat, uv_per_meter=0.9, collide=False, world_uv=True)
    # 2 rustic porch posts clear of door swings + light upper header beam
    for pi, py in enumerate((-2.02, 0.82)):
        _add_box_mesh(stage, f"/World/Cabin/PorchPost_{pi}", (-0.45, py, 1.24), (0.11, 0.11, 2.34), wood_trim_out_mat, uv_per_meter=0.5, uv_rotate_90=True, world_uv=True)
    _add_box_mesh(stage, "/World/Cabin/PorchHeader", (-0.45, -0.60, 2.40), (0.12, 3.04, 0.12), wood_trim_out_mat, uv_per_meter=0.5, collide=False, world_uv=True)
    for pi, py in enumerate((-2.02, 0.82)):
        _add_box_mesh(stage, f"/World/Cabin/PorchTie_{pi}", (-0.95, py, 2.40), (1.02, 0.10, 0.10), wood_trim_out_mat, uv_per_meter=0.5, collide=False, world_uv=True)
    # Sloped porch roof overhang covering PorchPost_0/1 & sheltering doormat/bucket
    p_roof = _add_box_mesh(stage, "/World/Cabin/PorchRoof", (0.0, 0.0, 0.0), (1.28, 3.22, 0.06), roof_mat, uv_per_meter=0.65, collide=False, world_uv=True)
    pr_xf = UsdGeom.Xformable(p_roof.GetPrim())
    pr_xf.AddTranslateOp().Set(Gf.Vec3d(-0.92, -0.60, 2.50))
    pr_xf.AddRotateYOp().Set(9.5)
    for rfi, rfy in enumerate((-1.92, -1.26, -0.60, 0.06, 0.72)):
        _add_box_mesh(stage, f"/World/Cabin/PorchRafter_{rfi}", (-0.94, rfy, 2.45), (1.14, 0.055, 0.075), wood_trim_out_mat, uv_per_meter=0.6, collide=False, world_uv=True)

    # Extended wall height (wh = 2.72) completely seals the 10.8 cm wall-to-roof eave gap!
    t = 0.18
    wh = 2.72

    # West wall (x = -5.5) with 2 hearth-flanking windows
    _add_box_mesh(stage, "/World/Cabin/WallWest_SouthCorner", (-5.5, -2.275, wh * 0.5), (t, 0.45, wh), wood_siding_mat, uv_per_meter=0.40, world_uv=True)
    _add_box_mesh(stage, "/World/Cabin/WallWest_WinS_Sill", (-5.5, -1.60, 0.425), (t, 0.90, 0.85), wood_siding_mat, uv_per_meter=0.40, world_uv=True)
    _add_box_mesh(stage, "/World/Cabin/WallWest_WinS_Header", (-5.5, -1.60, 2.335), (t, 0.90, 0.77), wood_siding_mat, uv_per_meter=0.40, world_uv=True)
    _add_box_mesh(stage, "/World/Cabin/WallWest_Center", (-5.5, 0.0, wh * 0.5), (t, 2.30, wh), wood_siding_mat, uv_per_meter=0.40, world_uv=True)
    _add_box_mesh(stage, "/World/Cabin/WallWest_WinN_Sill", (-5.5, 1.60, 0.425), (t, 0.90, 0.85), wood_siding_mat, uv_per_meter=0.40, world_uv=True)
    _add_box_mesh(stage, "/World/Cabin/WallWest_WinN_Header", (-5.5, 1.60, 2.335), (t, 0.90, 0.77), wood_siding_mat, uv_per_meter=0.40, world_uv=True)
    _add_box_mesh(stage, "/World/Cabin/WallWest_NorthCorner", (-5.5, 2.275, wh * 0.5), (t, 0.45, wh), wood_siding_mat, uv_per_meter=0.40, world_uv=True)
    _add_window_assembly(
        stage, prefix="WinWestS", glass_path="/World/Cabin/WindowWest_S_Glass",
        axis="x", wall_coord=-5.5, u_center=-1.60, u_width=0.90, z_center=1.40, z_height=1.10,
        trim_out_mat=wood_trim_out_mat, trim_in_mat=wood_trim_in_mat, glass_mat=glass_mat,
        wall_thickness=t, n_vert_mullions=1, ext_sign=-1.0,
    )
    _add_window_assembly(
        stage, prefix="WinWestN", glass_path="/World/Cabin/WindowWest_N_Glass",
        axis="x", wall_coord=-5.5, u_center=1.60, u_width=0.90, z_center=1.40, z_height=1.10,
        trim_out_mat=wood_trim_out_mat, trim_in_mat=wood_trim_in_mat, glass_mat=glass_mat,
        wall_thickness=t, n_vert_mullions=1, ext_sign=-1.0,
    )

    # South wall (y = -2.5) with wide sunlit picture window
    _add_box_mesh(stage, "/World/Cabin/WallSouth_West", (-4.975, -2.5, wh * 0.5), (1.05, t, wh), wood_siding_mat, uv_per_meter=0.40, world_uv=True)
    _add_box_mesh(stage, "/World/Cabin/WallSouth_WinSill", (-3.50, -2.5, 0.39), (1.90, t, 0.78), wood_siding_mat, uv_per_meter=0.40, world_uv=True)
    _add_box_mesh(stage, "/World/Cabin/WallSouth_WinHeader", (-3.50, -2.5, 2.35), (1.90, t, 0.74), wood_siding_mat, uv_per_meter=0.40, world_uv=True)
    _add_box_mesh(stage, "/World/Cabin/WallSouth_East", (-2.025, -2.5, wh * 0.5), (1.05, t, wh), wood_siding_mat, uv_per_meter=0.40, world_uv=True)
    _add_window_assembly(
        stage, prefix="WinSouth", glass_path="/World/Cabin/WindowSouth_Glass",
        axis="y", wall_coord=-2.5, u_center=-3.50, u_width=1.90, z_center=1.38, z_height=1.20,
        trim_out_mat=wood_trim_out_mat, trim_in_mat=wood_trim_in_mat, glass_mat=glass_mat,
        wall_thickness=t, n_vert_mullions=2, horiz_mullion_z=1.50, ext_sign=-1.0,
    )

    # North wall (y = +2.5) with matching wide sunlit window
    _add_box_mesh(stage, "/World/Cabin/WallNorth_West", (-4.975, 2.5, wh * 0.5), (1.05, t, wh), wood_siding_mat, uv_per_meter=0.40, world_uv=True)
    _add_box_mesh(stage, "/World/Cabin/WallNorth_WinSill", (-3.50, 2.5, 0.39), (1.90, t, 0.78), wood_siding_mat, uv_per_meter=0.40, world_uv=True)
    _add_box_mesh(stage, "/World/Cabin/WallNorth_WinHeader", (-3.50, 2.5, 2.35), (1.90, t, 0.74), wood_siding_mat, uv_per_meter=0.40, world_uv=True)
    _add_box_mesh(stage, "/World/Cabin/WallNorth_East", (-2.025, 2.5, wh * 0.5), (1.05, t, wh), wood_siding_mat, uv_per_meter=0.40, world_uv=True)
    _add_window_assembly(
        stage, prefix="WinNorth", glass_path="/World/Cabin/WindowNorth_Glass",
        axis="y", wall_coord=2.5, u_center=-3.50, u_width=1.90, z_center=1.38, z_height=1.20,
        trim_out_mat=wood_trim_out_mat, trim_in_mat=wood_trim_in_mat, glass_mat=glass_mat,
        wall_thickness=t, n_vert_mullions=2, horiz_mullion_z=1.50, ext_sign=1.0,
    )

    # East wall (x = -1.5) framed cleanly around Human Door, Pet Door & East Window
    _add_box_mesh(stage, "/World/Cabin/WallEast_South", (-1.5, -2.11, wh * 0.5), (t, 0.78, wh), wood_siding_mat, uv_per_meter=0.40, world_uv=True)
    _add_box_mesh(stage, "/World/Cabin/WallEast_HumanDoorHeader", (-1.5, -1.27, 2.42), (t, 0.90, 0.60), wood_siding_mat, uv_per_meter=0.40, world_uv=True)
    _add_box_mesh(stage, "/World/Cabin/WallEast_BetweenDoors", (-1.5, -0.56, wh * 0.5), (t, 0.52, wh), wood_siding_mat, uv_per_meter=0.40, world_uv=True)
    _add_box_mesh(stage, "/World/Cabin/WallEast_DoorHeader", (-1.5, 0.0, 1.69), (t, 0.60, 2.06), wood_siding_mat, uv_per_meter=0.40, world_uv=True)
    _add_box_mesh(stage, "/World/Cabin/WallEast_Mid", (-1.5, 0.575, wh * 0.5), (t, 0.55, wh), wood_siding_mat, uv_per_meter=0.40, world_uv=True)
    _add_box_mesh(stage, "/World/Cabin/WallEast_WinSill", (-1.5, 1.40, 0.39), (t, 1.10, 0.78), wood_siding_mat, uv_per_meter=0.40, world_uv=True)
    _add_box_mesh(stage, "/World/Cabin/WallEast_WinHeader", (-1.5, 1.40, 2.35), (t, 1.10, 0.74), wood_siding_mat, uv_per_meter=0.40, world_uv=True)
    _add_box_mesh(stage, "/World/Cabin/WallEast_North", (-1.5, 2.225, wh * 0.5), (t, 0.55, wh), wood_siding_mat, uv_per_meter=0.40, world_uv=True)

    # Warm honey-pine interior wall liners (8 mm, collide=False) around windows & walls + baseboards
    in_lin = (
        ("InWest_SC", (-5.405, -2.275, wh * 0.5), (0.012, 0.45, wh)),
        ("InWest_WS", (-5.405, -1.60, 0.425), (0.012, 0.90, 0.85)),
        ("InWest_WH_S", (-5.405, -1.60, 2.335), (0.012, 0.90, 0.77)),
        ("InWest_C", (-5.405, 0.0, wh * 0.5), (0.012, 2.30, wh)),
        ("InWest_WN", (-5.405, 1.60, 0.425), (0.012, 0.90, 0.85)),
        ("InWest_WH_N", (-5.405, 1.60, 2.335), (0.012, 0.90, 0.77)),
        ("InWest_NC", (-5.405, 2.275, wh * 0.5), (0.012, 0.45, wh)),
        ("InSouth_W", (-4.975, -2.405, wh * 0.5), (1.05, 0.012, wh)),
        ("InSouth_S", (-3.50, -2.405, 0.39), (1.90, 0.012, 0.78)),
        ("InSouth_H", (-3.50, -2.405, 2.35), (1.90, 0.012, 0.74)),
        ("InSouth_E", (-2.025, -2.405, wh * 0.5), (1.05, 0.012, wh)),
        ("InNorth_W", (-4.975, 2.405, wh * 0.5), (1.05, 0.012, wh)),
        ("InNorth_S", (-3.50, 2.405, 0.39), (1.90, 0.012, 0.78)),
        ("InNorth_H", (-3.50, 2.405, 2.35), (1.90, 0.012, 0.74)),
        ("InNorth_E", (-2.025, 2.405, wh * 0.5), (1.05, 0.012, wh)),
        ("InEast_S", (-1.595, -2.11, wh * 0.5), (0.012, 0.78, wh)),
        ("InEast_HD", (-1.595, -1.27, 2.42), (0.012, 0.90, 0.60)),
        ("InEast_BD", (-1.595, -0.56, wh * 0.5), (0.012, 0.52, wh)),
        ("InEast_PD", (-1.595, 0.0, 1.69), (0.012, 0.60, 2.06)),
        ("InEast_M", (-1.595, 0.575, wh * 0.5), (0.012, 0.55, wh)),
        ("InEast_WS", (-1.595, 1.40, 0.39), (0.012, 1.10, 0.78)),
        ("InEast_WH", (-1.595, 1.40, 2.35), (0.012, 1.10, 0.74)),
        ("InEast_N", (-1.595, 2.225, wh * 0.5), (0.012, 0.55, wh)),
    )
    for lname, lc, ls in in_lin:
        _add_box_mesh(stage, f"/World/Cabin/{lname}", lc, ls, wood_wall_in_mat, uv_per_meter=0.42, collide=False, world_uv=True)

    # Interior baseboards (h=0.10) & corner trim
    for bname, bc, bs in (
        ("BaseIn_W", (-5.39, 0.0, 0.09), (0.03, 4.82, 0.10)),
        ("BaseIn_S", (-3.50, -2.39, 0.09), (3.84, 0.03, 0.10)),
        ("BaseIn_N", (-3.50, 2.39, 0.09), (3.84, 0.03, 0.10)),
        ("BaseIn_EN", (-1.61, 1.40, 0.09), (0.03, 2.04, 0.10)),
    ):
        _add_box_mesh(stage, f"/World/Cabin/{bname}", bc, bs, wood_trim_in_mat, uv_per_meter=0.6, collide=False, world_uv=True)

    # Stone foundation plinth (h=0.18 m, 0.04 m proud of siding) grounding cabin walls to earth
    for pname, pc, ps in (
        ("Plinth_W", (-5.54, 0.0, 0.08), (0.24, 5.20, 0.20)),
        ("Plinth_S", (-3.50, -2.54, 0.08), (4.20, 0.24, 0.20)),
        ("Plinth_N", (-3.50, 2.54, 0.08), (4.20, 0.24, 0.20)),
        ("Plinth_EN", (-1.46, 1.44, 0.08), (0.22, 2.28, 0.20)),
    ):
        _add_box_mesh(stage, f"/World/Cabin/{pname}", pc, ps, plinth_stone_mat, uv_per_meter=0.85, collide=False, world_uv=True)

    # Corner posts with VERTICAL grain (uv_rotate_90=True) + fascia beams
    for i, (px, py) in enumerate(((-5.5, -2.5), (-5.5, 2.5), (-1.5, -2.5), (-1.5, 2.5))):
        _add_box_mesh(stage, f"/World/Cabin/CornerPost_{i}", (px, py, wh * 0.5), (0.24, 0.24, wh + 0.04), wood_trim_out_mat, uv_per_meter=0.5, uv_rotate_90=True, world_uv=True)
    for b_idx, (by, blen) in enumerate(((-2.15, 0.86), (-0.56, 0.52), (1.44, 2.28))):
        _add_box_mesh(stage, f"/World/Cabin/BeamEast_0_{b_idx}", (-1.42, by, 0.08), (0.08, blen, 0.14), wood_trim_out_mat, uv_per_meter=0.45, collide=False, world_uv=True)
    _add_box_mesh(stage, "/World/Cabin/BeamEast_1", (-1.42, 0.0, 2.66), (0.08, 5.16, 0.14), wood_trim_out_mat, uv_per_meter=0.45, collide=False, world_uv=True)
    _add_box_mesh(stage, "/World/Cabin/BeamSouth_1", (-3.5, -2.58, 2.66), (4.16, 0.08, 0.14), wood_trim_out_mat, uv_per_meter=0.45, collide=False, world_uv=True)

    # East window (keeping canonical /World/Cabin/WindowGlass path)
    _add_window_assembly(
        stage, prefix="Win", glass_path="/World/Cabin/WindowGlass",
        axis="x", wall_coord=-1.5, u_center=1.40, u_width=1.10, z_center=1.38, z_height=1.20,
        trim_out_mat=wood_trim_out_mat, trim_in_mat=wood_trim_in_mat, glass_mat=glass_mat,
        wall_thickness=t, n_vert_mullions=1, ext_sign=1.0,
    )

    # Human door outer/inner trim & oak threshold sill
    for dname, dc, ds, dmat, col in (
        ("HumanDoorTrim_T", (-1.41, -1.27, 2.14), (0.10, 1.02, 0.09), wood_trim_out_mat, False),
        ("HumanDoorTrim_S", (-1.41, -1.75, 1.08), (0.10, 0.09, 2.12), wood_trim_out_mat, False),
        ("HumanDoorTrim_N", (-1.41, -0.79, 1.08), (0.10, 0.09, 2.12), wood_trim_out_mat, False),
        ("HumanDoorTrimIn_T", (-1.59, -1.27, 2.14), (0.10, 1.02, 0.09), wood_trim_in_mat, False),
        ("HumanDoorTrimIn_S", (-1.59, -1.75, 1.08), (0.10, 0.09, 2.12), wood_trim_in_mat, False),
        ("HumanDoorTrimIn_N", (-1.59, -0.79, 1.08), (0.10, 0.09, 2.12), wood_trim_in_mat, False),
        ("HumanDoorSill", (-1.50, -1.27, 0.05), (0.28, 0.94, 0.06), wood_trim_out_mat, True),
    ):
        _add_box_mesh(stage, f"/World/Cabin/{dname}", dc, ds, dmat, uv_per_meter=0.6, collide=col, world_uv=True)

    # Hinged Half-Lite Cottage Human Door (kinematic hinge-pivoted leaf at (-1.50, -1.70, 0.08))
    hleaf = UsdGeom.Xform.Define(stage, "/World/Cabin/HumanDoorLeaf")
    hxf = UsdGeom.Xformable(hleaf.GetPrim())
    hxf.AddTranslateOp().Set(Gf.Vec3d(-1.50, -1.70, 0.08))
    hxf.AddRotateZOp().Set(0.0)
    UsdPhysics.RigidBodyAPI.Apply(hleaf.GetPrim()).CreateKinematicEnabledAttr(True)
    UsdPhysics.MassAPI.Apply(hleaf.GetPrim()).CreateMassAttr(18.0)

    leaf_col = _add_box_mesh(
        stage, "/World/Cabin/HumanDoorLeaf/Collider", (0.0, 0.43, 1.00), (0.06, 0.86, 2.00),
        None, collide=True,
    )
    leaf_col.CreatePurposeAttr(UsdGeom.Tokens.guide)
    UsdPhysics.MeshCollisionAPI.Apply(leaf_col.GetPrim()).CreateApproximationAttr("boundingCube")

    for lname, lc, ls, lmat in (
        ("PanelLower", (0.0, 0.43, 0.46), (0.042, 0.68, 0.78), walnut_mat),
        ("PanelMold_T", (0.026, 0.43, 0.84), (0.012, 0.70, 0.03), wood_trim_out_mat),
        ("PanelMold_B", (0.026, 0.43, 0.14), (0.012, 0.70, 0.03), wood_trim_out_mat),
        ("Stile_S", (0.0, 0.055, 1.00), (0.06, 0.11, 2.00), wood_trim_out_mat),
        ("Stile_N", (0.0, 0.805, 1.00), (0.06, 0.11, 2.00), wood_trim_out_mat),
        ("Rail_Bottom", (0.0, 0.43, 0.07), (0.06, 0.86, 0.14), wood_trim_out_mat),
        ("Rail_Mid", (0.0, 0.43, 0.94), (0.06, 0.86, 0.14), wood_trim_out_mat),
        ("Rail_Top", (0.0, 0.43, 1.94), (0.06, 0.86, 0.12), wood_trim_out_mat),
        ("DoorMullion_V", (0.0, 0.43, 1.445), (0.045, 0.035, 0.87), wood_trim_out_mat),
        ("DoorMullion_H", (0.0, 0.43, 1.445), (0.045, 0.64, 0.035), wood_trim_out_mat),
    ):
        _add_box_mesh(
            stage, f"/World/Cabin/HumanDoorLeaf/{lname}", lc, ls, lmat,
            uv_per_meter=0.75, collide=False, world_uv=True,
        )
    _add_box_mesh(
        stage, "/World/Cabin/HumanDoorLeaf/DoorGlass", (0.0, 0.43, 1.445), (0.015, 0.64, 0.87),
        glass_mat, collide=False, no_shadow=True,
    )

    # Brass plates, rosettes, spindles & doorknobs (both sides) + 2 iron hinge barrels
    for side_tag, sx_sign in (("Ext", 1.0), ("Int", -1.0)):
        _add_box_mesh(
            stage, f"/World/Cabin/HumanDoorLeaf/KnobPlate_{side_tag}",
            (sx_sign * 0.035, 0.76, 0.94), (0.012, 0.055, 0.16), brass_mat, collide=False,
        )
        spindle = UsdGeom.Cylinder.Define(stage, f"/World/Cabin/HumanDoorLeaf/KnobSpindle_{side_tag}")
        spindle.CreateHeightAttr(0.036)
        spindle.CreateRadiusAttr(0.010)
        spindle.CreateAxisAttr(UsdGeom.Tokens.x)
        UsdGeom.Xformable(spindle.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(sx_sign * 0.050, 0.76, 0.94))
        _bind_mat(spindle.GetPrim(), brass_mat)
        knob = UsdGeom.Sphere.Define(stage, f"/World/Cabin/HumanDoorLeaf/Knob_{side_tag}")
        knob.CreateRadiusAttr(0.028)
        UsdGeom.Xformable(knob.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(sx_sign * 0.072, 0.76, 0.94))
        _bind_mat(knob.GetPrim(), brass_mat)
    for hi, hz in enumerate((0.36, 1.62)):
        hb = UsdGeom.Cylinder.Define(stage, f"/World/Cabin/HumanDoorLeaf/HingeBarrel_{hi}")
        hb.CreateHeightAttr(0.09)
        hb.CreateRadiusAttr(0.012)
        hb.CreateAxisAttr(UsdGeom.Tokens.z)
        UsdGeom.Xformable(hb.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(0.034, 0.0, hz))
        _bind_mat(hb.GetPrim(), iron_mat)

    h_hinge = UsdPhysics.RevoluteJoint.Define(stage, "/World/Cabin/HumanDoorHinge")
    h_hinge.CreateBody0Rel().SetTargets([Sdf.Path("/World/Cabin/WallEast_South")])
    h_hinge.CreateBody1Rel().SetTargets([Sdf.Path("/World/Cabin/HumanDoorLeaf")])
    h_hinge.CreateAxisAttr(UsdGeom.Tokens.z)
    h_hinge.CreateLocalPos0Attr(Gf.Vec3f(-1.50, -1.70, 1.08))
    h_hinge.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 1.00))
    h_hinge.CreateLowerLimitAttr(-90.0)
    h_hinge.CreateUpperLimitAttr(90.0)
    h_drive = UsdPhysics.DriveAPI.Apply(h_hinge.GetPrim(), "angular")
    h_drive.CreateTypeAttr("force")
    h_drive.CreateStiffnessAttr(4.0)
    h_drive.CreateDampingAttr(1.2)
    h_drive.CreateTargetPositionAttr(0.0)

    # Pet-door exterior + interior trim & oak threshold sill
    for dname, dc, ds, dmat, col in (
        ("DoorTrim_T", (-1.40, 0.0, 0.68), (0.08, 0.74, 0.07), wood_trim_out_mat, False),
        ("DoorTrim_S", (-1.40, -0.33, 0.35), (0.08, 0.07, 0.66), wood_trim_out_mat, False),
        ("DoorTrim_N", (-1.40, 0.33, 0.35), (0.08, 0.07, 0.66), wood_trim_out_mat, False),
        ("DoorTrimIn_T", (-1.60, 0.0, 0.68), (0.08, 0.74, 0.07), wood_trim_in_mat, False),
        ("DoorTrimIn_S", (-1.60, -0.33, 0.35), (0.08, 0.07, 0.66), wood_trim_in_mat, False),
        ("DoorTrimIn_N", (-1.60, 0.33, 0.35), (0.08, 0.07, 0.66), wood_trim_in_mat, False),
        ("DoorSill_Pet", (-1.50, 0.0, 0.045), (0.24, 0.64, 0.03), walnut_mat, True),
    ):
        _add_box_mesh(stage, f"/World/Cabin/{dname}", dc, ds, dmat, uv_per_meter=0.6, collide=col, world_uv=True)

    # Hinged Pet-Flap Door (kinematic hinge-pivoted at top Y-axis (-1.5, 0.0, 0.64) — never jams!)
    flap = _add_box_mesh(
        stage, "/World/Cabin/PetDoorFlap", (0.0, 0.0, -0.285), (0.035, 0.54, 0.55),
        walnut_mat, collide=True, uv_per_meter=0.75, world_uv=True,
    )
    f_xf = UsdGeom.Xformable(flap.GetPrim())
    f_xf.AddTranslateOp().Set(Gf.Vec3d(-1.5, 0.0, 0.64))
    f_xf.AddRotateYOp().Set(0.0)
    UsdPhysics.RigidBodyAPI.Apply(flap.GetPrim()).CreateKinematicEnabledAttr(True)
    UsdPhysics.MeshCollisionAPI.Apply(flap.GetPrim()).CreateApproximationAttr("boundingCube")
    UsdPhysics.MassAPI.Apply(flap.GetPrim()).CreateMassAttr(0.6)

    hinge = UsdPhysics.RevoluteJoint.Define(stage, "/World/Cabin/PetDoorHinge")
    hinge.CreateBody0Rel().SetTargets([Sdf.Path("/World/Cabin/WallEast_DoorHeader")])
    hinge.CreateBody1Rel().SetTargets([Sdf.Path("/World/Cabin/PetDoorFlap")])
    hinge.CreateAxisAttr(UsdGeom.Tokens.y)
    hinge.CreateLocalPos0Attr(Gf.Vec3f(-1.5, 0.0, 0.64))
    hinge.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))
    hinge.CreateLowerLimitAttr(-75.0)
    hinge.CreateUpperLimitAttr(75.0)
    drive = UsdPhysics.DriveAPI.Apply(hinge.GetPrim(), "angular")
    drive.CreateTypeAttr("force")
    drive.CreateStiffnessAttr(1.5)
    drive.CreateDampingAttr(0.35)
    drive.CreateTargetPositionAttr(0.0)

    # Overhanging Pitched Roof Occluder (EXACT geometry consumed by Warp raycast!)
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
    pv.Set([Gf.Vec2f(0, 0), Gf.Vec2f(2.2, 0), Gf.Vec2f(4.4, 0), Gf.Vec2f(0, 4.8), Gf.Vec2f(2.2, 4.8), Gf.Vec2f(4.4, 4.8)])
    _bind_mat(roof.GetPrim(), roof_mat)
    UsdPhysics.CollisionAPI.Apply(roof.GetPrim())

    # Architectural roof wrap: fascia boards, ridge cap, rake boards, rafter tails, ceiling & collar ties
    _add_box_mesh(stage, "/World/Cabin/Fascia_E", (-1.04, 0.0, 2.46), (0.05, 5.96, 0.16), wood_trim_out_mat, uv_per_meter=0.5, collide=False, world_uv=True)
    _add_box_mesh(stage, "/World/Cabin/Fascia_W", (-5.96, 0.0, 2.46), (0.05, 5.96, 0.16), wood_trim_out_mat, uv_per_meter=0.5, collide=False, world_uv=True)
    _add_box_mesh(stage, "/World/Cabin/RidgeCap", (-3.50, 0.0, 3.63), (0.20, 5.98, 0.08), roof_mat, uv_per_meter=0.6, collide=False, world_uv=True)
    # 7 exposed rafter tails along East/West eaves
    for ri in range(7):
        ry = -2.70 + ri * (5.40 / 6.0)
        _add_box_mesh(stage, f"/World/Cabin/RafterTail_E_{ri}", (-1.28, ry, 2.52), (0.48, 0.08, 0.11), wood_trim_out_mat, uv_per_meter=0.6, collide=False, world_uv=True)
        _add_box_mesh(stage, f"/World/Cabin/RafterTail_W_{ri}", (-5.72, ry, 2.52), (0.48, 0.08, 0.11), wood_trim_out_mat, uv_per_meter=0.6, collide=False, world_uv=True)
    # Solid gable rake bargeboards
    for sname, sy in (("S", -2.94), ("N", 2.94)):
        for side_tag, p0, p1 in (
            ("W", (-5.96, sy, 2.50), (-3.50, sy, 3.60)),
            ("E", (-1.04, sy, 2.50), (-3.50, sy, 3.60)),
        ):
            _add_tapered_limb(stage, f"/World/Cabin/Rake_{sname}_{side_tag}", p0, p1, 0.065, 0.065, wood_trim_out_mat, sides=4, segs=1, bow=(0.0, 0.0, 0.0))

    # Interior warm honey-pine plank ceiling soffit + 3 exposed collar ties + ridge beam
    for s_tag, p_lo, p_hi in (("W", (-5.42, 0.0, 2.66), (-3.50, 0.0, 3.52)), ("E", (-1.58, 0.0, 2.66), (-3.50, 0.0, 3.52))):
        dx = p_hi[0] - p_lo[0]
        dz = p_hi[2] - p_lo[2]
        ang_deg = math.degrees(math.atan2(dz, dx))
        slen = math.hypot(dx, dz)
        ceil = _add_box_mesh(stage, f"/World/Cabin/CeilingIn_{s_tag}", (0.0, 0.0, 0.0), (slen, 4.86, 0.04), wood_wall_in_mat, uv_per_meter=0.45, collide=False, world_uv=True)
        cxf = UsdGeom.Xformable(ceil.GetPrim())
        cxf.AddTranslateOp().Set(Gf.Vec3d(0.5 * (p_lo[0] + p_hi[0]), 0.0, 0.5 * (p_lo[2] + p_hi[2])))
        cxf.AddRotateYOp().Set(-ang_deg)
    _add_box_mesh(stage, "/World/Cabin/RidgeBeamIn", (-3.50, 0.0, 3.44), (0.14, 4.92, 0.16), wood_trim_in_mat, uv_per_meter=0.5, collide=False, world_uv=True)
    for ti, ty in enumerate((-1.40, 0.0, 1.40)):
        _add_box_mesh(stage, f"/World/Cabin/CollarTie_{ti}", (-3.50, ty, 2.60), (3.86, 0.12, 0.14), wood_trim_in_mat, uv_per_meter=0.5, collide=False, world_uv=True)

    # Solid UV-mapped Gable prisms (eliminates flat untextured brown triangles!)
    _add_prism_gable(stage, "/World/Cabin/Gable_South", -2.50, 0.18, -5.58, -1.42, 2.66, 3.60, wood_siding_mat, uv_per_meter=0.40)
    _add_prism_gable(stage, "/World/Cabin/Gable_North", 2.50, 0.18, -5.58, -1.42, 2.66, 3.60, wood_siding_mat, uv_per_meter=0.40)

    # Stone Hearth with soot-blackened firebrick liner, hand-hewn timber mantel & chimney cap
    UsdGeom.Xform.Define(stage, "/World/Cabin/Hearth")
    _add_box_mesh(stage, "/World/Cabin/Hearth/Base", (-4.82, 0.0, 0.085), (1.12, 1.46, 0.15), stone_mat, uv_per_meter=0.8, world_uv=True)
    _add_box_mesh(stage, "/World/Cabin/Hearth/Back", (-5.28, 0.0, 0.68), (0.28, 1.32, 1.16), stone_mat, uv_per_meter=0.8, world_uv=True)
    _add_box_mesh(stage, "/World/Cabin/Hearth/SideS", (-4.86, -0.56, 0.56), (0.74, 0.24, 0.94), stone_mat, uv_per_meter=0.8, world_uv=True)
    _add_box_mesh(stage, "/World/Cabin/Hearth/SideN", (-4.86, 0.56, 0.56), (0.74, 0.24, 0.94), stone_mat, uv_per_meter=0.8, world_uv=True)
    # Soot-blackened interior firebrick liner
    _add_box_mesh(stage, "/World/Cabin/Hearth/FireBack", (-5.12, 0.0, 0.56), (0.04, 0.88, 0.88), firebrick_mat, collide=False, world_uv=True)
    _add_box_mesh(stage, "/World/Cabin/Hearth/FireSideS", (-4.82, -0.43, 0.56), (0.58, 0.04, 0.88), firebrick_mat, collide=False, world_uv=True)
    _add_box_mesh(stage, "/World/Cabin/Hearth/FireSideN", (-4.82, 0.43, 0.56), (0.58, 0.04, 0.88), firebrick_mat, collide=False, world_uv=True)
    _add_box_mesh(stage, "/World/Cabin/Hearth/FireFloor", (-4.84, 0.0, 0.165), (0.60, 0.86, 0.03), firebrick_mat, collide=False, world_uv=True)
    # Hand-hewn timber mantel beam + 2 corbels
    _add_box_mesh(stage, "/World/Cabin/Hearth/Mantel", (-4.82, 0.0, 1.12), (0.42, 1.56, 0.16), walnut_mat, uv_per_meter=0.55, world_uv=True)
    _add_box_mesh(stage, "/World/Cabin/Hearth/Corbel_S", (-4.70, -0.56, 0.98), (0.20, 0.12, 0.16), walnut_mat, collide=False, world_uv=True)
    _add_box_mesh(stage, "/World/Cabin/Hearth/Corbel_N", (-4.70, 0.56, 0.98), (0.20, 0.12, 0.16), walnut_mat, collide=False, world_uv=True)
    # Chimney breast + roof flashing collar + stone cap + terracotta flue pot
    _add_box_mesh(stage, "/World/Cabin/Hearth/Chimney", (-5.12, 0.0, 2.75), (0.68, 0.82, 3.10), stone_mat, uv_per_meter=0.7, world_uv=True)
    _add_box_mesh(stage, "/World/Cabin/Hearth/Flashing", (-5.12, 0.0, 2.94), (0.86, 1.00, 0.10), iron_mat, collide=False)
    _add_box_mesh(stage, "/World/Cabin/Hearth/ChimneyCap", (-5.12, 0.0, 4.34), (0.82, 0.96, 0.10), plinth_stone_mat, collide=False, world_uv=True)
    flue = UsdGeom.Cylinder.Define(stage, "/World/Cabin/Hearth/FluePot")
    flue.CreateHeightAttr(0.30)
    flue.CreateRadiusAttr(0.14)
    flue.CreateAxisAttr(UsdGeom.Tokens.z)
    UsdGeom.Xformable(flue.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(-5.12, 0.0, 4.52))
    _bind_mat(flue.GetPrim(), terracotta_mat)

    # Dark wrought-iron grate (doNotCastShadows=True to avoid harsh striped shadow lines)
    for gi, gy in enumerate((-0.20, -0.10, 0.0, 0.10, 0.20)):
        _add_box_mesh(stage, f"/World/Cabin/Hearth/GrateBar_{gi}", (-4.84, gy, 0.205), (0.34, 0.018, 0.018), iron_mat, collide=False, no_shadow=True)

    # Glowing charcoal/ash mound + Bark007 charred logs
    for ci, (cx, cy, cz, cr) in enumerate((
        (-4.84, 0.0, 0.20, (0.14, 0.22, 0.045)),
        (-4.80, -0.12, 0.19, (0.09, 0.11, 0.038)),
        (-4.86, 0.13, 0.19, (0.10, 0.12, 0.040)),
    )):
        coal = UsdGeom.Sphere.Define(stage, f"/World/Cabin/Hearth/Coal_{ci}")
        coal.CreateRadiusAttr(1.0)
        cxf = UsdGeom.Xformable(coal.GetPrim())
        cxf.AddTranslateOp().Set(Gf.Vec3d(cx, cy, cz))
        cxf.AddScaleOp().Set(Gf.Vec3f(*cr))
        _bind_mat(coal.GetPrim(), coal_mat)
        _no_shadow(coal.GetPrim())

    for i, (ly, lrot, lpitch) in enumerate(((-0.08, 22.0, 14.0), (0.08, -28.0, 16.0), (0.0, 68.0, 10.0))):
        log = _add_uv_log_mesh(stage, f"/World/Cabin/Hearth/Log_{i}", 0.56, 0.052, char_log_mat, sides=10)
        lxf = UsdGeom.Xformable(log.GetPrim())
        lxf.AddTranslateOp().Set(Gf.Vec3d(-4.85, ly, 0.24 + i * 0.02))
        lxf.AddRotateZOp().Set(lrot)
        lxf.AddRotateYOp().Set(lpitch)
        _no_shadow(log.GetPrim())

    # 6 crossed feathered RGBA flame cards (ZERO geometric traffic cones & ZERO black shadows!)
    flame_cards = (
        ((-4.85, 0.00, 0.44), 0.34, 0.44, 0.0),
        ((-4.85, 0.00, 0.45), 0.32, 0.46, 58.0),
        ((-4.85, 0.00, 0.43), 0.30, 0.40, 118.0),
        ((-4.82, -0.10, 0.38), 0.22, 0.32, 24.0),
        ((-4.83, 0.11, 0.39), 0.24, 0.34, -32.0),
        ((-4.90, 0.02, 0.42), 0.26, 0.38, 86.0),
    )
    for fi, (fpos, fw, fh, fyaw) in enumerate(flame_cards):
        hw = fw * 0.5
        hh = fh * 0.5
        card = UsdGeom.Mesh.Define(stage, f"/World/Cabin/Hearth/FireCard_{fi}")
        card.CreatePointsAttr([
            Gf.Vec3f(0.0, -hw, -hh), Gf.Vec3f(0.0, hw, -hh),
            Gf.Vec3f(0.0, hw, hh), Gf.Vec3f(0.0, -hw, hh),
        ])
        card.CreateFaceVertexCountsAttr([4])
        card.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        card.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        pv = UsdGeom.PrimvarsAPI(card).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
        pv.Set([Gf.Vec2f(0.0, 0.0), Gf.Vec2f(1.0, 0.0), Gf.Vec2f(1.0, 1.0), Gf.Vec2f(0.0, 1.0)])
        fxf = UsdGeom.Xformable(card.GetPrim())
        fxf.AddTranslateOp().Set(Gf.Vec3d(*fpos))
        fxf.AddRotateZOp().Set(float(fyaw))
        fxf.AddScaleOp().Set(Gf.Vec3f(1.0, 1.0, 1.0))
        _bind_mat(card.GetPrim(), flame_mat)
        _no_shadow(card.GetPrim())

    # Delicate rising chimney smoke puffs above FluePot (zero white snowballs: opacity=0.20!)
    UsdGeom.Xform.Define(stage, "/World/Cabin/Hearth/ChimneySmoke")
    for pi in range(6):
        pf = UsdGeom.Sphere.Define(stage, f"/World/Cabin/Hearth/ChimneySmoke/Puff_{pi}")
        pf.CreateRadiusAttr(0.08 + pi * 0.022)
        pxf = UsdGeom.Xformable(pf.GetPrim())
        pxf.AddTranslateOp().Set(Gf.Vec3d(-5.12 + pi * 0.06, pi * 0.04, 4.72 + pi * 0.23))
        pxf.AddScaleOp().Set(Gf.Vec3f(1.0, 1.0, 1.0))
        _bind_mat(pf.GetPrim(), smoke_mat)
        _no_shadow(pf.GetPrim())

    # Firewood stack beside south hearth cheek + wrought-iron hearth tool stand on north side
    UsdGeom.Xform.Define(stage, "/World/Cabin/Hearth/FirewoodStack")
    fw_layout = (
        (-5.04, -0.94, 0.10), (-5.04, -1.07, 0.10), (-5.04, -1.20, 0.10),
        (-5.04, -1.00, 0.19), (-5.04, -1.14, 0.19), (-5.04, -1.07, 0.27),
    )
    for fi, (lx, ly, lz) in enumerate(fw_layout):
        flog = _add_uv_log_mesh(stage, f"/World/Cabin/Hearth/FirewoodStack/Log_{fi}", 0.40, 0.052, branch_bark_mat, sides=10)
        flxf = UsdGeom.Xformable(flog.GetPrim())
        flxf.AddTranslateOp().Set(Gf.Vec3d(lx, ly, lz))
        flxf.AddRotateZOp().Set(float((fi * 7 - 10) * 0.6))

    # Mantel storytelling props (terracotta mug & brass candlestick)
    mug = UsdGeom.Cylinder.Define(stage, "/World/Cabin/Hearth/MantelMug")
    mug.CreateHeightAttr(0.095)
    mug.CreateRadiusAttr(0.038)
    mug.CreateAxisAttr(UsdGeom.Tokens.z)
    UsdGeom.Xformable(mug.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(-4.78, 0.42, 1.248))
    _bind_mat(mug.GetPrim(), terracotta_mat)
    cstick = UsdGeom.Cylinder.Define(stage, "/World/Cabin/Hearth/MantelCandlestick")
    cstick.CreateHeightAttr(0.14)
    cstick.CreateRadiusAttr(0.024)
    cstick.CreateAxisAttr(UsdGeom.Tokens.z)
    UsdGeom.Xformable(cstick.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(-4.78, -0.45, 1.27))
    _bind_mat(cstick.GetPrim(), brass_mat)

    UsdGeom.Xform.Define(stage, "/World/Cabin/Hearth/HearthTools")
    tbase = UsdGeom.Cylinder.Define(stage, "/World/Cabin/Hearth/HearthTools/Base")
    tbase.CreateHeightAttr(0.025)
    tbase.CreateRadiusAttr(0.095)
    tbase.CreateAxisAttr(UsdGeom.Tokens.z)
    UsdGeom.Xformable(tbase.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(-4.95, 0.84, 0.052))
    _bind_mat(tbase.GetPrim(), iron_mat)
    trod = UsdGeom.Cylinder.Define(stage, "/World/Cabin/Hearth/HearthTools/StandRod")
    trod.CreateHeightAttr(0.68)
    trod.CreateRadiusAttr(0.011)
    trod.CreateAxisAttr(UsdGeom.Tokens.z)
    UsdGeom.Xformable(trod.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(-4.95, 0.84, 0.39))
    _bind_mat(trod.GetPrim(), iron_mat)
    # Poker + shovel hanging gently from top crossbar
    _add_box_mesh(stage, "/World/Cabin/Hearth/HearthTools/Crossbar", (-4.95, 0.84, 0.72), (0.02, 0.14, 0.018), iron_mat, collide=False)
    poker = UsdGeom.Cylinder.Define(stage, "/World/Cabin/Hearth/HearthTools/Poker")
    poker.CreateHeightAttr(0.56)
    poker.CreateRadiusAttr(0.0065)
    poker.CreateAxisAttr(UsdGeom.Tokens.z)
    UsdGeom.Xformable(poker.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(-4.95, 0.79, 0.43))
    _bind_mat(poker.GetPrim(), iron_mat)
    shovel_rod = UsdGeom.Cylinder.Define(stage, "/World/Cabin/Hearth/HearthTools/ShovelRod")
    shovel_rod.CreateHeightAttr(0.52)
    shovel_rod.CreateRadiusAttr(0.0065)
    shovel_rod.CreateAxisAttr(UsdGeom.Tokens.z)
    UsdGeom.Xformable(shovel_rod.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(-4.95, 0.89, 0.45))
    _bind_mat(shovel_rod.GetPrim(), iron_mat)
    _add_box_mesh(stage, "/World/Cabin/Hearth/HearthTools/ShovelBlade", (-4.95, 0.89, 0.16), (0.010, 0.085, 0.105), iron_mat, collide=False)

    # CRITICAL RTX GUARDRAIL: keep TreatAsPoint=True so DoorGlass shows zero opaque sphere disk!
    light = UsdLux.SphereLight.Define(stage, "/World/Cabin/Hearth/HearthLight")
    light.CreateRadiusAttr(0.18)
    light.CreateTreatAsPointAttr(True)
    light.CreateColorAttr(Gf.Vec3f(1.0, 0.54, 0.18))
    light.CreateIntensityAttr(24000.0)
    light.CreateSpecularAttr(0.40)
    light.CreateEnableColorTemperatureAttr(True)
    light.CreateColorTemperatureAttr(2000.0)
    light.GetPrim().CreateAttribute("visibleInPrimaryRay", Sdf.ValueTypeNames.Bool).Set(False)
    UsdGeom.Xformable(light.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(-4.60, 0.0, 0.56))

    # 10 tiny 5 mm rising glowing sparks (doNotCastShadows=True)
    spark_mat = create_pbr_material(
        stage, "/World/Looks/HearthEmber",
        base_color=(1.0, 0.42, 0.08), roughness=0.4, emissive=(12.0, 3.8, 0.3),
    )
    spark_pts = (
        (-4.78, -0.13, 0.58), (-4.88, 0.15, 0.68), (-4.80, 0.04, 0.78),
        (-4.90, -0.05, 0.64), (-4.83, 0.09, 0.54), (-4.86, -0.10, 0.73),
        (-4.79, 0.02, 0.85), (-4.91, 0.12, 0.59), (-4.84, -0.02, 0.62),
        (-4.87, -0.15, 0.66),
    )
    for ei, epos in enumerate(spark_pts):
        em = UsdGeom.Sphere.Define(stage, f"/World/Cabin/Hearth/Ember_{ei}")
        em.CreateRadiusAttr(0.0055)
        UsdGeom.Xformable(em.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(*epos))
        _bind_mat(em.GetPrim(), spark_mat)
        _no_shadow(em.GetPrim())

    # 4 cozy individual wicker sleeping beds (one per marmoset) + woven hearth rug
    basket_src = PROPS_DIR / "wicker_basket_01.usdc"
    for bi, (bname, cname, bx, by, byaw, _tint) in enumerate(CABIN_SLEEPING_BEDS):
        if basket_src.exists():
            bk = UsdGeom.Xform.Define(stage, f"/World/Cabin/{bname}")
            bk.GetPrim().GetReferences().AddReference(str(basket_src))
            bxf = UsdGeom.Xformable(bk.GetPrim())
            bxf.AddTranslateOp().Set(Gf.Vec3d(bx, by, 0.04))
            bxf.AddRotateZOp().Set(float(byaw))
            bxf.AddScaleOp().Set(Gf.Vec3f(1.25, 1.25, 1.15))

        # Fitted woven linen cushion strictly inside each basket (zero clipping!)
        mat_c = fleece_mat
        if bi > 0:
            mp = stage.GetPrimAtPath(f"/World/Looks/NestFleeceMat_{bi}")
            if mp.IsValid():
                mat_c = UsdShade.Material(mp)
        cushion = _add_rounded_cushion_mesh(stage, f"/World/Cabin/{cname}", 0.145, 0.145, 0.036, mat_c)
        csxf = UsdGeom.Xformable(cushion.GetPrim())
        csxf.AddTranslateOp().Set(Gf.Vec3d(bx, by, 0.095))

    _add_rug_box(stage, "/World/Cabin/HearthRug", (-3.65, 0.0, 0.044), (1.30, 1.75, 0.008), rug_mat)

    _add_box_mesh(stage, "/World/Cabin/WindowPerch", (-1.78, 1.40, 0.72), (0.42, 1.18, 0.05), wood_floor_mat, uv_per_meter=0.7, world_uv=True, board_seed=618)
    _add_box_mesh(stage, "/World/Cabin/PerchBracket_S", (-1.72, 0.92, 0.56), (0.30, 0.06, 0.28), wood_trim_in_mat, uv_per_meter=0.7, world_uv=True)
    _add_box_mesh(stage, "/World/Cabin/PerchBracket_N", (-1.72, 1.88, 0.56), (0.30, 0.06, 0.28), wood_trim_in_mat, uv_per_meter=0.7, world_uv=True)
    _add_box_mesh(stage, "/World/Cabin/SouthWindowPerch", (-3.50, -2.20, 0.72), (1.96, 0.36, 0.05), wood_floor_mat, uv_per_meter=0.7, world_uv=True, board_seed=619)
    _add_box_mesh(stage, "/World/Cabin/SouthPerchBracket_W", (-4.18, -2.24, 0.56), (0.06, 0.28, 0.28), wood_trim_in_mat, uv_per_meter=0.7, world_uv=True)
    _add_box_mesh(stage, "/World/Cabin/SouthPerchBracket_E", (-2.82, -2.24, 0.56), (0.06, 0.28, 0.28), wood_trim_in_mat, uv_per_meter=0.7, world_uv=True)

    # Primate-safe interior climbing ramps (with grip cleats) + braided sisal ropes
    def _add_climbing_ramp(name: str, p0: tuple[float, float, float], p1: tuple[float, float, float], width: float, n_cleats: int) -> None:
        r_root = UsdGeom.Xform.Define(stage, f"/World/Cabin/{name}")
        a = Gf.Vec3d(*p0)
        b = Gf.Vec3d(*p1)
        d = b - a
        rlen = float(d.GetLength())
        mid = (a + b) * 0.5
        fwd = d / max(rlen, 1e-4)
        up_ref = Gf.Vec3d(0.0, 0.0, 1.0)
        side = (up_ref ^ fwd).GetNormalized()
        nrm = (fwd ^ side).GetNormalized()
        rot_m = Gf.Matrix4d(
            fwd[0], fwd[1], fwd[2], 0.0,
            side[0], side[1], side[2], 0.0,
            nrm[0], nrm[1], nrm[2], 0.0,
            0.0, 0.0, 0.0, 1.0,
        )
        q = rot_m.ExtractRotationQuat()
        rxf = UsdGeom.Xformable(r_root.GetPrim())
        rxf.AddTranslateOp().Set(mid)
        rxf.AddOrientOp().Set(Gf.Quatf(float(q.GetReal()), *(float(c) for c in q.GetImaginary())))
        _add_box_mesh(stage, f"/World/Cabin/{name}/Board", (0.0, 0.0, 0.0), (rlen, width, 0.028), wood_trim_in_mat, uv_per_meter=0.8, collide=False, world_uv=True)
        for ci in range(n_cleats):
            tx = -rlen * 0.44 + (rlen * 0.88) * (ci / max(1, n_cleats - 1))
            _add_box_mesh(stage, f"/World/Cabin/{name}/Cleat_{ci}", (tx, 0.0, 0.022), (0.024, width * 0.92, 0.020), walnut_mat, collide=False)

    # Shift ClimbingRamp_South clear of South window glass!
    _add_climbing_ramp("ClimbingRamp_South", (-4.48, -2.18, 0.74), (-4.42, -1.55, 2.54), 0.19, 9)
    _add_climbing_ramp("ClimbingRamp_East", (-1.85, 0.42, 0.06), (-1.80, 0.88, 0.72), 0.18, 5)

    UsdGeom.Xform.Define(stage, "/World/Cabin/ClimbingRope")
    _add_catenary_tube(
        stage, "/World/Cabin/ClimbingRope/Span",
        (-3.50, -1.40, 2.54), (-3.50, 1.40, 2.54), 0.52, 0.022, rope_mat, sisal=True,
    )
    _add_catenary_tube(
        stage, "/World/Cabin/ClimbingRope/Drop",
        (-2.95, 1.85, 2.54), (-2.95, 1.85, 1.25), 0.0, 0.020, rope_mat, sisal=True,
    )
    for ki, kz in enumerate((1.42, 1.78, 2.14)):
        stopper(stage, f"/World/Cabin/ClimbingRope/Knot_{ki}", (-2.95, 1.85, kz), ki * 2.4, rope_mat)

    # Exterior storytelling: East eave gutter + downspout into Bucket_0, coir doormat & window planter
    UsdGeom.Xform.Define(stage, "/World/Cabin/EaveGutter")
    _add_box_mesh(stage, "/World/Cabin/EaveGutter/Trough", (-0.99, 0.0, 2.39), (0.09, 5.96, 0.065), iron_mat, collide=False)
    for hi, hy in enumerate((-2.35, -0.78, 0.78, 2.35)):
        _add_box_mesh(stage, f"/World/Cabin/EaveGutter/Hanger_{hi}", (-1.01, hy, 2.435), (0.05, 0.025, 0.045), iron_mat, collide=False)

    UsdGeom.Xform.Define(stage, "/World/Cabin/Downspout")
    _add_catenary_tube(
        stage, "/World/Cabin/Downspout/Elbow",
        (-0.99, -1.88, 2.38), (-0.85, -1.88, 2.22), 0.0, 0.032, iron_mat, segs=4, sides=8,
    )
    ds_pipe = UsdGeom.Cylinder.Define(stage, "/World/Cabin/Downspout/Pipe")
    ds_pipe.CreateHeightAttr(1.86)
    ds_pipe.CreateRadiusAttr(0.029)
    ds_pipe.CreateAxisAttr(UsdGeom.Tokens.z)
    UsdGeom.Xformable(ds_pipe.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(-0.85, -1.88, 1.31))
    _bind_mat(ds_pipe.GetPrim(), iron_mat)

    _add_box_mesh(stage, "/World/Cabin/CoirDoormat", (-0.98, -1.27, 0.084), (0.48, 0.76, 0.010), walnut_mat, uv_per_meter=2.4, collide=False, world_uv=True)

    UsdGeom.Xform.Define(stage, "/World/Cabin/WindowPlanter")
    _add_box_mesh(stage, "/World/Cabin/WindowPlanter/Box", (-1.35, 1.40, 0.66), (0.22, 1.12, 0.16), wood_trim_out_mat, uv_per_meter=0.9, collide=False, world_uv=True)
    _add_box_mesh(stage, "/World/Cabin/WindowPlanter/Soil", (-1.35, 1.40, 0.73), (0.18, 1.06, 0.03), branch_bark_mat, uv_per_meter=2.0, collide=False, world_uv=True)
    for sp_i, (sy_p, sfname, syaw) in enumerate((
        (1.06, "fern_single_0.usdc", 25.0),
        (1.40, "grass_tuft_0.usdc", 110.0),
        (1.74, "fern_single_0.usdc", 215.0),
    )):
        sprig_src = PROPS_DIR / sfname
        if sprig_src.exists():
            sp_x = UsdGeom.Xform.Define(stage, f"/World/Cabin/WindowPlanter/Sprig_{sp_i}")
            sp_p = sp_x.GetPrim()
            sp_p.GetReferences().AddReference(str(sprig_src))
            sp_p.SetInstanceable(True)
            spxf = UsdGeom.Xformable(sp_p)
            spxf.AddTranslateOp().Set(Gf.Vec3d(-1.35, sy_p, 0.72))
            spxf.AddRotateZOp().Set(syaw)
            spxf.AddScaleOp().Set(Gf.Vec3f(0.68, 0.68, 0.68))

    # Porch Lantern mounted to wall with forged-iron plate, L-arm bracket & glowing amber glass core!
    UsdGeom.Xform.Define(stage, "/World/Cabin/PorchLantern")
    _add_box_mesh(stage, "/World/Cabin/PorchLantern/MountPlate", (-1.405, -0.56, 1.56), (0.025, 0.08, 0.18), iron_mat, collide=False)
    _add_box_mesh(stage, "/World/Cabin/PorchLantern/BracketArm", (-1.33, -0.56, 1.60), (0.17, 0.03, 0.03), iron_mat, collide=False)
    _add_box_mesh(stage, "/World/Cabin/PorchLantern/BracketHook", (-1.26, -0.56, 1.56), (0.022, 0.022, 0.08), iron_mat, collide=False)
    l_src = PROPS_DIR / "wooden_lantern_01.usdc"
    if l_src.exists():
        lm = UsdGeom.Xform.Define(stage, "/World/Cabin/PorchLantern/Model")
        lm.GetPrim().GetReferences().AddReference(str(l_src))
        lmxf = UsdGeom.Xformable(lm.GetPrim())
        lmxf.AddTranslateOp().Set(Gf.Vec3d(-1.26, -0.56, 1.26))
        lmxf.AddRotateZOp().Set(18.0)
        lmxf.AddScaleOp().Set(Gf.Vec3f(1.15, 1.15, 1.15))
        _no_shadow(lm.GetPrim())
    l_glow_mat = stage.GetPrimAtPath("/World/Looks/LanternGlow")
    candle_mat = UsdShade.Material(l_glow_mat) if l_glow_mat.IsValid() else spark_mat
    glow_pane = UsdGeom.Cylinder.Define(stage, "/World/Cabin/PorchLantern/GlowGlass")
    glow_pane.CreateHeightAttr(0.20)
    glow_pane.CreateRadiusAttr(0.068)
    glow_pane.CreateAxisAttr(UsdGeom.Tokens.z)
    UsdGeom.Xformable(glow_pane.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(-1.26, -0.56, 1.38))
    _bind_mat(glow_pane.GetPrim(), candle_mat)
    _no_shadow(glow_pane.GetPrim())
    candle = UsdGeom.Sphere.Define(stage, "/World/Cabin/PorchLantern/CandleFlame")
    candle.CreateRadiusAttr(0.030)
    UsdGeom.Xformable(candle.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(-1.26, -0.56, 1.38))
    _bind_mat(candle.GetPrim(), spark_mat)
    _no_shadow(candle.GetPrim())

    ll = UsdLux.SphereLight.Define(stage, "/World/Cabin/PorchLantern/LanternLight")
    ll.CreateRadiusAttr(0.04)
    ll.CreateTreatAsPointAttr(True)
    ll.CreateColorAttr(Gf.Vec3f(1.0, 0.66, 0.28))
    ll.CreateIntensityAttr(200.0)
    ll.CreateEnableColorTemperatureAttr(True)
    ll.CreateColorTemperatureAttr(2100.0)
    ll.GetPrim().CreateAttribute("visibleInPrimaryRay", Sdf.ValueTypeNames.Bool).Set(False)
    # Place point light just clear of lantern glass center (model itself has doNotCastShadows=True)
    UsdGeom.Xformable(ll.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(-1.20, -0.56, 1.40))

    # Daytime sky-bounce / Night hearth-bounce GI RectLights (above window lintels, zero new lights!)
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
    """Terrain-following weathered horizontal slatted fence with daylight gaps & stream culvert rocks."""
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
        for p_i in range(n_bays + 1):
            offset = -span * 0.5 + p_i * bay_len
            px, py = (offset, oy) if along_x else (ox, offset)
            gz = _terrain_height(px, py)
            post_h = h + 0.18
            _add_box_mesh(
                stage, f"/World/Environment/Fence/Post_{sname}_{p_i}",
                (px, py, gz - 0.10 + post_h * 0.5), (0.16, 0.16, post_h),
                post_mat, uv_per_meter=0.55, uv_rotate_90=True, world_uv=True,
            )
        for b_i in range(n_bays):
            mid = -span * 0.5 + (b_i + 0.5) * bay_len
            cx, cy = (mid, oy) if along_x else (ox, mid)
            gz = _terrain_height(cx, cy)
            # 4 uniform horizontal rustic planks with daylight gaps (no checkerboard rotation!)
            is_stream_crossing = along_x and abs(cx - _stream_x(cy)) < 1.25
            for sl_i in range(4):
                sz_bot = (0.20 if is_stream_crossing else 0.06) + sl_i * 0.295
                psize = (bay_len - 0.12, 0.045, 0.245) if along_x else (0.045, bay_len - 0.12, 0.245)
                _add_box_mesh(
                    stage, f"/World/Environment/Fence/Plank_{sname}_{b_i}_{sl_i}",
                    (cx, cy, max(0.06, gz) + sz_bot + 0.122), psize,
                    fence_mat, uv_per_meter=0.46, uv_rotate_90=True,
                    uv_offset=(b_i * 0.27 + sl_i * 0.19, sl_i * 0.31),
                )
            rsize = (bay_len - 0.04, 0.15, 0.085) if along_x else (0.15, bay_len - 0.04, 0.085)
            _add_box_mesh(
                stage, f"/World/Environment/Fence/RailTop_{sname}_{b_i}",
                (cx, cy, max(0.06, gz) + h - 0.03), rsize,
                post_mat, uv_per_meter=0.5, collide=False, world_uv=True,
            )


def _build_trees_and_props(
    stage: Usd.Stage,
    trunk_bark_mat: UsdShade.Material,
    branch_bark_mat: UsdShade.Material,
    wound_mat: UsdShade.Material,
    gum_mat: UsdShade.Material,
    fungi_mat: UsdShade.Material,
) -> None:
    UsdGeom.Xform.Define(stage, "/World/Trees")
    bough_a = PROPS_DIR / "canopy_bough_a.usdc"
    bough_b = PROPS_DIR / "canopy_bough_b.usdc"

    tree_specs = [
        (1.3, 3.3, 1.00),
        (-0.4, -4.1, 0.92),
        (5.2, -2.7, 0.88),
    ]
    for i, (tx, ty, sc) in enumerate(tree_specs):
        tz = _terrain_height(tx, ty) - 0.03
        tpath = f"/World/Trees/Tree_{i}"
        UsdGeom.Xform.Define(stage, tpath)
        r0_t = 0.27 * sc
        r1_t = 0.15 * sc
        h_t = 3.2 * sc
        _add_organic_trunk_mesh(
            stage, f"{tpath}/Trunk", tx, ty, tz, sc, r0_t, r1_t, h_t,
            trunk_bark_mat, seed=i, collider_path=f"{tpath}/Trunk_Collider",
        )
        # 4 flared root spurs anchoring each trunk organically into forest loam
        for ri_sp in range(4):
            raz = math.radians(ri_sp * 90.0 + i * 37.0 + 18.0)
            p_root0 = (tx + math.cos(raz) * r0_t * 0.55, ty + math.sin(raz) * r0_t * 0.55, tz + 0.34 * sc)
            p_root1 = (tx + math.cos(raz) * r0_t * 1.95, ty + math.sin(raz) * r0_t * 1.95, _terrain_height(tx + math.cos(raz) * r0_t * 1.95, ty + math.sin(raz) * r0_t * 1.95) - 0.04)
            _add_tapered_limb(
                stage, f"{tpath}/RootSpur_{ri_sp}", p_root0, p_root1,
                r0_t * 0.38, r0_t * 0.14, branch_bark_mat, sides=8, segs=3, bow=(0.0, 0.0, 0.06 * sc),
            )

        # 3 marmoset tooth-gouged bark scars + dripping translucent amber resin (9 total!)
        for g_idx, (gh_frac, az_deg) in enumerate(((0.62, -140.0), (1.08, -70.0), (1.52, 20.0))):
            gh = gh_frac * sc
            frac = min(1.0, max(0.0, gh / h_t))
            cx_g = tx + 0.12 * sc * frac
            cy_g = ty - 0.08 * sc * frac
            cz_g = tz + gh
            r_h = r0_t + (r1_t - r0_t) * frac
            az = math.radians(az_deg + i * 32.0)
            gx = cx_g + math.cos(az) * (r_h + 0.004)
            gy = cy_g + math.sin(az) * (r_h + 0.004)
            gp = UsdGeom.Xform.Define(stage, f"{tpath}/GumPatch_{g_idx}")
            gprim = gp.GetPrim()
            gprim.CreateAttribute("holofield:gumPatch", Sdf.ValueTypeNames.Bool).Set(True)
            gprim.CreateAttribute("holofield:gumPos", Sdf.ValueTypeNames.Float3).Set(Gf.Vec3f(gx, gy, cz_g))
            gxf = UsdGeom.Xformable(gprim)
            gxf.AddTranslateOp().Set(Gf.Vec3d(gx, gy, cz_g))
            gxf.AddRotateZOp().Set(math.degrees(az))
            # Recessed dark horizontal tooth-gouge scar + subtle dark amber resin beads (~40% smaller!)
            _add_box_mesh(stage, f"{tpath}/GumPatch_{g_idx}/Scar", (-0.005, 0.0, 0.004), (0.010, 0.030, 0.013), wound_mat, collide=False)
            for b_i, (boff, bscale) in enumerate((
                ((0.002, 0.0, 0.0), (0.0055, 0.012, 0.015)),
                ((0.003, 0.004, -0.020), (0.0045, 0.006, 0.022)),
                ((0.002, -0.006, -0.013), (0.0038, 0.005, 0.014)),
            )):
                bead = UsdGeom.Sphere.Define(stage, f"{tpath}/GumPatch_{g_idx}/Drip_{b_i}")
                bead.CreateRadiusAttr(1.0)
                bxf = UsdGeom.Xformable(bead.GetPrim())
                bxf.AddTranslateOp().Set(Gf.Vec3d(*boff))
                bxf.AddScaleOp().Set(Gf.Vec3f(*bscale))
                _bind_mat(bead.GetPrim(), gum_mat)

        # 3 primary limbs (Bark007 + Capsule colliders) + 6 secondary forked sub-limbs + instanced leafy crowns
        branch_offsets = [
            ((0.05, 0.0, 1.85), (1.35, 0.65, 2.75), 0.12, 0.07),
            ((0.08, -0.04, 2.15), (-1.15, 0.92, 3.05), 0.11, 0.065),
            ((0.10, -0.06, 2.45), (0.35, -1.28, 3.35), 0.10, 0.06),
        ]
        for j, (s_off, e_off, r0, r1) in enumerate(branch_offsets):
            p0 = (tx + s_off[0] * sc, ty + s_off[1] * sc, tz + s_off[2] * sc)
            p1 = (tx + e_off[0] * sc, ty + e_off[1] * sc, tz + e_off[2] * sc)
            _add_tapered_limb(
                stage, f"{tpath}/Branch_{j}", p0, p1, r0 * sc, r1 * sc,
                branch_bark_mat, sides=10, segs=4, collider_path=f"{tpath}/Branch_{j}_Collider",
            )
            # 2 secondary forked sub-limbs sprouting from each primary branch
            for sk, (s_frac, d_off) in enumerate(((0.55, (0.45, -0.35, 0.55)), (0.78, (-0.32, 0.48, 0.48)))):
                sp0 = tuple(p0[c] + (p1[c] - p0[c]) * s_frac for c in range(3))
                sp1 = (sp0[0] + d_off[0] * sc * (1 if j % 2 == 0 else -0.8),
                       sp0[1] + d_off[1] * sc * (1 if sk == 0 else -0.8),
                       sp0[2] + d_off[2] * sc)
                _add_tapered_limb(
                    stage, f"{tpath}/Branch_{j}_Sub_{sk}", sp0, sp1,
                    r1 * 0.85 * sc, r1 * 0.42 * sc, branch_bark_mat, sides=8, segs=3,
                )
                # Seat canopy cluster right on each secondary tip
                src_p = bough_a if (j + sk) % 2 == 0 else bough_b
                if src_p.exists():
                    bp = UsdGeom.Xform.Define(stage, f"{tpath}/CanopyBough_{j}_{sk}")
                    bprim = bp.GetPrim()
                    bprim.GetReferences().AddReference(str(src_p))
                    bprim.SetInstanceable(True)
                    bxf = UsdGeom.Xformable(bprim)
                    bxf.AddTranslateOp().Set(Gf.Vec3d(sp1[0], sp1[1], sp1[2] - 0.08 * sc))
                    bxf.AddRotateZOp().Set(float((i * 83 + j * 137 + sk * 191) % 360))
                    bxf.AddRotateXOp().Set(float(12.0 if sk == 0 else -14.0))
                    bsc = (1.28 if src_p == bough_a else 1.05) * sc
                    bxf.AddScaleOp().Set(Gf.Vec3f(bsc, bsc, bsc))

            # Main tip canopy cluster
            if bough_a.exists():
                bp = UsdGeom.Xform.Define(stage, f"{tpath}/CanopyBough_{j}_tip")
                bprim = bp.GetPrim()
                bprim.GetReferences().AddReference(str(bough_a))
                bprim.SetInstanceable(True)
                bxf = UsdGeom.Xformable(bprim)
                bxf.AddTranslateOp().Set(Gf.Vec3d(p1[0], p1[1], p1[2] + 0.05 * sc))
                bxf.AddRotateZOp().Set(float((i * 97 + j * 127) % 360))
                bxf.AddRotateXOp().Set(float(8.0 * (1 if j % 2 == 0 else -1)))
                bsc = 1.48 * sc
                bxf.AddScaleOp().Set(Gf.Vec3f(bsc, bsc, bsc))

        # 5 lush layered instanced crown foliage boughs per tree (fuller canopy & richer dappled shade!)
        for ci, (src_p, off, yaw_d, tilt_x, bsc) in enumerate((
            (bough_a, (0.0, 0.0, 3.00 * sc), (i * 75) % 360, 8.0, 1.82 * sc),
            (bough_b, (0.28 * sc, 0.16 * sc, 3.12 * sc), (i * 75 + 120) % 360, 16.0, 1.38 * sc),
            (bough_a, (-0.26 * sc, -0.18 * sc, 3.28 * sc), (i * 75 + 240) % 360, -12.0, 1.65 * sc),
            (bough_a, (0.18 * sc, -0.26 * sc, 2.55 * sc), (i * 75 + 60) % 360, 14.0, 1.55 * sc),
            (bough_b, (-0.24 * sc, 0.24 * sc, 2.75 * sc), (i * 75 + 195) % 360, -10.0, 1.35 * sc),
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

    # ── Hardware-instanced split props (strict cabin+porch exclusion mask!) ──
    UsdGeom.Xform.Define(stage, "/World/Props")

    def _in_cabin_exclusion(px: float, py: float) -> bool:
        return (-5.95 <= px <= -0.22) and (-2.88 <= py <= 2.88)

    def _place_inst(name: str, fname: str, x: float, y: float, z: float, sc: float, yaw: float, tilt: float = 0.0) -> None:
        src = PROPS_DIR / fname
        if not src.exists():
            return
        p = UsdGeom.Xform.Define(stage, f"/World/Props/{name}")
        prim = p.GetPrim()
        prim.GetReferences().AddReference(str(src))
        prim.SetInstanceable(True)
        xf = UsdGeom.Xformable(prim)
        xf.AddTranslateOp().Set(Gf.Vec3d(x, y, z))
        xf.AddRotateZOp().Set(float(yaw))
        if tilt != 0.0:
            xf.AddRotateXOp().Set(float(tilt))
        xf.AddScaleOp().Set(Gf.Vec3f(sc, sc, sc))

    # Hero props (stump + porch bucket clear of door swing)
    _place_inst("Stump_0", "tree_stump_01.usdc", 0.55, 2.05, _terrain_height(0.55, 2.05), 1.0, 20.0)
    _place_inst("Bucket_0", "wooden_bucket_01.usdc", -0.85, -1.88, 0.08, 1.0, 35.0)

    # 3D full-volume shrubs (crossed sprays so they never look like flat strips!)
    bush_spots = ((1.75, 1.65, 1.15), (-0.85, -3.15, 1.10), (5.35, 2.25, 1.15), (2.65, 2.65, 1.10), (-2.55, 3.45, 1.20), (4.95, -0.85, 1.05))
    for bi, (bx, by, bsc) in enumerate(bush_spots):
        bz = _terrain_height(bx, by)
        fname = "shrub_bush.usdc" if bi % 2 == 0 else "shrub_single_04.usdc"
        for cr_i in range(3):
            _place_inst(f"Bush_{bi}_{cr_i}", fname, bx, by, bz, bsc * (0.92 + 0.12 * cr_i), bi * 47.0 + cr_i * 60.0)

    # 12 mossy boulders hugging the curved stream banks & north/south fence culverts
    rock_ys = (-6.85, -5.1, -3.6, -2.05, -0.95, 0.45, 1.75, 2.95, 4.1, 5.5, 6.85, 0.0)
    for ri, ry in enumerate(rock_ys):
        side = -1.0 if ri % 2 == 0 else 1.0
        rx = _stream_x(ry) + side * (0.78 + 0.28 * ((ri * 37) % 10) / 10.0)
        if ri == 11:
            rx, ry = 4.65, -1.95
        _place_inst(f"Rock_{ri}", f"moss_rock_{ri % 2}.usdc", rx, ry, _terrain_height(rx, ry) - 0.04, 0.65 + 0.40 * ((ri * 17) % 5) / 4.0, (ri * 83) % 360)

    # 22 individual ferns clustered around tree bases, fence posts & stream banks (NO cabin overlap)
    fern_spots = [
        (-1.05, -3.05), (0.85, 2.85), (2.15, 2.25), (-0.15, -3.65),
        (2.75, 0.85), (2.75, -1.55), (-1.15, 3.05), (4.85, 2.15),
        (1.65, 3.65), (0.95, 3.55), (-0.65, -4.45), (5.55, -2.35),
        (-3.25, -3.25), (-4.75, -3.15), (-5.95, 1.45), (-6.15, -0.95),
        (-3.15, 3.25), (4.55, 1.15), (4.45, -0.45), (2.65, -2.95),
        (5.95, 3.65), (5.85, -4.55),
    ]
    for fi, (fx, fy) in enumerate(fern_spots):
        if _in_cabin_exclusion(fx, fy):
            continue
        _place_inst(f"Fern_{fi}", f"fern_single_{fi % 2}.usdc", fx, fy, _terrain_height(fx, fy), 0.90 + 0.35 * ((fi * 29) % 7) / 6.0, (fi * 113) % 360)

    # Hardware-instanced dense groundcover carpet (1,050 clustered grass tufts, ferns & twigs, sunk -0.03 m!)
    import random
    rng = random.Random(202604)
    gc_protos = [
        (PROPS_DIR / "grass_tuft_0.usdc", 0.90),
        (PROPS_DIR / "grass_tuft_1.usdc", 0.90),
        (PROPS_DIR / "grass_tuft_2.usdc", 0.88),
        (PROPS_DIR / "fern_single_0.usdc", 0.52),
        (PROPS_DIR / "fern_single_1.usdc", 0.52),
        (PROPS_DIR / "dry_branches_medium_01.usdc", 0.36),
    ]
    gc_avail = [(p, s) for p, s in gc_protos if p.exists()]
    if gc_avail:
        pi_gc = UsdGeom.PointInstancer.Define(stage, "/World/Environment/GroundcoverInstancer")
        p_targets = []
        for ip, (gp, _) in enumerate(gc_avail):
            pp = f"/World/Environment/GroundcoverInstancer/Proto_{ip}"
            px_ = UsdGeom.Xform.Define(stage, pp)
            px_.GetPrim().GetReferences().AddReference(str(gp))
            p_targets.append(Sdf.Path(pp))
        pi_gc.CreatePrototypesRel().SetTargets(p_targets)
        g_pos, g_ori, g_sc, g_idx = [], [], [], []
        attempts = 0
        while len(g_pos) < 1050 and attempts < 5500:
            attempts += 1
            gx = rng.uniform(-7.15, 7.15)
            gy = rng.uniform(-7.15, 7.15)
            if _in_cabin_exclusion(gx, gy):
                continue
            if abs(gx - _stream_x(gy)) < 0.72:
                continue
            if math.hypot(gx - 2.35, gy + 1.95) < 0.50:  # clear of Caregiver feet
                continue
            # Keep worn dirt footpath & tiny central discovery pad lighter for readability
            t_p = max(0.0, min(1.0, (gx + 0.25) / 3.65))
            y_p = -1.10 + t_p * 1.25 + 0.32 * math.sin(t_p * math.pi)
            on_path = (-0.25 <= gx <= 3.35) and abs(gy - y_p) < 0.38
            if on_path and rng.random() > 0.14:
                continue
            near_edge = (
                min(math.hypot(gx - 1.3, gy - 3.3), math.hypot(gx + 0.4, gy + 4.1), math.hypot(gx - 5.2, gy + 2.7), math.hypot(gx - 0.55, gy - 2.05)) < 2.1
                or abs(gx - _stream_x(gy)) < 1.75
                or max(abs(gx), abs(gy)) > 5.0
                or ((-6.3 <= gx <= -0.1) and (-3.7 <= gy <= 3.7))
            )
            if not near_edge and rng.random() > 0.36:
                continue
            r_pick = rng.random()
            if r_pick < 0.74:
                idx_pr = rng.randrange(min(3, len(gc_avail)))
            elif r_pick < 0.92 and len(gc_avail) > 4:
                idx_pr = 3 + rng.randrange(2)
            else:
                idx_pr = len(gc_avail) - 1
            base_s = gc_avail[idx_pr][1]
            sc_g = rng.uniform(0.75, 1.38) * base_s
            yaw = rng.uniform(0.0, 2.0 * math.pi)
            g_pos.append(Gf.Vec3f(gx, gy, _terrain_height(gx, gy) - 0.030))
            g_ori.append(Gf.Quath(math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)))
            g_sc.append(Gf.Vec3f(sc_g, sc_g, sc_g))
            g_idx.append(idx_pr)
        pi_gc.CreatePositionsAttr(g_pos)
        pi_gc.CreateOrientationsAttr(g_ori)
        pi_gc.CreateScalesAttr(g_sc)
        pi_gc.CreateProtoIndicesAttr(g_idx)

    # 5 fallen branches scattered naturally
    for di, (dx, dy, dsc, dyaw) in enumerate((
        (2.15, -2.55, 1.05, 22.0), (-2.15, 3.65, 0.95, 118.0),
        (4.75, 0.85, 0.88, 210.0), (0.35, -3.55, 0.82, 55.0),
        (-4.55, 3.55, 0.90, 305.0),
    )):
        _place_inst(f"Branch_{di}", "dry_branches_medium_01.usdc", dx, dy, _terrain_height(dx, dy), dsc, dyaw)

    # 3 catenary hanging liana vines between high canopy limbs (z >= 2.15 m, clear of camera & caregiver)
    liana_spans = (
        ((1.35, 3.30, 2.55), (0.18, 4.18, 2.95), 0.48),
        ((2.60, 3.92, 2.70), (5.05, -2.42, 2.52), 0.78),
        ((-0.38, -4.02, 2.38), (0.85, -3.45, 2.65), 0.36),
    )
    for li, (lp0, lp1, lsag) in enumerate(liana_spans):
        _add_catenary_tube(
            stage, f"/World/Trees/Liana_{li}", lp0, lp1, lsag, 0.022, branch_bark_mat, segs=12, sides=6,
        )

    # 6 shelf bracket fungi clustered on Stump_0 (0.55, 2.05) and mossy base of Tree_0 (1.3, 3.3)
    st_z = _terrain_height(0.55, 2.05)
    t0_z = _terrain_height(1.3, 3.3)
    fungi_specs = (
        ((0.40, 1.94, st_z + 0.14), (0.075, 0.048, 0.016), -145.0),
        ((0.42, 1.92, st_z + 0.21), (0.058, 0.040, 0.014), -125.0),
        ((0.68, 1.95, st_z + 0.16), (0.068, 0.045, 0.015), -35.0),
        ((1.09, 3.16, t0_z + 0.24), (0.082, 0.054, 0.018), -142.0),
        ((1.12, 3.11, t0_z + 0.34), (0.066, 0.044, 0.015), -118.0),
        ((1.48, 3.10, t0_z + 0.28), (0.072, 0.048, 0.016), -48.0),
    )
    for fni, (fpos, fsc, fyaw) in enumerate(fungi_specs):
        fg = _add_polypore_mesh(stage, f"/World/Props/Fungi_{fni}", fsc[0], fsc[1], fsc[2], fungi_mat)
        fgxf = UsdGeom.Xformable(fg.GetPrim())
        fgxf.AddTranslateOp().Set(Gf.Vec3d(*fpos))
        fgxf.AddRotateZOp().Set(float(fyaw))


def _build_harvestable_fruits(stage: Usd.Stage, stem_mat: UsdShade.Material) -> None:
    """9 biologically scaled, kinematically anchored fruits (zero warmup drop/desync!)."""
    UsdGeom.Xform.Define(stage, "/World/Fruits")
    fruit_specs = [
        # Low shrub-mounted reachable fruits (with twig stems!)
        ("Apple_0", "apple", "food_apple_01.usdc", (1.62, 1.52, 0.42), 0.78, True),
        ("Apple_1", "apple", "food_apple_01.usdc", (1.88, 1.68, 0.38), 0.76, True),
        # 1 intentional windfall apple nestled in grass near Tree_0
        ("Apple_2", "apple", "food_apple_01.usdc", (0.85, 2.45, _terrain_height(0.85, 2.45) + 0.04), 0.78, False),
        # Wild 3-finger banana clusters (~20 cm!) on south bush & arboreal Tree_0 limb
        ("Banana_0", "banana", "banana_cluster.usdc", (-0.75, -3.02, 0.46), 1.00, True),
        ("Banana_1", "banana", "banana_cluster.usdc", (-0.98, -3.18, 0.42), 0.95, True),
        ("Banana_2", "banana", "banana_cluster.usdc", (1.65, 3.45, 2.02), 1.00, True),
        # Single Asian pears (~9 cm!) on east bush & 1 windfall near porch step
        ("Pear_0", "pear", "pear_single.usdc", (5.25, 2.15, 0.48), 1.00, True),
        ("Pear_1", "pear", "pear_single.usdc", (5.48, 2.32, 0.44), 1.00, True),
        ("Pear_2", "pear", "pear_single.usdc", (-0.12, 0.65, _terrain_height(-0.12, 0.65) + 0.04), 1.00, False),
    ]
    for name, kind, fname, pos, sc, has_stem in fruit_specs:
        src = PROPS_DIR / fname
        p = UsdGeom.Xform.Define(stage, f"/World/Fruits/{name}")
        if src.exists():
            m = UsdGeom.Xform.Define(stage, f"/World/Fruits/{name}/Mesh")
            m.GetPrim().GetReferences().AddReference(str(src))
            m.GetPrim().SetInstanceable(True)
            UsdGeom.Xformable(m.GetPrim()).AddScaleOp().Set(Gf.Vec3f(sc, sc, sc))
        if has_stem:
            stem = UsdGeom.Cylinder.Define(stage, f"/World/Fruits/{name}/Stem")
            stem.CreateHeightAttr(0.06)
            stem.CreateRadiusAttr(0.004)
            stem.CreateAxisAttr(UsdGeom.Tokens.z)
            UsdGeom.Xformable(stem.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.055))
            _bind_mat(stem.GetPrim(), stem_mat)

        xf = UsdGeom.Xformable(p.GetPrim())
        xf.AddTranslateOp().Set(Gf.Vec3d(*pos))
        prim = p.GetPrim()
        rb = UsdPhysics.RigidBodyAPI.Apply(prim)
        rb.CreateKinematicEnabledAttr(True)
        UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(0.12)
        prim.CreateAttribute("holofield:fruitKind", Sdf.ValueTypeNames.String).Set(kind)
        prim.CreateAttribute("holofield:socketPos", Sdf.ValueTypeNames.Float3).Set(Gf.Vec3f(*pos))
        prim.CreateAttribute("holofield:regrowSec", Sdf.ValueTypeNames.Float).Set(45.0)

    # Pre-authored reusable Caregiver Treat toss pool (separate from exact 9 /World/Fruits!)
    UsdGeom.Xform.Define(stage, "/World/Treats")
    treat_cycle = (
        ("apple", "food_apple_01.usdc", 0.78),
        ("pear", "pear_single.usdc", 1.00),
        ("banana", "banana_cluster.usdc", 0.95),
    )
    for ti in range(6):
        kind, fname, sc = treat_cycle[ti % len(treat_cycle)]
        src = PROPS_DIR / fname
        tp = UsdGeom.Xform.Define(stage, f"/World/Treats/Treat_{ti}")
        if src.exists():
            tm = UsdGeom.Xform.Define(stage, f"/World/Treats/Treat_{ti}/Mesh")
            tm.GetPrim().GetReferences().AddReference(str(src))
            tm.GetPrim().SetInstanceable(True)
            UsdGeom.Xformable(tm.GetPrim()).AddScaleOp().Set(Gf.Vec3f(sc, sc, sc))
        UsdGeom.Xformable(tp.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, -5.0))
        tp.GetPrim().CreateAttribute("holofield:treatKind", Sdf.ValueTypeNames.String).Set(kind)
        UsdGeom.Imageable(tp.GetPrim()).MakeInvisible()


def _build_fauna(
    stage: Usd.Stage,
    wing_mat: UsdShade.Material,
    dragonfly_mat: UsdShade.Material,
    beetle_mat: UsdShade.Material,
    firefly_mat: UsdShade.Material,
) -> None:
    """Ecological micro-fauna: 5 butterflies, 2 stream dragonflies, 6 bark beetles & 24 fireflies."""
    UsdGeom.Xform.Define(stage, "/World/Fauna")

    # 5 fluttering Morpho-blue butterflies (hinged L/R wing quads with RotateYOp for flapping!)
    b_homes = (
        (1.45, 0.65, 1.15), (2.25, -0.55, 1.35), (0.65, 1.85, 1.28),
        (4.25, 1.25, 1.08), (-0.45, -2.95, 1.22),
    )
    for bi, (bx, by, bz) in enumerate(b_homes):
        bf = UsdGeom.Xform.Define(stage, f"/World/Fauna/Butterfly_{bi}")
        bxf = UsdGeom.Xformable(bf.GetPrim())
        bxf.AddTranslateOp().Set(Gf.Vec3d(bx, by, bz))
        bxf.AddRotateZOp().Set(float(bi * 72.0))
        thorax = UsdGeom.Sphere.Define(stage, f"/World/Fauna/Butterfly_{bi}/Thorax")
        thorax.CreateRadiusAttr(1.0)
        txf = UsdGeom.Xformable(thorax.GetPrim())
        txf.AddScaleOp().Set(Gf.Vec3f(0.004, 0.014, 0.004))
        _bind_mat(thorax.GetPrim(), beetle_mat)
        _no_shadow(thorax.GetPrim())
        for side_tag, sgn, u_l, u_r in (("L", -1.0, 1.0, 0.0), ("R", 1.0, 0.0, 1.0)):
            wmesh = UsdGeom.Mesh.Define(stage, f"/World/Fauna/Butterfly_{bi}/Wing_{side_tag}")
            x_out = sgn * 0.048
            pts = (
                [Gf.Vec3f(x_out, -0.031, 0.0), Gf.Vec3f(0.0, -0.031, 0.0), Gf.Vec3f(0.0, 0.031, 0.0), Gf.Vec3f(x_out, 0.031, 0.0)]
                if sgn < 0
                else [Gf.Vec3f(0.0, -0.031, 0.0), Gf.Vec3f(x_out, -0.031, 0.0), Gf.Vec3f(x_out, 0.031, 0.0), Gf.Vec3f(0.0, 0.031, 0.0)]
            )
            wmesh.CreatePointsAttr(pts)
            wmesh.CreateFaceVertexCountsAttr([4])
            wmesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
            wmesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
            wpv = UsdGeom.PrimvarsAPI(wmesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
            wpv.Set([Gf.Vec2f(u_l, 0.0), Gf.Vec2f(u_r, 0.0), Gf.Vec2f(u_r, 1.0), Gf.Vec2f(u_l, 1.0)])
            UsdGeom.Xformable(wmesh.GetPrim()).AddRotateYOp().Set(float(sgn * 18.0))
            _bind_mat(wmesh.GetPrim(), wing_mat)
            _no_shadow(wmesh.GetPrim())

    # 2 iridescent teal stream dragonflies
    for di, dy in enumerate((-0.85, 1.45)):
        df = UsdGeom.Xform.Define(stage, f"/World/Fauna/Dragonfly_{di}")
        dxf = UsdGeom.Xformable(df.GetPrim())
        dxf.AddTranslateOp().Set(Gf.Vec3d(_stream_x(dy), dy, 0.42 + di * 0.14))
        dxf.AddRotateZOp().Set(float(di * 160.0))
        body = UsdGeom.Cylinder.Define(stage, f"/World/Fauna/Dragonfly_{di}/Body")
        body.CreateHeightAttr(0.068)
        body.CreateRadiusAttr(0.0038)
        body.CreateAxisAttr(UsdGeom.Tokens.y)
        _bind_mat(body.GetPrim(), dragonfly_mat)
        _no_shadow(body.GetPrim())
        for wi, (wy, wyaw) in enumerate(((0.012, 12.0), (0.012, -12.0), (0.001, -18.0), (0.001, 18.0))):
            side_s = -1.0 if wi % 2 == 0 else 1.0
            dw = UsdGeom.Mesh.Define(stage, f"/World/Fauna/Dragonfly_{di}/Wing_{wi}")
            dw.CreatePointsAttr([
                Gf.Vec3f(0.0, wy - 0.005, 0.003),
                Gf.Vec3f(side_s * 0.044, wy - 0.007, 0.005),
                Gf.Vec3f(side_s * 0.044, wy + 0.007, 0.005),
                Gf.Vec3f(0.0, wy + 0.005, 0.003),
            ])
            dw.CreateFaceVertexCountsAttr([4])
            dw.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
            dw.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
            UsdGeom.Xformable(dw.GetPrim()).AddRotateZOp().Set(float(wyaw))
            _bind_mat(dw.GetPrim(), wing_mat)
            _no_shadow(dw.GetPrim())

    # 6 glossy bark beetles near lower GumPatch scars on Tree_0..2
    tree_specs = ((1.3, 3.3, 1.00), (-0.4, -4.1, 0.92), (5.2, -2.7, 0.88))
    for bi in range(6):
        ti = bi // 2
        tx, ty, sc = tree_specs[ti]
        tz = _terrain_height(tx, ty) - 0.03
        gh = (0.64 + (bi % 2) * 0.42) * sc
        az = math.radians(-135.0 + ti * 32.0 + (bi % 2) * 65.0)
        r_h = (0.27 * (1.0 - gh / (3.2 * sc)) + 0.15 * (gh / (3.2 * sc))) * sc + 0.015
        bx = tx + 0.12 * sc * (gh / (3.2 * sc)) + math.cos(az) * r_h
        by = ty - 0.08 * sc * (gh / (3.2 * sc)) + math.sin(az) * r_h
        bz = tz + gh
        bt = UsdGeom.Sphere.Define(stage, f"/World/Fauna/BarkBeetle_{bi}")
        bt.CreateRadiusAttr(1.0)
        btxf = UsdGeom.Xformable(bt.GetPrim())
        btxf.AddTranslateOp().Set(Gf.Vec3d(bx, by, bz))
        btxf.AddScaleOp().Set(Gf.Vec3f(0.007, 0.011, 0.0045))
        _bind_mat(bt.GetPrim(), beetle_mat)

    # 24 dusk/night fireflies hovering over clearing & stream (hidden in daylight & snow)
    ff = UsdGeom.Points.Define(stage, "/World/Fauna/Fireflies")
    ff_pts = [
        Gf.Vec3f(
            1.6 + 2.8 * math.cos(k * 2.399),
            0.2 + 3.2 * math.sin(k * 1.713),
            0.55 + 1.35 * ((k * 37) % 13) / 12.0,
        )
        for k in range(24)
    ]
    ff.CreatePointsAttr(ff_pts)
    ff.CreateWidthsAttr([0.015] * 24)
    _bind_mat(ff.GetPrim(), firefly_mat)
    _no_shadow(ff.GetPrim())
    UsdGeom.Imageable(ff.GetPrim()).MakeInvisible()


def _build_sky(stage: Usd.Stage) -> None:
    UsdGeom.Xform.Define(stage, "/World/Sky")
    sun = UsdLux.DistantLight.Define(stage, "/World/Sky/SunLight")
    sun.CreateIntensityAttr(3500.0)
    sun.CreateAngleAttr(1.6)
    sun.CreateColorAttr(Gf.Vec3f(1.0, 0.96, 0.88))
    sun.CreateEnableColorTemperatureAttr(True)
    sun.CreateColorTemperatureAttr(5800.0)
    sxf = UsdGeom.Xformable(sun.GetPrim())
    sxf.AddRotateZOp().Set(35.0)
    sxf.AddRotateXOp().Set(48.0)

    moon = UsdLux.DistantLight.Define(stage, "/World/Sky/MoonLight")
    moon.CreateIntensityAttr(180.0)
    moon.CreateAngleAttr(1.2)
    moon.CreateColorAttr(Gf.Vec3f(0.68, 0.78, 1.0))
    mxf = UsdGeom.Xformable(moon.GetPrim())
    mxf.AddRotateZOp().Set(215.0)
    mxf.AddRotateXOp().Set(42.0)

    # Snow point cloud (low-emissive natural flakes)
    snow_mat = create_pbr_material(
        stage, "/World/Looks/PrecipMat",
        base_color=(0.88, 0.92, 0.98), roughness=0.55, opacity=0.72, emissive=(0.04, 0.05, 0.06),
    )
    pp = UsdGeom.Points.Define(stage, "/World/Sky/PrecipPoints")
    pp.CreatePointsAttr([])
    pp.CreateWidthsAttr([])
    _bind_mat(pp.GetPrim(), snow_mat)
    _no_shadow(pp.GetPrim())
    UsdGeom.Imageable(pp.GetPrim()).MakeInvisible()

    # Velocity-aligned thin rain streak quad Mesh (deterministic width in all Hydra/RTX versions!)
    rain_mat = create_pbr_material(
        stage, "/World/Looks/RainMat",
        base_color=(0.74, 0.80, 0.88), roughness=0.14, opacity=0.16, emissive=(0.03, 0.04, 0.05),
    )
    rc = UsdGeom.Mesh.Define(stage, "/World/Sky/RainCurves")
    rc.CreatePointsAttr([])
    rc.CreateFaceVertexCountsAttr([])
    rc.CreateFaceVertexIndicesAttr([])
    rc.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    _bind_mat(rc.GetPrim(), rain_mat)
    _no_shadow(rc.GetPrim())
    UsdGeom.Imageable(rc.GetPrim()).MakeInvisible()

    # Eave rain-drip quad ribbons (same safe UsdGeom.Mesh pattern as RainCurves — never BasisCurves!)
    ed = UsdGeom.Mesh.Define(stage, "/World/Sky/EaveDrips")
    ed.CreatePointsAttr([])
    ed.CreateFaceVertexCountsAttr([])
    ed.CreateFaceVertexIndicesAttr([])
    ed.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    _bind_mat(ed.GetPrim(), rain_mat)
    _no_shadow(ed.GetPrim())
    UsdGeom.Imageable(ed.GetPrim()).MakeInvisible()

    # Primary lighting/sky DomeLight
    dome = UsdLux.DomeLight.Define(stage, "/World/Sky/SkyDome")
    day_hdri = DL_DIR / "hdris" / "epping_forest_01" / "epping_forest_01_2k.hdr"
    if day_hdri.exists():
        dome.CreateTextureFileAttr(str(day_hdri))
    dome.CreateIntensityAttr(900.0)
    dxf = UsdGeom.Xformable(dome.GetPrim())
    dxf.AddRotateZOp().Set(0.0)
    dxf.AddRotateXOp().Set(90.0)

    # Upper-hemisphere NASA 4K StarDome (stars only ABOVE the woodland treeline!)
    starmap = DL_DIR / "celestial" / "nasa_starmap_2020_4k" / "starmap_2020_4k.exr"
    star_mat = create_pbr_material(
        stage, "/World/Looks/StarDomeMat",
        albedo_path=starmap if starmap.exists() else None,
        base_color=(0.0, 0.0, 0.0), roughness=1.0, opacity=0.95, emissive=(0.85, 0.90, 1.0),
    )
    # Wire starmap into emissiveColor so it reads crisp against black night sky
    if starmap.exists():
        pbr_s = UsdShade.Shader(stage.GetPrimAtPath("/World/Looks/StarDomeMat/PreviewSurface"))
        tex_s = stage.GetPrimAtPath("/World/Looks/StarDomeMat/AlbedoTex")
        if pbr_s and tex_s.IsValid():
            pbr_s.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
                UsdShade.Shader(tex_s).CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
            )
    s_rings, s_segs, s_rad = 8, 28, 78.0
    s_pts: list[Gf.Vec3f] = []
    s_uvs: list[Gf.Vec2f] = []
    for ir in range(s_rings + 1):
        phi = math.radians(8.0 + (82.0 * ir / s_rings))
        cp, sp = math.cos(phi), math.sin(phi)
        for ia in range(s_segs + 1):
            th = 2.0 * math.pi * ia / s_segs
            s_pts.append(Gf.Vec3f(s_rad * cp * math.cos(th), s_rad * cp * math.sin(th), s_rad * sp))
            s_uvs.append(Gf.Vec2f(ia / s_segs, 0.5 + 0.5 * sp))
    s_cnts: list[int] = []
    s_idx: list[int] = []
    st = s_segs + 1
    for ir in range(s_rings):
        for ia in range(s_segs):
            a = ir * st + ia
            s_cnts.append(4)
            # Inward-facing winding
            s_idx.extend([a, a + st, a + st + 1, a + 1])
    sd = UsdGeom.Mesh.Define(stage, "/World/Sky/StarDome")
    sd.CreatePointsAttr(s_pts)
    sd.CreateFaceVertexCountsAttr(s_cnts)
    sd.CreateFaceVertexIndicesAttr(s_idx)
    sd.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    pv = UsdGeom.PrimvarsAPI(sd).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    pv.Set(s_uvs)
    _bind_mat(sd.GetPrim(), star_mat)
    _no_shadow(sd.GetPrim())
    UsdGeom.Imageable(sd.GetPrim()).MakeInvisible()

    # Visible Moon orb textured with NASA LROC 2K map (tracked by moon_elev at runtime!)
    moon_tex = DL_DIR / "celestial" / "nasa_moon_lroc_2k" / "lroc_color_2k.jpg"
    moon_mat = create_pbr_material(
        stage, "/World/Looks/MoonMat",
        albedo_path=moon_tex if moon_tex.exists() else None,
        base_color=(0.88, 0.89, 0.92), roughness=0.95, emissive=(0.45, 0.48, 0.56),
    )
    orb = UsdGeom.Sphere.Define(stage, "/World/Sky/MoonOrb")
    orb.CreateRadiusAttr(2.1)
    UsdGeom.Xformable(orb.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(-24.0, 26.0, 18.0))
    _bind_mat(orb.GetPrim(), moon_mat)
    _no_shadow(orb.GetPrim())


def _look_at_quat(cam_pos: Gf.Vec3d, target: Gf.Vec3d) -> Gf.Quatf:
    fwd = (target - cam_pos).GetNormalized()
    up_ref = Gf.Vec3d(0.0, 0.0, 1.0)
    right = (fwd ^ up_ref).GetNormalized()
    up = (right ^ fwd).GetNormalized()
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
    troop_placements = [
        ("momo", (-0.85, 0.25, 0.08), -85.0),
        ("pip", (0.45, -0.35, _terrain_height(0.45, -0.35)), 15.0),
        ("kiki", (1.25, 0.85, _terrain_height(1.25, 0.85)), 155.0),
        ("luna", (-2.65, -0.25, 0.04), 100.0),
    ]
    for name, pos, yaw_deg in troop_placements:
        src = GEN_DIR / f"marmoset_{name}.usdc"
        root = UsdGeom.Xform.Define(stage, f"/World/Troop/{name}")
        if src.exists():
            root.GetPrim().GetReferences().AddReference(str(src))
        xf = UsdGeom.Xformable(root.GetPrim())
        xf.AddTranslateOp().Set(Gf.Vec3d(*pos))
        xf.AddRotateZOp().Set(float(yaw_deg))

        for side, ex in (("L", -0.018), ("R", 0.018)):
            cam = UsdGeom.Camera.Define(stage, f"/World/Troop/{name}/eye_{side}_cam")
            cam.CreateFocalLengthAttr(8.8)
            cam.CreateHorizontalApertureAttr(20.955)
            cam.CreateVerticalApertureAttr(20.955)
            cam.CreateFStopAttr(0.0)
            cam.CreateClippingRangeAttr(Gf.Vec2f(0.04, 80.0))
            cxf = UsdGeom.Xformable(cam.GetPrim())
            cxf.AddTranslateOp().Set(Gf.Vec3d(ex, 0.088, 0.376))
            cxf.AddOrientOp().Set(_look_at_quat(Gf.Vec3d(ex, 0.088, 0.376), Gf.Vec3d(ex, 1.088, 0.356)))

    care_src = GEN_DIR / "caregiver.usdc"
    care = UsdGeom.Xform.Define(stage, "/World/Troop/caregiver")
    if care_src.exists():
        care.GetPrim().GetReferences().AddReference(str(care_src))
    cxf = UsdGeom.Xformable(care.GetPrim())
    cxf.AddTranslateOp().Set(Gf.Vec3d(2.35, -1.95, _terrain_height(2.35, -1.95)))
    cxf.AddRotateZOp().Set(132.0)

    UsdGeom.Xform.Define(stage, "/World/Cameras")
    for cname, pos, tgt, fl in (
        ("VisitorCam", Gf.Vec3d(3.25, -3.35, 2.20), Gf.Vec3d(-0.95, 0.35, 0.80), 22.0),
        ("CabinHearthCam", Gf.Vec3d(-1.95, 1.55, 1.35), Gf.Vec3d(-4.75, -0.05, 0.45), 22.0),
        ("StreamShowcaseCam", Gf.Vec3d(5.45, -2.10, 1.42), Gf.Vec3d(3.65, 0.85, -0.05), 24.0),
    ):
        cam = UsdGeom.Camera.Define(stage, f"/World/Cameras/{cname}")
        cam.CreateFocalLengthAttr(fl)
        cam.CreateHorizontalApertureAttr(36.0)
        cam.CreateVerticalApertureAttr(20.25)
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.1, 140.0))
        xf = UsdGeom.Xformable(cam.GetPrim())
        xf.AddTranslateOp().Set(pos)
        xf.AddOrientOp().Set(_look_at_quat(pos, tgt))


def build_sanctuary_stage(out_path: Path) -> Path:
    baked = bake_all(DL_DIR, GEN_TEX_DIR)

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

    # Multi-zone baked 2K woodland terrain composite (Ground037 + 10x10 forest_floor + Moss002 + contact AO)
    mat_forest = create_pbr_material(
        stage, "/World/Looks/ForestFloor",
        albedo_path=baked["terrain_diff"],
        rough_path=baked["terrain_rough"],
        normal_path=baked["terrain_nor"],
        base_color=(0.20, 0.24, 0.14), roughness=0.90, outdoor_wettable=True,
    )
    mat_outer_ground = create_pbr_material(
        stage, "/World/Looks/OuterWoodlandFloor",
        albedo_path=tex / "Ground037" / "Ground037_2K-JPG_Color.jpg",
        rough_path=tex / "Ground037" / "Ground037_2K-JPG_Roughness.jpg",
        normal_path=tex / "Ground037" / "Ground037_2K-JPG_NormalGL.jpg",
        albedo_scale=(0.28, 0.30, 0.22), base_color=(0.10, 0.13, 0.08), roughness=0.94,
    )
    mat_wood_in = create_pbr_material(
        stage, "/World/Looks/CabinWoodIndoor",
        albedo_path=tex / "plank_flooring_02" / "plank_flooring_02_diff_2k.jpg",
        rough_path=tex / "plank_flooring_02" / "plank_flooring_02_rough_2k.jpg",
        normal_path=tex / "plank_flooring_02" / "plank_flooring_02_nor_gl_2k.jpg",
        ao_path=tex / "plank_flooring_02" / "plank_flooring_02_ao_2k.jpg",
        base_color=(0.45, 0.30, 0.17), roughness=0.72, rough_scale=1.15, rough_bias=0.14, outdoor_wettable=False,
    )
    mat_wood_wall_in = create_pbr_material(
        stage, "/World/Looks/CabinWoodWallIndoor",
        albedo_path=tex / "weathered_brown_planks" / "weathered_brown_planks_diff_2k.jpg",
        rough_path=tex / "weathered_brown_planks" / "weathered_brown_planks_rough_2k.jpg",
        normal_path=tex / "weathered_brown_planks" / "weathered_brown_planks_nor_gl_2k.jpg",
        ao_path=tex / "weathered_brown_planks" / "weathered_brown_planks_ao_2k.jpg",
        albedo_scale=(1.42, 1.24, 1.04), base_color=(0.58, 0.42, 0.26), roughness=0.76, outdoor_wettable=False,
    )
    mat_wood_siding = create_pbr_material(
        stage, "/World/Looks/CabinWoodSiding",
        albedo_path=tex / "weathered_brown_planks" / "weathered_brown_planks_diff_2k.jpg",
        rough_path=tex / "weathered_brown_planks" / "weathered_brown_planks_rough_2k.jpg",
        normal_path=tex / "weathered_brown_planks" / "weathered_brown_planks_nor_gl_2k.jpg",
        ao_path=tex / "weathered_brown_planks" / "weathered_brown_planks_ao_2k.jpg",
        albedo_scale=(1.08, 1.02, 0.96), base_color=(0.38, 0.25, 0.15), roughness=0.82, outdoor_wettable=True,
    )
    mat_wood_trim_out = create_pbr_material(
        stage, "/World/Looks/CabinWoodTrimOutdoor",
        albedo_path=tex / "dark_wooden_planks" / "dark_wooden_planks_diff_2k.jpg",
        rough_path=tex / "dark_wooden_planks" / "dark_wooden_planks_rough_2k.jpg",
        normal_path=tex / "dark_wooden_planks" / "dark_wooden_planks_nor_gl_2k.jpg",
        ao_path=tex / "dark_wooden_planks" / "dark_wooden_planks_ao_2k.jpg",
        base_color=(0.24, 0.15, 0.09), roughness=0.78, outdoor_wettable=True,
    )
    mat_wood_trim_in = create_pbr_material(
        stage, "/World/Looks/CabinWoodTrimIndoor",
        albedo_path=tex / "dark_wooden_planks" / "dark_wooden_planks_diff_2k.jpg",
        rough_path=tex / "dark_wooden_planks" / "dark_wooden_planks_rough_2k.jpg",
        normal_path=tex / "dark_wooden_planks" / "dark_wooden_planks_nor_gl_2k.jpg",
        ao_path=tex / "dark_wooden_planks" / "dark_wooden_planks_ao_2k.jpg",
        albedo_scale=(1.18, 1.08, 0.95), base_color=(0.28, 0.18, 0.11), roughness=0.72, outdoor_wettable=False,
    )
    mat_walnut = create_pbr_material(
        stage, "/World/Looks/WarmWalnut",
        albedo_path=tex / "dark_wooden_planks" / "dark_wooden_planks_diff_2k.jpg",
        rough_path=tex / "dark_wooden_planks" / "dark_wooden_planks_rough_2k.jpg",
        normal_path=tex / "dark_wooden_planks" / "dark_wooden_planks_nor_gl_2k.jpg",
        albedo_scale=(1.28, 1.05, 0.82), base_color=(0.30, 0.18, 0.10), roughness=0.68, outdoor_wettable=False,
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
        albedo_scale=(0.82, 0.80, 0.78), base_color=(0.30, 0.29, 0.27), roughness=0.86, outdoor_wettable=False,
    )
    mat_plinth = create_pbr_material(
        stage, "/World/Looks/FoundationStone",
        albedo_path=tex / "Rock030" / "Rock030_2K-JPG_Color.jpg",
        rough_path=tex / "Rock030" / "Rock030_2K-JPG_Roughness.jpg",
        normal_path=tex / "Rock030" / "Rock030_2K-JPG_NormalGL.jpg",
        albedo_scale=(0.62, 0.62, 0.60), base_color=(0.24, 0.23, 0.22), roughness=0.88, outdoor_wettable=True,
    )
    mat_firebrick = create_pbr_material(
        stage, "/World/Looks/SootFirebrick",
        albedo_path=baked["firebox_soot_diff"],
        base_color=(0.12, 0.10, 0.09), roughness=0.95, outdoor_wettable=False,
    )
    mat_trunk_bark = create_pbr_material(
        stage, "/World/Looks/TreeTrunkBarkMoss",
        albedo_path=baked["bark_moss_diff"],
        rough_path=baked["bark_moss_rough"],
        normal_path=baked["bark_moss_nor"],
        base_color=(0.24, 0.19, 0.13), roughness=0.92, outdoor_wettable=True,
    )
    # Match branch bark seamlessly to trunk bark_brown_01 (kills grey-broomstick seams!)
    mat_branch_bark = create_pbr_material(
        stage, "/World/Looks/TreeBranchBark",
        albedo_path=tex / "bark_brown_01" / "bark_brown_01_diff_2k.jpg",
        rough_path=tex / "bark_brown_01" / "bark_brown_01_rough_2k.jpg",
        normal_path=tex / "bark_brown_01" / "bark_brown_01_nor_gl_2k.jpg",
        albedo_scale=(0.84, 0.78, 0.72), base_color=(0.24, 0.18, 0.12), roughness=0.92, outdoor_wettable=True,
    )
    mat_char_log = create_pbr_material(
        stage, "/World/Looks/CharLog",
        albedo_path=tex / "Bark007" / "Bark007_2K-JPG_Color.jpg",
        rough_path=tex / "Bark007" / "Bark007_2K-JPG_Roughness.jpg",
        normal_path=tex / "Bark007" / "Bark007_2K-JPG_NormalGL.jpg",
        albedo_scale=(0.22, 0.17, 0.15), base_color=(0.08, 0.05, 0.03), roughness=0.95, emissive=(0.14, 0.035, 0.008),
    )
    mat_coal = create_pbr_material(
        stage, "/World/Looks/GlowingCoal",
        base_color=(0.10, 0.04, 0.02), roughness=0.90, emissive=(3.6, 0.88, 0.08),
    )
    mat_iron = create_pbr_material(
        stage, "/World/Looks/WroughtIron",
        base_color=(0.09, 0.09, 0.10), roughness=0.45, metallic=0.85,
    )
    mat_terracotta = create_pbr_material(
        stage, "/World/Looks/Terracotta",
        base_color=(0.56, 0.25, 0.14), roughness=0.82, outdoor_wettable=True,
    )
    mat_pebbles = create_pbr_material(
        stage, "/World/Looks/StreamPebbles",
        albedo_path=tex / "river_small_rocks" / "river_small_rocks_diff_2k.jpg",
        rough_path=tex / "river_small_rocks" / "river_small_rocks_rough_2k.jpg",
        normal_path=tex / "river_small_rocks" / "river_small_rocks_nor_gl_2k.jpg",
        ao_path=tex / "river_small_rocks" / "river_small_rocks_ao_2k.jpg",
        albedo_scale=(0.56, 0.58, 0.54), base_color=(0.24, 0.25, 0.22),
        roughness=0.28, rough_scale=0.55, clearcoat=0.55, outdoor_wettable=True,
    )
    mat_roof = create_pbr_material(
        stage, "/World/Looks/CabinRoof",
        albedo_path=tex / "roof_slates_02" / "roof_slates_02_diff_2k.jpg",
        rough_path=tex / "roof_slates_02" / "roof_slates_02_rough_2k.jpg",
        normal_path=tex / "roof_slates_02" / "roof_slates_02_nor_gl_2k.jpg",
        ao_path=tex / "roof_slates_02" / "roof_slates_02_ao_2k.jpg",
        albedo_scale=(0.34, 0.36, 0.40), base_color=(0.11, 0.12, 0.14), roughness=0.72, outdoor_wettable=True,
    )
    mat_water = create_water_mdl_material(
        stage, "/World/Looks/StreamWater", baked["water_ripples_nor"],
    )
    mat_foam = create_pbr_material(
        stage, "/World/Looks/WaterFoam",
        albedo_path=baked["water_foam_rgba"],
        opacity_path=baked["water_foam_rgba"],
        opacity_threshold=0.12,
        base_color=(0.62, 0.66, 0.66), roughness=0.35, wrap_mode="clamp",
    )
    foam_mat_prim = UsdShade.Material(stage.GetPrimAtPath("/World/Looks/WaterFoam"))
    foam_mdl = UsdShade.Shader.Define(stage, "/World/Looks/WaterFoam/FoamOmniPBR")
    foam_mdl.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
    foam_mdl.SetSourceAsset(Sdf.AssetPath("OmniPBR.mdl"), "mdl")
    foam_mdl.SetSourceAssetSubIdentifier("OmniPBR", "mdl")
    foam_mdl.CreateInput("diffuse_texture", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(baked["water_foam_rgba"])))
    foam_mdl.CreateInput("enable_opacity", Sdf.ValueTypeNames.Bool).Set(True)
    foam_mdl.CreateInput("enable_opacity_texture", Sdf.ValueTypeNames.Bool).Set(True)
    foam_mdl.CreateInput("opacity_texture", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(baked["water_foam_rgba"])))
    foam_mdl.CreateInput("opacity_mode", Sdf.ValueTypeNames.Int).Set(0)
    foam_mdl.CreateInput("opacity_threshold", Sdf.ValueTypeNames.Float).Set(0.0)
    foam_mdl.CreateInput("reflection_roughness_constant", Sdf.ValueTypeNames.Float).Set(0.35)
    foam_mdl.CreateInput("specular_level", Sdf.ValueTypeNames.Float).Set(0.22)
    foam_mat_prim.CreateSurfaceOutput("mdl").ConnectToSource(foam_mdl.ConnectableAPI(), "out")
    mat_rug = create_pbr_material(
        stage, "/World/Looks/HearthRugMat",
        albedo_path=baked["hearth_rug_diff"],
        rough_path=baked["hearth_rug_rough"],
        normal_path=baked["hearth_rug_nor"],
        base_color=(0.41, 0.21, 0.14), roughness=0.92, wrap_mode="clamp",
    )
    mat_fleece = create_pbr_material(
        stage, "/World/Looks/NestFleeceMat",
        albedo_path=baked["cushion_linen_diff"],
        rough_path=baked["cushion_linen_rough"],
        normal_path=baked["cushion_linen_nor"],
        base_color=(0.66, 0.58, 0.46), roughness=0.92,
    )
    # Subtle tinted woven linen cushion variants for beds 1..3 (zero extra texture baking!)
    base_tint = CABIN_SLEEPING_BEDS[0][5]
    for bi in range(1, len(CABIN_SLEEPING_BEDS)):
        tint = CABIN_SLEEPING_BEDS[bi][5]
        scale = (tint[0] / base_tint[0], tint[1] / base_tint[1], tint[2] / base_tint[2])
        create_pbr_material(
            stage, f"/World/Looks/NestFleeceMat_{bi}",
            albedo_path=baked["cushion_linen_diff"],
            rough_path=baked["cushion_linen_rough"],
            normal_path=baked["cushion_linen_nor"],
            albedo_scale=scale,
            base_color=tint, roughness=0.92,
        )
    mat_lantern_glow = create_pbr_material(
        stage, "/World/Looks/LanternGlow",
        base_color=(0.95, 0.62, 0.22), roughness=0.18, opacity=0.78, emissive=(0.10, 0.05, 0.01),
    )
    mat_puddle = create_pbr_material(
        stage, "/World/Looks/RainPuddleMat",
        base_color=(0.02, 0.025, 0.02), roughness=0.08, clearcoat=0.45, clearcoat_roughness=0.06,
        opacity=0.28, ior=1.333,
    )
    mat_rope = create_pbr_material(
        stage, "/World/Looks/SisalRopeMat",
        albedo_path=baked["sisal_diff"], normal_path=baked["sisal_nor"],
        rough_path=baked["sisal_rough"], ao_path=baked["sisal_ao"],
        base_color=(0.38, 0.28, 0.16), roughness=0.94,
    )
    mat_smoke = create_pbr_material(
        stage, "/World/Looks/SmokeMat",
        base_color=(0.70, 0.72, 0.75), roughness=0.95, opacity=0.20,
    )
    mat_fungi = create_pbr_material(
        stage, "/World/Looks/FungiMat",
        albedo_path=baked["polypore_fungi_diff"],
        base_color=(0.56, 0.42, 0.26), roughness=0.76, outdoor_wettable=True,
    )
    mat_wing = create_pbr_material(
        stage, "/World/Looks/ButterflyWingMat",
        albedo_path=baked["butterfly_wing"],
        opacity_path=baked["butterfly_wing"],
        opacity_threshold=0.15,
        base_color=(0.25, 0.68, 0.96), roughness=0.35, wrap_mode="clamp",
    )
    mat_dragonfly = create_pbr_material(
        stage, "/World/Looks/DragonflyMat",
        base_color=(0.12, 0.62, 0.66), roughness=0.22, metallic=0.65,
    )
    mat_beetle = create_pbr_material(
        stage, "/World/Looks/BeetleMat",
        base_color=(0.14, 0.10, 0.06), roughness=0.24, metallic=0.55,
    )
    mat_firefly = create_pbr_material(
        stage, "/World/Looks/FireflyMat",
        base_color=(0.95, 1.0, 0.35), roughness=0.4, emissive=(8.0, 9.5, 1.8),
    )
    # Crystal-clear non-milky glass (zero bright diffuse haze!)
    mat_glass = create_pbr_material(
        stage, "/World/Looks/CabinGlass",
        base_color=(0.02, 0.04, 0.05), roughness=0.02, clearcoat=1.0, clearcoat_roughness=0.015,
        opacity=0.07, ior=1.52,
    )
    mat_brass = create_pbr_material(
        stage, "/World/Looks/BrassHardware",
        base_color=(0.82, 0.66, 0.28), roughness=0.22, metallic=0.90,
    )
    # Soft fractional-alpha feathered flame card shader (OmniPBR mono_alpha eliminates rectangular slab!)
    mat_flame = create_pbr_material(
        stage, "/World/Looks/HearthFire",
        albedo_path=baked["hearth_flame"],
        opacity_path=baked["hearth_flame"],
        opacity_threshold=0.14,
        base_color=(1.0, 0.55, 0.12), roughness=0.50, emissive=(2.2, 0.85, 0.16),
        wrap_mode="clamp",
    )
    flame_mat_prim = UsdShade.Material(stage.GetPrimAtPath("/World/Looks/HearthFire"))
    flame_mdl = UsdShade.Shader.Define(stage, "/World/Looks/HearthFire/FlameOmniPBR")
    flame_mdl.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
    flame_mdl.SetSourceAsset(Sdf.AssetPath("OmniPBR.mdl"), "mdl")
    flame_mdl.SetSourceAssetSubIdentifier("OmniPBR", "mdl")
    flame_mdl.CreateInput("diffuse_texture", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(baked["hearth_flame"])))
    flame_mdl.CreateInput("enable_opacity", Sdf.ValueTypeNames.Bool).Set(True)
    flame_mdl.CreateInput("enable_opacity_texture", Sdf.ValueTypeNames.Bool).Set(True)
    flame_mdl.CreateInput("opacity_texture", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(baked["hearth_flame"])))
    flame_mdl.CreateInput("opacity_mode", Sdf.ValueTypeNames.Int).Set(0)
    flame_mdl.CreateInput("opacity_threshold", Sdf.ValueTypeNames.Float).Set(0.0)
    flame_mdl.CreateInput("enable_emission", Sdf.ValueTypeNames.Bool).Set(True)
    flame_mdl.CreateInput("emissive_color_texture", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(baked["hearth_flame"])))
    flame_mdl.CreateInput("emissive_intensity", Sdf.ValueTypeNames.Float).Set(7.5)
    flame_mdl.CreateInput("reflection_roughness_constant", Sdf.ValueTypeNames.Float).Set(0.85)
    flame_mdl.CreateInput("specular_level", Sdf.ValueTypeNames.Float).Set(0.0)
    flame_mat_prim.CreateSurfaceOutput("mdl").ConnectToSource(flame_mdl.ConnectableAPI(), "out")
    mat_wound = create_pbr_material(
        stage, "/World/Looks/BarkWound",
        base_color=(0.10, 0.06, 0.03), roughness=0.94, outdoor_wettable=True,
    )
    mat_gum = create_pbr_material(
        stage, "/World/Looks/AmberTreeGum",
        base_color=(0.24, 0.06, 0.008), roughness=0.06, clearcoat=1.0, clearcoat_roughness=0.02,
        opacity=0.68, ior=1.54,
    )
    mat_stem = create_pbr_material(
        stage, "/World/Looks/FruitStem",
        base_color=(0.24, 0.18, 0.09), roughness=0.88,
    )

    UsdGeom.Xform.Define(stage, "/World/Environment")
    _build_terrain(stage, mat_forest)
    _build_outer_horizon(stage, mat_outer_ground, mat_branch_bark)
    _build_stream(stage, mat_pebbles, mat_water, mat_foam, mat_plinth)
    _build_fence(stage, mat_fence, mat_wood_trim_out)
    _build_cabin(
        stage, mat_wood_in, mat_wood_siding, mat_wood_wall_in,
        mat_wood_trim_out, mat_wood_trim_in, mat_stone, mat_plinth,
        mat_firebrick, mat_walnut, mat_glass, mat_flame, mat_char_log,
        mat_coal, mat_iron, mat_terracotta, mat_roof, mat_brass,
        mat_rug, mat_fleece, mat_rope, mat_smoke, mat_branch_bark,
    )
    _build_trees_and_props(stage, mat_trunk_bark, mat_branch_bark, mat_wound, mat_gum, mat_fungi)
    _build_harvestable_fruits(stage, mat_stem)
    _build_rain_puddles(stage, mat_puddle)
    _build_discovery_props(stage, mat_walnut, mat_wood_trim_out, mat_rope, mat_plinth, mat_branch_bark)
    _build_fauna(stage, mat_wing, mat_dragonfly, mat_beetle, mat_firefly)
    _build_sky(stage)
    _build_troop_and_cameras(stage)

    stage.GetRootLayer().Save()
    return out_path


def _build_rain_puddles(stage: Usd.Stage, puddle_mat: UsdShade.Material) -> None:
    """3 localized shallow puddles visible only when outdoor_wetness > 0.35."""
    puddle_specs = (
        (0.55, -0.55, 0.42, 0.28),
        (1.95, -2.05, 0.38, 0.26),
        (0.25, 0.95, 0.36, 0.24),
    )
    for pi, (px, py, rx, ry) in enumerate(puddle_specs):
        gz = _terrain_height(px, py) + 0.002
        disc = UsdGeom.Cylinder.Define(stage, f"/World/Environment/RainPuddle_{pi}")
        disc.CreateHeightAttr(0.003)
        disc.CreateRadiusAttr(1.0)
        disc.CreateAxisAttr(UsdGeom.Tokens.z)
        dxf = UsdGeom.Xformable(disc.GetPrim())
        dxf.AddTranslateOp().Set(Gf.Vec3d(px, py, gz))
        dxf.AddScaleOp().Set(Gf.Vec3f(rx, ry, 1.0))
        _bind_mat(disc.GetPrim(), puddle_mat)
        _no_shadow(disc.GetPrim())
        UsdGeom.Imageable(disc.GetPrim()).MakeInvisible()


def _build_discovery_props(
    stage: Usd.Stage,
    walnut_mat: UsdShade.Material,
    trim_mat: UsdShade.Material,
    rope_mat: UsdShade.Material,
    stone_mat: UsdShade.Material,
    birch_mat: UsdShade.Material,
) -> None:
    """High-contrast 64x64-readable physics-based discovery props (Waves 3 & 4, zero extra lights!)."""
    UsdGeom.Xform.Define(stage, "/World/Discovery")

    mat_ochre = create_pbr_material(stage, "/World/Looks/DiscOchre", base_color=(0.58, 0.40, 0.12), roughness=0.68)
    mat_teal = create_pbr_material(stage, "/World/Looks/DiscTeal", base_color=(0.14, 0.44, 0.42), roughness=0.62)
    mat_crimson = create_pbr_material(stage, "/World/Looks/DiscCrimson", base_color=(0.86, 0.14, 0.12), roughness=0.35)
    mat_cedar = create_pbr_material(stage, "/World/Looks/DiscCedar", base_color=(0.56, 0.34, 0.18), roughness=0.72)

    # 1) Rolling / drop-to-crack nut pods (NutPod_0..2: ochre shell halves + hidden crimson kernel)
    nut_spawns = (
        (0.55, 2.05, 0.34 + 0.05),  # perched right atop Stump_0 ready to push off!
        (1.45, 2.45, _terrain_height(1.45, 2.45) + 0.05),
        (-0.20, -1.65, _terrain_height(-0.20, -1.65) + 0.05),
    )
    for ni, (nx, ny, nz) in enumerate(nut_spawns):
        np_root = UsdGeom.Xform.Define(stage, f"/World/Discovery/NutPod_{ni}")
        UsdGeom.Xformable(np_root.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(nx, ny, nz))
        shell_l = UsdGeom.Sphere.Define(stage, f"/World/Discovery/NutPod_{ni}/ShellL")
        shell_l.CreateRadiusAttr(0.05)
        UsdGeom.Xformable(shell_l.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(-0.008, 0.0, 0.0))
        _bind_mat(shell_l.GetPrim(), mat_ochre)
        shell_r = UsdGeom.Sphere.Define(stage, f"/World/Discovery/NutPod_{ni}/ShellR")
        shell_r.CreateRadiusAttr(0.05)
        UsdGeom.Xformable(shell_r.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(0.008, 0.0, 0.0))
        _bind_mat(shell_r.GetPrim(), mat_ochre)
        kern = UsdGeom.Sphere.Define(stage, f"/World/Discovery/NutPod_{ni}/Kernel")
        kern.CreateRadiusAttr(0.036)
        _bind_mat(kern.GetPrim(), mat_crimson)
        UsdGeom.Imageable(kern.GetPrim()).MakeInvisible()

    # 2) Rocking birch footlog bridge across the brook at y=-1.65
    log_y = -1.65
    log_x = _stream_x(log_y)
    bf = UsdGeom.Xform.Define(stage, "/World/Discovery/BirchFootlog")
    bxf = UsdGeom.Xformable(bf.GetPrim())
    bxf.AddTranslateOp().Set(Gf.Vec3d(log_x, log_y, 0.015))
    bxf.AddRotateXOp().Set(0.0)
    _add_uv_log_mesh(stage, "/World/Discovery/BirchFootlog/Log", 2.24, 0.075, birch_mat, sides=10)

    # 3) Hinged-lid forage puzzle box on porch (-0.75, 0.45, 0.08)
    pbh = UsdGeom.Xform.Define(stage, "/World/Discovery/PuzzleBoxHinged")
    UsdGeom.Xformable(pbh.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(-0.75, 0.45, 0.08))
    _add_box_mesh(stage, "/World/Discovery/PuzzleBoxHinged/Base", (0.0, 0.0, 0.065), (0.32, 0.24, 0.13), mat_cedar, collide=False)
    lid_h = UsdGeom.Xform.Define(stage, "/World/Discovery/PuzzleBoxHinged/LidPivot")
    l_xf = UsdGeom.Xformable(lid_h.GetPrim())
    l_xf.AddTranslateOp().Set(Gf.Vec3d(-0.16, 0.0, 0.135))
    l_xf.AddRotateYOp().Set(0.0)
    _add_box_mesh(stage, "/World/Discovery/PuzzleBoxHinged/LidPivot/Lid", (0.16, 0.0, 0.015), (0.33, 0.25, 0.028), mat_ochre, collide=False)
    fh = UsdGeom.Sphere.Define(stage, "/World/Discovery/PuzzleBoxHinged/RewardFruit")
    fh.CreateRadiusAttr(0.036)
    UsdGeom.Xformable(fh.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.085))
    _bind_mat(fh.GetPrim(), mat_crimson)

    # 4) Opaque sliding-cover forage puzzle box in clearing (1.85, -0.45, gz)
    spx, spy = 1.85, -0.45
    spz = _terrain_height(spx, spy)
    pbs = UsdGeom.Xform.Define(stage, "/World/Discovery/PuzzleBoxSlider")
    UsdGeom.Xformable(pbs.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(spx, spy, spz))
    _add_box_mesh(stage, "/World/Discovery/PuzzleBoxSlider/Base", (0.0, 0.0, 0.065), (0.32, 0.24, 0.13), mat_cedar, collide=False)
    lid_s = _add_box_mesh(stage, "/World/Discovery/PuzzleBoxSlider/SliderLid", (0.0, 0.0, 0.145), (0.33, 0.25, 0.026), mat_teal, collide=False)
    UsdGeom.Xformable(lid_s.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.0))
    fs = UsdGeom.Sphere.Define(stage, "/World/Discovery/PuzzleBoxSlider/RewardFruit")
    fs.CreateRadiusAttr(0.036)
    UsdGeom.Xformable(fs.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.085))
    _bind_mat(fs.GetPrim(), mat_crimson)

    # 5) Counterweighted canopy rope-pull basket suspended from Tree_0 limb
    pkx, pky, pkz = 2.05, 3.65, 2.35
    pb = UsdGeom.Xform.Define(stage, "/World/Discovery/PulleyBasket")
    UsdGeom.Xformable(pb.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(pkx, pky, 0.0))
    _add_box_mesh(stage, "/World/Discovery/PulleyBasket/Beam", (0.0, -0.42, pkz + 0.08), (0.08, 0.98, 0.07), walnut_mat, collide=False)
    _add_catenary_tube(
        stage, "/World/Discovery/PulleyBasket/TreeBrace",
        (0.0, -0.82, pkz + 0.08), (-0.68, -0.35, pkz - 0.06), 0.0, 0.028, walnut_mat, segs=6, sides=8,
    )
    for wname, wy, wr in (("Wheel", 0.0, 0.075), ("CounterweightWheel", -0.42, 0.06), ("GuideWheel", -0.85, 0.06)):
        wheel = UsdGeom.Cylinder.Define(stage, f"/World/Discovery/PulleyBasket/{wname}")
        wheel.CreateHeightAttr(0.05 if wname == "Wheel" else 0.045)
        wheel.CreateRadiusAttr(wr)
        wheel.CreateAxisAttr(UsdGeom.Tokens.x)
        UsdGeom.Xformable(wheel.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(0.0, wy, pkz))
        _bind_mat(wheel.GetPrim(), walnut_mat)
    _add_catenary_tube(
        stage, "/World/Discovery/PulleyBasket/RopeTop",
        (0.0, 0.0, pkz + 0.04), (0.0, -0.85, pkz + 0.04), 0.0, 0.015, rope_mat, sisal=True,
    )
    bask = UsdGeom.Xform.Define(stage, "/World/Discovery/PulleyBasket/Basket")
    UsdGeom.Xformable(bask.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 1.45))
    _add_box_mesh(stage, "/World/Discovery/PulleyBasket/Basket/Tray", (0.0, 0.0, 0.0), (0.28, 0.28, 0.08), mat_ochre, collide=False)
    for rname, rpos, rsize in (
        ("RimN", (0.0, 0.128, 0.06), (0.28, 0.024, 0.04)),
        ("RimS", (0.0, -0.128, 0.06), (0.28, 0.024, 0.04)),
        ("RimE", (0.128, 0.0, 0.06), (0.024, 0.232, 0.04)),
        ("RimW", (-0.128, 0.0, 0.06), (0.024, 0.232, 0.04)),
    ):
        _add_box_mesh(stage, f"/World/Discovery/PulleyBasket/Basket/{rname}", rpos, rsize, mat_cedar, collide=False)
    for hi, (hx, hy) in enumerate(((-0.125, -0.125), (0.125, -0.125), (0.125, 0.125), (-0.125, 0.125))):
        _add_catenary_tube(
            stage, f"/World/Discovery/PulleyBasket/Basket/Harness_{hi}",
            (hx, hy, 0.04), (0.0, 0.0, 0.24), 0.0, 0.008, rope_mat, sisal=True,
        )
    bfruit = UsdGeom.Sphere.Define(stage, "/World/Discovery/PulleyBasket/Basket/Fruit")
    bfruit.CreateRadiusAttr(0.045)
    UsdGeom.Xformable(bfruit.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.075))
    _bind_mat(bfruit.GetPrim(), mat_crimson)
    br_xf = UsdGeom.Xform.Define(stage, "/World/Discovery/PulleyBasket/BasketRope")
    br_ops = UsdGeom.Xformable(br_xf.GetPrim())
    br_ops.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, pkz))
    br_ops.AddScaleOp().Set(Gf.Vec3f(1.0, 1.0, max(0.05, pkz - (1.45 + 0.24))))
    _add_catenary_tube(stage, "/World/Discovery/PulleyBasket/BasketRope/Cord", (0.0, 0.0, 0.0), (0.0, 0.0, -1.0), 0.0, 0.015, rope_mat, sisal=True)
    _add_catenary_tube(stage, "/World/Discovery/PulleyBasket/RopeDrop", (0.0, -0.85, pkz), (0.0, -0.85, 0.28), 0.0, 0.015, rope_mat, sisal=True)
    tog = UsdGeom.Xform.Define(stage, "/World/Discovery/PulleyBasket/PullToggle")
    UsdGeom.Xformable(tog.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(0.0, -0.85, 0.28))
    _add_box_mesh(stage, "/World/Discovery/PulleyBasket/PullToggle/Handle", (0.0, 0.0, 0.0), (0.14, 0.05, 0.05), mat_teal, collide=False)
    cw_init_z = 2.05 - (1.45 - 0.18) * 0.85
    cw = UsdGeom.Xform.Define(stage, "/World/Discovery/PulleyBasket/Counterweight")
    UsdGeom.Xformable(cw.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(0.0, -0.42, cw_init_z))
    _add_box_mesh(stage, "/World/Discovery/PulleyBasket/Counterweight/Stone", (0.0, 0.0, 0.0), (0.12, 0.12, 0.12), stone_mat, collide=False)
    cr_xf = UsdGeom.Xform.Define(stage, "/World/Discovery/PulleyBasket/CounterweightRope")
    cr_ops = UsdGeom.Xformable(cr_xf.GetPrim())
    cr_ops.AddTranslateOp().Set(Gf.Vec3d(0.0, -0.42, pkz))
    cr_ops.AddScaleOp().Set(Gf.Vec3f(1.0, 1.0, max(0.05, pkz - (cw_init_z + 0.06))))
    _add_catenary_tube(stage, "/World/Discovery/PulleyBasket/CounterweightRope/Cord", (0.0, 0.0, 0.0), (0.0, 0.0, -1.0), 0.0, 0.014, rope_mat, sisal=True)

    # 6) Pushable cedar stepping blocks (StepBlock_0 in cabin below SouthWindowPerch, StepBlock_1 in yard) & RollLog_0
    for bi, (bx, by, bz) in enumerate((
        (-3.25, -1.78, 0.04),
        (0.45, 0.85, _terrain_height(0.45, 0.85)),
    )):
        sb = UsdGeom.Xform.Define(stage, f"/World/Discovery/StepBlock_{bi}")
        UsdGeom.Xformable(sb.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(bx, by, bz))
        _add_box_mesh(stage, f"/World/Discovery/StepBlock_{bi}/Cube", (0.0, 0.0, 0.12), (0.26, 0.26, 0.24), mat_cedar, collide=False)
    rl_x, rl_y = 1.25, 0.25
    rl_z = _terrain_height(rl_x, rl_y)
    rl_xf = UsdGeom.Xform.Define(stage, "/World/Discovery/RollLog_0")
    rl_ops = UsdGeom.Xformable(rl_xf.GetPrim())
    rl_ops.AddTranslateOp().Set(Gf.Vec3d(rl_x, rl_y, rl_z + 0.11))
    rl_ops.AddRotateZOp().Set(0.0)
    _add_uv_log_mesh(stage, "/World/Discovery/RollLog_0/Cylinder", 0.36, 0.11, birch_mat, sides=10)

    # 7) Weighted seesaw / plank lever on stone fulcrum in central clearing (1.15, -1.25)
    ssx, ssy = 1.15, -1.25
    ssz = _terrain_height(ssx, ssy)
    ss = UsdGeom.Xform.Define(stage, "/World/Discovery/SeesawPlank")
    UsdGeom.Xformable(ss.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(ssx, ssy, ssz))
    _add_box_mesh(stage, "/World/Discovery/SeesawPlank/Fulcrum", (0.0, 0.0, 0.13), (0.22, 0.26, 0.26), stone_mat, collide=False)
    beam = UsdGeom.Xform.Define(stage, "/World/Discovery/SeesawPlank/BeamPivot")
    bm_xf = UsdGeom.Xformable(beam.GetPrim())
    bm_xf.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.27))
    bm_xf.AddRotateYOp().Set(0.0)
    _add_box_mesh(stage, "/World/Discovery/SeesawPlank/BeamPivot/Plank", (0.0, 0.0, 0.015), (1.40, 0.20, 0.032), mat_ochre, collide=False)

    # 8) Cooperative dual-pull feeder (east-central clearing (2.15, 0.40), 0.90 m toggle spacing!)
    cfx, cfy = 2.15, 0.40
    cfz = _terrain_height(cfx, cfy)
    cf = UsdGeom.Xform.Define(stage, "/World/Discovery/CoopFeeder")
    UsdGeom.Xformable(cf.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(cfx, cfy, cfz))
    _add_box_mesh(stage, "/World/Discovery/CoopFeeder/PostL", (-0.48, 0.0, 0.34), (0.06, 0.06, 0.68), trim_mat, collide=False)
    _add_box_mesh(stage, "/World/Discovery/CoopFeeder/PostR", (0.48, 0.0, 0.34), (0.06, 0.06, 0.68), trim_mat, collide=False)
    _add_box_mesh(stage, "/World/Discovery/CoopFeeder/TopBeam", (0.0, 0.0, 0.64), (1.02, 0.08, 0.06), trim_mat, collide=False)
    _add_box_mesh(stage, "/World/Discovery/CoopFeeder/Hopper", (0.0, 0.0, 0.75), (0.34, 0.22, 0.16), mat_cedar, collide=False)
    cbar = UsdGeom.Xform.Define(stage, "/World/Discovery/CoopFeeder/BalanceBar")
    cb_xf = UsdGeom.Xformable(cbar.GetPrim())
    cb_xf.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.56))
    cb_xf.AddRotateYOp().Set(0.0)
    _add_box_mesh(stage, "/World/Discovery/CoopFeeder/BalanceBar/Bar", (0.0, 0.0, 0.0), (1.02, 0.05, 0.04), mat_teal, collide=False)
    for ti, tx_off in enumerate((-0.45, 0.45)):
        _add_catenary_tube(
            stage, f"/World/Discovery/CoopFeeder/PullCord_{ti}",
            (tx_off, 0.0, 0.56), (tx_off, 0.0, 0.28), 0.0, 0.012, rope_mat, sisal=True,
        )
        _add_box_mesh(stage, f"/World/Discovery/CoopFeeder/Toggle_{ti}", (tx_off, 0.0, 0.24), (0.09, 0.09, 0.09), mat_ochre, collide=False)
        _add_box_mesh(stage, f"/World/Discovery/CoopFeeder/RewardTray_{ti}", (tx_off * 0.7, 0.07, 0.62), (0.12, 0.13, 0.024), mat_cedar, collide=False)
        rf = UsdGeom.Sphere.Define(stage, f"/World/Discovery/CoopFeeder/RewardFruit_{ti}")
        rf.CreateRadiusAttr(0.042)
        UsdGeom.Xformable(rf.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(tx_off * 0.7, 0.07, 0.674))
        _bind_mat(rf.GetPrim(), mat_crimson)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=GEN_DIR / "sanctuary_world.usdc")
    args = parser.parse_args()
    out = build_sanctuary_stage(args.out)
    print(f"[scene_builder] wrote {out} ({out.stat().st_size} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
