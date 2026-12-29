# Copyright 2026 Vibin6up
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Reversible RTX fur & hair material overrides for Isaac Sim 6.3.

Astra's Blender USD exports bind `UsdPreviewSurface` with
`opacity <- UsdUVTexture.outputs:a` and NO `opacityThreshold`. Under NVIDIA's
`kit/mdl/rtx/UsdPreviewSurface.mdl`, `opacityThreshold == 0.0` forces
`cutout_opacity = 1.0` and routes `opacity` into refractive glass transmission
(`ior = 1.5`, `spec_color_edge = 1.0`), turning overlapping fur cards into glossy
rectangular shards.

This module applies non-destructive, fully reversible in-memory overrides on
the composed USD stage without touching any `.usdc` or texture file on disk:
  - `mode="usd_preview"`: sets explicit per-layer `opacityThreshold`, high
    matte `roughness`, low `ior`, `clearcoat=0`, and `wrapS/wrapT=clamp`.
  - `mode="omni_pbr"`: keeps `UsdPreviewSurface` updated as a clean portable
    fallback AND attaches an `OmniPBR.mdl` shader connected to
    `outputs:mdl:surface` using `opacity_mode = 0` (`base::mono_alpha`) and
    per-layer `opacity_threshold` (`0.0` drives RTX's stochastic fractional
    cutout opacity directly), low `specular_level`, and matte roughness.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, Mapping, Optional

from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

# Confirmed base::mono_mode enum value in Isaac Sim 6.3 MDL stdlib
MONO_MODE_ALPHA = 0
MDL_SHADER_NAME = "FurOmniPBR"


@dataclass(frozen=True)
class FurLayerProfile:
    """Per-layer fur/hair shading parameters."""

    # UsdPreviewSurface fallback cutout threshold (> 0 triggers binary cutout)
    usd_opacity_threshold: float
    # OmniPBR.mdl cutout threshold (0.0 = continuous RTX fractional cutout)
    mdl_opacity_threshold: float
    # High matte roughness avoids plastic/glass sheen on overlapping hair cards
    roughness: float
    # Low OmniPBR specular level (0.04..0.12) keeps hair soft and fibrous
    specular_level: float
    # Low dielectric IOR for UsdPreviewSurface fallback
    ior: float = 1.05
    # Optional albedo multiplier for OmniPBR / diffuse tint tuning
    albedo_brightness: float = 1.0
    # Optional RGB tint multiplier to balance warm ground bounce on white tufts
    diffuse_tint: tuple[float, float, float] = (1.0, 1.0, 1.0)
    # Clamp UVs so edge strands never wrap across card seams
    clamp_wrap: bool = True
    # Prefer opacityMode="presence" when threshold is 0 in UsdPreviewSurface
    usd_opacity_mode: str = "transparent"
    # Optional override of diffuse_texture / opacity_texture UV flipping
    flip_tangent_v: bool = False


# Tuned defaults across all 6 character hair/fur card categories
DEFAULT_FUR_PROFILES: dict[str, FurLayerProfile] = {
    "_fans": FurLayerProfile(
        usd_opacity_threshold=0.20,
        mdl_opacity_threshold=0.0,
        roughness=0.90,
        specular_level=0.03,
        ior=1.04,
        albedo_brightness=1.24,
        diffuse_tint=(0.93, 0.97, 1.0),
    ),
    "_ruff": FurLayerProfile(
        usd_opacity_threshold=0.20,
        mdl_opacity_threshold=0.0,
        roughness=0.92,
        specular_level=0.05,
        ior=1.04,
        albedo_brightness=1.0,
    ),
    "_guard": FurLayerProfile(
        usd_opacity_threshold=0.20,
        mdl_opacity_threshold=0.0,
        roughness=0.92,
        specular_level=0.05,
        ior=1.04,
        albedo_brightness=1.0,
    ),
    "_whisker": FurLayerProfile(
        usd_opacity_threshold=0.15,
        mdl_opacity_threshold=0.0,
        roughness=0.88,
        specular_level=0.08,
        ior=1.05,
        albedo_brightness=1.0,
    ),
    "caregiver_ponytail01": FurLayerProfile(
        usd_opacity_threshold=0.25,
        mdl_opacity_threshold=0.0,
        roughness=0.84,
        specular_level=0.12,
        ior=1.08,
        albedo_brightness=1.0,
    ),
    "caregiver_eyebrow001": FurLayerProfile(
        usd_opacity_threshold=0.18,
        mdl_opacity_threshold=0.0,
        roughness=0.90,
        specular_level=0.05,
        ior=1.04,
        albedo_brightness=1.0,
    ),
}

DEFAULT_FUR_MODE = "omni_pbr"
_MARMOSET_SUFFIXES = ("_fans", "_ruff", "_guard", "_whisker")
_CAREGIVER_EXACT = ("caregiver_ponytail01", "caregiver_eyebrow001")


def classify_fur_material(mat_name: str) -> Optional[str]:
    """Return profile key for an affected fur/hair material name, else `None`."""
    if mat_name in _CAREGIVER_EXACT:
        return mat_name
    for suf in _MARMOSET_SUFFIXES:
        if mat_name.endswith(suf):
            return suf
    return None


def _resolve_texture_path(uv_shader: UsdShade.Shader) -> Optional[str]:
    file_inp = uv_shader.GetInput("file")
    if not file_inp:
        return None
    val = file_inp.Get()
    if val is None:
        return None
    resolved = str(getattr(val, "resolvedPath", "") or "")
    raw = str(getattr(val, "path", "") or "")
    if resolved and Path(resolved).exists():
        return resolved
    if raw and Path(raw).exists():
        return str(Path(raw).resolve())
    return resolved or raw or None


def _find_preview_and_tex(mat_prim: Usd.Prim) -> tuple[Optional[UsdShade.Shader], Optional[UsdShade.Shader]]:
    pbr: Optional[UsdShade.Shader] = None
    tex: Optional[UsdShade.Shader] = None
    for ch in mat_prim.GetChildren():
        if not ch.IsA(UsdShade.Shader):
            continue
        sh = UsdShade.Shader(ch)
        sid = sh.GetIdAttr().Get()
        if sid == "UsdPreviewSurface":
            pbr = sh
        elif sid == "UsdUVTexture":
            tex = sh
    if pbr is not None:
        op_inp = pbr.GetInput("opacity")
        if op_inp and op_inp.HasConnectedSource():
            srcs, _ = op_inp.GetConnectedSources()
            if srcs:
                src_prim = srcs[0].source.GetPrim()
                if src_prim.IsValid() and src_prim.IsA(UsdShade.Shader):
                    tex = UsdShade.Shader(src_prim)
    return pbr, tex


def _snapshot_input(shader: UsdShade.Shader, name: str) -> dict:
    inp = shader.GetInput(name)
    if not inp or not inp.GetAttr().IsValid() or not inp.GetAttr().IsAuthored():
        return {"existed": False, "value": None, "type": None}
    return {"existed": True, "value": inp.Get(), "type": inp.GetTypeName()}


def _restore_input(shader: UsdShade.Shader, name: str, snap: dict) -> None:
    inp = shader.GetInput(name)
    if snap["existed"]:
        if not inp:
            inp = shader.CreateInput(name, snap["type"])
        inp.Set(snap["value"])
    else:
        if inp and inp.GetAttr().IsValid():
            shader.GetPrim().RemoveProperty(inp.GetAttr().GetName())


def _set_shader_input(shader: UsdShade.Shader, name: str, vtype, value) -> None:
    inp = shader.GetInput(name)
    if not inp:
        inp = shader.CreateInput(name, vtype)
    inp.Set(value)


def _ensure_meshes_double_sided(stage: Usd.Stage) -> list[str]:
    changed: list[str] = []
    troop = stage.GetPrimAtPath("/World/Troop")
    if not troop.IsValid():
        return changed
    for prim in stage.Traverse():
        p = str(prim.GetPath())
        if not p.startswith("/World/Troop/") or not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        ds_attr = mesh.GetDoubleSidedAttr()
        val = ds_attr.Get()
        if val is not True:
            mesh.CreateDoubleSidedAttr().Set(True)
            changed.append(p)
    return changed


def make_uniform_threshold_profiles(
    threshold: float,
    *,
    mdl_threshold: Optional[float] = None,
    roughness: float = 0.90,
    specular_level: float = 0.06,
    base_profiles: Mapping[str, FurLayerProfile] | None = None,
) -> dict[str, FurLayerProfile]:
    """Build a dict of profiles sharing a uniform cutout threshold (for A/B sweeps)."""
    src = base_profiles if base_profiles is not None else DEFAULT_FUR_PROFILES
    m_thr = float(threshold if mdl_threshold is None else mdl_threshold)
    return {
        k: replace(
            p,
            usd_opacity_threshold=float(threshold),
            mdl_opacity_threshold=m_thr,
            roughness=float(roughness),
            specular_level=float(specular_level),
        )
        for k, p in src.items()
    }


def apply_fur_material_overrides(
    stage: Usd.Stage,
    *,
    mode: str = DEFAULT_FUR_MODE,
    profiles: Mapping[str, FurLayerProfile] | None = None,
) -> dict:
    """Apply reversible RTX fur/hair overrides to all affected `/World/Troop` materials.

    Args:
        stage: Composed USD stage (modified strictly in memory).
        mode: `"omni_pbr"` (default, RTX fractional cutout MDL), `"usd_preview"`,
              or `"none"` (no-op).
        profiles: Optional per-category `FurLayerProfile` mapping.

    Returns:
        Revert record dict containing original states for `revert_fur_material_overrides`.
    """
    if mode == "none":
        return {"mode": "none", "entries": [], "double_sided_changed": []}
    if mode not in ("omni_pbr", "usd_preview"):
        raise ValueError(f"Unsupported fur override mode: {mode!r}")

    active_profiles = dict(profiles if profiles is not None else DEFAULT_FUR_PROFILES)
    entries: list[dict] = []
    ds_changed = _ensure_meshes_double_sided(stage)

    for prim in stage.Traverse():
        pstr = str(prim.GetPath())
        if not pstr.startswith("/World/Troop/") or not prim.IsA(UsdShade.Material):
            continue
        key = classify_fur_material(prim.GetName())
        if key is None or key not in active_profiles:
            continue
        prof = active_profiles[key]
        mat = UsdShade.Material(prim)
        pbr, tex = _find_preview_and_tex(prim)
        if pbr is None or tex is None:
            continue

        tex_path = _resolve_texture_path(tex)
        if not tex_path:
            continue

        # Capture reversible snapshots before touching any attribute
        pbr_snaps = {
            name: _snapshot_input(pbr, name)
            for name in ("opacityThreshold", "opacityMode", "roughness", "ior", "clearcoat", "specular")
        }
        tex_snaps = {
            name: _snapshot_input(tex, name)
            for name in ("wrapS", "wrapT")
        }
        mdl_out_existing = mat.GetSurfaceOutput("mdl")
        had_mdl_out = bool(mdl_out_existing and mdl_out_existing.GetAttr().IsValid() and mdl_out_existing.GetAttr().IsAuthored())
        prev_mdl_src = None
        if had_mdl_out and mdl_out_existing.HasConnectedSource():
            srcs, _ = mdl_out_existing.GetConnectedSources()
            if srcs:
                prev_mdl_src = (str(srcs[0].source.GetPath()), str(srcs[0].sourceName))

        # Remove stale MDL shader if re-applying
        mdl_prim_path = f"{pstr}/{MDL_SHADER_NAME}"
        had_mdl_prim = stage.GetPrimAtPath(mdl_prim_path).IsValid()

        # 1) Always update UsdPreviewSurface as a clean non-glassy fallback
        _set_shader_input(pbr, "opacityThreshold", Sdf.ValueTypeNames.Float, float(prof.usd_opacity_threshold))
        if prof.usd_opacity_mode:
            _set_shader_input(pbr, "opacityMode", Sdf.ValueTypeNames.Token, str(prof.usd_opacity_mode))
        _set_shader_input(pbr, "roughness", Sdf.ValueTypeNames.Float, float(prof.roughness))
        _set_shader_input(pbr, "ior", Sdf.ValueTypeNames.Float, float(prof.ior))
        _set_shader_input(pbr, "clearcoat", Sdf.ValueTypeNames.Float, 0.0)
        _set_shader_input(pbr, "specular", Sdf.ValueTypeNames.Float, float(prof.specular_level))
        if prof.clamp_wrap:
            _set_shader_input(tex, "wrapS", Sdf.ValueTypeNames.Token, "clamp")
            _set_shader_input(tex, "wrapT", Sdf.ValueTypeNames.Token, "clamp")

        # 2) Optionally bind OmniPBR.mdl on `outputs:mdl:surface` for RTX fractional cutout
        if mode == "omni_pbr":
            mdl_sh = UsdShade.Shader.Define(stage, mdl_prim_path)
            mdl_sh.GetImplementationSourceAttr().Set(UsdShade.Tokens.sourceAsset)
            mdl_sh.SetSourceAsset(Sdf.AssetPath("OmniPBR.mdl"), "mdl")
            mdl_sh.SetSourceAssetSubIdentifier("OmniPBR", "mdl")

            diff_inp = mdl_sh.CreateInput("diffuse_texture", Sdf.ValueTypeNames.Asset)
            diff_inp.Set(Sdf.AssetPath(tex_path))
            diff_inp.GetAttr().SetColorSpace("sRGB")

            _set_shader_input(mdl_sh, "albedo_brightness", Sdf.ValueTypeNames.Float, float(prof.albedo_brightness))
            _set_shader_input(mdl_sh, "diffuse_tint", Sdf.ValueTypeNames.Color3f, Gf.Vec3f(*prof.diffuse_tint))
            _set_shader_input(mdl_sh, "reflection_roughness_constant", Sdf.ValueTypeNames.Float, float(prof.roughness))
            _set_shader_input(mdl_sh, "reflection_roughness_texture_influence", Sdf.ValueTypeNames.Float, 0.0)
            _set_shader_input(mdl_sh, "metallic_constant", Sdf.ValueTypeNames.Float, 0.0)
            _set_shader_input(mdl_sh, "metallic_texture_influence", Sdf.ValueTypeNames.Float, 0.0)
            _set_shader_input(mdl_sh, "specular_level", Sdf.ValueTypeNames.Float, float(prof.specular_level))

            _set_shader_input(mdl_sh, "enable_opacity", Sdf.ValueTypeNames.Bool, True)
            _set_shader_input(mdl_sh, "enable_opacity_texture", Sdf.ValueTypeNames.Bool, True)
            op_inp = mdl_sh.CreateInput("opacity_texture", Sdf.ValueTypeNames.Asset)
            op_inp.Set(Sdf.AssetPath(tex_path))
            op_inp.GetAttr().SetColorSpace("raw")

            # base::mono_alpha == 0 in OmniPBR_ClearCoat.mdl
            _set_shader_input(mdl_sh, "opacity_mode", Sdf.ValueTypeNames.Int, int(MONO_MODE_ALPHA))
            _set_shader_input(mdl_sh, "opacity_threshold", Sdf.ValueTypeNames.Float, float(prof.mdl_opacity_threshold))
            _set_shader_input(mdl_sh, "flip_tangent_v", Sdf.ValueTypeNames.Bool, bool(prof.flip_tangent_v))

            mdl_out = mdl_sh.CreateOutput("out", Sdf.ValueTypeNames.Token)
            mdl_out.SetRenderType("material")
            mat.CreateSurfaceOutput("mdl").ConnectToSource(mdl_out)
        elif had_mdl_prim:
            stage.RemovePrim(mdl_prim_path)
            if had_mdl_out:
                mat.GetSurfaceOutput("mdl").DisconnectSource()

        entries.append(
            {
                "mat_path": pstr,
                "mat_name": prim.GetName(),
                "profile_key": key,
                "texture_path": tex_path,
                "pbr_path": str(pbr.GetPath()),
                "tex_path": str(tex.GetPath()),
                "mdl_prim_path": mdl_prim_path,
                "pbr_snaps": pbr_snaps,
                "tex_snaps": tex_snaps,
                "had_mdl_out": had_mdl_out,
                "prev_mdl_src": prev_mdl_src,
                "had_mdl_prim": had_mdl_prim,
            }
        )

    return {
        "mode": mode,
        "count": len(entries),
        "entries": entries,
        "double_sided_changed": ds_changed,
    }


def revert_fur_material_overrides(stage: Usd.Stage, record: Mapping) -> int:
    """Restore stage materials to their exact state prior to `apply_fur_material_overrides`."""
    entries = record.get("entries", [])
    restored = 0
    for ent in entries:
        mat_prim = stage.GetPrimAtPath(ent["mat_path"])
        pbr_prim = stage.GetPrimAtPath(ent["pbr_path"])
        tex_prim = stage.GetPrimAtPath(ent["tex_path"])
        if pbr_prim.IsValid():
            pbr = UsdShade.Shader(pbr_prim)
            for name, snap in ent["pbr_snaps"].items():
                _restore_input(pbr, name, snap)
        if tex_prim.IsValid():
            tex = UsdShade.Shader(tex_prim)
            for name, snap in ent["tex_snaps"].items():
                _restore_input(tex, name, snap)
        if mat_prim.IsValid():
            mat = UsdShade.Material(mat_prim)
            mdl_out = mat.GetSurfaceOutput("mdl")
            if ent["had_mdl_out"] and ent["prev_mdl_src"] is not None:
                src_p, src_n = ent["prev_mdl_src"]
                src_sh = UsdShade.Shader(stage.GetPrimAtPath(src_p))
                if src_sh:
                    mdl_out.ConnectToSource(src_sh.GetOutput(src_n))
            elif mdl_out and mdl_out.GetAttr().IsValid():
                mdl_out.DisconnectSource()
                mat_prim.RemoveProperty(mdl_out.GetAttr().GetName())
        mdl_prim = stage.GetPrimAtPath(ent["mdl_prim_path"])
        if mdl_prim.IsValid() and not ent["had_mdl_prim"]:
            stage.RemovePrim(ent["mdl_prim_path"])
        restored += 1

    for mesh_path in record.get("double_sided_changed", []):
        mp = stage.GetPrimAtPath(mesh_path)
        if mp.IsValid() and mp.IsA(UsdGeom.Mesh):
            UsdGeom.Mesh(mp).CreateDoubleSidedAttr().Set(False)
    return restored


__all__ = [
    "DEFAULT_FUR_MODE",
    "DEFAULT_FUR_PROFILES",
    "MONO_MODE_ALPHA",
    "FurLayerProfile",
    "apply_fur_material_overrides",
    "classify_fur_material",
    "make_uniform_threshold_profiles",
    "revert_fur_material_overrides",
]
