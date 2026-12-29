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
"""Reversible RTX eye, eyelid rim & opaque coat material overrides for Isaac Sim 6.3.

Separate from `fur_material_overrides.py`. Never modifies any hero `.usdc` or
texture file on disk — all changes apply strictly in memory on the composed
USD stage and are cleanly reversible via `revert_*`.

The marmoset iris has a radial albedo map. Use a small non-emissive
reflection lobe in RTX and a matching low clearcoat in USD Preview.
The wet lid and the matte orbital rim have independent profiles.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Optional

from pxr import Gf, Sdf, Usd, UsdShade

EYE_MDL_SHADER_NAME = "EyeOmniPBR"
COAT_MDL_SHADER_NAME = "CoatOmniPBR"


@dataclass(frozen=True)
class EyeMaterialProfile:
    """Configurable RTX shading profile for marmoset eyes and eyelid rims."""

    roughness: float
    specular_level: float
    ior: float = 1.216
    albedo_brightness: float = 1.65
    clearcoat: float = 0.032
    clearcoat_roughness: float = 0.155


@dataclass(frozen=True)
class CoatMaterialProfile:
    """Configurable RTX shading profile for opaque baked fur/skin coat layers."""

    specular_level: float = 0.02
    albedo_brightness: float = 1.12
    bump_factor: float = 1.0
    flip_tangent_v: bool = True
    face_gain: float = 1.30
    face_lift: float = 0.012


DEFAULT_EYE_PROFILES: dict[str, EyeMaterialProfile] = {
    "_iris": EyeMaterialProfile(
        roughness=0.135,
        specular_level=0.22,
        ior=1.23,
        albedo_brightness=1.44,
        clearcoat=0.032,
        clearcoat_roughness=0.155,
    ),
    "_waterline": EyeMaterialProfile(
        roughness=0.45,
        specular_level=0.05,
        ior=1.22,
        albedo_brightness=0.92,
        clearcoat=0.0,
        clearcoat_roughness=0.30,
    ),
    "_rim": EyeMaterialProfile(
        roughness=0.68,
        specular_level=0.04,
        ior=1.22,
        albedo_brightness=0.95,
        clearcoat=0.0,
        clearcoat_roughness=0.40,
    ),
}

DEFAULT_COAT_PROFILE = CoatMaterialProfile()
_COAT_SUFFIXES = ("_mask", "_mantle", "_agouti", "_bands", "_muzzle", "_skin", "_nose")


def classify_eye_material(mat_name: str) -> Optional[str]:
    for suf in ("_iris", "_waterline", "_rim"):
        if mat_name.endswith(suf):
            return suf
    return None


def classify_coat_material(mat_name: str) -> Optional[str]:
    for suf in _COAT_SUFFIXES:
        if mat_name.endswith(suf):
            return suf
    return None


def _resolve_tex_from_input(shader: UsdShade.Shader, input_name: str) -> Optional[str]:
    inp = shader.GetInput(input_name)
    if not inp or not inp.HasConnectedSource():
        return None
    srcs, _ = inp.GetConnectedSources()
    if not srcs:
        return None
    src_prim = srcs[0].source.GetPrim()
    if not src_prim.IsValid() or not src_prim.IsA(UsdShade.Shader):
        return None
    f_inp = UsdShade.Shader(src_prim).GetInput("file")
    if not f_inp:
        return None
    val = f_inp.Get()
    if val is None:
        return None
    resolved = str(getattr(val, "resolvedPath", "") or "")
    raw = str(getattr(val, "path", "") or "")
    if resolved and Path(resolved).exists():
        return resolved
    if raw and Path(raw).exists():
        return str(Path(raw).resolve())
    return resolved or raw or None


def _find_preview(mat_prim: Usd.Prim) -> Optional[UsdShade.Shader]:
    for ch in mat_prim.GetChildren():
        if ch.IsA(UsdShade.Shader):
            sh = UsdShade.Shader(ch)
            if sh.GetIdAttr().Get() == "UsdPreviewSurface":
                return sh
    return None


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
    elif inp and inp.GetAttr().IsValid():
        shader.GetPrim().RemoveProperty(inp.GetAttr().GetName())


def _set_in(shader: UsdShade.Shader, name: str, vtype, value) -> None:
    inp = shader.GetInput(name)
    if not inp:
        inp = shader.CreateInput(name, vtype)
    inp.Set(value)


def apply_eye_material_overrides(
    stage: Usd.Stage,
    *,
    mode: str = "omni_pbr",
    profiles: Mapping[str, EyeMaterialProfile] | None = None,
) -> dict:
    """Apply reversible RTX eye & eyelid rim overrides to `/World/Troop/*/_materials`."""
    if mode == "none":
        return {"mode": "none", "count": 0, "entries": []}
    if mode not in ("omni_pbr", "usd_preview"):
        raise ValueError(f"Unsupported eye override mode: {mode!r}")

    active = dict(profiles if profiles is not None else DEFAULT_EYE_PROFILES)
    entries: list[dict] = []

    for prim in stage.Traverse():
        pstr = str(prim.GetPath())
        if not pstr.startswith("/World/Troop/") or not prim.IsA(UsdShade.Material):
            continue
        # Only marmoset eyes — leave Caregiver untouched
        if "/caregiver/" in pstr:
            continue
        key = classify_eye_material(prim.GetName())
        if key is None or key not in active:
            continue
        prof = active[key]
        mat = UsdShade.Material(prim)
        pbr = _find_preview(prim)
        if pbr is None:
            continue

        pbr_snaps = {
            nm: _snapshot_input(pbr, nm)
            for nm in ("roughness", "ior", "clearcoat", "clearcoatRoughness", "specular")
        }
        mdl_out_existing = mat.GetSurfaceOutput("mdl")
        had_mdl_out = bool(mdl_out_existing and mdl_out_existing.GetAttr().IsValid() and mdl_out_existing.GetAttr().IsAuthored())
        prev_mdl_src = None
        if had_mdl_out and mdl_out_existing.HasConnectedSource():
            srcs, _ = mdl_out_existing.GetConnectedSources()
            if srcs:
                prev_mdl_src = (str(srcs[0].source.GetPath()), str(srcs[0].sourceName))
        mdl_prim_path = f"{pstr}/{EYE_MDL_SHADER_NAME}"
        had_mdl_prim = stage.GetPrimAtPath(mdl_prim_path).IsValid()

        # Update UsdPreviewSurface fallback cleanly
        _set_in(pbr, "roughness", Sdf.ValueTypeNames.Float, float(prof.roughness))
        _set_in(pbr, "ior", Sdf.ValueTypeNames.Float, float(prof.ior))
        _set_in(pbr, "clearcoat", Sdf.ValueTypeNames.Float, float(prof.clearcoat))
        _set_in(pbr, "clearcoatRoughness", Sdf.ValueTypeNames.Float, float(prof.clearcoat_roughness))
        _set_in(pbr, "specular", Sdf.ValueTypeNames.Float, float(prof.specular_level))

        if mode == "omni_pbr":
            mdl_sh = UsdShade.Shader.Define(stage, mdl_prim_path)
            mdl_sh.GetImplementationSourceAttr().Set(UsdShade.Tokens.sourceAsset)
            mdl_sh.SetSourceAsset(Sdf.AssetPath("OmniPBR.mdl"), "mdl")
            mdl_sh.SetSourceAssetSubIdentifier("OmniPBR", "mdl")

            tex_p = _resolve_tex_from_input(pbr, "diffuseColor")
            if tex_p:
                diff_inp = mdl_sh.CreateInput("diffuse_texture", Sdf.ValueTypeNames.Asset)
                diff_inp.Set(Sdf.AssetPath(tex_p))
                diff_inp.GetAttr().SetColorSpace("sRGB")
            else:
                dc_in = pbr.GetInput("diffuseColor")
                if dc_in and dc_in.Get() is not None:
                    _set_in(mdl_sh, "diffuse_color_constant", Sdf.ValueTypeNames.Color3f, dc_in.Get())

            _set_in(mdl_sh, "albedo_brightness", Sdf.ValueTypeNames.Float, float(prof.albedo_brightness))
            _set_in(mdl_sh, "diffuse_tint", Sdf.ValueTypeNames.Color3f, Gf.Vec3f(1.0, 1.0, 1.0))
            _set_in(mdl_sh, "reflection_roughness_constant", Sdf.ValueTypeNames.Float, float(prof.roughness))
            _set_in(mdl_sh, "reflection_roughness_texture_influence", Sdf.ValueTypeNames.Float, 0.0)
            _set_in(mdl_sh, "metallic_constant", Sdf.ValueTypeNames.Float, 0.0)
            _set_in(mdl_sh, "specular_level", Sdf.ValueTypeNames.Float, float(prof.specular_level))
            _set_in(mdl_sh, "enable_emission", Sdf.ValueTypeNames.Bool, False)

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
                "pbr_path": str(pbr.GetPath()),
                "mdl_prim_path": mdl_prim_path,
                "pbr_snaps": pbr_snaps,
                "had_mdl_out": had_mdl_out,
                "prev_mdl_src": prev_mdl_src,
                "had_mdl_prim": had_mdl_prim,
            }
        )

    return {"mode": mode, "count": len(entries), "entries": entries}


def revert_eye_material_overrides(stage: Usd.Stage, record: Mapping) -> int:
    """Restore stage eye/eyelid materials to their exact prior state."""
    restored = 0
    for ent in record.get("entries", []):
        pbr_prim = stage.GetPrimAtPath(ent["pbr_path"])
        if pbr_prim.IsValid():
            pbr = UsdShade.Shader(pbr_prim)
            for nm, snap in ent["pbr_snaps"].items():
                _restore_input(pbr, nm, snap)
        mat_prim = stage.GetPrimAtPath(ent["mat_path"])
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
    return restored


def apply_coat_material_overrides(
    stage: Usd.Stage,
    *,
    mode: str = "tuned",
    profile: CoatMaterialProfile = DEFAULT_COAT_PROFILE,
) -> dict:
    """Apply reversible OmniPBR overrides to opaque baked marmoset coat/skin maps."""
    if mode == "none":
        return {"mode": "none", "count": 0, "entries": []}
    if mode != "tuned":
        raise ValueError(f"Unsupported coat override mode: {mode!r}")

    entries: list[dict] = []
    for prim in stage.Traverse():
        pstr = str(prim.GetPath())
        if not pstr.startswith("/World/Troop/") or "/caregiver/" in pstr or not prim.IsA(UsdShade.Material):
            continue
        key = classify_coat_material(prim.GetName())
        if key is None:
            continue
        mat = UsdShade.Material(prim)
        pbr = _find_preview(prim)
        if pbr is None:
            continue

        diff_p = _resolve_tex_from_input(pbr, "diffuseColor")
        if not diff_p:
            continue
        rough_p = _resolve_tex_from_input(pbr, "roughness")
        norm_p = _resolve_tex_from_input(pbr, "normal")

        pbr_snaps = {"specular": _snapshot_input(pbr, "specular")}
        mdl_out_existing = mat.GetSurfaceOutput("mdl")
        had_mdl_out = bool(mdl_out_existing and mdl_out_existing.GetAttr().IsValid() and mdl_out_existing.GetAttr().IsAuthored())
        prev_mdl_src = None
        if had_mdl_out and mdl_out_existing.HasConnectedSource():
            srcs, _ = mdl_out_existing.GetConnectedSources()
            if srcs:
                prev_mdl_src = (str(srcs[0].source.GetPath()), str(srcs[0].sourceName))
        mdl_prim_path = f"{pstr}/{COAT_MDL_SHADER_NAME}"
        had_mdl_prim = stage.GetPrimAtPath(mdl_prim_path).IsValid()

        _set_in(pbr, "specular", Sdf.ValueTypeNames.Float, float(profile.specular_level))

        mdl_sh = UsdShade.Shader.Define(stage, mdl_prim_path)
        mdl_sh.GetImplementationSourceAttr().Set(UsdShade.Tokens.sourceAsset)
        mdl_sh.SetSourceAsset(Sdf.AssetPath("OmniPBR.mdl"), "mdl")
        mdl_sh.SetSourceAssetSubIdentifier("OmniPBR", "mdl")

        d_in = mdl_sh.CreateInput("diffuse_texture", Sdf.ValueTypeNames.Asset)
        d_in.Set(Sdf.AssetPath(diff_p))
        d_in.GetAttr().SetColorSpace("sRGB")
        # Lift the dark facial underfur in linear reflectance. Keep the nose,
        # eye surround materials and the rest of the coat independently shaded.
        face = key in ("_mask", "_muzzle")
        brightness = profile.albedo_brightness * (profile.face_gain if face else 1.0)
        _set_in(mdl_sh, "albedo_brightness", Sdf.ValueTypeNames.Float, float(brightness))
        if face:
            _set_in(mdl_sh, "albedo_add", Sdf.ValueTypeNames.Float, float(profile.face_lift))
        _set_in(mdl_sh, "diffuse_tint", Sdf.ValueTypeNames.Color3f, Gf.Vec3f(1.0, 1.0, 1.0))

        if rough_p:
            r_in = mdl_sh.CreateInput("reflectionroughness_texture", Sdf.ValueTypeNames.Asset)
            r_in.Set(Sdf.AssetPath(rough_p))
            r_in.GetAttr().SetColorSpace("raw")
            _set_in(mdl_sh, "reflection_roughness_texture_influence", Sdf.ValueTypeNames.Float, 1.0)
        if norm_p:
            n_in = mdl_sh.CreateInput("normalmap_texture", Sdf.ValueTypeNames.Asset)
            n_in.Set(Sdf.AssetPath(norm_p))
            n_in.GetAttr().SetColorSpace("raw")
            _set_in(mdl_sh, "bump_factor", Sdf.ValueTypeNames.Float, float(profile.bump_factor))
            _set_in(mdl_sh, "flip_tangent_v", Sdf.ValueTypeNames.Bool, bool(profile.flip_tangent_v))

        _set_in(mdl_sh, "metallic_constant", Sdf.ValueTypeNames.Float, 0.0)
        _set_in(mdl_sh, "specular_level", Sdf.ValueTypeNames.Float, float(profile.specular_level))

        mdl_out = mdl_sh.CreateOutput("out", Sdf.ValueTypeNames.Token)
        mdl_out.SetRenderType("material")
        mat.CreateSurfaceOutput("mdl").ConnectToSource(mdl_out)

        entries.append(
            {
                "mat_path": pstr,
                "mat_name": prim.GetName(),
                "profile_key": key,
                "pbr_path": str(pbr.GetPath()),
                "mdl_prim_path": mdl_prim_path,
                "pbr_snaps": pbr_snaps,
                "had_mdl_out": had_mdl_out,
                "prev_mdl_src": prev_mdl_src,
                "had_mdl_prim": had_mdl_prim,
            }
        )

    return {"mode": mode, "count": len(entries), "entries": entries}


def revert_coat_material_overrides(stage: Usd.Stage, record: Mapping) -> int:
    return revert_eye_material_overrides(stage, record)


__all__ = [
    "CoatMaterialProfile",
    "DEFAULT_COAT_PROFILE",
    "DEFAULT_EYE_PROFILES",
    "EYE_MDL_SHADER_NAME",
    "COAT_MDL_SHADER_NAME",
    "EyeMaterialProfile",
    "apply_coat_material_overrides",
    "apply_eye_material_overrides",
    "classify_coat_material",
    "classify_eye_material",
    "revert_coat_material_overrides",
    "revert_eye_material_overrides",
]
