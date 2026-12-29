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
"""Stage S7 form5 marmoset character material, eye, fur, texture & stereo regression tests."""
from __future__ import annotations

import json
from pathlib import Path

from pxr import Usd, UsdGeom, UsdShade

from sanctuary.eye_material_overrides import (
    COAT_MDL_SHADER_NAME,
    EYE_MDL_SHADER_NAME,
    apply_coat_material_overrides,
    apply_eye_material_overrides,
    revert_coat_material_overrides,
    revert_eye_material_overrides,
)
from sanctuary.fur_material_overrides import (
    MDL_SHADER_NAME,
    apply_fur_material_overrides,
    revert_fur_material_overrides,
)
from sanctuary.isaac_runtime import _configure_rtx_settings

REPO_ROOT = Path(__file__).resolve().parent.parent
USDC_PATH = REPO_ROOT / "assets" / "generated" / "sanctuary_world.usdc"
VERIFY_AFTER = REPO_ROOT / "assets" / "generated" / "s7_form5_visual_verification" / "after"


def test_s7f5_01_all_16_marmoset_fur_and_12_eye_overrides_reversible() -> None:
    stage = Usd.Stage.Open(str(USDC_PATH))
    assert stage is not None

    # 16 marmoset fur materials + 2 caregiver hair materials = 18
    fur_rec = apply_fur_material_overrides(stage, mode="omni_pbr")
    assert fur_rec["count"] == 18
    marm_fur = [e for e in fur_rec["entries"] if "/caregiver/" not in e["mat_path"]]
    assert len(marm_fur) == 16
    for ent in marm_fur:
        mdl_prim = stage.GetPrimAtPath(ent["mdl_prim_path"])
        assert mdl_prim.IsValid() and mdl_prim.GetName() == MDL_SHADER_NAME
        mdl_sh = UsdShade.Shader(mdl_prim)
        assert mdl_sh.GetInput("opacity_mode").Get() == 0
        assert float(mdl_sh.GetInput("opacity_threshold").Get()) == 0.0

    # 4 marmoset _iris + 4 _waterline + 4 _rim = 12
    eye_rec = apply_eye_material_overrides(stage, mode="omni_pbr")
    assert eye_rec["count"] == 12
    iris_entries = [e for e in eye_rec["entries"] if e["profile_key"] == "_iris"]
    assert len(iris_entries) == 4
    for ent in iris_entries:
        mdl_prim = stage.GetPrimAtPath(ent["mdl_prim_path"])
        assert mdl_prim.IsValid() and mdl_prim.GetName() == EYE_MDL_SHADER_NAME
        mdl_sh = UsdShade.Shader(mdl_prim)
        assert mdl_sh.GetInput("enable_emission").Get() is False
        assert float(mdl_sh.GetInput("specular_level").Get()) <= 0.45

    # 4 x 7 opaque coat/skin materials = 28
    coat_rec = apply_coat_material_overrides(stage, mode="tuned")
    assert coat_rec["count"] == 28
    for ent in coat_rec["entries"]:
        mdl_prim = stage.GetPrimAtPath(ent["mdl_prim_path"])
        assert mdl_prim.IsValid() and mdl_prim.GetName() == COAT_MDL_SHADER_NAME

    # Full clean reversibility back to Astra's original composed state
    assert revert_coat_material_overrides(stage, coat_rec) == 28
    assert revert_eye_material_overrides(stage, eye_rec) == 12
    assert revert_fur_material_overrides(stage, fur_rec) == 18
    for ent in marm_fur + eye_rec["entries"] + coat_rec["entries"]:
        assert not stage.GetPrimAtPath(ent["mdl_prim_path"]).IsValid()


def test_s7f5_02_all_132_textures_resolve_with_proper_colorspace_and_normals() -> None:
    stage = Usd.Stage.Open(str(USDC_PATH))
    expected_tris = {
        "momo": 14930,
        "pip": 14986,
        "kiki": 14938,
        "luna": 14910,
    }
    total_tex = 0
    for name, exp_tris in expected_tris.items():
        root = stage.GetPrimAtPath(f"/World/Troop/{name}")
        assert root.IsValid()
        tris = 0
        tex_count = 0
        for prim in Usd.PrimRange(root):
            if prim.IsA(UsdGeom.Mesh):
                fvc = UsdGeom.Mesh(prim).GetFaceVertexCountsAttr().Get() or []
                tris += sum(max(0, int(c) - 2) for c in fvc)
            if prim.IsA(UsdShade.Shader):
                sh = UsdShade.Shader(prim)
                if sh.GetIdAttr().Get() != "UsdUVTexture":
                    continue
                tex_count += 1
                f_val = sh.GetInput("file").Get()
                assert f_val is not None and f_val.resolvedPath and Path(f_val.resolvedPath).exists()
                cs = sh.GetInput("sourceColorSpace").Get()
                rp = str(f_val.resolvedPath)
                if rp.endswith("_n.png"):
                    assert cs == "raw", f"Normal map must be raw: {rp}"
                    sc = sh.GetInput("scale").Get()
                    bi = sh.GetInput("bias").Get()
                    assert sc is not None and abs(float(sc[0]) - 2.0) < 1e-4
                    assert bi is not None and abs(float(bi[0]) + 1.0) < 1e-4
                elif rp.endswith("_r.png"):
                    assert cs == "raw", f"Roughness map must be raw: {rp}"
                else:
                    assert cs == "sRGB", f"Diffuse/albedo map must be sRGB: {rp}"
        assert tris == exp_tris, f"{name}: expected {exp_tris} tris, got {tris}"
        assert tex_count == 33, f"{name}: expected 33 texture refs, got {tex_count}"
        total_tex += tex_count
    assert total_tex == 132


def test_s7f5_03_fractional_cutout_enabled_and_stereo_outputs_valid() -> None:
    class _DummySettings:
        def __init__(self) -> None:
            self.vals: dict = {}

        def set_bool(self, k: str, v: bool) -> None:
            self.vals[k] = v

        def set_int(self, k: str, v: int) -> None:
            self.vals[k] = v

        def set_float(self, k: str, v: float) -> None:
            self.vals[k] = v

    ds = _DummySettings()
    _configure_rtx_settings(ds)
    assert ds.vals.get("/rtx/raytracing/fractionalCutoutOpacity") is True
    assert ds.vals.get("/rtx/indirectDiffuse/enabled") is True

    rep_path = VERIFY_AFTER / "report.json"
    if rep_path.exists():
        rep = json.loads(rep_path.read_text(encoding="utf-8"))
        assert rep["fur_override_count"] == 18
        assert rep["eye_override_count"] == 12
        assert rep["coat_override_count"] == 28
        assert rep["fractional_cutout_opacity"] is True
        assert rep["fps_steady_state"] >= 16.0
        assert rep["vram_used_mb"] < 6500.0
        assert len(rep["stereo_stats"]) == 12
        for pair, st in rep["stereo_stats"].items():
            assert st["mean"] > 50.0, f"Stereo pair too dark: {pair}={st}"
            assert st["lr_abs_diff"] > 5.0, f"Missing stereo disparity: {pair}={st}"


def test_s7f6_04_live_expression_mesh_deltas_and_eye_independence() -> None:
    import numpy as np
    from sanctuary.isaac_runtime import _EXPR_CACHE, apply_expression_weights
    from sanctuary.usd_skel_driver import UsdSkelTroopDriver

    stage = Usd.Stage.Open(str(USDC_PATH))
    _ = UsdSkelTroopDriver(stage)
    _EXPR_CACHE.clear()

    hm = stage.GetPrimAtPath("/World/Troop/momo/MarmosetArmature/head_mesh/head_mesh")
    assert hm.IsValid()
    el = stage.GetPrimAtPath("/World/Troop/momo/MarmosetArmature/eye_L_mesh/eye_L_mesh")
    er = stage.GetPrimAtPath("/World/Troop/momo/MarmosetArmature/eye_R_mesh/eye_R_mesh")
    pts_rest = np.asarray(UsdGeom.Mesh(hm).GetPointsAttr().Get(), dtype=np.float32).copy()
    el_rest = np.asarray(UsdGeom.Mesh(el).GetPointsAttr().Get(), dtype=np.float32).copy()
    er_rest = np.asarray(UsdGeom.Mesh(er).GetPointsAttr().Get(), dtype=np.float32).copy()

    # Apply full scared -> real vertex displacement on head_mesh, zero touch on eyes!
    assert apply_expression_weights(stage, "/World/Troop/momo", {"expr_scared": 1.0}) == 1
    pts_scared = np.asarray(UsdGeom.Mesh(hm).GetPointsAttr().Get(), dtype=np.float32)
    max_disp_mm = float(np.linalg.norm(pts_scared - pts_rest, axis=-1).max() * 1000.0)
    assert max_disp_mm > 4.0, f"Expected >= 4 mm form6 expr_scared displacement, got {max_disp_mm:.2f} mm"
    assert np.array_equal(np.asarray(UsdGeom.Mesh(el).GetPointsAttr().Get(), dtype=np.float32), el_rest)
    assert np.array_equal(np.asarray(UsdGeom.Mesh(er).GetPointsAttr().Get(), dtype=np.float32), er_rest)

    # Half scared -> exactly ~half displacement
    apply_expression_weights(stage, "/World/Troop/momo", {"expr_scared": 0.5})
    pts_half = np.asarray(UsdGeom.Mesh(hm).GetPointsAttr().Get(), dtype=np.float32)
    half_disp_mm = float(np.linalg.norm(pts_half - pts_rest, axis=-1).max() * 1000.0)
    assert abs(half_disp_mm - 0.5 * max_disp_mm) < 0.05

    # Reset neutral -> exact rest vertices restored
    apply_expression_weights(stage, "/World/Troop/momo", {})
    pts_neu = np.asarray(UsdGeom.Mesh(hm).GetPointsAttr().Get(), dtype=np.float32)
    assert np.allclose(pts_neu, pts_rest, atol=1e-6)
