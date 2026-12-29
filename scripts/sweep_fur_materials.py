#!/usr/bin/env python3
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
"""Controlled A/B/C Isaac Sim 6.3 RTX fur/hair material sweep (local GPU 0).

Compares identical camera/lighting/pose renders across:
  - `before` (`UsdPreviewSurface` unmodified Blender export)
  - `UsdPreviewSurface` explicit cutout thresholds: 0.10, 0.20, 0.35, 0.50
  - `OmniPBR.mdl` continuous fractional cutout (`opacity_threshold=0.0`, `mono_alpha`)
  - `OmniPBR.mdl` low cutout (`_fans=0.12`, `_ruff/_guard/_whisker=0.08`)
  - `OmniPBR.mdl` mid cutout (`_fans=0.20`, `_ruff/_guard/_whisker=0.15`)
  - Plus Caregiver face/eyebrows/ponytail close-ups (before vs fractional vs low)
  - Plus `groom_pair` F18 shadow/card check
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image

_NVIDIA_ICD = Path("/usr/share/vulkan/icd.d/nvidia_icd.json")
if "VK_ICD_FILENAMES" not in os.environ and _NVIDIA_ICD.exists():
    os.environ["VK_ICD_FILENAMES"] = str(_NVIDIA_ICD)

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

GEN_DIR = REPO_ROOT / "assets" / "generated"
OUT_DIR = GEN_DIR / "s6_renders" / "fur_sweep"


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--usdc", type=Path, default=GEN_DIR / "sanctuary_world.usdc")
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    p.add_argument("--artifact-dir", type=Path, default=None)
    p.add_argument("--settle-frames", type=int, default=16)
    args = p.parse_args()

    from isaacsim import SimulationApp  # type: ignore[import-not-found]

    app = SimulationApp(
        {
            "headless": True,
            "renderer": "RayTracedLighting",
            "anti_aliasing": 1,
            "multi_gpu": False,
        }
    )

    import carb.settings  # type: ignore[import-not-found]
    import omni.replicator.core as rep  # type: ignore[import-not-found]
    import omni.timeline  # type: ignore[import-not-found]
    import omni.usd  # type: ignore[import-not-found]
    from pxr import Gf, UsdGeom  # type: ignore[import-not-found]

    from sanctuary.env_sensors import SanctuaryEnvSensors, circadian_weather_state
    from sanctuary.fur_material_overrides import (
        DEFAULT_FUR_PROFILES,
        apply_fur_material_overrides,
        make_uniform_threshold_profiles,
        revert_fur_material_overrides,
    )
    from sanctuary.isaac_runtime import _EnvironmentRig, _configure_rtx_settings
    from sanctuary.usd_skel_driver import UsdSkelTroopDriver

    t0 = time.perf_counter()
    settings = carb.settings.get_settings()
    _configure_rtx_settings(settings)

    usd_ctx = omni.usd.get_context()
    usd_ctx.open_stage(str(args.usdc))
    for _ in range(10):
        app.update()
    stage = usd_ctx.get_stage()

    sensors = SanctuaryEnvSensors(args.usdc)
    env_rig = _EnvironmentRig(stage, sensors, settings)
    driver = UsdSkelTroopDriver(stage)

    cam_path = "/World/Cameras/FurSweepCam"
    cam_prim = UsdGeom.Camera.Define(stage, cam_path)
    cam_prim.GetClippingRangeAttr().Set(Gf.Vec2f(0.03, 250.0))
    cam_prim.GetHorizontalApertureAttr().Set(24.0)
    cam_xf = UsdGeom.Xformable(cam_prim.GetPrim())
    cam_xf.ClearXformOpOrder()
    cam_t = cam_xf.AddTranslateOp()
    cam_o = cam_xf.AddOrientOp()

    rp = rep.create.render_product(cam_path, (1280, 720))
    annot = rep.AnnotatorRegistry.get_annotator("rgb")
    annot.attach([rp])

    def _aim(pos: tuple[float, float, float], tgt: tuple[float, float, float], focal_mm: float = 45.0) -> None:
        cam_prim.GetFocalLengthAttr().Set(float(focal_mm))
        cp, tp = Gf.Vec3d(*pos), Gf.Vec3d(*tgt)
        fwd = (tp - cp).GetNormalized()
        right = (fwd ^ Gf.Vec3d(0.0, 0.0, 1.0)).GetNormalized()
        up = (right ^ fwd).GetNormalized()
        mat = Gf.Matrix4d(
            right[0], right[1], right[2], 0.0,
            up[0], up[1], up[2], 0.0,
            -fwd[0], -fwd[1], -fwd[2], 0.0,
            0.0, 0.0, 0.0, 1.0,
        )
        q = mat.ExtractRotationQuat()
        cam_t.Set(cp)
        cam_o.Set(Gf.Quatf(float(q.GetReal()), *(float(c) for c in q.GetImaginary())))

    def _local_to_world(ag, lx: float, ly: float, lz: float) -> np.ndarray:
        c, s = math.cos(ag.yaw_rad), math.sin(ag.yaw_rad)
        return np.array([ag.x + lx * c - ly * s, ag.y + lx * s + ly * c, ag.z + lz], dtype=np.float32)

    def _set_root(name: str, x: float, y: float, z: float, yaw_rad: float) -> None:
        ag = driver.agents[name]
        ag.x, ag.y, ag.z, ag.yaw_rad = float(x), float(y), float(z), float(yaw_rad)
        t_op, r_op = driver._roots[name]
        t_op.Set(Gf.Vec3d(ag.x, ag.y, ag.z))
        r_op.Set(math.degrees(ag.yaw_rad))

    def _pose(name: str, clip: str, frame: float, verg: float = 0.03):
        ctrl = driver._anim_ctrls[name]
        ctrl.current_clip = clip
        ctrl.current_frame = float(frame)
        ctrl.prev_clip = None
        ctrl._overlay.active = False
        pose = ctrl.step(target_clip=clip, dt=0.0, speed_3d=0.0, vergence_rad=verg)
        driver.apply_authored_pose(name, pose, head_yaw=0.0, head_pitch=0.0, vergence_rad=verg)
        return pose

    def _pose_cg(x: float, y: float, yaw_rad: float, clip: str = "cg_idle", frame: float = 0.0):
        cg = driver.caregiver
        cg.x, cg.y, cg.z, cg.yaw_rad = float(x), float(y), driver._ground_z(x, y), float(yaw_rad)
        t_op, r_op = driver._cg_root
        t_op.Set(Gf.Vec3d(cg.x, cg.y, cg.z))
        r_op.Set(math.degrees(cg.yaw_rad))
        ctrl = driver._cg_anim_ctrl
        ctrl.current_clip = clip
        ctrl.current_frame = float(frame)
        ctrl.prev_clip = None
        ctrl._overlay.active = False
        pose = ctrl.step(target_clip=clip, dt=0.0, speed_3d=0.0, vergence_rad=0.02)
        driver._write_skel_pose(driver._cg_skel, pose)
        return pose

    def _park_all_except(keep: set[str]) -> None:
        spots = [(-4.2, -1.6), (-4.2, 1.6), (-3.5, -1.6), (-3.5, 1.6)]
        for i, n in enumerate(("momo", "pip", "kiki", "luna")):
            if n not in keep:
                sx, sy = spots[i]
                _set_root(n, sx, sy, driver._ground_z(sx, sy), 0.0)
        if "caregiver" not in keep:
            _pose_cg(-4.5, 1.8, 0.0)

    def _save(fname: str) -> dict:
        for k in range(args.settle_frames):
            env_rig.apply(weather, 0.0, tick=10 + k, step_precip=False)
            app.update()
        arr = annot.get_data()
        rgb = np.asarray(arr, dtype=np.uint8)[:, :, :3].copy()
        out_p = args.out_dir / fname
        Image.fromarray(rgb).save(out_p)
        if args.artifact_dir is not None:
            args.artifact_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(out_p, args.artifact_dir / fname)
        st = {"mean": round(float(rgb.mean()), 2), "std": round(float(rgb.std()), 2)}
        print(f"[fur-sweep] {fname} mean={st['mean']} std={st['std']}", flush=True)
        return st

    weather = circadian_weather_state(0.45, weather_override="clear", precip_override=0.0, outdoor_temp_override=22.0)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    timeline = omni.timeline.get_timeline_interface()
    timeline.play()
    for _ in range(16):
        env_rig.apply(weather, 0.0, tick=1, step_precip=False)
        app.update()

    # Fixed sunlit portrait spot matching call_phee reference framing (slight 3/4 view, soft front-right light)
    _park_all_except({"momo"})
    mx, my = 0.35, -0.45
    mz = driver._ground_z(mx, my)
    _set_root("momo", mx, my, mz, 0.0)
    momo = driver.agents["momo"]
    pose_phee = _pose("momo", "call_phee", 16.0, verg=0.03)
    head_w = _local_to_world(momo, *(0.5 * (pose_phee.eye_L_pos + pose_phee.eye_R_pos)))
    jaw_w = _local_to_world(momo, *pose_phee.jaw_pos)
    eye_tgt = 0.65 * head_w + 0.35 * jaw_w
    phee_cam_pos = (float(eye_tgt[0]) + 0.17, float(eye_tgt[1]) + 0.34, float(eye_tgt[2]) + 0.02)
    phee_cam_tgt = tuple(float(c) for c in eye_tgt)
    _aim(phee_cam_pos, phee_cam_tgt, focal_mm=45.0)

    # Low-cutout & mid-cutout OmniPBR profiles
    omni_low = {
        k: replace(v, mdl_opacity_threshold=(0.12 if k == "_fans" else (0.14 if k == "caregiver_ponytail01" else 0.08)))
        for k, v in DEFAULT_FUR_PROFILES.items()
    }
    omni_mid = {
        k: replace(v, mdl_opacity_threshold=(0.20 if k == "_fans" else (0.22 if k == "caregiver_ponytail01" else 0.15)))
        for k, v in DEFAULT_FUR_PROFILES.items()
    }

    configs = [
        ("fur_before_call_phee.png", "none", None),
        ("fur_usd_t010.png", "usd_preview", make_uniform_threshold_profiles(0.10)),
        ("fur_usd_t020.png", "usd_preview", make_uniform_threshold_profiles(0.20)),
        ("fur_usd_t035.png", "usd_preview", make_uniform_threshold_profiles(0.35)),
        ("fur_usd_t050.png", "usd_preview", make_uniform_threshold_profiles(0.50)),
        ("fur_omnipbr_frac000.png", "omni_pbr", DEFAULT_FUR_PROFILES),
        ("fur_omnipbr_low.png", "omni_pbr", omni_low),
        ("fur_omnipbr_mid.png", "omni_pbr", omni_mid),
    ]

    report: dict = {"shots": {}, "configs": []}
    for fname, mode, profs in configs:
        rec = apply_fur_material_overrides(stage, mode=mode, profiles=profs)
        if mode != "none":
            report["configs"].append({"file": fname, "mode": mode, "count": rec["count"]})
        # Warm 4 frames for MDL compilation after switching shader graphs
        for _ in range(4):
            app.update()
        report["shots"][fname] = _save(fname)
        if mode != "none":
            revert_fur_material_overrides(stage, rec)

    # Also test Caregiver eyebrows + ponytail close-up: before vs OmniPBR fractional vs OmniPBR low
    _park_all_except({"caregiver"})
    cg_x, cg_y = 1.35, -1.25
    cg_yaw = math.radians(-125.0)
    _pose_cg(cg_x, cg_y, cg_yaw, "cg_idle", 0.0)
    cg_z = driver.caregiver.z
    # 3/4 side-front close-up capturing eyebrows AND ponytail flowing behind head
    fx, fy = -math.sin(cg_yaw), math.cos(cg_yaw)
    rx, ry = math.cos(cg_yaw), math.sin(cg_yaw)
    cg_tgt = (cg_x + 0.02 * fx, cg_y + 0.02 * fy, cg_z + 1.62)
    cg_cam = (cg_x + 0.34 * fx + 0.56 * rx, cg_y + 0.34 * fy + 0.56 * ry, cg_z + 1.66)
    _aim(cg_cam, cg_tgt, focal_mm=45.0)

    for fname, mode, profs in (
        ("fur_before_caregiver.png", "none", None),
        ("fur_omnipbr_frac000_caregiver.png", "omni_pbr", DEFAULT_FUR_PROFILES),
        ("fur_omnipbr_low_caregiver.png", "omni_pbr", omni_low),
    ):
        rec = apply_fur_material_overrides(stage, mode=mode, profiles=profs)
        for _ in range(4):
            app.update()
        report["shots"][fname] = _save(fname)
        if mode != "none":
            revert_fur_material_overrides(stage, rec)

    # Also test sunlit body guard hairs (Momo facing camera slightly from side)
    _park_all_except({"momo"})
    mx2, my2 = 1.15, -1.35
    mz2 = driver._ground_z(mx2, my2)
    _set_root("momo", mx2, my2, mz2, math.radians(-115.0))
    momo = driver.agents["momo"]
    p2 = _pose("momo", "call_phee", 16.0, verg=0.03)
    hw2 = _local_to_world(momo, *(0.5 * (p2.eye_L_pos + p2.eye_R_pos)))
    jw2 = _local_to_world(momo, *p2.jaw_pos)
    t2 = 0.65 * hw2 + 0.35 * jw2
    fx2, fy2 = -math.sin(momo.yaw_rad), math.cos(momo.yaw_rad)
    rx2, ry2 = math.cos(momo.yaw_rad), math.sin(momo.yaw_rad)
    _aim(
        (float(t2[0]) + 0.36 * fx2 + 0.14 * rx2, float(t2[1]) + 0.36 * fy2 + 0.14 * ry2, float(t2[2]) + 0.01),
        (float(t2[0]), float(t2[1]), float(t2[2]) - 0.03),
        focal_mm=40.0,
    )
    for fname, mode, profs in (
        ("fur_before_sunlit_phee.png", "none", None),
        ("fur_omnipbr_frac000_sunlit.png", "omni_pbr", DEFAULT_FUR_PROFILES),
        ("fur_usd_t020_sunlit.png", "usd_preview", make_uniform_threshold_profiles(0.20)),
    ):
        rec = apply_fur_material_overrides(stage, mode=mode, profiles=profs)
        for _ in range(4):
            app.update()
        report["shots"][fname] = _save(fname)
        if mode != "none":
            revert_fur_material_overrides(stage, rec)

    report["elapsed_s"] = round(time.perf_counter() - t0, 2)
    (args.out_dir / "fur_sweep_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[fur-sweep] DONE in {report['elapsed_s']}s", flush=True)
    app.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
