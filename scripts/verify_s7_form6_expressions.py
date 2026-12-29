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
"""Focused Isaac Sim 6.3 RTX verification of Astra's `form6` marmoset expressions.

Loads all four updated `form6` USDC assets fresh, preserves the existing fur,
eye, coat, and Sanctuary lighting improvements, and renders:
  1. `form6_expressions_all.png`  — 4x6 grid (neutral, scared, sad, mad, happy, loving)
  2. `form6_fear_sweep.png`       — 4x3 grid (neutral 0%, scared 50%, scared 100%)
  3. `form6_stereo_scared_6x.png` — real 64x64 stereo eyes (Pip sees Momo neutral vs scared 100%)
  4. `form6_eye_gaze_check.png`   — Momo expr_scared=1.0 with independent eye gaze left/center/right
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

_NVIDIA_ICD = Path("/usr/share/vulkan/icd.d/nvidia_icd.json")
if "VK_ICD_FILENAMES" not in os.environ and _NVIDIA_ICD.exists():
    os.environ["VK_ICD_FILENAMES"] = str(_NVIDIA_ICD)

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

GEN_DIR = REPO_ROOT / "assets" / "generated"
NAMES = ("momo", "pip", "kiki", "luna")
DISPLAY = {"momo": "Momo", "pip": "Pip", "kiki": "Kiki", "luna": "Luna"}
# Exact column order matching assets/cache/form6/expressions.png
FORM6_EXPRESSIONS = (
    ("Neutral", {}),
    ("Scared", {"expr_scared": 1.0}),
    ("Sad", {"expr_sad": 1.0}),
    ("Mad", {"expr_mad": 1.0}),
    ("Happy", {"expr_happy": 1.0}),
    ("Loving", {"expr_loving": 1.0}),
)


def _local_to_world(ag, local_xyz) -> np.ndarray:
    c, s = math.cos(ag.yaw_rad), math.sin(ag.yaw_rad)
    lx, ly, lz = float(local_xyz[0]), float(local_xyz[1]), float(local_xyz[2])
    return np.array([ag.x + lx * c - ly * s, ag.y + lx * s + ly * c, ag.z + lz], dtype=np.float32)


def _set_agent_root(driver, name: str, x: float, y: float, z: float, yaw_rad: float) -> None:
    from pxr import Gf  # type: ignore[import-not-found]

    ag = driver.agents[name]
    ag.x, ag.y, ag.z, ag.yaw_rad = float(x), float(y), float(z), float(yaw_rad)
    if name in driver._roots:
        t_op, r_op = driver._roots[name]
        t_op.Set(Gf.Vec3d(ag.x, ag.y, ag.z))
        r_op.Set(math.degrees(ag.yaw_rad))


def _pose_agent(driver, name: str, clip_name: str, frame: float, *, head_yaw: float = 0.0, vergence_rad: float = 0.03):
    ctrl = driver._anim_ctrls[name]
    ctrl.current_clip = clip_name
    ctrl.current_frame = float(frame)
    ctrl.prev_clip = None
    ctrl.oneshot_done = False
    ctrl._overlay.active = False
    pose = ctrl.step(
        target_clip=clip_name,
        dt=0.0,
        speed_3d=0.0,
        head_yaw=head_yaw,
        head_pitch=0.0,
        head_cock=0.0,
        vergence_rad=vergence_rad,
    )
    driver.apply_authored_pose(name, pose, head_yaw=head_yaw, head_pitch=0.0, vergence_rad=vergence_rad)
    return pose


def _park_others(driver, keep: set[str]) -> None:
    spots = [(-4.4, -1.7), (-4.4, 1.7), (-3.7, -1.7), (-3.7, 1.7)]
    i = 0
    for n in NAMES:
        if n in keep:
            continue
        px, py = spots[i % len(spots)]
        i += 1
        _set_agent_root(driver, n, px, py, driver._ground_z(px, py), 0.0)
        _pose_agent(driver, n, "idle_quad_alert", 0.0)


def _label_tile(img: np.ndarray, label: str, size: tuple[int, int] | None = None) -> Image.Image:
    im = Image.fromarray(img)
    if size is not None and im.size != size:
        im = im.resize(size, Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(im)
    draw.rectangle([0, 0, min(im.width, max(120, len(label) * 9 + 18)), 26], fill=(12, 16, 22))
    draw.text((8, 7), label, fill=(240, 246, 255))
    return im


def _make_grid(tiles: list[Image.Image], cols: int, bg=(12, 16, 22)) -> Image.Image:
    tw, th = tiles[0].size
    rows = math.ceil(len(tiles) / cols)
    canvas = Image.new("RGB", (tw * cols, th * rows), bg)
    for idx, t in enumerate(tiles):
        r, c = divmod(idx, cols)
        canvas.paste(t, (c * tw, r * th))
    return canvas


def _mean_abs_luma_diff(a: np.ndarray, b: np.ndarray) -> float:
    la = 0.299 * a[..., 0].astype(np.float32) + 0.587 * a[..., 1].astype(np.float32) + 0.114 * a[..., 2].astype(np.float32)
    lb = 0.299 * b[..., 0].astype(np.float32) + 0.587 * b[..., 1].astype(np.float32) + 0.114 * b[..., 2].astype(np.float32)
    return float(np.abs(la - lb).mean())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--usdc", type=Path, default=GEN_DIR / "sanctuary_world.usdc")
    parser.add_argument("--out-dir", type=Path, default=GEN_DIR / "s7_form6_expressions")
    parser.add_argument("--artifact-dir", type=Path, default=None)
    parser.add_argument("--settle", type=int, default=10)
    args = parser.parse_args()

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
    from pxr import Gf, UsdGeom, UsdSkel  # type: ignore[import-not-found]

    from sanctuary.env_sensors import SanctuaryEnvSensors, circadian_weather_state
    from sanctuary.eye_material_overrides import apply_coat_material_overrides, apply_eye_material_overrides
    from sanctuary.fur_material_overrides import apply_fur_material_overrides
    from sanctuary.isaac_runtime import EYE_RES, _EnvironmentRig, _configure_rtx_settings, apply_expression_weights
    from sanctuary.primate_motor import quat_from_axis_angle
    from sanctuary.usd_skel_driver import UsdSkelTroopDriver

    t0 = time.perf_counter()
    settings = carb.settings.get_settings()
    _configure_rtx_settings(settings)

    usd_ctx = omni.usd.get_context()
    usd_ctx.open_stage(str(args.usdc))
    for _ in range(8):
        app.update()
    stage = usd_ctx.get_stage()

    # Preserve ALL existing material overrides & lighting
    fur_rec = apply_fur_material_overrides(stage, mode="omni_pbr")
    eye_rec = apply_eye_material_overrides(stage, mode="omni_pbr")
    coat_rec = apply_coat_material_overrides(stage, mode="tuned")

    disc_prim = stage.GetPrimAtPath("/World/Discovery")
    if disc_prim.IsValid():
        UsdGeom.Imageable(disc_prim).MakeInvisible()

    sensors = SanctuaryEnvSensors(args.usdc)
    env_rig = _EnvironmentRig(stage, sensors, settings)
    driver = UsdSkelTroopDriver(stage)

    # Dedicated close-up portrait camera (1280x720)
    cam_path = "/World/Cameras/Form6ExprCam"
    cam_prim = UsdGeom.Camera.Define(stage, cam_path)
    cam_prim.GetClippingRangeAttr().Set(Gf.Vec2f(0.025, 250.0))
    cam_prim.GetFocalLengthAttr().Set(48.0)
    cam_prim.GetHorizontalApertureAttr().Set(24.0)
    cam_xf = UsdGeom.Xformable(cam_prim.GetPrim())
    cam_xf.ClearXformOpOrder()
    cam_t = cam_xf.AddTranslateOp()
    cam_o = cam_xf.AddOrientOp()

    rp = rep.create.render_product(cam_path, (1280, 720))
    annot = rep.AnnotatorRegistry.get_annotator("rgb")
    annot.attach([rp])

    # Dedicated 2-eye stereo render product (Pip looking at Momo)
    stereo_rp = rep.create.render_product_tiled(
        cameras=["/World/Troop/pip/eye_L_cam", "/World/Troop/pip/eye_R_cam"],
        tile_resolution=(EYE_RES, EYE_RES),
    )
    stereo_annot = rep.AnnotatorRegistry.get_annotator("rgb")
    stereo_annot.attach([stereo_rp])

    def _aim(pos, tgt, focal_mm: float = 48.0) -> None:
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

    def _grab(weather, settle: int | None = None) -> np.ndarray:
        n_s = args.settle if settle is None else settle
        for k in range(n_s):
            env_rig.apply(weather, 0.0, tick=10 + k, step_precip=False)
            app.update()
        arr = annot.get_data()
        if arr is None or arr.size == 0:
            return np.zeros((720, 1280, 3), dtype=np.uint8)
        return np.asarray(arr, dtype=np.uint8)[:, :, :3].copy()

    def _save_art(im: Image.Image | np.ndarray, fname: str) -> None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        out_p = args.out_dir / fname
        (im if isinstance(im, Image.Image) else Image.fromarray(im)).save(out_p)
        if args.artifact_dir is not None:
            args.artifact_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(out_p, args.artifact_dir / fname)

    w_day = circadian_weather_state(0.45, weather_override="clear", precip_override=0.0, outdoor_temp_override=22.0)
    timeline = omni.timeline.get_timeline_interface()
    timeline.play()
    for _ in range(12):
        env_rig.apply(w_day, 0.0, tick=1, step_precip=False)
        app.update()

    # Sun-facing angle (~28 deg off direct sun so eyes, lips & lids are crisply modeled)
    sp = stage.GetPrimAtPath("/World/Sky/SunLight")
    sv = UsdGeom.Xformable(sp).ComputeLocalToWorldTransform(0.0).TransformDir(Gf.Vec3d(0.0, 0.0, 1.0))
    sn = math.hypot(float(sv[0]), float(sv[1]))
    sun_yaw = math.atan2(-float(sv[0]) / sn, float(sv[1]) / sn)
    base_yaw = sun_yaw + math.radians(28.0)
    fx, fy = -math.sin(base_yaw), math.cos(base_yaw)
    cx0, cy0 = 0.25, -0.78
    cz0 = driver._ground_z(cx0, cy0)

    expr_tiles: list[Image.Image] = []
    fear_tiles: list[Image.Image] = []
    deltas: dict[str, dict] = {}
    apply_counts: dict[str, int] = {}

    for name in NAMES:
        disp = DISPLAY[name]
        c_dir = args.out_dir / name
        c_dir.mkdir(parents=True, exist_ok=True)
        _park_others(driver, {name})
        _set_agent_root(driver, name, cx0, cy0, cz0, base_yaw)
        p_idle = _pose_agent(driver, name, "idle_quad_alert", 4.0, vergence_rad=0.03)
        hw = _local_to_world(driver.agents[name], 0.5 * (p_idle.eye_L_pos + p_idle.eye_R_pos))
        _aim(
            (float(hw[0]) + 0.30 * fx, float(hw[1]) + 0.30 * fy, float(hw[2]) + 0.008),
            (float(hw[0]), float(hw[1]), float(hw[2]) - 0.012),
            focal_mm=48.0,
        )

        # Capture all 6 expressions
        imgs: dict[str, np.ndarray] = {}
        for elabel, ew in FORM6_EXPRESSIONS:
            cnt = apply_expression_weights(stage, f"/World/Troop/{name}", ew)
            apply_counts[name] = int(cnt)
            im = _grab(w_day)
            imgs[elabel] = im
            Image.fromarray(im).save(c_dir / f"{elabel.lower()}.png")
            expr_tiles.append(_label_tile(im, f"{disp} · {elabel}", (420, 236)))

        # Capture 50% scared for the 0 / 50 / 100 fear sweep
        apply_expression_weights(stage, f"/World/Troop/{name}", {"expr_scared": 0.5})
        im_sc50 = _grab(w_day)
        Image.fromarray(im_sc50).save(c_dir / "scared_50.png")

        # Restore neutral cleanly
        apply_expression_weights(stage, f"/World/Troop/{name}", {})

        fear_tiles.append(_label_tile(imgs["Neutral"], f"{disp} · Neutral (0%)", (480, 270)))
        fear_tiles.append(_label_tile(im_sc50, f"{disp} · Scared (50%)", (480, 270)))
        fear_tiles.append(_label_tile(imgs["Scared"], f"{disp} · Scared (100%)", (480, 270)))

        deltas[name] = {
            "scared_50_vs_neutral": round(_mean_abs_luma_diff(im_sc50, imgs["Neutral"]), 3),
            "scared_100_vs_neutral": round(_mean_abs_luma_diff(imgs["Scared"], imgs["Neutral"]), 3),
            "happy_vs_neutral": round(_mean_abs_luma_diff(imgs["Happy"], imgs["Neutral"]), 3),
            "sad_vs_neutral": round(_mean_abs_luma_diff(imgs["Sad"], imgs["Neutral"]), 3),
            "mad_vs_neutral": round(_mean_abs_luma_diff(imgs["Mad"], imgs["Neutral"]), 3),
            "loving_vs_neutral": round(_mean_abs_luma_diff(imgs["Loving"], imgs["Neutral"]), 3),
        }
        print(f"[form6] {disp} apply_cnt={apply_counts[name]} deltas={deltas[name]}", flush=True)

    _save_art(_make_grid(expr_tiles, cols=6), "form6_expressions_all.png")
    _save_art(_make_grid(fear_tiles, cols=3), "form6_fear_sweep.png")

    # 3) Real 64x64 stereo comparison: Pip sees Momo neutral vs scared 100%
    _park_others(driver, {"momo", "pip"})
    obs_yaw = sun_yaw + math.radians(75.0)
    ofx, ofy = -math.sin(obs_yaw), math.cos(obs_yaw)
    _set_agent_root(driver, "pip", cx0, cy0, cz0, obs_yaw)
    _set_agent_root(driver, "momo", cx0 + 0.56 * ofx, cy0 + 0.56 * ofy, driver._ground_z(cx0 + 0.56 * ofx, cy0 + 0.56 * ofy), obs_yaw + math.pi)
    _pose_agent(driver, "pip", "idle_quad_alert", 4.0, vergence_rad=0.06)
    _pose_agent(driver, "momo", "idle_quad_alert", 4.0, vergence_rad=0.03)
    st_tiles = []
    st_pairs = {}
    for elabel, ew in (("Neutral", {}), ("Scared 100%", {"expr_scared": 1.0})):
        apply_expression_weights(stage, "/World/Troop/momo", ew)
        for k in range(args.settle):
            env_rig.apply(w_day, 0.0, tick=20 + k, step_precip=False)
            app.update()
        arr = np.asarray(stereo_annot.get_data(), dtype=np.uint8)[:, :, :3].copy()
        if arr.shape[0] >= EYE_RES * 2 and arr.shape[1] < EYE_RES * 2:
            pair = np.concatenate([arr[:EYE_RES, :EYE_RES], arr[EYE_RES : EYE_RES * 2, :EYE_RES]], axis=1)
        else:
            pair = arr[:EYE_RES, : EYE_RES * 2]
        st_pairs[elabel] = pair
        up = Image.fromarray(pair).resize((pair.shape[1] * 6, pair.shape[0] * 6), Image.Resampling.NEAREST)
        d = ImageDraw.Draw(up)
        d.rectangle([0, 0, 260, 26], fill=(12, 16, 22))
        d.text((8, 7), f"Pip 64x64 -> Momo {elabel}", fill=(240, 246, 255))
        st_tiles.append(up)
    stereo_scared_delta = round(_mean_abs_luma_diff(st_pairs["Scared 100%"], st_pairs["Neutral"]), 3)
    _save_art(_make_grid(st_tiles, cols=1), "form6_stereo_scared_6x.png")

    # 4) Independent eye gaze check under expr_scared=1.0 (head fixed, eyes shifted L / C / R)
    _park_others(driver, {"momo"})
    _set_agent_root(driver, "momo", cx0, cy0, cz0, base_yaw)
    p_g = _pose_agent(driver, "momo", "idle_quad_alert", 4.0, vergence_rad=0.03)
    hw_g = _local_to_world(driver.agents["momo"], 0.5 * (p_g.eye_L_pos + p_g.eye_R_pos))
    _aim(
        (float(hw_g[0]) + 0.25 * fx, float(hw_g[1]) + 0.25 * fy, float(hw_g[2]) + 0.008),
        (float(hw_g[0]), float(hw_g[1]), float(hw_g[2]) - 0.008),
        focal_mm=50.0,
    )
    apply_expression_weights(stage, "/World/Troop/momo", {"expr_scared": 1.0})
    sh = driver._skels["momo"]
    el_idx = sh.joint_basenames.index("eye_L")
    er_idx = sh.joint_basenames.index("eye_R")
    gaze_tiles = []
    for glabel, gyaw_deg in (("Gaze Left (+18°)", 18.0), ("Gaze Center (0°)", 0.0), ("Gaze Right (-18°)", -18.0)):
        rot_mod = p_g.rotations.copy()
        dq = quat_from_axis_angle((0.0, 0.0, 1.0), math.radians(gyaw_deg))
        for ei in (el_idx, er_idx):
            q1 = rot_mod[ei]
            w1, x1, y1, z1 = float(q1[0]), float(q1[1]), float(q1[2]), float(q1[3])
            w2, x2, y2, z2 = float(dq[0]), float(dq[1]), float(dq[2]), float(dq[3])
            rot_mod[ei] = np.array([
                w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            ], dtype=np.float32)
        rot_out = [Gf.Quatf(float(q[0]), float(q[1]), float(q[2]), float(q[3])) for q in rot_mod]
        sh.anim.GetRotationsAttr().Set(rot_out)
        im_g = _grab(w_day)
        gaze_tiles.append(_label_tile(im_g, f"Momo Scared · {glabel}", (480, 270)))
    _save_art(_make_grid(gaze_tiles, cols=3), "form6_eye_gaze_check.png")

    report = {
        "fur_override_count": int(fur_rec.get("count", 0)),
        "eye_override_count": int(eye_rec.get("count", 0)),
        "coat_override_count": int(coat_rec.get("count", 0)),
        "apply_counts": apply_counts,
        "luma_deltas": deltas,
        "stereo_scared_vs_neutral_delta": stereo_scared_delta,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (args.out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[form6] REPORT: {json.dumps(report, indent=2)}", flush=True)
    app.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
