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
"""Comprehensive 4-animal Isaac Sim 6.3 RTX visual verification for Astra form5 models.

Renders ALL 4 marmosets (Momo, Pip, Kiki, Luna) with:
  - 9 studio-matched poses/close-ups per animal (1280x720)
  - All 6 facial expressions per animal (3x2 sheet each + 4-animal overview)
  - 8 authentic Sanctuary lighting conditions across all 4 animals (zero fake character lights!)
  - Full 12-pair 64x64 stereo vision matrix (original 128x64 + 6x nearest enlargements)
  - 4-frame moving stereo sequence (Pip walking across Momo's field of view)
  - Steady-state FPS, VRAM, and stereo sensor throughput benchmark

Never modifies any USD asset or texture on disk.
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
EXPRESSIONS = (
    ("neutral", {}),
    ("happy", {"expr_happy": 1.0}),
    ("loving", {"expr_loving": 0.9}),
    ("sad", {"expr_sad": 1.0}),
    ("scared", {"expr_scared": 1.0}),
    ("mad", {"expr_mad": 1.0}),
)


def _local_to_world(ag, local_xyz: tuple[float, float, float] | np.ndarray) -> np.ndarray:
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


def _set_caregiver_root(driver, x: float, y: float, z: float, yaw_rad: float) -> None:
    from pxr import Gf  # type: ignore[import-not-found]

    cg = driver.caregiver
    cg.x, cg.y, cg.z, cg.yaw_rad = float(x), float(y), float(z), float(yaw_rad)
    if driver._cg_root is not None:
        t_op, r_op = driver._cg_root
        t_op.Set(Gf.Vec3d(cg.x, cg.y, cg.z))
        r_op.Set(math.degrees(cg.yaw_rad))


def _pose_agent(
    driver,
    name: str,
    clip_name: str,
    frame: float,
    *,
    overlay_clip: str | None = None,
    overlay_frame: float = 0.0,
    head_yaw: float = 0.0,
    head_pitch: float = 0.0,
    vergence_rad: float = 0.03,
):
    ctrl = driver._anim_ctrls[name]
    ctrl.current_clip = clip_name
    ctrl.current_frame = float(frame)
    ctrl.prev_clip = None
    ctrl.oneshot_done = False
    if overlay_clip is not None:
        ctrl._overlay.active = True
        ctrl._overlay.fade_out = False
        ctrl._overlay.clip_name = overlay_clip
        ctrl._overlay.frame = float(overlay_frame)
        ctrl._overlay.weight = 1.0
    else:
        ctrl._overlay.active = False
        ctrl._overlay.fade_out = False
        ctrl._overlay.weight = 0.0
    pose = ctrl.step(
        target_clip=clip_name,
        dt=0.0,
        speed_3d=0.0,
        head_yaw=head_yaw,
        head_pitch=head_pitch,
        head_cock=0.0,
        vergence_rad=vergence_rad,
        overlay_clip=overlay_clip,
    )
    driver.apply_authored_pose(name, pose, head_yaw=head_yaw, head_pitch=head_pitch, vergence_rad=vergence_rad)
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
    _set_caregiver_root(driver, -4.5, 1.9, driver._ground_z(-4.5, 1.9), 0.0)


def _label_tile(img: np.ndarray, label: str, size: tuple[int, int] | None = None) -> Image.Image:
    im = Image.fromarray(img)
    if size is not None and im.size != size:
        im = im.resize(size, Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(im)
    draw.rectangle([0, 0, min(im.width, max(120, len(label) * 9 + 18)), 26], fill=(12, 16, 22))
    draw.text((8, 7), label, fill=(240, 246, 255))
    return im


def _make_grid(tiles: list[Image.Image], cols: int, bg=(12, 16, 22)) -> Image.Image:
    if not tiles:
        return Image.new("RGB", (64, 64), bg)
    tw, th = tiles[0].size
    rows = math.ceil(len(tiles) / cols)
    canvas = Image.new("RGB", (tw * cols, th * rows), bg)
    for idx, t in enumerate(tiles):
        r, c = divmod(idx, cols)
        canvas.paste(t, (c * tw, r * th))
    return canvas


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--usdc", type=Path, default=GEN_DIR / "sanctuary_world.usdc")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--artifact-dir", type=Path, default=None)
    parser.add_argument("--fur-mode", choices=("omni_pbr", "usd_preview", "none"), default="omni_pbr")
    parser.add_argument("--eye-mode", choices=("none", "omni_pbr", "usd_preview"), default="none")
    parser.add_argument("--coat-mode", choices=("none", "tuned"), default="none")
    parser.add_argument("--sky-fill-scale", type=float, default=1.0)
    parser.add_argument("--settle-hero", type=int, default=12)
    parser.add_argument("--settle-sheet", type=int, default=10)
    parser.add_argument("--prefix", default="s7f5")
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
    from pxr import Gf, UsdGeom, UsdLux  # type: ignore[import-not-found]

    from sanctuary.env_sensors import SanctuaryEnvSensors, circadian_weather_state
    from sanctuary.fur_material_overrides import apply_fur_material_overrides
    from sanctuary.isaac_runtime import (
        EYE_RES,
        _EnvironmentRig,
        _configure_rtx_settings,
        _gpu_vram_used_mb,
        apply_expression_weights,
    )
    from sanctuary.usd_skel_driver import TREE_SPECS, UsdSkelTroopDriver

    t_start = time.perf_counter()
    settings = carb.settings.get_settings()
    _configure_rtx_settings(settings)
    frac_cutout = bool(settings.get_as_bool("/rtx/raytracing/fractionalCutoutOpacity"))

    usd_ctx = omni.usd.get_context()
    usd_ctx.open_stage(str(args.usdc))
    for _ in range(10):
        app.update()
    stage = usd_ctx.get_stage()

    # Apply reversible material overrides strictly in memory
    fur_rec = apply_fur_material_overrides(stage, mode=args.fur_mode)
    eye_rec = {"mode": "none", "count": 0}
    coat_rec = {"mode": "none", "count": 0}
    if args.eye_mode != "none":
        from sanctuary.eye_material_overrides import apply_eye_material_overrides
        eye_rec = apply_eye_material_overrides(stage, mode=args.eye_mode)
    if args.coat_mode != "none":
        from sanctuary.eye_material_overrides import apply_coat_material_overrides
        coat_rec = apply_coat_material_overrides(stage, mode=args.coat_mode)

    # Temporarily hide discovery props in memory so portrait clearings are unobstructed
    disc_prim = stage.GetPrimAtPath("/World/Discovery")
    if disc_prim.IsValid():
        UsdGeom.Imageable(disc_prim).MakeInvisible()

    sensors = SanctuaryEnvSensors(args.usdc)
    env_rig = _EnvironmentRig(stage, sensors, settings)
    driver = UsdSkelTroopDriver(stage)

    # Dedicated inspection camera (1280x720)
    cam_path = "/World/Cameras/Form5VerifyCam"
    cam_prim = UsdGeom.Camera.Define(stage, cam_path)
    cam_prim.GetClippingRangeAttr().Set(Gf.Vec2f(0.025, 250.0))
    cam_prim.GetFocalLengthAttr().Set(38.0)
    cam_prim.GetHorizontalApertureAttr().Set(24.0)
    cam_xf = UsdGeom.Xformable(cam_prim.GetPrim())
    cam_xf.ClearXformOpOrder()
    cam_t = cam_xf.AddTranslateOp()
    cam_o = cam_xf.AddOrientOp()

    rp = rep.create.render_product(cam_path, (1280, 720))
    annot = rep.AnnotatorRegistry.get_annotator("rgb")
    annot.attach([rp])

    # Dedicated 8-eye tiled render product (for stereo matrix + throughput bench)
    eye_cam_paths = [f"/World/Troop/{n}/eye_{s}_cam" for n in NAMES for s in ("L", "R")]
    eyes_rp = rep.create.render_product_tiled(cameras=eye_cam_paths, tile_resolution=(EYE_RES, EYE_RES))
    eyes_annot = rep.AnnotatorRegistry.get_annotator("rgb")
    eyes_annot.attach([eyes_rp])

    def _aim_cam(pos: tuple[float, float, float], tgt: tuple[float, float, float], focal_mm: float = 38.0) -> None:
        cam_prim.GetFocalLengthAttr().Set(float(focal_mm))
        cp = Gf.Vec3d(*pos)
        tp = Gf.Vec3d(*tgt)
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

    def _read_main_rgb() -> np.ndarray:
        arr = annot.get_data()
        if arr is None or arr.size == 0:
            return np.zeros((720, 1280, 3), dtype=np.uint8)
        arr = np.asarray(arr, dtype=np.uint8)
        return arr[:, :, :3].copy() if arr.ndim == 3 and arr.shape[2] >= 3 else arr

    def _read_all_eyes() -> np.ndarray:
        mega = np.asarray(eyes_annot.get_data(), dtype=np.uint8)
        if mega.ndim < 3:
            return np.zeros((4, 2, EYE_RES, EYE_RES, 3), dtype=np.uint8)
        mega = mega[:, :, :3]
        h, w = mega.shape[:2]
        cols = max(1, w // EYE_RES)
        rows = max(1, h // EYE_RES)
        if rows * cols >= 8 and h >= rows * EYE_RES and w >= cols * EYE_RES:
            tiles = (
                mega[: rows * EYE_RES, : cols * EYE_RES]
                .reshape(rows, EYE_RES, cols, EYE_RES, 3)
                .transpose(0, 2, 1, 3, 4)
                .reshape(rows * cols, EYE_RES, EYE_RES, 3)[:8]
            )
            return tiles.reshape(4, 2, EYE_RES, EYE_RES, 3).copy()
        return np.zeros((4, 2, EYE_RES, EYE_RES, 3), dtype=np.uint8)

    def _get_sun_xy_from_stage() -> tuple[float, float]:
        sp = stage.GetPrimAtPath("/World/Sky/SunLight")
        if sp.IsValid():
            # DistantLight shines along local -Z -> sun position lies along local +Z
            m = UsdGeom.Xformable(sp).ComputeLocalToWorldTransform(0.0)
            v = m.TransformDir(Gf.Vec3d(0.0, 0.0, 1.0))
            n = math.hypot(float(v[0]), float(v[1]))
            if n > 1e-4:
                return (float(v[0]) / n, float(v[1]) / n)
        return (0.7, -0.7)

    def _apply_weather_with_optional_fill(weather, tick: int) -> None:
        env_rig.apply(weather, 0.0, tick=tick, step_precip=False)
        if args.sky_fill_scale != 1.0 and env_rig.dome_prim.IsValid() and weather.sun_elev > 0.28:
            dl = UsdLux.DomeLight(env_rig.dome_prim)
            dl.GetIntensityAttr().Set(float(920.0 * args.sky_fill_scale))

    def _render_frame(weather, settle: int, out_path: Path | None = None) -> np.ndarray:
        for k in range(settle):
            _apply_weather_with_optional_fill(weather, 10 + k)
            app.update()
        img = _read_main_rgb()
        if out_path is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(img).save(out_path)
        return img

    def _save_art(img_or_pil, name: str) -> None:
        out_p = args.out_dir / name
        out_p.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(img_or_pil, Image.Image):
            img_or_pil.save(out_p)
        else:
            Image.fromarray(img_or_pil).save(out_p)
        if args.artifact_dir is not None:
            args.artifact_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(out_p, args.artifact_dir / name)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    w_midday = circadian_weather_state(0.45, weather_override="clear", precip_override=0.0, outdoor_temp_override=22.0)
    w_overhead = circadian_weather_state(0.50, weather_override="clear", precip_override=0.0, outdoor_temp_override=22.0)
    w_golden = circadian_weather_state(0.66, weather_override="clear", precip_override=0.0, outdoor_temp_override=19.0)

    timeline = omni.timeline.get_timeline_interface()
    timeline.play()
    for _ in range(12):
        _apply_weather_with_optional_fill(w_midday, 1)
        app.update()

    sun_x, sun_y = _get_sun_xy_from_stage()
    sun_facing_yaw = math.atan2(-sun_x, sun_y)  # +Y local forward points straight toward SunLight!
    print(f"[form5] sun_dir_xy=({sun_x:.3f},{sun_y:.3f}) yaw={math.degrees(sun_facing_yaw):.1f}deg frac_cutout={frac_cutout}", flush=True)

    # Open flat sunlit clearing with ZERO ground props
    cx0, cy0 = 0.25, -0.78
    cz0 = driver._ground_z(cx0, cy0)
    apple_item = next((f for f in driver._fruits if f.get("kind") == "apple"), driver._fruits[0])

    # Collectors for contact sheets
    sheets: dict[str, list[Image.Image]] = {
        "frontal_neutral": [],
        "three_quarter": [],
        "side_profile": [],
        "call_phee_f16": [],
        "forage_eat": [],
        "walk_quad": [],
        "climb_vertical": [],
        "eyes_tufts_closeup": [],
        "hands_feet_tail_closeup": [],
    }
    expr_rows: list[Image.Image] = []
    px = args.prefix

    # ── 1) Per-character poses & expressions for ALL 4 marmosets ─────────────
    for name in NAMES:
        ag = driver.agents[name]
        disp = DISPLAY[name]
        c_dir = args.out_dir / name
        c_dir.mkdir(parents=True, exist_ok=True)
        # Keep neutral expression between expression tests
        apply_expression_weights(stage, f"/World/Troop/{name}", {})

        # Face ~35 deg from sun so sunlit coat + natural face modeling both show
        base_yaw = sun_facing_yaw + math.radians(28.0)
        _park_others(driver, {name})
        _set_agent_root(driver, name, cx0, cy0, cz0, base_yaw)
        fx, fy = -math.sin(base_yaw), math.cos(base_yaw)
        rx, ry = math.cos(base_yaw), math.sin(base_yaw)

        # (a) Neutral frontal portrait
        p_idle = _pose_agent(driver, name, "idle_quad_alert", 4.0, vergence_rad=0.03)
        head_w = _local_to_world(ag, 0.5 * (p_idle.eye_L_pos + p_idle.eye_R_pos))
        _aim_cam((float(head_w[0]) + 0.34 * fx, float(head_w[1]) + 0.34 * fy, float(head_w[2]) + 0.01),
                 (float(head_w[0]), float(head_w[1]), float(head_w[2]) - 0.015), focal_mm=45.0)
        im_fr = _render_frame(w_midday, args.settle_hero, c_dir / "frontal_neutral.png")
        sheets["frontal_neutral"].append(_label_tile(im_fr, f"{disp} · Frontal", (640, 360)))

        # (b) Three-quarter portrait
        _aim_cam((float(head_w[0]) + 0.30 * fx + 0.20 * rx, float(head_w[1]) + 0.30 * fy + 0.20 * ry, float(head_w[2]) + 0.02),
                 (float(head_w[0]), float(head_w[1]), float(head_w[2]) - 0.02), focal_mm=44.0)
        im_34 = _render_frame(w_midday, args.settle_sheet, c_dir / "three_quarter.png")
        sheets["three_quarter"].append(_label_tile(im_34, f"{disp} · 3/4", (640, 360)))

        # (c) Side profile (pulled back slightly so crown & ear tufts stay uncropped!)
        _aim_cam((float(head_w[0]) + 0.48 * rx, float(head_w[1]) + 0.48 * ry, float(head_w[2]) + 0.015),
                 (float(head_w[0]), float(head_w[1]), float(head_w[2]) - 0.015), focal_mm=44.0)
        im_sp = _render_frame(w_midday, args.settle_sheet, c_dir / "side_profile.png")
        sheets["side_profile"].append(_label_tile(im_sp, f"{disp} · Profile", (640, 360)))

        # (d) Eyes + eyelids + ear tufts macro close-up
        _aim_cam((float(head_w[0]) + 0.21 * fx + 0.05 * rx, float(head_w[1]) + 0.21 * fy + 0.05 * ry, float(head_w[2]) + 0.008),
                 (float(head_w[0]), float(head_w[1]), float(head_w[2]) - 0.002), focal_mm=48.0)
        im_ey = _render_frame(w_midday, args.settle_hero, c_dir / "eyes_tufts_closeup.png")
        sheets["eyes_tufts_closeup"].append(_label_tile(im_ey, f"{disp} · Eyes & Tufts", (640, 360)))

        # (e) call_phee frame 16 (direct sunlight matching Astra compare-direct.png)
        p_phee = _pose_agent(driver, name, "call_phee", 16.0, vergence_rad=0.03)
        hw_p = _local_to_world(ag, 0.5 * (p_phee.eye_L_pos + p_phee.eye_R_pos))
        jw_p = _local_to_world(ag, p_phee.jaw_pos)
        tgt_p = 0.65 * hw_p + 0.35 * jw_p
        _aim_cam((float(tgt_p[0]) + 0.30 * fx + 0.16 * rx, float(tgt_p[1]) + 0.30 * fy + 0.16 * ry, float(tgt_p[2]) + 0.015),
                 tuple(float(c) for c in tgt_p), focal_mm=45.0)
        im_ph = _render_frame(w_midday, args.settle_hero, c_dir / "call_phee_f16.png")
        sheets["call_phee_f16"].append(_label_tile(im_ph, f"{disp} · call_phee F16", (640, 360)))

        # (f) forage_eat holding real Sanctuary apple
        ag.eating_timer = 2.0
        _pose_agent(driver, name, "forage_eat", 15.0, vergence_rad=0.14)
        driver._attach_held_food(ag, apple_item, is_treat=False)
        driver._update_held_food_transform(ag)
        _aim_cam((cx0 + 0.52 * fx + 0.38 * rx, cy0 + 0.52 * fy + 0.38 * ry, cz0 + 0.26),
                 (cx0 + 0.04 * fx, cy0 + 0.04 * fy, cz0 + 0.15), focal_mm=34.0)
        im_eat = _render_frame(w_midday, args.settle_sheet, c_dir / "forage_eat.png")
        sheets["forage_eat"].append(_label_tile(im_eat, f"{disp} · forage_eat", (640, 360)))
        driver._release_held_food(ag)
        ag.eating_timer = 0.0

        # (g) walk_quad full-body silhouette
        _pose_agent(driver, name, "walk_quad", 6.0, vergence_rad=0.03)
        _aim_cam((cx0 + 0.88 * rx + 0.24 * fx, cy0 + 0.88 * ry + 0.24 * fy, cz0 + 0.24),
                 (cx0 - 0.04 * fx, cy0 - 0.04 * fy, cz0 + 0.13), focal_mm=34.0)
        im_wk = _render_frame(w_midday, args.settle_sheet, c_dir / "walk_quad.png")
        sheets["walk_quad"].append(_label_tile(im_wk, f"{disp} · walk_quad F6", (640, 360)))

        # (h) Hands, feet & tail close-up (low oblique angle showing digits & banded tail!)
        _aim_cam((cx0 + 0.58 * rx - 0.20 * fx, cy0 + 0.58 * ry - 0.20 * fy, cz0 + 0.14),
                 (cx0 - 0.12 * fx, cy0 - 0.12 * fy, cz0 + 0.06), focal_mm=36.0)
        im_hft = _render_frame(w_midday, args.settle_sheet, c_dir / "hands_feet_tail_closeup.png")
        sheets["hands_feet_tail_closeup"].append(_label_tile(im_hft, f"{disp} · Hands/Feet/Tail", (640, 360)))

        # (i) Climbing pose on Tree_0 trunk
        tx, ty, sc = TREE_SPECS[0]
        tz = driver._ground_z(tx, ty) - 0.03
        az = math.atan2(-1.0, -0.5)
        r_h = (0.27 * sc + (0.15 - 0.27) * sc * (0.95 / (3.2 * sc))) + 0.075 * sc
        cl_x = tx + math.cos(az) * r_h
        cl_y = ty + math.sin(az) * r_h
        cl_z = tz + 0.95
        cl_yaw = math.atan2(-(tx - cl_x), ty - cl_y)
        _set_agent_root(driver, name, cl_x, cl_y, cl_z, cl_yaw)
        _pose_agent(driver, name, "climb_vertical", 8.0, vergence_rad=0.04)
        _aim_cam((cl_x + math.cos(az - 0.72) * 0.92, cl_y + math.sin(az - 0.72) * 0.92, cl_z + 0.24),
                 (cl_x, cl_y, cl_z + 0.26), focal_mm=30.0)
        im_cl = _render_frame(w_midday, args.settle_sheet, c_dir / "climb_vertical.png")
        sheets["climb_vertical"].append(_label_tile(im_cl, f"{disp} · climb_vertical", (640, 360)))

        # (j) All 6 facial expressions (3x2 contact sheet per animal)
        _set_agent_root(driver, name, cx0, cy0, cz0, base_yaw)
        _pose_agent(driver, name, "idle_quad_alert", 4.0, vergence_rad=0.03)
        _aim_cam((float(head_w[0]) + 0.30 * fx, float(head_w[1]) + 0.30 * fy, float(head_w[2]) + 0.01),
                 (float(head_w[0]), float(head_w[1]), float(head_w[2]) - 0.012), focal_mm=46.0)
        e_tiles = []
        for ename, ew in EXPRESSIONS:
            apply_expression_weights(stage, f"/World/Troop/{name}", ew)
            im_e = _render_frame(w_midday, args.settle_sheet)
            e_tiles.append(_label_tile(im_e, f"{disp} · {ename}", (420, 236)))
        apply_expression_weights(stage, f"/World/Troop/{name}", {})
        e_sheet = _make_grid(e_tiles, cols=3)
        e_sheet.save(c_dir / "expressions.png")
        expr_rows.append(e_sheet.resize((1260, 472), Image.Resampling.LANCZOS))
        print(f"[form5] Finished all poses & expressions for {disp}", flush=True)

    # Save 4-animal composite sheets
    for k, tiles in sheets.items():
        _save_art(_make_grid(tiles, cols=2), f"{px}_{k}.png")
    _save_art(_make_grid(expr_rows, cols=1), f"{px}_expressions_all.png")

    # ── 2) 8-condition authentic Sanctuary lighting sweep (ALL 4 animals!) ───
    light_specs = [
        ("1. Midday Front Sun",   w_midday,   cx0,  cy0,  sun_facing_yaw,                     0.0),
        ("2. Sun 45° Side",       w_midday,   cx0,  cy0,  sun_facing_yaw + math.radians(45),  0.0),
        ("3. Overhead Sun",       w_overhead, cx0,  cy0,  sun_facing_yaw + math.radians(15),  0.0),
        ("4. Backlit Ear Tufts",  w_midday,   cx0,  cy0,  sun_facing_yaw + math.pi,           0.0),
        ("5. Open Shade (N)",     w_midday,  -3.65, 3.85, math.radians(180.0),                0.0),
        ("6. Canopy Dappled",     w_midday,   1.85, 3.15, math.radians(-145.0),               0.0),
        ("7. Golden Hour",        w_golden,   cx0,  cy0,  sun_facing_yaw + math.radians(18),  0.0),
        ("8. Cabin Hearth",       w_midday,  -3.50, 0.10, math.radians(85.0),                 0.04),
    ]
    tiles_14: list[Image.Image] = []
    tiles_58: list[Image.Image] = []
    for li, (llabel, lweather, lx, ly, lyaw, lz_ov) in enumerate(light_specs):
        lz = lz_ov if lz_ov > 0.0 else driver._ground_z(lx, ly)
        fx, fy = -math.sin(lyaw), math.cos(lyaw)
        for name in NAMES:
            _park_others(driver, {name})
            _set_agent_root(driver, name, lx, ly, lz, lyaw)
            pose_l = _pose_agent(driver, name, "idle_quad_alert", 4.0, vergence_rad=0.03)
            hw = _local_to_world(driver.agents[name], 0.5 * (pose_l.eye_L_pos + pose_l.eye_R_pos))
            _aim_cam((float(hw[0]) + 0.32 * fx, float(hw[1]) + 0.32 * fy, float(hw[2]) + 0.01),
                     (float(hw[0]), float(hw[1]), float(hw[2]) - 0.015), focal_mm=44.0)
            im_l = _render_frame(lweather, args.settle_sheet)
            tile = _label_tile(im_l, f"{llabel} · {DISPLAY[name]}", (400, 225))
            if li < 4:
                tiles_14.append(tile)
            else:
                tiles_58.append(tile)
    _save_art(_make_grid(tiles_14, cols=4), f"{px}_lighting_1to4.png")
    _save_art(_make_grid(tiles_58, cols=4), f"{px}_lighting_5to8.png")
    print("[form5] Finished 8-condition lighting sweep (32 frames)", flush=True)

    # ── 3) Actual 64x64 stereo vision matrix (all 12 observer->target pairs!) ─
    stereo_dir = args.out_dir / "stereo_64x64"
    stereo_dir.mkdir(parents=True, exist_ok=True)
    stereo_tiles_6x: list[Image.Image] = []
    stereo_stats: dict[str, dict] = {}

    obs_yaw = sun_facing_yaw + math.radians(75.0)
    ofx, ofy = -math.sin(obs_yaw), math.cos(obs_yaw)
    for obs_idx, obs_name in enumerate(NAMES):
        for tgt_name in NAMES:
            if tgt_name == obs_name:
                continue
            _park_others(driver, {obs_name, tgt_name})
            tx_s = cx0 + 0.56 * ofx
            ty_s = cy0 + 0.56 * ofy
            _set_agent_root(driver, obs_name, cx0, cy0, cz0, obs_yaw)
            _set_agent_root(driver, tgt_name, tx_s, ty_s, driver._ground_z(tx_s, ty_s), obs_yaw + math.pi)
            _pose_agent(driver, obs_name, "idle_quad_alert", 4.0, vergence_rad=0.06)
            _pose_agent(driver, tgt_name, "idle_quad_alert", 4.0, vergence_rad=0.03)
            for k in range(args.settle_sheet):
                _apply_weather_with_optional_fill(w_midday, 20 + k)
                app.update()
            eyes = _read_all_eyes()
            pair_lr = np.concatenate([eyes[obs_idx, 0], eyes[obs_idx, 1]], axis=1)
            Image.fromarray(pair_lr).save(stereo_dir / f"{obs_name}_sees_{tgt_name}_64x64.png")
            up_6x = Image.fromarray(pair_lr).resize((pair_lr.shape[1] * 6, pair_lr.shape[0] * 6), Image.Resampling.NEAREST)
            up_6x.save(stereo_dir / f"{obs_name}_sees_{tgt_name}_6x.png")
            l_arr, r_arr = eyes[obs_idx, 0].astype(np.float32), eyes[obs_idx, 1].astype(np.float32)
            disp_diff = float(np.abs(l_arr - r_arr).mean())
            stereo_stats[f"{obs_name}_sees_{tgt_name}"] = {
                "mean": round(float(pair_lr.mean()), 2),
                "std": round(float(pair_lr.std()), 2),
                "lr_abs_diff": round(disp_diff, 2),
            }
            d = ImageDraw.Draw(up_6x)
            lbl = f"{DISPLAY[obs_name]} sees {DISPLAY[tgt_name]} (L|R, Δ={disp_diff:.1f})"
            d.rectangle([0, 0, min(up_6x.width, len(lbl) * 8 + 14), 24], fill=(12, 16, 22))
            d.text((6, 5), lbl, fill=(240, 246, 255))
            stereo_tiles_6x.append(up_6x.resize((512, 256), Image.Resampling.NEAREST))

    _save_art(_make_grid(stereo_tiles_6x, cols=3), f"{px}_stereo_64x64_matrix_6x.png")

    # Moving stereo sequence: Pip walking laterally across Momo's sunlit view (4 ticks)
    _park_others(driver, {"momo", "pip"})
    _set_agent_root(driver, "momo", cx0, cy0, cz0, obs_yaw)
    _pose_agent(driver, "momo", "idle_quad_alert", 4.0, vergence_rad=0.06)
    orx, ory = math.cos(obs_yaw), math.sin(obs_yaw)
    seq_strips = []
    seq_6x = []
    for step_i, lat in enumerate((-0.18, -0.06, 0.06, 0.18)):
        px_m = cx0 + 0.48 * ofx + lat * orx
        py_m = cy0 + 0.48 * ofy + lat * ory
        _set_agent_root(driver, "pip", px_m, py_m, driver._ground_z(px_m, py_m), obs_yaw + math.radians(90.0))
        _pose_agent(driver, "pip", "walk_quad", float(step_i * 4), vergence_rad=0.03)
        for k in range(args.settle_sheet):
            _apply_weather_with_optional_fill(w_midday, 30 + k)
            app.update()
        eyes = _read_all_eyes()
        pair = np.concatenate([eyes[0, 0], eyes[0, 1]], axis=1)
        seq_strips.append(pair)
        up = Image.fromarray(pair).resize((pair.shape[1] * 6, pair.shape[0] * 6), Image.Resampling.NEAREST)
        d = ImageDraw.Draw(up)
        d.rectangle([0, 0, 210, 24], fill=(12, 16, 22))
        d.text((6, 5), f"t={step_i} Pip walk F{step_i * 4}", fill=(240, 246, 255))
        seq_6x.append(up.resize((512, 256), Image.Resampling.NEAREST))
    _save_art(np.concatenate(seq_strips, axis=0), f"{px}_stereo_moving_seq_64x64.png")
    _save_art(_make_grid(seq_6x, cols=2), f"{px}_stereo_moving_seq_6x.png")
    print("[form5] Finished 12-pair stereo matrix + moving sequence", flush=True)

    # ── 4) Steady-state performance benchmark ────────────────────────────────
    # Warm up and measure 30 frames with main 1280x720 + 8-eye 64x64 tiled RP
    for _ in range(8):
        app.update()
    t0 = time.perf_counter()
    n_bench = 30
    for _ in range(n_bench):
        app.update()
        _ = _read_all_eyes()
    dt_b = time.perf_counter() - t0
    fps = round(n_bench / max(dt_b, 1e-6), 2)
    avg_ms = round((dt_b / n_bench) * 1000.0, 2)
    vram_mb = _gpu_vram_used_mb()

    report = {
        "fur_mode": args.fur_mode,
        "fur_override_count": int(fur_rec.get("count", 0)),
        "eye_mode": args.eye_mode,
        "eye_override_count": int(eye_rec.get("count", 0)),
        "coat_mode": args.coat_mode,
        "coat_override_count": int(coat_rec.get("count", 0)),
        "sky_fill_scale": float(args.sky_fill_scale),
        "fractional_cutout_opacity": frac_cutout,
        "fps_steady_state": fps,
        "avg_frame_ms": avg_ms,
        "vram_used_mb": vram_mb,
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "stereo_stats": stereo_stats,
    }
    (args.out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[form5] REPORT: {json.dumps(report, indent=2)}", flush=True)
    app.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
