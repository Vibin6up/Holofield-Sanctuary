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
"""Live Isaac Sim 6.3 RTX visual verification of Astra's 18-clip animation integration.

Renders 5 close-up 1280x720 showcase shots into `assets/generated/s6_renders/`
(and copies them to `--artifact-dir` when provided) without modifying any USD
asset on disk:
  1. `s6_forage_eat_closeup.png`  — Momo at `forage_eat` F15 holding a real apple
  2. `s6_groom_pair_closeup.png`  — Momo (`groom_give` F18) + Pip (`groom_receive` F18)
  3. `s6_call_phee_closeup.png`   — Momo `call_phee` peak open-mouth portrait (F16)
  4. `s6_caregiver_kneel_wave.png` — Caregiver `cg_kneel_idle` + `cg_wave_call` F20 + Momo
  5. `s6_perched_forage_eat.png`  — Luna perched on `Stump_0` eating with upper-body overlay F15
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
from PIL import Image

_NVIDIA_ICD = Path("/usr/share/vulkan/icd.d/nvidia_icd.json")
if "VK_ICD_FILENAMES" not in os.environ and _NVIDIA_ICD.exists():
    os.environ["VK_ICD_FILENAMES"] = str(_NVIDIA_ICD)

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

GEN_DIR = REPO_ROOT / "assets" / "generated"
OUT_DIR = GEN_DIR / "s6_renders"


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


def _pose_agent_exact(driver, name: str, clip_name: str, frame: float, *, overlay_clip: str | None = None, overlay_frame: float = 0.0, vergence_rad: float = 0.03):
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
        head_yaw=0.0,
        head_pitch=0.0,
        head_cock=0.0,
        vergence_rad=vergence_rad,
        overlay_clip=overlay_clip,
    )
    driver.apply_authored_pose(name, pose, head_yaw=0.0, head_pitch=0.0, vergence_rad=vergence_rad)
    return pose


def _pose_caregiver_exact(driver, base_clip: str, base_frame: float, *, overlay_clip: str | None = None, overlay_frame: float = 0.0):
    ctrl = driver._cg_anim_ctrl
    ctrl.current_clip = base_clip
    ctrl.current_frame = float(base_frame)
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
        target_clip=base_clip,
        dt=0.0,
        speed_3d=0.0,
        head_yaw=0.0,
        head_pitch=0.0,
        vergence_rad=0.02,
        overlay_clip=overlay_clip,
    )
    driver._write_skel_pose(driver._cg_skel, pose)
    return pose


def _park_others(driver, keep: set[str]) -> None:
    park_spots = [(-4.2, -1.6), (-4.2, 1.6), (-3.5, -1.6), (-3.5, 1.6)]
    idx = 0
    for n in ("momo", "pip", "kiki", "luna"):
        if n in keep:
            continue
        px, py = park_spots[idx % len(park_spots)]
        idx += 1
        _set_agent_root(driver, n, px, py, driver._ground_z(px, py), 0.0)
        _pose_agent_exact(driver, n, "idle_quad_alert", 0.0)
    if "caregiver" not in keep:
        _set_caregiver_root(driver, -4.5, 1.8, driver._ground_z(-4.5, 1.8), 0.0)
        _pose_caregiver_exact(driver, "cg_idle", 0.0)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--usdc", type=Path, default=GEN_DIR / "sanctuary_world.usdc")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--artifact-dir", type=Path, default=None)
    parser.add_argument("--settle-frames", type=int, default=14)
    parser.add_argument("--fur-mode", choices=("omni_pbr", "usd_preview", "none"), default="omni_pbr")
    parser.add_argument("--prefix", default="s6")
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
    from pxr import Gf, UsdGeom  # type: ignore[import-not-found]

    from sanctuary.animation_library import compute_skeleton_fk
    from sanctuary.env_sensors import SanctuaryEnvSensors, circadian_weather_state
    from sanctuary.fur_material_overrides import apply_fur_material_overrides
    from sanctuary.eye_material_overrides import apply_eye_material_overrides
    from sanctuary.isaac_runtime import EYE_RES, _EnvironmentRig, _configure_rtx_settings
    from sanctuary.usd_skel_driver import UsdSkelTroopDriver

    t_start = time.perf_counter()
    settings = carb.settings.get_settings()
    _configure_rtx_settings(settings)

    usd_ctx = omni.usd.get_context()
    usd_ctx.open_stage(str(args.usdc))
    for _ in range(10):
        app.update()
    stage = usd_ctx.get_stage()
    fur_rec = apply_fur_material_overrides(stage, mode=args.fur_mode)
    apply_eye_material_overrides(stage, mode="omni_pbr" if args.fur_mode == "omni_pbr" else "none")
    print(f"[verify-s6] fur_mode={args.fur_mode} overridden={fur_rec.get('count', 0)}", flush=True)

    sensors = SanctuaryEnvSensors(args.usdc)
    env_rig = _EnvironmentRig(stage, sensors, settings)
    driver = UsdSkelTroopDriver(stage)
    assert driver.anim_library.available, "Astra animation library failed to load!"
    assert len(driver.anim_library.clips) == 18, f"Expected 18 clips, got {len(driver.anim_library.clips)}"

    # Create dedicated close-up verification camera (1280x720)
    cam_path = "/World/Cameras/VerifyCloseCam"
    cam_prim = UsdGeom.Camera.Define(stage, cam_path)
    cam_prim.GetClippingRangeAttr().Set(Gf.Vec2f(0.03, 250.0))
    cam_prim.GetFocalLengthAttr().Set(35.0)
    cam_prim.GetHorizontalApertureAttr().Set(24.0)
    cam_xf = UsdGeom.Xformable(cam_prim.GetPrim())
    cam_xf.ClearXformOpOrder()
    cam_t = cam_xf.AddTranslateOp()
    cam_o = cam_xf.AddOrientOp()

    rp = rep.create.render_product(cam_path, (1280, 720))
    annot = rep.AnnotatorRegistry.get_annotator("rgb")
    annot.attach([rp])

    def _aim_cam(pos: tuple[float, float, float], tgt: tuple[float, float, float], focal_mm: float = 35.0) -> None:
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

    def _read_rgb() -> np.ndarray:
        arr = annot.get_data()
        if arr is None or arr.size == 0:
            return np.zeros((720, 1280, 3), dtype=np.uint8)
        arr = np.asarray(arr, dtype=np.uint8)
        return arr[:, :, :3].copy() if arr.ndim == 3 and arr.shape[2] >= 3 else arr

    def _save_img(filename: str, img: np.ndarray) -> dict:
        out_path = args.out_dir / filename
        Image.fromarray(img).save(out_path)
        if args.artifact_dir is not None:
            args.artifact_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(out_path, args.artifact_dir / filename)
        stats = {
            "path": str(out_path),
            "shape": list(img.shape),
            "mean": round(float(img.mean()), 2),
            "std": round(float(img.std()), 2),
        }
        print(f"[verify-s6] Saved {filename} mean={stats['mean']} std={stats['std']}", flush=True)
        return stats

    def _settle_and_save(filename: str) -> dict:
        t_f0 = time.perf_counter()
        for k in range(args.settle_frames):
            env_rig.apply(weather, 0.0, tick=10 + k, step_precip=False)
            app.update()
        ms_per_frame = (time.perf_counter() - t_f0) * 1000.0 / max(1, args.settle_frames)
        img = _read_rgb()
        stats = _save_img(filename, img)
        stats["avg_frame_ms"] = round(ms_per_frame, 2)
        return stats

    px = args.prefix

    # Bright clear midday lighting for crisp anatomical inspection
    weather = circadian_weather_state(0.45, weather_override="clear", precip_override=0.0, outdoor_temp_override=22.0)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    timeline = omni.timeline.get_timeline_interface()
    timeline.play()
    for _ in range(16):
        env_rig.apply(weather, 0.0, tick=1, step_precip=False)
        app.update()

    # Pick an apple fruit for eating shots
    apple_item = next((f for f in driver._fruits if f.get("kind") == "apple"), driver._fruits[0])
    metrics: dict = {}
    renders: dict = {}

    # ── Shot 1: s6_forage_eat_closeup.png ────────────────────────────────────
    _park_others(driver, {"momo"})
    mx, my = 1.15, -1.35  # open sunlit clearing, zero ferns blocking silhouette
    mz = driver._ground_z(mx, my)
    momo = driver.agents["momo"]
    _set_agent_root(driver, "momo", mx, my, mz, math.radians(-115.0))
    momo.eating_timer = 2.0
    momo_ctrl = driver._anim_ctrls["momo"]
    pose_eat = _pose_agent_exact(driver, "momo", "forage_eat", 15.0, vergence_rad=0.14)
    driver._attach_held_food(momo, apple_item, is_treat=False)
    driver._update_held_food_transform(momo)

    # Measure palm-to-apple-center distance (mm) via FK
    wp_m, _ = compute_skeleton_fk(momo_ctrl.parent_indices, pose_eat.translations, pose_eat.rotations, momo_ctrl.rest_s)
    hl_w = _local_to_world(momo, wp_m[momo_ctrl.joint_index["hand_L"]])
    hr_w = _local_to_world(momo, wp_m[momo_ctrl.joint_index["hand_R"]])
    fl_w = _local_to_world(momo, wp_m[momo_ctrl.joint_index["fingers_L"]])
    fr_w = _local_to_world(momo, wp_m[momo_ctrl.joint_index["fingers_R"]])
    apple_w = _local_to_world(momo, momo.fk_grip_local)
    jaw_w = _local_to_world(momo, pose_eat.jaw_pos)
    metrics["forage_eat"] = {
        "frame": 15.0,
        "palm_L_to_apple_mm": round(float(np.linalg.norm(hl_w - apple_w) * 1000.0), 2),
        "palm_R_to_apple_mm": round(float(np.linalg.norm(hr_w - apple_w) * 1000.0), 2),
        "fingers_L_to_apple_mm": round(float(np.linalg.norm(fl_w - apple_w) * 1000.0), 2),
        "fingers_R_to_apple_mm": round(float(np.linalg.norm(fr_w - apple_w) * 1000.0), 2),
        "jaw_to_apple_mm": round(float(np.linalg.norm(jaw_w - apple_w) * 1000.0), 2),
        "held_scale": [round(float(x), 4) for x in apple_item["s_op"].Get()],
        "base_scale": [round(float(x), 4) for x in apple_item["base_scale"]],
    }
    print(f"[verify-s6] metrics forage_eat: {metrics['forage_eat']}", flush=True)
    # Sunlit 3/4 front close-up showing full body, grounded feet, both hands, centered apple & eyes
    mfx, mfy = -math.sin(momo.yaw_rad), math.cos(momo.yaw_rad)
    mrx, mry = math.cos(momo.yaw_rad), math.sin(momo.yaw_rad)
    _aim_cam(
        (mx + 0.56 * mfx + 0.42 * mrx, my + 0.56 * mfy + 0.42 * mry, mz + 0.28),
        (mx + 0.05 * mfx, my + 0.05 * mfy, mz + 0.16),
        focal_mm=34.0,
    )
    renders[f"{px}_forage_eat_closeup.png"] = _settle_and_save(f"{px}_forage_eat_closeup.png")
    driver._release_held_food(momo)
    momo.eating_timer = 0.0

    # ── Shot 2: s6_groom_pair_closeup.png ────────────────────────────────────
    _park_others(driver, {"momo", "pip"})
    gx, gy = 1.15, -1.35
    gz = driver._ground_z(gx, gy)
    a_yaw = math.radians(-115.0)
    avg_sc = 0.5 * (driver._anim_ctrls["momo"].target_scale + driver._anim_ctrls["pip"].target_scale)
    pair_d = 0.24 * avg_sc
    fx_a, fy_a = -math.sin(a_yaw), math.cos(a_yaw)
    rx_a, ry_a = math.cos(a_yaw), math.sin(a_yaw)
    px_g = gx + pair_d * fx_a
    py_g = gy + pair_d * fy_a
    pz_g = driver._ground_z(px_g, py_g)
    _set_agent_root(driver, "momo", gx, gy, gz, a_yaw)
    _set_agent_root(driver, "pip", px_g, py_g, pz_g, a_yaw + 1.15)
    pose_give = _pose_agent_exact(driver, "momo", "groom_give", 18.0, vergence_rad=0.10)
    pose_recv = _pose_agent_exact(driver, "pip", "groom_receive", 18.0, vergence_rad=0.04)

    pip_ctrl = driver._anim_ctrls["pip"]
    pip = driver.agents["pip"]
    wp_give, _ = compute_skeleton_fk(momo_ctrl.parent_indices, pose_give.translations, pose_give.rotations, momo_ctrl.rest_s)
    wp_recv, _ = compute_skeleton_fk(pip_ctrl.parent_indices, pose_recv.translations, pose_recv.rotations, pip_ctrl.rest_s)
    give_hand_l = _local_to_world(momo, wp_give[momo_ctrl.joint_index["hand_L"]])
    give_hand_r = _local_to_world(momo, wp_give[momo_ctrl.joint_index["hand_R"]])
    recv_torso_pts = [
        _local_to_world(pip, wp_recv[pip_ctrl.joint_index[bn]])
        for bn in ("spine_01", "spine_02", "chest", "neck", "head")
    ]
    hand_l_min = min(float(np.linalg.norm(give_hand_l - pt) * 1000.0) for pt in recv_torso_pts)
    hand_r_min = min(float(np.linalg.norm(give_hand_r - pt) * 1000.0) for pt in recv_torso_pts)
    metrics["groom_pair"] = {
        "pair_d_m": round(float(pair_d), 4),
        "b_yaw_offset_rad": 1.15,
        "groom_hand_L_to_flank_mm": round(hand_l_min, 2),
        "groom_hand_R_to_flank_mm": round(hand_r_min, 2),
    }
    print(f"[verify-s6] metrics groom_pair: {metrics['groom_pair']}", flush=True)
    mid_x, mid_y, mid_z = 0.5 * (gx + px_g), 0.5 * (gy + py_g), 0.5 * (gz + pz_g)
    _aim_cam(
        (mid_x + 0.78 * rx_a + 0.25 * fx_a, mid_y + 0.78 * ry_a + 0.25 * fy_a, mid_z + 0.34),
        (mid_x, mid_y, mid_z + 0.16),
        focal_mm=30.0,
    )
    renders[f"{px}_groom_pair_closeup.png"] = _settle_and_save(f"{px}_groom_pair_closeup.png")

    # ── Shot 3: s6_call_phee_closeup.png ─────────────────────────────────────
    _park_others(driver, {"momo"})
    mx3, my3 = 0.35, -0.45
    mz3 = driver._ground_z(mx3, my3)
    _set_agent_root(driver, "momo", mx3, my3, mz3, 0.0)
    pose_phee = _pose_agent_exact(driver, "momo", "call_phee", 16.0, vergence_rad=0.03)
    head_w = _local_to_world(momo, 0.5 * (pose_phee.eye_L_pos + pose_phee.eye_R_pos))
    jaw_p_w = _local_to_world(momo, pose_phee.jaw_pos)
    eye_tgt = 0.65 * head_w + 0.35 * jaw_p_w
    metrics["call_phee"] = {
        "frame": 16.0,
        "eye_world_z": round(float(head_w[2]), 4),
        "jaw_world_z": round(float(jaw_p_w[2]), 4),
        "eye_to_jaw_mm": round(float(np.linalg.norm(head_w - jaw_p_w) * 1000.0), 2),
    }
    print(f"[verify-s6] metrics call_phee: {metrics['call_phee']}", flush=True)
    # Tight portrait (~0.38 m, 45 mm lens) slightly to the right-front to see open mouth, oral lining & flared tufts
    _aim_cam((float(eye_tgt[0]) + 0.17, float(eye_tgt[1]) + 0.34, float(eye_tgt[2]) + 0.02), tuple(float(c) for c in eye_tgt), focal_mm=45.0)
    renders[f"{px}_call_phee_closeup.png"] = _settle_and_save(f"{px}_call_phee_closeup.png")

    # ── Shot 4: s6_caregiver_kneel_wave.png ──────────────────────────────────
    _park_others(driver, {"momo", "caregiver"})
    cg_x, cg_y = 0.35, -0.55
    cg_z = driver._ground_z(cg_x, cg_y)
    _set_caregiver_root(driver, cg_x, cg_y, cg_z, 0.0)
    cg_pose = _pose_caregiver_exact(driver, "cg_kneel_idle", 12.0, overlay_clip="cg_wave_call", overlay_frame=20.0)
    # Momo sitting alert ~0.85 m in front of Caregiver facing them
    mm_x, mm_y = cg_x - 0.18, cg_y + 0.88
    mm_z = driver._ground_z(mm_x, mm_y)
    _set_agent_root(driver, "momo", mm_x, mm_y, mm_z, math.radians(170.0))
    _pose_agent_exact(driver, "momo", "idle_quad_alert", 6.0, vergence_rad=0.04)

    cg_ctrl = driver._cg_anim_ctrl
    wp_cg, _ = compute_skeleton_fk(cg_ctrl.parent_indices, cg_pose.translations, cg_pose.rotations, cg_ctrl.rest_s)
    metrics["caregiver_kneel_wave"] = {
        "knee_L_z": round(float(cg_z + wp_cg[cg_ctrl.joint_index["shin_L"]][2]), 4),
        "knee_R_z": round(float(cg_z + wp_cg[cg_ctrl.joint_index["shin_R"]][2]), 4),
        "hand_R_z": round(float(cg_z + wp_cg[cg_ctrl.joint_index["hand_R"]][2]), 4),
        "head_z": round(float(cg_z + wp_cg[cg_ctrl.joint_index["head"]][2]), 4),
    }
    print(f"[verify-s6] metrics caregiver_kneel_wave: {metrics['caregiver_kneel_wave']}", flush=True)
    # Wide 3/4 framing showing full kneeling Caregiver (boots, knees, head, waving hand) AND Momo
    _aim_cam((cg_x + 2.15, cg_y + 2.20, cg_z + 1.05), (cg_x - 0.05, cg_y + 0.25, cg_z + 0.68), focal_mm=24.0)
    renders[f"{px}_caregiver_kneel_wave.png"] = _settle_and_save(f"{px}_caregiver_kneel_wave.png")

    # ── Shot 5: s6_perched_forage_eat.png ────────────────────────────────────
    _park_others(driver, {"luna"})
    lx, ly, lz = 0.55, 2.05, 0.34  # top of Stump_0
    luna = driver.agents["luna"]
    _set_agent_root(driver, "luna", lx, ly, lz, math.radians(-135.0))
    luna.eating_timer = 2.0
    luna_ctrl = driver._anim_ctrls["luna"]
    pose_perch = _pose_agent_exact(
        driver, "luna", "idle_perch_sit", 12.0,
        overlay_clip="forage_eat", overlay_frame=15.0, vergence_rad=0.14,
    )
    driver._attach_held_food(luna, apple_item, is_treat=False)
    driver._update_held_food_transform(luna)

    wp_l, _ = compute_skeleton_fk(luna_ctrl.parent_indices, pose_perch.translations, pose_perch.rotations, luna_ctrl.rest_s)
    l_apple_w = _local_to_world(luna, luna.fk_grip_local)
    metrics["perched_forage_eat"] = {
        "foot_L_z": round(float(lz + wp_l[luna_ctrl.joint_index["foot_L"]][2]), 4),
        "foot_R_z": round(float(lz + wp_l[luna_ctrl.joint_index["foot_R"]][2]), 4),
        "stump_top_z": lz,
        "palm_L_to_apple_mm": round(float(np.linalg.norm(_local_to_world(luna, wp_l[luna_ctrl.joint_index["hand_L"]]) - l_apple_w) * 1000.0), 2),
        "palm_R_to_apple_mm": round(float(np.linalg.norm(_local_to_world(luna, wp_l[luna_ctrl.joint_index["hand_R"]]) - l_apple_w) * 1000.0), 2),
    }
    print(f"[verify-s6] metrics perched_forage_eat: {metrics['perched_forage_eat']}", flush=True)
    # Pull back slightly so stump top, planted hind feet, torso & centered apple are all clearly visible
    lfx, lfy = -math.sin(luna.yaw_rad), math.cos(luna.yaw_rad)
    lrx, lry = math.cos(luna.yaw_rad), math.sin(luna.yaw_rad)
    _aim_cam(
        (lx + 0.62 * lfx + 0.48 * lrx, ly + 0.62 * lfy + 0.48 * lry, lz + 0.28),
        (lx + 0.04 * lfx, ly + 0.04 * lfy, lz + 0.14),
        focal_mm=32.0,
    )
    renders[f"{px}_perched_forage_eat.png"] = _settle_and_save(f"{px}_perched_forage_eat.png")
    driver._release_held_food(luna)
    luna.eating_timer = 0.0

    # ── Shot 6: Caregiver eyebrows & ponytail close-up ───────────────────────
    _park_others(driver, {"caregiver"})
    chx, chy = 1.35, -1.25
    ch_yaw = math.radians(-125.0)
    _set_caregiver_root(driver, chx, chy, driver._ground_z(chx, chy), ch_yaw)
    _pose_caregiver_exact(driver, "cg_idle", 0.0)
    chz = driver.caregiver.z
    cfx, cfy = -math.sin(ch_yaw), math.cos(ch_yaw)
    crx, cry = math.cos(ch_yaw), math.sin(ch_yaw)
    _aim_cam(
        (chx + 0.34 * cfx + 0.56 * crx, chy + 0.34 * cfy + 0.56 * cry, chz + 1.66),
        (chx + 0.02 * cfx, chy + 0.02 * cfy, chz + 1.62),
        focal_mm=45.0,
    )
    renders[f"{px}_caregiver_hair_closeup.png"] = _settle_and_save(f"{px}_caregiver_hair_closeup.png")

    # ── Shot 7: Actual 64x64 stereo eye camera pair (Pip looking at Momo call_phee) ──
    _park_others(driver, {"momo", "pip"})
    _set_agent_root(driver, "momo", mx3, my3, mz3, 0.0)
    _pose_agent_exact(driver, "momo", "call_phee", 16.0, vergence_rad=0.03)
    # Place Pip ~0.34 m in front of Momo facing directly at Momo's face
    _set_agent_root(driver, "pip", mx3 + 0.06, my3 + 0.42, driver._ground_z(mx3 + 0.06, my3 + 0.42), math.radians(172.0))
    _pose_agent_exact(driver, "pip", "idle_quad_alert", 4.0, vergence_rad=0.08)

    stereo_rp = rep.create.render_product_tiled(
        cameras=["/World/Troop/pip/eye_L_cam", "/World/Troop/pip/eye_R_cam"],
        tile_resolution=(EYE_RES, EYE_RES),
    )
    stereo_annot = rep.AnnotatorRegistry.get_annotator("rgb")
    stereo_annot.attach([stereo_rp])
    for k in range(args.settle_frames):
        env_rig.apply(weather, 0.0, tick=20 + k, step_precip=False)
        app.update()
    st_arr = np.asarray(stereo_annot.get_data(), dtype=np.uint8)[:, :, :3].copy()
    # Normalize tile layout to side-by-side 128x64 (L | R)
    if st_arr.shape[0] >= EYE_RES * 2 and st_arr.shape[1] < EYE_RES * 2:
        pair_lr = np.concatenate([st_arr[:EYE_RES, :EYE_RES], st_arr[EYE_RES : EYE_RES * 2, :EYE_RES]], axis=1)
    else:
        pair_lr = st_arr[:EYE_RES, : EYE_RES * 2]
    renders[f"{px}_stereo_64x64.png"] = _save_img(f"{px}_stereo_64x64.png", pair_lr)
    upscaled = np.asarray(Image.fromarray(pair_lr).resize((pair_lr.shape[1] * 6, pair_lr.shape[0] * 6), Image.Resampling.NEAREST))
    renders[f"{px}_stereo_64x64_upscaled.png"] = _save_img(f"{px}_stereo_64x64_upscaled.png", upscaled)

    avg_ms = round(float(np.mean([v["avg_frame_ms"] for v in renders.values() if "avg_frame_ms" in v])), 2)
    report = {
        "fur_mode": args.fur_mode,
        "fur_overridden_count": int(fur_rec.get("count", 0)),
        "avg_frame_ms": avg_ms,
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "renders": renders,
        "metrics": metrics,
    }
    (args.out_dir / f"{px}_verify_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[verify-s6] DONE ({args.fur_mode}) avg_frame_ms={avg_ms} elapsed={report['elapsed_s']}s", flush=True)

    app.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
