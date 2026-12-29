"""Stage S5.5 verification gates: OmniGlass water, unburied bed, quadruped FK, FAPs & collisions."""
from __future__ import annotations

import math
import shutil
import time
from pathlib import Path

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdShade, UsdSkel

from sanctuary.primate_motor import BehaviorState, PrimateMotorController, quat_mul
from sanctuary.scene_builder import _stream_x, _terrain_height
from sanctuary.usd_skel_driver import UsdSkelTroopDriver

REPO_ROOT = Path(__file__).resolve().parent.parent
GEN_DIR = REPO_ROOT / "assets" / "generated"
TEX_DIR = GEN_DIR / "textures"
USDC_PATH = GEN_DIR / "sanctuary_world.usdc"


def test_s5_5_01_water_mdl_and_unburied_pebble_bed() -> None:
    foam_tex = TEX_DIR / "water_foam_rgba.png"
    assert foam_tex.exists() and foam_tex.stat().st_size > 1_500

    stage = Usd.Stage.Open(str(USDC_PATH))
    assert stage is not None

    # OmniGlass.mdl shader bound to StreamWater
    sh_prim = stage.GetPrimAtPath("/World/Looks/StreamWater/Shader")
    assert sh_prim.IsValid()
    sh = UsdShade.Shader(sh_prim)
    assert sh.GetSourceAsset("mdl").path.endswith("OmniGlass.mdl")
    assert sh.GetSourceAssetSubIdentifier("mdl") == "OmniGlass"

    # WaterSurface: tessellated 97x11 = 1,067 verts & doNotCastShadows=True
    water_prim = stage.GetPrimAtPath("/World/Environment/Stream/WaterSurface")
    water = UsdGeom.Mesh(water_prim)
    assert len(water.GetPointsAttr().Get()) == 97 * 11
    assert water_prim.GetAttribute("primvars:doNotCastShadows").Get() is True

    # StreamBed strictly ABOVE Terrain at stream center (unburied pebbles!)
    bed = UsdGeom.Mesh(stage.GetPrimAtPath("/World/Environment/Stream/StreamBed"))
    bed_pts = list(bed.GetPointsAttr().Get())
    # Middle ring i=28, inner vertices j=2 (dx=-0.44) and j=3 (dx=+0.44)
    p_inner = bed_pts[28 * 6 + 2]
    z_ter = _terrain_height(float(p_inner[0]), float(p_inner[1]))
    assert float(p_inner[2]) > z_ter + 0.025, f"StreamBed buried under Terrain: bed={p_inner[2]:.3f} vs ter={z_ter:.3f}"

    # Faceted river cobble stepping stones (zero non-uniformly scaled spheres!)
    for idx in range(4):
        st = stage.GetPrimAtPath(f"/World/Environment/Stream/SteppingStone_{idx}")
        assert st.IsValid() and st.IsA(UsdGeom.Mesh), f"SteppingStone_{idx} must be Mesh"


def test_s5_5_02_quadrupedal_fk_and_tail04_fix() -> None:
    momo_usdc = GEN_DIR / "marmoset_momo.usdc"
    assert momo_usdc.exists()
    stage = Usd.Stage.Open(str(momo_usdc))
    skel_prim = next(p for p in stage.Traverse() if p.IsA(UsdSkel.Skeleton))
    skel = UsdSkel.Skeleton(skel_prim)
    topo = UsdSkel.Topology(skel.GetJointsAttr().Get())
    joints = [j.split("/")[-1] for j in skel.GetJointsAttr().Get()]
    rest_xforms = list(skel.GetRestTransformsAttr().Get())

    def _fk_positions(deltas: dict[str, np.ndarray], pelvis_dz: float) -> dict[str, np.ndarray]:
        world_m: list[Gf.Matrix4d] = []
        for idx, bname in enumerate(joints):
            tr, qt, sc = UsdSkel.DecomposeTransform(rest_xforms[idx])
            if idx == 0:
                tr = Gf.Vec3f(float(tr[0]), float(tr[1]), float(tr[2]) + float(pelvis_dz))
            dq = deltas.get(bname)
            if dq is not None:
                r1 = np.array([qt.GetReal(), *qt.GetImaginary()], dtype=np.float32)
                out = quat_mul(r1, dq)
                qt = Gf.Quatf(float(out[0]), float(out[1]), float(out[2]), float(out[3]))
            lm = UsdSkel.MakeTransform(tr, qt, sc)
            parent_idx = topo.GetParent(idx)
            wm = lm if parent_idx < 0 else (lm * world_m[parent_idx])
            world_m.append(wm)
        return {bname: np.array(world_m[i].ExtractTranslation(), dtype=np.float64) for i, bname in enumerate(joints)}

    ctrl = PrimateMotorController()
    for _ in range(25):
        d = ctrl.step(fwd_speed=0.25, dt=0.06)
    pos = _fk_positions(d, ctrl.state.pelvis_dz)
    chest_dir = pos["chest"] - pos["pelvis"]
    chest_dir /= max(1e-6, float(np.linalg.norm(chest_dir)))
    assert abs(float(chest_dir[2])) < 0.35, f"Spine too upright in quadruped walk: chest_dir={chest_dir}"
    assert -0.04 <= pos["toes_L"][2] <= 0.08, f"toes_L Z out of ground range: {pos['toes_L'][2]:.4f}"
    assert -0.04 <= pos["fingers_L"][2] <= 0.09, f"fingers_L Z out of ground range: {pos['fingers_L'][2]:.4f}"

    # Verify jaw opens DOWNWARD (-rx lowers jaw tip vs neutral)
    d_closed = ctrl.step(fwd_speed=0.0, eating=False, dt=0.06)
    p_closed = _fk_positions(d_closed, ctrl.state.pelvis_dz)
    d_open = dict(d_closed)
    d_open["jaw"] = np.array([math.cos(-0.2), math.sin(-0.2), 0.0, 0.0], dtype=np.float32)
    p_open = _fk_positions(d_open, ctrl.state.pelvis_dz)
    assert p_open["jaw"][2] <= p_closed["jaw"][2] + 1e-4

    # Verify tail_01..07 smooth non-kinked curve & all segments < 65 deg
    ctrl2 = PrimateMotorController()
    for _ in range(30):
        dt_q = ctrl2.step(fwd_speed=0.30, dt=0.06)
    for seg in range(1, 8):
        w = max(-1.0, min(1.0, abs(float(dt_q[f"tail_0{seg}"][0]))))
        assert math.degrees(2.0 * math.acos(w)) < 65.0

    # Verify crisp, unmistakable limb swing across a full walk cycle (>= 25 deg!)
    ctrl3 = PrimateMotorController()
    thigh_rx: list[float] = []
    uarm_rx: list[float] = []
    for _ in range(30):
        dw = ctrl3.step(fwd_speed=0.25, dt=0.05)
        for store, bone in ((thigh_rx, "thigh_L"), (uarm_rx, "upperarm_L")):
            qw, qx, qy, qz = [float(c) for c in dw[bone]]
            pitch = math.atan2(2.0 * (qw * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy))
            store.append(math.degrees(pitch))
    thigh_sweep = max(thigh_rx) - min(thigh_rx)
    uarm_sweep = max(uarm_rx) - min(uarm_rx)
    assert thigh_sweep >= 25.0, f"thigh_L walk sweep too small: {thigh_sweep:.1f} deg"
    assert uarm_sweep >= 25.0, f"upperarm_L walk sweep too small: {uarm_sweep:.1f} deg"


def test_s5_5_03_all_innate_faps_and_behaviors() -> None:
    ctrl = PrimateMotorController()
    cases = [
        (BehaviorState.QUADRUPED_WALK, dict(fwd_speed=0.25)),
        (BehaviorState.BOUND_GALLOP, dict(fwd_speed=0.52)),
        (BehaviorState.LOW_CRAWL_PETDOOR, dict(fwd_speed=0.22, at_pet_door=True)),
        (BehaviorState.VERTICAL_CLIMB, dict(fwd_speed=0.20, climbing=True, climb_pitch_rad=0.16)),
        (BehaviorState.LEAP_HOP, dict(fwd_speed=0.35, leaping=True, leap_phase=0.5)),
        (BehaviorState.FORAGE_EAT, dict(eating=True)),
        (BehaviorState.DRINK_LAP, dict(drinking=True)),
        (BehaviorState.SOCIAL_GROOM, dict(grooming_role="groomer")),
        (BehaviorState.VOCAL_CONTACT_CALL, dict(calling_kind="phee")),
        (BehaviorState.ALERT_PERCH, dict(fwd_speed=0.0, perched=True)),
        (BehaviorState.CURLED_SLEEP, dict(sleeping=True)),
    ]
    t0 = time.perf_counter()
    for expected, kwargs in cases:
        for _ in range(4):
            d = ctrl.step(dt=0.06, **kwargs)
        assert ctrl.state.behavior == expected
        assert len(d) == 40
        for q in d.values():
            assert np.all(np.isfinite(q))
            assert abs(float(np.linalg.norm(q)) - 1.0) < 1e-4
    ms = (time.perf_counter() - t0) * 1000.0 / (len(cases) * 4)
    assert ms < 0.5, f"State-machine step too slow: {ms:.3f} ms"


def test_s5_5_04_complete_obstacle_avoidance(tmp_path: Path) -> None:
    stage_copy = tmp_path / "world_obs.usdc"
    shutil.copy2(USDC_PATH, stage_copy)
    stage = Usd.Stage.Open(str(stage_copy))
    driver = UsdSkelTroopDriver(stage)

    # 1) Indoor North/South cabin wall escape bug FIXED
    x, y, bumped, _, _ = driver._resolve_collisions("luna", -3.5, 2.25, -3.5, 3.10)
    assert bumped and y <= 2.32 + 1e-5, f"Escaped North wall: y={y}"
    x, y, bumped, _, _ = driver._resolve_collisions("luna", -3.5, -2.25, -3.5, -3.10)
    assert bumped and y >= -2.32 - 1e-5, f"Escaped South wall: y={y}"

    # 2) Hearth firebox solid AABB blocks entry
    x, y, bumped, _, _ = driver._resolve_collisions("luna", -3.9, 0.0, -4.6, 0.0)
    assert bumped and x >= -4.18 + 0.15, f"Entered hearth firebox: x={x}"

    # 3) Solid props: Bucket_0, PorchPost_0, Caregiver (approach Caregiver from clear West side)
    for ox, oy, sx_off, r_min in (
        (-0.85, -1.88, 0.8, 0.36),
        (-0.45, -2.02, 0.8, 0.22),
        (2.35, -1.95, -0.8, 0.48),
    ):
        dir_s = 1.0 if sx_off > 0 else -1.0
        x, y, bumped, _, _ = driver._resolve_collisions("pip", ox + sx_off, oy, ox + dir_s * 0.05, oy)
        assert bumped and math.hypot(x - ox, y - oy) >= r_min - 1e-3, f"Clipped prop at ({ox},{oy}): d={math.hypot(x-ox, y-oy):.3f}"

    # 4) Deep stream center (away from stepping stones) blocks walking, while SteppingStone_0 allows dry crossing!
    sx0 = _stream_x(-2.5)
    x, y, bumped, _, _ = driver._resolve_collisions("pip", sx0 - 0.9, -2.5, sx0, -2.5)
    assert bumped and abs(x - sx0) >= 0.59, f"Walked into deep stream: dx={x-sx0:.3f}"
    st_x = _stream_x(-0.25) - 0.18
    assert driver._ground_z(st_x, -0.25) == 0.015

    # 5) Pet-door flap triggers open & LOW_CRAWL_PETDOOR
    _, _, _, _, at_door = driver._resolve_collisions("momo", -1.25, 0.0, -1.48, 0.0)
    assert at_door is True


def test_s5_5_05_caregiver_avatar_control_and_api(tmp_path: Path) -> None:
    from sanctuary.portal_server import PortalBridge

    stage_copy = tmp_path / "world_cg.usdc"
    shutil.copy2(USDC_PATH, stage_copy)
    stage = Usd.Stage.Open(str(stage_copy))
    driver = UsdSkelTroopDriver(stage)

    x0, y0 = driver.caregiver.x, driver.caregiver.y
    # Walk forward & turn
    driver.step_caregiver(fwd_delta=0.6, dyaw=0.15, dpitch=-0.1, dt=0.06)
    assert math.hypot(driver.caregiver.x - x0, driver.caregiver.y - y0) > 0.3

    # Dynamic Caregiver obstacle follows avatar position
    cg_obs = [o for o in driver._obstacles if o.name == "Caregiver"]
    assert len(cg_obs) == 1
    assert math.hypot(cg_obs[0].x - driver.caregiver.x, cg_obs[0].y - driver.caregiver.y) < 1e-4

    # Kneeling drops eye height smoothly toward marmoset eye level
    for _ in range(25):
        driver.step_caregiver(crouch=True, dt=0.06)
    assert driver.caregiver.eye_height < 0.90

    # Eye camera stays 0.20 m ahead of Caregiver head (zero head clipping)
    cpos, ctgt = driver.caregiver_eye_pose()
    assert abs(math.hypot(cpos[0] - driver.caregiver.x, cpos[1] - driver.caregiver.y) - 0.20) < 1e-4
    assert math.hypot(ctgt[0] - cpos[0], ctgt[1] - cpos[1]) > 0.1

    # Marmoset 1st-person eye pose returns finite (pos, tgt) looking ~2.0 m forward
    mpos, mtgt = driver.marmoset_eye_pose("momo")
    assert all(math.isfinite(c) for c in mpos + mtgt)
    assert abs(math.dist(mpos, mtgt) - 2.0) < 1e-4

    # Approaching Human Door auto-opens it
    driver.caregiver.x, driver.caregiver.y = -0.95, -1.27
    driver.step_caregiver(dt=0.06)
    assert driver.caregiver_near_human_door is True

    # Wave triggers friendly trill calls from nearby marmosets
    calls_before = sum(a.social_calls for a in driver.agents.values())
    driver.step_caregiver(trigger_wave=True, dt=0.06)
    calls_after = sum(a.social_calls for a in driver.agents.values())
    assert calls_after > calls_before

    # PortalBridge routes drag/WASD/kneel/wave directly to avatar when camera_mode="avatar"
    bridge = PortalBridge()
    bridge.apply_control({"camera_mode": "avatar"})
    bridge.apply_control({"orbit_dyaw": 0.2, "orbit_dpitch": 0.1, "move": [0.1, 0.3, 0.0], "avatar_crouch": True, "avatar_wave": True})
    av = bridge.consume_avatar_input()
    assert abs(av["dyaw"] - 0.2) < 1e-6
    assert abs(av["dpitch"] - (-0.1)) < 1e-6
    assert abs(av["strafe"] - 0.1) < 1e-6 and abs(av["fwd"] - 0.3) < 1e-6
    assert av["crouch"] is True and av["wave"] is True


def test_s5_5_06_pet_and_human_doors_swing_and_pass_through(tmp_path: Path) -> None:
    from sanctuary.portal_server import _INDEX_HTML

    stage_copy = tmp_path / "world_doors.usdc"
    shutil.copy2(USDC_PATH, stage_copy)
    stage = Usd.Stage.Open(str(stage_copy))
    driver = UsdSkelTroopDriver(stage)

    # 1) Momo walks straight from porch (-1.10, 0.0) through PetDoorFlap (-1.50) into cabin (-2.10)
    driver.agents["momo"].x, driver.agents["momo"].y = -1.10, 0.0
    for step in range(20):
        nx = -1.10 - (step + 1) * 0.05
        rx, ry, bumped, _, _ = driver._resolve_collisions("momo", driver.agents["momo"].x, 0.0, nx, 0.0)
        assert not bumped, f"Bounced in pet-doorway dead zone at x={nx:.2f} -> {rx:.2f}"
        driver.agents["momo"].x, driver.agents["momo"].y = rx, ry
        driver.step_world_props(dt=0.06)
    assert driver.agents["momo"].x < -1.95, f"Momo failed to enter cabin: x={driver.agents['momo'].x:.2f}"

    # Verify PetDoorFlap swings visibly (> 50 deg) when Momo stands at doorway
    driver.agents["momo"].x, driver.agents["momo"].y = -1.35, 0.0
    for _ in range(12):
        driver.step_world_props(dt=0.06)
    assert driver._pet_door_rot_op is not None
    assert abs(float(driver._pet_door_rot_op.Get())) > 50.0, f"Pet door did not swing: {driver._pet_door_rot_op.Get()}"

    # 2) Caregiver walks straight from porch (-1.00, -1.27) through auto-opened Human Door into cabin (-2.10)
    driver.caregiver.x, driver.caregiver.y = -1.00, -1.27
    driver.caregiver.yaw_rad = math.pi * 0.5  # facing -X (west into cabin)
    for _ in range(12):
        driver.step_caregiver(fwd_delta=0.10, dt=0.06)
    assert driver.caregiver.x < -1.95, f"Caregiver stuck at Human Door: x={driver.caregiver.x:.2f}"

    # 3) Portal UI exposes interactive fullscreen mode & floating HUD
    assert "requestFullscreen" in _INDEX_HTML
    assert "btn-fs" in _INDEX_HTML
    assert "fs-hud" in _INDEX_HTML

    # 4) Soft foliage does NOT set bumped=True (prevents circular bush-orbit loops!)
    bx0, by0 = 1.75, 1.65  # Bush_0 center
    _, _, bush_bumped, in_bush, _ = driver._resolve_collisions("pip", bx0 - 0.50, by0, bx0 - 0.20, by0)
    assert in_bush is True and bush_bumped is False, f"Bush triggered hard bump: in_bush={in_bush}, bumped={bush_bumped}"

    # 5) Daytime foraging exit instinct guides an indoor marmoset cleanly out through the pet door!
    driver.agents["momo"].x, driver.agents["momo"].y = 2.0, 2.0  # clear doorway from step 1
    luna = driver.agents["luna"]
    luna.x, luna.y, luna.yaw_rad = -2.65, -0.25, math.pi  # facing away (-Y) inside cabin
    luna.indoor_dwell_s = 20.0
    for _ in range(80):
        driver.step_agent(
            "luna",
            fwd=0.0,
            strafe=0.0,
            body_dyaw=0.0,
            head_yaw=0.0,
            head_pitch=0.0,
            vergence_rad=0.03,
            outdoor_temp_c=21.0,
            coat_wet=0.0,
            sun_elev=0.8,
            dt=0.06,
        )
        driver.step_world_props(dt=0.06)
    assert luna.x > -1.35, f"Luna failed to exit cabin onto porch during warm daytime: x={luna.x:.2f}, y={luna.y:.2f}"

    # 6) Sleeping marmosets stay completely planted (zero sleep-sliding or spinning!)
    luna.x, luna.y, luna.yaw_rad, luna.sleeping = -3.5, 0.0, 0.75, True
    yaw0 = luna.yaw_rad
    for _ in range(10):
        driver.step_agent(
            "luna",
            fwd=0.45,
            strafe=0.55,
            body_dyaw=0.35,
            head_yaw=0.0,
            head_pitch=0.0,
            vergence_rad=0.03,
            outdoor_temp_c=4.0,
            coat_wet=0.0,
            sun_elev=-0.5,
            dt=0.06,
        )
    assert math.hypot(luna.x - (-3.5), luna.y - 0.0) < 1e-4, f"Luna slid while sleeping: ({luna.x:.3f}, {luna.y:.3f})"
    assert abs(luna.yaw_rad - yaw0) < 1e-4, f"Luna rotated while sleeping: yaw={luna.yaw_rad:.3f} vs {yaw0:.3f}"


def test_s5_5_07_arboreal_climbing_and_caregiver_treats(tmp_path: Path) -> None:
    from pxr import UsdGeom

    stage_copy = tmp_path / "world_arboreal.usdc"
    shutil.copy2(USDC_PATH, stage_copy)
    stage = Usd.Stage.Open(str(stage_copy))

    # 1) /World/Treats pool has 6 reusable pre-authored treats starting invisible
    treats_root = stage.GetPrimAtPath("/World/Treats")
    assert treats_root.IsValid()
    treat_prims = list(treats_root.GetChildren())
    assert len(treat_prims) == 6
    for tp in treat_prims:
        assert UsdGeom.Imageable(tp).ComputeVisibility() == UsdGeom.Tokens.invisible

    driver = UsdSkelTroopDriver(stage)

    # 2) Marmoset approaches Tree_0 (1.30, 3.30), latches onto trunk, climbs > 1.5 m,
    #    transitions onto a 3D branch, and climbs cleanly back down to the ground!
    momo = driver.agents["momo"]
    momo.x, momo.y, momo.z = 1.30, 2.75, 0.0
    momo.yaw_rad = 0.0  # facing +Y straight into Tree_0
    saw_trunk = False
    saw_branch = False
    max_z = 0.0
    for _ in range(520):
        driver.step_agent(
            "momo",
            fwd=0.40,
            strafe=0.0,
            body_dyaw=0.0,
            head_yaw=0.0,
            head_pitch=0.0,
            vergence_rad=0.03,
            outdoor_temp_c=21.0,
            coat_wet=0.0,
            sun_elev=0.8,
            dt=0.06,
        )
        if momo.arboreal_mode == "trunk":
            saw_trunk = True
        if momo.arboreal_mode == "branch":
            saw_branch = True
        max_z = max(max_z, momo.z)
        if saw_branch and momo.arboreal_mode == "":
            break
    assert saw_trunk, "Momo never latched onto Tree_0 trunk"
    assert saw_branch, f"Momo never transitioned onto a 3D branch (max_z={max_z:.2f})"
    assert max_z > 1.5, f"Momo didn't climb high enough: max_z={max_z:.2f}"
    assert momo.arboreal_mode == "", f"Momo never descended cleanly back to ground: mode={momo.arboreal_mode}, z={momo.z:.2f}"
    assert momo.z < 0.35, f"Momo ended elevated after descent: z={momo.z:.2f}"

    # 3) Caregiver tosses a fruit treat -> parabolic landing -> attracts & feeds Pip -> trill logged with seq
    driver.caregiver.x, driver.caregiver.y, driver.caregiver.yaw_rad = 1.0, -2.0, 0.0  # facing +Y
    tr = driver.drop_caregiver_treat()
    assert tr is not None and tr["active"] is True
    assert UsdGeom.Imageable(tr["prim"]).ComputeVisibility() != UsdGeom.Tokens.invisible
    for _ in range(30):
        driver.step_world_props(dt=0.05)
    assert tr["landed"] is True

    pip = driver.agents["pip"]
    pip.x, pip.y = tr["pos"][0] + 0.9, tr["pos"][1]
    pip.yaw_rad = math.pi * 0.5
    pip.arboreal_cooldown_s = 10.0
    fruits_before = pip.fruits_eaten
    for _ in range(90):
        driver.step_agent(
            "pip",
            fwd=0.0,
            strafe=0.0,
            body_dyaw=0.0,
            head_yaw=0.0,
            head_pitch=0.0,
            vergence_rad=0.03,
            outdoor_temp_c=21.0,
            coat_wet=0.0,
            sun_elev=0.8,
            dt=0.06,
        )
        driver.step_world_props(dt=0.06)
        if not tr["active"]:
            break
    assert pip.fruits_eaten > fruits_before, "Pip did not eat the Caregiver-tossed fruit treat"
    assert not tr["active"], "Tossed fruit treat should hide once eaten"
    assert any("seq" in ev and ev["kind"] == "trill" for ev in driver.recent_call_events), "Expected trill call with monotonic seq"


