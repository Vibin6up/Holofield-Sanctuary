"""Stage S6 regression gates: Astra 18-clip USD animation library & live brain integration."""
from __future__ import annotations

import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdSkel

from rigs.skeleton_schema import CAREGIVER_BONES, MARMOSET_BONES
from sanctuary.animation_library import (
    CAREGIVER_REF_PELVIS_Z,
    DEFAULT_ANIM_DIR,
    MARMOSET_REF_PELVIS_Z,
    CharacterAnimationController,
    SanctuaryAnimationLibrary,
    compute_skeleton_fk,
    select_caregiver_clip,
    select_marmoset_clip,
)
from sanctuary.primate_motor import BehaviorState, PrimateMotorController
from sanctuary.usd_skel_driver import UsdSkelTroopDriver

REPO_ROOT = Path(__file__).resolve().parent.parent
GEN_DIR = REPO_ROOT / "assets" / "generated"
USDC_PATH = GEN_DIR / "sanctuary_world.usdc"


def _load_stage_driver(tmp_path: Path, *, name: str = "world_s6.usdc", anim_dir: Path | None = None) -> tuple[Usd.Stage, UsdSkelTroopDriver]:
    dst = tmp_path / name
    shutil.copy2(USDC_PATH, dst)
    stage = Usd.Stage.Open(str(dst))
    assert stage is not None
    return stage, UsdSkelTroopDriver(stage, anim_dir=anim_dir)


def test_s6_01_load_all_18_clips_and_cache_once(tmp_path: Path) -> None:
    SanctuaryAnimationLibrary.clear_cache()
    loads_before = SanctuaryAnimationLibrary.load_count
    lib = SanctuaryAnimationLibrary.load(DEFAULT_ANIM_DIR)
    assert lib.available
    assert len(lib.clips) == 18
    assert len(lib.clip_names("marmoset")) == 14
    assert len(lib.clip_names("caregiver")) == 4
    assert SanctuaryAnimationLibrary.load_count == loads_before + 1

    # Repeated loads hit in-memory cache (zero repeated disk/USD stage opens!)
    lib2 = SanctuaryAnimationLibrary.load(DEFAULT_ANIM_DIR)
    assert lib2 is lib
    assert SanctuaryAnimationLibrary.load_count == loads_before + 1

    # Canonical bone names present in every clip
    m_set = {b.name for b in MARMOSET_BONES}
    c_set = {b.name for b in CAREGIVER_BONES}
    for cname, cdata in lib.clips.items():
        expected = m_set if cdata.species == "marmoset" else c_set
        assert expected.issubset(set(cdata.joint_names)), f"{cname} missing canonical bones"

    # Benchmark full 5-character tick well under 2.0 ms
    _, driver = _load_stage_driver(tmp_path)
    assert SanctuaryAnimationLibrary.load_count == loads_before + 1
    t0 = time.perf_counter()
    for _ in range(40):
        for n in ("momo", "pip", "kiki", "luna"):
            driver.step_agent_animation(n, behavior=BehaviorState.QUADRUPED_WALK, speed_3d=0.22, dt=1.0 / 30.0)
        driver.step_caregiver(fwd_delta=0.02, dt=1.0 / 30.0)
    ms_per_tick = (time.perf_counter() - t0) * 1000.0 / 40.0
    assert ms_per_tick < 2.0, f"5-character animation tick too slow: {ms_per_tick:.3f} ms"


def test_s6_02_quaternions_no_double_rest_and_normalization(tmp_path: Path) -> None:
    _, driver = _load_stage_driver(tmp_path)
    momo_ctrl = driver._anim_ctrls["momo"]
    lib = driver.anim_library

    # Verify raw sampled rotations from every clip remain finite & unit norm without double q_rest!
    for cname in lib.clip_names("marmoset"):
        pose = momo_ctrl.step(target_clip=cname, dt=0.0, vergence_rad=0.0)
        norms = np.linalg.norm(pose.rotations, axis=-1)
        assert np.all(np.isfinite(pose.rotations))
        assert np.allclose(norms, 1.0, atol=1e-4), f"Non-unit quaternion in {cname}"

    # Specifically verify pelvis rotation in walk_quad matches authored clip directly (NOT q_rest * q_clip!)
    ctrl_fresh = CharacterAnimationController(
        species="marmoset",
        name="momo_check",
        library=lib,
        target_joint_names=momo_ctrl.target_joint_names,
        rest_t=momo_ctrl.rest_t,
        rest_q=momo_ctrl.rest_q,
        rest_s=momo_ctrl.rest_s,
        parent_indices=momo_ctrl.parent_indices,
        seed=0,
        initial_clip="walk_quad",
    )
    ctrl_fresh.current_frame = 0.0
    pose = ctrl_fresh.step(target_clip="walk_quad", dt=0.0, vergence_rad=0.0)
    remap = ctrl_fresh._remaps["walk_quad"]
    _, q_raw = lib.clips["walk_quad"].sample(0.0, remap)
    # Check pelvis (index 0) and thigh_L match absolute authored quaternion directly
    for jname in ("pelvis", "thigh_L", "shin_L", "upperarm_L"):
        ji = ctrl_fresh.joint_index[jname]
        dot = abs(float(np.dot(pose.rotations[ji], q_raw[ji])))
        assert dot > 0.9999, f"{jname} rotation drifted (double q_rest?): dot={dot:.6f}"


def test_s6_03_loop_wrap_and_oneshot_completion(tmp_path: Path) -> None:
    _, driver = _load_stage_driver(tmp_path)
    lib = driver.anim_library
    ctrl = driver._anim_ctrls["momo"]

    # Looping clip wraps modulo (frame_count - 1) so frame 0 == frame (N-1) with zero hold!
    walk = lib.clips["walk_quad"]
    remap = ctrl._remaps["walk_quad"]
    _, q0 = walk.sample(0.0, remap)
    _, q_wrap = walk.sample(float(walk.frame_count - 1), remap)
    dots = np.abs(np.sum(q0 * q_wrap, axis=-1))
    assert float(dots.min()) > 0.999, f"Loop wrap seam mismatch: min dot={dots.min():.5f}"

    # All 4 manifest one-shots play through frame_count - 1 and mark oneshot_done=True
    for clip_name in ("leap_hop", "call_phee", "call_trill", "cg_wave_call"):
        cdata = lib.clips[clip_name]
        assert cdata.loop is False
        target_ctrl = driver._cg_anim_ctrl if cdata.species == "caregiver" else ctrl
        assert target_ctrl is not None
        target_ctrl.current_clip = clip_name
        target_ctrl.current_frame = 0.0
        target_ctrl.prev_clip = None
        target_ctrl.oneshot_done = False
        pose = None
        for _ in range(cdata.frame_count + 10):
            pose = target_ctrl.step(target_clip=clip_name, dt=1.0 / 30.0)
        assert pose is not None
        assert pose.oneshot_done is True
        assert abs(pose.frame - (cdata.frame_count - 1)) < 1e-4


def test_s6_04_crossfades_phase_sync_and_interruptions(tmp_path: Path) -> None:
    _, driver = _load_stage_driver(tmp_path)
    ctrl = driver._anim_ctrls["pip"]

    # Start mid-walk, then switch to run_bound -> normalized locomotion phase preserved!
    ctrl.current_clip = "walk_quad"
    ctrl.current_frame = 0.5 * (driver.anim_library.clips["walk_quad"].frame_count - 1)
    p_mid = ctrl.step(target_clip="run_bound", dt=0.0, speed_3d=0.40)
    run_max = driver.anim_library.clips["run_bound"].max_frame
    assert abs((p_mid.frame / run_max) - 0.5) < 0.08, f"Locomotion phase not preserved: u={p_mid.frame/run_max:.3f}"
    assert ctrl.prev_clip == "walk_quad"

    # Advance through crossfade smoothly
    for _ in range(10):
        p = ctrl.step(target_clip="run_bound", dt=0.03, speed_3d=0.40)
        assert np.all(np.isfinite(p.rotations))
        assert np.allclose(np.linalg.norm(p.rotations, axis=-1), 1.0, atol=1e-4)
    assert ctrl.prev_clip is None

    # Urgent interruption: run_bound -> leap_hop restarts at frame 0 cleanly
    p_leap = ctrl.step(target_clip="leap_hop", dt=0.0, speed_3d=0.35)
    assert p_leap.clip_name == "leap_hop" and p_leap.frame < 1.0


def test_s6_05_per_character_scaling_and_zero_root_xy(tmp_path: Path) -> None:
    _, driver = _load_stage_driver(tmp_path)
    expected_scales = {"momo": 1.00, "pip": 0.98, "kiki": 0.96, "luna": 0.92}

    for name, exp_sc in expected_scales.items():
        ctrl = driver._anim_ctrls[name]
        assert abs(ctrl.target_scale - exp_sc) < 1e-3, f"{name} scale={ctrl.target_scale} != {exp_sc}"
        ctrl.current_clip = "walk_quad"
        ctrl.prev_clip = None
        ctrl.current_frame = 4.0
        pose = ctrl.step(target_clip="walk_quad", dt=0.03, speed_3d=0.20)
        # Exact zero root XY drift
        assert abs(float(pose.translations[0, 0])) < 1e-6
        assert abs(float(pose.translations[0, 1])) < 1e-6
        # Non-root bone translations preserve exact individual character rest lengths!
        assert np.allclose(pose.translations[1:], ctrl.rest_t[1:], atol=1e-6)
        # Pelvis Z delta matches scaled Momo reference displacement
        raw_t, _ = driver.anim_library.clips["walk_quad"].sample(pose.frame, ctrl._remaps["walk_quad"])
        exp_pz = ctrl.rest_t[0, 2] + exp_sc * (float(raw_t[0, 2]) - MARMOSET_REF_PELVIS_Z)
        assert abs(float(pose.translations[0, 2]) - exp_pz) < 1e-3

    # Caregiver scale == 1.00 & zero root XY
    cg_ctrl = driver._cg_anim_ctrl
    assert cg_ctrl is not None and abs(cg_ctrl.target_scale - 1.00) < 1e-3
    cg_pose = cg_ctrl.step(target_clip="cg_walk", dt=0.03, speed_3d=0.8)
    assert abs(float(cg_pose.translations[0, 0])) < 1e-6
    assert abs(float(cg_pose.translations[0, 1])) < 1e-6
    assert abs(CAREGIVER_REF_PELVIS_Z - 0.94) < 1e-5


def test_s6_06_live_eyes_expressions_and_fk_stereo_cams(tmp_path: Path) -> None:
    stage, driver = _load_stage_driver(tmp_path)
    ctrl = driver._anim_ctrls["momo"]

    # Authored eye slots excluded from clip blending; live vergence drives eye_L / eye_R strictly!
    p_far = ctrl.step(target_clip="call_phee", dt=0.45, vergence_rad=0.01)
    p_near = ctrl.step(target_clip="call_phee", dt=0.0, vergence_rad=0.28)
    i_el = ctrl.joint_index["eye_L"]
    i_er = ctrl.joint_index["eye_R"]
    assert float(np.dot(p_far.rotations[i_el], p_near.rotations[i_el])) < 0.995
    assert float(np.dot(p_far.rotations[i_er], p_near.rotations[i_er])) < 0.995

    # Jaw remains visibly articulated during call_phee while facial expressions stay live-writable
    i_jaw = ctrl.joint_index["jaw"]
    assert abs(float(np.dot(p_near.rotations[i_jaw], ctrl.rest_q[i_jaw]))) < 0.999
    from sanctuary.isaac_runtime import apply_expression_weights
    apply_expression_weights(stage, "/World/Troop/momo", {"expr_happy": 0.7, "expr_loving": 0.3})
    anim_p = stage.GetPrimAtPath("/World/Troop/momo/MarmosetArmature/MarmosetArmature/Anim")
    assert anim_p.IsValid()

    # Stereo eye cameras align with final composed FK eye positions
    driver.apply_authored_pose("momo", p_near, head_yaw=0.0, head_pitch=0.0, vergence_rad=0.28)
    lt_op = driver._eye_cams["momo"][0]
    cam_l = np.array([float(c) for c in lt_op.Get()], dtype=np.float32)
    exp_l = p_near.eye_L_pos + p_near.eye_L_fwd * (0.024 * ctrl.target_scale)
    assert float(np.linalg.norm(cam_l - exp_l)) < 1e-4

    # 1st-person marmoset eye pose tracks final composed FK gaze cleanly
    mpos, mtgt = driver.marmoset_eye_pose("momo")
    assert abs(math.dist(mpos, mtgt) - 2.0) < 1e-4


def test_s6_07_food_attachment_bites_and_clean_release(tmp_path: Path) -> None:
    _, driver = _load_stage_driver(tmp_path)
    momo = driver.agents["momo"]
    fruit = driver._fruits[0]
    orig_pos = tuple(fruit["pos"])
    orig_scale = tuple(fruit["base_scale"])

    # Move Momo right onto fruit socket -> attaches cleanly, prevents duplicate consumption!
    momo.x, momo.y, momo.z = orig_pos[0], orig_pos[1], orig_pos[2]
    momo.arboreal_cooldown_s = 10.0
    driver.step_agent(
        "momo", fwd=0.0, strafe=0.0, body_dyaw=0.0, head_yaw=0.0, head_pitch=0.0, vergence_rad=0.03,
        outdoor_temp_c=21.0, coat_wet=0.0, sun_elev=0.8, dt=0.06,
    )
    assert fruit["available"] is False
    assert momo.held_food is not None
    assert momo.fruits_eaten == 1

    # Advance through authored bite frames 0 -> 15 -> 22 -> 29 and verify scale decreases cleanly!
    scales = []
    for target_f in (5, 16, 23, 30):
        driver._anim_ctrls["momo"].current_clip = "forage_eat"
        driver._anim_ctrls["momo"].current_frame = float(target_f)
        driver.step_agent_animation("momo", behavior=BehaviorState.FORAGE_EAT, dt=0.0)
        sv = fruit["s_op"].Get()
        scales.append(float(sv[0]))
    assert scales[0] > scales[1] > scales[2] > scales[3], f"Expected shrinking bite scales: {scales}"

    # Duplicate pickup impossible on same fruit while held
    driver.step_agent(
        "momo", fwd=0.0, strafe=0.0, body_dyaw=0.0, head_yaw=0.0, head_pitch=0.0, vergence_rad=0.03,
        outdoor_temp_c=21.0, coat_wet=0.0, sun_elev=0.8, dt=0.06,
    )
    assert momo.fruits_eaten == 1

    # Complete eating -> cleanly hides fruit, restores socket position & scale, clears held_food!
    momo.eating_timer = 0.0
    driver._update_held_food_transform(momo)
    assert momo.held_food is None
    assert UsdGeom.Imageable(fruit["prim"]).ComputeVisibility() == UsdGeom.Tokens.invisible
    restored_p = tuple(float(c) for c in fruit["t_op"].Get())
    restored_s = tuple(float(c) for c in fruit["s_op"].Get())
    assert math.dist(restored_p, orig_pos) < 1e-4
    assert math.dist(restored_s, orig_scale) < 1e-4


def test_s6_08_behaviors_caregiver_fallback_and_framerate_independence(tmp_path: Path) -> None:
    # 1) All 18 clip selections mapped cleanly
    assert select_marmoset_clip(BehaviorState.ALERT_PERCH, perched=False) == "idle_quad_alert"
    assert select_marmoset_clip(BehaviorState.ALERT_PERCH, perched=True) == "idle_perch_sit"
    assert select_marmoset_clip(BehaviorState.QUADRUPED_WALK) == "walk_quad"
    assert select_marmoset_clip(BehaviorState.BOUND_GALLOP) == "run_bound"
    assert select_marmoset_clip(BehaviorState.LOW_CRAWL_PETDOOR) == "crawl_low_petdoor"
    assert select_marmoset_clip(BehaviorState.VERTICAL_CLIMB) == "climb_vertical"
    assert select_marmoset_clip(BehaviorState.LEAP_HOP) == "leap_hop"
    assert select_marmoset_clip(BehaviorState.FORAGE_EAT) == "forage_eat"
    assert select_marmoset_clip(BehaviorState.DRINK_LAP) == "drink_lap"
    assert select_marmoset_clip(BehaviorState.SOCIAL_GROOM, grooming_role="groomer") == "groom_give"
    assert select_marmoset_clip(BehaviorState.SOCIAL_GROOM, grooming_role="recipient") == "groom_receive"
    assert select_marmoset_clip(BehaviorState.VOCAL_CONTACT_CALL, calling_kind="phee") == "call_phee"
    assert select_marmoset_clip(BehaviorState.VOCAL_CONTACT_CALL, calling_kind="trill") == "call_trill"
    assert select_marmoset_clip(BehaviorState.CURLED_SLEEP) == "sleep_curl"
    assert select_caregiver_clip(speed=0.0, crouching=False, waving=False) == ("cg_idle", None)
    assert select_caregiver_clip(speed=0.6, crouching=False, waving=False) == ("cg_walk", None)
    assert select_caregiver_clip(speed=0.0, crouching=True, waving=False) == ("cg_kneel_idle", None)
    assert select_caregiver_clip(speed=0.0, crouching=False, waving=True) == ("cg_wave_call", None)
    assert select_caregiver_clip(speed=0.0, crouching=True, waving=True) == ("cg_kneel_idle", "cg_wave_call")

    # 2) Independent desynchronized troop playback at start
    _, driver = _load_stage_driver(tmp_path, name="world_indep.usdc")
    init_frames = [driver._anim_ctrls[n].current_frame for n in ("momo", "pip", "kiki")]
    assert len({round(f, 2) for f in init_frames}) == 3

    # 3) Caregiver firstPersonHidden toggle hides head/eyes and restores cleanly
    assert len(driver._cg_fp_hidden_prims) >= 1
    driver.set_caregiver_first_person_hidden(True)
    assert all(UsdGeom.Imageable(p).ComputeVisibility() == UsdGeom.Tokens.invisible for p in driver._cg_fp_hidden_prims)
    driver.set_caregiver_first_person_hidden(False)
    assert all(UsdGeom.Imageable(p).ComputeVisibility() != UsdGeom.Tokens.invisible for p in driver._cg_fp_hidden_prims)

    # 4) Frame-rate independence: 0.5 s at dt=1/10, 1/20, 1/60 land on identical clip frame!
    frames_by_hz = []
    for hz in (10, 20, 60):
        c = CharacterAnimationController(
            species="marmoset",
            name="fr",
            library=driver.anim_library,
            target_joint_names=driver._anim_ctrls["momo"].target_joint_names,
            rest_t=driver._anim_ctrls["momo"].rest_t,
            rest_q=driver._anim_ctrls["momo"].rest_q,
            rest_s=driver._anim_ctrls["momo"].rest_s,
            parent_indices=driver._anim_ctrls["momo"].parent_indices,
            seed=0,
            initial_clip="walk_quad",
        )
        c.current_frame = 0.0
        for _ in range(hz // 2):
            c.step(target_clip="walk_quad", dt=1.0 / hz, speed_3d=0.185)
        frames_by_hz.append(c.current_frame)
    assert max(frames_by_hz) - min(frames_by_hz) < 1e-3, f"Frame-rate drift: {frames_by_hz}"

    # 5) Missing animation dir falls back cleanly to procedural PrimateMotorController!
    _, fb_driver = _load_stage_driver(tmp_path, name="world_fallback.usdc", anim_dir=tmp_path / "missing_anims")
    assert fb_driver.anim_library.available is False
    assert len(fb_driver._anim_ctrls) == 0
    assert fb_driver._cg_anim_ctrl is None
    pc = PrimateMotorController()
    d = pc.step(fwd_speed=0.25, dt=0.06)
    fb_driver.apply_pose("momo", d, pelvis_dz=pc.state.pelvis_dz, eye_local_xyz=pc.state.eye_local_xyz)
    assert fb_driver.agents["momo"].max_joint_deg > 10.0


def test_s6_09_perched_upper_body_eat_and_call_blend(tmp_path: Path) -> None:
    _, driver = _load_stage_driver(tmp_path, name="world_perch_blend.usdc")
    luna = driver.agents["luna"]
    ctrl = driver._anim_ctrls["luna"]
    lib = driver.anim_library
    ctrl.current_clip = "idle_perch_sit"
    ctrl.prev_clip = None

    # Warm up overlay to weight=1.0 while perched & eating
    pose = None
    for _ in range(8):
        pose = driver.step_agent_animation(
            "luna",
            behavior=BehaviorState.FORAGE_EAT,
            perched=True,
            dt=0.03,
            vergence_rad=0.0,
        )
    assert pose is not None
    assert pose.clip_name == "idle_perch_sit"
    assert pose.overlay_clip == "forage_eat"
    assert luna.active_overlay == "forage_eat"

    # Lower-body bones remain identical to idle_perch_sit; upper arms match forage_eat!
    _, q_sit = lib.clips["idle_perch_sit"].sample(pose.frame, ctrl._remaps["idle_perch_sit"])
    _, q_eat = lib.clips["forage_eat"].sample(pose.overlay_frame, ctrl._remaps["forage_eat"])
    for jname in ("pelvis", "thigh_L", "shin_L", "foot_L", "thigh_R", "shin_R", "foot_R"):
        ji = ctrl.joint_index[jname]
        dot = abs(float(np.dot(pose.rotations[ji], q_sit[ji])))
        assert dot > 0.999, f"Perched lower-body bone {jname} drifted during eat overlay: dot={dot:.5f}"
    for jname in ("upperarm_L", "forearm_L", "upperarm_R", "forearm_R"):
        ji = ctrl.joint_index[jname]
        dot = abs(float(np.dot(pose.rotations[ji], q_eat[ji])))
        assert dot > 0.99, f"Perched upper-body bone {jname} did not follow forage_eat: dot={dot:.5f}"

    # Held-food bite shrinking works cleanly under perched forage_eat overlay (5 -> 16 -> 23 -> 30)
    fruit = driver._fruits[0]
    luna.eating_timer = 1.5
    driver._attach_held_food(luna, fruit, is_treat=False)
    scales = []
    for target_f in (5, 16, 23, 30):
        ctrl._overlay.frame = float(target_f)
        ctrl._overlay.weight = 1.0
        ctrl._overlay.active = True
        ctrl._overlay.fade_out = False
        ctrl._overlay.clip_name = "forage_eat"
        driver.step_agent_animation("luna", behavior=BehaviorState.FORAGE_EAT, perched=True, dt=0.0)
        scales.append(float(fruit["s_op"].Get()[0]))
    assert scales[0] > scales[1] > scales[2] > scales[3], f"Expected shrinking perched bite scales: {scales}"
    driver._release_held_food(luna)
    luna.eating_timer = 0.0

    # Perched VOCAL_CONTACT_CALL (phee) keeps idle_perch_sit lower body while articulating jaw!
    ctrl._overlay.active = False
    ctrl.current_clip = "idle_perch_sit"
    ctrl.prev_clip = None
    call_pose = None
    for _ in range(18):
        call_pose = driver.step_agent_animation(
            "luna",
            behavior=BehaviorState.VOCAL_CONTACT_CALL,
            perched=True,
            calling_kind="phee",
            dt=0.03,
            vergence_rad=0.0,
        )
    assert call_pose is not None
    assert call_pose.clip_name == "idle_perch_sit"
    assert call_pose.overlay_clip == "call_phee"
    _, q_sit2 = lib.clips["idle_perch_sit"].sample(call_pose.frame, ctrl._remaps["idle_perch_sit"])
    for jname in ("pelvis", "thigh_L", "shin_L", "foot_L", "thigh_R", "shin_R", "foot_R"):
        ji = ctrl.joint_index[jname]
        dot = abs(float(np.dot(call_pose.rotations[ji], q_sit2[ji])))
        assert dot > 0.999, f"Perched lower-body bone {jname} drifted during call_phee overlay: dot={dot:.5f}"
    i_jaw = ctrl.joint_index["jaw"]
    assert abs(float(np.dot(call_pose.rotations[i_jaw], q_sit2[i_jaw]))) < 0.999, "Expected jaw articulation from call_phee overlay"


def test_s6_10_fur_material_overrides_and_reversibility(tmp_path: Path) -> None:
    from pxr import UsdShade
    from sanctuary.fur_material_overrides import (
        DEFAULT_FUR_MODE,
        MONO_MODE_ALPHA,
        apply_fur_material_overrides,
        revert_fur_material_overrides,
    )

    stage, _ = _load_stage_driver(tmp_path, name="world_fur.usdc")
    momo_fans_pbr = UsdShade.Shader(stage.GetPrimAtPath("/World/Troop/momo/_materials/momo_fans/Principled_BSDF"))
    assert momo_fans_pbr.GetInput("opacityThreshold").Get() is None
    orig_rough = float(momo_fans_pbr.GetInput("roughness").Get())
    orig_ior = float(momo_fans_pbr.GetInput("ior").Get())

    rec = apply_fur_material_overrides(stage, mode=DEFAULT_FUR_MODE)
    # 4 marmosets * 4 fur layers + 2 caregiver hair layers = 18 materials
    assert rec["count"] == 18
    names = {e["mat_name"] for e in rec["entries"]}
    for who in ("momo", "pip", "kiki", "luna"):
        for suf in ("_fans", "_ruff", "_guard", "_whisker"):
            assert f"{who}{suf}" in names
    assert "caregiver_ponytail01" in names
    assert "caregiver_eyebrow001" in names

    # Check OmniPBR MDL wiring uses base::mono_alpha + fractional cutout (0.0) + matte roughness
    momo_fans_mat = UsdShade.Material(stage.GetPrimAtPath("/World/Troop/momo/_materials/momo_fans"))
    mdl_out = momo_fans_mat.GetSurfaceOutput("mdl")
    assert mdl_out and mdl_out.HasConnectedSource()
    mdl_sh = UsdShade.Shader(stage.GetPrimAtPath("/World/Troop/momo/_materials/momo_fans/FurOmniPBR"))
    assert mdl_sh.GetInput("enable_opacity").Get() is True
    assert mdl_sh.GetInput("enable_opacity_texture").Get() is True
    assert mdl_sh.GetInput("opacity_mode").Get() == MONO_MODE_ALPHA
    assert float(mdl_sh.GetInput("opacity_threshold").Get()) == 0.0
    assert float(mdl_sh.GetInput("reflection_roughness_constant").Get()) >= 0.84
    assert float(mdl_sh.GetInput("specular_level").Get()) <= 0.12

    # Revert restores original UsdPreviewSurface state and removes FurOmniPBR cleanly
    restored = revert_fur_material_overrides(stage, rec)
    assert restored == 18
    assert not stage.GetPrimAtPath("/World/Troop/momo/_materials/momo_fans/FurOmniPBR").IsValid()
    assert momo_fans_pbr.GetInput("opacityThreshold").Get() is None
    assert abs(float(momo_fans_pbr.GetInput("roughness").Get()) - orig_rough) < 1e-5
    assert abs(float(momo_fans_pbr.GetInput("ior").Get()) - orig_ior) < 1e-5
