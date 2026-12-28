"""Stage S4 verification gates: CPG/2-bone IK/tail/vergence, UsdSkel anim & closed-loop report."""
from __future__ import annotations

import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
from PIL import Image
from pxr import Usd, UsdSkel

from rigs.skeleton_schema import MARMOSET_BONES
from sanctuary.primate_motor import (
    PrimateMotorController,
    compute_vergence_rad,
    neuromod_to_expression,
    quat_angle_deg,
    solve_two_bone_ik,
)
from sanctuary.usd_skel_driver import UsdSkelTroopDriver

REPO_ROOT = Path(__file__).resolve().parent.parent
GEN_DIR = REPO_ROOT / "assets" / "generated"
S4_DIR = GEN_DIR / "s4_renders"


def test_s4_01_cpg_diagonal_sequence_and_ik() -> None:
    ctrl = PrimateMotorController()
    assert ctrl.DSDC_PHASES == {"LH": 0.0, "RF": 0.25, "RH": 0.50, "LF": 0.75}

    # Exact closed-form 2-bone IK reach error < 2 mm across reachable targets
    for target in (
        np.array([0.0, 0.02, -0.10]),
        np.array([0.0, -0.03, -0.11]),
        np.array([0.0, 0.04, -0.08]),
    ):
        _, _, achieved = solve_two_bone_ik(np.zeros(3), target, 0.068, 0.074, (0.0, 1.0, 0.0))
        err_m = float(np.linalg.norm(achieved - target))
        assert err_m < 0.002, f"IK reach error {err_m:.5f} m >= 2 mm"

    # 120-tick gait rollout: 40 unit-norm bones, finite, < 0.5 ms/step
    t0 = time.perf_counter()
    max_limb_deg = 0.0
    for _ in range(120):
        d = ctrl.step(fwd_speed=0.45, body_dyaw=0.12, head_dyaw=0.05, z_fix_m=0.8, arousal_ne=0.6, dt=0.05)
        assert len(d) == len(MARMOSET_BONES) == 40
        for bname, q in d.items():
            assert np.all(np.isfinite(q)), f"Non-finite quaternion on {bname}"
            assert abs(float(np.linalg.norm(q)) - 1.0) < 1e-4, f"Non-unit quaternion on {bname}"
        max_limb_deg = max(max_limb_deg, quat_angle_deg(d["thigh_L"]), quat_angle_deg(d["shin_L"]))
    ms_per_step = (time.perf_counter() - t0) * 1000.0 / 120.0
    assert ms_per_step < 0.5, f"Controller too slow: {ms_per_step:.3f} ms/step"
    assert max_limb_deg > 10.0, f"Expected active limb swing, got {max_limb_deg:.2f} deg"


def test_s4_02_vergence_and_tail_spring_damper() -> None:
    v_near = compute_vergence_rad(0.25)
    v_mid = compute_vergence_rad(1.0)
    v_far = compute_vergence_rad(4.0)
    assert v_near > v_mid > v_far > 0.0

    ctrl = PrimateMotorController()
    max_tail = 0.0
    for k in range(500):
        d = ctrl.step(
            fwd_speed=0.35 if k < 250 else 0.0,
            body_dyaw=0.25 if k < 150 else 0.0,
            dt=0.05,
        )
        for seg in range(1, 8):
            q = d[f"tail_0{seg}"]
            assert np.all(np.isfinite(q))
            max_tail = max(max_tail, quat_angle_deg(q))
    assert 5.0 < max_tail < 65.0

    # Expression mapping produces bounded canonical keys
    eh = neuromod_to_expression(da=0.9, ne=0.1, serotonin=0.7, pain=0.0, hunger=0.2)
    em = neuromod_to_expression(da=0.0, ne=0.8, serotonin=0.1, pain=0.9, hunger=0.8)
    assert set(eh.keys()) == {"expr_happy", "expr_sad", "expr_scared", "expr_mad", "expr_loving"}
    assert eh["expr_happy"] > em["expr_happy"] and em["expr_mad"] > eh["expr_mad"]


def test_s4_03_usd_skel_animation_binding(tmp_path: Path) -> None:
    src = GEN_DIR / "sanctuary_world.usdc"
    assert src.exists()
    stage_copy = tmp_path / "world_test.usdc"
    shutil.copy2(src, stage_copy)
    stage = Usd.Stage.Open(str(stage_copy))
    driver = UsdSkelTroopDriver(stage)
    ctrl = PrimateMotorController()

    for _ in range(10):
        d = ctrl.step(fwd_speed=0.45, head_dyaw=0.06, z_fix_m=0.6, dt=0.06)
        driver.step_agent(
            "momo",
            fwd=0.45,
            strafe=0.0,
            body_dyaw=0.08,
            head_yaw=ctrl.state.head_yaw,
            head_pitch=ctrl.state.head_pitch,
            vergence_rad=ctrl.state.vergence_rad,
            joint_deltas=d,
            dt=0.06,
        )
    anim_prim = stage.GetPrimAtPath("/World/Troop/momo/MarmosetArmature/LiveAnim")
    assert anim_prim.IsValid() and anim_prim.IsA(UsdSkel.Animation)
    rots = list(UsdSkel.Animation(anim_prim).GetRotationsAttr().Get())
    assert len(rots) == 40
    for q in rots:
        mag = math.sqrt(q.GetReal() ** 2 + sum(c * c for c in q.GetImaginary()))
        assert abs(mag - 1.0) < 1e-4
    assert driver.agents["momo"].distance_m > 0.15
    assert driver.agents["momo"].max_joint_deg > 10.0


def test_s4_04_closed_loop_s4_report_and_renders() -> None:
    rep_path = S4_DIR / "s4_closed_loop_report.json"
    assert rep_path.exists(), f"Missing {rep_path}; run scripts/run_sanctuary_s4_closed_loop.py"
    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    cli = rep["client"]
    srv = rep["server"]

    assert cli["ticks"] == 60
    assert srv["ticks_served"] == 60
    assert cli["total_distance_m"] > 0.25
    assert cli["max_joint_deg"] > 10.0
    assert srv["vram_used_mb"] < 16_000.0
    assert srv["tiled_api"] == "render_product_tiled"

    for fname, shape in (
        ("s4_frame_000.png", (720, 1280, 3)),
        ("s4_frame_030.png", (720, 1280, 3)),
        ("s4_frame_059.png", (720, 1280, 3)),
        ("s4_closeup_gait.png", (540, 960, 3)),
        ("s4_eyes_059.png", (128, 256, 3)),
    ):
        p = S4_DIR / fname
        assert p.exists() and p.stat().st_size > 2_000, f"Missing/tiny {p}"
        arr = np.asarray(Image.open(p).convert("RGB"))
        assert arr.shape == shape
        assert float(arr.std()) > 5.0
