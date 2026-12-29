"""Hierarchical Primate Motor Controller & Innate FAP State Machine (40-bone Marmoset).

Pure Python + NumPy (zero Blender/USD dependency) operating on `rigs.skeleton_schema`:
  - Authentic *Callithrix jacchus* quadrupedal posture & 10-state behavioral repertoire:
      `QUADRUPED_WALK`, `BOUND_GALLOP`, `LOW_CRAWL_PETDOOR`, `VERTICAL_CLIMB`,
      `LEAP_HOP`, `FORAGE_EAT`, `DRINK_LAP`, `SOCIAL_GROOM`, `VOCAL_CONTACT_CALL`,
      `ALERT_PERCH`, `CURLED_SLEEP`.
  - Exact verified `UsdSkel` bone-frame conventions (`q_final = q_rest * q_delta`):
      * Forward pitch on pelvis/spine/neck/head is `-rx` (`-1.26 rad` ≈ horizontal trunk).
      * Downward jaw opening is `-rx`.
      * Axial yaw on pelvis/spine/neck/head is `ry`; lateral roll/head-cock is `rz`.
      * `tail_04` (seg index 3) compensates Blender's 180° horizontal bone-roll flip.
  - Analytical law-of-cosines 2-bone IK + opposable grasp curl + metric stereo eye-vergence
    + 7-segment coupled damped spring-wave non-prehensile tail ODE.

Quaternion convention throughout this module: `(w, x, y, z)` unit quaternions.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Optional, Tuple

import numpy as np

from rigs.skeleton_schema import BoneSpec, MARMOSET_BONES, validate_skeleton

_MARMOSET_BY_NAME: dict[str, BoneSpec] = validate_skeleton(MARMOSET_BONES)
_INTERPUPILLARY_M = 0.036  # eye_L (-0.018) to eye_R (+0.018)


class BehaviorState(str, Enum):
    QUADRUPED_WALK = "QUADRUPED_WALK"
    BOUND_GALLOP = "BOUND_GALLOP"
    LOW_CRAWL_PETDOOR = "LOW_CRAWL_PETDOOR"
    VERTICAL_CLIMB = "VERTICAL_CLIMB"
    LEAP_HOP = "LEAP_HOP"
    FORAGE_EAT = "FORAGE_EAT"
    DRINK_LAP = "DRINK_LAP"
    SOCIAL_GROOM = "SOCIAL_GROOM"
    VOCAL_CONTACT_CALL = "VOCAL_CONTACT_CALL"
    ALERT_PERCH = "ALERT_PERCH"
    CURLED_SLEEP = "CURLED_SLEEP"


def _quat_identity() -> np.ndarray:
    return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)


def quat_from_axis_angle(axis: tuple[float, float, float] | np.ndarray, angle_rad: float) -> np.ndarray:
    ax = np.asarray(axis, dtype=np.float64)
    n = float(np.linalg.norm(ax))
    if n < 1e-12 or abs(angle_rad) < 1e-12:
        return _quat_identity()
    ax /= n
    half = 0.5 * float(angle_rad)
    s = math.sin(half)
    return np.array([math.cos(half), ax[0] * s, ax[1] * s, ax[2] * s], dtype=np.float32)


def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = float(q1[0]), float(q1[1]), float(q1[2]), float(q1[3])
    w2, x2, y2, z2 = float(q2[0]), float(q2[1]), float(q2[2]), float(q2[3])
    out = np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float32,
    )
    n = float(np.linalg.norm(out))
    return out / n if n > 1e-12 else _quat_identity()


def quat_from_euler_xyz(rx: float = 0.0, ry: float = 0.0, rz: float = 0.0) -> np.ndarray:
    qx = quat_from_axis_angle((1.0, 0.0, 0.0), rx)
    qy = quat_from_axis_angle((0.0, 1.0, 0.0), ry)
    qz = quat_from_axis_angle((0.0, 0.0, 1.0), rz)
    return quat_mul(qz, quat_mul(qy, qx))


def quat_angle_deg(q: np.ndarray) -> float:
    w = max(-1.0, min(1.0, abs(float(q[0]))))
    return math.degrees(2.0 * math.acos(w))


def _clamp_rom_rad(bone_name: str, angle_rad: float) -> float:
    spec = _MARMOSET_BY_NAME[bone_name]
    lo = math.radians(spec.rom_deg[0])
    hi = math.radians(spec.rom_deg[1])
    return max(lo, min(hi, float(angle_rad)))


def solve_two_bone_ik(
    root: np.ndarray | tuple[float, float, float],
    target: np.ndarray | tuple[float, float, float],
    l1: float,
    l2: float,
    bend_hint: np.ndarray | tuple[float, float, float] = (0.0, 1.0, 0.0),
) -> tuple[float, float, np.ndarray]:
    """Closed-form analytical law-of-cosines 2-bone IK in the (root->target, bend_hint) plane."""
    r = np.asarray(root, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    v = t - r
    dist = float(np.linalg.norm(v))
    l1 = float(l1)
    l2 = float(l2)
    min_r = abs(l1 - l2) + 1e-5
    max_r = (l1 + l2) - 1e-5
    d = max(min_r, min(max_r, dist))

    dir_v = v / max(dist, 1e-9)
    hint = np.asarray(bend_hint, dtype=np.float64)
    bend_ortho = hint - float(np.dot(hint, dir_v)) * dir_v
    bn = float(np.linalg.norm(bend_ortho))
    if bn < 1e-8:
        bend_ortho = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        bend_ortho -= float(np.dot(bend_ortho, dir_v)) * dir_v
        bn = float(np.linalg.norm(bend_ortho))
    bend_ortho /= max(bn, 1e-9)

    cos_a = max(-1.0, min(1.0, (l1 * l1 + d * d - l2 * l2) / (2.0 * l1 * d)))
    sin_a = math.sqrt(max(0.0, 1.0 - cos_a * cos_a))
    cos_b = max(-1.0, min(1.0, (l1 * l1 + l2 * l2 - d * d) / (2.0 * l1 * l2)))

    elbow = r + l1 * (cos_a * dir_v + sin_a * bend_ortho)
    rem_dir = (r + d * dir_v) - elbow
    rem_n = float(np.linalg.norm(rem_dir))
    achieved = elbow + (rem_dir / max(rem_n, 1e-9)) * l2

    upper_pitch = math.atan2(float(elbow[1] - r[1]), float(-(elbow[2] - r[2])))
    knee_flex = math.pi - math.acos(cos_b)
    return float(upper_pitch), float(knee_flex), achieved.astype(np.float32)


def compute_vergence_rad(z_fix_m: float, ipd_m: float = _INTERPUPILLARY_M) -> float:
    """Symmetric per-eye inward vergence angle `atan(ipd / (2 * z_fix))` clamped to [0, 0.55 rad]."""
    zf = max(0.08, float(z_fix_m))
    return max(0.0, min(0.55, math.atan(ipd_m / (2.0 * zf))))


def neuromod_to_expression(
    *,
    da: float = 0.0,
    ne: float = 0.2,
    serotonin: float = 0.3,
    pain: float = 0.0,
    hunger: float = 0.3,
) -> Dict[str, float]:
    """Map Holofield neuromodulators & drives to Astra's 5 canonical blendshape weights."""
    happy = max(0.0, min(1.0, da * 0.9 + serotonin * 0.35 - pain * 0.8))
    sad = max(0.0, min(1.0, max(0.0, hunger - 0.55) * 0.9 + max(0.0, 0.25 - serotonin) * 1.2 - da * 0.4))
    scared = max(0.0, min(1.0, ne * 0.85 + pain * 0.7 - serotonin * 0.35))
    mad = max(0.0, min(1.0, pain * 0.85 + max(0.0, ne - 0.55) * 0.6 - serotonin * 0.45))
    loving = max(0.0, min(1.0, serotonin * 0.85 + max(0.0, 0.4 - ne) * 0.45 - pain * 0.9))
    return {
        "expr_happy": round(happy, 3),
        "expr_sad": round(sad, 3),
        "expr_scared": round(scared, 3),
        "expr_mad": round(mad, 3),
        "expr_loving": round(loving, 3),
    }


def _select_behavior_state(
    *,
    behavior_hint: BehaviorState | str | None,
    speed: float,
    in_bush: bool,
    at_pet_door: bool,
    climbing: bool,
    leaping: bool,
    eating: bool,
    drinking: bool,
    grooming_role: str,
    calling_kind: str,
    sleeping: bool,
) -> BehaviorState:
    if behavior_hint is not None:
        return behavior_hint if isinstance(behavior_hint, BehaviorState) else BehaviorState(behavior_hint)
    if leaping:
        return BehaviorState.LEAP_HOP
    if climbing:
        return BehaviorState.VERTICAL_CLIMB
    if at_pet_door or in_bush:
        return BehaviorState.LOW_CRAWL_PETDOOR
    if eating:
        return BehaviorState.FORAGE_EAT
    if drinking:
        return BehaviorState.DRINK_LAP
    if grooming_role:
        return BehaviorState.SOCIAL_GROOM
    if calling_kind:
        return BehaviorState.VOCAL_CONTACT_CALL
    if sleeping:
        return BehaviorState.CURLED_SLEEP
    if speed > 0.42:
        return BehaviorState.BOUND_GALLOP
    if speed > 0.04:
        return BehaviorState.QUADRUPED_WALK
    return BehaviorState.ALERT_PERCH


@dataclass
class _PostureTarget:
    pelvis_rx: float
    spine1_rx: float
    spine2_rx: float
    chest_rx: float
    neck_rx: float
    head_rx: float
    thigh_rx: float
    shin_rx: float
    foot_rx: float
    uarm_rx: float
    uarm_rz: float  # L sign (+ = adduct inward under shoulder), R uses -uarm_rz
    farm_rx: float
    hand_rx: float
    pelvis_dz: float
    eye_local: tuple[float, float]  # (y, z)
    tail_pitch_base: tuple[float, float, float, float, float, float, float]
    tail_yaw_coil: float = 0.0


# Mathematically verified UsdSkel FK base postures (forward pitch = -rx, jaw open = -rx, axial yaw = ry).
_TAIL_SCURVE = (0.56, 0.32, 0.16, -0.14, -0.18, -0.18, -0.12)
_TAIL_STRAIGHT = (0.52, 0.24, 0.08, 0.0, 0.0, 0.0, 0.0)
_TAIL_CLIMB_PROP = (0.14, 0.06, 0.02, 0.0, 0.0, 0.0, 0.0)
_TAIL_LOW = (0.48, 0.28, 0.12, -0.06, -0.04, -0.02, 0.0)
_TAIL_ALERT_ARCH = (0.68, 0.38, 0.22, 0.08, -0.12, -0.26, -0.22)
_TAIL_RELAXED = (0.44, 0.20, 0.06, -0.04, -0.06, -0.06, -0.04)
_TAIL_COIL = (0.18, 0.10, 0.04, 0.0, 0.0, 0.0, 0.0)


def _posture_for(
    state: BehaviorState,
    *,
    climb_pitch_rad: float = 0.0,
    grooming_role: str = "",
    calling_kind: str = "",
    perched: bool = False,
) -> _PostureTarget:
    if state == BehaviorState.BOUND_GALLOP:
        return _PostureTarget(
            pelvis_rx=-1.22, spine1_rx=-0.06, spine2_rx=-0.05, chest_rx=-0.04,
            neck_rx=0.62, head_rx=0.70,
            thigh_rx=1.08, shin_rx=-0.52, foot_rx=0.60,
            uarm_rx=0.62, uarm_rz=0.35, farm_rx=0.20, hand_rx=0.62,
            pelvis_dz=-0.020, eye_local=(0.242, 0.200),
            tail_pitch_base=_TAIL_STRAIGHT,
        )
    if state == BehaviorState.LOW_CRAWL_PETDOOR:
        return _PostureTarget(
            pelvis_rx=-1.36, spine1_rx=-0.08, spine2_rx=-0.06, chest_rx=-0.05,
            neck_rx=0.66, head_rx=0.76,
            thigh_rx=1.22, shin_rx=-0.76, foot_rx=0.68,
            uarm_rx=0.78, uarm_rz=0.38, farm_rx=0.38, hand_rx=0.60,
            pelvis_dz=-0.048, eye_local=(0.236, 0.155),
            tail_pitch_base=_TAIL_LOW,
        )
    if state == BehaviorState.VERTICAL_CLIMB:
        # Claw-clinging quadruped pitched along trunk/ramp slope (default ~82 deg vertical)
        pitch = -max(0.45, min(1.48, climb_pitch_rad if climb_pitch_rad > 0.1 else 0.16))
        # When climb_pitch_rad is passed (e.g. ramp ~0.88 rad), offset upward from vertical rest (-0.16)
        p_rx = -0.14 if climb_pitch_rad <= 0.1 else -(1.50 - min(1.38, climb_pitch_rad))
        _ = pitch
        return _PostureTarget(
            pelvis_rx=p_rx, spine1_rx=-0.05, spine2_rx=-0.04, chest_rx=-0.03,
            neck_rx=0.14, head_rx=0.20,
            thigh_rx=0.58, shin_rx=-0.88, foot_rx=0.44,
            uarm_rx=0.78, uarm_rz=-0.28, farm_rx=0.48, hand_rx=0.32,
            pelvis_dz=0.0, eye_local=(0.115, 0.355),
            tail_pitch_base=_TAIL_CLIMB_PROP,
        )
    if state == BehaviorState.LEAP_HOP:
        return _PostureTarget(
            pelvis_rx=-1.10, spine1_rx=-0.10, spine2_rx=-0.08, chest_rx=-0.05,
            neck_rx=0.52, head_rx=0.60,
            thigh_rx=0.25, shin_rx=-0.22, foot_rx=0.20,
            uarm_rx=1.18, uarm_rz=0.24, farm_rx=0.18, hand_rx=0.35,
            pelvis_dz=0.0, eye_local=(0.238, 0.215),
            tail_pitch_base=_TAIL_STRAIGHT,
        )
    if state == BehaviorState.FORAGE_EAT:
        # Crouched haunch sit, BOTH hands raised cleanly to snout!
        return _PostureTarget(
            pelvis_rx=-0.42, spine1_rx=-0.12, spine2_rx=-0.10, chest_rx=-0.08,
            neck_rx=0.28, head_rx=0.20,
            thigh_rx=1.12, shin_rx=-1.20, foot_rx=0.52,
            uarm_rx=0.65, uarm_rz=0.42, farm_rx=1.24, hand_rx=0.30,
            pelvis_dz=-0.052, eye_local=(0.175, 0.270),
            tail_pitch_base=_TAIL_RELAXED,
        )
    if state == BehaviorState.DRINK_LAP:
        return _PostureTarget(
            pelvis_rx=-1.30, spine1_rx=-0.14, spine2_rx=-0.12, chest_rx=-0.08,
            neck_rx=-0.08, head_rx=-0.12,
            thigh_rx=1.16, shin_rx=-0.68, foot_rx=0.62,
            uarm_rx=0.82, uarm_rz=0.36, farm_rx=0.72, hand_rx=0.55,
            pelvis_dz=-0.042, eye_local=(0.250, 0.130),
            tail_pitch_base=_TAIL_ALERT_ARCH,
        )
    if state == BehaviorState.SOCIAL_GROOM:
        if grooming_role == "recipient":
            return _PostureTarget(
                pelvis_rx=-0.32, spine1_rx=-0.06, spine2_rx=-0.05, chest_rx=-0.04,
                neck_rx=0.16, head_rx=0.18,
                thigh_rx=1.06, shin_rx=-1.14, foot_rx=0.50,
                uarm_rx=0.42, uarm_rz=0.28, farm_rx=0.55, hand_rx=0.28,
                pelvis_dz=-0.052, eye_local=(0.150, 0.295),
                tail_pitch_base=_TAIL_RELAXED,
            )
        return _PostureTarget(
            pelvis_rx=-0.52, spine1_rx=-0.14, spine2_rx=-0.12, chest_rx=-0.08,
            neck_rx=0.32, head_rx=0.26,
            thigh_rx=1.10, shin_rx=-1.16, foot_rx=0.52,
            uarm_rx=0.84, uarm_rz=0.34, farm_rx=0.80, hand_rx=0.24,
            pelvis_dz=-0.046, eye_local=(0.190, 0.260),
            tail_pitch_base=_TAIL_RELAXED,
        )
    if state == BehaviorState.VOCAL_CONTACT_CALL:
        is_phee = calling_kind != "trill"
        return _PostureTarget(
            pelvis_rx=-0.88 if is_phee else -1.16,
            spine1_rx=-0.06, spine2_rx=-0.05, chest_rx=-0.04,
            neck_rx=0.78 if is_phee else 0.62,
            head_rx=0.88 if is_phee else 0.72,
            thigh_rx=1.08, shin_rx=-0.78 if is_phee else -0.58, foot_rx=0.58,
            uarm_rx=0.55, uarm_rz=0.35, farm_rx=0.26, hand_rx=0.58,
            pelvis_dz=-0.030, eye_local=(0.220, 0.235) if is_phee else (0.238, 0.195),
            tail_pitch_base=_TAIL_ALERT_ARCH if is_phee else _TAIL_SCURVE,
        )
    if state == BehaviorState.CURLED_SLEEP:
        return _PostureTarget(
            pelvis_rx=-1.35, spine1_rx=-0.28, spine2_rx=-0.30, chest_rx=-0.28,
            neck_rx=0.34, head_rx=0.26,
            thigh_rx=1.28, shin_rx=-1.26, foot_rx=0.56,
            uarm_rx=0.86, uarm_rz=0.44, farm_rx=1.18, hand_rx=0.42,
            pelvis_dz=-0.068, eye_local=(0.185, 0.125),
            tail_pitch_base=_TAIL_COIL,
            tail_yaw_coil=0.48,
        )
    if state == BehaviorState.ALERT_PERCH:
        if perched:
            return _PostureTarget(
                pelvis_rx=-0.56, spine1_rx=-0.10, spine2_rx=-0.08, chest_rx=-0.05,
                neck_rx=0.36, head_rx=0.38,
                thigh_rx=1.12, shin_rx=-1.18, foot_rx=0.52,
                uarm_rx=0.58, uarm_rz=0.32, farm_rx=0.72, hand_rx=0.42,
                pelvis_dz=-0.048, eye_local=(0.182, 0.268),
                tail_pitch_base=_TAIL_SCURVE,
            )
        return _PostureTarget(
            pelvis_rx=-1.18, spine1_rx=-0.08, spine2_rx=-0.06, chest_rx=-0.04,
            neck_rx=0.60, head_rx=0.70,
            thigh_rx=1.14, shin_rx=-0.62, foot_rx=0.64,
            uarm_rx=0.55, uarm_rz=0.35, farm_rx=0.26, hand_rx=0.62,
            pelvis_dz=-0.032, eye_local=(0.236, 0.198),
            tail_pitch_base=_TAIL_SCURVE,
        )
    # Default: QUADRUPED_WALK (verified horizontal trunk, hands/toes planted Z ~ 0.01-0.02 m)
    return _PostureTarget(
        pelvis_rx=-1.26, spine1_rx=-0.08, spine2_rx=-0.06, chest_rx=-0.04,
        neck_rx=0.62, head_rx=0.72,
        thigh_rx=1.15, shin_rx=-0.55, foot_rx=0.65,
        uarm_rx=0.55, uarm_rz=0.35, farm_rx=0.22, hand_rx=0.65,
        pelvis_dz=-0.025, eye_local=(0.238, 0.191),
        tail_pitch_base=_TAIL_SCURVE,
    )


@dataclass
class PrimateMotorState:
    gait_phase: float = 0.0
    breath_phase: float = 0.0
    behavior: BehaviorState = BehaviorState.ALERT_PERCH
    tail_yaw: np.ndarray = field(default_factory=lambda: np.zeros(7, dtype=np.float32))
    tail_yaw_vel: np.ndarray = field(default_factory=lambda: np.zeros(7, dtype=np.float32))
    tail_pitch: np.ndarray = field(default_factory=lambda: np.array(_TAIL_SCURVE, dtype=np.float32))
    tail_pitch_vel: np.ndarray = field(default_factory=lambda: np.zeros(7, dtype=np.float32))
    grasp_curl: float = 0.18
    jaw_open: float = 0.0
    head_yaw: float = 0.0
    head_pitch: float = 0.0
    head_cock: float = 0.0
    vergence_rad: float = 0.03
    pelvis_dz: float = -0.032
    eye_local_xyz: tuple[float, float, float] = (0.0, 0.236, 0.198)
    social_call: str = ""
    groom_role: str = ""
    # Smoothed posture blend channels (prevents popping across all 11 states)
    _blend: np.ndarray = field(
        default_factory=lambda: np.array(
            [-1.18, -0.08, -0.06, -0.04, 0.60, 0.70, 1.14, -0.62, 0.64, 0.55, 0.35, 0.26, 0.62, -0.032, 0.236, 0.198],
            dtype=np.float32,
        )
    )


class PrimateMotorController:
    """Generates exact 40-bone local delta quaternions `(w, x, y, z)` every simulation tick."""

    DSDC_PHASES: Dict[str, float] = {
        "LH": 0.00,
        "RF": 0.25,
        "RH": 0.50,
        "LF": 0.75,
    }
    HALF_BOUND_PHASES: Dict[str, float] = {
        "LH": 0.00,
        "RH": 0.10,
        "LF": 0.52,
        "RF": 0.62,
    }
    DUTY_CYCLE = 0.65

    def __init__(self, phase_offset: float = 0.0) -> None:
        self.state = PrimateMotorState(gait_phase=float(phase_offset) % 1.0)
        self._phase_offset = float(phase_offset)
        self._cock_timer = 0.0

    def _limb_swing_lift(self, phase: float, speed_norm: float, *, duty: float = 0.65, amp: float = 0.115) -> tuple[float, float]:
        p = phase % 1.0
        if p < duty:
            s = p / duty
            stride = (0.5 - s) * amp * speed_norm
            lift = 0.0
        else:
            s = (p - duty) / max(1e-4, 1.0 - duty)
            stride = (-0.5 + s) * amp * speed_norm
            lift = math.sin(s * math.pi) * 0.048 * speed_norm
        return stride, lift

    def step(
        self,
        *,
        fwd_speed: float = 0.0,
        strafe_speed: float = 0.0,
        body_dyaw: float = 0.0,
        head_dyaw: float = 0.0,
        head_pitch: float = 0.0,
        z_fix_m: float = 1.2,
        arousal_ne: float = 0.25,
        eating: bool = False,
        drinking: bool = False,
        in_bush: bool = False,
        at_pet_door: bool = False,
        climbing: bool = False,
        climb_pitch_rad: float = 0.0,
        leaping: bool = False,
        leap_phase: float = 0.0,
        grooming_role: str = "",
        calling_kind: str = "",
        sleeping: bool = False,
        perched: bool = False,
        behavior_hint: BehaviorState | str | None = None,
        dt: float = 0.06,
    ) -> dict[str, np.ndarray]:
        dt = max(1e-3, min(0.25, float(dt)))
        speed = math.hypot(float(fwd_speed), float(strafe_speed))
        speed_norm = max(0.0, min(1.0, speed / 0.32))

        behavior = _select_behavior_state(
            behavior_hint=behavior_hint,
            speed=speed,
            in_bush=in_bush,
            at_pet_door=at_pet_door,
            climbing=climbing,
            leaping=leaping,
            eating=eating,
            drinking=drinking,
            grooming_role=grooming_role,
            calling_kind=calling_kind,
            sleeping=sleeping,
        )
        self.state.behavior = behavior
        self.state.social_call = calling_kind if behavior == BehaviorState.VOCAL_CONTACT_CALL else ""
        self.state.groom_role = grooming_role if behavior == BehaviorState.SOCIAL_GROOM else ""

        # Advance gait & breathing CPGs
        if behavior == BehaviorState.BOUND_GALLOP:
            freq_hz = 3.8 + 1.4 * speed_norm
            duty = 0.42
            phases = self.HALF_BOUND_PHASES
        elif behavior == BehaviorState.VERTICAL_CLIMB:
            freq_hz = 2.2 + 1.6 * speed_norm
            duty = 0.55
            phases = self.DSDC_PHASES
        elif behavior == BehaviorState.LOW_CRAWL_PETDOOR:
            freq_hz = 1.4 + 1.4 * speed_norm
            duty = 0.72
            phases = self.DSDC_PHASES
        else:
            freq_hz = 1.8 + 1.8 * speed_norm
            duty = self.DUTY_CYCLE
            phases = self.DSDC_PHASES

        self.state.gait_phase = (self.state.gait_phase + freq_hz * dt) % 1.0
        breath_hz = 0.22 if behavior == BehaviorState.CURLED_SLEEP else 0.40
        self.state.breath_phase = (self.state.breath_phase + breath_hz * dt) % 1.0
        self._cock_timer += dt
        gp = self.state.gait_phase
        breath = math.sin(2.0 * math.pi * self.state.breath_phase)

        # Smoothly blend base posture target (tau ~ 0.16 s, zero popping!)
        tgt = _posture_for(
            behavior,
            climb_pitch_rad=climb_pitch_rad,
            grooming_role=grooming_role,
            calling_kind=calling_kind,
            perched=perched,
        )
        t_vec = np.array(
            [
                tgt.pelvis_rx, tgt.spine1_rx, tgt.spine2_rx, tgt.chest_rx,
                tgt.neck_rx, tgt.head_rx, tgt.thigh_rx, tgt.shin_rx, tgt.foot_rx,
                tgt.uarm_rx, tgt.uarm_rz, tgt.farm_rx, tgt.hand_rx,
                tgt.pelvis_dz, tgt.eye_local[0], tgt.eye_local[1],
            ],
            dtype=np.float32,
        )
        alpha = min(1.0, dt / 0.14) if behavior != BehaviorState.LEAP_HOP else min(1.0, dt / 0.07)
        self.state._blend = self.state._blend + alpha * (t_vec - self.state._blend)
        b = self.state._blend

        # Head tracking, lateral head-cocking (rz!) & stereo vergence
        self.state.head_yaw = max(-0.85, min(0.85, self.state.head_yaw * 0.84 + float(head_dyaw) * 0.85))
        self.state.head_pitch = max(-0.55, min(0.55, self.state.head_pitch * 0.84 + float(head_pitch) * 0.18))
        cock_tgt = 0.0
        if behavior in (BehaviorState.ALERT_PERCH, BehaviorState.QUADRUPED_WALK):
            cock_wave = math.sin(self._cock_timer * 0.9 + self._phase_offset * 6.28)
            if abs(cock_wave) > 0.72:
                cock_tgt = 0.24 * math.copysign(1.0, cock_wave)
        self.state.head_cock += (cock_tgt - self.state.head_cock) * min(1.0, 5.0 * dt)
        self.state.vergence_rad = compute_vergence_rad(z_fix_m)

        # Grasp curl & jaw articulation (jaw opens with -rx!)
        if behavior == BehaviorState.FORAGE_EAT:
            grasp_tgt = 0.88
            jaw_tgt = 0.24 + 0.16 * abs(math.sin(gp * 3.0 * math.pi))
        elif behavior == BehaviorState.VERTICAL_CLIMB:
            grasp_tgt = 0.78
            jaw_tgt = 0.04 * arousal_ne
        elif behavior == BehaviorState.DRINK_LAP:
            grasp_tgt = 0.18
            jaw_tgt = 0.14 * abs(math.sin(gp * 6.0 * math.pi))
        elif behavior == BehaviorState.VOCAL_CONTACT_CALL:
            grasp_tgt = 0.22
            if calling_kind == "trill":
                jaw_tgt = 0.10 * (0.5 + 0.5 * math.sin(self._cock_timer * 16.0 * math.pi))
            else:
                jaw_tgt = 0.30 * (0.5 + 0.5 * math.sin(self._cock_timer * 4.5 * math.pi))
        elif behavior == BehaviorState.SOCIAL_GROOM:
            grasp_tgt = 0.48 if grooming_role != "recipient" else 0.15
            jaw_tgt = 0.03
        elif behavior == BehaviorState.CURLED_SLEEP:
            grasp_tgt = 0.55
            jaw_tgt = 0.0
        else:
            grasp_tgt = 0.18 + 0.12 * speed_norm
            jaw_tgt = 0.04 * arousal_ne

        self.state.grasp_curl += (grasp_tgt - self.state.grasp_curl) * min(1.0, 8.0 * dt)
        self.state.jaw_open += (jaw_tgt - self.state.jaw_open) * min(1.0, 12.0 * dt)

        # Dynamic sagittal spine flexion-extension for bounding gallop & leap!
        spine_pump = 0.0
        pelvis_bob = 0.0
        if behavior == BehaviorState.BOUND_GALLOP:
            spine_pump = 0.22 * math.sin(2.0 * math.pi * gp)
            pelvis_bob = 0.022 * max(0.0, math.sin(2.0 * math.pi * gp))
        elif behavior == BehaviorState.LEAP_HOP:
            spine_pump = -0.18 * math.sin(math.pi * max(0.0, min(1.0, leap_phase)))
        elif behavior == BehaviorState.QUADRUPED_WALK:
            pelvis_bob = 0.011 * speed_norm * abs(math.sin(2.0 * math.pi * gp))

        self.state.pelvis_dz = float(b[13]) + pelvis_bob
        self.state.eye_local_xyz = (0.0, float(b[14]), float(b[15]))

        deltas: dict[str, np.ndarray] = {bn.name: _quat_identity() for bn in MARMOSET_BONES}

        # Active swing amplitude by state
        if behavior in (BehaviorState.QUADRUPED_WALK, BehaviorState.BOUND_GALLOP, BehaviorState.LOW_CRAWL_PETDOOR):
            walk_sn = max(0.45, speed_norm) if behavior == BehaviorState.LOW_CRAWL_PETDOOR else speed_norm
        elif behavior == BehaviorState.VERTICAL_CLIMB:
            walk_sn = max(0.60, speed_norm)
        else:
            walk_sn = 0.0

        # Pelvis & Spine (axial yaw = ry, roll = rz, forward pitch = -rx!)
        gait_lat = 0.15 * walk_sn * math.sin(2.0 * math.pi * gp) if behavior != BehaviorState.CURLED_SLEEP else 0.0
        pelvis_yaw = gait_lat
        pelvis_roll = 0.12 if behavior == BehaviorState.CURLED_SLEEP else 0.06 * gait_lat
        deltas["pelvis"] = quat_from_euler_xyz(float(b[0]) + 0.35 * spine_pump, pelvis_yaw, pelvis_roll)
        deltas["spine_01"] = quat_from_euler_xyz(float(b[1]) + spine_pump + 0.02 * breath, -0.35 * pelvis_yaw, 0.06 if behavior == BehaviorState.CURLED_SLEEP else -0.04 * pelvis_roll)
        deltas["spine_02"] = quat_from_euler_xyz(float(b[2]) + spine_pump + 0.02 * breath, -0.35 * pelvis_yaw, 0.06 if behavior == BehaviorState.CURLED_SLEEP else 0.0)
        deltas["chest"] = quat_from_euler_xyz(float(b[3]) + 0.5 * spine_pump + 0.025 * breath, -0.35 * pelvis_yaw, -0.03 * pelvis_roll)

        # Hindlimbs (LH, RH)
        for key, hip_name, knee_name, foot_name, toe_name in (
            ("LH", "thigh_L", "shin_L", "foot_L", "toes_L"),
            ("RH", "thigh_R", "shin_R", "foot_R", "toes_R"),
        ):
            stride, lift = self._limb_swing_lift(gp + phases[key], walk_sn, duty=duty)
            lift_n = lift / 0.048
            hip_swing = 1.55 * math.atan2(stride, 0.13) + 0.28 * lift_n
            knee_flex = -0.18 * walk_sn - 0.68 * lift_n
            hip_abd = (0.30 if hip_name.endswith("_L") else -0.30) if behavior == BehaviorState.VERTICAL_CLIMB else 0.0
            deltas[hip_name] = quat_from_euler_xyz(float(b[6]) + hip_swing, 0.0, hip_abd)
            deltas[knee_name] = quat_from_axis_angle((1.0, 0.0, 0.0), float(b[7]) + knee_flex)
            deltas[foot_name] = quat_from_axis_angle((1.0, 0.0, 0.0), _clamp_rom_rad(foot_name, float(b[8]) - 0.5 * (hip_swing + knee_flex)))
            toe_ang = 0.65 if behavior == BehaviorState.VERTICAL_CLIMB else (0.18 * lift_n if walk_sn > 0.05 else 0.0)
            deltas[toe_name] = quat_from_axis_angle((1.0, 0.0, 0.0), _clamp_rom_rad(toe_name, toe_ang))

        # Forelimbs (LF, RF) + innate door-push / grooming / eating overlays
        for side, key, clav_name, uarm_name, farm_name, hand_name, thumb_name, fing_name in (
            ("L", "LF", "clavicle_L", "upperarm_L", "forearm_L", "hand_L", "thumb_L", "fingers_L"),
            ("R", "RF", "clavicle_R", "upperarm_R", "forearm_R", "hand_R", "thumb_R", "fingers_R"),
        ):
            sign = 1.0 if side == "L" else -1.0
            stride, lift = self._limb_swing_lift(gp + phases[key], walk_sn, duty=duty)
            lift_n = lift / 0.048
            sh_add = 1.55 * math.atan2(stride, 0.115) + 0.22 * lift_n
            el_add = 0.55 * lift_n

            if at_pet_door and behavior == BehaviorState.LOW_CRAWL_PETDOOR:
                # Alternating forehand push against hinged PetDoorFlap!
                push_wave = max(0.0, math.sin(2.0 * math.pi * gp + (0.0 if side == "L" else math.pi)))
                sh_add = 0.62 * push_wave
                el_add = -0.26 * push_wave
            elif behavior == BehaviorState.SOCIAL_GROOM and grooming_role != "recipient":
                groom_wave = math.sin(self._cock_timer * 6.5 + (0.0 if side == "L" else math.pi))
                sh_add = 0.16 * groom_wave
                el_add = 0.24 * groom_wave
            elif behavior == BehaviorState.FORAGE_EAT:
                sh_add = 0.06 * math.sin(gp * 3.0 * math.pi)
                el_add = 0.08 * math.sin(gp * 3.0 * math.pi)

            deltas[clav_name] = quat_from_axis_angle(
                (0.0, 0.0, 1.0),
                _clamp_rom_rad(clav_name, sign * 0.05 * walk_sn * math.sin(2.0 * math.pi * (gp + phases[key]))),
            )
            deltas[uarm_name] = quat_from_euler_xyz(float(b[9]) + sh_add, 0.0, sign * float(b[10]))
            deltas[farm_name] = quat_from_axis_angle((1.0, 0.0, 0.0), float(b[11]) + el_add)
            deltas[hand_name] = quat_from_axis_angle((1.0, 0.0, 0.0), float(b[12]) + 0.10 * self.state.grasp_curl)
            deltas[thumb_name] = quat_from_axis_angle((0.0, 1.0, 0.0), _clamp_rom_rad(thumb_name, sign * 0.55 * self.state.grasp_curl))
            deltas[fing_name] = quat_from_axis_angle((1.0, 0.0, 0.0), _clamp_rom_rad(fing_name, 0.85 * self.state.grasp_curl))

        # Drink vigilance: brief periodic head-lift scan every ~1.2 s while drinking!
        drink_lift = 0.0
        if behavior == BehaviorState.DRINK_LAP and math.sin(self._cock_timer * 2.6) > 0.72:
            drink_lift = 0.42

        # Neck & Head (axial yaw = ry, lateral head-cock = rz, pitch = rx!)
        deltas["neck"] = quat_from_euler_xyz(
            float(b[4]) + 0.45 * self.state.head_pitch + 0.45 * drink_lift,
            0.45 * self.state.head_yaw,
            0.45 * self.state.head_cock,
        )
        deltas["head"] = quat_from_euler_xyz(
            float(b[5]) + 0.55 * self.state.head_pitch + 0.55 * drink_lift,
            0.55 * self.state.head_yaw,
            0.55 * self.state.head_cock + 0.03 * breath,
        )

        # Eyes (bind_Y=+Y, bind_Z=+Z so Z rotation is correct horizontal vergence!)
        v = self.state.vergence_rad
        deltas["eye_L"] = quat_from_axis_angle((0.0, 0.0, 1.0), -v)
        deltas["eye_R"] = quat_from_axis_angle((0.0, 0.0, 1.0), +v)
        # Jaw opens DOWNWARD with NEGATIVE rx!
        deltas["jaw"] = quat_from_axis_angle((1.0, 0.0, 0.0), -max(0.0, min(0.62, self.state.jaw_open)))

        # Ear-tuft arousal flair (wide during phee call / high NE, tucked when resting/groomed)
        if behavior == BehaviorState.VOCAL_CONTACT_CALL and calling_kind != "trill":
            ear_flair = 0.30
        elif behavior in (BehaviorState.CURLED_SLEEP,) or grooming_role == "recipient":
            ear_flair = 0.02
        else:
            ear_flair = 0.06 + 0.22 * max(0.0, min(1.0, arousal_ne))
        deltas["ear_L"] = quat_from_axis_angle((0.0, 0.0, 1.0), _clamp_rom_rad("ear_L", -ear_flair))
        deltas["ear_R"] = quat_from_axis_angle((0.0, 0.0, 1.0), _clamp_rom_rad("ear_R", +ear_flair))
        deltas["tuft_L"] = quat_from_axis_angle((0.0, 1.0, 0.0), _clamp_rom_rad("tuft_L", -ear_flair * 0.8))
        deltas["tuft_R"] = quat_from_axis_angle((0.0, 1.0, 0.0), _clamp_rom_rad("tuft_R", +ear_flair * 0.8))

        # 7-Segment Coupled Damped Spring-Wave Non-Prehensile Tail ODE (with tail_04 180° flip fix!)
        k_stiff = 26.0
        c_damp = 6.8
        yaw_turn = max(-0.42, min(0.42, -1.4 * float(body_dyaw)))
        for seg in range(7):
            # seg_sign compensates Blender's 180° bone-roll flip ONLY on tail_04 (seg index 3)!
            seg_sign = -1.0 if seg == 3 else 1.0
            if behavior == BehaviorState.VERTICAL_CLIMB:
                target_y = 0.0
                target_p = tgt.tail_pitch_base[seg]
            elif behavior == BehaviorState.CURLED_SLEEP:
                target_y = tgt.tail_yaw_coil
                target_p = tgt.tail_pitch_base[seg]
            elif behavior == BehaviorState.BOUND_GALLOP:
                # Counterbalance pendulum pitching out of phase with sagittal spine pump
                target_y = yaw_turn * (0.9 - 0.06 * seg)
                target_p = tgt.tail_pitch_base[seg] - 0.22 * math.sin(2.0 * math.pi * gp - seg * 0.35)
            elif behavior == BehaviorState.LEAP_HOP:
                target_y = yaw_turn * 0.5
                target_p = tgt.tail_pitch_base[seg] + 0.28 * (0.5 - leap_phase)
            else:
                wave_amp = 0.14 if behavior == BehaviorState.QUADRUPED_WALK else 0.07
                target_y = yaw_turn * (0.92 - 0.04 * seg) + wave_amp * math.sin(2.0 * math.pi * gp - seg * 0.55) * (0.35 + 0.65 * max(speed_norm, 0.25))
                target_p = tgt.tail_pitch_base[seg] + 0.04 * math.sin(2.0 * math.pi * self.state.breath_phase - seg * 0.4)

            sub_steps = 2
            h = dt / sub_steps
            y, vy = float(self.state.tail_yaw[seg]), float(self.state.tail_yaw_vel[seg])
            p, vp = float(self.state.tail_pitch[seg]), float(self.state.tail_pitch_vel[seg])
            for _ in range(sub_steps):
                vy += (k_stiff * (target_y - y) - c_damp * vy) * h
                y = max(-0.85, min(0.85, y + vy * h))
                vp += (k_stiff * (target_p - p) - c_damp * vp) * h
                p = max(-0.90, min(0.90, p + vp * h))
            self.state.tail_yaw[seg] = y
            self.state.tail_yaw_vel[seg] = vy
            self.state.tail_pitch[seg] = p
            self.state.tail_pitch_vel[seg] = vp
            deltas[f"tail_0{seg + 1}"] = quat_from_euler_xyz(seg_sign * p, 0.0, seg_sign * y)

        return deltas

    def step_state_only(
        self,
        *,
        fwd_speed: float = 0.0,
        strafe_speed: float = 0.0,
        head_dyaw: float = 0.0,
        head_pitch: float = 0.0,
        z_fix_m: float = 1.2,
        eating: bool = False,
        drinking: bool = False,
        in_bush: bool = False,
        at_pet_door: bool = False,
        climbing: bool = False,
        leaping: bool = False,
        grooming_role: str = "",
        calling_kind: str = "",
        sleeping: bool = False,
        behavior_hint: BehaviorState | str | None = None,
        dt: float = 0.06,
    ) -> BehaviorState:
        """Lightweight behavioral/gaze state update when authored USD clips own bone poses."""
        dt = max(1e-3, min(0.25, float(dt)))
        speed = math.hypot(float(fwd_speed), float(strafe_speed))
        behavior = _select_behavior_state(
            behavior_hint=behavior_hint,
            speed=speed,
            in_bush=in_bush,
            at_pet_door=at_pet_door,
            climbing=climbing,
            leaping=leaping,
            eating=eating,
            drinking=drinking,
            grooming_role=grooming_role,
            calling_kind=calling_kind,
            sleeping=sleeping,
        )
        self.state.behavior = behavior
        self.state.social_call = calling_kind if behavior == BehaviorState.VOCAL_CONTACT_CALL else ""
        self.state.groom_role = grooming_role if behavior == BehaviorState.SOCIAL_GROOM else ""
        self._cock_timer += dt
        self.state.head_yaw = max(-0.85, min(0.85, self.state.head_yaw * 0.84 + float(head_dyaw) * 0.85))
        self.state.head_pitch = max(-0.55, min(0.55, self.state.head_pitch * 0.84 + float(head_pitch) * 0.18))
        cock_tgt = 0.0
        if behavior in (BehaviorState.ALERT_PERCH, BehaviorState.QUADRUPED_WALK):
            cock_wave = math.sin(self._cock_timer * 0.9 + self._phase_offset * 6.28)
            if abs(cock_wave) > 0.72:
                cock_tgt = 0.24 * math.copysign(1.0, cock_wave)
        self.state.head_cock += (cock_tgt - self.state.head_cock) * min(1.0, 5.0 * dt)
        self.state.vergence_rad = compute_vergence_rad(z_fix_m)
        return behavior
