"""Hierarchical 3-layer Primate Motor Controller for the 40-bone canonical Marmoset.

Pure Python + NumPy (zero Blender/USD dependency) operating on `rigs.skeleton_schema`:
  - Layer 1: Primate Diagonal-Sequence Diagonal-Couplet (DSDC) CPG
             (`LH=0.0, RF=0.25, RH=0.50, LF=0.75`, 0.65 stance duty cycle,
             speed-adaptive frequency, spinal counter-torsion, pelvis bob).
  - Layer 2: Closed-form analytical law-of-cosines 2-bone IK + opposable grasp curl,
             clamped cleanly to each `BoneSpec.rom_deg`.
  - Layer 3: Metric stereo eye-vergence (`theta = atan(0.036 / (2 * Z_fix))`),
             ear-tuft arousal flair (`NE`), jaw pulse, and 7-segment coupled
             damped spring-wave tail ODE responding to gait & turning.

Quaternion convention throughout this module: `(w, x, y, z)` unit quaternions.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Tuple

import numpy as np

from rigs.skeleton_schema import BoneSpec, MARMOSET_BONES, validate_skeleton

_MARMOSET_BY_NAME: dict[str, BoneSpec] = validate_skeleton(MARMOSET_BONES)
_INTERPUPILLARY_M = 0.036  # eye_L (-0.018) to eye_R (+0.018)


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
    """Closed-form analytical law-of-cosines 2-bone IK in the (root->target, bend_hint) plane.

    Returns `(upper_pitch_rad, knee_elbow_rad, achieved_end_xyz)`.
    `achieved_end_xyz` lies exact distance `min(max(d, |l1-l2|), l1+l2)` along the target ray.
    """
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
    # Build orthonormal bend plane using bend_hint projected orthogonal to dir_v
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

    # Elbow/knee joint position and end-effector position
    elbow = r + l1 * (cos_a * dir_v + sin_a * bend_ortho)
    rem_dir = (r + d * dir_v) - elbow
    rem_n = float(np.linalg.norm(rem_dir))
    achieved = elbow + (rem_dir / max(rem_n, 1e-9)) * l2

    # Signed pitch angles relative to vertical (-Z) downward reference
    upper_pitch = math.atan2(float(elbow[1] - r[1]), float(-(elbow[2] - r[2])))
    knee_flex = math.pi - math.acos(cos_b)  # 0=straight, >0=bent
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


@dataclass
class PrimateMotorState:
    gait_phase: float = 0.0
    breath_phase: float = 0.0
    tail_yaw: np.ndarray = field(default_factory=lambda: np.zeros(7, dtype=np.float32))
    tail_yaw_vel: np.ndarray = field(default_factory=lambda: np.zeros(7, dtype=np.float32))
    tail_pitch: np.ndarray = field(default_factory=lambda: np.zeros(7, dtype=np.float32))
    tail_pitch_vel: np.ndarray = field(default_factory=lambda: np.zeros(7, dtype=np.float32))
    grasp_curl: float = 0.0
    jaw_open: float = 0.0
    head_yaw: float = 0.0
    head_pitch: float = 0.0
    vergence_rad: float = 0.03


class PrimateMotorController:
    """Generates exact 40-bone local delta quaternions `(w, x, y, z)` every simulation tick."""

    # Authentic primate diagonal-sequence diagonal-couplet (DSDC) phase offsets
    DSDC_PHASES: Dict[str, float] = {
        "LH": 0.00,
        "RF": 0.25,
        "RH": 0.50,
        "LF": 0.75,
    }
    DUTY_CYCLE = 0.65

    def __init__(self, phase_offset: float = 0.0) -> None:
        self.state = PrimateMotorState(gait_phase=float(phase_offset) % 1.0)
        self._l_thigh = float(np.linalg.norm(np.array(_MARMOSET_BY_NAME["thigh_L"].tail) - np.array(_MARMOSET_BY_NAME["thigh_L"].head)))
        self._l_shin = float(np.linalg.norm(np.array(_MARMOSET_BY_NAME["shin_L"].tail) - np.array(_MARMOSET_BY_NAME["shin_L"].head)))
        self._l_uarm = float(np.linalg.norm(np.array(_MARMOSET_BY_NAME["upperarm_L"].tail) - np.array(_MARMOSET_BY_NAME["upperarm_L"].head)))
        self._l_farm = float(np.linalg.norm(np.array(_MARMOSET_BY_NAME["forearm_L"].tail) - np.array(_MARMOSET_BY_NAME["forearm_L"].head)))

    def _limb_swing_lift(self, phase: float, speed_norm: float) -> tuple[float, float]:
        p = phase % 1.0
        if p < self.DUTY_CYCLE:
            # Stance: foot sweeps cleanly back across ground
            s = p / self.DUTY_CYCLE
            stride = (0.5 - s) * 0.052 * speed_norm
            lift = 0.0
        else:
            # Swing: foot lifts & arcs forward
            s = (p - self.DUTY_CYCLE) / (1.0 - self.DUTY_CYCLE)
            stride = (-0.5 + s) * 0.052 * speed_norm
            lift = math.sin(s * math.pi) * 0.036 * speed_norm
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
        dt: float = 0.06,
    ) -> dict[str, np.ndarray]:
        dt = max(1e-3, min(0.25, float(dt)))
        speed = math.hypot(float(fwd_speed), float(strafe_speed))
        speed_norm = max(0.0, min(1.0, speed / 0.55))

        # Layer 1: Advance CPG & gentle idle breathing
        freq_hz = 1.6 + 2.4 * speed_norm
        self.state.gait_phase = (self.state.gait_phase + freq_hz * dt) % 1.0
        self.state.breath_phase = (self.state.breath_phase + 0.38 * dt) % 1.0
        breath = math.sin(2.0 * math.pi * self.state.breath_phase)
        gp = self.state.gait_phase

        # Head tracking & stereo vergence
        self.state.head_yaw = max(-0.85, min(0.85, self.state.head_yaw * 0.86 + float(head_dyaw) * 0.85))
        self.state.head_pitch = max(-0.55, min(0.55, self.state.head_pitch * 0.85 + float(head_pitch) * 0.15))
        self.state.vergence_rad = compute_vergence_rad(z_fix_m)

        # Grasp curl & jaw articulation
        grasp_tgt = 0.85 if eating else (0.18 + 0.10 * speed_norm)
        self.state.grasp_curl += (grasp_tgt - self.state.grasp_curl) * min(1.0, 8.0 * dt)
        jaw_tgt = (0.30 + 0.22 * math.sin(gp * 4.0 * math.pi)) if eating else 0.04 * arousal_ne
        self.state.jaw_open += (jaw_tgt - self.state.jaw_open) * min(1.0, 10.0 * dt)

        deltas: dict[str, np.ndarray] = {b.name: _quat_identity() for b in MARMOSET_BONES}

        # Pelvis subtle sway/bob & spine counter-torsion
        pelvis_roll = 0.09 * speed_norm * math.sin(2.0 * math.pi * gp)
        pelvis_yaw = 0.11 * speed_norm * math.sin(2.0 * math.pi * gp)
        deltas["pelvis"] = quat_from_euler_xyz(0.06 * speed_norm, pelvis_roll, pelvis_yaw)
        deltas["spine_01"] = quat_from_euler_xyz(0.05 * speed_norm + 0.02 * breath, -0.04 * pelvis_roll, -0.35 * pelvis_yaw)
        deltas["spine_02"] = quat_from_euler_xyz(0.04 * speed_norm + 0.025 * breath, 0.0, -0.35 * pelvis_yaw)
        deltas["chest"] = quat_from_euler_xyz(0.03 * breath, -0.03 * pelvis_roll, -0.35 * pelvis_yaw)

        # Layer 2: Analytical 2-bone IK for Hindlegs (LH, RH) & Forearms (LF, RF)
        # Right-hand rule around +X (character facing +Y): +rx swings -Z limb FORWARD (+Y), -rx swings BACKWARD (-Y).
        for side, key, hip_name, knee_name, foot_name, toe_name in (
            ("L", "LH", "thigh_L", "shin_L", "foot_L", "toes_L"),
            ("R", "RH", "thigh_R", "shin_R", "foot_R", "toes_R"),
        ):
            stride, lift = self._limb_swing_lift(gp + self.DSDC_PHASES[key], speed_norm)
            hip_ang = max(-0.48, min(0.48, math.atan2(stride, 0.135) + 0.18 * (lift / 0.036)))
            knee_ang = -max(0.0, min(0.75, 0.12 * speed_norm + 0.62 * (lift / 0.036)))
            deltas[hip_name] = quat_from_axis_angle((1.0, 0.0, 0.0), _clamp_rom_rad(hip_name, hip_ang))
            deltas[knee_name] = quat_from_axis_angle((1.0, 0.0, 0.0), knee_ang)
            deltas[foot_name] = quat_from_axis_angle((1.0, 0.0, 0.0), _clamp_rom_rad(foot_name, -0.5 * (hip_ang + knee_ang)))
            deltas[toe_name] = quat_from_axis_angle((1.0, 0.0, 0.0), _clamp_rom_rad(toe_name, 0.18 * (lift / 0.036) if speed_norm > 0.05 else 0.0))

        for side, key, clav_name, uarm_name, farm_name, hand_name, thumb_name, fing_name in (
            ("L", "LF", "clavicle_L", "upperarm_L", "forearm_L", "hand_L", "thumb_L", "fingers_L"),
            ("R", "RF", "clavicle_R", "upperarm_R", "forearm_R", "hand_R", "thumb_R", "fingers_R"),
        ):
            stride, lift = self._limb_swing_lift(gp + self.DSDC_PHASES[key], speed_norm)
            reach_fwd = 0.032 if eating else stride
            sh_ang = max(-0.55, min(0.65, math.atan2(reach_fwd, 0.115) + (0.35 if eating else 0.0)))
            el_ang = max(0.0, min(0.85, (0.55 if eating else 0.22 * speed_norm) + 0.35 * (lift / 0.036)))
            sign = 1.0 if side == "L" else -1.0
            deltas[clav_name] = quat_from_axis_angle((0.0, 0.0, 1.0), _clamp_rom_rad(clav_name, sign * 0.05 * speed_norm * math.sin(2.0 * math.pi * (gp + self.DSDC_PHASES[key]))))
            deltas[uarm_name] = quat_from_axis_angle((1.0, 0.0, 0.0), _clamp_rom_rad(uarm_name, sh_ang))
            deltas[farm_name] = quat_from_axis_angle((1.0, 0.0, 0.0), el_ang)
            deltas[hand_name] = quat_from_axis_angle((1.0, 0.0, 0.0), _clamp_rom_rad(hand_name, 0.15 * self.state.grasp_curl))
            deltas[thumb_name] = quat_from_axis_angle((0.0, 1.0, 0.0), _clamp_rom_rad(thumb_name, sign * 0.55 * self.state.grasp_curl))
            deltas[fing_name] = quat_from_axis_angle((1.0, 0.0, 0.0), _clamp_rom_rad(fing_name, 0.85 * self.state.grasp_curl))

        # Layer 3: Neck, Head, Metric Stereo Vergence, Ear Tufts & Jaw
        deltas["neck"] = quat_from_euler_xyz(0.45 * self.state.head_pitch, 0.0, 0.45 * self.state.head_yaw)
        deltas["head"] = quat_from_euler_xyz(0.55 * self.state.head_pitch, 0.04 * breath, 0.55 * self.state.head_yaw)
        v = self.state.vergence_rad
        deltas["eye_L"] = quat_from_axis_angle((0.0, 0.0, 1.0), -v)  # turns slightly right (+X)
        deltas["eye_R"] = quat_from_axis_angle((0.0, 0.0, 1.0), +v)  # turns slightly left (-X)
        deltas["jaw"] = quat_from_axis_angle((1.0, 0.0, 0.0), _clamp_rom_rad("jaw", self.state.jaw_open))
        ear_flair = 0.06 + 0.22 * max(0.0, min(1.0, arousal_ne))
        deltas["ear_L"] = quat_from_axis_angle((0.0, 0.0, 1.0), _clamp_rom_rad("ear_L", -ear_flair))
        deltas["ear_R"] = quat_from_axis_angle((0.0, 0.0, 1.0), _clamp_rom_rad("ear_R", +ear_flair))
        deltas["tuft_L"] = quat_from_axis_angle((0.0, 1.0, 0.0), _clamp_rom_rad("tuft_L", -ear_flair * 0.8))
        deltas["tuft_R"] = quat_from_axis_angle((0.0, 1.0, 0.0), _clamp_rom_rad("tuft_R", +ear_flair * 0.8))

        # Layer 3: 7-Segment Coupled Damped Spring-Wave Tail ODE
        k_stiff = 26.0
        c_damp = 6.8
        yaw_drive = max(-0.55, min(0.55, -1.6 * float(body_dyaw) + 0.22 * speed_norm * math.sin(2.0 * math.pi * gp)))
        pitch_drive = 0.14 * speed_norm * math.cos(2.0 * math.pi * gp) + 0.05 * breath
        for seg in range(7):
            prev_y = yaw_drive if seg == 0 else float(self.state.tail_yaw[seg - 1])
            prev_p = pitch_drive if seg == 0 else float(self.state.tail_pitch[seg - 1])
            target_y = prev_y * (0.94 - 0.02 * seg) + 0.08 * math.sin(2.0 * math.pi * gp - seg * 0.55) * (0.25 + 0.75 * speed_norm)
            target_p = prev_p * 0.90 + 0.04 * math.sin(2.0 * math.pi * self.state.breath_phase - seg * 0.4)
            # Semi-implicit Euler integration (stable for dt <= 0.15)
            sub_steps = 2
            h = dt / sub_steps
            y, vy = float(self.state.tail_yaw[seg]), float(self.state.tail_yaw_vel[seg])
            p, vp = float(self.state.tail_pitch[seg]), float(self.state.tail_pitch_vel[seg])
            for _ in range(sub_steps):
                vy += (k_stiff * (target_y - y) - c_damp * vy) * h
                y = max(-0.65, min(0.65, y + vy * h))
                vp += (k_stiff * (target_p - p) - c_damp * vp) * h
                p = max(-0.55, min(0.55, p + vp * h))
            self.state.tail_yaw[seg] = y
            self.state.tail_yaw_vel[seg] = vy
            self.state.tail_pitch[seg] = p
            self.state.tail_pitch_vel[seg] = vp
            deltas[f"tail_0{seg + 1}"] = quat_from_euler_xyz(p, 0.0, y)

        return deltas
