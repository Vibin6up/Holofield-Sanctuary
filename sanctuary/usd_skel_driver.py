"""Live OpenUSD `UsdSkel.Animation` & sanctuary locomotion driver (Stage S4).

Binds a live `UsdSkel.Animation` onto each marmoset skeleton in the stage, composes
`q_final = q_rest * q_delta` (preserving exact `t_rest` and `s_rest` so meshes
never collapse), integrates locomotion across terrain/cabin/pet-door/stream/trees,
swings the hinged pet-flap door open when a marmoset passes through, tracks
harvestable fruit consumption + 45 s regrowth, and keeps all 8 stereo eye cameras
aligned with each marmoset's live head yaw/pitch and stereo vergence.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdSkel, Vt

from sanctuary.primate_motor import quat_mul
from sanctuary.scene_builder import _stream_x, _terrain_height

TROOP_INITIAL: Tuple[Tuple[str, Tuple[float, float, float], float], ...] = (
    ("momo", (-0.85, 0.25, 0.08), -85.0),
    ("pip", (0.45, -0.35, 0.00), 15.0),
    ("kiki", (1.25, 0.85, 0.00), 155.0),
    ("luna", (-2.65, -0.25, 0.04), 100.0),
)

TREE_TRUNKS: Tuple[Tuple[float, float, float], ...] = (
    (1.3, 3.3, 0.36),
    (-0.4, -4.1, 0.34),
    (5.2, -2.7, 0.32),
)


@dataclass
class AgentKinematics:
    name: str
    x: float
    y: float
    z: float
    yaw_rad: float
    head_yaw: float = 0.0
    head_pitch: float = 0.0
    vergence_rad: float = 0.03
    vel_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)
    bumped: bool = False
    eating_timer: float = 0.0
    reward_pending: float = 0.0
    distance_m: float = 0.0
    fruits_eaten: int = 0
    drinks: int = 0
    max_joint_deg: float = 0.0


@dataclass
class _SkelHandle:
    skel_prim: Usd.Prim
    anim: UsdSkel.Animation
    joints: list[str]
    joint_basenames: list[str]
    rest_t: list[Gf.Vec3f]
    rest_q: list[Gf.Quatf]
    rest_s: list[Gf.Vec3h]


def _gf_quat_mul(q1: Gf.Quatf, q2: Gf.Quatf) -> Gf.Quatf:
    r1 = np.array([q1.GetReal(), *q1.GetImaginary()], dtype=np.float32)
    r2 = np.array([q2[0], q2[1], q2[2], q2[3]] if not isinstance(q2, Gf.Quatf) else [q2.GetReal(), *q2.GetImaginary()], dtype=np.float32)
    out = quat_mul(r1, r2)
    return Gf.Quatf(float(out[0]), float(out[1]), float(out[2]), float(out[3]))


def _look_quat_local(yaw: float, pitch: float) -> Gf.Quatf:
    """USD camera facing local +Y rotated by (yaw around Z, pitch around X)."""
    fwd = Gf.Vec3d(-math.sin(yaw) * math.cos(pitch), math.cos(yaw) * math.cos(pitch), math.sin(pitch)).GetNormalized()
    up_ref = Gf.Vec3d(0.0, 0.0, 1.0)
    right = (fwd ^ up_ref).GetNormalized()
    up = (right ^ fwd).GetNormalized()
    m = Gf.Matrix4d(
        right[0], right[1], right[2], 0.0,
        up[0], up[1], up[2], 0.0,
        -fwd[0], -fwd[1], -fwd[2], 0.0,
        0.0, 0.0, 0.0, 1.0,
    )
    q = m.ExtractRotationQuat()
    return Gf.Quatf(float(q.GetReal()), *(float(c) for c in q.GetImaginary()))


class UsdSkelTroopDriver:
    """Updates 40-bone `UsdSkel.Animation`, world poses, pet door, fruits & eye cameras."""

    def __init__(self, stage: Usd.Stage) -> None:
        self.stage = stage
        self.agents: Dict[str, AgentKinematics] = {}
        self._skels: Dict[str, _SkelHandle] = {}
        self._roots: Dict[str, tuple[UsdGeom.XformOp, UsdGeom.XformOp]] = {}
        self._eye_cams: Dict[str, tuple[UsdGeom.XformOp, UsdGeom.XformOp, UsdGeom.XformOp, UsdGeom.XformOp]] = {}
        self._fruits: list[dict] = []
        self._door_angle_deg: float = 0.0
        self._door_prim = stage.GetPrimAtPath("/World/Cabin/PetDoorFlap")
        self._door_rot_op: Optional[UsdGeom.XformOp] = None

        for name, (x, y, z), yaw_deg in TROOP_INITIAL:
            self.agents[name] = AgentKinematics(
                name=name, x=float(x), y=float(y), z=float(z), yaw_rad=math.radians(yaw_deg)
            )
            root_prim = stage.GetPrimAtPath(f"/World/Troop/{name}")
            if root_prim.IsValid():
                xf = UsdGeom.Xformable(root_prim)
                ops = xf.GetOrderedXformOps()
                t_op = ops[0] if len(ops) >= 1 else xf.AddTranslateOp()
                r_op = ops[1] if len(ops) >= 2 else xf.AddRotateZOp()
                self._roots[name] = (t_op, r_op)

            # Bind LiveAnim UsdSkel.Animation preserving exact rest transforms
            skel_path = f"/World/Troop/{name}/MarmosetArmature/MarmosetArmature"
            skel_prim = stage.GetPrimAtPath(skel_path)
            if skel_prim.IsValid() and skel_prim.IsA(UsdSkel.Skeleton):
                skel = UsdSkel.Skeleton(skel_prim)
                joints = list(skel.GetJointsAttr().Get() or [])
                rest_xforms = list(skel.GetRestTransformsAttr().Get() or [])
                rest_t: list[Gf.Vec3f] = []
                rest_q: list[Gf.Quatf] = []
                rest_s: list[Gf.Vec3h] = []
                for m in rest_xforms:
                    tr, qt, sc = UsdSkel.DecomposeTransform(m)
                    rest_t.append(tr)
                    rest_q.append(qt)
                    rest_s.append(sc)
                anim_path = f"/World/Troop/{name}/MarmosetArmature/LiveAnim"
                anim = UsdSkel.Animation.Define(stage, anim_path)
                anim.CreateJointsAttr().Set(Vt.TokenArray(joints))
                anim.CreateTranslationsAttr().Set(Vt.Vec3fArray(rest_t))
                anim.CreateRotationsAttr().Set(Vt.QuatfArray(rest_q))
                anim.CreateScalesAttr().Set(Vt.Vec3hArray(rest_s))
                binding = UsdSkel.BindingAPI.Apply(skel_prim)
                binding.CreateAnimationSourceRel().SetTargets([Sdf.Path(anim_path)])
                self._skels[name] = _SkelHandle(
                    skel_prim=skel_prim,
                    anim=anim,
                    joints=joints,
                    joint_basenames=[j.split("/")[-1] for j in joints],
                    rest_t=rest_t,
                    rest_q=rest_q,
                    rest_s=rest_s,
                )

            # Cache eye camera ops
            eye_ops = []
            for side in ("L", "R"):
                cp = stage.GetPrimAtPath(f"/World/Troop/{name}/eye_{side}_cam")
                if cp.IsValid():
                    cxf = UsdGeom.Xformable(cp)
                    cops = cxf.GetOrderedXformOps()
                    eye_ops.extend([cops[0], cops[1]])
            if len(eye_ops) == 4:
                self._eye_cams[name] = (eye_ops[0], eye_ops[1], eye_ops[2], eye_ops[3])

        # Cache harvestable fruits
        fruits_root = stage.GetPrimAtPath("/World/Fruits")
        if fruits_root.IsValid():
            for fp in fruits_root.GetChildren():
                sp = fp.GetAttribute("holofield:socketPos").Get()
                if sp is not None:
                    self._fruits.append(
                        {
                            "prim": fp,
                            "pos": (float(sp[0]), float(sp[1]), float(sp[2])),
                            "regrow_timer": 0.0,
                            "available": True,
                        }
                    )

    def _ground_z(self, x: float, y: float) -> float:
        if -5.45 <= x <= -1.55 and -2.45 <= y <= 2.45:
            return 0.04
        if -1.55 < x <= -0.45 and -2.10 <= y <= 0.90:
            return 0.08
        return _terrain_height(x, y)

    def _resolve_collisions(self, name: str, old_x: float, old_y: float, new_x: float, new_y: float) -> tuple[float, float, bool]:
        bumped = False
        # Perimeter fence
        lim = 6.85
        if new_x < -lim or new_x > lim or new_y < -lim or new_y > lim:
            new_x = max(-lim, min(lim, new_x))
            new_y = max(-lim, min(lim, new_y))
            bumped = True

        # Cabin walls (east wall has passable pet-door doorway at y in [-0.28, 0.28])
        in_y = -2.48 <= new_y <= 2.48
        if in_y:
            was_in = -5.42 <= old_x <= -1.50
            now_in = -5.42 <= new_x <= -1.50
            if was_in != now_in:
                if abs(new_y) > 0.28:
                    new_x = old_x
                    bumped = True
            if new_x < -5.30 and -2.5 <= new_y <= 2.5 and was_in:
                new_x = -5.30
                bumped = True
        # Keep outside agents from clipping into cabin south/north/west walls
        if -5.62 <= new_x <= -1.38 and -2.62 <= new_y <= 2.62:
            was_out_y = old_y < -2.55 or old_y > 2.55
            if was_out_y:
                new_y = old_y
                bumped = True
            if old_x < -5.55 and new_x >= -5.55:
                new_x = old_x
                bumped = True

        # Tree trunks
        for tx, ty, tr in TREE_TRUNKS:
            dx, dy = new_x - tx, new_y - ty
            d = math.hypot(dx, dy)
            if d < tr + 0.16 and d > 1e-6:
                new_x = tx + (dx / d) * (tr + 0.16)
                new_y = ty + (dy / d) * (tr + 0.16)
                bumped = True

        # Inter-marmoset personal space
        for other_name, other in self.agents.items():
            if other_name == name:
                continue
            dx, dy = new_x - other.x, new_y - other.y
            d = math.hypot(dx, dy)
            if d < 0.28 and d > 1e-6:
                push = 0.5 * (0.28 - d)
                new_x += (dx / d) * push
                new_y += (dy / d) * push
                bumped = True

        return new_x, new_y, bumped

    def step_agent(
        self,
        name: str,
        *,
        fwd: float,
        strafe: float,
        body_dyaw: float,
        head_yaw: float,
        head_pitch: float,
        vergence_rad: float,
        joint_deltas: dict[str, np.ndarray],
        dt: float = 0.06,
    ) -> AgentKinematics:
        ag = self.agents[name]
        ag.yaw_rad += float(body_dyaw) * float(dt) * 2.5
        # Character forward in local coords is +Y, right is +X
        fx, fy = -math.sin(ag.yaw_rad), math.cos(ag.yaw_rad)
        rx, ry = math.cos(ag.yaw_rad), math.sin(ag.yaw_rad)
        vx = fx * float(fwd) + rx * float(strafe) * 0.45
        vy = fy * float(fwd) + ry * float(strafe) * 0.45
        old_x, old_y = ag.x, ag.y
        nx, ny, bumped = self._resolve_collisions(name, old_x, old_y, old_x + vx * dt, old_y + vy * dt)
        nz = self._ground_z(nx, ny)
        ag.vel_xyz = ((nx - old_x) / dt, (ny - old_y) / dt, (nz - ag.z) / dt)
        ag.distance_m += math.hypot(nx - old_x, ny - old_y)
        ag.x, ag.y, ag.z = nx, ny, nz
        ag.bumped = bumped
        ag.head_yaw = float(head_yaw)
        ag.head_pitch = float(head_pitch)
        ag.vergence_rad = float(vergence_rad)
        ag.eating_timer = max(0.0, ag.eating_timer - dt)
        ag.reward_pending = 0.0

        # Harvestable fruit interaction + 45 s regrowth
        for fruit in self._fruits:
            if fruit["available"]:
                fxp, fyp, fzp = fruit["pos"]
                if math.hypot(ag.x - fxp, ag.y - fyp) < 0.48 and abs(ag.z - fzp) < 0.70:
                    fruit["available"] = False
                    fruit["regrow_timer"] = 45.0
                    UsdGeom.Imageable(fruit["prim"]).MakeInvisible()
                    ag.reward_pending += 1.0
                    ag.fruits_eaten += 1
                    ag.eating_timer = 1.4

        # Stream drinking reward
        if abs(ag.x - _stream_x(ag.y)) < 0.85 and abs(ag.y) < 7.1:
            ag.reward_pending += 0.25
            ag.drinks += 1

        # Apply USD root transform
        if name in self._roots:
            t_op, r_op = self._roots[name]
            t_op.Set(Gf.Vec3d(ag.x, ag.y, ag.z))
            r_op.Set(math.degrees(ag.yaw_rad))

        # Apply live 40-bone UsdSkel.Animation rotations (q_final = q_rest * q_delta)
        if name in self._skels:
            sh = self._skels[name]
            rot_out: list[Gf.Quatf] = []
            max_deg = ag.max_joint_deg
            for bname, rq in zip(sh.joint_basenames, sh.rest_q):
                dq = joint_deltas.get(bname)
                if dq is not None:
                    w = max(-1.0, min(1.0, abs(float(dq[0]))))
                    max_deg = max(max_deg, math.degrees(2.0 * math.acos(w)))
                    rot_out.append(_gf_quat_mul(rq, dq))
                else:
                    rot_out.append(rq)
            sh.anim.GetRotationsAttr().Set(Vt.QuatfArray(rot_out))
            ag.max_joint_deg = max_deg

        # Keep stereo eye cameras aligned with live head yaw/pitch & vergence
        if name in self._eye_cams:
            lt, lr, rt, rr = self._eye_cams[name]
            lt.Set(Gf.Vec3d(-0.018, 0.088, 0.376))
            lr.Set(_look_quat_local(ag.head_yaw - ag.vergence_rad, ag.head_pitch))
            rt.Set(Gf.Vec3d(0.018, 0.088, 0.376))
            rr.Set(_look_quat_local(ag.head_yaw + ag.vergence_rad, ag.head_pitch))

        return ag

    def step_world_props(self, dt: float = 0.06) -> None:
        # Regrow eaten fruits after 45 s
        for fruit in self._fruits:
            if not fruit["available"]:
                fruit["regrow_timer"] -= dt
                if fruit["regrow_timer"] <= 0.0:
                    fruit["available"] = True
                    UsdGeom.Imageable(fruit["prim"]).MakeVisible()

        # Swing hinged pet-flap door open when any marmoset passes near doorway
        target_angle = 0.0
        for ag in self.agents.values():
            if abs(ag.x - (-1.5)) < 0.42 and abs(ag.y) < 0.38:
                target_angle = 52.0 if ag.x > -1.5 else -52.0
                break
        self._door_angle_deg += (target_angle - self._door_angle_deg) * min(1.0, 9.0 * dt)
        hinge = self.stage.GetPrimAtPath("/World/Cabin/PetDoorHinge")
        if hinge.IsValid():
            attr = hinge.GetAttribute("drive:angular:physics:targetPosition")
            if attr:
                attr.Set(float(self._door_angle_deg))

    def positions_array(self) -> np.ndarray:
        return np.array([[self.agents[n].x, self.agents[n].y, self.agents[n].z + 0.1] for n in ("momo", "pip", "kiki", "luna")], dtype=np.float32)

    def down_speeds_array(self) -> np.ndarray:
        return np.array([max(0.0, -self.agents[n].vel_xyz[2]) for n in ("momo", "pip", "kiki", "luna")], dtype=np.float32)
