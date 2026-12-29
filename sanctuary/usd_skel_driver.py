"""Live OpenUSD `UsdSkel.Animation`, obstacle avoidance & innate FAP driver (v0.5.1).

Upgrades:
  - Complete ground & cabin obstacle registry (fixes indoor North/South cabin wall escape,
    blocks Hearth firebox, FirewoodStack, HearthTools, PorchPosts, Bucket, Caregiver,
    Tree buttresses, tall Rocks, deep stream bed) with smooth tangential sliding.
  - Smooth elevation support over PorchStep, SteppingStone_0..3, Stump_0, low Rocks,
    fallen Branches, SleepingBasket rim & ClimbingRamp_East -> WindowPerch.
  - Innate Fixed Action Patterns (FAPs): pet-door push & shelter instinct, fruit/gum
    foraging, dry-bank stream drinking, paired allo-grooming, and phee/trill contact calls.
  - Live root `pelvis_dz` ground-pinning + posture-synced stereo eye cameras + frame-0
    authentic quadrupedal pose (zero upright A-pose mannequins!).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdSkel, Vt

from sanctuary.primate_motor import BehaviorState, quat_mul
from sanctuary.scene_builder import _stream_x, _terrain_height

TROOP_INITIAL: Tuple[Tuple[str, Tuple[float, float, float], float], ...] = (
    ("momo", (-0.85, 0.25, 0.08), -85.0),
    ("pip", (0.45, -0.35, 0.00), 15.0),
    ("kiki", (1.25, 0.85, 0.00), 155.0),
    ("luna", (-2.65, -0.25, 0.04), 100.0),
)

AGENT_RADIUS = 0.16

# Static fallback obstacle specs (verified against `sanctuary_world.usdc`)
TREE_TRUNKS: Tuple[Tuple[float, float, float], ...] = (
    (1.30, 3.30, 0.40),
    (-0.40, -4.10, 0.38),
    (5.20, -2.70, 0.36),
)
# Exact leaning trunk & primary branch specs matching scene_builder.py
TREE_SPECS: Tuple[Tuple[float, float, float], ...] = (
    (1.30, 3.30, 1.00),
    (-0.40, -4.10, 0.92),
    (5.20, -2.70, 0.88),
)
BRANCH_OFFSETS: Tuple[Tuple[Tuple[float, float, float], Tuple[float, float, float], float, float], ...] = (
    ((0.05, 0.0, 1.85), (1.35, 0.65, 2.75), 0.12, 0.07),
    ((0.08, -0.04, 2.15), (-1.15, 0.92, 3.05), 0.11, 0.065),
    ((0.10, -0.06, 2.45), (0.35, -1.28, 3.35), 0.10, 0.06),
)
BUSH_CENTERS: Tuple[Tuple[float, float], ...] = (
    (1.75, 1.65), (-0.85, -3.15), (5.35, 2.25),
    (2.65, 2.65), (-2.55, 3.45), (4.95, -0.85),
)
BRANCH_CENTERS: Tuple[Tuple[float, float], ...] = (
    (2.15, -2.55), (-2.15, 3.65), (4.75, 0.85), (0.35, -3.55), (-4.55, 3.55),
)
STEPPING_STONES: Tuple[Tuple[float, float, float], ...] = (
    (_stream_x(-0.25) - 0.18, -0.25, 0.23),
    (_stream_x(0.18) + 0.16, 0.18, 0.23),
    (_stream_x(0.60) - 0.14, 0.60, 0.23),
    (_stream_x(1.02) + 0.15, 1.02, 0.23),
)


@dataclass(frozen=True)
class _CylObstacle:
    name: str
    x: float
    y: float
    r: float
    kind: str  # "SOLID", "FOLIAGE", "STEP_OVER", "CLIMBABLE", "NEST"
    z_top: float = 0.0


@dataclass(frozen=True)
class _AABB:
    name: str
    x0: float
    x1: float
    y0: float
    y1: float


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
    eye_local_yz: tuple[float, float] = (0.238, 0.191)
    vel_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)
    bumped: bool = False
    eating_timer: float = 0.0
    drinking_timer: float = 0.0
    groom_timer: float = 0.0
    groom_role: str = ""
    groom_partner: str = ""
    call_timer: float = 0.0
    call_kind: str = ""
    call_cooldown: float = 3.0
    leap_timer: float = 0.0
    leap_duration: float = 0.38
    leap_height: float = 0.18
    in_bush: bool = False
    bush_dwell_s: float = 0.0
    indoor_dwell_s: float = 0.0
    at_pet_door: bool = False
    climbing: bool = False
    climb_pitch_rad: float = 0.0
    perched: bool = False
    sleeping: bool = False
    behavior: str = BehaviorState.ALERT_PERCH.value
    reward_pending: float = 0.0
    distance_m: float = 0.0
    fruits_eaten: int = 0
    drinks: int = 0
    social_calls: int = 0
    max_joint_deg: float = 0.0
    last_call_event: dict = field(default_factory=dict)
    arboreal_mode: str = ""  # "", "trunk", "branch"
    arboreal_tree_idx: int = -1
    arboreal_branch_idx: int = -1
    arboreal_u: float = 0.0
    arboreal_az: float = 0.0
    arboreal_dir: float = 1.0
    arboreal_dwell_s: float = 0.0
    arboreal_cooldown_s: float = 0.0


@dataclass
class CaregiverKinematics:
    x: float = 2.35
    y: float = -1.95
    z: float = 0.0
    yaw_rad: float = math.radians(132.0)
    pitch_rad: float = -0.10
    crouching: bool = False
    eye_height: float = 1.64
    wave_timer: float = 0.0
    walk_phase: float = 0.0
    speed: float = 0.0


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


def _prim_world_xy(prim: Usd.Prim) -> Optional[tuple[float, float]]:
    if not prim.IsValid():
        return None
    xf = UsdGeom.Xformable(prim)
    for op in xf.GetOrderedXformOps():
        if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
            val = op.Get()
            if val is not None:
                return (float(val[0]), float(val[1]))
    return None


class UsdSkelTroopDriver:
    """Updates 40-bone `UsdSkel.Animation`, obstacle avoidance, innate FAPs & eye cameras."""

    def __init__(self, stage: Usd.Stage) -> None:
        self.stage = stage
        self.agents: Dict[str, AgentKinematics] = {}
        self._skels: Dict[str, _SkelHandle] = {}
        self._roots: Dict[str, tuple[UsdGeom.XformOp, UsdGeom.XformOp]] = {}
        self._eye_cams: Dict[str, tuple[UsdGeom.XformOp, UsdGeom.XformOp, UsdGeom.XformOp, UsdGeom.XformOp]] = {}
        self._fruits: list[dict] = []
        self._gums: list[tuple[float, float, float]] = []
        self._gum_cooldowns: list[float] = []
        self._door_angle_deg: float = 0.0
        self._pet_door_rot_op: Optional[UsdGeom.XformOp] = None
        flap_prim = stage.GetPrimAtPath("/World/Cabin/PetDoorFlap")
        if flap_prim.IsValid():
            for op in UsdGeom.Xformable(flap_prim).GetOrderedXformOps():
                if op.GetOpType() == UsdGeom.XformOp.TypeRotateY:
                    self._pet_door_rot_op = op
                    break
        self.human_door_open: bool = False
        self.caregiver_near_human_door: bool = False
        self.caregiver = CaregiverKinematics()
        self._cg_root: Optional[tuple[UsdGeom.XformOp, UsdGeom.XformOp]] = None
        self._cg_skel: Optional[_SkelHandle] = None
        self._solid_aabbs: list[_AABB] = []
        self._obstacles: list[_CylObstacle] = []
        self._call_queue: list[dict] = []
        self._call_seq: int = 0
        self._treats: list[dict] = []
        self._treat_cursor: int = 0
        self._sim_time: float = 0.0
        self.recent_call_events: list[dict] = []

        self._build_static_obstacles()

        for idx, (name, (x, y, z), yaw_deg) in enumerate(TROOP_INITIAL):
            self.agents[name] = AgentKinematics(
                name=name, x=float(x), y=float(y), z=float(z),
                yaw_rad=math.radians(yaw_deg),
                call_cooldown=2.0 + idx * 1.5,
            )
            root_prim = stage.GetPrimAtPath(f"/World/Troop/{name}")
            if root_prim.IsValid():
                xf = UsdGeom.Xformable(root_prim)
                ops = xf.GetOrderedXformOps()
                t_op = ops[0] if len(ops) >= 1 else xf.AddTranslateOp()
                r_op = ops[1] if len(ops) >= 2 else xf.AddRotateZOp()
                self._roots[name] = (t_op, r_op)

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

            eye_ops = []
            for side in ("L", "R"):
                cp = stage.GetPrimAtPath(f"/World/Troop/{name}/eye_{side}_cam")
                if cp.IsValid():
                    cxf = UsdGeom.Xformable(cp)
                    cops = cxf.GetOrderedXformOps()
                    eye_ops.extend([cops[0], cops[1]])
            if len(eye_ops) == 4:
                self._eye_cams[name] = (eye_ops[0], eye_ops[1], eye_ops[2], eye_ops[3])

        # Cache harvestable fruits & amber tree-gum patches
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

        # Cache reusable Caregiver Treat toss pool (/World/Treats/Treat_0..5)
        treats_root = stage.GetPrimAtPath("/World/Treats")
        if treats_root.IsValid():
            for tp in treats_root.GetChildren():
                txf = UsdGeom.Xformable(tp)
                tops = txf.GetOrderedXformOps()
                t_op = tops[0] if tops else txf.AddTranslateOp()
                tk = tp.GetAttribute("holofield:treatKind").Get() or "apple"
                self._treats.append(
                    {
                        "prim": tp,
                        "t_op": t_op,
                        "kind": str(tk),
                        "active": False,
                        "pos": [0.0, 0.0, -5.0],
                        "vel": [0.0, 0.0, 0.0],
                        "landed": False,
                        "age_s": 0.0,
                    }
                )

        for prim in stage.Traverse():
            if str(prim.GetPath()).startswith("/World/Trees/") and prim.GetAttribute("holofield:gumPatch").Get() is True:
                gp = prim.GetAttribute("holofield:gumPos").Get()
                if gp is not None:
                    self._gums.append((float(gp[0]), float(gp[1]), float(gp[2])))
                    self._gum_cooldowns.append(0.0)

        # Pose all 4 marmosets into authentic crouched quadrupedal/perch pose at frame 0!
        from sanctuary.primate_motor import PrimateMotorController
        init_ctrl = PrimateMotorController()
        for idx, name in enumerate(self.agents):
            d0 = init_ctrl.step(fwd_speed=0.0, perched=(name == "luna"), dt=0.06)
            self.apply_pose(name, d0, init_ctrl.state.pelvis_dz, init_ctrl.state.eye_local_xyz)

        # Bind Caregiver root ops + runtime UsdSkel.Animation (zero edits to caregiver.usdc!)
        cg_prim = stage.GetPrimAtPath("/World/Troop/caregiver")
        if cg_prim.IsValid():
            cxf = UsdGeom.Xformable(cg_prim)
            cops = cxf.GetOrderedXformOps()
            t_op = cops[0] if len(cops) >= 1 else cxf.AddTranslateOp()
            r_op = cops[1] if len(cops) >= 2 else cxf.AddRotateZOp()
            self._cg_root = (t_op, r_op)
            tv = t_op.Get()
            rv = r_op.Get()
            if tv is not None:
                self.caregiver.x = float(tv[0])
                self.caregiver.y = float(tv[1])
                self.caregiver.z = float(tv[2])
            if rv is not None:
                self.caregiver.yaw_rad = math.radians(float(rv))
        cg_skel_path = "/World/Troop/caregiver/CaregiverArmature/CaregiverArmature"
        cg_skel_prim = stage.GetPrimAtPath(cg_skel_path)
        if cg_skel_prim.IsValid() and cg_skel_prim.IsA(UsdSkel.Skeleton):
            sk = UsdSkel.Skeleton(cg_skel_prim)
            joints = list(sk.GetJointsAttr().Get() or [])
            rest_xforms = list(sk.GetRestTransformsAttr().Get() or [])
            rt, rq, rs = [], [], []
            for m in rest_xforms:
                tr, qt, sc = UsdSkel.DecomposeTransform(m)
                rt.append(tr)
                rq.append(qt)
                rs.append(sc)
            anim_path = "/World/Troop/caregiver/CaregiverArmature/LiveAnim"
            anim = UsdSkel.Animation.Define(stage, anim_path)
            anim.CreateJointsAttr().Set(Vt.TokenArray(joints))
            anim.CreateTranslationsAttr().Set(Vt.Vec3fArray(rt))
            anim.CreateRotationsAttr().Set(Vt.QuatfArray(rq))
            anim.CreateScalesAttr().Set(Vt.Vec3hArray(rs))
            UsdSkel.BindingAPI.Apply(cg_skel_prim).CreateAnimationSourceRel().SetTargets([Sdf.Path(anim_path)])
            self._cg_skel = _SkelHandle(
                skel_prim=cg_skel_prim,
                anim=anim,
                joints=joints,
                joint_basenames=[j.split("/")[-1] for j in joints],
                rest_t=rt,
                rest_q=rq,
                rest_s=rs,
            )

    def _build_static_obstacles(self) -> None:
        # Solid cabin interior AABBs (NEVER enter fire or clip firewood!)
        self._solid_aabbs = [
            _AABB("Hearth", -5.50, -4.18, -0.78, 0.78),
            _AABB("FirewoodStack", -5.26, -4.82, -1.28, -0.86),
        ]

        # Solid cylinders (interior tools, porch posts, rain barrel, caregiver, tree buttresses)
        self._obstacles = [
            _CylObstacle("HearthTools", -4.95, 0.84, 0.14, "SOLID"),
            _CylObstacle("PorchPost_0", -0.45, -2.02, 0.10, "SOLID"),
            _CylObstacle("PorchPost_1", -0.45, 0.82, 0.10, "SOLID"),
            _CylObstacle("Bucket_0", -0.85, -1.88, 0.26, "SOLID"),
            _CylObstacle("Caregiver", 2.35, -1.95, 0.38, "SOLID"),
            _CylObstacle("SleepingBasket", -4.05, 0.95, 0.30, "NEST", z_top=0.13),
            _CylObstacle("Stump_0", 0.55, 2.05, 0.44, "STEP_OVER", z_top=0.34),
        ]
        # Read caregiver live placement if present
        cg_xy = _prim_world_xy(self.stage.GetPrimAtPath("/World/Troop/caregiver"))
        if cg_xy is not None:
            self._obstacles = [o for o in self._obstacles if o.name != "Caregiver"]
            self._obstacles.append(_CylObstacle("Caregiver", cg_xy[0], cg_xy[1], 0.38, "SOLID"))

        for ti, (tx, ty, tr) in enumerate(TREE_TRUNKS):
            self._obstacles.append(_CylObstacle(f"Tree_{ti}", tx, ty, tr, "CLIMBABLE"))

        for bi, (bx, by) in enumerate(BUSH_CENTERS):
            self._obstacles.append(_CylObstacle(f"Bush_{bi}", bx, by, 0.58, "FOLIAGE"))

        for di, (dx, dy) in enumerate(BRANCH_CENTERS):
            self._obstacles.append(_CylObstacle(f"Branch_{di}", dx, dy, 0.46, "STEP_OVER", z_top=_terrain_height(dx, dy) + 0.14))

        # Stream-bank boulders read straight from /World/Props/Rock_* (fallback if missing)
        props_root = self.stage.GetPrimAtPath("/World/Props")
        if props_root.IsValid():
            for child in props_root.GetChildren():
                cname = child.GetName()
                if cname.startswith("Rock_"):
                    xy = _prim_world_xy(child)
                    if xy is not None:
                        idx_r = int(cname.split("_")[-1]) if cname.split("_")[-1].isdigit() else 0
                        rad = 0.34 + 0.14 * ((idx_r * 17) % 5) / 4.0
                        if idx_r == 7:
                            self._obstacles.append(_CylObstacle(cname, xy[0], xy[1], 0.52, "SOLID"))
                        else:
                            self._obstacles.append(_CylObstacle(cname, xy[0], xy[1], rad, "STEP_OVER", z_top=_terrain_height(xy[0], xy[1]) + 0.24))

    def _on_stepping_stone(self, x: float, y: float) -> Optional[float]:
        for sx, sy, sr in STEPPING_STONES:
            if math.hypot(x - sx, y - sy) <= sr + 0.08:
                return 0.015
        return None

    def _ground_z(self, x: float, y: float) -> float:
        # Cabin interior
        if -5.45 <= x <= -1.55 and -2.45 <= y <= 2.45:
            # East window perch + ramp elevation
            if -1.99 <= x <= -1.57 and 0.88 <= y <= 1.99:
                return 0.745
            if -2.02 <= x <= -1.62 and 0.42 <= y < 0.88:
                t = (y - 0.42) / (0.88 - 0.42)
                return 0.04 + 0.705 * max(0.0, min(1.0, t))
            # Cozy nest cushion inside SleepingBasket
            if math.hypot(x + 4.05, y - 0.95) < 0.21:
                return 0.135
            return 0.04
        # Smooth porch + PorchStep riser transition (zero Z-pop!)
        if -1.55 < x <= -0.40 and -2.10 <= y <= 0.90:
            return 0.08
        if -0.40 < x <= -0.14 and -2.05 <= y <= 0.85:
            return 0.08 * (1.0 - max(0.0, min(1.0, (x + 0.40) / 0.26)))
        stone_z = self._on_stepping_stone(x, y)
        if stone_z is not None:
            return stone_z
        gz = _terrain_height(x, y)
        for o in self._obstacles:
            if o.kind == "STEP_OVER" and math.hypot(x - o.x, y - o.y) < o.r * 0.85:
                gz = max(gz, o.z_top)
        return gz

    def _resolve_aabb_push(self, x: float, y: float, r: float, box: _AABB) -> tuple[float, float, bool]:
        cx = max(box.x0, min(box.x1, x))
        cy = max(box.y0, min(box.y1, y))
        dx, dy = x - cx, y - cy
        d2 = dx * dx + dy * dy
        if d2 >= r * r:
            return x, y, False
        if d2 > 1e-10:
            d = math.sqrt(d2)
            return cx + (dx / d) * r, cy + (dy / d) * r, True
        # Inside box: push out through nearest face
        dl = abs(x - box.x0)
        dr = abs(box.x1 - x)
        db = abs(y - box.y0)
        dt_f = abs(box.y1 - y)
        m = min(dl, dr, db, dt_f)
        if m == dl:
            return box.x0 - r, y, True
        if m == dr:
            return box.x1 + r, y, True
        if m == db:
            return x, box.y0 - r, True
        return x, box.y1 + r, True

    def _resolve_collisions(
        self, name: str, old_x: float, old_y: float, new_x: float, new_y: float
    ) -> tuple[float, float, bool, bool, bool]:
        """Returns `(x, y, bumped, in_bush, at_pet_door)` with zero wall/obstacle clipping."""
        bumped = False
        in_bush = False
        at_pet_door = (-1.88 <= new_x <= -1.12) and (abs(new_y) < 0.34)

        # 1) Outer perimeter fence
        lim = 6.85
        if new_x < -lim or new_x > lim or new_y < -lim or new_y > lim:
            new_x = max(-lim, min(lim, new_x))
            new_y = max(-lim, min(lim, new_y))
            bumped = True

        # 2) Airtight Cabin walls with ZERO doorway dead-zone trap!
        in_pet_door = abs(new_y) <= 0.25
        in_human_door = self.human_door_open and (-1.66 <= new_y <= -0.88)
        in_east_door_tunnel = (in_pet_door or in_human_door) and (-1.85 <= old_x <= -1.15)
        was_inside = (-5.42 <= old_x <= -1.52) and (-2.42 <= old_y <= 2.42)

        if in_east_door_tunnel:
            # Free bidirectional crossing straight through open pet/human doorway!
            if new_x < -5.30:
                new_x = -5.30
                bumped = True
        elif was_inside:
            # Clamp North/South/West walls strictly
            if new_y < -2.32:
                new_y = -2.32
                bumped = True
            elif new_y > 2.32:
                new_y = 2.32
                bumped = True
            if new_x < -5.30:
                new_x = -5.30
                bumped = True
            # East wall passable ONLY at pet-door or open human door
            if new_x > -1.64 and not (in_pet_door or in_human_door):
                new_x = -1.64
                bumped = True
        else:
            # Outside cabin: cannot enter [-5.64, -1.36] x [-2.64, 2.64] except through doorways
            if -5.64 <= new_x <= -1.36 and -2.64 <= new_y <= 2.64:
                if (in_pet_door or in_human_door) and old_x >= -1.60:
                    pass  # clean entry through East wall doorway!
                else:
                    # Push out along shortest escape edge
                    dl = abs(new_x - (-5.64))
                    dr = abs(-1.36 - new_x)
                    db = abs(new_y - (-2.64))
                    dn = abs(2.64 - new_y)
                    m = min(dl, dr, db, dn)
                    if m == dl:
                        new_x = -5.64
                    elif m == dr:
                        new_x = -1.36
                    elif m == db:
                        new_y = -2.64
                    else:
                        new_y = 2.64
                    bumped = True

        # 3) Solid cabin interior AABBs (Hearth firebox & FirewoodStack)
        for box in self._solid_aabbs:
            new_x, new_y, hit = self._resolve_aabb_push(new_x, new_y, AGENT_RADIUS, box)
            if hit:
                bumped = True

        # 4) Circular obstacle field (tangential push-out + bush foliage zone)
        for o in self._obstacles:
            dx, dy = new_x - o.x, new_y - o.y
            d = math.hypot(dx, dy)
            if o.kind == "SOLID" or o.kind == "CLIMBABLE":
                min_d = o.r + AGENT_RADIUS
                if d < min_d:
                    if d > 1e-6:
                        new_x = o.x + (dx / d) * min_d
                        new_y = o.y + (dy / d) * min_d
                    else:
                        new_x = o.x + min_d
                    bumped = True
            elif o.kind == "FOLIAGE":
                if d < o.r:
                    in_bush = True
                core_d = 0.08 + AGENT_RADIUS
                if d < core_d and d > 1e-6:
                    new_x = o.x + (dx / d) * core_d
                    new_y = o.y + (dy / d) * core_d

        # 5) Deep stream hydro-barrier (unless safely crossing SteppingStone_0..3!)
        if self._on_stepping_stone(new_x, new_y) is None:
            sx = _stream_x(new_y)
            ds = new_x - sx
            if abs(ds) < 0.60:
                side_s = -1.0 if (old_x - _stream_x(old_y)) <= 0.0 else 1.0
                new_x = sx + side_s * 0.60
                bumped = True

        # 6) Inter-marmoset personal space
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

        return new_x, new_y, bumped, in_bush, at_pet_door

    def apply_pose(
        self,
        name: str,
        joint_deltas: dict[str, np.ndarray],
        pelvis_dz: float = 0.0,
        eye_local_xyz: tuple[float, float, float] = (0.0, 0.238, 0.191),
        head_yaw: Optional[float] = None,
        head_pitch: Optional[float] = None,
        vergence_rad: Optional[float] = None,
    ) -> None:
        ag = self.agents[name]
        if head_yaw is not None:
            ag.head_yaw = float(head_yaw)
        if head_pitch is not None:
            ag.head_pitch = float(head_pitch)
        if vergence_rad is not None:
            ag.vergence_rad = float(vergence_rad)
        ag.eye_local_yz = (float(eye_local_xyz[1]), float(eye_local_xyz[2]))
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
            # Ground-pin root pelvis translation without stretching joints 1..39
            if sh.rest_t:
                t_out = list(sh.rest_t)
                rt0 = sh.rest_t[0]
                t_out[0] = Gf.Vec3f(float(rt0[0]), float(rt0[1]), float(rt0[2]) + float(pelvis_dz))
                sh.anim.GetTranslationsAttr().Set(Vt.Vec3fArray(t_out))
            ag.max_joint_deg = max_deg

        if name in self._eye_cams:
            lt, lr, rt, rr = self._eye_cams[name]
            _, ey, ez = eye_local_xyz
            lt.Set(Gf.Vec3d(-0.018, float(ey), float(ez)))
            lr.Set(_look_quat_local(ag.head_yaw - ag.vergence_rad, ag.head_pitch))
            rt.Set(Gf.Vec3d(0.018, float(ey), float(ez)))
            rr.Set(_look_quat_local(ag.head_yaw + ag.vergence_rad, ag.head_pitch))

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
        joint_deltas: Optional[dict[str, np.ndarray]] = None,
        pelvis_dz: float = 0.0,
        eye_local_xyz: tuple[float, float, float] = (0.0, 0.238, 0.191),
        behavior_name: str = "",
        outdoor_temp_c: float = 21.0,
        coat_wet: float = 0.0,
        sun_elev: float = 0.5,
        dt: float = 0.06,
    ) -> AgentKinematics:
        ag = self.agents[name]
        if not ag.sleeping:
            yaw_scale = 0.2 if (ag.eating_timer > 0.0 or ag.drinking_timer > 0.0 or ag.groom_timer > 0.0) else 1.0
            ag.yaw_rad += float(body_dyaw) * float(dt) * 2.5 * yaw_scale

        # Tick innate FAP timers
        ag.eating_timer = max(0.0, ag.eating_timer - dt)
        ag.drinking_timer = max(0.0, ag.drinking_timer - dt)
        ag.groom_timer = max(0.0, ag.groom_timer - dt)
        if ag.groom_timer <= 0.0:
            ag.groom_role = ""
            ag.groom_partner = ""
        ag.call_timer = max(0.0, ag.call_timer - dt)
        if ag.call_timer <= 0.0:
            ag.call_kind = ""
        ag.call_cooldown = max(0.0, ag.call_cooldown - dt)
        ag.arboreal_cooldown_s = max(0.0, ag.arboreal_cooldown_s - dt)
        if ag.leap_timer > 0.0:
            ag.leap_timer = max(0.0, ag.leap_timer - dt)

        old_x, old_y, old_z = ag.x, ag.y, ag.z
        in_cabin = (-5.45 <= ag.x <= -1.55) and (-2.45 <= ag.y <= 2.45)
        wants_shelter = (not in_cabin) and (outdoor_temp_c < 15.0 or coat_wet > 0.28 or sun_elev < -0.05)

        # ── Real 3D Arboreal Tree-Trunk & Branch Climbing ──
        if ag.arboreal_mode == "trunk" and 0 <= ag.arboreal_tree_idx < len(TREE_SPECS):
            ti = ag.arboreal_tree_idx
            tx, ty, sc = TREE_SPECS[ti]
            tz = _terrain_height(tx, ty) - 0.03
            r0_t, r1_t, h_t = 0.27 * sc, 0.15 * sc, 3.2 * sc
            ag.arboreal_dwell_s += dt
            if wants_shelter or ag.arboreal_dwell_s > 9.0:
                ag.arboreal_dir = -1.0
            if ag.eating_timer <= 0.0:
                ag.arboreal_u += ag.arboreal_dir * max(0.32, abs(float(fwd))) * dt
            frac = min(1.0, max(0.0, ag.arboreal_u / h_t))
            cx_t = tx + 0.12 * sc * frac
            cy_t = ty - 0.08 * sc * frac
            r_h = (r0_t + (r1_t - r0_t) * frac) + 0.09
            nx = cx_t + math.cos(ag.arboreal_az) * r_h
            ny = cy_t + math.sin(ag.arboreal_az) * r_h
            nz = tz + max(0.08, ag.arboreal_u)
            ag.yaw_rad = math.atan2(-(cx_t - nx), cy_t - ny)
            ag.vel_xyz = ((nx - old_x) / dt, (ny - old_y) / dt, (nz - old_z) / dt)
            ag.distance_m += math.sqrt((nx - old_x) ** 2 + (ny - old_y) ** 2 + (nz - old_z) ** 2)
            ag.x, ag.y, ag.z = nx, ny, nz
            ag.bumped = False
            ag.in_bush = False
            ag.at_pet_door = False
            ag.climbing = True
            ag.climb_pitch_rad = 0.16
            ag.perched = False
            ag.sleeping = False
            ag.head_yaw = float(head_yaw)
            ag.head_pitch = float(head_pitch)
            ag.vergence_rad = float(vergence_rad)
            ag.reward_pending = 0.0
            if ag.eating_timer <= 0.0:
                for gi, (gx, gy, gz) in enumerate(self._gums):
                    if self._gum_cooldowns[gi] <= 0.0 and math.sqrt((ag.x - gx) ** 2 + (ag.y - gy) ** 2 + (ag.z - gz) ** 2) < 0.42:
                        self._gum_cooldowns[gi] = 25.0
                        ag.eating_timer = 1.4
                        ag.reward_pending += 0.45
                        ag.fruits_eaten += 1
                        break
            if ag.arboreal_dir > 0.0 and ag.arboreal_u >= 1.82 * sc:
                bi = (ti + sum(ord(ch) for ch in name)) % len(BRANCH_OFFSETS)
                ag.arboreal_mode = "branch"
                ag.arboreal_branch_idx = bi
                ag.arboreal_u = 0.06
                ag.arboreal_dir = 1.0
                ag.arboreal_dwell_s = 0.0
            elif ag.arboreal_dir < 0.0 and ag.arboreal_u <= 0.14:
                ag.arboreal_mode = ""
                ag.arboreal_tree_idx = -1
                ag.arboreal_branch_idx = -1
                ag.climbing = False
                ag.arboreal_cooldown_s = 12.0
                ag.leap_timer = 0.25
                dism_r = 0.40 * sc + AGENT_RADIUS + 0.20
                ag.x = tx + math.cos(ag.arboreal_az) * dism_r
                ag.y = ty + math.sin(ag.arboreal_az) * dism_r
                ag.z = self._ground_z(ag.x, ag.y)
            if behavior_name:
                ag.behavior = behavior_name
            if name in self._roots:
                t_op, r_op = self._roots[name]
                t_op.Set(Gf.Vec3d(ag.x, ag.y, ag.z))
                r_op.Set(math.degrees(ag.yaw_rad))
            if joint_deltas is not None:
                self.apply_pose(name, joint_deltas, pelvis_dz=pelvis_dz, eye_local_xyz=eye_local_xyz)
            return ag

        if ag.arboreal_mode == "branch" and 0 <= ag.arboreal_tree_idx < len(TREE_SPECS) and 0 <= ag.arboreal_branch_idx < len(BRANCH_OFFSETS):
            ti, bi = ag.arboreal_tree_idx, ag.arboreal_branch_idx
            tx, ty, sc = TREE_SPECS[ti]
            tz = _terrain_height(tx, ty) - 0.03
            s_off, e_off, r0_b, r1_b = BRANCH_OFFSETS[bi]
            p0 = (tx + s_off[0] * sc, ty + s_off[1] * sc, tz + s_off[2] * sc)
            p1 = (tx + e_off[0] * sc, ty + e_off[1] * sc, tz + e_off[2] * sc)
            b_len = math.sqrt((p1[0] - p0[0]) ** 2 + (p1[1] - p0[1]) ** 2 + (p1[2] - p0[2]) ** 2)
            ag.arboreal_dwell_s += dt
            if wants_shelter or ag.arboreal_dwell_s > 7.5:
                ag.arboreal_dir = -1.0
            perch_pause = (ag.arboreal_dir > 0.0 and ag.arboreal_u >= 0.76) or (ag.eating_timer > 0.0)
            if not perch_pause:
                ag.arboreal_u = max(0.0, min(0.80, ag.arboreal_u + ag.arboreal_dir * (0.28 / max(b_len, 0.5)) * dt))
            u = ag.arboreal_u
            r_limb = (r0_b * (1.0 - u) + r1_b * u) * sc
            nx = p0[0] + (p1[0] - p0[0]) * u
            ny = p0[1] + (p1[1] - p0[1]) * u
            nz = p0[2] + (p1[2] - p0[2]) * u + r_limb + 0.01
            dir_s = 1.0 if ag.arboreal_dir >= 0.0 else -1.0
            ag.yaw_rad = math.atan2(-dir_s * (p1[0] - p0[0]), dir_s * (p1[1] - p0[1]))
            ag.vel_xyz = ((nx - old_x) / dt, (ny - old_y) / dt, (nz - old_z) / dt)
            spd_3d = math.sqrt(ag.vel_xyz[0] ** 2 + ag.vel_xyz[1] ** 2 + ag.vel_xyz[2] ** 2)
            ag.distance_m += spd_3d * dt
            ag.x, ag.y, ag.z = nx, ny, nz
            ag.bumped = False
            ag.in_bush = False
            ag.at_pet_door = False
            ag.climbing = False
            ag.perched = spd_3d < 0.05
            ag.sleeping = False
            ag.head_yaw = float(head_yaw)
            ag.head_pitch = float(head_pitch)
            ag.vergence_rad = float(vergence_rad)
            ag.reward_pending = 0.0
            for fruit in self._fruits:
                if fruit["available"]:
                    fxp, fyp, fzp = fruit["pos"]
                    if math.sqrt((ag.x - fxp) ** 2 + (ag.y - fyp) ** 2 + (ag.z - fzp) ** 2) < 0.65:
                        fruit["available"] = False
                        fruit["regrow_timer"] = 45.0
                        UsdGeom.Imageable(fruit["prim"]).MakeInvisible()
                        ag.reward_pending += 1.0
                        ag.fruits_eaten += 1
                        ag.eating_timer = 1.6
                        break
            if ag.arboreal_dir < 0.0 and ag.arboreal_u <= 0.05:
                ag.arboreal_mode = "trunk"
                ag.arboreal_u = max(0.25, p0[2] - tz)
                ag.arboreal_dir = -1.0
                ag.arboreal_dwell_s = 10.0
                ag.climbing = True
                ag.perched = False
            if behavior_name:
                ag.behavior = behavior_name
            if name in self._roots:
                t_op, r_op = self._roots[name]
                t_op.Set(Gf.Vec3d(ag.x, ag.y, ag.z))
                r_op.Set(math.degrees(ag.yaw_rad))
            if joint_deltas is not None:
                self.apply_pose(name, joint_deltas, pelvis_dz=pelvis_dz, eye_local_xyz=eye_local_xyz)
            return ag

        # Track indoor & bush dwell timers for symmetric shelter/foraging balance
        if in_cabin:
            ag.indoor_dwell_s += dt
        elif ag.x > -0.95:
            ag.indoor_dwell_s = 0.0
        ag.bush_dwell_s = (ag.bush_dwell_s + dt) if ag.in_bush else 0.0

        # Shelter instinct: cold/wet/night outside gently biases steering toward PetDoorFlap!
        wants_shelter = (not in_cabin) and (outdoor_temp_c < 15.0 or coat_wet > 0.28 or sun_elev < -0.05)
        # Symmetric daytime foraging exit instinct: warm sunny day & lingered indoors -> walk ALL the way out onto the porch!
        wants_forage_out = (
            (in_cabin or ag.x < -0.95)
            and sun_elev > 0.15
            and outdoor_temp_c >= 15.0
            and coat_wet < 0.25
            and ag.indoor_dwell_s > 15.0
            and ag.eating_timer <= 0.0
            and ag.groom_timer <= 0.0
            and not ag.sleeping
        )
        eff_fwd = float(fwd)
        eff_strafe = float(strafe)
        if wants_shelter and ag.eating_timer <= 0.0 and ag.groom_timer <= 0.0:
            to_door_x = -1.50 - ag.x
            to_door_y = 0.0 - ag.y
            tgt_yaw = math.atan2(-to_door_x, to_door_y)
            err = (tgt_yaw - ag.yaw_rad + math.pi) % (2.0 * math.pi) - math.pi
            ag.yaw_rad += max(-0.08, min(0.08, err * 0.22))
            eff_fwd = max(eff_fwd, 0.26)
        elif wants_forage_out:
            exit_y = 0.0
            if self.human_door_open and abs(ag.y - (-1.27)) < abs(ag.y):
                exit_y = -1.27
            # Align cleanly in front of doorway first, then walk straight out onto the porch
            if abs(ag.y - exit_y) > 0.22 and ag.x < -1.85:
                wp_x, wp_y = -1.95, exit_y
            else:
                wp_x, wp_y = -0.85, exit_y
            tgt_yaw = math.atan2(-(wp_x - ag.x), wp_y - ag.y)
            err = (tgt_yaw - ag.yaw_rad + math.pi) % (2.0 * math.pi) - math.pi
            ag.yaw_rad += max(-0.14, min(0.14, err * 0.35))
            eff_fwd = max(eff_fwd, 0.30)
        elif ag.bush_dwell_s > 5.0 and ag.eating_timer <= 0.0 and ag.groom_timer <= 0.0:
            # Bush-dwell release: inspect a bush for a few seconds, then steer gently back into the clearing
            nearest_bx, nearest_by = min(BUSH_CENTERS, key=lambda b: math.hypot(ag.x - b[0], ag.y - b[1]))
            out_dx, out_dy = ag.x - nearest_bx, ag.y - nearest_by
            if math.hypot(out_dx, out_dy) < 1e-4:
                out_dx, out_dy = 0.0, -1.0
            tgt_yaw = math.atan2(-out_dx, out_dy)
            err = (tgt_yaw - ag.yaw_rad + math.pi) % (2.0 * math.pi) - math.pi
            ag.yaw_rad += max(-0.14, min(0.14, err * 0.35))
            eff_fwd = max(eff_fwd, 0.28)
        elif not wants_shelter and not ag.sleeping and ag.eating_timer <= 0.0 and ag.groom_timer <= 0.0:
            # Gentle attraction to nearby Caregiver-tossed fruit treats
            nearest_treat = None
            nearest_td = 2.6
            for tr in self._treats:
                if tr["active"] and tr["landed"]:
                    d_t = math.hypot(tr["pos"][0] - ag.x, tr["pos"][1] - ag.y)
                    if d_t < nearest_td:
                        nearest_td = d_t
                        nearest_treat = tr
            if nearest_treat is not None:
                tx_t, ty_t = nearest_treat["pos"][0], nearest_treat["pos"][1]
                tgt_yaw = math.atan2(-(tx_t - ag.x), ty_t - ag.y)
                err = (tgt_yaw - ag.yaw_rad + math.pi) % (2.0 * math.pi) - math.pi
                ag.yaw_rad += max(-0.16, min(0.16, err * 0.40))
                eff_fwd = max(eff_fwd, 0.30)

        # Ground -> Trunk climb latch when awake & moving toward a Sanctuary tree trunk!
        if (
            ag.arboreal_mode == ""
            and ag.arboreal_cooldown_s <= 0.0
            and not ag.sleeping
            and not wants_shelter
            and ag.eating_timer <= 0.0
            and ag.groom_timer <= 0.0
            and sun_elev > 0.05
            and abs(eff_fwd) > 0.08
        ):
            for ti, (tx, ty, tr) in enumerate(TREE_TRUNKS):
                if math.hypot(ag.x - tx, ag.y - ty) <= tr + AGENT_RADIUS + 0.10:
                    ag.arboreal_mode = "trunk"
                    ag.arboreal_tree_idx = ti
                    ag.arboreal_az = math.atan2(ag.y - ty, ag.x - tx)
                    ag.arboreal_u = 0.22
                    ag.arboreal_dir = 1.0
                    ag.arboreal_dwell_s = 0.0
                    ag.climbing = True
                    ag.climb_pitch_rad = 0.16
                    break

        # Freeze planar locomotion while curled asleep or doing stationary FAPs (zero sleep-sliding!)
        if ag.sleeping or ag.eating_timer > 0.0 or ag.drinking_timer > 0.0 or ag.groom_timer > 0.0:
            eff_fwd = 0.0
            eff_strafe = 0.0
        elif ag.in_bush:
            eff_fwd *= 0.55
            eff_strafe *= 0.55

        fx, fy = -math.sin(ag.yaw_rad), math.cos(ag.yaw_rad)
        rx, ry = math.cos(ag.yaw_rad), math.sin(ag.yaw_rad)
        vx = fx * eff_fwd + rx * eff_strafe * 0.45
        vy = fy * eff_fwd + ry * eff_strafe * 0.45
        old_x, old_y = ag.x, ag.y
        nx, ny, bumped, in_bush, at_pet_door = self._resolve_collisions(name, old_x, old_y, old_x + vx * dt, old_y + vy * dt)

        # Ground Z + smooth hop/ramp/perch elevation
        base_z = self._ground_z(nx, ny)
        old_base_z = self._ground_z(old_x, old_y)
        if base_z - old_base_z > 0.08 and ag.leap_timer <= 0.0:
            ag.leap_timer = ag.leap_duration
        leap_arc = 0.0
        if ag.leap_timer > 0.0:
            u = 1.0 - (ag.leap_timer / max(1e-3, ag.leap_duration))
            leap_arc = ag.leap_height * 4.0 * u * (1.0 - u)
        nz = base_z + leap_arc

        ag.vel_xyz = ((nx - old_x) / dt, (ny - old_y) / dt, (nz - ag.z) / dt)
        ag.distance_m += math.hypot(nx - old_x, ny - old_y)
        ag.x, ag.y, ag.z = nx, ny, nz
        ag.bumped = bumped
        ag.in_bush = in_bush
        ag.at_pet_door = at_pet_door
        ag.perched = (base_z >= 0.30) or (math.hypot(ag.x + 4.05, ag.y - 0.95) < 0.22)
        ag.sleeping = in_cabin and (sun_elev < -0.08) and (
            math.hypot(ag.x + 4.05, ag.y - 0.95) < 0.28 or (-4.25 <= ag.x <= -3.05 and -0.85 <= ag.y <= 0.85)
        )
        ag.head_yaw = float(head_yaw)
        ag.head_pitch = float(head_pitch)
        ag.vergence_rad = float(vergence_rad)
        ag.reward_pending = 0.0

        # Climb detection (on ClimbingRamp_East or hugging Tree_0..2 bark near GumPatch)
        on_east_ramp = in_cabin and (-2.02 <= ag.x <= -1.62) and (0.42 <= ag.y < 0.88)
        near_tree_climb = any(math.hypot(ag.x - tx, ag.y - ty) < tr + 0.26 and ag.eating_timer <= 0.0 for tx, ty, tr in TREE_TRUNKS)
        ag.climbing = on_east_ramp or (near_tree_climb and abs(eff_fwd) > 0.12)
        ag.climb_pitch_rad = 0.92 if on_east_ramp else 0.16

        # Caregiver-tossed fruit treats (high reward + happy trill!)
        for tr in self._treats:
            if tr["active"]:
                fxp, fyp, fzp = tr["pos"]
                if math.hypot(ag.x - fxp, ag.y - fyp) < 0.48 and abs(ag.z - fzp) < 0.50:
                    tr["active"] = False
                    tr["landed"] = False
                    tr["t_op"].Set(Gf.Vec3d(0.0, 0.0, -5.0))
                    UsdGeom.Imageable(tr["prim"]).MakeInvisible()
                    ag.reward_pending += 1.5
                    ag.fruits_eaten += 1
                    ag.eating_timer = 1.8
                    ag.call_timer = 0.85
                    ag.call_kind = "trill"
                    ag.social_calls += 1
                    self._record_call(ag, "trill")
                    break

        # Innate FAP #2: Harvestable fruits & amber bark gum foraging
        for fruit in self._fruits:
            if fruit["available"]:
                fxp, fyp, fzp = fruit["pos"]
                if math.hypot(ag.x - fxp, ag.y - fyp) < 0.48 and abs(ag.z - fzp) < 0.70:
                    fruit["available"] = False
                    fruit["regrow_timer"] = 45.0
                    UsdGeom.Imageable(fruit["prim"]).MakeInvisible()
                    ag.reward_pending += 1.0
                    ag.fruits_eaten += 1
                    ag.eating_timer = 1.6
                    break
        if ag.eating_timer <= 0.0:
            for gi, (gx, gy, gz) in enumerate(self._gums):
                if self._gum_cooldowns[gi] <= 0.0 and gz < 1.05 and math.hypot(ag.x - gx, ag.y - gy) < 0.42:
                    self._gum_cooldowns[gi] = 25.0
                    ag.eating_timer = 1.4
                    ag.reward_pending += 0.45
                    ag.fruits_eaten += 1
                    break

        # Innate FAP #3: Stream-bank drinking (dry apron [0.60..0.96] outside deep bed!)
        ds_stream = abs(ag.x - _stream_x(ag.y))
        if 0.60 <= ds_stream <= 0.96 and abs(ag.y) < 7.0 and ag.drinking_timer <= 0.0 and ag.eating_timer <= 0.0:
            ag.drinking_timer = 1.5
            ag.reward_pending += 0.25
            ag.drinks += 1
            # Orient gently toward stream center
            sx_t = _stream_x(ag.y)
            ag.head_yaw = 0.25 if sx_t < ag.x else -0.25

        if behavior_name:
            ag.behavior = behavior_name

        # Apply USD root transform & posed 40-bone UsdSkel animation
        if name in self._roots:
            t_op, r_op = self._roots[name]
            t_op.Set(Gf.Vec3d(ag.x, ag.y, ag.z))
            r_op.Set(math.degrees(ag.yaw_rad))
        if joint_deltas is not None:
            self.apply_pose(name, joint_deltas, pelvis_dz=pelvis_dz, eye_local_xyz=eye_local_xyz)
        return ag

    def _record_call(self, ag: AgentKinematics, kind: str) -> dict:
        self._call_seq += 1
        rec = {"seq": self._call_seq, "caller": ag.name, "kind": kind, "t": round(self._sim_time, 1)}
        ag.last_call_event = rec
        self.recent_call_events = (self.recent_call_events + [rec])[-8:]
        return rec

    def drop_caregiver_treat(self) -> Optional[dict]:
        """Toss a pre-authored fruit treat from Caregiver's hand with parabolic arc."""
        if not self._treats:
            return None
        tr = self._treats[self._treat_cursor % len(self._treats)]
        self._treat_cursor += 1
        cg = self.caregiver
        fx, fy = -math.sin(cg.yaw_rad), math.cos(cg.yaw_rad)
        start_x = cg.x + 0.36 * fx
        start_y = cg.y + 0.36 * fy
        start_z = cg.z + max(0.45, cg.eye_height - 0.36)
        tr["active"] = True
        tr["landed"] = False
        tr["age_s"] = 0.0
        tr["pos"] = [start_x, start_y, start_z]
        tr["vel"] = [1.45 * fx, 1.45 * fy, 1.05]
        tr["t_op"].Set(Gf.Vec3d(start_x, start_y, start_z))
        UsdGeom.Imageable(tr["prim"]).MakeVisible()
        cg.wave_timer = max(cg.wave_timer, 0.9)
        for ag in self.agents.values():
            if math.hypot(cg.x - ag.x, cg.y - ag.y) < 5.5:
                ag.head_yaw = max(-0.75, min(0.75, math.atan2(-(cg.x - ag.x), cg.y - ag.y) - ag.yaw_rad))
                if ag.call_timer <= 0.0 and not ag.sleeping:
                    ag.call_timer = 0.8
                    ag.call_kind = "trill"
                    ag.social_calls += 1
                    self._record_call(ag, "trill")
        return tr

    def step_world_props(self, dt: float = 0.06) -> None:
        self._sim_time += dt

        # Simulate Caregiver-tossed fruit treats under gravity
        for tr in self._treats:
            if not tr["active"]:
                continue
            tr["age_s"] += dt
            if tr["age_s"] > 90.0:
                tr["active"] = False
                tr["landed"] = False
                tr["t_op"].Set(Gf.Vec3d(0.0, 0.0, -5.0))
                UsdGeom.Imageable(tr["prim"]).MakeInvisible()
                continue
            if not tr["landed"]:
                px, py, pz = tr["pos"]
                vx, vy, vz = tr["vel"]
                vz -= 9.81 * dt
                nx = max(-6.7, min(6.7, px + vx * dt))
                ny = max(-6.7, min(6.7, py + vy * dt))
                nz = pz + vz * dt
                gz = self._ground_z(nx, ny) + 0.045
                if nz <= gz:
                    nz = gz
                    vx = vy = vz = 0.0
                    tr["landed"] = True
                tr["pos"] = [nx, ny, nz]
                tr["vel"] = [vx, vy, vz]
                tr["t_op"].Set(Gf.Vec3d(nx, ny, nz))

        # Regrow eaten fruits after 45 s & bark gum patches after 25 s
        for gi in range(len(self._gum_cooldowns)):
            if self._gum_cooldowns[gi] > 0.0:
                self._gum_cooldowns[gi] = max(0.0, self._gum_cooldowns[gi] - dt)
        for fruit in self._fruits:
            if not fruit["available"]:
                fruit["regrow_timer"] -= dt
                if fruit["regrow_timer"] <= 0.0:
                    fruit["available"] = True
                    UsdGeom.Imageable(fruit["prim"]).MakeVisible()

        # Innate FAP #1: Swing hinged pet-flap door open smoothly when any marmoset pushes it
        target_angle = 0.0
        for ag in self.agents.values():
            if abs(ag.x - (-1.5)) < 0.72 and abs(ag.y) < 0.44:
                # +72 deg swings inward (-X) when entering from porch; -72 deg swings outward (+X)
                target_angle = 72.0 if ag.x > -1.5 else -72.0
                break
        self._door_angle_deg += (target_angle - self._door_angle_deg) * min(1.0, 10.0 * dt)
        if self._pet_door_rot_op is not None:
            self._pet_door_rot_op.Set(float(self._door_angle_deg))
        hinge = self.stage.GetPrimAtPath("/World/Cabin/PetDoorHinge")
        if hinge.IsValid():
            attr = hinge.GetAttribute("drive:angular:physics:targetPosition")
            if attr:
                attr.Set(float(self._door_angle_deg))

        # Innate FAP #4a: Paired social allo-grooming between calm nearby troopmates
        names = list(self.agents.keys())
        for i in range(len(names)):
            a = self.agents[names[i]]
            if a.groom_timer > 0.0 or a.eating_timer > 0.0 or a.drinking_timer > 0.0:
                continue
            for j in range(i + 1, len(names)):
                b = self.agents[names[j]]
                if b.groom_timer > 0.0 or b.eating_timer > 0.0 or b.drinking_timer > 0.0:
                    continue
                if math.hypot(a.x - b.x, a.y - b.y) < 0.48:
                    a.groom_timer = 2.6
                    a.groom_role = "groomer"
                    a.groom_partner = b.name
                    a.reward_pending += 0.30
                    b.groom_timer = 2.6
                    b.groom_role = "recipient"
                    b.groom_partner = a.name
                    b.reward_pending += 0.30
                    break

        # Innate FAP #4b: Vocal contact calling ("phee" isolation call / "trill" close call)
        due = [c for c in self._call_queue if c["time"] <= self._sim_time]
        self._call_queue = [c for c in self._call_queue if c["time"] > self._sim_time]
        for ev in due:
            rx = self.agents.get(ev["target"])
            if rx is not None and rx.call_timer <= 0.0:
                rx.call_timer = 1.0
                rx.call_kind = ev["kind"]
                rx.social_calls += 1
                rx.call_cooldown = 7.0
                self._record_call(rx, ev["kind"])

        for a in self.agents.values():
            if a.call_timer > 0.0 or a.call_cooldown > 0.0 or a.sleeping:
                continue
            min_d = 99.0
            nearest = ""
            for b in self.agents.values():
                if b.name == a.name:
                    continue
                d = math.hypot(a.x - b.x, a.y - b.y)
                if d < min_d:
                    min_d = d
                    nearest = b.name
            if min_d > 3.2:
                a.call_timer = 1.1
                a.call_kind = "phee"
                a.call_cooldown = 8.5
                a.social_calls += 1
                self._record_call(a, "phee")
                if nearest:
                    self._call_queue.append({"target": nearest, "kind": "phee", "time": self._sim_time + 0.75})
            elif 0.65 < min_d < 1.85 and a.eating_timer > 0.0:
                a.call_timer = 0.7
                a.call_kind = "trill"
                a.call_cooldown = 7.5
                a.social_calls += 1
                self._record_call(a, "trill")

    def step_caregiver(
        self,
        *,
        fwd_delta: float = 0.0,
        strafe_delta: float = 0.0,
        dyaw: float = 0.0,
        dpitch: float = 0.0,
        crouch: bool = False,
        trigger_wave: bool = False,
        trigger_toss_fruit: bool = False,
        dt: float = 0.06,
    ) -> CaregiverKinematics:
        """Move, look, kneel & wave with the embodied Caregiver avatar (+ auto-open Human Door)."""
        from sanctuary.primate_motor import quat_from_axis_angle, quat_from_euler_xyz

        cg = self.caregiver
        cg.yaw_rad += float(dyaw)
        cg.pitch_rad = max(-1.15, min(0.95, cg.pitch_rad + float(dpitch)))
        cg.crouching = bool(crouch)
        cg.wave_timer = max(0.0, cg.wave_timer - dt)

        # Forward is local +Y, right is local +X
        fx, fy = -math.sin(cg.yaw_rad), math.cos(cg.yaw_rad)
        rx, ry = math.cos(cg.yaw_rad), math.sin(cg.yaw_rad)
        move_x = fx * float(fwd_delta) + rx * float(strafe_delta)
        move_y = fy * float(fwd_delta) + ry * float(strafe_delta)
        nx, ny = cg.x + move_x, cg.y + move_y

        # Outer fence clamp
        lim = 6.70
        nx = max(-lim, min(lim, nx))
        ny = max(-lim, min(lim, ny))

        # Auto-open Human Door when Caregiver approaches (-1.50, -1.27)
        door_dist = math.hypot(nx - (-1.50), ny - (-1.27))
        self.caregiver_near_human_door = door_dist < 0.95
        door_passable = self.human_door_open or self.caregiver_near_human_door

        # Cabin walls with ZERO dead-zone trap (free bidirectional crossing when doorway open!)
        in_hdoor = door_passable and (-1.66 <= ny <= -0.88)
        in_hdoor_tunnel = in_hdoor and (-1.85 <= cg.x <= -1.15)
        was_in = (-5.42 <= cg.x <= -1.52) and (-2.42 <= cg.y <= 2.42)
        if in_hdoor_tunnel:
            nx = max(-5.18, nx)
        elif was_in:
            ny = max(-2.22, min(2.22, ny))
            nx = max(-5.18, nx)
            if nx > -1.72 and not in_hdoor:
                nx = -1.72
        else:
            if -5.74 <= nx <= -1.26 and -2.74 <= ny <= 2.74:
                if in_hdoor and cg.x >= -1.60:
                    pass
                else:
                    dl = abs(nx - (-5.74))
                    dr = abs(-1.26 - nx)
                    db = abs(ny - (-2.74))
                    dn = abs(2.74 - ny)
                    m = min(dl, dr, db, dn)
                    if m == dl:
                        nx = -5.74
                    elif m == dr:
                        nx = -1.26
                    elif m == db:
                        ny = -2.74
                    else:
                        ny = 2.74

        # Solid interior & exterior props (hearth firebox, firewood, trees, bucket)
        cg_r = 0.24
        for box in self._solid_aabbs:
            nx, ny, _ = self._resolve_aabb_push(nx, ny, cg_r, box)
        for tx, ty, tr in TREE_TRUNKS:
            dx, dy = nx - tx, ny - ty
            d = math.hypot(dx, dy)
            if d < tr + cg_r and d > 1e-6:
                nx = tx + (dx / d) * (tr + cg_r)
                ny = ty + (dy / d) * (tr + cg_r)
        dx_b, dy_b = nx - (-0.85), ny - (-1.88)
        d_b = math.hypot(dx_b, dy_b)
        if d_b < 0.24 + cg_r and d_b > 1e-6:
            nx = -0.85 + (dx_b / d_b) * (0.24 + cg_r)
            ny = -1.88 + (dy_b / d_b) * (0.24 + cg_r)

        step_dist = math.hypot(nx - cg.x, ny - cg.y)
        cg.speed = step_dist / max(1e-3, dt)
        cg.x, cg.y = nx, ny
        cg.z = self._ground_z(nx, ny)
        if step_dist > 1e-4:
            cg.walk_phase = (cg.walk_phase + step_dist * 4.2) % (2.0 * math.pi)

        # Keep dynamic Caregiver obstacle synced so marmosets navigate around YOU!
        updated_obs = []
        found_cg = False
        for o in self._obstacles:
            if o.name == "Caregiver":
                updated_obs.append(_CylObstacle("Caregiver", cg.x, cg.y, 0.38, "SOLID"))
                found_cg = True
            else:
                updated_obs.append(o)
        if not found_cg:
            updated_obs.append(_CylObstacle("Caregiver", cg.x, cg.y, 0.38, "SOLID"))
        self._obstacles = updated_obs

        # Smooth kneel / stand eye height interpolation
        tgt_eye = 0.82 if cg.crouching else 1.64
        cg.eye_height += (tgt_eye - cg.eye_height) * min(1.0, 9.0 * dt)

        # Friendly Wave / Call Troop triggers marmoset orientation & trill calls!
        if trigger_wave:
            cg.wave_timer = 2.0
            for ag in self.agents.values():
                d = math.hypot(cg.x - ag.x, cg.y - ag.y)
                if d < 5.0:
                    ag.head_yaw = max(-0.75, min(0.75, math.atan2(-(cg.x - ag.x), cg.y - ag.y) - ag.yaw_rad))
                    if ag.call_timer <= 0.0 and not ag.sleeping:
                        ag.call_timer = 0.8
                        ag.call_kind = "trill"
                        ag.social_calls += 1
                        ag.reward_pending += 0.2
                        self._record_call(ag, "trill")

        if trigger_toss_fruit:
            self.drop_caregiver_treat()

        # Push root transform + light procedural 36-bone walk/kneel/wave animation
        if self._cg_root is not None:
            t_op, r_op = self._cg_root
            t_op.Set(Gf.Vec3d(cg.x, cg.y, cg.z))
            r_op.Set(math.degrees(cg.yaw_rad))

        if self._cg_skel is not None:
            sh = self._cg_skel
            k_frac = max(0.0, min(1.0, (1.64 - cg.eye_height) / (1.64 - 0.82)))
            walk_amp = min(1.0, cg.speed / 1.8) * 0.38
            sw = math.sin(cg.walk_phase) * walk_amp
            deltas: dict[str, np.ndarray] = {
                "thigh_L": quat_from_axis_angle((1.0, 0.0, 0.0), sw + 0.78 * k_frac),
                "shin_L": quat_from_axis_angle((1.0, 0.0, 0.0), -abs(sw) * 0.6 - 1.15 * k_frac),
                "thigh_R": quat_from_axis_angle((1.0, 0.0, 0.0), -sw + 0.78 * k_frac),
                "shin_R": quat_from_axis_angle((1.0, 0.0, 0.0), -abs(sw) * 0.6 - 1.15 * k_frac),
                "upperarm_L": quat_from_axis_angle((1.0, 0.0, 0.0), -sw * 0.55),
            }
            if cg.wave_timer > 0.0:
                w_env = min(1.0, cg.wave_timer * 2.0)
                w_osc = 0.28 * math.sin(cg.wave_timer * 10.5)
                deltas["upperarm_R"] = quat_from_euler_xyz(1.35 * w_env, 0.0, (-0.85 + w_osc) * w_env)
                deltas["forearm_R"] = quat_from_axis_angle((1.0, 0.0, 0.0), 0.75 * w_env)
            else:
                deltas["upperarm_R"] = quat_from_axis_angle((1.0, 0.0, 0.0), sw * 0.55)

            rot_out: list[Gf.Quatf] = []
            for bname, rq in zip(sh.joint_basenames, sh.rest_q):
                dq = deltas.get(bname)
                rot_out.append(_gf_quat_mul(rq, dq) if dq is not None else rq)
            sh.anim.GetRotationsAttr().Set(Vt.QuatfArray(rot_out))
            if sh.rest_t:
                t_out = list(sh.rest_t)
                rt0 = sh.rest_t[0]
                t_out[0] = Gf.Vec3f(float(rt0[0]), float(rt0[1]), float(rt0[2]) - 0.54 * k_frac)
                sh.anim.GetTranslationsAttr().Set(Vt.Vec3fArray(t_out))

        return cg

    def caregiver_eye_pose(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        """First-person Caregiver eye camera placed 0.20 m ahead of face (zero head clipping!)."""
        cg = self.caregiver
        fx, fy = -math.sin(cg.yaw_rad), math.cos(cg.yaw_rad)
        cp, sp = math.cos(cg.pitch_rad), math.sin(cg.pitch_rad)
        cam_x = cg.x + 0.20 * fx
        cam_y = cg.y + 0.20 * fy
        cam_z = cg.z + cg.eye_height
        tgt_x = cam_x + 2.0 * fx * cp
        tgt_y = cam_y + 2.0 * fy * cp
        tgt_z = cam_z + 2.0 * sp
        return (cam_x, cam_y, cam_z), (tgt_x, tgt_y, tgt_z)

    def marmoset_eye_pose(self, name: str) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        """First-person Marmoset eye camera placed 0.065 m ahead of face (zero fur/head clipping!)."""
        ag = self.agents[name]
        ey, ez = ag.eye_local_yz
        bfx, bfy = -math.sin(ag.yaw_rad), math.cos(ag.yaw_rad)
        gyaw = ag.yaw_rad + ag.head_yaw
        gpitch = ag.head_pitch
        cp, sp = math.cos(gpitch), math.sin(gpitch)
        gfx, gfy, gfz = -math.sin(gyaw) * cp, math.cos(gyaw) * cp, sp
        cam_x = ag.x + ey * bfx + 0.065 * gfx
        cam_y = ag.y + ey * bfy + 0.065 * gfy
        cam_z = max(ag.z + 0.08, ag.z + ez + 0.015 + 0.065 * gfz)
        return (cam_x, cam_y, cam_z), (cam_x + 2.0 * gfx, cam_y + 2.0 * gfy, cam_z + 2.0 * gfz)

    def positions_array(self) -> np.ndarray:
        return np.array([[self.agents[n].x, self.agents[n].y, self.agents[n].z + 0.1] for n in ("momo", "pip", "kiki", "luna")], dtype=np.float32)

    def down_speeds_array(self) -> np.ndarray:
        return np.array([max(0.0, -self.agents[n].vel_xyz[2]) for n in ("momo", "pip", "kiki", "luna")], dtype=np.float32)
