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
"""Pure-NumPy deterministic physics-based discovery challenges (Waves 3 & 4).

Implements 10 lightweight embodied mechanisms sized for 0.24 m marmosets and
high-contrast readability at 64x64 stereo RGB, with zero changes to Holofield
neural brains and `< 0.5 ms/tick` CPU cost:
  Tier 1:
    1. Spring-loaded resistive PetDoorFlap (1-DOF torsion ODE; blocks until |theta| >= 38 deg).
    2. Rolling & drop-to-crack NutPod_0..2 (slope gravity, brook drift, z_drop >= 0.30 m cracks open).
    3. Rocking BirchFootlog across brook at y=-1.65 (1-DOF roll spring ODE; |roll| > 22 deg splashes).
    4. Homeostatic microclimate + radiant hearth burn zone (handled in env_sensors.py).
  Tier 2:
    5. Hinged-lid (porch) & opaque sliding-cover (clearing) forage puzzle boxes.
    6. Counterweighted canopy rope-pull basket (1-DOF pulley ODE + 5 s ratchet pawl).
    7. Pushable cedar StepBlock_0..1 (+0.24 m elevation!) & RollLog_0.
    8. Weighted SeesawPlank on stone fulcrum (1-DOF lever ODE, +-22 deg).
  Tier 3:
    9. Cooperative dual-pull CoopFeeder (0.90 m spacing; solo tilts halfway, pair drops 2 fruits!).
   10. Egocentric binaural audio_ego (inverse-square + -8 dB cabin-wall occlusion).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from pxr import Gf, Usd, UsdGeom

from sanctuary.scene_builder import _stream_x, _terrain_height


@dataclass
class NutPodState:
    name: str
    x: float
    y: float
    z: float
    vx: float = 0.0
    vy: float = 0.0
    vz: float = 0.0
    radius: float = 0.05
    cracked: bool = False
    eaten: bool = False
    peak_z_air: float = 0.0
    grounded: bool = True
    root_t: object = None
    shell_l_t: object = None
    shell_r_t: object = None
    kernel_prim: object = None


@dataclass
class StepBlockState:
    name: str
    x: float
    y: float
    z: float
    half_xy: float = 0.13
    height: float = 0.24
    root_t: object = None


@dataclass
class RollLogState:
    name: str
    x: float
    y: float
    z: float
    yaw_rad: float = 0.0
    radius: float = 0.11
    length: float = 0.36
    vx: float = 0.0
    vy: float = 0.0
    root_t: object = None
    root_rz: object = None


@dataclass
class SoundEvent:
    band: str  # "troop_call", "caregiver", "mech_impact", "water_wind"
    x: float
    y: float
    z: float
    amp: float
    ttl: float = 0.35


class DiscoveryPhysicsEngine:
    """Deterministic lightweight physics engine for all 10 Sanctuary discovery challenges."""

    def __init__(self, stage: Usd.Stage) -> None:
        self.stage = stage
        self._sim_time: float = 0.0

        # 1) Resistive PetDoorFlap 1-DOF damped torsion spring
        self.pet_door_deg: float = 0.0
        self.pet_door_vel: float = 0.0
        self._pet_door_rot_op = None
        self._pet_door_hinge_attr = None
        fp = stage.GetPrimAtPath("/World/Cabin/PetDoorFlap")
        if fp.IsValid():
            for op in UsdGeom.Xformable(fp).GetOrderedXformOps():
                if op.GetOpType() == UsdGeom.XformOp.TypeRotateY:
                    self._pet_door_rot_op = op
                    break
        hp = stage.GetPrimAtPath("/World/Cabin/PetDoorHinge")
        if hp.IsValid():
            self._pet_door_hinge_attr = hp.GetAttribute("drive:angular:physics:targetPosition")

        # 2) Rolling & drop-to-crack NutPod_0..2
        self.nuts: list[NutPodState] = []
        nut_spawns = (
            ("NutPod_0", 0.55, 2.05, 0.39),
            ("NutPod_1", 1.45, 2.45, _terrain_height(1.45, 2.45) + 0.05),
            ("NutPod_2", -0.20, -1.65, _terrain_height(-0.20, -1.65) + 0.05),
        )
        for nm, nx, ny, nz in nut_spawns:
            rp = stage.GetPrimAtPath(f"/World/Discovery/{nm}")
            if not rp.IsValid():
                continue
            r_ops = UsdGeom.Xformable(rp).GetOrderedXformOps()
            sl = stage.GetPrimAtPath(f"/World/Discovery/{nm}/ShellL")
            sr = stage.GetPrimAtPath(f"/World/Discovery/{nm}/ShellR")
            kp = stage.GetPrimAtPath(f"/World/Discovery/{nm}/Kernel")
            self.nuts.append(
                NutPodState(
                    name=nm, x=nx, y=ny, z=nz, peak_z_air=nz,
                    root_t=r_ops[0] if r_ops else None,
                    shell_l_t=UsdGeom.Xformable(sl).GetOrderedXformOps()[0] if sl.IsValid() else None,
                    shell_r_t=UsdGeom.Xformable(sr).GetOrderedXformOps()[0] if sr.IsValid() else None,
                    kernel_prim=kp if kp.IsValid() else None,
                )
            )

        # 3) Rocking BirchFootlog across brook at y=-1.65 (spans dry bank to dry bank)
        self.footlog_y: float = -1.65
        self.footlog_x: float = _stream_x(self.footlog_y)
        self.footlog_half_len: float = 1.12
        self.footlog_half_w: float = 0.095
        self.footlog_roll_deg: float = 0.0
        self.footlog_roll_vel: float = 0.0
        self._footlog_rx_op = None
        bfp = stage.GetPrimAtPath("/World/Discovery/BirchFootlog")
        if bfp.IsValid():
            for op in UsdGeom.Xformable(bfp).GetOrderedXformOps():
                if op.GetOpType() == UsdGeom.XformOp.TypeRotateX:
                    self._footlog_rx_op = op
                    break

        # 5a) Hinged-lid forage puzzle box (porch)
        self.hinged_box_pos = (-0.75, 0.45, 0.08)
        self.hinged_lid_deg: float = 0.0
        self.hinged_lid_vel: float = 0.0
        self.hinged_reward_available: bool = True
        self._hinged_rot_op = None
        self._hinged_fruit_prim = stage.GetPrimAtPath("/World/Discovery/PuzzleBoxHinged/RewardFruit")
        lp = stage.GetPrimAtPath("/World/Discovery/PuzzleBoxHinged/LidPivot")
        if lp.IsValid():
            for op in UsdGeom.Xformable(lp).GetOrderedXformOps():
                if op.GetOpType() == UsdGeom.XformOp.TypeRotateY:
                    self._hinged_rot_op = op
                    break

        # 5b) Opaque sliding-cover forage puzzle box (clearing)
        self.slider_box_pos = (1.85, -0.45, _terrain_height(1.85, -0.45))
        self.slider_u: float = 0.0  # [0..0.22 m]
        self.slider_reward_available: bool = True
        self._slider_t_op = None
        self._slider_fruit_prim = stage.GetPrimAtPath("/World/Discovery/PuzzleBoxSlider/RewardFruit")
        slp = stage.GetPrimAtPath("/World/Discovery/PuzzleBoxSlider/SliderLid")
        if slp.IsValid():
            for op in reversed(UsdGeom.Xformable(slp).GetOrderedXformOps()):
                if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
                    self._slider_t_op = op
                    break

        # 6) Counterweighted canopy rope-pull basket
        self.pulley_anchor = (2.05, 3.65, 2.35)
        self.pulley_toggle_xy = (2.05, 3.65 - 0.85)
        self.pulley_basket_z: float = 1.45  # [0.18..1.45]
        self.pulley_vel: float = 0.0
        self.pulley_ratchet_timer: float = 0.0
        self.pulley_reward_available: bool = True
        self._pulley_basket_t = None
        self._pulley_cw_t = None
        self._pulley_basket_rope_s = None
        self._pulley_cw_rope_s = None
        self._pulley_fruit_prim = stage.GetPrimAtPath("/World/Discovery/PulleyBasket/Basket/Fruit")
        bp = stage.GetPrimAtPath("/World/Discovery/PulleyBasket/Basket")
        if bp.IsValid():
            ops = UsdGeom.Xformable(bp).GetOrderedXformOps()
            self._pulley_basket_t = ops[0] if ops else None
        cp = stage.GetPrimAtPath("/World/Discovery/PulleyBasket/Counterweight")
        if cp.IsValid():
            ops = UsdGeom.Xformable(cp).GetOrderedXformOps()
            self._pulley_cw_t = ops[0] if ops else None
        brp = stage.GetPrimAtPath("/World/Discovery/PulleyBasket/BasketRope")
        if brp.IsValid():
            for op in UsdGeom.Xformable(brp).GetOrderedXformOps():
                if op.GetOpType() == UsdGeom.XformOp.TypeScale:
                    self._pulley_basket_rope_s = op
                    break
        crp = stage.GetPrimAtPath("/World/Discovery/PulleyBasket/CounterweightRope")
        if crp.IsValid():
            for op in UsdGeom.Xformable(crp).GetOrderedXformOps():
                if op.GetOpType() == UsdGeom.XformOp.TypeScale:
                    self._pulley_cw_rope_s = op
                    break

        # 7) Pushable cedar stepping blocks & rollable birch log
        self.blocks: list[StepBlockState] = []
        for nm, bx, by, bz in (
            ("StepBlock_0", -3.25, -1.78, 0.04),
            ("StepBlock_1", 0.45, 0.85, _terrain_height(0.45, 0.85)),
        ):
            sbp = stage.GetPrimAtPath(f"/World/Discovery/{nm}")
            if sbp.IsValid():
                ops = UsdGeom.Xformable(sbp).GetOrderedXformOps()
                self.blocks.append(StepBlockState(name=nm, x=bx, y=by, z=bz, root_t=ops[0] if ops else None))

        self.roll_log: Optional[RollLogState] = None
        rlp = stage.GetPrimAtPath("/World/Discovery/RollLog_0")
        if rlp.IsValid():
            ops = UsdGeom.Xformable(rlp).GetOrderedXformOps()
            rx, ry = 1.25, 0.25
            self.roll_log = RollLogState(
                name="RollLog_0", x=rx, y=ry, z=_terrain_height(rx, ry) + 0.11,
                root_t=ops[0] if len(ops) >= 1 else None,
                root_rz=ops[1] if len(ops) >= 2 else None,
            )

        # 8) Weighted seesaw plank lever
        self.seesaw_pos = (1.15, -1.25, _terrain_height(1.15, -1.25))
        self.seesaw_half_len: float = 0.70
        self.seesaw_half_w: float = 0.11
        self.seesaw_deg: float = 0.0
        self.seesaw_vel: float = 0.0
        self._seesaw_ry_op = None
        ssp = stage.GetPrimAtPath("/World/Discovery/SeesawPlank/BeamPivot")
        if ssp.IsValid():
            for op in UsdGeom.Xformable(ssp).GetOrderedXformOps():
                if op.GetOpType() == UsdGeom.XformOp.TypeRotateY:
                    self._seesaw_ry_op = op
                    break

        # 9) Cooperative dual-pull feeder (0.90 m apart; solo pulls cannot unlatch!)
        self.coop_pos = (2.15, 0.40, _terrain_height(2.15, 0.40))
        self.coop_toggles = [(2.15 - 0.45, 0.40), (2.15 + 0.45, 0.40)]
        self.coop_bar_deg: float = 0.0
        self.coop_hold_s: float = 0.0
        self.coop_unlatched: bool = False
        self.coop_cooldown_s: float = 0.0
        self._coop_bar_ry_op = None
        self._coop_fruits = [
            stage.GetPrimAtPath(f"/World/Discovery/CoopFeeder/RewardFruit_{i}") for i in range(2)
        ]
        cbp = stage.GetPrimAtPath("/World/Discovery/CoopFeeder/BalanceBar")
        if cbp.IsValid():
            for op in UsdGeom.Xformable(cbp).GetOrderedXformOps():
                if op.GetOpType() == UsdGeom.XformOp.TypeRotateY:
                    self._coop_bar_ry_op = op
                    break

        # 10) Ephemeral binaural acoustic event queue
        self.sound_events: list[SoundEvent] = []
        self._tree_specs = ((1.30, 3.30, 1.00), (-0.40, -4.10, 0.92), (5.20, -2.70, 0.88))

    def emit_sound(self, band: str, x: float, y: float, z: float, amp: float = 1.0, ttl: float = 0.35) -> None:
        self.sound_events.append(SoundEvent(band=band, x=float(x), y=float(y), z=float(z), amp=float(amp), ttl=float(ttl)))
        if len(self.sound_events) > 32:
            self.sound_events = self.sound_events[-32:]

    def is_pet_door_passable(self) -> bool:
        return abs(self.pet_door_deg) >= 38.0

    def apply_pet_door_push(self, force_x: float, dt: float) -> tuple[float, float]:
        """Apply pushing torque from an agent contacting the flap -> `(tactile_force, tactile_yield)`."""
        # Torque balances against spring k=4.5, damping c=1.8, inertia I=0.14
        tau = float(force_x) * 6.5
        self.pet_door_vel += (tau / 0.14) * dt
        return min(1.0, abs(float(force_x))), (0.65 if abs(self.pet_door_deg) < 72.0 else 0.0)

    def support_height_and_tilt(self, x: float, y: float) -> tuple[Optional[float], float, float]:
        """Return `(elevated_z_or_None, roll_rad, pitch_rad)` for blocks, footlog & seesaw."""
        # Pushable stepping blocks (+0.24 m!)
        for blk in self.blocks:
            if abs(x - blk.x) <= blk.half_xy + 0.05 and abs(y - blk.y) <= blk.half_xy + 0.05:
                return blk.z + blk.height, 0.0, 0.0
        # Rocking birch footlog across brook
        if abs(x - self.footlog_x) <= self.footlog_half_len and abs(y - self.footlog_y) <= self.footlog_half_w:
            if abs(self.footlog_roll_deg) <= 22.0:
                return 0.085, math.radians(self.footlog_roll_deg), 0.0
            return None, math.radians(self.footlog_roll_deg), 0.0
        # Seesaw plank lever
        sx, sy, sz = self.seesaw_pos
        if abs(x - sx) <= self.seesaw_half_len and abs(y - sy) <= self.seesaw_half_w:
            rad = math.radians(self.seesaw_deg)
            z_on = sz + 0.285 - (x - sx) * math.sin(rad)
            return z_on, 0.0, rad
        return None, 0.0, 0.0

    def _compute_coop_pull(self, agents: dict, caregiver, inputs: dict) -> tuple[float, float]:
        """Compute left and right simultaneous pull forces `[0..0.65]` (`> 1.0` required!)."""
        f_l = 0.0
        f_r = 0.0
        actors = [(ag.x, ag.y, float(inputs.get(nm, {}).get("interact", 0.0))) for nm, ag in agents.items()]
        if caregiver is not None:
            cg_int = -1.0 if bool(getattr(caregiver, "_interacting", False)) else 0.0
            actors.append((caregiver.x, caregiver.y, cg_int))
        for ax, ay, act in actors:
            if act >= -0.25:
                continue
            strength = min(0.65, abs(act) * 0.65)
            if math.hypot(ax - self.coop_toggles[0][0], ay - self.coop_toggles[0][1]) < 0.42:
                f_l = max(f_l, strength)
            if math.hypot(ax - self.coop_toggles[1][0], ay - self.coop_toggles[1][1]) < 0.42:
                f_r = max(f_r, strength)
        return f_l, f_r

    def compute_audio_ego(self, x: float, y: float, z: float, yaw_rad: float, *, weather_wind: float = 0.1) -> dict[str, list[float]]:
        """Strictly egocentric binaural `[L, R, front]` levels across 4 bands."""
        in_cab = (-5.45 <= x <= -1.55) and (-2.45 <= y <= 2.45)
        fx, fy = -math.sin(yaw_rad), math.cos(yaw_rad)
        rx, ry = math.cos(yaw_rad), math.sin(yaw_rad)
        out = {
            "troop_call": [0.0, 0.0, 0.0],
            "caregiver": [0.0, 0.0, 0.0],
            "mech_impact": [0.0, 0.0, 0.0],
            "water_wind": [0.0, 0.0, 0.0],
        }
        # Ambient brook & wind cue
        sx_b = _stream_x(y)
        d_brook = abs(x - sx_b)
        b_amp = (0.35 / (1.0 + 0.18 * d_brook * d_brook)) * (0.40 if in_cab else 1.0)
        dot_r_b = rx * (1.0 if sx_b >= x else -1.0)
        dot_f_b = fx * (1.0 if sx_b >= x else -1.0)
        out["water_wind"] = [
            round(min(1.0, b_amp * max(0.25, 0.65 - 0.35 * dot_r_b) + 0.12 * weather_wind), 3),
            round(min(1.0, b_amp * max(0.25, 0.65 + 0.35 * dot_r_b) + 0.12 * weather_wind), 3),
            round(dot_f_b, 3),
        ]
        for ev in self.sound_events:
            if ev.band not in out:
                continue
            dx, dy = ev.x - x, ev.y - y
            d2 = dx * dx + dy * dy + (ev.z - z) ** 2
            d = math.sqrt(d2) + 1e-4
            ev_in_cab = (-5.45 <= ev.x <= -1.55) and (-2.45 <= ev.y <= 2.45)
            # -8 dB (~0.398x) attenuation across opaque cabin walls
            wall_atten = 0.398 if (ev_in_cab != in_cab) else 1.0
            gain = (ev.amp * wall_atten) / (1.0 + 0.25 * d2)
            dot_r = (dx * rx + dy * ry) / d
            dot_f = (dx * fx + dy * fy) / d
            cur = out[ev.band]
            cur[0] = round(min(1.0, cur[0] + gain * max(0.2, 0.65 - 0.40 * dot_r)), 3)
            cur[1] = round(min(1.0, cur[1] + gain * max(0.2, 0.65 + 0.40 * dot_r)), 3)
            if abs(dot_f) > abs(cur[2]):
                cur[2] = round(dot_f, 3)
        return out

    def step(
        self,
        agents: dict,
        caregiver,
        *,
        dt: float = 0.06,
        instinct_assist: float = 1.0,
        agent_inputs: Optional[dict] = None,
    ) -> dict[str, dict]:
        """Advance all 10 discovery physics ODEs and return per-agent tactile/reward deltas."""
        self._sim_time += dt
        inputs = agent_inputs or {}
        per_agent: dict[str, dict] = {
            nm: {"tactile_force": 0.0, "tactile_yield": 0.0, "holding_load": 0.0, "reward": 0.0, "splash": False}
            for nm in agents
        }

        # Age sound events
        self.sound_events = [e for e in self.sound_events if e.ttl > dt]
        for e in self.sound_events:
            e.ttl -= dt

        # 1) Spring-loaded resistive PetDoorFlap (1-DOF torsion ODE)
        if instinct_assist >= 0.5:
            # Showcase FAP mode: auto-swing cleanly near door
            target_deg = 0.0
            for ag in agents.values():
                if abs(ag.x - (-1.5)) < 0.72 and abs(ag.y) < 0.44:
                    target_deg = 72.0 if ag.x > -1.5 else -72.0
                    break
            self.pet_door_deg += (target_deg - self.pet_door_deg) * min(1.0, 10.0 * dt)
            self.pet_door_vel = 0.0
        else:
            # Discovery mode: requires real sustained push torque against spring return!
            tau_push = 0.0
            for nm, ag in agents.items():
                if abs(ag.x - (-1.50)) < 0.34 and abs(ag.y) < 0.36:
                    inp = inputs.get(nm, {})
                    fwd = float(inp.get("fwd", 0.0))
                    inter = float(inp.get("interact", 0.0))
                    fx = -math.sin(ag.yaw_rad)
                    push_dir = 1.0 if ag.x > -1.50 else -1.0
                    effort = max(0.0, fwd * (fx * (-push_dir))) + max(0.0, inter)
                    if effort > 0.15:
                        # Entering from porch (+X -> -X) swings flap inward (+deg)
                        tau_push += push_dir * min(1.0, effort) * 5.8
                        per_agent[nm]["tactile_force"] = max(per_agent[nm]["tactile_force"], min(1.0, effort))
                        per_agent[nm]["tactile_yield"] = max(per_agent[nm]["tactile_yield"], 0.65 if abs(self.pet_door_deg) < 74.0 else 0.0)
            k_spr, c_dmp, inertia = 4.2, 1.5, 0.12
            acc = (tau_push - k_spr * math.radians(self.pet_door_deg) - c_dmp * self.pet_door_vel) / inertia
            self.pet_door_vel += acc * dt
            prev_open = abs(self.pet_door_deg) >= 12.0
            self.pet_door_deg = max(-78.0, min(78.0, self.pet_door_deg + math.degrees(self.pet_door_vel * dt)))
            if abs(self.pet_door_deg) >= 77.5:
                self.pet_door_vel *= -0.25
            if prev_open and abs(self.pet_door_deg) < 12.0:
                self.emit_sound("mech_impact", -1.50, 0.0, 0.45, amp=0.55)

        if self._pet_door_rot_op is not None:
            self._pet_door_rot_op.Set(float(self.pet_door_deg))
        if self._pet_door_hinge_attr:
            self._pet_door_hinge_attr.Set(float(self.pet_door_deg))

        # 2) Rolling & drop-to-crack NutPod_0..2
        eps = 0.06
        for nut in self.nuts:
            if nut.eaten:
                continue
            # Agent push / eat kernel
            for nm, ag in agents.items():
                d_xy = math.hypot(ag.x - nut.x, ag.y - nut.y)
                if d_xy < 0.28 and abs(ag.z - (nut.z - nut.radius)) < 0.28:
                    inter = float(inputs.get(nm, {}).get("interact", 0.0))
                    if nut.cracked and (inter < -0.15 or instinct_assist >= 0.5):
                        nut.eaten = True
                        per_agent[nm]["reward"] += 1.6
                        ag.reward_pending += 1.6
                        ag.fruits_eaten += 1
                        if nut.kernel_prim is not None and nut.kernel_prim.IsValid():
                            UsdGeom.Imageable(nut.kernel_prim).MakeInvisible()
                        break
                    # Push nut horizontally away from agent
                    dx, dy = nut.x - ag.x, nut.y - ag.y
                    dn = max(1e-4, math.hypot(dx, dy))
                    push_s = 0.85 if inter > 0.1 else 0.45
                    nut.vx += (dx / dn) * push_s * dt * 4.0
                    nut.vy += (dy / dn) * push_s * dt * 4.0
                    per_agent[nm]["tactile_force"] = max(per_agent[nm]["tactile_force"], 0.45)
                    per_agent[nm]["tactile_yield"] = max(per_agent[nm]["tactile_yield"], 0.85)
            # Slope gravity + ground support (including Stump_0 top!)
            gz = _terrain_height(nut.x, nut.y)
            if math.hypot(nut.x - 0.55, nut.y - 2.05) < 0.36:
                gz = max(gz, 0.34)
            floor_z = gz + nut.radius
            if nut.z > floor_z + 0.005 or nut.vz > 0.0:
                nut.grounded = False
                nut.peak_z_air = max(nut.peak_z_air, nut.z)
                nut.vz -= 9.81 * dt
            else:
                nut.grounded = True
                gx_s = (_terrain_height(nut.x + eps, nut.y) - _terrain_height(nut.x - eps, nut.y)) / (2.0 * eps)
                gy_s = (_terrain_height(nut.x, nut.y + eps) - _terrain_height(nut.x, nut.y - eps)) / (2.0 * eps)
                nut.vx -= gx_s * 5.0 * dt
                nut.vy -= gy_s * 5.0 * dt
                nut.vx *= math.exp(-2.2 * dt)
                nut.vy *= math.exp(-2.2 * dt)
                # Brook downstream drift if knocked into water!
                if abs(nut.x - _stream_x(nut.y)) < 0.65:
                    nut.vy -= 0.45 * dt

            nut.x = max(-6.8, min(6.8, nut.x + nut.vx * dt))
            nut.y = max(-6.8, min(6.8, nut.y + nut.vy * dt))
            nut.z += nut.vz * dt
            if nut.z <= floor_z:
                drop_h = nut.peak_z_air - floor_z
                impact_v = abs(nut.vz)
                nut.z = floor_z
                if not nut.grounded and (drop_h >= 0.30 or impact_v >= 2.1):
                    if not nut.cracked:
                        nut.cracked = True
                        self.emit_sound("mech_impact", nut.x, nut.y, nut.z, amp=0.95)
                        if nut.shell_l_t is not None:
                            nut.shell_l_t.Set(Gf.Vec3d(-0.042, 0.0, 0.0))
                        if nut.shell_r_t is not None:
                            nut.shell_r_t.Set(Gf.Vec3d(0.042, 0.0, 0.0))
                        if nut.kernel_prim is not None and nut.kernel_prim.IsValid():
                            UsdGeom.Imageable(nut.kernel_prim).MakeVisible()
                    nut.vz = impact_v * 0.25
                else:
                    nut.vz = 0.0
                nut.peak_z_air = nut.z
                nut.grounded = True
            if nut.root_t is not None:
                nut.root_t.Set(Gf.Vec3d(nut.x, nut.y, nut.z))

        # 3) Rocking BirchFootlog across brook (1-DOF roll spring ODE)
        tau_log = 0.0
        for nm, ag in agents.items():
            if abs(ag.x - self.footlog_x) <= self.footlog_half_len and abs(ag.y - self.footlog_y) <= self.footlog_half_w:
                lat = ag.y - self.footlog_y
                tau_log += lat * 14.0
                if abs(self.footlog_roll_deg) > 22.0:
                    per_agent[nm]["splash"] = True
                    self.emit_sound("water_wind", ag.x, ag.y, 0.0, amp=0.85)
        log_acc = (tau_log - 2.6 * math.radians(self.footlog_roll_deg) - 0.85 * self.footlog_roll_vel) / 0.14
        self.footlog_roll_vel += log_acc * dt
        self.footlog_roll_deg = max(-35.0, min(35.0, self.footlog_roll_deg + math.degrees(self.footlog_roll_vel * dt)))
        if self._footlog_rx_op is not None:
            self._footlog_rx_op.Set(float(self.footlog_roll_deg))

        # 5a) Hinged-lid forage puzzle box (porch)
        tau_lid = 0.0
        hx, hy, hz = self.hinged_box_pos
        for nm, ag in agents.items():
            if math.hypot(ag.x - hx, ag.y - hy) < 0.36:
                inter = float(inputs.get(nm, {}).get("interact", 0.0))
                if inter > 0.2:
                    tau_lid += inter * 4.5
                    per_agent[nm]["tactile_force"] = max(per_agent[nm]["tactile_force"], inter)
                    per_agent[nm]["tactile_yield"] = max(per_agent[nm]["tactile_yield"], 0.75)
                if self.hinged_lid_deg >= 75.0 and self.hinged_reward_available and (inter < -0.1 or instinct_assist >= 0.5):
                    self.hinged_reward_available = False
                    per_agent[nm]["reward"] += 1.5
                    ag.reward_pending += 1.5
                    ag.fruits_eaten += 1
                    if self._hinged_fruit_prim.IsValid():
                        UsdGeom.Imageable(self._hinged_fruit_prim).MakeInvisible()
        if caregiver is not None and bool(getattr(caregiver, "_interacting", False)):
            if math.hypot(caregiver.x - hx, caregiver.y - hy) < 0.95:
                tau_lid = 5.0 if self.hinged_lid_deg < 60.0 else -5.0
        # Over-center gravity holds lid open past 90 deg!
        grav_lid = -1.6 * math.cos(math.radians(self.hinged_lid_deg))
        lid_acc = (tau_lid + grav_lid - 0.9 * self.hinged_lid_vel) / 0.12
        self.hinged_lid_vel += lid_acc * dt
        self.hinged_lid_deg = max(0.0, min(115.0, self.hinged_lid_deg + math.degrees(self.hinged_lid_vel * dt)))
        if self.hinged_lid_deg in (0.0, 115.0):
            self.hinged_lid_vel = 0.0
        if self._hinged_rot_op is not None:
            self._hinged_rot_op.Set(float(-self.hinged_lid_deg))

        # 5b) Opaque sliding-cover forage puzzle box (clearing)
        sx, sy, sz = self.slider_box_pos
        for nm, ag in agents.items():
            if math.hypot(ag.x - sx, ag.y - sy) < 0.36:
                inter = float(inputs.get(nm, {}).get("interact", 0.0))
                if inter > 0.2:
                    self.slider_u = min(0.22, self.slider_u + 0.32 * inter * dt)
                    per_agent[nm]["tactile_force"] = max(per_agent[nm]["tactile_force"], inter)
                    per_agent[nm]["tactile_yield"] = max(per_agent[nm]["tactile_yield"], 0.70 if self.slider_u < 0.22 else 0.0)
                if self.slider_u >= 0.16 and self.slider_reward_available and (inter < -0.1 or instinct_assist >= 0.5):
                    self.slider_reward_available = False
                    per_agent[nm]["reward"] += 1.5
                    ag.reward_pending += 1.5
                    ag.fruits_eaten += 1
                    if self._slider_fruit_prim.IsValid():
                        UsdGeom.Imageable(self._slider_fruit_prim).MakeInvisible()
        if caregiver is not None and bool(getattr(caregiver, "_interacting", False)):
            if math.hypot(caregiver.x - sx, caregiver.y - sy) < 0.95:
                self.slider_u = 0.22 if self.slider_u < 0.11 else 0.0
        if self._slider_t_op is not None:
            self._slider_t_op.Set(Gf.Vec3d(self.slider_u, 0.0, 0.0))

        # 6) Counterweighted canopy rope-pull basket (5 s ratchet pawl!)
        pull_f = 0.0
        for nm, ag in agents.items():
            if math.hypot(ag.x - self.pulley_toggle_xy[0], ag.y - self.pulley_toggle_xy[1]) < 0.42:
                inter = float(inputs.get(nm, {}).get("interact", 0.0))
                if inter < -0.25:
                    pull_f += abs(inter) * 14.0
                    per_agent[nm]["holding_load"] = max(per_agent[nm]["holding_load"], min(1.0, abs(inter) * 0.7))
                    per_agent[nm]["tactile_yield"] = max(per_agent[nm]["tactile_yield"], 0.8)
            if self.pulley_basket_z <= 0.36 and self.pulley_reward_available:
                if math.hypot(ag.x - self.pulley_anchor[0], ag.y - self.pulley_anchor[1]) < 0.45:
                    self.pulley_reward_available = False
                    per_agent[nm]["reward"] += 1.8
                    ag.reward_pending += 1.8
                    ag.fruits_eaten += 1
                    if self._pulley_fruit_prim.IsValid():
                        UsdGeom.Imageable(self._pulley_fruit_prim).MakeInvisible()
        if pull_f > 0.0:
            self.pulley_ratchet_timer = 5.0
            self.pulley_basket_z = max(0.18, self.pulley_basket_z - 0.52 * dt)
        elif self.pulley_ratchet_timer > 0.0:
            self.pulley_ratchet_timer = max(0.0, self.pulley_ratchet_timer - dt)
        else:
            self.pulley_basket_z = min(1.45, self.pulley_basket_z + 0.32 * dt)
        if self._pulley_basket_t is not None:
            self._pulley_basket_t.Set(Gf.Vec3d(0.0, 0.0, self.pulley_basket_z))
        if self._pulley_basket_rope_s is not None:
            self._pulley_basket_rope_s.Set(
                Gf.Vec3f(1.0, 1.0, max(0.05, self.pulley_anchor[2] - (self.pulley_basket_z + 0.24)))
            )
        cw_z = 2.05 - (self.pulley_basket_z - 0.18) * 0.85
        if self._pulley_cw_t is not None:
            self._pulley_cw_t.Set(Gf.Vec3d(0.0, -0.42, cw_z))
        if self._pulley_cw_rope_s is not None:
            self._pulley_cw_rope_s.Set(
                Gf.Vec3f(1.0, 1.0, max(0.05, self.pulley_anchor[2] - (cw_z + 0.06)))
            )

        # 7) Pushable cedar StepBlock_0..1 & RollLog_0
        for blk in self.blocks:
            for nm, ag in agents.items():
                dx, dy = blk.x - ag.x, blk.y - ag.y
                d = math.hypot(dx, dy)
                inter = float(inputs.get(nm, {}).get("interact", 0.0))
                if d < blk.half_xy + 0.24 and abs(ag.z - blk.z) < 0.18 and inter > 0.2:
                    dn = max(1e-4, d)
                    nx = max(-6.6, min(6.6, blk.x + (dx / dn) * 0.42 * inter * dt))
                    ny = max(-6.6, min(6.6, blk.y + (dy / dn) * 0.42 * inter * dt))
                    blk.x, blk.y = nx, ny
                    blk.z = 0.04 if (-5.45 <= nx <= -1.55 and -2.45 <= ny <= 2.45) else _terrain_height(nx, ny)
                    if blk.root_t is not None:
                        blk.root_t.Set(Gf.Vec3d(blk.x, blk.y, blk.z))
                    per_agent[nm]["tactile_force"] = max(per_agent[nm]["tactile_force"], inter)
                    per_agent[nm]["tactile_yield"] = max(per_agent[nm]["tactile_yield"], 0.55)
        if self.roll_log is not None:
            rl = self.roll_log
            for nm, ag in agents.items():
                dx, dy = rl.x - ag.x, rl.y - ag.y
                d = math.hypot(dx, dy)
                inter = float(inputs.get(nm, {}).get("interact", 0.0))
                if d < 0.34 and inter > 0.15:
                    dn = max(1e-4, d)
                    rl.vx += (dx / dn) * 0.85 * inter * dt * 3.0
                    rl.vy += (dy / dn) * 0.85 * inter * dt * 3.0
            rl.vx *= math.exp(-3.0 * dt)
            rl.vy *= math.exp(-3.0 * dt)
            rl.x = max(-6.6, min(6.6, rl.x + rl.vx * dt))
            rl.y = max(-6.6, min(6.6, rl.y + rl.vy * dt))
            rl.z = _terrain_height(rl.x, rl.y) + rl.radius
            if rl.root_t is not None:
                rl.root_t.Set(Gf.Vec3d(rl.x, rl.y, rl.z))

        # 8) Weighted SeesawPlank lever ODE (+-22 deg)
        tau_ss = 0.0
        ssx, ssy, _ = self.seesaw_pos
        for ag in agents.values():
            if abs(ag.x - ssx) <= self.seesaw_half_len and abs(ag.y - ssy) <= self.seesaw_half_w:
                tau_ss += (ag.x - ssx) * 4.8
        ss_acc = (tau_ss - 1.8 * math.radians(self.seesaw_deg) - 0.9 * self.seesaw_vel) / 0.18
        self.seesaw_vel += ss_acc * dt
        self.seesaw_deg = max(-22.0, min(22.0, self.seesaw_deg + math.degrees(self.seesaw_vel * dt)))
        if self._seesaw_ry_op is not None:
            self._seesaw_ry_op.Set(float(self.seesaw_deg))

        # 9) Cooperative dual-pull feeder (solo tilts halfway; pair unlatches & rewards BOTH!)
        if self.coop_unlatched:
            self.coop_cooldown_s = max(0.0, self.coop_cooldown_s - dt)
            if self.coop_cooldown_s <= 0.0:
                self.coop_unlatched = False
                self.coop_hold_s = 0.0
                for rf in self._coop_fruits:
                    if rf.IsValid():
                        UsdGeom.Imageable(rf).MakeVisible()
        else:
            f_l, f_r = self._compute_coop_pull(agents, caregiver, inputs)
            tot = f_l + f_r
            # Solo pull tilts overhead bar halfway (clear partial-progress feedback!)
            target_bar = (f_l - f_r) * 28.0
            self.coop_bar_deg += (target_bar - self.coop_bar_deg) * min(1.0, 8.0 * dt)
            if tot > 1.0:
                self.coop_hold_s += dt
                if self.coop_hold_s >= 0.8:
                    self.coop_unlatched = True
                    self.coop_cooldown_s = 30.0
                    self.emit_sound("mech_impact", self.coop_pos[0], self.coop_pos[1], 0.65, amp=1.0)
                    for rf in self._coop_fruits:
                        if rf.IsValid():
                            UsdGeom.Imageable(rf).MakeInvisible()
                    # Reward every participating marmoset nearby!
                    for nm, ag in agents.items():
                        if math.hypot(ag.x - self.coop_pos[0], ag.y - self.coop_pos[1]) < 1.1:
                            per_agent[nm]["reward"] += 2.0
                            ag.reward_pending += 2.0
                            ag.fruits_eaten += 1
            else:
                self.coop_hold_s = max(0.0, self.coop_hold_s - 0.5 * dt)
                if tot > 0.25 and int(self._sim_time * 5) % 4 == 0:
                    self.emit_sound("mech_impact", self.coop_pos[0], self.coop_pos[1], 0.55, amp=0.35, ttl=0.18)
            if self._coop_bar_ry_op is not None:
                self._coop_bar_ry_op.Set(float(self.coop_bar_deg))

        return per_agent


__all__ = ["DiscoveryPhysicsEngine", "NutPodState", "StepBlockState", "RollLogState", "SoundEvent"]
